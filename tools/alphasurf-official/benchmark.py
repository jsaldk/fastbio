"""Accelerate or compare local, pinned official AlphaSurf PINDER encoders."""
import argparse
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import fast_ops
from native_components import load_components
from verify_operators import PINS, sha256, sources

FIELDS = ("graph_embedding", "surface_embedding", "graph_node_pos", "surface_verts")


def inventory(pdb_dir):
    paths = sorted(p for p in pdb_dir.glob("*.pdb") if not p.name.startswith("."))
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("expected a nonempty directory of PDB files")
    return {p.name: sha256(p) for p in paths}


def validate_source(a):
    sources(a.repo, a.version)
    git = ["git", "-C", str(a.repo)]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if head != PINS[a.version]["revision"]:
        raise ValueError("wrong upstream revision")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "alphasurf"], check=True)
    if sha256(a.ckpt) != a.sha256.lower():
        raise ValueError("unverified checkpoint")
    return head


def validate_esm(a, files):
    if not a.esm_dir or not a.esm_manifest:
        raise ValueError("this checkpoint requires local --esm-dir and --esm-manifest")
    claimed = json.loads(a.esm_manifest.read_text())
    actual = {name: {"pdb": digest, "esm": sha256(a.esm_dir / (Path(name).stem + "_esm.pt"))}
              for name, digest in files.items()}
    if claimed != actual:
        raise ValueError("wrong or incomplete ESM cache manifest")
    return actual


def arrays(rows, names):
    if list(rows) != names:
        raise ValueError("dropped, extra or reordered proteins")
    out = {}
    for key, row in rows.items():
        if set(row) != {"name", *FIELDS} or row["name"] != key:
            raise ValueError(f"{key}: bad upstream schema or name")
        data = {field: row[field].detach().numpy() for field in FIELDS}
        for field, x in data.items():
            if x.ndim != 2 or not x.size or x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError(f"{key}: malformed {field}")
        for emb, pos in zip(FIELDS[:2], FIELDS[2:]):
            if data[pos].shape != (len(data[emb]), 3):
                raise ValueError(f"{key}: misaligned {emb}")
        out[key] = data
    return out


def compare(original, candidate):
    if list(original) != list(candidate):
        raise ValueError("coverage mismatch")
    for name in original:
        for field in FIELDS:
            x, y = original[name][field], candidate[name][field]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{name}/{field}: shape or dtype changed")
            if x.tobytes() != y.tobytes():
                err = np.abs(x.astype(np.float64) - y).max()
                raise ValueError(f"{name}/{field}: bytes differ, max_abs={err}")


def paired(run, repeats):
    # Check every repeat against the first official result. The first pair is warm-up.
    reference = None
    samples = {"reference": [], "candidate": []}
    calls = {}
    peak = {}
    for i in range(-1, repeats):
        order = ("reference", "candidate") if i == -1 or i % 2 == 0 else ("candidate", "reference")
        for arm in order:
            tensors, elapsed, hits, vram = run(arm == "candidate")
            if not hits["build_grad"]:
                raise RuntimeError("no gradient calls, cannot qualify this configuration")
            if reference is None:
                reference, calls = tensors, hits
            else:
                if hits != calls:
                    raise RuntimeError(f"{arm} call counts changed")
                compare(reference, tensors)
            if i >= 0:
                samples[arm].append(elapsed)
                peak[arm] = max(peak.get(arm, 0), vram)
            del tensors
    old, new = median(samples["reference"]), median(samples["candidate"])
    return reference, dict(reference_s=samples["reference"], runs_s=samples["candidate"],
                           median_s=new, speedup=old/new, calls=calls, peak_allocated_bytes=peak,
                           exact_pairs=repeats, fields=FIELDS)


def install(stack, module, key, impl, counters):
    counters[key] = 0

    def counted(*args, **kwargs):
        counters[key] += 1
        return impl(*args, **kwargs)

    stack.enter_context(patch.object(module, key, counted))


def execute(a, files, report):
    import torch

    if not a.embed_only:
        if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                or "H200" not in torch.cuda.get_device_name(0).upper()):
            raise RuntimeError("benchmark requires one visible H200")
        report.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda)
    torch.set_num_threads(1)
    sys.path.insert(0, str(a.repo))
    task = "inference" if a.version == "early" else "pinder_pair"
    embed = importlib.import_module(f"alphasurf.tasks.{task}.embed")
    from alphasurf.protein import create_surface, create_operators
    for m in (embed, create_surface, create_operators):
        if not Path(m.__file__).resolve().is_relative_to(a.repo / "alphasurf"):
            raise RuntimeError("wrong AlphaSurf import")
    components = (load_components(a.native) if a.native
                  else fast_ops.cluster_triangles_by_vertex_sharing)
    random.seed(41)
    np.random.seed(41)
    torch.manual_seed(41)
    model, device = embed.load_model(str(a.ckpt))
    if not a.embed_only and (str(device) != "cuda" or not next(model.parameters()).is_cuda):
        raise RuntimeError("upstream model is not on CUDA")
    cfg = model.hparams.cfg
    uses_esm = bool(cfg.cfg_graph.get("use_esm", False))
    surface = getattr(getattr(cfg, "on_fly", None), "surface_method", None)
    if a.require_wire_esm and (not uses_esm or surface != "alpha_complex_wire"):
        raise ValueError("expected PINDER with ESM and wire surfaces")
    if surface not in {"alpha_complex", "alpha_complex_wire"}:
        raise ValueError(f"unexpected surface method {surface}")
    report.update(use_esm=uses_esm, surface_method=surface)
    argv = ["embed.py", "--ckpt", str(a.ckpt), "--pdb-dir", str(a.pdb_dir),
            "--output-dir", str(a.out), "--batch-size", str(a.batch_size), "--num-workers", "0"]
    if uses_esm:
        if a.version != "release":
            raise ValueError("ESM input requires the release loader")
        report["esm"] = validate_esm(a, files)
        argv.extend(["--esm-dir", str(a.esm_dir)])
    names = [Path(p).stem for p in files]

    def run(fast):
        hits, rows = {}, {}
        # Only embed.py's torch.save is redirected during timing. Keep native CPU
        # tensors in memory, then compare them outside the synchronized region.
        def capture(row, path):
            name = row["name"]
            if name in rows or Path(path).name != name + "_embed.pt":
                raise ValueError("duplicate or misnamed upstream output")
            rows[name] = row

        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", list(argv)))
            stack.enter_context(patch.object(embed, "load_model", lambda _: (model, device)))
            if uses_esm:
                stack.enter_context(patch.object(embed, "compute_missing_esm", lambda *_: None))
            install(stack, create_operators, "build_grad",
                    fast_ops.build_grad if fast else create_operators.build_grad, hits)
            install(stack, create_surface, "cluster_triangles_by_vertex_sharing",
                    components if fast else create_surface.cluster_triangles_by_vertex_sharing, hits)
            if a.embed_only:
                embed.main()
                if {p.name for p in a.out.glob("*.pt")} != {n + "_embed.pt" for n in names}:
                    raise ValueError("missing upstream outputs")
                report["calls"] = hits
                return
            stack.enter_context(patch.object(embed, "torch", SimpleNamespace(no_grad=torch.no_grad, save=capture)))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            embed.main()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
        return arrays(rows, names), elapsed, hits, peak

    if a.embed_only:
        run(True)
    else:
        original, timings = paired(run, a.repeats)
        report.update(timings)
        if uses_esm and validate_esm(a, files) != report["esm"]:
            raise ValueError("ESM cache changed during benchmark")
        means = [r["surface_embedding"].mean(axis=0, dtype=np.float64) for r in original.values()]
        path = a.out / "features.npz"
        np.savez(path, ids=np.asarray(names), features=np.stack(means).astype(np.float32))
        report["features_sha256"] = sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=PINS, required=True)
    for name in ("repo", "pdb-dir", "out", "ckpt", "esm-dir", "esm-manifest", "native"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(),
                            required=name in {"repo", "pdb-dir", "out", "ckpt"})
    parser.add_argument("--sha256", required=True, help="independently trusted checkpoint digest")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--embed-only", action="store_true", help="write normal embeddings without benchmarking")
    parser.add_argument("--require-wire-esm", action="store_true")
    a = parser.parse_args()
    if a.batch_size < 1 or a.repeats < 1 or a.out.is_relative_to(a.repo):
        parser.error("use positive counts and a fresh output directory outside the source tree")
    head = validate_source(a)
    files = inventory(a.pdb_dir)
    a.out.mkdir(parents=True)
    report = {"pass": False, "version": a.version, "git_sha": head, "inputs": files,
              "ckpt_sha256": a.sha256.lower(), "batch_size": a.batch_size,
              "native_sha256": sha256(a.native) if a.native else None, "embed_only": a.embed_only}
    try:
        execute(a, files, report)
        if validate_source(a) != head or inventory(a.pdb_dir) != files:
            raise RuntimeError("source or input changed")
        report["pass"] = True
    except (Exception, SystemExit) as exc:
        report["error"] = str(exc)
        raise RuntimeError("AlphaSurf run failed") from exc
    finally:
        (a.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

"""pH optimum, temperature optimum, melting temperature and solubility for every sequence of one FASTA chunk with UniZyme.

Writes OUT: key, ph_opt, t_opt, tm, solubility, plddt.
UniZyme reads a 3D structure. The job's esmfold run has folded every sequence once into --structures (<key>.pdb and
<key>.json); this runner runs UniZyme in-process:
  * GPU-batched structure features (uz_gpufeat, zero mkdssp/Biopython subprocesses, no Pool fork overhead on small chunks)
  * Shared ProtT5-XL per-residue embeddings via tmbed_run.embed_all + ENZO_PROTT5_CACHE_DIR (same content-hashed
    fp16 cache as tmbed and localisation: cache hits skip loading ProtT5 completely; misses use FastProtT5Encoder)
  * Direct batched PyG GraphOptima inference without spawning a subprocess or importing torchdrug/pandas/pyarrow
plddt is the mean confidence of the fold on a 0 to 100 scale: UniZyme does not use it, but a prediction made on a poor
fold deserves less trust. A sequence gets no row, and is named on stderr, when it has a letter outside the 20 standard
residues, is shorter than MIN_LEN or longer than --max-len, or has no structure.
Runs under UniZyme's own Python (torch, torch_geometric, transformers).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN = 30
TASKS = ("pHopt", "Topt", "Tm", "sol")
GNN_RESIDUE_BUDGET = int(os.environ.get("UZ_GNN_RESIDUES", "24000"))
GNN_MAX_BATCH = int(os.environ.get("UZ_GNN_BATCH", "64"))


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records, key, chunks = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if key is not None:
                records.append((key, "".join(chunks)))
            key, chunks = line[1:].split()[0], []
        elif line.strip():
            chunks.append(line.strip().upper())
    if key is not None:
        records.append((key, "".join(chunks)))
    return records


def usable(records: list[tuple[str, str]], max_len: int) -> tuple[list[tuple[str, str]], list[str]]:
    """The sequences UniZyme can score, and a line for each one it cannot."""
    keep, skipped = [], []
    for key, seq in records:
        if not set(seq) <= STANDARD:
            skipped.append(f"skip {key}: letters outside the 20 standard residues: {''.join(sorted(set(seq) - STANDARD))}")
        elif len(seq) < MIN_LEN:
            skipped.append(f"skip {key}: {len(seq)} residues is shorter than {MIN_LEN}")
        elif len(seq) > max_len:
            skipped.append(f"skip {key}: {len(seq)} residues is longer than {max_len}")
        else:
            keep.append((key, seq))
    return keep, skipped


def structures(records: list[tuple[str, str]], folder: Path, pdb_dir: Path) -> tuple[dict[str, float], list[str]]:
    """Links the job's structure of each sequence into pdb_dir. Returns the pLDDT of every one found, and a line for
    each one that has none (the fold step skipped it)."""
    pdb_dir.mkdir(parents=True, exist_ok=True)
    confidence, missing = {}, []
    for key, seq in records:
        pdb, meta = folder / f"{key}.pdb", folder / f"{key}.json"
        if not (pdb.is_file() and meta.is_file()):
            missing.append(f"skip {key}: {len(seq)} residues, no structure was folded")
            continue
        link = pdb_dir / f"{key}.pdb"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(pdb.resolve())
        confidence[key] = float(json.loads(meta.read_text())["plddt"])
    return confidence, missing


def _audit_enabled():
    return os.environ.get("UZ_AUDIT") == "1"


def _audit_digest(items):
    """Frame names, tensor shape, type and logical bytes in the original order."""
    import hashlib
    import torch

    h = hashlib.sha256()
    for name, value in items:
        if torch.is_tensor(value):
            header = [name, str(value.dtype), list(value.shape)]
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        else:
            header = [name, "json"]
            raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        for part in (json.dumps(header).encode(), raw):
            h.update(len(part).to_bytes(8, "big"))
            h.update(part)
    return h.hexdigest()


def _audit(stage, **summary):
    print("unizyme: audit " + json.dumps(dict(stage=stage, **summary)), file=sys.stderr, flush=True)


def _audit_model(model, mismatch):
    # Include the live initial values of omitted parameters and nonpersistent buffers.
    from itertools import chain

    missing = set(mismatch.missing_keys)
    values = list(chain(model.named_parameters(), model.named_buffers()))
    _audit("model", state=_audit_digest(values),
           missing=len(mismatch.missing_keys), unexpected=len(mismatch.unexpected_keys),
           missing_state=_audit_digest((k, v) for k, v in values if k in missing),
           schema=_audit_digest([("missing", mismatch.missing_keys), ("unexpected", mismatch.unexpected_keys)]))


def _configure_diagnostic():
    if os.environ.get("UZ_DETERMINISTIC") == "1":
        import torch

        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        _audit("deterministic", enabled=True)


def _load_unizyme_model(unizyme: Path, dev):
    """Load GraphOptima directly from model/model.py, bypassing model/__init__.py (which imports torchdrug)."""
    import torch

    uz_str = str(unizyme)
    if uz_str not in sys.path:
        sys.path.insert(0, uz_str)
    import utils as uzu

    model_file = unizyme / "model" / "model.py"
    spec = importlib.util.spec_from_file_location("_unizyme_graph_model", model_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    hp = uzu.Params(str(unizyme / "config" / "hyperparams.json"))
    uz = mod.get_model(hp.model, pretraining=False)
    ckpt = torch.load(unizyme / "checkpoints" / "checkpoint.pth", map_location="cpu", weights_only=False)
    mismatch = uz.load_state_dict(ckpt["model_state_dict"], strict=False)
    uz = uz.to(dev).eval().requires_grad_(False)
    if _audit_enabled():
        _audit_model(uz, mismatch)
    return uz


def _gnn_batches(ids: list[str], feats: dict, residue_budget: int = GNN_RESIDUE_BUDGET,
                 max_batch: int = GNN_MAX_BATCH) -> list[list[str]]:
    """Length-sorted descending dynamic batches for GraphOptima."""
    order = sorted(ids, key=lambda k: -len(feats[k]["seq"]))
    batches, current, total_res = [], [], 0
    for key in order:
        n = len(feats[key]["seq"])
        if current and (len(current) >= max_batch or total_res + n > residue_budget):
            batches.append(current)
            current, total_res = [], 0
        current.append(key)
        total_res += n
    if current:
        batches.append(current)
    return batches


def _predict_gnn_batch(model, batch_ids: list[str], feats: dict, emb_table: dict, encoder_input_fn, dev,
                       completed=None):
    """Run GraphOptima on one batch of proteins with OOM halving fallback, returning {task: GPU tensor}."""
    import torch
    from torch_geometric.data import Batch, Data

    graphs = None
    pyg_batch = None
    out = None
    try:
        graphs = []
        for key in batch_ids:
            f = feats[key]
            plm = emb_table[encoder_input_fn(f["seq"])]
            graphs.append(Data(pos=f["coord"], node_feature_PLM=plm, node_feature_DSSP=f["dssp"]))
        pyg_batch = Batch.from_data_list(graphs)
        if dev.type == "cuda":
            pyg_batch = pyg_batch.to(dev, non_blocking=True)
        else:
            pyg_batch = pyg_batch.to(dev)
        if pyg_batch.node_feature_PLM.dtype != torch.float32:
            pyg_batch.node_feature_PLM = pyg_batch.node_feature_PLM.float()
        out = model({"protein": pyg_batch})
        result = {t: out[t].float().reshape(-1) for t in TASKS}
        if completed is not None:
            completed.append(tuple(batch_ids))
        return result
    except torch.OutOfMemoryError:
        if len(batch_ids) == 1:
            raise
    # Release failed GPU batch tensors before clearing cache and retrying smaller halves.
    del graphs, pyg_batch, out
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    half = len(batch_ids) // 2
    left = _predict_gnn_batch(model, batch_ids[:half], feats, emb_table, encoder_input_fn, dev, completed)
    right = _predict_gnn_batch(model, batch_ids[half:], feats, emb_table, encoder_input_fn, dev, completed)
    return {t: torch.cat([left[t], right[t]], dim=0) for t in TASKS}


def _prep_pdb_file(path: Path, uz_gpufeat):
    try:
        return uz_gpufeat.prepare(uz_gpufeat.parse_pdb_text(path.stem, path.read_text()))
    except Exception as exc:
        print(f"feature failure {path.stem}: {exc!r}", file=sys.stderr, flush=True)
        return None


def run_unizyme(
    unizyme: Path,
    pdb_dir: Path,
    work: Path,
    cpus: int,
    use_gpu: bool | None = None,
    threads: int | None = None,
) -> dict[str, tuple[float, float, float, float]]:
    """Run UniZyme in-process: uz_gpufeat -> shared ProtT5 cache/encoder -> batched fp32 GraphOptima.
    Returns {key: (ph_opt, t_opt, tm, solubility)}."""
    t_total0 = time.perf_counter()
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    local_dir = str(Path(__file__).resolve().parent)
    if local_dir not in sys.path:
        sys.path.insert(0, local_dir)
    extra_dir = os.environ.get("UNIZYME_EXTRA_DIR", "").strip()
    if extra_dir and extra_dir not in sys.path:
        sys.path.insert(0, extra_dir)

    import torch
    import uz_gpufeat as G
    from tmbed_run import cache_from_env, embed_all, encoder_input

    pdbs = sorted(pdb_dir.glob("*.pdb"))
    if not pdbs:
        return {}

    gpu = torch.cuda.is_available() if use_gpu is None else (bool(use_gpu) and torch.cuda.is_available())
    dev = torch.device("cuda", 0) if gpu else torch.device("cpu")
    n_threads = threads if (threads and threads > 0) else max(1, int(cpus))
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.empty(0, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        torch.set_num_threads(n_threads)

    # Parse PDBs on host (threaded for larger chunks, inline for small chunks to avoid pool overhead).
    # Load the UniZyme GNN weights after embed_all so native catapro-fast runs with zero competing GNN VRAM.
    t_host0 = time.perf_counter()
    workers = min(max(1, int(cpus)), 8, len(pdbs))
    if len(pdbs) > 16 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            preps = list(pool.map(lambda p: _prep_pdb_file(p, G), pdbs))
    else:
        preps = [_prep_pdb_file(p, G) for p in pdbs]
    preps = [p for p in preps if p is not None]
    t_host = time.perf_counter() - t_host0
    if not preps:
        return {}

    t_feat0 = time.perf_counter()
    feats = G.features(preps, dev)
    del preps
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    t_feat = time.perf_counter() - t_feat0
    if not feats:
        return {}

    if _audit_enabled():
        _audit("features", rows=len(feats), order=_audit_digest([("ids", list(feats))]),
               **{name: _audit_digest((key, f[name]) for key, f in feats.items())
                  for name in ("seq", "coord", "dssp")})

    t_t50 = time.perf_counter()
    prott5_dir = os.environ.get("UZ_PROTT5", str(unizyme / "checkpoints" / "prot_t5_xl_half_uniref50-enc"))
    emb_table = embed_all(
        [f["seq"] for f in feats.values()],
        prott5_dir,
        cache_from_env(prott5_dir),
        use_gpu=(dev.type == "cuda"),
        threads=n_threads,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_t5 = time.perf_counter() - t_t50

    t_load0 = time.perf_counter()
    uz = _load_unizyme_model(unizyme, dev)
    t_host += time.perf_counter() - t_load0

    t_gnn0 = time.perf_counter()
    ids = sorted(feats)
    batches = _gnn_batches(ids, feats)
    completed = [] if _audit_enabled() else None
    ordered_keys: list[str] = []
    task_chunks: dict[str, list[torch.Tensor]] = {t: [] for t in TASKS}
    with torch.inference_mode():
        for batch_ids in batches:
            res = _predict_gnn_batch(uz, batch_ids, feats, emb_table, encoder_input, dev, completed)
            ordered_keys.extend(batch_ids)
            for t in TASKS:
                task_chunks[t].append(res[t])

    stacked = {t: torch.cat(task_chunks[t], dim=0).cpu() for t in TASKS}
    if completed is not None:
        _audit("predictions", batches=len(completed), batch_order=_audit_digest([("groups", completed)]),
               order=_audit_digest([("ids", ordered_keys)]),
               **{t: _audit_digest([(t, stacked[t])]) for t in TASKS})
    stacked = {t: values.tolist() for t, values in stacked.items()}
    predictions: dict[str, tuple[float, float, float, float]] = {}
    for idx, key in enumerate(ordered_keys):
        predictions[key] = (
            float(stacked["pHopt"][idx]),
            float(stacked["Topt"][idx]),
            float(stacked["Tm"][idx]),
            float(stacked["sol"][idx]),
        )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    else:
        peak_gib = 0.0
    t_gnn = time.perf_counter() - t_gnn0
    print(
        f"[unizyme_fast] n={len(predictions)} batches={len(batches)} host_and_load={t_host:.2f}s "
        f"gpufeat={t_feat:.2f}s prott5={t_t5:.2f}s gnn={t_gnn:.2f}s "
        f"total={time.perf_counter() - t_total0:.2f}s peak_vram={peak_gib:.2f}GiB",
        file=sys.stderr,
        flush=True,
    )
    return predictions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--unizyme", type=Path, required=True, help="the UniZyme install (repo root)")
    parser.add_argument("--structures", type=Path, required=True, help="the job's folded structures, <key>.pdb")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=800)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for torch/ProtT5 (0 = use --cpus)")
    args = parser.parse_args()
    _configure_diagnostic()

    records, skipped = usable(read_fasta(args.fasta), args.max_len)
    for line in skipped:
        print(line, file=sys.stderr)
    args.work.mkdir(parents=True, exist_ok=True)
    rows = []
    if records:
        confidence, missing = structures(records, args.structures, args.work / "pdb")
        for line in missing:
            print(line, file=sys.stderr)
        if confidence:
            result = run_unizyme(
                args.unizyme,
                args.work / "pdb",
                args.work,
                args.cpus,
                use_gpu=not args.cpu,
                threads=(args.threads or args.cpus),
            )
            if isinstance(result, (Path, str)):
                import pandas as pd

                df = pd.read_parquet(result).set_index("key")
                pred_map = {
                    k: (row["ph_opt"], row["t_opt"], row["tm"], row["solubility"])
                    for k, row in df.iterrows()
                }
            else:
                pred_map = result
            for key, _ in records:
                if key in pred_map:
                    ph_opt, t_opt, tm, sol = pred_map[key]
                    rows.append([key, ph_opt, t_opt, tm, sol, confidence[key]])

    if _audit_enabled():
        _audit("output", rows=len(rows), order=_audit_digest([("ids", [r[0] for r in rows])]),
               confidence=_audit_digest((r[0], float(r[-1])) for r in rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["key", "ph_opt", "t_opt", "tm", "solubility", "plddt"])
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

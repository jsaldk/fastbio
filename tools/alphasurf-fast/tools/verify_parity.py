#!/usr/bin/env python3
"""Verify exact numerical and behavioral parity of `alphasurf-fast` against
reference `alphasurf 0.1.0` on public PDB / AFDB / mmCIF structures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from alphasurf import AlphaSurfRuntime, pool_alphasurf_embeddings

CODE64_DIR = Path(
    os.environ.get(
        "ALPHASURF_CODEBOOK_64",
        Path.home() / ".cache" / "fastbio" / "alphasurf-fast" / "codebooks_alphasurf_k64",
    )
)
K512_PATH = Path(
    os.environ.get(
        "ALPHASURF_CODEBOOK_512",
        Path.home() / ".cache" / "fastbio" / "alphasurf-fast" / "alphasurf_k512_v1.npy",
    )
)


def ref_residue_pool_and_code64(
    point_emb: np.ndarray,
    point_area: np.ndarray,
    point_to_res: np.ndarray,
    n_res: int,
    center: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact area-weighted residue pooling and code64 quantization."""
    dim = point_emb.shape[1]
    sums = np.zeros((n_res, dim), dtype=np.float64)
    weights = np.zeros(n_res, dtype=np.float64)
    counts = np.zeros(n_res, dtype=np.int32)
    np.add.at(weights, point_to_res, point_area.astype(np.float64))
    np.add.at(counts, point_to_res, 1)
    np.add.at(sums, point_to_res, point_emb.astype(np.float64) * point_area.astype(np.float64)[:, None])

    res_emb = np.full((n_res, dim), np.nan, dtype=np.float32)
    mask = counts > 0
    res_emb[mask] = (sums[mask] / np.maximum(weights[mask], 1e-12)[:, None]).astype(np.float32)

    # NC-13: fp16 round before centering & L2-normalizing
    codes = np.full(n_res, -1, dtype=np.int8)
    valid = mask & np.all(np.isfinite(res_emb), axis=1)
    if np.any(valid):
        x = res_emb[valid].astype(np.float16).astype(np.float32) - center[None, :]
        norms = np.linalg.norm(x, axis=1)
        ok_norm = norms > 0
        idx_valid = np.flatnonzero(valid)[ok_norm]
        x = x[ok_norm] / np.maximum(norms[ok_norm], 1e-12)[:, None]
        dists = (
            np.sum(centroids * centroids, axis=1)[None, :]
            - 2.0 * (x @ centroids.T)
        )
        codes[idx_valid] = np.argmin(dists, axis=1).astype(np.int8)

    return res_emb, weights.astype(np.float32), counts, codes


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a.astype(np.float64)))
    nb = float(np.linalg.norm(b.astype(np.float64)))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32", help="single precision or comma-separated list e.g. fp32,tf32,fp16,bf16")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-spectral", action="store_true")
    parser.add_argument("--gpu-spectral", action="store_true")
    parser.add_argument("--max-structures", type=int, default=30)
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="*",
        default=[],
    )
    args = parser.parse_args()

    if args.inputs:
        files = []
        for p in args.inputs:
            if p.is_dir():
                files.extend(sorted(p.glob("*.pdb")) + sorted(p.glob("*.cif")))
            else:
                files.append(p)
    else:
        raise SystemExit("Pass one or more PDB/mmCIF files or directories via --inputs")
    files = [f for f in files if f.exists()][: args.max_structures]
    print(f"Testing parity on {len(files)} public structures...")

    center = np.load(CODE64_DIR / "center.npy")
    centroids = np.load(CODE64_DIR / "centroids.npy")

    # 1. Reference AlphaSurf 0.1.0 (CPU fp32, serial_fused_cached)
    rt = AlphaSurfRuntime(device="cpu", torch_threads=4)
    t0 = time.perf_counter()
    ref_records = {}
    ref_failed = 0
    for f in files:
        try:
            prep = rt.prepare(f)
            pts = rt.encode_prepared([prep])[0].detach().cpu().numpy().astype(np.float32)
            pooled = pool_alphasurf_embeddings(pts)
            n_res = int(prep.batch.residue_offsets[-1])
            p_area = prep.batch.point_area.detach().cpu().numpy()
            p_res = prep.batch.point_to_residue.detach().cpu().numpy()
            res_emb, res_area, res_cnt, codes = ref_residue_pool_and_code64(
                pts, p_area, p_res, n_res, center, centroids
            )
            ref_records[str(f)] = {
                "id": prep.structure_id,
                "n_points": prep.n_points,
                "n_res": n_res,
                "pooled": pooled,
                "res_emb": res_emb,
                "res_area": res_area,
                "res_cnt": res_cnt,
                "codes": codes,
            }
        except Exception as e:
            ref_failed += 1
            print(f"  [ref skip] {f.name}: {e}")
    ref_elapsed = time.perf_counter() - t0
    valid_files = [Path(k) for k in ref_records.keys()]
    print(
        f"Reference alphasurf 0.1.0: {len(valid_files)} ok, {ref_failed} skipped in "
        f"{ref_elapsed:.2f}s ({len(valid_files)/max(ref_elapsed,1e-9):.2f} struct/s)"
    )

    # 2. Run alphasurf-fast for each requested precision (reusing reference!)
    precisions = [p.strip() for p in args.precision.split(",") if p.strip()]
    for prec in precisions:
        with tempfile.TemporaryDirectory(prefix="asurf_parity_", dir="/var/tmp") as td:
            out_dir = Path(td) / "out"
            cmd = [
                str(args.bin),
                "encode",
                "--device",
                args.device,
                "--precision",
                prec,
                "--output-mode",
                "both",
                "--levels",
                "residue,protein",
                "--format",
                "npy",
                "--codebook",
                str(CODE64_DIR),
                "--threads",
                str(args.threads),
                "--batch-size",
                str(args.batch_size),
                "--output",
                str(out_dir),
            ]
            if args.cpu_spectral:
                cmd.append("--cpu-spectral")
            if args.gpu_spectral:
                cmd.append("--gpu-spectral")
            cmd.extend(str(f) for f in valid_files)

            t1 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            fast_elapsed = time.perf_counter() - t1
            if proc.returncode != 0:
                print(f"[{prec}] STDOUT:", proc.stdout)
                print(f"[{prec}] STDERR:", proc.stderr)
                sys.exit(1)

            index = json.loads((out_dir / "index.json").read_text())
            fast_prot = np.load(out_dir / "protein_embeddings.npy")
            fast_res = np.load(out_dir / "residue_embeddings.npy")
            fast_area = np.load(out_dir / "residue_surface_area.npy")
            fast_cnt = np.load(out_dir / "residue_n_points.npy")
            fast_codes = np.load(out_dir / "residue_codes.npy")

            assert len(index) == len(valid_files), f"len mismatch {len(index)} != {len(valid_files)}"

            max_pool_abs = 0.0
            min_pool_cos = 1.0
            max_res_abs = 0.0
            max_area_rel = 0.0
            n_pts_mismatch = 0
            n_res_mismatch = 0
            total_codes = 0
            match_codes = 0
            worst_struct = None

            for i, (f, row) in enumerate(zip(valid_files, index)):
                ref = ref_records[str(f)]
                if row["n_surface_points"] != ref["n_points"]:
                    n_pts_mismatch += 1
                    print(
                        f"  [POINTS MISMATCH] {f.name}: fast={row['n_surface_points']} ref={ref['n_points']}"
                    )
                if row["n_residues"] != ref["n_res"]:
                    n_res_mismatch += 1
                    print(
                        f"  [RES MISMATCH] {f.name}: fast={row['n_residues']} ref={ref['n_res']}"
                    )
                    continue

                p_diff = float(np.max(np.abs(fast_prot[i] - ref["pooled"])))
                p_cos = cosine_sim(fast_prot[i], ref["pooled"])
                if p_diff > max_pool_abs:
                    max_pool_abs = p_diff
                    worst_struct = (f.name, p_diff, p_cos)
                if p_cos < min_pool_cos:
                    min_pool_cos = p_cos

                r0 = row["residue_offset"]
                r1 = r0 + row["n_residues"]
                f_re = fast_res[r0:r1]
                f_ra = fast_area[r0:r1]
                f_rc = fast_codes[r0:r1]

                mask = (ref["res_cnt"] > 0) & (fast_cnt[r0:r1] > 0)
                if np.any(mask):
                    r_diff = float(np.max(np.abs(f_re[mask] - ref["res_emb"][mask])))
                    if r_diff > max_res_abs:
                        max_res_abs = r_diff
                    a_rel = float(
                        np.max(
                            np.abs(f_ra[mask] - ref["res_area"][mask])
                            / np.maximum(ref["res_area"][mask], 1e-9)
                        )
                    )
                    if a_rel > max_area_rel:
                        max_area_rel = a_rel

                total_codes += len(f_rc)
                match_codes += int(np.sum(f_rc == ref["codes"]))

            code_acc = 100.0 * match_codes / max(total_codes, 1)
            print(
                f"\n=== PARITY SUMMARY ({args.device}/{prec}, {len(valid_files)} structures) ===",
                flush=True,
            )
            print(
                f"  fast elapsed:       {fast_elapsed:.3f}s ({len(valid_files)/max(fast_elapsed,1e-9):.1f} struct/s, speedup {ref_elapsed/max(fast_elapsed,1e-9):.1f}x)",
                flush=True,
            )
            print(f"  n_points mismatches:{n_pts_mismatch}/{len(valid_files)}", flush=True)
            print(f"  n_res mismatches:   {n_res_mismatch}/{len(valid_files)}", flush=True)
            print(f"  pooled max_abs:     {max_pool_abs:.3e}  (worst: {worst_struct})", flush=True)
            print(f"  pooled min_cos:     {min_pool_cos:.8f}", flush=True)
            print(f"  residue max_abs:    {max_res_abs:.3e}", flush=True)
            print(f"  surface_area rel:   {max_area_rel:.3e}", flush=True)
            print(f"  code64 exact match: {match_codes}/{total_codes} ({code_acc:.4f}%)", flush=True)


if __name__ == "__main__":
    main()

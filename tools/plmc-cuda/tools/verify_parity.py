#!/usr/bin/env python3
"""Comprehensive numerical & binary parity verification of plmc-cuda vs reference upstream PLMC."""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def read_params(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    off = 0
    n_sites, n_codes, n_seqs, n_skipped, max_iter = struct.unpack_from("<5i", data, off)
    off += 20
    theta, lh, le, lg, n_eff = struct.unpack_from("<5f", data, off)
    off += 20
    alphabet = data[off : off + n_codes]
    off += n_codes
    total_seqs = n_seqs + n_skipped
    neighbors = np.frombuffer(data, dtype="<f4", count=total_seqs, offset=off).copy()
    off += 4 * total_seqs
    target_seq = data[off : off + n_sites]
    off += n_sites
    offsets = np.frombuffer(data, dtype="<i4", count=n_sites, offset=off).copy()
    off += 4 * n_sites
    fi = np.frombuffer(data, dtype="<f4", count=n_sites * n_codes, offset=off).copy()
    off += 4 * n_sites * n_codes
    hi = np.frombuffer(data, dtype="<f4", count=n_sites * n_codes, offset=off).copy()
    off += 4 * n_sites * n_codes
    n_pairs = n_sites * (n_sites - 1) // 2
    n_eij = n_pairs * n_codes * n_codes
    fij = np.frombuffer(data, dtype="<f4", count=n_eij, offset=off).copy()
    off += 4 * n_eij
    eij = np.frombuffer(data, dtype="<f4", count=n_eij, offset=off).copy()
    off += 4 * n_eij
    assert off == len(data), f"trailing bytes in {path}: parsed {off} of {len(data)}"
    return {
        "file_bytes": len(data),
        "n_sites": n_sites,
        "n_codes": n_codes,
        "n_seqs": n_seqs,
        "n_skipped": n_skipped,
        "max_iter": max_iter,
        "theta": theta,
        "lh": lh,
        "le": le,
        "lg": lg,
        "n_eff": n_eff,
        "alphabet": alphabet,
        "neighbors": neighbors,
        "target_seq": target_seq,
        "offsets": offsets,
        "fi": fi,
        "hi": hi,
        "fij": fij,
        "eij": eij,
    }


def read_ec(path: Path) -> tuple[list[tuple[int, str, int, str]], np.ndarray]:
    meta = []
    scores = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            meta.append((int(parts[0]), parts[1], int(parts[2]), parts[3]))
            scores.append(float(parts[5]))
    return meta, np.asarray(scores, dtype=np.float64)


def parse_last_fx(stderr_text: str) -> tuple[float | None, float | None, int | None]:
    last_fx = None
    last_nll = None
    last_iter = None
    for line in stderr_text.splitlines():
        m = re.match(r"^\s*(\d+)\t([0-9.]+)\t([0-9.eE+-]+)\t([0-9.eE+-]+)\t([0-9.eE+-]+)\t", line)
        if m:
            last_iter = int(m.group(1))
            last_fx = float(m.group(4))
            last_nll = float(m.group(5))
    return last_fx, last_nll, last_iter


def compare_outputs(
    ref_ec: Path,
    cand_ec: Path,
    ref_params: Path | None,
    cand_params: Path | None,
    n_sites: int,
) -> dict[str, Any]:
    ref_meta, ref_s = read_ec(ref_ec)
    cand_meta, cand_s = read_ec(cand_ec)
    assert ref_meta == cand_meta, f"EC coordinate/residue mismatch: {len(ref_meta)} vs {len(cand_meta)}"
    diff = np.abs(ref_s - cand_s)
    pearson = float(np.corrcoef(ref_s, cand_s)[0, 1]) if len(ref_s) > 1 else 1.0

    # Top-L contact overlap (standard long-range |i-j| >= 6 and all-pairs)
    all_idx_ref = set(np.argsort(-ref_s)[:n_sites].tolist())
    all_idx_cand = set(np.argsort(-cand_s)[:n_sites].tolist())
    lr_mask = np.array([abs(m[2] - m[0]) >= 6 for m in ref_meta], dtype=bool)
    if lr_mask.sum() >= n_sites:
        lr_ref = ref_s[lr_mask]
        lr_cand = cand_s[lr_mask]
        lr_top_ref = set(np.argsort(-lr_ref)[:n_sites].tolist())
        lr_top_cand = set(np.argsort(-lr_cand)[:n_sites].tolist())
        lr_overlap = len(lr_top_ref & lr_top_cand)
        lr_pearson = float(np.corrcoef(lr_ref, lr_cand)[0, 1])
    else:
        lr_overlap = len(all_idx_ref & all_idx_cand)
        lr_pearson = pearson

    out: dict[str, Any] = {
        "n_pairs": len(ref_s),
        "ec_pearson": pearson,
        "ec_lr_pearson": lr_pearson,
        "ec_max_diff": float(diff.max()),
        "ec_mean_diff": float(diff.mean()),
        "topL_overlap": f"{len(all_idx_ref & all_idx_cand)}/{n_sites}",
        "topL_lr_overlap": f"{lr_overlap}/{n_sites}",
    }

    if ref_params is not None and cand_params is not None:
        rp = read_params(ref_params)
        cp = read_params(cand_params)
        assert rp["file_bytes"] == cp["file_bytes"], f"params byte size mismatch: {rp['file_bytes']} vs {cp['file_bytes']}"
        for k in ("n_sites", "n_codes", "n_seqs", "n_skipped", "max_iter", "alphabet", "target_seq"):
            assert rp[k] == cp[k], f"params.{k} mismatch: {rp[k]!r} vs {cp[k]!r}"
        assert np.array_equal(rp["offsets"], cp["offsets"]), "params.offsets mismatch"
        out.update(
            {
                "params_bytes": rp["file_bytes"],
                "n_eff_diff": float(abs(rp["n_eff"] - cp["n_eff"])),
                "neighbors_max_diff": float(np.abs(rp["neighbors"] - cp["neighbors"]).max()),
                "fi_max_diff": float(np.abs(rp["fi"] - cp["fi"]).max()),
                "fij_max_diff": float(np.abs(rp["fij"] - cp["fij"]).max()),
                "hi_max_diff": float(np.abs(rp["hi"] - cp["hi"]).max()),
                "hi_pearson": float(np.corrcoef(rp["hi"], cp["hi"])[0, 1]),
                "eij_max_diff": float(np.abs(rp["eij"] - cp["eij"]).max()),
                "eij_pearson": float(np.corrcoef(rp["eij"], cp["eij"])[0, 1]),
            }
        )
    return out


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> tuple[float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\nSTDERR:\n{p.stderr[-2000:]}")
    return dt, p.stderr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plmc-cuda", type=Path, required=True)
    ap.add_argument("--ref-plmc", type=Path, required=True, help="Path to reference upstream plmc binary")
    ap.add_argument("--plmc-example-dir", type=Path, required=True, help="Path to upstream PLMC/example directory")
    ap.add_argument("--out-dir", type=Path, default=Path("plmc_parity_out"))
    ap.add_argument("--device", choices=["cuda", "cpu", "both"], default="both")
    ap.add_argument("--ref-threads", type=int, default=16)
    ap.add_argument("--cpu-threads", type=int, default=16)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    ex = args.plmc_example_dir
    cases = [
        {
            "name": "potts3",
            "msa": str(ex / "potts/potts3.a2m"),
            "flags": ["-a", "_*^", "-t", "-1", "-le", "1.0", "-lh", "1.0", "-m", "100"],
            "n_sites": 60,
        },
        {
            "name": "DHFR_gapreduce_focus",
            "msa": str(ex / "protein/DHFR.a2m"),
            "flags": ["-le", "16.0", "-lh", "0.01", "-m", "100", "-g", "-f", "DYR_ECOLI"],
            "n_sites": 159,
        },
        {
            "name": "RF00162_RNA",
            "msa": str(ex / "RNA/RF00162.fasta"),
            "flags": ["-a", ".ACGU", "-le", "20.0", "-lh", "0.01", "-m", "50"],
            "n_sites": 108,
        },
        {
            "name": "potts3_groupL1",
            "msa": str(ex / "potts/potts3.a2m"),
            "flags": ["-a", "_*^", "-t", "-1", "-le", "1.0", "-lh", "1.0", "-lg", "0.5", "-m", "50"],
            "n_sites": 60,
        },
        {
            "name": "potts3_zeroAPC",
            "msa": str(ex / "potts/potts3.a2m"),
            "flags": ["-a", "_*^", "-t", "-1", "-le", "1.0", "-lh", "1.0", "-ee", "-m", "30"],
            "n_sites": 60,
        },
    ]

    modes = []
    if args.device in ("cuda", "both"):
        modes.extend([("cuda", "fp64"), ("cuda", "fp32")])
    if args.device in ("cpu", "both"):
        modes.extend([("cpu", "fp64"), ("cpu", "fp32")])

    results = []
    for case in cases:
        cname = case["name"]
        ref_ec = args.out_dir / f"{cname}.ref.ec"
        ref_params = args.out_dir / f"{cname}.ref.params"
        if not (ref_ec.exists() and ref_params.exists()):
            ref_cmd = [
                str(args.ref_plmc),
                "-n", str(args.ref_threads),
                "-o", str(ref_params),
                "-c", str(ref_ec),
                *case["flags"],
                case["msa"],
            ]
            ref_dt, ref_err = run_cmd(ref_cmd)
            ref_fx, ref_nll, ref_it = parse_last_fx(ref_err)
            (args.out_dir / f"{cname}.ref.meta.json").write_text(
                json.dumps({"elapsed_s": ref_dt, "fx": ref_fx, "nll": ref_nll, "iter": ref_it})
            )
        else:
            meta_p = args.out_dir / f"{cname}.ref.meta.json"
            if meta_p.exists():
                m = json.loads(meta_p.read_text())
                ref_dt, ref_fx, ref_nll, ref_it = m["elapsed_s"], m["fx"], m["nll"], m["iter"]
            else:
                ref_dt, ref_fx, ref_nll, ref_it = 0.0, None, None, None

        for dev, prec in modes:
            cand_ec = args.out_dir / f"{cname}.{dev}_{prec}.ec"
            cand_params = args.out_dir / f"{cname}.{dev}_{prec}.params"
            cmd = [
                str(args.plmc_cuda),
                "--device", dev,
                "--precision", prec,
                "-n", str(args.cpu_threads),
                "-o", str(cand_params),
                "-c", str(cand_ec),
                *case["flags"],
                case["msa"],
            ]
            env = os.environ.copy()
            if dev == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            dt, err = run_cmd(cmd, env=env)
            fx, nll, it = parse_last_fx(err)
            cmp = compare_outputs(ref_ec, cand_ec, ref_params, cand_params, case["n_sites"])
            rec = {
                "case": cname,
                "mode": f"{dev}_{prec}",
                "ref_s": round(ref_dt, 4),
                "cand_s": round(dt, 4),
                "speedup": round(ref_dt / dt, 2) if dt > 0 and ref_dt > 0 else None,
                "ref_fx": ref_fx,
                "cand_fx": fx,
                "fx_diff": round(abs(ref_fx - fx), 4) if (ref_fx is not None and fx is not None) else None,
                "ref_iter": ref_it,
                "cand_iter": it,
                **cmp,
            }
            results.append(rec)
            print(
                f"{cname:22s} {dev}_{prec:4s} | dt={dt:6.3f}s (ref {ref_dt:6.3f}s) | "
                f"fx_diff={rec['fx_diff']} | ec_r={rec['ec_pearson']:.8f} "
                f"ec_max={rec['ec_max_diff']:.2e} topL={rec['topL_overlap']} "
                f"eij_r={rec['eij_pearson']:.8f} fij_max={rec['fij_max_diff']:.2e}"
            )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

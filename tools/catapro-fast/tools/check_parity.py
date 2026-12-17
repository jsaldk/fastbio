#!/usr/bin/env python3
"""Compare catapro-fast CSV / NPY outputs against reference CataPro & ProtT5 outputs."""
import argparse
import numpy as np
import pandas as pd


def check_csv(got_path: str, ref_path: str, label: str, tol: float):
    got = pd.read_csv(got_path, index_col=0)
    ref = pd.read_csv(ref_path, index_col=0)
    assert len(got) == len(ref), f"{label}: row count {len(got)} != {len(ref)}"
    assert list(got.columns) == list(ref.columns), f"{label}: cols {list(got.columns)} != {list(ref.columns)}"
    cols = ["pred_log10[kcat(s^-1)]", "pred_log10[Km(mM)]", "pred_log10[kcat/Km(s^-1mM^-1)]"]
    diffs = []
    pearsons = []
    for c in cols:
        a = got[c].astype(float).values
        b = ref[c].astype(float).values
        diffs.append(float(np.max(np.abs(a - b))))
        r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else 1.0
        pearsons.append(r)
    max_d = max(diffs)
    min_r = min(pearsons)
    print(
        f"[PARITY] {label:28s} | max_abs: kcat={diffs[0]:.2e} Km={diffs[1]:.2e} act={diffs[2]:.2e} | min_r={min_r:.8f}"
    )
    assert max_d <= tol, f"{label}: max_d={max_d:.3e} > tol={tol:.3e}"


def check_npy(got_path: str, ref_path: str, label: str, min_cos_tol: float):
    a = np.load(got_path).astype(np.float64)
    b = np.load(ref_path).astype(np.float64)
    assert a.shape == b.shape, f"{label}: shape {a.shape} != {b.shape}"
    cos = [float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(a, b)]
    max_abs = float(np.max(np.abs(a - b)))
    print(f"[PARITY] {label:28s} | min_cos={min(cos):.8f} med_cos={np.median(cos):.8f} max_abs={max_abs:.2e}")
    assert min(cos) >= min_cos_tol, f"{label}: min_cos={min(cos):.8f} < {min_cos_tol}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["csv", "npy"], required=True)
    ap.add_argument("--got", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    if args.mode == "csv":
        check_csv(args.got, args.ref, args.label, args.tol)
    else:
        check_npy(args.got, args.ref, args.label, args.tol)


if __name__ == "__main__":
    main()

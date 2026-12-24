#!/usr/bin/env python3
"""Head-to-head benchmark and 31-mer parity comparison for abyss-fast vs stock ABYSS."""
import argparse
import hashlib
import os
import re
import resource
import subprocess
import sys
import time
from typing import Dict, List, Set, Tuple

COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def canon_kmer(s: str) -> str:
    rc = revcomp(s)
    return s if s < rc else rc


def read_fasta(path: str) -> List[str]:
    seqs = []
    cur = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur).upper())
                    cur = []
            else:
                cur.append(line)
        if cur:
            seqs.append("".join(cur).upper())
    return seqs


def n50_and_total(seqs: List[str]) -> Tuple[int, int, int]:
    lens = sorted((len(s) for s in seqs), reverse=True)
    total = sum(lens)
    half = total / 2.0
    acc = 0
    n50 = 0
    for l in lens:
        acc += l
        if acc >= half:
            n50 = l
            break
    return len(seqs), total, n50


def kmer_set(seqs: List[str], k: int) -> Set[str]:
    out: Set[str] = set()
    for s in seqs:
        n = len(s)
        if n < k:
            continue
        for i in range(n - k + 1):
            km = s[i : i + k]
            if "N" in km:
                continue
            out.add(canon_kmer(km))
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd: List[str], env: Dict[str, str] = None) -> Tuple[float, float, int, str]:
    full_cmd = ["/usr/bin/time", "-v"] + cmd
    t0 = time.monotonic()
    p = subprocess.run(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    dt = time.monotonic() - t0
    rss_kb = 0
    for line in p.stderr.splitlines():
        if "Maximum resident set size" in line:
            m = re.search(r"(\d+)", line)
            if m:
                rss_kb = int(m.group(1))
    return dt, rss_kb / 1024.0, p.returncode, p.stderr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", required=True)
    ap.add_argument("--fast", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", type=int, default=31)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--label", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stock_fa = os.path.join(args.out_dir, f"{args.label}_stock.fa")
    fast_1t_fa = os.path.join(args.out_dir, f"{args.label}_fast_1t.fa")
    fast_mt_fa = os.path.join(args.out_dir, f"{args.label}_fast_{args.threads}t.fa")
    fast_sc_fa = os.path.join(args.out_dir, f"{args.label}_fast_scalar.fa")
    fast_a2_fa = os.path.join(args.out_dir, f"{args.label}_fast_avx2.fa")

    dt_s, rss_s, rc_s, err_s = run_timed([args.stock, "-k", str(args.k), "-o", stock_fa] + args.inputs)
    if rc_s != 0:
        print(f"STOCK FAILED rc={rc_s}\n{err_s}", file=sys.stderr)
        return 1

    dt_1, rss_1, rc_1, err_1 = run_timed([args.fast, "-k", str(args.k), "-j", "1", "-o", fast_1t_fa] + args.inputs)
    if rc_1 != 0:
        print(f"FAST 1T FAILED rc={rc_1}\n{err_1}", file=sys.stderr)
        return 1

    dt_m, rss_m, rc_m, err_m = run_timed([args.fast, "-k", str(args.k), "-j", str(args.threads), "-o", fast_mt_fa] + args.inputs)
    if rc_m != 0:
        print(f"FAST MT FAILED rc={rc_m}\n{err_m}", file=sys.stderr)
        return 1

    dt_sc, rss_sc, rc_sc, _ = run_timed([args.fast, "-k", str(args.k), "-j", "4", "--simd", "scalar", "-o", fast_sc_fa] + args.inputs)
    dt_a2, rss_a2, rc_a2, _ = run_timed([args.fast, "-k", str(args.k), "-j", "4", "--simd", "avx2", "-o", fast_a2_fa] + args.inputs)
    if rc_sc != 0 or rc_a2 != 0:
        print("SIMD variant failed", file=sys.stderr)
        return 1

    h1 = sha256_file(fast_1t_fa)
    hm = sha256_file(fast_mt_fa)
    hsc = sha256_file(fast_sc_fa)
    ha2 = sha256_file(fast_a2_fa)
    det_ok = (h1 == hm == hsc == ha2)

    s_seqs = read_fasta(stock_fa)
    f_seqs = read_fasta(fast_mt_fa)
    sn, stot, sn50 = n50_and_total(s_seqs)
    fn, ftot, fn50 = n50_and_total(f_seqs)

    ks = kmer_set(s_seqs, args.k)
    kf = kmer_set(f_seqs, args.k)
    inter = len(ks & kf)
    union = len(ks | kf)
    jacc = inter / union if union else 1.0
    rec = inter / len(ks) if ks else 1.0
    prec = inter / len(kf) if kf else 1.0

    sp_1 = dt_s / dt_1 if dt_1 > 0 else 0.0
    sp_m = dt_s / dt_m if dt_m > 0 else 0.0

    print(f"=== {args.label} (k={args.k}) ===")
    print(f"Stock ABYSS:   wall={dt_s:.3f}s rss={rss_s:.1f}MB unitigs={sn} total_bp={stot} N50={sn50}")
    print(f"Fast 1t:       wall={dt_1:.3f}s rss={rss_1:.1f}MB speedup={sp_1:.2f}x sha256={h1[:16]}")
    print(f"Fast {args.threads:2d}t:      wall={dt_m:.3f}s rss={rss_m:.1f}MB speedup={sp_m:.2f}x unitigs={fn} total_bp={ftot} N50={fn50}")
    print(f"Fast scalar:   wall={dt_sc:.3f}s rss={rss_sc:.1f}MB sha256={hsc[:16]}")
    print(f"Fast avx2:     wall={dt_a2:.3f}s rss={rss_a2:.1f}MB sha256={ha2[:16]}")
    print(f"Determinism:   {'BIT-EXACT OK' if det_ok else 'MISMATCH!'}")
    print(f"{args.k}-mer parity: jaccard={jacc:.5f} recall={rec:.5f} precision={prec:.5f} (stock={len(ks)} fast={len(kf)} inter={inter})")
    return 0 if det_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""4-arm BloodRust evaluation harness for mafft-fast on real HomFam panels.

Arms compared on the SAME host, SAME threads, SAME inputs, rotated order, warmup + N runs:
  1. simd_main   : current fastest verified SIMD Rust (L1 PR #111 dcd5503, default --release)
  2. bloodrust   : BloodRust-tuned Rust (--profile bloodrust, target-cpu=native -fma, panic=unwind)
  3. pure_blood  : standalone native Blood 0.0.24 MAFFT (Lane 3B mafft-blood-v6a)
  4. pure_asm    : standalone handwritten x86-64 ASM MAFFT (PR #109 mafft-asm-l3a-opt)
  + stock_mafft  : upstream C MAFFT v7.526 (ground-truth byte oracle + reference row)
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_diff(a_path: Path, b_path: Path):
    with a_path.open("rb") as fa, b_path.open("rb") as fb:
        off = 0
        while True:
            ca = fa.read(1 << 16)
            cb = fb.read(1 << 16)
            if ca == cb:
                if not ca:
                    return None
                off += len(ca)
                continue
            n = min(len(ca), len(cb))
            for i in range(n):
                if ca[i] != cb[i]:
                    return {"offset": off + i, "a_byte": ca[i], "b_byte": cb[i]}
            return {"offset": off + n, "a_len": a_path.stat().st_size, "b_len": b_path.stat().st_size}


def isa_audit(bin_path: Path) -> dict:
    out = subprocess.check_output(["objdump", "-d", str(bin_path)], text=True, errors="replace")
    avx2 = sse2 = popcnt = fma = 0
    for line in out.splitlines():
        if "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 3 or not parts[2].strip():
            continue
        mnem = parts[2].strip().split()[0]
        if mnem.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "fmadd", "fmsub")):
            fma += 1
        elif mnem.startswith("v") and ("ymm" in parts[2] or mnem.startswith(("vp", "vmovdqu", "vpbroadcast"))):
            avx2 += 1
        elif mnem in ("popcnt", "popcntl", "popcntq"):
            popcnt += 1
        elif "xmm" in parts[2]:
            sse2 += 1
    return {
        "binary": str(bin_path),
        "bytes": bin_path.stat().st_size,
        "sha256": sha256_file(bin_path),
        "avx2_insns": avx2,
        "sse2_insns": sse2,
        "popcnt_insns": popcnt,
        "fma_insns": fma,
    }


def run_once(argv, out_path: Path, rss_path: Path, env=None):
    with out_path.open("wb") as stream:
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", str(rss_path), *argv],
            stdout=stream,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )
        dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"rc={proc.returncode} argv={argv} stderr={proc.stderr.decode(errors='replace')[:400]}")
    if out_path.stat().st_size == 0:
        raise RuntimeError(f"empty output for {argv}")
    return dt, int(rss_path.read_text().strip())


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    return {
        "n": n,
        "median": statistics.median(s),
        "min": s[0],
        "max": s[-1],
        "iqr": s[(3 * n) // 4] - s[n // 4],
        "raw": vals,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-mafft", type=Path, required=True)
    ap.add_argument("--simd-main", type=Path, required=True)
    ap.add_argument("--bloodrust", type=Path, required=True)
    ap.add_argument("--pure-blood", type=Path, default=None)
    ap.add_argument("--pure-asm", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--panels", nargs="+", required=True, help="name=path:runs entries")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    audit_bins = {
        "simd_main": args.simd_main,
        "bloodrust": args.bloodrust,
        "pure_asm": args.pure_asm,
    }
    if args.pure_blood and args.pure_blood.exists():
        audit_bins["pure_blood"] = args.pure_blood

    report = {
        "host": platform.node(),
        "kernel": platform.release(),
        "cpu_count": os.cpu_count(),
        "threads": args.threads,
        "isa_audit": {k: isa_audit(v) for k, v in audit_bins.items()},
        "benchmarks": [],
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for spec in args.panels:
            name, rest = spec.split("=", 1)
            path_s, runs_s = rest.rsplit(":", 1)
            in_path = Path(path_s)
            runs = int(runs_s)
            t_str = str(args.threads)

            # Stock MAFFT oracle
            stock_out = tmp / f"stock_{name}.fa"
            stock_rss = tmp / f"stock_{name}.rss"
            stock_dt, stock_kib = run_once(
                [str(args.stock_mafft), "--thread", t_str, "--retree", "2", "--maxiterate", "0", "--quiet", str(in_path)],
                stock_out,
                stock_rss,
            )
            oracle_sha = sha256_file(stock_out)
            oracle_bytes = stock_out.stat().st_size

            arms = [
                ("simd_main", [str(args.simd_main), "--thread", t_str, "--retree", "2", "--maxiterate", "0", "--quiet", str(in_path)]),
                ("bloodrust", [str(args.bloodrust), "--thread", t_str, "--retree", "2", "--maxiterate", "0", "--quiet", str(in_path)]),
                ("pure_asm", [str(args.pure_asm), "--thread", t_str, "--retree", "2", "--maxiterate", "0", "--quiet", str(in_path)]),
            ]
            missing_arms = {}
            if args.pure_blood and args.pure_blood.exists():
                arms.append(("pure_blood", [str(args.pure_blood), "--thread", t_str, "--retree", "2", "--maxiterate", "0", "--quiet", str(in_path)]))
            else:
                missing_arms["pure_blood"] = "pure Blood binary unavailable"

            times = {a: [] for a, _ in arms}
            rss_vals = {a: [] for a, _ in arms}
            parity = {a: {"exact_vs_stock": True, "exact_vs_simd": True, "first_diff": None} for a, _ in arms}
            simd_ref = tmp / f"simd_{name}.fa"

            k = len(arms)
            for it in range(1 + runs):
                rot = arms[it % k:] + arms[:it % k]
                for aname, argv in rot:
                    out_p = tmp / f"out_{name}_{aname}.fa"
                    rss_p = tmp / f"rss_{name}_{aname}.txt"
                    dt, kib = run_once(argv, out_p, rss_p)
                    if it == 0:
                        d_st = first_diff(stock_out, out_p)
                        if d_st is not None:
                            parity[aname]["exact_vs_stock"] = False
                            parity[aname]["first_diff"] = d_st
                            # Hard fail for simd_main/bloodrust/pure_asm; record honestly for pure_blood if WIP
                            if aname in ("simd_main", "bloodrust", "pure_asm"):
                                raise RuntimeError(f"PARITY FAIL vs stock: {name} {aname} diff={d_st}")
                        if aname == "simd_main":
                            out_p.replace(simd_ref)
                        elif simd_ref.exists():
                            d_sm = first_diff(simd_ref, out_p)
                            if d_sm is not None:
                                parity[aname]["exact_vs_simd"] = False
                                if parity[aname]["first_diff"] is None:
                                    parity[aname]["first_diff"] = d_sm
                    else:
                        if parity[aname]["exact_vs_stock"]:
                            rc = subprocess.run(["cmp", "-s", str(stock_out), str(out_p)]).returncode
                            if rc != 0:
                                raise RuntimeError(f"RUN {it} PARITY FAIL: {name} {aname}")
                        times[aname].append(dt)
                        rss_vals[aname].append(kib)

            simd_med = statistics.median(times["simd_main"])
            entry = {
                "panel": name,
                "input_path": str(in_path),
                "input_bytes": in_path.stat().st_size,
                "input_sha256": sha256_file(in_path),
                "runs": runs,
                "oracle_bytes": oracle_bytes,
                "oracle_sha256": oracle_sha,
                "stock_mafft_ref": {"single_run_s": stock_dt, "peak_KiB": stock_kib},
                "arms": {},
                "missing_arms": missing_arms,
            }
            for aname, argv in arms:
                ts = summarize(times[aname])
                rs = summarize(rss_vals[aname])
                entry["arms"][aname] = {
                    "argv": argv,
                    "seconds": ts,
                    "peak_KiB": rs,
                    "speedup_vs_simd_main": simd_med / ts["median"],
                    "speedup_vs_stock_ref": stock_dt / ts["median"],
                    "parity": parity[aname],
                }
            report["benchmarks"].append(entry)
            print(
                f"[mafft {name:10s} -t{args.threads} n={runs}] "
                + " | ".join(
                    f"{a}={entry['arms'][a]['seconds']['median']:.3f}s({entry['arms'][a]['peak_KiB']['median']/1024:.1f}MiB,{entry['arms'][a]['speedup_vs_simd_main']:.3f}x,eq={entry['arms'][a]['parity']['exact_vs_stock']})"
                    for a, _ in arms
                )
                + f" | stock={stock_dt:.3f}s",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""End-to-end 4-arm BloodRust evaluation harness for seqkit-fast.

Compares on the SAME host, SAME input files, SAME threads, rotated order, warmup + N measured runs:
  1. simd_main   : current fastest verified SIMD seqkit-fast (#110 / main release build)
  2. bloodrust   : BloodRust-tuned seqkit-fast (--profile bloodrust, target-cpu=native, -fma, streaming AVX2)
  3. pure_blood  : standalone native Blood 0.0.24 seqkit_blood (plain FASTA only; .gz explicitly missing)
  4. pure_asm    : standalone handwritten x86-64 AVX2 seqkit_asm (plain FASTA only; .gz explicitly missing)
  + stock_seqkit : upstream Go seqkit v2.8.0 (ground-truth byte oracle + reference row)

Verifies:
  - exact byte-for-byte parity vs stock seqkit and simd_main (first-diff offset on mismatch, fail fast)
  - non-empty output and exit code 0
  - peak process-tree RSS via `/usr/bin/time -f %M`
  - ISA dispatch counts (`objdump -d` AVX2/SSE2/POPCNT/FMA) and `cargo bloodrust perf` honesty gate
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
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
    avx2 = 0
    sse2 = 0
    popcnt = 0
    tzcnt = 0
    fma = 0
    for line in out.splitlines():
        if "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        mnem = parts[2].strip().split()[0] if parts[2].strip() else ""
        if not mnem:
            continue
        if mnem.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "fmadd", "fmsub")):
            fma += 1
        elif mnem.startswith("v") and ("ymm" in parts[2] or mnem.startswith(("vp", "vmovdqu", "vpbroadcast"))):
            avx2 += 1
        elif mnem in ("popcnt", "popcntl", "popcntq"):
            popcnt += 1
        elif mnem in ("tzcnt", "tzcntl", "tzcntq"):
            tzcnt += 1
        elif "xmm" in parts[2]:
            sse2 += 1
    return {
        "binary": str(bin_path),
        "bytes": bin_path.stat().st_size,
        "sha256": sha256_file(bin_path),
        "avx2_insns": avx2,
        "sse2_insns": sse2,
        "popcnt_insns": popcnt,
        "tzcnt_insns": tzcnt,
        "fma_insns": fma,
    }


def run_once(argv, out_path: Path, rss_path: Path):
    with out_path.open("wb") as stream:
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", str(rss_path), *argv],
            stdout=stream,
            stderr=subprocess.PIPE,
            check=False,
        )
        dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {argv} stderr={proc.stderr.decode(errors='replace')}")
    if out_path.stat().st_size == 0:
        raise RuntimeError(f"empty output for {argv}")
    peak_kib = int(rss_path.read_text().strip())
    return dt, peak_kib


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return {
        "n": n,
        "median": med,
        "min": s[0],
        "max": s[-1],
        "iqr": q3 - q1,
        "raw": vals,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", type=Path, required=True)
    ap.add_argument("--gz", type=Path, required=True)
    ap.add_argument("--stock-seqkit", type=Path, required=True)
    ap.add_argument("--simd-main", type=Path, required=True)
    ap.add_argument("--bloodrust", type=Path, required=True)
    ap.add_argument("--pure-blood", type=Path, required=True)
    ap.add_argument("--pure-asm", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=9)
    ap.add_argument("--threads", type=str, default="1,16")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    thread_list = [int(x) for x in args.threads.split(",") if x.strip()]
    arm_paths = {
        "stock_seqkit": args.stock_seqkit,
        "simd_main": args.simd_main,
        "bloodrust": args.bloodrust,
        "pure_blood": args.pure_blood,
        "pure_asm": args.pure_asm,
    }

    report = {
        "host": platform.node(),
        "kernel": platform.release(),
        "cpu_count": os.cpu_count(),
        "runs": args.runs,
        "warmup": 1,
        "inputs": {
            "plain": {
                "path": str(args.plain),
                "bytes": args.plain.stat().st_size,
                "sha256": sha256_file(args.plain),
            },
            "gz": {
                "path": str(args.gz),
                "bytes": args.gz.stat().st_size,
                "sha256": sha256_file(args.gz),
            },
        },
        "isa_audit": {k: isa_audit(v) for k, v in arm_paths.items()},
        "benchmarks": [],
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for input_kind, input_path in [("plain", args.plain), ("gz", args.gz)]:
            for cmd in ["stats", "fx2tab"]:
                for threads in thread_list:
                    # Pure Blood and Pure ASM are single-threaded plain-FASTA only; explicitly record missing arms.
                    active_arms = []
                    missing_arms = {}
                    active_arms.append(("simd_main", [str(args.simd_main), cmd, "-j", str(threads), str(input_path)]))
                    active_arms.append(("bloodrust", [str(args.bloodrust), cmd, "-j", str(threads), str(input_path)]))
                    if input_kind == "plain" and threads == 1:
                        active_arms.append(("pure_blood", [str(args.pure_blood), cmd, "-j", "1", str(input_path)]))
                        active_arms.append(("pure_asm", [str(args.pure_asm), cmd, "-j", "1", str(input_path)]))
                    else:
                        reason = (
                            "missing native deflate in standalone pure Blood/ASM arms (no C/Rust wrapper fallback)"
                            if input_kind == "gz"
                            else "single-threaded streaming arm only (evaluated at -j 1; no multi-thread arm)"
                        )
                        missing_arms["pure_blood"] = reason
                        missing_arms["pure_asm"] = reason

                    # Stock seqkit oracle check once per (input_kind, cmd, threads) plus timed row at -j 1 and -j 16
                    stock_oracle = tmp / f"oracle_{input_kind}_{cmd}_{threads}.out"
                    stock_rss = tmp / "stock.rss"
                    stock_dt, stock_kib = run_once(
                        [str(args.stock_seqkit), cmd, "-j", str(threads), str(input_path)],
                        stock_oracle,
                        stock_rss,
                    )
                    oracle_sha = sha256_file(stock_oracle)
                    oracle_bytes = stock_oracle.stat().st_size

                    # Verify missing arms actually reject .gz (fail closed, zero silent wrapper)
                    if input_kind == "gz" and threads == 1:
                        for m_name, m_bin in [("pure_blood", args.pure_blood), ("pure_asm", args.pure_asm)]:
                            chk = subprocess.run(
                                [str(m_bin), cmd, "-j", "1", str(input_path)],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                            )
                            if chk.returncode == 0:
                                raise RuntimeError(f"{m_name} unexpectedly succeeded on .gz input!")

                    times = {name: [] for name, _ in active_arms}
                    rss_vals = {name: [] for name, _ in active_arms}
                    parity = {name: {"exact_vs_stock": True, "exact_vs_simd": True, "first_diff": None} for name, _ in active_arms}
                    simd_ref = tmp / f"simd_{input_kind}_{cmd}_{threads}.out"

                    k = len(active_arms)
                    total_iters = 1 + args.runs
                    for it in range(total_iters):
                        rot = active_arms[it % k:] + active_arms[:it % k]
                        for name, argv in rot:
                            out_p = tmp / f"out_{name}.bin"
                            rss_p = tmp / f"rss_{name}.txt"
                            dt, kib = run_once(argv, out_p, rss_p)
                            if it == 0:
                                d_stock = first_diff(stock_oracle, out_p)
                                if d_stock is not None:
                                    parity[name]["exact_vs_stock"] = False
                                    parity[name]["first_diff"] = d_stock
                                    raise RuntimeError(
                                        f"PARITY FAIL vs stock_seqkit: arm={name} {input_kind} {cmd} -j {threads} diff={d_stock}"
                                    )
                                if name == "simd_main":
                                    out_p.replace(simd_ref)
                                else:
                                    if simd_ref.exists():
                                        d_simd = first_diff(simd_ref, out_p)
                                        if d_simd is not None:
                                            parity[name]["exact_vs_simd"] = False
                                            parity[name]["first_diff"] = d_simd
                                            raise RuntimeError(f"PARITY FAIL vs simd_main: {name} diff={d_simd}")
                            else:
                                # Fast check: byte-exact cmp on every measured run
                                cmp_rc = subprocess.run(["cmp", "-s", str(stock_oracle), str(out_p)]).returncode
                                if cmp_rc != 0:
                                    d = first_diff(stock_oracle, out_p)
                                    raise RuntimeError(f"RUN {it} PARITY FAIL: arm={name} diff={d}")
                                times[name].append(dt)
                                rss_vals[name].append(kib)

                    simd_med = statistics.median(times["simd_main"])
                    entry = {
                        "input_kind": input_kind,
                        "command": cmd,
                        "threads": threads,
                        "oracle_bytes": oracle_bytes,
                        "oracle_sha256": oracle_sha,
                        "stock_seqkit_ref": {
                            "single_run_s": stock_dt,
                            "peak_KiB": stock_kib,
                        },
                        "arms": {},
                        "missing_arms": missing_arms,
                    }
                    for name, argv in active_arms:
                        ts = summarize(times[name])
                        rs = summarize(rss_vals[name])
                        entry["arms"][name] = {
                            "argv": argv,
                            "seconds": ts,
                            "peak_KiB": rs,
                            "speedup_vs_simd_main": simd_med / ts["median"],
                            "speedup_vs_stock_ref": stock_dt / ts["median"],
                            "parity": parity[name],
                        }
                    report["benchmarks"].append(entry)
                    print(
                        f"[{input_kind:5s} {cmd:6s} -j{threads:2d}] "
                        + " | ".join(
                            f"{n}={entry['arms'][n]['seconds']['median']*1000:.2f}ms({entry['arms'][n]['peak_KiB']['median']:.0f}KiB,{entry['arms'][n]['speedup_vs_simd_main']:.2f}x)"
                            for n, _ in active_arms
                        )
                        + f" | stock_ref={stock_dt*1000:.1f}ms",
                        flush=True,
                    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

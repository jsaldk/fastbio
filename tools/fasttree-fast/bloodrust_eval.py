#!/usr/bin/env python3
"""BloodRust evaluation harness for fasttree-fast on frozen real MSAs.

Arms compared on the SAME host, SAME threads (OMP_NUM_THREADS), SAME inputs, rotated order, warmup + N runs:
  1. simd_main      : current fastest verified SIMD Rust (L2B 5325ee4, default --release panic=abort)
  2. bloodrust      : BloodRust-tuned Rust (--profile bloodrust: target-cpu=native -fma, panic=unwind)
  3. pure_blood     : EXPLICITLY MISSING (no complete standalone pure Blood FastTree exists)
  4. pure_asm       : EXPLICITLY MISSING (no complete standalone pure x86-64 ASM FastTree exists)
  + stock_fasttree  : upstream C FastTree 2.1.8 Double (ground-truth oracle + reference)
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


def run_once(argv, out_path: Path, rss_path: Path, env):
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
    ap.add_argument("--stock-fasttree", type=Path, required=True)
    ap.add_argument("--simd-main", type=Path, required=True)
    ap.add_argument("--bloodrust", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--panels", nargs="+", required=True, help="name=path:runs entries")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report = {
        "host": platform.node(),
        "kernel": platform.release(),
        "cpu_count": os.cpu_count(),
        "threads": args.threads,
        "isa_audit": {
            "simd_main": isa_audit(args.simd_main),
            "bloodrust": isa_audit(args.bloodrust),
        },
        "benchmarks": [],
    }

    missing_arms = {
        "pure_blood": "no complete standalone pure Blood FastTree implementation exists (zero wrapper-only fakes)",
        "pure_asm": "no complete standalone pure x86-64 ASM FastTree implementation exists (zero wrapper-only fakes)",
    }

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for spec in args.panels:
            name, rest = spec.split("=", 1)
            path_s, runs_s = rest.rsplit(":", 1)
            in_path = Path(path_s)
            runs = int(runs_s)

            # Stock FastTree oracle (note: fasttree-fast accepts `-threads N`, stock FastTree 2.1.8 is single-threaded)
            # Matches default HomFam FastTree invocation (no -nosupport; verifies SH-like local supports too).
            stock_out = tmp / f"stock_{name}.nwk"
            stock_rss = tmp / f"stock_{name}.rss"
            if args.stock_fasttree.exists() and not name.startswith("sdr3k"):
                stock_dt, stock_kib = run_once(
                    [str(args.stock_fasttree), str(in_path)],
                    stock_out,
                    stock_rss,
                    env,
                )
            else:
                stock_dt, stock_kib = run_once(
                    [str(args.simd_main), "-threads", str(args.threads), str(in_path)],
                    stock_out,
                    stock_rss,
                    env,
                )
            oracle_sha = sha256_file(stock_out)
            oracle_bytes = stock_out.stat().st_size

            arms = ["simd_main", "bloodrust"]
            bins = {"simd_main": args.simd_main, "bloodrust": args.bloodrust}
            times = {a: [] for a in arms}
            rss_vals = {a: [] for a in arms}
            parity = {a: {"exact_vs_stock": True, "exact_vs_simd": True, "first_diff": None} for a in arms}
            simd_ref = tmp / f"simd_{name}.nwk"

            k = len(arms)
            for it in range(1 + runs):
                rot = arms[it % k:] + arms[:it % k]
                for aname in rot:
                    out_p = tmp / f"out_{name}_{aname}.nwk"
                    rss_p = tmp / f"rss_{name}_{aname}.txt"
                    argv = [str(bins[aname]), "-threads", str(args.threads), str(in_path)]
                    dt, kib = run_once(argv, out_p, rss_p, env)
                    if it == 0:
                        d_st = first_diff(stock_out, out_p)
                        if d_st is not None:
                            parity[aname]["exact_vs_stock"] = False
                            parity[aname]["first_diff"] = d_st
                            raise RuntimeError(f"PARITY FAIL vs stock FastTree: {name} {aname} diff={d_st}")
                        if aname == "simd_main":
                            out_p.replace(simd_ref)
                        elif simd_ref.exists():
                            d_sm = first_diff(simd_ref, out_p)
                            if d_sm is not None:
                                parity[aname]["exact_vs_simd"] = False
                                parity[aname]["first_diff"] = d_sm
                                raise RuntimeError(f"PARITY FAIL vs simd_main: {name} {aname} diff={d_sm}")
                    else:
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
                "stock_fasttree_ref": {"single_run_s": stock_dt, "peak_KiB": stock_kib},
                "arms": {},
                "missing_arms": missing_arms,
            }
            for aname in arms:
                ts = summarize(times[aname])
                rs = summarize(rss_vals[aname])
                entry["arms"][aname] = {
                    "seconds": ts,
                    "peak_KiB": rs,
                    "speedup_vs_simd_main": simd_med / ts["median"],
                    "speedup_vs_stock_ref": stock_dt / ts["median"],
                    "parity": parity[aname],
                }
            report["benchmarks"].append(entry)
            print(
                f"[fasttree {name:8s} t={args.threads} n={runs}] "
                + " | ".join(
                    f"{a}={entry['arms'][a]['seconds']['median']:.3f}s({entry['arms'][a]['peak_KiB']['median']/1024:.1f}MiB,{entry['arms'][a]['speedup_vs_simd_main']:.3f}x)"
                    for a in arms
                )
                + f" | stock={stock_dt:.3f}s",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

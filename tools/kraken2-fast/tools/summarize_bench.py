#!/usr/bin/env python3
"""Summarise scripts/bench.sh logs into Markdown rows (median of the reps).

Usage: summarize_bench.py LABEL=bench.txt [LABEL=bench.txt ...]
LABEL names the machine (e.g. "gpu-node"); the DB name comes from the log.
Prints one row per (log, threads, input, kraken2-fast device) with end-to-end
wall time, classification time, throughput, RAM and VRAM before -> after, and
whether every run's output hash matched upstream's.
"""
import re
import statistics
import sys

HDR = re.compile(r"^# bench host=(\S+) threads=(\d+) db=(\S+) reads=(.*) \S+$")
ROW = re.compile(
    r"^(\S+)\s+rep=\d+ wall=([\d.]+)s classify=([\d.NA]+)s rss=(\d+)KB vram=(\S+)MiB out_sha=(\S+)$"
)
SEQ = re.compile(r"^# sequences=(\d+)$")


def blocks(path):
    cur = None
    for line in open(path):
        line = line.rstrip("\n")
        m = HDR.match(line)
        if m:
            db = m[3].rstrip("/").rsplit("/", 1)[-1]
            cur = {"host": m[1], "threads": int(m[2]), "db": db, "pe": len(m[4].split()) == 2, "runs": {}, "n": 0}
            continue
        if cur is None:
            continue
        m = ROW.match(line)
        if m:
            cur["runs"].setdefault(m[1], []).append(
                (float(m[2]), None if m[3] == "NA" else float(m[3]), int(m[4]), m[5], m[6])
            )
            continue
        m = SEQ.match(line)
        if m:
            cur["n"] = int(m[1])
            yield cur
            cur = None


def med(xs):
    return statistics.median(xs)


def main():
    print("| DB | machine | input | threads | mode | wall before -> after | speedup | classify before -> after | "
          "throughput after | RAM before -> after | VRAM | output identical |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        for b in blocks(path):
            up = b["runs"].get("upstream")
            if not up:
                continue
            ref = {r[4] for r in up}
            for dev in ("fast_cuda", "fast_cpu"):
                runs = b["runs"].get(dev)
                if not runs:
                    continue
                uw, fw = med([r[0] for r in up]), med([r[0] for r in runs])
                uc, fc = med([r[1] for r in up]), med([r[1] for r in runs])
                ur, fr = max(r[2] for r in up) / 1e6, max(r[2] for r in runs) / 1e6
                vr = [int(r[3]) for r in runs if r[3] != "NA"]
                same = len(ref) == 1 and {r[4] for r in runs} == ref
                unit = "pairs" if b["pe"] else "reads"
                print(
                    f"| {b['db']} | {label} | {'PE' if b['pe'] else 'SE'} {b['n'] / 1e6:g}M {unit} | {b['threads']} | "
                    f"{'GPU' if dev == 'fast_cuda' else 'CPU'} | {uw:.2f}s -> {fw:.2f}s | **{uw / fw:.1f}x** | "
                    f"{uc:.2f}s -> {fc:.2f}s ({uc / fc:.1f}x) | {b['n'] / fc / 1e6:.2f}M {unit}/s | "
                    f"{ur:.2f} GB -> {fr:.2f} GB | {(str(max(vr)) + ' MiB') if vr else '-'} | "
                    f"{'yes' if same else 'NO'} |"
                )


if __name__ == "__main__":
    main()

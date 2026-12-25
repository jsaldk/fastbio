#!/usr/bin/env python3
"""Reproducible synthetic HiFi/ONT benchmark & exactness verifier for long-read-asm-fast."""
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

BIN = sys.argv[1] if len(sys.argv) > 1 else "target/release/long-read-asm-fast"
WORK = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp(prefix="long_read_asm_bench_")
os.makedirs(WORK, exist_ok=True)


def make_genome(n, seed):
    rng = random.Random(seed)
    bases = "ACGT"
    return "".join(bases[rng.randrange(4)] for _ in range(n))


def mutate_seq(seq, err_rate, rng, hp_jitter=False):
    out = []
    bases = "ACGT"
    for b in seq:
        if rng.random() < err_rate:
            r = rng.random()
            if r < 0.7:
                out.append(bases[rng.randrange(4)])
            elif r < 0.85:
                out.append(b)
                out.append(b if hp_jitter else bases[rng.randrange(4)])
            else:
                continue
        else:
            out.append(b)
    return "".join(out)


def write_fixture(path, genome, n_reads, min_len, max_len, q_lo, q_hi, err_rate, seed, hp_jitter=False):
    rng = random.Random(seed)
    glen = len(genome)
    lengths = []
    total_bases = 0
    with open(path, "w") as f:
        for i in range(n_reads):
            rlen = rng.randint(min_len, max_len)
            start = rng.randrange(0, glen - rlen)
            raw = genome[start : start + rlen]
            seq = mutate_seq(raw, err_rate, rng, hp_jitter=hp_jitter)
            q_char = chr(33 + rng.randint(q_lo, q_hi))
            qual = q_char * len(seq)
            f.write(f"@read_{i}\n{seq}\n+\n{qual}\n")
            lengths.append(len(seq))
            total_bases += len(seq)
    lengths.sort(reverse=True)

    def nxx(pct):
        thr = (total_bases * pct + 99) // 100
        cum = 0
        for idx, length in enumerate(lengths, 1):
            cum += length
            if cum >= thr:
                return length, idx
        return lengths[-1], len(lengths)

    n50, l50 = nxx(50)
    n90, l90 = nxx(90)
    return {
        "reads": n_reads,
        "bases": total_bases,
        "n50": n50,
        "l50": l50,
        "n90": n90,
        "l90": l90,
    }


def normalize_threads(payload, threads_used):
    return payload.replace(f'"threads_used": {threads_used},', '"threads_used": X,')


def run_bench(fq_path, k, w, threads, repeats=3):
    times = []
    payloads = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        p = subprocess.run(
            [BIN, "profile", "--json", "-k", str(k), "-w", str(w), "-t", str(threads), fq_path],
            capture_output=True,
            text=True,
            check=True,
        )
        t1 = time.perf_counter()
        times.append(t1 - t0)
        payloads.append(p.stdout)
    data = json.loads(payloads[0])
    norm = normalize_threads(payloads[0], data["threads_used"])
    for pl in payloads[1:]:
        assert norm == normalize_threads(pl, data["threads_used"]), "non-deterministic repeat"
    return (
        statistics.median(times),
        min(times),
        max(times),
        data,
        hashlib.sha256(norm.encode()).hexdigest(),
    )


def main():
    genome = make_genome(500_000, 2026)
    fixtures = [
        ("HiFi", os.path.join(WORK, "hifi.fq"), 5000, 3500, 4500, 30, 35, 0.002, 101, False, 15, 10),
        ("ONT", os.path.join(WORK, "ont.fq"), 5000, 3000, 5000, 12, 18, 0.030, 202, True, 15, 10),
    ]
    load = open("/proc/loadavg").read().strip()
    print(f"HOST={os.uname().nodename} LOAD={load}")
    for name, path, nr, lo, hi, qlo, qhi, err, seed, hp, k, w in fixtures:
        ref = write_fixture(path, genome, nr, lo, hi, qlo, qhi, err, seed, hp)
        mbp = ref["bases"] / 1e6
        hashes = {}
        print(
            f"\n=== {name}: {nr} reads, {mbp:.2f} Mbp, "
            f"ref N50={ref['n50']} (L50={ref['l50']}) N90={ref['n90']} (L90={ref['l90']}) ==="
        )
        print(
            f"{'Threads':>7}  {'Median(s)':>9}  {'Range(s)':>13}  {'Mbp/s':>7}  "
            f"{'N50/N90':>10}  {'PeakCov':>7}  {'EstGenBp':>9}  {'Edges':>7}  {'SHA12':>12}"
        )
        for t in [1, 8, 16]:
            med, mn, mx, d, sha = run_bench(path, k, w, t, repeats=3)
            hashes[t] = sha
            assert d["reads"]["n50"] == ref["n50"] and d["reads"]["l50"] == ref["l50"], "N50/L50 mismatch"
            assert d["reads"]["n90"] == ref["n90"] and d["reads"]["l90"] == ref["l90"], "N90/L90 mismatch"
            pair = f"{d['reads']['n50']}/{d['reads']['n90']}"
            print(
                f"{t:>7}  {med:>9.4f}  {mn:.4f}-{mx:.4f}  {mbp / med:>7.1f}  "
                f"{pair:>10}  {d['hpc_sketch']['peak_coverage']:>7}  "
                f"{d['hpc_sketch']['est_genome_size_bp']:>9}  {d['overlap_graph_qc']['edges']:>7}  {sha[:12]:>12}"
            )
        assert hashes[1] == hashes[8] == hashes[16], f"determinism mismatch: {hashes}"
        print(
            f"parity_and_determinism=EXACT (1t==8t==16t SHA256={hashes[1][:12]}..., "
            f"N50/N90/L50/L90 exact)"
        )

    if os.path.exists("/usr/bin/time"):
        for t in [1, 8, 16]:
            r = subprocess.run(
                [
                    "/usr/bin/time",
                    "-f",
                    "max_rss_kb=%M",
                    BIN,
                    "profile",
                    "--json",
                    "-k",
                    "15",
                    "-w",
                    "10",
                    "-t",
                    str(t),
                    fixtures[0][1],
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"HiFi t={t} {r.stderr.strip()}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Head-to-head parity harness: EMBOSS needle/water vs emboss-align-fast.

Generates protein / DNA / edge-case inputs (public UniRef50 pool + seeded
synthetic mutants), runs both tools with many parameter sets and output
formats, and compares the reports byte for byte except the Rundate line.

usage: parity.py --fast BIN_DIR --emboss EMBOSS_BIN_DIR --pool pool.fasta
                 --work DIR [--cases N] [--jobs J] [--env K=V ...]
"""
import argparse
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

AA = "ACDEFGHIKLMNPQRSTVWY"
NT = "ACGT"


def read_pool(path):
    seqs, name, buf = [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    seqs.append((name, "".join(buf)))
                name, buf = line[1:], []
            else:
                buf.append(line)
    if name is not None:
        seqs.append((name, "".join(buf)))
    return seqs


def mutate(rng, s, alphabet, sub=0.25, indel=0.04):
    out = []
    for c in s:
        r = rng.random()
        if r < indel / 2:
            continue
        if r < indel:
            out.append(c)
            out.extend(rng.choice(alphabet) for _ in range(rng.randint(1, 6)))
            continue
        out.append(rng.choice(alphabet) if rng.random() < sub else c)
    return "".join(out) or alphabet[0]


def write_fasta(path, recs):
    with open(path, "w") as fh:
        for n, s in recs:
            fh.write(">%s\n" % n)
            for i in range(0, len(s), 60):
                fh.write(s[i:i + 60] + "\n")


PARAMS_PROT = [
    ["-gapopen=9", "-gapextend=2", "-nobrief"],  # production pipeline flags
    ["-gapopen", "10", "-gapextend", "0.5"],  # EMBOSS defaults
    ["-gapopen", "10", "-gapextend", "0.5", "-endweight"],
    ["-gapopen", "5", "-gapextend", "1", "-endweight", "-endopen", "3", "-endextend", "0.25", "-nobrief"],
    ["-gapopen", "1", "-gapextend", "0"],
    ["-gapopen", "0", "-gapextend", "0", "-nobrief"],
    ["-gapopen", "100", "-gapextend", "10"],
    ["-gapopen", "12.5", "-gapextend", "0.75", "-datafile", "EBLOSUM45"],
    ["-gapopen", "14", "-gapextend", "4", "-datafile", "EPAM250", "-nobrief"],
    ["-gapopen", "10.3", "-gapextend", "0.3"],  # non-dyadic: reference float path
    ["-gapopen", "8", "-gapextend", "2", "-aformat3", "pair"],
    ["-gapopen", "8", "-gapextend", "2", "-aformat3", "markx0", "-nobrief"],
    ["-gapopen", "10", "-gapextend", "0.5", "-awidth3", "60"],
]
PARAMS_DNA = [
    ["-gapopen", "10", "-gapextend", "0.5"],
    ["-gapopen", "16", "-gapextend", "4", "-nobrief", "-endweight"],
    ["-gapopen", "3", "-gapextend", "1", "-datafile", "EDNASIMPLE"],
    ["-gapopen", "10", "-gapextend", "0.5", "-aformat", "markx0"],
]


MAX_B = 12


def make_case(rng, pool, k, work):
    d = os.path.join(work, "case%05d" % k)
    os.makedirs(d, exist_ok=True)
    kind = rng.random()
    if kind < 0.55:  # protein 1-vs-N from the pool + mutants
        an, a = rng.choice(pool)
        bs = []
        for j in range(rng.randint(1, MAX_B)):
            r = rng.random()
            if r < 0.4:
                bs.append(rng.choice(pool))
            elif r < 0.9:
                bs.append(("mut%d_%d %s" % (k, j, "mutant"), mutate(rng, a, AA, sub=rng.uniform(0.05, 0.6),
                                                                     indel=rng.uniform(0.0, 0.1))))
            else:
                sub = a[rng.randint(0, max(0, len(a) - 30)):]
                bs.append(("frag%d_%d" % (k, j), mutate(rng, sub[: rng.randint(5, 80)], AA, sub=0.2)))
        params = rng.choice(PARAMS_PROT)
        aseqs = [(an, a)]
        flags = ["-sprotein"] if rng.random() < 0.5 else []
    elif kind < 0.75:  # DNA
        L = rng.randint(5, 900)
        a = "".join(rng.choice(NT) for _ in range(L))
        bs = [("dna%d_%d" % (k, j), mutate(rng, a, NT, sub=rng.uniform(0.0, 0.5), indel=rng.uniform(0, 0.12)))
              for j in range(rng.randint(1, max(8, MAX_B * 2 // 3)))]
        bs.append(("rnd%d" % k, "".join(rng.choice(NT) for _ in range(rng.randint(1, 300)))))
        aseqs = [("dnaq%d" % k, a)]
        params = rng.choice(PARAMS_DNA)
        flags = []
    else:  # edge cases: tiny / identical / odd residues / odd names
        names = ["sp|P%05d|TEST_%d desc" % (k, k), "x|y", "UNIPROT:Q%05d" % k, "gi|%d|ref|NP_%06d.1| p" % (k, k),
                 "pdb|1ABC|B chain", "lcl|local%d" % k, "plain%d some description" % k]
        a = "".join(rng.choice(AA + "XBZUOJ*") for _ in range(rng.randint(1, 40)))
        if rng.random() < 0.3:
            a = a.lower()
        bs = []
        for j in range(rng.randint(1, max(10, MAX_B))):
            r = rng.random()
            if r < 0.3:
                s = a
            elif r < 0.6:
                s = "".join(rng.choice(AA + "X*") for _ in range(rng.randint(1, 6)))
            else:
                s = mutate(rng, a, AA + "x", sub=0.3)
            bs.append((rng.choice(names) if j == 0 else "edge%d_%d" % (k, j), s))
        aseqs = [(rng.choice(names), a)]
        params = rng.choice(PARAMS_PROT[:9])
        flags = ["-sprotein"]
    write_fasta(os.path.join(d, "a.fa"), aseqs)
    write_fasta(os.path.join(d, "b.fa"), bs)
    return d, flags, params


def run_case(args, d, flags, params, prog):
    res = {}
    for tag, bindir in (("ref", args.emboss), ("new", args.fast)):
        outdir = os.path.join(d, prog + "_" + tag)
        os.makedirs(outdir, exist_ok=True)
        cmd = [os.path.join(bindir, prog)] + flags + ["a.fa"] + flags + ["b.fa"] + params + ["-outfile", "out.txt", "-auto"]
        cmd = [c.replace("a.fa", os.path.join("..", "a.fa")).replace("b.fa", os.path.join("..", "b.fa")) for c in cmd]
        if tag == "new":
            cmd += args.extra
        env = dict(os.environ)
        if tag == "new":
            env.update(dict(kv.split("=", 1) for kv in args.env))
        p = subprocess.run(cmd, cwd=outdir, env=env, capture_output=True, text=True)
        txt = ""
        if os.path.exists(os.path.join(outdir, "out.txt")):
            with open(os.path.join(outdir, "out.txt")) as fh:
                txt = "".join(l for l in fh if not l.startswith("# Rundate:"))
        res[tag] = (p.returncode, txt, p.stderr)
    same = res["ref"][0] == res["new"][0] and res["ref"][1] == res["new"][1]
    return same, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", required=True)
    ap.add_argument("--emboss", default="/usr/bin")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--max-b", type=int, default=12, help="max B sequences per case (>32 exercises 16-bit AVX-512 batches)")
    ap.add_argument("--extra", action="append", default=[], help="extra argument for the new binary (repeatable), e.g. --extra=--device --extra=cuda")
    args = ap.parse_args()
    global MAX_B
    MAX_B = args.max_b
    rng = random.Random(args.seed)
    pool = [(n, s) for n, s in read_pool(args.pool) if len(s) <= 1200]
    cases = [make_case(rng, pool, k, args.work) for k in range(args.cases)]
    jobs = [(c, prog) for c in cases for prog in ("needle", "water")]
    fails = []
    pairs = 0
    with ThreadPoolExecutor(args.jobs) as ex:
        for (case, prog), (same, res) in zip(jobs, ex.map(lambda j: run_case(args, *j[0], j[1]), jobs)):
            pairs += res["ref"][1].count("# Aligned_sequences")
            if not same:
                fails.append((case[0], prog, " ".join(case[2]), res["ref"][0], res["new"][0]))
    total = len(jobs)
    print("runs: %d  alignments: %d  identical: %d  mismatched: %d" % (total, pairs, total - len(fails), len(fails)))
    for f in fails[:30]:
        print("MISMATCH", *f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

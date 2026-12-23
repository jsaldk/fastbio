#!/usr/bin/env python3
"""Build a small HH-suite ffindex test database from a public a3m ffindex.

Usage: make_test_db.py <src_a3m.ffdata> <src_a3m.ffindex> <out_dir> <name> <n_entries> <hhsuite_bin_dir> [max_seqs] [jobs]

Picks every k-th entry (deterministic), optionally keeps only the first
max_seqs sequences of each MSA, and writes <name>_a3m, <name>_hhm and
<name>_cs219 ffindex databases using the upstream HH-suite tools.
"""
import concurrent.futures
import os
import subprocess
import sys


def main():
    src_data, src_index, out_dir, name, n, bindir = sys.argv[1:7]
    max_seqs = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    jobs = int(sys.argv[8]) if len(sys.argv) > 8 else 1
    n = int(n)
    lines = open(src_index).read().splitlines()
    step = max(1, len(lines) // n)
    picked = lines[::step][:n]
    os.makedirs(out_dir, exist_ok=True)
    a3m_dir = os.path.join(out_dir, name + "_a3m_files")
    os.makedirs(a3m_dir, exist_ok=True)
    with open(src_data, "rb") as fh:
        for line in picked:
            key, off, ln = line.split("\t")
            fh.seek(int(off))
            raw = fh.read(int(ln)).rstrip(b"\0")
            if max_seqs:
                out, nseq = [], 0
                for rec in raw.split(b"\n>"):
                    nseq += 1
                    if nseq > max_seqs:
                        break
                    out.append(rec)
                raw = b"\n>".join(out).rstrip(b"\n") + b"\n"
            with open(os.path.join(a3m_dir, key), "wb") as o:
                o.write(raw)
    base = os.path.join(out_dir, name)
    for ext in ("a3m", "hhm", "cs219"):
        for suf in (".ffdata", ".ffindex"):
            p = f"{base}_{ext}{suf}"
            if os.path.exists(p):
                os.remove(p)
    b = lambda t: os.path.join(bindir, "bin", t)
    subprocess.check_call([b("ffindex_build"), "-s", base + "_a3m.ffdata", base + "_a3m.ffindex", a3m_dir])
    if jobs <= 1:
        subprocess.check_call([b("ffindex_apply"), base + "_a3m.ffdata", base + "_a3m.ffindex",
                               "-d", base + "_hhm.ffdata", "-i", base + "_hhm.ffindex", "--",
                               b("hhmake"), "-v", "0", "-i", "stdin", "-o", "stdout"])
    else:
        # one hhmake per MSA on `jobs` processes, then pack the .hhm files like ffindex_build -s
        hhm_dir = os.path.join(out_dir, name + "_hhm_files")
        os.makedirs(hhm_dir, exist_ok=True)
        keys = sorted(os.listdir(a3m_dir))

        def make(key):
            subprocess.check_call([b("hhmake"), "-v", "0", "-i", os.path.join(a3m_dir, key),
                                   "-o", os.path.join(hhm_dir, key)])

        with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
            list(ex.map(make, keys))
        subprocess.check_call([b("ffindex_build"), "-s", base + "_hhm.ffdata", base + "_hhm.ffindex", hhm_dir])
    # ffindex lookups bsearch with strcmp: sort bytewise (C locale), not by the user's locale
    subprocess.check_call(["sort", "-t", "\t", "-k1,1", "-o", base + "_hhm.ffindex", base + "_hhm.ffindex"],
                          env=dict(os.environ, LC_ALL="C"))
    env = dict(os.environ, OMP_NUM_THREADS="8")
    subprocess.check_call([b("cstranslate"), "-A", os.path.join(bindir, "data", "cs219.lib"),
                           "-D", os.path.join(bindir, "data", "context_data.lib"),
                           "-x", "0.3", "-c", "4", "-f", "-i", base + "_a3m", "-o", base + "_cs219",
                           "-I", "a3m", "-b"], env=env)
    print("built", base, len(picked), "entries")


if __name__ == "__main__":
    main()

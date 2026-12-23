"""Fresh-process differential check for easy-linclust."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

MODULE = "easy-linclust"
FLAG = "FASTBIO_LINCLUST_BUCKETS"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fixture(path, count):
    rng = random.Random(261223)
    with path.open("w") as out:
        for i in range(count):
            if i % 4 == 0:
                base = rng.choices("ACDEFGHIKLMNPQRSTVWY", k=420+i%71)
            seq = base.copy()
            for _ in range((i%4)*8):
                seq[rng.randrange(len(seq))] = "G"
            print(f">id{i} record {i}\n{''.join(seq)}", file=out)


def replay(binary, threads, pairs, proteins, root):
    env = {k:v for k,v in os.environ.items() if not k.startswith("FASTBIO_")}
    def run(args, active=False):
        start = time.monotonic()
        subprocess.run([binary, *map(str,args), "--threads",str(threads)],
                       check=True, env={**env, FLAG: str(int(active))},
                       stdout=subprocess.DEVNULL)
        return time.monotonic()-start

    f,q,db,hits = (root/name for name in ["targets.fa","queries.fa","DB","hits"])
    fixture(f,proteins)
    fixture(q,16)
    if MODULE in ("search", "convertalis"):
        run(["createdb", f, db])
    if MODULE == "convertalis":
        run(["search", db, db, hits, root/"setup", "--prefilter-mode",2, "--device","cpu"])
    walls = [[],[]]
    expected = None
    for i in range(pairs):
        for active in (i%2, 1-i%2):
            work = root/f"run-{i}-{active}"
            work.mkdir()
            out,tmp = work/"out",work/"tmp"
            if MODULE in ("easy-cluster","easy-linclust"):
                args = [f,out,tmp,"--device","cpu"]
            elif MODULE == "search":
                args = [db,db,out,tmp,"--prefilter-mode",2,"--device","cpu"]
            elif MODULE == "easy-search":
                args = [q,f,out,tmp,"--prefilter-mode",2,"--device","cpu"]
            elif MODULE == "convertalis":
                args = [db,db,hits,out]
            else:
                args = [f,out]
            walls[active].append(run([MODULE,*args],active))
            outputs = {p.name:digest(p) for p in work.glob("out*") if p.is_file()}
            required = {
                "createdb":{"out","out.index","out.dbtype","out.lookup","out.source","out_h","out_h.index","out_h.dbtype"},
                "search":{"out","out.index","out.dbtype"},
                "easy-search":{"out"}, "convertalis":{"out"}
            }.get(MODULE,{"out_cluster.tsv","out_all_seqs.fasta","out_rep_seq.fasta"})
            if not required.issubset(outputs) or any((work/n).stat().st_size==0 for n in required):
                raise ValueError(f"missing or empty outputs for {MODULE}")
            if expected is not None and outputs != expected:
                raise ValueError(f"{MODULE} output changed")
            expected = outputs
    return dict(binary_sha256=digest(binary), module=MODULE, threads=threads, inputs=digest(f),
                wall_seconds=walls, speedup=statistics.median(walls[0])/statistics.median(walls[1]),
                output_sha256=expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--pairs", type=int, default=3)
    p.add_argument("--proteins", type=int, default=128)
    a = p.parse_args()
    if min(a.threads,a.pairs,a.proteins)<1:
        p.error("positive counts required")
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(replay(a.binary.resolve(),a.threads,a.pairs,a.proteins,Path(d)),indent=2))

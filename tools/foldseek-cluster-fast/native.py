"""Fresh-process check of pinned stock and pilot builds, using local data."""
from pathlib import Path
import tempfile
import argparse
import subprocess
import hashlib
import time
import statistics
import json

TASK = "foldseek-cluster"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def replay(a):
    if a.base.samefile(a.pilot) or digest(a.base)==digest(a.pilot):
        raise ValueError("use distinct builds")
    if min(a.threads, a.pairs)<1:
        raise ValueError("positive counts required")
    inputs = [p.resolve(strict=True) for p in a.structures]
    times=[[],[]]
    reference=None
    for i in range(a.pairs):
        for arm in (i%2,1-i%2):
            with tempfile.TemporaryDirectory() as d:
                out=Path(d)/"out"
                tmp=Path(d)/"tmp"
                if TASK=="foldmason":
                    args=["easy-msa",*inputs,out,tmp]
                elif TASK=="foldseek-cluster":
                    args=["easy-cluster",*inputs,out,tmp,"-c","0.9"]
                else:
                    if len(inputs)!=2:
                        raise ValueError("provide query and target directories")
                    args=["easy-search",*inputs,out,tmp,"-c","0.8"]
                executable=[a.base,a.pilot][arm].resolve(strict=True)
                start=time.monotonic()
                subprocess.run([executable,*args,"--threads",str(a.threads),*a.extra],
                               check=True,stdout=subprocess.DEVNULL)
                times[arm].append(time.monotonic()-start)
                files={p.name:digest(p) for p in Path(d).glob("out*") if p.is_file() and p.stat().st_size}
                if TASK=="foldmason":
                    good={"out_aa.fa","out_3di.fa"} <= files.keys()
                elif TASK=="foldseek-cluster":
                    good=len(files)>=3 and any(n.endswith(".tsv") for n in files)
                else:
                    good="out" in files
                if not good or (reference is not None and files!=reference):
                    raise ValueError(f"{TASK} incomplete or changed outputs")
                reference=files
    return dict(tool=TASK, builds=[digest(a.base),digest(a.pilot)], seconds=times,
                ratio=statistics.median(times[0])/statistics.median(times[1]),
                threads=a.threads,extra=a.extra,outputs=reference)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("pilot",type=Path)
    p.add_argument("structures",type=Path,nargs="+")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--pairs",type=int,default=5)
    p.add_argument("--extra",nargs=argparse.REMAINDER,default=[])
    print(json.dumps(replay(p.parse_args()),indent=2))

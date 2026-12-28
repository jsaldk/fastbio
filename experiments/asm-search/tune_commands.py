"""Twenty end-to-end trials with separate parity gates for both references."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess as sp
from bench import allocation, sha
from contextlib import redirect_stdout
from bench_align import compare
from tune20 import HERE, PLANS, order, record


def build(kind, dst, knob, plan, binaries, *, stock=False, features=(), splits=None):
    size, refill, batch = PLANS[plan]
    flags = ["STREAM=1", "GAPPED=1", "MANY=1", f"WINDOW={size<<20}",
             f"READ_SIZE={refill<<10}", f"BATCH={batch}", f"SPLITS={splits or (1,1,4,8,16)[knob]}", *features]
    objects = ["trace","stats","gscore","many","longmany"]
    if stock:
        flags.append("STOCK_MM=1" if kind == "aa" else "STOCK_FOLD=1")
        if kind == "ss":
            objects.append("stock_eval")
    if knob:
        flags.append("LONG_MANY=1")
    if kind == "ss":
        flags.extend(["THREE_DI=1", "DUAL=1"])
    exe = dst/("mmseqs-align" if kind == "aa" else "foldseek-align")
    obj = dst/"search.o"
    commands = [["as", "--64", "--fatal-warnings", "-I", HERE,
                 *(x for flag in flags for x in ("--defsym",flag)),
                 HERE/"search.s", "-o", obj],
                ["ld", "-static", "-z", "noexecstack", "-o", exe, obj,
                 *(binaries/(u+".o") for u in objects)]]
    with (dst/"build.log").open("xb") as log:
        for cmd in commands:
            log.write((" ".join(map(str,cmd))+"\n").encode())
            log.flush()
            sp.run(cmd, check=True, stdout=log, stderr=sp.STDOUT)
    if sp.check_output(["nm","-u",exe]) or any(token in sp.check_output(
        ["readelf","-lW",exe]) for token in (b"INTERP",b"DYNAMIC")):
        raise RuntimeError("standalone check failed")
    if kind == "ss":
        for sibling in ("pdb3di","foldseek-pdb"):
            shutil.copy2(binaries/sibling,dst/sibling)
    return exe, (exe if kind == "aa" else dst/"foldseek-pdb")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("aa","ss"))
    for name in ("query", "target", "output", "stock", "fastbio"):
        p.add_argument(name, type=Path)
    p.add_argument("--bin", type=Path, default=HERE/"build")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--top", type=int, default=300)
    p.add_argument("--pairs", type=int, default=2)
    a = p.parse_args()
    if not 1<=a.threads<=256 or a.top<1 or a.pairs<2 or a.pairs%2:
        p.error("require positive thread count, K and even repeats")
    cpu = allocation(a.threads)
    out = a.output.resolve()
    out.mkdir()
    programs = {key:getattr(a,key).resolve(strict=True) for key in ("stock","fastbio")}
    if sha(programs["stock"]) == sha(programs["fastbio"]):
        p.error("require independent references")
    q,t = a.query.resolve(strict=True),a.target.resolve(strict=True)
    inputs = [q,t,*programs.values()]
    before = [sha(f) for f in inputs]
    todo = {(k,b) for k in range(5) for b in range(4)}
    results = []
    hashes = set()
    for i in range(1,21):
        k, b = order(todo, results)
        todo.remove((k,b))
        dst = out/f"trial-{i:02}"
        dst.mkdir()
        result = dict(iteration=i,kernel=k,plan=b,valid=False)
        try:
            code, command = build(a.kind,dst,k,b,a.bin.resolve())
            digest = sha(code)
            if digest in hashes:
                raise RuntimeError("duplicate candidate")
            hashes.add(digest)
            programs["asm"] = command
            with (dst/"result.log").open("x") as log, redirect_stdout(log):
                r = compare(a.kind,q,t,dst/"runs",programs,a.threads,a.top,1,a.pairs)
            stats = r["stats"]
            result.update(sha256=digest,valid=r["exact"],ratio=min(
                stats[x]["ratio"] for x in ("stock","fastbio")),qualified_2x=r["qualified_2x"],
                fastbio_exact=stats["fastbio"]["ordered_bytes_match"] and stats["asm"]["stable"],
                stock_exact=stats["stock"]["ordered_bytes_match"] and stats["asm"]["stable"],
                fastbio_ratio=stats["fastbio"]["ratio"],median_s=stats["asm"]["median_s"])
        except (RuntimeError,sp.CalledProcessError) as err:
            result["rejected"] = str(err)
        results.append(result)
        record(out,result)
    if before != [sha(f) for f in inputs]:
        raise RuntimeError("reference or input changed")
    valid = [r for r in results if r["valid"]]
    report = dict(kind=a.kind,threads=a.threads,cpu=cpu,attempts=20,completed=sum(
        "sha256" in r for r in results),both_exact=len(valid),stock_exact=sum(
        r.get("stock_exact",False) for r in results),fastbio_exact=sum(
        r.get("fastbio_exact",False) for r in results),qualified_2x=sum(
        r.get("qualified_2x",False) for r in results),
        candidate=max(valid,key=lambda r:r["ratio"],default=None))
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print("END_TO_END",json.dumps(report),flush=True)
    if report["completed"] != 20:
        raise SystemExit(2)
    if not valid:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

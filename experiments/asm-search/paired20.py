"""Search 20 assembly builds against ONE immutable reference contract."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess as sp
import tempfile
import time
from bench import allocation, sha
from check_align import arguments, FIELDS
from tune_commands import build
from tune20 import HERE, PLANS, order, record


def command_files(exe, kind):
    if kind == "aa":
        return [exe]
    return [exe, exe.with_name("pdb3di"), exe.with_name("foldseek-align")]


def target_paths(kind, target):
    if kind == "aa" or target.suffix != ".tsv":
        return [target]
    # Match the order of the two structure readers. Never split the search.
    names = target.read_bytes()
    paths = [Path(os.fsdecode(x)).resolve(strict=True) for x in names.splitlines()]
    canonical = b"".join(os.fsencode(x)+b"\n" for x in sorted(paths, key=os.fsencode))
    if (not paths or names != canonical or len({p.stem for p in paths}) != len(paths)
            or any(not p.is_file() or p.suffix != ".pdb" for p in paths)):
        raise ValueError("use sorted absolute LF-terminated .pdb paths with unique stems")
    if sum(len(os.fsencode(p))+9 for p in paths)+131072 >= os.sysconf("SC_ARG_MAX"):
        raise ValueError("manifest exceeds the command-line budget")
    return paths


def run(cmd, stream, log, threads, seconds):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), CUDA_VISIBLE_DEVICES="")
    start = time.perf_counter_ns()
    with sp.Popen(cmd, stdout=stream, stderr=log, env=env, start_new_session=True) as p:
        def expired(*_):
            raise TimeoutError("command timeout")
        handler = signal.signal(signal.SIGALRM, expired)
        try:
            signal.alarm(seconds)
            _, status, usage = os.wait4(p.pid, 0)
            signal.alarm(0)
            elapsed = (time.perf_counter_ns()-start)/1e9
            p.returncode = os.waitstatus_to_exitcode(status)
        except BaseException:
            signal.alarm(0)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            raise
        finally:
            signal.signal(signal.SIGALRM, handler)
    if p.returncode:
        raise RuntimeError(f"exited {p.returncode}, see {log.name}")
    return elapsed, usage.ru_maxrss


def flags(kind, stock, k):
    # #83 Foldseek consumes the forward path. The endpoint-only shortcuts
    # are applicable to AA and to the stock Foldseek scoring passes.
    if kind == "ss" and not stock:
        return [(0,1,()), (1,1,()), (1,4,()), (1,8,()), (1,16,())][k]
    if kind == "ss":
        return [(1,4,()), (1,1,("ENDPOINT=1",)), (1,4,("ENDPOINT=1",)),
                (1,8,("ENDPOINT=1",)), (0,1,("ENDPOINT=1",))][k]
    return [(1,4,()), (1,4,("EARLY=1",)), (1,4,("ENDPOINT=1","EARLY=1")),
            (1,4,("ENDPOINT=2","EARLY=1")), (1,1,("ENDPOINT=2","EARLY=1"))][k]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("aa","ss"))
    p.add_argument("mode", choices=("fastbio","stock"))
    for name in ("query","target","reference","output"):
        p.add_argument(name, type=Path)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--peak", action="store_true", help="use signed saturating peaks in the AA prefilter")
    p.add_argument("--enhanced", action="store_true", help="use inline hit storage, shared scratch and guarded wide prefilter")
    p.add_argument("--fixed", type=int, nargs=2, metavar=("KERNEL","PLAN"),
                   help="confirm one frozen configuration instead of tuning")
    p.add_argument("--weights", type=Path, default=HERE/"build/stock-asm/data/evalue_nn.kerasify")
    a = p.parse_args()
    if not (1 <= a.threads <= 256 and a.samples >= 1 and a.timeout >= 1
            and a.pairs >= 2 and a.pairs%2 == 0):
        p.error("invalid CPU, timeout or repeat count")
    if a.peak and a.kind != "aa":
        p.error("--peak requires aa")
    if os.getenv("EXCLUDE_HOST"):
        allocation(a.threads)
    os.environ["EXCLUDE_HOST"] = "puma"
    info = allocation(a.threads)
    if a.enhanced:
        from check_fastscore512 import supported
        try:
            wide = supported()
        except OSError:
            wide = False
        info["wide_enabled"] = wide
    q,t,ref = [x.resolve(strict=True) for x in (a.query,a.target,a.reference)]
    if not all(x.is_file() for x in (q,t,ref)):
        p.error("provide regular input files and a reference executable")
    targets = target_paths(a.kind,t)
    root = a.output.resolve()
    root.mkdir()
    stock = a.mode == "stock"
    inputs = [q,t,ref,*targets]
    code = [x for x in HERE.iterdir() if x.suffix in (".s",".inc",".py")] + [HERE/"Makefile"]
    code += [x for x in (HERE/"structure").iterdir() if x.suffix in (".s",".inc") or x.name=="Makefile"]
    if stock and a.kind == "ss":
        inputs.append(a.weights.resolve(strict=True))
    def fingerprint(files):
        return {str(x):sha(x) for x in set(files)}
    before = fingerprint(inputs+code)
    revision = sp.check_output(["git","-C",HERE,"rev-parse","HEAD"],text=True).strip()
    (root/"manifest.json").write_text(json.dumps(dict(**info, revision=revision, files=before,
        mode=a.mode,kind=a.kind,threads=a.threads,samples=a.samples,pairs=a.pairs),indent=2))
    base = root/"objects"
    make = ["make","-C",HERE,"align",f"OUT={base}"]
    if stock and a.kind=="ss":
        (base/"data").mkdir(parents=True)
        shutil.copyfile(a.weights,base/"data/evalue_nn.kerasify")
        make = ["make","-C",HERE,"stock-align",f"STOCK_OUT={base}",f"OUT={root}/helper"]
    elif stock:
        make.append("AS=as --defsym STOCK_MM=1")
    if a.peak:
        make.append("STRIPE_FLAGS=--defsym PEAK8=1")
    with (root/"make.log").open("xb") as log:
        sp.run(make,stdout=log,stderr=sp.STDOUT,check=True)
    fixed = root/"anchor.tsv"
    cpus = info["cpus"][:a.threads]
    def measure(exe, label, n, reference=False):
        os.sched_setaffinity(0,cpus[:n])
        if shutil.disk_usage(root).free < 64*1024**2:
            raise OSError("insufficient scratch space")
        with tempfile.TemporaryDirectory(dir=root) as folder:
            out = Path(folder)/"result.tsv"
            if reference:
                cmd = [ref,"easy-search",q,t,out,Path(folder)/"tmp",*arguments(a.kind,n,300,1)]
            else:
                opts = [str(n),"300","15" if a.kind=="aa" else "30","1"]
                cmd = [exe,q,t,*opts] if a.kind=="aa" else [exe,*opts,q,*targets]
            with (root/(label+".log")).open("xb") as log:
                if reference:
                    elapsed, rss = run(cmd,log,log,n,a.timeout)
                else:
                    with out.open("xb") as stream:
                        elapsed, rss = run(cmd,stream,log,n,a.timeout)
            size = out.stat().st_size
            if label == "anchor":
                rows = 0
                with out.open("rb") as f:
                    for line in f:
                        if line.count(b"\t") != FIELDS.count(",") or not line.endswith(b"\n"):
                            raise RuntimeError("malformed reference output")
                        rows += 1
                if not rows:
                    raise RuntimeError("empty reference")
                print("ANCHOR",a.kind,a.mode,rows,sha(out),flush=True)
                shutil.copyfile(out,fixed)
            rc = sp.run(["cmp","-s",fixed,out]).returncode
            if rc not in (0,1):
                raise OSError("output comparison failed")
            row = dict(name=label,command=list(map(str,cmd)),seconds=elapsed,peak_rss_kib=rss,
                       sha256=sha(out),bytes=size,exact=rc==0)
            if rc and not (root/"first-mismatch.tsv").exists():
                shutil.copyfile(out,root/"first-mismatch.tsv")
            with (root/"runs.jsonl").open("a") as log:
                print(json.dumps(row),file=log)
            return row
    if a.kind=="aa":
        for tag,x in (("queries",q),("targets",t)):
            with x.open("rb") as f:
                print(tag,sum(line.startswith(b">") for line in f),flush=True)
    measure(ref,"anchor",1,True)
    baseline = measure(ref,"reference-warm",a.threads,True)
    anchor = sha(fixed)
    todo = {(k,b) for k in range(5) for b in range(4)}
    if a.fixed is not None:
        if tuple(a.fixed) not in todo:
            p.error("invalid fixed kernel and plan")
        todo = {tuple(a.fixed)}
    attempts = len(todo)
    results, candidates, digests = [], {}, set()
    for i in range(1,attempts+1):
        k,b = order(todo,[dict(x,ratio=x.get("trial_rate",0)) for x in results])
        todo.remove((k,b))
        dst = root/f"trial-{i:02}"
        dst.mkdir()
        knob,splits,features = flags(a.kind,stock,k)
        if a.peak:
            features += ("PEAK8=1",)
        if a.enhanced:
            features += ("ARENA=1",)
            if knob and wide:
                features += ("WIDE=1",)
        item = dict(iteration=i,kernel=k,plan=b,sizes=PLANS[b],splits=splits,
                    features=features,valid=False,completed=False)
        try:
            binary,exe = build(a.kind,dst,knob,b,base,stock=stock,features=features,splits=splits)
            digest = sha(binary)
            if digest in digests:
                raise RuntimeError("duplicate search executable")
            digests.add(digest)
            if any(x.samefile(ref) for x in command_files(exe,a.kind)):
                raise RuntimeError("reference equals candidate")
            item.update(sha256=digest,files=fingerprint(command_files(exe,a.kind)))
            data = [measure(exe,f"trial-{i:02}-{j}",a.threads) for j in range(a.samples)]
            sec = statistics.median(x["seconds"] for x in data)
            item.update(valid=all(x["exact"] for x in data),median_s=sec,completed=True,
                        rss=max(x["peak_rss_kib"] for x in data),trial_rate=1/sec)
            candidates[i] = exe
        except (RuntimeError,sp.CalledProcessError,TimeoutError) as err:
            item["rejected"] = str(err)
        results.append(item)
        record(root,item)
    if before!=fingerprint(inputs+code) or sha(fixed)!=anchor:
        raise RuntimeError("input, reference, source or anchor changed")
    valid = [r for r in results if r["valid"]]
    report = dict(kind=a.kind,mode=a.mode,threads=a.threads,iterations=len(results),
                  completed=sum(r["completed"] for r in results),exact=len(valid),
                  anchor=anchor,speedup=None,qualified_2x=False,job=info["slurm"])
    def save():
        (root/"summary.json").write_text(json.dumps(report,indent=2))
        print("SUMMARY",json.dumps(report),flush=True)
    report.update(peak=a.peak,enhanced=a.enhanced, fixed=a.fixed, wide_enabled=info.get("wide_enabled",False))
    if report["completed"]!=attempts or not valid:
        save()
        raise SystemExit(2)
    best = min(valid,key=lambda x:x["median_s"])
    exe = candidates[best["iteration"]]
    def intact():
        return (fingerprint(command_files(exe,a.kind))==best["files"] and
                fingerprint(inputs+code)==before and sha(fixed)==anchor)
    if not intact():
        raise RuntimeError("winner changed")
    report.update(winner=best["iteration"],kernel=best["kernel"],plan=best["plan"])
    # Screening produces no speedup claims. Retime both arms, alternating
    # order, in fresh directories. Retain the first mismatching output.
    warm = measure(exe,"candidate-warm",a.threads)
    pairs = []
    for i in range(a.pairs):
        row = {}
        for arm in (("ref","asm") if i%2==0 else ("asm","ref")):
            row[arm] = measure(ref if arm=="ref" else exe,f"pair-{i}-{arm}",a.threads,arm=="ref")
        pairs.append(row)
    if not intact():
        raise RuntimeError("files changed during confirmation")
    for arm,first in (("ref",baseline),("asm",warm)):
        report[arm+"_exact"] = first["exact"] and all(row[arm]["exact"] for row in pairs)
        report[arm+"_s"] = statistics.median(row[arm]["seconds"] for row in pairs)
        report[arm+"_rss_kib"] = max(row[arm]["peak_rss_kib"] for row in pairs)
    if report["ref_exact"] and report["asm_exact"]:
        report["speedup"] = statistics.median(x["ref"]["seconds"]/x["asm"]["seconds"] for x in pairs)
        report["qualified_2x"] = report["speedup"] >= 2
    save()
    if report["speedup"] is None:
        raise SystemExit(3)


if __name__=="__main__":
    main()

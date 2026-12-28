#!/usr/bin/env python3
"""20 native prefilter trials with measured ordering and a separate confirmation set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess as sp
from bench import allocation, sha, invoke

HERE = Path(__file__).resolve().parent
# (decoded window MiB, refill KiB, query batch size)
PLANS = ((1, 64, 16), (4, 128, 32), (16, 512, 32), (32, 1024, 64))
TOOLS = {"aa": "mmseqs-ungapped", "ss": "foldseek-ungapped"}


def assemble(kind, knob, plan, dst, striped=False):
    size, refill, batch = PLANS[plan]
    opts = ["as", "--64", "--fatal-warnings", "-I", str(HERE)]
    flags = ["STREAM=1", f"WINDOW={size<<20}", f"READ_SIZE={refill<<10}", f"BATCH={batch}"]
    if striped:
        flags.extend(["MANY=1", f"SPLITS={(1, 1, 4, 8, 16)[knob]}"])
        if knob:
            flags.append("LONG_MANY=1")
    if kind == "ss":
        flags.append("THREE_DI=1")
    if (HERE / "fastscore.s").is_file():
        source = HERE / "fastscore.s"
    else:
        raise FileNotFoundError("missing assembly kernel")
    code, score = dst/"search.o", dst/"score.o"
    path = dst / TOOLS[kind]
    cmds = [
        [*opts, *(x for flag in flags for x in ("--defsym", flag)),
         HERE/"search.s", "-o", code],
        [*opts, "--defsym", f"KNOB={4 if striped else knob}", source, "-o", score],
        ["ld", "-static", "-z", "noexecstack", "-o", path, code, score],
    ]
    if striped:
        for unit in ["many", "longmany"]:
            obj = dst/(unit+".o")
            cmds.insert(-1, [*opts,HERE/(unit+".s"),"-o",obj])
            cmds[-1].append(obj)
    with (dst/"build.log").open("xb") as log:
        for cmd in cmds:
            log.write((" ".join(map(str, cmd)) + "\n").encode())
            log.flush()
            sp.run(cmd, check=True, stdout=log, stderr=sp.STDOUT)
    header = sp.check_output(["readelf", "-lW", path])
    if b"INTERP" in header or b"DYNAMIC" in header or sp.check_output(["nm","-u",path]):
        raise RuntimeError("standalone binary audit failed")
    return path


def order(remaining, results):
    # First measure every kernel on the middle-sized input window. Later
    # rounds prioritize the best observed kernel and window effects. Never
    # eliminate a combination based only on predictions.
    for k in range(5):
        if (k, 1) in remaining:
            return k, 1
    def merit(pair):
        score = 1.0
        for key, val in zip(("kernel", "plan"), pair):
            subset = [r["ratio"] for r in results if r[key] == val and r["valid"]]
            if subset:
                score *= statistics.median(subset)
        return score, -pair[1], -pair[0]
    return max(remaining, key=merit)


def query_keys(path):
    ids, seqs = set(), set()
    name = None
    with path.open("rb") as f:
        for line in f:
            if line.startswith(b">"):
                if name is not None:
                    seqs.add(h.digest())
                name = line[1:].split()[0]
                ids.add(name)
                h = hashlib.sha256()
            elif line.strip():
                if name is None:
                    raise ValueError("invalid FASTA")
                h.update(b"".join(line.split()).upper())
    if not ids:
        raise ValueError("empty FASTA")
    seqs.add(h.digest())
    return ids, seqs


def run(exe, args, folder, tag, cpus, fixed):
    path = folder / (tag + ".tsv")
    m = invoke(exe, args, path, cpus)
    valid = m["bytes"] > 0 and (fixed is None or
            sp.run(["cmp", "-s", fixed, path]).returncode == 0)
    with (folder/"observations.jsonl").open("a") as out:
        print(json.dumps(dict(**m, name=tag, same_bytes=valid)), file=out)
    if not valid:
        raise RuntimeError("empty or differing output: " + str(path))
    return m["elapsed_s"]


def pair(ref, exe, args, dst, cpus, fixed, reps):
    times = []
    for i in range(reps + 1):
        order = [("base", ref), ("trial", exe)]
        if i and i % 2 == 0:
            order.reverse()
        elapsed = {label: run(program, args, dst, f"{label}-{i}", cpus, fixed)
                   for label, program in order}
        if i:
            times.append(elapsed["base"]/elapsed["trial"])
    return dict(ratio=statistics.median(times), ratios=times,
                wins=sum(t > 1 for t in times), both_orders=all(
                    statistics.median(times[i::2]) > 1 for i in range(2)))


def record(out, result):
    with (out/"iterations.jsonl").open("a") as f:
        print(json.dumps(result), file=f, flush=True)
        os.fsync(f.fileno())
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("aa", "ss"))
    for name in ("queries", "target", "holdout", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--striped", action="store_true", help="test striped, long-query and task split alternatives")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--bin", type=Path, default=HERE/"build")
    a = parser.parse_args()
    if not 1 <= a.threads <= 256:
        parser.error("invalid thread count")
    ids, seqs = query_keys(a.queries)
    more, other = query_keys(a.holdout)
    if ids & more or seqs & other:
        parser.error("training and confirmation queries overlap by ID or sequence")
    info = allocation(a.threads)
    cpus = info["cpus"][:a.threads]
    out = a.out.resolve()
    out.mkdir()
    ref = (a.bin / ("ref-" + a.kind)).resolve()
    mapped = (a.bin / TOOLS[a.kind]).resolve()
    def fingerprints():
        return {str(p.resolve()):sha(p) for p in (ref, mapped, a.target, a.queries, a.holdout,
                HERE/"search.s", HERE/"window.inc", HERE/"select.inc", HERE/"fastscore.s",
                HERE/"matrices.inc", HERE/"tune20.py", HERE/"many.s", HERE/"longmany.s")}
    before = fingerprints()
    (out/"manifest.json").write_text(json.dumps(dict(**info, files=before,
        kind=a.kind, threads=a.threads, plans=PLANS, striped=a.striped), indent=2))
    def args(q, n):
        return [str(q.resolve()), str(a.target.resolve()), str(n), "300",
                "15" if a.kind == "aa" else "30", "1"]
    run(ref, args(a.queries,1), out, "serial", cpus[:1], None)
    fixed = out/"serial.tsv"
    train = args(a.queries, a.threads)
    run(mapped, train, out, "mapped", cpus, fixed)
    todo = {(k,b) for k in range(5) for b in range(4)}
    results = []
    hashes = set()
    for i in range(1,21):
        k, b = order(todo, results)
        todo.remove((k,b))
        dst = out/f"trial-{i:02}"
        dst.mkdir()
        result = dict(iteration=i, kernel=k, plan=b, valid=False)
        try:
            exe = assemble(a.kind, k, b, dst, a.striped)
            digest = sha(exe)
            if digest in hashes:
                raise RuntimeError("duplicate candidate binary")
            hashes.add(digest)
            result.update(binary=str(exe), sha256=digest)
            result.update(pair(mapped, exe, train, dst, cpus, fixed, 2))
            result["valid"] = True
        except (RuntimeError, sp.CalledProcessError) as err:
            result["rejected"] = str(err)
        results.append(result)
        record(out, result)
    eligible = [r for r in results if r["valid"] and r["both_orders"]]
    if not eligible:
        raise SystemExit("20 trials complete. No exact candidate won both orders.")
    best = max(eligible, key=lambda x:x["ratio"])
    champion = Path(best["binary"])
    if sha(champion) != best["sha256"]:
        raise RuntimeError("winner binary changed")
    (out/"frozen.json").write_text(json.dumps(best, indent=2))
    run(ref, args(a.holdout,1), out, "held", cpus[:1], None)
    confirmation = {}
    for n in sorted({1, min(4, a.threads), a.threads}):
        for label, baseline in (("fastbio-scorer", ref), ("mapped78", mapped)):
            folder = out/f"{label}-{n}"
            folder.mkdir()
            r = pair(baseline, champion, args(a.holdout,n), folder, cpus[:n],
                     out/"held.tsv", 4)
            r["qualified_2x"] = r["wins"] >= 3 and r["both_orders"] and r["ratio"] >= 2.0
            confirmation[folder.name] = r
    if fingerprints() != before or sha(champion) != best["sha256"]:
        raise RuntimeError("benchmark inputs or programs changed")
    summary = dict(scope="mode 1 prefilter, no full-command or upstream speed claim",
                   attempts=len(results), exact=sum(r["valid"] for r in results),
                   winner=best, confirmation=confirmation)
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

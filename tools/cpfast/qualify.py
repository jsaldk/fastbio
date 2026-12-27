"""Cross-node SSH qualification using disposable generated copies only."""
import argparse
import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import secrets
import shlex
import shutil
import socket
import statistics
import subprocess
import time
from contextlib import contextmanager
from itertools import product

from benchmark import MIB, fingerprint, generate

SSH_OPTIONS = ["-oBatchMode=yes", "-oControlPath=none", "-oClearAllForwardings=yes",
               "-oForwardAgent=no", "-oConnectTimeout=20", "-oServerAliveInterval=15",
               "-oServerAliveCountMax=3"]
CONTROLS = ("scp", "rsync", "tar")


def fixture(path, workload, count, shards):
    if workload in ("file", "small"):
        generate(path, workload == "small", count)
    elif workload == "checkpoint":
        path.mkdir()
        for i in range(shards):
            with (path / f"model-{i:05}.bin").open("xb") as f:
                for j in range(count // shards):
                    f.write(hashlib.shake_256(f"{i}/{j}".encode()).digest(MIB))
    elif workload == "structures":
        (path / "empty").mkdir(parents=True)
        for i in range(count):
            directory = path / f"family-{i % 32:02}" / f"cluster-{i % 7}"
            directory.mkdir(parents=True, exist_ok=True)
            # Size and fanout proxies only. No scientific payloads.
            for suffix, kib in (("cif", 24 + i % 233), ("json", 2 + i % 9)):
                seed = f"{i}.{suffix}".encode()
                (directory / f"entry-{i}.{suffix}").write_bytes(
                    hashlib.shake_256(seed).digest(1024 * kib))
    else:
        raise ValueError(workload)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return dict(sha256=fingerprint(path), bytes=sum(p.stat().st_size for p in files),
                files=len(files))


def guard(node):
    if "puma" in node.lower():
        raise ValueError("Puma excluded")


def shards_at(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("invalid stage or checkpoint")
    result = {}
    for p in sorted(path.iterdir()):
        if (not re.fullmatch(r"model-[0-9]{5}\.bin", p.name)
                or p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1):
            raise ValueError(f"unsafe shard {p}")
        result[p.name] = fingerprint(p)
    return result


def publish(stage, expected):
    # Exclusive benchmark parent. Fail closed if atomic no-replace is unsupported.
    if fingerprint(stage) != expected:
        raise ValueError("stage mismatch")
    for p in [*stage.iterdir(), stage]:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(stage), -100,
                      os.fsencode(stage.parent / "data"), 1):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    fd = os.open(stage.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def operation(path, action, *args):
    guard(socket.gethostname())
    if action == "probe":
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            raise ValueError(f"need writable scratch directory {path}")
        binary = args[0] or shutil.which("scpfast")
        if not binary or not os.access(binary, os.X_OK):
            raise ValueError("missing scpfast")
        for tool in ("tar", "rsync", "scp", "ssh"):
            if not shutil.which(tool):
                raise ValueError(f"missing {tool}")
        return dict(node=socket.gethostname(),
                    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    filesystem=subprocess.check_output(
                        ["stat", "-f", "-c", "%T", "--", str(path)], text=True).strip(),
                    device=path.stat().st_dev, parent=str(path),
                    binary_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest())
    if action == "create":
        path.mkdir(mode=0o700)
    elif action == "cleanup":
        if not re.fullmatch(r"cpfast-q-[0-9a-f]{32}", path.name):
            raise ValueError("invalid scratch name")
        shutil.rmtree(path)
    elif action == "fixture":
        return fixture(path, *args)
    elif action == "check":
        if set(path.parent.iterdir()) != {path} or fingerprint(path) != args[0]:
            raise ValueError(f"tree mismatch at {path}")
        if args[1] == "evict-hint":
            files = [path] if path.is_file() else path.rglob("*")
            for p in files:
                if p.is_file():
                    with p.open("rb") as f:
                        os.fsync(f.fileno())
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    elif action == "manifest":
        return shards_at(path)
    elif action == "publish":
        publish(path, *args)
    else:
        raise ValueError(action)


def ssh(host, argv):
    return ["ssh", "-T", *SSH_OPTIONS, "--", host, shlex.join(argv)]


def peer_source():
    # Send the same small helper to Python on the peer, without a remote checkout.
    return ("import ctypes, hashlib, json, os, re, shutil, socket, subprocess, sys\n"
            "from pathlib import Path\nMIB = 1048576\n" +
            "\n".join(inspect.getsource(f) for f in
                      (fingerprint, generate, fixture, guard, shards_at, publish, operation)) +
            "\nprint(json.dumps(operation(Path(sys.argv[1]), *json.loads(sys.argv[2]))))\n")


def call(host, path, action, *args):
    if not host:
        return operation(path, action, *args)
    cmd = ssh(host, ["python3", "-", str(path), json.dumps([action, *args])])
    return json.loads(subprocess.check_output(cmd, input=peer_source(), text=True))


@contextmanager
def scratch(host, parent):
    path = parent / ("cpfast-q-" + secrets.token_hex(16))
    call(host, path, "create")
    try:
        yield path
    finally:
        call(host, path, "cleanup")


def pipeline(writer, reader):
    with subprocess.Popen(writer, stdout=subprocess.PIPE) as producer:
        try:
            consumer = subprocess.run(reader, stdin=producer.stdout)
        finally:
            producer.stdout.close()
        if producer.wait():
            raise subprocess.CalledProcessError(producer.returncode, writer)
        consumer.check_returncode()


def copy(tool, binary, jobs, sender, src, receiver, dst, tree, durable=False):
    left = f"{sender}:{src}" if sender else str(src)
    right = f"{receiver}:{dst}" if receiver else str(dst)
    recursive = ["-r"] if tree else []
    if tool == "tar":
        writer = ["tar", "-C", str(src.parent), "-cf", "-", src.name]
        reader = ["tar", "-C", str(dst.parent), "-xf", "-"]
        pipeline(ssh(sender, writer) if sender else writer,
                 ssh(receiver, reader) if receiver else reader)
    elif tool == "rsync":
        subprocess.run(["rsync", "-e", shlex.join(["ssh", *SSH_OPTIONS]), *recursive,
                        "--", left, right], check=True)
    elif tool == "scp":
        subprocess.run(["scp", "-B", "-q", *SSH_OPTIONS, *recursive, "--", left, right],
                       check=True)
    elif tool == "scpfast":
        flags = ["--verify", "--sync"] if durable else []
        subprocess.run([binary, "-j", str(jobs), *flags, *recursive, "--", left, right],
                       check=True)
    else:
        raise ValueError(tool)


def choose(pilots):
    """Prefer fewer sessions within 5% of the fastest calibration median."""
    medians = {n: statistics.median(times) for n, times in pilots.items()}
    return min(n for n, seconds in medians.items() if seconds <= 1.05 * min(medians.values()))


def measure(args, sender, src, receiver, parent, meta, cache, workload):
    rng = random.Random(args.seed)
    binary = args.bin_dir / "scpfast"
    digest = meta["sha256"]

    def trial(tool, jobs):
        with scratch(receiver, parent) as root:
            call(sender, src, "check", digest, cache)
            start = time.perf_counter()
            copy(tool, binary, jobs, sender, src, receiver, root / "data", workload != "file")
            seconds = time.perf_counter() - start
            call(receiver, root / "data", "check", digest, "warm")
            call(sender, src, "check", digest, "warm")
            return seconds

    pilots = {n: [] for n in args.jobs}
    for _ in range(args.pilots):
        order = list(args.jobs)
        rng.shuffle(order)
        for n in order:
            pilots[n].append(trial("scpfast", n))
    selected = choose(pilots)
    arms = [(name, None) for name in CONTROLS] + [("scpfast", n) for n in args.jobs]
    arms.append(("adaptive", selected))
    samples = {arm: [] for arm in arms}
    for _ in range(args.repeat):
        rng.shuffle(arms)
        for tool, n in arms:
            samples[tool, n].append(trial("scpfast" if tool == "adaptive" else tool, n))
    rows = []
    for (tool, n), times in samples.items():
        seconds = statistics.median(times)
        rows.append(dict(tool=tool, jobs=n, samples_s=times, median_s=seconds,
                         mib_s=meta["bytes"] / MIB / seconds, files_s=meta["files"] / seconds,
                         speedup_vs={c: statistics.median(samples[c, None]) / seconds
                                     for c in CONTROLS}, checked=True))
    return dict(pilots_s=pilots, selected_jobs=selected, pilot_copy_s=sum(map(sum, pilots.values())),
                results=rows)


def recover(binary, jobs, sender, src, receiver, stage, digest, manifest, restart):
    """Reopen by path after interruption. Never trust a completion marker or file size."""
    call(sender, src, "check", digest, "warm")
    if any(not re.fullmatch(r"model-[0-9]{5}\.bin", name) for name in manifest):
        raise ValueError("invalid shard name")
    present = call(receiver, stage, "manifest")
    if any(manifest.get(name) != value for name, value in present.items()):
        raise ValueError("unexpected or corrupt partial shard")
    if restart:
        call(receiver, stage, "cleanup")
        call(receiver, stage, "create")
        present = {}
    for name in manifest:
        if name not in present:
            copy("scpfast", binary, jobs, sender, src / name, receiver, stage / name,
                 False, durable=True)
    call(sender, src, "check", digest, "warm")
    call(receiver, stage, "publish", digest)
    return len(present)


def recovery_trials(args, sender, src, receiver, parent, meta, jobs):
    # Separate warm-source experiment. The interruption is between complete shards.
    binary = args.bin_dir / "scpfast"
    digest = meta["sha256"]
    manifest = call(sender, src, "manifest")
    cutoff = len(manifest) // 2
    rows = []
    rng = random.Random(args.seed)
    for _ in range(args.repeat):
        for restart in rng.sample([True, False], 2):
            with scratch(receiver, parent) as root:
                stage = root / ("cpfast-q-" + secrets.token_hex(16))
                call(receiver, stage, "create")
                call(sender, src, "check", digest, "warm")
                start = time.perf_counter()
                for name in list(manifest)[:cutoff]:
                    copy("scpfast", binary, jobs, sender, src / name, receiver,
                         stage / name, False, durable=True)
                interrupted = time.perf_counter()
                reused = recover(binary, jobs, sender, src, receiver, stage,
                                 digest, manifest, restart)
                finished = time.perf_counter()
                if reused != (0 if restart else cutoff):
                    raise ValueError("unexpected number of reusable shards")
                call(receiver, root / "data", "check", digest, "warm")
                call(sender, src, "check", digest, "warm")
                rows.append(dict(strategy="restart" if restart else "resume",
                                 interrupted_after=cutoff, reused_shards=reused,
                                 retry_payload_bytes=meta["bytes"] * (len(manifest) - reused)
                                 // len(manifest), initial_s=interrupted - start,
                                 retry_s=finished - interrupted, total_s=finished - start,
                                 checked=True))
    return rows


def cells(args):
    workloads = [("file", args.mib), ("small", args.files),
                 ("checkpoint", args.checkpoint_mib), ("structures", args.structures)]
    for storage, direction, (workload, count), cache in product(
            args.storage, args.direction, workloads, args.cache):
        if count:
            yield storage, direction, workload, count, cache


def execute(args):
    guard(os.getenv("SLURM_JOB_NODELIST", ""))
    guard(socket.gethostname())
    pairs = {}
    for label, local, peer in args.storage:
        a = call(None, Path(local), "probe", str(args.bin_dir / "scpfast"))
        b = call(args.host, Path(peer), "probe", None)
        if not a["boot"] or not b["boot"] or a["boot"] == b["boot"]:
            raise ValueError("need two distinct Linux boots")
        if a["binary_sha256"] != b["binary_sha256"]:
            raise ValueError("scpfast builds differ")
        pairs[label] = dict(local=a, peer=b)
    results = []
    for (label, local, peer), direction, workload, count, cache in cells(args):
        sender, source, receiver, dest = None, Path(local), args.host, Path(peer)
        if direction == "pull":
            sender, source, receiver, dest = receiver, dest, sender, source
        print(label, direction, workload, cache, flush=True)
        with scratch(sender, source) as root:
            src = root / "data"
            meta = call(sender, src, "fixture", workload, count, args.shards)
            result = measure(args, sender, src, receiver, dest, meta, cache, workload)
            result.update(storage=label, direction=direction, workload=workload,
                          cache=cache, **meta)
            if args.resume and workload == "checkpoint" and cache == "warm":
                result["recovery"] = recovery_trials(
                    args, sender, src, receiver, dest, meta, result["selected_jobs"])
            results.append(result)
    return dict(mode="ssh-qualification", seed=args.seed, host=args.host,
                pilots=args.pilots, jobs=args.jobs, shards=args.shards, resume=args.resume,
                repeats=args.repeat, endpoints=pairs, results=results)


def main(argv):
    p = argparse.ArgumentParser(prog="benchmark.py qualify", description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--storage", action="append", nargs=3, required=True,
                   metavar=("LABEL", "LOCAL_PARENT", "PEER_PARENT"))
    p.add_argument("--direction", nargs="+", choices=["push", "pull"], default=["push", "pull"])
    p.add_argument("--cache", nargs="+", choices=["warm", "evict-hint"], default=["warm"])
    p.add_argument("--bin-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--jobs", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--pilots", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--files", type=int, default=1024)
    p.add_argument("--checkpoint-mib", type=int, default=1024)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--structures", type=int, default=512)
    p.add_argument("--resume", action="store_true", help="paired checkpoint recovery experiment")
    p.add_argument("--json", type=Path)
    p.add_argument("--execute", action="store_true", help="permit native SSH (default is plan only)")
    args = p.parse_args(argv)
    args.bin_dir = args.bin_dir.resolve()
    if not re.fullmatch(r"(?:[\w.][\w.-]*@)?[\w.][\w.-]*", args.host, re.ASCII):
        p.error("use a simple SSH alias, optionally prefixed by user@")
    if "puma" in args.host.lower():
        p.error("Puma excluded")
    for label, local, peer in args.storage:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", label):
            p.error("invalid storage label")
        for path in (local, peer):
            if not re.fullmatch(r"/[\w./-]+", path, re.ASCII) or ".." in Path(path).parts:
                p.error("use shell-safe absolute scratch paths without traversal")
    for values in (args.jobs, args.direction, args.cache, [s[0] for s in args.storage]):
        if len(set(values)) != len(values):
            p.error("duplicate jobs, directions, caches or labels")
    if min(*args.jobs, args.pilots, args.repeat) < 1 or max(args.jobs) > 64:
        p.error("positive trials and 1-64 jobs required")
    if min(args.mib, args.files, args.checkpoint_mib, args.structures) < 0 or not any(cells(args)):
        p.error("provide nonnegative sizes and at least one workload")
    if not 2 <= args.shards <= 256 or args.checkpoint_mib % args.shards:
        p.error("use 2-256 equal, whole MiB shards")
    if args.resume and (not args.checkpoint_mib or "warm" not in args.cache):
        p.error("--resume needs a warm checkpoint cell")
    if not args.execute:
        plan = list(cells(args))
        per_cell = len(args.jobs) * args.pilots + (len(args.jobs) + 1 + len(CONTROLS)) * args.repeat
        recovery = sum(2 * args.repeat for _, _, w, _, c in plan
                       if args.resume and w == "checkpoint" and c == "warm")
        print(json.dumps(dict(plan=plan, execute=False, host=args.host, jobs=args.jobs,
                              pilots=args.pilots, repeats=args.repeat, resume=args.resume,
                              copy_trials=len(plan) * per_cell, recovery_trials=recovery), indent=2))
        return
    if not args.json or os.path.lexists(args.json):
        p.error("use --json with a new output file")
    report = execute(args)
    with args.json.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")

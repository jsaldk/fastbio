#!/usr/bin/env python3
"""Compare a trusted release and an isolated single file on Linux. Emit JSON.

Cases are a JSON array, e.g.
[{"name":"version","args":["version"]},
 {"name":"bad option","args":["--bad-option"],"exit":1},
 {"name":"empty","files":{"in":""},"args":["in"],"stdin":"","mode":"auto"}]

cpu (default) masks devices. auto leaves device selection unverified. Only use
gpu with a reviewed gpu_marker, an exact stderr line confirming real kernel
execution, never a device name, configuration, probe or shim-load message.
Silent tools need a separate profiler run. Timings include process startup.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
from statistics import median
import subprocess
import tempfile
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path):
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def timed_out(signum, frame):
    raise TimeoutError


def run(exe, case, timeout):
    mode = case.get("mode", "cpu")
    overrides = ("_CUDA_LIB", "_CUDA_DIR", "_CUDA_SO", "_FAST_LIB_DIR",
                 "_CUDA_CU12_SO", "_CUDA_CU13_SO", "_CUDA_CU12_PATH", "_CUDA_CU13_PATH")
    env = {k: v for k, v in os.environ.items()
           if not k.endswith(overrides) and k != "LD_PRELOAD"}
    # Keep system CUDA runtime paths, but never borrow FastBio shims from them.
    if "LD_LIBRARY_PATH" in env:
        paths = (Path(p) for p in env["LD_LIBRARY_PATH"].split(":") if p)
        env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in paths if p.is_absolute()
                                         and not any(p.glob("lib*_cuda*.so"))
                                         and not (p / "libjet2_pairs.so").exists())
    if mode == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env["HOME"] = str(root)
        env["TMPDIR"] = str(root)
        cwd = root / "work"
        cwd.mkdir()
        fixtures = {k: v.encode() for k, v in case.get("files", {}).items()}
        for key, value in case.get("files_hex", {}).items():
            if key in fixtures:
                raise ValueError("duplicate fixture")
            fixtures[key] = bytes.fromhex(value)
        for rel, data in fixtures.items():
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise ValueError(f"fixture outside work directory: {rel}")
            path = cwd / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        out, err = root / "out", root / "err"
        data = case.get("stdin", "").encode()
        with out.open("wb") as stdout, err.open("wb") as stderr:
            start = time.monotonic_ns()
            with subprocess.Popen([exe, *case["args"]], cwd=cwd, env=env,
                                  stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                  start_new_session=True) as proc:
                # Blocking wait with a Linux timer avoids the millisecond
                # polling backoff of Popen.wait(timeout) on short commands.
                old_handler = signal.signal(signal.SIGALRM, timed_out)
                try:
                    signal.setitimer(signal.ITIMER_REAL, timeout)
                    proc.communicate(data)
                except TimeoutError:
                    os.killpg(proc.pid, signal.SIGKILL)
                    raise RuntimeError(f"timeout after {timeout}s") from None
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old_handler)
            elapsed = (time.monotonic_ns() - start) / 1e9
        if proc.returncode != case.get("exit", 0) or proc.returncode < 0:
            raise RuntimeError(f"unexpected exit {proc.returncode}")
        if mode == "gpu":
            with err.open("rb") as f:
                if not any(line.rstrip(b"\r\n") == case["gpu_marker"].encode() for line in f):
                    raise RuntimeError("no GPU execution evidence")
        files = {}
        for path in sorted(cwd.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise RuntimeError(f"unsupported output: {path.name}")
            if path.is_file():
                files[str(path.relative_to(cwd))] = digest(path)
        return elapsed, {"exit": proc.returncode, "stdout": digest(out),
                         "stderr": digest(err), "files": files}


def compare(exes, case, repeat, timeout):
    mode = case.get("mode", "cpu")
    if mode not in ("cpu", "auto", "gpu"):
        raise ValueError(f"unknown mode {mode}")
    if mode == "gpu" and (not case.get("gpu_marker", "").strip() or case.get("exit", 0)):
        raise ValueError("gpu requires gpu_marker and a successful exit")
    samples = {key: [] for key in exes}
    result = {"name": case["name"], "mode": mode, "seconds": samples, "pass": False}
    if mode == "gpu":
        result["gpu_marker"] = case["gpu_marker"]
    for i in range(repeat):
        for key in (reversed(exes) if i % 2 else exes):
            try:
                sec, outputs = run(exes[key], case, timeout)
            except (OSError, RuntimeError) as e:
                return dict(result, error=f"{key} run {i + 1}: {e}")
            samples[key].append(sec)
            reference = result.setdefault("reference", outputs)
            if outputs != reference:
                fields = [k for k in outputs if outputs[k] != reference[k]]
                return dict(result, error=f"{key} run {i + 1}: mismatch in {', '.join(fields)}",
                            observed=outputs)
    result["pass"] = True
    result["first_seconds"] = {key: values[0] for key, values in samples.items()}
    if repeat > 1:
        result["repeat_median_seconds"] = {key: median(values[1:]) for key, values in samples.items()}
    result["median_seconds"] = {key: median(values) for key, values in samples.items()}
    if not case.get("exit", 0):
        result["speedup"] = median(samples["release"]) / median(samples["standalone"])
    return result


def benchmark(args):
    raw_cases = args.cases.read_bytes()
    cases = json.loads(raw_cases)
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a non-empty array of cases")
    if len({c["name"] for c in cases}) != len(cases):
        raise ValueError("duplicate case name")
    for case in cases:
        if not isinstance(case["args"], list) or not all(isinstance(a, str) for a in case["args"]):
            raise ValueError("args must be an array of strings")
    release = describe(args.release)
    shims = [describe(p) for p in dict.fromkeys(p.resolve() for p in args.sidecar)]
    standalone = describe(args.standalone)
    with tempfile.TemporaryDirectory() as tmp:
        # Keep argv[0]'s basename, with no sibling shims or ../lib directory.
        isolated = Path(tmp) / "bin" / args.release.name
        isolated.parent.mkdir()
        shutil.copy(args.standalone, isolated)
        exes = {"release": args.release.absolute(), "standalone": isolated}
        results = [compare(exes, c, args.repeat, args.timeout) for c in cases]
    return {"tag": args.tag, "cases_sha256": hashlib.sha256(raw_cases).hexdigest(),
            "release_archive": describe(args.archive) if args.archive else None,
            "release": release, "sidecars": shims, "standalone": standalone,
            "release_total_bytes": release["bytes"] + sum(s["bytes"] for s in shims),
            "cases": results, "pass": all(r["pass"] for r in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release", type=Path)
    parser.add_argument("standalone", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--sidecar", type=Path, action="append", default=[], help="release shim (repeatable)")
    parser.add_argument("--tag")
    parser.add_argument("--archive", type=Path, help="original release tarball, for download size")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60, help="seconds per execution")
    args = parser.parse_args()
    if args.repeat < 1 or not 0 < args.timeout < float("inf"):
        parser.error("repeat and timeout must be positive and finite")
    try:
        report = benchmark(args)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        parser.error(str(e))
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

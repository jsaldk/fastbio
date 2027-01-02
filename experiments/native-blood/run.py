"""Run opt-in Blood candidates against stock Rust in disposable builds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess as sp
import tempfile
import time

from fixtures import fixture

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOOLS = {Path(c["path"]).parts[1].removesuffix("-fast"): c
         for c in json.loads((HERE / "top10.json").read_text())}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def command(args, cwd, **kwargs):
    proc = sp.run(args, cwd=cwd, capture_output=True, timeout=360, **kwargs)
    if proc.returncode:
        raise RuntimeError(f"{args} returned {proc.returncode}\n"
                           + (proc.stdout + proc.stderr).decode(errors="replace")[-3200:])
    return proc


def source(case):
    text = (REPO / case["path"]).read_bytes().decode()
    pattern = (r"^#\[inline(?:\(always\))?\]\n(?:pub )?fn " + re.escape(case["name"])
               + r"\([^\n]*\) \{\n.*?^\}")
    matches = re.findall(pattern, text, re.S | re.M)
    if len(matches) != 1 or sha(matches[0].encode()) != case["sha256"]:
        raise ValueError(f"source changed: {case['path']}")
    fn = matches[0]
    head = fn.split("{")[0]
    name = re.search(r"(\w+): &mut Vec<u8>", head)[1]
    var, ty = re.search(r"(\w+): (u64|u32|usize)", head).groups()
    body = head.replace(f"mut {var}:", f"{var}:") + "{\n"
    body += f"    append_decimal({name}, {var} as u64);\n}}\n\n"
    body += (HERE / "append.rs").read_text()
    args = f"&mut out, v as {ty}" if head.index("&mut Vec") < head.index(f": {ty}") else f"v as {ty}, &mut out"
    return text.replace(fn, body, 1), fn, f"{case['name']}({args})", ty


def build_library(work):
    pkg = work / "formatter"
    shutil.copytree(HERE / "formatter", pkg)
    command(["blood", "test"], pkg)
    command(["blood", "build", "decimal", "--release", "--emit", "cdylib",
             "--emit-header", work / "abi.h", "-o", work / "libfbdec.so"], pkg)
    # A separate, untimed process must reach the replaced symbol. If the
    # workload bypasses it, fail even if both tools emit identical bytes.
    probe = work / "probe"
    probe.mkdir()
    command(["cc", "-x", "c", "-", "-fPIC", "-shared", "-o", "libfbdec.so"], probe,
            input=b"""#include "../abi.h"
#include <stdlib.h>
#include <stdio.h>
uint64_t fb_decimal(uint8_t *p, size_t n, uint64_t x) {
    fputs("reached-fb-decimal\\n", stderr);
    _Exit(77);
}
int32_t blood_last_trap_code(void) { return 0; }
""")


def tools(name, work):
    case = TOOLS[name]
    changed = source(case)[0]
    crate = name + "-fast"
    src = work / "src"
    shutil.copytree(REPO / "tools" / crate, src, ignore=shutil.ignore_patterns("target"))
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"), RUSTFLAGS=f"-Lnative={work}")
    if not (src / "Cargo.lock").exists():
        command(["cargo", "generate-lockfile"], src, env=env)
    print("lock", sha((src / "Cargo.lock").read_bytes()), flush=True)
    for variant in ["rust", "blood"]:
        if variant == "blood":
            (src / Path(case["path"]).relative_to("tools", crate)).write_text(changed)
        command(["cargo", "build", "--release", "--locked", "-j2", "--bin", crate], src, env=env)
        shutil.copy2(work / "target/release" / crate, work / variant)
    print("sizes", {v: (work / v).stat().st_size for v in ("rust", "blood", "libfbdec.so")})


def summary(rows):
    ratios = [r["rust"] / r["blood"] for r in rows]
    return {"speedup": round(statistics.median(ratios), 4),
            "wins": sum(r > 1 for r in ratios),
            "median_ms": {v: round(statistics.median(r[v] for r in rows) / 1e6, 4)
                          for v in ("rust", "blood")}, "pairs_ns": rows}


def compare(expected, actual):
    if actual != expected:
        raise ValueError(f"payload mismatch: {list(map(sha, expected))} vs {list(map(sha, actual))}")


def cli(name, work, seed, pairs):
    path = work / str(seed)
    path.mkdir()
    setup, args, outputs = fixture(name, path, seed)
    argv = ["./" + name + "-fast", *args]
    inputs = {f.name: sha(f.read_bytes()) for f in sorted(path.iterdir()) if f.is_file()}
    for step in setup:
        command([work / "rust", *step], path)
    env = dict(os.environ, LD_LIBRARY_PATH=str(work))
    probe = sp.run(argv, cwd=path, executable=work / "blood", capture_output=True,
                   env={**env, "LD_LIBRARY_PATH": str(work / "probe")}, timeout=60)
    if probe.returncode != 77 or b"reached-fb-decimal" not in probe.stderr:
        raise RuntimeError(f"no coverage: {probe.returncode}, {probe.stderr[-600:]}")
    files = [path / f for f in outputs]
    diagnostics = set()

    def invoke(variant):
        for f in files:
            f.unlink(missing_ok=True)
        start = time.perf_counter_ns()
        proc = command(argv, path, executable=work / variant, env=env)
        elapsed = time.perf_counter_ns() - start
        payload = [proc.stdout, *(f.read_bytes() for f in files)]
        if not any(payload) or any(not p for p in payload[1:]):
            raise ValueError("empty output")
        diagnostics.add(sha(proc.stderr))
        return elapsed, payload

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    expected = invoke("rust")[1]
    compare(expected, invoke("blood")[1])
    rows = []
    for i in range(pairs):
        row = {}
        for variant in (["rust", "blood"] if (i + seed) % 2 else ["blood", "rust"]):
            elapsed, actual = invoke(variant)
            compare(expected, actual)
            row[variant] = elapsed
        rows.append(row)
    if len(diagnostics) != 1:
        raise ValueError("stderr varied between invocations")
    result = dict(name=name, seed=seed, coverage=True, stderr_variants=len(diagnostics),
                  input_sha256=inputs, stderr_sha256=next(iter(diagnostics)),
                  output_bytes=list(map(len, expected)), sha256=list(map(sha, expected)), **summary(rows))
    print("CLI", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=TOOLS)
    parser.add_argument("--pairs", type=int, default=12)
    opts = parser.parse_args()
    if opts.pairs < 2 or opts.pairs % 2:
        parser.error("--pairs must be positive and even")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        build_library(work)
        tools(opts.name, work)
        for seed in (17, 42):
            cli(opts.name, work, seed, opts.pairs)


if __name__ == "__main__":
    main()

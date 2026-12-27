"""Experimental, opt-in name x ptxas sweep. See README.md."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess

from driver import Device
from fixtures import jet2, mmseqs

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {"mmseqs": "tools/mmseqs-fast/cuda/ungapped.cu",
           "jet2": "tools/jet2-fast/cuda/pairs.cu"}
VARIANTS = {"plain_O3": (False, 3), "cutlass_O3": (True, 3),
            "plain_O2": (False, 2), "cutlass_O2": (True, 2)}
BASE = "plain_O3"


def run(*cmd):
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    if result.returncode:
        raise RuntimeError(f"{cmd!r} failed:\n{result.stdout}")
    return result.stdout


def rename(ptx, hint):
    entries = re.findall(r"\.entry\s+([\w$]+)\s*\(", ptx)
    matches = [e for e in entries if e == hint or (hint == "score_pairs" and hint in e)]
    if len(matches) != 1 or "cutlass" in matches[0]:
        raise ValueError(f"{hint}: expected one plain entry, found {matches}")
    entry = matches[0]
    new = "cutlass_" + entry
    if new in entries:
        raise ValueError(f"duplicate entry {new}")
    # Parameter names and every instruction stay byte-for-byte unchanged.
    edited, n = re.subn(r"(\.entry\s+)" + re.escape(entry) + r"(?=\s*\()",
                        lambda m: m[1] + new, ptx)
    if n != 1:
        raise ValueError(f"failed to isolate {entry}")
    return entry, new, edited


def signature(sass, log, entry):
    # cuobjdump -fun restricts output to this kernel. Include scheduling bits
    # (the second instruction word) and resource metadata in equivalence.
    if re.findall(r"Function\s*:\s*(\S+)", sass) != [entry]:
        raise ValueError(f"cannot identify {entry} SASS")
    if not re.search(r"/\*\s*0x[0-9a-fA-F]+\s*\*/", sass):
        raise ValueError(f"no machine code for {entry}")
    reg = re.search(r"Function properties for\s+" + re.escape(entry) +
                    r"\s*\n([^\n]*stack frame[^\n]*)\n([^\n]*Used \d+ registers[^\n]*)", log)
    if not reg:
        # Keep distinct instead of deduplicating on incomplete metadata.
        return None
    return sha256((sass.replace(entry, "KERNEL") + reg[1] + reg[2]).encode()).hexdigest()


def build_case(case, ptx, arch, directory, ptxas, dump):
    plain, marked, edited = rename(ptx, case.symbol)
    directory.mkdir()
    builds = {}
    for key, (mark, level) in VARIANTS.items():
        name = marked if mark else plain
        src = directory / (key + ".ptx")
        cubin = directory / (key + ".cubin")
        src.write_text(edited if mark else ptx)
        log = run(ptxas, "-v", f"-O{level}", "-arch=sm_" + arch, src, "-o", cubin)
        src.with_suffix(".log").write_text(log)
        sass = run(dump, "--dump-sass", "--function", name, cubin)
        src.with_suffix(".sass").write_text(sass)
        builds[key] = dict(entry=name, cubin=str(cubin), sass_key=signature(sass, log, name),
                           ptx_sha256=sha256(src.read_bytes()).hexdigest())
    return builds


def measure(builds, launch, expected, rounds):
    def checked(key):
        actual, elapsed = launch(key)
        if actual != expected:
            raise ValueError(f"{key} output mismatch, expected {sha256(expected).hexdigest()}, "
                             f"got {sha256(actual).hexdigest()}")
        return elapsed

    # Exercise even the duplicates for parity, then time unique code only.
    seen, timings = {}, {}
    for key, build in builds.items():
        for _ in range(3):
            checked(key)
        owner = seen.setdefault(build["sass_key"] or key, key)
        build["timed_as"] = owner
        if key == owner:
            timings[key] = []
    order = list(timings)
    for i in range(rounds):
        offset = i % len(order)
        for key in order[offset:] + order[:offset]:
            timings[key].append(checked(key))
    for key, samples in timings.items():
        builds[key]["samples_ms"] = samples
        builds[key]["median_ms"] = statistics.median(samples)
        builds[key]["median_paired_speedup"] = statistics.median(
            a / b for a, b in zip(timings[BASE], samples))
    return dict(exact=True, bytes=len(expected), sha256=sha256(expected).hexdigest(),
                variants=builds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--tool", choices=["all", *SOURCES], default="all")
    args = parser.parse_args()
    if args.rounds < 4:
        parser.error("--rounds must be at least 4")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        parser.error("put the CUDA toolkit bin directory on PATH")
    nvcc = Path(nvcc).resolve()
    ptxas, dump = nvcc.with_name("ptxas"), nvcc.with_name("cuobjdump")
    out = args.out.resolve()
    out.mkdir(parents=True)
    device = Device()
    try:
        report = dict(device=device.info, rounds=args.rounds, compiler=str(nvcc),
                      nvcc=run(nvcc, "--version"), ptxas=run(ptxas, "--version"),
                      cases={})
        for tool, path in SOURCES.items():
            if args.tool not in (tool, "all"):
                continue
            ptx = out / (tool + ".ptx")
            run(nvcc, "-O3", "-std=c++17", "--ptx", "-arch=compute_" + device.arch,
                ROOT / path, "-o", ptx)
            cases = [jet2()] if tool == "jet2" else (mmseqs(k) for k in (2, 4, 6, 8, 12, 16))
            for case in cases:
                directory = out / case.symbol
                builds = build_case(case, ptx.read_text(), device.arch, directory, ptxas, dump)
                with device.prepare(case, builds) as launch:
                    record = measure(builds, launch, case.expected.tobytes(), args.rounds)
                report["cases"][case.symbol] = record
                (directory / "result.json").write_text(json.dumps(record, indent=2))
                print(case.symbol, "exact", {k: v.get("median_paired_speedup", v["timed_as"])
                                             for k, v in builds.items()}, flush=True)
    finally:
        device.close()
    # Only a complete, bit-exact run gets a summary.
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

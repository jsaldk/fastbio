"""Non-MMA controls for the entry-name and mma_throughput experiment."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

from sweep import Device, ROOT, SOURCES, jet2, measure, mmseqs, rename, run

ARMS = ("plain", "cutlass", "pragma", "both")
LEVELS = (3, 2)
DIRECTIVE = '.pragma "mma_throughput";'
MMA = re.compile(r"\b(?:mma|wmma|wgmma|tcgen05\.mma)\.")


def eligible(host, env):
    names = [host] + [env.get(k, "") for k in (
        "SLURM_JOB_PARTITION", "SLURM_PARTITION", "SLURMD_NODENAME",
        "SLURM_JOB_NODELIST", "SLURM_NODELIST", "SLURM_CLUSTER_NAME")]
    return not any("puma" in n.lower() for n in names)


def supported(version):
    match = re.search(r"\brelease\s+(\d+)\.(\d+)", version)
    return bool(match and tuple(map(int, match.groups())) >= (13, 3))


def mask_comments(text):
    # Preserve the source offsets so comments cannot redirect an insertion.
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: " " * len(m[0]), text, flags=re.S)


def opening(text, entry):
    header = r"\.entry\s+" + re.escape(entry) + r"\s*\([^)]*\)[^;{}]*\{"
    matches = list(re.finditer(header, mask_comments(text)))
    if len(matches) != 1:
        raise ValueError(f"{entry}: missing or ambiguous entry header")
    return matches[0].end()


def variants(ptx, symbol, arch):
    """Emit one source per spelling/hint pair from a single untouched PTX version."""
    code = mask_comments(ptx)
    versions = re.findall(r"(?m)^\s*\.version\s+(\d+)\.(\d+)", code)
    if len(versions) != 1 or tuple(map(int, versions[0])) < (9, 3):
        raise ValueError("the original PTX must already be 9.3 or later")
    if re.findall(r"(?m)^\s*\.target\s+(\w+)", code) != ["sm_" + arch]:
        raise ValueError("PTX target differs from the native GPU")
    if "mma_throughput" in code or MMA.search(code):
        raise ValueError("expected an unhinted non-MMA control module")
    plain, marked, renamed = rename(ptx, symbol)
    result = {}
    for arm in ARMS:
        named = arm in ("cutlass", "both")
        hint = arm in ("pragma", "both")
        entry, source = (marked, renamed) if named else (plain, ptx)
        offset = opening(source, entry)
        if hint:
            source = source[:offset] + "\n\t" + DIRECTIVE + "\n" + source[offset:]
        checked = mask_comments(source)
        if (checked.count("mma_throughput") != int(hint) or
                checked[opening(source, entry):].lstrip().startswith(DIRECTIVE) != hint):
            raise ValueError(f"{entry}: misplaced throughput directive")
        result[arm] = entry, source
    return result


def code_hash(sass, entry):
    # Compare both instruction words, including scheduling bits. The name
    # itself and the ELF symbol table must not affect the SASS comparison.
    if re.findall(r"Function\s*:\s*(\S+)", sass) != [entry]:
        raise ValueError(f"{entry}: ambiguous disassembly")
    if re.search(r"\b[A-Z]*MMA\.", sass):
        raise ValueError(f"{entry}: unexpected tensor instructions")
    words = re.findall(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/", sass)
    if not words or len(words) % 2:
        raise ValueError(f"{entry}: incomplete native instructions")
    return sha256(bytes.fromhex("".join(words))).hexdigest()


def assemble(command, log):
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True)
    log.write_text(completed.stdout)
    if completed.returncode or re.search(
            r"\b(?:ignor(?:e[ds]?|ing)|unsupported|unrecognized|unknown|not supported|warning)\b",
            completed.stdout, re.I):
        raise ValueError(f"assembler failed or reported an ignored option, see {log}")


def build(case, ptx, arch, directory, ptxas, dump):
    sources = variants(ptx, case.symbol, arch)
    directory.mkdir()
    builds = {}
    for level in LEVELS:
        for arm, (entry, source) in sources.items():
            key = f"{arm}_O{level}"
            src = directory / (key + ".ptx")
            cubin = src.with_suffix(".cubin")
            src.write_text(source)
            command = [ptxas, "-v", "-Werror", f"-O{level}", "-arch=sm_" + arch,
                       src, "-o", cubin]
            src.with_suffix(".argv.json").write_text(json.dumps(list(map(str, command))))
            assemble(command, src.with_suffix(".log"))
            sass = run(dump, "--dump-sass", "--function", entry, cubin)
            src.with_suffix(".sass").write_text(sass)
            resources = run(dump, "--dump-resource-usage", cubin)
            src.with_suffix(".resources").write_text(resources)
            if entry not in resources:
                raise ValueError(f"{entry}: missing resource usage")
            # Deliberately disable #66 timing aliases. Every arm runs every round.
            builds[key] = dict(entry=entry, cubin=str(cubin), sass_key=None,
                               code_sha256=code_hash(sass, entry),
                               ptx_sha256=sha256(src.read_bytes()).hexdigest())
    return builds


def comparisons(builds):
    result = {}
    for level in LEVELS:
        def digest(arm):
            return builds[f"{arm}_O{level}"]["code_sha256"]
        result[f"O{level}"] = {
            f"{a}_vs_{b}": "same" if digest(a) == digest(b) else "different"
            for a, b in combinations(ARMS, 2)}
    return result


def write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--tool", choices=["all", *SOURCES], default="all")
    args = parser.parse_args()
    if args.rounds < 8 or args.rounds % 8:
        parser.error("use a positive multiple of eight rounds for balanced rotation")
    if not eligible(socket.gethostname(), os.environ):
        parser.error("excluded node or partition")
    if any(os.getenv(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
                                  "CUDA_FORCE_PTX_JIT", "CUDA_FORCE_JIT")):
        parser.error("remove injected compiler flags and forced JIT settings")
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(job=os.getenv("SLURM_JOB_ID"), rounds=args.rounds, cases={},
                  experiment="non-MMA controls")
    try:
        found = shutil.which("nvcc")
        if not found:
            raise ValueError("put a CUDA 13.3+ toolkit bin directory on PATH")
        nvcc = Path(found).resolve(strict=True)
        ptxas, dump = nvcc.with_name("ptxas"), nvcc.with_name("cuobjdump")
        for tool in (nvcc, ptxas, dump):
            report[tool.name] = run(tool, "--version")
        if not all(supported(report[k]) for k in ("nvcc", "ptxas")):
            raise ValueError("CUDA 13.3+ required for nvcc and ptxas")
    except (OSError, RuntimeError, ValueError) as error:
        write(out / "unavailable.json", dict(report, status="unavailable", reason=str(error)))
        parser.error(str(error))
    device = Device()
    try:
        report["device"] = device.info
        for tool, path in SOURCES.items():
            if args.tool not in (tool, "all"):
                continue
            src = out / (tool + ".ptx")
            command = [nvcc, "-O3", "-std=c++17", "--ptx", "-arch=compute_" + device.arch,
                       ROOT / path, "-o", src]
            write(src.with_suffix(".argv.json"), list(map(str, command)))
            run(*command)
            ptx = src.read_text()
            cases = [jet2()] if tool == "jet2" else (mmseqs(k) for k in (2, 4, 6, 8, 12, 16))
            for case in cases:
                directory = out / case.symbol
                builds = build(case, ptx, device.arch, directory, ptxas, dump)
                changes = comparisons(builds)
                write(directory / "assembly.json", changes)
                with device.prepare(case, builds) as launch:
                    record = measure(builds, launch, case.expected.tobytes(), args.rounds)
                record["sass"] = changes
                report["cases"][case.symbol] = record
                write(directory / "result.json", record)
                print(case.symbol, "byte-exact", json.dumps(changes), flush=True)
    finally:
        device.close()
    write(out / "summary.json", report)


if __name__ == "__main__":
    main()

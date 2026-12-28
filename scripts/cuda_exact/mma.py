"""Opt-in WMMA entry experiment for the CataPro and Squidly CUDA encoders."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess

from compare import ROOT, decode, device, eligible
from diagnose import difference

# Bit 0 changes the entry spelling, bit 1 enables the explicit directive.
ARMS = ("plain", "cutlass", "pragma", "both")
TARGETS = {"catapro": ("catapro_cuda.cu", "k_t5_flash_attn_wmma", 4),
           "squidly": ("esm2_cuda.cu", "k_esm2_flash_attn_wmma", 2)}
PRAGMA = re.compile(r'\.pragma\s+"mma_throughput"\s*;')


def allowed_node(excluded, host, env):
    names = " ".join((host, env.get("SLURM_CLUSTER_NAME", ""), env.get("SLURM_PARTITION", "")))
    return eligible("puma", names, env) and eligible(excluded, names, env)


def native_code(arch):
    match = re.fullmatch(r"sm_([1-9]\d{1,2})(a?)", arch)
    if not match or int(match[1]) < 80:
        raise ValueError("use one native SM80+ target, e.g. sm_90 or sm_90a")
    return f"-gencode=arch=compute_{arch[3:]},code={arch}"


def verify_ptx(ptx, target, count, arm, arch):
    """Match complete entry bodies, including nested scopes and vector operands."""
    ptx = re.sub(r"//[^\n]*|/\*.*?\*/", "", ptx, flags=re.S)
    version = re.search(r"\.version\s+(\d+)\.(\d+)", ptx)
    if not version or tuple(map(int, version.groups())) < (9, 3):
        raise ValueError("PTX 9.3 or later required")
    if re.findall(r"(?m)^\s*\.target\s+(\w+)", ptx) != [arch]:
        raise ValueError(f"expected a single retained PTX target {arch}")
    entries = {}
    expected = ("cutlass_" if arm & 1 else "") + target
    for match in re.finditer(r"\.entry\s+([\w$]+)[^{;]*\{", ptx):
        name = match[1]
        if target not in name:
            if "cutlass" in name:
                raise ValueError(f"unrelated tagged entry {name}")
            continue
        if expected not in name or name.count("cutlass") != int(bool(arm & 1)):
            raise ValueError(f"incorrect entry spelling {name}")
        depth = 1
        for brace in re.finditer(r"[{}]", ptx[match.end():]):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                body = ptx[match.end():match.end() + brace.start()]
                break
        else:
            raise ValueError(f"unclosed entry {name}")
        if len(PRAGMA.findall(body)) != int(bool(arm & 2)):
            raise ValueError(f"incorrect pragma count in {name}")
        if not re.search(r"\b(?:wmma\.)?mma\.sync\.", body):
            raise ValueError(f"no MMA instructions in {name}")
        key = name.replace(f"{len(expected)}{expected}", target)
        if key in entries:
            raise ValueError(f"duplicate entry {name}")
        entries[key] = name
    if len(entries) != count or len(PRAGMA.findall(ptx)) != (count if arm & 2 else 0):
        raise ValueError("missing specializations or stray throughput directive")
    return entries


def inspect_sass(sass, resources, entries):
    parts = re.split(r"(?m)^\s*Function\s*:\s*(\S+)", sass)
    kernels = dict(zip(parts[1::2], parts[2::2]))
    if len(kernels) != len(parts[1::2]) or not set(entries.values()) <= kernels.keys():
        raise ValueError("ambiguous or missing native kernels")
    result = {}
    for symbol, body in kernels.items():
        # Include both halves of each encoded instruction, including control bits.
        words = re.findall(r"/\*\s*0x([a-fA-F0-9]{16})\s*\*/", body)
        if not words or len(words) % 2:
            raise ValueError(f"missing instruction encoding for {symbol}")
        digest = hashlib.sha256(bytes.fromhex("".join(words))).hexdigest()
        if symbol in entries.values():
            if not re.search(r"\bHMMA\.", body) or symbol not in resources:
                raise ValueError(f"missing HMMA or resource record for {symbol}")
        result[symbol] = digest
    return dict(target={key: result[name] for key, name in entries.items()},
                other={k: v for k, v in result.items() if k not in entries.values()})


def build(args, compiler, root, level, arm):
    source, target, count = TARGETS[args.tool]
    src = ROOT / "tools" / (args.tool + "-fast") / "csrc" / source
    root.mkdir()
    library = root / "probe.so"
    flags = [f"-DFASTBIO_MMA_EXPERIMENT={level * 10 + arm}"]
    if arm & 1:
        flags.append(f"-D{target}=cutlass_{target}")
    if arm & 2:
        flags.append("-DFASTBIO_MMA_PRAGMA")
    cmd = [compiler, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           native_code(args.arch), f"-Xptxas=-O{level},-v", "--keep", "--keep-dir", str(root),
           "-DFASTBIO_EXACT_TUNE", *flags, "-I", str(Path(__file__).resolve().parent),
           "-I", str(args.tune_dir.resolve()), str(src), "-lcublasLt", "-lcudart",
           "-o", str(library)]
    (root / "command.json").write_text(json.dumps(cmd))
    with (root / "build.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    (ptx,) = root.glob("*.ptx")
    entries = verify_ptx(ptx.read_text(), target, count, arm, args.arch)

    def dump(option):
        data = subprocess.check_output(["cuobjdump", "--dump-" + option, library], text=True)
        (root / (option + ".txt")).write_text(data)
        return data

    code = inspect_sass(dump("sass"), dump("resource-usage"), entries)
    return dict(entries=entries, ptxas=level, arm=ARMS[arm], **code)


def receipt(log, args, identity):
    rows = decode(log, 0, int(not args.no_graphs))
    rows["device"] = device(log, args.arch)
    marks = re.findall(r"^fastbio_mma arm=(\d+) precision=(\S+)$", log, re.M)
    if set(marks) != {(str(identity), args.precision)} or "exact_tune tag=" in log:
        raise ValueError("unexpected probe, precision or Lt tuning")
    plans = re.findall(r"^fastbio_lt incumbent=.+$", log, re.M)
    natural = re.findall(r"^fastbio_lt natural=(\d+)$", log, re.M)
    extra = re.findall(r"^fastbio_mma stages=.+$", log, re.M)
    if (len(plans) != len(extra) or len(plans) < 4 or len(plans) % 4 or len(plans) != len(natural) or
            any(not p.endswith(f"fixed={int(args.fixed_first)}") for p in plans)):
        raise ValueError("missing Lt incumbent diagnostics")
    dispatch = re.findall(r"^fastbio_mma launches=(\d+) layers=(\d+) width=(\d+) "
                          r"tokens=(\d+) bucket=(\d+) graph=(\d)$", log, re.M)
    if len(dispatch) != len(rows["checked"]):
        raise ValueError("missing or duplicate WMMA dispatch receipt")
    widths = (64, 128) if args.tool == "catapro" else (64,)
    for data in dispatch:
        launches, layers, width, tokens, bucket, graph = map(int, data)
        if (not launches or launches != layers or width not in widths or
                not 0 < tokens <= bucket or graph != int(not args.no_graphs)):
            raise ValueError("WMMA dispatch does not match the requested encoder")
    return dict(rows, plans=list(zip(plans, extra)), natural=natural, dispatch=dispatch)


def run(args, root, identity, index):
    name = args.tool.upper()
    env = dict(os.environ, CUDA_EXACT_TUNE="1", CUDA_EXACT_ALGOS="16",
               FASTBIO_EXACT_CONTROL="1", FASTBIO_EXACT_FIXED_FIRST=str(int(args.fixed_first)),
               CUDA_DISABLE_PTX_JIT="1", CUDA_DISABLE_JIT="1")
    env[name + "_CUDA_LIB"] = str(root / "probe.so")
    env.pop(name + "_DISABLE_GRAPHS", None)
    if args.no_graphs:
        env[name + "_DISABLE_GRAPHS"] = "1"
    cat = args.tool == "catapro"
    entry = ["embed", "--prott5-weights"] if cat else ["--embed-only", "--esm2-weights"]
    output = root / (str(index) + (".npy" if cat else ".bin"))
    raw = root / f"{index}.raw"
    env["FASTBIO_MMA_RAW"] = str(raw)
    log = root / f"{index}.log"
    with log.open("x") as stream:
        subprocess.run([args.cli.resolve(), *entry, args.weights, "--device", "cuda",
                        "--precision", args.precision, "-i", args.input, "-o", output],
                       env=env, stderr=stream, check=True)
    row = receipt(log.read_text(), args, identity)
    if not output.stat().st_size or raw.stat().st_size != sum(row["checked"]):
        raise ValueError("empty output or incomplete raw encoder data")
    return dict(row, build=root.name, raw=str(raw), output=str(output))


def compare_rows(anchor, row):
    mismatches = {key: True for key in ("device", "checked", "plans", "dispatch") if anchor[key] != row[key]}
    for key in ("raw", "output"):
        diff = difference(Path(anchor[key]), Path(row[key]))
        if diff is not None:
            mismatches[key] = diff
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=TARGETS)
    for name in ("cli", "input", "weights", "tune-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arch", required=True, help="native architecture, e.g. sm_90")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--fixed-first", action="store_true", help="diagnostic only")
    parser.add_argument("--exclude-node", required=True)
    args = parser.parse_args()
    if not allowed_node(args.exclude_node, socket.gethostname(), os.environ):
        parser.error("excluded host or partition")
    native_code(args.arch)
    if any(os.getenv(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS",
                                  "CUDA_FORCE_PTX_JIT", "CUDA_FORCE_JIT")):
        parser.error("remove injected compiler flags and forced JIT settings")
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    compiler = os.environ.get("NVCC", "nvcc")
    try:
        version = subprocess.check_output([compiler, "--version"], text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        version = str(error)
    release = re.search(r"release (\d+)\.(\d+)", version)
    if not release or tuple(map(int, release.groups())) < (13, 3):
        reason = "CUDA 13.3 or later required for the eight-arm matrix"
        status = dict(tool=args.tool, job=os.getenv("SLURM_JOB_ID"), nvcc=version,
                      status="unavailable", reason=reason, skipped=8, runs=[])
        (out / "unavailable.json").write_text(json.dumps(status, indent=2) + "\n")
        parser.error(reason)
    builds, runs = {}, []
    report = dict(tool=args.tool, precision=args.precision, graph=not args.no_graphs,
                  arch=args.arch, job=os.getenv("SLURM_JOB_ID"), nvcc=version,
                  diagnostic=args.fixed_first, builds=builds, runs=runs)
    for level in (3, 2):
        for arm, name in enumerate(ARMS):
            label = f"O{level}-{name}"
            code = builds[label] = build(args, compiler, out / label, level, arm)
            control = builds[f"O{level}-plain"]
            if code["target"].keys() != control["target"].keys() or code["other"] != control["other"]:
                raise ValueError(f"{label} changed the kernel set or unrelated instructions")
    (out / "builds.json").write_text(json.dumps(builds, indent=2))
    # Reverse the order on the second pass. Keep both controls even on drift.
    for level in (3, 2):
        for index, arm in enumerate((0, 1, 2, 3, 3, 2, 1, 0)):
            root = out / f"O{level}-{ARMS[arm]}"
            row = run(args, root, level * 10 + arm, index)
            row["mismatches"] = compare_rows(runs[0], row) if runs else {}
            runs.append(row)
    report["consistent"] = not any(r["mismatches"] for r in runs)
    if report["consistent"] and not args.fixed_first:
        report["encoder_ms_median"] = {
            label: statistics.median(r["sum_ms"] for r in runs if r["build"] == label)
            for label in builds}
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["consistent"]:
        raise ValueError("replay or Lt plan drift. See comparison.json")
    print("Fixed diagnostic only" if args.fixed_first else "Exact matrix replay", out)


if __name__ == "__main__":
    main()

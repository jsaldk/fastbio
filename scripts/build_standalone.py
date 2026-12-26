#!/usr/bin/env python3
"""Build a Linux x86-64 ELF per native FastBio tool, using trusted local CUDA shims."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCATOR = ROOT / "scripts/standalone/locator.rs"
# Only replace the executable lookup in the CUDA loader. Other uses (argv,
# models, resources, subprocesses) must continue to refer to the real binary.
LOOKUP = re.compile(r'(?:std::)?env::current_exe\(\)|std::fs::read_link\("/proc/self/exe"\)')
SHIM = re.compile(r'\blib\w+_cuda(?:_cu1[23]|1[23])?\.so\b')
SPECIAL = {
    "snap-fast": "src/simd.rs",
    "squidly-fast": "src/esm2.rs",
    "mafft-fast": "crates/mafft-align/src/cuda.rs",
}
LOADER = re.compile(r'(?:gpu(?:/loader)?|cuda(?:_loader|_engine|_shim|_dl|_ffi)?|ffi)\.rs')


def inventory():
    return {p.parent.name: p.parent for p in sorted((ROOT / "tools").glob("*/Cargo.toml"))}


def inspect_tool(src):
    """Return one reviewed CUDA locator and its accepted library names, or CPU-only."""
    if src.name == "jet2-fast":
        return Path("src/cuda.rs"), ["libjet2_pairs.so"]
    if src.name in SPECIAL:
        paths = [Path(SPECIAL[src.name])]
    else:
        paths = [p.relative_to(src) for p in (src / "src").rglob("*.rs")
                 if LOADER.fullmatch(p.relative_to(src / "src").as_posix())]
    matches = []
    for path in paths:
        code = (src / path).read_text()
        names = sorted(set(SHIM.findall(code)))
        if src.name == "snap-fast":
            names = sorted(set(SHIM.findall((src / "csrc/snap_simd_dispatch.c").read_text())))
        if names:
            matches.append((path, names))
    # A sparse checkout can omit kernels but retain a CUDA-capable loader.
    # Conversely never silently downgrade an unfamiliar kernel tree to CPU.
    if not matches and not any(p for p in src.rglob("*.cu") if "target" not in p.relative_to(src).parts):
        return None, []
    if len(matches) != 1 or len(LOOKUP.findall((src / matches[0][0]).read_text())) != 1:
        raise ValueError(f"{src.name}: expected exactly one CUDA loader lookup, review before packaging")
    return matches[0]


def validate_elf(path, library):
    with path.open("rb") as file:
        header = file.read(64)
    if (len(header) != 64 or header[:7] != b"\x7fELF\x02\x01\x01"
            or header[18:20] != b"\x3e\x00" or header[16:18] not in (b"\x02\x00", b"\x03\x00")
            or (library and header[16:18] != b"\x03\x00")):
        raise ValueError(f"{path}: expected an x86-64 ELF")
    dynamic = subprocess.check_output(["readelf", "-ldW", path], text=True, env=dict(os.environ, LC_ALL="C"))
    if library:
        if "DYNAMIC" not in dynamic or "INTERP" in dynamic or " PIE" in dynamic:
            raise ValueError(f"{path}: expected a shared object")
    elif re.search(r'NEEDED.*\[lib(?:\w*_cuda|jet2_pairs|cu(?:da|blas|fft|rand|solver|sparse)|nvrtc)', dynamic):
        raise ValueError(f"{path}: direct CUDA dependency would break CPU fallback")


def select_shims(root, names, dual):
    selected = []
    for name in names:
        candidates = [p for p in (root / name, root / "bin" / name, root / "lib" / name) if p.is_file()]
        if not candidates:
            continue
        first = candidates[0]
        if any(not p.samefile(first) and p.read_bytes() != first.read_bytes() for p in candidates[1:]):
            raise ValueError(f"conflicting copies of {name}")
        validate_elf(first, True)
        selected.append(first)
    if names and not selected:
        raise ValueError("missing CUDA shim, expected one of " + ", ".join(names))
    if dual and len(names) > 1 and {p.name.endswith("12.so") for p in selected} != {False, True}:
        raise ValueError("both CUDA 12 and 13 shims required")
    return selected


def prepare(src, work, loader, shims):
    crate = work / src.name
    shutil.copytree(src, crate, ignore=shutil.ignore_patterns("target", ".git", "*.so"))
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"))
    if not shims:
        return crate, env
    # Stage only explicitly recognized files. Never interpolate caller paths into Rust.
    entries = []
    for path in shims:
        shutil.copyfile(path, work / path.name)
        entries.append(f'("{path.name}", include_bytes!("{path.name}") as &[u8])')
    data = work / "shims.rs"
    data.write_text("&[\n" + ",\n".join(entries) + "\n]\n")
    env.update(FASTBIO_SHIM_BYTES=str(data), FASTBIO_SHIM_LOCATOR=str(LOCATOR))
    if src.name != "jet2-fast":
        target = crate / loader
        code, count = LOOKUP.subn('include!(env!("FASTBIO_SHIM_LOCATOR"))', target.read_text())
        if count != 1:
            raise ValueError(f"{src.name}: ambiguous loader")
        target.write_text(code)
    return crate, env


def build(src, loader, shims, output):
    binary = "mkdssp-fast" if src.name == "dssp-fast" else src.name
    with tempfile.TemporaryDirectory(prefix="fastbio-build-", dir=output) as temp:
        work = Path(temp)
        crate, env = prepare(src, work, loader, shims)
        command = ["cargo", "build", "--release", "--bin", binary]
        if (crate / "Cargo.lock").exists():
            command.append("--locked")
        if src.name == "jet2-fast":
            command.extend(["--features", "standalone-cuda"])
        subprocess.run(command, cwd=crate, env=env, check=True, stdout=sys.stderr)
        exe = work / "target/release" / binary
        validate_elf(exe, False)
        data = exe.read_bytes()
        for shim in shims:
            if shim.read_bytes() not in data:
                raise ValueError(f"{src.name}: missing embedded {shim.name}")
        dest = output / f"{src.name}-linux-x86_64"
        exe.replace(dest)
        return {"asset": dest.name, "binary": binary, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tools", nargs="*", help="canonical names, defaults to every native crate")
    parser.add_argument("--list", action="store_true", help="audit loaders without building")
    parser.add_argument("--shims", type=Path, default=ROOT / "dist/bin", help="trusted build or release directory")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/standalone")
    parser.add_argument("--require-dual", action="store_true", help="require both variants for dual loaders")
    args = parser.parse_args()
    tools = inventory()
    if not args.list and (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("Linux x86_64 required")
    if not tools or set(args.tools) - tools.keys():
        parser.error("missing tool source, use --list to inspect this checkout")
    output = args.out.resolve()
    if any(output.is_relative_to(src) for src in tools.values()):
        parser.error("--out must be outside the tool sources")
    try:
        for name in dict.fromkeys(args.tools or tools):
            src = tools[name]
            loader, names = inspect_tool(src)
            record = {"tool": name, "loader": str(loader) if loader else None, "accepted": names}
            if not args.list:
                shims = select_shims(args.shims.resolve(), names, args.require_dual)
                output.mkdir(exist_ok=True, parents=True)
                record["embedded"] = [s.name for s in shims]
                record.update(build(src, loader, shims, output))
            print(json.dumps(record), flush=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{name}: {error}\n")


if __name__ == "__main__":
    main()

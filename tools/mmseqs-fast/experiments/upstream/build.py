#!/usr/bin/env python3
"""Build a native MMseqs2 compiler arm, training PGO only on separate queries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time

REV = "8cc5ce367b5638c4306c2d7cfc652dd099a4643f"
WORKFLOWS = {"easy-search": ["--prefilter-mode", "0"],
             "easy-linsearch": ["--seed-sub-mat", "blosum62.out"]}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def query_keys(path):
    # Check sequence overlap even when names differ or FASTA wrapping changes.
    ids, seqs = set(), set()
    seq = None
    with path.open("rb") as f:
        for line in f:
            if line.startswith(b">"):
                if seq is not None:
                    if not seq:
                        raise ValueError(f"empty sequence in {path}")
                    seqs.add(hashlib.sha256(seq).digest())
                if not line[1:].split():
                    raise ValueError(f"missing FASTA ID in {path}")
                ids.add(line[1:].split()[0])
                seq = bytearray()
            elif line.strip():
                if seq is None:
                    raise ValueError(f"expected uncompressed FASTA in {path}")
                seq.extend(b"".join(line.split()).upper())
    if not seq:
        raise ValueError(f"empty FASTA or sequence in {path}")
    seqs.add(hashlib.sha256(seq).digest())
    return ids, seqs


def disjoint(train, evaluation):
    ids, seqs = query_keys(train)
    for path in evaluation:
        other_ids, other_seqs = query_keys(path)
        if ids & other_ids or seqs & other_seqs:
            raise ValueError(f"training overlaps evaluation in {path}")


def check_rev(src):
    head = sp.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    if head != REV or sp.check_output(["git", "-C", src, "status", "--porcelain"]):
        raise ValueError("use a clean upstream checkout of MMseqs2 18-8cc5c")


def settings(compiler, jobs, profiles, phase):
    flags = ["-O3", "-DNDEBUG"]
    extra = []
    if compiler == "gcc":
        flags.append(f"-flto={jobs}")
        if phase == "generate":
            flags += [f"-fprofile-generate={profiles}", "-fprofile-update=atomic"]
        elif phase == "use":
            flags += [f"-fprofile-use={profiles}", "-fprofile-correction"]
    else:
        flags.append("-flto=thin")
        extra = [f"-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld -Wl,--thinlto-jobs={jobs}"]
        if phase == "generate":
            flags += ["-fprofile-instr-generate", "-fprofile-update=atomic"]
        elif phase == "use":
            flags += [f"-fprofile-instr-use={profiles / 'merged.profdata'}",
                      "-Werror=profile-instr-out-of-date"]
    return ["-DCMAKE_" + lang + "_FLAGS_RELEASE=" + " ".join(flags)
            for lang in ("C", "CXX")] + extra


def run(cmd, log, env):
    with log.open("ab") as out:
        out.write(("+ " + " ".join(map(str, cmd)) + "\n").encode())
        out.flush()
        sp.run(cmd, check=True, stdout=out, stderr=sp.STDOUT, env=env)


def train(exe, compiler, profiles, work, queries, target, threads, env):
    env = dict(env, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    if compiler == "clang":
        env["LLVM_PROFILE_FILE"] = str(profiles / "%m-%p.profraw")
    for mode, flags in WORKFLOWS.items():
        out = work / (mode + ".m8")
        run([exe, mode, queries, target, out, work / (mode + ".tmp"),
             "--threads", str(threads), *flags], work / (mode + ".log"), env)
        if not out.stat().st_size:
            raise RuntimeError(f"empty PGO workload for {mode}")
    suffix = "*.gcda" if compiler == "gcc" else "*.profraw"
    data = [p for p in profiles.rglob(suffix) if p.stat().st_size]
    if not data:
        raise RuntimeError(f"no {compiler} profiles generated")
    if compiler == "clang":
        run(["llvm-profdata", "merge", "-o", profiles / "merged.profdata", *data],
            work / "merge.log", env)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", choices=("gcc", "clang"), required=True)
    for arg in ("src", "train", "target", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--evaluation", action="append", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--lto-only-control", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.jobs <= args.threads:
        parser.error("require 1 <= jobs <= threads")
    src, root = args.src.resolve(), args.out.resolve()
    if any(c.isspace() for c in str(root)):
        parser.error("profile directory must have no whitespace")
    check_rev(src)
    disjoint(args.train, args.evaluation)
    cc, cxx = (("gcc", "g++") if args.compiler == "gcc" else ("clang", "clang++"))
    env = dict(os.environ, CC=cc, CXX=cxx)
    for key in ("CFLAGS", "CXXFLAGS", "LDFLAGS", "LLVM_PROFILE_FILE", "GCOV_PREFIX",
                "GCOV_PREFIX_STRIP", "MMSEQS_NUM_THREADS", "RUNNER"):
        env.pop(key, None)
    root.mkdir(parents=True, exist_ok=False)
    profiles, build = root / "profiles", root / "build"
    profiles.mkdir()
    manifest = dict(revision=REV, compiler=sp.check_output([cxx, "--version"], text=True),
                    jobs=args.jobs, threads=args.threads, training=digest(args.train),
                    target=digest(args.target), evaluation=[digest(f) for f in args.evaluation],
                    phases={})
    # Both GCC passes must use identical object paths for .gcda lookup.
    phases = (["control"] if args.lto_only_control else []) + ["generate", "use"]
    for phase in phases:
        cmd = ["cmake", "-G", "Ninja", "-S", src, "-B", build,
               "-DCMAKE_BUILD_TYPE=Release", "-DNATIVE_ARCH=1", "-DREQUIRE_OPENMP=1",
               "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
               *settings(args.compiler, args.jobs, profiles, phase)]
        start = time.monotonic()
        log = root / (phase + ".log")
        run(cmd, log, env)
        run(["cmake", "--build", build, "--target", "mmseqs", "-j", str(args.jobs)], log, env)
        exe = build / "src/mmseqs"
        duration = time.monotonic() - start
        record = dict(seconds=duration, binary=digest(exe), cmake=list(map(str, cmd)))
        manifest["phases"][phase] = record
        if phase == "generate":
            record["profile_files"] = train(exe, args.compiler, profiles, root, args.train,
                                            args.target, args.threads, env)
        else:
            if sp.check_output([exe, "version"], env=env, text=True).strip() != REV:
                raise RuntimeError("version mismatch")
            if phase == "use":
                if record["binary"] == manifest["phases"]["generate"]["binary"]:
                    raise RuntimeError("instrumented binary was not rebuilt")
                if args.compiler == "gcc":
                    for line in log.read_text(errors="replace").splitlines():
                        if "missing-profile" in line and any(s in line for s in (
                                "QueryMatcher.cpp", "kmersearch.cpp", "Sequence.cpp")):
                            raise RuntimeError("GCC missing a core profile: " + line)
            shutil.copy2(exe, root / ("mmseqs" if phase == "use" else "mmseqs-lto"))
        (root / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    check_rev(src)


if __name__ == "__main__":
    main()

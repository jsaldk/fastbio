"""Reproducible CLI contracts. --self-test checks the oracle, never certifies fastgz."""
import argparse
import gzip
import hashlib
import json
import random
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path


EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
SOURCE = Path(__file__).resolve().parents[2] / "tools" / "fastgz"


class Mismatch(Exception):
    """Contract failure, distinct from a failure to build or run the test."""


def require(condition, reason):
    if not condition:
        raise Mismatch(reason)


def bgzf_block(raw):
    # Independent reference, also used to exercise the reader without its writer.
    c = zlib.compressobj(wbits=-15)
    payload = c.compress(raw) + c.flush()
    return (EOF[:16] + struct.pack("<H", len(payload) + 25) + payload
            + struct.pack("<II", zlib.crc32(raw), len(raw)))


def verify(encoded, raw, bgzf):
    """Check every output byte, and each BGZF length field independently of DEFLATE."""
    require(encoded, "missing stream")
    if bgzf:
        require(encoded.endswith(EOF), "missing BGZF EOF")
        pos = 0
        while pos < len(encoded):
            header = encoded[pos:pos + 18]
            require(header[:4] == EOF[:4] and header[10:16] == EOF[10:16]
                    and len(header) == 18, f"invalid BGZF header at {pos}")
            size = int.from_bytes(header[16:], "little") + 1
            d = zlib.decompressobj(31)
            data = d.decompress(encoded[pos:pos + size], 65537)
            require(d.eof and not d.unused_data and pos + size <= len(encoded)
                    and len(data) <= 65536, f"invalid BGZF extent at {pos}")
            pos += size
    require(gzip.decompress(encoded) == raw, "payload mismatch")


def flip(data, index):
    corrupted = bytearray(data)
    corrupted[index] ^= 1
    return bytes(corrupted)


def controls(seed):
    # Different RNG stream from the test corpus. The first three mutations still
    # produce well-formed BGZF and pass ordinary gzip integrity checks.
    rng = random.Random(seed ^ 0xA04D)
    x, y = rng.randbytes(997), rng.randbytes(1013)
    a, b = bgzf_block(x), bgzf_block(y)
    good = a + b + EOF
    verify(good, x + y, True)
    variants = {"drop": a + EOF, "duplicate": a + a + b + EOF, "swap": b + a + EOF,
                "crc": flip(a, -8) + b + EOF, "isize": flip(a, -4) + b + EOF,
                "bsize": flip(good, 16), "no_eof": a + b, "truncated": good[:-1]}
    for name, mutant in variants.items():
        try:
            verify(mutant, x + y, True)
        except (Mismatch, zlib.error, gzip.BadGzipFile, EOFError):
            continue
        raise Mismatch(f"oracle accepted {name}")
    return list(variants)


def run(argv, data, reject=False):
    p = subprocess.run(argv, input=data, capture_output=True, timeout=15)
    # Never count a panic, timeout or CLI usage error as detection.
    if p.returncode not in (0, 1):
        raise RuntimeError(f"{argv}: exit {p.returncode}, {p.stderr[:200]!r}")
    require(p.returncode == int(reject),
            f"{argv}: expected exit {int(reject)}, got {p.returncode}, {p.stderr[:200]!r}")
    return p.stdout


def exercise(binary, seed, directory):
    rng = random.Random(seed)
    witness = hashlib.sha256()
    sizes = [0, 1, 65279, 65280, 65281, 65535, 65536, 65537, 131072, 524289]
    sizes.extend(rng.randrange(1, 200000) for _ in range(6))
    path = directory / "input.gz"
    total = checks = 0
    for i, size in enumerate(sizes):
        raw = rng.randbytes(size)
        if i % 3 == 0 and size < 524289:
            raw = (b"abc\0" * (size // 4 + 1))[:size]
        witness.update(struct.pack("<Q", size) + raw)
        total += size
        for bgzf in (False, True):
            # A different partitioning of the same bytes must preserve decoded output.
            def wrap(data):
                return bgzf_block(data) if bgzf else gzip.compress(data, mtime=0)
            segments = [wrap(raw[p:p + 16384]) for p in range(0, size, 16384)] or [wrap(b"")]
            fixture = b"".join(segments) + (EOF if bgzf else b"")
            verify(fixture, raw, bgzf)
            if size == 524289:
                require(len(fixture) >= 128 * 1024, "fixture misses parallel threshold")
            for threads in ((1, 4) if binary else (1,)):
                cmd = [binary, "-p", str(threads)] if binary else ["gzip", "-n"]
                if binary or not bgzf:
                    flags = ["--bgzf"] if bgzf else []
                    if binary and not bgzf:
                        flags += ["-b", "16K"]
                    result = run([*cmd, "-c", ("-1", "-6", "-9")[i % 3], *flags], raw)
                    verify(result, raw, bgzf)
                    require(run(["gzip", "-dc"], result) == raw, "GNU gzip disagreement")
                    checks += 1
                path.write_bytes(fixture)
                # A named file, not redirected stdin, exercises native parallel scan.
                for args, payload in (([], fixture), ([path], b"")):
                    require(run([*cmd, "-dc", *args], payload) == raw, f"decode n={size}")
                    require(run([*cmd, "-t", *args], payload) == b"", "unexpected test output")
                    checks += 2
                if size == 524289:
                    # First member faults test error propagation with later work pending.
                    for bad in (flip(fixture, len(segments[0]) - 8),
                                flip(fixture, len(segments[0]) - 4), fixture[:-1]):
                        path.write_bytes(bad)
                        for mode in ("-dc", "-t"):
                            run([*cmd, mode], bad, reject=True)
                            run([*cmd, mode, path], b"", reject=True)
                            checks += 2
    return dict(cases=len(sizes), bytes=total, workload_sha256=witness.hexdigest(), checks=checks)


def mixed_members(binary, directory):
    """Keep the buffered suffix when switching from BGZF to ordinary gzip."""
    data = bgzf_block(b"head") + EOF + gzip.compress(b"tail", mtime=0)
    require(run(["gzip", "-dc"], data) == b"headtail", "mixed reference")
    path = directory / "mixed.gz"
    checks = 0
    for candidate, reject in ((data, False), (data[:-1], True), (flip(data, -8), True)):
        path.write_bytes(candidate)
        for threads in (1, 4):
            for args, payload in (([], candidate), ([path], b"")):
                decoded = run([binary, "-dc", "-p", str(threads), *args], payload, reject)
                if not reject:
                    require(decoded == b"headtail", "lost mixed member")
                checks += 1
    return checks


def mutate_native(directory):
    """Build single-site source mutants offline, after a successful clean build."""
    crate = directory / "mutants"
    shutil.copytree(SOURCE / "src", crate / "src")
    for filename in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(SOURCE / filename, crate)
    source = crate / "src" / "gzip.rs"
    original = source.read_text()
    binary = crate / "target" / "debug" / "fastgz"

    def build(code):
        source.write_text(code)
        subprocess.run(["cargo", "build", "--locked", "--offline", "-j", "2",
                        "--target-dir", "target"], cwd=crate, check=True, timeout=180)

    raw = b"held-out framing check" * 123
    good = gzip.compress(raw, mtime=0)

    def test(name):
        if name == "bsize":
            verify(run([binary, "-c", "--bgzf", "-p", "1"], raw), raw, True)
        else:
            run([binary, "-t"], flip(good, -8 if name == "crc" else -4), reject=True)

    check = "actual_crc != expected_crc || isize_acc != expected_isize"
    sites = {"crc": (check, "isize_acc != expected_isize"),
             "isize": (check, "actual_crc != expected_crc"),
             "bsize": ("out[start + 16] = bytes[0];", "out[start + 16] = bytes[0] ^ 1;")}
    build(original)
    require(run([binary, "-dc"], good) == raw, "broken baseline")
    for name in sites:
        test(name)
    for name, (old, new) in sites.items():
        require(original.count(old) == 1, f"review changed mutation site {name}")
        build(original.replace(old, new))
        require(run([binary, "-dc"], good) == raw, f"invalid mutant {name}")
        try:
            test(name)
        except Mismatch:
            continue
        raise Mismatch(f"surviving source mutant {name}")
    return list(sites)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="GNU gzip reference only")
    mode.add_argument("--fastgz", type=Path, help="fastgz executable under test")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--mutate-native", action="store_true", help="also build Rust mutants")
    args = parser.parse_args()
    if args.mutate_native and not args.fastgz:
        parser.error("--mutate-native requires --fastgz")
    with tempfile.TemporaryDirectory() as temp:
        target = args.fastgz.resolve(strict=True) if args.fastgz else None
        report = dict(target="fastgz" if target else "GNU gzip reference", seed=args.seed,
                      oracle_rejections=controls(args.seed))
        if target:
            report["binary_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        report.update(exercise(target, args.seed, Path(temp)))
        if target:
            report["mixed_checks"] = mixed_members(target, Path(temp))
        if args.mutate_native:
            report["source_kills"] = mutate_native(Path(temp))
        print(json.dumps(report, sort_keys=True))

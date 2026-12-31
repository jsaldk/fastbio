"""Linux parity replay and paired warm input-only timing. No downloads."""
import argparse
import ctypes as c
import hashlib
from itertools import zip_longest
import json
import mmap
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time

BLOCK = 65536
HERE = Path(__file__).resolve().parent


def reference(data):
    out = bytearray((len(data) + 7) // 8)
    i = data.find(b"\n")
    while i >= 0:
        out[i // 8] |= 1 << (i % 8)
        i = data.find(b"\n", i + 1)
    return bytes(out)


def offsets(bitmap, base=0):
    """Expand set bits in input order without allocating an offset array."""
    for byte, bits in enumerate(bitmap):
        while bits:
            lowest = bits & -bits
            yield base + byte * 8 + lowest.bit_length() - 1
            bits ^= lowest


def iter_lf_offsets(stream, fn, chunk=BLOCK):
    """Yield zero-based LF offsets from a decoded binary reader, even on short reads."""
    if not 1 <= chunk <= BLOCK:
        raise ValueError("chunk must be between 1 and 65536")
    output = c.create_string_buffer((chunk + 7) // 8)
    base = 0
    while True:
        data = stream.read(chunk)
        if not data:
            return
        if fn(data, len(data), output) != 0:
            raise RuntimeError("native call failed")
        yield from offsets(output.raw[:(len(data) + 7) // 8], base)
        base += len(data)


def build(name, directory):
    path = directory / (name + ".so")
    if name == "asm":
        if platform.machine() != "x86_64" or "avx2" not in Path("/proc/cpuinfo").read_text().split():
            raise SystemExit("--asm requires Linux x86-64 AVX2")
    if name in ("asm", "memchr"):
        source = "avx2.S" if name == "asm" else "memchr.c"
        cmd = ["cc", "-O3", "-fPIC", "-shared", source]
    elif name == "rust":
        cmd = ["rustc", "--edition=2021", "-O", "--crate-type=cdylib", "bitmap.rs"]
    elif name == "cuda":
        cmd = ["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", "-DLF_BITMAP_CHECK", "bitmap.cu"]
    else:
        raise ValueError(name)
    subprocess.run([*cmd, "-o", path], cwd=HERE, check=True)
    fn = c.CDLL(str(path)).lf_bitmap
    fn.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p]
    fn.restype = c.c_int
    return fn


def check_buffer(fn, data, expected, output):
    if fn(data, len(data), output) != 0:
        raise RuntimeError("native call failed")
    if output.raw[:len(expected)] != expected:
        raise ValueError(f"bitmap mismatch for {len(data)} bytes")


def guarded_tails(fn, data):
    # Both pointers end immediately before an inaccessible page, including n=0.
    page = mmap.PAGESIZE
    libc = c.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [c.c_void_p, c.c_size_t, c.c_int]
    with mmap.mmap(-1, page * 4) as mem:
        addr = c.addressof(c.c_ubyte.from_buffer(mem))
        for end in (page, 3 * page):
            if libc.mprotect(addr + end, page, 0):
                raise OSError(c.get_errno(), "mprotect")
        stop = data.find(b"\n", 257)
        for n in range(258):
            part = data[stop + 1 - n:stop + 1] if stop >= 257 else data[:n]
            want = reference(part)
            src, dst = page - len(part), 3 * page - len(want)
            mem[src:page] = part
            mem[dst - 1:3 * page] = b"\xff" * (len(want) + 1)
            if fn(addr + src, len(part), addr + dst) != 0:
                raise RuntimeError(f"native tail call failed at {n}")
            if mem[dst - 1:3 * page] != b"\xff" + want:
                raise ValueError(f"tail mismatch for {len(part)} bytes")


def check_blood(directory, path, data, expected):
    project = directory / "blood"
    shutil.copytree(HERE / "blood", project)
    binary = directory / "linebits"
    subprocess.run(["blood", "build", "--release", "-o", binary], cwd=project, check=True)
    if subprocess.check_output([binary, path]) != expected:
        raise ValueError("Blood output mismatch")
    cut = directory / "cut"
    for size in (0, 1, 7, 8, 9, 31, 32, 33, 65535, 65536, 65537):
        part = data[-size:] if size else b""
        cut.write_bytes(part)
        if subprocess.check_output([binary, cut]) != reference(part):
            raise ValueError(f"Blood tail mismatch for {size}")


def measure(fn, data, output):
    # Input bytes stay alive throughout and the output buffer is reused.
    p = c.cast(c.c_char_p(data), c.c_void_p).value
    start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    for _ in range(8):
        for pos in range(0, len(data), BLOCK):
            if fn(p + pos, min(BLOCK, len(data) - pos), output) != 0:
                raise RuntimeError("native call failed during replay")
    cpu = time.process_time_ns() - cpu_start
    return (time.perf_counter_ns() - start) / 8, cpu / 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    for name in ("asm", "rust", "blood", "cuda"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    data = args.input.read_bytes()
    expected = reference(data)
    result = {
        "bytes": len(data), "lf": data.count(b"\n"), "chunk": BLOCK,
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "bitmap_sha256": hashlib.sha256(expected).hexdigest(), "passed": [],
    }
    output = c.create_string_buffer(BLOCK // 8)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        fns = {}
        for name in ("memchr", "asm", "rust", "cuda"):
            if name != "memchr" and not getattr(args, name):
                continue
            fn = fns[name] = build(name, directory)
            guarded_tails(fn, data)
            for pos in range(0, len(data), BLOCK):
                want = expected[pos // 8:(pos + BLOCK) // 8]
                check_buffer(fn, data[pos:pos + BLOCK], want, output)
            with args.input.open("rb") as stream:
                actual = iter_lf_offsets(stream, fn, BLOCK - 1)
                if any(a != b for a, b in zip_longest(actual, offsets(expected))):
                    raise ValueError(f"{name} unaligned chunk offset mismatch")
            result["passed"].append(name)
        if args.blood:
            check_blood(directory, args.input.resolve(), data, expected)
            result["passed"].append("blood")
        if data:
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
            for name in ("asm", "rust"):
                if name not in fns:
                    continue
                pairs = []
                for i in range(23):
                    order = ("memchr", name) if i % 2 == 0 else (name, "memchr")
                    times = {lane: measure(fns[lane], data, output) for lane in order}
                    if i >= 3:
                        pairs.append((*times["memchr"], *times[name]))
                result[name] = {
                    "ns_per_scan_ref_wall_cpu_candidate_wall_cpu": pairs,
                    "median_ratio": statistics.median(a / b for a, _, b, _ in pairs),
                    "median_cpu_ratio": statistics.median(a / b for _, a, _, b in pairs),
                    "median_memchr_ns": statistics.median(a for a, _, _, _ in pairs),
                    "median_candidate_ns": statistics.median(b for _, _, b, _ in pairs),
                }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

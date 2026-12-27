"""Check host I/O against the ABI test double, or run the real CUDA driver."""
import argparse
from pathlib import Path
import random
import struct
import subprocess


def check(exe, data, status, expected):
    p = subprocess.run([exe], input=data, capture_output=True, timeout=30)
    if (p.returncode, p.stdout, p.stderr) != (status, expected, b""):
        raise ValueError(f"status {p.returncode}, stdout {len(p.stdout)} bytes, stderr {p.stderr[:120]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--abi-only", action="store_true")
    args = parser.parse_args()
    exe = args.binary.resolve()
    for n in (0, 1, 767, 769):
        check(exe, bytes(n), 1, b"")
    if args.abi_only:
        pattern = bytes(range(256))*3
        check(exe, pattern, 0, pattern[:512])
        check(exe, bytes(768), 2, b"")
        print("PASS host ABI and I/O only, no device execution")
        return
    rng = random.Random(72)
    # Small positive integers give exactly representable sums. Include
    # one-hot rows to exercise every K position and the B transpose.
    for i in range(10):
        a = [rng.randint(1, 7) for _ in range(256)]
        if i == 0:
            a = [int(j//16 == j%16) for j in range(256)]
        bt = [rng.randint(1, 7) for _ in range(128)]
        result = [sum(a[16*m+k]*bt[16*n+k] for k in range(16))
                  for m in range(16) for n in range(8)]
        check(exe, struct.pack("<384e", *a, *bt), 0, struct.pack("<128f", *result))
    print("PASS 10 exact FP16-input integer tiles on device")


if __name__ == "__main__":
    main()

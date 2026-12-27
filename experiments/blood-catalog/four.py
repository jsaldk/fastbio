"""Run two command profiles on an immutable four-line FASTQ file."""
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile

from replay import run


def check_bounds(binaries):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"test.fq"
        for n in [1, 15, 16, 17, 31, 32, 33, 4095, 4096, 4097, 65537, 131062, 131063, 131064, 262150]:
            start = b"@id text\n" + b"N"*n + b"\n+id\n"
            expected = b">id text\n" + b"N"*n + b"\n"
            for payload, rc, result in [(b"!"*n, 0, expected), (b"!"*n + b"\n", 0, expected),
                                        (b"!"*(n-1), 1, b""), (b"!"*n + b"\n@broken", 1, b"")]:
                path.write_bytes(start+payload)
                for exe in binaries:
                    p = subprocess.run([exe, "fq2fa", path], capture_output=True, timeout=10)
                    if (p.returncode, p.stdout, p.stderr) != (rc, result, b""):
                        raise ValueError((exe.name, n, rc, p.returncode, len(p.stdout)))
        for exe in binaries:
            records = [b"a"*n for n in (71, 131063, 131064, 37, 300000, 65536, 65537)]
            data = b"".join(b"@x\n"+r+b"\n+\n"+b"!"*len(r)+b"\n" for r in records)
            target = b"".join(b">x\n"+r+b"\n" for r in records)
            for extra, code, want in [(b"", 0, target), (b"@bad\n", 1, b"")]:
                path.write_bytes(data+extra)
                p = subprocess.run([exe, "seq", "-A", path], capture_output=True, timeout=10)
                if (p.returncode, p.stdout, p.stderr) != (code, want, b""):
                    raise ValueError((exe.name, "oversize record or late failure"))
    print("CHECK 62 boundary and failure cases per candidate passed", flush=True)


def main(root, asm_only=False):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.environ.update(OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    arms = dict(asm=root/"convert-asm")
    if not asm_only:
        arms.update(blood=root/"convert", backport=root/"convert-rust")
    check_bounds(arms.values())
    failed = []
    for tool, cmd in [("seqtk-fast", ["seq", "-A"]), ("seqkit-fast", ["fq2fa"])]:
        programs = {"stock": root/tool/"bin"/tool, **arms}
        try:
            result = run(tool, programs, cmd+["in.fq"], root/"corpus")
        except (ValueError, RuntimeError, OSError) as exc:
            print("FATAL", tool, exc, flush=True)
            failed.append(tool)
            continue
        print("RESULT", json.dumps(result, separators=(",", ":")), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), "--asm-only" in sys.argv[2:])

"""Exercise the native launcher with real PDB encoding and a test-only aligner.

An optional second argument runs an additional comparison with a real aligner.
"""
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from fixtures import chain

STUB = r'''#!/usr/bin/env python3
import fcntl
import os
from pathlib import Path
import sys
Path("align-ran").touch()
args = sys.argv[1:]
if len(args) != 8 or args[2:6] != ["2", "3", "1", "0"]:
    raise ValueError(args)
for arg in args[:2] + args[6:]:
    p = Path(arg)
    if p.parent != Path("/proc/self/fd") or fcntl.fcntl(int(p.name), 1034) & 15 != 15:
        raise ValueError("unsealed or unexpected file " + arg)
    sys.stdout.buffer.write(p.read_bytes() + b"\0")
sys.exit(int(os.environ["ALIGN_EXIT"]))
'''

base = Path(sys.argv[1]).resolve()
options = ["2", "3", "1", "0"]
with tempfile.TemporaryDirectory(dir=base) as temp:
    root = Path(temp)
    # Force sibling resolution to work with a different cwd.
    bindir = root/"bin"
    bindir.mkdir()
    launch = Path(shutil.copy2(base/"foldseek-pdb", bindir))
    encode = Path(shutil.copy2(base/"pdb3di", bindir))
    align = bindir/"foldseek-align"
    marker = root/"align-ran"
    q, t, u = [root/f"{name}.pdb" for name in ("query", "left", "right")]
    q.write_text(chain(55, "A") + "END\n")
    t.write_text(chain(55, "A") + chain(35, "B") + "END\n")
    u.write_text(chain(72, "C", True) + "END\n")
    qa, qs, ta, ts = [root/name for name in ("qaa", "qss", "taa", "tss")]
    sp.run([encode, qa, qs, q], check=True, cwd=root)
    sp.run([encode, ta, ts, t, u], check=True, cwd=root)
    expected = b"".join(p.read_bytes() + b"\0" for p in (qs, ts, qa, ta))

    def run(*paths, code=0, output=b"", inherit=()):
        marker.unlink(missing_ok=True)
        result = sp.run([launch, *options, *paths], cwd=root, capture_output=True,
                        pass_fds=inherit, env=dict(os.environ, ALIGN_EXIT=str(code)))
        if result.returncode != code or result.stdout != output:
            raise ValueError((paths, result.returncode, result.stderr, result.stdout[:200]))
        if marker.exists() != bool(output):
            raise ValueError("unexpected aligner invocation for " + str(paths))

    run(q, t, code=2)  # missing aligner
    align.write_text(STUB)
    align.chmod(0o700)
    single_a, single_s = root/"one-aa", root/"one-ss"
    sp.run([encode, single_a, single_s, t], check=True, cwd=root)
    run(q, t, output=b"".join(p.read_bytes() + b"\0" for p in (qs, single_s, qa, single_a)))
    run(q, t, u, output=expected)
    with ExitStack() as stack:
        inherited = tuple(stack.enter_context(open(os.devnull, "rb")).fileno()
                          for _ in range(10))
        run(q, t, u, output=expected, code=19, inherit=inherited)
    bad = root/"invalid.pdb"
    bad.write_text("ATOM\n")
    run(q, code=2)
    run(bad, t, code=2)
    run(q, t, bad, code=2)
    encode.rename(bindir/"disabled")
    run(q, t, code=2)
    (bindir/"disabled").rename(encode)
    print("PASS native PDB launcher, sealed FASTA, argument order, exit status, failure paths")

    if len(sys.argv) > 2:
        align.unlink()
        shutil.copy2(Path(sys.argv[2]).resolve(), align)
        for correction in ("0", "1"):
            opts = options[:3] + [correction]
            direct = sp.check_output([align, qs, ts, *opts, qa, ta], cwd=root)
            chained = sp.check_output([launch, *opts, q, t, u], cwd=root)
            if not direct or direct != chained:
                raise ValueError("missing or different hit bytes for correction=" + correction)
            print("PASS real aligner, correction", correction, "stdout bytes", len(chained))

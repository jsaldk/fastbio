"""Rebuild the independent, bounded comparator and key tests."""
from pathlib import Path
import os
import subprocess as sp
import sys
import tempfile

repo,build=[Path(v).resolve() for v in sys.argv[1:]]
here=Path(__file__).resolve().parent
code=(repo/'tools/seqkit-fast/src/seq_util.rs').read_text()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    (root/'orig.rs').write_text(code[code.index('pub fn natural_cmp('):code.index('/// Convert an IUPAC')].replace('fn natural_cmp(', 'fn orig('))
    env=dict(os.environ, ORIG_RS=str(root/'orig.rs'), RANK_RS=str(here.parent/'blood/seqkit/rank.rs'))
    sp.run(['rustc','--edition=2021','-O',here/'seqkit/check.rs','-C','link-arg='+str(build/'natural.o'),'-C','link-arg='+str(build/'wide.o'),'-o',root/'keys'],check=True,env=env)
    sp.run([root/'keys'],check=True)

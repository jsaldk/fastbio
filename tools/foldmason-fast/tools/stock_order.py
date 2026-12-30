"""Regression for a profile joined from the right, no profile/profile ambiguity."""
from pathlib import Path
import tempfile,subprocess as sp,sys
stock,candidate,src=sys.argv[1:]
with tempfile.TemporaryDirectory() as td:
    db=Path(td)/'db'
    paths=[Path(src)/'lib/foldseek/example'/(x+'.pdb.gz') for x in ('1tim','8tim')]
    def run(*cmd): sp.run([*cmd,'--threads','1','-v','1'],check=True)
    run(stock,'createdb',*paths,db)
    for k,exe in [('s',stock),('r',candidate)]:run(exe,'structuremsa',db,Path(td)/k)
    for ext in ('.nw','_aa.fa','_3di.fa'):
        a,b=[(Path(td)/(k+ext)).read_bytes() for k in ('s','r')]
        if ext!='.nw':
            for buf in (a,b):print([x.decode() for x in buf.splitlines() if x.startswith(b'>')])
            assert sorted(a.split(b'>'))==sorted(b.split(b'>')), 'unrelated residue or gap discrepancy'
        assert a==b, ext+' raw byte mismatch'
    print('Exact TIM tree, AA and 3Di')

from pathlib import Path
import os,subprocess as sp
p=Path(__file__).resolve().parent
repo=Path(os.environ["FASTBIO"]).resolve()
w=Path(os.environ["WORK"]).resolve()
u=(repo/'tools/seqkit-fast/src/seq_util.rs').read_text()
(w/'orig.rs').write_text(u[u.index("pub fn natural_cmp("):u.index("/// Convert an IUPAC")].replace('fn natural_cmp(','fn orig('))
os.environ['ORIG_RS']=str(w/'orig.rs')
os.environ['LD_LIBRARY_PATH']=str(w)+':'+os.environ.get('LD_LIBRARY_PATH','')
sp.run(['rustc','--edition=2021','-O','-L',w,p/'parity.rs','-o',w/'parity'],check=True)
sp.run([w/'parity'],check=True)

"""Run against the unmodified stock release and a candidate binary. No network."""
from pathlib import Path
import tempfile,subprocess,sys,shutil

def run(binary,*args):
    subprocess.run([binary,*args,'--threads','1','-v','1'],check=True)

def check(stock, rust, source):
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        files=[]
        for f in sorted(Path(source,'regression/data').glob('d*')):
            p=tmp/(f.name+'.pdb')
            shutil.copyfile(f,p)
            files.append(str(p))
        assert len(files)==5
        a,b=str(tmp/'s'),str(tmp/'r')
        for exe,path in [(stock,a),(rust,b)]:
            run(exe,'createdb',*files,path)
            run(exe,'structuremsa',a,path+'out')
        failed=[]
        for suffix in ['.lookup','','_ss','_h','_ca','out.nw','out_aa.fa','out_3di.fa']:
            x,y=[Path(path+suffix).read_bytes() for path in [a,b]]
            if x!=y:
                idx=next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)))
                print(suffix,'DIFF at zero-based offset',idx,'stock',x[idx:idx+12].hex(),'candidate',y[idx:idx+12].hex())
                if suffix not in ['out_aa.fa','out_3di.fa']:
                    failed.append(suffix)
            else:
                print(suffix or 'AA','EXACT')
        if failed:
            raise SystemExit('Failed upstream input / guide checks: '+str(failed))
        print('Input and guide checks passed. FASTAs are separate diagnostics.')
if __name__=='__main__':
    check(*sys.argv[1:])

from pathlib import Path
import difflib, os, shutil, sys, subprocess as sp
here = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
work = Path(sys.argv[2]).resolve()
work.mkdir(parents=True, exist_ok=True)
os.environ['BLOOD_JOBS'] = '2'
os.environ['BLOOD_CPU'] = 'x86-64-v3'
def run(*a, cwd=work):
    sp.run(a, cwd=cwd, check=True)
for mode in ['blood_literal', 'blood_std']:
    pkg = work / ('pkg_'+mode)
    shutil.copytree(here/'blood',pkg,dirs_exist_ok=True)
    file = pkg/'main.blood'
    if mode=='blood_std':
        file.write_text(file.read_text().replace('digit_at_a_time(mut out, v)','out.push_u64(v)'))
    run('blood','check',cwd=pkg)
    run('blood','test',cwd=pkg)
    run('blood','build','--release','-o',work/mode,cwd=pkg)
source = repo/'tools/ufasta-fast'
rel = 'tools/ufasta-fast/src/fasta.rs'
text = (repo/rel).read_text()
i = text.index('#[inline]\npub fn push_u64')
j = text.index('\n}',i)+2
for mode in ['original','control','backport']:
    pkg = work/('pkg_'+mode)
    shutil.copytree(source, pkg, ignore=shutil.ignore_patterns('target'),dirs_exist_ok=True)
    impl = text[i:j] if mode=='original' else (here/(mode+'.rs')).read_text().rstrip()
    start = text.index('/// Append decimal representation') if mode=='backport' else i
    new = text[:start]+impl+text[j:]
    if mode=='backport':
        def diff(a,b,path):
            return ''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+path if a else '/dev/null', 'b/'+path))
        path = 'tools/ufasta-fast/BLOOD-LICENSE.txt'
        (work/'decimal.patch').write_text(diff(text,new,rel)+diff('',(here/'BLOOD-LICENSE.txt').read_text(),path))
    (pkg/'src/fasta.rs').write_text(new)
    (work/(mode+'.rs')).write_text(impl+'\n'+(here/'main.rs').read_text())
    run('rustc','--edition=2021','-O','-C','overflow-checks=yes','-C','target-cpu=x86-64-v3',mode+'.rs','-o',mode)
    run('cargo','build','--locked','--offline','--release','-j2',cwd=pkg)
    shutil.copy2(pkg/'target/release/ufasta-fast',work/('cli_'+mode))

"""Rebuild experimental FastBio command variants in scratch. Run from this directory."""
from pathlib import Path
import subprocess as sp, shutil, os, sys
P = Path(__file__).resolve().parent
W = Path(os.environ["WORK"]).resolve()
repo = Path(os.environ["FASTBIO"]).resolve()
assert sp.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()=='262b2dca8e17850554d390925573c661264e8fc5'
orig = repo/'tools/seqkit-fast'
seq = W/'seq'
(W/'bin').mkdir(parents=True,exist_ok=True)
if not seq.exists(): shutil.copytree(orig,seq,ignore=shutil.ignore_patterns('target'))
shutil.copy2(P/'Cargo.lock',seq/'Cargo.lock')
def run(*a, cwd=seq):
    print(*a, flush=True)
    sp.run(a,check=True,cwd=cwd)
def read(x): return (P/x).read_text()
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def build(name):
    u = (orig/'src/seq_util.rs').read_text()
    s = (orig/'src/cmd/sort.rs').read_text()
    b = (orig/'build.rs').read_text()
    if name in ('direct','bloodcmp'):
        impl = read('direct.rs') if name=='direct' else read('ffi.rs').replace('fn blood_compare(', 'fn natural_cmp(')
        u = u[:u.index('pub fn natural_cmp(')]+impl+'\n'+u[u.index('/// Convert an IUPAC'):]
    if name in ('blood','back','combo','prefix'):
        s = replace(s,'                if ok {\n                    let cmp = |a: &SpanItem',read('presort.txt')+'                    let cmp = |a: &SpanItem')
        s = replace(s, 'if natural => natural_cmp(\n                                &buf[a.key_off as usize..a.key_off as usize + a.key_len as usize],\n                                &buf[b.key_off as usize..b.key_off as usize + b.key_len as usize],\n                            ),', '''if natural => a.num_key.cmp(&b.num_key)
                                .then_with(|| natural_cmp(&key(a)[skip..], &key(b)[skip..])),''')
        if name=='blood': s += '\n'+read('ffi.rs').replace('fn blood_rank(', 'fn natural_rank(')
        elif name=='prefix': s=replace(s,'                    if ranked {\n                        for item in &mut items {\n                            item.num_key = natural_rank(&key(item)[skip..]) as usize;\n                        }\n                    }\n','')
        else: s += '\n'+read('rank.rs')
        if name=='combo':
            i=s.index('                    let ranked = natural')
            j=s.index('                    let mut skip = 0;',i)
            s = s[:i]+read('guard.txt')+s[j:]
            s = replace(s,'                    }\n                    if ranked {\n                        for item in &mut items {','                        for item in &mut items {')
            s += read('guardtest.rs')
            u = u[:u.index('pub fn natural_cmp(')]+read('direct.rs')+'\n'+u[u.index('/// Convert an IUPAC'):]
    if name.startswith('blood'):
        b=replace(b,'fn main() {','fn main() {\n    println!("cargo:rustc-link-search=native={}", std::env::var("FB_LIB").unwrap());\n    println!("cargo:rerun-if-env-changed=FB_LIB");')
        os.environ['FB_LIB']=str(W)
    for path,txt in [('src/seq_util.rs',u),('src/cmd/sort.rs',s),('build.rs',b)]:
        if (seq/path).read_text()!=txt: (seq/path).write_text(txt)
    run('cargo','build','--release','--locked','-j','2')
    shutil.copy2(seq/'target/release/seqkit-fast',W/'bin'/name)
    if name in ('back','combo','direct'):
        parts=[]
        for path in ('src/cmd/sort.rs','src/seq_util.rs'):
            q='tools/seqkit-fast/'+path
            r=sp.run(['diff','-u','--label','a/'+q,'--label','b/'+q,orig/path,seq/path],capture_output=True, text=True)
            assert r.returncode in (0,1)
            parts.append(r.stdout)
        (W/(name+'.patch')).write_text(''.join(parts))
for name in sys.argv[1:] or ['lib','orig','bloodcmp','blood','direct','prefix','back']:
    if name=='lib':
        run('blood','check',cwd=P/'natural')
        run('blood','test',cwd=P/'natural')
        run('blood','build','natural','--release','--emit','cdylib','--emit-header',W/'fb.h','-o',W/'libfb.so',cwd=P/'natural')
    elif name=='test':
        run('cargo','test','--locked','--release','-j','2')
    else:
        assert name in ('orig','bloodcmp','blood','back','combo','direct','prefix')
        build(name)

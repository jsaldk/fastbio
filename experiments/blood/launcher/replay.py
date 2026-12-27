"""Reproduce the FastBio catalog experiment in a disposable directory on Linux."""
from pathlib import Path
from statistics import median
import collections, hashlib, json, os, random, re, shutil, subprocess as sp, sys, tempfile, time

PKG = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve()
REV = '262b2dca8e17850554d390925573c661264e8fc5'
CHECK = lambda *a, **k: sp.run(a, check=True, **k)
def line(*a): return sp.check_output(a, text=True).splitlines()[0]
assert line('git','-C',REPO,'rev-parse','HEAD') == REV
CHECK('git','-C',REPO,'diff','--exit-code','HEAD','--','cli')
TMP = tempfile.TemporaryDirectory(prefix='catalog-')
W = Path(TMP.name)
modes = ['orig','root','blood','back']
trials = int(os.getenv('ROUNDS','41'))
cpu = int(os.getenv('CPU', min(os.sched_getaffinity(0))))
data = dict(revision=REV, cpu=cpu, rounds=trials, rustc=line('rustc','--version'),
    blood=line('blood','--version'), clang=line('clang','--version'),
    processor=re.search(r'model name\s+: (.*)', Path('/proc/cpuinfo').read_text()).group(1),
    cases={})
shutil.copytree(PKG/'blood',W/'blood')
CHECK('blood','test',cwd=W/'blood')
CHECK('blood','build','launch','--release','--emit','cdylib','--emit-header',W/'launch.h',
      '-o',W/'liblaunch.so',cwd=W/'blood')
source = (REPO/'cli/src/main.rs').read_text()
tools = re.findall(r'        name: "(.*?)",\n        bin: "(.*?)",\n        alias: "(.*?)",\n        dir: "(.*?)",\n        cuda_so: "(.*?)",',source)
assert len(tools)==113
for mode in modes:
    d = W/mode
    shutil.copytree(REPO/'cli',d/'cli',ignore=shutil.ignore_patterns('target'))
    src = d/'cli/src/main.rs'
    if mode=='back':
        CHECK('git','apply',PKG/'catalog-snapshot.patch',cwd=d)
    if mode=='root':
        src.write_text(source.replace('fn find_repo_root() -> Option<PathBuf> {','''fn find_repo_root() -> Option<PathBuf> {
    static ROOT: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    ROOT.get_or_init(discover).clone()
}

fn discover() -> Option<PathBuf> {'''))
    if mode=='blood':
        a=source.index('    for t in catalog(show_all)',source.index('fn cmd_list('))
        b=source.index('        let status_plain',a)
        src.write_text(source[:a]+'''    let status = blood_listing(show_all);
    for (t, state) in catalog(show_all).zip(status) {
        let bin = (state >= 1).then_some(());
        let cuda = (state == 2).then_some(());
'''+source[b:]+'\n'+(PKG/'bridge.rs').read_text())
    opts=['--locked','--offline','--release','-j2']
    if mode=='back':
        CHECK('cargo','test',*opts,'--bins',cwd=d/'cli')
        opts+=['--features','catalog-snapshot']
        CHECK('cargo','test',*opts,'--bins',cwd=d/'cli')
    CHECK('cargo','build',*opts,cwd=d/'cli',env={**os.environ,'RUSTFLAGS':f'-L native={W}' if mode=='blood' else ''})
    shutil.copy2(d/'cli/target/release/fastbio',W/('bin-'+mode))

os.sched_setaffinity(0,{cpu})
data['order_seed'] = int(os.getenv('ORDER_SEED',1270331))
rng = random.Random(data['order_seed'])
env = dict(NO_COLOR='1',LD_LIBRARY_PATH=str(W))
def fixture(case):
    d=W/case
    run=d/'launcher'
    run.mkdir(parents=True)
    for mode in modes: shutil.copy2(W/('bin-'+mode),run/mode)
    paths=[d/f'path{i}' for i in range(6)]
    for p in paths: p.mkdir()
    root=d/'root'
    work=d/'work'
    work.mkdir()
    e = dict(env)
    if case in ['mixed','checkout']:
        (root/'tools').mkdir(parents=True)
        (root/'scripts').mkdir()
        if case=='mixed': e['FASTBIO_ROOT']=str(root)
        else: work=root
    if case=='mixed':
        paths += [d/'missing',paths[0],d/'missing2',d/'absent',d/'missing2','']
    e['PATH']=':'.join(map(str,paths))
    stub=d/'mock'
    stub.write_text('#!/bin/sh\nprintf "%s\\000" "${0##*/}" "$@"\nexit 23\n')
    stub.chmod(0o700)
    for i,(_,bin,_,project,lib) in enumerate(tools):
        if case in ['installed','bundled']:
            folder=run
        elif case=='mixed':
            folder=[run,root/'dist/bin',root/project/'target/release',paths[2],
                    work,paths[3],paths[1],paths[0]][i%8]
            if i%8==5: continue
        else: continue
        folder.mkdir(parents=True,exist_ok=True)
        p=folder/bin
        if case=='mixed' and i%8==6: p.mkdir(); continue
        if case=='mixed' and i%8==7: p.symlink_to(d/'dangling'); continue
        p.symlink_to(stub)
        if lib and (i%3!=0 or case=='bundled'):
            loc=[folder,folder/'../lib',root/'dist/bin'][i%3] if case=='mixed' else folder
            loc.mkdir(parents=True,exist_ok=True)
            (loc/lib.replace('.so',['.so','_cu12.so','_cu13.so'][i%3])).touch()
    return run,work,e

def output(mode,*args):
    p=sp.run([run/mode,*args],capture_output=True,env=e,cwd=work)
    return p.returncode,p.stdout,p.stderr

def measure(tag,args):
    ref=output('orig',*args)
    assert ref[0]==0 and not ref[2]
    for mode in modes:
        actual=output(mode,*args)
        if actual!=ref:
            print(mode,tag,actual[0],actual[2])
            for a,b in zip(ref[1].splitlines(),actual[1].splitlines()):
                if a!=b: print(a[:44],b[:44])
            raise ValueError('parity')
    rows=re.findall(rb'^\S+\s+\S+\s+(cpu|gpu\+cpu|not built)\s+',ref[1],flags=re.M)
    assert len(rows)==(113 if '--all' in args else 61),len(rows)
    ts={k:[] for k in modes}
    for i in range(trials+2):
        for mode in rng.sample(modes,len(modes)):
            t=time.perf_counter_ns()
            CHECK(run/mode,*args,env=e,cwd=work,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
            elapsed=(time.perf_counter_ns()-t)/1e6
            if i>=2: ts[mode].append(elapsed)
    by={}
    boot = random.Random(190200)
    for m in modes:
        ratios=[a/b for a,b in zip(ts['orig'],ts[m])]
        ci=sorted(median(boot.choices(ratios,k=trials)) for _ in range(5000))
        by[m]=dict(ms=round(median(ts[m]),4),speed=round(median(ratios),4),
                   bounds=[round(ci[125],4),round(ci[4874],4)],wins=sum(x>1 for x in ratios))
    print(tag,by,flush=True)
    data['cases'][tag]=dict(statuses=collections.Counter(s.decode() for s in rows),
        stdout_sha256=hashlib.sha256(ref[1]).hexdigest(), parity=True,summary=by,ms=ts)

for case in ['empty','checkout','mixed','bundled','installed']:
    run,work,e=fixture(case)
    measure(case+'-featured',['list'])
    measure(case+'-all',['list','--all'])
args = [b'', b'X Y', b'--', b'\xff']
for mode in modes:
    for name,bin,alias,_,_ in tools:
        for query in [[alias],['run',name]]:
            assert output(mode,*query,*args)==(23,b'\0'.join([bin.encode(),*args,b'']),b''),(mode,query)
data['mock_dispatch'] = dict(names=113,aliases=113,modes=modes,checks=226*len(modes),parity=True)
# The portable Rust version also handles native-byte directory names and missing PATH.
run,work,e=fixture('edge')
folder=work/os.fsdecode(b'bin-\xff')
folder.mkdir()
(folder/tools[0][1]).touch()
for p in (os.fspath(folder), '', None):
    if p is None: e.pop('PATH')
    else: e['PATH']=p
    ref = output('orig','list','--all')
    assert ref[0]==0 and output('back','list','--all')==ref
    first = ref[1].splitlines()[4].split()[2]
    assert first == (b'cpu' if p else b'not'), first
data['rust_path_parity'] = ['non-UTF8','empty','unset']
Path('replay.json').write_text(json.dumps(data,indent=2)+'\n')

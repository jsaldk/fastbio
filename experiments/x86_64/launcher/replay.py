"""Test the assembly-only FastBio listing experiment in a disposable directory on Linux."""
from pathlib import Path
from statistics import median
import collections, hashlib, json, os, random, re, shutil, subprocess as sp, sys, tempfile, time

PKG = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve()
REV = '262b2dca8e17850554d390925573c661264e8fc5'
CHECK = lambda *a, **k: sp.run(a, check=True, **k)
def line(*a): return sp.check_output(a, text=True).splitlines()[0]

PR = Path(sys.argv[2]).resolve()
HEAD58 = '83e167b8d92cd4f17377358ca2a00748ffe3d1a1'
assert sys.platform=='linux' and os.uname().machine=='x86_64'
assert __debug__, 'run with assertions enabled'
for repo, hashes in [
    (REPO,['49ae68141d242477c17d3144b64173c681c26545565602ea2f3d203e0564d149',
           '68bff3eb689d20a0ab6dddd494a4f6aa5964a749511a1da5257f5aed87807591']),
    (PR,['f20b279bcb299e275e62eb388dac42d3a113dc44f6636246a0094cad62535161',
         'e99a190c7428c0561f9764bfb39ca453428a207605d295e609722e672239c75a'])]:
    for file,h in zip(['src/main.rs','Cargo.toml'],hashes):
        assert hashlib.sha256((repo/'cli'/file).read_bytes()).hexdigest()==h, file

TMP = tempfile.TemporaryDirectory(prefix='catalog-')
W = Path(TMP.name)
modes = ['orig','pr58','integrated','asm']
trials = int(os.getenv('ROUNDS','41'))
cpu = int(os.getenv('CPU', min(os.sched_getaffinity(0))))
data = dict(revision=REV, cpu=cpu, rounds=trials, rustc=line('rustc','--version'),
    pr58=HEAD58, assembler=line('as','--version'),
    processor=re.search(r'model name\s+: (.*)', Path('/proc/cpuinfo').read_text()).group(1),
    cases={})
source = (REPO/'cli/src/main.rs').read_text()
tools = re.findall(r'        name: "(.*?)",\n        bin: "(.*?)",\n        alias: "(.*?)",\n        dir: "(.*?)",\n        cuda_so: "(.*?)",',source)
assert len(tools)==113

for mode,base in [('orig',REPO),('pr58',PR)]:
    d=W/mode
    shutil.copytree(base/'cli',d,ignore=shutil.ignore_patterns('target'))
    opts=['--features','catalog-snapshot'] if mode=='pr58' else []
    CHECK('cargo','build','--locked','--release','--offline','-j2',*opts,
          cwd=d,env={**os.environ,'RUSTFLAGS':''})
    shutil.copy2(d/'target/release/fastbio',W/('bin-'+mode))
with (W/'metadata.inc').open('wb') as out:
    CHECK(sys.executable,PKG/'metadata.py',REPO/'cli/src/main.rs',stdout=out)
CHECK('as','--64',PKG/'listing.s','-o','listing.o',cwd=W)
CHECK('ld','-o','bin-asm','listing.o',cwd=W)
assert 'INTERP' not in sp.check_output(['readelf','-l',W/'bin-asm'],text=True)
CHECK('as','--64','--defsym','EMBEDDED=1',PKG/'listing.s','-o','embedded.o',cwd=W)
d = W/'integrated'
shutil.copytree(REPO/'cli',d,ignore=shutil.ignore_patterns('target'))
src = d/'src/main.rs'
a = source.index('fn cmd_list(')
b = source.index('fn print_tool_bench(',a)
src.write_text(source[:a].replace('fn cyan(', '#[allow(dead_code)]\nfn cyan(')+(PKG/'bridge.rs').read_text()+'\n'+source[b:])
CHECK('cargo','build','--locked','--release','--offline','-j2',cwd=d,
      env={**os.environ,'RUSTFLAGS':f'-C link-arg={W}/embedded.o'})
shutil.copy2(d/'target/release/fastbio',W/'bin-integrated')
data['bytes']={m:(W/('bin-'+m)).stat().st_size for m in modes}
os.sched_setaffinity(0,{cpu})
data['order_seed'] = int(os.getenv('ORDER_SEED',1270331))
rng = random.Random(data['order_seed'])
env = dict(NO_COLOR='1')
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
    ratios=[a/b for a,b in zip(ts['pr58'],ts['integrated'])]
    ci=sorted(median(boot.choices(ratios,k=trials)) for _ in range(5000))
    by['integrated_vs_pr58']=dict(speed=round(median(ratios),4),bounds=[round(ci[125],4),round(ci[4874],4)],
                                  wins=sum(x>1 for x in ratios))
    ratios=[a/b for a,b in zip(ts['pr58'],ts['asm'])]
    ci=sorted(median(boot.choices(ratios,k=trials)) for _ in range(5000))
    by['asm_vs_pr58']=dict(speed=round(median(ratios),4),bounds=[round(ci[125],4),round(ci[4874],4)],
                           wins=sum(x>1 for x in ratios))
    print(tag,by,flush=True)
    data['cases'][tag]=dict(statuses=collections.Counter(s.decode() for s in rows),
        stdout_sha256=hashlib.sha256(ref[1]).hexdigest(), parity=True,summary=by,ms=ts)

for case in ['empty','checkout','mixed','bundled','installed']:
    run,work,e=fixture(case)
    measure(case+'-featured',['list'])
    measure(case+'-all',['list','--all'])

args=[b'', b'X Y', b'--', b'\xff']
for name,bin,alias,_,_ in tools:
    for query in [[alias],['run',name]]:
        assert output('integrated',*query,*args)==(23,b'\0'.join([bin.encode(),*args,b'']),b''),(name,query)
data['integrated_mock_dispatch']=dict(names=113,aliases=113,passed=226)
run,work,e=fixture('edge')
folder=work/os.fsdecode(b'bin-\xff')
folder.mkdir()
(folder/tools[0][1]).touch()
for p in (os.fspath(folder), '', None):
    if p is None: e.pop('PATH',None)
    else: e['PATH']=p
    ref = output('orig','ls','--all')
    assert ref[0]==0 and all(output(mode,'ls','--all')==ref for mode in modes)
    first = ref[1].splitlines()[4].split()[2]
    assert first == (b'cpu' if p else b'not'), first
data['path_edges'] = ['non-UTF8','empty','unset']
# Long PATH and cache overflow must preserve late matches.
dirs=[work/f'dir{i}' for i in range(260)]
for d in dirs: d.mkdir()
(dirs[-1]/tools[1][1]).touch()
for path in [':'.join(map(str,dirs)), 'q'*5000+':'+str(dirs[-1])]:
    e['PATH']=path
    ref=output('orig','list','--all')
    assert ref[0]==0 and ref[1].splitlines()[5].split()[2]==b'cpu'
    assert all(output(m,'list','--all')==ref for m in modes)
data['path_edges']+=['260 directories','5000-byte entry']
# Compare real terminal output in raw mode, including color escapes.
import pty, tty, errno
def terminal(mode):
    master,slave=pty.openpty()
    tty.setraw(slave)
    p=sp.Popen([run/mode,'list','--all'],cwd=work,env=e,stdout=slave,stderr=sp.PIPE)
    os.close(slave)
    parts=[]
    try:
        while True:
            try: chunk=os.read(master,65536)
            except OSError as err:
                if err.errno==errno.EIO: break
                raise
            if not chunk: break
            parts.append(chunk)
    finally:
        os.close(master)
    return p.wait(),b''.join(parts),p.stderr.read()
for enabled in (False,True):
    if enabled: e.pop('NO_COLOR')
    ref=terminal('orig')
    assert ref[0]==0 and (b'\x1b[' in ref[1])==enabled
    assert all(terminal(mode)==ref for mode in modes)
data['tty_parity']=['NO_COLOR','color']
Path(os.environ.get('OUT','replay.json')).write_text(json.dumps(data,indent=2)+'\n')

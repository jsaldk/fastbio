"""Linux. From tools/seqkit-fast run python3 bloodrust_trial.py INPUT.fa[.gz]
Use --kernel-only for the standalone C fallback experiment.
"""
import ctypes as c
import json, os, random, statistics, subprocess, sys, tempfile, time
from pathlib import Path

def kernel(tmp):
    data = random.Random(42).choices(b'ACGTgcN-. ', k=1<<20)
    buf = bytes(data)*16
    expected = tuple(sum(buf.count(x) for x in group) for group in (b'GgCc', b'-. '))
    funcs = {}
    for name, flags in [('base', []), ('native', ['-march=native'])]:
        lib = tmp / (name+'.so')
        subprocess.run(['gcc','-O3','-shared','-fPIC',*flags,'csrc/seq_simd_scalar.c','-o',lib],check=True)
        funcs[name] = c.CDLL(str(lib)).sk_count_gc_gap_default_scalar
    times = {k: [] for k in funcs}
    for i in range(12):
        for name in list(funcs)[::(-1)**i]:
            gc, gap = c.c_uint64(), c.c_uint64()
            start = time.perf_counter()
            funcs[name](buf,c.c_size_t(len(buf)),c.byref(gc),c.byref(gap))
            dt = time.perf_counter()-start
            if (gc.value,gap.value) != expected:
                raise ValueError(name)
            if i>=2:
                times[name].append(dt)
    print(json.dumps(dict(expected=expected,median_s={k:statistics.median(v) for k,v in times.items()})))

def trial(tmp, source):
    import shutil
    crate = tmp/'crate'
    shutil.copytree('.',crate,ignore=shutil.ignore_patterns('target','.git'))
    os.chdir(crate)
    if not Path('Cargo.lock').exists():
        subprocess.run(['cargo','generate-lockfile'],check=True)
    subprocess.run(['cargo','bloodrust','score','--json'],check=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('CARGO_PROFILE_RELEASE_') or key in ('RUSTFLAGS','CARGO_ENCODED_RUSTFLAGS'):
            del env[key]
    bins = {}
    for name in ['stock','native','native-unwind']:
        target = tmp/name
        config = dict(env,CARGO_TARGET_DIR=str(target))
        if name != 'stock':
            config['RUSTFLAGS'] = '-C target-cpu=native'
        if name.endswith('unwind'):
            config['CARGO_PROFILE_RELEASE_PANIC'] = 'unwind'
        for action in ['test','build']:
            subprocess.run(['cargo',action,'--release','--locked'],env=config,check=True)
        bins[name] = target/'release/seqkit-fast'
    for command in ['stats','fx2tab']:
        oracle = tmp/'oracle'
        for i in range(10):
            names = list(bins)
            for name in names[i%3:]+names[:i%3]:
                out = tmp/'out'
                rss = tmp/'rss'
                with out.open('wb') as stream:
                    start = time.perf_counter()
                    subprocess.run(['/usr/bin/time','-f','%M','-o',rss,bins[name],command,'-j','1',source],stdout=stream,check=True)
                    elapsed = time.perf_counter()-start
                if not i and name=='stock':
                    if not out.stat().st_size:
                        raise ValueError('empty output')
                    out.replace(oracle)
                else:
                    subprocess.run(['cmp',oracle,out],check=True)
                if i:
                    print(json.dumps(dict(command=command,build=name,run=i,seconds=elapsed,peak_KiB=int(rss.read_text()),exact=True)),flush=True)

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        if sys.argv[1:] == ['--kernel-only']:
            kernel(Path(directory))
        else:
            trial(Path(directory),Path(sys.argv[1]).resolve(strict=True))

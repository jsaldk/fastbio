"""Measure compression with short reads, complete reads and assembly vs Rust reader probes."""
import argparse, tempfile, fcntl, gzip, hashlib, json, os, random, statistics, subprocess, time
from pathlib import Path
if not __debug__:
    raise SystemExit("Run Python without -O so validation checks remain enabled")
p = argparse.ArgumentParser()
p.add_argument('tmp', type=Path)
p.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
p.add_argument('--rounds', type=int, default=25)
p.add_argument('--original', type=Path, help='Stock pre-PR fastgz binary from 262b2dc')
a = p.parse_args()
os.sched_setaffinity(0, {a.cpu})
if a.original:
    import shutil
    shutil.copy2(a.original, a.tmp / 'stock-pre-pr')
os.chdir(a.tmp)
M = 1 << 20
rng = random.Random(147)
def digest(data):
    return hashlib.sha256(data).hexdigest()
r,w = os.pipe()
cap = fcntl.fcntl(w,fcntl.F_GETPIPE_SZ)
os.close(r)
os.close(w)
info = dict(cpu=a.cpu, rounds=a.rounds, default_pipe=cap,
            model=next(s.split(': ',1)[1] for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
            results={})
for tool in ['rustc','cargo','as','ld','gzip']:
    info[tool] = subprocess.check_output([tool,'--version'],text=True).splitlines()[0]
cli = ['stock-pre-pr' if a.original else 'stock','rust','asm']
info['baseline'] = cli[0]
readers = ['copy-rust','copy']
info['binary_bytes'] = {name:Path(name).stat().st_size for name in cli+readers}
def call(mode,data,args,capacity,verify):
    cmd = ['./'+mode,*args]
    if not capacity:
        cmd.append('fixture.dat')
    # A regular output file during parity checks keeps input writes blocking.
    params = dict(input=data if capacity else None, pipesize=capacity, check=True)
    if verify:
        with tempfile.TemporaryFile() as out:
            subprocess.run(cmd, stdout=out, **params)
            out.seek(0)
            return None, out.read()
    start = time.perf_counter_ns()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, **params)
    return (time.perf_counter_ns()-start)/1e6, None
def compare(base, contender):
    ratios=[x/y for x,y in zip(base,contender)]
    boot=random.Random(137)
    n=len(ratios)
    bs=sorted(statistics.median(boot.choices(ratios,k=n)) for _ in range(5000))
    return {'paired':round(statistics.median(ratios),4),'lo':round(bs[124],4),
            'hi':round(bs[4874],4),'wins':sum(x>1 for x in ratios)}
def bench(label,data,args,capacity):
    names=readers[:] if not args else cli[:]
    if not capacity:
        Path('fixture.dat').write_bytes(data)
    expected=call(names[0],data,args,capacity,True)[1]
    if args:
        assert gzip.decompress(expected)==data
        assert subprocess.check_output(['gzip','-dc'], input=expected)==data
    else:
        assert expected==data
    for name in names[1:]:
        assert call(name,data,args,capacity,True)[1]==expected,(label,name)
    times={name:[] for name in names}
    baseline=names[0]
    for i in range(a.rounds+2):
        rng.shuffle(names)
        for name in names:
            t,_=call(name,data,args,capacity,False)
            if i>=2:
                times[name].append(t)
    meta=dict(args=args,pipe_capacity=capacity,raw_bytes=len(data),output_bytes=len(expected),
              sha256_in=digest(data),sha256_out=digest(expected),parity=True,
              median_ms={k:round(statistics.median(v),4) for k,v in times.items()},
              speed={k:compare(times[baseline],v) for k,v in times.items() if k!=baseline},
              samples_ms=times)
    if args:
        meta['speed']['asm_vs_rust']=compare(times['rust'],times['asm'])
    print(label,meta['median_ms'],meta['speed'],flush=True)
    info['results'][label]=meta
    Path('results.json').write_text(json.dumps(info,indent=2)+'\n')
# Pipe 0 means a file. -1 leaves Linux's pipe size at its default.
source=random.Random(707)
text=(b'worker=7 time=23:53:06 level=info region=west task=compress batch=42 status=ok\n'*120000)[:8*M+17]
logs=b''.join(f'worker={i%13} time={i%34342} level=info region=west value={source.randrange(100000)} status=ok\n'.encode() for i in range(65000))
binary=source.randbytes(4*M+733)
# Check full and partial blocks at both sides of the common size boundaries.
checks=0
for n in [0,1,8191,65279,65280,65281,M-1,M,M+1,2*M+7]:
    data=binary[:n]
    for name in readers:
        assert call(name,data,[],8192,True)[1] == data
    for args in [['-1','-c','-p','1'],['-6','-c','-p','4'],['--bgzf','-1','-c','-p','4']]:
        outs=[call(name,data,args,8192,True)[1] for name in cli]
        assert outs[0]==outs[1]==outs[2] and gzip.decompress(outs[0])==data
        checks+=1
info['extra_parity_checks']=checks
info['copy_boundary_cases']=10
bench('reader_default',text,[],-1)
bench('reader_8k',text,[],8192)
fast=['-1','-c','-p','1']
normal=['-6','-c','-p','1']
bench('repeated_default',text,fast,-1)
bench('repeated_8k',text,fast,8192)
bench('repeated_file',text,fast,0)
bench('repeated_4M',text,fast+['-b','4M'],-1)
bench('repeated_4M_8k',text,fast+['-b','4M'],8192)
bench('repeated_4M_file',text,fast+['-b','4M'],0)
bench('logs_default',logs,normal,-1)
bench('logs_8k',logs,normal,8192)
bench('logs_file',logs,normal,0)
bench('binary_default',binary,fast,-1)
bench('binary_8k',binary,fast,8192)
bench('binary_file',binary,fast,0)
bench('bgzf_8k',text,fast+['--bgzf'],8192)

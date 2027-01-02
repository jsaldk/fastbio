"""Run paired tests on locally generated unsigned integers and ASCII records."""
import argparse, array, hashlib, json, os, random, statistics as stats, subprocess as sp, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('work', type=Path)
p.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
p.add_argument('--rounds', type=int, default=15)
a=p.parse_args()
os.sched_setaffinity(0,{a.cpu})
work=a.work.resolve()
os.chdir(work)
rng=random.Random(236)
res=dict(cpu=a.cpu,model=next(x.strip().split(': ',1)[1] for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), rounds=a.rounds, results={})
for tool in ['blood','rustc','gcc','cargo','clang']:
    res[tool]=sp.check_output([tool,'--version'],text=True).splitlines()[0]
rust=['original','control','backport']
all_modes=rust+['blood_literal','blood_std']
res['binary_bytes']={name:Path(name).stat().st_size for name in all_modes+['cli_'+x for x in rust]}
def call(name,path,cli,check=False,args=('-i',)):
    with path.open('rb') as src:
        cmd=['./cli_'+name,'-j','1','sizes',*args,str(path)] if cli else ['./'+name]
        start=time.perf_counter_ns()
        pr=sp.run(cmd,stdin=src,stdout=sp.PIPE if check else sp.DEVNULL,stderr=sp.PIPE,check=True)
        end=time.perf_counter_ns()
    if cli and pr.stderr: raise RuntimeError(pr.stderr)
    return ((end-start if cli else int(pr.stderr))/1e6,pr.stdout)
def samples(label,path,n,oracle,cli):
    names=rust[:] if cli else all_modes[:]
    for name in names:
        assert call(name,path,cli,True)[1]==oracle,(label,name)
    times={name:[] for name in names}
    for _ in range(a.rounds+2):
        rng.shuffle(names)
        for name in names:
            t,_=call(name,path,cli)
            times[name].append(t)
    times={k:v[2:] for k,v in times.items()}
    paired={k:[a/b for a,b in zip(times['original'],v)] for k,v in times.items()}
    meta=dict(units=n,bytes_in=path.stat().st_size,bytes_out=len(oracle),parity=True,
              sha256_out=hashlib.sha256(oracle).hexdigest(),
              median_ms={k:round(stats.median(v),5) for k,v in times.items()},
              paired_speedup={k:round(stats.median(v),4) for k,v in paired.items()},
              wins={k:sum(r>1 for r in v) for k,v in paired.items()},samples_ms=times)
    res['results'][label]=meta
    print(label,meta['median_ms'],meta['paired_speedup'],meta['wins'],flush=True)
    Path('results.json').write_text(json.dumps(res,indent=2)+'\n')
def numeric(label,vs):
    binary=Path(label+'.bin')
    vs=array.array('Q',vs)
    gold=b''.join((str(v)+'\n').encode() for v in vs)
    if sys.byteorder!='little':vs.byteswap()
    binary.write_bytes(vs.tobytes())
    samples(label,binary,len(vs),gold,False)
def test_cli(label,count,lo,hi):
    path=Path(label+'.fa')
    oracle=bytearray()
    inputs=array.array('Q')
    off=0
    with path.open('wb') as f:
        for i in range(count):
            header=f'>id{i}\n'.encode()
            size=rng.randint(lo,hi)
            start=off+len(header)
            off=start+size+1
            f.write(header+b'X'*size+b'\n')
            oracle.extend(f'{size} {start} {off}\n'.encode())
            inputs.extend((size,start,off))
    samples(label,path,count,bytes(oracle),True)
    if label=='short':numeric('offsets',inputs)
# Direct file and byte-level parity checks for extra option combinations.
fixture=Path('edge.fa')
nextra=0
for blob in [b'',b'>a',b'>x\n>y\n',b'>id comment\r\nX\r\n>two\nXY\nZ',b'>a\n'+b'X'*100000+b'\n']:
    fixture.write_bytes(blob)
    for args in [(),('-i',),('-H',),('-i','-H')]:
        outputs=[call(name,fixture,True,True,args)[1] for name in rust]
        assert outputs[0]==outputs[1]==outputs[2]
        nextra+=1
res['extra_cli_cases']=nextra
test_cli('short',500000,20,110)
test_cli('medium',170000,200,600)
test_cli('long',24000,3000,5000)
edges=[0,2**64-1]+[b**k+d for b,m in ((10,20),(2,64)) for k in range(m) for d in (-1,0,1)]
numeric('full_range',edges+[rng.getrandbits(64) for _ in range(600000)])

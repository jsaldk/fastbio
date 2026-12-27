"""Generate reproducible sort workloads, check complete outputs, then run paired trials."""
from pathlib import Path
import subprocess as sp, random, json, statistics as stats, hashlib, os, sys, time, re
P = Path(__file__).resolve().parent
W = Path(os.environ["WORK"]).resolve()
repo = Path(os.environ["FASTBIO"]).resolve()
if not (repo/'tools/seqkit-fast/src').is_dir():
    raise ValueError('FASTBIO must point to the source checkout')
os.environ['LD_LIBRARY_PATH']=str(W)+':'+os.environ.get('LD_LIBRARY_PATH','')
data=W/'inputs'
data.mkdir(exist_ok=True)
cpu=sorted(os.sched_getaffinity(0))[-4:]
modes=os.environ.get('MODES','orig bloodcmp blood prefix direct back').split()
rounds=int(os.environ.get('ROUNDS',11))
out=W/os.environ.get('OUT','results.json')
repeat=os.environ.get('REPEAT')=='1'
r = random.Random(752221 if repeat else 190324)
source=[line[1:] for fn in sorted((repo/'tools').rglob('*')) if fn.suffix in ('.fa','.faa','.fasta','.fastq') for line in fn.read_bytes().split(b'\n') if line.startswith(b'>')]
def content(kind, i):
    if kind=='prefix': return f'RUN_20261227_instrument_A_lane_17_read_{i}'.encode()
    if kind=='plain': return f'id{i}'.encode()
    if kind=='sorted':return f'id{i}'.encode()
    if kind=='multi': return f'A{(i*7919)%99}:7:FC{(i*17)%281}:1:{1000+i%193}:{i%3000}:{i%73}'.encode()
    if kind=='random': return f'{(i*2654435761)%2**32:08X}{(i*31991)%2**32:08X}'.encode()
    if kind=='collision':return f'run{i%32:02}_20250101_0000000000{i:08}'.encode()
    if kind=='fixtures':return source[i%len(source)].rstrip(b'\r')
    raise ValueError(kind)
def generate(kind,n,size):
    dst=data/(kind+str(n)+'x'+str(size)+'.fa')
    ids=list(range(n))
    if kind!='sorted':random.Random(42011 if repeat else 2101).shuffle(ids)
    with dst.open('wb') as f:
        for i in ids:
            f.write(b'>'+content(kind,i)+b' row='+str(i).encode()+b'\n'+b'X'*size+b'\n')
    return dst
def invoke(name,path,threads,check):
    cmd=[W/'bin'/name, 'sort','-N','-j',str(threads),path]
    start=time.perf_counter_ns()
    run=sp.run(cmd,check=True,stdout=sp.PIPE if check else sp.DEVNULL,stderr=sp.PIPE)
    elapsed=(time.perf_counter_ns()-start)/1e6
    return run.stdout,elapsed
def median_ratio(base,ts):return stats.median([a/b for a,b in zip(base,ts)])
res={'repeat':repeat,'threads_affinity':cpu,'rounds':rounds,'repo_headers':len(source),'cases':{}}
cases=[('prefix',100000,96,1),('plain',100000,96,1),('multi',100000,96,1),('random',100000,96,1),('fixtures',len(source)*40,96,1),('collision',100000,96,1),('sorted',100000,96,1),('prefix',100000,96,4),('multi',100000,96,4),('multi',50000,2048,1)]
if repeat:
    cases+=[('fixtures',len(source),256,1),('collision',100000,96,4)]
    cases+=[('prefix',125000,320,1),('multi',125000,320,1)]
for kind,n,size,threads in cases:
    tag=f'{kind}-{threads}t-{size}B'
    if sys.argv[1:] and tag not in sys.argv[1:]: continue
    path=generate(kind,n,size)
    os.sched_setaffinity(0,cpu[-threads:])
    ref=invoke('orig',path,threads,True)[0]
    for name in modes:
        assert invoke(name,path,threads,True)[0]==ref,(name,tag)
    rec={'records':n,'file_bytes':path.stat().st_size,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'output_sha256':hashlib.sha256(ref).hexdigest(),'parity':True}
    del ref
    t={name:[] for name in modes}
    for k in range(rounds+1):
        order=modes[:]
        r.shuffle(order)
        for name in order:
            dt=invoke(name,path,threads,False)[1]
            if k:t[name].append(dt)
    rec.update(samples_ms=t,median_ms={x:round(stats.median(v),3) for x,v in t.items()},
             median_paired_speedup={x:round(median_ratio(t['orig'],v),4) for x,v in t.items()},
             wins={x:sum(a>b for a,b in zip(t['orig'],v)) for x,v in t.items()})
    res['cases'][tag]=rec
    print(tag,rec['median_ms'],rec['median_paired_speedup'],rec['wins'],flush=True)
    out.write_text(json.dumps(res,indent=2)+'\n')
    os.sched_setaffinity(0,cpu)

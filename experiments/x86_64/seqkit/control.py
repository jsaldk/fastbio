"""Inspect how much of the standalone sort win survives a similar Rust algorithm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess as sp
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('build',type=Path)
parser.add_argument('inputs',type=Path)
parser.add_argument('out',type=Path)
parser.add_argument('--cpu',type=int,required=True)
args=parser.parse_args()
os.sched_setaffinity(0,{args.cpu})
here=Path(__file__).resolve().parent
reference=json.loads((here.parent/'run1.json').read_text())['workloads']
if args.out.exists():
    parser.error('choose a new output file')
exe=args.build/'control'
sp.run(['rustc','--edition=2021','-C','opt-level=3','-C','lto=fat','-C','codegen-units=1',
        '-C','panic=abort','-C','strip=symbols',here/'control.rs','-o',exe],check=True)
commands={'rust':exe,'assembly':args.build/'natural-sort'}
results={}
rng=random.Random(632205)
for name,row in reference.items():
    if name in ('short','medium','long'):
        continue
    path=args.inputs/(name+'.fa')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['input_sha256']:
        raise ValueError(f'{name} wrong fixture')
    for exe in commands.values():
        res=sp.run([exe,path],check=True,capture_output=True)
        if res.stderr or hashlib.sha256(res.stdout).hexdigest()!=row['output_sha256']:
            raise ValueError(f'{name} parity failure')
    ratios=[]
    samples={k:[] for k in commands}
    order=[]
    for i in range(17):
        first=rng.sample(list(commands),2)
        for k in first:
            t=time.perf_counter_ns()
            sp.run([commands[k],path],check=True,stdout=sp.DEVNULL,stderr=sp.PIPE)
            dt=time.perf_counter_ns()-t
            if i>=2:
                samples[k].append(dt)
        if i>=2:
            order.append(first[0])
            ratios.append(samples['rust'][-1]/samples['assembly'][-1])
    results[name]=dict(median=round(median(ratios),4),wins=sum(x>1 for x in ratios),
                       parity=True,first=order,samples_ns=samples)
    print(name,results[name]['median'],results[name]['wins'],flush=True)
args.out.write_text(json.dumps(dict(cpu=args.cpu,results=results),indent=2)+'\n')

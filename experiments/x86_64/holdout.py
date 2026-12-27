"""Fresh text-only inputs independent of the tuning files. Write the report outside the source tree."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
from statistics import median
import subprocess as sp
import tempfile
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('build',type=Path)
parser.add_argument('control',type=Path)
parser.add_argument('out',type=Path)
parser.add_argument('--cpu',type=int,required=True)
args=parser.parse_args()
os.sched_setaffinity(0,{args.cpu})
rng=random.Random(277213983)
order=random.Random(612039)
data={}
if args.out.exists():
    parser.error('provide a new output file')

def evaluate(name,path,sort):
    if sort:
        cmd=['sort','-N','-j','1']
        tool='seqkit'
        pure=[args.build/'natural-sort',path]
    else:
        cmd=['-j','1','sizes','-i']
        tool='ufasta'
        pure=[args.build/'sizes','-i',path]
    commands={'stock':[args.control/'default'/(tool+'-fast'),*cmd,path],
              'backport':[args.control/'candidate'/(tool+'-fast'),*cmd,path],
              'integrated':[args.build/(tool+'-integrated'),*cmd,path],
              'standalone':pure}
    if sort:
        commands['rust_radix']=[args.build/'control',path]
    def invoke(variant,check):
        t=time.perf_counter_ns()
        p=sp.run(commands[variant],check=True,stdin=sp.DEVNULL,
                 stdout=sp.PIPE if check else sp.DEVNULL,stderr=sp.PIPE)
        dt=time.perf_counter_ns()-t
        if p.stderr:
            raise ValueError(f'{name} {variant} unexpected stderr')
        return p.stdout,dt
    gold=invoke('stock',True)[0]
    for k in commands:
        if invoke(k,True)[0]!=gold:
            raise ValueError(f'{name} {k} changed stdout')
    samples={k:[] for k in commands}
    for i in range(13):
        for k in order.sample(list(commands),len(commands)):
            t=invoke(k,False)[1]
            if i>=2:
                samples[k].append(t)
    speed={k:round(median(t/u for t,u in zip(ts,samples['standalone'])),4)
           for k,ts in samples.items()}
    data[name]=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    output_sha256=hashlib.sha256(gold).hexdigest(),
                    equal=True,standalone_vs=speed,samples_ns=samples)
    print(name,speed,flush=True)

with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'fields.fa'
    for mode in ('tickets','ties','nearly_sorted','wrapped'):
        with path.open('wb') as out:
            count=90000 if mode!='wrapped' else 150000
            for i in range(count):
                if mode=='tickets':
                    key=f'{rng.choice(["AM","QA","TEST","Build"])}-{rng.randrange(100000):06}.{rng.randrange(60)}'
                elif mode=='ties':
                    key=f'item{rng.randrange(32)}'
                elif mode=='nearly_sorted':
                    key=f'item{i if i%500 else rng.randrange(count)}'
                else:
                    key=f'row{i}'
                n=rng.randrange(10,241)
                body=b'X'*n
                if mode=='wrapped':
                    body=b'\n'.join(body[j:j+41] for j in range(0,n,41))
                out.write(f'>{key} counter={i}\n'.encode()+body+b'\n')
        evaluate(mode,path,mode!='wrapped')
    args.out.write_text(json.dumps(dict(cpu=args.cpu,results=data),indent=2)+'\n')

"""Interleaved single-CPU comparison with exact output checks. Linux only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess as sp
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['build','control','seq_inputs','ufasta_inputs','output']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--rounds',type=int,default=11)
    parser.add_argument('--seed',type=int,default=62119)
    args=parser.parse_args()
    if args.rounds<1 or args.output.exists():
        parser.error('use a fresh report and a positive round count')
    os.sched_setaffinity(0, {args.cpu})
    rng = random.Random(args.seed)
    data = dict(cpu=args.cpu, rounds=args.rounds, seed=args.seed, workloads={})
    keys = ['stock','backport','integrated','standalone']
    def trial(experiment, path, subcommand, small, options):
        tool=experiment+'-fast'
        commands = {
            'stock':[args.control/'default'/tool,*subcommand,path],
            'backport':[args.control/'candidate'/tool,*subcommand,path],
            'integrated':[args.build/(experiment+'-integrated'),*subcommand,path],
            'standalone':[args.build/small,*options,path],
        }
        def invoke(k,check):
            t=time.perf_counter_ns()
            res=sp.run(commands[k],stdin=sp.DEVNULL,stdout=sp.PIPE if check else sp.DEVNULL,
                       stderr=sp.PIPE,check=True)
            dt=time.perf_counter_ns()-t
            if res.stderr:
                raise ValueError(f'{path} {k} unexpected stderr {res.stderr[:128]}')
            return res.stdout,dt
        out=invoke('stock',True)[0]
        for k in keys[1:]:
            if invoke(k,True)[0]!=out:
                raise ValueError(f'{path} {k} changed stdout')
        samples={k:[] for k in keys}
        order=[]
        for i in range(args.rounds+2):
            run=rng.sample(keys,len(keys))
            if i>=2:
                order.append(''.join(str(keys.index(k)) for k in run))
            for k in run:
                dt=invoke(k,False)[1]
                if i>=2:
                    samples[k].append(dt)
        def ratios(a,b):
            return [x/y for x,y in zip(samples[a],samples[b])]
        def summary(a):
            return {k:round(median(ratios(a,k)),4) for k in keys}
        row=dict(input_sha256=sha256(path.read_bytes()).hexdigest(),output_sha256=sha256(out).hexdigest(),
                 input_bytes=path.stat().st_size,output_bytes=len(out),equal=True,
                 elf_bytes={k:v[0].stat().st_size for k,v in commands.items()},
                 median_ms={k:round(median(v)/1e6,4) for k,v in samples.items()},
                 vs_original=summary('stock'),vs_backport=summary('backport'),
                 wins_vs_backport={k:sum(r>1 for r in ratios('backport',k)) for k in keys},
                 order=order,samples_ns=samples)
        data['workloads'][path.stem]=row
        print(path.stem, row['vs_backport'], row['median_ms'],flush=True)
    for name in ('short','medium','long'):
        trial('ufasta',args.ufasta_inputs/(name+'.fa'),['-j','1','sizes','-i'],'sizes',['-i'])
    for name in ('prefix100000x96','multi100000x96','fixtures94760x96','sorted100000x96',
                 'random100000x96','collision100000x96','plain100000x96','fixtures2369x256'):
        trial('seqkit',args.seq_inputs/(name+'.fa'),['sort','-N','-j','1'],'natural-sort',[])
    with args.output.open('x') as out:
        json.dump(data,out,indent=2)
        out.write('\n')

if __name__=='__main__':
    main()

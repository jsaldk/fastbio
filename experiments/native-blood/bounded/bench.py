"""One-file sizes, with and without first header words. Linux CPU, synthetic bytes."""
import argparse
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time


def expected(raw,header):
    # Independent byte reference. Include CR in payload lengths.
    stops = [i for i,x in enumerate(raw) if x==62 and (i==0 or raw[i-1]==10)]
    rows = bytearray()
    for pos,end in zip(stops,stops[1:]+[len(raw)]):
        nl = raw.find(b'\n',pos,end)
        start = nl+1 if nl>=0 else end
        if header:
            word = raw[pos+1:start].split(b'\n')[0]
            for delim in [b' ',b'\t',b'\r']:
                word = word.split(delim,1)[0]
            rows.extend(word+b' ')
        rows.extend(b'%d %d %d\n' % (end-start-raw.count(b'\n',start,end),start,end))
    return bytes(rows)


def edges():
    for raw in (b'',b'>',b'abc>xyz',b'>>>\n',b'>x\n>y\n>z',b'\x00\n>\xff\t\x80\nQ>\n\xff',
                b'>\r\nQ\r\n> a\n',b'a>\n>h\n\nX\r\n\n',b'>A\x00B\nxx'):
        yield raw
    for length in (262079,262080,262081,524290):
        yield b'>first\r\n\n>'+b'n'*length+b'\tX\nQ\n>last'
    yield b'>\n'*70000
    rng=random.Random(7411)
    for _ in range(114):
        yield b''.join(rng.choice((b'>a',b'X>Y',b'>id\r',b'\r',b'',b'\xff',b'\t',b'>>',
                                    rng.randbytes(rng.randrange(80))))+rng.choice((b'\n',b'\r\n',b''))
                       for _ in range(100))


def write_data(path,shape):
    count,width,wrap={'tiny':(300000,12,1),'medium':(80000,250,1),
                      'wrapped':(80000,60,4),'long':(12000,2000,1)}[shape]
    with path.open('wb') as f:
        for i in range(count):
            f.write(b'>id%d details\n'%i+(b'X'*(width+i%23)+b'\n')*wrap)


def invoke(argv,path,out):
    with out.open('wb') as dest:
        start=time.perf_counter_ns()
        p=subprocess.run([*argv,path],stdout=dest,stderr=subprocess.PIPE,stdin=subprocess.DEVNULL,
                         timeout=30)
        elapsed=time.perf_counter_ns()-start
    if p.returncode or p.stderr:
        raise RuntimeError((argv,p.returncode,p.stderr[:160]))
    return elapsed


def compare(output,truth):
    if output!=truth:
        raise ValueError(f'byte mismatch, sizes {len(output)} vs {len(truth)}')


def run(args,root):
    path=root/'records.fa'
    out=root/'index.txt'
    results=[]
    programs={'stock':args.stock.resolve(),'packed':args.packed.resolve(),'blood':args.blood.resolve()}
    hashes={k:sha256(p.read_bytes()).hexdigest() for k,p in programs.items()}
    if len(set(hashes.values()))!=3:
        raise ValueError('distinct executables required')
    programs['prior']=args.prior.resolve()
    hashes['prior']=sha256(programs['prior'].read_bytes()).hexdigest()
    if len(set(hashes.values()))!=4:
        raise ValueError('distinct executables required')
    count=0
    for header in (False,True):
        rust=['sizes','-H','-i'] if header else ['sizes','-i']
        commands={k:[p,*(['-Hi' if header else '-i'] if k=='blood' else rust)] for k,p in programs.items()}
        if header:
            del commands['prior']
        else:
            commands['prior']=[programs['prior']]
        for raw in edges():
            path.write_bytes(raw)
            truth=expected(raw,header)
            for cmd in commands.values():
                invoke(cmd,path,out)
                compare(out.read_bytes(),truth)
            count+=1
        for shape in ('tiny','medium','wrapped','long'):
            write_data(path,shape)
            truth=expected(path.read_bytes(),header)
            for cmd in commands.values():
                invoke(cmd,path,out)
                compare(out.read_bytes(),truth)
            rows=[]
            for order in list(itertools.permutations(commands))*args.cycles:
                row={}
                for name in order:
                    row[name]=invoke(commands[name],path,out)
                    compare(out.read_bytes(),truth)
                rows.append(row)
            ratios={name:statistics.median(r[name]/r['blood'] for r in rows)
                    for name in commands if name!='blood'}
            peaks={}
            for name,cmd in commands.items():
                observations=[]
                for _ in range(3):
                    report=root/'rss.txt'
                    report.unlink(missing_ok=True)
                    invoke([args.probe.resolve(),report,*cmd],path,out)
                    compare(out.read_bytes(),truth)
                    observations.append(int(report.read_text()))
                peaks[name]=statistics.median(observations)
            print(header,shape,ratios,peaks,flush=True)
            results.append(dict(header=header,shape=shape,speedup=ratios,median_peak_kib=peaks,
                                input_sha256=sha256(path.read_bytes()).hexdigest(),
                                output_sha256=sha256(truth).hexdigest(),trials=rows))
    return dict(edges=count,executables=hashes,results=results)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ['stock','packed','blood','prior','probe','out']:
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--cycles',type=int,default=2)
    args=cli.parse_args()
    if args.cycles<1:
        cli.error('at least one cycle required')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as scratch:
        result=run(args,Path(scratch))
        args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')

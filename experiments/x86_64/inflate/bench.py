"""Generate deterministic gzip fixtures and compare with the original fastgz CLI."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess as sp
import tempfile
import time
import zlib

if not __debug__:
    raise SystemExit('Validation requires Python without -O')
p = argparse.ArgumentParser()
p.add_argument('inflate', type=Path)
p.add_argument('fastgz', type=Path)
p.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
p.add_argument('--rounds', type=int, default=15)
a = p.parse_args()
os.sched_setaffinity(0,{a.cpu})
asm, rust = str(a.inflate.resolve()), str(a.fastgz.resolve())
out = dict(cpu=a.cpu, rounds=a.rounds, model=next(s.split(': ',1)[1] for s in
           Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
           fastgz=sp.check_output([rust,'--version'],text=True).strip(),
           assembler=sp.check_output(['as','--version'],text=True).splitlines()[0],
           zlib=zlib.ZLIB_RUNTIME_VERSION, results={})
rng = random.Random(147)

def bench(name, raw, packed):
    path.write_bytes(packed)
    commands = {'fastgz':[rust,'-dc','-p','1',path], 'asm':[asm,path]}
    assert gzip.decompress(packed) == raw
    for cmd in [*commands.values(), [rust,'-dc',path], ['gzip','-dc',path]]:
        assert sp.check_output(cmd, timeout=15) == raw, (name,cmd[0])
    times = {key:[] for key in commands}
    order = list(commands)
    for i in range(a.rounds+2):
        rng.shuffle(order)
        for key in order:
            t = time.perf_counter_ns()
            sp.run(commands[key], stdout=sp.DEVNULL, check=True)
            dt = time.perf_counter_ns()-t
            if i>=2:
                times[key].append(dt/1e6)
    ratio = [x/y for x,y in zip(times['fastgz'],times['asm'])]
    out['results'][name] = dict(input_bytes=len(packed), output_bytes=len(raw),
        input_sha256=hashlib.sha256(packed).hexdigest(),
        output_sha256=hashlib.sha256(raw).hexdigest(), parity=True,
        median_ms={k:round(statistics.median(v),4) for k,v in times.items()},
        paired_speedup=round(statistics.median(ratio),4),
        wins=sum(x>1 for x in ratio), samples_ms=times)

with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'data.gz'
    source=random.Random(707)
    text=(b'worker=7 time=23:53:06 level=info region=west task=compress batch=42 status=ok\n'*120000)[:8*(1<<20)+17]
    logs=b''.join(f'worker={i%13} time={i%34342} level=info region=west value={source.randrange(100000)} status=ok\n'.encode() for i in range(65000))
    binary=source.randbytes(4*(1<<20)+733)
    bench('stored',binary,gzip.compress(binary,compresslevel=0,mtime=0))
    c=zlib.compressobj(6,zlib.DEFLATED,31,8,zlib.Z_FIXED)
    bench('fixed',text,c.compress(text)+c.flush())
    bench('dynamic',logs,gzip.compress(logs,compresslevel=6,mtime=0))
    for name,raw,flags in [('fastgz_repeated',text,['-1']),('fastgz_logs',logs,['-6']),
                           ('fastgz_binary',binary,['-1']), ('fastgz_bgzf',text,['-1','--bgzf'])]:
        bench(name,raw,sp.check_output([rust,'-c','-p','1',*flags],input=raw,timeout=15))
print(json.dumps(out,indent=2))

"""Cross-check stdout, stderr and process exit against both Rust CLIs."""
import gzip, json, os, random, subprocess as sp, sys
from pathlib import Path
if not __debug__:
    raise SystemExit("Run without -O so validation checks remain enabled")
tools = ['./stock', './rust', './asm']
if len(sys.argv)>2:
    tools.insert(0,str(Path(sys.argv[2]).resolve()))
os.chdir(sys.argv[1])
raw = random.Random(127).randbytes(1_048_593)
data = gzip.compress(raw,mtime=0)
bad = bytearray(data)
bad[-8] ^= 0x80
cases = {}

def compare(label, args, expected, payload=b'', sink=None, partial=False):
    results = []
    for tool in tools:
        params = dict(input=payload)
        if partial:
            r,w = os.pipe2(os.O_NONBLOCK)
            assert os.write(w,b'partial block') == 13
            params = dict(stdin=r)
        try:
            run = sp.run([tool,*args],stdout=sp.PIPE if sink is None else sink,
                         stderr=sp.PIPE,timeout=12,**params)
        finally:
            if partial:
                os.close(r)
                os.close(w)
        results.append((run.returncode,run.stdout,run.stderr))
    assert all(x==results[0] for x in results), (label, [(s,len(o or b''),e) for s,o,e in results])
    code,out,err = results[0]
    assert code == expected, (label,code,err)
    cases[label] = {'status':code,'stdout_bytes':len(out or b''),'stderr_bytes':len(err)}
    return out

assert compare('inflate',['-dc','-p','1'],0,data)==raw
assert compare('concatenated',['-dc','-p','1'],0,data+data)==raw+raw
for n in [1,4]:
    for kind,flags in [('multi',[]), ('bgzf',['--bgzf'])]:
        packed=compare(kind+str(n),['-6','-c','-p',str(n),*flags],0,raw)
        assert gzip.decompress(packed)==raw
        assert compare(kind+'_decode'+str(n),['-dc','-p',str(n)],0,packed)==raw
compare('bad_option',['--not-an-option'],2)
compare('missing',['-c','-p','1','missing.fixture'],1)
compare('directory',['-c','-p','1','.'],1)
compare('partial_EAGAIN',['-c','-p','1'],1,partial=True)
compare('invalid',['-dc'],1,b'nonsense input')
compare('short_header',['-dc'],1,b'\x1f\x8b')
compare('truncated',['-dc'],1,data[:-1])
compare('bad_crc',['-dc'],1,bytes(bad))
compare('test_bad_crc',['-t'],1,bytes(bad))
with open('/dev/full','wb') as sink:
    compare('no_space',['-c','-p','1'],1,raw,sink=sink)
print(json.dumps(cases, indent=2))

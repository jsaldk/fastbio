"""Validity, truncation, corruption and limit checks using inert byte fixtures."""
import argparse
import collections
import gzip
import json
import os
from pathlib import Path
import random
import struct
import subprocess as sp
import tempfile
import zlib

if not __debug__:
    raise SystemExit('Run without -O')
p = argparse.ArgumentParser()
p.add_argument('inflate', type=Path)
p.add_argument('fastgz', type=Path)
p.add_argument('--limits', action='store_true',help='Include 256 MiB output tests')
p.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
a = p.parse_args()
os.sched_setaffinity(0,{a.cpu})
asm, rust = str(a.inflate.resolve()), str(a.fastgz.resolve())
rng = random.Random(901)
M = 1 << 20
stats = collections.Counter()
types = set()

def gz(raw, level=6):
    return gzip.compress(raw, compresslevel=level,mtime=0)

def invoke(packed, expected, label):
    path.write_bytes(packed)
    run=sp.run([asm,path],capture_output=True,timeout=5)
    assert run.returncode == expected and not run.stderr,(label,run.returncode,expected)
    if expected:
        assert not run.stdout,label
    stats[label]+=1
    return run.stdout

def valid(packed, plain, label='ordinary'):
    got=invoke(packed,0,label)
    assert got==plain==gzip.decompress(packed),label
    assert sp.check_output([rust,'-dc','-p','1',path], timeout=5)==got,label

def invalid(packed, label='malformed'):
    invoke(packed,1,label)

def deflate(raw, strategy):
    c=zlib.compressobj(6,zlib.DEFLATED,31,8,strategy)
    return c.compress(raw)+c.flush()

with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'data.gz'
    for n in (0,1,7,8,9,15,16,17,255,256,257,4095,4096,32767,32768,32769,65535,65536,65537,131107):
        for raw in [rng.randbytes(n),(b'Alpha123.'*(n//9+1))[:n]]:
            for level in [0,1,6,9]:
                packed=gz(raw,level)
                types.add((packed[10]>>1)&3)
                valid(packed,raw)
    assert types=={0,1,2}
    for _ in range(72):
        n=rng.randrange(1,50000)
        token=rng.randbytes(rng.choice([1,2,7,19,254,265,513,32767]))
        raw=(token*(n//len(token)+1))[:n]+rng.randbytes(17)
        valid(deflate(raw,rng.choice([zlib.Z_FIXED,zlib.Z_HUFFMAN_ONLY,zlib.Z_RLE,zlib.Z_FILTERED])),raw,'strategies')
    raw=b'hello world'*2000
    packed=gz(raw)
    extras=b'\x08\x00XX\x04\x00testfile.name\x00comment\x00'
    header=packed[:3]+b'\x1f'+packed[4:10]+extras
    header+=struct.pack('<H',zlib.crc32(header)&65535)
    special=header+packed[10:]
    valid(special,raw,'optional_header')
    valid(gz(b'')+special+gz(b'end',0)+gz(b'!'),raw+b'end!', 'concatenated')
    # Non-byte-aligned runs, repeated sync flushes, intra-member history.
    c=zlib.compressobj(6,zlib.DEFLATED,31)
    multi=b''.join(c.compress(raw)+c.flush(zlib.Z_SYNC_FLUSH) for _ in range(11))+c.flush()
    valid(multi,raw*11,'sync_flush')
    for n in range(len(special)):
        invalid(special[:n],'truncated')
    for pos in [0,1,2,3,len(header)-1,*range(len(special)-8,len(special))]:
        changed=bytearray(special)
        changed[pos]^=0x80
        invalid(bytes(changed),'header_or_trailer')
    invalid(packed+packed[:-2],'late_failure')
    invalid(packed+b'junk','trailing_bytes')
    # Bad block type, invalid stored complement, invalid HLIT, missing
    # distance history, reserved fixed length code, and empty code tree.
    for body in [b'\x07', b'\x01\x00\x00\x00\x00', b'\xfd\x00\x00',
                 b'\x03\x02\x00', b'\x1b\x03\x00', b'\x05'+bytes(8)]:
        invalid(packed[:10]+body+bytes(8),'bad_deflate')
    # Independent Python oracle for mutated streams. CRC and size still
    # distinguish a valid change to padding from a payload corruption.
    for _ in range(512):
        src=rng.choice([packed,multi,gz(rng.randbytes(128)),gz(b'z'*112,0)])
        body=bytearray(src)
        body[rng.randrange(10,len(src)-8)]^=1<<rng.randrange(8)
        mutated=bytes(body)
        try:
            expected=gzip.decompress(mutated)
        except (gzip.BadGzipFile, EOFError, zlib.error):
            invalid(mutated,'mutated_reject')
        else:
            assert invoke(mutated,0,'mutated_valid')==expected
    path.write_bytes(gz(raw))
    with open('/dev/full','wb') as sink:
        assert sp.run([asm,path],stdout=sink).returncode==74
    assert sp.run([asm,Path(d)/'absent']).returncode==74
    assert sp.run([asm,d]).returncode==64
    assert sp.run([asm]).returncode==64
    stats['io_or_usage']=4
    empty=gz(b'')
    assert invoke(empty*8192,0,'block_limit')==b''
    invoke(empty*8193,64,'block_limit')
    with path.open('wb') as f:
        f.truncate(128*M+1)
    assert sp.run([asm,path],stdout=sp.DEVNULL).returncode==64
    stats['input_limit']=1
    if a.limits:
        # Exactly 128 MiB input, using 2,048 empty members with padded FEXTRA.
        # Sparse padding avoids constructing a large byte string.
        size = 65536 - len(empty) - 2
        with path.open('wb') as f:
            for _ in range(2048):
                f.write(empty[:3]+bytes([4])+empty[4:10]+struct.pack('<H',size))
                f.seek(size,1)
                f.write(empty[10:])
        assert path.stat().st_size==128*M
        assert sp.check_output([asm,path],timeout=10)==b''
        stats['input_limit']+=1
        # Keep the generator and parent memory bounded to about one MiB.
        c=zlib.compressobj(6,zlib.DEFLATED,31)
        chunk=bytes(M)
        full=b''.join(c.compress(chunk) for _ in range(256))+c.flush()
        path.write_bytes(full)
        with sp.Popen([asm,path],stdout=sp.PIPE) as child:
            for _ in range(256):
                assert child.stdout.read(M)==chunk
            assert not child.stdout.read(1) and child.wait()==0
        stats['output_limit']+=1
        invoke(full+gz(b'!'),64,'output_limit')
print(json.dumps(dict(stats),indent=2))

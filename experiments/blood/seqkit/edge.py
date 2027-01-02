"""End-to-end sort parity for edge conditions. A second oracle checks order and stability."""
from pathlib import Path
import tempfile,random,gzip,os,re,subprocess as sp,sys
P=Path(__file__).resolve().parent
W=Path(os.environ["WORK"]).resolve()
repo=Path(os.environ["FASTBIO"]).resolve()
if not (repo/'tools/seqkit-fast/src').is_dir():
    raise ValueError('FASTBIO must point to the source checkout')
os.environ['LD_LIBRARY_PATH']=str(W)+':'+os.environ.get('LD_LIBRARY_PATH','')
names=sys.argv[1:] or ['bloodcmp','blood','prefix','direct','back']
cnt=indep=0
def key(raw):
    parts=[]
    for part in re.findall(rb'[0-9]+|[^0-9]',raw):
        if part.isdigit():
            digits=part.lstrip(b'0')
            parts.append((48,len(digits),digits,len(part)))
        else: parts.append((part[0],))
    return parts
def test(path,flags,expected=None):
    global cnt,indep
    def invoke(x):
        return sp.run([W/'bin'/x,'sort',*flags,path],stdout=sp.PIPE,stderr=sp.PIPE,check=True,timeout=12).stdout
    ref=invoke('orig')
    if expected is not None:
        assert ref==expected,(path,flags,'independent oracle mismatch')
        indep+=1
    for name in names:
        assert invoke(name)==ref,(path,flags,name)
    cnt+=1
with tempfile.TemporaryDirectory() as tmp:
    D=Path(tmp)
    rng=random.Random(741)
    samples=[b'x0',b'x01',b'x001',b'x0z',b'x0a',b'x00',b'x9',b'x10',b'X1',b'x\x00',b'\xff',b'x1z2',b'x01z2',b'0a',b'x2',b'X-004',b'X-010',b'x7_id2',b'x7_id20',b'a00k9',b'a0k10',b'x',b'']
    for n in [8,9,253,254,255,256,263,264,265,513]:
        samples.extend([b'0'*n+b'1j',b'9'*n+b'a',b'0'*n+b'1k'])
    for n in [2047,2048,2049,5101]:
        for fmt in ['fa','fq']:
            path=D/f'edge.{fmt}'
            seq=b'X'*32
            rows=[]
            for i in range(n):
                token=rng.choice(samples)
                header=token+b' row'+str(n-i).encode()
                record=(b'>'+header+b'\n'+seq+b'\n') if fmt=='fa' else b'@'+header+b'\n'+seq+b'\n+\n'+b'I'*32+b'\n'
                rows.append((token,header,record))
            path.write_bytes(b''.join(a[2] for a in rows))
            for flags in [['-N'],['-N','-r'],['-N','-n'],['-N','-i'],['-N','-n','-r']]:
                idx=int('-n' in flags)
                expected=b''.join(a[2] for a in sorted(rows,key=lambda a:key(a[idx].lower() if '-i' in flags else a[idx]),reverse='-r' in flags))
                for threads in ['1','4']:
                    test(path,flags+['-j',threads],expected)
            for flags in [[],['-s','-N'],['-l','-N'],['-b','-N'],['-N','--id-regexp','(row[0-9]+)']]:
                test(path,flags+['-j','2'])
            if fmt=='fa':test(path,['-N','-2','-j','2'])
            gz=path.with_suffix('.gz')
            gz.write_bytes(gzip.compress(path.read_bytes(),mtime=0))
            test(gz,['-N','-j','2'])
            path.write_bytes(path.read_bytes().replace(b'\n',b'\r\n').rstrip(b'\r\n'))
            test(path,['-N','-j','2'])
    path=D/'tiny.fa'
    for b in [b'',b'>x',b'>x\n>x\n',b'>z0\nX\nX\n>z2\nX\n',b'>q\nX\n',b'>x001\nXX\n>x2\nXX',b'>dupe\nX\n'*5000]:
        path.write_bytes(b)
        test(path,['-N','-j','1'])
    for path in sorted((repo/'tools').rglob('*')):
        if path.suffix in ('.fa','.faa','.fasta') and path.is_file() and path.read_bytes().startswith(b'>'):
            test(path,['-N','-j','1'])
print(f'{cnt} full CLI cases per variant with byte parity, including {indep} also checked against a separate Python ordering oracle. Variants: {names}.')

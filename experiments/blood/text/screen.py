"""Find general text operations and time isolated equivalents. No app is run."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess as sp
import tempfile
import time

HERE = Path(__file__).resolve().parent
RUST = ('.trim()', '.trim_start()', '.trim_end()', '.to_ascii_lowercase().as_str()', 'String::from_utf8_lossy(')
NAMES = ('trim', 'trim_start', 'trim_end', 'lower', 'lossy')
IGNORED = {'tests','benches','test','target','vendor','third_party','examples'}


def inventory(repo):
    for folder in sorted((repo/'tools').iterdir()):
        if not folder.is_dir() or folder.name.startswith('.'):
            continue
        rust = (folder/'Cargo.toml').exists()
        hits = []
        for path in sorted(folder.rglob('*.rs') if rust else folder.glob('*.py')):
            parts = path.relative_to(folder).parts
            if (IGNORED.intersection(parts) or path.name.startswith('test_')
                    or rust and 'src' not in parts or path.is_symlink()):
                continue
            for n, line in enumerate(path.read_text().splitlines(),1):
                line = line.strip()
                if not line or line.startswith(('//','#')):
                    continue
                for mode, pattern in enumerate(RUST if rust else ('.strip()',)):
                    if pattern in line:
                        # Prefer calls on fields over argument parsing and diagnostics.
                        cold = path.stem in ('gpu','cuda','cli','args','simd','options')
                        hits.append((mode, cold, path, n, pattern))
        row = dict(tool=folder.name, language='rust' if rust else 'python')
        if hits:
            mode, _, path, n, pattern = min(hits)
            row.update(operation=NAMES[mode] if rust else 'strip', site=str(path.relative_to(repo)),
                       line=n, pattern=pattern, candidates=len(hits))
        else:
            row.update(operation=None, candidates=0)
        yield row


def fixture(repo, row, count):
    # Every sample is synthetic text drawn from its matched source file.
    tokens = re.findall(rb'[A-Za-z_][A-Za-z0-9_]{1,39}',(repo/row['site']).read_bytes())
    rng = random.Random(row['tool'])
    pads = [b'',b'',b'',b'',b' ',b'\t',b'\r\n',b'\x0b',b'\x0c',b'  ']
    fields = [b'',b' ',b'\t\x0b\r\n',b'\0',b'A\x00B',b'a'*255]
    for i in range(count-len(fields)):
        field = rng.choice(tokens)
        if i%7 == 0:
            field = (field+b'.'+rng.choice(tokens))*2
        fields.append(rng.choice(pads)+field+rng.choice(pads))
    if row['operation']=='lossy':
        fields[20:24]=[b'\xff',b'a\xc2',b'\xe1\x80\xff',b'\xc3\xa6']
    return fields


def py_reference(fields, mode):
    if mode == 4:
        return [s.decode('utf8','replace').encode() for s in fields]
    return [[bytes.strip,bytes.lstrip,bytes.rstrip,bytes.lower][mode](s) for s in fields]


def python_strip(rows, variant):
    # Try the ASCII path and preserve Python-only whitespace on fallback.
    t=time.perf_counter_ns()
    if variant=='original':
        values=[x.strip() for x in rows]
    elif variant=='direct':
        values=list(map(str.strip, rows))
    else:
        values=[x.strip(' \t\n\v\f\r\x1c\x1d\x1e\x1f') if x.isascii() else x.strip() for x in rows]
    return time.perf_counter_ns()-t, values


def build(work):
    project=work/'native'
    shutil.copytree(HERE/'native',project)
    sp.run(['blood','test'],cwd=project,check=True)
    sp.run(['blood','build','--release','-o',work/'native-test'],cwd=project,check=True)
    rust=['rustc','--edition=2021','-O',HERE/'probe.rs']
    sp.run([*rust,'--test','-o',work/'checks'],check=True)
    sp.run([work/'checks'],check=True)
    sp.run([*rust,'-o',work/'probe'],check=True)


def trial(work, row, fields, rounds):
    py = row['language']=='python'
    mode=0 if py else NAMES.index(row['operation'])
    frame=bytes([mode])+b''.join(bytes([len(s)])+s for s in fields)
    expected=py_reference(fields,mode)
    want=b''.join(len(s).to_bytes(2,'little')+s for s in expected)
    # Native Blood is an executable parity prototype. Its framing costs
    # differ from the host, so do not report cross-runtime speed ratios.
    native=sp.run([work/'native-test'],input=frame,capture_output=True,check=True)
    if native.stdout != want:
        raise ValueError(f"{row['tool']}: Blood output differs from oracle")
    if py:
        text=[x.decode('ascii') for x in fields]
        want_text=[x.decode('ascii') for x in expected]
    rng=random.Random(row['tool']+'-order')
    times={v:[] for v in ('original','direct','backport')}
    for r in range(rounds+1):
        order=list(times)
        rng.shuffle(order)
        for v in order:
            if py:
                elapsed, out=python_strip(text,v)
                matches=out==want_text
            else:
                p=sp.run([work/'probe',v],input=frame,capture_output=True,check=True)
                elapsed=int(p.stderr)
                matches=p.stdout==want
            if not matches or elapsed<=0:
                raise ValueError(f"{row['tool']}: invalid {v} result")
            if r:
                times[v].append(elapsed)
    def ratio(a,b):
        return round(statistics.median(x/y for x,y in zip(times[a],times[b])),4)
    return dict(parity=True, fields=len(fields), input_sha256=hashlib.sha256(frame).hexdigest(),
                output_sha256=hashlib.sha256(want).hexdigest(), samples_ns=times,
                direct=ratio('original','direct'), backport=ratio('original','backport'),
                backport_vs_direct=ratio('direct','backport'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--inventory-only',action='store_true')
    parser.add_argument('--rounds',type=int,default=9)
    parser.add_argument('--fields',type=int,default=16384)
    parser.add_argument('--cpu',type=int)
    args=parser.parse_args()
    repo=args.repo.resolve()
    out=args.output.resolve()
    if not (repo/'tools').is_dir() or out.exists() or repo in out.parents or args.rounds<1 or not 256<=args.fields<=250000:
        parser.error('specify a checkout and a fresh output file outside it (256 to 250000 fields)')
    rows=list(inventory(repo))
    print(len(rows),collections.Counter(x['operation'] for x in rows),flush=True)
    payload=dict(kind='isolated text operations',rows=rows)
    if not args.inventory_only:
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            build(work)
            if args.cpu is not None:
                os.sched_setaffinity(0,{args.cpu})
            payload.update(cpu=sorted(os.sched_getaffinity(0)), rounds=args.rounds,
                           versions=[sp.check_output([x,'--version'],text=True).splitlines()[0] for x in ('rustc','blood')])
            for i,row in enumerate(rows):
                if row['operation']:
                    row['trial']=trial(work,row,fixture(repo,row,args.fields),args.rounds)
                if (i+1)%20==0:
                    print('screened',i+1,flush=True)
    with out.open('x') as f:
        json.dump(payload,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    main()

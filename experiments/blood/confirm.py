"""Cross-check two prebuilt feature branches with the optional FastBio PR 51 runner."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys


def cases(args):
    for name in ['short','medium','long']:
        yield (name, 'ufasta-fast', 'packed', args.ufasta / 'cli_control',
               ['-j', '1', 'sizes', '-i', args.ufasta / (name+'.fa')])
    for name in ['prefix100000x96','multi100000x96','fixtures94760x96','sorted100000x96']:
        yield (name, 'seqkit-fast', 'combined', args.seqkit / 'bin/direct',
               ['sort','-N','-j','1', args.seqkit / 'inputs' / (name+'.fa')])


def summary(paths, out):
    writer = csv.writer(out, delimiter='\t', lineterminator='\n')
    fields = ['variant','speedup','wins','pairs','status','base_ms','variant_ms',
              'base_peak_kib','variant_peak_kib','bytes']
    writer.writerow(['case','tool',*fields,'base_bytes','output_sha256'])
    for path in paths:
        d = json.loads(path.read_text())
        if len(d['output_sha256']) != 1 or len(d['rows']) != 2:
            raise ValueError(f'{path} incomplete comparison')
        for r in d['rows']:
            if r['status'] not in ('eligible','no win') or r['pairs'] != d['summary']['pairs_requested']:
                raise ValueError(f'{path} failed a check')
            writer.writerow([path.stem,d['tool'],*(r[f] for f in fields),d['summary']['base_bytes'],d['output_sha256'][0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runner',type=Path,help='path to profile_trials.py')
    parser.add_argument('builds',type=Path,help='directory containing default/ and candidate/ binaries')
    parser.add_argument('ufasta',type=Path,help='ufasta replay work directory')
    parser.add_argument('seqkit',type=Path,help='SeqKit replay work directory')
    parser.add_argument('out',type=Path,help='fresh local results directory')
    parser.add_argument('--cpu',type=int,default=min(os.sched_getaffinity(0)))
    parser.add_argument('--pairs',type=int,default=12)
    args = parser.parse_args()
    args.ufasta = args.ufasta.resolve()
    args.seqkit = args.seqkit.resolve()
    args.out.mkdir()
    os.sched_setaffinity(0,{args.cpu})
    paths = []
    for name, tool, tag, direct, argv in cases(args):
        path = args.out / (name+'.json')
        sp.run([sys.executable,args.runner,'--tool',tool,'--out',path,
                '--baseline',args.builds/'default'/tool,'--candidate',f'direct={direct}',
                '--candidate',f'{tag}={args.builds/"candidate"/tool}',
                '--pairs',str(args.pairs),'--',*argv],check=True)
        paths.append(path)
    with (args.out/'summary.tsv').open('x') as out:
        summary(paths,out)


if __name__ == '__main__':
    main()

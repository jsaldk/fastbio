"""Build the preferred standalone ufasta binary. No installs or network access."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stream_arms import ARMS, WINDOW, PRIMARY

PIN = '8c12c6693099531ad39d0b19b247ff2de7705fe5'
DIGEST = 'a70ddbf821dd5b93277055b6339ace5e94e2fdee5aa066a1ac820dc25dec2485'
VARIANTS = {key: ARMS[key][1] for key in ('read512', 'read512-seq', 'window-seq')}
VARIANTS['window'] = WINDOW
TOOLS = ('fx2tab', 'seq')


def guard():
    where = ' '.join([platform.node(), os.getenv('SLURM_JOB_NODELIST', ''),
                      os.getenv('SLURM_JOB_PARTITION', '')])
    if 'puma' in where.lower() or (platform.system(), platform.machine()) != ('Linux', 'x86_64'):
        raise SystemExit('Requires a non-Puma Linux x86-64 host')
    if os.sysconf('SC_PAGE_SIZE') != 4096:
        raise SystemExit('Expected 4 KiB pages')


def main():
    guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--next', action='store_true', help='also build the next trials')
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    if os.getenv('ASM_SOURCE'):
        data = (Path(os.environ['ASM_SOURCE'])/'decimal/decimal.S').read_bytes()
    else:
        data = sp.check_output(['git', 'show', PIN+':experiments/x86_64/decimal/decimal.S'],
                               cwd=HERE)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise SystemExit('Unexpected #63 decimal formatter')
    with tempfile.TemporaryDirectory() as tmp:
        obj, decimal = Path(tmp)/'scan.o', Path(tmp)/'decimal.o'
        sp.run(['as', '--64', '-o', decimal, '-'], input=data, check=True)

        def build(name, source, defines, lengths=True):
            flags = []
            for symbol, value in defines.items():
                flags.extend(['--defsym', f'{symbol}={value}'])
            sp.run(['as', '--64', *flags, source, '-o', obj], check=True)
            sp.run(['ld', '-z', 'noexecstack', '-o', dest/name, obj,
                    *([decimal] if lengths else [])], check=True)

        build('ufasta-sizes', HERE.parent/'stream.S', ARMS[PRIMARY][1])
        sp.run([sys.executable, '-B', HERE.parent/'fuzz.py', dest/'ufasta-sizes'], check=True)
        if args.next:
            for tool in TOOLS:
                for variant, defines in dict(VARIANTS, split37={'BLOCK': 37}).items():
                    flags = dict(defines)
                    if tool == 'fx2tab':
                        flags['LENGTHS'] = 1
                    build(tool+'-'+variant, HERE/'fasta.S', flags, tool == 'fx2tab')
            sp.run(['cc', '-O2', '-Wall', '-Wextra', '-Werror', HERE.parent/'measure.c',
                    '-o', dest/'measure'], check=True)
            sp.run([sys.executable, '-B', HERE/'bench.py', dest, '--check-only'], check=True)


if __name__ == '__main__':
    main()

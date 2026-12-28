"""Opt-in assembly configurations and their single-change controls."""
from pathlib import Path
import subprocess as sp
import sys

PRIMARY = 'window-seq'  # standalone ufasta-sizes, see ports/build.py
BLOCK = 512 * 1024
OUT = 192 * 1024
READ = dict(BLOCK=BLOCK)
WINDOW = dict(READ, WINDOW=1)
ARMS = {
    'read512': ('stream-asm', READ),
    'read512-seq': ('read512', dict(READ, SEQUENTIAL=1)),
    'window-seq': ('window', dict(WINDOW, SEQUENTIAL=1)),
    'window-out': ('window', dict(WINDOW, OUT=OUT)),
    'window-carry': ('window', dict(WINDOW, CARRY=1)),
    'window-tally': ('long128', dict(WINDOW, LONG128=1, TALLY=1)),
    'window-fused': ('window-tally', dict(WINDOW, LONG128=1, TALLY=1,
                                         OUT=OUT, SEQUENTIAL=1, CARRY=1)),
}


def build(destination, decimal):
    source = Path(__file__).with_name('stream.S')
    programs = []
    for name, (_, defines) in ARMS.items():
        flags = []
        for symbol, value in defines.items():
            flags.extend(['--defsym', f'{symbol}={value}'])
        obj = destination/(name+'.o')
        exe = destination/name
        sp.run(['as', '--64', *flags, source, '-o', obj], check=True)
        sp.run(['ld', '-z', 'noexecstack', '-o', exe, obj, decimal], check=True)
        programs.append(exe)
    sp.run([sys.executable, '-B', source.with_name('fuzz.py'), *programs], check=True)


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))

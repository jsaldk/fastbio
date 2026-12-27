"""Build temporary copies from the fastgz #57 tree. No checkout changes."""
from pathlib import Path
import os, platform, shutil, subprocess as sp, sys

if (platform.system(), platform.machine()) != ('Linux', 'x86_64'):
    raise SystemExit('Requires Linux x86-64')
here = Path(__file__).resolve().parent
src = Path(sys.argv[1]).resolve() / 'tools' / 'fastgz'
tmp = Path(sys.argv[2]).resolve()
tmp.mkdir(parents=True, exist_ok=True)
pkg = tmp / 'pkg'
shutil.copytree(src, pkg, ignore=shutil.ignore_patterns('target'))
os.environ['CARGO_TARGET_DIR'] = str(tmp / 'target')

def cargo(action, *args):
    sp.run(['cargo',action,'--locked','--offline','-j2',*args],cwd=pkg,check=True)

def build(label, *args):
    cargo('build','--release',*args)
    shutil.copy2(tmp/'target/release/fastgz',tmp/label)

def replace(text, old, new, n=1):
    if text.count(old) != n:
        raise ValueError(f'Unexpected fastgz source for {old!r}. Use e3a9786.')
    return text.replace(old,new)

for name in ['fill','copy']:
    sp.run(['as','--64',here/(name+'.S'),'-o',tmp/(name+'.o')],check=True)
sp.run(['ld','-o',tmp/'copy',tmp/'copy.o',tmp/'fill.o'],check=True)
flags = ['--features','reuse-input']
build('stock')
build('rust',*flags)
# Preserve the original pool, worker ordering, framing, writer and codec.
path = pkg/'src/gzip.rs'
text = replace(path.read_text(),
    'pub fn compress_stream<R: Read + Send, W: Write>(\n    mut reader: R,\n    writer: W,\n    cfg: CompressConfig,',
    (here/'reader.rs').read_text() + '''
fn compress_blocks<R: Send, W: Write>(
    mut reader: R,
    writer: W,
    cfg: CompressConfig,
    fill: fn(&mut R, &mut Vec<u8>, usize) -> io::Result<usize>,''')
text = replace(text,'read_chunk(&mut reader, &mut in_buf, block_size)?',
               'fill(&mut reader, &mut in_buf, block_size)?',2)
text = replace(text,'#[cfg(feature = "reuse-input")]','#[cfg(all(test, feature = "reuse-input"))]')
path.write_text(text)
path = pkg/'src/main.rs'
path.write_text(replace(path.read_text(),'gzip::compress_stream(', 'gzip::compress_fd(',3))
shutil.copy2(tmp/'fill.o', pkg/'fill.o')
(pkg/'build.rs').write_text('''fn main() {
    println!("cargo:rerun-if-changed=fill.o");
    println!("cargo:rustc-link-arg={}/fill.o", env!("CARGO_MANIFEST_DIR"));
}
''')
build('asm',*flags)
cargo('test',*flags)
sp.run(['gcc','-O2','-Wall','-Wextra','-Werror',here/'check.c',tmp/'fill.o','-o',tmp/'check'],check=True)
sp.run([tmp/'check'],check=True,timeout=10)
# Isolate the exact #57 read loop in a matching Rust stdin-to-stdout probe.
origin = (src/'src/gzip.rs').read_text()
i = origin.index('fn read_chunk(')
j = origin.index('\n}',i)+2
(tmp/'copy.rs').write_text('use std::io::{self, Read, Write};\n'+origin[i:j]+'''
fn main() -> io::Result<()> {
    let mut buf = Vec::with_capacity(1<<20);
    let mut input = io::stdin();
    let mut output = io::stdout().lock();
    while read_chunk(&mut input, &mut buf, 1<<20)? != 0 {
        output.write_all(&buf)?;
    }
    Ok(())
}
''')
sp.run(['rustc','-O','--edition=2021',tmp/'copy.rs','-o',tmp/'copy-rust'],check=True)

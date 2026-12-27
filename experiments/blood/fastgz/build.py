"""Build disposable fastgz copies and two native Blood reader probes."""
import os, shutil, subprocess as sp, sys
from pathlib import Path
src = Path(sys.argv[1]).resolve() / 'tools' / 'fastgz'
tmp = Path(sys.argv[2]).resolve()
tmp.mkdir(parents=True, exist_ok=True)
here = Path(__file__).resolve().parent
os.environ.update(CARGO_TARGET_DIR=str(tmp/'target'), BLOOD_JOBS='2')
def run(*args, cwd):
    sp.run(args, cwd=cwd, check=True)
for variant in ['literal', 'reuse']:
    pkg = tmp / ('reader-' + variant)
    shutil.copytree(here/'blood', pkg)
    if variant == 'reuse':
        main = pkg/'main.blood'
        main.write_text(main.read_text().replace('REUSE: bool = false','REUSE: bool = true'))
    run('blood', 'check', cwd=pkg)
    run('blood', 'build', '--release', '-o', tmp/('blood-'+variant), cwd=pkg)
pkg = tmp/'tools'/'fastgz'
shutil.copytree(src, pkg, ignore=shutil.ignore_patterns('target'))
def cargo(action, *args):
    run('cargo', action, '--locked', '--offline', '-j2', *args, cwd=pkg)
def build(name, *args):
    cargo('build','--release',*args)
    shutil.copy2(tmp/'target'/'release'/'fastgz', tmp/name)
build('stock')
run('patch','-s','-p1','-i',here/'reuse-input.patch',cwd=tmp)
flags = ['--features','reuse-input']
cargo('test')
cargo('test',*flags)
build('candidate', *flags)
# Control moves zero-fill outside the inner loop but retains one per block.
path = pkg/'src/gzip.rs'
src = path.read_text()
needle = '    buf.resize(target, 0);'
assert src.count(needle) == 1
path.write_text(src.replace(needle, '    buf.clear();\n' + needle))
try:
    build('once', *flags)
finally:
    path.write_text(src)

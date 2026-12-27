"""Build freestanding commands, and optionally replace hot functions in two Rust CLIs."""
import argparse
import os
import sys
from pathlib import Path
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent


def run(*a, **kw):
    sp.run(a, check=True, **kw)


def replace_function(path, signature, new):
    source = path.read_text()
    if source.count(signature) != 1:
        raise ValueError(f'Unexpected function count in {path}')
    start = source.index(signature)
    end = source.index('\n}', start) + 2
    path.write_text(source[:start] + new + source[end:])


def integrate(name, checkout, out):
    src = checkout / 'tools' / (name + '-fast')
    dst = out / (name + '-src')
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('target', '.git'))
    if name == 'seqkit':
        obj = 'natural'
        lock = dst/'Cargo.lock'
        if not lock.exists():
            shutil.copyfile(HERE/'seqkit/Cargo.lock',lock)
        replace_function(dst/'src/seq_util.rs','pub fn natural_cmp(a: &[u8], b: &[u8]) -> Ordering {\n    // Equal digit runs', '''pub fn natural_cmp(a: &[u8], b: &[u8]) -> Ordering {
    extern "C" { fn fb_compare(a: *const u8, n: usize, b: *const u8, m: usize) -> i32; }
    // Both slices live across the call. The assembly only reads their stated extents.
    unsafe { fb_compare(a.as_ptr(),a.len(),b.as_ptr(),b.len()).cmp(&0) }
}''')
        replace_function(dst/'src/cmd/sort.rs','fn natural_rank(a: &[u8]) -> u64 {', '''fn natural_rank(a: &[u8]) -> u64 {
    extern "C" { fn fb_rank(a: *const u8, n: usize) -> u64; }
    unsafe { fb_rank(a.as_ptr(),a.len()) }
}''')
    else:
        obj = 'decimal'
        replace_function(dst/'src/fasta.rs','pub fn push_u64(out: &mut Vec<u8>, v: u64) {', '''pub fn push_u64(out: &mut Vec<u8>, v: u64) {
    extern "C" { fn fb_u64(dst: *mut u8, v: u64) -> usize; }
    out.reserve(20);
    let len = out.len();
    // fb_u64 initializes exactly 1..=20 bytes, checked separately with canaries.
    unsafe {
        let written = fb_u64(out.as_mut_ptr().add(len), v);
        assert!(written <= 20);
        out.set_len(len + written);
    }
}''')
    p = dst / 'build.rs'
    code = p.read_text()
    if code.count('fn main() {') != 1:
        raise ValueError('unexpected build script')
    p.write_text(code.replace('fn main() {','fn main() {\n    println!("cargo:rustc-link-arg={}",std::env::var("FB_ASM").unwrap());\n    println!("cargo:rerun-if-env-changed=FB_ASM");'))
    env = dict(os.environ, FB_ASM=str(out/(obj+'.o')), CARGO_TARGET_DIR=str(dst/'target'))
    for action in ('build','test'):
        run('cargo',action,'--release','--offline','--locked','--features','blood-backport','-j2',cwd=dst,env=env)
    shutil.copy2(dst / 'target/release' / (name+'-fast'),out / (name+'-integrated'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seqkit',type=Path,help='FastBio checkout of #59')
    parser.add_argument('--ufasta',type=Path,help='FastBio checkout of #56')
    parser.add_argument('--registry',type=Path,help='pinned FastBio source tree for the assembly launcher')
    args=parser.parse_args()
    if sys.platform!='linux' or os.uname().machine!='x86_64':
        parser.error('requires Linux x86-64')
    out=args.out.resolve()
    out.mkdir()
    for source in ['common/io','seqkit/natural','seqkit/wide','seqkit/sort','decimal/decimal',
                   'ufasta/sizes','inflate/inflate','fastgz/fill','fastgz/copy']:
        run('as','--64',HERE/(source+'.S'),'-o',out/(Path(source).name+'.o'))
    targets = {'sizes':['io','sizes','decimal'], 'natural-sort':['io','sort','natural','wide'],
               'inflate':['inflate'], 'copy':['copy','fill']}
    if args.registry:
        with (out/'metadata.inc').open('x') as metadata:
            run(sys.executable,HERE/'launcher/metadata.py',args.registry/'cli/src/main.rs',stdout=metadata)
        run('as','--64',HERE/'launcher/listing.s','-o','listing.o',cwd=out)
        targets['list-x86']=['listing']
    for binary, objects in targets.items():
        run('ld','-z','noexecstack','-o',out/binary,*(out/(o+'.o') for o in objects))
        if sp.check_output(['nm','-u',out/binary]).strip():
            raise ValueError('unresolved external symbol')
    for name in ('ufasta','seqkit'):
        repo=getattr(args,name)
        if repo:
            integrate(name,repo.resolve(),out)


if __name__ == '__main__':
    main()

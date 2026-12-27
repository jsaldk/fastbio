"""Build the eleven optional PR 60 tools in scratch with fb_u64 as formatter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent
TOOLS = ('blastmask','bowtie1','bowtie2','gffread','kaiju','makeblastdb','mummer',
         'sga','snap','trimmomatic','windowmasker')
ADAPTER = """
#[inline]
pub fn push_u64(out: &mut Vec<u8>, v: u64) {
    extern "C" { fn fb_u64(dst: *mut u8, value: u64) -> usize; }
    out.reserve(20);
    let len = out.len();
    // fb_u64 initializes exactly 1..=20 bytes and retains no references.
    unsafe {
        let n = fb_u64(out.as_mut_ptr().add(len), v);
        assert!((1..=20).contains(&n));
        out.set_len(len + n);
    }
}
"""
LINK = """
    if std::env::var_os("CARGO_FEATURE_BLOOD_BACKPORT").is_some() {
        println!("cargo:rustc-link-search=native={}/../../shared",env!("CARGO_MANIFEST_DIR"));
        println!("cargo:rustc-link-lib=static=fbdecimal");
    }
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pr60',type=Path)
    parser.add_argument('scratch',type=Path)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--cache',type=Path,help='optional reusable Cargo target root')
    parser.add_argument('--original',type=Path,help='directory of prebuilt original binaries')
    args=parser.parse_args()
    src=args.pr60.resolve()
    out=args.scratch.resolve()
    if src==out or src in out.parents:
        parser.error('specify a new scratch directory outside the source checkout')
    cache=(args.cache or out/'target').resolve()
    out.mkdir()
    shared=out/'shared'
    shared.mkdir()
    old=(src/'shared/packed_decimal.rs').read_text()
    (shared/'packed_decimal.rs').write_text(ADAPTER+old[old.index('#[test]'):])
    sp.run(['as','--64',HERE/'decimal.S','-o',shared/'decimal.o'],check=True)
    sp.run(['ar','rcs',shared/'libfbdecimal.a',shared/'decimal.o'],check=True)
    (out/'bin').mkdir()

    def build(short):
        name=short+'-fast'
        dst=out/'tools'/name
        shutil.copytree(src/'tools'/name,dst,ignore=shutil.ignore_patterns('target','.git'))
        if not (dst/'Cargo.lock').exists():
            shutil.copyfile(HERE/'locks'/(name+'.lock'),dst/'Cargo.lock')
        script=dst/'build.rs'
        text=script.read_text()
        if text.count('fn main() {')!=1:
            raise ValueError(f'{name} unexpected build script')
        script.write_text(text.replace('fn main() {','fn main() {'+LINK))
        target=cache/name
        env=dict(os.environ,CARGO_TARGET_DIR=str(target))
        def cargo(action,flags):
            return sp.run(['cargo',action,'--locked','--offline','-j1',*flags],
                          capture_output=True,check=True,cwd=dst,env=env)
        opts=['--features','blood-backport']
        checks=cargo('test',[*opts,'packed_'])
        n=sum(b'packed_' in line and line.endswith(b'... ok') for line in checks.stdout.splitlines())
        if n!=(4 if short=='windowmasker' else 2):
            raise ValueError(f'{name} missed focused test')
        def save(folder):
            path=out/folder/name
            path.parent.mkdir(exist_ok=True)
            shutil.copy2(target/'release'/name,path)
            return path
        if args.original:
            baseline=args.original.resolve()/name
        else:
            cargo('build',['--release','--bins'])
            baseline=save('default')
        cargo('build',['--release','--bins',*opts])
        new=save('bin')
        for flag in ['--help','--version','--unknown-option-1234']:
            def invoke(binary):
                p=sp.run([binary,flag],cwd=dst,capture_output=True,stdin=sp.DEVNULL,timeout=8)
                return p.returncode,p.stdout,p.stderr
            if invoke(baseline)!=invoke(new):
                raise ValueError(f'{name} {flag} differs')
        result=dict(tool=name,tests=n,cli_matches=3,original_bytes=baseline.stat().st_size,
                    integrated_bytes=new.stat().st_size)
        print(result,flush=True)
        return result

    with ThreadPoolExecutor(args.jobs) as pool:
        results=list(pool.map(build,TOOLS))
    (out/'builds.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()

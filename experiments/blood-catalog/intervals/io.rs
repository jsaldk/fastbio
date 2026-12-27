// Shared Linux I/O for the two standalone Rust backports. Inputs must
// remain immutable for the duration of a run.
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::process::ExitCode;
use std::{env, fs::File, ptr, slice};

extern "C" {
    fn mmap(addr: *mut u8, size: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, size: usize) -> i32;
}

fn run(name: &std::ffi::OsStr) -> Option<()> {
    let file = File::open(name).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > i32::MAX as u64 { return None; }
    let n = metadata.len() as usize;
    if n == 0 { return Some(()); }
    // Read-only private mapping of a frozen file. No reference survives convert.
    let p = unsafe { mmap(ptr::null_mut(), n, 1, 2, file.as_raw_fd(), 0) };
    if p.is_null() || p as isize == -1 { return None; }
    let out = convert(unsafe { slice::from_raw_parts(p, n) });
    unsafe { munmap(p, n); }
    let mut stdout = io::stdout().lock();
    stdout.write_all(&out?).ok()?;
    stdout.flush().ok()
}

fn main() -> ExitCode {
    let a: Vec<_> = env::args_os().skip(1).collect();
    if a.len() != ARGS.len() + 1 || !a.iter().zip(ARGS).all(|(s, want)| s == want) {
        return ExitCode::from(2);
    }
    if run(a.last().unwrap()).is_some() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

// Rust backport of fastq/main.blood. A single immutable regular input.
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::process::ExitCode;
use std::{env, fs::File, ptr, slice};

extern "C" {
    fn mmap(addr: *mut u8, size: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, size: usize) -> i32;
}

fn convert(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 2);
    let mut i = 0;
    while i < data.len() {
        let header = i + data[i..].iter().position(|&b| b == b'\n')?;
        if data[i] != b'@' || header <= i+1 || data[header-1] == b'\r' { return None; }
        let start = header+1;
        let end = start + data[start..].iter().position(|&b| b == b'\n')?;
        if end == start || data[end-1] == b'\r' || data.get(end+1) != Some(&b'+') { return None; }
        let plus = end+1 + data[end+1..].iter().position(|&b| b == b'\n')?;
        let quality = plus+1;
        let n = end-start;
        let stop = quality.checked_add(n)?;
        if data.get(quality..stop)?.contains(&b'\n') ||
            (stop < data.len() && data[stop] != b'\n') { return None; }
        out.push(b'>');
        out.extend_from_slice(&data[i+1..=end]);
        i = stop + usize::from(stop < data.len());
    }
    Some(out)
}

fn run(name: &std::ffi::OsStr) -> Option<()> {
    let file = File::open(name).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > isize::MAX as u64 { return None; }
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
    let name = match a.as_slice() {
        [cmd, file] if cmd == "fq2fa" => file,
        [cmd, flag, file] if cmd == "seq" && flag == "-A" => file,
        _ => return ExitCode::from(2),
    };
    if run(name).is_some() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

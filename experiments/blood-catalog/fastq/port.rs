// Rust backport of fastq/main.blood. A single immutable regular input.
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::process::ExitCode;
use std::{env, fs::File, ptr, slice};

extern "C" {
    fn mmap(addr: *mut u8, size: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, size: usize) -> i32;
}

// Mirror Blood's find_byte with a bounded 16-byte scan. SSE2 is in the
// Linux x86-64 baseline. The scalar tail never reads past the slice.
#[inline]
fn lf(bytes: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i + 16 <= bytes.len() {
        // At least 16 readable bytes remain. The load accepts any alignment.
        let mask = unsafe {
            let word = _mm_loadu_si128(bytes.as_ptr().add(i).cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(word, _mm_set1_epi8(10)))
        };
        if mask != 0 { return Some(i + mask.trailing_zeros() as usize); }
        i += 16;
    }
    bytes[i..].iter().position(|&b| b == 10).map(|pos| i+pos)
}

fn convert(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        let header = i + lf(&data[i..])?;
        if data[i] != b'@' || header <= i+1 || data[header-1] == b'\r' { return None; }
        let start = header+1;
        let end = start + lf(&data[start..])?;
        if end == start || data[end-1] == b'\r' || data.get(end+1) != Some(&b'+') { return None; }
        let plus = end+1 + lf(&data[end+1..])?;
        let quality = plus+1;
        let n = end-start;
        let stop = quality.checked_add(n)?;
        if lf(data.get(quality..stop)?).is_some() ||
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

// Linux x86-64 Rust backport of the mapped Blood decoder.
use std::{env, fs::File, io::{self, Write}, os::fd::AsRawFd, process, ptr, slice};
use std::ffi::c_void;

#[link(name = "deflate")]
extern "C" {
    fn libdeflate_alloc_decompressor() -> *mut c_void;
    fn libdeflate_free_decompressor(p: *mut c_void);
    fn libdeflate_deflate_decompress_ex(
        p: *mut c_void, src: *const u8, n: usize, dst: *mut u8, cap: usize,
        used: *mut usize, size: *mut usize
    ) -> i32;
    fn libdeflate_crc32(seed: u32, buf: *const u8, n: usize) -> u32;
    fn mmap(p: *mut c_void, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(p: *mut c_void, n: usize) -> i32;
}

fn start(s: &[u8]) -> Option<usize> {
    if s.len() < 18 || s[..3] != [31,139,8] || s[3] >= 32 { return None }
    let mut i = 10;
    if s[3] & 4 != 0 { i = 12 + u16::from_le_bytes([s[10],s[11]]) as usize; }
    for mask in [8,16] {
        if s[3] & mask != 0 { i += s.get(i..)?.iter().position(|&b| b == 0)? + 1; }
    }
    if s[3] & 2 != 0 { i += 2; }
    (i + 8 < s.len()).then_some(i)
}

fn decode(mut s: &[u8], check: bool, codec: *mut c_void) -> Option<()> {
    let hint = s.get(s.len().saturating_sub(4)..)?.try_into().ok().map(u32::from_le_bytes)? as usize;
    let capacity = if (1048576..=16777216).contains(&hint) { hint } else { 1 << 20 };
    let mut out = vec![0; capacity];
    let mut stdout = io::stdout().lock();
    while !s.is_empty() {
        s = &s[start(s)?..];
        let (mut used, mut size) = (0,0);
        loop {
            // Single live codec, disjoint slices and exact allocation sizes.
            match unsafe { libdeflate_deflate_decompress_ex(codec, s.as_ptr(), s.len(),
                    out.as_mut_ptr(), out.len(), &mut used, &mut size) } {
                0 => break,
                3 if out.len() < 64 << 20 => out = vec![0; (out.len()*2).min(64 << 20)],
                _ => return None,
            }
        }
        if used == 0 || used > s.len()-8 || size > out.len() { return None }
        s = &s[used..];
        let crc = unsafe { libdeflate_crc32(0, out.as_ptr(), size) };
        if s[..4] != crc.to_le_bytes() || s[4..8] != (size as u32).to_le_bytes() { return None }
        if !check { stdout.write_all(&out[..size]).ok()?; }
        s = &s[8..];
    }
    stdout.flush().ok()
}

fn run(name: &str, check: bool) -> Option<()> {
    let f = File::open(name).ok()?;
    let meta = f.metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > isize::MAX as u64 { return None }
    let n = meta.len() as usize;
    // The fixture is immutable and the mapping outlives every borrowed slice.
    unsafe {
        let p = mmap(ptr::null_mut(), n, 1, 2, f.as_raw_fd(), 0);
        if p as isize == -1 || p.is_null() { return None }
        let c = libdeflate_alloc_decompressor();
        let result = if c.is_null() { None } else {
            let r = decode(slice::from_raw_parts(p.cast(), n), check, c);
            libdeflate_free_decompressor(c);
            r
        };
        munmap(p, n);
        result
    }
}

fn main() {
    let a: Vec<_> = env::args().skip(1).collect();
    if a.len()!=4 || !matches!(a[0].as_str(), "-dc" | "-t") || a[1]!="-p" || a[2]!="1" || a[3]=="-" {
        process::exit(2)
    }
    if run(&a[3], a[0]=="-t").is_none() {
        eprintln!("invalid gzip stream or member exceeds 64 MiB");
        process::exit(1)
    }
}

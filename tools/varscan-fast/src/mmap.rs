//! Zero-copy POSIX `mmap` input reader with transparent gzip (RFC 1952) and stdin support.

use std::fs::File;
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::slice;

use crate::gzip;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

pub enum InputBytes {
    Mapped {
        ptr: *const u8,
        len: usize,
        _file: File,
    },
    Owned(Vec<u8>),
}

unsafe impl Send for InputBytes {}
unsafe impl Sync for InputBytes {}

impl InputBytes {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            InputBytes::Mapped { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    unsafe { slice::from_raw_parts(*ptr, *len) }
                }
            }
            InputBytes::Owned(v) => v.as_slice(),
        }
    }

    pub fn from_path(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        if meta.is_file() {
            let len = meta.len() as usize;
            if len == 0 {
                return Ok(InputBytes::Owned(Vec::new()));
            }
            let raw = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw != MAP_FAILED {
                let s = unsafe { slice::from_raw_parts(raw as *const u8, len) };
                if gzip::is_gzip(s) {
                    let dec = gzip::decompress_gzip(s)?;
                    unsafe {
                        munmap(raw, len);
                    }
                    return Ok(InputBytes::Owned(dec));
                }
                return Ok(InputBytes::Mapped {
                    ptr: raw as *const u8,
                    len,
                    _file: file,
                });
            }
        }
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        if gzip::is_gzip(&buf) {
            let dec = gzip::decompress_gzip(&buf)?;
            return Ok(InputBytes::Owned(dec));
        }
        Ok(InputBytes::Owned(buf))
    }

    pub fn from_stdin() -> io::Result<Self> {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        if gzip::is_gzip(&buf) {
            let dec = gzip::decompress_gzip(&buf)?;
            return Ok(InputBytes::Owned(dec));
        }
        Ok(InputBytes::Owned(buf))
    }
}

impl Drop for InputBytes {
    fn drop(&mut self) {
        if let InputBytes::Mapped { ptr, len, .. } = self {
            if *len > 0 && !ptr.is_null() {
                unsafe {
                    munmap(*ptr as *mut std::ffi::c_void, *len);
                }
            }
        }
    }
}

/// Partition byte slice into `n_chunks` deterministic line-aligned ranges `(start, end)`.
pub fn split_line_chunks(data: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    let len = data.len();
    if len == 0 {
        return Vec::new();
    }
    let chunks = n_chunks.max(1);
    if chunks == 1 || len < 4096 {
        return vec![(0, len)];
    }
    let target = (len + chunks - 1) / chunks;
    let mut out = Vec::with_capacity(chunks);
    let mut start = 0usize;
    while start < len {
        let mut end = (start + target).min(len);
        if end < len {
            while end < len && data[end] != b'\n' {
                end += 1;
            }
            if end < len {
                end += 1;
            }
        }
        if end > start {
            out.push((start, end));
        }
        start = end;
    }
    out
}

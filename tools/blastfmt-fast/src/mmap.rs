use std::fs::File;
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::slice;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut u8 = (!0usize) as *mut u8;

extern "C" {
    fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
}

pub enum InputBuf {
    Mmap {
        ptr: *mut u8,
        len: usize,
        _file: File,
    },
    Owned(Vec<u8>),
}

unsafe impl Send for InputBuf {}
unsafe impl Sync for InputBuf {}

impl InputBuf {
    pub fn open(path: &str) -> io::Result<Self> {
        if path == "-" {
            let mut buf = Vec::new();
            io::stdin().read_to_end(&mut buf)?;
            return Ok(InputBuf::Owned(buf));
        }
        let file = File::open(Path::new(path))?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len == 0 {
            return Ok(InputBuf::Owned(Vec::new()));
        }
        if meta.is_file() {
            let fd = file.as_raw_fd();
            let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
            if ptr != MAP_FAILED {
                return Ok(InputBuf::Mmap {
                    ptr,
                    len,
                    _file: file,
                });
            }
        }
        let mut f = file;
        let mut buf = Vec::with_capacity(len);
        f.read_to_end(&mut buf)?;
        Ok(InputBuf::Owned(buf))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            InputBuf::Mmap { ptr, len, .. } => unsafe { slice::from_raw_parts(*ptr, *len) },
            InputBuf::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            InputBuf::Mmap { len, .. } => *len,
            InputBuf::Owned(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for InputBuf {
    fn drop(&mut self) {
        if let InputBuf::Mmap { ptr, len, .. } = self {
            if *len > 0 && !ptr.is_null() {
                unsafe {
                    munmap(*ptr, *len);
                }
            }
        }
    }
}

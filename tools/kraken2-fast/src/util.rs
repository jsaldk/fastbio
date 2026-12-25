//! Small shared helpers: fatal errors, read-only mmap, integer formatting.

use std::fs::File;
use std::os::unix::io::AsRawFd;

pub const EX_USAGE: i32 = 64;
pub const EX_DATAERR: i32 = 65;

pub fn prog_name() -> String {
    std::env::args()
        .next()
        .map(|a| a.rsplit('/').next().unwrap_or("kraken2").to_string())
        .unwrap_or_else(|| "kraken2".into())
}

/// `errx(EX_SOFTWARE, ...)` from the classifier: `classify: msg`.
pub fn die(msg: &str) -> ! {
    die_code(70, msg)
}

/// Print `msg` verbatim (caller formats any prefix) and exit with `code`.
pub fn die_plain(code: i32, msg: &str) -> ! {
    eprintln!("{}", msg);
    std::process::exit(code)
}

/// Errors upstream raises inside its `classify` process (`errx`), with the
/// same text and exit code: `classify: msg`.
pub fn die_code(code: i32, msg: &str) -> ! {
    eprintln!("classify: {}", msg);
    std::process::exit(code)
}

/// A fatal error that callers either report and exit with (CLI) or return
/// (C ABI).
#[derive(Debug)]
pub struct Fatal {
    pub code: i32,
    pub msg: String,
    /// raised by upstream's `classify` (prefix `classify:`) or ours
    pub upstream: bool,
}

impl Fatal {
    pub fn upstream(code: i32, msg: impl Into<String>) -> Fatal {
        Fatal { code, msg: msg.into(), upstream: true }
    }
    pub fn tool(code: i32, msg: impl Into<String>) -> Fatal {
        Fatal { code, msg: msg.into(), upstream: false }
    }
    pub fn exit(self) -> ! {
        if self.upstream {
            die_code(self.code, &self.msg)
        } else {
            die_tool(self.code, &self.msg)
        }
    }
}

/// Errors of kraken2-fast's own (no upstream counterpart): `<prog>: msg`.
pub fn die_tool(code: i32, msg: &str) -> ! {
    eprintln!("{}: {}", prog_name(), msg);
    std::process::exit(code)
}

pub struct MappedFile {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn from_file(f: &File, path: &str) -> MappedFile {
        Self::try_from_file(f).unwrap_or_else(|e| die_tool(71, &format!("unable to mmap {}: {}", path, e)))
    }

    pub fn try_from_file(f: &File) -> std::io::Result<MappedFile> {
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(MappedFile { ptr: std::ptr::null_mut(), len: 0 });
        }
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0)
        };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(MappedFile { ptr: p as *mut u8, len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Drop the whole pages inside `[start, end)` from this process's page
    /// tables (RSS); the read-only private mapping refaults them from the page
    /// cache if they are touched again, so contents never change.
    pub fn release_range(&self, start: usize, end: usize) {
        let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as usize;
        let a = start.div_ceil(page) * page;
        let b = (end.min(self.len) / page) * page;
        if b > a {
            unsafe { libc::madvise(self.ptr.add(a) as *mut libc::c_void, b - a, libc::MADV_DONTNEED) };
        }
    }

    pub fn bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}


impl Drop for MappedFile {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
        }
    }
}

/// Append the decimal representation of `v` using a two-digit lookup table.
#[inline]
pub fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    const DIGITS: &[u8; 200] = b"0001020304050607080910111213141516171819\
        2021222324252627282930313233343536373839\
        4041424344454647484950515253545556575859\
        6061626364656667686970717273747576777879\
        8081828384858687888990919293949596979899";
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 20;
    while v >= 100 {
        let d = ((v % 100) * 2) as usize;
        v /= 100;
        i -= 2;
        buf[i] = DIGITS[d];
        buf[i + 1] = DIGITS[d + 1];
    }
    if v >= 10 {
        let d = (v * 2) as usize;
        i -= 2;
        buf[i] = DIGITS[d];
        buf[i + 1] = DIGITS[d + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + v as u8;
    }
    out.extend_from_slice(&buf[i..]);
}

/// `snprintf(fmt, x)` for a single double argument via libc, so rounding is
/// byte-identical to the upstream C++ `sprintf` calls.
pub fn c_format_f64(fmt: &[u8], x: f64) -> Vec<u8> {
    let mut buf = [0u8; 128];
    let mut cfmt = fmt.to_vec();
    cfmt.push(0);
    let n = unsafe {
        libc::snprintf(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), cfmt.as_ptr() as *const libc::c_char, x)
    };
    buf[..(n.max(0) as usize).min(buf.len() - 1)].to_vec()
}

pub fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

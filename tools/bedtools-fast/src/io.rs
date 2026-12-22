use flate2::read::MultiGzDecoder;
use memmap2::Mmap;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

pub enum InputBuf {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl InputBuf {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            InputBuf::Mapped(m) => &m[..],
            InputBuf::Owned(v) => &v[..],
        }
    }

    pub fn open(path: &str) -> io::Result<Self> {
        if path == "-" || path == "stdin" {
            let mut raw = Vec::new();
            io::stdin().lock().read_to_end(&mut raw)?;
            return Self::maybe_decompress(raw);
        }
        let file = File::open(Path::new(path))?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() == 0 {
            let mut raw = Vec::new();
            let mut f = file;
            f.read_to_end(&mut raw)?;
            return Self::maybe_decompress(raw);
        }
        // Check gzip magic header
        let mut magic = [0u8; 2];
        let mut f = file;
        let n = f.read(&mut magic)?;
        if n == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
            let file2 = File::open(Path::new(path))?;
            let mut dec = MultiGzDecoder::new(file2);
            let mut out = Vec::with_capacity((meta.len() as usize).saturating_mul(3).min(256 * 1024 * 1024));
            dec.read_to_end(&mut out)?;
            return Ok(InputBuf::Owned(out));
        }
        let mmap = unsafe { Mmap::map(&f)? };
        #[cfg(unix)]
        {
            let _ = mmap.advise(memmap2::Advice::Sequential);
        }
        Ok(InputBuf::Mapped(mmap))
    }

    fn maybe_decompress(raw: Vec<u8>) -> io::Result<Self> {
        if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            let mut dec = MultiGzDecoder::new(&raw[..]);
            let mut out = Vec::with_capacity(raw.len().saturating_mul(3));
            dec.read_to_end(&mut out)?;
            Ok(InputBuf::Owned(out))
        } else {
            Ok(InputBuf::Owned(raw))
        }
    }
}

pub struct FastWriter<W: Write> {
    inner: BufWriter<W>,
}

impl<W: Write> FastWriter<W> {
    pub fn new(w: W) -> Self {
        Self {
            inner: BufWriter::with_capacity(4 * 1024 * 1024, w),
        }
    }

    #[inline]
    pub fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.inner.write_all(buf)
    }

    #[inline]
    pub fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[inline]
pub fn push_u64(out: &mut Vec<u8>, v: u64) {
    let mut buf = itoa::Buffer::new();
    out.extend_from_slice(buf.format(v).as_bytes());
}

#[inline]
pub fn push_i64(out: &mut Vec<u8>, v: i64) {
    let mut buf = itoa::Buffer::new();
    out.extend_from_slice(buf.format(v).as_bytes());
}

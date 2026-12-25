use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};

const IO_BUF_SIZE: usize = 1024 * 1024;

pub fn compression_level(level: i32) -> Compression {
    let lv = if level < 0 { 5 } else { level.clamp(0, 9) as u32 };
    Compression::new(lv)
}

pub fn is_gzip_path(path: &str) -> bool {
    path.ends_with(".gz") || path.ends_with(".bgz")
}

struct PrefixReader<R: Read> {
    prefix: [u8; 2],
    pos: usize,
    len: usize,
    inner: R,
}

impl<R: Read> Read for PrefixReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.len {
            let n = (self.len - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

/// Open an input file (or "-" for stdin) with automatic gzip magic detection.
pub fn open_input(path: &str) -> Result<Box<dyn Read + Send>, String> {
    let mut raw: Box<dyn Read + Send> = if path == "-" {
        Box::new(io::stdin())
    } else {
        let f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
        Box::new(BufReader::with_capacity(IO_BUF_SIZE, f))
    };

    let mut magic = [0u8; 2];
    let mut filled = 0;
    while filled < 2 {
        match raw.read(&mut magic[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read {}: {}", path, e)),
        }
    }

    let pref = PrefixReader {
        prefix: magic,
        pos: 0,
        len: filled,
        inner: raw,
    };

    if filled == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        Ok(Box::new(MultiGzDecoder::new(pref)))
    } else {
        Ok(Box::new(pref))
    }
}

/// Compress a slice into one standalone RFC 1952 gzip member (safe for parallel concatenation).
pub fn compress_gzip_member(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    let mut enc = GzEncoder::new(Vec::with_capacity(data.len() / 2 + 64), compression_level(level));
    enc.write_all(data)
        .map_err(|e| format!("gzip write error: {}", e))?;
    enc.finish()
        .map_err(|e| format!("gzip finish error: {}", e))
}

pub enum OutputWriter {
    Plain(BufWriter<Box<dyn Write + Send>>),
    Gzip(Box<GzEncoder<BufWriter<Box<dyn Write + Send>>>>),
}

impl OutputWriter {
    pub fn create(path: &str, compress_level: i32) -> Result<Self, String> {
        let sink: Box<dyn Write + Send> = if path == "-" {
            Box::new(io::stdout())
        } else {
            let f = File::create(path).map_err(|e| format!("create {}: {}", path, e))?;
            Box::new(f)
        };
        let bw = BufWriter::with_capacity(IO_BUF_SIZE, sink);
        if path != "-" && is_gzip_path(path) {
            Ok(OutputWriter::Gzip(Box::new(GzEncoder::new(
                bw,
                compression_level(compress_level),
            ))))
        } else {
            Ok(OutputWriter::Plain(bw))
        }
    }

    /// Raw buffered writer without auto-gzip wrapping (used when workers already gzip-compress chunks).
    pub fn create_raw(path: &str) -> Result<BufWriter<Box<dyn Write + Send>>, String> {
        let sink: Box<dyn Write + Send> = if path == "-" {
            Box::new(io::stdout())
        } else {
            let f = File::create(path).map_err(|e| format!("create {}: {}", path, e))?;
            Box::new(f)
        };
        Ok(BufWriter::with_capacity(IO_BUF_SIZE, sink))
    }

    pub fn write_all(&mut self, buf: &[u8]) -> Result<(), String> {
        match self {
            OutputWriter::Plain(w) => w.write_all(buf).map_err(|e| format!("write error: {}", e)),
            OutputWriter::Gzip(w) => w.write_all(buf).map_err(|e| format!("write error: {}", e)),
        }
    }

    pub fn finish(self) -> Result<(), String> {
        match self {
            OutputWriter::Plain(mut w) => w.flush().map_err(|e| format!("flush error: {}", e)),
            OutputWriter::Gzip(w) => {
                let mut bw = w.finish().map_err(|e| format!("gzip finish error: {}", e))?;
                bw.flush().map_err(|e| format!("flush error: {}", e))
            }
        }
    }
}

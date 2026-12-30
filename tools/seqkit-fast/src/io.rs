use crate::fastgz::{open_fastgz_file, trace_reader, FastGzStreamReader};
use flate2::bufread::MultiGzDecoder as BufMultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};

const IO_BUF_SIZE: usize = 1024 * 1024;
const GZ_IN_BUF_SIZE: usize = 512 * 1024;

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
/// Uses `SEQKIT_GZ_BACKEND=flate2` to force legacy `flate2::bufread::MultiGzDecoder`, or the
/// default FastGZ path (parallel multi-member/BGZF when `threads > 1`, direct `zlib-rs` + `crc32fast`
/// streaming otherwise).
pub fn open_input(path: &str) -> Result<Box<dyn Read + Send>, String> {
    open_input_with_threads(path, 1)
}

fn read_magic_prefix<R: Read>(r: &mut R, path: &str) -> Result<([u8; 2], usize), String> {
    let mut magic = [0u8; 2];
    let mut filled = 0;
    while filled < 2 {
        match r.read(&mut magic[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read {}: {}", path, e)),
        }
    }
    Ok((magic, filled))
}

fn wrap_stream_reader<R: Read + Send + 'static>(
    inner: R,
    magic: [u8; 2],
    filled: usize,
    use_flate2_legacy: bool,
) -> Box<dyn Read + Send> {
    let pref = PrefixReader {
        prefix: magic,
        pos: 0,
        len: filled,
        inner,
    };
    let br = BufReader::with_capacity(GZ_IN_BUF_SIZE, pref);
    let is_gz = filled == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
    if is_gz {
        if use_flate2_legacy {
            trace_reader("legacy_flate2");
            Box::new(BufMultiGzDecoder::new(br))
        } else {
            trace_reader("stream_fastgz");
            Box::new(FastGzStreamReader::new(br))
        }
    } else {
        Box::new(br)
    }
}

pub(crate) fn open_regular_file_reader(
    file: File,
    is_gz: bool,
    threads: usize,
) -> Result<Box<dyn Read + Send>, String> {
    let use_flate2_legacy = std::env::var("SEQKIT_GZ_BACKEND")
        .map(|v| v.eq_ignore_ascii_case("flate2"))
        .unwrap_or(false);
    if is_gz {
        if use_flate2_legacy {
            trace_reader("legacy_flate2");
            let br = BufReader::with_capacity(GZ_IN_BUF_SIZE, file);
            Ok(Box::new(BufMultiGzDecoder::new(br)))
        } else {
            open_fastgz_file(file, threads.max(1))
        }
    } else {
        Ok(Box::new(BufReader::with_capacity(GZ_IN_BUF_SIZE, file)))
    }
}

pub fn open_input_with_threads(path: &str, threads: usize) -> Result<Box<dyn Read + Send>, String> {
    let use_flate2_legacy = std::env::var("SEQKIT_GZ_BACKEND")
        .map(|v| v.eq_ignore_ascii_case("flate2"))
        .unwrap_or(false);

    if path != "-" {
        let mut f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
        let (magic, filled) = read_magic_prefix(&mut f, path)?;
        let is_gz = filled == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
        let is_seekable_regular = f.metadata().map(|m| m.is_file()).unwrap_or(false)
            && f.seek(SeekFrom::Start(0)).is_ok();
        if is_seekable_regular {
            return open_regular_file_reader(f, is_gz, threads.max(1));
        }
        return Ok(wrap_stream_reader(f, magic, filled, use_flate2_legacy));
    }

    let mut raw = io::stdin();
    let (magic, filled) = read_magic_prefix(&mut raw, path)?;
    Ok(wrap_stream_reader(raw, magic, filled, use_flate2_legacy))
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

    /// Direct unbuffered writer for callers that already batch 512 KiB-1 MiB output chunks.
    pub fn create_direct(path: &str) -> Result<Box<dyn Write + Send>, String> {
        if path == "-" {
            Ok(Box::new(io::stdout()))
        } else {
            let f = File::create(path).map_err(|e| format!("create {}: {}", path, e))?;
            Ok(Box::new(f))
        }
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

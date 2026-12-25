use flate2::bufread::MultiGzDecoder;
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use memchr::memchr;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::sync::Arc;

pub const PREREAD_PHRED_COUNT: usize = 10_000;

#[inline]
pub fn is_gzip_output_path(path: &str) -> bool {
    path.ends_with(".gz")
}

#[derive(Clone, Copy, Debug)]
pub struct RecordSpan {
    pub name_start: u32,
    pub name_end: u32,
    pub seq_start: u32,
    pub seq_end: u32,
    pub comment_start: u32,
    pub comment_end: u32,
    pub qual_start: u32,
    pub qual_end: u32,
}

#[derive(Clone)]
pub struct RecordChunk {
    pub data: Arc<Vec<u8>>,
    pub records: Vec<RecordSpan>,
}

pub struct FastqReader {
    reader: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
}

impl FastqReader {
    pub fn open(path: &str) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 2];
        let n = read_full_or_eof(&mut file, &mut magic)?;
        let is_gz = n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b;

        let chained = io::Cursor::new(magic[..n].to_vec()).chain(file);
        let mut reader: Box<dyn Read + Send> = if is_gz {
            let br = BufReader::with_capacity(512 * 1024, chained);
            Box::new(MultiGzDecoder::new(br))
        } else {
            Box::new(chained)
        };

        let mut buf = vec![0u8; 4 * 1024 * 1024];
        let filled = read_some(&mut *reader, &mut buf, 2 * 1024 * 1024)?;

        Ok(Self {
            reader,
            buf,
            pos: 0,
            len: filled,
            eof: filled == 0,
        })
    }

    fn fill_more(&mut self, min_read: usize) -> io::Result<usize> {
        if self.eof {
            return Ok(0);
        }
        if self.pos > 0 {
            let rem = self.len - self.pos;
            if rem > 0 {
                self.buf.copy_within(self.pos..self.len, 0);
            }
            self.pos = 0;
            self.len = rem;
        }
        if self.len == self.buf.len() {
            let new_cap = (self.buf.len() * 2).min(64 * 1024 * 1024);
            self.buf.resize(new_cap, 0);
        }
        let n = read_some(&mut *self.reader, &mut self.buf[self.len..], min_read)?;
        if n == 0 {
            self.eof = true;
        } else {
            self.len += n;
        }
        Ok(n)
    }

    /// Inspect up to `PREREAD_PHRED_COUNT` (10,000) records without consuming them,
    /// returning 33, 64, or 0 (undetermined), matching Trimmomatic v0.32 exactly.
    pub fn detect_phred_offset(&mut self) -> io::Result<i32> {
        let mut hist = [0u64; 256];
        let mut recs = Vec::with_capacity(PREREAD_PHRED_COUNT);
        loop {
            recs.clear();
            let data = &self.buf[self.pos..self.len];
            let _ = parse_fastq_spans(data, PREREAD_PHRED_COUNT, self.eof, &mut recs)?;
            if recs.len() >= PREREAD_PHRED_COUNT || self.eof {
                for r in &recs {
                    for &b in &data[r.qual_start as usize..r.qual_end as usize] {
                        hist[b as usize] += 1;
                    }
                }
                break;
            }
            if self.fill_more(2 * 1024 * 1024)? == 0 {
                continue;
            }
        }
        let phred33_total: u64 = hist[33..=58].iter().sum();
        let phred64_total: u64 = hist[80..=104].iter().sum();
        if phred33_total == 0 && phred64_total > 0 {
            Ok(64)
        } else if phred64_total == 0 && phred33_total > 0 {
            Ok(33)
        } else {
            Ok(0)
        }
    }

    /// Read a chunk containing EXACTLY `chunk_records` complete records (or fewer at EOF).
    /// Fixed record count guarantees deterministic gzip member boundaries across `-threads 1` and `-threads N`.
    pub fn next_chunk(&mut self, chunk_records: usize) -> io::Result<Option<RecordChunk>> {
        let mut recs = Vec::with_capacity(chunk_records);
        loop {
            recs.clear();
            let data = &self.buf[self.pos..self.len];
            let offset = parse_fastq_spans(data, chunk_records, self.eof, &mut recs)?;

            if !recs.is_empty() && (recs.len() == chunk_records || self.eof) {
                let chunk_bytes = Arc::new(data[..offset].to_vec());
                self.pos += offset;
                return Ok(Some(RecordChunk {
                    data: chunk_bytes,
                    records: recs,
                }));
            }

            if self.eof {
                let rem = &self.buf[self.pos..self.len];
                if rem.is_empty() {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated FASTQ record at EOF",
                ));
            }
            self.fill_more(1024 * 1024)?;
        }
    }

    /// Zero-copy prepare next chunk in internal buffer; returns byte length of chunk.
    /// Caller reads `&self.current_slice(byte_len)` and then calls `self.consume(byte_len)`.
    pub fn prepare_chunk_inplace(
        &mut self,
        chunk_records: usize,
        recs: &mut Vec<RecordSpan>,
    ) -> io::Result<Option<usize>> {
        loop {
            recs.clear();
            let data = &self.buf[self.pos..self.len];
            let offset = parse_fastq_spans(data, chunk_records, self.eof, recs)?;
            if !recs.is_empty() && (recs.len() == chunk_records || self.eof) {
                return Ok(Some(offset));
            }
            if self.eof {
                let rem = &self.buf[self.pos..self.len];
                if rem.is_empty() {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated FASTQ record at EOF",
                ));
            }
            self.fill_more(1024 * 1024)?;
        }
    }

    #[inline]
    pub fn current_slice(&self, byte_len: usize) -> &[u8] {
        &self.buf[self.pos..self.pos + byte_len]
    }

    #[inline]
    pub fn consume(&mut self, byte_len: usize) {
        self.pos += byte_len;
    }

    /// Zero-copy in-place chunk parsing for single-threaded mode with exact `chunk_records` boundaries.
    pub fn next_chunk_inplace<F>(
        &mut self,
        chunk_records: usize,
        recs: &mut Vec<RecordSpan>,
        mut f: F,
    ) -> io::Result<bool>
    where
        F: FnMut(&[u8], &[RecordSpan]) -> io::Result<()>,
    {
        loop {
            recs.clear();
            let data = &self.buf[self.pos..self.len];
            let offset = parse_fastq_spans(data, chunk_records, self.eof, recs)?;
            if !recs.is_empty() && (recs.len() == chunk_records || self.eof) {
                f(&data[..offset], recs)?;
                self.pos += offset;
                return Ok(true);
            }
            if self.eof {
                let rem = &self.buf[self.pos..self.len];
                if rem.is_empty() {
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated FASTQ record at EOF",
                ));
            }
            self.fill_more(1024 * 1024)?;
        }
    }
}

#[inline]
fn strip_cr(data: &[u8], start: usize, end: usize) -> usize {
    if end > start && data[end - 1] == b'\r' {
        end - 1
    } else {
        end
    }
}

fn parse_fastq_spans(
    data: &[u8],
    max_records: usize,
    is_eof: bool,
    recs: &mut Vec<RecordSpan>,
) -> io::Result<usize> {
    let mut offset = 0usize;
    let total = data.len();

    while recs.len() < max_records && offset < total {
        let rec_start = offset;

        let Some(nl1) = memchr(b'\n', &data[offset..]) else {
            if is_eof && offset < total {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated FASTQ record at EOF",
                ));
            }
            break;
        };
        let l1_end = strip_cr(data, offset, offset + nl1);
        if data[offset] != b'@' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid FASTQ name line: {}",
                    String::from_utf8_lossy(&data[offset..l1_end])
                ),
            ));
        }
        let name_start = offset + 1;
        let name_end = l1_end;
        offset += nl1 + 1;

        let Some(nl2) = memchr(b'\n', &data[offset..]) else {
            offset = rec_start;
            break;
        };
        let seq_start = offset;
        let seq_end = strip_cr(data, offset, offset + nl2);
        offset += nl2 + 1;

        let Some(nl3) = memchr(b'\n', &data[offset..]) else {
            offset = rec_start;
            break;
        };
        let l3_end = strip_cr(data, offset, offset + nl3);
        if offset >= total || data[offset] != b'+' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid FASTQ comment line: {}",
                    String::from_utf8_lossy(&data[offset..l3_end])
                ),
            ));
        }
        let comment_start = offset + 1;
        let comment_end = l3_end;
        offset += nl3 + 1;

        let (qual_start, qual_end, next_off) = match memchr(b'\n', &data[offset..]) {
            Some(nl4) => (
                offset,
                strip_cr(data, offset, offset + nl4),
                offset + nl4 + 1,
            ),
            None => {
                if is_eof && offset <= total && (total - offset) >= (seq_end - seq_start) {
                    (offset, strip_cr(data, offset, total), total)
                } else {
                    offset = rec_start;
                    break;
                }
            }
        };

        if (seq_end - seq_start) != (qual_end - qual_start) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Sequence and quality length don't match: '{}' vs '{}'",
                    String::from_utf8_lossy(&data[seq_start..seq_end]),
                    String::from_utf8_lossy(&data[qual_start..qual_end])
                ),
            ));
        }

        offset = next_off;
        recs.push(RecordSpan {
            name_start: name_start as u32,
            name_end: name_end as u32,
            seq_start: seq_start as u32,
            seq_end: seq_end as u32,
            comment_start: comment_start as u32,
            comment_end: comment_end as u32,
            qual_start: qual_start as u32,
            qual_end: qual_end as u32,
        });
    }

    Ok(offset)
}

fn read_full_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

fn read_some<R: Read + ?Sized>(r: &mut R, buf: &mut [u8], target: usize) -> io::Result<usize> {
    let want = target.min(buf.len());
    let mut got = 0;
    while got < want {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// Reusable RFC 1952 gzip member encoder (mtime = 0, OS = unknown/0xff).
/// Reuses the underlying zlib-rs deflate state across chunks to eliminate per-chunk state allocations.
pub struct GzipMemberEncoder {
    compress: Compress,
    crc: Crc,
}

impl GzipMemberEncoder {
    pub fn new() -> Self {
        Self {
            compress: Compress::new(Compression::default(), false),
            crc: Crc::new(),
        }
    }

    pub fn encode_vec(&mut self, raw: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::with_capacity((raw.len() / 2).max(64) + 18);
        self.encode_into(raw, &mut out)?;
        Ok(out)
    }

    pub fn encode_into(&mut self, raw: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        out.clear();
        // RFC 1952 header: ID1, ID2, CM=8 (deflate), FLG=0, MTIME=0, XFL=0, OS=0xff
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);
        self.crc.reset();
        self.crc.update(raw);
        self.compress.reset();

        let mut consumed = 0usize;
        loop {
            let spare = out.capacity().saturating_sub(out.len());
            if spare < 4096 {
                out.reserve(raw.len().saturating_sub(consumed).max(16384));
            }
            let before_in = self.compress.total_in();
            let status = self
                .compress
                .compress_vec(&raw[consumed..], out, FlushCompress::Finish)
                .map_err(io::Error::other)?;
            consumed += (self.compress.total_in() - before_in) as usize;
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {
                    if out.len() == out.capacity() {
                        out.reserve(16384);
                    }
                }
            }
        }

        out.extend_from_slice(&self.crc.sum().to_le_bytes());
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        Ok(())
    }
}

/// Compress a raw byte buffer into a deterministic RFC 1952 gzip member (mtime = 0).
pub fn compress_gzip_member(raw: &[u8]) -> io::Result<Vec<u8>> {
    let mut enc = GzipMemberEncoder::new();
    enc.encode_vec(raw)
}

pub struct OutputSink {
    writer: BufWriter<File>,
    pub is_gzip: bool,
    wrote_any: bool,
}

impl OutputSink {
    pub fn open(path: &str) -> io::Result<Self> {
        let is_gzip = is_gzip_output_path(path);
        let file = File::create(path)?;
        Ok(Self {
            writer: BufWriter::with_capacity(512 * 1024, file),
            is_gzip,
            wrote_any: false,
        })
    }

    /// Write pre-compressed gzip member bytes (when `is_gzip`) or raw FASTQ bytes (when plain).
    pub fn write_prepared(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.wrote_any = true;
        self.writer.write_all(bytes)
    }

    pub fn finish(&mut self) -> io::Result<()> {
        if self.is_gzip && !self.wrote_any {
            let empty_gz = compress_gzip_member(&[])?;
            self.writer.write_all(&empty_gz)?;
        }
        self.writer.flush()
    }
}

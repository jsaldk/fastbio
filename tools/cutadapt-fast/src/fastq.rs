use flate2::bufread::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use memchr::memchr;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqFormat {
    Fastq,
    Fasta,
}

pub fn is_gzip_path(path: &str) -> bool {
    path.ends_with(".gz") || path.ends_with(".bgz")
}

pub struct SeqReader {
    reader: Box<dyn Read + Send>,
    pub format: SeqFormat,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
}

impl SeqReader {
    pub fn open(path: &str) -> io::Result<Self> {
        let mut raw: Box<dyn Read + Send> = if path == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(path)?)
        };

        let mut magic = [0u8; 2];
        let n = read_full_or_eof(&mut *raw, &mut magic)?;
        let is_gz = n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b;

        let chained = io::Cursor::new(magic[..n].to_vec()).chain(raw);
        let mut reader: Box<dyn Read + Send> = if is_gz {
            let br = BufReader::with_capacity(256 * 1024, chained);
            Box::new(MultiGzDecoder::new(br))
        } else {
            Box::new(chained)
        };

        let mut buf = vec![0u8; 2 * 1024 * 1024];
        let filled = read_some(&mut *reader, &mut buf, 1024 * 1024)?;
        let first_non_ws = buf[..filled]
            .iter()
            .copied()
            .find(|&b| !b.is_ascii_whitespace());
        let format = match first_non_ws {
            Some(b'>') => SeqFormat::Fasta,
            Some(b'@') | None => SeqFormat::Fastq,
            Some(other) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unexpected first byte in input: '{}'", other as char),
                ));
            }
        };

        Ok(Self {
            reader,
            format,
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

    /// Read a chunk containing up to `max_records` complete records (or ~target_bytes).
    /// When `exact_records` is true, keeps filling until `max_records` or EOF (lockstep PE).
    pub fn next_chunk(
        &mut self,
        target_bytes: usize,
        max_records: usize,
        exact_records: bool,
    ) -> io::Result<Option<RecordChunk>> {
        if self.pos >= self.len && self.fill_more(target_bytes)? == 0 {
            return Ok(None);
        }

        while !self.eof && (self.len - self.pos) < target_bytes {
            if self.fill_more(target_bytes)? == 0 {
                break;
            }
        }

        match self.format {
            SeqFormat::Fastq => self.read_fastq_chunk(max_records, exact_records),
            SeqFormat::Fasta => self.read_fasta_chunk(max_records),
        }
    }

    /// Zero-copy in-place FASTQ chunk parse for single-threaded mode (no per-chunk `to_vec()`).
    pub fn next_fastq_inplace<F>(
        &mut self,
        target_bytes: usize,
        max_records: usize,
        recs: &mut Vec<RecordSpan>,
        mut f: F,
    ) -> io::Result<bool>
    where
        F: FnMut(&[u8], &[RecordSpan]) -> io::Result<()>,
    {
        if self.pos >= self.len && self.fill_more(target_bytes)? == 0 {
            return Ok(false);
        }
        while !self.eof && (self.len - self.pos) < target_bytes {
            if self.fill_more(target_bytes)? == 0 {
                break;
            }
        }

        loop {
            recs.clear();
            let data = &self.buf[self.pos..self.len];
            let offset = parse_fastq_spans(data, max_records, self.eof, recs);
            if !recs.is_empty() {
                f(&data[..offset], recs)?;
                self.pos += offset;
                return Ok(true);
            }
            if self.eof {
                let rem = &self.buf[self.pos..self.len];
                if rem.iter().all(|b| b.is_ascii_whitespace()) {
                    self.pos = self.len;
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated FASTQ record at EOF",
                ));
            }
            self.fill_more(target_bytes)?;
        }
    }

    fn read_fastq_chunk(
        &mut self,
        max_records: usize,
        exact_records: bool,
    ) -> io::Result<Option<RecordChunk>> {
        let max_rec = max_records.min(8192);
        let mut recs = Vec::with_capacity(max_rec);
        loop {
            recs.clear();
            let data = &self.buf[self.pos..self.len];
            let offset = parse_fastq_spans(data, max_records, self.eof, &mut recs);

            if !recs.is_empty() && (!exact_records || recs.len() == max_records || self.eof) {
                let chunk_bytes = Arc::new(data[..offset].to_vec());
                self.pos += offset;
                return Ok(Some(RecordChunk {
                    data: chunk_bytes,
                    records: recs,
                    is_fastq: true,
                }));
            }

            if self.eof {
                let rem = &self.buf[self.pos..self.len];
                if rem.iter().all(|b| b.is_ascii_whitespace()) {
                    self.pos = self.len;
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

    fn read_fasta_chunk(&mut self, max_records: usize) -> io::Result<Option<RecordChunk>> {
        let mut out_data = Vec::with_capacity(256 * 1024);
        let mut recs = Vec::with_capacity(max_records.min(4096));

        loop {
            if self.pos >= self.len && self.fill_more(1024 * 1024)? == 0 {
                break;
            }

            let data = &self.buf[self.pos..self.len];
            let mut offset = 0usize;

            while recs.len() < max_records && offset < data.len() {
                while offset < data.len() && (data[offset] == b'\n' || data[offset] == b'\r') {
                    offset += 1;
                }
                if offset >= data.len() {
                    break;
                }
                if data[offset] != b'>' {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "expected '>' at start of FASTA record",
                    ));
                }
                let rec_start = offset;
                let Some(nl1) = memchr(b'\n', &data[offset..]) else {
                    offset = rec_start;
                    break;
                };
                let h_raw_start = offset + 1;
                let h_raw_end = strip_cr(data, h_raw_start, offset + nl1);
                let mut cur = offset + nl1 + 1;

                let mut seq_end_offset = None;
                let mut scan = cur;
                while scan < data.len() {
                    if data[scan] == b'>' && (scan == cur || data[scan - 1] == b'\n') {
                        seq_end_offset = Some(scan);
                        break;
                    }
                    if let Some(nl) = memchr(b'\n', &data[scan..]) {
                        scan += nl + 1;
                    } else {
                        break;
                    }
                }

                let next_rec_off = match seq_end_offset {
                    Some(p) => p,
                    None if self.eof => data.len(),
                    None => {
                        offset = rec_start;
                        break;
                    }
                };

                let h_start = out_data.len() as u32;
                out_data.extend_from_slice(&data[h_raw_start..h_raw_end]);
                let h_end = out_data.len() as u32;

                let s_start = out_data.len() as u32;
                while cur < next_rec_off {
                    let line_end = memchr(b'\n', &data[cur..next_rec_off])
                        .map(|n| cur + n)
                        .unwrap_or(next_rec_off);
                    let clean_end = strip_cr(data, cur, line_end);
                    out_data.extend_from_slice(&data[cur..clean_end]);
                    cur = if line_end < next_rec_off {
                        line_end + 1
                    } else {
                        next_rec_off
                    };
                }
                let s_end = out_data.len() as u32;

                recs.push(RecordSpan {
                    h_start,
                    h_end,
                    s_start,
                    s_end,
                    q_start: 0,
                    q_end: 0,
                });
                offset = next_rec_off;
            }

            self.pos += offset;
            if !recs.is_empty() {
                return Ok(Some(RecordChunk {
                    data: Arc::new(out_data),
                    records: recs,
                    is_fastq: false,
                }));
            }
            if self.eof {
                return Ok(None);
            }
            self.fill_more(1024 * 1024)?;
        }

        if recs.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RecordChunk {
                data: Arc::new(out_data),
                records: recs,
                is_fastq: false,
            }))
        }
    }
}

#[inline]
fn parse_fastq_spans(
    data: &[u8],
    max_records: usize,
    eof: bool,
    recs: &mut Vec<RecordSpan>,
) -> usize {
    let mut offset = 0usize;
    while recs.len() < max_records && offset < data.len() {
        let rec_start = offset;
        let Some(nl1) = memchr(b'\n', &data[offset..]) else {
            break;
        };
        let l1_end = strip_cr(data, offset, offset + nl1);
        let h_start = if data[offset] == b'@' { offset + 1 } else { offset };
        offset += nl1 + 1;

        let Some(nl2) = memchr(b'\n', &data[offset..]) else {
            offset = rec_start;
            break;
        };
        let s_start = offset;
        let s_end = strip_cr(data, offset, offset + nl2);
        offset += nl2 + 1;

        let Some(nl3) = memchr(b'\n', &data[offset..]) else {
            offset = rec_start;
            break;
        };
        offset += nl3 + 1;

        let q_start = offset;
        let q_end = if let Some(nl4) = memchr(b'\n', &data[offset..]) {
            let e = strip_cr(data, offset, offset + nl4);
            offset += nl4 + 1;
            e
        } else if eof {
            let e = strip_cr(data, offset, data.len());
            offset = data.len();
            e
        } else {
            offset = rec_start;
            break;
        };

        recs.push(RecordSpan {
            h_start: h_start as u32,
            h_end: l1_end as u32,
            s_start: s_start as u32,
            s_end: s_end as u32,
            q_start: q_start as u32,
            q_end: q_end as u32,
        });
    }
    offset
}

#[derive(Clone, Copy, Debug)]
pub struct RecordSpan {
    pub h_start: u32,
    pub h_end: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub q_start: u32,
    pub q_end: u32,
}

pub struct RecordChunk {
    pub data: Arc<Vec<u8>>,
    pub records: Vec<RecordSpan>,
    pub is_fastq: bool,
}

impl RecordChunk {
    #[inline]
    pub fn header(&self, r: &RecordSpan) -> &[u8] {
        &self.data[r.h_start as usize..r.h_end as usize]
    }
    #[inline]
    pub fn seq(&self, r: &RecordSpan) -> &[u8] {
        &self.data[r.s_start as usize..r.s_end as usize]
    }
    #[inline]
    pub fn qual(&self, r: &RecordSpan) -> Option<&[u8]> {
        if self.is_fastq {
            Some(&self.data[r.q_start as usize..r.q_end as usize])
        } else {
            None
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

fn read_full_or_eof(r: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut tot = 0;
    while tot < buf.len() {
        match r.read(&mut buf[tot..]) {
            Ok(0) => break,
            Ok(n) => tot += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(tot)
}

fn read_some(r: &mut dyn Read, buf: &mut [u8], min_target: usize) -> io::Result<usize> {
    let goal = min_target.min(buf.len());
    let mut tot = 0;
    while tot < buf.len() {
        match r.read(&mut buf[tot..]) {
            Ok(0) => break,
            Ok(n) => {
                tot += n;
                if tot >= goal {
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(tot)
}

pub fn compress_gzip_member(raw: &[u8], level: u32) -> io::Result<Vec<u8>> {
    let mut enc = GzEncoder::new(
        Vec::with_capacity(raw.len() / 2 + 64),
        Compression::new(level),
    );
    enc.write_all(raw)?;
    enc.finish()
}

/// Reusable per-worker gzip member compressor (avoids allocating and freeing the
/// ~260 KB zlib deflate state on every chunk).
pub struct GzMemberCompressor {
    compress: Compress,
    crc: Crc,
}

impl GzMemberCompressor {
    pub fn new(level: u32) -> Self {
        Self {
            compress: Compress::new(Compression::new(level), false),
            crc: Crc::new(),
        }
    }

    pub fn compress_into(&mut self, raw: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        out.clear();
        let need = raw.len() / 2 + 128;
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        // Standard 10-byte gzip header (MTIME=0, XFL=0, OS=255)
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);

        self.compress.reset();
        self.crc.reset();
        self.crc.update(raw);

        let mut in_pos = 0usize;
        while in_pos < raw.len() {
            let before_in = self.compress.total_in();
            if out.capacity() - out.len() < 32 * 1024 {
                out.reserve((raw.len() - in_pos).max(64 * 1024));
            }
            let st = self
                .compress
                .compress_vec(&raw[in_pos..], out, FlushCompress::None)
                .map_err(|e| io::Error::other(format!("gzip compress error: {}", e)))?;
            in_pos += (self.compress.total_in() - before_in) as usize;
            if st == Status::BufError && self.compress.total_in() == before_in {
                out.reserve(64 * 1024);
            }
        }
        loop {
            if out.capacity() - out.len() < 32 * 1024 {
                out.reserve(64 * 1024);
            }
            let st = self
                .compress
                .compress_vec(&[], out, FlushCompress::Finish)
                .map_err(|e| io::Error::other(format!("gzip finish error: {}", e)))?;
            if st == Status::StreamEnd {
                break;
            }
        }
        out.extend_from_slice(&self.crc.sum().to_le_bytes());
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        Ok(())
    }
}

pub struct OutputSink {
    writer: BufWriter<Box<dyn Write + Send>>,
    pub is_gzip: bool,
    pub level: u32,
    wrote_any: bool,
}

impl OutputSink {
    pub fn open(path: Option<&str>, level: u32) -> io::Result<Self> {
        let (raw, is_gzip): (Box<dyn Write + Send>, bool) = match path {
            None | Some("-") => (Box::new(io::stdout()), false),
            Some(p) => (Box::new(File::create(p)?), is_gzip_path(p)),
        };
        let cap = if is_gzip { 256 * 1024 } else { 1024 * 1024 };
        Ok(Self {
            writer: BufWriter::with_capacity(cap, raw),
            is_gzip,
            level,
            wrote_any: false,
        })
    }

    pub fn write_prepared(&mut self, data: &[u8]) -> io::Result<()> {
        if !data.is_empty() {
            self.writer.write_all(data)?;
            self.wrote_any = true;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> io::Result<()> {
        if self.is_gzip && !self.wrote_any {
            let empty = compress_gzip_member(&[], self.level)?;
            self.writer.write_all(&empty)?;
        }
        self.writer.flush()
    }
}

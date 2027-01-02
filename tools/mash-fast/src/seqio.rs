//! High-speed streaming FASTA / FASTQ reader with transparent gzip support via pure-Rust `zlib-rs`.

use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

#[derive(Debug, Default)]
pub struct SeqRecord {
    pub id: Vec<u8>,
    pub comment: Vec<u8>,
    pub seq: Vec<u8>,
}

enum ReaderInner {
    Plain(BufReader<Box<dyn Read + Send>>),
    Gzip(Box<BufReader<MultiGzDecoder<BufReader<Box<dyn Read + Send>>>>>),
}

pub struct SeqReader {
    inner: ReaderInner,
    line_buf: Vec<u8>,
    scratch_line: Vec<u8>,
    pending_header: Option<Vec<u8>>,
    eof: bool,
}

impl SeqReader {
    /// Open a FASTA/FASTQ file (or `-` for stdin), auto-detecting gzip via magic bytes `0x1f 0x8b`.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let p = path.as_ref();
        let boxed: Box<dyn Read + Send> = if p.as_os_str() == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(p)?)
        };
        Self::from_reader(boxed)
    }

    pub fn from_reader(r: Box<dyn Read + Send>) -> io::Result<Self> {
        let mut br = BufReader::with_capacity(256 * 1024, r);
        let peek = br.fill_buf()?;
        let is_gz = peek.len() >= 2 && peek[0] == 0x1f && peek[1] == 0x8b;
        let inner = if is_gz {
            ReaderInner::Gzip(Box::new(BufReader::with_capacity(
                256 * 1024,
                MultiGzDecoder::new(br),
            )))
        } else {
            ReaderInner::Plain(br)
        };
        Ok(Self {
            inner,
            line_buf: Vec::with_capacity(4096),
            scratch_line: Vec::with_capacity(4096),
            pending_header: None,
            eof: false,
        })
    }

    #[inline]
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        match &mut self.inner {
            ReaderInner::Plain(r) => r.fill_buf(),
            ReaderInner::Gzip(r) => r.fill_buf(),
        }
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        match &mut self.inner {
            ReaderInner::Plain(r) => r.consume(amt),
            ReaderInner::Gzip(r) => r.consume(amt),
        }
    }

    #[inline]
    fn read_line_raw(&mut self, dst: &mut Vec<u8>) -> io::Result<usize> {
        dst.clear();
        let n = match &mut self.inner {
            ReaderInner::Plain(r) => r.read_until(b'\n', dst)?,
            ReaderInner::Gzip(r) => r.read_until(b'\n', dst)?,
        };
        while dst.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            dst.pop();
        }
        Ok(n)
    }

    #[inline]
    fn parse_header_slices(line: &[u8]) -> (&[u8], &[u8]) {
        let body = if !line.is_empty() && (line[0] == b'>' || line[0] == b'@') {
            &line[1..]
        } else {
            line
        };
        if let Some(pos) = body.iter().position(|&b| b == b' ' || b == b'\t') {
            let id = &body[..pos];
            let rest = &body[pos + 1..];
            let start = rest
                .iter()
                .position(|&b| b != b' ' && b != b'\t')
                .unwrap_or(rest.len());
            (id, &rest[start..])
        } else {
            (body, &[])
        }
    }

    #[inline]
    fn parse_header(line: &[u8], id: &mut Vec<u8>, comment: &mut Vec<u8>) {
        id.clear();
        comment.clear();
        let (id_s, cm_s) = Self::parse_header_slices(line);
        id.extend_from_slice(id_s);
        comment.extend_from_slice(cm_s);
    }

    /// Read the next FASTA or FASTQ record into `rec`. Returns `Ok(true)` if a record was read.
    pub fn next_record(&mut self, rec: &mut SeqRecord) -> io::Result<bool> {
        if self.eof {
            return Ok(false);
        }
        rec.id.clear();
        rec.comment.clear();
        rec.seq.clear();

        // Obtain header line
        let header = if let Some(h) = self.pending_header.take() {
            h
        } else {
            loop {
                let mut tmp = std::mem::take(&mut self.line_buf);
                let n = self.read_line_raw(&mut tmp)?;
                if n == 0 {
                    self.eof = true;
                    self.line_buf = tmp;
                    return Ok(false);
                }
                if !tmp.is_empty() && (tmp[0] == b'>' || tmp[0] == b'@') {
                    break tmp;
                }
                self.line_buf = tmp;
            }
        };

        let is_fastq = header[0] == b'@';
        Self::parse_header(&header, &mut rec.id, &mut rec.comment);
        self.line_buf = header;

        let mut line = std::mem::take(&mut self.scratch_line);
        if !is_fastq {
            // FASTA: read first sequence line directly into rec.seq (zero extra copy for single-line FASTA!)
            loop {
                let n = self.read_line_raw(&mut line)?;
                if n == 0 {
                    self.eof = true;
                    break;
                }
                if line.is_empty() {
                    continue;
                }
                if line[0] == b'>' {
                    self.pending_header = Some(line);
                    return Ok(true);
                }
                if rec.seq.is_empty() {
                    std::mem::swap(&mut rec.seq, &mut line);
                } else {
                    rec.seq.extend_from_slice(&line);
                }
            }
            self.scratch_line = line;
            return Ok(true);
        }

        // FASTQ: accumulate sequence lines until '+' line, then skip quality bytes >= seq.len()
        loop {
            let n = self.read_line_raw(&mut line)?;
            if n == 0 {
                self.eof = true;
                self.scratch_line = line;
                return Ok(true);
            }
            if !line.is_empty() && line[0] == b'+' {
                break;
            }
            if rec.seq.is_empty() {
                std::mem::swap(&mut rec.seq, &mut line);
            } else {
                rec.seq.extend_from_slice(&line);
            }
        }

        // Skip quality lines until total quality length >= seq length
        let mut qual_len = 0usize;
        while qual_len < rec.seq.len() {
            let n = self.read_line_raw(&mut line)?;
            if n == 0 {
                self.eof = true;
                break;
            }
            qual_len += line.len();
        }
        self.scratch_line = line;
        Ok(true)
    }
}

/// Streaming events emitted by [`SeqReader::stream_records`].
pub enum SeqEvent<'a> {
    Start { id: &'a [u8], comment: &'a [u8] },
    Chunk(&'a [u8]),
    End(u64),
}

impl SeqReader {
    /// Stream every record in bounded overlapping sequence chunks (`chunk_cap` bytes, carrying the
    /// trailing `overlap` = `k - 1` bytes across chunks of the same record) without ever
    /// materializing multi-megabyte chromosomes in RAM.
    pub fn stream_records<F>(
        &mut self,
        chunk_cap: usize,
        overlap: usize,
        mut on_event: F,
    ) -> io::Result<()>
    where
        F: FnMut(SeqEvent<'_>),
    {
        let cap = chunk_cap.max(overlap + 1024);
        let mut seq_buf: Vec<u8> = Vec::with_capacity(cap);

        let flush_chunk = |buf: &mut Vec<u8>, on_event: &mut F, final_flush: bool| {
            if buf.is_empty() {
                return;
            }
            on_event(SeqEvent::Chunk(buf));
            if final_flush || overlap == 0 {
                buf.clear();
            } else if buf.len() > overlap {
                let len = buf.len();
                buf.copy_within(len - overlap..len, 0);
                buf.truncate(overlap);
            }
        };

        while !self.eof {
            // Obtain next header without per-record heap allocation (ping-pong self.line_buf)
            let header = if let Some(h) = self.pending_header.take() {
                h
            } else {
                loop {
                    let mut tmp = std::mem::take(&mut self.line_buf);
                    let n = self.read_line_raw(&mut tmp)?;
                    if n == 0 {
                        self.eof = true;
                        self.line_buf = tmp;
                        return Ok(());
                    }
                    if !tmp.is_empty() && (tmp[0] == b'>' || tmp[0] == b'@') {
                        break tmp;
                    }
                    self.line_buf = tmp;
                }
            };

            let is_fastq = header[0] == b'@';
            {
                let (id_s, cm_s) = Self::parse_header_slices(&header);
                on_event(SeqEvent::Start {
                    id: id_s,
                    comment: cm_s,
                });
            }
            self.line_buf = header;

            seq_buf.clear();
            let mut rec_len = 0u64;

            if !is_fastq {
                let mut at_line_start = true;
                loop {
                    let mut hit_next_header = false;
                    let consumed = {
                        let buf = self.fill_buf()?;
                        if buf.is_empty() {
                            self.eof = true;
                            break;
                        }
                        let mut pos = 0usize;
                        while pos < buf.len() {
                            if at_line_start {
                                let b = buf[pos];
                                if b == b'>' {
                                    hit_next_header = true;
                                    break;
                                }
                                if b == b'\n' || b == b'\r' {
                                    pos += 1;
                                    continue;
                                }
                                at_line_start = false;
                            }
                            let avail = cap.saturating_sub(seq_buf.len()).max(1);
                            let end_idx = buf.len().min(pos + avail);
                            let slice = &buf[pos..end_idx];
                            if let Some(rel) = slice.iter().position(|&b| b == b'\n' || b == b'\r') {
                                if rel > 0 {
                                    seq_buf.extend_from_slice(&slice[..rel]);
                                    rec_len += rel as u64;
                                }
                                if slice[rel] == b'\n' {
                                    at_line_start = true;
                                }
                                pos += rel + 1;
                            } else {
                                seq_buf.extend_from_slice(slice);
                                rec_len += slice.len() as u64;
                                pos += slice.len();
                            }
                            if seq_buf.len() >= cap {
                                flush_chunk(&mut seq_buf, &mut on_event, false);
                            }
                        }
                        pos
                    };
                    self.consume(consumed);
                    if hit_next_header {
                        break;
                    }
                }
                flush_chunk(&mut seq_buf, &mut on_event, true);
                on_event(SeqEvent::End(rec_len));
            } else {
                let mut at_line_start = true;
                let mut hit_plus = false;
                loop {
                    let consumed = {
                        let buf = self.fill_buf()?;
                        if buf.is_empty() {
                            self.eof = true;
                            break;
                        }
                        let mut pos = 0usize;
                        while pos < buf.len() {
                            if at_line_start {
                                let b = buf[pos];
                                if b == b'+' {
                                    hit_plus = true;
                                    break;
                                }
                                if b == b'\n' || b == b'\r' {
                                    pos += 1;
                                    continue;
                                }
                                at_line_start = false;
                            }
                            let avail = cap.saturating_sub(seq_buf.len()).max(1);
                            let end_idx = buf.len().min(pos + avail);
                            let slice = &buf[pos..end_idx];
                            if let Some(rel) = slice.iter().position(|&b| b == b'\n' || b == b'\r') {
                                if rel > 0 {
                                    seq_buf.extend_from_slice(&slice[..rel]);
                                    rec_len += rel as u64;
                                }
                                if slice[rel] == b'\n' {
                                    at_line_start = true;
                                }
                                pos += rel + 1;
                            } else {
                                seq_buf.extend_from_slice(slice);
                                rec_len += slice.len() as u64;
                                pos += slice.len();
                            }
                            if seq_buf.len() >= cap {
                                flush_chunk(&mut seq_buf, &mut on_event, false);
                            }
                        }
                        pos
                    };
                    self.consume(consumed);
                    if hit_plus {
                        break;
                    }
                }
                flush_chunk(&mut seq_buf, &mut on_event, true);
                if hit_plus && !self.eof {
                    // Discard the '+' separator line without allocating.
                    loop {
                        let (consumed, done) = {
                            let buf = self.fill_buf()?;
                            if buf.is_empty() {
                                self.eof = true;
                                break;
                            }
                            match buf.iter().position(|&b| b == b'\n') {
                                Some(rel) => (rel + 1, true),
                                None => (buf.len(), false),
                            }
                        };
                        self.consume(consumed);
                        if done {
                            break;
                        }
                    }
                    // Skip quality bytes until total non-newline quality bytes >= rec_len,
                    // finishing on the trailing newline of the final quality line.
                    let mut qual_len = 0u64;
                    while !self.eof {
                        let (consumed, done) = {
                            let buf = self.fill_buf()?;
                            if buf.is_empty() {
                                self.eof = true;
                                break;
                            }
                            let mut pos = 0usize;
                            let mut finished = false;
                            while pos < buf.len() {
                                let b = buf[pos];
                                pos += 1;
                                if b == b'\n' {
                                    if qual_len >= rec_len {
                                        finished = true;
                                        break;
                                    }
                                } else if b != b'\r' {
                                    qual_len += 1;
                                }
                            }
                            (pos, finished)
                        };
                        self.consume(consumed);
                        if done {
                            break;
                        }
                    }
                }
                on_event(SeqEvent::End(rec_len));
            }
        }
        Ok(())
    }
}

/// Detect whether a file looks like a Mash `.msh` file (by extension or non-FASTA/FASTQ binary header).
pub fn is_msh_path(path: &str) -> bool {
    if path.ends_with(".msh") {
        return true;
    }
    if path == "-" {
        return false;
    }
    // Never open non-regular files (e.g. FIFOs/process substitution) just to probe magic bytes.
    if !std::fs::metadata(path).map(|m| m.is_file()).unwrap_or(false) {
        return false;
    }
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() {
            // Not gzip, not '>', not '@', not whitespace -> likely Cap'n Proto binary
            let b0 = magic[0];
            if b0 != b'>' && b0 != b'@' && !(magic[0] == 0x1f && magic[1] == 0x8b) && !b0.is_ascii_whitespace() {
                // Cap'n Proto starts with segment count - 1 (small u32 < 65536)
                let seg_m1 = u32::from_le_bytes(magic);
                return seg_m1 < 65536;
            }
        }
    }
    false
}

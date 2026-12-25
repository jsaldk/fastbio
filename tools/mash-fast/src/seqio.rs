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
    fn parse_header(line: &[u8], id: &mut Vec<u8>, comment: &mut Vec<u8>) {
        id.clear();
        comment.clear();
        let body = if !line.is_empty() && (line[0] == b'>' || line[0] == b'@') {
            &line[1..]
        } else {
            line
        };
        if let Some(pos) = body.iter().position(|&b| b == b' ' || b == b'\t') {
            id.extend_from_slice(&body[..pos]);
            let rest = &body[pos + 1..];
            // Trim leading spaces/tabs just like kseq
            let start = rest
                .iter()
                .position(|&b| b != b' ' && b != b'\t')
                .unwrap_or(rest.len());
            comment.extend_from_slice(&rest[start..]);
        } else {
            id.extend_from_slice(body);
        }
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

/// Detect whether a file looks like a Mash `.msh` file (by extension or non-FASTA/FASTQ binary header).
pub fn is_msh_path(path: &str) -> bool {
    if path.ends_with(".msh") {
        return true;
    }
    if path == "-" {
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

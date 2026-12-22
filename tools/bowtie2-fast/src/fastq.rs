use crate::cli::InputFormat;
use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ReadRecord {
    pub id: u64,
    pub name: Vec<u8>,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
}

fn open_raw(path: &Path) -> Result<Box<dyn Read + Send>, String> {
    if path.as_os_str() == "-" {
        return Ok(Box::new(std::io::stdin()));
    }
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);
    if is_gz {
        Ok(Box::new(MultiGzDecoder::new(f)))
    } else {
        Ok(Box::new(f))
    }
}

/// Zero-allocation raw FASTQ block reader (works for both plain and `.gz` FASTQ).
/// Reads contiguous byte blocks aligned to exact 4-line FASTQ record boundaries so workers
/// can parse and align records in parallel with ZERO per-read heap allocations.
pub struct FastqBlockReader {
    files: Vec<PathBuf>,
    file_idx: usize,
    reader: Option<Box<dyn Read + Send>>,
    carry: Vec<u8>,
    eof: bool,
}

impl FastqBlockReader {
    pub fn new(files: Vec<PathBuf>) -> Result<Self, String> {
        let mut s = Self {
            files,
            file_idx: 0,
            reader: None,
            carry: Vec::with_capacity(1 << 16),
            eof: false,
        };
        s.advance_file()?;
        Ok(s)
    }

    fn advance_file(&mut self) -> Result<bool, String> {
        if self.file_idx >= self.files.len() {
            self.reader = None;
            self.eof = true;
            return Ok(false);
        }
        let path = &self.files[self.file_idx];
        self.file_idx += 1;
        self.reader = Some(open_raw(path)?);
        Ok(true)
    }

    /// Fill `buf` with at least `min_bytes` (or until EOF across all files).
    fn fill_until(&mut self, buf: &mut Vec<u8>, target_bytes: usize) -> Result<(), String> {
        while buf.len() < target_bytes && !self.eof {
            let Some(ref mut r) = self.reader else {
                break;
            };
            let old_len = buf.len();
            let want = (target_bytes - old_len).max(65536);
            buf.resize(old_len + want, 0);
            let n = r
                .read(&mut buf[old_len..])
                .map_err(|e| format!("FASTQ read error: {e}"))?;
            buf.truncate(old_len + n);
            if n == 0 {
                // Ensure trailing newline between concatenated files
                if !buf.is_empty() && buf.last() != Some(&b'\n') {
                    buf.push(b'\n');
                }
                self.advance_file()?;
            }
        }
        Ok(())
    }

    /// Read up to `max_records` complete 4-line FASTQ records into a contiguous `Vec<u8>`,
    /// returning `(raw_bytes, record_count)`.
    pub fn next_block(&mut self, max_records: usize) -> Result<Option<(Vec<u8>, usize)>, String> {
        if self.eof && self.carry.is_empty() {
            return Ok(None);
        }
        let mut buf = std::mem::take(&mut self.carry);
        // Estimate ~360 bytes per 150bp FASTQ record
        let est_bytes = (max_records * 384).clamp(65536, 4 << 20);
        self.fill_until(&mut buf, est_bytes)?;
        if buf.is_empty() {
            return Ok(None);
        }

        // Scan line boundaries to cut cleanly at `<= max_records` complete 4-line records
        let mut pos = 0usize;
        let mut recs = 0usize;
        loop {
            if recs >= max_records {
                break;
            }
            let rec_start = pos;
            let mut lines_ok = true;
            for _ in 0..4 {
                if let Some(nl) = find_byte(&buf[pos..], b'\n') {
                    pos += nl + 1;
                } else {
                    lines_ok = false;
                    break;
                }
            }
            if lines_ok {
                recs += 1;
                continue;
            }
            if self.eof {
                // Handle final record missing trailing newline
                if pos < buf.len() {
                    let mut rem_lines = 0usize;
                    let mut p = rec_start;
                    while p < buf.len() {
                        if let Some(nl) = find_byte(&buf[p..], b'\n') {
                            p += nl + 1;
                            rem_lines += 1;
                        } else {
                            rem_lines += 1;
                            p = buf.len();
                        }
                    }
                    if rem_lines >= 4 {
                        buf.push(b'\n');
                        pos = buf.len();
                        recs += 1;
                    } else {
                        pos = rec_start;
                    }
                }
                break;
            }
            // Need more bytes to finish current record
            if recs > 0 {
                pos = rec_start;
                break;
            }
            // Even 1 record did not fit yet -> grow buffer
            let next_target = buf.len() + 262_144;
            self.fill_until(&mut buf, next_target)?;
            pos = rec_start;
        }

        if recs == 0 {
            return Ok(None);
        }
        if pos < buf.len() {
            self.carry.extend_from_slice(&buf[pos..]);
            buf.truncate(pos);
        }
        Ok(Some((buf, recs)))
    }
}

#[inline(always)]
fn find_byte(hay: &[u8], needle: u8) -> Option<usize> {
    if hay.is_empty() {
        return None;
    }
    let ptr = unsafe { libc::memchr(hay.as_ptr() as *const libc::c_void, needle as libc::c_int, hay.len()) };
    if ptr.is_null() {
        None
    } else {
        Some(ptr as usize - hay.as_ptr() as usize)
    }
}

#[inline(always)]
fn trim_cr(s: &[u8]) -> &[u8] {
    if s.last() == Some(&b'\r') {
        &s[..s.len() - 1]
    } else {
        s
    }
}

#[inline(always)]
pub fn clean_qname(mut raw: &[u8]) -> &[u8] {
    if raw.first() == Some(&b'@') || raw.first() == Some(&b'>') {
        raw = &raw[1..];
    }
    for (i, &b) in raw.iter().enumerate() {
        if b == b' ' || b == b'\t' {
            raw = &raw[..i];
            break;
        }
    }
    if raw.len() >= 2
        && raw[raw.len() - 2] == b'/'
        && (raw[raw.len() - 1] == b'1' || raw[raw.len() - 1] == b'2')
    {
        raw = &raw[..raw.len() - 2];
    }
    raw
}

/// Zero-allocation iterator over `(name, seq, qual)` slices inside a raw FASTQ block.
pub struct FastqSliceIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> FastqSliceIter<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn next_line(&mut self) -> Option<&'a [u8]> {
        if self.pos >= self.data.len() {
            return None;
        }
        let rem = &self.data[self.pos..];
        let nl = find_byte(rem, b'\n').unwrap_or(rem.len());
        let line = trim_cr(&rem[..nl]);
        self.pos += if nl < rem.len() { nl + 1 } else { nl };
        Some(line)
    }
}

impl<'a> Iterator for FastqSliceIter<'a> {
    type Item = (&'a [u8], &'a [u8], &'a [u8]);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let h = loop {
            let l = self.next_line()?;
            if !l.is_empty() {
                break l;
            }
        };
        let seq = self.next_line()?;
        let _plus = self.next_line()?;
        let qual = self.next_line()?;
        Some((clean_qname(h), seq, qual))
    }
}

/// General streaming reader for FASTA, RAW, trimmed, or Phred+64 inputs.
pub struct SeqReader {
    files: Vec<PathBuf>,
    file_idx: usize,
    reader: Option<BufReader<Box<dyn Read + Send>>>,
    format: InputFormat,
    phred_offset: u8,
    trim5: usize,
    trim3: usize,
    next_id: u64,
    line_buf: Vec<u8>,
    pending_header: Option<Vec<u8>>,
}

impl SeqReader {
    pub fn new(
        files: Vec<PathBuf>,
        format: InputFormat,
        phred_offset: u8,
        trim5: usize,
        trim3: usize,
    ) -> Result<Self, String> {
        let mut s = Self {
            files,
            file_idx: 0,
            reader: None,
            format,
            phred_offset,
            trim5,
            trim3,
            next_id: 0,
            line_buf: Vec::with_capacity(512),
            pending_header: None,
        };
        s.advance_file()?;
        Ok(s)
    }

    fn advance_file(&mut self) -> Result<bool, String> {
        self.pending_header = None;
        if self.file_idx >= self.files.len() {
            self.reader = None;
            return Ok(false);
        }
        let path = &self.files[self.file_idx];
        self.file_idx += 1;
        self.reader = Some(BufReader::with_capacity(1 << 19, open_raw(path)?));
        Ok(true)
    }

    fn read_line_trimmed(&mut self) -> Result<Option<Vec<u8>>, String> {
        loop {
            let Some(ref mut r) = self.reader else {
                return Ok(None);
            };
            self.line_buf.clear();
            let n = r
                .read_until(b'\n', &mut self.line_buf)
                .map_err(|e| format!("read error: {e}"))?;
            if n == 0 {
                if !self.advance_file()? {
                    return Ok(None);
                }
                continue;
            }
            while self
                .line_buf
                .last()
                .map(|&b| b == b'\n' || b == b'\r')
                .unwrap_or(false)
            {
                self.line_buf.pop();
            }
            return Ok(Some(std::mem::take(&mut self.line_buf)));
        }
    }

    fn normalize_record(
        &self,
        id: u64,
        name_raw: Vec<u8>,
        mut seq: Vec<u8>,
        mut qual: Vec<u8>,
    ) -> ReadRecord {
        let name = clean_qname(&name_raw).to_vec();
        for b in &mut seq {
            *b = match *b {
                b'a' | b'A' => b'A',
                b'c' | b'C' => b'C',
                b'g' | b'G' => b'G',
                b't' | b'T' => b'T',
                _ => b'N',
            };
        }
        if qual.is_empty() {
            qual = vec![b'I'; seq.len()];
        } else if self.phred_offset == 64 {
            for q in &mut qual {
                *q = q.saturating_sub(31).max(33);
            }
        }
        let len = seq.len();
        let start = self.trim5.min(len);
        let end = len.saturating_sub(self.trim3).max(start);
        if start > 0 || end < len {
            seq = seq[start..end].to_vec();
            qual = qual[start..end.min(qual.len())].to_vec();
        }
        if qual.len() < seq.len() {
            qual.resize(seq.len(), b'I');
        } else if qual.len() > seq.len() {
            qual.truncate(seq.len());
        }
        ReadRecord { id, name, seq, qual }
    }

    pub fn next_record(&mut self) -> Result<Option<ReadRecord>, String> {
        match self.format {
            InputFormat::Fastq => {
                let header = loop {
                    match self.read_line_trimmed()? {
                        Some(l) if l.is_empty() => continue,
                        Some(l) => break l,
                        None => return Ok(None),
                    }
                };
                let seq = self
                    .read_line_trimmed()?
                    .ok_or_else(|| "truncated FASTQ (missing seq)".to_string())?;
                let _plus = self
                    .read_line_trimmed()?
                    .ok_or_else(|| "truncated FASTQ (missing +)".to_string())?;
                let qual = self
                    .read_line_trimmed()?
                    .ok_or_else(|| "truncated FASTQ (missing qual)".to_string())?;
                let id = self.next_id;
                self.next_id += 1;
                Ok(Some(self.normalize_record(id, header, seq, qual)))
            }
            InputFormat::Fasta => {
                let header = if let Some(h) = self.pending_header.take() {
                    h
                } else {
                    loop {
                        match self.read_line_trimmed()? {
                            Some(l) if l.is_empty() => continue,
                            Some(l) => break l,
                            None => return Ok(None),
                        }
                    }
                };
                let mut seq = Vec::with_capacity(256);
                while let Some(line) = self.read_line_trimmed()? {
                    if line.is_empty() {
                        continue;
                    }
                    if line[0] == b'>' {
                        self.pending_header = Some(line);
                        break;
                    }
                    seq.extend_from_slice(&line);
                }
                let id = self.next_id;
                self.next_id += 1;
                Ok(Some(self.normalize_record(id, header, seq, Vec::new())))
            }
            InputFormat::Raw => {
                let seq = loop {
                    match self.read_line_trimmed()? {
                        Some(l) if l.is_empty() => continue,
                        Some(l) => break l,
                        None => return Ok(None),
                    }
                };
                let id = self.next_id;
                self.next_id += 1;
                let name = id.to_string().into_bytes();
                Ok(Some(self.normalize_record(id, name, seq, Vec::new())))
            }
        }
    }

    pub fn read_batch(&mut self, max_reads: usize) -> Result<Vec<ReadRecord>, String> {
        let mut out = Vec::with_capacity(max_reads.min(4096));
        while out.len() < max_reads {
            match self.next_record()? {
                Some(r) => out.push(r),
                None => break,
            }
        }
        Ok(out)
    }
}

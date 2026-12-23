use flate2::read::MultiGzDecoder;
use memchr::memchr;
use std::fs::File;
use std::io::{self, BufReader, Read};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqFormat {
    Fastq,
    Fasta,
}

#[derive(Debug, Clone)]
pub struct RawRecord {
    pub id: Vec<u8>,
    pub bases: Vec<u8>,
    pub quals: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy)]
pub struct FastqSpan {
    pub id_start: usize,
    pub id_end: usize,
    pub seq_start: usize,
    pub seq_end: usize,
    pub qual_start: usize,
    pub qual_end: usize,
}

pub struct RawFastqChunk {
    pub buf: Vec<u8>,
    pub count: usize,
}

const BUF_CAP: usize = 1024 * 1024;

pub struct SeqReader {
    inner: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
    eof: bool,
    pub format: Option<SeqFormat>,
    trd: bool,
    path_label: String,
    record_idx: u64,
}

fn is_stdin_path(path: &str) -> bool {
    let lo = path.to_ascii_lowercase();
    lo == "stdin"
        || lo.starts_with("stdin.")
        || lo == "standardin"
        || lo.starts_with("standardin.")
        || path == "-"
}

pub fn is_gz_path(path: &str) -> bool {
    let lo = path.to_ascii_lowercase();
    lo.ends_with(".gz") || lo.ends_with(".gzip") || lo.ends_with(".bgz")
}

impl SeqReader {
    pub fn open(path: &str, trd: bool) -> Result<Self, String> {
        let expect_gz = is_gz_path(path);
        let mut raw_reader: Box<dyn Read + Send> = if is_stdin_path(path) {
            Box::new(io::stdin())
        } else {
            let f = File::open(path).map_err(|e| format!("Failed to open '{}': {}", path, e))?;
            Box::new(f)
        };

        let mut magic = [0u8; 2];
        let mut n_magic = 0usize;
        while n_magic < 2 {
            match raw_reader.read(&mut magic[n_magic..]) {
                Ok(0) => break,
                Ok(n) => n_magic += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("Failed to read '{}': {}", path, e)),
            }
        }

        let has_gz_magic = n_magic == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
        let chained: Box<dyn Read + Send> =
            Box::new(io::Cursor::new(magic[..n_magic].to_vec()).chain(raw_reader));

        let inner: Box<dyn Read + Send> = if expect_gz || has_gz_magic {
            if expect_gz && n_magic > 0 && !has_gz_magic {
                return Err(format!(
                    "Corrupt gzip stream in '{}': invalid gzip header",
                    path
                ));
            }
            Box::new(BufReader::with_capacity(
                512 * 1024,
                MultiGzDecoder::new(chained),
            ))
        } else {
            Box::new(BufReader::with_capacity(512 * 1024, chained))
        };

        Ok(Self {
            inner,
            buf: vec![0u8; BUF_CAP],
            pos: 0,
            filled: 0,
            eof: false,
            format: None,
            trd,
            path_label: path.to_string(),
            record_idx: 0,
        })
    }

    fn refill(&mut self) -> Result<usize, String> {
        if self.pos > 0 {
            let rem = self.filled - self.pos;
            if rem > 0 {
                self.buf.copy_within(self.pos..self.filled, 0);
            }
            self.filled = rem;
            self.pos = 0;
        }
        if self.filled == self.buf.len() {
            let new_len = self.buf.len() * 2;
            self.buf.resize(new_len, 0);
        }
        loop {
            match self.inner.read(&mut self.buf[self.filled..]) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(0);
                }
                Ok(n) => {
                    self.filled += n;
                    return Ok(n);
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(format!("Read error in '{}': {}", self.path_label, e));
                }
            }
        }
    }

    pub fn detect_format(&mut self) -> Result<Option<SeqFormat>, String> {
        if self.format.is_some() {
            return Ok(self.format);
        }
        match self.peek_non_empty_byte()? {
            None => Ok(None),
            Some(b'@') => {
                self.format = Some(SeqFormat::Fastq);
                Ok(Some(SeqFormat::Fastq))
            }
            Some(b'>') => {
                self.format = Some(SeqFormat::Fasta);
                Ok(Some(SeqFormat::Fasta))
            }
            Some(other) => Err(format!(
                "Malformed sequence file '{}': unexpected leading byte 0x{:02x} ('{}')",
                self.path_label, other, other as char
            )),
        }
    }

    fn peek_non_empty_byte(&mut self) -> Result<Option<u8>, String> {
        loop {
            while self.pos < self.filled {
                let b = self.buf[self.pos];
                if b == b'\n' || b == b'\r' {
                    self.pos += 1;
                    continue;
                }
                return Ok(Some(b));
            }
            if self.eof {
                return Ok(None);
            }
            if self.refill()? == 0 {
                return Ok(None);
            }
        }
    }

    /// Zero-per-read-allocation raw FASTQ chunk reader using unconditional SIMD memchr(b'\n').
    /// Copies up to `max_records` complete 4-line FASTQ records into one contiguous `Vec<u8>`.
    pub fn read_raw_fastq_chunk(&mut self, max_records: usize) -> Result<RawFastqChunk, String> {
        let mut out = Vec::with_capacity((max_records * 340).min(2 * 1024 * 1024));
        let mut count = 0usize;
        let mut lines_in_rec = 0usize;

        while count < max_records {
            if self.pos >= self.filled {
                if self.eof {
                    break;
                }
                if self.refill()? == 0 {
                    break;
                }
            }

            // Skip blank lines between records
            if lines_in_rec == 0 {
                while self.pos < self.filled
                    && (self.buf[self.pos] == b'\n' || self.buf[self.pos] == b'\r')
                {
                    self.pos += 1;
                }
                if self.pos >= self.filled {
                    continue;
                }
            }

            // Bulk scan complete lines currently in self.buf using unconditional memchr(b'\n')
            let start_pos = self.pos;
            let mut cur = start_pos;
            while count < max_records && cur < self.filled {
                if lines_in_rec == 0 && (self.buf[cur] == b'\n' || self.buf[cur] == b'\r') {
                    // Flush what we scanned before the blank line, then skip blank line
                    if cur > start_pos {
                        out.extend_from_slice(&self.buf[start_pos..cur]);
                    }
                    self.pos = cur + 1;
                    break;
                }
                if let Some(rel) = memchr(b'\n', &self.buf[cur..self.filled]) {
                    cur += rel + 1;
                    lines_in_rec += 1;
                    if lines_in_rec == 4 {
                        lines_in_rec = 0;
                        count += 1;
                        self.record_idx += 1;
                    }
                } else {
                    // Partial line at end of self.buf
                    break;
                }
            }

            if self.pos == start_pos {
                if cur > start_pos {
                    out.extend_from_slice(&self.buf[start_pos..cur]);
                    self.pos = cur;
                } else {
                    // Single line spans past current buffer end; refill to get the '\n'
                    if self.eof {
                        // Trailing line without '\n' at EOF
                        out.extend_from_slice(&self.buf[self.pos..self.filled]);
                        out.push(b'\n');
                        self.pos = self.filled;
                        lines_in_rec += 1;
                        if lines_in_rec == 4 {
                            lines_in_rec = 0;
                            count += 1;
                            self.record_idx += 1;
                        }
                        break;
                    }
                    let prev_filled = self.filled - self.pos;
                    let n = self.refill()?;
                    if n == 0 && self.filled == prev_filled && self.pos < self.filled {
                        out.extend_from_slice(&self.buf[self.pos..self.filled]);
                        out.push(b'\n');
                        self.pos = self.filled;
                        lines_in_rec += 1;
                        if lines_in_rec == 4 {
                            lines_in_rec = 0;
                            count += 1;
                            self.record_idx += 1;
                        }
                        break;
                    }
                }
            }
        }

        if lines_in_rec != 0 {
            return Err(format!(
                "Malformed FASTQ in '{}' at record {}: truncated record ({} of 4 lines)",
                self.path_label,
                self.record_idx + 1,
                lines_in_rec
            ));
        }

        Ok(RawFastqChunk { buf: out, count })
    }

    fn next_line(&mut self, out: &mut Vec<u8>) -> Result<bool, String> {
        out.clear();
        loop {
            if self.pos < self.filled {
                let slice = &self.buf[self.pos..self.filled];
                if let Some(rel) = memchr(b'\n', slice) {
                    let line = &slice[..rel];
                    let trimmed = if line.last() == Some(&b'\r') {
                        &line[..line.len() - 1]
                    } else {
                        line
                    };
                    out.extend_from_slice(trimmed);
                    self.pos += rel + 1;
                    return Ok(true);
                } else {
                    out.extend_from_slice(slice);
                    self.pos = self.filled;
                }
            }
            if self.eof {
                if out.is_empty() {
                    return Ok(false);
                }
                if out.last() == Some(&b'\r') {
                    out.pop();
                }
                return Ok(true);
            }
            let n = self.refill()?;
            if n == 0 && out.is_empty() {
                return Ok(false);
            }
        }
    }

    fn trim_header(mut hdr: Vec<u8>, trd: bool) -> Vec<u8> {
        if trd {
            if let Some(idx) = hdr.iter().position(|&b| b == b' ' || b == b'\t') {
                hdr.truncate(idx);
            }
        }
        hdr
    }

    /// Record-based reader used for FASTA inputs and reference loading.
    pub fn read_chunk(&mut self, max_records: usize) -> Result<Vec<RawRecord>, String> {
        let mut out = Vec::with_capacity(max_records.min(4096));
        let mut line = Vec::with_capacity(256);

        let Some(fmt) = self.detect_format()? else {
            return Ok(out);
        };

        match fmt {
            SeqFormat::Fastq => {
                while out.len() < max_records {
                    if !self.next_line(&mut line)? {
                        break;
                    }
                    if line.is_empty() {
                        continue;
                    }
                    if line[0] != b'@' {
                        return Err(format!(
                            "Malformed FASTQ in '{}' at record {}: expected '@'",
                            self.path_label,
                            self.record_idx + 1
                        ));
                    }
                    let id = Self::trim_header(line[1..].to_vec(), self.trd);
                    if !self.next_line(&mut line)? {
                        return Err(format!(
                            "Malformed FASTQ in '{}' at record {}: truncated after header",
                            self.path_label,
                            self.record_idx + 1
                        ));
                    }
                    let bases = line.clone();
                    if !self.next_line(&mut line)? {
                        return Err(format!(
                            "Malformed FASTQ in '{}' at record {}: truncated before '+' line",
                            self.path_label,
                            self.record_idx + 1
                        ));
                    }
                    if line.is_empty() || line[0] != b'+' {
                        return Err(format!(
                            "Malformed FASTQ in '{}' at record {}: expected '+' separator",
                            self.path_label,
                            self.record_idx + 1
                        ));
                    }
                    if !self.next_line(&mut line)? {
                        return Err(format!(
                            "Malformed FASTQ in '{}' at record {}: truncated before quality line",
                            self.path_label,
                            self.record_idx + 1
                        ));
                    }
                    if line.len() != bases.len() {
                        return Err(format!(
                            "Malformed FASTQ in '{}' at record {}: sequence length {} != quality length {}",
                            self.path_label,
                            self.record_idx + 1,
                            bases.len(),
                            line.len()
                        ));
                    }
                    let quals = line.clone();
                    self.record_idx += 1;
                    out.push(RawRecord {
                        id,
                        bases,
                        quals: Some(quals),
                    });
                }
            }
            SeqFormat::Fasta => {
                while out.len() < max_records {
                    let Some(b) = self.peek_non_empty_byte()? else {
                        break;
                    };
                    if b != b'>' {
                        return Err(format!(
                            "Malformed FASTA in '{}' at record {}: expected '>'",
                            self.path_label,
                            self.record_idx + 1
                        ));
                    }
                    if !self.next_line(&mut line)? {
                        break;
                    }
                    let id = Self::trim_header(line[1..].to_vec(), self.trd);
                    let mut bases = Vec::with_capacity(256);
                    loop {
                        match self.peek_non_empty_byte()? {
                            None | Some(b'>') => break,
                            Some(_) => {
                                if !self.next_line(&mut line)? {
                                    break;
                                }
                                bases.extend_from_slice(&line);
                            }
                        }
                    }
                    self.record_idx += 1;
                    out.push(RawRecord {
                        id,
                        bases,
                        quals: None,
                    });
                }
            }
        }
        Ok(out)
    }
}

#[inline(always)]
fn strip_cr(buf: &[u8], start: usize, end: usize) -> usize {
    if end > start && buf[end - 1] == b'\r' {
        end - 1
    } else {
        end
    }
}

/// Unconditionally parse a raw FASTQ chunk buffer in-place using SIMD memchr(b'\n').
/// Never uses speculative fixed-length newline skips. Strictly validates '@', '+', and seq/qual length.
pub fn parse_fastq_chunk_spans(
    buf: &[u8],
    trd: bool,
    path_label: &str,
    spans: &mut Vec<FastqSpan>,
) -> Result<(), String> {
    spans.clear();
    let mut pos = 0usize;
    let len = buf.len();
    let mut rec_num = 0usize;

    while pos < len {
        // Line 1: header starting with '@'
        let nl1 = memchr(b'\n', &buf[pos..]).ok_or_else(|| {
            format!(
                "Malformed FASTQ in '{}': unterminated header line at chunk record {}",
                path_label,
                rec_num + 1
            )
        })?;
        let l1_end = strip_cr(buf, pos, pos + nl1);
        if l1_end == pos || buf[pos] != b'@' {
            return Err(format!(
                "Malformed FASTQ in '{}': expected '@' at chunk record {}",
                path_label,
                rec_num + 1
            ));
        }
        let id_start = pos + 1;
        let mut id_end = l1_end;
        if trd {
            if let Some(sp) = buf[id_start..id_end]
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
            {
                id_end = id_start + sp;
            }
        }
        pos += nl1 + 1;

        // Line 2: sequence
        let nl2 = memchr(b'\n', &buf[pos..]).ok_or_else(|| {
            format!(
                "Malformed FASTQ in '{}': truncated sequence line at chunk record {}",
                path_label,
                rec_num + 1
            )
        })?;
        let seq_start = pos;
        let seq_end = strip_cr(buf, pos, pos + nl2);
        pos += nl2 + 1;

        // Line 3: '+' separator
        let nl3 = memchr(b'\n', &buf[pos..]).ok_or_else(|| {
            format!(
                "Malformed FASTQ in '{}': truncated '+' line at chunk record {}",
                path_label,
                rec_num + 1
            )
        })?;
        let l3_end = strip_cr(buf, pos, pos + nl3);
        if l3_end == pos || buf[pos] != b'+' {
            return Err(format!(
                "Malformed FASTQ in '{}': expected '+' separator at chunk record {}",
                path_label,
                rec_num + 1
            ));
        }
        pos += nl3 + 1;

        // Line 4: quality string (unconditional memchr(b'\n')!)
        let nl4 = memchr(b'\n', &buf[pos..]).ok_or_else(|| {
            format!(
                "Malformed FASTQ in '{}': truncated quality line at chunk record {}",
                path_label,
                rec_num + 1
            )
        })?;
        let qual_start = pos;
        let qual_end = strip_cr(buf, pos, pos + nl4);
        pos += nl4 + 1;

        if (seq_end - seq_start) != (qual_end - qual_start) {
            return Err(format!(
                "Malformed FASTQ in '{}': sequence length {} != quality length {} at chunk record {}",
                path_label,
                seq_end - seq_start,
                qual_end - qual_start,
                rec_num + 1
            ));
        }

        spans.push(FastqSpan {
            id_start,
            id_end,
            seq_start,
            seq_end,
            qual_start,
            qual_end,
        });
        rec_num += 1;
    }

    Ok(())
}

pub fn detect_qual_offset_raw(buf: &[u8], spans: &[FastqSpan]) -> u8 {
    let mut min_q = 255u8;
    let mut max_q = 0u8;
    for sp in spans.iter().take(256) {
        for &q in &buf[sp.qual_start..sp.qual_end] {
            if q < min_q {
                min_q = q;
            }
            if q > max_q {
                max_q = q;
            }
        }
    }
    if min_q < 59 {
        33
    } else if max_q >= 75 && min_q >= 64 {
        64
    } else {
        33
    }
}

pub fn read_reference_sequences(path: &str, trd: bool) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut reader = SeqReader::open(path, trd)?;
    let mut seqs = Vec::new();
    loop {
        let chunk = reader.read_chunk(4096)?;
        if chunk.is_empty() {
            break;
        }
        for rec in chunk {
            let name = String::from_utf8_lossy(&rec.id).into_owned();
            seqs.push((name, rec.bases));
        }
    }
    Ok(seqs)
}

pub fn detect_qual_offset(records: &[RawRecord]) -> u8 {
    let mut min_q = 255u8;
    let mut max_q = 0u8;
    for rec in records.iter().take(256) {
        if let Some(ref qs) = rec.quals {
            for &q in qs {
                if q < min_q {
                    min_q = q;
                }
                if q > max_q {
                    max_q = q;
                }
            }
        }
    }
    if min_q < 59 {
        33
    } else if max_q >= 75 && min_q >= 64 {
        64
    } else {
        33
    }
}

// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later
//
// Unconditional SIMD memchr(b'\n') FASTA/FASTQ/.gz reader.
// Never uses speculative fixed-length newline skips (safe on variable-length reads,
// L -> L-2 transitions, and quality lines starting with '+' / Q=10).

use flate2::bufread::MultiGzDecoder;
use memchr::memchr;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const READ_BUF_SIZE: usize = 2 * 1024 * 1024; // 2 MiB chunked buffered reads

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FastxFormat {
    Unknown,
    Fasta,
    Fastq,
}

pub struct FastxReader {
    inner: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
    eof: bool,
    format: FastxFormat,
    paired_trim: bool,
    filename: String,
    seen_any_record: bool,
}

impl FastxReader {
    pub fn open(path: &Path, paired_trim: bool) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Could not open file {}: {}", path.display(), e))?;
        let mut magic = [0u8; 2];
        let n = file
            .read(&mut magic)
            .map_err(|e| format!("Error reading {}: {}", path.display(), e))?;
        let is_gzip = n == 2 && magic == [0x1f, 0x8b];

        // Rewind to offset 0 so MultiGzDecoder / raw File see the full stream without reopening.
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Error seeking {}: {}", path.display(), e))?;
        let inner: Box<dyn Read + Send> = if is_gzip {
            Box::new(MultiGzDecoder::new(BufReader::with_capacity(
                READ_BUF_SIZE,
                file,
            )))
        } else {
            Box::new(file)
        };

        Ok(Self {
            inner,
            buf: vec![0u8; READ_BUF_SIZE],
            pos: 0,
            filled: 0,
            eof: false,
            format: FastxFormat::Unknown,
            paired_trim,
            filename: path.display().to_string(),
            seen_any_record: false,
        })
    }

    #[cfg(test)]
    pub fn from_reader(reader: Box<dyn Read + Send>, paired_trim: bool, label: &str) -> Self {
        Self {
            inner: reader,
            buf: vec![0u8; READ_BUF_SIZE],
            pos: 0,
            filled: 0,
            eof: false,
            format: FastxFormat::Unknown,
            paired_trim,
            filename: label.to_string(),
            seen_any_record: false,
        }
    }

    fn refill(&mut self) -> io::Result<usize> {
        if self.pos > 0 {
            let rem = self.filled - self.pos;
            if rem > 0 {
                self.buf.copy_within(self.pos..self.filled, 0);
            }
            self.filled = rem;
            self.pos = 0;
        }
        if self.filled == self.buf.len() {
            let new_len = self.buf.len().saturating_mul(2);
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
                Err(e) => return Err(e),
            }
        }
    }

    /// Reads the next line (excluding trailing `\n` and optional `\r`) using unconditional
    /// SIMD `memchr(b'\n', ...)`. Returns `Ok(None)` at clean EOF.
    fn next_line_into(&mut self, out: &mut Vec<u8>) -> Result<bool, String> {
        out.clear();
        loop {
            let avail = &self.buf[self.pos..self.filled];
            if let Some(nl) = memchr(b'\n', avail) {
                let mut end = nl;
                if end > 0 && avail[end - 1] == b'\r' {
                    end -= 1;
                }
                out.extend_from_slice(&avail[..end]);
                self.pos += nl + 1;
                return Ok(true);
            }
            if !avail.is_empty() {
                out.extend_from_slice(avail);
                self.pos = self.filled;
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
            let n = self
                .refill()
                .map_err(|e| format!("I/O error reading {}: {}", self.filename, e))?;
            if n == 0 {
                if out.is_empty() {
                    return Ok(false);
                }
                if out.last() == Some(&b'\r') {
                    out.pop();
                }
                return Ok(true);
            }
        }
    }

    /// Peek next byte without consuming it (returns None at EOF).
    fn peek_byte(&mut self) -> Result<Option<u8>, String> {
        if self.pos < self.filled {
            return Ok(Some(self.buf[self.pos]));
        }
        if self.eof {
            return Ok(None);
        }
        let n = self
            .refill()
            .map_err(|e| format!("I/O error reading {}: {}", self.filename, e))?;
        if n == 0 {
            Ok(None)
        } else {
            Ok(Some(self.buf[self.pos]))
        }
    }

    /// Skip the current line up to and including `\n` using unconditional `memchr(b'\n', ...)`.
    /// Returns `Ok(Some((first_byte, line_len_without_cr)))` if a line existed, `Ok(None)` on immediate EOF.
    fn skip_line_checked(&mut self) -> Result<Option<(Option<u8>, usize)>, String> {
        let mut first_byte: Option<u8> = None;
        let mut total_len = 0usize;
        let mut last_byte: Option<u8> = None;
        let mut saw_any = false;
        loop {
            let avail = &self.buf[self.pos..self.filled];
            if !avail.is_empty() && first_byte.is_none() {
                first_byte = Some(avail[0]);
            }
            if let Some(nl) = memchr(b'\n', avail) {
                if nl > 0 {
                    last_byte = Some(avail[nl - 1]);
                }
                total_len += nl;
                if last_byte == Some(b'\r') && total_len > 0 {
                    total_len -= 1;
                }
                self.pos += nl + 1;
                return Ok(Some((first_byte, total_len)));
            }
            if !avail.is_empty() {
                saw_any = true;
                last_byte = Some(avail[avail.len() - 1]);
                total_len += avail.len();
                self.pos = self.filled;
            }
            if self.eof {
                if !saw_any {
                    return Ok(None);
                }
                if last_byte == Some(b'\r') && total_len > 0 {
                    total_len -= 1;
                }
                return Ok(Some((first_byte, total_len)));
            }
            let n = self
                .refill()
                .map_err(|e| format!("I/O error reading {}: {}", self.filename, e))?;
            if n == 0 {
                if !saw_any {
                    return Ok(None);
                }
                if last_byte == Some(b'\r') && total_len > 0 {
                    total_len -= 1;
                }
                return Ok(Some((first_byte, total_len)));
            }
        }
    }

    /// Read next FASTA or FASTQ record and append directly into `name_dst` / `seq_dst`.
    /// Fast path parses directly from the 2 MiB internal buffer (zero intermediate copies).
    pub fn next_record_append(
        &mut self,
        name_dst: &mut Vec<u8>,
        seq_dst: &mut Vec<u8>,
        line_scratch: &mut Vec<u8>,
    ) -> Result<bool, String> {
        // Fast path for contiguous FASTQ record inside self.buf (handles >99.9% of Illumina reads)
        if self.format == FastxFormat::Fastq {
            while self.pos < self.filled && self.buf[self.pos] == b'\n' {
                self.pos += 1;
            }
            if self.pos < self.filled && self.buf[self.pos] == b'@' {
                let avail = &self.buf[self.pos..self.filled];
                if let Some(nl1) = memchr(b'\n', avail) {
                    let after1 = &avail[nl1 + 1..];
                    if let Some(nl2) = memchr(b'\n', after1) {
                        let after2 = &after1[nl2 + 1..];
                        if let Some(nl3) = memchr(b'\n', after2) {
                            let after3 = &after2[nl3 + 1..];
                            if let Some(nl4) = memchr(b'\n', after3) {
                                let hdr_end = if nl1 > 0 && avail[nl1 - 1] == b'\r' {
                                    nl1 - 1
                                } else {
                                    nl1
                                };
                                let seq_end = if nl2 > 0 && after1[nl2 - 1] == b'\r' {
                                    nl2 - 1
                                } else {
                                    nl2
                                };
                                let qual_end = if nl4 > 0 && after3[nl4 - 1] == b'\r' {
                                    nl4 - 1
                                } else {
                                    nl4
                                };
                                if after2.first() != Some(&b'+') {
                                    return Err(format!(
                                        "Malformed FASTQ record in {}: expected '+' separator line.",
                                        self.filename
                                    ));
                                }
                                if qual_end != seq_end {
                                    return Err(format!(
                                        "Malformed/truncated FASTQ record in {}: quality length ({}) != sequence length ({}).",
                                        self.filename, qual_end, seq_end
                                    ));
                                }
                                extract_name_append(&avail[1..hdr_end], self.paired_trim, name_dst);
                                append_alpha_only(&after1[..seq_end], seq_dst);
                                self.pos += nl1 + 1 + nl2 + 1 + nl3 + 1 + nl4 + 1;
                                self.seen_any_record = true;
                                return Ok(true);
                            }
                        }
                    }
                }
            }
        }

        // Skip blank lines between records (matching stock `if (line.length() == 0) continue;`)
        loop {
            if !self.next_line_into(line_scratch)? {
                return Ok(false);
            }
            if !line_scratch.is_empty() {
                break;
            }
        }

        if self.format == FastxFormat::Unknown {
            match line_scratch[0] {
                b'@' => self.format = FastxFormat::Fastq,
                b'>' => self.format = FastxFormat::Fasta,
                _ => {
                    return Err(format!(
                        "Auto-detection of file type for file {} failed.",
                        self.filename
                    ));
                }
            }
        }

        match self.format {
            FastxFormat::Fastq => {
                if line_scratch[0] != b'@' {
                    return Err(format!(
                        "Malformed FASTQ record in {}: expected '@' header line.",
                        self.filename
                    ));
                }
                extract_name_append(&line_scratch[1..], self.paired_trim, name_dst);

                // Line 2: sequence
                if !self.next_line_into(line_scratch)? {
                    return Err(format!(
                        "Truncated FASTQ record in {}: missing sequence line.",
                        self.filename
                    ));
                }
                let raw_seq_len = line_scratch.len();
                append_alpha_only(line_scratch, seq_dst);

                // Line 3: '+' separator
                let (plus_first, _) = self.skip_line_checked()?.ok_or_else(|| {
                    format!(
                        "Truncated FASTQ record in {}: missing '+' separator line.",
                        self.filename
                    )
                })?;
                if plus_first != Some(b'+') {
                    return Err(format!(
                        "Malformed FASTQ record in {}: expected '+' separator line.",
                        self.filename
                    ));
                }

                // Line 4: quality string (unconditional memchr(b'\n'), safe even when qual[0] == '+')
                let (_, qual_len) = self.skip_line_checked()?.ok_or_else(|| {
                    format!(
                        "Truncated FASTQ record in {}: missing quality line.",
                        self.filename
                    )
                })?;
                if qual_len != raw_seq_len {
                    return Err(format!(
                        "Malformed/truncated FASTQ record in {}: quality length ({}) != sequence length ({}).",
                        self.filename, qual_len, raw_seq_len
                    ));
                }

                self.seen_any_record = true;
                Ok(true)
            }
            FastxFormat::Fasta => {
                if line_scratch[0] != b'>' {
                    return Err(format!(
                        "Malformed FASTA record in {}: expected '>' header line.",
                        self.filename
                    ));
                }
                extract_name_append(&line_scratch[1..], self.paired_trim, name_dst);

                while let Some(b) = self.peek_byte()? {
                    if b == b'>' {
                        break;
                    }
                    if !self.next_line_into(line_scratch)? {
                        break;
                    }
                    append_alpha_only(line_scratch, seq_dst);
                }

                self.seen_any_record = true;
                Ok(true)
            }
            FastxFormat::Unknown => unreachable!(),
        }
    }

    /// Read next FASTA or FASTQ record into `(name, seq)`.
    /// Strips non-ASCII-alpha bytes from `seq` (matching stock Kaiju `strip()`).
    #[cfg(test)]
    pub fn next_record(
        &mut self,
        name_out: &mut Vec<u8>,
        seq_out: &mut Vec<u8>,
        line_scratch: &mut Vec<u8>,
    ) -> Result<bool, String> {
        name_out.clear();
        seq_out.clear();
        self.next_record_append(name_out, seq_out, line_scratch)
    }
}

#[inline]
fn extract_name_append(raw: &[u8], paired_trim: bool, out: &mut Vec<u8>) {
    if paired_trim {
        let mut end = raw.len();
        for (i, &b) in raw.iter().enumerate() {
            if b == b' ' || b == b'/' {
                end = i;
                break;
            }
        }
        out.extend_from_slice(&raw[..end]);
    } else {
        out.extend_from_slice(raw);
    }
}

#[inline]
fn append_alpha_only(src: &[u8], dst: &mut Vec<u8>) {
    if src.iter().all(|b| b.is_ascii_alphabetic()) {
        dst.extend_from_slice(src);
    } else {
        dst.reserve(src.len());
        for &b in src {
            if b.is_ascii_alphabetic() {
                dst.push(b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_variable_length_l_to_l_minus_2_and_qual_plus() {
        // Specifically exercises L -> L-2 length transitions and quality lines beginning with '+' (Q=10).
        let fq = b"@r1\nACGTACGTAC\n+\n+IIIIIIIII\n@r2\nACGTACGT\n+\n++IIIIII\n@r3\nACGTAC\n+\n+IIIII\n@r4\nACGTACGTACGT\n+\n+!@#$%^&*()+\n";
        let mut reader = FastxReader::from_reader(Box::new(Cursor::new(fq.to_vec())), false, "mem");
        let mut name = Vec::new();
        let mut seq = Vec::new();
        let mut scratch = Vec::new();

        let expected: &[(&[u8], &[u8])] = &[
            (b"r1", b"ACGTACGTAC"),
            (b"r2", b"ACGTACGT"),
            (b"r3", b"ACGTAC"),
            (b"r4", b"ACGTACGTACGT"),
        ];
        for &(exp_name, exp_seq) in expected {
            assert!(reader.next_record(&mut name, &mut seq, &mut scratch).unwrap());
            assert_eq!(name.as_slice(), exp_name);
            assert_eq!(seq.as_slice(), exp_seq);
        }
        assert!(!reader.next_record(&mut name, &mut seq, &mut scratch).unwrap());
    }

    #[test]
    fn test_truncated_fastq_returns_err() {
        let fq = b"@r1\nACGTACGT\n+\n"; // missing quality line
        let mut reader = FastxReader::from_reader(Box::new(Cursor::new(fq.to_vec())), false, "mem");
        let mut name = Vec::new();
        let mut seq = Vec::new();
        let mut scratch = Vec::new();
        let res = reader.next_record(&mut name, &mut seq, &mut scratch);
        assert!(res.is_err());
    }

    #[test]
    fn test_malformed_header_returns_err() {
        let bad = b"NOT_FASTX\nACGT\n";
        let mut reader = FastxReader::from_reader(Box::new(Cursor::new(bad.to_vec())), false, "mem");
        let mut name = Vec::new();
        let mut seq = Vec::new();
        let mut scratch = Vec::new();
        let res = reader.next_record(&mut name, &mut seq, &mut scratch);
        assert!(res.is_err());
    }
}

//! High-throughput, zero-per-read-allocation FASTQ / FASTQ.GZ batch reader
//! with strict format validation (fail-closed on malformed records).

use crate::gzip::MaybeGzipReader;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

pub struct FastqBatch {
    pub hdr_data: Vec<u8>,
    pub hdr_off: Vec<u32>,
    pub hdr_len: Vec<u32>,
    pub seq_data: Vec<u8>,
    pub seq_off: Vec<u32>,
    pub seq_len: Vec<u32>,
    pub qual_data: Vec<u8>,
}

impl FastqBatch {
    pub fn with_capacity(max_reads: usize) -> Self {
        Self {
            hdr_data: Vec::with_capacity(max_reads * 48),
            hdr_off: Vec::with_capacity(max_reads),
            hdr_len: Vec::with_capacity(max_reads),
            seq_data: Vec::with_capacity(max_reads * 160),
            seq_off: Vec::with_capacity(max_reads),
            seq_len: Vec::with_capacity(max_reads),
            qual_data: Vec::with_capacity(max_reads * 160),
        }
    }

    pub fn clear(&mut self) {
        self.hdr_data.clear();
        self.hdr_off.clear();
        self.hdr_len.clear();
        self.seq_data.clear();
        self.seq_off.clear();
        self.seq_len.clear();
        self.qual_data.clear();
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.seq_len.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.seq_len.is_empty()
    }

    #[inline(always)]
    pub fn header(&self, i: usize) -> &[u8] {
        let o = self.hdr_off[i] as usize;
        let l = self.hdr_len[i] as usize;
        &self.hdr_data[o..o + l]
    }

    #[inline(always)]
    pub fn seq(&self, i: usize) -> &[u8] {
        let o = self.seq_off[i] as usize;
        let l = self.seq_len[i] as usize;
        &self.seq_data[o..o + l]
    }

    #[inline(always)]
    pub fn qual(&self, i: usize) -> &[u8] {
        let o = self.seq_off[i] as usize;
        let l = self.seq_len[i] as usize;
        &self.qual_data[o..o + l]
    }
}

pub struct FastqReader {
    reader: BufReader<MaybeGzipReader>,
    line_buf: Vec<u8>,
    record_idx: u64,
    path_label: String,
}

#[inline(always)]
fn trim_eol(mut slice: &[u8]) -> &[u8] {
    while let Some(&last) = slice.last() {
        if last == b'\n' || last == b'\r' {
            slice = &slice[..slice.len() - 1];
        } else {
            break;
        }
    }
    slice
}

impl FastqReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let inner = MaybeGzipReader::open(path)?;
        Ok(Self {
            reader: BufReader::with_capacity(524_288, inner),
            line_buf: Vec::with_capacity(1024),
            record_idx: 0,
            path_label: path.display().to_string(),
        })
    }

    fn read_line_trimmed(&mut self) -> io::Result<Option<usize>> {
        self.line_buf.clear();
        let n = self.reader.read_until(b'\n', &mut self.line_buf)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed_len = trim_eol(&self.line_buf).len();
        self.line_buf.truncate(trimmed_len);
        Ok(Some(trimmed_len))
    }

    /// Fast zero-copy pass to count A/C/G/T/N bases and total records without copying headers/quals.
    pub fn count_bases_file(path: &Path, counts: &mut [u64; 5]) -> Result<u64, String> {
        let mut r = Self::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut n_rec = 0u64;
        loop {
            let hlen = loop {
                match r
                    .read_line_trimmed()
                    .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
                {
                    None => return Ok(n_rec),
                    Some(0) => continue,
                    Some(n) => break n,
                }
            };
            if r.line_buf[0] != b'@' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '@' header (len {hlen})",
                    r.path_label,
                    n_rec + 1
                ));
            }
            let slen = match r
                .read_line_trimmed()
                .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
            {
                Some(n) if n > 0 => n,
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: missing or empty sequence line",
                        r.path_label,
                        n_rec + 1
                    ))
                }
            };
            crate::simd::count_bases_simd(&r.line_buf[..slen], counts);

            let plen = match r
                .read_line_trimmed()
                .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
            {
                Some(n) if n > 0 => n,
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before '+' line",
                        r.path_label,
                        n_rec + 1
                    ))
                }
            };
            if r.line_buf[0] != b'+' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '+' separator (len {plen})",
                    r.path_label,
                    n_rec + 1
                ));
            }
            let qlen = match r
                .read_line_trimmed()
                .map_err(|e| format!("{}: I/O error: {e}", r.path_label))?
            {
                Some(n) => n,
                None => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before quality line",
                        r.path_label,
                        n_rec + 1
                    ))
                }
            };
            if qlen != slen {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: sequence length ({slen}) != quality length ({qlen})",
                    r.path_label,
                    n_rec + 1
                ));
            }
            n_rec += 1;
        }
    }

    /// Read up to `max_reads` FASTQ records into `batch`. Returns number of reads read.
    pub fn read_batch(&mut self, batch: &mut FastqBatch, max_reads: usize) -> Result<usize, String> {
        batch.clear();
        while batch.len() < max_reads {
            // Line 1: header (skip any trailing empty lines at EOF)
            let hlen = loop {
                match self
                    .read_line_trimmed()
                    .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
                {
                    None => return Ok(batch.len()),
                    Some(0) => continue,
                    Some(n) => break n,
                }
            };
            if self.line_buf[0] != b'@' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '@' header, got byte 0x{:02x}",
                    self.path_label,
                    self.record_idx + 1,
                    self.line_buf[0]
                ));
            }
            let hdr_off = batch.hdr_data.len() as u32;
            batch.hdr_data.extend_from_slice(&self.line_buf[..hlen]);
            batch.hdr_off.push(hdr_off);
            batch.hdr_len.push(hlen as u32);

            // Line 2: sequence
            let slen = match self
                .read_line_trimmed()
                .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
            {
                Some(n) if n > 0 => n,
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: missing or empty sequence line",
                        self.path_label,
                        self.record_idx + 1
                    ))
                }
            };
            let seq_off = batch.seq_data.len() as u32;
            batch.seq_data.extend_from_slice(&self.line_buf[..slen]);
            batch.seq_off.push(seq_off);
            batch.seq_len.push(slen as u32);

            // Line 3: '+' separator
            let plen = match self
                .read_line_trimmed()
                .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
            {
                Some(n) if n > 0 => n,
                _ => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before '+' line",
                        self.path_label,
                        self.record_idx + 1
                    ))
                }
            };
            if self.line_buf[0] != b'+' {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: expected '+' separator (len {plen})",
                    self.path_label,
                    self.record_idx + 1
                ));
            }

            // Line 4: quality
            let qlen = match self
                .read_line_trimmed()
                .map_err(|e| format!("{}: I/O error: {e}", self.path_label))?
            {
                Some(n) => n,
                None => {
                    return Err(format!(
                        "{}: malformed FASTQ at record {}: truncated before quality line",
                        self.path_label,
                        self.record_idx + 1
                    ))
                }
            };
            if qlen != slen {
                return Err(format!(
                    "{}: malformed FASTQ at record {}: sequence length ({slen}) != quality length ({qlen})",
                    self.path_label,
                    self.record_idx + 1
                ));
            }
            batch.qual_data.extend_from_slice(&self.line_buf[..qlen]);
            self.record_idx += 1;
        }
        Ok(batch.len())
    }
}

//! Fast zero-copy mmap + streaming FASTA/FASTQ/gzip sequence I/O.

use crate::gzip::GzipReader;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::os::raw::{c_int, c_void};
use std::os::unix::io::AsRawFd;
use std::path::Path;

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MADV_SEQUENTIAL: c_int = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
}

pub struct MmapFile {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        let len = meta.len() as usize;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            let _ = madvise(ptr, len, MADV_SEQUENTIAL);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqFormat {
    Fasta,
    Fastq,
}

pub fn is_gzip_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B
}

pub fn detect_format(bytes: &[u8]) -> Option<SeqFormat> {
    for &b in bytes {
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            b'>' => return Some(SeqFormat::Fasta),
            b'@' => return Some(SeqFormat::Fastq),
            _ => return None,
        }
    }
    None
}

/// Split an uncompressed FASTA buffer into up to `n_chunks` byte ranges.
/// Uses `\n>` record boundaries when records are plentiful; when a single contig is very large
/// (e.g. a whole bacterial genome), splits on line boundaries (`\n`) so all threads stay busy.
/// Callers use `seed_fasta_kmer_state` for chunks starting mid-contig (`data[start] != b'>'`).
pub fn split_fasta_chunks(data: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    let n_chunks = n_chunks.max(1);
    if n_chunks == 1 || data.len() < 131072 {
        return vec![(0, data.len())];
    }
    let mut bounds = Vec::with_capacity(n_chunks + 1);
    bounds.push(0usize);
    let step = data.len() / n_chunks;
    for i in 1..n_chunks {
        let target = i * step;
        if target <= *bounds.last().unwrap() {
            continue;
        }
        // Advance to start of next line after `target`
        let mut pos = target;
        while pos < data.len() && data[pos] != b'\n' {
            pos += 1;
        }
        if pos + 1 < data.len() {
            let line_start = pos + 1;
            if line_start > *bounds.last().unwrap() {
                bounds.push(line_start);
            }
        }
    }
    bounds.push(data.len());
    let mut chunks = Vec::with_capacity(bounds.len() - 1);
    for w in bounds.windows(2) {
        if w[0] < w[1] {
            chunks.push((w[0], w[1]));
        }
    }
    chunks
}

/// Collect up to `k - 1` DNA sequence bytes immediately preceding `chunk_start`
/// within the same FASTA contig (stopping at any `>` header line or byte 0).
/// Returns those bytes in forward order so the caller can seed `JfKmerState`.
pub fn fasta_lookback_bases(data: &[u8], chunk_start: usize, k: usize) -> Vec<u8> {
    if chunk_start == 0 || k <= 1 {
        return Vec::new();
    }
    // If this chunk starts with a new header, no lookback needed.
    let mut p = chunk_start;
    while p < data.len() && (data[p] == b'\r' || data[p] == b'\n') {
        p += 1;
    }
    if p < data.len() && data[p] == b'>' {
        return Vec::new();
    }

    let need = k - 1;
    let mut rev_bases = Vec::with_capacity(need);
    let mut end = chunk_start;
    while end > 0 && rev_bases.len() < need {
        // Step back over trailing newline of previous line
        if data[end - 1] == b'\n' {
            end -= 1;
        }
        let mut line_end = end;
        if line_end > 0 && data[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        let mut line_start = line_end;
        while line_start > 0 && data[line_start - 1] != b'\n' {
            line_start -= 1;
        }
        let line = &data[line_start..line_end];
        if !line.is_empty() && line[0] == b'>' {
            // Reached header of this contig
            break;
        }
        for &b in line.iter().rev() {
            if b != b' ' && b != b'\t' {
                rev_bases.push(b);
                if rev_bases.len() >= need {
                    break;
                }
            }
        }
        end = line_start;
    }
    rev_bases.reverse();
    rev_bases
}

#[inline]
fn line_slice(data: &[u8], start: usize) -> Option<(&[u8], usize)> {
    if start >= data.len() {
        return None;
    }
    let mut end = start;
    while end < data.len() && data[end] != b'\n' {
        end += 1;
    }
    let next = if end < data.len() { end + 1 } else { end };
    let trim_end = if end > start && data[end - 1] == b'\r' {
        end - 1
    } else {
        end
    };
    Some((&data[start..trim_end], next))
}

#[inline]
fn is_valid_seq_line(line: &[u8]) -> bool {
    !line.is_empty() && line.iter().all(|&b| b.is_ascii_alphabetic())
}

/// Check if `pos` starts a valid 4-line FASTQ record (verified across 2 consecutive records when available).
fn is_fastq_record_start(data: &[u8], pos: usize) -> bool {
    let (l0, n1) = match line_slice(data, pos) {
        Some(v) => v,
        None => return false,
    };
    if l0.first() != Some(&b'@') {
        return false;
    }
    let (l1, n2) = match line_slice(data, n1) {
        Some(v) => v,
        None => return false,
    };
    let (l2, n3) = match line_slice(data, n2) {
        Some(v) => v,
        None => return false,
    };
    if l2.first() != Some(&b'+') {
        return false;
    }
    let (l3, n4) = match line_slice(data, n3) {
        Some(v) => v,
        None => return false,
    };
    if l1.len() != l3.len() || !is_valid_seq_line(l1) {
        return false;
    }
    if n4 >= data.len() {
        return true;
    }
    // Verify second consecutive record as well
    let (m0, p1) = match line_slice(data, n4) {
        Some(v) => v,
        None => return false,
    };
    if m0.first() != Some(&b'@') {
        return false;
    }
    let (m1, p2) = match line_slice(data, p1) {
        Some(v) => v,
        None => return false,
    };
    let (m2, p3) = match line_slice(data, p2) {
        Some(v) => v,
        None => return false,
    };
    if m2.first() != Some(&b'+') {
        return false;
    }
    let (m3, _) = match line_slice(data, p3) {
        Some(v) => v,
        None => return false,
    };
    m1.len() == m3.len() && is_valid_seq_line(m1)
}

fn find_fastq_record_start(data: &[u8], from: usize) -> Option<usize> {
    let mut pos = from;
    if pos > 0 {
        while pos < data.len() && data[pos - 1] != b'\n' {
            pos += 1;
        }
    }
    for _ in 0..8 {
        if pos >= data.len() {
            return None;
        }
        if is_fastq_record_start(data, pos) {
            return Some(pos);
        }
        match line_slice(data, pos) {
            Some((_, next)) if next > pos => pos = next,
            _ => return None,
        }
    }
    None
}

/// Split an uncompressed 4-line FASTQ buffer into up to `n_chunks` record-aligned byte ranges.
pub fn split_fastq_chunks(data: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    let n_chunks = n_chunks.max(1);
    if n_chunks == 1 || data.len() < 131072 {
        return vec![(0, data.len())];
    }
    let mut bounds = Vec::with_capacity(n_chunks + 1);
    bounds.push(0usize);
    let step = data.len() / n_chunks;
    for i in 1..n_chunks {
        let target = i * step;
        if target <= *bounds.last().unwrap() {
            continue;
        }
        if let Some(pos) = find_fastq_record_start(data, target) {
            if pos > *bounds.last().unwrap() && pos < data.len() {
                bounds.push(pos);
            }
        }
    }
    bounds.push(data.len());
    let mut chunks = Vec::with_capacity(bounds.len() - 1);
    for w in bounds.windows(2) {
        if w[0] < w[1] {
            chunks.push((w[0], w[1]));
        }
    }
    chunks
}

/// Parse a FASTA byte slice, streaming contiguous cleaned DNA chunks (whitespace stripped)
/// into `on_chunk(dna_bytes, is_new_record)`.
pub fn parse_fasta_slice<F>(data: &[u8], mut on_chunk: F)
where
    F: FnMut(&[u8], bool),
{
    let mut scratch = Vec::with_capacity(65536);
    let mut pos = 0usize;
    let len = data.len();
    let mut need_reset = true;

    while pos < len {
        // Find end of current line
        let mut nl = pos;
        while nl < len && data[nl] != b'\n' {
            nl += 1;
        }
        let line_end = if nl > pos && data[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        };
        let line = &data[pos..line_end];
        pos = if nl < len { nl + 1 } else { nl };

        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if !scratch.is_empty() {
                on_chunk(&scratch, need_reset);
                scratch.clear();
            }
            need_reset = true;
            continue;
        }

        // Fast path: check if line contains any ASCII space/tab (rare in FASTA)
        if !line.iter().any(|&b| b == b' ' || b == b'\t') {
            if scratch.len() + line.len() > 65536 && !scratch.is_empty() {
                on_chunk(&scratch, need_reset);
                scratch.clear();
                need_reset = false;
            }
            scratch.extend_from_slice(line);
        } else {
            for &b in line {
                if b != b' ' && b != b'\t' {
                    if scratch.len() >= 65536 {
                        on_chunk(&scratch, need_reset);
                        scratch.clear();
                        need_reset = false;
                    }
                    scratch.push(b);
                }
            }
        }
    }
    if !scratch.is_empty() {
        on_chunk(&scratch, need_reset);
    }
}

/// Parse a 4-line FASTQ byte slice, calling `on_read(seq, qual)` for each read.
pub fn parse_fastq_slice<F>(data: &[u8], mut on_read: F)
where
    F: FnMut(&[u8], &[u8]),
{
    let mut pos = 0usize;
    let len = data.len();
    while pos < len {
        // Skip empty lines if any
        if data[pos] == b'\n' || data[pos] == b'\r' {
            pos += 1;
            continue;
        }
        // Line 1: @header
        let mut nl = pos;
        while nl < len && data[nl] != b'\n' {
            nl += 1;
        }
        pos = if nl < len { nl + 1 } else { break };

        // Line 2: sequence
        let seq_start = pos;
        while pos < len && data[pos] != b'\n' {
            pos += 1;
        }
        let seq_end = if pos > seq_start && data[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        let seq = &data[seq_start..seq_end];
        pos = if pos < len { pos + 1 } else { break };

        // Line 3: +
        while pos < len && data[pos] != b'\n' {
            pos += 1;
        }
        pos = if pos < len { pos + 1 } else { break };

        // Line 4: quality
        let qual_start = pos;
        while pos < len && data[pos] != b'\n' {
            pos += 1;
        }
        let qual_end = if pos > qual_start && data[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        let qual = &data[qual_start..qual_end];
        if pos < len {
            pos += 1;
        }

        if !seq.is_empty() {
            on_read(seq, qual);
        }
    }
}

/// Open a path (or stdin if "-" or "/dev/stdin") as a streaming BufRead, transparently
/// decompressing gzip when magic bytes `1f 8b` are present.
pub struct AutoReader {
    inner: Box<dyn BufRead>,
    peek_buf: Vec<u8>,
}

impl AutoReader {
    pub fn open(path: &str) -> io::Result<Self> {
        let mut raw: Box<dyn Read> = if path == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(path)?)
        };
        let mut head = [0u8; 2];
        let mut got = 0usize;
        while got < 2 {
            let n = raw.read(&mut head[got..])?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let chained = io::Cursor::new(head[..got].to_vec()).chain(raw);
        let reader: Box<dyn BufRead> = if got == 2 && is_gzip_magic(&head) {
            Box::new(BufReader::with_capacity(262144, GzipReader::new(chained)?))
        } else {
            Box::new(BufReader::with_capacity(262144, chained))
        };
        Ok(Self {
            inner: reader,
            peek_buf: Vec::new(),
        })
    }

    pub fn read_all_into_records<F>(&mut self, mut on_seq: F) -> io::Result<()>
    where
        F: FnMut(&[u8], Option<&[u8]>, bool),
    {
        let mut line = Vec::with_capacity(4096);
        let fmt: SeqFormat;

        // Detect first non-empty line
        loop {
            line.clear();
            let n = self.inner.read_until(b'\n', &mut line)?;
            if n == 0 {
                return Ok(());
            }
            trim_eol(&mut line);
            if line.is_empty() {
                continue;
            }
            if line[0] == b'>' {
                fmt = SeqFormat::Fasta;
                break;
            } else if line[0] == b'@' {
                fmt = SeqFormat::Fastq;
                break;
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unrecognized sequence format (expected FASTA '>' or FASTQ '@')",
                ));
            }
        }

        match fmt {
            SeqFormat::Fasta => {
                let mut scratch = Vec::with_capacity(65536);
                let mut need_reset = true;
                loop {
                    line.clear();
                    let n = self.inner.read_until(b'\n', &mut line)?;
                    if n == 0 {
                        break;
                    }
                    trim_eol(&mut line);
                    if line.is_empty() {
                        continue;
                    }
                    if line[0] == b'>' {
                        if !scratch.is_empty() {
                            on_seq(&scratch, None, need_reset);
                            scratch.clear();
                        }
                        need_reset = true;
                        continue;
                    }
                    if !line.iter().any(|&b| b == b' ' || b == b'\t') {
                        if scratch.len() + line.len() > 65536 && !scratch.is_empty() {
                            on_seq(&scratch, None, need_reset);
                            scratch.clear();
                            need_reset = false;
                        }
                        scratch.extend_from_slice(&line);
                    } else {
                        for &b in &line {
                            if b != b' ' && b != b'\t' {
                                if scratch.len() >= 65536 {
                                    on_seq(&scratch, None, need_reset);
                                    scratch.clear();
                                    need_reset = false;
                                }
                                scratch.push(b);
                            }
                        }
                    }
                }
                if !scratch.is_empty() {
                    on_seq(&scratch, None, need_reset);
                }
            }
            SeqFormat::Fastq => {
                let mut seq = Vec::with_capacity(1024);
                let mut plus = Vec::with_capacity(128);
                let mut qual = Vec::with_capacity(1024);
                // First header already consumed in `line`
                loop {
                    seq.clear();
                    if self.inner.read_until(b'\n', &mut seq)? == 0 {
                        break;
                    }
                    trim_eol(&mut seq);

                    plus.clear();
                    if self.inner.read_until(b'\n', &mut plus)? == 0 {
                        break;
                    }

                    qual.clear();
                    if self.inner.read_until(b'\n', &mut qual)? == 0 {
                        break;
                    }
                    trim_eol(&mut qual);

                    if !seq.is_empty() {
                        on_seq(&seq, Some(&qual), true);
                    }

                    // Read next header
                    loop {
                        line.clear();
                        let n = self.inner.read_until(b'\n', &mut line)?;
                        if n == 0 {
                            return Ok(());
                        }
                        trim_eol(&mut line);
                        if !line.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
        let _ = &self.peek_buf;
        Ok(())
    }
}

#[inline]
fn trim_eol(buf: &mut Vec<u8>) {
    while let Some(&b) = buf.last() {
        if b == b'\n' || b == b'\r' {
            buf.pop();
        } else {
            break;
        }
    }
}

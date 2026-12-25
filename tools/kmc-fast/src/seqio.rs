//! Fast zero-copy mmap + streaming FASTA/FASTQ/gzip sequence I/O for KMC.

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

/// Fast portable 8-byte SWAR newline search starting at `start`. Returns `data.len()` if not found.
#[inline(always)]
fn find_nl(data: &[u8], start: usize) -> usize {
    const LO_BYTES: u64 = 0x0101_0101_0101_0101;
    const HI_BYTES: u64 = 0x8080_8080_8080_8080;
    const NL_MASK: u64 = 0x0A0A_0A0A_0A0A_0A0A;

    let mut pos = start;
    let len = data.len();
    let ptr = data.as_ptr();
    while pos + 8 <= len {
        let word = unsafe { (ptr.add(pos) as *const u64).read_unaligned() };
        let x = word ^ NL_MASK;
        let has_zero = x.wrapping_sub(LO_BYTES) & !x & HI_BYTES;
        if has_zero != 0 {
            return pos + (has_zero.trailing_zeros() >> 3) as usize;
        }
        pos += 8;
    }
    while pos < len && unsafe { *ptr.add(pos) } != b'\n' {
        pos += 1;
    }
    pos
}

/// Split an uncompressed FASTA buffer into up to `n_chunks` byte ranges on line boundaries.
pub fn split_fasta_chunks(data: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    let n_chunks = n_chunks.max(1);
    if n_chunks == 1 || data.len() < 131_072 {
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
        let pos = find_nl(data, target);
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

/// Collect up to `k - 1` DNA bases immediately preceding `chunk_start` within the same FASTA contig.
pub fn fasta_lookback_bases(data: &[u8], chunk_start: usize, k: usize) -> Vec<u8> {
    if chunk_start == 0 || k <= 1 {
        return Vec::new();
    }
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
    let end = find_nl(data, start);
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
    if !is_valid_seq_line(l1) {
        return false;
    }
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
    if l3.len() != l1.len() {
        return false;
    }
    if n4 >= data.len() {
        return true;
    }
    // Verify second consecutive record when present (prevents false-positive '@' inside quality line).
    let (m0, o1) = match line_slice(data, n4) {
        Some(v) => v,
        None => return true,
    };
    if m0.first() != Some(&b'@') {
        return false;
    }
    let (m1, o2) = match line_slice(data, o1) {
        Some(v) => v,
        None => return false,
    };
    if !is_valid_seq_line(m1) {
        return false;
    }
    let (m2, o3) = match line_slice(data, o2) {
        Some(v) => v,
        None => return false,
    };
    if m2.first() != Some(&b'+') {
        return false;
    }
    let (m3, _) = match line_slice(data, o3) {
        Some(v) => v,
        None => return false,
    };
    m3.len() == m1.len()
}

/// Split an uncompressed 4-line FASTQ buffer into up to `n_chunks` exact record-aligned chunks.
pub fn split_fastq_chunks(data: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    if data.is_empty() {
        return Vec::new();
    }
    let n_chunks = n_chunks.max(1);
    if n_chunks == 1 || data.len() < 131_072 {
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
        let mut pos = target;
        while pos < data.len() && data[pos] != b'\n' {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        pos += 1;
        let search_limit = (pos + 262_144).min(data.len());
        let mut found = None;
        let mut cur = pos;
        while cur < search_limit {
            if data[cur] == b'@' && is_fastq_record_start(data, cur) {
                found = Some(cur);
                break;
            }
            while cur < search_limit && data[cur] != b'\n' {
                cur += 1;
            }
            if cur < search_limit {
                cur += 1;
            }
        }
        if let Some(b) = found {
            if b > *bounds.last().unwrap() {
                bounds.push(b);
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

/// Parse a FASTA slice, invoking `on_seq(line_bytes, is_new_record)`.
#[inline]
pub fn parse_fasta_slice(data: &[u8], mut on_seq: impl FnMut(&[u8], bool)) {
    let mut pos = 0usize;
    let len = data.len();
    let mut pending_new = false;
    while pos < len {
        let start = pos;
        let nl = find_nl(data, pos);
        let mut end = nl;
        pos = if nl < len { nl + 1 } else { len };
        if end > start && data[end - 1] == b'\r' {
            end -= 1;
        }
        if end == start {
            continue;
        }
        let line = &data[start..end];
        if line[0] == b'>' {
            pending_new = true;
            continue;
        }
        on_seq(line, pending_new);
        pending_new = false;
    }
}

/// Parse a 4-line FASTQ slice, invoking `on_seq(seq_bytes)` for every read.
#[inline]
pub fn parse_fastq_slice(data: &[u8], mut on_seq: impl FnMut(&[u8])) {
    let mut pos = 0usize;
    let len = data.len();
    while pos < len {
        // Line 1: @header
        while pos < len && (data[pos] == b'\r' || data[pos] == b'\n') {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let nl1 = find_nl(data, pos);
        if nl1 >= len {
            break;
        }
        pos = nl1 + 1;

        // Line 2: sequence
        let seq_start = pos;
        let nl2 = find_nl(data, pos);
        let mut seq_end = nl2;
        pos = if nl2 < len { nl2 + 1 } else { len };
        if seq_end > seq_start && data[seq_end - 1] == b'\r' {
            seq_end -= 1;
        }

        // Line 3: +
        let nl3 = find_nl(data, pos);
        pos = if nl3 < len { nl3 + 1 } else { len };

        // Line 4: quality (skip)
        let nl4 = find_nl(data, pos);
        pos = if nl4 < len { nl4 + 1 } else { len };

        if seq_end > seq_start {
            on_seq(&data[seq_start..seq_end]);
        }
    }
}

/// Streaming reader supporting plain files, gzip files (`.fa.gz`/`.fq.gz`), and `/dev/stdin`.
pub struct AutoReader {
    inner: BufReader<Box<dyn Read>>,
}

impl AutoReader {
    pub fn open(path: &str) -> io::Result<Self> {
        let raw: Box<dyn Read> = if path == "-" || path == "/dev/stdin" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(path)?)
        };
        let mut br = BufReader::with_capacity(1 << 18, raw);
        let prefix = br.fill_buf()?.to_vec();
        if is_gzip_magic(&prefix) {
            let gz = GzipReader::new(br)?;
            Ok(Self {
                inner: BufReader::with_capacity(1 << 18, Box::new(gz)),
            })
        } else {
            Ok(Self { inner: br })
        }
    }

    pub fn read_all_sequences(
        &mut self,
        expected_fmt: SeqFormat,
        mut on_seq: impl FnMut(&[u8], bool),
    ) -> io::Result<()> {
        let mut line = Vec::with_capacity(4096);
        let detected: SeqFormat;

        // Find first non-empty line to verify format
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
            let first = line[0];
            let fmt = match first {
                b'>' => SeqFormat::Fasta,
                b'@' => SeqFormat::Fastq,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unexpected leading byte '{}' (expected {} input)",
                            first as char,
                            match expected_fmt {
                                SeqFormat::Fasta => "FASTA ('>')",
                                SeqFormat::Fastq => "FASTQ ('@')",
                            }
                        ),
                    ));
                }
            };
            if fmt != expected_fmt {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "input file format mismatch: detected {:?} but CLI requested {:?}",
                        fmt, expected_fmt
                    ),
                ));
            }
            detected = fmt;
            break;
        }

        match detected {
            SeqFormat::Fasta => {
                let mut pending_new = true;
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
                        pending_new = true;
                        continue;
                    }
                    on_seq(&line, pending_new);
                    pending_new = false;
                }
            }
            SeqFormat::Fastq => {
                // First '@' header is already consumed in `line`
                loop {
                    // Sequence line
                    line.clear();
                    let n = self.inner.read_until(b'\n', &mut line)?;
                    if n == 0 {
                        break;
                    }
                    trim_eol(&mut line);
                    if !line.is_empty() {
                        on_seq(&line, true);
                    }
                    // '+' line
                    line.clear();
                    if self.inner.read_until(b'\n', &mut line)? == 0 {
                        break;
                    }
                    // quality line
                    line.clear();
                    if self.inner.read_until(b'\n', &mut line)? == 0 {
                        break;
                    }
                    // next '@' header (skip blank lines)
                    let mut got_next = false;
                    loop {
                        line.clear();
                        let m = self.inner.read_until(b'\n', &mut line)?;
                        if m == 0 {
                            break;
                        }
                        trim_eol(&mut line);
                        if !line.is_empty() {
                            got_next = true;
                            break;
                        }
                    }
                    if !got_next {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn trim_eol(buf: &mut Vec<u8>) {
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
}

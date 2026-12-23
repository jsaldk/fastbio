//! High-throughput zero-copy FASTA/FASTQ reader, auto-gzip decompressor (zlib-rs),
//! header annotation parser (`;size=`, `;sample=`, `;ee=`, relabeling), and buffered writer.

use crate::cli::Options;
use flate2::read::MultiGzDecoder;
use md5::{Digest as _, Md5};
use memchr::memchr;
use rayon::prelude::*;
use sha1::Sha1;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;

/// Backing byte buffer for input files: either zero-copy `mmap` (plain files, zero page-fault/copy overhead!)
/// or owned `Vec<u8>` (for `.gz` decompressed data and stdin `-`).
pub enum RawBytes {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mapped {
        ptr: *const u8,
        len: usize,
    },
}

#[cfg(unix)]
unsafe impl Send for RawBytes {}
#[cfg(unix)]
unsafe impl Sync for RawBytes {}

impl RawBytes {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            RawBytes::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            RawBytes::Mapped { ptr, len } => {
                if *len == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

impl std::ops::Deref for RawBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(unix)]
impl Drop for RawBytes {
    fn drop(&mut self) {
        if let RawBytes::Mapped { ptr, len } = *self {
            if len > 0 && !ptr.is_null() {
                unsafe {
                    munmap(ptr as *mut std::ffi::c_void, len);
                }
            }
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
}

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 2;
#[cfg(unix)]
const MADV_SEQUENTIAL: i32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqFormat {
    Fasta,
    Fastq,
}

/// Compact record offset referencing either the raw input buffer or a compacted sequence arena.
#[derive(Debug, Clone, Copy)]
pub struct RecordSpan {
    pub header_start: u64,
    pub header_len: u32,
    pub seq_start: u64,
    pub seq_len: u32,
    pub qual_start: u64,
    pub qual_len: u32,
    pub size: u64,
}

/// In-memory FASTA or FASTQ dataset with zero per-record heap allocations.
pub struct SeqDataset {
    pub format: SeqFormat,
    pub raw: RawBytes,
    /// If non-empty, sequences live in this contiguous arena (used for multi-line FASTA).
    /// If empty, sequences are zero-copy slices into `raw`!
    pub seq_arena: Vec<u8>,
    pub records: Vec<RecordSpan>,
}

impl SeqDataset {
    #[inline]
    pub fn header_raw(&self, idx: usize) -> &[u8] {
        let r = &self.records[idx];
        let s = r.header_start as usize;
        &self.raw[s..s + r.header_len as usize]
    }

    #[inline]
    pub fn label(&self, idx: usize, notrunclabels: bool) -> &[u8] {
        let h = self.header_raw(idx);
        if notrunclabels {
            h
        } else {
            truncate_label(h)
        }
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let r = &self.records[idx];
        let s = r.seq_start as usize;
        if self.seq_arena.is_empty() {
            &self.raw[s..s + r.seq_len as usize]
        } else {
            &self.seq_arena[s..s + r.seq_len as usize]
        }
    }

    #[inline]
    pub fn qual(&self, idx: usize) -> &[u8] {
        let r = &self.records[idx];
        if r.qual_len == 0 {
            &[]
        } else {
            let s = r.qual_start as usize;
            &self.raw[s..s + r.qual_len as usize]
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }
}

/// Truncate label at first space or tab.
#[inline]
pub fn truncate_label(h: &[u8]) -> &[u8] {
    for (i, &b) in h.iter().enumerate() {
        if b == b' ' || b == b'\t' {
            return &h[..i];
        }
    }
    h
}

/// Read an entire input file (or stdin `-`), using zero-copy `mmap` for plain regular files
/// and auto-detecting gzip (`1f 8b`) via `zlib-rs`.
pub fn read_all_bytes(path: &str, force_gzip: bool) -> Result<RawBytes, String> {
    if path == "-" {
        let mut raw = Vec::new();
        let stdin = io::stdin();
        let mut handle = stdin.lock();
        if force_gzip {
            let mut gz = MultiGzDecoder::new(handle);
            gz.read_to_end(&mut raw)
                .map_err(|e| format!("Failed to decompress gzip stdin: {}", e))?;
        } else {
            handle
                .read_to_end(&mut raw)
                .map_err(|e| format!("Failed to read stdin: {}", e))?;
            if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
                let mut decomp = Vec::with_capacity(raw.len() * 3);
                let mut gz = MultiGzDecoder::new(&raw[..]);
                gz.read_to_end(&mut decomp)
                    .map_err(|e| format!("Failed to decompress gzip stdin: {}", e))?;
                return Ok(RawBytes::Owned(decomp));
            }
        }
        return Ok(RawBytes::Owned(raw));
    }

    let file = File::open(path).map_err(|e| format!("Unable to open file '{}': {}", path, e))?;
    let meta = file.metadata().ok();
    let meta_len = meta.as_ref().map(|m| m.len() as usize).unwrap_or(0);
    let is_regular = meta.as_ref().map(|m| m.is_file()).unwrap_or(false);

    // Zero-copy mmap fast path for regular files!
    #[cfg(unix)]
    if is_regular && meta_len > 0 && !force_gzip {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                meta_len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr != (-1isize as *mut std::ffi::c_void) && !ptr.is_null() {
            unsafe {
                madvise(ptr, meta_len, MADV_SEQUENTIAL);
            }
            let mapped = RawBytes::Mapped {
                ptr: ptr as *const u8,
                len: meta_len,
            };
            let slice = mapped.as_slice();
            if slice.len() >= 2 && slice[0] == 0x1f && slice[1] == 0x8b {
                // Decompress gzip straight from the mapped buffer (zero extra read syscalls!)
                let mut decomp = Vec::with_capacity(meta_len.saturating_mul(3).max(65536));
                let mut gz = MultiGzDecoder::new(slice);
                gz.read_to_end(&mut decomp)
                    .map_err(|e| format!("Failed to decompress gzip file '{}': {}", path, e))?;
                return Ok(RawBytes::Owned(decomp));
            }
            return Ok(mapped);
        }
    }

    let mut raw = Vec::new();
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut magic = [0u8; 2];
    let n = reader
        .read(&mut magic)
        .map_err(|e| format!("Error reading '{}': {}", path, e))?;
    if n == 0 {
        return Ok(RawBytes::Owned(Vec::new()));
    }

    let is_gz = force_gzip || (n == 2 && magic[0] == 0x1f && magic[1] == 0x8b);
    let chained = io::Read::chain(&magic[..n], reader);
    if is_gz {
        raw.reserve(meta_len.saturating_mul(3).max(65536));
        let mut gz = MultiGzDecoder::new(chained);
        gz.read_to_end(&mut raw)
            .map_err(|e| format!("Failed to decompress gzip file '{}': {}", path, e))?;
    } else {
        raw.reserve(meta_len);
        let mut c = chained;
        c.read_to_end(&mut raw)
            .map_err(|e| format!("Error reading '{}': {}", path, e))?;
    }
    Ok(RawBytes::Owned(raw))
}

#[inline]
fn trim_cr(s: &[u8]) -> &[u8] {
    if let Some(&b'\r') = s.last() {
        &s[..s.len() - 1]
    } else {
        s
    }
}

/// Detect format from first non-whitespace byte and parse all records cleanly.
/// Validates format strictly (malformed FASTA/FASTQ fails cleanly with Err).
pub fn load_sequences(
    path: &str,
    force_gzip: bool,
    parse_size: bool,
    allow_fasta: bool,
    allow_fastq: bool,
    min_len: usize,
    max_len: usize,
) -> Result<SeqDataset, String> {
    let raw = read_all_bytes(path, force_gzip)?;
    parse_sequences_from_bytes(raw, path, parse_size, allow_fasta, allow_fastq, min_len, max_len)
}

pub fn parse_sequences_from_bytes(
    raw: RawBytes,
    source_name: &str,
    parse_size: bool,
    allow_fasta: bool,
    allow_fastq: bool,
    min_len: usize,
    max_len: usize,
) -> Result<SeqDataset, String> {
    let mut start = 0usize;
    while start < raw.len()
        && matches!(raw[start], b' ' | b'\t' | b'\r' | b'\n')
    {
        start += 1;
    }
    if start >= raw.len() {
        return Err(format!("Empty input file '{}'", source_name));
    }

    match raw[start] {
        b'>' => {
            if !allow_fasta {
                return Err(format!(
                    "Expected FASTQ input in '{}', but found FASTA header '>'",
                    source_name
                ));
            }
            parse_fasta(raw, start, source_name, parse_size, min_len, max_len)
        }
        b'@' => {
            if !allow_fastq {
                return Err(format!(
                    "Expected FASTA input in '{}', but found FASTQ header '@'",
                    source_name
                ));
            }
            parse_fastq(raw, start, source_name, parse_size, min_len, max_len)
        }
        other => Err(format!(
            "Malformed sequence file '{}': expected '>' or '@' at byte {}, found 0x{:02x}",
            source_name, start, other
        )),
    }
}

/// Check if `pos` is a valid FASTQ 4-line record boundary inside `raw`.
#[inline]
fn is_valid_fastq_boundary(raw: &[u8], pos: usize) -> bool {
    let len = raw.len();
    if pos >= len || raw[pos] != b'@' {
        return false;
    }
    // Line 1: header
    let nl1 = match memchr(b'\n', &raw[pos..]) {
        Some(d) => pos + d,
        None => return false,
    };
    let s_start = nl1 + 1;
    if s_start >= len {
        return false;
    }
    // Line 2: sequence
    let nl2 = match memchr(b'\n', &raw[s_start..]) {
        Some(d) => s_start + d,
        None => return false,
    };
    let s_end = if nl2 > s_start && raw[nl2 - 1] == b'\r' {
        nl2 - 1
    } else {
        nl2
    };
    // Line 3: '+'
    let p_start = nl2 + 1;
    if p_start >= len || raw[p_start] != b'+' {
        return false;
    }
    let nl3 = match memchr(b'\n', &raw[p_start..]) {
        Some(d) => p_start + d,
        None => return false,
    };
    // Line 4: qual
    let q_start = nl3 + 1;
    if q_start > len {
        return false;
    }
    let nl4 = memchr(b'\n', &raw[q_start..]).map(|d| q_start + d).unwrap_or(len);
    let q_end = if nl4 > q_start && raw[nl4 - 1] == b'\r' {
        nl4 - 1
    } else {
        nl4
    };
    if (s_end - s_start) != (q_end - q_start) || (s_end == s_start) {
        return false;
    }
    // Confirm next record also starts with '@' (or EOF)
    let next = if nl4 < len { nl4 + 1 } else { len };
    if next >= len {
        return true;
    }
    raw[next] == b'@'
}

fn parse_fastq_slice(
    raw: &[u8],
    mut pos: usize,
    end: usize,
    source_name: &str,
    parse_size: bool,
    min_len: usize,
    max_len: usize,
) -> Result<Vec<RecordSpan>, String> {
    let est = ((end - pos) / 200).max(16);
    let mut records = Vec::with_capacity(est);
    let mut rec_num = 0usize;

    while pos < end {
        while pos < end && (raw[pos] == b'\n' || raw[pos] == b'\r') {
            pos += 1;
        }
        if pos >= end {
            break;
        }
        rec_num += 1;
        if raw[pos] != b'@' {
            return Err(format!(
                "Malformed FASTQ in '{}' at record {}: expected '@' header",
                source_name, rec_num
            ));
        }
        let h_start = pos + 1;
        let nl1 = memchr(b'\n', &raw[h_start..end])
            .map(|d| h_start + d)
            .ok_or_else(|| {
                format!(
                    "Truncated FASTQ in '{}' at record {}: missing sequence line",
                    source_name, rec_num
                )
            })?;
        let h_end = if nl1 > h_start && raw[nl1 - 1] == b'\r' {
            nl1 - 1
        } else {
            nl1
        };

        let s_start = nl1 + 1;
        if s_start >= end {
            return Err(format!(
                "Truncated FASTQ in '{}' at record {}: missing sequence line",
                source_name, rec_num
            ));
        }
        let nl2 = memchr(b'\n', &raw[s_start..end])
            .map(|d| s_start + d)
            .ok_or_else(|| {
                format!(
                    "Truncated FASTQ in '{}' at record {}: missing '+' separator line",
                    source_name, rec_num
                )
            })?;
        let s_end = if nl2 > s_start && raw[nl2 - 1] == b'\r' {
            nl2 - 1
        } else {
            nl2
        };

        let p_start = nl2 + 1;
        if p_start >= end || raw[p_start] != b'+' {
            return Err(format!(
                "Malformed FASTQ in '{}' at record {}: expected '+' line",
                source_name, rec_num
            ));
        }
        let nl3 = memchr(b'\n', &raw[p_start..end])
            .map(|d| p_start + d)
            .ok_or_else(|| {
                format!(
                    "Truncated FASTQ in '{}' at record {}: missing quality line",
                    source_name, rec_num
                )
            })?;

        let q_start = nl3 + 1;
        if q_start > end {
            return Err(format!(
                "Truncated FASTQ in '{}' at record {}: missing quality line",
                source_name, rec_num
            ));
        }
        let nl4 = memchr(b'\n', &raw[q_start..end])
            .map(|d| q_start + d)
            .unwrap_or(end);
        let q_end = if nl4 > q_start && raw[nl4 - 1] == b'\r' {
            nl4 - 1
        } else {
            nl4
        };

        let seq_len = s_end - s_start;
        let qual_len = q_end - q_start;
        if seq_len != qual_len {
            return Err(format!(
                "Malformed FASTQ in '{}' at record {}: sequence length ({}) != quality length ({})",
                source_name, rec_num, seq_len, qual_len
            ));
        }

        if seq_len >= min_len && seq_len <= max_len {
            let size = if parse_size {
                extract_size_annotation(&raw[h_start..h_end]).unwrap_or(1)
            } else {
                1
            };
            records.push(RecordSpan {
                header_start: h_start as u64,
                header_len: (h_end - h_start) as u32,
                seq_start: s_start as u64,
                seq_len: seq_len as u32,
                qual_start: q_start as u64,
                qual_len: qual_len as u32,
                size,
            });
        }

        pos = if nl4 < end { nl4 + 1 } else { end };
    }
    Ok(records)
}

fn parse_fastq(
    raw: RawBytes,
    start: usize,
    source_name: &str,
    parse_size: bool,
    min_len: usize,
    max_len: usize,
) -> Result<SeqDataset, String> {
    let len = raw.len();
    let n_threads = rayon::current_num_threads();
    if len - start >= (2 << 20) && n_threads > 1 {
        let num_chunks = (n_threads * 2).min(64);
        let step = (len - start) / num_chunks;
        let mut bounds = Vec::with_capacity(num_chunks + 1);
        bounds.push(start);
        for c in 1..num_chunks {
            let target = start + c * step;
            if target <= *bounds.last().unwrap() {
                continue;
            }
            // Scan forward for a verified 4-line FASTQ boundary
            let mut scan = target;
            let mut found = None;
            let limit = (target + 131072).min(len);
            while scan < limit {
                if let Some(d) = memchr(b'\n', &raw[scan..limit]) {
                    let cand = scan + d + 1;
                    if cand < len && is_valid_fastq_boundary(&raw, cand) {
                        found = Some(cand);
                        break;
                    }
                    scan = cand;
                } else {
                    break;
                }
            }
            if let Some(b) = found {
                if b > *bounds.last().unwrap() && b < len {
                    bounds.push(b);
                }
            }
        }
        bounds.push(len);

        let chunk_results: Result<Vec<Vec<RecordSpan>>, String> = (0..bounds.len() - 1)
            .into_par_iter()
            .map(|ci| {
                parse_fastq_slice(
                    &raw,
                    bounds[ci],
                    bounds[ci + 1],
                    source_name,
                    parse_size,
                    min_len,
                    max_len,
                )
            })
            .collect();
        let chunks = chunk_results?;
        let total: usize = chunks.iter().map(|v| v.len()).sum();
        let mut records = Vec::with_capacity(total);
        for ch in chunks {
            records.extend_from_slice(&ch);
        }
        return Ok(SeqDataset {
            format: SeqFormat::Fastq,
            raw,
            seq_arena: Vec::new(),
            records,
        });
    }

    let records = parse_fastq_slice(&raw, start, len, source_name, parse_size, min_len, max_len)?;
    Ok(SeqDataset {
        format: SeqFormat::Fastq,
        raw,
        seq_arena: Vec::new(),
        records,
    })
}

/// Try fast parallel single-line FASTA parse of slice `[pos..end)`.
/// Returns `Ok(Some(records))` if every record in this slice is single-line (zero copy!),
/// or `Ok(None)` if any record spans multiple lines (caller falls back to arena compaction).
fn try_parse_fasta_singleline_slice(
    raw: &[u8],
    mut pos: usize,
    end: usize,
    source_name: &str,
    parse_size: bool,
    min_len: usize,
    max_len: usize,
) -> Result<Option<Vec<RecordSpan>>, String> {
    let mut records = Vec::with_capacity(((end - pos) / 200).max(16));
    while pos < end {
        while pos < end && (raw[pos] == b'\n' || raw[pos] == b'\r') {
            pos += 1;
        }
        if pos >= end {
            break;
        }
        if raw[pos] != b'>' {
            return Err(format!(
                "Malformed FASTA in '{}' at byte {}: expected '>'",
                source_name, pos
            ));
        }
        let h_start = pos + 1;
        let nl1 = memchr(b'\n', &raw[h_start..end])
            .map(|d| h_start + d)
            .unwrap_or(end);
        let h_end = if nl1 > h_start && raw[nl1 - 1] == b'\r' {
            nl1 - 1
        } else {
            nl1
        };
        let s_start = if nl1 < end { nl1 + 1 } else { end };
        if s_start >= end || raw[s_start] == b'>' {
            // Empty sequence -> handle via general path
            return Ok(None);
        }
        let nl2 = memchr(b'\n', &raw[s_start..end])
            .map(|d| s_start + d)
            .unwrap_or(end);
        let s_end = if nl2 > s_start && raw[nl2 - 1] == b'\r' {
            nl2 - 1
        } else {
            nl2
        };
        let next = if nl2 < end { nl2 + 1 } else { end };
        // If the next byte isn't '>' and isn't EOF/newline, this is multi-line FASTA!
        if next < end && raw[next] != b'>' && raw[next] != b'\n' && raw[next] != b'\r' {
            return Ok(None);
        }
        let seq_len = s_end - s_start;
        if seq_len >= min_len && seq_len <= max_len {
            let size = if parse_size {
                extract_size_annotation(&raw[h_start..h_end]).unwrap_or(1)
            } else {
                1
            };
            records.push(RecordSpan {
                header_start: h_start as u64,
                header_len: (h_end - h_start) as u32,
                seq_start: s_start as u64,
                seq_len: seq_len as u32,
                qual_start: 0,
                qual_len: 0,
                size,
            });
        }
        pos = next;
    }
    Ok(Some(records))
}

fn parse_fasta(
    raw: RawBytes,
    mut pos: usize,
    source_name: &str,
    parse_size: bool,
    min_len: usize,
    max_len: usize,
) -> Result<SeqDataset, String> {
    let len = raw.len();
    let n_threads = rayon::current_num_threads();

    // Fast parallel single-line FASTA path for files >= 1 MiB
    if len - pos >= (1 << 20) && n_threads > 1 {
        let num_chunks = (n_threads * 2).min(64);
        let step = (len - pos) / num_chunks;
        let mut bounds = Vec::with_capacity(num_chunks + 1);
        bounds.push(pos);
        for c in 1..num_chunks {
            let target = pos + c * step;
            if target <= *bounds.last().unwrap() {
                continue;
            }
            // Find next `\n>`
            let mut scan = target;
            while scan < len {
                if let Some(d) = memchr(b'>', &raw[scan..]) {
                    let p = scan + d;
                    if p > 0 && raw[p - 1] == b'\n' {
                        if p > *bounds.last().unwrap() {
                            bounds.push(p);
                        }
                        break;
                    }
                    scan = p + 1;
                } else {
                    break;
                }
            }
        }
        bounds.push(len);

        let par_res: Result<Vec<Option<Vec<RecordSpan>>>, String> = (0..bounds.len() - 1)
            .into_par_iter()
            .map(|ci| {
                try_parse_fasta_singleline_slice(
                    &raw,
                    bounds[ci],
                    bounds[ci + 1],
                    source_name,
                    parse_size,
                    min_len,
                    max_len,
                )
            })
            .collect();
        let chunks = par_res?;
        if chunks.iter().all(|c| c.is_some()) {
            let total: usize = chunks.iter().map(|c| c.as_ref().unwrap().len()).sum();
            let mut records = Vec::with_capacity(total);
            for ch in chunks {
                records.extend_from_slice(ch.as_ref().unwrap());
            }
            return Ok(SeqDataset {
                format: SeqFormat::Fasta,
                raw,
                seq_arena: Vec::new(),
                records,
            });
        }
    }

    let est_records = (len / 200).max(16);
    let mut records = Vec::with_capacity(est_records);

    // Quick probe on first record to see if FASTA is single-line (zero-copy) or multi-line
    let mut seq_arena: Vec<u8> = Vec::new();
    let mut using_arena = false;

    while pos < len {
        while pos < len && (raw[pos] == b'\n' || raw[pos] == b'\r') {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        if raw[pos] != b'>' {
            return Err(format!(
                "Malformed FASTA in '{}' at byte {}: expected '>'",
                source_name, pos
            ));
        }
        let h_start = pos + 1;
        let nl1 = memchr(b'\n', &raw[h_start..])
            .map(|d| h_start + d)
            .unwrap_or(len);
        let h_end = if nl1 > h_start && raw[nl1 - 1] == b'\r' {
            nl1 - 1
        } else {
            nl1
        };

        let body_start = if nl1 < len { nl1 + 1 } else { len };
        // Scan until next `\n>` or EOF
        let mut cursor = body_start;
        let mut line_count = 0usize;
        let mut first_line_end = body_start;

        while cursor < len {
            if raw[cursor] == b'>' {
                break;
            }
            let nl = memchr(b'\n', &raw[cursor..])
                .map(|d| cursor + d)
                .unwrap_or(len);
            let line = trim_cr(&raw[cursor..nl]);
            if !line.is_empty() {
                line_count += 1;
                if line_count == 1 {
                    first_line_end = cursor + line.len();
                }
            }
            cursor = if nl < len { nl + 1 } else { len };
        }

        if line_count == 1 && !using_arena {
            let seq_len = first_line_end - body_start;
            if seq_len >= min_len && seq_len <= max_len {
                let size = if parse_size {
                    extract_size_annotation(&raw[h_start..h_end]).unwrap_or(1)
                } else {
                    1
                };
                records.push(RecordSpan {
                    header_start: h_start as u64,
                    header_len: (h_end - h_start) as u32,
                    seq_start: body_start as u64,
                    seq_len: seq_len as u32,
                    qual_start: 0,
                    qual_len: 0,
                    size,
                });
            }
        } else {
            if !using_arena {
                // Migrate previously collected single-line records into seq_arena
                using_arena = true;
                seq_arena.reserve(len);
                for rec in &mut records {
                    let old_s = rec.seq_start as usize;
                    let old_l = rec.seq_len as usize;
                    let new_s = seq_arena.len();
                    seq_arena.extend_from_slice(&raw[old_s..old_s + old_l]);
                    rec.seq_start = new_s as u64;
                }
            }
            let arena_start = seq_arena.len();
            let mut scan = body_start;
            while scan < cursor {
                let nl = memchr(b'\n', &raw[scan..cursor])
                    .map(|d| scan + d)
                    .unwrap_or(cursor);
                let line = trim_cr(&raw[scan..nl]);
                // Strip internal spaces/tabs if any
                if memchr(b' ', line).is_none() && memchr(b'\t', line).is_none() {
                    seq_arena.extend_from_slice(line);
                } else {
                    for &b in line {
                        if b != b' ' && b != b'\t' {
                            seq_arena.push(b);
                        }
                    }
                }
                scan = if nl < cursor { nl + 1 } else { cursor };
            }
            let seq_len = seq_arena.len() - arena_start;
            if seq_len >= min_len && seq_len <= max_len {
                let size = if parse_size {
                    extract_size_annotation(&raw[h_start..h_end]).unwrap_or(1)
                } else {
                    1
                };
                records.push(RecordSpan {
                    header_start: h_start as u64,
                    header_len: (h_end - h_start) as u32,
                    seq_start: arena_start as u64,
                    seq_len: seq_len as u32,
                    qual_start: 0,
                    qual_len: 0,
                    size,
                });
            } else {
                seq_arena.truncate(arena_start);
            }
        }

        pos = cursor;
    }

    Ok(SeqDataset {
        format: SeqFormat::Fasta,
        raw,
        seq_arena,
        records,
    })
}

/// Extract integer abundance from `;size=<N>` (case-insensitive) in a sequence header.
#[inline]
pub fn extract_size_annotation(header: &[u8]) -> Option<u64> {
    let label = truncate_label(header);
    let bytes = label;
    let len = bytes.len();
    let mut i = 0;
    while i + 5 < len {
        let at_boundary = i == 0 || bytes[i - 1] == b';';
        if at_boundary
            && (bytes[i] | 0x20) == b's'
            && (bytes[i + 1] | 0x20) == b'i'
            && (bytes[i + 2] | 0x20) == b'z'
            && (bytes[i + 3] | 0x20) == b'e'
            && bytes[i + 4] == b'='
        {
            let mut j = i + 5;
            let mut val = 0u64;
            let mut digits = 0usize;
            while j < len && bytes[j].is_ascii_digit() {
                val = val.saturating_mul(10).saturating_add((bytes[j] - b'0') as u64);
                j += 1;
                digits += 1;
            }
            if digits > 0 && (j == len || bytes[j] == b';') {
                return Some(val);
            }
        }
        i += 1;
    }
    None
}

/// Extract `;sample=<name>` annotation from a label (for `--otutabout`).
pub fn extract_sample_annotation(header: &[u8]) -> Option<String> {
    let label = truncate_label(header);
    let len = label.len();
    let mut i = 0;
    while i + 7 < len {
        let at_boundary = i == 0 || label[i - 1] == b';';
        if at_boundary
            && (label[i] | 0x20) == b's'
            && (label[i + 1] | 0x20) == b'a'
            && (label[i + 2] | 0x20) == b'm'
            && (label[i + 3] | 0x20) == b'p'
            && (label[i + 4] | 0x20) == b'l'
            && (label[i + 5] | 0x20) == b'e'
            && label[i + 6] == b'='
        {
            let start = i + 7;
            let mut end = start;
            while end < len && label[end] != b';' {
                end += 1;
            }
            if end > start {
                return Some(String::from_utf8_lossy(&label[start..end]).into_owned());
            }
        }
        i += 1;
    }
    None
}

/// Strip `;size=...` (and trailing `;` left behind if any) from a label, writing into `out`.
pub fn strip_size_from_label(label: &[u8], out: &mut Vec<u8>) {
    let len = label.len();
    let mut i = 0;
    let mut found_range: Option<Range<usize>> = None;
    while i + 5 < len {
        let at_boundary = i == 0 || label[i - 1] == b';';
        if at_boundary
            && (label[i] | 0x20) == b's'
            && (label[i + 1] | 0x20) == b'i'
            && (label[i + 2] | 0x20) == b'z'
            && (label[i + 3] | 0x20) == b'e'
            && label[i + 4] == b'='
        {
            let mut j = i + 5;
            let mut digits = 0usize;
            while j < len && label[j].is_ascii_digit() {
                j += 1;
                digits += 1;
            }
            if digits > 0 && (j == len || label[j] == b';') {
                let start = if i > 0 && label[i - 1] == b';' {
                    i - 1
                } else {
                    i
                };
                let end = if j < len && label[j] == b';' && start == i {
                    j + 1
                } else {
                    j
                };
                found_range = Some(start..end);
                break;
            }
        }
        i += 1;
    }

    if let Some(r) = found_range {
        out.extend_from_slice(&label[..r.start]);
        // Avoid trailing stray ';' right after stripped size
        let rest = &label[r.end..];
        if rest == b";" {
            // drop trailing lone ';'
        } else {
            out.extend_from_slice(rest);
        }
    } else {
        out.extend_from_slice(label);
    }
}

/// Strip `;ee=...` annotation from header if `--xee` is enabled.
pub fn strip_ee_from_label(label: &[u8], out: &mut Vec<u8>) {
    let len = label.len();
    let mut i = 0;
    while i + 3 < len {
        let at_boundary = i == 0 || label[i - 1] == b';';
        if at_boundary
            && (label[i] | 0x20) == b'e'
            && (label[i + 1] | 0x20) == b'e'
            && label[i + 2] == b'='
        {
            let mut j = i + 3;
            while j < len && label[j] != b';' && label[j] != b' ' && label[j] != b'\t' {
                j += 1;
            }
            let start = if i > 0 && label[i - 1] == b';' {
                i - 1
            } else {
                i
            };
            let end = if j < len && label[j] == b';' && start == i {
                j + 1
            } else {
                j
            };
            out.extend_from_slice(&label[..start]);
            out.extend_from_slice(&label[end..]);
            return;
        }
        i += 1;
    }
    out.extend_from_slice(label);
}

fn format_hex_lower(bytes: &[u8], out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0x0F) as usize]);
    }
}

/// Format an output sequence header respecting relabeling, sizeout, xsize, eeout, xee, label_suffix.
#[allow(clippy::too_many_arguments)]
pub fn write_formatted_header(
    out: &mut Vec<u8>,
    raw_header: &[u8],
    seq_for_hash: &[u8],
    ordinal_1based: usize,
    size: u64,
    ee: Option<f64>,
    opts: &Options,
    truncate_default: bool,
    force_sizeout: bool,
) {
    let base_label = if truncate_default && !opts.notrunclabels {
        truncate_label(raw_header)
    } else {
        raw_header
    };

    let mut ibuf = itoa::Buffer::new();
    let relabeled = opts.relabel.is_some()
        || opts.relabel_self
        || opts.relabel_md5
        || opts.relabel_sha1;

    if let Some(ref prefix) = opts.relabel {
        out.extend_from_slice(prefix.as_bytes());
        out.extend_from_slice(ibuf.format(ordinal_1based).as_bytes());
        if opts.relabel_keep {
            out.push(b' ');
            out.extend_from_slice(base_label);
        }
    } else if opts.relabel_self {
        out.extend_from_slice(seq_for_hash);
        if opts.relabel_keep {
            out.push(b' ');
            out.extend_from_slice(base_label);
        }
    } else if opts.relabel_md5 {
        let mut norm = Vec::with_capacity(seq_for_hash.len());
        crate::simd::normalize_dna_into(seq_for_hash, &mut norm);
        let digest = Md5::digest(&norm);
        format_hex_lower(&digest, out);
        if opts.relabel_keep {
            out.push(b' ');
            out.extend_from_slice(base_label);
        }
    } else if opts.relabel_sha1 {
        let mut norm = Vec::with_capacity(seq_for_hash.len());
        crate::simd::normalize_dna_into(seq_for_hash, &mut norm);
        let digest = Sha1::digest(&norm);
        format_hex_lower(&digest, out);
        if opts.relabel_keep {
            out.push(b' ');
            out.extend_from_slice(base_label);
        }
    } else {
        let need_strip_size = opts.xsize || opts.sizeout || force_sizeout;
        if need_strip_size && opts.xee {
            let mut tmp = Vec::with_capacity(base_label.len());
            strip_size_from_label(base_label, &mut tmp);
            strip_ee_from_label(&tmp, out);
        } else if need_strip_size {
            strip_size_from_label(base_label, out);
        } else if opts.xee {
            strip_ee_from_label(base_label, out);
        } else {
            out.extend_from_slice(base_label);
        }
    }

    if let Some(ref suf) = opts.label_suffix {
        out.extend_from_slice(suf.as_bytes());
    }

    if (opts.sizeout || force_sizeout) && !opts.xsize {
        if !out.ends_with(b";") {
            out.push(b';');
        }
        out.extend_from_slice(b"size=");
        out.extend_from_slice(ibuf.format(size).as_bytes());
    } else if relabeled && opts.sizeout && !opts.xsize {
        out.extend_from_slice(b";size=");
        out.extend_from_slice(ibuf.format(size).as_bytes());
    }

    if let Some(ee_val) = ee {
        if (opts.eeout || opts.fastq_eeout) && !opts.xee {
            if !out.ends_with(b";") {
                out.push(b';');
            }
            use std::fmt::Write as _;
            let mut s = String::with_capacity(16);
            let _ = write!(&mut s, "ee={:.4}", ee_val);
            out.extend_from_slice(s.as_bytes());
        }
    }
}

/// Write a sequence in FASTA format with line wrapping (`fasta_width == 0` means no wrap).
#[inline]
pub fn write_fasta_seq(out: &mut Vec<u8>, seq: &[u8], fasta_width: usize) {
    if fasta_width == 0 || seq.len() <= fasta_width {
        out.extend_from_slice(seq);
        out.push(b'\n');
    } else {
        for chunk in seq.chunks(fasta_width) {
            out.extend_from_slice(chunk);
            out.push(b'\n');
        }
    }
}

/// Open an output file (or stdout `-`) wrapped in a 1 MiB `BufWriter`.
pub fn open_output(path: &str) -> Result<BufWriter<Box<dyn Write>>, String> {
    if path == "-" {
        Ok(BufWriter::with_capacity(1 << 20, Box::new(io::stdout())))
    } else {
        let f = File::create(path)
            .map_err(|e| format!("Unable to create output file '{}': {}", path, e))?;
        Ok(BufWriter::with_capacity(1 << 20, Box::new(f)))
    }
}

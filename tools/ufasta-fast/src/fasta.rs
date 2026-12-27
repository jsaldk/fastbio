use crate::simd;
use std::ffi::CString;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Deref;
use std::os::raw::{c_char, c_int};

extern "C" {
    fn ufasta_mmap_file(path: *const c_char, out_ptr: *mut *const u8, out_len: *mut usize) -> c_int;
    fn ufasta_munmap_file(ptr: *const u8, len: usize);
    fn ufasta_writev_all(
        fd: c_int,
        ptrs: *const *const u8,
        lens: *const usize,
        count: usize,
    ) -> c_int;
}

pub enum InputBuf {
    Mmap { ptr: *const u8, len: usize },
    Owned(Vec<u8>),
}

unsafe impl Sync for InputBuf {}
unsafe impl Send for InputBuf {}

impl InputBuf {
    pub fn open(path: &str) -> io::Result<Self> {
        if path != "-" && path != "/dev/stdin" {
            if let Ok(cpath) = CString::new(path) {
                let mut ptr: *const u8 = std::ptr::null();
                let mut len: usize = 0;
                let rc = unsafe { ufasta_mmap_file(cpath.as_ptr(), &mut ptr, &mut len) };
                if rc == 0 {
                    return Ok(InputBuf::Mmap { ptr, len });
                }
            }
        }
        Ok(InputBuf::Owned(read_all(path)?))
    }
}

impl Deref for InputBuf {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            InputBuf::Mmap { ptr, len } => {
                if *len == 0 || ptr.is_null() {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            InputBuf::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for InputBuf {
    fn drop(&mut self) {
        if let InputBuf::Mmap { ptr, len } = *self {
            if !ptr.is_null() && len > 0 {
                unsafe { ufasta_munmap_file(ptr, len) };
            }
        }
    }
}

pub fn writev_stdout(ptrs: &[*const u8], lens: &[usize]) -> io::Result<()> {
    if ptrs.is_empty() {
        return Ok(());
    }
    let rc = unsafe { ufasta_writev_all(1, ptrs.as_ptr(), lens.as_ptr(), ptrs.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Partition `data` into up to `n_threads` non-empty byte ranges aligned on FASTA record boundaries.
pub fn split_chunk_boundaries(data: &[u8], n_threads: usize) -> Vec<(usize, usize)> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    let first = find_next_header(data, 0);
    if first >= n {
        return Vec::new();
    }
    if n_threads <= 1 {
        return vec![(first, n)];
    }
    let mut bounds = Vec::with_capacity(n_threads + 1);
    bounds.push(first);
    let rem = n - first;
    for t in 1..n_threads {
        let approx = first + (rem * t) / n_threads;
        let last = *bounds.last().unwrap();
        let search_from = approx.max(last + 1);
        if search_from >= n {
            break;
        }
        let b = find_next_header(data, search_from);
        if b >= n {
            break;
        }
        bounds.push(b);
    }
    bounds.push(n);
    bounds.windows(2).map(|w| (w[0], w[1])).collect()
}

pub const CHUNK_SIZE: usize = 8 * 1024 * 1024;

pub fn open_input(path: &str) -> io::Result<Box<dyn Read>> {
    if path == "-" || path == "/dev/stdin" {
        Ok(Box::new(io::stdin()))
    } else {
        Ok(Box::new(File::open(path)?))
    }
}

pub fn read_all(path: &str) -> io::Result<Vec<u8>> {
    if path == "-" || path == "/dev/stdin" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        Ok(buf)
    } else {
        let mut f = File::open(path)?;
        let cap = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let mut buf = Vec::with_capacity(cap.saturating_add(1));
        f.read_to_end(&mut buf)?;
        Ok(buf)
    }
}

/// Find the byte offset of the next FASTA record start (`>` at start of line)
/// inside `data[pos..]`, returning `data.len()` if none exists.
#[inline]
pub fn find_next_header(data: &[u8], mut pos: usize) -> usize {
    let n = data.len();
    while pos < n {
        if let Some(rel) = simd::find_byte(&data[pos..], b'>') {
            let idx = pos + rel;
            if idx == 0 || data[idx - 1] == b'\n' {
                return idx;
            }
            pos = idx + 1;
        } else {
            return n;
        }
    }
    n
}

/// Record byte spans within an in-memory buffer:
/// - `start`: offset of `>`
/// - `header_end`: offset of `\n` ending header (or `end` if no newline)
/// - `seq_start`: offset right after header `\n` (or `end`)
/// - `end`: exclusive end of record (start of next `>` or `data.len()`)
#[derive(Clone, Copy, Debug)]
pub struct RecordSpan {
    pub start: usize,
    pub header_end: usize,
    pub end: usize,
}

impl RecordSpan {
    #[inline]
    pub fn raw<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.start..self.end]
    }
}

pub fn scan_records(data: &[u8]) -> Vec<RecordSpan> {
    let mut records = Vec::new();
    let n = data.len();
    let mut pos = find_next_header(data, 0);
    while pos < n {
        let start = pos;
        let header_end = match simd::find_byte(&data[start..], b'\n') {
            Some(rel) => start + rel,
            None => n,
        };
        let seq_start = if header_end < n { header_end + 1 } else { n };
        let end = find_next_header(data, seq_start);
        records.push(RecordSpan {
            start,
            header_end,
            end,
        });
        pos = end;
    }
    records
}

/// Streaming callback over FASTA records with minimal memory overhead.
/// Guarantees every record's `header` (without leading `>` or trailing `\n`)
/// and raw `seq` bytes (including embedded newlines) are delivered intact.
pub fn for_each_record<R: Read, F>(mut reader: R, mut on_record: F) -> io::Result<()>
where
    F: FnMut(&[u8], &[u8], u64, u64) -> io::Result<bool>,
{
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut filled = 0usize;
    let mut file_offset = 0u64;
    let mut in_record = false;
    let mut header: Vec<u8> = Vec::with_capacity(256);
    let mut seq: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut seq_start_offset = 0u64;
    let mut need_header_nl = false;
    let mut at_line_start = true;

    loop {
        let nread = reader.read(&mut buf[filled..])?;
        if nread == 0 {
            if in_record {
                let seq_end = file_offset;
                let _ = on_record(&header, &seq, seq_start_offset, seq_end)?;
            }
            break;
        }
        let end = filled + nread;
        let mut pos = 0usize;

        while pos < end {
            if need_header_nl {
                if let Some(rel) = simd::find_byte(&buf[pos..end], b'\n') {
                    header.extend_from_slice(&buf[pos..pos + rel]);
                    pos += rel + 1;
                    file_offset += (rel + 1) as u64;
                    need_header_nl = false;
                    at_line_start = true;
                    seq_start_offset = file_offset;
                } else {
                    header.extend_from_slice(&buf[pos..end]);
                    file_offset += (end - pos) as u64;
                    pos = end;
                }
                continue;
            }

            if at_line_start && buf[pos] == b'>' {
                if in_record {
                    let seq_end = file_offset.saturating_sub(1);
                    let keep = on_record(&header, &seq, seq_start_offset, seq_end)?;
                    if !keep {
                        return Ok(());
                    }
                    header.clear();
                    seq.clear();
                }
                in_record = true;
                pos += 1;
                file_offset += 1;
                need_header_nl = true;
                at_line_start = false;
                continue;
            }

            if !in_record {
                // Skip leading non-header bytes until newline
                if let Some(rel) = simd::find_byte(&buf[pos..end], b'\n') {
                    pos += rel + 1;
                    file_offset += (rel + 1) as u64;
                    at_line_start = true;
                } else {
                    file_offset += (end - pos) as u64;
                    pos = end;
                    at_line_start = false;
                }
                continue;
            }

            // Inside sequence: scan until next `>` at start of line
            let mut scan = pos;
            let mut found_hdr = None;
            while scan < end {
                if let Some(rel) = simd::find_byte(&buf[scan..end], b'>') {
                    let idx = scan + rel;
                    let is_sol = if idx == pos {
                        at_line_start
                    } else {
                        buf[idx - 1] == b'\n'
                    };
                    if is_sol {
                        found_hdr = Some(idx);
                        break;
                    }
                    scan = idx + 1;
                } else {
                    break;
                }
            }

            if let Some(hpos) = found_hdr {
                seq.extend_from_slice(&buf[pos..hpos]);
                file_offset += (hpos - pos) as u64;
                pos = hpos;
                at_line_start = true;
            } else {
                seq.extend_from_slice(&buf[pos..end]);
                at_line_start = buf[end - 1] == b'\n';
                file_offset += (end - pos) as u64;
                pos = end;
            }
        }
        filled = 0;
    }

    Ok(())
}

/// Fast path for `sizes` / `n50` / `stats` that avoids copying sequence bodies.
/// Counts non-newline sequence bytes directly inside the read buffer via SIMD.
pub fn for_each_record_size<R: Read, F>(mut reader: R, mut on_size: F) -> io::Result<()>
where
    F: FnMut(&[u8], u64, u64, u64) -> io::Result<()>,
{
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut file_offset = 0u64;
    let mut in_record = false;
    let mut header: Vec<u8> = Vec::with_capacity(256);
    let mut seq_len: u64 = 0;
    let mut seq_start_offset: u64 = 0;
    let mut need_header_nl = false;
    let mut at_line_start = true;

    loop {
        let nread = reader.read(&mut buf)?;
        if nread == 0 {
            if in_record {
                let end_off = if seq_len == 0 {
                    seq_start_offset
                } else {
                    file_offset
                };
                on_size(&header, seq_len, seq_start_offset, end_off)?;
            }
            break;
        }
        let end = nread;
        let mut pos = 0usize;

        while pos < end {
            if need_header_nl {
                if let Some(rel) = simd::find_byte(&buf[pos..end], b'\n') {
                    header.extend_from_slice(&buf[pos..pos + rel]);
                    pos += rel + 1;
                    file_offset += (rel + 1) as u64;
                    need_header_nl = false;
                    at_line_start = true;
                    seq_start_offset = file_offset;
                } else {
                    header.extend_from_slice(&buf[pos..end]);
                    file_offset += (end - pos) as u64;
                    pos = end;
                }
                continue;
            }

            if at_line_start && buf[pos] == b'>' {
                if in_record {
                    let end_off = file_offset;
                    on_size(&header, seq_len, seq_start_offset, end_off)?;
                    header.clear();
                    seq_len = 0;
                }
                in_record = true;
                pos += 1;
                file_offset += 1;
                need_header_nl = true;
                at_line_start = false;
                continue;
            }

            if !in_record {
                if let Some(rel) = simd::find_byte(&buf[pos..end], b'\n') {
                    pos += rel + 1;
                    file_offset += (rel + 1) as u64;
                    at_line_start = true;
                } else {
                    file_offset += (end - pos) as u64;
                    pos = end;
                    at_line_start = false;
                }
                continue;
            }

            // Find next '>' at start of line
            let mut scan = pos;
            let mut found_hdr = None;
            while scan < end {
                if let Some(rel) = simd::find_byte(&buf[scan..end], b'>') {
                    let idx = scan + rel;
                    let is_sol = if idx == pos {
                        at_line_start
                    } else {
                        buf[idx - 1] == b'\n'
                    };
                    if is_sol {
                        found_hdr = Some(idx);
                        break;
                    }
                    scan = idx + 1;
                } else {
                    break;
                }
            }

            let slice_end = found_hdr.unwrap_or(end);
            let slice = &buf[pos..slice_end];
            let nls = simd::count_byte(slice, b'\n');
            seq_len += (slice.len() as u64).saturating_sub(nls);
            file_offset += (slice_end - pos) as u64;
            if let Some(hpos) = found_hdr {
                pos = hpos;
                at_line_start = true;
            } else {
                at_line_start = buf[end - 1] == b'\n';
                pos = end;
            }
        }
    }

    Ok(())
}

#[cfg(not(feature = "blood-backport"))]
/// Append decimal representation of `v` directly to `out` without fmt overhead.
#[inline]
pub fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut i = 20usize;
    while v > 0 {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&tmp[i..]);
}

#[cfg(feature = "blood-backport")]
// Adapted from Anomaly Blood 0.0.24 std.swar_pack_8 (MIT, see BLOOD-LICENSE.txt).
// First split into two 4-digit halves. Parallel constant divisions by 100
// and 10 expand them into 4 pairs and finally 8 separate ASCII bytes.
#[inline]
fn decimal_block(x: u32) -> u64 {
    debug_assert!(x < 100_000_000);
    let halves = u64::from(x / 10_000) | (u64::from(x % 10_000) << 32);
    let hundreds = ((halves * 5243) >> 19) & 0x007f_0000_007f;
    let pairs = (halves << 16) - hundreds * ((100 << 16) - 1);
    let tens = ((pairs * 103) >> 10) & 0x000f_000f_000f_000f;
    (pairs << 8) - tens * ((10 << 8) - 1) + 0x3030_3030_3030_3030
}

#[cfg(feature = "blood-backport")]
#[inline]
fn decimal_head(out: &mut Vec<u8>, v: u64) {
    if v < 10 {
        out.push(b'0' + v as u8);
    } else if v < 100 {
        let x = v as u8;
        out.extend_from_slice(&[b'0' + x / 10, b'0' + x % 10]);
    } else {
        let x = v as u32;
        // The bit length predicts the decimal length to within one digit.
        const POW: [u32; 9] = [
            1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000,
        ];
        let k = (((32 - x.leading_zeros()) * 1233) >> 12) as usize;
        let skip = 8 - (k + usize::from(x >= POW[k]));
        let packed = decimal_block(x) >> (skip * 8);
        out.extend_from_slice(&packed.to_le_bytes());
        out.truncate(out.len() - skip);
    }
}

#[cfg(feature = "blood-backport")]
/// Append the decimal digits of an unsigned integer, with no leading zeros.
#[inline]
pub fn push_u64(out: &mut Vec<u8>, v: u64) {
    if v < 100_000_000 {
        decimal_head(out, v);
    } else {
        let hi = v / 100_000_000;
        if hi >= 100_000_000 {
            decimal_head(out, hi / 100_000_000);
            out.extend_from_slice(&decimal_block((hi % 100_000_000) as u32).to_le_bytes());
        } else {
            decimal_head(out, hi);
        }
        out.extend_from_slice(&decimal_block((v % 100_000_000) as u32).to_le_bytes());
    }
}

#[test]
fn push_u64_preserves_prefix_and_matches_display() {
    fn check(x: u64) {
        let mut bytes = vec![b'#'];
        push_u64(&mut bytes, x);
        assert_eq!(bytes, format!("#{x}").as_bytes());
    }
    for p in (0..20).map(|k| 10u64.pow(k)).chain((0..64).map(|k| 1u64 << k)) {
        for x in [p - 1, p, p + 1] {
            check(x);
        }
    }
    check(u64::MAX);
    let mut x = 1u64;
    for _ in 0..10_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        check(x);
    }
}

/// Extract header name (bytes up to first space/tab/CR) from a header slice without leading `>`.
#[inline]
pub fn header_first_word(header: &[u8]) -> &[u8] {
    let mut i = 0;
    while i < header.len() {
        let c = header[i];
        if c == b' ' || c == b'\t' || c == b'\r' {
            break;
        }
        i += 1;
    }
    &header[..i]
}

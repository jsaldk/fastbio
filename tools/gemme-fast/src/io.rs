//! Fast I/O for FASTA MSAs, JET `.res` trace files, mutation lists, and R-compatible `write.table` outputs.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::engine::{ColumnStats, CpuSimd, LocalStats, BATCH_ROWS};
use crate::tables::{aa_to_idx, AA, AA_PARSE_LUT, GAP_IDX, WS_IDX};

/// Parsed MSA in flat row-major layout (`n_seqs * npos` bytes, values `0..=19` for AA, `20` for gap).
pub struct Alignment {
    pub prot: String,
    pub n_seqs: usize,
    pub npos: usize,
    /// Flat row-major matrix of length `n_seqs * npos`.
    pub data: Vec<u8>,
    /// Query sequence indices (first sequence, length `npos`).
    pub wt: Vec<u8>,
}

/// Extract protein name from first FASTA header using the exact regex `[^A-Z0-9a-z]` split in `gemmeAnal.py`.
pub fn extract_prot_name(header: &str) -> String {
    let h = header.strip_prefix('>').unwrap_or(header);
    let end = h
        .bytes()
        .position(|b| !b.is_ascii_alphanumeric())
        .unwrap_or(h.len());
    h[..end].to_string()
}

/// Biased 16-entry LUTs for register-only `vpshufb` AA decoding (`val.wrapping_sub(GAP_IDX)`).
/// Indices `0..16` correspond to `'a'..'p'`, and `16..31` correspond to `'q'..'z'` plus non-letters.
#[cfg(target_arch = "x86_64")]
const SIMD_T0_BIAS: [u8; 16] = [
    0u8.wrapping_sub(GAP_IDX),  // a -> 0
    0,                          // b -> 20
    1u8.wrapping_sub(GAP_IDX),  // c -> 1
    2u8.wrapping_sub(GAP_IDX),  // d -> 2
    3u8.wrapping_sub(GAP_IDX),  // e -> 3
    4u8.wrapping_sub(GAP_IDX),  // f -> 4
    5u8.wrapping_sub(GAP_IDX),  // g -> 5
    6u8.wrapping_sub(GAP_IDX),  // h -> 6
    7u8.wrapping_sub(GAP_IDX),  // i -> 7
    0,                          // j -> 20
    8u8.wrapping_sub(GAP_IDX),  // k -> 8
    9u8.wrapping_sub(GAP_IDX),  // l -> 9
    10u8.wrapping_sub(GAP_IDX), // m -> 10
    11u8.wrapping_sub(GAP_IDX), // n -> 11
    0,                          // o -> 20
    12u8.wrapping_sub(GAP_IDX), // p -> 12
];

#[cfg(target_arch = "x86_64")]
const SIMD_T1_BIAS: [u8; 16] = [
    13u8.wrapping_sub(GAP_IDX), // q -> 13
    14u8.wrapping_sub(GAP_IDX), // r -> 14
    15u8.wrapping_sub(GAP_IDX), // s -> 15
    16u8.wrapping_sub(GAP_IDX), // t -> 16
    0,                          // u -> 20
    17u8.wrapping_sub(GAP_IDX), // v -> 17
    18u8.wrapping_sub(GAP_IDX), // w -> 18
    0,                          // x -> 20
    19u8.wrapping_sub(GAP_IDX), // y -> 19
    0,                          // z -> 20
    0, 0, 0, 0, 0, 0,           // 26..31 -> 20
];

/// Decode a contiguous run of printable ASCII (`0x21..=0x7F`) bytes from `src` into `dst` using AVX2.
/// Returns the number of bytes decoded (always a multiple of 32); stops before any byte `<= 0x20`
/// (including all ASCII whitespace) or `>= 0x80` so the caller finishes with the exact `AA_PARSE_LUT`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_ascii_run_avx2(src: *const u8, dst: *mut u8, len: usize) -> usize {
    use std::arch::x86_64::*;

    let t0_128 = _mm_loadu_si128(SIMD_T0_BIAS.as_ptr() as *const __m128i);
    let t1_128 = _mm_loadu_si128(SIMD_T1_BIAS.as_ptr() as *const __m128i);
    let t0 = _mm256_broadcastsi128_si256(t0_128);
    let t1 = _mm256_broadcastsi128_si256(t1_128);
    let v_space = _mm256_set1_epi8(0x20);
    let v_bit5 = _mm256_set1_epi8(0x20);
    let v_a = _mm256_set1_epi8(b'a' as i8);
    let v_15 = _mm256_set1_epi8(15);
    let v_16 = _mm256_set1_epi8(16);
    let v_gap = _mm256_set1_epi8(GAP_IDX as i8);

    let mut k = 0usize;
    while k + 32 <= len {
        let v = _mm256_loadu_si256(src.add(k) as *const __m256i);
        // Signed > 0x20 holds iff byte is in 0x21..=0x7F (excludes all ASCII whitespace and >=0x80).
        let printable = _mm256_cmpgt_epi8(v, v_space);
        if _mm256_movemask_epi8(printable) != -1i32 {
            break;
        }
        let lo = _mm256_or_si256(v, v_bit5);
        let off = _mm256_sub_epi8(lo, v_a);
        let hi_mask = _mm256_cmpgt_epi8(off, v_15);
        let idx0 = _mm256_or_si256(off, hi_mask);
        let idx1 = _mm256_sub_epi8(off, v_16);
        let r0 = _mm256_shuffle_epi8(t0, idx0);
        let r1 = _mm256_shuffle_epi8(t1, idx1);
        let res = _mm256_add_epi8(_mm256_or_si256(r0, r1), v_gap);
        _mm256_storeu_si256(dst.add(k) as *mut __m256i, res);
        k += 32;
    }
    if k + 16 <= len {
        let v = _mm_loadu_si128(src.add(k) as *const __m128i);
        let v_sp128 = _mm_set1_epi8(0x20);
        if _mm_movemask_epi8(_mm_cmpgt_epi8(v, v_sp128)) == 0xFFFF {
            let lo = _mm_or_si128(v, v_sp128);
            let off = _mm_sub_epi8(lo, _mm_set1_epi8(b'a' as i8));
            let hi_mask = _mm_cmpgt_epi8(off, _mm_set1_epi8(15));
            let idx0 = _mm_or_si128(off, hi_mask);
            let idx1 = _mm_sub_epi8(off, _mm_set1_epi8(16));
            let r0 = _mm_shuffle_epi8(t0_128, idx0);
            let r1 = _mm_shuffle_epi8(t1_128, idx1);
            let res = _mm_add_epi8(_mm_or_si128(r0, r1), _mm_set1_epi8(GAP_IDX as i8));
            _mm_storeu_si128(dst.add(k) as *mut __m128i, res);
            k += 16;
        }
    }
    k
}

/// AVX-512BW 64-byte/step variant of `decode_ascii_run_avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn decode_ascii_run_avx512(src: *const u8, dst: *mut u8, len: usize) -> usize {
    use std::arch::x86_64::*;

    let t0_128 = _mm_loadu_si128(SIMD_T0_BIAS.as_ptr() as *const __m128i);
    let t1_128 = _mm_loadu_si128(SIMD_T1_BIAS.as_ptr() as *const __m128i);
    let t0 = _mm512_broadcast_i32x4(t0_128);
    let t1 = _mm512_broadcast_i32x4(t1_128);
    let v_space = _mm512_set1_epi8(0x20);
    let v_bit5 = _mm512_set1_epi8(0x20);
    let v_a = _mm512_set1_epi8(b'a' as i8);
    let v_15 = _mm512_set1_epi8(15);
    let v_16 = _mm512_set1_epi8(16);
    let v_gap = _mm512_set1_epi8(GAP_IDX as i8);

    let mut k = 0usize;
    while k + 64 <= len {
        let v = _mm512_loadu_si512(src.add(k) as *const _);
        if _mm512_cmpgt_epi8_mask(v, v_space) != u64::MAX {
            break;
        }
        let lo = _mm512_or_si512(v, v_bit5);
        let off = _mm512_sub_epi8(lo, v_a);
        let hi_mask = _mm512_cmpgt_epi8_mask(off, v_15);
        let r0 = _mm512_maskz_shuffle_epi8(!hi_mask, t0, off);
        let r1 = _mm512_maskz_shuffle_epi8(hi_mask, t1, _mm512_sub_epi8(off, v_16));
        let res = _mm512_add_epi8(_mm512_or_si512(r0, r1), v_gap);
        _mm512_storeu_si512(dst.add(k) as *mut _, res);
        k += 64;
    }
    if k + 32 <= len {
        k += decode_ascii_run_avx2(src.add(k), dst.add(k), len - k);
    }
    k
}

/// Decode one sequence line segment (up to `\n` or end of `seg`) into `dst`, returning
/// `(written, consumed, hit_nl)`. Exact parity with byte-by-byte `AA_PARSE_LUT`.
#[inline]
fn decode_seq_segment(seg: &[u8], dst: &mut Vec<u8>, simd: CpuSimd) -> (usize, usize, bool) {
    let old_len = dst.len();
    dst.reserve(seg.len());
    let mut written = 0usize;
    let mut k = 0usize;
    let mut consumed = seg.len();
    let mut hit_nl = false;

    unsafe {
        let src_ptr = seg.as_ptr();
        let dst_ptr = dst.as_mut_ptr().add(old_len);

        #[cfg(target_arch = "x86_64")]
        match simd {
            CpuSimd::Avx512 => {
                if seg.len() >= 64 {
                    let n = decode_ascii_run_avx512(src_ptr, dst_ptr, seg.len());
                    k = n;
                    written = n;
                } else if seg.len() >= 32 {
                    let n = decode_ascii_run_avx2(src_ptr, dst_ptr, seg.len());
                    k = n;
                    written = n;
                }
            }
            CpuSimd::Avx2 => {
                if seg.len() >= 16 {
                    let n = decode_ascii_run_avx2(src_ptr, dst_ptr, seg.len());
                    k = n;
                    written = n;
                }
            }
            CpuSimd::Scalar => {}
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = simd;

        while k < seg.len() {
            let b = *src_ptr.add(k);
            let v = *AA_PARSE_LUT.get_unchecked(b as usize);
            if v != WS_IDX {
                *dst_ptr.add(written) = v;
                written += 1;
            } else if b == b'\n' {
                consumed = k + 1;
                hit_nl = true;
                break;
            }
            k += 1;
        }
        dst.set_len(old_len + written);
    }

    (written, consumed, hit_nl)
}

/// `Read::read` retrying `EINTR` so signals never prematurely abort streaming reads.
#[inline]
fn read_retry(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match file.read(buf) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// `FileExt::read_at` retrying `EINTR`.
#[cfg(unix)]
#[inline]
fn read_at_retry(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    loop {
        match file.read_at(buf, offset) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// Find the first `b'\n'` in `buf` (returns offset relative to `buf`).
#[inline]
fn find_newline(buf: &[u8]) -> Option<usize> {
    buf.iter().position(|&b| b == b'\n')
}

/// Read FASTA MSA matching `seqinr::read.alignment(aliFile, format="fasta")` + `ali[!ali %in% aa] = "-"`.
/// Uses a streaming 1 MiB raw byte buffer and SIMD-accelerated 256-byte LUT with no UTF-8 validation overhead.
pub fn read_fasta_alignment(path: &Path) -> Result<Alignment, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open alignment {}: {}", path.display(), e))?;
    let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let simd = CpuSimd::detect();

    let mut prot = String::new();
    let mut data: Vec<u8> = Vec::with_capacity(file_len.max(1 << 16));
    let mut header_buf: Vec<u8> = Vec::with_capacity(256);
    let mut in_header = false;
    let mut line_start = true;
    let mut started = false;
    let mut n_seqs = 0usize;
    let mut npos = 0usize;
    let mut cur_len = 0usize;

    let finalize_header = |hdr: &[u8], prot: &mut String, started: &mut bool| {
        if !*started {
            let s = String::from_utf8_lossy(hdr);
            *prot = extract_prot_name(s.trim());
            *started = true;
        }
    };

    loop {
        let buf = reader
            .fill_buf()
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        if buf.is_empty() {
            break;
        }
        let buf_len = buf.len();
        let mut idx = 0usize;

        while idx < buf_len {
            if in_header {
                if let Some(rel) = find_newline(&buf[idx..]) {
                    if !started {
                        header_buf.extend_from_slice(&buf[idx..idx + rel]);
                        finalize_header(&header_buf, &mut prot, &mut started);
                        header_buf.clear();
                    }
                    in_header = false;
                    line_start = true;
                    idx += rel + 1;
                } else {
                    if !started {
                        header_buf.extend_from_slice(&buf[idx..]);
                    }
                    idx = buf_len;
                }
                continue;
            }

            if line_start {
                let b = buf[idx];
                if b == b'>' {
                    if started {
                        if n_seqs == 1 {
                            npos = cur_len;
                        } else if cur_len != npos {
                            return Err(format!(
                                "inconsistent alignment length at sequence {}: expected {}, got {}",
                                n_seqs, npos, cur_len
                            ));
                        }
                    }
                    n_seqs += 1;
                    cur_len = 0;
                    in_header = true;
                    line_start = false;
                    idx += 1;
                    continue;
                }
                if b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' {
                    idx += 1;
                    continue;
                }
                if !started {
                    return Err(format!(
                        "bad FASTA format in {}: missing '>' header",
                        path.display()
                    ));
                }
                line_start = false;
            }

            let (written, consumed, hit_nl) = decode_seq_segment(&buf[idx..], &mut data, simd);
            cur_len += written;
            idx += consumed;
            if hit_nl {
                line_start = true;
            }
        }

        reader.consume(buf_len);
    }

    if in_header && !started {
        finalize_header(&header_buf, &mut prot, &mut started);
    }

    if !started || n_seqs == 0 {
        return Err(format!("empty FASTA alignment: {}", path.display()));
    }
    if n_seqs == 1 {
        npos = cur_len;
    } else if cur_len != npos {
        return Err(format!(
            "inconsistent alignment length at final sequence {}: expected {}, got {}",
            n_seqs, npos, cur_len
        ));
    }
    if npos == 0 {
        return Err(format!("zero-length sequences in {}", path.display()));
    }

    let wt = data[..npos].to_vec();
    for (i, &c) in wt.iter().enumerate() {
        if c == GAP_IDX {
            return Err(format!(
                "query sequence (first record) contains gap/non-standard AA at 1-based position {}",
                i + 1
            ));
        }
    }

    Ok(Alignment {
        prot,
        n_seqs,
        npos,
        data,
        wt,
    })
}

/// Handle returned by [`open_fasta_query`] after parsing ONLY the first (query) FASTA record.
/// Holds the single already-opened `File` descriptor so neither regular files nor FIFOs/pipes are
/// ever reopened.
pub struct FastaStreamHandle {
    path: PathBuf,
    file: File,
    is_regular: bool,
    file_len: u64,
    /// Exact byte offset where record #2's `>` begins (or `file_len` if single-record).
    rest_offset: u64,
    /// Unconsumed bytes already read past `rest_offset` (starting at `>` of record #2, or empty).
    leftover: Vec<u8>,
    /// True if record #2's `>` was encountered while reading record #1.
    has_more: bool,
    pub prot: String,
    pub wt: Vec<u8>,
}

/// Open a FASTA MSA once and parse ONLY the first (query) sequence, validating header, length, and
/// absence of gaps identically to [`read_fasta_alignment`].
pub fn open_fasta_query(path: &Path) -> Result<FastaStreamHandle, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open alignment {}: {}", path.display(), e))?;
    let meta = file.metadata().ok();
    let is_regular = meta.as_ref().map(|m| m.is_file()).unwrap_or(false);
    let file_len = if is_regular {
        meta.as_ref().map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };
    let simd = CpuSimd::detect();

    let mut prot = String::new();
    let mut wt: Vec<u8> = Vec::with_capacity(512);
    let mut header_buf: Vec<u8> = Vec::with_capacity(256);
    let mut in_header = false;
    let mut line_start = true;
    let mut started = false;
    let mut got_first_header = false;

    let mut raw = vec![0u8; 64 * 1024];
    let mut file_pos = 0u64;
    let mut rest_offset = 0u64;
    let mut leftover = Vec::new();
    let mut has_more = false;

    let finalize_header = |hdr: &[u8], prot: &mut String, started: &mut bool| {
        if !*started {
            let s = String::from_utf8_lossy(hdr);
            *prot = extract_prot_name(s.trim());
            *started = true;
        }
    };

    'outer: loop {
        let n = read_retry(&mut file, &mut raw)
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        if n == 0 {
            break;
        }
        let buf = &raw[..n];
        let mut idx = 0usize;

        while idx < n {
            if in_header {
                if let Some(rel) = find_newline(&buf[idx..]) {
                    header_buf.extend_from_slice(&buf[idx..idx + rel]);
                    finalize_header(&header_buf, &mut prot, &mut started);
                    header_buf.clear();
                    in_header = false;
                    line_start = true;
                    idx += rel + 1;
                } else {
                    header_buf.extend_from_slice(&buf[idx..]);
                    idx = n;
                }
                continue;
            }

            if line_start {
                let b = buf[idx];
                if b == b'>' {
                    if got_first_header {
                        // Start of record #2: stop reading and keep leftover starting at '>'.
                        rest_offset = file_pos + idx as u64;
                        leftover.extend_from_slice(&buf[idx..]);
                        has_more = true;
                        break 'outer;
                    }
                    got_first_header = true;
                    in_header = true;
                    line_start = false;
                    idx += 1;
                    continue;
                }
                if b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' {
                    idx += 1;
                    continue;
                }
                if !got_first_header {
                    return Err(format!(
                        "bad FASTA format in {}: missing '>' header",
                        path.display()
                    ));
                }
                line_start = false;
            }

            let (_written, consumed, hit_nl) = decode_seq_segment(&buf[idx..], &mut wt, simd);
            idx += consumed;
            if hit_nl {
                line_start = true;
            }
        }

        file_pos += n as u64;
    }

    if in_header && !started {
        finalize_header(&header_buf, &mut prot, &mut started);
    }

    if !started || !got_first_header {
        return Err(format!("empty FASTA alignment: {}", path.display()));
    }
    if wt.is_empty() {
        return Err(format!("zero-length sequences in {}", path.display()));
    }
    for (i, &c) in wt.iter().enumerate() {
        if c == GAP_IDX {
            return Err(format!(
                "query sequence (first record) contains gap/non-standard AA at 1-based position {}",
                i + 1
            ));
        }
    }
    if !has_more {
        if is_regular && file_pos < file_len {
            return Err(format!(
                "unexpected EOF reading {} at offset {} (expected length {})",
                path.display(),
                file_pos,
                file_len
            ));
        }
        rest_offset = file_pos;
    }

    Ok(FastaStreamHandle {
        path: path.to_path_buf(),
        file,
        is_regular,
        file_len,
        rest_offset,
        leftover,
        has_more,
        prot,
        wt,
    })
}

/// Incremental FASTA homolog parser that decodes up to `BATCH_ROWS = 16` sequences into a tiny
/// L1-resident padded batch buffer and feeds [`LocalStats::process_row_ptrs`] in column-major
/// tiles, never materializing the full alignment matrix.
struct StreamingChunkParser<'a> {
    path: &'a Path,
    query: &'a [u8],
    t2: &'a [f64],
    inv_npos: f64,
    simd: CpuSimd,
    /// Stride between rows in `batch_buf` (odd multiple of 64 bytes to avoid 4K/512B set aliasing).
    row_stride: usize,
    batch_buf: Vec<u8>,
    batch_count: usize,
    seq_buf: Vec<u8>,
    in_header: bool,
    line_start: bool,
    in_record: bool,
    local: LocalStats,
}

impl<'a> StreamingChunkParser<'a> {
    fn new(path: &'a Path, query: &'a [u8], t2: &'a [f64], simd: CpuSimd) -> Self {
        let npos = query.len();
        let mut row_stride = (npos + 63) & !63;
        if row_stride == 0 || (row_stride & 64) == 0 {
            row_stride += 64;
        }
        Self {
            path,
            query,
            t2,
            inv_npos: 1.0 / (npos as f64),
            simd,
            row_stride,
            batch_buf: vec![0u8; BATCH_ROWS * row_stride],
            batch_count: 0,
            seq_buf: Vec::with_capacity(npos + 64),
            in_header: false,
            line_start: true,
            in_record: false,
            local: LocalStats::new(npos),
        }
    }

    #[inline]
    fn flush_batch(&mut self) {
        if self.batch_count == 0 {
            return;
        }
        let mut ptrs = [std::ptr::null::<u8>(); BATCH_ROWS];
        let base = self.batch_buf.as_ptr();
        for k in 0..self.batch_count {
            ptrs[k] = unsafe { base.add(k * self.row_stride) };
        }
        unsafe {
            self.local.process_row_ptrs(
                &ptrs[..self.batch_count],
                self.query,
                self.t2,
                self.inv_npos,
                self.simd,
            );
        }
        self.batch_count = 0;
    }

    #[inline]
    fn flush_record(&mut self) -> Result<(), String> {
        let npos = self.query.len();
        if self.seq_buf.len() != npos {
            return Err(format!(
                "inconsistent alignment length in {}: expected {}, got {}",
                self.path.display(),
                npos,
                self.seq_buf.len()
            ));
        }
        let off = self.batch_count * self.row_stride;
        self.batch_buf[off..off + npos].copy_from_slice(&self.seq_buf);
        self.seq_buf.clear();
        self.batch_count += 1;
        if self.batch_count == BATCH_ROWS {
            self.flush_batch();
        }
        Ok(())
    }

    fn feed(&mut self, buf: &[u8]) -> Result<(), String> {
        let buf_len = buf.len();
        let npos = self.query.len();
        let mut idx = 0usize;

        while idx < buf_len {
            if self.in_header {
                if let Some(rel) = find_newline(&buf[idx..]) {
                    self.in_header = false;
                    self.line_start = true;
                    idx += rel + 1;
                } else {
                    break;
                }
                continue;
            }

            if self.line_start {
                let b = buf[idx];
                if b == b'>' {
                    if self.in_record {
                        self.flush_record()?;
                    }
                    self.in_record = true;
                    self.in_header = true;
                    self.line_start = false;
                    idx += 1;
                    continue;
                }
                if b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' {
                    idx += 1;
                    continue;
                }
                if !self.in_record {
                    return Err(format!(
                        "bad FASTA format in {}: unexpected sequence bytes outside record",
                        self.path.display()
                    ));
                }
                self.line_start = false;
            }

            // Fast path for unwrapped single-line records immediately followed by the next `>`
            // header: decode directly into the current slot of `batch_buf` (zero extra copy!).
            if self.seq_buf.is_empty()
                && idx + npos + 1 < buf_len
                && buf[idx + npos] == b'\n'
                && buf[idx + npos + 1] == b'>'
            {
                let line = &buf[idx..idx + npos];
                let off = self.batch_count * self.row_stride;
                let mut written = 0usize;
                let mut k = 0usize;
                let mut hit_ws = false;
                unsafe {
                    let src_ptr = line.as_ptr();
                    let dst_ptr = self.batch_buf.as_mut_ptr().add(off);
                    #[cfg(target_arch = "x86_64")]
                    match self.simd {
                        CpuSimd::Avx512 => {
                            if npos >= 64 {
                                let n = decode_ascii_run_avx512(src_ptr, dst_ptr, npos);
                                k = n;
                                written = n;
                            } else if npos >= 16 {
                                let n = decode_ascii_run_avx2(src_ptr, dst_ptr, npos);
                                k = n;
                                written = n;
                            }
                        }
                        CpuSimd::Avx2 => {
                            if npos >= 16 {
                                let n = decode_ascii_run_avx2(src_ptr, dst_ptr, npos);
                                k = n;
                                written = n;
                            }
                        }
                        CpuSimd::Scalar => {}
                    }
                    while k < npos {
                        let b = *src_ptr.add(k);
                        let v = *AA_PARSE_LUT.get_unchecked(b as usize);
                        if v != WS_IDX {
                            *dst_ptr.add(written) = v;
                            written += 1;
                        } else {
                            hit_ws = true;
                            break;
                        }
                        k += 1;
                    }
                }
                if !hit_ws && written == npos {
                    self.batch_count += 1;
                    if self.batch_count == BATCH_ROWS {
                        self.flush_batch();
                    }
                    self.in_record = true;
                    self.in_header = true;
                    self.line_start = false;
                    idx += npos + 2;
                    continue;
                }
                // Whitespace inside the line: fall through to general line decoder.
            }

            let max_scan = (npos + 64).saturating_sub(self.seq_buf.len()).max(1);
            let seg_end = (idx + max_scan).min(buf_len);
            let (_written, consumed, hit_nl) =
                decode_seq_segment(&buf[idx..seg_end], &mut self.seq_buf, self.simd);
            if self.seq_buf.len() > npos {
                return Err(format!(
                    "inconsistent alignment length in {}: expected {}, got >{}",
                    self.path.display(),
                    npos,
                    npos
                ));
            }
            idx += consumed;
            if hit_nl {
                self.line_start = true;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<LocalStats, String> {
        if self.in_record {
            self.flush_record()?;
        }
        self.flush_batch();
        Ok(self.local)
    }
}

/// Find the exact byte offset of the first FASTA record header `>` at `line_start` whose offset
/// is strictly after a newline at or after `start_pos.saturating_sub(1)`, bounded by `file_len`.
/// Returns `Ok(file_len)` if no such record exists before `file_len`, and fails closed if `read_at`
/// hits premature EOF before `file_len`.
#[cfg(unix)]
fn find_next_record_boundary(
    file: &File,
    path: &Path,
    start_pos: u64,
    file_len: u64,
) -> Result<u64, String> {
    if start_pos >= file_len {
        return Ok(file_len);
    }
    let mut cursor = start_pos.saturating_sub(1);
    let mut buf = [0u8; 64 * 1024];
    let mut seen_nl = false;
    let mut line_start = false;

    while cursor < file_len {
        let want = ((file_len - cursor) as usize).min(buf.len());
        let n = read_at_retry(file, &mut buf[..want], cursor)
            .map_err(|e| format!("I/O error scanning {}: {}", path.display(), e))?;
        if n == 0 {
            return Err(format!(
                "unexpected EOF scanning {} at offset {} (expected length {})",
                path.display(),
                cursor,
                file_len
            ));
        }
        let mut idx = 0usize;
        while idx < n {
            if !seen_nl {
                if let Some(rel) = find_newline(&buf[idx..n]) {
                    seen_nl = true;
                    line_start = true;
                    idx += rel + 1;
                } else {
                    break;
                }
            } else if line_start {
                let b = buf[idx];
                if b == b'>' {
                    return Ok(cursor + idx as u64);
                }
                if b == b'\n' || b == b'\r' || b == b' ' || b == b'\t' {
                    idx += 1;
                } else {
                    line_start = false;
                    idx += 1;
                }
            } else if let Some(rel) = find_newline(&buf[idx..n]) {
                line_start = true;
                idx += rel + 1;
            } else {
                break;
            }
        }
        cursor += n as u64;
    }

    Ok(file_len)
}

#[cfg(unix)]
fn process_file_range(
    file: &File,
    path: &Path,
    start: u64,
    end: u64,
    query: &[u8],
    t2: &[f64],
    simd: CpuSimd,
) -> Result<LocalStats, String> {
    let mut parser = StreamingChunkParser::new(path, query, t2, simd);
    let mut buf = vec![0u8; 256 * 1024];
    let mut cursor = start;
    while cursor < end {
        let want = ((end - cursor) as usize).min(buf.len());
        let n = read_at_retry(file, &mut buf[..want], cursor)
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        if n == 0 {
            return Err(format!(
                "unexpected EOF reading {} at offset {} (expected chunk end {})",
                path.display(),
                cursor,
                end
            ));
        }
        parser.feed(&buf[..n])?;
        cursor += n as u64;
    }
    parser.finish()
}

/// Fused streaming CPU FASTA parser + column statistics.
///
/// Never materializes the `n_seqs x npos` alignment matrix:
/// - On regular files with `num_threads > 1` and `>= 256 KiB` remaining, partitions records cleanly
///   on `>` boundaries and runs `pread`-backed `256 KiB` bounded-buffer workers in parallel.
/// - On pipes/FIFOs/non-seekable inputs or single-thread runs, streams directly from the already
///   opened handle without reopening.
///
/// Returns `(n_seqs, ColumnStats)` bit-identical to `read_fasta_alignment` + `column_stats_cpu`.
pub fn stream_fasta_column_stats_cpu(
    mut handle: FastaStreamHandle,
    t2: &[f64],
    num_threads: usize,
    simd: CpuSimd,
) -> Result<(usize, ColumnStats), String> {
    let npos = handle.wt.len();
    if t2.len() != npos {
        return Err(format!(
            "trace length ({}) does not match alignment width ({})",
            t2.len(),
            npos
        ));
    }

    let mut st = ColumnStats::zeroed(npos);
    st.n_cons = 1;
    st.n_very_cons = 1;
    for (j, &b) in handle.wt.iter().enumerate() {
        let sym = b as usize;
        st.occ_all[j][sym] += 1;
        st.occ_cons[j][sym] += 1;
        st.occ_very_cons[j][sym] += 1;
    }

    let mut total_seqs = 1usize;

    if handle.has_more {
        let threads = num_threads.max(1);
        let remaining = handle.file_len.saturating_sub(handle.rest_offset);

        #[cfg(unix)]
        let use_parallel = handle.is_regular && threads > 1 && remaining >= (256 * 1024);
        #[cfg(not(unix))]
        let use_parallel = false;

        if use_parallel {
            #[cfg(unix)]
            {
                let max_chunks = ((remaining / (128 * 1024)) as usize).max(1);
                let n_chunks = threads.min(max_chunks);
                let mut bounds = Vec::with_capacity(n_chunks + 1);
                bounds.push(handle.rest_offset);
                for k in 1..n_chunks {
                    let target = handle.rest_offset + (remaining * k as u64) / (n_chunks as u64);
                    let prev = *bounds.last().unwrap();
                    let next = if target <= prev {
                        prev
                    } else {
                        find_next_record_boundary(&handle.file, &handle.path, target, handle.file_len)?
                    };
                    if next > prev && next < handle.file_len {
                        bounds.push(next);
                    }
                }
                if *bounds.last().unwrap() < handle.file_len {
                    bounds.push(handle.file_len);
                }

                let ranges: Vec<(u64, u64)> = bounds
                    .windows(2)
                    .filter(|w| w[1] > w[0])
                    .map(|w| (w[0], w[1]))
                    .collect();

                let file_ref = &handle.file;
                let path_ref = &handle.path;
                let query_ref = &handle.wt;

                let results: Vec<Result<LocalStats, String>> = thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(ranges.len());
                    for (start, end) in ranges {
                        handles.push(sc.spawn(move || {
                            process_file_range(file_ref, path_ref, start, end, query_ref, t2, simd)
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

                for res in results {
                    let mut local = res?;
                    total_seqs += local.n_seqs;
                    local.merge_into(&mut st, &handle.wt);
                }
            }
        } else {
            // Single-thread or non-seekable (FIFO/pipe): stream directly from the already-opened handle.
            let mut parser = StreamingChunkParser::new(&handle.path, &handle.wt, t2, simd);
            let mut cursor = handle.rest_offset;
            if !handle.leftover.is_empty() {
                parser.feed(&handle.leftover)?;
                cursor += handle.leftover.len() as u64;
                handle.leftover.clear();
            }
            let mut buf = vec![0u8; 256 * 1024];
            loop {
                let n = read_retry(&mut handle.file, &mut buf)
                    .map_err(|e| format!("I/O error reading {}: {}", handle.path.display(), e))?;
                if n == 0 {
                    break;
                }
                parser.feed(&buf[..n])?;
                cursor += n as u64;
            }
            if handle.is_regular && cursor < handle.file_len {
                return Err(format!(
                    "unexpected EOF reading {} at offset {} (expected length {})",
                    handle.path.display(),
                    cursor,
                    handle.file_len
                ));
            }
            let mut local = parser.finish()?;
            total_seqs += local.n_seqs;
            local.merge_into(&mut st, &handle.wt);
        }
    }

    for (j, &b) in handle.wt.iter().enumerate() {
        let wt_aa = b as usize;
        for a in 0..20 {
            st.cnt[j][a] = st.occ_all[j][a] - u32::from(a == wt_aa);
        }
    }

    Ok((total_seqs, st))
}

/// Read JET trace values from `<prot>_jet.res`.
/// Matches `computePred.R` lines 43-44: uses `traceMax` column if present, else `trace`.
pub fn read_jet_trace(path: &Path) -> Result<Vec<f64>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open JET file {}: {}", path.display(), e))?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let header_line = lines
        .next()
        .ok_or_else(|| format!("empty JET file: {}", path.display()))?
        .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;

    let cols: Vec<&str> = header_line.split_whitespace().collect();
    let col_idx = cols
        .iter()
        .position(|&c| c == "traceMax")
        .or_else(|| cols.iter().position(|&c| c == "trace"))
        .ok_or_else(|| {
            format!(
                "neither 'traceMax' nor 'trace' column found in JET header of {}",
                path.display()
            )
        })?;

    let mut trace = Vec::new();
    for (lineno, line_res) in lines.enumerate() {
        let line = line_res
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if col_idx >= fields.len() {
            return Err(format!(
                "line {} in {} has only {} columns (need index {})",
                lineno + 2,
                path.display(),
                fields.len(),
                col_idx
            ));
        }
        let val: f64 = fields[col_idx].parse().map_err(|e| {
            format!(
                "failed to parse float '{}' at line {} in {}: {}",
                fields[col_idx],
                lineno + 2,
                path.display(),
                e
            )
        })?;
        trace.push(val);
    }

    Ok(trace)
}

/// Parsed mutation entry from `-m <mutFile>`.
#[derive(Clone, Debug)]
pub struct MutationSpec {
    pub raw: String,
    /// 0-based positions in query sequence.
    pub positions: Vec<usize>,
    /// Target AA indices (`0..20`).
    pub target_aas: Vec<u8>,
}

/// Parse mutation list matching `readMut` in `pred.R`.
pub fn read_mutations(path: &Path, npos: usize) -> Result<Vec<MutationSpec>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to open mutations file {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let raw = line.split_whitespace().next().unwrap_or("");
        if raw.is_empty() {
            continue;
        }
        let mut positions = Vec::new();
        let mut target_aas = Vec::new();
        for tok in raw.split(',') {
            let t = tok.trim();
            if t.len() < 3 {
                return Err(format!(
                    "invalid mutation token '{}' on line {} of {}",
                    t,
                    lineno + 1,
                    path.display()
                ));
            }
            let pos_1based: usize = t[1..t.len() - 1].parse().map_err(|_| {
                format!(
                    "invalid position in mutation '{}' on line {} of {}",
                    t,
                    lineno + 1,
                    path.display()
                )
            })?;
            if pos_1based == 0 || pos_1based > npos {
                return Err(format!(
                    "mutation position {} out of range 1..={} in '{}' on line {}",
                    pos_1based,
                    npos,
                    t,
                    lineno + 1
                ));
            }
            let aa_byte = t.as_bytes()[t.len() - 1];
            let aa_idx = aa_to_idx(aa_byte);
            if aa_idx >= 20 {
                return Err(format!(
                    "invalid target amino acid '{}' in '{}' on line {}",
                    aa_byte as char,
                    t,
                    lineno + 1
                ));
            }
            positions.push(pos_1based - 1);
            target_aas.push(aa_idx);
        }
        out.push(MutationSpec {
            raw: raw.to_string(),
            positions,
            target_aas,
        });
    }
    Ok(out)
}

#[inline]
fn fmt_r_float_str(out: &mut String, v: f64) {
    if v.is_nan() {
        out.push_str("NA");
    } else if v == 0.0 {
        // Avoid "-0"
        out.push('0');
    } else {
        let _ = write!(out, "{:.15}", v);
    }
}

/// Write a `20 x npos` matrix in R `write.table` format (`"V1" "V2" ...`, rows `"a"`..`"y"`).
/// Matrix layout is `mat[a * npos + j]` (row-major 20 x npos).
pub fn write_matrix_20x_npos(path: &Path, mat: &[f64], npos: usize) -> Result<(), String> {
    let mut out = String::with_capacity(npos.saturating_mul(440).saturating_add(1024));
    for j in 1..=npos {
        if j > 1 {
            out.push(' ');
        }
        let _ = write!(out, "\"V{}\"", j);
    }
    out.push('\n');

    for a in 0..20 {
        out.push('"');
        out.push(AA[a] as char);
        out.push('"');
        let row = &mat[a * npos..(a + 1) * npos];
        for &v in row {
            out.push(' ');
            fmt_r_float_str(&mut out, v);
        }
        out.push('\n');
    }

    let mut file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    file.write_all(out.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

/// Write a named vector in R `write.table` format (`"x"` header, then `"mut" val`).
pub fn write_named_vector(
    path: &Path,
    names: &[MutationSpec],
    vals: &[f64],
) -> Result<(), String> {
    let mut out = String::with_capacity(names.len().saturating_mul(32).saturating_add(64));
    out.push_str("\"x\"\n");
    for (spec, &v) in names.iter().zip(vals.iter()) {
        out.push('"');
        out.push_str(&spec.raw);
        out.push_str("\" ");
        fmt_r_float_str(&mut out, v);
        out.push('\n');
    }
    let mut file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    file.write_all(out.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

/// Write `<prot>_conservation.txt` matching `computePred.R` lines 69-70.
pub fn write_conservation_table(
    path: &Path,
    rows: &[(&str, &[f64])],
    npos: usize,
) -> Result<(), String> {
    let mut out = String::with_capacity(npos.saturating_mul(rows.len() * 22 + 10).saturating_add(512));
    for j in 1..=npos {
        if j > 1 {
            out.push(' ');
        }
        let _ = write!(out, "\"{}\"", j);
    }
    out.push('\n');

    for &(name, vals) in rows {
        out.push('"');
        out.push_str(name);
        out.push('"');
        for &v in vals {
            out.push(' ');
            fmt_r_float_str(&mut out, v);
        }
        out.push('\n');
    }
    let mut file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    file.write_all(out.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

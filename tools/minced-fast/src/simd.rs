use crate::cli::SimdOverride;

extern "C" {
    fn minced_simd_active_level() -> i32;
    fn minced_simd_set_level(level: i32);
    fn minced_simd_scan_chunk(
        seq: *const u8,
        seq_len: usize,
        start_pos: usize,
        end_pos_excl: usize,
        k: u32,
        step: u32,
        d_min: u32,
        d_max: u32,
        out_pos: *mut u32,
        out_cap: usize,
    ) -> usize;
}

pub fn set_simd_override(ov: SimdOverride) {
    let code = match ov {
        SimdOverride::Auto => -1,
        SimdOverride::Scalar => 0,
        SimdOverride::Avx2 => 1,
        SimdOverride::Avx512 => 2,
    };
    unsafe {
        minced_simd_set_level(code);
    }
}

pub fn active_simd_name() -> &'static str {
    match unsafe { minced_simd_active_level() } {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

/// Reusable per-thread buffers for Phase 1 seed scanning.
#[derive(Default)]
pub struct SeedScratch {
    pub seeds: Vec<u32>,
    pub chunk_buf: Vec<u32>,
}

/// Scan a stride-aligned subrange `[start_pos, end_pos_excl)` of `seq` using C11 SIMD,
/// reusing `chunk_buf` across calls to avoid per-contig heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn scan_contig_range_scratch(
    seq: &[u8],
    start_pos: usize,
    end_pos_excl: usize,
    k: usize,
    step: usize,
    d_min: usize,
    d_max: usize,
    out: &mut Vec<u32>,
    chunk_buf: &mut Vec<u32>,
) {
    out.clear();
    if seq.len() < d_min + k || step == 0 {
        return;
    }
    let valid_excl = (seq.len() - d_min - k + 1).min(end_pos_excl);
    if start_pos >= valid_excl {
        return;
    }
    const CHUNK_BASES: usize = 65536;
    let max_chunk_hits = CHUNK_BASES / step + 2;
    if chunk_buf.len() < max_chunk_hits {
        chunk_buf.resize(max_chunk_hits, 0);
    }

    let mut pos = start_pos;
    while pos < valid_excl {
        let mut end = (pos + CHUNK_BASES).min(valid_excl);
        let rem = (end - pos) % step;
        if rem != 0 && end < valid_excl {
            end = (end + step - rem).min(valid_excl);
        }
        let n_hits = unsafe {
            minced_simd_scan_chunk(
                seq.as_ptr(),
                seq.len(),
                pos,
                end,
                k as u32,
                step as u32,
                d_min as u32,
                d_max as u32,
                chunk_buf.as_mut_ptr(),
                chunk_buf.len(),
            )
        };
        out.extend_from_slice(&chunk_buf[..n_hits]);
        let last_i = pos + ((end - 1 - pos) / step) * step;
        pos = last_i + step;
    }
}

/// Scan a stride-aligned subrange `[start_pos, end_pos_excl)` of `seq` using C11 SIMD.
#[allow(clippy::too_many_arguments)]
pub fn scan_contig_range(
    seq: &[u8],
    start_pos: usize,
    end_pos_excl: usize,
    k: usize,
    step: usize,
    d_min: usize,
    d_max: usize,
    out: &mut Vec<u32>,
) {
    let mut chunk_buf = Vec::new();
    scan_contig_range_scratch(seq, start_pos, end_pos_excl, k, step, d_min, d_max, out, &mut chunk_buf);
}

/// Scan entire contig sequence using C11 AVX-512/AVX2/scalar SIMD kernel, returning
/// all stride positions `i` (i % step == 0) that have >= 1 exact k-mer match at `j`
/// in `[i + d_min, min(i + d_max, seq.len() - k)]`.
pub fn scan_contig_seeds(
    seq: &[u8],
    k: usize,
    step: usize,
    d_min: usize,
    d_max: usize,
    out: &mut Vec<u32>,
) {
    scan_contig_range(seq, 0, seq.len(), k, step, d_min, d_max, out);
}

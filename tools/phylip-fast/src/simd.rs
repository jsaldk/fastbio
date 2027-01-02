//! Runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels for `phylip-fast`.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Avx2,
    Avx512F,
    Avx512Bw,
}

#[inline]
pub fn detect_simd() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                return SimdLevel::Avx512Bw;
            }
            if std::is_x86_feature_detected!("avx512f") {
                return SimdLevel::Avx512F;
            }
            if std::is_x86_feature_detected!("avx2") {
                return SimdLevel::Avx2;
            }
        }
        SimdLevel::Scalar
    })
}

/// Find minimum of `row[j] - r_scaled[j]` over `j in start_j..end_j` using cached `SimdLevel`.
/// On exact ties, prefers the LARGER `j` (matching PHYLIP 3.697 `<=` scan order).
#[inline]
pub fn nj_row_min_f64_with_level(
    level: SimdLevel,
    row: &[f64],
    r_scaled: &[f64],
    start_j: usize,
    end_j: usize,
) -> (f64, usize) {
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512Bw | SimdLevel::Avx512F => {
            // SAFETY: CPU feature avx512f verified once via OnceLock.
            return unsafe { nj_row_min_avx512(row, r_scaled, start_j, end_j) };
        }
        SimdLevel::Avx2 => {
            // SAFETY: CPU feature avx2 verified once via OnceLock.
            return unsafe { nj_row_min_avx2(row, r_scaled, start_j, end_j) };
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    nj_row_min_scalar(row, r_scaled, start_j, end_j)
}

/// Find minimum of `row[j] - r_scaled[j]` over `j in start_j..end_j`.
/// On exact ties, prefers the LARGER `j` (matching PHYLIP 3.697 `<=` scan order).
#[cfg(test)]
#[inline]
pub fn nj_row_min_f64(row: &[f64], r_scaled: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    nj_row_min_f64_with_level(detect_simd(), row, r_scaled, start_j, end_j)
}

#[inline]
pub fn nj_row_min_scalar(row: &[f64], r_scaled: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    for j in start_j..end_j {
        let v = row[j] - r_scaled[j];
        if v <= best_val {
            best_val = v;
            best_j = j;
        }
    }
    (best_val, best_j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nj_row_min_avx2(row: &[f64], r_scaled: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    use std::arch::x86_64::*;

    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    let mut j = start_j;
    let rp = row.as_ptr();
    let sp = r_scaled.as_ptr();

    let mut vmin = _mm256_set1_pd(f64::INFINITY);
    while j + 8 <= end_j {
        let vd0 = _mm256_sub_pd(_mm256_loadu_pd(rp.add(j)), _mm256_loadu_pd(sp.add(j)));
        let vd1 = _mm256_sub_pd(
            _mm256_loadu_pd(rp.add(j + 4)),
            _mm256_loadu_pd(sp.add(j + 4)),
        );
        let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(vd0, vmin));
        let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(vd1, vmin));
        if (m0 | m1) != 0 {
            if m0 != 0 {
                let mut tmp = [0.0f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), vd0);
                for lane in 0..4 {
                    if tmp[lane] <= best_val {
                        best_val = tmp[lane];
                        best_j = j + lane;
                    }
                }
            }
            if m1 != 0 {
                let mut tmp = [0.0f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), vd1);
                for lane in 0..4 {
                    if tmp[lane] <= best_val {
                        best_val = tmp[lane];
                        best_j = j + 4 + lane;
                    }
                }
            }
            vmin = _mm256_set1_pd(best_val);
        }
        j += 8;
    }
    while j + 4 <= end_j {
        let vr = _mm256_loadu_pd(rp.add(j));
        let vs = _mm256_loadu_pd(sp.add(j));
        let vd = _mm256_sub_pd(vr, vs);
        let cmp = _mm256_cmp_pd::<_CMP_LE_OQ>(vd, vmin);
        let mask = _mm256_movemask_pd(cmp);
        if mask != 0 {
            let mut tmp = [0.0f64; 4];
            _mm256_storeu_pd(tmp.as_mut_ptr(), vd);
            for lane in 0..4 {
                if tmp[lane] <= best_val {
                    best_val = tmp[lane];
                    best_j = j + lane;
                }
            }
            vmin = _mm256_set1_pd(best_val);
        }
        j += 4;
    }
    while j < end_j {
        let v = *rp.add(j) - *sp.add(j);
        if v <= best_val {
            best_val = v;
            best_j = j;
        }
        j += 1;
    }
    (best_val, best_j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nj_row_min_avx512(row: &[f64], r_scaled: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    use std::arch::x86_64::*;

    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    let mut j = start_j;
    let rp = row.as_ptr();
    let sp = r_scaled.as_ptr();

    let mut vmin = _mm512_set1_pd(f64::INFINITY);
    while j + 8 <= end_j {
        let vr = _mm512_loadu_pd(rp.add(j));
        let vs = _mm512_loadu_pd(sp.add(j));
        let vd = _mm512_sub_pd(vr, vs);
        let mask = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(vd, vmin);
        if mask != 0 {
            let mut tmp = [0.0f64; 8];
            _mm512_storeu_pd(tmp.as_mut_ptr(), vd);
            for lane in 0..8 {
                if tmp[lane] <= best_val {
                    best_val = tmp[lane];
                    best_j = j + lane;
                }
            }
            vmin = _mm512_set1_pd(best_val);
        }
        j += 8;
    }
    while j < end_j {
        let v = *rp.add(j) - *sp.add(j);
        if v <= best_val {
            best_val = v;
            best_j = j;
        }
        j += 1;
    }
    (best_val, best_j)
}

/// Find minimum of `row[j]` over `j in start_j..end_j` (for UPGMA) using cached `SimdLevel`.
/// On exact ties, prefers the LARGER `j` (matching PHYLIP 3.697).
#[inline]
pub fn upgma_row_min_f64_with_level(
    level: SimdLevel,
    row: &[f64],
    start_j: usize,
    end_j: usize,
) -> (f64, usize) {
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512Bw | SimdLevel::Avx512F => {
            // SAFETY: CPU feature avx512f verified once via OnceLock.
            return unsafe { upgma_row_min_avx512(row, start_j, end_j) };
        }
        SimdLevel::Avx2 => {
            // SAFETY: CPU feature avx2 verified once via OnceLock.
            return unsafe { upgma_row_min_avx2(row, start_j, end_j) };
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    for j in start_j..end_j {
        let v = row[j];
        if v <= best_val {
            best_val = v;
            best_j = j;
        }
    }
    (best_val, best_j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn upgma_row_min_avx512(row: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    use std::arch::x86_64::*;

    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    let mut j = start_j;
    let rp = row.as_ptr();
    let mut vmin = _mm512_set1_pd(f64::INFINITY);
    while j + 8 <= end_j {
        let vr = _mm512_loadu_pd(rp.add(j));
        let mask = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(vr, vmin);
        if mask != 0 {
            let mut tmp = [0.0f64; 8];
            _mm512_storeu_pd(tmp.as_mut_ptr(), vr);
            for lane in 0..8 {
                if tmp[lane] <= best_val {
                    best_val = tmp[lane];
                    best_j = j + lane;
                }
            }
            vmin = _mm512_set1_pd(best_val);
        }
        j += 8;
    }
    while j < end_j {
        let v = *rp.add(j);
        if v <= best_val {
            best_val = v;
            best_j = j;
        }
        j += 1;
    }
    (best_val, best_j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn upgma_row_min_avx2(row: &[f64], start_j: usize, end_j: usize) -> (f64, usize) {
    use std::arch::x86_64::*;

    let mut best_val = f64::INFINITY;
    let mut best_j = start_j;
    let mut j = start_j;
    let rp = row.as_ptr();
    let mut vmin = _mm256_set1_pd(f64::INFINITY);
    while j + 8 <= end_j {
        let vr0 = _mm256_loadu_pd(rp.add(j));
        let vr1 = _mm256_loadu_pd(rp.add(j + 4));
        let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(vr0, vmin));
        let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(vr1, vmin));
        if (m0 | m1) != 0 {
            if m0 != 0 {
                let mut tmp = [0.0f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), vr0);
                for lane in 0..4 {
                    if tmp[lane] <= best_val {
                        best_val = tmp[lane];
                        best_j = j + lane;
                    }
                }
            }
            if m1 != 0 {
                let mut tmp = [0.0f64; 4];
                _mm256_storeu_pd(tmp.as_mut_ptr(), vr1);
                for lane in 0..4 {
                    if tmp[lane] <= best_val {
                        best_val = tmp[lane];
                        best_j = j + 4 + lane;
                    }
                }
            }
            vmin = _mm256_set1_pd(best_val);
        }
        j += 8;
    }
    while j + 4 <= end_j {
        let vr = _mm256_loadu_pd(rp.add(j));
        let cmp = _mm256_cmp_pd::<_CMP_LE_OQ>(vr, vmin);
        if _mm256_movemask_pd(cmp) != 0 {
            let mut tmp = [0.0f64; 4];
            _mm256_storeu_pd(tmp.as_mut_ptr(), vr);
            for lane in 0..4 {
                if tmp[lane] <= best_val {
                    best_val = tmp[lane];
                    best_j = j + lane;
                }
            }
            vmin = _mm256_set1_pd(best_val);
        }
        j += 4;
    }
    while j < end_j {
        let v = *rp.add(j);
        if v <= best_val {
            best_val = v;
            best_j = j;
        }
        j += 1;
    }
    (best_val, best_j)
}

/// Encoded DNA alphabet: 0=A, 1=C, 2=G, 3=T/U, 4=gap/N/unknown.
/// Returns `[c_AA, c_CC, c_GG, c_TT, c_ts_R (A<->G), c_ts_Y (C<->T), c_tv]`.
#[inline]
pub fn dna_pair_counts_7(a: &[u8], b: &[u8]) -> [u32; 7] {
    dna_pair_counts_7_with_level(detect_simd(), a, b)
}

#[inline]
pub fn dna_pair_counts_7_with_level(level: SimdLevel, a: &[u8], b: &[u8]) -> [u32; 7] {
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512Bw => {
            // SAFETY: CPU feature avx512bw verified once via OnceLock.
            return unsafe { dna_pair_counts_7_avx512(a, b) };
        }
        SimdLevel::Avx512F | SimdLevel::Avx2 => {
            // SAFETY: CPU feature avx2 verified once via OnceLock.
            return unsafe { dna_pair_counts_7_avx2(a, b) };
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    dna_pair_counts_7_scalar(a, b)
}

#[inline]
pub fn dna_pair_counts_7_scalar(a: &[u8], b: &[u8]) -> [u32; 7] {
    let mut c = [0u32; 7];
    let n = a.len().min(b.len());
    for i in 0..n {
        let x = a[i];
        let y = b[i];
        if x < 4 && y < 4 {
            if x == y {
                c[x as usize] += 1;
            } else if (x ^ y) == 2 {
                c[4 + (x & 1) as usize] += 1;
            } else {
                c[6] += 1;
            }
        }
    }
    c
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dna_pair_counts_7_avx2(a: &[u8], b: &[u8]) -> [u32; 7] {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let v0 = _mm256_set1_epi8(0);
    let v1 = _mm256_set1_epi8(1);
    let v2 = _mm256_set1_epi8(2);
    let v3 = _mm256_set1_epi8(3);
    let v4 = _mm256_set1_epi8(4);

    let mut c_aa = 0u32;
    let mut c_cc = 0u32;
    let mut c_gg = 0u32;
    let mut c_tt = 0u32;
    let mut c_ts_r = 0u32;
    let mut c_ts_y = 0u32;
    let mut c_tv = 0u32;

    let mut i = 0usize;
    while i + 32 <= n {
        let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);

        // valid iff va < 4 && vb < 4 (both are in 0..=4 so cmpgt(v4, x) is true iff x < 4)
        let valid = _mm256_and_si256(_mm256_cmpgt_epi8(v4, va), _mm256_cmpgt_epi8(v4, vb));
        let valid_mask = _mm256_movemask_epi8(valid) as u32;
        if valid_mask != 0 {
            let eq = _mm256_and_si256(valid, _mm256_cmpeq_epi8(va, vb));
            let eq_mask = _mm256_movemask_epi8(eq) as u32;
            if eq_mask != 0 {
                c_aa += (_mm256_movemask_epi8(_mm256_and_si256(eq, _mm256_cmpeq_epi8(va, v0))) as u32).count_ones();
                c_cc += (_mm256_movemask_epi8(_mm256_and_si256(eq, _mm256_cmpeq_epi8(va, v1))) as u32).count_ones();
                c_gg += (_mm256_movemask_epi8(_mm256_and_si256(eq, _mm256_cmpeq_epi8(va, v2))) as u32).count_ones();
                c_tt += (_mm256_movemask_epi8(_mm256_and_si256(eq, _mm256_cmpeq_epi8(va, v3))) as u32).count_ones();
            }
            let diff_mask = valid_mask & !eq_mask;
            if diff_mask != 0 {
                let x = _mm256_xor_si256(va, vb);
                let is_ts = _mm256_and_si256(valid, _mm256_cmpeq_epi8(x, v2));
                let ts_mask = _mm256_movemask_epi8(is_ts) as u32;
                if ts_mask != 0 {
                    let is_odd = _mm256_cmpeq_epi8(_mm256_and_si256(va, v1), v1);
                    let ts_y_mask = ts_mask & (_mm256_movemask_epi8(is_odd) as u32);
                    let ts_r_mask = ts_mask & !ts_y_mask;
                    c_ts_r += ts_r_mask.count_ones();
                    c_ts_y += ts_y_mask.count_ones();
                }
                c_tv += (diff_mask & !ts_mask).count_ones();
            }
        }
        i += 32;
    }

    let tail = dna_pair_counts_7_scalar(&a[i..n], &b[i..n]);
    [
        c_aa + tail[0],
        c_cc + tail[1],
        c_gg + tail[2],
        c_tt + tail[3],
        c_ts_r + tail[4],
        c_ts_y + tail[5],
        c_tv + tail[6],
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn dna_pair_counts_7_avx512(a: &[u8], b: &[u8]) -> [u32; 7] {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let v0 = _mm512_set1_epi8(0);
    let v1 = _mm512_set1_epi8(1);
    let v2 = _mm512_set1_epi8(2);
    let v3 = _mm512_set1_epi8(3);
    let v4 = _mm512_set1_epi8(4);

    let mut c_aa = 0u32;
    let mut c_cc = 0u32;
    let mut c_gg = 0u32;
    let mut c_tt = 0u32;
    let mut c_ts_r = 0u32;
    let mut c_ts_y = 0u32;
    let mut c_tv = 0u32;

    let mut i = 0usize;
    while i + 64 <= n {
        let va = _mm512_loadu_si512(ap.add(i) as *const __m512i);
        let vb = _mm512_loadu_si512(bp.add(i) as *const __m512i);

        let valid = _mm512_cmplt_epu8_mask(va, v4) & _mm512_cmplt_epu8_mask(vb, v4);
        if valid != 0 {
            let eq = valid & _mm512_cmpeq_epi8_mask(va, vb);
            if eq != 0 {
                c_aa += (eq & _mm512_cmpeq_epi8_mask(va, v0)).count_ones();
                c_cc += (eq & _mm512_cmpeq_epi8_mask(va, v1)).count_ones();
                c_gg += (eq & _mm512_cmpeq_epi8_mask(va, v2)).count_ones();
                c_tt += (eq & _mm512_cmpeq_epi8_mask(va, v3)).count_ones();
            }
            let diff = valid & !eq;
            if diff != 0 {
                let x = _mm512_xor_si512(va, vb);
                let ts = valid & _mm512_cmpeq_epi8_mask(x, v2);
                if ts != 0 {
                    let is_odd = _mm512_cmpeq_epi8_mask(_mm512_and_si512(va, v1), v1);
                    let ts_y = ts & is_odd;
                    let ts_r = ts & !ts_y;
                    c_ts_r += ts_r.count_ones();
                    c_ts_y += ts_y.count_ones();
                }
                c_tv += (diff & !ts).count_ones();
            }
        }
        i += 64;
    }

    let tail = dna_pair_counts_7_scalar(&a[i..n], &b[i..n]);
    [
        c_aa + tail[0],
        c_cc + tail[1],
        c_gg + tail[2],
        c_tt + tail[3],
        c_ts_r + tail[4],
        c_ts_y + tail[5],
        c_tv + tail[6],
    ]
}

/// Full 4x4 DNA contingency table (for LogDet). Encoded 0..3 = ACGT, 4 = gap/N (folded to 0 per PHYLIP LogDet).
#[inline]
pub fn dna_pair_counts_4x4(a: &[u8], b: &[u8]) -> [u32; 16] {
    let mut out = [0u32; 16];
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 4 <= n {
        out[((a[i] & 3) as usize) * 4 + ((b[i] & 3) as usize)] += 1;
        out[((a[i + 1] & 3) as usize) * 4 + ((b[i + 1] & 3) as usize)] += 1;
        out[((a[i + 2] & 3) as usize) * 4 + ((b[i + 2] & 3) as usize)] += 1;
        out[((a[i + 3] & 3) as usize) * 4 + ((b[i + 3] & 3) as usize)] += 1;
        i += 4;
    }
    while i < n {
        out[((a[i] & 3) as usize) * 4 + ((b[i] & 3) as usize)] += 1;
        i += 1;
    }
    out
}

/// Fast SIMD match & valid counts for protein sequences (encoded 0..19 = AA, 20 = gap/X).
#[inline]
pub fn prot_pair_match_valid(a: &[u8], b: &[u8]) -> (u32, u32) {
    prot_pair_match_valid_with_level(detect_simd(), a, b)
}

#[inline]
pub fn prot_pair_match_valid_with_level(level: SimdLevel, a: &[u8], b: &[u8]) -> (u32, u32) {
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512Bw => {
            // SAFETY: CPU feature avx512bw verified once via OnceLock.
            return unsafe { prot_pair_match_valid_avx512(a, b) };
        }
        SimdLevel::Avx512F | SimdLevel::Avx2 => {
            // SAFETY: CPU feature avx2 verified once via OnceLock.
            return unsafe { prot_pair_match_valid_avx2(a, b) };
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    prot_pair_match_valid_scalar(a, b)
}

#[inline]
fn prot_pair_match_valid_scalar(a: &[u8], b: &[u8]) -> (u32, u32) {
    let mut matches = 0u32;
    let mut valid = 0u32;
    let n = a.len().min(b.len());
    for i in 0..n {
        let x = a[i];
        let y = b[i];
        if x < 20 && y < 20 {
            valid += 1;
            if x == y {
                matches += 1;
            }
        }
    }
    (matches, valid)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prot_pair_match_valid_avx2(a: &[u8], b: &[u8]) -> (u32, u32) {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let v20 = _mm256_set1_epi8(20);
    let mut matches = 0u32;
    let mut valid = 0u32;
    let mut i = 0usize;
    while i + 32 <= n {
        let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
        let vm = _mm256_and_si256(_mm256_cmpgt_epi8(v20, va), _mm256_cmpgt_epi8(v20, vb));
        let vmask = _mm256_movemask_epi8(vm) as u32;
        valid += vmask.count_ones();
        if vmask != 0 {
            let em = _mm256_cmpeq_epi8(va, vb);
            let emask = (_mm256_movemask_epi8(em) as u32) & vmask;
            matches += emask.count_ones();
        }
        i += 32;
    }
    let (tm, tv) = prot_pair_match_valid_scalar(&a[i..n], &b[i..n]);
    (matches + tm, valid + tv)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn prot_pair_match_valid_avx512(a: &[u8], b: &[u8]) -> (u32, u32) {
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let v20 = _mm512_set1_epi8(20);
    let mut matches = 0u32;
    let mut valid = 0u32;
    let mut i = 0usize;
    while i + 64 <= n {
        let va = _mm512_loadu_si512(ap.add(i) as *const __m512i);
        let vb = _mm512_loadu_si512(bp.add(i) as *const __m512i);
        let vm = _mm512_cmplt_epu8_mask(va, v20) & _mm512_cmplt_epu8_mask(vb, v20);
        valid += vm.count_ones();
        if vm != 0 {
            let em = vm & _mm512_cmpeq_epi8_mask(va, vb);
            matches += em.count_ones();
        }
        i += 64;
    }
    let (tm, tv) = prot_pair_match_valid_scalar(&a[i..n], &b[i..n]);
    (matches + tm, valid + tv)
}

/// Exact non-FMA AVX2/scalar evaluation of `(g1, g2)` in `protdist` ML Newton-Raphson.
/// Uses strictly separate `mul` + `add` (NO FMA contraction) across the exact same 4-lane
/// accumulator reduction `((p0_0 + p0_1) + (p0_2 + p0_3))` -> 100% bit-identical to scalar!
#[inline]
pub fn prot_ml_derivs_with_level(
    level: SimdLevel,
    weights: &[[f64; 20]; 210],
    nz_idx: &[u16],
    nz_cnt: &[f64],
    e0: &[f64; 20],
    e1: &[f64; 20],
    e2: &[f64; 20],
) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    match level {
        SimdLevel::Avx512Bw | SimdLevel::Avx512F | SimdLevel::Avx2 => {
            // SAFETY: CPU feature avx2 verified once via OnceLock (strictly non-FMA!).
            return unsafe { prot_ml_derivs_avx2(weights, nz_idx, nz_cnt, e0, e1, e2) };
        }
        SimdLevel::Scalar => {}
    }
    let _ = level;
    prot_ml_derivs_scalar(weights, nz_idx, nz_cnt, e0, e1, e2)
}

#[inline]
pub fn prot_ml_derivs_scalar(
    weights: &[[f64; 20]; 210],
    nz_idx: &[u16],
    nz_cnt: &[f64],
    e0: &[f64; 20],
    e1: &[f64; 20],
    e2: &[f64; 20],
) -> (f64, f64) {
    let mut g1 = 0.0f64;
    let mut g2 = 0.0f64;
    for m in 0..nz_idx.len() {
        let w_row = &weights[nz_idx[m] as usize];
        let mut p0_0 = 0.0f64;
        let mut p0_1 = 0.0f64;
        let mut p0_2 = 0.0f64;
        let mut p0_3 = 0.0f64;
        let mut p1_0 = 0.0f64;
        let mut p1_1 = 0.0f64;
        let mut p1_2 = 0.0f64;
        let mut p1_3 = 0.0f64;
        let mut p2_0 = 0.0f64;
        let mut p2_1 = 0.0f64;
        let mut p2_2 = 0.0f64;
        let mut p2_3 = 0.0f64;
        let mut k = 0usize;
        while k < 20 {
            let w0 = w_row[k];
            let w1 = w_row[k + 1];
            let w2 = w_row[k + 2];
            let w3 = w_row[k + 3];
            p0_0 += w0 * e0[k];
            p0_1 += w1 * e0[k + 1];
            p0_2 += w2 * e0[k + 2];
            p0_3 += w3 * e0[k + 3];
            p1_0 += w0 * e1[k];
            p1_1 += w1 * e1[k + 1];
            p1_2 += w2 * e1[k + 2];
            p1_3 += w3 * e1[k + 3];
            p2_0 += w0 * e2[k];
            p2_1 += w1 * e2[k + 1];
            p2_2 += w2 * e2[k + 2];
            p2_3 += w3 * e2[k + 3];
            k += 4;
        }
        let p0 = ((p0_0 + p0_1) + (p0_2 + p0_3)).max(1e-300);
        let p1 = (p1_0 + p1_1) + (p1_2 + p1_3);
        let p2 = (p2_0 + p2_1) + (p2_2 + p2_3);
        let ratio = p1 / p0;
        let cnt = nz_cnt[m];
        g1 += cnt * ratio;
        g2 += cnt * (p2 / p0 - ratio * ratio);
    }
    (g1, g2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prot_ml_derivs_avx2(
    weights: &[[f64; 20]; 210],
    nz_idx: &[u16],
    nz_cnt: &[f64],
    e0: &[f64; 20],
    e1: &[f64; 20],
    e2: &[f64; 20],
) -> (f64, f64) {
    use std::arch::x86_64::*;

    // Preload all 5 AVX2 chunks of e0, e1, e2 into registers once per NR iteration!
    let e0_0 = _mm256_loadu_pd(e0.as_ptr());
    let e0_1 = _mm256_loadu_pd(e0.as_ptr().add(4));
    let e0_2 = _mm256_loadu_pd(e0.as_ptr().add(8));
    let e0_3 = _mm256_loadu_pd(e0.as_ptr().add(12));
    let e0_4 = _mm256_loadu_pd(e0.as_ptr().add(16));

    let e1_0 = _mm256_loadu_pd(e1.as_ptr());
    let e1_1 = _mm256_loadu_pd(e1.as_ptr().add(4));
    let e1_2 = _mm256_loadu_pd(e1.as_ptr().add(8));
    let e1_3 = _mm256_loadu_pd(e1.as_ptr().add(12));
    let e1_4 = _mm256_loadu_pd(e1.as_ptr().add(16));

    let e2_0 = _mm256_loadu_pd(e2.as_ptr());
    let e2_1 = _mm256_loadu_pd(e2.as_ptr().add(4));
    let e2_2 = _mm256_loadu_pd(e2.as_ptr().add(8));
    let e2_3 = _mm256_loadu_pd(e2.as_ptr().add(12));
    let e2_4 = _mm256_loadu_pd(e2.as_ptr().add(16));

    let mut g1 = 0.0f64;
    let mut g2 = 0.0f64;

    for m in 0..nz_idx.len() {
        let wp = weights.get_unchecked(*nz_idx.get_unchecked(m) as usize).as_ptr();
        let w0 = _mm256_loadu_pd(wp);
        let w1 = _mm256_loadu_pd(wp.add(4));
        let w2 = _mm256_loadu_pd(wp.add(8));
        let w3 = _mm256_loadu_pd(wp.add(12));
        let w4 = _mm256_loadu_pd(wp.add(16));

        // Strictly sequential mul+add matching scalar `p += w[k+lane] * e[k+lane]` (NO FMA!).
        let vp0 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(w0, e0_0), _mm256_mul_pd(w1, e0_1)),
                    _mm256_mul_pd(w2, e0_2),
                ),
                _mm256_mul_pd(w3, e0_3),
            ),
            _mm256_mul_pd(w4, e0_4),
        );
        let vp1 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(w0, e1_0), _mm256_mul_pd(w1, e1_1)),
                    _mm256_mul_pd(w2, e1_2),
                ),
                _mm256_mul_pd(w3, e1_3),
            ),
            _mm256_mul_pd(w4, e1_4),
        );
        let vp2 = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(w0, e2_0), _mm256_mul_pd(w1, e2_1)),
                    _mm256_mul_pd(w2, e2_2),
                ),
                _mm256_mul_pd(w3, e2_3),
            ),
            _mm256_mul_pd(w4, e2_4),
        );

        let mut t0 = [0.0f64; 4];
        let mut t1 = [0.0f64; 4];
        let mut t2 = [0.0f64; 4];
        _mm256_storeu_pd(t0.as_mut_ptr(), vp0);
        _mm256_storeu_pd(t1.as_mut_ptr(), vp1);
        _mm256_storeu_pd(t2.as_mut_ptr(), vp2);

        let p0 = ((t0[0] + t0[1]) + (t0[2] + t0[3])).max(1e-300);
        let p1 = (t1[0] + t1[1]) + (t1[2] + t1[3]);
        let p2 = (t2[0] + t2[1]) + (t2[2] + t2[3]);
        let ratio = p1 / p0;
        let cnt = *nz_cnt.get_unchecked(m);
        g1 += cnt * ratio;
        g2 += cnt * (p2 / p0 - ratio * ratio);
    }
    (g1, g2)
}

/// Branchless 20x20 protein site-pair contingency table (encoded 0..19 = AA, 20 = gap/X).
/// Returns compact upper-triangular counts `counts[0..210]` in row-major `r <= c` order
/// (matching `prot_models::PAIR_INDEX`), plus total valid sites and matches.
#[cfg(test)]
#[inline]
pub fn prot_pair_counts_210(a: &[u8], b: &[u8]) -> ([u32; 210], u32, u32) {
    let mut c441 = [0u32; 441];
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 4 <= n {
        c441[a[i] as usize * 21 + b[i] as usize] += 1;
        c441[a[i + 1] as usize * 21 + b[i + 1] as usize] += 1;
        c441[a[i + 2] as usize * 21 + b[i + 2] as usize] += 1;
        c441[a[i + 3] as usize * 21 + b[i + 3] as usize] += 1;
        i += 4;
    }
    while i < n {
        c441[a[i] as usize * 21 + b[i] as usize] += 1;
        i += 1;
    }

    let mut out = [0u32; 210];
    let mut valid = 0u32;
    let mut matches = 0u32;
    let mut pidx = 0usize;
    for r in 0..20 {
        let diag = c441[r * 21 + r];
        out[pidx] = diag;
        pidx += 1;
        valid += diag;
        matches += diag;
        for c in (r + 1)..20 {
            let v = c441[r * 21 + c] + c441[c * 21 + r];
            out[pidx] = v;
            pidx += 1;
            valid += v;
        }
    }
    (out, valid, matches)
}

/// Branchless 20x20 protein site-pair contingency table (encoded 0..19 = AA, 20 = gap/X).
/// Returns folded upper-triangular counts `counts[i*20 + j]` (for `i <= j`) + total valid sites + matches.
#[cfg(test)]
#[inline]
pub fn prot_pair_counts_upper(a: &[u8], b: &[u8]) -> ([u32; 400], u32, u32) {
    let mut c441 = [0u32; 441];
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 4 <= n {
        c441[a[i] as usize * 21 + b[i] as usize] += 1;
        c441[a[i + 1] as usize * 21 + b[i + 1] as usize] += 1;
        c441[a[i + 2] as usize * 21 + b[i + 2] as usize] += 1;
        c441[a[i + 3] as usize * 21 + b[i + 3] as usize] += 1;
        i += 4;
    }
    while i < n {
        c441[a[i] as usize * 21 + b[i] as usize] += 1;
        i += 1;
    }

    let mut out = [0u32; 400];
    let mut valid = 0u32;
    let mut matches = 0u32;
    for r in 0..20 {
        let diag = c441[r * 21 + r];
        out[r * 20 + r] = diag;
        valid += diag;
        matches += diag;
        for c in (r + 1)..20 {
            let v = c441[r * 21 + c] + c441[c * 21 + r];
            out[r * 20 + c] = v;
            valid += v;
        }
    }
    (out, valid, matches)
}

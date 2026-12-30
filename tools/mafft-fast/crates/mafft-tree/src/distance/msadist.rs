//! Fast exact MSA scoring-matrix all-pairs distance builder.
//!
//! Ports `msadistfast` from `yih0nk/fast-mafft` v10 (`disttbfast.c`) into
//! Rust + x86 AVX2/POPCNT, writing directly into a single-slab
//! [`DistanceMatrix`] bit-for-bit identical to [`super::scoring_matrix_distance`]:
//! - **DNA bit-plane XOR path (`xorpath`)**: auto-discovers a 2-bit XOR code
//!   for up to 4 residue kinds (or top-4 frequent kinds + sorted IUPAC
//!   exception lists when exceptions `<= L/32` per row), scoring residue pairs
//!   via AVX2 nibble-popcount (`vpshufb` + `vpsadbw`) and gap runs via 4-lane
//!   transposed AVX2 carry-propagation (`g4`) with `ract`/`gact` all-gap word
//!   skipping.
//! - **Protein column path (`colpath`)**: per-column CSR inverted index
//!   `(row << 8) | byte` + `rpos` (zero binary search), promoted to 32-row
//!   column-major AVX2 `vpshufb` split-int16 lookup for dense columns
//!   (`occ >= nseq / 8`, `nseq >= 64`, `K <= 31`), paired with 4-lane AVX2
//!   `g4` gap-run carry-propagation and activity-mask all-gap word skipping.
//! - **Generic mask + `ctz` fallback**: when integer residue accumulation could
//!   overflow `i32` or `tot >= u32::MAX`.
//!
//! Returns `None` if `FASTBIO_MAFFT_MSADIST=ref`, sequences have unequal
//! lengths, bytes `>= 0x80` occur, or worst-case partial sums could exceed
//! `f64`'s exact 53-bit integer range (caller falls back to [`super::MsaDistance`]).

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::{self_score, DistanceMatrix};

const MSADIST_EXC: u8 = 8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Align32U64([u64; 4]);

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f64);
impl SendMutPtr {
    #[inline]
    fn ptr(&self) -> *mut f64 {
        self.0
    }
}
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

#[derive(Clone, Copy, Debug, Default)]
pub struct MsaDistMode {
    pub use_ref: bool,
    pub generic: bool,
    pub no_exc: bool,
    pub ctz_only: bool,
    pub no_dense: bool,
    pub no_lane: bool,
    pub no_skip: bool,
    pub force_skip: bool,
    pub scalar: bool,
    pub check: bool,
}

impl MsaDistMode {
    pub fn from_env() -> Self {
        let mut m = Self::default();
        if let Ok(s) = std::env::var("FASTBIO_MAFFT_MSADIST") {
            let low = s.to_ascii_lowercase();
            for tok in low.split(|c: char| c == ',' || c == ':' || c.is_whitespace()) {
                match tok {
                    "ref" | "0" | "off" => m.use_ref = true,
                    "generic" => m.generic = true,
                    "noexc" => m.no_exc = true,
                    "ctz" => m.ctz_only = true,
                    "nodense" => m.no_dense = true,
                    "nolane" => m.no_lane = true,
                    "noskip" => m.no_skip = true,
                    "forceskip" => m.force_skip = true,
                    "scalar" => m.scalar = true,
                    "check" => m.check = true,
                    _ => {}
                }
            }
        }
        if matches!(std::env::var("FASTBIO_MAFFT_MSADIST_CHECK").as_deref(), Ok("1")) {
            m.check = true;
        }
        m
    }
}

/// Build the full symmetric upper-triangle MSA scoring-matrix [`DistanceMatrix`]
/// bit-for-bit identical to [`super::scoring_matrix_distance`].
pub fn msa_distance_matrix_fast(
    sequences: &[Vec<u8>],
    matrix: &[Vec<i32>],
    amino_map: &[u8; 256],
    penalty: i32,
) -> Option<DistanceMatrix> {
    let mode = MsaDistMode::from_env();
    if mode.use_ref {
        return None;
    }
    msa_distance_matrix_fast_with_mode(sequences, matrix, amino_map, penalty, mode)
}

pub fn msa_distance_matrix_fast_with_mode(
    sequences: &[Vec<u8>],
    matrix: &[Vec<i32>],
    amino_map: &[u8; 256],
    penalty: i32,
    mode: MsaDistMode,
) -> Option<DistanceMatrix> {
    let nseq = sequences.len();
    if nseq <= 1 {
        return Some(DistanceMatrix::new(nseq));
    }
    let nalpha = matrix.len();
    if matrix.iter().any(|r| r.len() != nalpha) {
        return None;
    }

    let l = sequences[0].len();
    if l == 0 {
        let mut dm = DistanceMatrix::new(nseq);
        dm.as_mut_slice().fill(2.0);
        return Some(dm);
    }

    // Build 128x128 ASCII score lookup table (gap row/col = 0).
    let mut t_mat = vec![0i32; 128 * 128];
    let mut max_abs_t = 0u64;
    for a in 0..128usize {
        if a == b'-' as usize {
            continue;
        }
        let ia = amino_map[a] as usize;
        if ia >= nalpha {
            continue;
        }
        for b in 0..128usize {
            if b == b'-' as usize {
                continue;
            }
            let ib = amino_map[b] as usize;
            if ib < nalpha {
                let v = matrix[ia][ib];
                t_mat[(a << 7) | b] = v;
                let av = (v as i64).unsigned_abs();
                if av > max_abs_t {
                    max_abs_t = av;
                }
            }
        }
    }

    // Guard exact integer representation inside f64 (mantissa = 53 bits).
    let max_term = max_abs_t.max((penalty as i64).unsigned_abs()) as u128;
    if max_term.saturating_mul(l as u128) >= (1u128 << 52) {
        return None;
    }

    // Phase 0: verify uniform length & ASCII (< 0x80), collect seen bytes,
    // and compute per-row self-scores in parallel.
    let (bad, seen, self_scores) = phase0_scan(sequences, l, matrix, amino_map, penalty);
    if bad {
        return None;
    }

    let mut all_kinds = Vec::with_capacity(128);
    for c in 0..128usize {
        if seen[c] && c != b'-' as usize {
            all_kinds.push(c as u8);
        }
    }
    let k_kinds = all_kinds.len();
    let w_words = (l / 64 + 2) & !1; // even, >= 2, guarantees >=1 padding col with G=0

    #[cfg(target_arch = "x86_64")]
    let kern: u8 = if mode.scalar {
        0
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("popcnt")
    {
        2
    } else if std::arch::is_x86_feature_detected!("popcnt") {
        1
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let kern: u8 = 0;

    // Decide bit-plane XOR path vs generic/column path.
    let mut xorpath = false;
    let mut td = [0i64; 4];
    let mut chr = [0u8; 4];
    let mut code = [0u8; 4];
    let mut kp = k_kinds;
    let mut nexckinds = 0usize;

    if !mode.generic {
        if k_kinds <= 4 {
            for (idx, &ch) in all_kinds.iter().enumerate() {
                chr[idx] = ch;
            }
            if let Some((c, t)) = find_xor_code(k_kinds, &chr, &t_mat) {
                code = c;
                td = t;
                xorpath = true;
            }
        } else if !mode.no_exc {
            // Count byte frequencies in parallel; pick top-4 frequent kinds.
            let cnt = count_bytes_par(sequences);
            let mut used = [false; 128];
            for a in 0..4 {
                let mut best = None;
                for &b in &all_kinds {
                    let bu = b as usize;
                    if !used[bu] && best.map_or(true, |cur: u8| cnt[bu] > cnt[cur as usize]) {
                        best = Some(b);
                    }
                }
                let pick = best.unwrap();
                chr[a] = pick;
                used[pick as usize] = true;
            }
            let nres: u64 = all_kinds.iter().map(|&b| cnt[b as usize]).sum();
            let top4: u64 = chr.iter().map(|&b| cnt[b as usize]).sum();
            let nexc = nres - top4;
            kp = 4;
            if (nexc as u128) * 32 <= (nseq as u128) * (l as u128) {
                if let Some((c, t)) = find_xor_code(4, &chr, &t_mat) {
                    code = c;
                    td = t;
                    xorpath = true;
                    nexckinds = k_kinds - 4;
                }
            }
        }
    }

    let dm = if xorpath {
        run_xor_path(
            sequences,
            &self_scores,
            &t_mat,
            l,
            w_words,
            penalty,
            kern,
            mode,
            &all_kinds,
            kp,
            nexckinds,
            &chr,
            &code,
            &td,
        )
    } else {
        run_generic_or_col_path(
            sequences,
            &self_scores,
            &t_mat,
            max_abs_t,
            l,
            w_words,
            penalty,
            kern,
            mode,
            &all_kinds,
        )
    };

    if mode.check {
        verify_against_ref(sequences, matrix, amino_map, penalty, &dm);
    }
    Some(dm)
}

fn verify_against_ref(
    sequences: &[Vec<u8>],
    matrix: &[Vec<i32>],
    amino_map: &[u8; 256],
    penalty: i32,
    dm: &DistanceMatrix,
) {
    let ctx = super::MsaDistance::new(matrix, amino_map, penalty).unwrap();
    let rows: Vec<super::ScoredRow> = sequences.par_iter().map(|s| ctx.row(s)).collect();
    for i in 0..sequences.len() {
        let got_row = dm.row(i);
        for (off, &got) in got_row.iter().enumerate() {
            let j = i + 1 + off;
            let want = ctx.distance(&rows[i], &rows[j]);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "msadistfast check FAILED at i={i}, j={j}: want={want:.17e} got={got:.17e}"
            );
        }
    }
}

fn phase0_scan(
    sequences: &[Vec<u8>],
    l: usize,
    matrix: &[Vec<i32>],
    amino_map: &[u8; 256],
    penalty: i32,
) -> (bool, [bool; 128], Vec<f64>) {
    let nseq = sequences.len();
    let mut self_scores = vec![0.0f64; nseq];
    let nthreads = rayon::current_num_threads().max(1);
    let chunk = nseq.div_ceil(nthreads).max(1);

    let partials: Vec<(bool, [bool; 128])> = sequences
        .par_chunks(chunk)
        .zip(self_scores.par_chunks_mut(chunk))
        .map(|(seq_ch, ss_ch)| {
            let mut bad = false;
            let mut seen = [false; 128];
            for (seq, ss) in seq_ch.iter().zip(ss_ch.iter_mut()) {
                if seq.len() != l {
                    bad = true;
                    continue;
                }
                let mut hi = 0u8;
                for &b in seq {
                    hi |= b;
                    seen[(b & 0x7f) as usize] = true;
                }
                if (hi & 0x80) != 0 {
                    bad = true;
                }
                *ss = self_score(seq, matrix, amino_map, penalty);
            }
            (bad, seen)
        })
        .collect();

    let mut bad = false;
    let mut seen = [false; 128];
    for (b, s) in partials {
        bad |= b;
        for c in 0..128 {
            seen[c] |= s[c];
        }
    }
    (bad, seen, self_scores)
}

fn count_bytes_par(sequences: &[Vec<u8>]) -> [u64; 128] {
    let nthreads = rayon::current_num_threads().max(1);
    let chunk = sequences.len().div_ceil(nthreads).max(1);
    let partials: Vec<[u64; 128]> = sequences
        .par_chunks(chunk)
        .map(|ch| {
            let mut cnt = [0u64; 128];
            for seq in ch {
                for &b in seq {
                    cnt[(b & 0x7f) as usize] += 1;
                }
            }
            cnt
        })
        .collect();
    let mut total = [0u64; 128];
    for p in partials {
        for c in 0..128 {
            total[c] += p[c];
        }
    }
    total
}

/// Find a 2-bit code `code[0..k]` in `0..4` such that `T[chr[a]][chr[b]]`
/// depends only on `code[a] ^ code[b]`.
fn find_xor_code(k: usize, chr: &[u8; 4], t_mat: &[i32]) -> Option<([u8; 4], [i64; 4])> {
    for p0 in 0u8..4 {
        for p1 in 0u8..4 {
            if p1 == p0 {
                continue;
            }
            for p2 in 0u8..4 {
                if p2 == p0 || p2 == p1 {
                    continue;
                }
                let p3 = 6 - p0 - p1 - p2;
                let p = [p0, p1, p2, p3];
                let mut set = [false; 4];
                let mut f = [0i64; 4];
                let mut ok = true;
                'outer: for a in 0..k {
                    for b in 0..k {
                        let d = (p[a] ^ p[b]) as usize;
                        let v = t_mat[((chr[a] as usize) << 7) | (chr[b] as usize)] as i64;
                        if !set[d] {
                            set[d] = true;
                            f[d] = v;
                        } else if f[d] != v {
                            ok = false;
                            break 'outer;
                        }
                    }
                }
                if ok {
                    return Some((p, f));
                }
            }
        }
    }
    None
}

#[inline(always)]
fn finalize_dist(score: i64, ssi: f64, ssj: f64) -> f64 {
    let bunbo = if ssi < ssj { ssi } else { ssj };
    if bunbo == 0.0 {
        return 2.0;
    }
    let mut d = (1.0 - (score as f64) / bunbo) * 2.0;
    if d > 10.0 {
        d = 10.0;
    }
    if d < 0.0 {
        d = 0.0;
    }
    d
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn stream_colpath_row_avx2(
    row_ptr: *mut f64,
    row_len: usize,
    i: usize,
    ssi: f64,
    penal: i32,
    acc: &mut [i32],
    ne_buf: &[i32],
    self_scores: &[f64],
) {
    use std::arch::x86_64::*;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let mut off = 0usize;
        while off < row_len && ((row_ptr.add(off) as usize) & 31) != 0 {
            let j = i + 1 + off;
            let total = (*acc.get_unchecked(j) as i64)
                + (penal as i64) * (*ne_buf.get_unchecked(j) as i64);
            *acc.get_unchecked_mut(j) = 0;
            *row_ptr.add(off) = finalize_dist(total, ssi, *self_scores.get_unchecked(j));
            off += 1;
        }
        let mut tmp = [0.0f64; 4];
        while off + 4 <= row_len {
            for k in 0..4 {
                let j = i + 1 + off + k;
                let total = (*acc.get_unchecked(j) as i64)
                    + (penal as i64) * (*ne_buf.get_unchecked(j) as i64);
                *acc.get_unchecked_mut(j) = 0;
                tmp[k] = finalize_dist(total, ssi, *self_scores.get_unchecked(j));
            }
            let v = _mm256_loadu_pd(tmp.as_ptr());
            _mm256_stream_pd(row_ptr.add(off), v);
            off += 4;
        }
        while off < row_len {
            let j = i + 1 + off;
            let total = (*acc.get_unchecked(j) as i64)
                + (penal as i64) * (*ne_buf.get_unchecked(j) as i64);
            *acc.get_unchecked_mut(j) = 0;
            *row_ptr.add(off) = finalize_dist(total, ssi, *self_scores.get_unchecked(j));
            off += 1;
        }
    }
}

#[inline(always)]
fn runword(a: u64, b: u64, ca: &mut u64, cb: &mut u64) -> u64 {
    let (ta, o1) = a.overflowing_add(a & !b);
    let (sa, o2) = ta.overflowing_add(*ca);
    let (tb, o3) = b.overflowing_add(b & !a);
    let (sb, o4) = tb.overflowing_add(*cb);
    *ca = (o1 | o2) as u64;
    *cb = (o3 | o4) as u64;
    (sa & !a) | (sb & !b)
}

/// Build `g4` transposed gap-mask buffer (`ceil(nseq/4) * W` blocks of 4 `u64`s)
/// from either `planes` (`xorpath`) or `masks` (`colpath`).
fn build_g4_and_activity(
    nseq: usize,
    w_words: usize,
    planes: Option<&[u64]>,
    masks: Option<&[u64]>,
    build_g4: bool,
    mode: MsaDistMode,
) -> (Option<Vec<Align32U64>>, Option<Vec<u64>>, Option<Vec<u64>>, usize) {
    let ng = nseq.div_ceil(4);
    let g4 = if build_g4 {
        let mut buf = vec![Align32U64([0u64; 4]); ng * w_words];
        buf.par_chunks_mut(w_words).enumerate().for_each(|(g, grp)| {
            let r_base = g * 4;
            for l in 0..4 {
                let row = r_base + l;
                if row >= nseq {
                    break;
                }
                if let Some(pl) = planes {
                    let row_pl = &pl[row * 3 * w_words..];
                    for w in 0..w_words {
                        grp[w].0[l] = row_pl[(w >> 1) * 6 + (w & 1)];
                    }
                } else if let Some(mk) = masks {
                    let row_mk = &mk[row * 2 * w_words..];
                    for w in 0..w_words {
                        grp[w].0[l] = row_mk[w];
                    }
                }
            }
        });
        Some(buf)
    } else {
        None
    };

    let nmw = w_words.div_ceil(64);
    if mode.no_skip {
        return (g4, None, None, nmw);
    }

    let mut ract = vec![0u64; nseq * nmw];
    ract.par_chunks_mut(nmw).enumerate().for_each(|(i, ra)| {
        if let Some(pl) = planes {
            let row_pl = &pl[i * 3 * w_words..];
            for w in 0..w_words {
                let gw = row_pl[(w >> 1) * 6 + (w & 1)];
                if !gw != 0 {
                    ra[w >> 6] |= 1u64 << (w & 63);
                }
            }
        } else if let Some(mk) = masks {
            let row_mk = &mk[i * 2 * w_words..];
            for w in 0..w_words {
                let gw = row_mk[w];
                if !gw != 0 {
                    ra[w >> 6] |= 1u64 << (w & 63);
                }
            }
        }
    });

    if g4.is_some() {
        let mut gact = vec![0u64; ng * nmw];
        for a in 0..nseq {
            let g_off = (a >> 2) * nmw;
            let r_off = a * nmw;
            for m in 0..nmw {
                gact[g_off + m] |= ract[r_off + m];
            }
        }
        if !mode.force_skip {
            let ng_active: u64 = gact.iter().map(|x| x.count_ones() as u64).sum();
            if ng_active * 4 > 3 * (ng as u64) * (w_words as u64) {
                return (g4, None, None, nmw);
            }
        }
        (g4, Some(ract), Some(gact), nmw)
    } else {
        if !mode.force_skip {
            let nr_active: u64 = ract.iter().map(|x| x.count_ones() as u64).sum();
            if nr_active * 2 > (nseq as u64) * (w_words as u64) {
                return (None, None, None, nmw);
            }
        }
        (None, Some(ract), None, nmw)
    }
}

// ============================================================================
// AVX2 kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn gaprow_avx2(
    g4: &[Align32U64],
    w_words: usize,
    nseq: usize,
    ract: Option<&[u64]>,
    gact: Option<&[u64]>,
    nmw: usize,
    i: usize,
    ne: &mut [i32],
) {
    use std::arch::x86_64::*;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let lut4 = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        );
        let m4 = _mm256_set1_epi8(0x0f);
        let z = _mm256_setzero_si256();
        let popb = |v: __m256i| -> __m256i {
            _mm256_add_epi8(
                _mm256_shuffle_epi8(lut4, _mm256_and_si256(v, m4)),
                _mm256_shuffle_epi8(lut4, _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4)),
            )
        };

        let gi_base = (i >> 2) * w_words;
        let gi_lane = i & 3;
        let g4_ptr = g4.as_ptr();
        let g_start = (i + 1) >> 2;
        let ng = nseq.div_ceil(4);
        let mut v = [0i64; 4];

        if let (Some(ra_all), Some(ga_all)) = (ract, gact) {
            let ai = &ra_all[i * nmw..(i + 1) * nmw];
            for g in g_start..ng {
                let gj_base = g * w_words;
                let ag = &ga_all[g * nmw..(g + 1) * nmw];
                let mut ci = z;
                let mut cj = z;
                let mut sum = z;
                let mut b8 = z;
                let mut nb = 0usize;
                for m in 0..nmw {
                    let mut bits = ai[m] | ag[m];
                    while bits != 0 {
                        let w = m * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let a_val = (*g4_ptr.add(gi_base + w)).0[gi_lane] as i64;
                        let a = _mm256_set1_epi64x(a_val);
                        let b = _mm256_load_si256(g4_ptr.add(gj_base + w) as *const __m256i);
                        let xa = _mm256_andnot_si256(b, a);
                        let xb = _mm256_andnot_si256(a, b);
                        let sa = _mm256_add_epi64(_mm256_add_epi64(a, xa), ci);
                        let sb = _mm256_add_epi64(_mm256_add_epi64(b, xb), cj);
                        ci = _mm256_srli_epi64::<63>(_mm256_or_si256(xa, _mm256_andnot_si256(sa, a)));
                        cj = _mm256_srli_epi64::<63>(_mm256_or_si256(xb, _mm256_andnot_si256(sb, b)));
                        let e = _mm256_or_si256(_mm256_andnot_si256(a, sa), _mm256_andnot_si256(b, sb));
                        b8 = _mm256_add_epi8(b8, popb(e));
                        nb += 1;
                        if nb == 31 {
                            sum = _mm256_add_epi64(sum, _mm256_sad_epu8(b8, z));
                            b8 = z;
                            nb = 0;
                        }
                    }
                }
                sum = _mm256_add_epi64(sum, _mm256_sad_epu8(b8, z));
                _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, sum);
                for l in 0..4 {
                    let row = 4 * g + l;
                    if row > i && row < nseq {
                        *ne.get_unchecked_mut(row) = v[l] as i32;
                    }
                }
            }
            return;
        }

        for g in g_start..ng {
            let gj_base = g * w_words;
            let mut ci = z;
            let mut cj = z;
            let mut sum = z;
            let mut w0 = 0usize;
            while w0 < w_words {
                let mut b8 = z;
                let w1 = (w0 + 31).min(w_words);
                for w in w0..w1 {
                    let a_val = (*g4_ptr.add(gi_base + w)).0[gi_lane] as i64;
                    let a = _mm256_set1_epi64x(a_val);
                    let b = _mm256_load_si256(g4_ptr.add(gj_base + w) as *const __m256i);
                    let xa = _mm256_andnot_si256(b, a);
                    let xb = _mm256_andnot_si256(a, b);
                    let sa = _mm256_add_epi64(_mm256_add_epi64(a, xa), ci);
                    let sb = _mm256_add_epi64(_mm256_add_epi64(b, xb), cj);
                    ci = _mm256_srli_epi64::<63>(_mm256_or_si256(xa, _mm256_andnot_si256(sa, a)));
                    cj = _mm256_srli_epi64::<63>(_mm256_or_si256(xb, _mm256_andnot_si256(sb, b)));
                    let e = _mm256_or_si256(_mm256_andnot_si256(a, sa), _mm256_andnot_si256(b, sb));
                    b8 = _mm256_add_epi8(b8, popb(e));
                }
                sum = _mm256_add_epi64(sum, _mm256_sad_epu8(b8, z));
                w0 = w1;
            }
            _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, sum);
            for l in 0..4 {
                let row = 4 * g + l;
                if row > i && row < nseq {
                    *ne.get_unchecked_mut(row) = v[l] as i32;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn densecol_avx2(code: *const u8, tab: *const u8, j0: usize, np32: usize, acc: *mut i32) {
    use std::arch::x86_64::*;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let t0l = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab as *const __m128i));
        let t1l = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(16) as *const __m128i));
        let t0h = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(32) as *const __m128i));
        let t1h = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(48) as *const __m128i));
        let m15 = _mm256_set1_epi8(15);
        let m16 = _mm256_set1_epi8(16);
        let mut j = j0 & !31;
        while j < np32 {
            let c = _mm256_loadu_si256(code.add(j) as *const __m256i);
            let lo4 = _mm256_and_si256(c, m15);
            let hi = _mm256_cmpeq_epi8(_mm256_and_si256(c, m16), m16);
            let vl = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(t0l, lo4),
                _mm256_shuffle_epi8(t1l, lo4),
                hi,
            );
            let vh = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(t0h, lo4),
                _mm256_shuffle_epi8(t1h, lo4),
                hi,
            );
            let w0 = _mm256_unpacklo_epi8(vl, vh);
            let w1 = _mm256_unpackhi_epi8(vl, vh);
            let a = acc.add(j) as *mut __m256i;
            _mm256_storeu_si256(
                a,
                _mm256_add_epi32(_mm256_loadu_si256(a), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w0))),
            );
            _mm256_storeu_si256(
                a.add(1),
                _mm256_add_epi32(_mm256_loadu_si256(a.add(1)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w1))),
            );
            _mm256_storeu_si256(
                a.add(2),
                _mm256_add_epi32(_mm256_loadu_si256(a.add(2)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w0))),
            );
            _mm256_storeu_si256(
                a.add(3),
                _mm256_add_epi32(_mm256_loadu_si256(a.add(3)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w1))),
            );
            j += 32;
        }
    }
}

#[inline(always)]
fn xorsum(l: usize, td: &[i64; 4], penal: i32, na: i64, nb: i64, n1: i64, n2: i64, ne: i64) -> i64 {
    let len = l as i64;
    td[3] * (len - na)
        + (td[0] - td[3]) * (len - nb)
        + (td[1] - td[3]) * n1
        + (td[2] - td[3]) * n2
        + (penal as i64) * ne
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn xorres_avx2<const SKIP1: bool>(
    l: usize,
    w_words: usize,
    td: &[i64; 4],
    penal: i32,
    mut pi: *const u64,
    mut pj: *const u64,
    ne: i64,
) -> i64 {
    use std::arch::x86_64::*;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let lut4 = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        );
        let m4 = _mm256_set1_epi8(0x0f);
        let z = _mm256_setzero_si256();
        let popb = |v: __m256i| -> __m256i {
            _mm256_add_epi8(
                _mm256_shuffle_epi8(lut4, _mm256_and_si256(v, m4)),
                _mm256_shuffle_epi8(lut4, _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4)),
            )
        };
        let hsum = |v: __m256i| -> i64 {
            let h = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            _mm_cvtsi128_si64(h) + _mm_cvtsi128_si64(_mm_unpackhi_epi64(h, h))
        };

        let mut sa = z;
        let mut sb = z;
        let mut s1 = z;
        let mut s2 = z;
        let nblk = w_words / 2;
        let npr = nblk / 2;
        let qe = pi.add(12 * npr);
        while pi < qe {
            let mut ba = z;
            let mut bb = z;
            let mut b1 = z;
            let mut b2 = z;
            let rem = (qe.offset_from(pi) as usize) / 12;
            let steps = rem.min(31);
            let qe1 = pi.add(12 * steps);
            while pi < qe1 {
                let ai = _mm256_loadu_si256(pi as *const __m256i);
                let bi = _mm256_loadu_si256(pi.add(4) as *const __m256i);
                let di = _mm256_loadu_si256(pi.add(8) as *const __m256i);
                let aj = _mm256_loadu_si256(pj as *const __m256i);
                let bj = _mm256_loadu_si256(pj.add(4) as *const __m256i);
                let dj = _mm256_loadu_si256(pj.add(8) as *const __m256i);
                let xd = _mm256_xor_si256(di, dj);
                let gor = _mm256_blend_epi32::<0xF0>(_mm256_or_si256(ai, aj), _mm256_or_si256(bi, bj));
                let x0 = _mm256_permute2x128_si256::<0x21>(_mm256_xor_si256(ai, aj), xd);
                let x1 = _mm256_blend_epi32::<0xF0>(_mm256_xor_si256(bi, bj), xd);
                let t0 = _mm256_or_si256(gor, x0);
                let t1 = _mm256_or_si256(gor, x1);
                ba = _mm256_add_epi8(ba, popb(gor));
                bb = _mm256_add_epi8(bb, popb(_mm256_or_si256(t0, x1)));
                if !SKIP1 {
                    b1 = _mm256_add_epi8(b1, popb(_mm256_andnot_si256(t1, x0)));
                }
                b2 = _mm256_add_epi8(b2, popb(_mm256_andnot_si256(t0, x1)));
                pi = pi.add(12);
                pj = pj.add(12);
            }
            sa = _mm256_add_epi64(sa, _mm256_sad_epu8(ba, z));
            sb = _mm256_add_epi64(sb, _mm256_sad_epu8(bb, z));
            if !SKIP1 {
                s1 = _mm256_add_epi64(s1, _mm256_sad_epu8(b1, z));
            }
            s2 = _mm256_add_epi64(s2, _mm256_sad_epu8(b2, z));
        }

        let mut na = hsum(sa);
        let mut nb = hsum(sb);
        let mut n1 = if SKIP1 { 0 } else { hsum(s1) };
        let mut n2 = hsum(s2);

        if (nblk & 1) != 0 {
            for h in 0..2usize {
                let gor = *pi.add(h) | *pj.add(h);
                let x0 = *pi.add(2 + h) ^ *pj.add(2 + h);
                let x1 = *pi.add(4 + h) ^ *pj.add(4 + h);
                let t0 = gor | x0;
                let t1 = gor | x1;
                na += gor.count_ones() as i64;
                nb += (t0 | x1).count_ones() as i64;
                if !SKIP1 {
                    n1 += (x0 & !t1).count_ones() as i64;
                }
                n2 += (x1 & !t0).count_ones() as i64;
            }
        }
        xorsum(l, td, penal, na, nb, n1, n2, ne)
    }
}

#[inline(always)]
fn xorscore_scalar_body(
    l: usize,
    w_words: usize,
    td: &[i64; 4],
    penal: i32,
    pi: &[u64],
    pj: &[u64],
    ne_override: Option<i64>,
) -> i64 {
    let nblk = w_words / 2;
    let mut na = 0i64;
    let mut nb = 0i64;
    let mut n1 = 0i64;
    let mut n2 = 0i64;
    let mut ne = 0i64;
    let mut ci = 0u64;
    let mut cj = 0u64;
    for k in 0..nblk {
        let qi = &pi[6 * k..6 * k + 6];
        let qj = &pj[6 * k..6 * k + 6];
        for h in 0..2 {
            let gor = qi[h] | qj[h];
            let x0 = qi[2 + h] ^ qj[2 + h];
            let x1 = qi[4 + h] ^ qj[4 + h];
            let t0 = gor | x0;
            let t1 = gor | x1;
            na += gor.count_ones() as i64;
            nb += (t0 | x1).count_ones() as i64;
            n1 += (x0 & !t1).count_ones() as i64;
            n2 += (x1 & !t0).count_ones() as i64;
        }
        if ne_override.is_none() {
            let e0 = runword(qi[0], qj[0], &mut ci, &mut cj);
            let e1 = runword(qi[1], qj[1], &mut ci, &mut cj);
            ne += (e0.count_ones() + e1.count_ones()) as i64;
        }
    }
    xorsum(l, td, penal, na, nb, n1, n2, ne_override.unwrap_or(ne))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn xorscore_popcnt(
    l: usize,
    w_words: usize,
    td: &[i64; 4],
    penal: i32,
    pi: &[u64],
    pj: &[u64],
    ne_override: Option<i64>,
) -> i64 {
    xorscore_scalar_body(l, w_words, td, penal, pi, pj, ne_override)
}

#[inline(always)]
fn plane_class(pl: &[u64], c: u32) -> usize {
    let base = ((c >> 7) as usize) * 6 + (((c >> 6) & 1) as usize);
    let sh = c & 63;
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    if ((unsafe { *pl.get_unchecked(base) } >> sh) & 1) != 0 {
        4
    } else {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        (((unsafe { *pl.get_unchecked(base + 2) } >> sh) & 1)
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            | (((unsafe { *pl.get_unchecked(base + 4) } >> sh) & 1) << 1)) as usize
    }
}

#[inline]
fn exccorr(
    exi: &[u32],
    exj: &[u32],
    pli: &[u64],
    plj: &[u64],
    cxa: &[i32],
    cxb: &[i32],
    cb: &[i32],
) -> i64 {
    let mut s = 0i64;
    let (mut a, mut b) = (0usize, 0usize);
    while a < exi.len() && b < exj.len() {
        let va = exi[a];
        let vb = exj[b];
        let ci = va >> 8;
        let cj = vb >> 8;
        if ci == cj {
            s += cb[(((va & 0xff) as usize) << 7) | ((vb & 0xff) as usize)] as i64;
            a += 1;
            b += 1;
        } else if ci < cj {
            s += cxa[(((va & 0xff) as usize) << 3) | plane_class(plj, ci)] as i64;
            a += 1;
        } else {
            s += cxb[(((vb & 0xff) as usize) << 3) | plane_class(pli, cj)] as i64;
            b += 1;
        }
    }
    while a < exi.len() {
        let va = exi[a];
        s += cxa[(((va & 0xff) as usize) << 3) | plane_class(plj, va >> 8)] as i64;
        a += 1;
    }
    while b < exj.len() {
        let vb = exj[b];
        s += cxb[(((vb & 0xff) as usize) << 3) | plane_class(pli, vb >> 8)] as i64;
        b += 1;
    }
    s
}

// ============================================================================
// DNA Bit-plane XOR driver
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_xor_path(
    sequences: &[Vec<u8>],
    self_scores: &[f64],
    t_mat: &[i32],
    l: usize,
    w_words: usize,
    penal: i32,
    kern: u8,
    mode: MsaDistMode,
    all_kinds: &[u8],
    kp: usize,
    nexckinds: usize,
    chr: &[u8; 4],
    code: &[u8; 4],
    td: &[i64; 4],
) -> DistanceMatrix {
    let nseq = sequences.len();
    let mut lut = [0u8; 128];
    lut[b'-' as usize] = 4;
    if nexckinds > 0 {
        for &b in all_kinds {
            lut[b as usize] = MSADIST_EXC;
        }
    }
    for a in 0..kp {
        lut[chr[a] as usize] = code[a];
    }

    // Build interleaved bit-planes: per row, W/2 blocks of [G0, G1, b0_0, b0_1, b1_0, b1_1].
    let mut planes = vec![0u64; nseq * 3 * w_words];
    planes.par_chunks_mut(3 * w_words).enumerate().for_each(|(i, pl)| {
        let s = &sequences[i];
        let mut w = 0usize;
        while w * 64 < l {
            let mut g = 0u64;
            let mut b0 = 0u64;
            let mut b1 = 0u64;
            let cmax = (l - w * 64).min(64);
            let base = w * 64;
            for k in 0..cmax {
                let v = lut[s[base + k] as usize] as u64;
                g |= ((v >> 2) & 1) << k;
                b0 |= (v & 1) << k;
                b1 |= ((v >> 1) & 1) << k;
            }
            let blk = (w >> 1) * 6 + (w & 1);
            pl[blk] = g;
            pl[blk + 2] = b0;
            pl[blk + 4] = b1;
            w += 1;
        }
    });

    // Build exception tables & sorted per-row exception lists when nexckinds > 0.
    let (excol, cxa, cxb, cb) = if nexckinds > 0 {
        let mut cxa = vec![0i32; 128 * 8];
        let mut cxb = vec![0i32; 128 * 8];
        let mut cb = vec![0i32; 128 * 128];
        for a in 0..128usize {
            if (lut[a] & MSADIST_EXC) != 0 {
                for b in 0..4usize {
                    let cb_code = code[b] as usize;
                    let chb = chr[b] as usize;
                    cxa[(a << 3) | cb_code] = t_mat[(a << 7) | chb] - td[cb_code] as i32;
                    cxb[(a << 3) | cb_code] = t_mat[(chb << 7) | a] - td[cb_code] as i32;
                }
                for b in 0..128usize {
                    if (lut[b] & MSADIST_EXC) != 0 {
                        cb[(a << 7) | b] = t_mat[(a << 7) | b] - td[0] as i32;
                    }
                }
            }
        }
        let excol: Vec<Vec<u32>> = sequences
            .par_iter()
            .map(|s| {
                let mut v = Vec::new();
                for (c, &b) in s.iter().enumerate() {
                    if (lut[b as usize] & MSADIST_EXC) != 0 {
                        v.push(((c as u32) << 8) | b as u32);
                    }
                }
                v
            })
            .collect();
        (excol, cxa, cxb, cb)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    let build_g4 = kern == 2 && !mode.no_lane;
    let (g4, ract, gact, nmw) = build_g4_and_activity(nseq, w_words, Some(&planes), None, build_g4, mode);
    let skip1 = td[1] == td[3];

    let mut dm = DistanceMatrix::new(nseq);
    let offsets = dm.row_offsets().to_vec();
    let base = SendMutPtr(dm.as_mut_ptr());
    let next_row = AtomicUsize::new(0);
    let nrows = nseq - 1;
    let nthreads = rayon::current_num_threads().max(1);
    let step = if nseq >= 1024 { 4usize } else { 1usize };

    let run_worker = || {
        let base_ptr = base.ptr();
        let mut ne_buf = if g4.is_some() { vec![0i32; nseq] } else { Vec::new() };
        loop {
            let start = next_row.fetch_add(step, Ordering::Relaxed);
            if start >= nrows {
                break;
            }
            let end = (start + step).min(nrows);
            for i in start..end {
                #[cfg(target_arch = "x86_64")]
                if let Some(ref g4_v) = g4 {
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe {
                        gaprow_avx2(g4_v, w_words, nseq, ract.as_deref(), gact.as_deref(), nmw, i, &mut ne_buf);
                    }
                }
                let ssi = self_scores[i];
                let pi = &planes[i * 3 * w_words..(i + 1) * 3 * w_words];
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let row_out = unsafe {
                    std::slice::from_raw_parts_mut(base_ptr.add(offsets[i]), nseq - i - 1)
                };
                for (off, slot) in row_out.iter_mut().enumerate() {
                    let j = i + 1 + off;
                    let pj = &planes[j * 3 * w_words..(j + 1) * 3 * w_words];
                    let mut s = if g4.is_some() {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            if skip1 {
                                xorres_avx2::<true>(l, w_words, td, penal, pi.as_ptr(), pj.as_ptr(), ne_buf[j] as i64)
                            } else {
                                xorres_avx2::<false>(l, w_words, td, penal, pi.as_ptr(), pj.as_ptr(), ne_buf[j] as i64)
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            xorscore_scalar_body(l, w_words, td, penal, pi, pj, Some(ne_buf[j] as i64))
                        }
                    } else if kern >= 1 {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            xorscore_popcnt(l, w_words, td, penal, pi, pj, None)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            xorscore_scalar_body(l, w_words, td, penal, pi, pj, None)
                        }
                    } else {
                        xorscore_scalar_body(l, w_words, td, penal, pi, pj, None)
                    };
                    if nexckinds > 0 && (!excol[i].is_empty() || !excol[j].is_empty()) {
                        s += exccorr(&excol[i], &excol[j], pi, pj, &cxa, &cxb, &cb);
                    }
                    *slot = finalize_dist(s, ssi, self_scores[j]);
                }
            }
        }
    };

    if nthreads <= 1 || nseq < 32 {
        run_worker();
    } else {
        (0..nthreads).into_par_iter().for_each(|_| run_worker());
    }
    dm
}

// ============================================================================
// Protein Column-CSR + AVX2 Dense-Column + AVX2 g4 Gap-Run / Generic Path
// ============================================================================

#[inline(always)]
fn gapruns_scalar_body(
    mi: &[u64],
    mj: &[u64],
    w_words: usize,
    ract: Option<(&[u64], &[u64])>,
) -> i64 {
    let mut ci = 0u64;
    let mut cj = 0u64;
    let mut ne = 0i64;
    if let Some((ai, aj)) = ract {
        for (m, (&xi, &xj)) in ai.iter().zip(aj.iter()).enumerate() {
            let mut bits = xi | xj;
            while bits != 0 {
                let w = m * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let e = runword(mi[w], mj[w], &mut ci, &mut cj);
                ne += e.count_ones() as i64;
            }
        }
        return ne;
    }
    for w in 0..w_words {
        let e = runword(mi[w], mj[w], &mut ci, &mut cj);
        ne += e.count_ones() as i64;
    }
    ne
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn gapruns_popcnt(
    mi: &[u64],
    mj: &[u64],
    w_words: usize,
    ract: Option<(&[u64], &[u64])>,
) -> i64 {
    gapruns_scalar_body(mi, mj, w_words, ract)
}

#[inline(always)]
fn generic_pair_body(
    si: &[u8],
    sj: &[u8],
    mi: &[u64],
    mj: &[u64],
    w_words: usize,
    t_mat: &[i32],
    penal: i32,
) -> i64 {
    let mut ci = 0u64;
    let mut cj = 0u64;
    let mut s = 0i64;
    let mut ne = 0i64;
    for w in 0..w_words {
        let mut rr = mi[w_words + w] & mj[w_words + w];
        let base = w * 64;
        while rr != 0 {
            let k = rr.trailing_zeros() as usize;
            rr &= rr - 1;
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            let a = unsafe { *si.get_unchecked(base + k) } as usize;
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            let b = unsafe { *sj.get_unchecked(base + k) } as usize;
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            s += unsafe { *t_mat.get_unchecked((a << 7) | b) } as i64;
        }
        let e = runword(mi[w], mj[w], &mut ci, &mut cj);
        ne += e.count_ones() as i64;
    }
    s + (penal as i64) * ne
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn generic_pair_popcnt(
    si: &[u8],
    sj: &[u8],
    mi: &[u64],
    mj: &[u64],
    w_words: usize,
    t_mat: &[i32],
    penal: i32,
) -> i64 {
    generic_pair_body(si, sj, mi, mj, w_words, t_mat, penal)
}

#[allow(clippy::too_many_arguments)]
fn run_generic_or_col_path(
    sequences: &[Vec<u8>],
    self_scores: &[f64],
    t_mat: &[i32],
    max_abs_t: u64,
    l: usize,
    w_words: usize,
    penal: i32,
    kern: u8,
    mode: MsaDistMode,
    all_kinds: &[u8],
) -> DistanceMatrix {
    let nseq = sequences.len();

    // Build per-row [G (w_words), R (w_words)] bit masks.
    let mut masks = vec![0u64; nseq * 2 * w_words];
    masks.par_chunks_mut(2 * w_words).enumerate().for_each(|(i, mk)| {
        let s = &sequences[i];
        let (gm, rm) = mk.split_at_mut(w_words);
        let mut w = 0usize;
        while w * 64 < l {
            let base = w * 64;
            let cmax = (l - base).min(64);
            let mut g = 0u64;
            let mut r = 0u64;
            for k in 0..cmax {
                let is_gap = (s[base + k] == b'-') as u64;
                g |= is_gap << k;
                r |= (is_gap ^ 1) << k;
            }
            gm[w] = g;
            rm[w] = r;
            w += 1;
        }
    });

    let can_colpath = !mode.ctz_only
        && nseq < (1 << 24)
        && (max_abs_t as u128).saturating_mul(l as u128) < i32::MAX as u128;

    let col_data = if can_colpath {
        build_column_csr(sequences, &masks, nseq, l, w_words)
    } else {
        None
    };

    if let Some((coff, centry, roff, rpos)) = col_data {
        // Optional dense columns (AVX2 vpshufb, 32 rows/step).
        let (ndense, dcol, np32, dcode, dtab) = if kern == 2 && !mode.no_dense && nseq >= 64 && all_kinds.len() <= 31 {
            try_build_dense_cols(sequences, &coff, nseq, l, all_kinds, t_mat)
        } else {
            (0, Vec::new(), 0, Vec::new(), Vec::new())
        };

        let build_g4 = kern == 2 && !mode.no_lane;
        let (g4, ract, gact, nmw) = build_g4_and_activity(nseq, w_words, None, Some(&masks), build_g4, mode);

        let mut dm = DistanceMatrix::new(nseq);
        let offsets = dm.row_offsets().to_vec();
        let base = SendMutPtr(dm.as_mut_ptr());
        let next_row = AtomicUsize::new(0);
        let nrows = nseq - 1;
        let nthreads = rayon::current_num_threads().max(1);
        let step = if nseq >= 1024 { 4usize } else { 1usize };
        let acc_len = if ndense > 0 { np32 + 32 } else { nseq };

        let run_worker = || {
            let base_ptr = base.ptr();
            let mut acc = vec![0i32; acc_len];
            let mut ne_buf = if g4.is_some() { vec![0i32; nseq] } else { Vec::new() };
            loop {
                let start = next_row.fetch_add(step, Ordering::Relaxed);
                if start >= nrows {
                    break;
                }
                let end = (start + step).min(nrows);
                for i in start..end {
                    // Residue sums into acc[i+1..nseq]
                    let si = &sequences[i];
                    let mi = &masks[i * 2 * w_words..(i + 1) * 2 * w_words];
                    let rp = &rpos[roff[i]..roff[i + 1]];
                    let mut k = 0usize;
                    for w in 0..w_words {
                        let mut r = mi[w_words + w];
                        while r != 0 {
                            let c = w * 64 + r.trailing_zeros() as usize;
                            r &= r - 1;
                            let ch = si[c] as usize;
                            #[cfg(target_arch = "x86_64")]
                            if ndense > 0 && dcol[c] >= 0 {
                                let dc_idx = dcol[c] as usize;
                                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                                unsafe {
                                    densecol_avx2(
                                        dcode.as_ptr().add(dc_idx * np32),
                                        dtab.as_ptr().add(ch * 64),
                                        i + 1,
                                        np32,
                                        acc.as_mut_ptr(),
                                    );
                                }
                                k += 1;
                                continue;
                            }
                            let tr = &t_mat[ch << 7..(ch << 7) + 128];
                            let p_start = rp[k] as usize + 1;
                            k += 1;
                            let p_end = coff[c + 1];
                            for &entry in &centry[p_start..p_end] {
                                let row = (entry >> 8) as usize;
                                let b = (entry & 0xff) as usize;
                                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                                unsafe {
                                    *acc.get_unchecked_mut(row) += *tr.get_unchecked(b);
                                }
                            }
                        }
                    }
                    if ndense > 0 {
                        for j in ((i + 1) & !31)..=i {
                            acc[j] = 0;
                        }
                        for j in nseq..np32 {
                            acc[j] = 0;
                        }
                    }

                    // Gap runs into ne_buf (AVX2 4-lane) or per-pair popcnt/scalar.
                    #[cfg(target_arch = "x86_64")]
                    if let Some(ref g4_v) = g4 {
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            gaprow_avx2(g4_v, w_words, nseq, ract.as_deref(), gact.as_deref(), nmw, i, &mut ne_buf);
                        }
                    }

                    let ssi = self_scores[i];
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    let row_ptr = unsafe { base_ptr.add(offsets[i]) };
                    let row_len = nseq - i - 1;
                    let ai_slice = ract.as_deref().map(|ra| &ra[i * nmw..(i + 1) * nmw]);
                    #[cfg(target_arch = "x86_64")]
                    let use_nt = kern >= 2 && nseq >= 4096 && g4.is_some();
                    #[cfg(not(target_arch = "x86_64"))]
                    let use_nt = false;
                    if use_nt {
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            stream_colpath_row_avx2(
                                row_ptr, row_len, i, ssi, penal, &mut acc, &ne_buf, &self_scores,
                            );
                        }
                    } else {
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        let row_out = unsafe { std::slice::from_raw_parts_mut(row_ptr, row_len) };
                        for (off, slot) in row_out.iter_mut().enumerate() {
                            let j = i + 1 + off;
                            let res_sum = acc[j] as i64;
                            acc[j] = 0;
                            let ne_val = if g4.is_some() {
                                ne_buf[j] as i64
                            } else {
                                let mj = &masks[j * 2 * w_words..(j + 1) * 2 * w_words];
                                let act = ai_slice.and_then(|ai| {
                                    ract.as_deref().map(|ra| (ai, &ra[j * nmw..(j + 1) * nmw]))
                                });
                                if kern >= 1 {
                                    #[cfg(target_arch = "x86_64")]
                                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                                    unsafe { gapruns_popcnt(&mi[..w_words], &mj[..w_words], w_words, act) }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    { gapruns_scalar_body(&mi[..w_words], &mj[..w_words], w_words, act) }
                                } else {
                                    gapruns_scalar_body(&mi[..w_words], &mj[..w_words], w_words, act)
                                }
                            };
                            let total = res_sum + (penal as i64) * ne_val;
                            *slot = finalize_dist(total, ssi, self_scores[j]);
                        }
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            if kern >= 2 && nseq >= 4096 && g4.is_some() {
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe { std::arch::x86_64::_mm_sfence(); }
            }
        };

        if nthreads <= 1 || nseq < 32 {
            run_worker();
        } else {
            (0..nthreads).into_par_iter().for_each(|_| run_worker());
        }
        return dm;
    }

    // Generic mask + ctz fallback (when colpath is disabled or could overflow i32).
    DistanceMatrix::par_fill_upper_with_init(
        nseq,
        || (),
        |i, row_out, _| {
            let si = &sequences[i];
            let mi = &masks[i * 2 * w_words..(i + 1) * 2 * w_words];
            let ssi = self_scores[i];
            for (off, slot) in row_out.iter_mut().enumerate() {
                let j = i + 1 + off;
                let sj = &sequences[j];
                let mj = &masks[j * 2 * w_words..(j + 1) * 2 * w_words];
                let s = if kern >= 1 {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe { generic_pair_popcnt(si, sj, mi, mj, w_words, t_mat, penal) }
                    #[cfg(not(target_arch = "x86_64"))]
                    { generic_pair_body(si, sj, mi, mj, w_words, t_mat, penal) }
                } else {
                    generic_pair_body(si, sj, mi, mj, w_words, t_mat, penal)
                };
                *slot = finalize_dist(s, ssi, self_scores[j]);
            }
        },
    )
}

fn build_column_csr(
    sequences: &[Vec<u8>],
    masks: &[u64],
    nseq: usize,
    l: usize,
    w_words: usize,
) -> Option<(Vec<usize>, Vec<u32>, Vec<usize>, Vec<u32>)> {
    let nthreads = rayon::current_num_threads().max(1).min(nseq);
    let ranges: Vec<(usize, usize)> = (0..nthreads)
        .map(|t| (nseq * t / nthreads, nseq * (t + 1) / nthreads))
        .collect();

    // Phase 4: per-thread column counts and per-row residue counts.
    let mut roff = vec![0usize; nseq + 1];
    let tcnts: Vec<Vec<usize>> = ranges
        .par_iter()
        .map(|&(r0, r1)| {
            let mut tc = vec![0usize; l];
            for i in r0..r1 {
                let rm = &masks[i * 2 * w_words + w_words..(i + 1) * 2 * w_words];
                for w in 0..w_words {
                    let mut r = rm[w];
                    while r != 0 {
                        let c = w * 64 + r.trailing_zeros() as usize;
                        r &= r - 1;
                        tc[c] += 1;
                    }
                }
            }
            tc
        })
        .collect();

    for i in 0..nseq {
        let rm = &masks[i * 2 * w_words + w_words..(i + 1) * 2 * w_words];
        let m: usize = rm.iter().map(|x| x.count_ones() as usize).sum();
        roff[i + 1] = roff[i] + m;
    }

    let mut coff = vec![0usize; l + 1];
    for c in 0..l {
        let mut s = 0usize;
        for tc in &tcnts {
            s += tc[c];
        }
        coff[c + 1] = coff[c] + s;
    }
    let tot = coff[l];
    if tot >= u32::MAX as usize {
        return None;
    }

    // Compute per-thread starting cursors in `centry` so rows remain strictly ascending per column.
    let mut cursors: Vec<Vec<usize>> = vec![vec![0usize; l]; nthreads];
    for c in 0..l {
        let mut q = coff[c];
        for t in 0..nthreads {
            cursors[t][c] = q;
            q += tcnts[t][c];
        }
    }

    let mut centry = vec![0u32; tot];
    let mut rpos = vec![0u32; tot];

    #[derive(Clone, Copy)]
    struct SendU32Ptr(*mut u32);
    impl SendU32Ptr {
        #[inline]
        fn ptr(&self) -> *mut u32 {
            self.0
        }
    }
    unsafe impl Send for SendU32Ptr {}
    unsafe impl Sync for SendU32Ptr {}

    let ce_ptr = SendU32Ptr(centry.as_mut_ptr());
    let rp_ptr = SendU32Ptr(rpos.as_mut_ptr());

    cursors.par_iter_mut().enumerate().for_each(|(t, cur)| {
        let (r0, r1) = ranges[t];
        let ce = ce_ptr.ptr();
        let rp = rp_ptr.ptr();
        for i in r0..r1 {
            let s = &sequences[i];
            let rm = &masks[i * 2 * w_words + w_words..(i + 1) * 2 * w_words];
            let mut m = roff[i];
            let row_hi = (i as u32) << 8;
            for w in 0..w_words {
                let mut r = rm[w];
                while r != 0 {
                    let c = w * 64 + r.trailing_zeros() as usize;
                    r &= r - 1;
                    let q = cur[c];
                    cur[c] = q + 1;
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe {
                        *ce.add(q) = row_hi | (s[c] as u32);
                        *rp.add(m) = q as u32;
                    }
                    m += 1;
                }
            }
        }
    });

    Some((coff, centry, roff, rpos))
}

fn try_build_dense_cols(
    sequences: &[Vec<u8>],
    coff: &[usize],
    nseq: usize,
    l: usize,
    all_kinds: &[u8],
    t_mat: &[i32],
) -> (usize, Vec<i32>, usize, Vec<u8>, Vec<u8>) {
    let k2 = all_kinds.len();
    for &a in all_kinds {
        for &b in all_kinds {
            let v = t_mat[((a as usize) << 7) | (b as usize)];
            if v < i16::MIN as i32 || v > i16::MAX as i32 {
                return (0, Vec::new(), 0, Vec::new(), Vec::new());
            }
        }
    }
    let mut kcode = [31u8; 128];
    for (idx, &ch) in all_kinds.iter().enumerate() {
        kcode[ch as usize] = idx as u8;
    }

    let mut dcol = vec![-1i32; l];
    let mut nd = 0usize;
    for c in 0..l {
        if (coff[c + 1] - coff[c]) * 8 >= nseq {
            dcol[c] = nd as i32;
            nd += 1;
        }
    }
    if nd == 0 {
        return (0, Vec::new(), 0, Vec::new(), Vec::new());
    }

    let np32 = (nseq + 31) & !31;
    let mut dtab = vec![0u8; 128 * 64];
    for (a_idx, &ca) in all_kinds.iter().enumerate() {
        let _ = a_idx;
        let tb = &mut dtab[(ca as usize) * 64..(ca as usize) * 64 + 64];
        for b_idx in 0..k2 {
            let cb = all_kinds[b_idx];
            let v = t_mat[((ca as usize) << 7) | (cb as usize)] as i16 as u16;
            let slot = (b_idx >> 4) * 16 + (b_idx & 15);
            tb[slot] = (v & 0xff) as u8;
            tb[32 + slot] = ((v >> 8) & 0xff) as u8;
        }
    }

    let mut dcode = vec![31u8; nd * np32];
    // Fill dense columns in parallel by dense-column index (disjoint slices of `dcode`).
    let dense_cols: Vec<(usize, usize)> = dcol
        .iter()
        .enumerate()
        .filter_map(|(c, &dc)| if dc >= 0 { Some((dc as usize, c)) } else { None })
        .collect();
    dcode
        .par_chunks_mut(np32)
        .zip(dense_cols.par_iter())
        .for_each(|(dst, &(_, c))| {
            for i in 0..nseq {
                dst[i] = kcode[sequences[i][c] as usize];
            }
        });

    (nd, dcol, np32, dcode, dtab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{MsaDistance, ScoredRow};

    fn ref_dm(seqs: &[Vec<u8>], mat: &[Vec<i32>], map: &[u8; 256], pen: i32) -> DistanceMatrix {
        let ctx = MsaDistance::new(mat, map, pen).unwrap();
        let rows: Vec<ScoredRow> = seqs.iter().map(|s| ctx.row(s)).collect();
        let mut dm = DistanceMatrix::new(seqs.len());
        for i in 0..seqs.len() {
            let out = dm.row_mut(i);
            for (off, slot) in out.iter_mut().enumerate() {
                *slot = ctx.distance(&rows[i], &rows[i + 1 + off]);
            }
        }
        dm
    }

    fn assert_dm_bits(a: &DistanceMatrix, b: &DistanceMatrix, label: &str) {
        assert_eq!(a.nseq, b.nseq, "{label}: nseq");
        for i in 0..a.nseq {
            for (off, (&x, &y)) in a.row(i).iter().zip(b.row(i).iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{label}: mismatch ({i}, {}): got={x:.17e} want={y:.17e}",
                    i + 1 + off
                );
            }
        }
    }

    #[test]
    fn dna_xor_pure_and_iupac_exceptions_match_ref_bitwise() {
        // MAFFT DNA-like matrix: a=0, g=1, c=2, t=3, n=4, r=5, y=6 (a<->g, c<->t transitions)
        let mut mat = vec![vec![0i32; 7]; 7];
        for i in 0..4 {
            for j in 0..4 {
                mat[i][j] = if i == j { 200 } else if (i ^ j) == 1 { -50 } else { -120 };
            }
        }
        // IUPAC rows
        for j in 0..4 {
            mat[5][j] = (mat[0][j] + mat[1][j]) / 2;
            mat[j][5] = mat[5][j];
            mat[6][j] = (mat[2][j] + mat[3][j]) / 2;
            mat[j][6] = mat[6][j];
        }
        mat[5][5] = 100;
        mat[6][6] = 100;
        mat[5][6] = -120;
        mat[6][5] = -120;

        let mut map = [255u8; 256];
        for (ch, idx) in [(b'a', 0), (b'g', 1), (b'c', 2), (b't', 3), (b'n', 4), (b'r', 5), (b'y', 6)] {
            map[ch as usize] = idx;
        }

        // Test lengths hitting word boundaries (64, 127, 128, 129, 317)
        for &len in &[64usize, 127, 128, 129, 317] {
            let mut seqs = Vec::new();
            let mut seed = 0x1357_9bdfu32 ^ (len as u32);
            // Include all-gap and leading/trailing gap edge cases
            seqs.push(vec![b'-'; len]);
            let mut lead_gap = vec![b'-'; len];
            for k in (len / 2)..len {
                lead_gap[k] = b'a';
            }
            seqs.push(lead_gap);
            let mut trail_gap = vec![b'-'; len];
            for k in 0..(len / 2) {
                trail_gap[k] = b'g';
            }
            seqs.push(trail_gap);

            for _ in 0..25 {
                let mut s = Vec::with_capacity(len);
                for _ in 0..len {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let r = (seed >> 16) % 100;
                    let ch = if r < 22 {
                        b'-'
                    } else if r < 41 {
                        b'a'
                    } else if r < 60 {
                        b'g'
                    } else if r < 79 {
                        b'c'
                    } else if r < 98 {
                        b't'
                    } else if r == 98 {
                        b'r'
                    } else {
                        b'n'
                    };
                    s.push(ch);
                }
                seqs.push(s);
            }

            let want = ref_dm(&seqs, &mat, &map, -1530);
            for (label, mode) in [
                ("auto", MsaDistMode::default()),
                ("scalar", MsaDistMode { scalar: true, ..Default::default() }),
                ("nolane", MsaDistMode { no_lane: true, ..Default::default() }),
                ("forceskip", MsaDistMode { force_skip: true, ..Default::default() }),
                ("noskip", MsaDistMode { no_skip: true, ..Default::default() }),
                ("generic", MsaDistMode { generic: true, ..Default::default() }),
            ] {
                let got = msa_distance_matrix_fast_with_mode(&seqs, &mat, &map, -1530, mode).unwrap();
                assert_dm_bits(&got, &want, &format!("dna len={len} {label}"));
            }
        }
    }

    #[test]
    fn protein_colpath_dense_sparse_and_ctz_match_ref_bitwise() {
        // 20-aa asymmetric/BLOSUM-like matrix
        let mut mat = vec![vec![0i32; 20]; 20];
        let mut seed = 0x4242_1234u32;
        for i in 0..20 {
            for j in 0..20 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                mat[i][j] = if i == j {
                    400 + ((seed >> 24) as i32 % 300)
                } else {
                    -300 + ((seed >> 20) as i32 % 500)
                };
            }
        }
        let aa = b"ACDEFGHIKLMNPQRSTVWY";
        let mut map = [255u8; 256];
        for (idx, &ch) in aa.iter().enumerate() {
            map[ch as usize] = idx as u8;
        }

        // >= 64 sequences so dense columns trigger alongside sparse columns and all-gap words.
        let len = 260usize;
        let mut seqs = Vec::with_capacity(80);
        seqs.push(vec![b'-'; len]);
        for r in 1..80usize {
            let mut s = vec![b'-'; len];
            for c in 0..len {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let p = (seed >> 16) % 100;
                // Columns 0..64 dense (~60%), 64..192 very sparse (~5%), 192..260 all-gap for half rows
                let occ = if c < 64 {
                    p < 60
                } else if c < 192 {
                    p < 5
                } else {
                    (r & 1) == 0 && p < 40
                };
                if occ {
                    s[c] = aa[((seed >> 8) as usize) % 20];
                }
            }
            seqs.push(s);
        }

        let want = ref_dm(&seqs, &mat, &map, -1530);
        for (label, mode) in [
            ("auto_dense", MsaDistMode::default()),
            ("nodense", MsaDistMode { no_dense: true, ..Default::default() }),
            ("nolane", MsaDistMode { no_lane: true, ..Default::default() }),
            ("forceskip", MsaDistMode { force_skip: true, ..Default::default() }),
            ("noskip", MsaDistMode { no_skip: true, ..Default::default() }),
            ("ctz", MsaDistMode { ctz_only: true, ..Default::default() }),
            ("scalar", MsaDistMode { scalar: true, ..Default::default() }),
        ] {
            let got = msa_distance_matrix_fast_with_mode(&seqs, &mat, &map, -1530, mode).unwrap();
            assert_dm_bits(&got, &want, label);
        }
    }
}

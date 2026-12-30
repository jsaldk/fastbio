//! Fused branchless AVX2 DP kernels for profile-profile (`A__align`) and
//! pairwise (`G__align11`) alignment, plus block-vectorized profile match
//! scoring (`mrowblk`).
//!
//! Ports `adpvec_body.h`, `gdpvec_body.h`, and `mrowblk_body.h` from
//! `yih0nk/fast-mafft` v10 into safe-boundary Rust x86-64 AVX2 intrinsics:
//! - **Zero FMA contraction**: compiled with `#[target_feature(enable = "avx2")]`
//!   (explicitly WITHOUT `"fma"`) and gated on `!mafft_types::fp::CONTRACTS_FMA`
//!   so every `a * b + c` executes separate `vmulpd` + `vaddpd` matching baseline
//!   x86-64 `gcc -O3 -std=c99` bit-for-bit.
//! - **Exact Hillis-Steele prefix scan** over 4 `f64` lanes for the horizontal
//!   gap recurrence `(mi, mpi)` (associative for both `>=` in `A__align` and
//!   `>` in `partA__align`), preserving exact tie-breaking and `-0.0 + 0.0`.
//! - **Runtime A/B & self-check switches**:
//!   - `FASTBIO_MAFFT_SIMD_DP=0` disables AVX2 DP kernels (fallback to scalar).
//!   - `FASTBIO_MAFFT_DP_CHECK=1` cross-checks every AVX2 DP row against the
//!     scalar recurrence bit-for-bit.

use std::sync::OnceLock;

/// Whether AVX2 DP kernels are enabled on this CPU/target.
#[inline]
pub fn simd_dp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if mafft_types::fp::CONTRACTS_FMA {
            return false;
        }
        if matches!(
            std::env::var("FASTBIO_MAFFT_SIMD_DP").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        ) {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Whether per-row bitwise self-check against scalar DP is requested.
#[inline]
pub fn simd_dp_check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    *CHECK.get_or_init(|| {
        matches!(std::env::var("FASTBIO_MAFFT_DP_CHECK").as_deref(), Ok("1"))
    })
}

/// Whether fused `<= 4`-letter AVX2 DP (`adp_row_avx2_fused4`) is enabled.
#[inline]
pub fn fused4_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FASTBIO_MAFFT_FUSED4").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    })
}

/// Transposed profile-2 layout for block-vectorized AVX2 match scoring
/// (`mrowblk_body.h`): `data[u * m_pad + j] = prof2.freqs[j][u]` (padded to a
/// multiple of 16 columns with `0.0`), plus per-4-column non-zero letter
/// bitmask `bm[j >> 2]`.
#[derive(Default)]
pub struct DenseCpmx2 {
    pub nalpha: usize,
    pub m: usize,
    pub m_pad: usize,
    pub data: Vec<f64>,
    pub bm: Vec<u32>,
}

impl DenseCpmx2 {
    pub const fn new() -> Self {
        Self {
            nalpha: 0,
            m: 0,
            m_pad: 0,
            data: Vec::new(),
            bm: Vec::new(),
        }
    }

    /// Populate from `prof2.freqs[..m]` for `nalpha <= 32`.
    pub fn build(&mut self, freqs: &[Vec<f64>], m: usize, nalpha: usize) {
        debug_assert!(nalpha <= 32);
        let m_pad = (m + 15) & !15;
        let need_data = nalpha * m_pad;
        let need_bm = m_pad >> 2;
        self.nalpha = nalpha;
        self.m = m;
        self.m_pad = m_pad;
        self.data.clear();
        self.data.resize(need_data, 0.0);
        self.bm.clear();
        self.bm.resize(need_bm, 0);

        for (j, col) in freqs[..m].iter().enumerate() {
            let blk = j >> 2;
            let mut mask = 0u32;
            for (u, &v) in col[..nalpha].iter().enumerate() {
                if v != 0.0 {
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe {
                        *self.data.get_unchecked_mut(u * m_pad + j) = v;
                    }
                    mask |= 1u32 << u;
                }
            }
            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
            unsafe {
                *self.bm.get_unchecked_mut(blk) |= mask;
            }
        }
    }
}

/// Compute `scarr[0..nalpha]` for row `prof1_row` and return its non-zero
/// letter bitmask (only valid when `nalpha <= 32` and `!CONTRACTS_FMA` and all
/// values are finite).
#[inline]
pub fn compute_scarr_and_mask(
    prof1_row: &[f64],
    matrix: &[Vec<f64>],
    nalpha: usize,
    scarr: &mut [f64],
) -> (u32, bool) {
    scarr[..nalpha].fill(0.0);
    let mut all_finite = true;
    for (row, &f1) in matrix[..nalpha].iter().zip(&prof1_row[..nalpha]) {
        if !f1.is_finite() {
            all_finite = false;
        }
        if f1 == 0.0 && all_finite {
            continue;
        }
        for (s, &mv) in scarr[..nalpha].iter_mut().zip(&row[..nalpha]) {
            *s = mafft_types::fp::fmadd(mv, f1, *s);
        }
    }
    let mut mask = 0u32;
    for (u, &v) in scarr[..nalpha].iter().enumerate() {
        if !v.is_finite() {
            all_finite = false;
        }
        if v != 0.0 {
            mask |= 1u32 << u;
        }
    }
    (mask, all_finite)
}

/// Block-vectorized AVX2 match row scoring (`mrowblk_body.h`).
///
/// Computes `out[j] = sum_{u in ascending order} scarr[u] * c2[u][j]` for
/// `j in 0..m`, processing 16 / 8 / 4 columns per step with zero FMA
/// contraction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
pub unsafe fn mrowblk_avx2(
    c2: &DenseCpmx2,
    scarr: &[f64],
    rowmask: u32,
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let m = c2.m;
    let m_pad = c2.m_pad;
    let data = c2.data.as_ptr();
    let bm = c2.bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut j = 0usize;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let z = _mm256_setzero_pd();
        while j + 16 <= m {
            let b = j >> 2;
            let mut mask = rowmask
                & (*bm.add(b) | *bm.add(b + 1) | *bm.add(b + 2) | *bm.add(b + 3));
            let (mut a, mut b_acc, mut e, mut f) = (z, z, z, z);
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let s = _mm256_set1_pd(*scarr.get_unchecked(u));
                let cp = data.add(u * m_pad + j);
                a = _mm256_add_pd(a, _mm256_mul_pd(s, _mm256_loadu_pd(cp)));
                b_acc = _mm256_add_pd(b_acc, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(4))));
                e = _mm256_add_pd(e, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(8))));
                f = _mm256_add_pd(f, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(12))));
            }
            _mm256_storeu_pd(out_ptr.add(j), a);
            _mm256_storeu_pd(out_ptr.add(j + 4), b_acc);
            _mm256_storeu_pd(out_ptr.add(j + 8), e);
            _mm256_storeu_pd(out_ptr.add(j + 12), f);
            j += 16;
        }
        while j + 8 <= m {
            let b = j >> 2;
            let mut mask = rowmask & (*bm.add(b) | *bm.add(b + 1));
            let (mut a, mut b_acc) = (z, z);
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let s = _mm256_set1_pd(*scarr.get_unchecked(u));
                let cp = data.add(u * m_pad + j);
                a = _mm256_add_pd(a, _mm256_mul_pd(s, _mm256_loadu_pd(cp)));
                b_acc = _mm256_add_pd(b_acc, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(4))));
            }
            _mm256_storeu_pd(out_ptr.add(j), a);
            _mm256_storeu_pd(out_ptr.add(j + 4), b_acc);
            j += 8;
        }
        while j + 4 <= m {
            let mut mask = rowmask & *bm.add(j >> 2);
            let mut a = z;
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let s = _mm256_set1_pd(*scarr.get_unchecked(u));
                let cp = data.add(u * m_pad + j);
                a = _mm256_add_pd(a, _mm256_mul_pd(s, _mm256_loadu_pd(cp)));
            }
            _mm256_storeu_pd(out_ptr.add(j), a);
            j += 4;
        }
        while j < m {
            let mut mask = rowmask & *bm.add(j >> 2);
            let mut a = 0.0f64;
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                a += *scarr.get_unchecked(u) * *data.add(u * m_pad + j);
            }
            *out_ptr.add(j) = a;
            j += 1;
        }
    }
}

/// Vectorized 4-lane AVX2 inner `j` loop for `profile_align` (`A__align` when
/// `STRICT = false`, `partA__align` when `STRICT = true`).
///
/// Preconditions (enforced by caller):
/// - `!mafft_types::fp::CONTRACTS_FMA`
/// - `f_ext == 0.0` (so the `(mi, mpi)` carry recurrence is an associative max scan)
/// - `ngf2_s.len() >= m + 1` with `ngf2_s[m] == boundary_tail2`
/// - `cur_s`, `prev_s`, `ogcp2_s`, `fgcp2_s`, `mj_s`, `mpj_s`, `ijp_row` all
///   have length `>= m + 1`
/// - All inputs are finite (no `NaN`s) and `i, m < (1 << 28)`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
pub unsafe fn adp_row_avx2<const STRICT: bool>(
    m: usize,
    i: usize,
    ijp_row: &mut [i32],
    cur_s: &mut [f64],
    prev_s: &[f64],
    ogcp2_s: &[f64],
    fgcp2_s: &[f64],
    mj_s: &mut [f64],
    mpj_s: &mut [i32],
    ngf2_s: &[f64],
    gf1_i: f64,
    gf1_im1: f64,
    fgcp1_im1: f64,
    ogcp1_i: f64,
    mi: &mut f64,
    mpi: &mut i32,
) {
    use std::arch::x86_64::*;

    let mut mi_v = *mi;
    let mut mpi_v = *mpi;
    let mut j = 1usize;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        if m >= 4 {
            let vzero = _mm256_setzero_pd();
            let vone = _mm256_set1_pd(1.0);
            let vfour = _mm256_set1_pd(4.0);
            let vfg1 = _mm256_set1_pd(fgcp1_im1);
            let vog1 = _mm256_set1_pd(ogcp1_i);
            let vgf1 = _mm256_set1_pd(gf1_i);
            let vgf1p = _mm256_set1_pd(gf1_im1);
            let vi = _mm256_set1_pd(i as f64);
            let vim1 = _mm256_set1_pd((i - 1) as f64);

            let mut cv = _mm256_set1_pd(mi_v);
            let mut cx = _mm256_set1_pd(mpi_v as f64);
            let mut jv = _mm256_setr_pd(1.0, 2.0, 3.0, 4.0);

            let prev_p = prev_s.as_ptr();
            let cur_p = cur_s.as_mut_ptr();
            let og2_p = ogcp2_s.as_ptr();
            let fg2_p = fgcp2_s.as_ptr();
            let ngf2_p = ngf2_s.as_ptr();
            let mj_p = mj_s.as_mut_ptr();
            let mpj_p = mpj_s.as_mut_ptr();
            let ijp_p = ijp_row.as_mut_ptr();

            macro_rules! cmp_upd {
                ($a:expr, $b:expr) => {
                    if STRICT {
                        _mm256_cmp_pd::<_CMP_GT_OQ>($a, $b)
                    } else {
                        _mm256_cmp_pd::<_CMP_GE_OQ>($a, $b)
                    }
                };
            }

            while j + 3 <= m {
                let mj = _mm256_loadu_pd(mj_p.add(j));
                let pw = _mm256_loadu_pd(prev_p.add(j - 1));
                let mpj = _mm256_cvtepi32_pd(_mm_loadu_si128(mpj_p.add(j) as *const __m128i));
                let base = _mm256_loadu_pd(cur_p.add(j));
                let gf2_j = _mm256_loadu_pd(ngf2_p.add(j));
                let gf2_jm1 = _mm256_loadu_pd(ngf2_p.add(j - 1));

                // Vertical gap candidate + column tracker update
                let g3 = _mm256_add_pd(_mm256_mul_pd(vfg1, gf2_j), mj);
                let g4 = _mm256_add_pd(_mm256_mul_pd(vog1, gf2_jm1), pw);
                let t_mj = cmp_upd!(g4, mj);
                // Add +0.0 so -0.0 canonicalizes to +0.0 exactly like `+= f_ext`
                let mj_new = _mm256_add_pd(_mm256_blendv_pd(mj, g4, t_mj), vzero);
                let mpj_new = _mm256_blendv_pd(mpj, vim1, t_mj);
                _mm256_storeu_pd(mj_p.add(j), mj_new);
                _mm_storeu_si128(mpj_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(mpj_new));

                // Horizontal gap tracker candidates + 4-lane Hillis-Steele prefix scan
                let g2 = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(og2_p.add(j)), vgf1p), pw);
                let g2c = _mm256_add_pd(g2, vzero);
                let ix = _mm256_sub_pd(jv, vone);

                // Step 1: shift right by 1 lane ([0, 0, 1, 2] = 0x90)
                let av1 = _mm256_permute4x64_pd::<0x90>(g2c);
                let ax1 = _mm256_permute4x64_pd::<0x90>(ix);
                let t1 = cmp_upd!(g2c, av1);
                let sv1 = _mm256_blendv_pd(av1, g2c, t1);
                let sx1 = _mm256_blendv_pd(ax1, ix, t1);

                // Step 2: shift right by 2 lanes ([0, 1, 0, 1] = 0x44)
                let av2 = _mm256_permute4x64_pd::<0x44>(sv1);
                let ax2 = _mm256_permute4x64_pd::<0x44>(sx1);
                let t2 = cmp_upd!(sv1, av2);
                let sv = _mm256_blendv_pd(av2, sv1, t2);
                let sx = _mm256_blendv_pd(ax2, sx1, t2);

                // Exclusive prefix: lane 0 = cv, lanes 1..3 = sv[0..2]
                let pv = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sv), cv);
                let px = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sx), cx);
                let te = cmp_upd!(pv, cv);
                let ev = _mm256_blendv_pd(cv, pv, te);
                let ex = _mm256_blendv_pd(cx, px, te);

                // Carry out after lane 3: broadcast lane 3 ([3, 3, 3, 3] = 0xFF)
                let bv = _mm256_permute4x64_pd::<0xFF>(sv);
                let bx = _mm256_permute4x64_pd::<0xFF>(sx);
                let tc = cmp_upd!(bv, cv);
                cv = _mm256_add_pd(_mm256_blendv_pd(cv, bv, tc), vzero);
                cx = _mm256_blendv_pd(cx, bx, tc);

                // Cell max selection: diag (pw) vs horizontal (gg) vs vertical (g3)
                let gg = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(fg2_p.add(j - 1)), vgf1), ev);
                let tg = _mm256_cmp_pd::<_CMP_GT_OQ>(gg, pw);
                let wv = _mm256_blendv_pd(pw, gg, tg);
                let ijvv = _mm256_blendv_pd(vzero, _mm256_sub_pd(ex, jv), tg);
                let t3 = _mm256_cmp_pd::<_CMP_GT_OQ>(g3, wv);
                let wv = _mm256_blendv_pd(wv, g3, t3);
                let ijvv = _mm256_blendv_pd(ijvv, _mm256_sub_pd(vi, mpj), t3);

                _mm256_storeu_pd(cur_p.add(j), _mm256_add_pd(base, wv));
                _mm_storeu_si128(ijp_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(ijvv));

                jv = _mm256_add_pd(jv, vfour);
                j += 4;
            }
            mi_v = _mm256_cvtsd_f64(cv);
            mpi_v = _mm256_cvtsd_f64(cx) as i32;
        }

        // Scalar tail for remaining 0..3 columns up to m (inclusive)
        while j <= m {
            let gf2_j = *ngf2_s.get_unchecked(j);
            let gf2_jm1 = *ngf2_s.get_unchecked(j - 1);
            let prevw_jm1 = *prev_s.get_unchecked(j - 1);
            let mut wm = prevw_jm1;
            let mut trace = 0i32;

            let g_jskip = *fgcp2_s.get_unchecked(j - 1) * gf1_i + mi_v;
            if g_jskip > wm {
                wm = g_jskip;
                trace = -(j as i32 - mpi_v);
            }

            let g = *ogcp2_s.get_unchecked(j) * gf1_im1 + prevw_jm1;
            let mi_upd = if STRICT { g > mi_v } else { g >= mi_v };
            if mi_upd {
                mi_v = g;
                mpi_v = (j - 1) as i32;
            }
            mi_v += 0.0;

            let mj_j = *mj_s.get_unchecked(j);
            let g_iskip = fgcp1_im1 * gf2_j + mj_j;
            if g_iskip > wm {
                wm = g_iskip;
                trace = i as i32 - *mpj_s.get_unchecked(j);
            }

            let g4 = ogcp1_i * gf2_jm1 + prevw_jm1;
            let mj_upd = if STRICT { g4 > mj_j } else { g4 >= mj_j };
            if mj_upd {
                *mj_s.get_unchecked_mut(j) = g4 + 0.0;
                *mpj_s.get_unchecked_mut(j) = (i - 1) as i32;
            } else {
                *mj_s.get_unchecked_mut(j) = mj_j + 0.0;
            }

            *ijp_row.get_unchecked_mut(j) = trace;
            *cur_s.get_unchecked_mut(j) += wm;
            j += 1;
        }
    }

    *mi = mi_v;
    *mpi = mpi_v;
}

/// Fused 4-lane AVX2 match + Hillis-Steele DP row for rows with `1..=4`
/// active letters (`rowmask != 0 && rowmask.count_ones() <= 4`), avoiding the
/// separate `mrowblk_avx2` store/reload pass over `cur_s[1..m]`.
///
/// Exact zero-FMA arithmetic in ascending letter order; padding slots have
/// `s = 0.0` (exact no-op when added to `+0.0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
pub unsafe fn adp_row_avx2_fused4<const STRICT: bool>(
    c2: &DenseCpmx2,
    scarr: &[f64],
    rowmask: u32,
    m: usize,
    i: usize,
    ijp_row: &mut [i32],
    cur_s: &mut [f64],
    prev_s: &[f64],
    ogcp2_s: &[f64],
    fgcp2_s: &[f64],
    mj_s: &mut [f64],
    mpj_s: &mut [i32],
    ngf2_s: &[f64],
    gf1_i: f64,
    gf1_im1: f64,
    fgcp1_im1: f64,
    ogcp1_i: f64,
    mi: &mut f64,
    mpi: &mut i32,
) {
    use std::arch::x86_64::*;

    let data = c2.data.as_ptr();
    let m_pad = c2.m_pad;
    let mut s_val = [0.0f64; 4];
    let mut c_ptr = [data; 4];
    let mut nsel = 0usize;
    let mut mask = rowmask;
    while mask != 0 && nsel < 4 {
        let u = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        s_val[nsel] = unsafe { *scarr.get_unchecked(u) };
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        c_ptr[nsel] = unsafe { data.add(u * m_pad) };
        nsel += 1;
    }

    let mut mi_v = *mi;
    let mut mpi_v = *mpi;
    let mut j = 1usize;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        if m >= 5 {
            let vzero = _mm256_setzero_pd();
            let vone = _mm256_set1_pd(1.0);
            let vfour = _mm256_set1_pd(4.0);
            let vfg1 = _mm256_set1_pd(fgcp1_im1);
            let vog1 = _mm256_set1_pd(ogcp1_i);
            let vgf1 = _mm256_set1_pd(gf1_i);
            let vgf1p = _mm256_set1_pd(gf1_im1);
            let vi = _mm256_set1_pd(i as f64);
            let vim1 = _mm256_set1_pd((i - 1) as f64);

            let vs0 = _mm256_set1_pd(s_val[0]);
            let vs1 = _mm256_set1_pd(s_val[1]);
            let vs2 = _mm256_set1_pd(s_val[2]);
            let vs3 = _mm256_set1_pd(s_val[3]);
            let p0 = c_ptr[0];
            let p1 = c_ptr[1];
            let p2 = c_ptr[2];
            let p3 = c_ptr[3];

            let mut cv = _mm256_set1_pd(mi_v);
            let mut cx = _mm256_set1_pd(mpi_v as f64);
            let mut jv = _mm256_setr_pd(1.0, 2.0, 3.0, 4.0);

            let prev_p = prev_s.as_ptr();
            let cur_p = cur_s.as_mut_ptr();
            let og2_p = ogcp2_s.as_ptr();
            let fg2_p = fgcp2_s.as_ptr();
            let ngf2_p = ngf2_s.as_ptr();
            let mj_p = mj_s.as_mut_ptr();
            let mpj_p = mpj_s.as_mut_ptr();
            let ijp_p = ijp_row.as_mut_ptr();

            macro_rules! cmp_upd {
                ($a:expr, $b:expr) => {
                    if STRICT {
                        _mm256_cmp_pd::<_CMP_GT_OQ>($a, $b)
                    } else {
                        _mm256_cmp_pd::<_CMP_GE_OQ>($a, $b)
                    }
                };
            }

            // Strictly `< m` so `p0..p3.add(j)` stays inside `0..m` (col `m` has match=0.0).
            while j + 4 <= m {
                let mut base = _mm256_add_pd(vzero, _mm256_mul_pd(vs0, _mm256_loadu_pd(p0.add(j))));
                if nsel > 1 {
                    base = _mm256_add_pd(base, _mm256_mul_pd(vs1, _mm256_loadu_pd(p1.add(j))));
                }
                if nsel > 2 {
                    base = _mm256_add_pd(base, _mm256_mul_pd(vs2, _mm256_loadu_pd(p2.add(j))));
                }
                if nsel > 3 {
                    base = _mm256_add_pd(base, _mm256_mul_pd(vs3, _mm256_loadu_pd(p3.add(j))));
                }

                let mj = _mm256_loadu_pd(mj_p.add(j));
                let pw = _mm256_loadu_pd(prev_p.add(j - 1));
                let mpj = _mm256_cvtepi32_pd(_mm_loadu_si128(mpj_p.add(j) as *const __m128i));
                let gf2_j = _mm256_loadu_pd(ngf2_p.add(j));
                let gf2_jm1 = _mm256_loadu_pd(ngf2_p.add(j - 1));

                let g3 = _mm256_add_pd(_mm256_mul_pd(vfg1, gf2_j), mj);
                let g4 = _mm256_add_pd(_mm256_mul_pd(vog1, gf2_jm1), pw);
                let t_mj = cmp_upd!(g4, mj);
                let mj_new = _mm256_add_pd(_mm256_blendv_pd(mj, g4, t_mj), vzero);
                let mpj_new = _mm256_blendv_pd(mpj, vim1, t_mj);
                _mm256_storeu_pd(mj_p.add(j), mj_new);
                _mm_storeu_si128(mpj_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(mpj_new));

                let g2 = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(og2_p.add(j)), vgf1p), pw);
                let g2c = _mm256_add_pd(g2, vzero);
                let ix = _mm256_sub_pd(jv, vone);

                let av1 = _mm256_permute4x64_pd::<0x90>(g2c);
                let ax1 = _mm256_permute4x64_pd::<0x90>(ix);
                let t1 = cmp_upd!(g2c, av1);
                let sv1 = _mm256_blendv_pd(av1, g2c, t1);
                let sx1 = _mm256_blendv_pd(ax1, ix, t1);

                let av2 = _mm256_permute4x64_pd::<0x44>(sv1);
                let ax2 = _mm256_permute4x64_pd::<0x44>(sx1);
                let t2 = cmp_upd!(sv1, av2);
                let sv = _mm256_blendv_pd(av2, sv1, t2);
                let sx = _mm256_blendv_pd(ax2, sx1, t2);

                let pv = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sv), cv);
                let px = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sx), cx);
                let te = cmp_upd!(pv, cv);
                let ev = _mm256_blendv_pd(cv, pv, te);
                let ex = _mm256_blendv_pd(cx, px, te);

                let bv = _mm256_permute4x64_pd::<0xFF>(sv);
                let bx = _mm256_permute4x64_pd::<0xFF>(sx);
                let tc = cmp_upd!(bv, cv);
                cv = _mm256_add_pd(_mm256_blendv_pd(cv, bv, tc), vzero);
                cx = _mm256_blendv_pd(cx, bx, tc);

                let gg = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(fg2_p.add(j - 1)), vgf1), ev);
                let tg = _mm256_cmp_pd::<_CMP_GT_OQ>(gg, pw);
                let wv = _mm256_blendv_pd(pw, gg, tg);
                let ijvv = _mm256_blendv_pd(vzero, _mm256_sub_pd(ex, jv), tg);
                let t3 = _mm256_cmp_pd::<_CMP_GT_OQ>(g3, wv);
                let wv = _mm256_blendv_pd(wv, g3, t3);
                let ijvv = _mm256_blendv_pd(ijvv, _mm256_sub_pd(vi, mpj), t3);

                _mm256_storeu_pd(cur_p.add(j), _mm256_add_pd(base, wv));
                _mm_storeu_si128(ijp_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(ijvv));

                jv = _mm256_add_pd(jv, vfour);
                j += 4;
            }
            mi_v = _mm256_cvtsd_f64(cv);
            mpi_v = _mm256_cvtsd_f64(cx) as i32;
        }

        // Scalar tail for remaining columns up to m (inclusive; col m has match=0.0)
        while j <= m {
            let mut base = 0.0f64;
            if j < m {
                for k in 0..nsel {
                    base += s_val[k] * *c_ptr[k].add(j);
                }
            }
            *cur_s.get_unchecked_mut(j) = base;
            let pw = *prev_s.get_unchecked(j - 1);
            adp_cell_scalar::<STRICT>(
                i, j, 0, pw, ijp_row.as_mut_ptr(), cur_s.as_mut_ptr(),
                ogcp2_s.as_ptr(), fgcp2_s.as_ptr(), mj_s.as_mut_ptr(), mpj_s.as_mut_ptr(),
                ngf2_s.as_ptr(), gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, &mut mi_v, &mut mpi_v,
            );
            j += 1;
        }
    }

    *mi = mi_v;
    *mpi = mpi_v;
}
/// Bit-identical to [`mrowblk_avx2`] restricted to `out[j0..jm]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
pub unsafe fn mrowblk_avx2_range(
    c2: &DenseCpmx2,
    scarr: &[f64],
    rowmask: u32,
    j0: usize,
    jm: usize,
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let m_pad = c2.m_pad;
    let data = c2.data.as_ptr();
    let bm = c2.bm.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut j = j0;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        // Scalar prefix up to a 4-column block boundary
        while j < jm && (j & 3) != 0 {
            let mut mask = rowmask & *bm.add(j >> 2);
            let mut a = 0.0f64;
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                a += *scarr.get_unchecked(u) * *data.add(u * m_pad + j);
            }
            *out_ptr.add(j) = a;
            j += 1;
        }
        let z = _mm256_setzero_pd();
        while j + 16 <= jm {
            let b = j >> 2;
            let mut mask = rowmask
                & (*bm.add(b) | *bm.add(b + 1) | *bm.add(b + 2) | *bm.add(b + 3));
            let (mut a, mut b_acc, mut e, mut f) = (z, z, z, z);
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let s = _mm256_set1_pd(*scarr.get_unchecked(u));
                let cp = data.add(u * m_pad + j);
                a = _mm256_add_pd(a, _mm256_mul_pd(s, _mm256_loadu_pd(cp)));
                b_acc = _mm256_add_pd(b_acc, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(4))));
                e = _mm256_add_pd(e, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(8))));
                f = _mm256_add_pd(f, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(12))));
            }
            _mm256_storeu_pd(out_ptr.add(j), a);
            _mm256_storeu_pd(out_ptr.add(j + 4), b_acc);
            _mm256_storeu_pd(out_ptr.add(j + 8), e);
            _mm256_storeu_pd(out_ptr.add(j + 12), f);
            j += 16;
        }
        while j + 8 <= jm {
            let b = j >> 2;
            let mut mask = rowmask & (*bm.add(b) | *bm.add(b + 1));
            let (mut a, mut b_acc) = (z, z);
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let s = _mm256_set1_pd(*scarr.get_unchecked(u));
                let cp = data.add(u * m_pad + j);
                a = _mm256_add_pd(a, _mm256_mul_pd(s, _mm256_loadu_pd(cp)));
                b_acc = _mm256_add_pd(b_acc, _mm256_mul_pd(s, _mm256_loadu_pd(cp.add(4))));
            }
            _mm256_storeu_pd(out_ptr.add(j), a);
            _mm256_storeu_pd(out_ptr.add(j + 4), b_acc);
            j += 8;
        }
        while j + 4 <= jm {
            let mut mask = rowmask & *bm.add(j >> 2);
            let mut a = z;
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let s = _mm256_set1_pd(*scarr.get_unchecked(u));
                let cp = data.add(u * m_pad + j);
                a = _mm256_add_pd(a, _mm256_mul_pd(s, _mm256_loadu_pd(cp)));
            }
            _mm256_storeu_pd(out_ptr.add(j), a);
            j += 4;
        }
        while j < jm {
            let mut mask = rowmask & *bm.add(j >> 2);
            let mut a = 0.0f64;
            while mask != 0 {
                let u = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                a += *scarr.get_unchecked(u) * *data.add(u * m_pad + j);
            }
            *out_ptr.add(j) = a;
            j += 1;
        }
    }
}

/// Vectorized 4-lane AVX2 DP inner loop over column sub-range `ja..jb`
/// (`1 <= ja <= jb <= m + 1`), writing traceback codes to `ijp_band_row`
/// (indexed by `j - j_base`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn adp_row_avx2_range<const STRICT: bool>(
    ja: usize,
    jb: usize,
    j_base: usize,
    i: usize,
    ijp_band_row: *mut i32,
    cur_p: *mut f64,
    prev_p: *const f64,
    og2_p: *const f64,
    fg2_p: *const f64,
    mj_p: *mut f64,
    mpj_p: *mut i32,
    ngf2_p: *const f64,
    gf1_i: f64,
    gf1_im1: f64,
    fgcp1_im1: f64,
    ogcp1_i: f64,
    mi: &mut f64,
    mpi: &mut i32,
) {
    use std::arch::x86_64::*;

    let mut mi_v = *mi;
    let mut mpi_v = *mpi;
    let mut j = ja;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        if j + 4 <= jb {
            let vzero = _mm256_setzero_pd();
            let vone = _mm256_set1_pd(1.0);
            let vfour = _mm256_set1_pd(4.0);
            let vfg1 = _mm256_set1_pd(fgcp1_im1);
            let vog1 = _mm256_set1_pd(ogcp1_i);
            let vgf1 = _mm256_set1_pd(gf1_i);
            let vgf1p = _mm256_set1_pd(gf1_im1);
            let vi = _mm256_set1_pd(i as f64);
            let vim1 = _mm256_set1_pd((i - 1) as f64);

            let mut cv = _mm256_set1_pd(mi_v);
            let mut cx = _mm256_set1_pd(mpi_v as f64);
            let jf = j as f64;
            let mut jv = _mm256_setr_pd(jf, jf + 1.0, jf + 2.0, jf + 3.0);

            macro_rules! cmp_upd {
                ($a:expr, $b:expr) => {
                    if STRICT {
                        _mm256_cmp_pd::<_CMP_GT_OQ>($a, $b)
                    } else {
                        _mm256_cmp_pd::<_CMP_GE_OQ>($a, $b)
                    }
                };
            }

            while j + 4 <= jb {
                let mj = _mm256_loadu_pd(mj_p.add(j));
                let pw = _mm256_loadu_pd(prev_p.add(j - 1));
                let mpj = _mm256_cvtepi32_pd(_mm_loadu_si128(mpj_p.add(j) as *const __m128i));
                let base = _mm256_loadu_pd(cur_p.add(j));
                let gf2_j = _mm256_loadu_pd(ngf2_p.add(j));
                let gf2_jm1 = _mm256_loadu_pd(ngf2_p.add(j - 1));

                let g3 = _mm256_add_pd(_mm256_mul_pd(vfg1, gf2_j), mj);
                let g4 = _mm256_add_pd(_mm256_mul_pd(vog1, gf2_jm1), pw);
                let t_mj = cmp_upd!(g4, mj);
                let mj_new = _mm256_add_pd(_mm256_blendv_pd(mj, g4, t_mj), vzero);
                let mpj_new = _mm256_blendv_pd(mpj, vim1, t_mj);
                _mm256_storeu_pd(mj_p.add(j), mj_new);
                _mm_storeu_si128(mpj_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(mpj_new));

                let g2 = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(og2_p.add(j)), vgf1p), pw);
                let g2c = _mm256_add_pd(g2, vzero);
                let ix = _mm256_sub_pd(jv, vone);

                let av1 = _mm256_permute4x64_pd::<0x90>(g2c);
                let ax1 = _mm256_permute4x64_pd::<0x90>(ix);
                let t1 = cmp_upd!(g2c, av1);
                let sv1 = _mm256_blendv_pd(av1, g2c, t1);
                let sx1 = _mm256_blendv_pd(ax1, ix, t1);

                let av2 = _mm256_permute4x64_pd::<0x44>(sv1);
                let ax2 = _mm256_permute4x64_pd::<0x44>(sx1);
                let t2 = cmp_upd!(sv1, av2);
                let sv = _mm256_blendv_pd(av2, sv1, t2);
                let sx = _mm256_blendv_pd(ax2, sx1, t2);

                let pv = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sv), cv);
                let px = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sx), cx);
                let te = cmp_upd!(pv, cv);
                let ev = _mm256_blendv_pd(cv, pv, te);
                let ex = _mm256_blendv_pd(cx, px, te);

                let bv = _mm256_permute4x64_pd::<0xFF>(sv);
                let bx = _mm256_permute4x64_pd::<0xFF>(sx);
                let tc = cmp_upd!(bv, cv);
                cv = _mm256_add_pd(_mm256_blendv_pd(cv, bv, tc), vzero);
                cx = _mm256_blendv_pd(cx, bx, tc);

                let gg = _mm256_add_pd(_mm256_mul_pd(_mm256_loadu_pd(fg2_p.add(j - 1)), vgf1), ev);
                let tg = _mm256_cmp_pd::<_CMP_GT_OQ>(gg, pw);
                let wv = _mm256_blendv_pd(pw, gg, tg);
                let ijvv = _mm256_blendv_pd(vzero, _mm256_sub_pd(ex, jv), tg);
                let t3 = _mm256_cmp_pd::<_CMP_GT_OQ>(g3, wv);
                let wv = _mm256_blendv_pd(wv, g3, t3);
                let ijvv = _mm256_blendv_pd(ijvv, _mm256_sub_pd(vi, mpj), t3);

                _mm256_storeu_pd(cur_p.add(j), _mm256_add_pd(base, wv));
                _mm_storeu_si128(ijp_band_row.add(j - j_base) as *mut __m128i, _mm256_cvttpd_epi32(ijvv));

                jv = _mm256_add_pd(jv, vfour);
                j += 4;
            }
            mi_v = _mm256_cvtsd_f64(cv);
            mpi_v = _mm256_cvtsd_f64(cx) as i32;
        }

        while j < jb {
            let pw = *prev_p.add(j - 1);
            adp_cell_scalar::<STRICT>(
                i, j, j_base, pw, ijp_band_row, cur_p, og2_p, fg2_p, mj_p, mpj_p, ngf2_p,
                gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, &mut mi_v, &mut mpi_v,
            );
            j += 1;
        }
    }

    *mi = mi_v;
    *mpi = mpi_v;
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn adp_cell_scalar<const STRICT: bool>(
    i: usize,
    j: usize,
    j_base: usize,
    pw: f64,
    ijp_band_row: *mut i32,
    cur_p: *mut f64,
    og2_p: *const f64,
    fg2_p: *const f64,
    mj_p: *mut f64,
    mpj_p: *mut i32,
    ngf2_p: *const f64,
    gf1_i: f64,
    gf1_im1: f64,
    fgcp1_im1: f64,
    ogcp1_i: f64,
    mi_v: &mut f64,
    mpi_v: &mut i32,
) {
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        let gf2_j = *ngf2_p.add(j);
        let gf2_jm1 = *ngf2_p.add(j - 1);
        let mut wm = pw;
        let mut trace = 0i32;

        let g_jskip = *fg2_p.add(j - 1) * gf1_i + *mi_v;
        if g_jskip > wm {
            wm = g_jskip;
            trace = -(j as i32 - *mpi_v);
        }

        let g = *og2_p.add(j) * gf1_im1 + pw;
        if if STRICT { g > *mi_v } else { g >= *mi_v } {
            *mi_v = g;
            *mpi_v = (j - 1) as i32;
        }
        *mi_v += 0.0;

        let mj_j = *mj_p.add(j);
        let g_iskip = fgcp1_im1 * gf2_j + mj_j;
        if g_iskip > wm {
            wm = g_iskip;
            trace = i as i32 - *mpj_p.add(j);
        }

        let g4 = ogcp1_i * gf2_jm1 + pw;
        if if STRICT { g4 > mj_j } else { g4 >= mj_j } {
            *mj_p.add(j) = g4 + 0.0;
            *mpj_p.add(j) = (i - 1) as i32;
        } else {
            *mj_p.add(j) = mj_j + 0.0;
        }

        *ijp_band_row.add(j - j_base) = trace;
        *cur_p.add(j) += wm;
    }
}

pub const ADPB_MAXB: usize = 32;

/// Band-major traceback descriptor for a tiled DP, storing band `b`'s columns
/// `j_bounds[b]..j_bounds[b + 1]` contiguously in the caller's pooled `ijp`
/// buffer so concurrent bands never share cache lines or DRAM write streams.
#[derive(Clone, Copy)]
pub struct TiledIjp {
    pub nb: usize,
    pub j_bounds: [usize; ADPB_MAXB + 1],
    pub band_off: [usize; ADPB_MAXB],
    pub band_w: [usize; ADPB_MAXB],
}

impl TiledIjp {
    #[inline]
    fn find_band(&self, j: usize) -> usize {
        let mut b = 0usize;
        while b + 1 < self.nb && j >= self.j_bounds[b + 1] {
            b += 1;
        }
        b
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize, ijp: &[i32]) -> i32 {
        if i == 0 {
            return -(j as i32 + 1);
        }
        if j == 0 {
            return i as i32 + 1;
        }
        let b = self.find_band(j);
        let idx = self.band_off[b] + i * self.band_w[b] + (j - self.j_bounds[b]);
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        unsafe { *ijp.get_unchecked(idx) }
    }

    #[inline]
    pub fn set(&self, i: usize, j: usize, ijp: &mut [i32], val: i32) {
        let b = self.find_band(j);
        let idx = self.band_off[b] + i * self.band_w[b] + (j - self.j_bounds[b]);
        ijp[idx] = val;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TileMode {
    Off,
    Auto,
    Force,
}

#[inline]
fn tile_mode() -> TileMode {
    static MODE: OnceLock<TileMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("FASTBIO_MAFFT_TILE").as_deref() {
        Ok("0") | Ok("false") | Ok("off") => TileMode::Off,
        Ok("force") | Ok("always") => TileMode::Force,
        _ => TileMode::Auto,
    })
}

/// Fast pre-check before allocating or scanning `prof1` finiteness for tiled DP.
#[inline]
pub fn should_try_tiled(nrows: usize, m: usize) -> bool {
    match tile_mode() {
        TileMode::Off => false,
        TileMode::Force => nrows >= 2 && m >= 64,
        TileMode::Auto => {
            if nrows < 2 || m < 96 {
                return false;
            }
            let cells = nrows.saturating_mul(m);
            let idle = crate::dphelp::idle_helpers();
            if idle > 0 {
                cells >= 2_000_000
            } else {
                cells >= 4_000_000 && crate::dphelp::is_critical()
            }
        }
    }
}

/// Wavefront-tiled AVX2 profile DP (`Adp_tiled` from `yih0nk/fast-mafft` v10)
/// cooperating with idle or critical-path workers in [`crate::dphelp::DpHelpPool`].
///
/// Computes rows `1..=nrows` (`nrows = lasti - 1`) bitwise identically to the
/// serial AVX2/scalar recurrence:
/// - `wb0` initially holds row `0` (`currentw[0..=m]`), and on return row
///   `nrows` resides in `wb0` if `(nrows & 1) == 0` else `wb1`.
/// - `mj[1..=m]`, `mpj[1..=m]`, and `lastverticalw[1..=nrows]` are updated in
///   place.
/// - Traceback codes are written in band-major layout into `ijp` and described
///   by the returned [`TiledIjp`].
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
pub unsafe fn adp_tiled_avx2<const STRICT: bool>(
    n: usize,
    m: usize,
    nrows: usize,
    nalpha: usize,
    matrix: &[Vec<f64>],
    prof1_freqs: &[Vec<f64>],
    prof1_ngf: &[f64],
    boundary_tail1: f64,
    dense_cpmx2: &DenseCpmx2,
    wb0: &mut [f64],
    wb1: &mut [f64],
    mj: &mut [f64],
    mpj: &mut [i32],
    ijp: &mut Vec<i32>,
    ogcp1: &[f64],
    fgcp1: &[f64],
    ogcp2: &[f64],
    fgcp2: &[f64],
    ngf2: &[f64],
    initverticalw: &[f64],
    lastverticalw: &mut [f64],
) -> Option<TiledIjp> {
    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        adp_tiled_avx2_with_mincells::<STRICT>(
            n, m, nrows, nalpha, matrix, prof1_freqs, prof1_ngf, boundary_tail1, dense_cpmx2,
            wb0, wb1, mj, mpj, ijp, ogcp1, fgcp1, ogcp2, fgcp2, ngf2, initverticalw,
            lastverticalw, 2_000_000,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn adp_tiled_avx2_with_mincells<const STRICT: bool>(
    n: usize,
    m: usize,
    nrows: usize,
    nalpha: usize,
    matrix: &[Vec<f64>],
    prof1_freqs: &[Vec<f64>],
    prof1_ngf: &[f64],
    boundary_tail1: f64,
    dense_cpmx2: &DenseCpmx2,
    wb0: &mut [f64],
    wb1: &mut [f64],
    mj: &mut [f64],
    mpj: &mut [i32],
    ijp: &mut Vec<i32>,
    ogcp1: &[f64],
    fgcp1: &[f64],
    ogcp2: &[f64],
    fgcp2: &[f64],
    ngf2: &[f64],
    initverticalw: &[f64],
    lastverticalw: &mut [f64],
    min_cells: usize,
) -> Option<TiledIjp> {
    use std::sync::atomic::{AtomicI32, AtomicU8, AtomicUsize, Ordering};

    if nrows < 2 {
        return None;
    }
    let mode = tile_mode();
    if mode == TileMode::Off {
        return None;
    }
    let force = mode == TileMode::Force;
    let idle = crate::dphelp::idle_helpers();
    let cells = nrows.saturating_mul(m);
    if !force && cells < min_cells {
        return None;
    }
    let crit = !force && idle < 7 && cells >= (min_cells * 2) && crate::dphelp::is_critical();
    if !force && idle == 0 && !crit {
        return None;
    }

    let minw = if force {
        32usize
    } else if idle >= 12 {
        48usize
    } else if idle >= 4 || crit {
        96usize
    } else {
        192usize
    };
    if m < 2 * minw {
        return None;
    }
    let maxb = ADPB_MAXB.min(m / minw);
    let mut nb = if force {
        maxb.min(crate::dphelp::pool_threads().max(4))
    } else {
        maxb.min(1 + idle.max(1))
    };
    if crit {
        nb = nb.max(maxb.min(8));
    }
    if nb < 2 {
        return None;
    }

    // Partition columns 1..=m into nb bands with 16-column-aligned inner cuts
    // (128-byte = 2 cache lines between adjacent bands' f64 rows, zero false sharing).
    let mut j_bounds = [0usize; ADPB_MAXB + 1];
    for b in 0..=nb {
        j_bounds[b] = 1 + (m * b) / nb;
    }
    for b in 1..nb {
        let mut jb = (j_bounds[b] + 8) & !15;
        if jb <= j_bounds[b - 1] {
            jb = j_bounds[b - 1] + 16;
        }
        j_bounds[b] = jb;
    }
    if (1..nb).any(|b| j_bounds[b] >= j_bounds[b + 1]) {
        for b in 0..=nb {
            j_bounds[b] = 1 + (m * b) / nb;
        }
    }

    // Carve band-major traceback regions from the pooled `ijp` Vec (rows 0..=nrows+1).
    let mut band_off = [0usize; ADPB_MAXB];
    let mut band_w = [0usize; ADPB_MAXB];
    let mut off = 0usize;
    for b in 0..nb {
        let w = j_bounds[b + 1] - j_bounds[b];
        band_w[b] = w;
        band_off[b] = off;
        off += (nrows + 2) * w;
        off = (off + 15) & !15;
    }
    if ijp.len() < off {
        ijp.resize(off, 0);
    }

    let tiled_ijp = TiledIjp { nb, j_bounds, band_off, band_w };

    #[repr(align(64))]
    struct BandState {
        done: AtomicUsize,
        busy: AtomicU8,
    }
    let bands: Vec<BandState> = (0..nb)
        .map(|_| BandState { done: AtomicUsize::new(0), busy: AtomicU8::new(0) })
        .collect();

    // Pre-allocated cross-band boundary handoff arrays indexed by b*(nrows+1) + i
    let nr1 = nrows + 1;
    let mut bw = vec![0.0f64; nb * nr1];
    let mut bmi = vec![0.0f64; nb * nr1];
    let mut bmpi = vec![0i32; nb * nr1];
    for b in 1..nb {
        bw[b * nr1] = wb0[j_bounds[b] - 1];
    }

    // Chunked parallel per-row scarr + rmask setup (chunk = 64 rows)
    const SCH: usize = 64;
    let nchunks = nrows.div_ceil(SCH);
    let mut scarr_all = vec![0.0f64; nr1 * nalpha];
    let mut rmask_all = vec![0u32; nr1];
    let chunk_ready: Vec<AtomicU8> = (0..nchunks).map(|_| AtomicU8::new(0)).collect();
    let setup_next = AtomicUsize::new(0);

    #[inline]
    fn adpb_wait(spins: &mut u32) {
        *spins += 1;
        let s = *spins;
        if s <= 256 {
            for _ in 0..4 {
                std::hint::spin_loop();
            }
        } else if s <= 1024 {
            std::thread::yield_now();
        } else {
            let ns = if s <= 1200 { 50_000 } else { 200_000 };
            std::thread::sleep(std::time::Duration::from_nanos(ns));
        }
    }

    struct TiledCtx<'a> {
        n: usize,
        m: usize,
        nrows: usize,
        nalpha: usize,
        nb: usize,
        r_wave: usize,
        batch: usize,
        claimcap: usize,
        j_bounds: [usize; ADPB_MAXB + 1],
        band_off: [usize; ADPB_MAXB],
        band_w: [usize; ADPB_MAXB],
        matrix: &'a [Vec<f64>],
        prof1_freqs: &'a [Vec<f64>],
        prof1_ngf: &'a [f64],
        boundary_tail1: f64,
        dense_cpmx2: &'a DenseCpmx2,
        wb0_p: *mut f64,
        wb1_p: *mut f64,
        mj_p: *mut f64,
        mpj_p: *mut i32,
        ijp_p: *mut i32,
        ogcp1_p: *const f64,
        fgcp1_p: *const f64,
        ogcp2_p: *const f64,
        fgcp2_p: *const f64,
        ngf2_p: *const f64,
        initverticalw_p: *const f64,
        lastverticalw_p: *mut f64,
        bw_p: *mut f64,
        bmi_p: *mut f64,
        bmpi_p: *mut i32,
        scarr_p: *mut f64,
        rmask_p: *mut u32,
        chunk_ready: &'a [AtomicU8],
        setup_next: &'a AtomicUsize,
        bands: &'a [BandState],
        _dummy: AtomicI32,
    }
    unsafe impl Sync for TiledCtx<'_> {}

    fn pick_band(ctx: &TiledCtx<'_>) -> isize {
        let mut best: isize = -1;
        let mut bestkey = usize::MAX;
        let mut alldone = true;
        for b in 0..ctx.nb {
            let d = ctx.bands[b].done.load(Ordering::Acquire);
            if d >= ctx.nrows {
                continue;
            }
            alldone = false;
            if ctx.bands[b].busy.load(Ordering::Relaxed) != 0 {
                continue;
            }
            let avail = if b > 0 {
                ctx.bands[b - 1].done.load(Ordering::Acquire)
            } else {
                ctx.nrows
            };
            if avail <= d || (avail - d < ctx.batch && avail < ctx.nrows) {
                continue;
            }
            let key = d / ctx.r_wave + b;
            if best < 0 || key < bestkey {
                best = b as isize;
                bestkey = key;
            }
        }
        if alldone { -2 } else { best }
    }

    fn all_owned(ctx: &TiledCtx<'_>) -> bool {
        for b in 0..ctx.nb {
            if ctx.bands[b].done.load(Ordering::Acquire) < ctx.nrows
                && ctx.bands[b].busy.load(Ordering::Relaxed) == 0
            {
                return false;
            }
        }
        true
    }

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe fn run_band_row<const STRICT: bool>(ctx: &TiledCtx<'_>, b: usize, i: usize) {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        unsafe {
            if b == 0 {
                let c = (i - 1) / SCH;
                let mut sp = 0u32;
                while ctx.chunk_ready[c].load(Ordering::Acquire) == 0 {
                    adpb_wait(&mut sp);
                }
            }
            let j0 = ctx.j_bounds[b];
            let j1 = ctx.j_bounds[b + 1];
            let jm = j1.min(ctx.m);
            let prew = if ((i - 1) & 1) == 0 { ctx.wb0_p } else { ctx.wb1_p };
            let curw = if (i & 1) == 0 { ctx.wb0_p } else { ctx.wb1_p };
            let ijp_row = ctx.ijp_p.add(ctx.band_off[b] + i * ctx.band_w[b]);
            let rmask = *ctx.rmask_p.add(i);
            let scarr_row = std::slice::from_raw_parts(ctx.scarr_p.add(i * ctx.nalpha), ctx.nalpha);

            if jm > j0 {
                let cur_slice = std::slice::from_raw_parts_mut(curw, ctx.m + 1);
                mrowblk_avx2_range(ctx.dense_cpmx2, scarr_row, rmask, j0, jm, cur_slice);
            }
            if j1 > ctx.m {
                *curw.add(ctx.m) = 0.0;
            }

            let gf1_im1 = *ctx.prof1_ngf.get_unchecked(i - 1);
            let gf1_i = if i < ctx.n {
                *ctx.prof1_ngf.get_unchecked(i)
            } else {
                ctx.boundary_tail1
            };
            let fgcp1_im1 = *ctx.fgcp1_p.add(i - 1);
            let ogcp1_i = *ctx.ogcp1_p.add(i);

            let nr1 = ctx.nrows + 1;
            let (mut mi, mut mpi, ja);
            if b == 0 {
                *prew = *ctx.initverticalw_p.add(i - 1);
                *curw = *ctx.initverticalw_p.add(i);
                mi = *ctx.ogcp2_p.add(1) * gf1_im1 + *prew;
                mpi = 0;
                ja = 1;
            } else {
                mi = *ctx.bmi_p.add(b * nr1 + i);
                mpi = *ctx.bmpi_p.add(b * nr1 + i);
                let pw = *ctx.bw_p.add(b * nr1 + (i - 1));
                adp_cell_scalar::<STRICT>(
                    i, j0, j0, pw, ijp_row, curw, ctx.ogcp2_p, ctx.fgcp2_p,
                    ctx.mj_p, ctx.mpj_p, ctx.ngf2_p,
                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, &mut mi, &mut mpi,
                );
                ja = j0 + 1;
            }
            if ja < j1 {
                adp_row_avx2_range::<STRICT>(
                    ja, j1, j0, i, ijp_row, curw, prew,
                    ctx.ogcp2_p, ctx.fgcp2_p, ctx.mj_p, ctx.mpj_p, ctx.ngf2_p,
                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, &mut mi, &mut mpi,
                );
            }
            if b + 1 < ctx.nb {
                let nxt = (b + 1) * nr1 + i;
                *ctx.bw_p.add(nxt) = *curw.add(j1 - 1);
                *ctx.bmi_p.add(nxt) = mi;
                *ctx.bmpi_p.add(nxt) = mpi;
            }
            if j0 <= ctx.m - 1 && ctx.m - 1 < j1 {
                *ctx.lastverticalw_p.add(i) = *curw.add(ctx.m - 1);
            }
        }
    }

    fn worker_fn<const STRICT: bool>(raw: *const (), hid: usize) {
        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
        let ctx = unsafe { &*(raw as *const TiledCtx<'_>) };
        let helper = hid != 0;

        // Parallel chunked row scarr setup
        loop {
            let k = ctx.setup_next.fetch_add(SCH, Ordering::Relaxed);
            if k >= ctx.nrows {
                break;
            }
            let hi = (k + SCH).min(ctx.nrows);
            for i in (k + 1)..=hi {
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                let scarr_row = unsafe {
                    std::slice::from_raw_parts_mut(ctx.scarr_p.add(i * ctx.nalpha), ctx.nalpha)
                };
                if i < ctx.n {
                    let (rmask, _) = compute_scarr_and_mask(
                        &ctx.prof1_freqs[i], ctx.matrix, ctx.nalpha, scarr_row,
                    );
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe { *ctx.rmask_p.add(i) = rmask; }
                } else {
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe { *ctx.rmask_p.add(i) = 0; }
                }
            }
            ctx.chunk_ready[k / SCH].store(1, Ordering::Release);
        }

        let mut spins = 0u32;
        let mut cur: Option<usize> = None;
        loop {
            let b = match cur {
                Some(b) => b,
                None => {
                    let best = pick_band(ctx);
                    if best == -2 {
                        break;
                    }
                    if best < 0 {
                        if helper && all_owned(ctx) {
                            break;
                        }
                        adpb_wait(&mut spins);
                        continue;
                    }
                    let bu = best as usize;
                    if ctx.bands[bu]
                        .busy
                        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                        .is_err()
                    {
                        continue;
                    }
                    spins = 0;
                    cur = Some(bu);
                    bu
                }
            };

            let d = ctx.bands[b].done.load(Ordering::Acquire);
            if d >= ctx.nrows {
                ctx.bands[b].busy.store(0, Ordering::Release);
                cur = None;
                continue;
            }
            let avail = if b > 0 {
                ctx.bands[b - 1].done.load(Ordering::Acquire)
            } else {
                ctx.nrows
            };
            if avail > d && (avail - d >= ctx.batch || avail >= ctx.nrows) {
                let end = avail.min(d + ctx.claimcap);
                for i in (d + 1)..=end {
                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe { run_band_row::<STRICT>(ctx, b, i); }
                    ctx.bands[b].done.store(i, Ordering::Release);
                }
                spins = 0;
                if end < d + ctx.claimcap {
                    continue;
                }
                ctx.bands[b].busy.store(0, Ordering::Release);
                cur = None;
                continue;
            }
            if (spins & 15) == 0 {
                let best = pick_band(ctx);
                if best >= 0 {
                    let bu = best as usize;
                    if ctx.bands[bu]
                        .busy
                        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                    {
                        ctx.bands[b].busy.store(0, Ordering::Release);
                        cur = Some(bu);
                        spins = 0;
                        continue;
                    }
                }
            }
            adpb_wait(&mut spins);
        }
    }

    let r_wave = (24576 / (m / nb).max(1)).max(8);
    let ctx = TiledCtx {
        n,
        m,
        nrows,
        nalpha,
        nb,
        r_wave,
        batch: 8,
        claimcap: 256,
        j_bounds,
        band_off,
        band_w,
        matrix,
        prof1_freqs,
        prof1_ngf,
        boundary_tail1,
        dense_cpmx2,
        wb0_p: wb0.as_mut_ptr(),
        wb1_p: wb1.as_mut_ptr(),
        mj_p: mj.as_mut_ptr(),
        mpj_p: mpj.as_mut_ptr(),
        ijp_p: ijp.as_mut_ptr(),
        ogcp1_p: ogcp1.as_ptr(),
        fgcp1_p: fgcp1.as_ptr(),
        ogcp2_p: ogcp2.as_ptr(),
        fgcp2_p: fgcp2.as_ptr(),
        ngf2_p: ngf2.as_ptr(),
        initverticalw_p: initverticalw.as_ptr(),
        lastverticalw_p: lastverticalw.as_mut_ptr(),
        bw_p: bw.as_mut_ptr(),
        bmi_p: bmi.as_mut_ptr(),
        bmpi_p: bmpi.as_mut_ptr(),
        scarr_p: scarr_all.as_mut_ptr(),
        rmask_p: rmask_all.as_mut_ptr(),
        chunk_ready: &chunk_ready,
        setup_next: &setup_next,
        bands: &bands,
        _dummy: AtomicI32::new(0),
    };

    crate::dphelp::run_on_current_pool(&ctx, worker_fn::<STRICT>, nb - 1, crit);
    Some(tiled_ijp)
}

/// Vectorized 4-lane AVX2 inner `j` loop for pairwise `G__align11` (`global.rs`,
/// `gdpvec_body.h`) when `!try_warp && f_ext == 0.0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
pub unsafe fn gdp_row_avx2(
    last_j: usize,
    i: usize,
    f_open: f64,
    ijp_row: &mut [i32],
    cur: &mut [f64],
    prev: &[f64],
    m_s: &mut [f64],
    mp_s: &mut [i32],
    mi: &mut f64,
    mpi: &mut i32,
) {
    use std::arch::x86_64::*;

    let mut mi_v = *mi;
    let mut mpi_v = *mpi;
    let mut j = 1usize;

    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
    unsafe {
        if last_j >= 5 {
            let vzero = _mm256_setzero_pd();
            let vone = _mm256_set1_pd(1.0);
            let vfour = _mm256_set1_pd(4.0);
            let vfp = _mm256_set1_pd(f_open);
            let vi = _mm256_set1_pd(i as f64);
            let vim1 = _mm256_set1_pd((i - 1) as f64);

            let mut cv = _mm256_set1_pd(mi_v);
            let mut cx = _mm256_set1_pd(mpi_v as f64);
            let mut jv = _mm256_setr_pd(1.0, 2.0, 3.0, 4.0);

            let prev_p = prev.as_ptr();
            let cur_p = cur.as_mut_ptr();
            let m_p = m_s.as_mut_ptr();
            let mp_p = mp_s.as_mut_ptr();
            let ijp_p = ijp_row.as_mut_ptr();

            while j + 4 <= last_j {
                let mj = _mm256_loadu_pd(m_p.add(j));
                let pw = _mm256_loadu_pd(prev_p.add(j - 1));
                let mpj = _mm256_cvtepi32_pd(_mm_loadu_si128(mp_p.add(j) as *const __m128i));
                let base = _mm256_loadu_pd(cur_p.add(j));

                let cw = _mm256_add_pd(mj, vfp);
                let t_mj = _mm256_cmp_pd::<_CMP_GE_OQ>(pw, mj);
                let mnew = _mm256_add_pd(_mm256_blendv_pd(mj, pw, t_mj), vzero);
                let mpnew = _mm256_blendv_pd(mpj, vim1, t_mj);
                _mm256_storeu_pd(m_p.add(j), mnew);
                _mm_storeu_si128(mp_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(mpnew));

                let pc = _mm256_add_pd(pw, vzero);
                let ix = _mm256_sub_pd(jv, vone);

                let av1 = _mm256_permute4x64_pd::<0x90>(pc);
                let ax1 = _mm256_permute4x64_pd::<0x90>(ix);
                let t1 = _mm256_cmp_pd::<_CMP_GE_OQ>(pc, av1);
                let sv1 = _mm256_blendv_pd(av1, pc, t1);
                let sx1 = _mm256_blendv_pd(ax1, ix, t1);

                let av2 = _mm256_permute4x64_pd::<0x44>(sv1);
                let ax2 = _mm256_permute4x64_pd::<0x44>(sx1);
                let t2 = _mm256_cmp_pd::<_CMP_GE_OQ>(sv1, av2);
                let sv = _mm256_blendv_pd(av2, sv1, t2);
                let sx = _mm256_blendv_pd(ax2, sx1, t2);

                let pv = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sv), cv);
                let px = _mm256_blend_pd::<0b0001>(_mm256_permute4x64_pd::<0x90>(sx), cx);
                let te = _mm256_cmp_pd::<_CMP_GE_OQ>(pv, cv);
                let ev = _mm256_blendv_pd(cv, pv, te);
                let ex = _mm256_blendv_pd(cx, px, te);

                let bv = _mm256_permute4x64_pd::<0xFF>(sv);
                let bx = _mm256_permute4x64_pd::<0xFF>(sx);
                let tc = _mm256_cmp_pd::<_CMP_GE_OQ>(bv, cv);
                cv = _mm256_add_pd(_mm256_blendv_pd(cv, bv, tc), vzero);
                cx = _mm256_blendv_pd(cx, bx, tc);

                let gg = _mm256_add_pd(ev, vfp);
                let tg = _mm256_cmp_pd::<_CMP_GT_OQ>(gg, pw);
                let wv = _mm256_blendv_pd(pw, gg, tg);
                let ijvv = _mm256_blendv_pd(vzero, _mm256_sub_pd(ex, jv), tg);
                let t3 = _mm256_cmp_pd::<_CMP_GT_OQ>(cw, wv);
                let wv = _mm256_blendv_pd(wv, cw, t3);
                let ijvv = _mm256_blendv_pd(ijvv, _mm256_sub_pd(vi, mpj), t3);

                _mm256_storeu_pd(cur_p.add(j), _mm256_add_pd(base, wv));
                _mm_storeu_si128(ijp_p.add(j) as *mut __m128i, _mm256_cvttpd_epi32(ijvv));

                jv = _mm256_add_pd(jv, vfour);
                j += 4;
            }
            mi_v = _mm256_cvtsd_f64(cv);
            mpi_v = _mm256_cvtsd_f64(cx) as i32;
        }

        while j < last_j {
            let prev_diag = *prev.get_unchecked(j - 1);
            let mut wm = prev_diag;
            let mut trace = 0i32;
            let g = mi_v + f_open;
            if g > wm {
                wm = g;
                trace = -((j as i32) - mpi_v);
            }
            if prev_diag >= mi_v {
                mi_v = prev_diag;
                mpi_v = (j as i32) - 1;
            }
            mi_v += 0.0;
            let mj_j = *m_s.get_unchecked(j);
            let g = mj_j + f_open;
            if g > wm {
                wm = g;
                trace = (i as i32) - *mp_s.get_unchecked(j);
            }
            if prev_diag >= mj_j {
                *m_s.get_unchecked_mut(j) = prev_diag + 0.0;
                *mp_s.get_unchecked_mut(j) = (i as i32) - 1;
            } else {
                *m_s.get_unchecked_mut(j) = mj_j + 0.0;
            }
            *ijp_row.get_unchecked_mut(j) = trace;
            *cur.get_unchecked_mut(j) += wm;
            j += 1;
        }
    }

    *mi = mi_v;
    *mpi = mpi_v;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adp_and_mrowblk_avx2_match_scalar_bitwise_including_ties() {
        #[cfg(target_arch = "x86_64")]
        if !simd_dp_enabled() {
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        return;

        #[cfg(target_arch = "x86_64")]
        {
            let nalpha = 20usize;
            let mut matrix = vec![vec![0.0f64; nalpha]; nalpha];
            let mut seed = 0x55aa_1337u32;
            let mut next_u32 = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            };
            for a in 0..nalpha {
                for b in 0..nalpha {
                    matrix[a][b] = ((next_u32() % 21) as i32 - 10) as f64 * 10.0;
                }
            }

            // Test multiple lengths covering all 16/8/4/tail remainders
            for &m in &[1usize, 3, 4, 5, 7, 8, 15, 16, 17, 31, 35, 67] {
                let mut freqs2 = vec![vec![0.0f64; nalpha]; m];
                for j in 0..m {
                    for _ in 0..3 {
                        let u = (next_u32() as usize) % nalpha;
                        freqs2[j][u] += 0.25;
                    }
                }
                let mut dense = DenseCpmx2::new();
                dense.build(&freqs2, m, nalpha);

                let mut f1 = vec![0.0f64; nalpha];
                for u in 0..nalpha {
                    if (next_u32() & 3) == 0 {
                        f1[u] = ((next_u32() % 5) as f64) * 0.25;
                    }
                }
                let mut scarr = vec![0.0f64; nalpha];
                let (rowmask, finite) = compute_scarr_and_mask(&f1, &matrix, nalpha, &mut scarr);
                assert!(finite);

                // Scalar match_calc_row reference
                let mut out_scalar = vec![0.0f64; m + 1];
                for j in 0..m {
                    let mut acc = 0.0f64;
                    for u in 0..nalpha {
                        let v = freqs2[j][u];
                        if v != 0.0 {
                            acc = mafft_types::fp::fmadd(scarr[u], v, acc);
                        }
                    }
                    out_scalar[j] = acc;
                }
                let mut out_avx2 = vec![0.0f64; m + 1];
                // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                unsafe {
                    mrowblk_avx2(&dense, &scarr, rowmask, &mut out_avx2[..m]);
                }
                for j in 0..m {
                    assert_eq!(
                        out_avx2[j].to_bits(),
                        out_scalar[j].to_bits(),
                        "mrowblk mismatch m={m} j={j}"
                    );
                }

                // Now test adp_row_avx2 for both STRICT=false and STRICT=true with forced ties
                for strict in [false, true] {
                    let mut prev = vec![0.0f64; m + 1];
                    let mut og2 = vec![0.0f64; m + 1];
                    let mut fg2 = vec![0.0f64; m + 1];
                    let mut ngf2 = vec![0.0f64; m + 1];
                    let mut mj_a = vec![0.0f64; m + 1];
                    let mut mpj_a = vec![0i32; m + 1];
                    for j in 0..=m {
                        // Small quantized integers force frequent exact ties!
                        prev[j] = ((next_u32() % 5) as i32 - 2) as f64 * 10.0;
                        og2[j] = -((next_u32() % 3) as f64) * 5.0;
                        fg2[j] = -((next_u32() % 3) as f64) * 5.0;
                        ngf2[j] = ((next_u32() % 4) as f64 + 1.0) * 0.25;
                        mj_a[j] = ((next_u32() % 5) as i32 - 2) as f64 * 10.0;
                        mpj_a[j] = (next_u32() % 5) as i32;
                    }
                    og2[m] = 0.0;

                    let mut cur_a = out_scalar.clone();
                    let mut cur_b = out_scalar.clone();
                    let mut mj_b = mj_a.clone();
                    let mut mpj_b = mpj_a.clone();
                    let mut ijp_a = vec![0i32; m + 1];
                    let mut ijp_b = vec![0i32; m + 1];
                    let gf1_i = 0.75;
                    let gf1_im1 = 0.5;
                    let fgcp1_im1 = -10.0;
                    let ogcp1_i = -10.0;
                    let i = 7usize;

                    let mut mi_a = og2[1] * gf1_im1 + prev[0];
                    let mut mpi_a = 0i32;
                    let mut mi_b = mi_a;
                    let mut mpi_b = 0i32;

                    // Scalar reference
                    for j in 1..=m {
                        let pw = prev[j - 1];
                        let mut wm = pw;
                        let mut tr = 0i32;
                        let g_j = fg2[j - 1] * gf1_i + mi_a;
                        if g_j > wm {
                            wm = g_j;
                            tr = -(j as i32 - mpi_a);
                        }
                        let g = og2[j] * gf1_im1 + pw;
                        if if strict { g > mi_a } else { g >= mi_a } {
                            mi_a = g;
                            mpi_a = (j - 1) as i32;
                        }
                        mi_a += 0.0;
                        let mj_j = mj_a[j];
                        let g_i = fgcp1_im1 * ngf2[j] + mj_j;
                        if g_i > wm {
                            wm = g_i;
                            tr = i as i32 - mpj_a[j];
                        }
                        let g4 = ogcp1_i * ngf2[j - 1] + pw;
                        if if strict { g4 > mj_j } else { g4 >= mj_j } {
                            mj_a[j] = g4;
                            mpj_a[j] = (i - 1) as i32;
                        }
                        mj_a[j] += 0.0;
                        ijp_a[j] = tr;
                        cur_a[j] += wm;
                    }

                    // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                    unsafe {
                        if strict {
                            adp_row_avx2::<true>(
                                m, i, &mut ijp_b, &mut cur_b, &prev, &og2, &fg2,
                                &mut mj_b, &mut mpj_b, &ngf2, gf1_i, gf1_im1,
                                fgcp1_im1, ogcp1_i, &mut mi_b, &mut mpi_b,
                            );
                        } else {
                            adp_row_avx2::<false>(
                                m, i, &mut ijp_b, &mut cur_b, &prev, &og2, &fg2,
                                &mut mj_b, &mut mpj_b, &ngf2, gf1_i, gf1_im1,
                                fgcp1_im1, ogcp1_i, &mut mi_b, &mut mpi_b,
                            );
                        }
                    }

                    assert_eq!(mi_a.to_bits(), mi_b.to_bits(), "mi m={m} strict={strict}");
                    assert_eq!(mpi_a, mpi_b, "mpi m={m} strict={strict}");
                    for j in 1..=m {
                        assert_eq!(cur_a[j].to_bits(), cur_b[j].to_bits(), "cur m={m} j={j} strict={strict}");
                        assert_eq!(mj_a[j].to_bits(), mj_b[j].to_bits(), "mj m={m} j={j} strict={strict}");
                        assert_eq!(mpj_a[j], mpj_b[j], "mpj m={m} j={j} strict={strict}");
                        assert_eq!(ijp_a[j], ijp_b[j], "ijp m={m} j={j} strict={strict}");
                    }

                    // Verify adp_row_avx2_fused4 for 1..=4 active letters bitwise vs scalar
                    for nsel in 1usize..=4 {
                        let mut f1_s = vec![0.0f64; nalpha];
                        let mut sc_s = vec![0.0f64; nalpha];
                        let mut mask_s = 0u32;
                        for k in 0..nsel {
                            let u = (k * 3 + 1) % nalpha;
                            f1_s[u] = 0.25;
                            sc_s[u] = ((next_u32() % 9) as i32 - 4) as f64 * 5.0;
                            if sc_s[u] == 0.0 { sc_s[u] = 5.0; }
                            mask_s |= 1u32 << u;
                        }
                        let mut row_ref = vec![0.0f64; m + 1];
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe { mrowblk_avx2(&dense, &sc_s, mask_s, &mut row_ref[..m]); }
                        let mut cur_r = row_ref.clone();
                        let mut cur_f = vec![0.0f64; m + 1];
                        let mut mj_r = mj_a.clone();
                        let mut mj_f = mj_a.clone();
                        let mut mpj_r = mpj_a.clone();
                        let mut mpj_f = mpj_a.clone();
                        let mut ijp_r = vec![0i32; m + 1];
                        let mut ijp_f = vec![0i32; m + 1];
                        let mut mi_r = og2[1] * gf1_im1 + prev[0];
                        let mut mpi_r = 0i32;
                        let mut mi_f = mi_r;
                        let mut mpi_f = 0i32;
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            if strict {
                                adp_row_avx2::<true>(
                                    m, i, &mut ijp_r, &mut cur_r, &prev, &og2, &fg2,
                                    &mut mj_r, &mut mpj_r, &ngf2, gf1_i, gf1_im1,
                                    fgcp1_im1, ogcp1_i, &mut mi_r, &mut mpi_r,
                                );
                                adp_row_avx2_fused4::<true>(
                                    &dense, &sc_s, mask_s, m, i, &mut ijp_f, &mut cur_f,
                                    &prev, &og2, &fg2, &mut mj_f, &mut mpj_f, &ngf2,
                                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, &mut mi_f, &mut mpi_f,
                                );
                            } else {
                                adp_row_avx2::<false>(
                                    m, i, &mut ijp_r, &mut cur_r, &prev, &og2, &fg2,
                                    &mut mj_r, &mut mpj_r, &ngf2, gf1_i, gf1_im1,
                                    fgcp1_im1, ogcp1_i, &mut mi_r, &mut mpi_r,
                                );
                                adp_row_avx2_fused4::<false>(
                                    &dense, &sc_s, mask_s, m, i, &mut ijp_f, &mut cur_f,
                                    &prev, &og2, &fg2, &mut mj_f, &mut mpj_f, &ngf2,
                                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, &mut mi_f, &mut mpi_f,
                                );
                            }
                        }
                        assert_eq!(mi_r.to_bits(), mi_f.to_bits(), "fused4 mi m={m} nsel={nsel} strict={strict}");
                        assert_eq!(mpi_r, mpi_f, "fused4 mpi m={m} nsel={nsel} strict={strict}");
                        for j in 1..=m {
                            assert_eq!(cur_r[j].to_bits(), cur_f[j].to_bits(), "fused4 cur m={m} j={j} nsel={nsel} strict={strict}");
                            assert_eq!(mj_r[j].to_bits(), mj_f[j].to_bits(), "fused4 mj m={m} j={j} nsel={nsel} strict={strict}");
                            assert_eq!(mpj_r[j], mpj_f[j], "fused4 mpj m={m} j={j} nsel={nsel} strict={strict}");
                            assert_eq!(ijp_r[j], ijp_f[j], "fused4 ijp m={m} j={j} nsel={nsel} strict={strict}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn adp_tiled_avx2_matches_serial_bitwise_across_4_threads() {
        #[cfg(target_arch = "x86_64")]
        if !simd_dp_enabled() {
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        return;

        #[cfg(target_arch = "x86_64")]
        {
            let nalpha = 20usize;
            let n = 140usize;
            let m = 423usize; // non-multiple of 16 to exercise all band widths and tails
            let mut seed = 0x1234_5678u32;
            let mut next_u32 = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            };
            let mut matrix = vec![vec![0.0f64; nalpha]; nalpha];
            for a in 0..nalpha {
                for b in 0..nalpha {
                    matrix[a][b] = ((next_u32() % 11) as i32 - 5) as f64 * 10.0;
                }
            }
            let mut freqs1 = vec![vec![0.0f64; nalpha]; n];
            let mut freqs2 = vec![vec![0.0f64; nalpha]; m];
            for row in &mut freqs1 {
                for _ in 0..3 {
                    row[(next_u32() as usize) % nalpha] += 0.25;
                }
            }
            for col in &mut freqs2 {
                for _ in 0..3 {
                    col[(next_u32() as usize) % nalpha] += 0.25;
                }
            }
            let mut dense = DenseCpmx2::new();
            dense.build(&freqs2, m, nalpha);

            let og1: Vec<f64> = (0..=n).map(|i| if i < n { -((next_u32() % 3) as f64) * 5.0 } else { 0.0 }).collect();
            let fg1: Vec<f64> = (0..=n).map(|i| if i < n { -((next_u32() % 3) as f64) * 5.0 } else { 0.0 }).collect();
            let og2: Vec<f64> = (0..=m).map(|j| if j < m { -((next_u32() % 3) as f64) * 5.0 } else { 0.0 }).collect();
            let fg2: Vec<f64> = (0..=m).map(|j| if j < m { -((next_u32() % 3) as f64) * 5.0 } else { 0.0 }).collect();
            let ngf1: Vec<f64> = (0..n).map(|_| ((next_u32() % 4) as f64 + 1.0) * 0.25).collect();
            let ngf2: Vec<f64> = (0..=m).map(|_| ((next_u32() % 4) as f64 + 1.0) * 0.25).collect();
            let initv: Vec<f64> = (0..=n).map(|_| ((next_u32() % 5) as i32 - 2) as f64 * 10.0).collect();
            let row0: Vec<f64> = (0..=m).map(|_| ((next_u32() % 5) as i32 - 2) as f64 * 10.0).collect();
            let mj0: Vec<f64> = (0..=m).map(|j| if j > 0 { og1[1] * ngf2[j - 1] + row0[j - 1] } else { 0.0 }).collect();

            for &tail_gap in &[false, true] {
                let lasti = if tail_gap { n + 1 } else { n };
                let nrows = lasti - 1;
                for &strict in &[false, true] {
                    // Serial reference using adp_row_avx2
                    let stride = m + 1;
                    let mut s_cur = row0.clone();
                    let mut s_prev = vec![0.0f64; m + 1];
                    let mut s_mj = mj0.clone();
                    let mut s_mpj = vec![0i32; m + 1];
                    let mut s_ijp = vec![0i32; (n + 1) * stride];
                    let mut s_lastv = vec![0.0f64; n + 1];
                    s_lastv[0] = s_cur[m - 1];
                    let mut scarr = vec![0.0f64; nalpha];
                    for i in 1..lasti {
                        std::mem::swap(&mut s_prev, &mut s_cur);
                        s_prev[0] = initv[i - 1];
                        if i < n {
                            let (rmask, _) = compute_scarr_and_mask(&freqs1[i], &matrix, nalpha, &mut scarr);
                            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                            unsafe { mrowblk_avx2(&dense, &scarr, rmask, &mut s_cur[..m]); }
                        } else {
                            s_cur[..m].fill(0.0);
                        }
                        s_cur[m] = 0.0;
                        s_cur[0] = initv[i];
                        let gf1_im1 = ngf1[i - 1];
                        let gf1_i = if i < n { ngf1[i] } else { 1.0 };
                        let mut mi = og2[1] * gf1_im1 + s_prev[0];
                        let mut mpi = 0i32;
                        let row_ijp = &mut s_ijp[i * stride..(i + 1) * stride];
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        unsafe {
                            if strict {
                                adp_row_avx2::<true>(
                                    m, i, row_ijp, &mut s_cur, &s_prev, &og2, &fg2,
                                    &mut s_mj, &mut s_mpj, &ngf2, gf1_i, gf1_im1,
                                    fg1[i - 1], og1[i], &mut mi, &mut mpi,
                                );
                            } else {
                                adp_row_avx2::<false>(
                                    m, i, row_ijp, &mut s_cur, &s_prev, &og2, &fg2,
                                    &mut s_mj, &mut s_mpj, &ngf2, gf1_i, gf1_im1,
                                    fg1[i - 1], og1[i], &mut mi, &mut mpi,
                                );
                            }
                        }
                        s_lastv[i] = s_cur[m - 1];
                    }

                    // Tiled run on a real 4-thread DpHelpPool with 3 idle helpers!
                    let pool = crate::dphelp::DpHelpPool::new(1, 4);
                    pool.push_ready_initial(0, 100.0);
                    let mut t_wb0 = row0.clone();
                    let mut t_wb1 = vec![0.0f64; m + 1];
                    let mut t_mj = mj0.clone();
                    let mut t_mpj = vec![0i32; m + 1];
                    let mut t_ijp = vec![0i32; (n + 1) * stride];
                    let mut t_lastv = vec![0.0f64; n + 1];
                    t_lastv[0] = t_wb0[m - 1];
                    let mut tiled_res: Option<TiledIjp> = None;

                    std::thread::scope(|s| {
                        // Claim step 0 BEFORE spawning helpers so helpers see an empty ready queue and idle!
                        let _g = crate::dphelp::PoolGuard::install(&pool);
                        assert!(matches!(pool.next_step(), crate::dphelp::WorkerAction::Step(0)));
                        for _ in 0..3 {
                            s.spawn(|| {
                                let _hg = crate::dphelp::PoolGuard::install(&pool);
                                while let crate::dphelp::WorkerAction::Step(_) = pool.next_step() {
                                    unreachable!();
                                }
                            });
                        }
                        while pool.idle_approx() < 2 {
                            std::thread::yield_now();
                        }
                        // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                        tiled_res = unsafe {
                            if strict {
                                adp_tiled_avx2_with_mincells::<true>(
                                    n, m, nrows, nalpha, &matrix, &freqs1, &ngf1, 1.0, &dense,
                                    &mut t_wb0, &mut t_wb1, &mut t_mj, &mut t_mpj, &mut t_ijp,
                                    &og1, &fg1, &og2, &fg2, &ngf2, &initv, &mut t_lastv, 0,
                                )
                            } else {
                                adp_tiled_avx2_with_mincells::<false>(
                                    n, m, nrows, nalpha, &matrix, &freqs1, &ngf1, 1.0, &dense,
                                    &mut t_wb0, &mut t_wb1, &mut t_mj, &mut t_mpj, &mut t_ijp,
                                    &og1, &fg1, &og2, &fg2, &ngf2, &initv, &mut t_lastv, 0,
                                )
                            }
                        };
                        pool.complete_step(None);
                    });

                    let tiled = tiled_res.expect("tiled DP must activate with 3 idle helpers");
                    assert!(tiled.nb >= 2);
                    let t_last_row = if (nrows & 1) == 0 { &t_wb0 } else { &t_wb1 };
                    for j in 0..=m {
                        assert_eq!(t_last_row[j].to_bits(), s_cur[j].to_bits(), "last_row j={j} tail={tail_gap} strict={strict}");
                    }
                    for j in 1..=m {
                        assert_eq!(t_mj[j].to_bits(), s_mj[j].to_bits(), "mj j={j} tail={tail_gap} strict={strict}");
                        assert_eq!(t_mpj[j], s_mpj[j], "mpj j={j} tail={tail_gap} strict={strict}");
                    }
                    for i in 0..lasti {
                        assert_eq!(t_lastv[i].to_bits(), s_lastv[i].to_bits(), "lastv i={i} tail={tail_gap} strict={strict}");
                    }
                    for i in 1..lasti {
                        for j in 1..=m {
                            assert_eq!(
                                tiled.get(i, j, &t_ijp),
                                s_ijp[i * stride + j],
                                "ijp ({i},{j}) tail={tail_gap} strict={strict}"
                            );
                        }
                    }
                }
            }
        }
    }
}

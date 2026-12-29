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
                    unsafe {
                        *self.data.get_unchecked_mut(u * m_pad + j) = v;
                    }
                    mask |= 1u32 << u;
                }
            }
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

/// Vectorized 4-lane AVX2 inner `j` loop for pairwise `G__align11` (`global.rs`,
/// `gdpvec_body.h`) when `!try_warp && f_ext == 0.0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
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
                }
            }
        }
    }
}

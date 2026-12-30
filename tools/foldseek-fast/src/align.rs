//! Dual-alphabet (3Di + AA) and 3Di-only Gotoh Smith-Waterman alignment engine:
//! AVX-512 (32 x i16), AVX2 (16 x i16), CUDA 13/12 GPU batch, and exact i32 scalar fallback,
//! plus banded affine-gap traceback, calibrated bitscore, E-value, and homology probability.

use crate::fsdb::StructDb;
use crate::matrix::{SubMatrix, ALPH};
use crate::prefilter::PrefHit;
use crate::tmscore::{
    compute_lddt_indexed, compute_tm_metrics_opts, tm_align_pair, QueryLddtIndex, StructMetricWs, TmEvalOpts,
};
use crate::util::{detect_isa, effective_threads, par_map, Isa};
use std::sync::Mutex;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwEnd {
    pub score: i32,
    pub db_end: i32,
    pub q_end: i32,
}

extern "C" {
    fn fs_sw_word_avx2(
        db_ss: *const u8,
        db_aa: *const u8,
        db_len: i32,
        rev: i32,
        prof_ss: *const i16,
        prof_aa: *const i16,
        qlen: i32,
        gap_open: i32,
        gap_extend: i32,
        terminate: i32,
        ws: *mut u8,
    ) -> SwEnd;

    fn fs_sw_word_avx512(
        db_ss: *const u8,
        db_aa: *const u8,
        db_len: i32,
        rev: i32,
        prof_ss: *const i16,
        prof_aa: *const i16,
        qlen: i32,
        gap_open: i32,
        gap_extend: i32,
        terminate: i32,
        ws: *mut u8,
    ) -> SwEnd;

    fn fs_tb_row_avx2(
        j_lo: i32,
        j_hi: i32,
        u_start: i32,
        go: i32,
        ge: i32,
        cb: i32,
        rss: *const i16,
        raa: *const i16,
        dual: i32,
        tss: *const u8,
        taa: *const u8,
        hp: *const i32,
        hc: *mut i32,
        ec: *mut i32,
        dp_row: *mut u8,
    );

    fn fs_tb_row_avx512(
        j_lo: i32,
        j_hi: i32,
        u_start: i32,
        go: i32,
        ge: i32,
        cb: i32,
        rss: *const i16,
        raa: *const i16,
        dual: i32,
        tss: *const u8,
        taa: *const u8,
        hp: *const i32,
        hc: *mut i32,
        ec: *mut i32,
        dp_row: *mut u8,
    );
}

#[derive(Clone, Debug)]
pub struct AlignParams {
    pub alignment_type: u8, // 0 = 3Di, 1 = TMalign, 2 = 3Di+AA (default)
    pub gap_open: i32,
    pub gap_extend: i32,
    pub comp_bias_corr: bool,
    pub comp_bias_corr_scale: f32,
    pub evalue_thr: f64,
    pub min_seq_id: f32,
    pub seq_id_mode: u8,
    pub min_aln_len: usize,
    pub cov: f32,
    pub cov_mode: u8,
    pub tmscore_thr: f32,
    pub tmscore_thr_mode: u8, // 0=aln, 1=query, 2=target
    pub lddt_thr: f32,
    pub sort_by_structure_bits: bool,
    pub need_cigar: bool,
    pub need_trace: bool,
    pub need_tm: bool,
    pub need_lddt: bool,
    pub need_tm_full: bool,
    pub max_accept: usize,
    pub max_rejected: usize,
    pub threads: usize,
    pub device: String,
    pub same_db: bool,
}

/// Complete pairwise structural alignment hit.
#[derive(Clone, Debug)]
pub struct AlnHit {
    pub q_idx: u32,
    pub t_idx: u32,
    pub raw_score: i32,
    pub bits: i32,
    pub evalue: f64,
    pub prob: f64,
    pub fident: f32,
    pub nident: u32,
    pub alnlen: u32,
    pub mismatch: u32,
    pub gapopen: u32,
    pub qstart: u32, // 0-based inclusive
    pub qend: u32,   // 0-based inclusive
    pub tstart: u32, // 0-based inclusive
    pub tend: u32,   // 0-based inclusive
    pub qcov: f32,
    pub tcov: f32,
    pub alntmscore: f32,
    pub qtmscore: f32,
    pub ttmscore: f32,
    pub lddt: f32,
    pub rmsd: f32,
    pub cigar: String,
}

/// Calibrated bitscore, E-value, and posterior homology probability matching Foldseek EVD.
#[inline]
pub fn score_to_stats(raw_score: i32, alignment_type: u8, qlen: usize, tlen: usize, n_targets: usize) -> (i32, f64, f64) {
    // Internal scores: alignment_type 2 uses 2.1*mat3di + 1.4*blosum62 (2x bit scale);
    // alignment_type 0 uses 1.0*mat3di (1x bit scale).
    let area_ln = ((qlen.max(10) as f64) * (tlen.max(10) as f64)).ln();
    let (raw_bits, mu, lam, intercept) = if alignment_type == 2 {
        let mu = (7.2 * area_ln + 16.0).clamp(30.0, 115.0);
        ((raw_score as f64) * 0.5, mu, 0.0525, 4.70)
    } else {
        let mu = (5.8 * area_ln + 12.0).clamp(25.0, 95.0);
        (raw_score as f64, mu, 0.0525, 4.35)
    };
    let bits_f = raw_bits - mu;
    let bits = bits_f.round() as i32;
    let n_db = (n_targets.max(1)) as f64;
    let evalue = (n_db * (-(lam * bits_f + intercept)).exp()).clamp(0.0, 1e300);
    let logit = 0.1295 * bits_f - 6.32;
    let prob = if logit > 20.0 {
        1.0
    } else if logit < -20.0 {
        0.0
    } else {
        1.0 / (1.0 + (-logit).exp())
    };
    (bits, evalue, prob)
}

#[inline]
pub fn compute_cov(start: u32, end: u32, len: u32) -> f32 {
    if len == 0 {
        return 0.0;
    }
    (end.saturating_sub(start) + 1) as f32 / len as f32
}

#[inline]
pub fn passes_cov(cov_thr: f32, cov_mode: u8, qcov: f32, tcov: f32) -> bool {
    if cov_thr <= 0.0 {
        return true;
    }
    match cov_mode {
        0 => qcov >= cov_thr && tcov >= cov_thr,
        1 => tcov >= cov_thr,
        2 => qcov >= cov_thr,
        3 => tcov >= cov_thr,
        4 => qcov >= cov_thr,
        5 => qcov.min(tcov) >= cov_thr,
        _ => true,
    }
}

/// Exact scalar i32 Gotoh Smith-Waterman (forward or reverse), matching GPU & SIMD semantics.
#[allow(clippy::too_many_arguments)]
pub fn sw_exact_i32(
    q_ss: &[u8],
    q_aa: &[u8],
    q_cb: &[i16],
    t_ss: &[u8],
    t_aa: &[u8],
    mat_ss: &[[i16; ALPH]; ALPH],
    mat_aa: &[[i16; ALPH]; ALPH],
    dual: bool,
    rev: bool,
    go: i32,
    ge: i32,
    terminate: Option<i32>,
) -> SwEnd {
    let qlen = q_ss.len();
    let tlen = t_ss.len();
    if qlen == 0 || tlen == 0 {
        return SwEnd { score: 0, db_end: -1, q_end: qlen.saturating_sub(1) as i32 };
    }
    let mut hp = vec![0i32; qlen];
    let mut hc = vec![0i32; qlen];
    let mut e = vec![0i32; qlen];
    let mut best_s = 0i32;
    let mut best_t = -1i32;
    let mut best_q = qlen as i32 - 1;

    for k in 0..tlen {
        let ti = if rev { tlen - 1 - k } else { k };
        let ts = t_ss[ti] as usize;
        let ta = t_aa[ti] as usize;
        let row_ss = &mat_ss[ts];
        let row_aa = &mat_aa[ta];
        let mut f = 0i32;
        for p in 0..qlen {
            let qi = if rev { qlen - 1 - p } else { p };
            let diag = if p == 0 { 0 } else { hp[p - 1] };
            let mut sub = row_ss[q_ss[qi] as usize] as i32 + q_cb[qi] as i32;
            if dual {
                sub += row_aa[q_aa[qi] as usize] as i32;
            }
            let e_cur = (e[p] - ge).max(hp[p] - go).max(0);
            e[p] = e_cur;
            let h = (diag + sub).max(e_cur).max(f).max(0);
            hc[p] = h;
            f = (f - ge).max(h - go).max(0);
            if h > best_s {
                best_s = h;
                best_t = ti as i32;
                best_q = p as i32;
            }
        }
        std::mem::swap(&mut hp, &mut hc);
        if let Some(term) = terminate {
            if best_s >= term {
                break;
            }
        }
    }
    SwEnd { score: best_s, db_end: best_t, q_end: best_q }
}

/// Striped i16 query profile for AVX-512 (32 lanes) or AVX2 (16 lanes).
struct StripedProfile {
    lanes: usize,
    qlen: usize,
    prof_ss: Vec<i16>,
    prof_aa: Vec<i16>,
}

impl StripedProfile {
    fn empty(lanes: usize) -> StripedProfile {
        StripedProfile {
            lanes,
            qlen: 0,
            prof_ss: Vec::new(),
            prof_aa: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild(
        &mut self,
        q_ss: &[u8],
        q_aa: &[u8],
        cb: &[i16],
        mat_ss: &[[i16; ALPH]; ALPH],
        mat_aa: &[[i16; ALPH]; ALPH],
        dual: bool,
        rev: bool,
    ) {
        let qlen = q_ss.len();
        self.qlen = qlen;
        let seg = qlen.div_ceil(self.lanes).max(1);
        let total = ALPH * seg * self.lanes;
        self.prof_ss.resize(total, -16000);
        if dual {
            self.prof_aa.resize(total, 0);
        } else {
            self.prof_aa.clear();
        }
        let last = qlen.saturating_sub(1);
        for sym in 0..ALPH {
            let rss = &mat_ss[sym];
            let raa = &mat_aa[sym];
            let base = sym * seg * self.lanes;
            for i in 0..seg {
                let mut j = i;
                for l in 0..self.lanes {
                    let idx = base + i * self.lanes + l;
                    if j < qlen {
                        let p = if rev { last - j } else { j };
                        self.prof_ss[idx] = rss[q_ss[p] as usize] + cb[p];
                        if dual {
                            self.prof_aa[idx] = raa[q_aa[p] as usize];
                        }
                    } else {
                        self.prof_ss[idx] = -16000;
                        if dual {
                            self.prof_aa[idx] = 0;
                        }
                    }
                    j += seg;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        q_ss: &[u8],
        q_aa: &[u8],
        cb: &[i16],
        mat_ss: &[[i16; ALPH]; ALPH],
        mat_aa: &[[i16; ALPH]; ALPH],
        dual: bool,
        rev: bool,
        lanes: usize,
    ) -> StripedProfile {
        let mut p = Self::empty(lanes);
        p.rebuild(q_ss, q_aa, cb, mat_ss, mat_aa, dual, rev);
        p
    }
}

struct SwCfg {
    rev: bool,
    go: i32,
    ge: i32,
    terminate: i32,
}

impl StripedProfile {
    fn run(&self, t_ss: &[u8], t_aa: &[u8], cfg: SwCfg, ws: &mut Vec<u8>) -> SwEnd {
        let seg = self.qlen.div_ceil(self.lanes).max(1);
        let need = 4 * seg * self.lanes * 2 + 128;
        if ws.len() < need {
            ws.resize(need, 0);
        }
        let aa_ptr = if self.prof_aa.is_empty() { std::ptr::null() } else { self.prof_aa.as_ptr() };
        let t_aa_ptr = if self.prof_aa.is_empty() { std::ptr::null() } else { t_aa.as_ptr() };
        unsafe {
            if self.lanes == 32 {
                fs_sw_word_avx512(
                    t_ss.as_ptr(),
                    t_aa_ptr,
                    t_ss.len() as i32,
                    cfg.rev as i32,
                    self.prof_ss.as_ptr(),
                    aa_ptr,
                    self.qlen as i32,
                    cfg.go,
                    cfg.ge,
                    cfg.terminate,
                    ws.as_mut_ptr(),
                )
            } else {
                fs_sw_word_avx2(
                    t_ss.as_ptr(),
                    t_aa_ptr,
                    t_ss.len() as i32,
                    cfg.rev as i32,
                    self.prof_ss.as_ptr(),
                    aa_ptr,
                    self.qlen as i32,
                    cfg.go,
                    cfg.ge,
                    cfg.terminate,
                    ws.as_mut_ptr(),
                )
            }
        }
    }
}

/// Reusable workspace for banded affine-gap traceback.
#[derive(Default)]
pub struct TraceWs {
    h_prev: Vec<i32>,
    h_cur: Vec<i32>,
    e_cur: Vec<i32>,
    dir: Vec<u8>,
    ops: Vec<u8>,
}

const TB_NEG_INF: i32 = -500_000_000;

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn banded_row_step<const DUAL: bool>(
    j_lo: usize,
    j_hi: usize,
    u_start: usize,
    row_off: usize,
    go: i32,
    ge: i32,
    cb: i32,
    rss: &[i16; ALPH],
    raa: &[i16; ALPH],
    tss_p: *const u8,
    taa_p: *const u8,
    hp: *const i32,
    hc: *mut i32,
    ec: *mut i32,
    dp: *mut u8,
) {
    // Peel j = j_lo (f_val = TB_NEG_INF, f_ext = 0)
    let mut u = u_start;
    let mut f_val: i32;
    {
        let mut sub = *rss.get_unchecked(*tss_p.add(j_lo) as usize) as i32 + cb;
        if DUAL {
            sub += *raa.get_unchecked(*taa_p.add(j_lo) as usize) as i32;
        }
        let diag = if j_lo == 0 { TB_NEG_INF } else { *hp.add(u) + sub };
        let up_u = u + 1;
        let open_e = *hp.add(up_u) - go;
        let ext_e = *ec.add(up_u) - ge;
        let (e_val, e_ext) = if ext_e >= open_e { (ext_e, 1u8) } else { (open_e, 0u8) };
        f_val = TB_NEG_INF;
        let (h_val, h_src) = if diag >= e_val && diag >= f_val {
            (diag, 0u8)
        } else if e_val >= f_val {
            (e_val, 1u8)
        } else {
            (f_val, 2u8)
        };
        *hc.add(u) = h_val;
        *ec.add(u) = e_val;
        *dp.add(row_off + u) = h_src | (e_ext << 2);
        u += 1;
    }

    // Interior j in (j_lo + 1)..=j_hi: i > 0, j > 0, j > j_lo, and u + 1 <= stride (sentinel = TB_NEG_INF)
    let mut h_left = *hc.add(u - 1);
    for j in (j_lo + 1)..=j_hi {
        let mut sub = *rss.get_unchecked(*tss_p.add(j) as usize) as i32 + cb;
        if DUAL {
            sub += *raa.get_unchecked(*taa_p.add(j) as usize) as i32;
        }
        let diag = *hp.add(u) + sub;

        let up_u = u + 1;
        let open_e = *hp.add(up_u) - go;
        let ext_e = *ec.add(up_u) - ge;
        let (e_val, e_ext) = if ext_e >= open_e { (ext_e, 1u8) } else { (open_e, 0u8) };

        let open_f = h_left - go;
        let ext_f = f_val - ge;
        let (f_next, f_ext) = if ext_f >= open_f { (ext_f, 1u8) } else { (open_f, 0u8) };
        f_val = f_next;

        let (h_val, h_src) = if diag >= e_val && diag >= f_val {
            (diag, 0u8)
        } else if e_val >= f_val {
            (e_val, 1u8)
        } else {
            (f_val, 2u8)
        };
        *hc.add(u) = h_val;
        *ec.add(u) = e_val;
        *dp.add(row_off + u) = h_src | (e_ext << 2) | (f_ext << 3);
        h_left = h_val;
        u += 1;
    }
}

/// Exact affine-gap traceback over sub-window `q[qs..=qe]` vs `t[ts..=te]` using expanding band.
/// Populates `ws.ops` in reverse order (end-to-start, ending with `(0,0)` `b'M'`).
#[allow(clippy::too_many_arguments)]
pub fn banded_traceback_ops<'a>(
    ws: &'a mut TraceWs,
    q_ss: &[u8],
    q_aa: &[u8],
    q_cb: &[i16],
    t_ss: &[u8],
    t_aa: &[u8],
    mat_ss: &[[i16; ALPH]; ALPH],
    mat_aa: &[[i16; ALPH]; ALPH],
    dual: bool,
    target_score: i32,
    go: i32,
    ge: i32,
) -> &'a [u8] {
    banded_traceback_ops_with_isa(
        ws, q_ss, q_aa, q_cb, t_ss, t_aa, mat_ss, mat_aa, dual, target_score, go, ge, detect_isa(),
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn banded_traceback_ops_with_isa<'a>(
    ws: &'a mut TraceWs,
    q_ss: &[u8],
    q_aa: &[u8],
    q_cb: &[i16],
    t_ss: &[u8],
    t_aa: &[u8],
    mat_ss: &[[i16; ALPH]; ALPH],
    mat_aa: &[[i16; ALPH]; ALPH],
    dual: bool,
    target_score: i32,
    go: i32,
    ge: i32,
    isa: Isa,
) -> (&'a [u8], i32) {
    ws.ops.clear();
    let ql = q_ss.len();
    let tl = t_ss.len();
    if ql == 0 || tl == 0 {
        return (&ws.ops, 0);
    }
    let mut bw = (ql as i32 - tl as i32).abs().max(8) + 8;
    let max_bw = (ql.max(tl) as i32) + 2;

    loop {
        let stride = (2 * bw + 1) as usize;
        let total = ql * stride;
        if ws.dir.len() < total {
            ws.dir.resize(total, 0);
        }
        ws.h_prev.clear();
        ws.h_prev.resize(stride + 2, TB_NEG_INF);
        ws.h_cur.clear();
        ws.h_cur.resize(stride + 2, TB_NEG_INF);
        ws.e_cur.clear();
        ws.e_cur.resize(stride + 2, TB_NEG_INF);

        let tss_p = t_ss.as_ptr();
        let taa_p = t_aa.as_ptr();
        let dp = ws.dir.as_mut_ptr();

        // Row i == 0 (hoisted out of the main DP loop)
        {
            let j_hi = (bw).min(tl as i32 - 1) as usize;
            let rss = &mat_ss[q_ss[0] as usize];
            let raa = &mat_aa[q_aa[0] as usize];
            let cb = q_cb[0] as i32;
            let hc = ws.h_cur.as_mut_ptr();
            let ec = ws.e_cur.as_mut_ptr();
            let mut u = bw as usize;
            let mut f_val = TB_NEG_INF;
            // j == 0
            let mut sub0 = unsafe { *rss.get_unchecked(*tss_p as usize) as i32 + cb };
            if dual {
                sub0 += unsafe { *raa.get_unchecked(*taa_p as usize) as i32 };
            }
            let (h0, s0) = if sub0 >= TB_NEG_INF { (sub0, 0u8) } else { (TB_NEG_INF, 1u8) };
            unsafe {
                *hc.add(u) = h0;
                *ec.add(u) = TB_NEG_INF;
                *dp.add(u) = s0;
            }
            let mut h_left = h0;
            u += 1;
            for _j in 1..=j_hi {
                let open_f = h_left - go;
                let ext_f = f_val - ge;
                let (f_next, f_ext) = if ext_f >= open_f { (ext_f, 1u8) } else { (open_f, 0u8) };
                f_val = f_next;
                let (h_val, h_src) = if TB_NEG_INF >= f_val { (TB_NEG_INF, 0u8) } else { (f_val, 2u8) };
                unsafe {
                    *hc.add(u) = h_val;
                    *ec.add(u) = TB_NEG_INF;
                    *dp.add(u) = h_src | (f_ext << 3);
                }
                h_left = h_val;
                u += 1;
            }
            std::mem::swap(&mut ws.h_prev, &mut ws.h_cur);
        }

        // Rows i in 1..ql (dispatch AVX-512 / AVX2 prefix-max horizontal-F kernel when go >= ge)
        if go >= ge && !matches!(isa, Isa::Scalar) {
            let dual_i = dual as i32;
            let use_512 = matches!(isa, Isa::Avx512);
            for i in 1..ql {
                let j_lo = (i as i32 - bw).max(0) as usize;
                let j_hi = (i as i32 + bw).min(tl as i32 - 1) as usize;
                let u_start = (j_lo as i32 - i as i32 + bw) as usize;
                let rss = &mat_ss[q_ss[i] as usize];
                let raa = &mat_aa[q_aa[i] as usize];
                let cb = q_cb[i] as i32;
                unsafe {
                    let dp_row = dp.add(i * stride);
                    if use_512 {
                        fs_tb_row_avx512(
                            j_lo as i32,
                            j_hi as i32,
                            u_start as i32,
                            go,
                            ge,
                            cb,
                            rss.as_ptr(),
                            raa.as_ptr(),
                            dual_i,
                            tss_p,
                            taa_p,
                            ws.h_prev.as_ptr(),
                            ws.h_cur.as_mut_ptr(),
                            ws.e_cur.as_mut_ptr(),
                            dp_row,
                        );
                    } else {
                        fs_tb_row_avx2(
                            j_lo as i32,
                            j_hi as i32,
                            u_start as i32,
                            go,
                            ge,
                            cb,
                            rss.as_ptr(),
                            raa.as_ptr(),
                            dual_i,
                            tss_p,
                            taa_p,
                            ws.h_prev.as_ptr(),
                            ws.h_cur.as_mut_ptr(),
                            ws.e_cur.as_mut_ptr(),
                            dp_row,
                        );
                    }
                }
                std::mem::swap(&mut ws.h_prev, &mut ws.h_cur);
            }
        } else if dual {
            for i in 1..ql {
                let j_lo = (i as i32 - bw).max(0) as usize;
                let j_hi = (i as i32 + bw).min(tl as i32 - 1) as usize;
                let u_start = (j_lo as i32 - i as i32 + bw) as usize;
                let rss = &mat_ss[q_ss[i] as usize];
                let raa = &mat_aa[q_aa[i] as usize];
                let cb = q_cb[i] as i32;
                unsafe {
                    banded_row_step::<true>(
                        j_lo,
                        j_hi,
                        u_start,
                        i * stride,
                        go,
                        ge,
                        cb,
                        rss,
                        raa,
                        tss_p,
                        taa_p,
                        ws.h_prev.as_ptr(),
                        ws.h_cur.as_mut_ptr(),
                        ws.e_cur.as_mut_ptr(),
                        dp,
                    );
                }
                std::mem::swap(&mut ws.h_prev, &mut ws.h_cur);
            }
        } else {
            for i in 1..ql {
                let j_lo = (i as i32 - bw).max(0) as usize;
                let j_hi = (i as i32 + bw).min(tl as i32 - 1) as usize;
                let u_start = (j_lo as i32 - i as i32 + bw) as usize;
                let rss = &mat_ss[q_ss[i] as usize];
                let raa = &mat_aa[q_aa[i] as usize];
                let cb = q_cb[i] as i32;
                unsafe {
                    banded_row_step::<false>(
                        j_lo,
                        j_hi,
                        u_start,
                        i * stride,
                        go,
                        ge,
                        cb,
                        rss,
                        raa,
                        tss_p,
                        taa_p,
                        ws.h_prev.as_ptr(),
                        ws.h_cur.as_mut_ptr(),
                        ws.e_cur.as_mut_ptr(),
                        dp,
                    );
                }
                std::mem::swap(&mut ws.h_prev, &mut ws.h_cur);
            }
        }

        let u_end = (tl as i32 - 1 - (ql as i32 - 1) + bw) as usize;
        let end_score = if u_end < stride { ws.h_prev[u_end] } else { TB_NEG_INF };

        if end_score >= target_score || bw >= max_bw {
            // Backtrack from (ql - 1, tl - 1) to (0, 0)
            ws.ops.clear();
            let mut i = ql - 1;
            let mut j = tl - 1;
            let mut state = 0u8; // 0=H, 1=E, 2=F
            while i > 0 || j > 0 {
                let u = (j as i32 - i as i32 + bw) as usize;
                let code = if u < stride { ws.dir[i * stride + u] } else { 0 };
                let action = if state == 0 {
                    code & 3
                } else if state == 1 {
                    1
                } else {
                    2
                };
                match action {
                    0 => {
                        ws.ops.push(b'M');
                        if i == 0 || j == 0 {
                            break;
                        }
                        i -= 1;
                        j -= 1;
                        state = 0;
                    }
                    1 => {
                        ws.ops.push(b'I');
                        let ext = (code >> 2) & 1;
                        state = if ext != 0 { 1 } else { 0 };
                        if i == 0 {
                            break;
                        }
                        i -= 1;
                    }
                    _ => {
                        ws.ops.push(b'D');
                        let ext = (code >> 3) & 1;
                        state = if ext != 0 { 2 } else { 0 };
                        if j == 0 {
                            break;
                        }
                        j -= 1;
                    }
                }
            }
            ws.ops.push(b'M');
            return (&ws.ops, end_score);
        }
        bw = (bw * 2).min(max_bw);
    }
}

/// Exact affine-gap traceback over sub-window `q[qs..=qe]` vs `t[ts..=te]` using expanding band.
/// Returns sequence of operations (`b'M'`, `b'I'` [gap in target / advance query], `b'D'` [gap in query / advance target]).
#[allow(clippy::too_many_arguments)]
pub fn banded_traceback(
    ws: &mut TraceWs,
    q_ss: &[u8],
    q_aa: &[u8],
    q_cb: &[i16],
    t_ss: &[u8],
    t_aa: &[u8],
    mat_ss: &[[i16; ALPH]; ALPH],
    mat_aa: &[[i16; ALPH]; ALPH],
    dual: bool,
    target_score: i32,
    go: i32,
    ge: i32,
) -> Vec<(u32, u8)> {
    let ops_rev = banded_traceback_ops(ws, q_ss, q_aa, q_cb, t_ss, t_aa, mat_ss, mat_aa, dual, target_score, go, ge);
    let mut runs: Vec<(u32, u8)> = Vec::new();
    for &op in ops_rev.iter().rev() {
        if let Some(last) = runs.last_mut() {
            if last.1 == op {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, op));
    }
    runs
}

pub fn format_cigar_from_ops_rev(ops_rev: &[u8]) -> String {
    let mut s = String::with_capacity(32);
    use std::fmt::Write as _;
    let mut i = ops_rev.len();
    while i > 0 {
        let op = ops_rev[i - 1];
        let mut cnt = 1usize;
        i -= 1;
        while i > 0 && ops_rev[i - 1] == op {
            cnt += 1;
            i -= 1;
        }
        let _ = write!(s, "{cnt}{}", op as char);
    }
    s
}

pub fn format_cigar(runs: &[(u32, u8)]) -> String {
    let mut s = String::with_capacity(runs.len() * 4);
    use std::fmt::Write as _;
    for &(len, op) in runs {
        let _ = write!(s, "{len}{}", op as char);
    }
    s
}

pub fn format_cigar_from_ops(ops: &[u8]) -> String {
    let mut s = String::with_capacity(32);
    use std::fmt::Write as _;
    let mut i = 0;
    while i < ops.len() {
        let op = ops[i];
        let mut j = i + 1;
        while j < ops.len() && ops[j] == op {
            j += 1;
        }
        let _ = write!(s, "{}{}", j - i, op as char);
        i = j;
    }
    s
}

/// Compute per-query combined composition bias vector.
pub fn compute_query_cb(
    q_ss: &[u8],
    q_aa: &[u8],
    mat_ss: &SubMatrix,
    mat_aa: &SubMatrix,
    dual: bool,
    comp_bias: bool,
    scale: f32,
) -> Vec<i16> {
    let qlen = q_ss.len();
    if !comp_bias || qlen == 0 {
        return vec![0i16; qlen];
    }
    let mut b_ss = Vec::with_capacity(qlen);
    mat_ss.local_bias_correction(q_ss, &mut b_ss, scale * 0.08);
    let min_self = if dual { 2i16 } else { 1i16 };
    let mut out = vec![0i16; qlen];
    if dual {
        let mut b_aa = Vec::with_capacity(qlen);
        mat_aa.local_bias_correction(q_aa, &mut b_aa, scale * 0.10);
        for i in 0..qlen {
            let self_ss = mat_ss.sub[q_ss[i] as usize][q_ss[i] as usize];
            let floor_ss = -(self_ss - min_self).max(0);
            let css = (b_ss[i].round() as i16).clamp(floor_ss, 16);
            let caa = (b_aa[i].round() as i16).clamp(-16, 16);
            out[i] = (css + caa).clamp(-32, 32);
        }
    } else {
        for i in 0..qlen {
            let self_ss = mat_ss.sub[q_ss[i] as usize][q_ss[i] as usize];
            let floor_ss = -(self_ss - min_self).max(0);
            out[i] = (b_ss[i].round() as i16).clamp(floor_ss, 16);
        }
    }
    out
}

/// Run structural alignment for all prefilter hits across all queries (CPU SIMD or GPU forward + CPU traceback).
pub fn align_hits(q: &StructDb, t: &StructDb, pref: &[Vec<PrefHit>], p: &AlignParams) -> Result<Vec<Vec<AlnHit>>, String> {
    let nq = q.n();
    let nt = t.n();
    if nq == 0 || nt == 0 {
        return Ok(vec![Vec::new(); nq]);
    }
    let threads = effective_threads(p.threads);
    let dual = p.alignment_type != 0; // alignment_type 2 (3Di+AA) and 1 (TMalign seeded from 3Di+AA)
    let mat_ss = if dual { SubMatrix::mat3di(2.1) } else { SubMatrix::mat3di(1.0) };
    let mat_aa = SubMatrix::blosum62(1.4);
    let go = if dual { p.gap_open * 2 } else { p.gap_open };
    let ge = if dual { p.gap_extend * 2 } else { p.gap_extend };

    // Precompute per-query composition bias (parallel)
    let q_cbs: Vec<Vec<i16>> = par_map(nq, threads, 8, |_, qi| {
        compute_query_cb(q.ss(qi), q.aa(qi), &mat_ss, &mat_aa, dual, p.comp_bias_corr, p.comp_bias_corr_scale)
    });

    let need_tm = p.need_tm || p.sort_by_structure_bits || p.tmscore_thr > 0.0 || p.alignment_type == 1;
    let need_lddt = p.need_lddt || p.sort_by_structure_bits || p.lddt_thr > 0.0;
    let need_metrics = need_tm || need_lddt;
    let need_trace = p.need_trace || p.need_cigar || need_metrics || p.min_seq_id > 0.0 || p.min_aln_len > 0;
    let tm_opts = TmEvalOpts {
        need_rmsd: p.need_tm_full,
        need_qtm: p.need_tm_full || p.alignment_type == 1 || (p.tmscore_thr > 0.0 && p.tmscore_thr_mode == 1),
        need_ttm: p.need_tm_full || p.alignment_type == 1 || (p.tmscore_thr > 0.0 && p.tmscore_thr_mode == 2),
        early_accept_alntm: if !p.need_tm
            && !p.sort_by_structure_bits
            && p.alignment_type != 1
            && p.tmscore_thr > 0.0
            && p.tmscore_thr_mode == 0
        {
            p.tmscore_thr
        } else {
            0.0
        },
    };

    // Optional full GPU Stage 2 (Fwd SW + Rev SW + Banded Traceback + LDDT + Kabsch TM)
    let total_pairs: usize = pref.iter().map(|v| v.len()).sum();
    let use_gpu_sw = match p.device.as_str() {
        "gpu" => {
            if crate::gpu::gpu_available().is_none() {
                return Err("--gpu / --device gpu requested but no usable CUDA GPU was found".into());
            }
            total_pairs > 0
        }
        "auto" => total_pairs >= 4_000 && crate::gpu::gpu_available().is_some(),
        _ => false,
    };

    let t_aln0 = std::time::Instant::now();
    let gpu_batch = if use_gpu_sw {
        Some(crate::gpu::gpu_align_stage2(
            q,
            t,
            pref,
            &q_cbs,
            &mat_ss,
            &mat_aa,
            dual,
            go,
            ge,
            p,
            need_trace,
            need_metrics,
        )?)
    } else {
        None
    };
    let t_gpufwd = t_aln0.elapsed();

    // Prefix offsets into gpu_batch.res per query
    let t0 = std::time::Instant::now();
    let mut q_pair_off = Vec::with_capacity(nq + 1);
    q_pair_off.push(0usize);
    for hits in pref {
        q_pair_off.push(q_pair_off.last().unwrap() + hits.len());
    }

    // Pre-decode C-alpha coordinates once in parallel for small/medium DBs (<= 64 MiB)
    // to eliminate repeated per-hit diff decoding in TM-score / LDDT loops.
    const PREDECODE_CA_MAX_BYTES: usize = 64 * 1024 * 1024;
    let pre_t_ca: Option<Vec<[f32; 3]>> = if gpu_batch.is_none()
        && need_metrics
        && t.has_ca
        && !t.has_eager_ca()
        && total_pairs.saturating_mul(2) >= nt
        && t.total_residues().saturating_mul(12) <= PREDECODE_CA_MAX_BYTES
    {
        Some(t.decode_all_ca(threads))
    } else {
        None
    };
    let pre_q_ca: Option<Vec<[f32; 3]>> = if gpu_batch.is_none()
        && need_metrics
        && !p.same_db
        && q.has_ca
        && !q.has_eager_ca()
        && nq >= 4
        && q.total_residues().saturating_mul(12) <= PREDECODE_CA_MAX_BYTES
    {
        Some(q.decode_all_ca(threads))
    } else {
        None
    };
    let t_ca_flat: Option<&[[f32; 3]]> = if t.has_eager_ca() {
        Some(&t.ca)
    } else {
        pre_t_ca.as_deref()
    };
    let q_ca_flat: Option<&[[f32; 3]]> = if q.has_eager_ca() {
        Some(&q.ca)
    } else if p.same_db {
        t_ca_flat
    } else {
        pre_q_ca.as_deref()
    };

    let isa = detect_isa();
    let lanes = match isa {
        Isa::Avx512 => 32,
        Isa::Avx2 => 16,
        Isa::Scalar => 0,
    };

    struct WorkerWs {
        sw_ws: Vec<u8>,
        tr_ws: TraceWs,
        rev_prof: StripedProfile,
        sm_ws: StructMetricWs,
        aligned_pairs: Vec<(usize, usize)>,
        q_ca_buf: Vec<[f32; 3]>,
        t_ca_buf: Vec<[f32; 3]>,
    }
    let workers: Vec<Mutex<WorkerWs>> = (0..threads)
        .map(|_| {
            Mutex::new(WorkerWs {
                sw_ws: Vec::new(),
                tr_ws: TraceWs::default(),
                rev_prof: StripedProfile::empty(lanes.max(16)),
                sm_ws: StructMetricWs::default(),
                aligned_pairs: Vec::with_capacity(512),
                q_ca_buf: Vec::with_capacity(512),
                t_ca_buf: Vec::with_capacity(512),
            })
        })
        .collect();

    let ns_fwd = std::sync::atomic::AtomicU64::new(0);
    let ns_rev = std::sync::atomic::AtomicU64::new(0);
    let ns_trace = std::sync::atomic::AtomicU64::new(0);
    let ns_tm = std::sync::atomic::AtomicU64::new(0);
    let ns_lddt = std::sync::atomic::AtomicU64::new(0);
    let prof_on = crate::util::prof_enabled();

    let res: Vec<Vec<AlnHit>> = par_map(nq, threads, 2, |th, qi| {
        let hits = &pref[qi];
        if hits.is_empty() {
            return Vec::new();
        }
        let mut w_guard = workers[th].lock().unwrap();
        let w = &mut *w_guard;
        let q_ss = q.ss(qi);
        let q_aa = q.aa(qi);
        let q_cb = &q_cbs[qi];
        let qlen = q_ss.len();

        // Build QueryLddtIndex lazily only if CPU metrics are actually needed for this query
        let mut q_lddt_idx: Option<QueryLddtIndex> = None;
        let mut q_ca_loaded = false;

        let fwd_prof = if gpu_batch.is_none() && lanes > 0 {
            Some(StripedProfile::build(q_ss, q_aa, q_cb, &mat_ss.sub, &mat_aa.sub, dual, false, lanes))
        } else {
            None
        };
        let mut last_rev_qend = usize::MAX;

        let mut out = Vec::new();
        let mut rejected = 0usize;
        let base_off = q_pair_off[qi];

        for (hi, ph) in hits.iter().enumerate() {
            let ti = ph.target as usize;
            let t_ss = t.ss(ti);
            let t_aa = t.aa(ti);
            let tlen = t_ss.len();
            if qlen == 0 || tlen == 0 {
                continue;
            }

            // Fast exact self-alignment path
            if p.same_db && qi == ti && p.alignment_type != 1 {
                let mut raw = 0i32;
                for pos in 0..qlen {
                    let mut s = mat_ss.sub[q_ss[pos] as usize][q_ss[pos] as usize] as i32 + q_cb[pos] as i32;
                    if dual {
                        s += mat_aa.sub[q_aa[pos] as usize][q_aa[pos] as usize] as i32;
                    }
                    raw += s;
                }
                let (bits, evalue, prob) = score_to_stats(raw, p.alignment_type, qlen, tlen, nt);
                if evalue <= p.evalue_thr && qlen >= p.min_aln_len {
                    out.push(AlnHit {
                        q_idx: qi as u32,
                        t_idx: ti as u32,
                        raw_score: raw,
                        bits,
                        evalue,
                        prob,
                        fident: 1.0,
                        nident: qlen as u32,
                        alnlen: qlen as u32,
                        mismatch: 0,
                        gapopen: 0,
                        qstart: 0,
                        qend: (qlen - 1) as u32,
                        tstart: 0,
                        tend: (tlen - 1) as u32,
                        qcov: 1.0,
                        tcov: 1.0,
                        alntmscore: 1.0,
                        qtmscore: 1.0,
                        ttmscore: 1.0,
                        lddt: 1.0,
                        rmsd: 0.0,
                        cigar: if p.need_cigar { format!("{qlen}M") } else { String::new() },
                    });
                }
                continue;
            }

            // Forward pass (GPU Stage 2 result, SIMD, or exact i32 scalar fallback)
            let pair_slot = base_off + hi;
            let gpu_extra = if let Some(ref gb) = gpu_batch {
                let ei = gb.extra_idx[pair_slot];
                if ei == u32::MAX {
                    if p.max_rejected == usize::MAX {
                        continue;
                    }
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
                Some(&gb.extra[ei as usize])
            } else {
                None
            };
            let fwd = if let Some(ref gb) = gpu_batch {
                gb.fwd[pair_slot]
            } else {
                let tf0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                let r = if let Some(ref prof) = fwd_prof {
                    let rr = prof.run(t_ss, t_aa, SwCfg { rev: false, go, ge, terminate: -1 }, &mut w.sw_ws);
                    if rr.score < 0 {
                        sw_exact_i32(q_ss, q_aa, q_cb, t_ss, t_aa, &mat_ss.sub, &mat_aa.sub, dual, false, go, ge, None)
                    } else {
                        rr
                    }
                } else {
                    sw_exact_i32(q_ss, q_aa, q_cb, t_ss, t_aa, &mat_ss.sub, &mat_aa.sub, dual, false, go, ge, None)
                };
                if let Some(t_) = tf0 {
                    ns_fwd.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                r
            };

            let (bits, evalue, prob) = if let Some(ge_r) = gpu_extra {
                (ge_r.bits, ge_r.evalue, ge_r.prob)
            } else {
                if fwd.score <= 0 || fwd.db_end < 0 {
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
                let st = score_to_stats(fwd.score, p.alignment_type, qlen, tlen, nt);
                if p.alignment_type != 1 && st.1 > p.evalue_thr {
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
                st
            };

            // Reverse pass to locate exact (qstart, tstart): use GPU result if available
            let q_end = (fwd.q_end as usize).min(qlen - 1);
            let t_end = (fwd.db_end as usize).min(tlen - 1);
            let (q_start, t_start) = if let Some(gr) = gpu_extra.filter(|g| g.has_rev) {
                (gr.q_start as usize, gr.t_start as usize)
            } else {
                let tr0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                let rev = if lanes > 0 && fwd.score < 30000 {
                    if last_rev_qend != q_end {
                        w.rev_prof.rebuild(
                            &q_ss[..=q_end],
                            &q_aa[..=q_end],
                            &q_cb[..=q_end],
                            &mat_ss.sub,
                            &mat_aa.sub,
                            dual,
                            true,
                        );
                        last_rev_qend = q_end;
                    }
                    let WorkerWs { ref rev_prof, ref mut sw_ws, .. } = *w;
                    let rr = rev_prof.run(&t_ss[..=t_end], &t_aa[..=t_end], SwCfg { rev: true, go, ge, terminate: fwd.score }, sw_ws);
                    if rr.score != fwd.score || rr.db_end < 0 {
                        sw_exact_i32(
                            &q_ss[..=q_end],
                            &q_aa[..=q_end],
                            &q_cb[..=q_end],
                            &t_ss[..=t_end],
                            &t_aa[..=t_end],
                            &mat_ss.sub,
                            &mat_aa.sub,
                            dual,
                            true,
                            go,
                            ge,
                            Some(fwd.score),
                        )
                    } else {
                        rr
                    }
                } else {
                    sw_exact_i32(
                        &q_ss[..=q_end],
                        &q_aa[..=q_end],
                        &q_cb[..=q_end],
                        &t_ss[..=t_end],
                        &t_aa[..=t_end],
                        &mat_ss.sub,
                        &mat_aa.sub,
                        dual,
                        true,
                        go,
                        ge,
                        Some(fwd.score),
                    )
                };
                if let Some(t_) = tr0 {
                    ns_rev.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                let ts = if rev.db_end >= 0 { (rev.db_end as usize).min(t_end) } else { 0 };
                let qs = q_end.saturating_sub(rev.q_end.max(0) as usize);
                (qs, ts)
            };

            let qcov = compute_cov(q_start as u32, q_end as u32, qlen as u32);
            let tcov = compute_cov(t_start as u32, t_end as u32, tlen as u32);
            if p.alignment_type != 1 && !passes_cov(p.cov, p.cov_mode, qcov, tcov) {
                rejected += 1;
                if rejected >= p.max_rejected {
                    break;
                }
                continue;
            }

            // Fast zero-alloc path when neither traceback nor TM-align is needed (e.g. default clustering)
            if !need_trace && p.alignment_type != 1 {
                let alnlen = (q_end - q_start + 1) as u32;
                let span = (q_end - q_start + 1).min(tlen.saturating_sub(t_start));
                let mut nident = 0u32;
                let mut mismatch = 0u32;
                for k in 0..span {
                    let qa = q_aa[q_start + k];
                    if qa == t_aa[t_start + k] && qa < 20 {
                        nident += 1;
                    } else {
                        mismatch += 1;
                    }
                }
                let denom = match p.seq_id_mode {
                    1 => qlen.min(tlen).max(1) as f32,
                    2 => qlen.max(tlen).max(1) as f32,
                    _ => alnlen.max(1) as f32,
                };
                let fident = nident as f32 / denom;
                out.push(AlnHit {
                    q_idx: qi as u32,
                    t_idx: ti as u32,
                    raw_score: fwd.score,
                    bits,
                    evalue,
                    prob,
                    fident,
                    nident,
                    alnlen,
                    mismatch,
                    gapopen: 0,
                    qstart: q_start as u32,
                    qend: q_end as u32,
                    tstart: t_start as u32,
                    tend: t_end as u32,
                    qcov,
                    tcov,
                    alntmscore: 0.0,
                    qtmscore: 0.0,
                    ttmscore: 0.0,
                    lddt: 0.0,
                    rmsd: 0.0,
                    cigar: String::new(),
                });
                if out.len() >= p.max_accept {
                    break;
                }
                continue;
            }

            // Fast GPU-complete path: traceback + metrics already computed bit-exact on GPU!
            if let Some(gr) = gpu_extra.filter(|g| {
                g.has_tb
                    && p.alignment_type != 1
                    && (!need_metrics
                        || !q.has_ca
                        || !t.has_ca
                        || (!(p.need_tm || p.need_lddt || p.tmscore_thr > 0.0 || p.lddt_thr > 0.0 || bits > 0))
                        || (g.has_tm && g.has_lddt))
            }) {
                let alnlen = gr.alnlen;
                if (alnlen as usize) < p.min_aln_len {
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
                let denom = match p.seq_id_mode {
                    1 => qlen.min(tlen).max(1) as f32,
                    2 => qlen.max(tlen).max(1) as f32,
                    _ => alnlen.max(1) as f32,
                };
                let fident = gr.nident as f32 / denom;
                if fident < p.min_seq_id {
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
                let (alntm, qtm, ttm, rmsd, lddt) = if gr.has_tm && gr.has_lddt {
                    (gr.alntm, gr.qtm, gr.ttm, gr.rmsd, gr.lddt)
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let tm_check = match p.tmscore_thr_mode {
                    1 => qtm,
                    2 => ttm,
                    _ => alntm,
                };
                if tm_check < p.tmscore_thr || lddt < p.lddt_thr {
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
                let cigar = if p.need_cigar {
                    let gb = gpu_batch.as_ref().unwrap();
                    let s = gr.ops_off as usize;
                    format_cigar_from_ops(&gb.ops_buf[s..s + alnlen as usize])
                } else {
                    String::new()
                };
                out.push(AlnHit {
                    q_idx: qi as u32,
                    t_idx: ti as u32,
                    raw_score: fwd.score,
                    bits,
                    evalue,
                    prob,
                    fident,
                    nident: gr.nident,
                    alnlen,
                    mismatch: gr.mismatch,
                    gapopen: gr.gapopen,
                    qstart: q_start as u32,
                    qend: q_end as u32,
                    tstart: t_start as u32,
                    tend: t_end as u32,
                    qcov,
                    tcov,
                    alntmscore: alntm,
                    qtmscore: qtm,
                    ttmscore: ttm,
                    lddt,
                    rmsd,
                    cigar,
                });
                if out.len() >= p.max_accept {
                    break;
                }
                continue;
            }

            // CPU traceback / TM-align / fallback path
            let tt0 = if prof_on { Some(std::time::Instant::now()) } else { None };
            let mut tm_runs: Option<Vec<(u32, u8)>> = None;
            let (final_qs, final_qe, final_ts, final_te) = if p.alignment_type == 1 && q.has_ca && t.has_ca {
                let seed_runs = banded_traceback(
                    &mut w.tr_ws,
                    &q_ss[q_start..=q_end],
                    &q_aa[q_start..=q_end],
                    &q_cb[q_start..=q_end],
                    &t_ss[t_start..=t_end],
                    &t_aa[t_start..=t_end],
                    &mat_ss.sub,
                    &mat_aa.sub,
                    dual,
                    fwd.score,
                    go,
                    ge,
                );
                let (qs1, qe1, ts1, te1, r1) = {
                    let q_ca_slice: &[[f32; 3]] = if let Some(qf) = q_ca_flat {
                        let o = q.off[qi];
                        &qf[o..o + qlen]
                    } else {
                        if !q_ca_loaded {
                            q.decode_ca_into(qi, &mut w.q_ca_buf);
                            q_ca_loaded = true;
                        }
                        &w.q_ca_buf
                    };
                    let t_ca_slice: &[[f32; 3]] = if let Some(tf) = t_ca_flat {
                        let o = t.off[ti];
                        &tf[o..o + tlen]
                    } else {
                        t.decode_ca_into(ti, &mut w.t_ca_buf);
                        &w.t_ca_buf
                    };
                    tm_align_pair(q_ca_slice, t_ca_slice, q_start, t_start, &seed_runs)
                };
                tm_runs = Some(r1);
                (qs1, qe1, ts1, te1)
            } else {
                banded_traceback_ops(
                    &mut w.tr_ws,
                    &q_ss[q_start..=q_end],
                    &q_aa[q_start..=q_end],
                    &q_cb[q_start..=q_end],
                    &t_ss[t_start..=t_end],
                    &t_aa[t_start..=t_end],
                    &mat_ss.sub,
                    &mat_aa.sub,
                    dual,
                    fwd.score,
                    go,
                    ge,
                );
                (q_start, q_end, t_start, t_end)
            };
            if let Some(t_) = tt0 {
                ns_trace.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }

            let qcov = compute_cov(final_qs as u32, final_qe as u32, qlen as u32);
            let tcov = compute_cov(final_ts as u32, final_te as u32, tlen as u32);
            if !passes_cov(p.cov, p.cov_mode, qcov, tcov) {
                rejected += 1;
                if rejected >= p.max_rejected {
                    break;
                }
                continue;
            }

            // Count identity, mismatches, gaps, and aligned residue coordinate pairs
            let mut alnlen = 0u32;
            let mut nident = 0u32;
            let mut mismatch = 0u32;
            let mut gapopen = 0u32;
            let mut qp = final_qs;
            let mut tp = final_ts;
            w.aligned_pairs.clear();
            if let Some(ref runs) = tm_runs {
                for &(len, op) in runs {
                    alnlen += len;
                    match op {
                        b'M' => {
                            for _ in 0..len {
                                if qp < qlen && tp < tlen {
                                    if q_aa[qp] == t_aa[tp] && q_aa[qp] < 20 {
                                        nident += 1;
                                    } else {
                                        mismatch += 1;
                                    }
                                    if need_metrics {
                                        w.aligned_pairs.push((qp, tp));
                                    }
                                }
                                qp += 1;
                                tp += 1;
                            }
                        }
                        b'I' => {
                            gapopen += 1;
                            qp += len as usize;
                        }
                        _ => {
                            gapopen += 1;
                            tp += len as usize;
                        }
                    }
                }
            } else {
                let ops_slice = &w.tr_ws.ops;
                let aligned_pairs = &mut w.aligned_pairs;
                alnlen = ops_slice.len() as u32;
                let mut prev_op = 0u8;
                for &op in ops_slice.iter().rev() {
                    match op {
                        b'M' => {
                            if qp < qlen && tp < tlen {
                                if q_aa[qp] == t_aa[tp] && q_aa[qp] < 20 {
                                    nident += 1;
                                } else {
                                    mismatch += 1;
                                }
                                if need_metrics {
                                    aligned_pairs.push((qp, tp));
                                }
                            }
                            qp += 1;
                            tp += 1;
                            prev_op = b'M';
                        }
                        b'I' => {
                            if prev_op != b'I' {
                                gapopen += 1;
                            }
                            qp += 1;
                            prev_op = b'I';
                        }
                        _ => {
                            if prev_op != b'D' {
                                gapopen += 1;
                            }
                            tp += 1;
                            prev_op = b'D';
                        }
                    }
                }
            }
            if (alnlen as usize) < p.min_aln_len {
                rejected += 1;
                if rejected >= p.max_rejected {
                    break;
                }
                continue;
            }
            let denom = match p.seq_id_mode {
                1 => qlen.min(tlen).max(1) as f32,
                2 => qlen.max(tlen).max(1) as f32,
                _ => alnlen.max(1) as f32,
            };
            let fident = nident as f32 / denom;
            if fident < p.min_seq_id {
                rejected += 1;
                if rejected >= p.max_rejected {
                    break;
                }
                continue;
            }

            // Exact upper-bound reject for TM-score threshold modes 1 (query) and 2 (target)
            // before decoding C-alpha or running Kabsch.
            if p.tmscore_thr > 0.0 && (p.tmscore_thr_mode == 1 || p.tmscore_thr_mode == 2) {
                let np = w.aligned_pairs.len();
                let upper = if np < 3 || !q.has_ca || !t.has_ca {
                    0.0f32
                } else {
                    let norm = if p.tmscore_thr_mode == 1 { qlen.max(1) } else { tlen.max(1) };
                    (np as f64 / norm as f64).min(1.0) as f32
                };
                if upper < p.tmscore_thr {
                    rejected += 1;
                    if rejected >= p.max_rejected {
                        break;
                    }
                    continue;
                }
            }

            let can_metrics = q.has_ca && t.has_ca && w.aligned_pairs.len() >= 3;
            let compute_tm_here = need_tm
                && can_metrics
                && (p.need_tm || p.tmscore_thr > 0.0 || p.alignment_type == 1 || bits > 0);
            let compute_lddt_here = need_lddt
                && can_metrics
                && (p.need_lddt || p.lddt_thr > 0.0 || bits > 0);

            let mut alntm = 0.0f32;
            let mut qtm = 0.0f32;
            let mut ttm = 0.0f32;
            let mut rmsd = 0.0f32;
            let mut lddt = 0.0f32;
            let mut t_ca_decoded = false;

            if compute_tm_here {
                let WorkerWs { ref mut sm_ws, ref aligned_pairs, ref mut q_ca_buf, ref mut t_ca_buf, .. } = *w;
                let q_ca: &[[f32; 3]] = if let Some(qf) = q_ca_flat {
                    let o = q.off[qi];
                    &qf[o..o + qlen]
                } else {
                    if !q_ca_loaded {
                        q.decode_ca_into(qi, q_ca_buf);
                        q_ca_loaded = true;
                    }
                    q_ca_buf
                };
                let t_ca: &[[f32; 3]] = if let Some(tf) = t_ca_flat {
                    let o = t.off[ti];
                    &tf[o..o + tlen]
                } else {
                    t.decode_ca_into(ti, t_ca_buf);
                    t_ca_decoded = true;
                    t_ca_buf
                };
                let tm0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                let tm = compute_tm_metrics_opts(sm_ws, q_ca, t_ca, aligned_pairs, tm_opts);
                if let Some(t_) = tm0 {
                    ns_tm.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                alntm = tm.alntmscore;
                qtm = tm.qtmscore;
                ttm = tm.ttmscore;
                rmsd = tm.rmsd;
            }

            let tm_check = match p.tmscore_thr_mode {
                1 => qtm,
                2 => ttm,
                _ => alntm,
            };
            if tm_check < p.tmscore_thr {
                rejected += 1;
                if rejected >= p.max_rejected {
                    break;
                }
                continue;
            }

            if compute_lddt_here {
                let WorkerWs { ref mut sm_ws, ref aligned_pairs, ref mut q_ca_buf, ref mut t_ca_buf, .. } = *w;
                if q_lddt_idx.is_none() {
                    let q_ca: &[[f32; 3]] = if let Some(qf) = q_ca_flat {
                        let o = q.off[qi];
                        &qf[o..o + qlen]
                    } else {
                        if !q_ca_loaded {
                            q.decode_ca_into(qi, q_ca_buf);
                            q_ca_loaded = true;
                        }
                        q_ca_buf
                    };
                    q_lddt_idx = Some(QueryLddtIndex::build(q_ca));
                }
                let qli = q_lddt_idx.as_ref().unwrap();
                let t_ca: &[[f32; 3]] = if let Some(tf) = t_ca_flat {
                    let o = t.off[ti];
                    &tf[o..o + tlen]
                } else {
                    if !t_ca_decoded {
                        t.decode_ca_into(ti, t_ca_buf);
                    }
                    t_ca_buf
                };
                let ld0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                lddt = compute_lddt_indexed(sm_ws, qli, t_ca, aligned_pairs);
                if let Some(t_) = ld0 {
                    ns_lddt.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
            }

            if lddt < p.lddt_thr {
                rejected += 1;
                if rejected >= p.max_rejected {
                    break;
                }
                continue;
            }

            let (final_bits, final_eval, final_prob) = if p.alignment_type == 1 {
                // TMalign mode reports TM-score based significance
                let b = (qtm.max(ttm) * 100.0).round() as i32;
                let ev = (1.0 - qtm.max(ttm) as f64).clamp(0.0, 1.0);
                (b, ev, qtm.max(ttm) as f64)
            } else {
                (bits, evalue, prob)
            };

            let cigar = if p.need_cigar {
                if let Some(ref runs) = tm_runs {
                    format_cigar(runs)
                } else {
                    format_cigar_from_ops_rev(&w.tr_ws.ops)
                }
            } else {
                String::new()
            };

            out.push(AlnHit {
                q_idx: qi as u32,
                t_idx: ti as u32,
                raw_score: fwd.score,
                bits: final_bits,
                evalue: final_eval,
                prob: final_prob,
                fident,
                nident,
                alnlen,
                mismatch,
                gapopen,
                qstart: final_qs as u32,
                qend: final_qe as u32,
                tstart: final_ts as u32,
                tend: final_te as u32,
                qcov,
                tcov,
                alntmscore: alntm,
                qtmscore: qtm,
                ttmscore: ttm,
                lddt,
                rmsd,
                cigar,
            });
            if out.len() >= p.max_accept {
                break;
            }
        }

        // Deterministic sort per query
        if p.alignment_type == 1 {
            out.sort_by(|a, b| {
                b.qtmscore
                    .max(b.ttmscore)
                    .total_cmp(&a.qtmscore.max(a.ttmscore))
                    .then(a.t_idx.cmp(&b.t_idx))
            });
        } else if p.sort_by_structure_bits && q.has_ca && t.has_ca {
            out.sort_by(|a, b| {
                let sa = (a.bits.max(0) as f64) * ((a.lddt.max(0.0) * a.alntmscore.max(0.0)) as f64).sqrt();
                let sb = (b.bits.max(0) as f64) * ((b.lddt.max(0.0) * b.alntmscore.max(0.0)) as f64).sqrt();
                sb.total_cmp(&sa)
                    .then(b.bits.cmp(&a.bits))
                    .then(a.t_idx.cmp(&b.t_idx))
            });
        } else {
            out.sort_by(|a, b| {
                a.evalue
                    .total_cmp(&b.evalue)
                    .then(b.bits.cmp(&a.bits))
                    .then(a.t_idx.cmp(&b.t_idx))
            });
        }
        out
    });

    if prof_on {
        let passed: usize = res.iter().map(|v| v.len()).sum();
        eprintln!(
            "[PROF]   align_hits pairs={} passed={} use_gpu={} gpu_fwd={:.3}s cpu_stage={:.3}s (sum-thread: fwd={:.3}s rev={:.3}s trace={:.3}s tm={:.3}s lddt={:.3}s)",
            total_pairs,
            passed,
            use_gpu_sw,
            t_gpufwd.as_secs_f64(),
            t0.elapsed().as_secs_f64(),
            ns_fwd.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            ns_rev.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            ns_trace.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            ns_tm.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            ns_lddt.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
        );
    }

    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent pure-Rust unbanded Gotoh affine-gap global DP oracle over (0..ql, 0..tl)
    /// anchored at (0, 0) and ending at (ql-1, tl-1).
    #[allow(clippy::too_many_arguments)]
    fn oracle_global_gotoh_score(
        q_ss: &[u8],
        q_aa: &[u8],
        q_cb: &[i16],
        t_ss: &[u8],
        t_aa: &[u8],
        mat_ss: &[[i16; ALPH]; ALPH],
        mat_aa: &[[i16; ALPH]; ALPH],
        dual: bool,
        go: i32,
        ge: i32,
    ) -> i32 {
        let ql = q_ss.len();
        let tl = t_ss.len();
        let mut h = vec![vec![TB_NEG_INF; tl]; ql];
        let mut e = vec![vec![TB_NEG_INF; tl]; ql];
        let mut f = vec![vec![TB_NEG_INF; tl]; ql];
        let sub = |i: usize, j: usize| -> i32 {
            let mut s = mat_ss[q_ss[i] as usize][t_ss[j] as usize] as i32 + q_cb[i] as i32;
            if dual {
                s += mat_aa[q_aa[i] as usize][t_aa[j] as usize] as i32;
            }
            s
        };
        h[0][0] = sub(0, 0).max(TB_NEG_INF);
        for j in 1..tl {
            let open_f = h[0][j - 1] - go;
            let ext_f = f[0][j - 1] - ge;
            f[0][j] = open_f.max(ext_f);
            h[0][j] = TB_NEG_INF.max(f[0][j]);
        }
        for i in 1..ql {
            for j in 0..tl {
                let diag = if j == 0 { TB_NEG_INF } else { h[i - 1][j - 1] + sub(i, j) };
                e[i][j] = (h[i - 1][j] - go).max(e[i - 1][j] - ge);
                f[i][j] = if j == 0 {
                    TB_NEG_INF
                } else {
                    (h[i][j - 1] - go).max(f[i][j - 1] - ge)
                };
                h[i][j] = diag.max(e[i][j]).max(f[i][j]);
            }
        }
        h[ql - 1][tl - 1]
    }

    /// Independent CIGAR re-scorer: replays reverse ops from (0, 0) to (ql-1, tl-1) and returns
    /// `(exact_score, final_q_len, final_t_len)`.
    #[allow(clippy::too_many_arguments)]
    fn rescore_ops_rev(
        ops_rev: &[u8],
        q_ss: &[u8],
        q_aa: &[u8],
        q_cb: &[i16],
        t_ss: &[u8],
        t_aa: &[u8],
        mat_ss: &[[i16; ALPH]; ALPH],
        mat_aa: &[[i16; ALPH]; ALPH],
        dual: bool,
        go: i32,
        ge: i32,
    ) -> (i32, usize, usize) {
        let mut score = 0i32;
        let mut qi = 0usize;
        let mut ti = 0usize;
        let mut prev_op = 0u8;
        for &op in ops_rev.iter().rev() {
            match op {
                b'M' => {
                    let mut s = mat_ss[q_ss[qi] as usize][t_ss[ti] as usize] as i32 + q_cb[qi] as i32;
                    if dual {
                        s += mat_aa[q_aa[qi] as usize][t_aa[ti] as usize] as i32;
                    }
                    score += s;
                    qi += 1;
                    ti += 1;
                }
                b'I' => {
                    score -= if prev_op == b'I' { ge } else { go };
                    qi += 1;
                }
                b'D' => {
                    score -= if prev_op == b'D' { ge } else { go };
                    ti += 1;
                }
                other => panic!("unexpected op byte {other}"),
            }
            prev_op = op;
        }
        (score, qi, ti)
    }

    fn host_has_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    fn host_has_avx512() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512dq")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[test]
    fn traceback_row_kernels_exact_vs_scalar_bits_widths_and_ties() {
        let mut mat_ss = SubMatrix::mat3di(2.1).sub;
        let mut mat_aa = SubMatrix::blosum62(1.4).sub;
        // Also test an adversarial tie-heavy matrix with constant / small integer scores
        let mut tie_mat = [[0i16; ALPH]; ALPH];
        for row in &mut tie_mat {
            for (c, val) in row.iter_mut().enumerate() {
                *val = if c % 3 == 0 { 0 } else if c % 3 == 1 { -5 } else { 5 };
            }
        }

        let mut st = 0xdead_beef_cafe_1234u64;
        let mut next_u64 = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };

        let widths = [1usize, 2, 7, 8, 9, 10, 15, 16, 17, 18, 23, 24, 25, 31, 32, 33, 64, 65];
        let mut tested_avx2 = false;
        let mut tested_avx512 = false;

        for (case_idx, &(go, ge, use_tie)) in [
            (20i32, 2i32, false),
            (10, 1, false),
            (5, 5, false),   // equal gap penalties (go == ge)
            (5, 5, true),    // equal gap penalties + tie-heavy scores
            (10, 2, true),   // tie-heavy scores
            (2, 5, false),   // go < ge (SIMD kernels fall back to scalar tail)
        ]
        .iter()
        .enumerate()
        {
            let rss = if use_tie { &tie_mat[0] } else { &mat_ss[case_idx % 20] };
            let raa = if use_tie { &tie_mat[1] } else { &mat_aa[(case_idx * 3) % 20] };

            for &width in &widths {
                for &j_lo in &[0usize, 3usize] {
                    let j_hi = j_lo + width - 1;
                    let tl = j_hi + 4;
                    let tss: Vec<u8> = (0..tl).map(|_| (next_u64() % 20) as u8).collect();
                    let taa: Vec<u8> = (0..tl).map(|_| (next_u64() % 20) as u8).collect();
                    let u_start = 4usize;
                    let stride = u_start + width + 4;
                    let mut hp = vec![TB_NEG_INF; stride + 2];
                    let mut ec_init = vec![TB_NEG_INF; stride + 2];

                    // Craft inputs that force both long horizontal F extensions across multiple vector
                    // lanes AND ties between diag, E, F, open_e/ext_e, open_f/ext_f.
                    for u in u_start..=(u_start + width) {
                        if use_tie {
                            let base = ((next_u64() % 5) as i32) * 5;
                            hp[u] = base;
                            ec_init[u] = base - (go - ge);
                        } else if u == u_start {
                            hp[u] = 500; // huge left seed to force multi-lane F extension!
                            ec_init[u] = 480;
                        } else {
                            hp[u] = (next_u64() % 40) as i32 - 30;
                            ec_init[u] = (next_u64() % 40) as i32 - 30;
                        }
                    }

                    for dual in [true, false] {
                        let cb = if use_tie { 0 } else { (case_idx as i32) - 2 };
                        let mut hc_sc = vec![TB_NEG_INF; stride + 2];
                        let mut ec_sc = ec_init.clone();
                        let mut dp_sc = vec![0xAAu8; stride + 2];
                        unsafe {
                            if dual {
                                banded_row_step::<true>(
                                    j_lo, j_hi, u_start, 0, go, ge, cb, rss, raa,
                                    tss.as_ptr(), taa.as_ptr(),
                                    hp.as_ptr(), hc_sc.as_mut_ptr(), ec_sc.as_mut_ptr(), dp_sc.as_mut_ptr(),
                                );
                            } else {
                                banded_row_step::<false>(
                                    j_lo, j_hi, u_start, 0, go, ge, cb, rss, raa,
                                    tss.as_ptr(), taa.as_ptr(),
                                    hp.as_ptr(), hc_sc.as_mut_ptr(), ec_sc.as_mut_ptr(), dp_sc.as_mut_ptr(),
                                );
                            }
                        }

                        if host_has_avx2() {
                            tested_avx2 = true;
                            let mut hc_v = vec![TB_NEG_INF; stride + 2];
                            let mut ec_v = ec_init.clone();
                            let mut dp_v = vec![0xAAu8; stride + 2];
                            unsafe {
                                fs_tb_row_avx2(
                                    j_lo as i32, j_hi as i32, u_start as i32, go, ge, cb,
                                    rss.as_ptr(), raa.as_ptr(), dual as i32,
                                    tss.as_ptr(), taa.as_ptr(),
                                    hp.as_ptr(), hc_v.as_mut_ptr(), ec_v.as_mut_ptr(), dp_v.as_mut_ptr(),
                                );
                            }
                            assert_eq!(hc_v, hc_sc, "AVX2 H mismatch width={width} j_lo={j_lo} dual={dual} go={go} ge={ge} tie={use_tie}");
                            assert_eq!(ec_v, ec_sc, "AVX2 E mismatch width={width} j_lo={j_lo} dual={dual} go={go} ge={ge} tie={use_tie}");
                            assert_eq!(dp_v, dp_sc, "AVX2 dp bits mismatch width={width} j_lo={j_lo} dual={dual} go={go} ge={ge} tie={use_tie}");
                        }

                        if host_has_avx512() {
                            tested_avx512 = true;
                            let mut hc_v = vec![TB_NEG_INF; stride + 2];
                            let mut ec_v = ec_init.clone();
                            let mut dp_v = vec![0xAAu8; stride + 2];
                            unsafe {
                                fs_tb_row_avx512(
                                    j_lo as i32, j_hi as i32, u_start as i32, go, ge, cb,
                                    rss.as_ptr(), raa.as_ptr(), dual as i32,
                                    tss.as_ptr(), taa.as_ptr(),
                                    hp.as_ptr(), hc_v.as_mut_ptr(), ec_v.as_mut_ptr(), dp_v.as_mut_ptr(),
                                );
                            }
                            assert_eq!(hc_v, hc_sc, "AVX512 H mismatch width={width} j_lo={j_lo} dual={dual} go={go} ge={ge} tie={use_tie}");
                            assert_eq!(ec_v, ec_sc, "AVX512 E mismatch width={width} j_lo={j_lo} dual={dual} go={go} ge={ge} tie={use_tie}");
                            assert_eq!(dp_v, dp_sc, "AVX512 dp bits mismatch width={width} j_lo={j_lo} dual={dual} go={go} ge={ge} tie={use_tie}");
                        }
                    }
                }
            }
        }
        // Suppress unused mut warnings
        let _ = (&mut mat_ss, &mut mat_aa, tested_avx2, tested_avx512);
        #[cfg(target_arch = "x86_64")]
        if host_has_avx2() {
            assert!(tested_avx2);
        }
        if host_has_avx512() {
            assert!(tested_avx512);
        }
    }

    #[test]
    fn banded_traceback_independent_oracle_and_forced_isa_parity() {
        let mat_ss = SubMatrix::mat3di(2.1);
        let mat_aa = SubMatrix::blosum62(1.4);
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut next_seq = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (st % 20) as u8
                })
                .collect()
        };

        struct TbCase {
            qss: Vec<u8>,
            qaa: Vec<u8>,
            cb: Vec<i16>,
            tss: Vec<u8>,
            taa: Vec<u8>,
            go: i32,
            ge: i32,
            label: &'static str,
        }
        let mut cases: Vec<TbCase> = Vec::new();
        for &(ql, tl) in &[
            (1usize, 1usize), (1, 15), (15, 1), (7, 7), (8, 8), (9, 9),
            (15, 15), (16, 16), (17, 17), (25, 40), (45, 22), (35, 35),
        ] {
            let qss = next_seq(ql);
            let qaa = next_seq(ql);
            let tss = next_seq(tl);
            let taa = next_seq(tl);
            let cb: Vec<i16> = (0..ql).map(|i| ((i % 5) as i16) - 2).collect();
            cases.push(TbCase {
                qss: qss.clone(), qaa: qaa.clone(), cb: cb.clone(),
                tss: tss.clone(), taa: taa.clone(), go: 20, ge: 2, label: "normal",
            });
            cases.push(TbCase { qss, qaa, cb, tss, taa, go: 4, ge: 4, label: "equal_gap" });
        }

        // Long horizontal & vertical gaps crossing multiple vector lanes + triggering band widening:
        // q = A(12) + B(28) + C(12), t = A(12) + C(12) (28-res insertion) and swapped (28-res deletion),
        // plus equal-length pair with a 25-res shift in the middle requiring band > initial bw = 16!
        let a_ss = vec![0u8; 12];
        let c_ss = vec![19u8; 12];
        let mid_a = vec![5u8; 26];
        let mid_b = vec![12u8; 26];
        let mut q_wide = Vec::new();
        q_wide.extend_from_slice(&a_ss);
        q_wide.extend_from_slice(&mid_a);
        q_wide.extend_from_slice(&c_ss);
        let mut t_wide = Vec::new();
        t_wide.extend_from_slice(&mid_b);
        t_wide.extend_from_slice(&a_ss);
        t_wide.extend_from_slice(&c_ss);
        let cb_wide = vec![0i16; q_wide.len()];
        cases.push(TbCase {
            qss: q_wide.clone(), qaa: q_wide, cb: cb_wide,
            tss: t_wide.clone(), taa: t_wide, go: 10, ge: 1, label: "band_widen",
        });

        let mut isas = vec![Isa::Scalar];
        if host_has_avx2() {
            isas.push(Isa::Avx2);
        }
        if host_has_avx512() {
            isas.push(Isa::Avx512);
        }

        let mut ws = TraceWs::default();
        for c in &cases {
            let (qss, qaa, cb, tss, taa, go, ge, label) =
                (&c.qss, &c.qaa, &c.cb, &c.tss, &c.taa, &c.go, &c.ge, &c.label);
            for dual in [true, false] {
                let oracle_sc = oracle_global_gotoh_score(
                    qss, qaa, cb, tss, taa, &mat_ss.sub, &mat_aa.sub, dual, *go, *ge,
                );
                let mut ref_cigar: Option<String> = None;
                for &isa in &isas {
                    let (ops_rev, end_sc) = banded_traceback_ops_with_isa(
                        &mut ws, qss, qaa, cb, tss, taa,
                        &mat_ss.sub, &mat_aa.sub, dual, oracle_sc, *go, *ge, isa,
                    );
                    assert_eq!(
                        end_sc, oracle_sc,
                        "traceback score != independent Gotoh oracle ({label}, isa={isa:?}, dual={dual}, ql={}, tl={})",
                        qss.len(), tss.len()
                    );
                    let (rescored, qi, ti) = rescore_ops_rev(
                        ops_rev, qss, qaa, cb, tss, taa,
                        &mat_ss.sub, &mat_aa.sub, dual, *go, *ge,
                    );
                    assert_eq!((qi, ti), (qss.len(), tss.len()), "CIGAR end coordinates mismatch ({label})");
                    assert_eq!(rescored, oracle_sc, "re-scored CIGAR != oracle score ({label}, isa={isa:?})");

                    let cig_rev = format_cigar_from_ops_rev(ops_rev);
                    let runs = banded_traceback(
                        &mut ws, qss, qaa, cb, tss, taa,
                        &mat_ss.sub, &mat_aa.sub, dual, oracle_sc, *go, *ge,
                    );
                    assert_eq!(format_cigar(&runs), cig_rev);
                    match &ref_cigar {
                        None => ref_cigar = Some(cig_rev),
                        Some(rc) => assert_eq!(
                            &cig_rev, rc,
                            "CIGAR mismatch vs Scalar ({label}, isa={isa:?}, dual={dual})"
                        ),
                    }
                }
            }
        }
    }

    #[test]
    fn raw_sw_score_matches_independent_local_gotoh_oracle() {
        let mat_ss = SubMatrix::mat3di(2.1);
        let mat_aa = SubMatrix::blosum62(1.4);
        let qss: Vec<u8> = (0..29).map(|i| ((i * 7 + 3) % 20) as u8).collect();
        let qaa: Vec<u8> = (0..29).map(|i| ((i * 5 + 1) % 20) as u8).collect();
        let tss: Vec<u8> = (0..37).map(|i| ((i * 7 + 1) % 20) as u8).collect();
        let taa: Vec<u8> = (0..37).map(|i| ((i * 5 + 2) % 20) as u8).collect();
        let cb = vec![0i16; qss.len()];

        for (dual, go, ge) in [(true, 10, 1), (false, 10, 1)] {
            // Independent local Gotoh SW oracle
            let ql = qss.len();
            let tl = tss.len();
            let mut h = vec![vec![0i32; tl + 1]; ql + 1];
            let mut e = vec![vec![0i32; tl + 1]; ql + 1];
            let mut f = vec![vec![0i32; tl + 1]; ql + 1];
            let mut best = 0i32;
            for i in 1..=ql {
                for j in 1..=tl {
                    let mut s = mat_ss.sub[qss[i - 1] as usize][tss[j - 1] as usize] as i32;
                    if dual {
                        s += mat_aa.sub[qaa[i - 1] as usize][taa[j - 1] as usize] as i32;
                    }
                    e[i][j] = (h[i - 1][j] - go).max(e[i - 1][j] - ge).max(0);
                    f[i][j] = (h[i][j - 1] - go).max(f[i][j - 1] - ge).max(0);
                    h[i][j] = (h[i - 1][j - 1] + s).max(e[i][j]).max(f[i][j]).max(0);
                    best = best.max(h[i][j]);
                }
            }
            let exact = sw_exact_i32(
                &qss, &qaa, &cb, &tss, &taa, &mat_ss.sub, &mat_aa.sub, dual, false, go, ge, None,
            );
            assert_eq!(exact.score, best, "sw_exact_i32 raw_score != independent local Gotoh oracle (dual={dual})");
            let mut sw_ws = Vec::new();
            let cfg = SwCfg { go, ge, rev: false, terminate: -1 };
            if host_has_avx2() {
                let prof = StripedProfile::build(&qss, &qaa, &cb, &mat_ss.sub, &mat_aa.sub, dual, false, 16);
                let res = prof.run(&tss, &taa, SwCfg { ..cfg }, &mut sw_ws);
                assert_eq!(res.score, best, "AVX2 SW raw_score != independent local Gotoh oracle (dual={dual})");
            }
            if host_has_avx512() {
                let prof = StripedProfile::build(&qss, &qaa, &cb, &mat_ss.sub, &mat_aa.sub, dual, false, 32);
                let res = prof.run(&tss, &taa, cfg, &mut sw_ws);
                assert_eq!(res.score, best, "AVX512 SW raw_score != independent local Gotoh oracle (dual={dual})");
            }
        }
    }
}

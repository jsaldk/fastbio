//! Dual-alphabet (3Di + AA) and 3Di-only Gotoh Smith-Waterman alignment engine:
//! AVX-512 (32 x i16), AVX2 (16 x i16), CUDA 13/12 GPU batch, and exact i32 scalar fallback,
//! plus banded affine-gap traceback, calibrated bitscore, E-value, and homology probability.

use crate::fsdb::StructDb;
use crate::matrix::{SubMatrix, ALPH};
use crate::prefilter::PrefHit;
use crate::tmscore::{compute_lddt_indexed, compute_tm_metrics_ws, tm_align_pair, QueryLddtIndex, StructMetricWs};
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
    pub need_struct_metrics: bool,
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
    let ql = q_ss.len();
    let tl = t_ss.len();
    if ql == 0 || tl == 0 {
        return Vec::new();
    }
    let mut bw = (ql as i32 - tl as i32).abs().max(8) + 8;
    let max_bw = (ql.max(tl) as i32) + 2;
    const NEG_INF: i32 = -500_000_000;

    loop {
        let stride = (2 * bw + 1) as usize;
        let total = ql * stride;
        if ws.dir.len() < total {
            ws.dir.resize(total, 0);
        }
        ws.h_prev.clear();
        ws.h_prev.resize(stride + 2, NEG_INF);
        ws.h_cur.clear();
        ws.h_cur.resize(stride + 2, NEG_INF);
        ws.e_cur.clear();
        ws.e_cur.resize(stride + 2, NEG_INF);

        let mut end_score = NEG_INF;
        for i in 0..ql {
            let j_lo = (i as i32 - bw).max(0) as usize;
            let j_hi = (i as i32 + bw).min(tl as i32 - 1) as usize;
            ws.h_cur[..stride].fill(NEG_INF);
            let mut f_val = NEG_INF;
            let qs = q_ss[i] as usize;
            let qa = q_aa[i] as usize;
            let cb = q_cb[i] as i32;
            let rss = &mat_ss[qs];
            let raa = &mat_aa[qa];
            let row_off = i * stride;
            let hp = ws.h_prev.as_ptr();
            let hc = ws.h_cur.as_mut_ptr();
            let ec = ws.e_cur.as_mut_ptr();
            let dp = ws.dir.as_mut_ptr();
            let tss_p = t_ss.as_ptr();
            let taa_p = t_aa.as_ptr();
            let mut u = (j_lo as i32 - i as i32 + bw) as usize;
            for j in j_lo..=j_hi {
                let mut sub = unsafe { rss[*tss_p.add(j) as usize] as i32 + cb };
                if dual {
                    sub += unsafe { raa[*taa_p.add(j) as usize] as i32 };
                }
                let diag = if i == 0 && j == 0 {
                    sub
                } else if i == 0 || j == 0 {
                    NEG_INF
                } else {
                    unsafe { *hp.add(u) + sub }
                };

                let (e_val, e_ext) = if i == 0 {
                    (NEG_INF, 0u8)
                } else {
                    let up_u = u + 1;
                    let (h_up, e_up) = if up_u < stride {
                        unsafe { (*hp.add(up_u), *ec.add(up_u)) }
                    } else {
                        (NEG_INF, NEG_INF)
                    };
                    let open = h_up - go;
                    let ext = e_up - ge;
                    if ext >= open { (ext, 1u8) } else { (open, 0u8) }
                };

                let (f_next, f_ext) = if j == 0 || j == j_lo {
                    (NEG_INF, 0u8)
                } else {
                    let h_left = unsafe { *hc.add(u - 1) };
                    let open = h_left - go;
                    let ext = f_val - ge;
                    if ext >= open { (ext, 1u8) } else { (open, 0u8) }
                };
                f_val = f_next;

                let (h_val, h_src) = if diag >= e_val && diag >= f_val {
                    (diag, 0u8)
                } else if e_val >= f_val {
                    (e_val, 1u8)
                } else {
                    (f_val, 2u8)
                };
                unsafe {
                    *hc.add(u) = h_val;
                    *ec.add(u) = e_val;
                    *dp.add(row_off + u) = h_src | (e_ext << 2) | (f_ext << 3);
                }
                u += 1;
            }
            if i + 1 == ql {
                let u_end = (tl as i32 - 1 - i as i32 + bw) as usize;
                if u_end < stride {
                    end_score = ws.h_cur[u_end];
                }
            }
            std::mem::swap(&mut ws.h_prev, &mut ws.h_cur);
        }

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
            ws.ops.reverse();
            let mut runs: Vec<(u32, u8)> = Vec::new();
            for &op in &ws.ops {
                if let Some(last) = runs.last_mut() {
                    if last.1 == op {
                        last.0 += 1;
                        continue;
                    }
                }
                runs.push((1, op));
            }
            return runs;
        }
        bw = (bw * 2).min(max_bw);
    }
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

    let need_metrics = p.need_struct_metrics
        || p.sort_by_structure_bits
        || p.tmscore_thr > 0.0
        || p.lddt_thr > 0.0
        || p.alignment_type == 1;
    let need_trace = p.need_trace || p.need_cigar || need_metrics || p.min_seq_id > 0.0 || p.min_aln_len > 0;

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
        let mut w = workers[th].lock().unwrap();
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
                        || (!(p.need_struct_metrics || p.tmscore_thr > 0.0 || p.lddt_thr > 0.0 || bits > 0))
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
            let (final_qs, final_qe, final_ts, final_te, runs) = if p.alignment_type == 1 && q.has_ca && t.has_ca {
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
                if !q_ca_loaded {
                    q.decode_ca_into(qi, &mut w.q_ca_buf);
                    q_ca_loaded = true;
                }
                t.decode_ca_into(ti, &mut w.t_ca_buf);
                tm_align_pair(&w.q_ca_buf, &w.t_ca_buf, q_start, t_start, &seed_runs)
            } else if need_trace {
                let runs = banded_traceback(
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
                (q_start, q_end, t_start, t_end, runs)
            } else {
                (q_start, q_end, t_start, t_end, vec![((q_end - q_start + 1) as u32, b'M')])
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
            for &(len, op) in &runs {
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

            let compute_metrics_here = need_metrics
                && q.has_ca
                && t.has_ca
                && w.aligned_pairs.len() >= 3
                && (p.need_struct_metrics || p.tmscore_thr > 0.0 || p.lddt_thr > 0.0 || p.alignment_type == 1 || bits > 0);
            let (alntm, qtm, ttm, rmsd, lddt) = if compute_metrics_here {
                if !q_ca_loaded {
                    q.decode_ca_into(qi, &mut w.q_ca_buf);
                    q_ca_loaded = true;
                }
                if q_lddt_idx.is_none() {
                    q_lddt_idx = Some(QueryLddtIndex::build(&w.q_ca_buf));
                }
                let qli = q_lddt_idx.as_ref().unwrap();
                t.decode_ca_into(ti, &mut w.t_ca_buf);
                let WorkerWs { ref mut sm_ws, ref aligned_pairs, ref q_ca_buf, ref t_ca_buf, .. } = *w;
                let tm0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                let tm = compute_tm_metrics_ws(sm_ws, q_ca_buf, t_ca_buf, aligned_pairs);
                if let Some(t_) = tm0 {
                    ns_tm.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                let ld0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                let ld = compute_lddt_indexed(sm_ws, qli, t_ca_buf, aligned_pairs);
                if let Some(t_) = ld0 {
                    ns_lddt.fetch_add(t_.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                (tm.alntmscore, tm.qtmscore, tm.ttmscore, tm.rmsd, ld)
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

            let (final_bits, final_eval, final_prob) = if p.alignment_type == 1 {
                // TMalign mode reports TM-score based significance
                let b = (qtm.max(ttm) * 100.0).round() as i32;
                let ev = (1.0 - qtm.max(ttm) as f64).clamp(0.0, 1.0);
                (b, ev, qtm.max(ttm) as f64)
            } else {
                (bits, evalue, prob)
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
                cigar: if p.need_cigar { format_cigar(&runs) } else { String::new() },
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

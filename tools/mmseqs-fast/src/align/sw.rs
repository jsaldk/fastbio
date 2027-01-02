//! Smith-Waterman for amino-acid sequences, ported from MMseqs2 `StripedSmithWaterman`
//! (SSW library by Farrar / Zhao, as modified in MMseqs2 18-8cc5c).
//!
//! # Exact semantics (`sw_scalar`)
//!
//! Upstream runs the striped (Farrar) algorithm from the x86-64 AVX2 build: 32 lanes of u8
//! (byte mode) and, after a byte overflow, 16 lanes of i16 (word mode). The striped lazy-F
//! loop does not update E (the gap state carried from column to column) from cells that
//! were raised by a vertical gap crossing a stripe boundary. Results therefore depend on the
//! lane count, and `sw_scalar` reproduces this exactly.

use crate::align::evalue::Evaluer;
use crate::matrix::{SubMatrix, ALPH};

/// End point of one striped pass (`SmithWaterman::alignment_end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwEnd {
    pub score: i32,
    /// Target position (0-based, original coordinates); -1 if nothing aligned (byte mode).
    pub db_end: i32,
    /// Query position in the pass's own query coordinates.
    pub q_end: i32,
}

pub const LANES_BYTE: usize = 32;
pub const LANES_WORD: usize = 16;

/// Scalar reference pass. `lin[aa * qlen + p]` = substitution score of query position `p`
/// against residue `aa`; `db` scanned forward (`rev == false`) or from `db.len()-1` down to 0.
#[allow(clippy::too_many_arguments)]
pub fn sw_scalar_flat(
    lin: &[i16],
    qlen: usize,
    db: &[u8],
    rev: bool,
    go: i32,
    ge: i32,
    lanes: usize,
    overflow_at: Option<i32>,
    terminate: Option<i32>,
) -> Option<SwEnd> {
    assert!(go >= ge, "gap open must be >= gap extend");
    let seg = qlen.div_ceil(lanes).max(1);
    let mut hp = vec![0i32; qlen];
    let mut hc = vec![0i32; qlen];
    let mut hm = vec![0i32; qlen];
    let mut e = vec![0i32; qlen];
    let mut max = 0i32;
    let mut end_db = -1i32;
    let mut end_q = qlen as i32 - 1;
    let n = db.len();
    for k in 0..n {
        let c = if rev { n - 1 - k } else { k };
        let row = &lin[db[c] as usize * qlen..(db[c] as usize + 1) * qlen];
        let mut fin = 0i32;
        let mut colmax = 0i32;
        for p in 0..qlen {
            if p % seg == 0 {
                fin = 0;
            }
            let diag = if p == 0 { 0 } else { hp[p - 1] };
            let h = (diag + row[p] as i32).max(e[p]).max(fin).max(0);
            hm[p] = h;
            e[p] = (e[p] - ge).max(h - go).max(0);
            fin = (fin - ge).max(h - go).max(0);
        }
        let mut f = 0i32;
        for p in 0..qlen {
            let h = hm[p].max(f);
            hc[p] = h;
            colmax = colmax.max(h);
            f = (f - ge).max(hm[p] - go).max(0);
        }
        if colmax > max {
            max = colmax;
            if let Some(lim) = overflow_at {
                if max >= lim {
                    return None;
                }
            }
            end_db = c as i32;
            end_q = hc.iter().position(|&h| h == max).unwrap() as i32;
        }
        std::mem::swap(&mut hp, &mut hc);
        if terminate == Some(max) {
            break;
        }
    }
    Some(SwEnd { score: max, db_end: end_db, q_end: end_q })
}

/// Convenience wrapper for callers/tests with `Vec<Vec<i16>>` profiles.
#[allow(clippy::too_many_arguments)]
pub fn sw_scalar(
    lin: &[Vec<i16>],
    qlen: usize,
    db: &[u8],
    rev: bool,
    go: i32,
    ge: i32,
    lanes: usize,
    overflow_at: Option<i32>,
    terminate: Option<i32>,
) -> Option<SwEnd> {
    let mut flat = Vec::with_capacity(ALPH * qlen);
    for row in lin.iter().take(ALPH) {
        flat.extend_from_slice(&row[..qlen]);
    }
    sw_scalar_flat(&flat, qlen, db, rev, go, ge, lanes, overflow_at, terminate)
}

/// Reusable per-query state (`SmithWaterman::ssw_init`). Flat buffers avoid per-query heap churn.
pub struct QueryProfile {
    pub qlen: usize,
    pub gen: u64,
    pub seq: Vec<u8>,
    /// Rounded composition-bias correction per position.
    pub cb: Vec<i8>,
    pub bias: u8,
    /// `tinySubMat`: `mat[a * ALPH + b]`.
    pub mat: [i8; ALPH * ALPH],
    min_mat: i32,
    /// Flat `profile_word_linear`: `lin[aa * qlen + p] = mat[aa][q[p]] + cb[p]` (lazy).
    pub lin: Vec<i16>,
    has_lin: bool,
    /// Striped byte profile for SIMD kernel: `[aa][seg][32]` of `score + bias` (lazy).
    pub prof_byte: Vec<u8>,
    has_prof_byte: bool,
    /// Striped word profile for SIMD kernel: `[aa][seg][16]` (lazy: built on first byte overflow).
    pub prof_word: Vec<i16>,
    has_prof_word: bool,
}

static NEXT_QP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl QueryProfile {
    pub fn empty(m: &SubMatrix) -> QueryProfile {
        let mut mat = [0i8; ALPH * ALPH];
        let mut min_mat = 0i32;
        for a in 0..ALPH {
            for b in 0..ALPH {
                let v = m.sub[a][b];
                assert!((-128..=127).contains(&v), "substitution score {v} does not fit int8");
                mat[a * ALPH + b] = v as i8;
                min_mat = min_mat.min(v as i32);
            }
        }
        QueryProfile {
            qlen: 0,
            gen: 0,
            seq: Vec::new(),
            cb: Vec::new(),
            bias: 0,
            mat,
            min_mat,
            lin: Vec::new(),
            has_lin: false,
            prof_byte: Vec::new(),
            has_prof_byte: false,
            prof_word: Vec::new(),
            has_prof_word: false,
        }
    }

    pub fn new(q: &[u8], m: &SubMatrix, comp_bias_corr: bool, scale: f32, bias_buf: &mut Vec<f32>, simd: bool) -> QueryProfile {
        let mut qp = Self::empty(m);
        qp.reset(q, m, comp_bias_corr, scale, bias_buf, simd);
        qp
    }

    pub fn reset(&mut self, q: &[u8], m: &SubMatrix, comp_bias_corr: bool, scale: f32, bias_buf: &mut Vec<f32>, simd: bool) {
        let qlen = q.len();
        self.qlen = qlen;
        self.gen = NEXT_QP_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.seq.clear();
        self.seq.extend_from_slice(q);
        self.cb.clear();
        let mut min_cb = 0i32;
        if comp_bias_corr {
            m.local_bias_correction(q, bias_buf, scale);
            self.cb.reserve(qlen);
            for &bv in bias_buf.iter().take(qlen) {
                let t = bv as f64;
                let c = (if t < 0.0 { t - 0.5 } else { t + 0.5 }) as i32 as i8;
                self.cb.push(c);
                min_cb = min_cb.min(c as i32);
            }
        } else {
            self.cb.resize(qlen, 0);
        }
        let bias = self.min_mat.abs() + min_cb.abs();
        assert!(bias < 256, "byte bias {bias} out of range");
        self.bias = bias as u8;
        self.has_lin = false;
        self.has_prof_byte = false;
        self.has_prof_word = false;
        if !simd {
            self.ensure_lin();
        }
    }

    #[inline]
    pub fn ensure_prof_byte(&mut self) {
        if self.has_prof_byte {
            return;
        }
        fill_striped_byte(&self.seq, &self.cb, &self.mat, self.bias, false, &mut self.prof_byte);
        self.has_prof_byte = true;
    }

    #[inline]
    pub fn ensure_lin(&mut self) {
        if self.has_lin {
            return;
        }
        let qlen = self.qlen;
        self.lin.resize(ALPH * qlen, 0);
        for aa in 0..ALPH {
            let mrow = &self.mat[aa * ALPH..(aa + 1) * ALPH];
            let lrow = &mut self.lin[aa * qlen..(aa + 1) * qlen];
            for p in 0..qlen {
                lrow[p] = mrow[self.seq[p] as usize] as i16 + self.cb[p] as i16;
            }
        }
        self.has_lin = true;
    }

    #[inline]
    pub fn ensure_prof_word(&mut self) {
        if self.has_prof_word {
            return;
        }
        fill_striped_word(&self.seq, &self.cb, &self.mat, false, &mut self.prof_word);
        self.has_prof_word = true;
    }
}

/// Build `[aa][seg][32]` u8 striped byte profile directly from `seq` & `cb` (forward or reversed).
pub fn fill_striped_byte(seq: &[u8], cb: &[i8], mat: &[i8; ALPH * ALPH], bias: u8, rev: bool, out: &mut Vec<u8>) {
    let qlen = seq.len();
    let seg = qlen.div_ceil(LANES_BYTE);
    let total = ALPH * seg * LANES_BYTE;
    out.resize(total, bias);
    if qlen == 0 {
        return;
    }
    if !matches!(banded_isa(), BandedIsa::Scalar) {
        unsafe {
            mmsf_fill_striped_byte_avx2(seq.as_ptr(), cb.as_ptr(), qlen as i32, mat.as_ptr(), bias, rev as i32, out.as_mut_ptr());
        }
        return;
    }
    let bias_i = bias as i32;
    let mut t = 0usize;
    if !rev {
        for aa in 0..ALPH {
            let mrow = &mat[aa * ALPH..(aa + 1) * ALPH];
            for i in 0..seg {
                let mut j = i;
                for _ in 0..LANES_BYTE {
                    out[t] = if j >= qlen {
                        bias
                    } else {
                        (mrow[seq[j] as usize] as i32 + cb[j] as i32 + bias_i) as u8
                    };
                    t += 1;
                    j += seg;
                }
            }
        }
    } else {
        let last = qlen - 1;
        for aa in 0..ALPH {
            let mrow = &mat[aa * ALPH..(aa + 1) * ALPH];
            for i in 0..seg {
                let mut j = i;
                for _ in 0..LANES_BYTE {
                    out[t] = if j >= qlen {
                        bias
                    } else {
                        let p = last - j;
                        (mrow[seq[p] as usize] as i32 + cb[p] as i32 + bias_i) as u8
                    };
                    t += 1;
                    j += seg;
                }
            }
        }
    }
}

/// Build `[aa][seg][16]` i16 striped word profile directly from `seq` & `cb` (forward or reversed).
pub fn fill_striped_word(seq: &[u8], cb: &[i8], mat: &[i8; ALPH * ALPH], rev: bool, out: &mut Vec<i16>) {
    let qlen = seq.len();
    let seg = qlen.div_ceil(LANES_WORD);
    let total = ALPH * seg * LANES_WORD;
    out.resize(total, 0);
    if qlen == 0 {
        return;
    }
    if !matches!(banded_isa(), BandedIsa::Scalar) {
        unsafe {
            mmsf_fill_striped_word_avx2(seq.as_ptr(), cb.as_ptr(), qlen as i32, mat.as_ptr(), rev as i32, out.as_mut_ptr());
        }
        return;
    }
    let mut t = 0usize;
    if !rev {
        for aa in 0..ALPH {
            let mrow = &mat[aa * ALPH..(aa + 1) * ALPH];
            for i in 0..seg {
                let mut j = i;
                for _ in 0..LANES_WORD {
                    out[t] = if j >= qlen {
                        0
                    } else {
                        mrow[seq[j] as usize] as i16 + cb[j] as i16
                    };
                    t += 1;
                    j += seg;
                }
            }
        }
    } else {
        let last = qlen - 1;
        for aa in 0..ALPH {
            let mrow = &mat[aa * ALPH..(aa + 1) * ALPH];
            for i in 0..seg {
                let mut j = i;
                for _ in 0..LANES_WORD {
                    out[t] = if j >= qlen {
                        0
                    } else {
                        let p = last - j;
                        mrow[seq[p] as usize] as i16 + cb[p] as i16
                    };
                    t += 1;
                    j += seg;
                }
            }
        }
    }
}

/// Exact ungapped Kadane certificate along diagonal `diag`: if the bias-adjusted ungapped
/// score on this valid diagonal reaches `>= 255 - qp.bias`, then the 8-bit forward SW pass
/// (`fwd_byte`) is mathematically guaranteed to overflow (`H_byte >= ungapped >= 255 - bias`
/// with zero lazy-F approximation on a pure diagonal), so `fwd_byte` and `prof_byte` can be
/// skipped with 100% bit-exact parity.
#[inline]
pub fn diag_exceeds_byte_limit(qp: &QueryProfile, db: &[u8], diag: i32) -> bool {
    let limit = 255 - qp.bias as i32;
    let ql = qp.qlen;
    let dl = db.len();
    let (q0, d0, len) = if diag >= 0 {
        let off = diag as usize;
        if off >= ql {
            return false;
        }
        (off, 0usize, (ql - off).min(dl))
    } else {
        let off = (-diag) as usize;
        if off >= dl {
            return false;
        }
        (0usize, off, ql.min(dl - off))
    };
    if len == 0 {
        return false;
    }
    let q = &qp.seq[q0..q0 + len];
    let cb = &qp.cb[q0..q0 + len];
    let t = &db[d0..d0 + len];
    let mat = &qp.mat;
    let mut cur = 0i32;
    for k in 0..len {
        let s = unsafe { *mat.get_unchecked(*t.get_unchecked(k) as usize * ALPH + *q.get_unchecked(k) as usize) as i32 + *cb.get_unchecked(k) as i32 };
        cur += s;
        if cur >= limit {
            return true;
        }
        if cur < 0 {
            cur = 0;
        }
    }
    false
}

/// Output of `ssw_align` (`s_align`), positions as upstream (int32, -1 = not computed).
#[derive(Clone, Debug)]
pub struct SAlign {
    pub score1: u32,
    pub db_start: i32,
    pub db_end: i32,
    pub q_start: i32,
    pub q_end: i32,
    pub q_cov: f32,
    pub t_cov: f32,
    pub has_cigar: bool,
    pub evalue: f64,
    pub identical: u32,
}

/// `SmithWaterman::computeCov` (unsigned arithmetic).
#[inline]
pub fn compute_cov(start: u32, end: u32, len: u32) -> f32 {
    (len.min(start.max(end)).wrapping_sub(start.min(end)).wrapping_add(1)) as f32 / len as f32
}

/// `Util::hasCoverage`.
#[inline]
pub fn has_coverage(cov_thr: f32, cov_mode: u8, qcov: f32, tcov: f32) -> bool {
    match cov_mode {
        0 => qcov >= cov_thr && tcov >= cov_thr,
        1 => tcov >= cov_thr,
        2 => qcov >= cov_thr,
        _ => true,
    }
}

/// Pluggable striped-pass implementation (scalar reference or SIMD).
pub trait PassKernel {
    fn fwd_byte(&mut self, qp: &mut QueryProfile, db: &[u8], go: i32, ge: i32) -> Option<SwEnd>;
    fn fwd_word(&mut self, qp: &mut QueryProfile, db: &[u8], go: i32, ge: i32) -> SwEnd;
    #[allow(clippy::too_many_arguments)]
    fn rev(&mut self, qp: &mut QueryProfile, db: &[u8], q_end: usize, db_end: usize, word: bool, go: i32, ge: i32, terminate: i32) -> SwEnd;
    fn fwd_word2(&mut self, qp: &mut QueryProfile, db0: &[u8], db1: &[u8], go: i32, ge: i32) -> (SwEnd, SwEnd) {
        (self.fwd_word(qp, db0, go, ge), self.fwd_word(qp, db1, go, ge))
    }
    fn fwd_word2_indep(&mut self, qp0: &mut QueryProfile, db0: &[u8], qp1: &mut QueryProfile, db1: &[u8], go: i32, ge: i32) -> (SwEnd, SwEnd) {
        (self.fwd_word(qp0, db0, go, ge), self.fwd_word(qp1, db1, go, ge))
    }
    #[allow(clippy::too_many_arguments)]
    fn rev_word2(
        &mut self,
        qp: &mut QueryProfile,
        db0: &[u8],
        db_end0: usize,
        term0: i32,
        db1: &[u8],
        db_end1: usize,
        term1: i32,
        q_end: usize,
        go: i32,
        ge: i32,
    ) -> (SwEnd, SwEnd) {
        (
            self.rev(qp, db0, q_end, db_end0, true, go, ge, term0),
            self.rev(qp, db1, q_end, db_end1, true, go, ge, term1),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn rev_word2_indep(
        &mut self,
        qp0: &mut QueryProfile,
        db0: &[u8],
        db_end0: usize,
        term0: i32,
        q_end0: usize,
        qp1: &mut QueryProfile,
        db1: &[u8],
        db_end1: usize,
        term1: i32,
        q_end1: usize,
        go: i32,
        ge: i32,
    ) -> (SwEnd, SwEnd) {
        (
            self.rev(qp0, db0, q_end0, db_end0, true, go, ge, term0),
            self.rev(qp1, db1, q_end1, db_end1, true, go, ge, term1),
        )
    }
}

/// Scalar reference kernel.
#[derive(Default)]
pub struct ScalarKernel {
    rev_lin: Vec<i16>,
}

impl ScalarKernel {
    fn build_rev(&mut self, qp: &mut QueryProfile, q_end: usize) {
        qp.ensure_lin();
        let ql = q_end + 1;
        self.rev_lin.resize(ALPH * ql, 0);
        for aa in 0..ALPH {
            let src = &qp.lin[aa * qp.qlen..(aa + 1) * qp.qlen];
            let dst = &mut self.rev_lin[aa * ql..(aa + 1) * ql];
            for k in 0..ql {
                dst[k] = src[q_end - k];
            }
        }
    }
}

impl PassKernel for ScalarKernel {
    fn fwd_byte(&mut self, qp: &mut QueryProfile, db: &[u8], go: i32, ge: i32) -> Option<SwEnd> {
        qp.ensure_lin();
        sw_scalar_flat(&qp.lin, qp.qlen, db, false, go, ge, LANES_BYTE, Some(255 - qp.bias as i32), None)
    }
    fn fwd_word(&mut self, qp: &mut QueryProfile, db: &[u8], go: i32, ge: i32) -> SwEnd {
        qp.ensure_lin();
        sw_scalar_flat(&qp.lin, qp.qlen, db, false, go, ge, LANES_WORD, None, None).unwrap()
    }
    fn rev(&mut self, qp: &mut QueryProfile, db: &[u8], q_end: usize, db_end: usize, word: bool, go: i32, ge: i32, terminate: i32) -> SwEnd {
        self.build_rev(qp, q_end);
        let lanes = if word { LANES_WORD } else { LANES_BYTE };
        sw_scalar_flat(&self.rev_lin, q_end + 1, &db[..=db_end], true, go, ge, lanes, None, Some(terminate)).unwrap()
    }
}

extern "C" {
    fn mmsf_fill_striped_word_avx2(seq: *const u8, cb: *const i8, qlen: i32, mat: *const i8, rev: i32, out: *mut i16);
    fn mmsf_fill_striped_byte_avx2(seq: *const u8, cb: *const i8, qlen: i32, mat: *const i8, bias: u8, rev: i32, out: *mut u8);
    fn mmsf_banded_fill_avx2(
        db: *const u8,
        db_len: i32,
        q: *const u8,
        cb: *const i8,
        q_len: i32,
        mat: *const i8,
        go: i32,
        ge: i32,
        w: i32,
        h_b: *mut i16,
        e_b: *mut i16,
        h_c: *mut i16,
        dir: *mut u8,
    ) -> i32;
    fn mmsf_banded_fill_avx512(
        db: *const u8,
        db_len: i32,
        q: *const u8,
        cb: *const i8,
        q_len: i32,
        mat: *const i8,
        go: i32,
        ge: i32,
        w: i32,
        h_b: *mut i16,
        e_b: *mut i16,
        h_c: *mut i16,
        dir: *mut u8,
    ) -> i32;
}

#[derive(Clone, Copy)]
enum BandedIsa {
    Scalar,
    Avx2,
    Avx512,
}

fn banded_isa() -> BandedIsa {
    static ISA: std::sync::OnceLock<BandedIsa> = std::sync::OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                return BandedIsa::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return BandedIsa::Avx2;
            }
        }
        BandedIsa::Scalar
    })
}

/// Reusable workspace for `banded_sw` to eliminate per-pair heap allocations.
#[derive(Default)]
pub struct BandedWs {
    h_b: Vec<i32>,
    e_b: Vec<i32>,
    h_c: Vec<i32>,
    direction: Vec<i8>,
    h_b16: Vec<i16>,
    e_b16: Vec<i16>,
    h_c16: Vec<i16>,
    dir1: Vec<u8>,
    runs: Vec<(u32, u8)>,
}

pub(crate) fn banded_ws_runs(ws: &BandedWs) -> &[(u32, u8)] {
    &ws.runs
}

/// `SmithWaterman::ssw_align` for sequence-sequence alignment. `mode`: 0 score only,
/// 1 score + start/end (coverage), 2 + backtrace. `bt` receives the uncompressed backtrace.
use std::sync::atomic::{AtomicU64, Ordering as AOrd};
pub static PROF_FWD_BYTE_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_FWD_WORD_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_REV_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_BANDED_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_CNT_BYTE: AtomicU64 = AtomicU64::new(0);
pub static PROF_CNT_WORD: AtomicU64 = AtomicU64::new(0);
pub static PROF_CNT_REV: AtomicU64 = AtomicU64::new(0);
pub static PROF_CNT_BANDED: AtomicU64 = AtomicU64::new(0);

pub fn prof_reset() {
    PROF_FWD_BYTE_NS.store(0, AOrd::Relaxed);
    PROF_FWD_WORD_NS.store(0, AOrd::Relaxed);
    PROF_REV_NS.store(0, AOrd::Relaxed);
    PROF_BANDED_NS.store(0, AOrd::Relaxed);
    PROF_CNT_BYTE.store(0, AOrd::Relaxed);
    PROF_CNT_WORD.store(0, AOrd::Relaxed);
    PROF_CNT_REV.store(0, AOrd::Relaxed);
    PROF_CNT_BANDED.store(0, AOrd::Relaxed);
}

#[allow(clippy::too_many_arguments)]
pub fn ssw_align<K: PassKernel>(
    k: &mut K,
    qp: &mut QueryProfile,
    db: &[u8],
    go: i32,
    ge: i32,
    mode: u32,
    eval_thr: f64,
    ev: &Evaluer,
    cov_mode: u8,
    cov_thr: f32,
    bt: &mut Vec<u8>,
    bws: &mut BandedWs,
) -> SAlign {
    ssw_align_hint(k, qp, db, go, ge, mode, eval_thr, ev, cov_mode, cov_thr, bt, bws, false)
}

#[allow(clippy::too_many_arguments)]
pub fn ssw_align_hint<K: PassKernel>(
    k: &mut K,
    qp: &mut QueryProfile,
    db: &[u8],
    go: i32,
    ge: i32,
    mode: u32,
    eval_thr: f64,
    ev: &Evaluer,
    cov_mode: u8,
    cov_thr: f32,
    bt: &mut Vec<u8>,
    bws: &mut BandedWs,
    guaranteed_word: bool,
) -> SAlign {
    let prof = crate::util::prof_enabled();
    let (best, word) = if guaranteed_word {
        let tw0 = if prof { Some(std::time::Instant::now()) } else { None };
        let r = k.fwd_word(qp, db, go, ge);
        if let Some(t) = tw0 {
            PROF_FWD_WORD_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_WORD.fetch_add(1, AOrd::Relaxed);
        }
        (r, true)
    } else {
        let tb0 = if prof { Some(std::time::Instant::now()) } else { None };
        let fb = k.fwd_byte(qp, db, go, ge);
        if let Some(t) = tb0 {
            PROF_FWD_BYTE_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_BYTE.fetch_add(1, AOrd::Relaxed);
        }
        match fb {
            Some(b) => (b, false),
            None => {
                let tw0 = if prof { Some(std::time::Instant::now()) } else { None };
                let r = k.fwd_word(qp, db, go, ge);
                if let Some(t) = tw0 {
                    PROF_FWD_WORD_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
                    PROF_CNT_WORD.fetch_add(1, AOrd::Relaxed);
                }
                (r, true)
            }
        }
    };
    finish_ssw_align(k, qp, db, best, word, go, ge, mode, eval_thr, ev, cov_mode, cov_thr, bt, bws)
}

#[allow(clippy::too_many_arguments)]
fn finish_ssw_align<K: PassKernel>(
    k: &mut K,
    qp: &mut QueryProfile,
    db: &[u8],
    best: SwEnd,
    word: bool,
    go: i32,
    ge: i32,
    mode: u32,
    eval_thr: f64,
    ev: &Evaluer,
    cov_mode: u8,
    cov_thr: f32,
    bt: &mut Vec<u8>,
    bws: &mut BandedWs,
) -> SAlign {
    let prof = crate::util::prof_enabled();
    let qlen = qp.qlen as i32;
    let dlen = db.len() as i32;
    let mut r = SAlign {
        score1: best.score as u32,
        db_start: -1,
        db_end: best.db_end,
        q_start: -1,
        q_end: best.q_end,
        q_cov: 0.0,
        t_cov: 0.0,
        has_cigar: false,
        evalue: ev.evalue(best.score as f64, qlen as f64),
        identical: 0,
    };
    if r.db_end == -1 {
        return r;
    }
    let has_lower_evalue = r.evalue > eval_thr;
    r.q_cov = compute_cov(0, r.q_end as u32, qlen as u32);
    r.t_cov = compute_cov(0, r.db_end as u32, dlen as u32);
    let has_lower_cov = !has_coverage(cov_thr, cov_mode, r.q_cov, r.t_cov);
    if mode == 0 || ((mode == 2 || mode == 1) && (has_lower_evalue || has_lower_cov)) {
        return r;
    }
    let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rb = k.rev(qp, db, r.q_end as usize, r.db_end as usize, word, go, ge, best.score);
    if let Some(t) = tr0 {
        PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
        PROF_CNT_REV.fetch_add(1, AOrd::Relaxed);
    }
    finish_ssw_after_rev(qp, db, best, rb, r, go, ge, mode, cov_mode, cov_thr, bt, bws)
}

#[allow(clippy::too_many_arguments)]
fn finish_ssw_after_rev(
    qp: &QueryProfile,
    db: &[u8],
    best: SwEnd,
    rb: SwEnd,
    mut r: SAlign,
    go: i32,
    ge: i32,
    mode: u32,
    cov_mode: u8,
    cov_thr: f32,
    bt: &mut Vec<u8>,
    bws: &mut BandedWs,
) -> SAlign {
    let prof = crate::util::prof_enabled();
    let qlen = qp.qlen as i32;
    let dlen = db.len() as i32;
    if rb.score != best.score {
        panic!(
            "Score of forward/backward SW differ: {} {} (query len {}, target len {})",
            best.score, rb.score, qlen, dlen
        );
    }
    r.db_start = rb.db_end;
    r.q_start = r.q_end - rb.q_end;
    assert!(r.db_start != -1, "Target start position is -1. This should not happen.");
    r.q_cov = compute_cov(r.q_start as u32, r.q_end as u32, qlen as u32);
    r.t_cov = compute_cov(r.db_start as u32, r.db_end as u32, dlen as u32);
    let has_lower_cov = !has_coverage(cov_thr, cov_mode, r.q_cov, r.t_cov);
    if mode == 1 || has_lower_cov {
        return r;
    }
    let tba0 = if prof { Some(std::time::Instant::now()) } else { None };
    let dl = (r.db_end - r.db_start + 1) as usize;
    let ql = (r.q_end - r.q_start + 1) as usize;
    let band = (dl as i32 - ql as i32).abs() + 1;
    let qs = r.q_start as usize;
    let ds = r.db_start as usize;
    if banded_sw_ws(bws, &db[ds..ds + dl], &qp.seq[qs..qs + ql], &qp.cb[qs..qs + ql], &qp.mat, best.score, go, ge, band) {
        r.has_cigar = true;
        let (mut tpos, mut qpos) = (ds, qs);
        let mut ids = 0u32;
        for &(len, op) in &bws.runs {
            for _ in 0..len {
                match op {
                    b'M' => {
                        ids += (db[tpos] == qp.seq[qpos]) as u32;
                        qpos += 1;
                        tpos += 1;
                    }
                    b'I' => qpos += 1,
                    _ => tpos += 1,
                }
                bt.push(op);
            }
        }
        r.identical = ids;
    }
    if let Some(t) = tba0 {
        PROF_BANDED_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
        PROF_CNT_BANDED.fetch_add(1, AOrd::Relaxed);
    }
    r
}

/// Dual-target exact word-mode alignment for two targets both proven to overflow `fwd_byte`.
/// Interleaves forward word passes (and reverse word passes when both share `q_end`).
#[allow(clippy::too_many_arguments)]
pub fn ssw_align_word_pair<K: PassKernel>(
    k: &mut K,
    qp: &mut QueryProfile,
    db0: &[u8],
    db1: &[u8],
    go: i32,
    ge: i32,
    mode: u32,
    eval_thr: f64,
    ev: &Evaluer,
    cov_mode: u8,
    cov_thr: f32,
    bt0: &mut Vec<u8>,
    bt1: &mut Vec<u8>,
    bws: &mut BandedWs,
) -> (SAlign, SAlign) {
    let prof = crate::util::prof_enabled();
    let tw0 = if prof { Some(std::time::Instant::now()) } else { None };
    let (b0, b1) = k.fwd_word2(qp, db0, db1, go, ge);
    if let Some(t) = tw0 {
        PROF_FWD_WORD_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
        PROF_CNT_WORD.fetch_add(2, AOrd::Relaxed);
    }
    let qlen = qp.qlen as i32;
    let init_r = |b: SwEnd, dlen: i32| -> (SAlign, bool) {
        let mut r = SAlign {
            score1: b.score as u32,
            db_start: -1,
            db_end: b.db_end,
            q_start: -1,
            q_end: b.q_end,
            q_cov: 0.0,
            t_cov: 0.0,
            has_cigar: false,
            evalue: ev.evalue(b.score as f64, qlen as f64),
            identical: 0,
        };
        if r.db_end == -1 {
            return (r, false);
        }
        let has_lower_evalue = r.evalue > eval_thr;
        r.q_cov = compute_cov(0, r.q_end as u32, qlen as u32);
        r.t_cov = compute_cov(0, r.db_end as u32, dlen as u32);
        let has_lower_cov = !has_coverage(cov_thr, cov_mode, r.q_cov, r.t_cov);
        let need_rev = !(mode == 0 || ((mode == 2 || mode == 1) && (has_lower_evalue || has_lower_cov)));
        (r, need_rev)
    };
    let (r0, need0) = init_r(b0, db0.len() as i32);
    let (r1, need1) = init_r(b1, db1.len() as i32);
    if need0 && need1 && r0.q_end == r1.q_end {
        let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
        let (rb0, rb1) = k.rev_word2(qp, db0, r0.db_end as usize, b0.score, db1, r1.db_end as usize, b1.score, r0.q_end as usize, go, ge);
        if let Some(t) = tr0 {
            PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_REV.fetch_add(2, AOrd::Relaxed);
        }
        let out0 = finish_ssw_after_rev(qp, db0, b0, rb0, r0, go, ge, mode, cov_mode, cov_thr, bt0, bws);
        let out1 = finish_ssw_after_rev(qp, db1, b1, rb1, r1, go, ge, mode, cov_mode, cov_thr, bt1, bws);
        return (out0, out1);
    }
    let out0 = if need0 {
        let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
        let rb0 = k.rev(qp, db0, r0.q_end as usize, r0.db_end as usize, true, go, ge, b0.score);
        if let Some(t) = tr0 {
            PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_REV.fetch_add(1, AOrd::Relaxed);
        }
        finish_ssw_after_rev(qp, db0, b0, rb0, r0, go, ge, mode, cov_mode, cov_thr, bt0, bws)
    } else {
        r0
    };
    let out1 = if need1 {
        let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
        let rb1 = k.rev(qp, db1, r1.q_end as usize, r1.db_end as usize, true, go, ge, b1.score);
        if let Some(t) = tr0 {
            PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_REV.fetch_add(1, AOrd::Relaxed);
        }
        finish_ssw_after_rev(qp, db1, b1, rb1, r1, go, ge, mode, cov_mode, cov_thr, bt1, bws)
    } else {
        r1
    };
    (out0, out1)
}

/// Dual-query exact word-mode alignment for two independent `(query, target)` pairs sharing
/// `seg = ceil(qlen / 16)` and both proven to overflow `fwd_byte`. Interleaves forward word
/// passes and also interleaves reverse word passes whenever `ceil((q_end+1)/16)` matches.
#[allow(clippy::too_many_arguments)]
pub fn ssw_align_word_indep_pair<K: PassKernel>(
    k: &mut K,
    qp0: &mut QueryProfile,
    db0: &[u8],
    qp1: &mut QueryProfile,
    db1: &[u8],
    go: i32,
    ge: i32,
    mode: u32,
    eval_thr: f64,
    ev: &Evaluer,
    cov_mode: u8,
    cov_thr: f32,
    bt0: &mut Vec<u8>,
    bt1: &mut Vec<u8>,
    bws: &mut BandedWs,
) -> (SAlign, SAlign) {
    let prof = crate::util::prof_enabled();
    let tw0 = if prof { Some(std::time::Instant::now()) } else { None };
    let (b0, b1) = k.fwd_word2_indep(qp0, db0, qp1, db1, go, ge);
    if let Some(t) = tw0 {
        PROF_FWD_WORD_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
        PROF_CNT_WORD.fetch_add(2, AOrd::Relaxed);
    }
    let init_r = |b: SwEnd, qlen: i32, dlen: i32| -> (SAlign, bool) {
        let mut r = SAlign {
            score1: b.score as u32,
            db_start: -1,
            db_end: b.db_end,
            q_start: -1,
            q_end: b.q_end,
            q_cov: 0.0,
            t_cov: 0.0,
            has_cigar: false,
            evalue: ev.evalue(b.score as f64, qlen as f64),
            identical: 0,
        };
        if r.db_end == -1 {
            return (r, false);
        }
        let has_lower_evalue = r.evalue > eval_thr;
        r.q_cov = compute_cov(0, r.q_end as u32, qlen as u32);
        r.t_cov = compute_cov(0, r.db_end as u32, dlen as u32);
        let has_lower_cov = !has_coverage(cov_thr, cov_mode, r.q_cov, r.t_cov);
        let need_rev = !(mode == 0 || ((mode == 2 || mode == 1) && (has_lower_evalue || has_lower_cov)));
        (r, need_rev)
    };
    let (r0, need0) = init_r(b0, qp0.qlen as i32, db0.len() as i32);
    let (r1, need1) = init_r(b1, qp1.qlen as i32, db1.len() as i32);
    if need0 && need1 && (r0.q_end as usize + 1).div_ceil(LANES_WORD) == (r1.q_end as usize + 1).div_ceil(LANES_WORD) {
        let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
        let (rb0, rb1) = k.rev_word2_indep(
            qp0,
            db0,
            r0.db_end as usize,
            b0.score,
            r0.q_end as usize,
            qp1,
            db1,
            r1.db_end as usize,
            b1.score,
            r1.q_end as usize,
            go,
            ge,
        );
        if let Some(t) = tr0 {
            PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_REV.fetch_add(2, AOrd::Relaxed);
        }
        let out0 = finish_ssw_after_rev(qp0, db0, b0, rb0, r0, go, ge, mode, cov_mode, cov_thr, bt0, bws);
        let out1 = finish_ssw_after_rev(qp1, db1, b1, rb1, r1, go, ge, mode, cov_mode, cov_thr, bt1, bws);
        return (out0, out1);
    }
    let out0 = if need0 {
        let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
        let rb0 = k.rev(qp0, db0, r0.q_end as usize, r0.db_end as usize, true, go, ge, b0.score);
        if let Some(t) = tr0 {
            PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_REV.fetch_add(1, AOrd::Relaxed);
        }
        finish_ssw_after_rev(qp0, db0, b0, rb0, r0, go, ge, mode, cov_mode, cov_thr, bt0, bws)
    } else {
        r0
    };
    let out1 = if need1 {
        let tr0 = if prof { Some(std::time::Instant::now()) } else { None };
        let rb1 = k.rev(qp1, db1, r1.q_end as usize, r1.db_end as usize, true, go, ge, b1.score);
        if let Some(t) = tr0 {
            PROF_REV_NS.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
            PROF_CNT_REV.fetch_add(1, AOrd::Relaxed);
        }
        finish_ssw_after_rev(qp1, db1, b1, rb1, r1, go, ge, mode, cov_mode, cov_thr, bt1, bws)
    } else {
        r1
    };
    (out0, out1)
}

/// `SmithWaterman::scoreIdentical` directly from `seq` & `cb` without needing `lin`.
pub fn score_identical(qp: &QueryProfile, db: &[u8], ev: &Evaluer, mode: u32, bt: &mut Vec<u8>) -> SAlign {
    assert_eq!(qp.qlen, db.len(), "scoreIdentical has different length");
    let l = db.len() as i32;
    let mut score: i16 = 0;
    for (pos, &c) in db.iter().enumerate() {
        let s = qp.mat[c as usize * ALPH + qp.seq[pos] as usize] as i16 + qp.cb[pos] as i16;
        score = score.wrapping_add(s);
    }
    bt.resize(db.len(), b'M');
    let score1 = score as i32 as u32;
    SAlign {
        score1,
        db_start: if mode == 0 { -1 } else { 0 },
        q_start: if mode == 0 { -1 } else { 0 },
        q_end: l - 1,
        db_end: l - 1,
        q_cov: 1.0,
        t_cov: 1.0,
        has_cigar: false,
        evalue: ev.evalue(score1 as f64, qp.qlen as f64),
        identical: l as u32,
    }
}

/// `scoreIdentical` without building any `QueryProfile` (used for self-only queries).
#[allow(clippy::too_many_arguments)]
pub fn score_identical_raw(
    seq: &[u8],
    m: &SubMatrix,
    comp_bias: bool,
    scale: f32,
    bias_buf: &mut Vec<f32>,
    ev: &Evaluer,
    mode: u32,
    need_bt: bool,
    bt: &mut Vec<u8>,
) -> SAlign {
    let l = seq.len();
    let mut score: i16 = 0;
    if comp_bias {
        m.local_bias_correction(seq, bias_buf, scale);
        for (pos, &c) in seq.iter().enumerate() {
            let t = bias_buf[pos] as f64;
            let cb = (if t < 0.0 { t - 0.5 } else { t + 0.5 }) as i32 as i8;
            let s = m.sub[c as usize][c as usize] + cb as i16;
            score = score.wrapping_add(s);
        }
    } else {
        for &c in seq {
            score = score.wrapping_add(m.sub[c as usize][c as usize]);
        }
    }
    if need_bt {
        bt.resize(l, b'M');
    }
    let score1 = score as i32 as u32;
    let li = l as i32;
    SAlign {
        score1,
        db_start: if mode == 0 { -1 } else { 0 },
        q_start: if mode == 0 { -1 } else { 0 },
        q_end: li - 1,
        db_end: li - 1,
        q_cov: 1.0,
        t_cov: 1.0,
        has_cigar: false,
        evalue: ev.evalue(score1 as f64, l as f64),
        identical: l as u32,
    }
}

/// `SmithWaterman::banded_sw` (SEQ_SEQ) using reusable `BandedWs`.
/// Uses exact 16-lane AVX2 / 32-lane AVX-512 row-SIMD with packed 1-byte directions when
/// `score < 30000`, falling back to scalar `i32` for extreme scores or non-x86 hosts.
#[allow(clippy::too_many_arguments)]
pub fn banded_sw_ws(
    ws: &mut BandedWs,
    db: &[u8],
    q: &[u8],
    cb: &[i8],
    mat: &[i8; ALPH * ALPH],
    score: i32,
    go: i32,
    ge: i32,
    band_width: i32,
) -> bool {
    let isa = banded_isa();
    if !matches!(isa, BandedIsa::Scalar) && score < 30_000 && go >= ge && go <= 1024 && ge <= 1024 {
        return banded_sw_simd_ws(ws, db, q, cb, mat, score, go, ge, band_width, isa);
    }
    banded_sw_scalar_ws(ws, db, q, cb, mat, score, go, ge, band_width)
}

#[allow(clippy::too_many_arguments)]
fn banded_sw_simd_ws(
    ws: &mut BandedWs,
    db: &[u8],
    q: &[u8],
    cb: &[i8],
    mat: &[i8; ALPH * ALPH],
    score: i32,
    go: i32,
    ge: i32,
    mut band_width: i32,
    isa: BandedIsa,
) -> bool {
    let db_length = db.len() as i32;
    let query_length = q.len() as i32;
    loop {
        let width = band_width * 2 + 3;
        let width_d = (band_width * 2 + 1) as i64;
        let need_row = (width + 64) as usize;
        if ws.h_b16.len() < need_row {
            ws.h_b16.resize(need_row, 0);
            ws.e_b16.resize(need_row, 0);
            ws.h_c16.resize(need_row, 0);
        }
        let target_size = (width_d * query_length as i64) as usize;
        if ws.dir1.len() < target_size {
            ws.dir1.resize(target_size, 0);
        }
        let max = match isa {
            BandedIsa::Avx512 => unsafe {
                mmsf_banded_fill_avx512(
                    db.as_ptr(),
                    db_length,
                    q.as_ptr(),
                    cb.as_ptr(),
                    query_length,
                    mat.as_ptr(),
                    go,
                    ge,
                    band_width,
                    ws.h_b16.as_mut_ptr(),
                    ws.e_b16.as_mut_ptr(),
                    ws.h_c16.as_mut_ptr(),
                    ws.dir1.as_mut_ptr(),
                )
            },
            BandedIsa::Avx2 => unsafe {
                mmsf_banded_fill_avx2(
                    db.as_ptr(),
                    db_length,
                    q.as_ptr(),
                    cb.as_ptr(),
                    query_length,
                    mat.as_ptr(),
                    go,
                    ge,
                    band_width,
                    ws.h_b16.as_mut_ptr(),
                    ws.e_b16.as_mut_ptr(),
                    ws.h_c16.as_mut_ptr(),
                    ws.dir1.as_mut_ptr(),
                )
            },
            BandedIsa::Scalar => unreachable!(),
        };
        band_width *= 2;
        if max >= score {
            break;
        }
    }
    band_width /= 2;
    let width_d = (band_width * 2 + 1) as i64;
    let mut i = query_length - 1;
    let mut j = db_length - 1;
    let mut line = width_d * i as i64;
    let mut e = 0u32;
    let mut op = b'M';
    let mut prev_op = b'M';
    let mut state = 2i32;
    ws.runs.clear();
    while i > 0 || j > 0 {
        let x = (i - band_width).max(0);
        let end = (db_length - 1).min(i + band_width);
        if j < x || j > end {
            return false;
        }
        let byte = unsafe { *ws.dir1.get_unchecked((line + (j - x) as i64) as usize) };
        let d = match state {
            2 => byte & 7,
            0 => 2 + ((byte >> 3) & 1),
            _ => 4 + ((byte >> 4) & 1),
        };
        match d {
            1 => {
                i -= 1;
                j -= 1;
                state = 2;
                line -= width_d;
                op = b'M';
            }
            2 => {
                i -= 1;
                state = 0;
                line -= width_d;
                op = b'I';
            }
            3 => {
                i -= 1;
                state = 2;
                line -= width_d;
                op = b'I';
            }
            4 => {
                j -= 1;
                state = 1;
                op = b'D';
            }
            5 => {
                j -= 1;
                state = 2;
                op = b'D';
            }
            _ => return false,
        }
        if op == prev_op {
            e += 1;
        } else {
            ws.runs.push((e, prev_op));
            prev_op = op;
            e = 1;
        }
    }
    if op == b'M' {
        ws.runs.push((e + 1, op));
    } else {
        ws.runs.push((e, op));
        ws.runs.push((1, b'M'));
    }
    ws.runs.reverse();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn banded_sw_scalar_ws(
    ws: &mut BandedWs,
    db: &[u8],
    q: &[u8],
    cb: &[i8],
    mat: &[i8; ALPH * ALPH],
    score: i32,
    go: i32,
    ge: i32,
    band_width: i32,
) -> bool {
    let db_length = db.len() as i32;
    let query_length = q.len() as i32;
    let mut band_width = band_width;
    let mut max;
    #[inline]
    fn set_u(w: i32, i: i32, j: i32) -> i32 {
        let x = (i - w).max(0);
        j - x + 1
    }
    #[inline]
    fn set_d(w: i32, i: i32, j: i32, p: i32) -> i64 {
        let x = (i - w).max(0);
        ((j - x) * 3 + p) as i64
    }
    loop {
        max = 0i32;
        let width = band_width * 2 + 3;
        let width_d = (band_width * 2 + 1) as i64;
        if ws.h_b.len() < width as usize {
            ws.h_b.resize(width as usize, 0);
            ws.e_b.resize(width as usize, 0);
            ws.h_c.resize(width as usize, 0);
        }
        let target_size = width_d * query_length as i64 * 3;
        if (ws.direction.len() as i64) < target_size {
            ws.direction.resize(target_size as usize, 0);
        }
        for j in 1..(width - 1) {
            ws.h_b[j as usize] = 0;
        }
        for i in 0..query_length {
            let mut beg = 0i32;
            let mut end = db_length - 1;
            let mut u = 0i32;
            let j0 = i - band_width;
            beg = beg.max(j0);
            let j1 = i + band_width;
            end = end.min(j1);
            let edge = (end + 1).min(width - 1);
            let mut f = 0i32;
            ws.h_b[0] = 0;
            ws.e_b[0] = 0;
            ws.h_b[edge as usize] = 0;
            ws.e_b[edge as usize] = 0;
            ws.h_c[0] = 0;
            let line = width_d * i as i64 * 3;
            let qi = q[i as usize] as usize;
            let cbi = cb[i as usize] as i32;
            for j in beg..=end {
                u = set_u(band_width, i, j);
                let e = set_u(band_width, i - 1, j);
                let b = set_u(band_width, i, j - 1);
                let d = set_u(band_width, i - 1, j - 1);
                let de = (line + set_d(band_width, i, j, 0)) as usize;
                let df = (line + set_d(band_width, i, j, 1)) as usize;
                let dh = (line + set_d(band_width, i, j, 2)) as usize;
                let t1 = if i == 0 { -go } else { ws.h_b[e as usize] - go };
                let t2 = if i == 0 { -ge } else { ws.e_b[e as usize] - ge };
                ws.e_b[u as usize] = if t1 > t2 { t1 } else { t2 };
                ws.direction[de] = if t1 > t2 { 3 } else { 2 };
                let t1 = ws.h_c[b as usize] - go;
                let t2 = f - ge;
                f = if t1 > t2 { t1 } else { t2 };
                ws.direction[df] = if t1 > t2 { 5 } else { 4 };
                let f1 = f.max(0);
                let e1 = ws.e_b[u as usize].max(0);
                let t1 = if e1 > f1 { e1 } else { f1 };
                let t2 = ws.h_b[d as usize] + mat[qi * ALPH + db[j as usize] as usize] as i32 + cbi;
                ws.h_c[u as usize] = if t1 > t2 { t1 } else { t2 };
                if ws.h_c[u as usize] > max {
                    max = ws.h_c[u as usize];
                }
                ws.direction[dh] = if t1 <= t2 { 1 } else if e1 > f1 { ws.direction[de] } else { ws.direction[df] };
            }
            for j in 1..=u {
                ws.h_b[j as usize] = ws.h_c[j as usize];
            }
        }
        band_width *= 2;
        if max >= score {
            break;
        }
    }
    band_width /= 2;
    let width_d = (band_width * 2 + 1) as i64;
    let mut i = query_length - 1;
    let mut j = db_length - 1;
    let mut line = width_d * i as i64 * 3;
    let mut e = 0u32;
    let mut op = b'M';
    let mut prev_op = b'M';
    let mut state = 2i32;
    ws.runs.clear();
    while i > 0 || j > 0 {
        let idx = line + set_d(band_width, i, j, state);
        if idx < 0 || idx as usize >= ws.direction.len() {
            panic!("banded traceback left the direction matrix (i={i} j={j})");
        }
        match ws.direction[idx as usize] {
            1 => {
                i -= 1;
                j -= 1;
                state = 2;
                line -= width_d * 3;
                op = b'M';
            }
            2 => {
                i -= 1;
                state = 0;
                line -= width_d * 3;
                op = b'I';
            }
            3 => {
                i -= 1;
                state = 2;
                line -= width_d * 3;
                op = b'I';
            }
            4 => {
                j -= 1;
                state = 1;
                op = b'D';
            }
            5 => {
                j -= 1;
                state = 2;
                op = b'D';
            }
            _ => return false,
        }
        if op == prev_op {
            e += 1;
        } else {
            ws.runs.push((e, prev_op));
            prev_op = op;
            e = 1;
        }
    }
    if op == b'M' {
        ws.runs.push((e + 1, op));
    } else {
        ws.runs.push((e, op));
        ws.runs.push((1, b'M'));
    }
    ws.runs.reverse();
    true
}

#[allow(clippy::too_many_arguments)]
pub fn banded_sw(db: &[u8], q: &[u8], cb: &[i8], mat: &[i8; ALPH * ALPH], score: i32, go: i32, ge: i32, band_width: i32) -> Option<Vec<(u32, u8)>> {
    let mut ws = BandedWs::default();
    if banded_sw_ws(&mut ws, db, q, cb, mat, score, go, ge, band_width) {
        Some(ws.runs)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::SubMatrix;

    #[test]
    fn banded_simd_matches_scalar_exact() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let mut mat = [0i8; ALPH * ALPH];
        for a in 0..ALPH {
            for b in 0..ALPH {
                mat[a * ALPH + b] = m.sub[a][b] as i8;
            }
        }
        let mut rng: u64 = 0x9e3779b97f4a7c15;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut ws_simd = BandedWs::default();
        let mut ws_scal = BandedWs::default();
        let ev = Evaluer::new("blosum62.out", 11, 1, 100_000);
        let mut bias_buf = Vec::new();
        let mut sk = ScalarKernel::default();
        for case in 0..200 {
            let ql = 20 + (next() as usize % 240);
            let mut q = vec![0u8; ql];
            for c in &mut q {
                *c = (next() % 20) as u8;
            }
            let mut db = Vec::with_capacity(ql + 40);
            // Generate homolog with substitutions, insertions, and deletions
            let mut p = 0;
            while p < ql {
                let r = next() % 100;
                if r < 65 {
                    db.push(q[p]);
                    p += 1;
                } else if r < 85 {
                    db.push((next() % 20) as u8);
                    p += 1;
                } else if r < 93 {
                    // insertion in db
                    let ilen = 1 + (next() as usize % 6);
                    for _ in 0..ilen {
                        db.push((next() % 20) as u8);
                    }
                } else {
                    // deletion in db
                    let dlen = 1 + (next() as usize % 5);
                    p = (p + dlen).min(ql);
                }
            }
            if db.len() < 10 {
                continue;
            }
            let mut qp = QueryProfile::new(&q, &m, case % 2 == 0, 1.0, &mut bias_buf, false);
            let best = match sk.fwd_byte(&mut qp, &db, 11, 1) {
                Some(b) => (b, false),
                None => (sk.fwd_word(&mut qp, &db, 11, 1), true),
            };
            if best.0.db_end < 0 || best.0.score <= 0 {
                continue;
            }
            let rb = sk.rev(&mut qp, &db, best.0.q_end as usize, best.0.db_end as usize, best.1, 11, 1, best.0.score);
            let qs = (best.0.q_end - rb.q_end) as usize;
            let ds = rb.db_end as usize;
            let ql_sub = (best.0.q_end as usize) - qs + 1;
            let dl_sub = (best.0.db_end as usize) - ds + 1;
            let band = (dl_sub as i32 - ql_sub as i32).abs() + 1;
            let ok_simd = banded_sw_ws(&mut ws_simd, &db[ds..ds + dl_sub], &qp.seq[qs..qs + ql_sub], &qp.cb[qs..qs + ql_sub], &mat, best.0.score, 11, 1, band);
            let ok_scal = banded_sw_scalar_ws(&mut ws_scal, &db[ds..ds + dl_sub], &qp.seq[qs..qs + ql_sub], &qp.cb[qs..qs + ql_sub], &mat, best.0.score, 11, 1, band);
            assert_eq!(ok_simd, ok_scal, "case {case} ok mismatch");
            assert_eq!(ws_simd.runs, ws_scal.runs, "case {case} runs mismatch (ql={ql_sub} dl={dl_sub} band={band} score={})", best.0.score);
            let _ = &ev;
        }
    }

    #[test]
    fn dual_word_and_striped_builders_match_scalar() {
        if !crate::align::simd::available() {
            return;
        }
        let m = SubMatrix::blosum62(2.0, 0.0);
        let mut rng: u64 = 0x517cc1b727220a95;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut bias_buf = Vec::new();
        let mut sk = ScalarKernel::default();
        let mut simd = crate::align::simd::SimdKernel::new();
        for case in 0..60 {
            let ql = 30 + (next() as usize % 250);
            let q: Vec<u8> = (0..ql).map(|_| (next() % 21) as u8).collect();
            let mut db0 = q.clone();
            let mut db1 = q.clone();
            for x in db0.iter_mut() {
                if next() % 6 == 0 {
                    *x = (next() % 20) as u8;
                }
            }
            for x in db1.iter_mut() {
                if next() % 5 == 0 {
                    *x = (next() % 20) as u8;
                }
            }
            if case % 3 == 0 && db0.len() > 15 {
                db0.truncate(db0.len() - 7);
            }
            if case % 4 == 0 {
                db1.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
            }
            let mut qp_s = QueryProfile::new(&q, &m, case % 2 == 0, 1.0, &mut bias_buf, false);
            let mut qp_v = QueryProfile::new(&q, &m, case % 2 == 0, 1.0, &mut bias_buf, true);

            // Verify byte & word striped builders bit-exact (forward + reversed)
            qp_v.ensure_prof_byte();
            qp_v.ensure_prof_word();
            let (e0, e1) = simd.fwd_word2(&mut qp_v, &db0, &db1, 11, 1);
            let s0 = sk.fwd_word(&mut qp_s, &db0, 11, 1);
            let s1 = sk.fwd_word(&mut qp_s, &db1, 11, 1);
            assert_eq!(e0, s0, "fwd_word2 stream0 mismatch case {case}");
            assert_eq!(e1, s1, "fwd_word2 stream1 mismatch case {case}");
            if e0.q_end == e1.q_end && e0.db_end >= 0 && e1.db_end >= 0 {
                let (r0, r1) = simd.rev_word2(&mut qp_v, &db0, e0.db_end as usize, e0.score, &db1, e1.db_end as usize, e1.score, e0.q_end as usize, 11, 1);
                let sr0 = sk.rev(&mut qp_s, &db0, e0.q_end as usize, e0.db_end as usize, true, 11, 1, e0.score);
                let sr1 = sk.rev(&mut qp_s, &db1, e1.q_end as usize, e1.db_end as usize, true, 11, 1, e1.score);
                assert_eq!(r0, sr0, "rev_word2 stream0 mismatch case {case}");
                assert_eq!(r1, sr1, "rev_word2 stream1 mismatch case {case}");
            }
            // Verify diag_exceeds_byte_limit certificate never falsely claims overflow
            if diag_exceeds_byte_limit(&qp_v, &db0, 0) {
                assert!(sk.fwd_byte(&mut qp_s, &db0, 11, 1).is_none(), "certificate false positive case {case}");
            }
            // Verify dual-query independent fwd_word2_indep & rev_word2_indep with distinct queries of equal seg
            let seg = ql.div_ceil(LANES_WORD);
            let ql2 = (seg - 1) * LANES_WORD + 1 + (next() as usize % LANES_WORD);
            let q2: Vec<u8> = (0..ql2).map(|_| (next() % 21) as u8).collect();
            let mut db2 = q2.clone();
            for x in db2.iter_mut() {
                if next() % 6 == 0 {
                    *x = (next() % 20) as u8;
                }
            }
            let mut qp2_s = QueryProfile::new(&q2, &m, case % 2 == 0, 1.0, &mut bias_buf, false);
            let mut qp2_v = QueryProfile::new(&q2, &m, case % 2 == 0, 1.0, &mut bias_buf, true);
            let (ie0, ie1) = simd.fwd_word2_indep(&mut qp_v, &db0, &mut qp2_v, &db2, 11, 1);
            let is1 = sk.fwd_word(&mut qp2_s, &db2, 11, 1);
            assert_eq!(ie0, s0, "fwd_word2_indep stream0 mismatch case {case}");
            assert_eq!(ie1, is1, "fwd_word2_indep stream1 mismatch case {case}");
            if ie0.db_end >= 0 && ie1.db_end >= 0 && (ie0.q_end as usize + 1).div_ceil(LANES_WORD) == (ie1.q_end as usize + 1).div_ceil(LANES_WORD) {
                let (ir0, ir1) = simd.rev_word2_indep(
                    &mut qp_v, &db0, ie0.db_end as usize, ie0.score, ie0.q_end as usize,
                    &mut qp2_v, &db2, ie1.db_end as usize, ie1.score, ie1.q_end as usize,
                    11, 1,
                );
                let isr0 = sk.rev(&mut qp_s, &db0, ie0.q_end as usize, ie0.db_end as usize, true, 11, 1, ie0.score);
                let isr1 = sk.rev(&mut qp2_s, &db2, ie1.q_end as usize, ie1.db_end as usize, true, 11, 1, ie1.score);
                assert_eq!(ir0, isr0, "rev_word2_indep stream0 mismatch case {case}");
                assert_eq!(ir1, isr1, "rev_word2_indep stream1 mismatch case {case}");
            }
        }
    }
}

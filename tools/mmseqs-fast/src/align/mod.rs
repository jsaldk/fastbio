//! Gapped alignment (port of MMseqs2 18-8cc5c `align`) and alignment output (`convertalis`,
//! result DB records). Amino-acid sequences only.
//!
//! Sequence indices are upstream DB keys (`SeqDb` is in key order), so tie-breaks by key
//! use the index directly.

pub mod evalue;
pub mod output;
pub mod simd;
pub mod sw;

use crate::cluster::AlnRec;
use crate::matrix::SubMatrix;
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::SendPtr;
use evalue::Evaluer;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use sw::{compute_cov, has_coverage, BandedWs, QueryProfile, SAlign};

pub use output::{check_format, read_result_db, write_m8, write_result_line};

/// One alignment result, holding exactly what upstream consumers see after parsing the
/// alignment DB record (`Matcher::parseAlignmentRecord`): `seq_id` and `evalue` are the
/// values of their printed decimal forms, `qcov`/`tcov`/`aln_len` are recomputed from the
/// positions. `raw` is the Smith-Waterman score (derived from `score` when read from a DB).
#[derive(Clone, Debug, PartialEq)]
pub struct AlnHit {
    pub target: u32,
    /// Bit score, rounded to int as stored by upstream.
    pub score: i32,
    pub raw: i32,
    pub seq_id: f32,
    pub evalue: f64,
    /// 0-based positions; starts are -1 when not computed (alignment mode 1 / score only).
    pub qstart: i32,
    pub qend: i32,
    pub qlen: u32,
    pub tstart: i32,
    pub tend: i32,
    pub tlen: u32,
    pub aln_len: u32,
    pub qcov: f32,
    pub tcov: f32,
    /// Compressed CIGAR exactly as stored in the result DB (e.g. `b"52M1I25M"`); `Some` iff
    /// the alignment was run with a backtrace (`-a`).
    pub backtrace: Option<Vec<u8>>,
}

/// Alignment options that `Params` does not carry.
#[derive(Clone, Debug, Default)]
pub struct AlignOpts {
    /// `--add-self-matches`.
    pub include_identity: bool,
    /// Target residue count used for E-values; `None` = all residues of the target `SeqDb`.
    pub db_res_count: Option<u64>,
    /// Force the scalar reference kernel (testing).
    pub force_scalar: bool,
}

/// `Matcher::result_t` in full precision (before the text round trip).
#[derive(Clone, Debug)]
struct Res {
    db_key: u32,
    score: i32,
    raw: u32,
    qcov: f32,
    dbcov: f32,
    seq_id: f32,
    eval: f64,
    aln_len: u32,
    q_start: i32,
    q_end: i32,
    q_len: u32,
    db_start: i32,
    db_end: i32,
    db_len: u32,
    bt: Vec<u8>,
}

const SCORE_ONLY: u32 = 0;
const SCORE_COV: u32 = 1;
const SCORE_COV_SEQID: u32 = 2;

/// `Alignment::initSWMode`.
pub(crate) fn init_sw_mode(alignment_mode: u8, cov_thr: f32, seq_id_thr: f32) -> u32 {
    match alignment_mode {
        0 => {
            if cov_thr > 0.0 && seq_id_thr == 0.0 {
                SCORE_COV
            } else if cov_thr > 0.0 && seq_id_thr > 0.0 {
                SCORE_COV_SEQID
            } else {
                SCORE_ONLY
            }
        }
        2 => SCORE_COV,
        3 => SCORE_COV_SEQID,
        _ => SCORE_ONLY,
    }
}

/// `Util::canBeCovered`.
#[inline]
pub(crate) fn can_be_covered(cov_thr: f32, cov_mode: u8, ql: f32, tl: f32) -> bool {
    match cov_mode {
        0 => ql / tl >= cov_thr && tl / ql >= cov_thr,
        2 => tl / ql >= cov_thr,
        1 => ql / tl >= cov_thr,
        3 => tl / ql >= cov_thr && tl / ql <= 1.0,
        4 => ql / tl >= cov_thr && ql / tl <= 1.0,
        5 => tl.min(ql) / tl.max(ql) >= cov_thr,
        _ => true,
    }
}

/// `Util::computeSeqId`.
#[inline]
pub(crate) fn compute_seq_id(mode: u8, ids: i32, qlen: i32, tlen: i32, aln_len: i32) -> f32 {
    match mode {
        1 => ids as f32 / qlen.min(tlen) as f32,
        2 => ids as f32 / qlen.max(tlen) as f32,
        0 => ids as f32 / aln_len as f32,
        _ => 0.0,
    }
}

/// `Matcher::estimateSeqIdByScorePerCol`.
#[inline]
pub(crate) fn estimate_seq_id(score: u16, ql: u32, tl: u32) -> f32 {
    let q = score as f32 / ql.max(tl) as f32;
    let e = (q as f64 * 0.1656 + 0.1141) as f32;
    e.clamp(0.0, 1.0)
}

/// `Matcher::computeAlnLength`.
#[inline]
pub(crate) fn compute_aln_length(qs: i32, qe: i32, ds: i32, de: i32) -> u32 {
    ((qe - qs).abs().max((de - ds).abs()) + 1) as u32
}

/// Exact table equivalent of `fast_seq_id(x)` parsed back as `f64 as f32`.
#[inline]
pub(crate) fn fast_seq_id_f32(seq_id: f32) -> f32 {
    static LUT: OnceLock<[f32; 1001]> = OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let mut t = [0f32; 1001];
        for (k, slot) in t.iter_mut().enumerate().take(1000) {
            let s = format!("0.{k:03}");
            *slot = s.parse::<f64>().unwrap() as f32;
        }
        t[1000] = 1.0f32;
        t
    });
    if seq_id == 1.0 {
        return 1.0;
    }
    if (0.0..1.0).contains(&seq_id) {
        let k = (seq_id * 1000.0) as i32;
        if (0..1000).contains(&k) {
            return lut[k as usize];
        }
    }
    std::str::from_utf8(&output::fast_seq_id(seq_id)).unwrap().parse::<f64>().unwrap() as f32
}

/// Per-thread alignment state (`Matcher`), reusing all scratch buffers across queries.
struct Matcher<'a> {
    m: &'a SubMatrix,
    ev: &'a Evaluer,
    go: i32,
    ge: i32,
    comp_bias: bool,
    comp_bias_scale: f32,
    bias_buf: Vec<f32>,
    qp: QueryProfile,
    qp1: QueryProfile,
    bws: BandedWs,
    scalar: sw::ScalarKernel,
    simd: Option<simd::SimdKernel>,
}

struct SwParams {
    cov_mode: u8,
    cov_thr: f32,
    eval_thr: f64,
    sw_mode: u32,
    seq_id_mode: u8,
}

impl<'a> Matcher<'a> {
    fn new(m: &'a SubMatrix, ev: &'a Evaluer, p: &Params, use_simd: bool) -> Matcher<'a> {
        Matcher {
            m,
            ev,
            go: p.gap_open,
            ge: p.gap_extend,
            comp_bias: p.comp_bias_corr,
            comp_bias_scale: p.comp_bias_corr_scale,
            bias_buf: Vec::new(),
            qp: QueryProfile::empty(m),
            qp1: QueryProfile::empty(m),
            bws: BandedWs::default(),
            scalar: sw::ScalarKernel::default(),
            simd: if use_simd { Some(simd::SimdKernel::new()) } else { None },
        }
    }

    fn prepare_profile(&mut self, q: &[u8]) {
        self.qp.reset(q, self.m, self.comp_bias, self.comp_bias_scale, &mut self.bias_buf, self.simd.is_some());
    }

    fn prepare_profile1(&mut self, q: &[u8]) {
        self.qp1.reset(q, self.m, self.comp_bias, self.comp_bias_scale, &mut self.bias_buf, self.simd.is_some());
    }

    /// `Matcher::getSWResult` using `self.qp`.
    fn sw_result(&mut self, t: &[u8], db_key: u32, sp: &SwParams, is_identity: bool) -> Res {
        self.sw_result_hint(t, db_key, sp, is_identity, false)
    }

    fn sw_result_hint(&mut self, t: &[u8], db_key: u32, sp: &SwParams, is_identity: bool, guaranteed_word: bool) -> Res {
        let mut bt = Vec::new();
        let al: SAlign = if !is_identity {
            match self.simd.as_mut() {
                Some(k) => sw::ssw_align_hint(k, &mut self.qp, t, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt, &mut self.bws, guaranteed_word),
                None => sw::ssw_align_hint(&mut self.scalar, &mut self.qp, t, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt, &mut self.bws, guaranteed_word),
            }
        } else {
            sw::score_identical(&self.qp, t, self.ev, sp.sw_mode, &mut bt)
        };
        self.finish_res(al, self.qp.qlen as u32, t.len() as u32, db_key, sp, bt)
    }

    fn sw_result_word_pair(&mut self, t0: &[u8], key0: u32, t1: &[u8], key1: u32, sp: &SwParams) -> (Res, Res) {
        let mut bt0 = Vec::new();
        let mut bt1 = Vec::new();
        let (a0, a1) = match self.simd.as_mut() {
            Some(k) => sw::ssw_align_word_pair(k, &mut self.qp, t0, t1, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt0, &mut bt1, &mut self.bws),
            None => sw::ssw_align_word_pair(&mut self.scalar, &mut self.qp, t0, t1, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt0, &mut bt1, &mut self.bws),
        };
        let qlen = self.qp.qlen as u32;
        (
            self.finish_res(a0, qlen, t0.len() as u32, key0, sp, bt0),
            self.finish_res(a1, qlen, t1.len() as u32, key1, sp, bt1),
        )
    }

    fn sw_result_word_indep_pair(&mut self, t0: &[u8], key0: u32, t1: &[u8], key1: u32, sp: &SwParams) -> (Res, Res) {
        let mut bt0 = Vec::new();
        let mut bt1 = Vec::new();
        let (a0, a1) = match self.simd.as_mut() {
            Some(k) => sw::ssw_align_word_indep_pair(k, &mut self.qp, t0, &mut self.qp1, t1, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt0, &mut bt1, &mut self.bws),
            None => sw::ssw_align_word_indep_pair(&mut self.scalar, &mut self.qp, t0, &mut self.qp1, t1, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt0, &mut bt1, &mut self.bws),
        };
        let qlen0 = self.qp.qlen as u32;
        let qlen1 = self.qp1.qlen as u32;
        (
            self.finish_res(a0, qlen0, t0.len() as u32, key0, sp, bt0),
            self.finish_res(a1, qlen1, t1.len() as u32, key1, sp, bt1),
        )
    }

    fn sw_result_hint1(&mut self, t: &[u8], db_key: u32, sp: &SwParams, guaranteed_word: bool) -> Res {
        let mut bt = Vec::new();
        let al: SAlign = match self.simd.as_mut() {
            Some(k) => sw::ssw_align_hint(k, &mut self.qp1, t, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt, &mut self.bws, guaranteed_word),
            None => sw::ssw_align_hint(&mut self.scalar, &mut self.qp1, t, self.go, self.ge, sp.sw_mode, sp.eval_thr, self.ev, sp.cov_mode, sp.cov_thr, &mut bt, &mut self.bws, guaranteed_word),
        };
        self.finish_res(al, self.qp1.qlen as u32, t.len() as u32, db_key, sp, bt)
    }

    fn identity_res_raw(&mut self, q: &[u8], db_key: u32, sp: &SwParams, need_bt: bool) -> Res {
        let mut bt = Vec::new();
        let al = sw::score_identical_raw(q, self.m, self.comp_bias, self.comp_bias_scale, &mut self.bias_buf, self.ev, sp.sw_mode, need_bt, &mut bt);
        let mut r = self.finish_res(al, q.len() as u32, q.len() as u32, db_key, sp, bt);
        r.qcov = 1.0;
        r.dbcov = 1.0;
        r.seq_id = 1.0;
        r
    }

    #[inline]
    fn finish_res(&self, al: SAlign, q_len: u32, db_len: u32, db_key: u32, sp: &SwParams, bt: Vec<u8>) -> Res {
        let (qs, ds, qe, de) = (al.q_start as u32, al.db_start as u32, al.q_end as u32, al.db_end as u32);
        let (mut qcov, mut dbcov) = (0f32, 0f32);
        if sp.sw_mode == SCORE_COV || sp.sw_mode == SCORE_COV_SEQID {
            qcov = al.q_cov;
            dbcov = al.t_cov;
        }
        let mut aln_len = compute_aln_length(qs as i32, qe as i32, ds as i32, de as i32);
        let seq_id = match sp.sw_mode {
            SCORE_COV_SEQID => {
                if al.has_cigar {
                    aln_len = bt.len() as u32;
                }
                compute_seq_id(sp.seq_id_mode, al.identical as i32, q_len as i32, db_len as i32, aln_len as i32)
            }
            SCORE_COV => {
                let qa = qe.wrapping_sub(qs).max(1);
                let da = de.wrapping_sub(ds).max(1);
                estimate_seq_id(al.score1 as u16, qa, da)
            }
            _ => estimate_seq_id(al.score1 as u16, qe.max(1), de.max(1)),
        };
        let bits = (self.ev.bit_score(al.score1 as f64) + 0.5) as i32;
        Res {
            db_key,
            score: bits,
            raw: al.score1,
            qcov,
            dbcov,
            seq_id,
            eval: al.evalue,
            aln_len,
            q_start: al.q_start,
            q_end: al.q_end,
            q_len,
            db_start: al.db_start,
            db_end: al.db_end,
            db_len,
            bt,
        }
    }
}

/// `Alignment::checkCriteria`.
#[inline]
fn check_criteria(r: &Res, is_identity: bool, eval_thr: f64, seq_id_thr: f32, aln_len_thr: i32, cov_mode: u8, cov_thr: f32) -> bool {
    is_identity
        || (r.eval <= eval_thr
            && r.seq_id >= seq_id_thr
            && has_coverage(cov_thr, cov_mode, r.qcov, r.dbcov)
            && aln_len_thr <= r.aln_len as i32)
}

/// `Matcher::compareHits`.
#[inline]
fn compare_hits(a: &Res, b: &Res) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    if a.eval != b.eval {
        return if a.eval < b.eval { Less } else { Greater };
    }
    if a.score != b.score {
        return b.score.cmp(&a.score);
    }
    if a.db_len != b.db_len {
        return a.db_len.cmp(&b.db_len);
    }
    a.db_key.cmp(&b.db_key)
}

/// `Matcher::compressAlignment`.
pub fn compress_alignment(bt: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    let mut state = b'M';
    let mut counter = 0usize;
    for &c in bt {
        if c != state {
            out.extend_from_slice(counter.to_string().as_bytes());
            out.push(state);
            state = c;
            counter = 1;
        } else {
            counter += 1;
        }
    }
    out.extend_from_slice(counter.to_string().as_bytes());
    out.push(state);
    out
}

/// `Matcher::uncompressAlignment`.
pub fn uncompress_alignment(cbt: &[u8]) -> Vec<u8> {
    let mut bt = Vec::with_capacity(cbt.len() * 4);
    let mut count = 0usize;
    for &c in cbt {
        if c.is_ascii_digit() {
            count = count * 10 + (c - b'0') as usize;
        } else {
            bt.extend(std::iter::repeat_n(c, if count == 0 { 1 } else { count }));
            count = 0;
        }
    }
    bt
}

/// Turn a full-precision result into the record a consumer parses (text round trip).
fn to_hit(r: Res, add_backtrace: bool) -> AlnHit {
    let seq_id = fast_seq_id_f32(r.seq_id);
    let evalue: f64 = output::fmt_e3(r.eval).parse::<f64>().unwrap();
    let adj_q = if r.q_start == -1 { 0 } else { r.q_start };
    let adj_d = if r.db_start == -1 { 0 } else { r.db_start };
    AlnHit {
        target: r.db_key,
        score: r.score,
        raw: r.raw as i32,
        seq_id,
        evalue,
        qstart: r.q_start,
        qend: r.q_end,
        qlen: r.q_len,
        tstart: r.db_start,
        tend: r.db_end,
        tlen: r.db_len,
        aln_len: compute_aln_length(adj_q, r.q_end, adj_d, r.db_end),
        qcov: compute_cov(adj_q as u32, r.q_end as u32, r.q_len),
        tcov: compute_cov(adj_d as u32, r.db_end as u32, r.db_len),
        backtrace: if add_backtrace { Some(compress_alignment(&r.bt)) } else { None },
    }
}

/// Align every query against its prefilter hits (`mmseqs align`). `pref[i]` lists target
/// indices for query `i` in prefilter order. Results per query are sorted as upstream.
pub fn align_all(q: &SeqDb, t: &SeqDb, pref: &[Vec<PrefHit>], p: &Params, same_db: bool) -> Vec<Vec<AlnHit>> {
    align_all_opts(q, t, pref, p, same_db, &AlignOpts::default())
}

pub fn align_all_opts(q: &SeqDb, t: &SeqDb, pref: &[Vec<PrefHit>], p: &Params, same_db: bool, o: &AlignOpts) -> Vec<Vec<AlnHit>> {
    align_rows(q, t, pref, p, same_db, o, false)
}

/// Exhaustive mode has a single read-only target roster; share it across all queries instead of
/// allocating `q.n() * t.n()` duplicate `PrefHit` entries.
pub(crate) fn exhaustive(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool) -> Vec<Vec<AlnHit>> {
    let row = (0..t.n() as u32)
        .map(|target| PrefHit { target, score: 0, diag: 0 })
        .collect();
    align_rows(q, t, &[row], p, same_db, &AlignOpts::default(), true)
}

fn align_rows(q: &SeqDb, t: &SeqDb, pref: &[Vec<PrefHit>], p: &Params, same_db: bool, o: &AlignOpts, shared: bool) -> Vec<Vec<AlnHit>> {
    assert_eq!(pref.len(), if shared { 1 } else { q.n() }, "prefilter result count != query count");
    if p.score_bias != 0.0 {
        panic!("--score-bias {} is not supported (only 0)", p.score_bias);
    }
    let m = SubMatrix::blosum62(2.0, p.score_bias as f64);
    let db_res = o.db_res_count.unwrap_or(t.total_residues() as u64);
    let ev = Evaluer::new("blosum62.out", p.gap_open, p.gap_extend, db_res);
    let mut alignment_mode = p.alignment_mode;
    if alignment_mode == 4 {
        panic!("--alignment-mode 4 (ungapped) is handled by rescorediagonal, not align");
    }
    let add_backtrace = p.add_backtrace;
    if add_backtrace {
        alignment_mode = 3;
    }
    if p.alt_alignment > 0 {
        alignment_mode = alignment_mode.max(2);
    }
    let sp = SwParams {
        cov_mode: p.cov_mode,
        cov_thr: p.cov,
        eval_thr: p.evalue,
        sw_mode: init_sw_mode(alignment_mode, p.cov, p.min_seq_id),
        seq_id_mode: p.seq_id_mode,
    };
    let use_simd = !o.force_scalar && simd::available();
    let n = q.n();
    let threads = p.threads.max(1).min(n.max(1));
    let x_index = m.aa2num[b'X' as usize];
    let mut out: Vec<Vec<AlnHit>> = vec![Vec::new(); n];
    if n == 0 {
        return out;
    }
    if threads <= 1 {
        let mut mt = Matcher::new(&m, &ev, p, use_simd);
        for qi in 0..n {
            out[qi] = align_query(&mut mt, q, t, qi, &pref[if shared { 0 } else { qi }], p, &sp, same_db, o, add_backtrace, x_index);
        }
        return out;
    }
    let out_ptr = SendPtr(out.as_mut_ptr());
    let next = AtomicUsize::new(0);
    // Keep output addresses and target order fixed while exposing up to four waves on small batches.
    let chunk = n.div_ceil(threads.saturating_mul(4)).clamp(1, 16);
    std::thread::scope(|s| {
        for _ in 0..threads {
            let next = &next;
            let out_ptr = &out_ptr;
            let m = &m;
            let ev = &ev;
            let sp = &sp;
            s.spawn(move || {
                let mut mt = Matcher::new(m, ev, p, use_simd);
                loop {
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    for qi in start..end {
                        let v = align_query(&mut mt, q, t, qi, &pref[if shared { 0 } else { qi }], p, sp, same_db, o, add_backtrace, x_index);
                        // SAFETY: disjoint indices written once.
                        unsafe { *out_ptr.0.add(qi) = v };
                    }
                }
            });
        }
    });
    out
}

/// Zero-copy alignment directly on `db` for a subset of keys `qkeys` (`pref[i]` holds global
/// target keys of `db`). Avoids `sub_db` copying, `fmt_e3` string parsing, and skips profile
/// building completely for self-only queries.
pub fn align_subset_for_clust(
    db: &SeqDb,
    qkeys: &[u32],
    pref: &[Vec<PrefHit>],
    p: &Params,
    db_res: u64,
    sim_type: u8,
) -> Vec<Vec<AlnRec>> {
    let n = qkeys.len();
    assert_eq!(pref.len(), n, "prefilter result count != subset query count");
    if p.score_bias != 0.0 {
        panic!("--score-bias {} is not supported (only 0)", p.score_bias);
    }
    let mut alignment_mode = p.alignment_mode;
    if alignment_mode == 4 {
        panic!("--alignment-mode 4 (ungapped) is handled by rescorediagonal, not align");
    }
    if p.add_backtrace {
        alignment_mode = 3;
    }
    if p.alt_alignment > 0 {
        alignment_mode = alignment_mode.max(2);
    }
    let m = SubMatrix::blosum62(2.0, p.score_bias as f64);
    let ev = Evaluer::new("blosum62.out", p.gap_open, p.gap_extend, db_res);
    let sp = SwParams {
        cov_mode: p.cov_mode,
        cov_thr: p.cov,
        eval_thr: p.evalue,
        sw_mode: init_sw_mode(alignment_mode, p.cov, p.min_seq_id),
        seq_id_mode: p.seq_id_mode,
    };
    let use_simd = simd::available();
    let threads = p.threads.max(1).min(n.max(1));
    let x_index = m.aa2num[b'X' as usize];
    let mut out: Vec<Vec<AlnRec>> = vec![Vec::new(); n];
    if n == 0 {
        return out;
    }
    let run_one = |mt: &mut Matcher, i: usize| -> Vec<AlnRec> {
        let hits = &pref[i];
        if hits.is_empty() {
            return Vec::new();
        }
        let qk = qkeys[i];
        let qseq = db.seq(qk as usize);
        let qlen = qseq.len();
        // Fast check: does this query have any coverable non-self hit?
        let mut has_non_self = false;
        for h in hits {
            if h.target != qk && can_be_covered(p.cov, p.cov_mode, qlen as f32, db.len[h.target as usize] as f32) {
                has_non_self = true;
                break;
            }
        }
        if !has_non_self {
            // Only self-hit(s) survive can_be_covered.
            let mut res = Vec::with_capacity(1);
            let (mut passed, mut rejected) = (0usize, 0usize);
            for h in hits {
                if !(passed < p.max_accept && rejected < p.max_rejected) {
                    break;
                }
                if h.target != qk {
                    rejected += 1;
                    continue;
                }
                if !can_be_covered(p.cov, p.cov_mode, qlen as f32, qlen as f32) {
                    rejected += 1;
                    continue;
                }
                let score = if sim_type == 1 {
                    mt.identity_res_raw(qseq, qk, &sp, false).score
                } else {
                    0
                };
                res.push(AlnRec { target: qk, score, seq_id: 1.0 });
                passed += 1;
                rejected = 0;
            }
            return res;
        }
        mt.prepare_profile(qseq);
        let mut results: Vec<Res> = Vec::with_capacity(hits.len().min(16));
        let (mut passed, mut rejected) = (0usize, 0usize);
        let seq_id_thr = p.min_seq_id;
        let aln_len_thr = p.min_aln_len as i32;
        let mut hi = 0usize;
        while hi < hits.len() && passed < p.max_accept && rejected < p.max_rejected {
            let h = hits[hi];
            let tk = h.target;
            let tseq = db.seq(tk as usize);
            if !can_be_covered(p.cov, p.cov_mode, qlen as f32, tseq.len() as f32) {
                rejected += 1;
                hi += 1;
                continue;
            }
            let is_identity = qk == tk;
            let gw0 = !is_identity && sw::diag_exceeds_byte_limit(&mt.qp, tseq, h.diag);
            // Pair two consecutive coverable non-self guaranteed-word hits into dual-stream AVX2.
            if gw0 && use_simd && hi + 1 < hits.len() && passed + 2 <= p.max_accept && rejected + 2 <= p.max_rejected {
                let h1 = hits[hi + 1];
                let tk1 = h1.target;
                let tseq1 = db.seq(tk1 as usize);
                if tk1 != qk
                    && can_be_covered(p.cov, p.cov_mode, qlen as f32, tseq1.len() as f32)
                    && sw::diag_exceeds_byte_limit(&mt.qp, tseq1, h1.diag)
                {
                    let (r0, r1) = mt.sw_result_word_pair(tseq, tk, tseq1, tk1, &sp);
                    if check_criteria(&r0, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                        results.push(r0);
                        passed += 1;
                        rejected = 0;
                    } else {
                        rejected += 1;
                    }
                    if check_criteria(&r1, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                        results.push(r1);
                        passed += 1;
                        rejected = 0;
                    } else {
                        rejected += 1;
                    }
                    hi += 2;
                    continue;
                }
            }
            let mut r = mt.sw_result_hint(tseq, tk, &sp, is_identity, gw0);
            if is_identity {
                r.qcov = 1.0;
                r.dbcov = 1.0;
                r.seq_id = 1.0;
            }
            if check_criteria(&r, is_identity, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                results.push(r);
                passed += 1;
                rejected = 0;
            } else {
                rejected += 1;
            }
            hi += 1;
        }
        if p.alt_alignment > 0 {
            let first = results.len();
            let mut masked: Vec<u8> = Vec::new();
            for j in 0..first {
                let key = results[j].db_key;
                if key == qk {
                    continue;
                }
                masked.clear();
                masked.extend_from_slice(db.seq(key as usize));
                for pos in results[j].db_start.max(0)..results[j].db_end {
                    masked[pos as usize] = x_index;
                }
                for _ in 0..p.alt_alignment {
                    let r = mt.sw_result(&masked, key, &sp, false);
                    if !check_criteria(&r, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                        break;
                    }
                    for pos in r.db_start.max(0)..r.db_end {
                        masked[pos as usize] = x_index;
                    }
                    results.push(r);
                }
            }
        }
        if results.len() > 1 {
            results.sort_by(compare_hits);
        }
        results.into_iter().map(|r| AlnRec { target: r.db_key, score: r.score, seq_id: fast_seq_id_f32(r.seq_id) }).collect()
    };

    if threads <= 1 {
        let mut mt = Matcher::new(&m, &ev, p, use_simd);
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = run_one(&mut mt, i);
        }
        return out;
    }
    // Split self-only queries (handled trivially) from active queries with non-self hits,
    // and schedule active queries longest-work-first to prevent giant-protein stragglers.
    let mut active: Vec<(u64, u32)> = Vec::new();
    let mut n_heavy = 0usize;
    let mut total_non_self_cells = 0u64;
    for i in 0..n {
        let hits = &pref[i];
        if hits.is_empty() {
            continue;
        }
        let qk = qkeys[i];
        let qlen = db.len[qk as usize];
        let mut non_self_cells = 0u64;
        let mut non_self_hits = 0usize;
        for h in hits {
            if h.target != qk && can_be_covered(p.cov, p.cov_mode, qlen as f32, db.len[h.target as usize] as f32) {
                non_self_cells += qlen as u64 * db.len[h.target as usize] as u64;
                non_self_hits += 1;
            }
        }
        if non_self_cells > 0 {
            total_non_self_cells += non_self_cells;
            // Multi-hit queries never pair via `sw_result_word_indep_pair`; keep all multi-hit
            // and large queries strictly longest-work-first in the leading band so giant
            // cluster representatives cannot become tail stragglers.
            let pairable_single = non_self_hits == 1 && use_simd && p.alt_alignment == 0 && non_self_cells < 2_000_000;
            let key = if !pairable_single {
                n_heavy += 1;
                (1u64 << 63) | (non_self_cells & ((1u64 << 63) - 1))
            } else {
                ((qlen as u64).div_ceil(16) << 40) | (non_self_cells & ((1u64 << 40) - 1))
            };
            active.push((key, i as u32));
        } else if sim_type != 1 {
            // Fast self-only path when similarity_type != 1 (score not read by clust).
            let mut res = Vec::with_capacity(1);
            let (mut passed, mut rejected) = (0usize, 0usize);
            for h in hits {
                if !(passed < p.max_accept && rejected < p.max_rejected) {
                    break;
                }
                if h.target != qk || !can_be_covered(p.cov, p.cov_mode, qlen as f32, qlen as f32) {
                    rejected += 1;
                    continue;
                }
                res.push(AlnRec { target: qk, score: 0, seq_id: 1.0 });
                passed += 1;
                rejected = 0;
            }
            out[i] = res;
        } else {
            active.push((qlen as u64, i as u32));
        }
    }
    if active.is_empty() {
        return out;
    }
    active.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let prof = crate::util::prof_enabled();
    if prof {
        sw::prof_reset();
    }
    // Helper: check if query `i` has exactly 1 coverable non-self hit (and optionally 1 self hit)
    // within `max_accept`/`max_rejected`, returning `(non_self_hit, has_self_hit)` for dual-query pairing.
    let single_nonself_info = |i: usize| -> Option<(PrefHit, bool)> {
        if !use_simd || p.alt_alignment != 0 {
            return None;
        }
        let hits = &pref[i];
        if hits.is_empty() || hits.len() > p.max_accept.min(p.max_rejected) {
            return None;
        }
        let qk = qkeys[i];
        let qlen = db.len[qk as usize] as f32;
        let mut nonself: Option<PrefHit> = None;
        let mut has_self = false;
        for &h in hits {
            if !can_be_covered(p.cov, p.cov_mode, qlen, db.len[h.target as usize] as f32) {
                continue;
            }
            if h.target == qk {
                if has_self {
                    return None;
                }
                has_self = true;
            } else {
                if nonself.is_some() {
                    return None;
                }
                nonself = Some(h);
            }
        }
        nonself.map(|h| (h, has_self))
    };

    let finish_single_pair_rec = |mt: &mut Matcher, qk: u32, qseq: &[u8], r_ns: Res, has_self: bool, use_qp1: bool| -> Vec<AlnRec> {
        let seq_id_thr = p.min_seq_id;
        let aln_len_thr = p.min_aln_len as i32;
        let mut results: Vec<Res> = Vec::with_capacity(2);
        if has_self {
            let mut bt = Vec::new();
            let al = if use_qp1 {
                sw::score_identical(&mt.qp1, qseq, mt.ev, sp.sw_mode, &mut bt)
            } else {
                sw::score_identical(&mt.qp, qseq, mt.ev, sp.sw_mode, &mut bt)
            };
            let mut sr = mt.finish_res(al, qseq.len() as u32, qseq.len() as u32, qk, &sp, bt);
            sr.qcov = 1.0;
            sr.dbcov = 1.0;
            sr.seq_id = 1.0;
            results.push(sr);
        }
        if check_criteria(&r_ns, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
            results.push(r_ns);
        }
        if results.len() > 1 {
            results.sort_by(compare_hits);
        }
        results.into_iter().map(|r| AlnRec { target: r.db_key, score: r.score, seq_id: fast_seq_id_f32(r.seq_id) }).collect()
    };

    let out_ptr = SendPtr(out.as_mut_ptr());
    let next = AtomicUsize::new(0);
    let na = active.len();
    let active_ref = &active;
    let t_secs: Vec<std::sync::Mutex<f64>> = (0..threads).map(|_| std::sync::Mutex::new(0.0)).collect();
    std::thread::scope(|s| {
        for t_slot in &t_secs {
            let next = &next;
            let out_ptr = &out_ptr;
            let m = &m;
            let ev = &ev;
            let run_one = &run_one;
            let sp = &sp;
            let single_nonself_info = &single_nonself_info;
            let finish_single_pair_rec = &finish_single_pair_rec;
            s.spawn(move || {
                let ts = std::time::Instant::now();
                let mut mt = Matcher::new(m, ev, p, use_simd);
                loop {
                    let cur = next.load(Ordering::Relaxed);
                    let chunk = if cur < n_heavy {
                        1
                    } else if cur < n_heavy + threads * 16 {
                        2
                    } else if cur < n_heavy + threads * 128 {
                        8
                    } else {
                        32
                    };
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= na {
                        break;
                    }
                    let end = (start + chunk).min(na);
                    let mut idx = start;
                    while idx < end {
                        let i0 = active_ref[idx].1 as usize;
                        if idx + 1 < end {
                            let i1 = active_ref[idx + 1].1 as usize;
                            let qk0 = qkeys[i0];
                            let qk1 = qkeys[i1];
                            let qlen0 = db.len[qk0 as usize] as usize;
                            let qlen1 = db.len[qk1 as usize] as usize;
                            if qlen0.div_ceil(16) == qlen1.div_ceil(16) {
                                if let (Some((h0, self0)), Some((h1, self1))) = (single_nonself_info(i0), single_nonself_info(i1)) {
                                    let qseq0 = db.seq(qk0 as usize);
                                    let qseq1 = db.seq(qk1 as usize);
                                    let tseq0 = db.seq(h0.target as usize);
                                    let tseq1 = db.seq(h1.target as usize);
                                    mt.prepare_profile(qseq0);
                                    mt.prepare_profile1(qseq1);
                                    let gw0 = sw::diag_exceeds_byte_limit(&mt.qp, tseq0, h0.diag);
                                    let gw1 = sw::diag_exceeds_byte_limit(&mt.qp1, tseq1, h1.diag);
                                    let (r0, r1) = if gw0 && gw1 {
                                        mt.sw_result_word_indep_pair(tseq0, h0.target, tseq1, h1.target, sp)
                                    } else {
                                        (
                                            mt.sw_result_hint(tseq0, h0.target, sp, false, gw0),
                                            mt.sw_result_hint1(tseq1, h1.target, sp, gw1),
                                        )
                                    };
                                    let v0 = finish_single_pair_rec(&mut mt, qk0, qseq0, r0, self0, false);
                                    let v1 = finish_single_pair_rec(&mut mt, qk1, qseq1, r1, self1, true);
                                    // SAFETY: disjoint indices written once.
                                    unsafe {
                                        *out_ptr.0.add(i0) = v0;
                                        *out_ptr.0.add(i1) = v1;
                                    }
                                    idx += 2;
                                    continue;
                                }
                            }
                        }
                        let v = run_one(&mut mt, i0);
                        // SAFETY: disjoint indices written once.
                        unsafe { *out_ptr.0.add(i0) = v };
                        idx += 1;
                    }
                }
                if prof {
                    *t_slot.lock().unwrap() = ts.elapsed().as_secs_f64();
                }
            });
        }
    });
    if prof {
        let mut mn = f64::MAX;
        let mut mx = 0.0f64;
        let mut sum = 0.0f64;
        for ts in &t_secs {
            let v = *ts.lock().unwrap();
            mn = mn.min(v);
            mx = mx.max(v);
            sum += v;
        }
        let total_cells: u64 = total_non_self_cells;
        let fb = sw::PROF_FWD_BYTE_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let fw = sw::PROF_FWD_WORD_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let rv = sw::PROF_REV_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let ba = sw::PROF_BANDED_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let cb = sw::PROF_CNT_BYTE.load(Ordering::Relaxed);
        let cw = sw::PROF_CNT_WORD.load(Ordering::Relaxed);
        let cr = sw::PROF_CNT_REV.load(Ordering::Relaxed);
        let cba = sw::PROF_CNT_BANDED.load(Ordering::Relaxed);
        eprintln!(
            "  [prof align] active={} total_cells={:.2}G | thr_avg={:.3}s | cpu_s: fbyte={:.2}({cb}) fword={:.2}({cw}) rev={:.2}({cr}) band={:.2}({cba})",
            na,
            total_cells as f64 / 1e9,
            sum / threads as f64,
            fb, fw, rv, ba
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn align_query(
    mt: &mut Matcher,
    q: &SeqDb,
    t: &SeqDb,
    qi: usize,
    hits: &[PrefHit],
    p: &Params,
    sp: &SwParams,
    same_db: bool,
    o: &AlignOpts,
    add_backtrace: bool,
    x_index: u8,
) -> Vec<AlnHit> {
    if hits.is_empty() {
        return Vec::new();
    }
    let qseq = q.seq(qi);
    let qlen = qseq.len();
    let allow_id = o.include_identity || same_db;
    let mut has_non_self = false;
    for h in hits {
        let ti = h.target as usize;
        if !(qi == ti && allow_id) && can_be_covered(p.cov, p.cov_mode, qlen as f32, t.len[ti] as f32) {
            has_non_self = true;
            break;
        }
    }
    if !has_non_self {
        let mut results: Vec<Res> = Vec::new();
        let (mut passed, mut rejected) = (0usize, 0usize);
        for h in hits {
            if !(passed < p.max_accept && rejected < p.max_rejected) {
                break;
            }
            let ti = h.target as usize;
            if !can_be_covered(p.cov, p.cov_mode, qlen as f32, t.len[ti] as f32) {
                rejected += 1;
                continue;
            }
            if qi == ti && allow_id {
                let r = mt.identity_res_raw(qseq, ti as u32, sp, add_backtrace);
                results.push(r);
                passed += 1;
                rejected = 0;
            } else {
                rejected += 1;
            }
        }
        return results.into_iter().map(|r| to_hit(r, add_backtrace)).collect();
    }
    mt.prepare_profile(qseq);
    let mut results: Vec<Res> = Vec::new();
    let (mut passed, mut rejected) = (0usize, 0usize);
    let seq_id_thr = p.min_seq_id;
    let aln_len_thr = p.min_aln_len as i32;
    let mut hi = 0usize;
    let use_simd_mt = mt.simd.is_some();
    while hi < hits.len() && passed < p.max_accept && rejected < p.max_rejected {
        let h = hits[hi];
        let ti = h.target as usize;
        let tseq = t.seq(ti);
        if !can_be_covered(p.cov, p.cov_mode, qlen as f32, tseq.len() as f32) {
            rejected += 1;
            hi += 1;
            continue;
        }
        let is_identity = qi == ti && allow_id;
        let gw0 = !is_identity && qlen >= 40 && tseq.len() >= 40 && h.score >= 80 && sw::diag_exceeds_byte_limit(&mt.qp, tseq, h.diag);
        if gw0 && use_simd_mt && hi + 1 < hits.len() && passed + 2 <= p.max_accept && rejected + 2 <= p.max_rejected {
            let h1 = hits[hi + 1];
            let ti1 = h1.target as usize;
            let tseq1 = t.seq(ti1);
            if !(qi == ti1 && allow_id)
                && tseq1.len() >= 40
                && h1.score >= 80
                && can_be_covered(p.cov, p.cov_mode, qlen as f32, tseq1.len() as f32)
                && sw::diag_exceeds_byte_limit(&mt.qp, tseq1, h1.diag)
            {
                let (r0, r1) = mt.sw_result_word_pair(tseq, ti as u32, tseq1, ti1 as u32, sp);
                if check_criteria(&r0, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                    results.push(r0);
                    passed += 1;
                    rejected = 0;
                } else {
                    rejected += 1;
                }
                if check_criteria(&r1, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                    results.push(r1);
                    passed += 1;
                    rejected = 0;
                } else {
                    rejected += 1;
                }
                hi += 2;
                continue;
            }
        }
        let mut r = mt.sw_result_hint(tseq, ti as u32, sp, is_identity, gw0);
        if is_identity {
            r.qcov = 1.0;
            r.dbcov = 1.0;
            r.seq_id = 1.0;
        }
        if check_criteria(&r, is_identity, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
            results.push(r);
            passed += 1;
            rejected = 0;
        } else {
            rejected += 1;
        }
        hi += 1;
    }
    if p.alt_alignment > 0 {
        let first = results.len();
        let mut masked: Vec<u8> = Vec::new();
        for i in 0..first {
            let key = results[i].db_key as usize;
            if key == qi && allow_id {
                continue;
            }
            masked.clear();
            masked.extend_from_slice(t.seq(key));
            for pos in results[i].db_start.max(0)..results[i].db_end {
                masked[pos as usize] = x_index;
            }
            for _ in 0..p.alt_alignment {
                let r = mt.sw_result(&masked, key as u32, sp, false);
                if !check_criteria(&r, false, sp.eval_thr, seq_id_thr, aln_len_thr, sp.cov_mode, sp.cov_thr) {
                    break;
                }
                for pos in r.db_start.max(0)..r.db_end {
                    masked[pos as usize] = x_index;
                }
                results.push(r);
            }
        }
    }
    results.sort_by(compare_hits);
    results.into_iter().map(|r| to_hit(r, add_backtrace)).collect()
}

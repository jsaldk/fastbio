//! k-mer prefilter (port of MMseqs2 18-8cc5c `prefilter` for amino-acid sequence DBs).
//!
//! Pipeline: tantan-mask the targets, index every unique spaced k-mer whose self score
//! reaches the k-mer threshold, then for each query enumerate similar k-mers, detect
//! double hits on the same diagonal, score them with an ungapped diagonal alignment and
//! keep the best `max_seqs` targets. Output order and tie-breaking follow upstream.

pub mod index;
pub mod kmer;
pub mod matcher;
pub mod tantan;

use crate::matrix::{SubMatrix, ALPH, BLOSUM62_OUT, VTML80_OUT};
use crate::params::Params;
use crate::seqdb::SeqDb;
use crate::util::SendPtr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// One prefilter result line as written by `mmseqs prefilter`: target key, score, diagonal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefHit {
    pub target: u32,
    pub score: i32,
    pub diag: i32,
}

/// Upstream prefilter knobs that are not part of [`Params`].
#[derive(Clone, Copy, Debug)]
pub struct PrefOpts {
    /// `--diag-score` (ungapped diagonal scoring).
    pub diag_score: bool,
    /// `--add-self-matches`.
    pub add_self_matches: bool,
    /// Query and target are the same database (upstream `sameQTDB`): query i is target i.
    pub same_db: bool,
}

/// Run the prefilter for every query; result lists are in upstream output order.
/// `same_db` = query and target are the same database (upstream `sameQTDB`).
pub fn prefilter(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool) -> Vec<Vec<PrefHit>> {
    prefilter_with(q, t, p, &PrefOpts { diag_score: true, add_self_matches: false, same_db })
}

pub fn prefilter_with(q: &SeqDb, t: &SeqDb, p: &Params, o: &PrefOpts) -> Vec<Vec<PrefHit>> {
    let idx = PrefilterIndex::build(t, p, o);
    idx.search(q, 0..q.n(), o.same_db || o.add_self_matches)
}

/// `Prefiltering::getKmerThreshold` for sequence searches (GCC fuses the multiply-subtract).
pub fn kmer_threshold(sensitivity: f32, k: usize) -> i32 {
    let (base, step): (f32, f64) = match k {
        5 => (160.75, 12.75),
        6 => (163.2, 8.917),
        7 => (186.15, 11.22),
        _ => panic!("k-mer size {k} is not valid"),
    };
    ((-(sensitivity as f64)).mul_add(step, base as f64) as f32) as i32
}

/// `-k 0`: 6-mers below 3.35 G residues, 7-mers above.
pub fn auto_kmer_size(residues: usize) -> usize {
    if residues < 3_350_000_000 {
        6
    } else {
        7
    }
}

/// `sysconf(_SC_LEVEL2_CACHE_SIZE)` as used by `QueryMatcher::initDiagonalMatcher`.
fn l2_cache_size() -> u64 {
    extern "C" {
        fn sysconf(name: i32) -> i64;
    }
    const SC_LEVEL2_CACHE_SIZE: i32 = 191;
    // SAFETY: plain libc call without pointers.
    let v = unsafe { sysconf(SC_LEVEL2_CACHE_SIZE) };
    if v > 0 {
        v as u64
    } else {
        262144
    }
}

fn bin_count(db_size: usize) -> usize {
    let l2 = l2_cache_size();
    let mut b = 2usize;
    while b < 2048 && (db_size / b) as u64 >= l2 {
        b *= 2;
    }
    b
}

/// Reusable target index; queries can be searched in batches.
pub struct PrefilterIndex {
    pub k: usize,
    pub span: usize,
    pub pat: Vec<usize>,
    pub kmer_thr: i32,
    pub exact: bool,
    pub diag_score: bool,
    pub comp_bias_corr: bool,
    pub comp_bias_corr_scale: f32,
    pub min_diag_thr: u32,
    pub max_hits: usize,
    pub max_db_matches: usize,
    pub found_size: usize,
    pub bin_count: usize,
    pub bin_bits: u32,
    pub n_targets: usize,
    pub cov: f32,
    pub cov_mode: u8,
    pub threads: usize,
    pub masked_residues: usize,
    pub kmer_mat: SubMatrix,
    pub ungapped_mat: SubMatrix,
    pub three: Arc<kmer::ExtMatrix>,
    pub two: Arc<kmer::ExtMatrix>,
    pub table: index::KmerTable,
    pub lookup: index::Lookup,
}

impl PrefilterIndex {
    pub fn build(t: &SeqDb, p: &Params, o: &PrefOpts) -> PrefilterIndex {
        let prof = crate::util::prof_enabled();
        let t0 = std::time::Instant::now();
        let threads = p.threads.max(1);
        let n = t.n();
        let total_residues = t.total_residues();
        assert!(p.prefilter_mode == 0, "only the k-mer prefilter (--prefilter-mode 0) is implemented");
        assert!(n > 0, "prefilter: empty target database");
        assert!(n < u32::MAX as usize, "prefilter: too many target sequences");
        let kmer_mat = SubMatrix::vtml80(8.0, -0.2);
        let lr = tantan::likelihood_ratios(&kmer_mat, VTML80_OUT);
        let mopts = index::MaskOpts { tantan: p.mask, lower_case: p.mask_lower_case, min_prob: p.mask_prob, lr: &lr };
        let k = if p.kmer_size == 0 { auto_kmer_size(total_residues) } else { p.kmer_size };
        let (pat, span) = kmer::pattern(k, p.spaced_kmer);
        let kmer_thr = kmer_threshold(p.sensitivity, k);
        let mut diag = [0i8; ALPH];
        for (a, d) in diag.iter_mut().enumerate() {
            *d = kmer_mat.sub[a][a] as i8;
        }
        let local_thr = if p.exact_kmer_matching { 0 } else { kmer_thr };
        let (lookup, masked_residues, table, t_mask) =
            index::build_lookup_and_table(t, &mopts, k, &pat, span, local_thr, &diag, threads);
        let t_tab = t0.elapsed().as_secs_f64();
        Self::finish_build(lookup, masked_residues, table, n, k, span, pat, kmer_thr, p, o, kmer_mat, prof, t0, t_mask, t_tab)
    }

    /// Build a prefilter index reusing an already-masked `Lookup` (avoids redundant tantan passes
    /// across cascaded clustering steps).
    pub fn build_with_lookup(lookup: index::Lookup, n: usize, total_residues: usize, p: &Params, o: &PrefOpts) -> PrefilterIndex {
        let prof = crate::util::prof_enabled();
        let t0 = std::time::Instant::now();
        let kmer_mat = SubMatrix::vtml80(8.0, -0.2);
        assert!(p.prefilter_mode == 0, "only the k-mer prefilter (--prefilter-mode 0) is implemented");
        let threads = p.threads.max(1);
        assert!(n > 0, "prefilter: empty target database");
        assert!(n < u32::MAX as usize, "prefilter: too many target sequences");
        let k = if p.kmer_size == 0 { auto_kmer_size(total_residues) } else { p.kmer_size };
        let (pat, span) = kmer::pattern(k, p.spaced_kmer);
        let kmer_thr = kmer_threshold(p.sensitivity, k);
        let mut diag = [0i8; ALPH];
        for (a, d) in diag.iter_mut().enumerate() {
            *d = kmer_mat.sub[a][a] as i8;
        }
        let local_thr = if p.exact_kmer_matching { 0 } else { kmer_thr };
        let table = index::build_table(&lookup, n, k, &pat, span, local_thr, &diag, threads);
        let t_tab = t0.elapsed().as_secs_f64();
        Self::finish_build(lookup, 0, table, n, k, span, pat, kmer_thr, p, o, kmer_mat, prof, t0, 0.0, t_tab)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_build(
        lookup: index::Lookup,
        masked_residues: usize,
        table: index::KmerTable,
        n: usize,
        k: usize,
        span: usize,
        pat: Vec<usize>,
        kmer_thr: i32,
        p: &Params,
        o: &PrefOpts,
        kmer_mat: SubMatrix,
        prof: bool,
        t0: std::time::Instant,
        t_mask: f64,
        t_tab: f64,
    ) -> PrefilterIndex {
        let threads = p.threads.max(1);
        let ungapped_mat = SubMatrix::blosum62(2.0, -0.2);
        let (three, two) = kmer::cached_vtml80_ext(&kmer_mat, threads);
        let t_ext = t0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "  [prof pref_build] n={n} k={k} mask+p1={:.3}s p2={:.3}s (entries={}) ext={:.3}s total={:.3}s",
                t_mask,
                t_tab - t_mask,
                table.entries.len(),
                t_ext - t_tab,
                t_ext
            );
        }
        let bc = bin_count(n);
        let _ = BLOSUM62_OUT;
        PrefilterIndex {
            k,
            span,
            pat,
            kmer_thr,
            exact: p.exact_kmer_matching,
            diag_score: o.diag_score,
            comp_bias_corr: p.comp_bias_corr,
            comp_bias_corr_scale: p.comp_bias_corr_scale,
            min_diag_thr: p.min_ungapped_score.max(0) as u32,
            max_hits: p.max_seqs.min(n),
            max_db_matches: 1_000_000usize.max(n) * 2,
            found_size: 1_000_000usize.max(n),
            bin_count: bc,
            bin_bits: bc.trailing_zeros(),
            n_targets: n,
            cov: p.cov,
            cov_mode: p.cov_mode,
            threads,
            masked_residues,
            kmer_mat,
            ungapped_mat,
            three,
            two,
            table,
            lookup,
        }
    }

    fn can_be_covered(&self, qlen: f32, tlen: f32) -> bool {
        let c = self.cov;
        match self.cov_mode {
            0 => qlen / tlen >= c && tlen / qlen >= c,
            2 => tlen / qlen >= c,
            5 => tlen.min(qlen) / tlen.max(qlen) >= c,
            _ => true,
        }
    }

    /// Search queries `range` of `q`. With `identity`, query i is reported against target i
    /// first (upstream `sameQTDB` / `--add-self-matches`).
    pub fn search(&self, q: &SeqDb, range: std::ops::Range<usize>, identity: bool) -> Vec<Vec<PrefHit>> {
        let prof = crate::util::prof_enabled();
        let ts0 = std::time::Instant::now();
        let nq = range.len();
        let cov_filter = self.cov > 0.0 && matches!(self.cov_mode, 0 | 2 | 5);
        let mut res: Vec<Vec<PrefHit>> = vec![Vec::new(); nq];
        let threads = self.threads.max(1).min(nq.max(1));
        let res_ptr = SendPtr(res.as_mut_ptr());
        let next = AtomicUsize::new(0);
        let chunk = if nq >= 4096 { 16 } else { 4 };
        std::thread::scope(|s| {
            for _ in 0..threads {
                let res_ptr = &res_ptr;
                let next = &next;
                s.spawn(move || {
                    let mut w = matcher::Workspace::new(self);
                    loop {
                        let start = next.fetch_add(chunk, Ordering::Relaxed);
                        if start >= nq {
                            break;
                        }
                        let end = (start + chunk).min(nq);
                        for j in start..end {
                            let qi = range.start + j;
                            let id = if identity && qi < self.n_targets { Some(qi as u32) } else { None };
                            w.match_query(q.seq(qi), id);
                            let qlen = q.len[qi] as f32;
                            let hits: Vec<PrefHit> = w
                                .out
                                .iter()
                                .filter(|h| !cov_filter || self.can_be_covered(qlen, self.lookup.get(h.id as usize).len() as f32))
                                .map(|h| PrefHit { target: h.id, score: h.score, diag: h.diag as i16 as i32 })
                                .collect();
                            // SAFETY: disjoint indices written once.
                            unsafe { *res_ptr.0.add(j) = hits };
                        }
                    }
                });
            }
        });
        if prof {
            let nh: usize = res.iter().map(|v| v.len()).sum();
            eprintln!("  [prof pref_search] nq={nq} diag={} hits={nh} time={:.3}s", self.diag_score, ts0.elapsed().as_secs_f64());
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmer_thresholds_match_upstream_logs() {
        assert_eq!(kmer_threshold(5.7, 6), 112);
        assert_eq!(kmer_threshold(1.0, 6), 154);
        assert_eq!(kmer_threshold(3.5, 6), 131);
        assert_eq!(kmer_threshold(6.0, 6), 109);
    }

    #[test]
    fn finds_self_and_homolog() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let fa = b">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQCGVWPAACRESVPALL\n>b\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQCGVWPAACRESVPALL\n>c\nWWWWPPPPGGGGCCCCHHHHWWWWPPPPGGGGCCCCHHHH\n";
        let db = SeqDb::parse_fasta(fa, &m).unwrap();
        let p = Params { threads: 2, ..Params::easy_search() };
        let r = prefilter(&db, &db, &p, false);
        assert_eq!(r.len(), 3);
        let t: Vec<u32> = r[0].iter().map(|h| h.target).collect();
        assert!(t.contains(&0) && t.contains(&1), "{:?}", r[0]);
        assert!(r[0].iter().all(|h| h.diag == 0));
        let rs = prefilter_with(&db, &db, &Params { threads: 1, ..p }, &PrefOpts { diag_score: true, add_self_matches: false, same_db: true });
        assert_eq!(rs[0][0], PrefHit { target: 0, score: 65535, diag: 0 });
        assert_eq!(rs[2][0].target, 2);
    }
}

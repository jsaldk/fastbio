//! Clustering (port of MMseqs2 `linclust`, `clust`, `mergeclusters`, cascaded `cluster`,
//! and the `easy-linclust` / `easy-cluster` outputs). OWNER: clustering worker.
//!
//! Sequence sets are handled by key (= index in the input `SeqDb`, FASTA order, as
//! `createdb --createdb-mode 1` assigns them). Sub-databases (`createsubdb`) are copies in
//! ascending key order, so local index order equals key order and all key tie-breaks hold.

pub mod clust;
#[cfg(test)]
mod parity;
pub mod cov;
pub mod hash;
pub mod kmermatcher;
pub mod psort;
pub mod reduced;
pub mod rescore;

use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::effective_threads;
use clust::{clust, pref_score, seq_id_score, Cluster};
use kmermatcher::{kmermatcher_device, KmerParams};
use rescore::{rescore, RescoreParams};

/// Final clustering: clusters in representative key order; each `members[0]` is the
/// representative, followed by the members in upstream `mergeclusters` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clustering {
    pub clusters: Vec<Cluster>,
}

impl Clustering {
    pub fn n_clusters(&self) -> usize {
        self.clusters.len()
    }
    /// Representative key of every member key.
    pub fn rep_of(&self, n: usize) -> Vec<u32> {
        let mut r = vec![u32::MAX; n];
        for c in &self.clusters {
            for &m in c {
                r[m as usize] = c[0];
            }
        }
        r
    }
}

/// Alignment record as `clust` consumes it: target index (local to the aligned set),
/// bit score (column 1) and sequence identity (column 2).
#[derive(Clone, Copy, Debug)]
pub struct AlnRec {
    pub target: u32,
    pub score: i32,
    pub seq_id: f32,
}

/// Prefilter switches of one cascaded step that `Params` does not carry.
#[derive(Clone, Copy, Debug)]
pub struct PrefStep {
    pub diag_score: bool,
}

type PrefilterFn<'a> = dyn Fn(&SeqDb, &Params, PrefStep) -> Vec<Vec<PrefHit>> + Sync + 'a;
type AlignFn<'a> = dyn Fn(&SeqDb, &[Vec<PrefHit>], &Params) -> Vec<Vec<AlnRec>> + Sync + 'a;

/// Search engines used by the workflows (injectable for tests and GPU back ends).
pub struct Engines<'a> {
    /// all-vs-all prefilter of a set against itself (same DB)
    pub prefilter: &'a PrefilterFn<'a>,
    /// align a set against itself (same DB), hits in upstream output order
    pub align: &'a AlignFn<'a>,
}

/// Upstream `--max-iterations` default (connected-component depth).
pub const MAX_ITERATIONS: i32 = 1000;
/// Upstream `--alph-size` default for linclust.
pub const LINCLUST_ALPH_SIZE: usize = 13;

/// Defaults of `mmseqs easy-linclust` (EasyLinclust.cpp + Linclust.cpp).
pub fn easy_linclust_params() -> Params {
    Params {
        cov: 0.8,
        evalue: 0.001,
        spaced_kmer: false,
        mask: false,
        min_seq_id: 0.9,
        alignment_mode: 2,
        kmer_size: 0,
        cluster_mode: 0,
        ..Params::default()
    }
}

/// Defaults of `mmseqs easy-cluster` (EasyCluster.cpp) before the command line is applied.
/// Run `cluster_automagic` after applying user options (-s, steps and cluster mode derive
/// from --min-seq-id / --cov-mode).
pub fn easy_cluster_params() -> Params {
    Params {
        cov: 0.8,
        evalue: 0.001,
        spaced_kmer: true,
        alignment_mode: 3,
        max_seqs: 20,
        ..Params::default()
    }
}

/// Which knobs the user set explicitly (upstream `wasSet`), for `cluster_automagic`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClusterAutoSet {
    pub comp_bias_corr: bool,
    pub min_ungapped_score: bool,
    pub sensitivity: bool,
    pub cluster_mode: bool,
    pub cluster_steps: bool,
}

impl ClusterAutoSet {
    /// From the option names given on the command line (`cli::Parsed::set`).
    pub fn from_options(set: &[String]) -> Self {
        let has = |o: &str| set.iter().any(|s| s == o);
        ClusterAutoSet {
            comp_bias_corr: has("--comp-bias-corr"),
            min_ungapped_score: has("--min-ungapped-score"),
            sensitivity: has("-s"),
            cluster_mode: has("--cluster-mode"),
            cluster_steps: has("--cluster-steps"),
        }
    }
}

/// Linclust.cpp: without --cluster-mode, greedy-mem for --cov-mode 1/2, else set cover.
pub fn linclust_automagic(p: &mut Params, cluster_mode_set: bool) {
    if !cluster_mode_set {
        p.cluster_mode = auto_cluster_mode(p.cov_mode);
    }
}

/// `setClusterAutomagicParameters`: derive comp-bias, min ungapped score, -s, cluster mode and
/// steps from --min-seq-id / --cov-mode unless set by the user. Call after applying user options.
pub fn cluster_automagic(p: &mut Params, set: &ClusterAutoSet) {
    // upstream compares the float threshold against double literals: 0.3f > 0.3, 0.7f < 0.7,
    // 0.8f > 0.8 (so --min-seq-id 0.3 gives -s 5, 0.7 keeps comp-bias, 0.8 gives -s 1)
    let seq_id = p.min_seq_id as f64;
    if !set.comp_bias_corr && seq_id >= 0.7 {
        p.comp_bias_corr = false;
    }
    if !set.min_ungapped_score && seq_id >= 0.7 {
        p.min_ungapped_score = 60;
    }
    if !set.sensitivity {
        let s = seq_id;
        p.sensitivity = if s <= 0.3 {
            6.0
        } else if s > 0.8 {
            1.0
        } else {
            (1.0 + (1.0 * (0.7 - s) * 10.0)) as f32
        };
    }
    if !set.cluster_mode {
        p.cluster_mode = auto_cluster_mode(p.cov_mode);
    }
    if !set.cluster_steps {
        p.cluster_steps = if p.sensitivity <= 2.0 { 1 } else { 3 };
    }
}

/// Cluster mode chosen by linclust/cluster when `--cluster-mode` is not set.
pub fn auto_cluster_mode(cov_mode: u8) -> u8 {
    if cov_mode == 1 || cov_mode == 2 {
        3
    } else {
        0
    }
}

/// Default engines: CPU prefilter and alignment modules of this crate.
pub fn default_engines() -> Engines<'static> {
    fn pref(db: &SeqDb, p: &Params, s: PrefStep) -> Vec<Vec<PrefHit>> {
        let o = crate::prefilter::PrefOpts { diag_score: s.diag_score, add_self_matches: false, same_db: true };
        crate::prefilter::prefilter_with(db, db, p, &o)
    }
    fn aln(db: &SeqDb, pref: &[Vec<PrefHit>], p: &Params) -> Vec<Vec<AlnRec>> {
        let all: Vec<u32> = (0..db.n() as u32).collect();
        let non_self: usize = pref
            .iter()
            .enumerate()
            .map(|(qi, v)| v.iter().filter(|h| h.target as usize != qi).count())
            .sum();
        let use_gpu = match p.device.as_str() {
            "gpu" => non_self > 0 && p.alt_alignment == 0 && crate::gpu::gpu_available().is_some(),
            "auto" => non_self >= 80_000 && p.alt_alignment == 0 && crate::gpu::gpu_available().is_some(),
            _ => false,
        };
        if use_gpu {
            if let Ok(v) = crate::gpu::gpu_align_subset_for_clust(db, &all, pref, p, db.total_residues() as u64, p.similarity_type) {
                return v;
            }
        }
        crate::align::align_subset_for_clust(db, &all, pref, p, db.total_residues() as u64, p.similarity_type)
    }
    Engines { prefilter: &pref, align: &aln }
}

pub fn linclust(db: &SeqDb, p: &Params) -> Clustering {
    let steps = linclust_steps_fast(db, p);
    merge_owned(db.n(), steps)
}

pub fn cascaded_cluster(db: &SeqDb, p: &Params) -> Clustering {
    cascaded_cluster_fast(db, p)
}

fn cascaded_cluster_fast(db: &SeqDb, p: &Params) -> Clustering {
    assert!(!p.cluster_reassign, "cluster: --cluster-reassign is not supported");
    assert!(!p.single_step_clustering, "cluster: --single-step-clustering is not supported");
    assert!(p.cluster_steps >= 1, "cluster: --cluster-steps must be >= 1");
    let n = db.n();
    let threads = effective_threads(p.threads);
    let prof = crate::util::prof_enabled();
    let t0 = std::time::Instant::now();
    let lp = Params { kmer_size: 0, mask: false, ..p.clone() };
    let lin = linclust(db, &lp);
    let mut steps: Vec<Vec<Cluster>> = vec![lin.clusters];
    let mut input = reps(&steps[0]);
    let target = p.sensitivity;
    let nsteps = p.cluster_steps;
    let step_size = (target - 1.0) / (nsteps as f32 - 1.0);

    // Mask step-0 representatives ONCE and gather subsets for steps 1..nsteps (tantan depends
    // only on sequence content & mask params, which are identical across all cascaded steps).
    let mut masked_sub: Option<(Vec<u32>, crate::prefilter::index::Lookup)> = None;
    let mut key_to_m0: Vec<u32> = Vec::new();
    if nsteps > 1 && !input.is_empty() {
        let sub0 = sub_db_threads(db, &input, threads);
        let kmer_mat = crate::matrix::SubMatrix::vtml80(8.0, -0.2);
        let lr = crate::prefilter::tantan::likelihood_ratios(&kmer_mat, crate::matrix::VTML80_OUT);
        let mopts = crate::prefilter::index::MaskOpts {
            tantan: p.mask,
            lower_case: p.mask_lower_case,
            min_prob: p.mask_prob,
            lr: &lr,
        };
        let (lk0, _) = crate::prefilter::index::build_lookup(&sub0, &mopts, threads);
        key_to_m0 = vec![u32::MAX; n];
        for (i, &k) in input.iter().enumerate() {
            key_to_m0[k as usize] = i as u32;
        }
        masked_sub = Some((input.clone(), lk0));
    }

    let eng = default_engines();
    for step in 0..nsteps {
        let ts0 = std::time::Instant::now();
        let sub = sub_db_threads(db, &input, threads);
        let ts1 = ts0.elapsed().as_secs_f64();
        let mut sp = p.clone();
        let opts;
        if step == 0 {
            sp.sensitivity = if nsteps - 1 == 0 { target } else { 1.0 };
            sp.min_ungapped_score = 0;
            sp.comp_bias_corr = false;
            opts = PrefStep { diag_score: false };
        } else {
            sp.sensitivity = (1.0f64 + (step_size * step as f32) as f64) as f32;
            sp.comp_bias_corr = true;
            opts = PrefStep { diag_score: true };
        }
        let pref = if let Some((_, ref lk0)) = masked_sub {
            let lk = if step == 0 {
                // Gather identity indices so lk0 remains reusable for steps 1..nsteps.
                let idxs: Vec<u32> = (0..input.len() as u32).collect();
                lk0.gather(&idxs, threads)
            } else {
                let idxs: Vec<u32> = input.iter().map(|&k| key_to_m0[k as usize]).collect();
                lk0.gather(&idxs, threads)
            };
            let po = crate::prefilter::PrefOpts { diag_score: opts.diag_score, add_self_matches: false, same_db: true };
            let idx = crate::prefilter::PrefilterIndex::build_with_lookup(lk, sub.n(), sub.total_residues(), &sp, &po);
            idx.search(&sub, 0..sub.n(), true)
        } else {
            (eng.prefilter)(&sub, &sp, opts)
        };
        let ts2 = ts0.elapsed().as_secs_f64();
        let aln = (eng.align)(&sub, &pref, &sp);
        let phits: usize = if prof { pref.iter().map(|v| v.len()).sum() } else { 0 };
        drop(pref);
        drop(sub);
        let ts3 = ts0.elapsed().as_secs_f64();
        let lens: Vec<u32> = input.iter().map(|&k| db.len[k as usize]).collect();
        let ahits: usize = if prof { aln.iter().map(|v| v.len()).sum() } else { 0 };
        let sets = aln_sets(aln, &input, p.similarity_type);
        let c = clust(&input, &lens, &sets, aln_empty_score(p.similarity_type), p.cluster_mode, MAX_ITERATIONS);
        drop(sets);
        drop(lens);
        let ts4 = ts0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "  [prof clu step {step}] sub={:.3}s pref={:.3}s (hits={phits}) aln={:.3}s (hits={ahits}) clust={:.3}s",
                ts1, ts2 - ts1, ts3 - ts2, ts4 - ts3
            );
        }
        log(p, &format!("cluster: step {step} -s {} {} -> {} clusters {:.2}s", sp.sensitivity, input.len(), c.len(), t0.elapsed().as_secs_f64()));
        input = reps(&c);
        steps.push(c);
    }
    merge_owned(n, steps)
}

fn sub_db_threads(db: &SeqDb, keys: &[u32], threads: usize) -> SeqDb {
    let order: Vec<usize> = keys.iter().map(|&k| k as usize).collect();
    db.permuted_threads(&order, threads)
}

fn aln_sets_global(res: Vec<Vec<AlnRec>>, sim_type: u8) -> Vec<Vec<(u32, u16)>> {
    res.into_iter()
        .map(|v| {
            v.into_iter()
                .map(|h| {
                    let s = if sim_type == 1 { h.score as f64 as u16 } else { seq_id_score(h.seq_id) };
                    (h.target, s)
                })
                .collect()
        })
        .collect()
}

fn linclust_steps_fast(db: &SeqDb, p: &Params) -> Vec<Vec<Cluster>> {
    assert!(!p.mask, "linclust: --mask 1 is not supported in the k-mer matcher (upstream linclust default is --mask 0)");
    assert!(p.alignment_mode != 4, "linclust: ungapped alignment mode (--alignment-mode 4) is not supported");
    let n = db.n();
    let threads = effective_threads(p.threads);
    let prof = crate::util::prof_enabled();
    let t0 = std::time::Instant::now();
    let kp = KmerParams::resolve(p, LINCLUST_ALPH_SIZE, db.total_residues());
    let pref = kmermatcher_device(db, &kp, threads, p.device.as_str());
    let tk = t0.elapsed().as_secs_f64();
    log(p, &format!("linclust: kmermatcher k={} alph={} {:.2}s", kp.kmer_size, kp.alph_size, tk));
    let all: Vec<u32> = (0..n as u32).collect();
    let rp1 = RescoreParams {
        mode: 0,
        filter_hits: false,
        evalue: p.evalue,
        cov: p.cov.max(0.5),
        cov_mode: p.cov_mode,
        min_seq_id: p.min_seq_id.max(0.5),
        seq_id_mode: p.seq_id_mode,
        min_aln_len: p.min_aln_len as i32,
    };
    let r1 = rescore(db, &all, &pref, &rp1, db.total_residues(), threads);
    let tr1 = t0.elapsed().as_secs_f64();
    let r1_hits: usize = if prof { r1.iter().map(|v| v.len()).sum() } else { 0 };
    let sets1 = pref_sets_owned(r1);
    let pre = clust(&all, &db.len, &sets1, u16::MAX, p.cluster_mode, MAX_ITERATIONS);
    drop(sets1);
    drop(all);
    let tc1 = t0.elapsed().as_secs_f64();
    log(p, &format!("linclust: pre-clustering {} clusters {:.2}s", pre.len(), tc1));
    let red = reps(&pre);
    let mut in_red = vec![0u8; n];
    for &k in &red {
        in_red[k as usize] = 1;
    }
    let filtered: Vec<Vec<PrefHit>> = crate::util::par_map(red.len(), threads, 512, |_, i| {
        let k = red[i] as usize;
        pref[k].iter().filter(|h| in_red[h.target as usize] != 0).copied().collect()
    });
    drop(pref);
    drop(in_red);
    let tf = t0.elapsed().as_secs_f64();
    let red_res = residues(db, &red);
    let rp2 = RescoreParams { mode: 1, filter_hits: true, cov: p.cov, min_seq_id: p.min_seq_id, ..rp1 };
    let r2 = rescore(db, &red, &filtered, &rp2, red_res, threads);
    let filt_hits: usize = if prof { filtered.iter().map(|v| v.len()).sum() } else { 0 };
    drop(filtered);
    let tr2 = t0.elapsed().as_secs_f64();
    let non_self_p_est: usize = r2
        .iter()
        .enumerate()
        .map(|(i, v)| v.iter().filter(|h| h.target != red[i]).count())
        .sum();
    let (r2_hits, non_self_q): (usize, usize) = if prof {
        (
            r2.iter().map(|v| v.len()).sum(),
            r2.iter().enumerate().filter(|(i, v)| v.iter().any(|h| h.target != red[*i])).count(),
        )
    } else {
        (0, 0)
    };
    let use_gpu_align = match p.device.as_str() {
        "gpu" => {
            if crate::gpu::gpu_available().is_none() {
                panic!(
                    "--device gpu requested but no usable CUDA GPU was found ({})",
                    crate::gpu::gpu_unavailable_reason().unwrap_or_default()
                );
            }
            non_self_p_est > 0 && p.alt_alignment == 0
        }
        "auto" => non_self_p_est >= 80_000 && p.alt_alignment == 0 && crate::gpu::gpu_available().is_some(),
        _ => false,
    };
    let aln = if use_gpu_align {
        match crate::gpu::gpu_align_subset_for_clust(db, &red, &r2, p, red_res as u64, p.similarity_type) {
            Ok(v) => v,
            Err(e) => {
                if p.device == "gpu" {
                    panic!("GPU alignment failed: {e}");
                }
                crate::align::align_subset_for_clust(db, &red, &r2, p, red_res as u64, p.similarity_type)
            }
        }
    } else {
        crate::align::align_subset_for_clust(db, &red, &r2, p, red_res as u64, p.similarity_type)
    };
    drop(r2);
    let taln = t0.elapsed().as_secs_f64();
    let red_len = red.len();
    log(p, &format!("linclust: alignment of {red_len} sequences {:.2}s", taln));
    let sub_lens: Vec<u32> = red.iter().map(|&k| db.len[k as usize]).collect();
    let sets2 = aln_sets_global(aln, p.similarity_type);
    let c2 = clust(&red, &sub_lens, &sets2, aln_empty_score(p.similarity_type), p.cluster_mode, MAX_ITERATIONS);
    drop(sets2);
    drop(sub_lens);
    drop(red);
    let tc2 = t0.elapsed().as_secs_f64();
    if prof {
        eprintln!(
            "  [prof linclust] rescore1={:.3}s (hits={r1_hits}) clust1={:.3}s filter={:.3}s (hits={filt_hits}) rescore2={:.3}s (hits={r2_hits}) align={:.3}s (q_nonself={non_self_q}/{red_len} pairs_nonself={non_self_p_est}) clust2={:.3}s",
            tr1 - tk, tc1 - tr1, tf - tc1, tr2 - tf, taln - tr2, tc2 - taln
        );
    }
    vec![pre, c2]
}

fn residues(db: &SeqDb, keys: &[u32]) -> usize {
    keys.iter().map(|&k| db.len[k as usize] as usize).sum()
}

fn sub_db(db: &SeqDb, keys: &[u32]) -> SeqDb {
    let order: Vec<usize> = keys.iter().map(|&k| k as usize).collect();
    db.permuted(&order)
}

/// Sets for `clust` from prefilter-format results (score = |prefScore|).
#[cfg(test)]
fn pref_sets(res: &[Vec<PrefHit>]) -> Vec<Vec<(u32, u16)>> {
    res.iter().map(|v| v.iter().map(|h| (h.target, pref_score(h.score))).collect()).collect()
}

/// Consuming variant of `pref_sets` that frees each input hit list as it converts.
fn pref_sets_owned(res: Vec<Vec<PrefHit>>) -> Vec<Vec<(u32, u16)>> {
    res.into_iter()
        .map(|v| v.into_iter().map(|h| (h.target, pref_score(h.score))).collect())
        .collect()
}

/// Sets for `clust` from alignment results of a sub-DB (targets local -> keys), freeing each input list as it converts.
fn aln_sets(res: Vec<Vec<AlnRec>>, keys: &[u32], sim_type: u8) -> Vec<Vec<(u32, u16)>> {
    res.into_iter()
        .map(|v| {
            v.into_iter()
                .map(|h| {
                    let s = if sim_type == 1 { h.score as f64 as u16 } else { seq_id_score(h.seq_id) };
                    (keys[h.target as usize], s)
                })
                .collect()
        })
        .collect()
}

fn aln_empty_score(sim_type: u8) -> u16 {
    if sim_type == 1 {
        u16::MAX
    } else {
        1000
    }
}

fn reps(c: &[Cluster]) -> Vec<u32> {
    c.iter().map(|v| v[0]).collect()
}

/// `mergeclusters`: first clustering over all keys of `db`, later ones over its reps.
#[cfg(test)]
fn merge_clusters(n: usize, steps: &[Vec<Cluster>]) -> Clustering {
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n];
    for c in &steps[0] {
        lists[c[0] as usize] = c.clone();
    }
    for step in &steps[1..] {
        for c in step {
            let rep = c[0] as usize;
            for &m in c {
                if m as usize != rep {
                    let mut moved = std::mem::take(&mut lists[m as usize]);
                    lists[rep].append(&mut moved);
                }
            }
        }
    }
    Clustering { clusters: lists.into_iter().filter(|l| !l.is_empty()).collect() }
}

/// Move initial cluster vectors and consume subsequent steps in place without cloning or double-allocating.
fn merge_owned(n: usize, steps: Vec<Vec<Cluster>>) -> Clustering {
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut it = steps.into_iter();
    if let Some(first) = it.next() {
        for c in first {
            let rep = c[0] as usize;
            lists[rep] = c;
        }
    }
    for step in it {
        for c in step {
            let rep = c[0] as usize;
            for m in c {
                if m as usize != rep {
                    let mut moved = std::mem::take(&mut lists[m as usize]);
                    lists[rep].append(&mut moved);
                }
            }
        }
    }
    lists.retain(|l| !l.is_empty());
    Clustering { clusters: lists }
}

#[cfg(test)]
#[test]
fn owned_cascade_keeps_member_order() {
    for steps in [
        vec![vec![vec![3, 0], vec![2, 1]]],
        vec![vec![vec![3, 0], vec![2, 1], vec![4]], vec![vec![4, 2], vec![3]], vec![vec![3, 4]]],
        vec![
            vec![vec![0, 5], vec![1], vec![2, 3], vec![4]],
            vec![vec![2, 0, 4], vec![1]],
        ],
    ] {
        let n = steps[0].iter().map(Vec::len).sum();
        assert_eq!(merge_clusters(n, &steps), merge_owned(n, steps));
    }
}

#[cfg(test)]
#[test]
fn owned_set_converters_match_borrowing_reference() {
    let hits = vec![
        vec![PrefHit { target: 0, score: 100, diag: 0 }, PrefHit { target: 2, score: -42, diag: 3 }],
        vec![],
        vec![PrefHit { target: 2, score: 100, diag: 0 }],
    ];
    assert_eq!(pref_sets(&hits), pref_sets_owned(hits.clone()));

    let aln = vec![
        vec![AlnRec { target: 0, score: 120, seq_id: 1.0 }, AlnRec { target: 1, score: 85, seq_id: 0.913 }],
        vec![AlnRec { target: 1, score: 90, seq_id: 1.0 }],
    ];
    let keys = [10u32, 25u32];
    for sim_type in [0u8, 1u8] {
        let expected_local: Vec<Vec<(u32, u16)>> = aln
            .iter()
            .map(|v| {
                v.iter()
                    .map(|h| {
                        let s = if sim_type == 1 { h.score as f64 as u16 } else { seq_id_score(h.seq_id) };
                        (keys[h.target as usize], s)
                    })
                    .collect()
            })
            .collect();
        let expected_global: Vec<Vec<(u32, u16)>> = aln
            .iter()
            .map(|v| {
                v.iter()
                    .map(|h| {
                        let s = if sim_type == 1 { h.score as f64 as u16 } else { seq_id_score(h.seq_id) };
                        (h.target, s)
                    })
                    .collect()
            })
            .collect();
        assert_eq!(aln_sets(aln.clone(), &keys, sim_type), expected_local);
        assert_eq!(aln_sets_global(aln.clone(), sim_type), expected_global);
    }
}

fn log(p: &Params, msg: &str) {
    if p.verbosity >= 3 {
        eprintln!("{msg}");
    }
}

/// Port of `linclust` (linclust.sh): kmermatcher -> Hamming pre-clustering -> ungapped
/// filter -> gapped alignment of the remaining representatives -> clust -> mergeclusters.
pub fn linclust_with(db: &SeqDb, p: &Params, eng: &Engines) -> Clustering {
    let steps = linclust_steps(db, p, eng);
    merge_owned(db.n(), steps)
}

fn linclust_steps(db: &SeqDb, p: &Params, eng: &Engines) -> Vec<Vec<Cluster>> {
    assert!(!p.mask, "linclust: --mask 1 is not supported in the k-mer matcher (upstream linclust default is --mask 0)");
    assert!(p.alignment_mode != 4, "linclust: ungapped alignment mode (--alignment-mode 4) is not supported");
    let n = db.n();
    let threads = effective_threads(p.threads);
    let prof = crate::util::prof_enabled();
    let t0 = std::time::Instant::now();
    let kp = KmerParams::resolve(p, LINCLUST_ALPH_SIZE, db.total_residues());
    let pref = kmermatcher_device(db, &kp, threads, p.device.as_str());
    let tk = t0.elapsed().as_secs_f64();
    log(p, &format!("linclust: kmermatcher k={} alph={} {:.2}s", kp.kmer_size, kp.alph_size, tk));
    let all: Vec<u32> = (0..n as u32).collect();
    let rp1 = RescoreParams {
        mode: 0,
        filter_hits: false,
        evalue: p.evalue,
        cov: p.cov.max(0.5),
        cov_mode: p.cov_mode,
        min_seq_id: p.min_seq_id.max(0.5),
        seq_id_mode: p.seq_id_mode,
        min_aln_len: p.min_aln_len as i32,
    };
    let r1 = rescore(db, &all, &pref, &rp1, db.total_residues(), threads);
    let tr1 = t0.elapsed().as_secs_f64();
    let r1_hits: usize = if prof { r1.iter().map(|v| v.len()).sum() } else { 0 };
    let sets1 = pref_sets_owned(r1);
    let pre = clust(&all, &db.len, &sets1, u16::MAX, p.cluster_mode, MAX_ITERATIONS);
    drop(sets1);
    drop(all);
    let tc1 = t0.elapsed().as_secs_f64();
    log(p, &format!("linclust: pre-clustering {} clusters {:.2}s", pre.len(), tc1));
    let red = reps(&pre);
    let mut in_red = vec![0u8; n];
    for &k in &red {
        in_red[k as usize] = 1;
    }
    let filtered: Vec<Vec<PrefHit>> = crate::util::par_map(red.len(), threads, 512, |_, i| {
        let k = red[i] as usize;
        pref[k].iter().filter(|h| in_red[h.target as usize] != 0).copied().collect()
    });
    drop(pref);
    drop(in_red);
    let tf = t0.elapsed().as_secs_f64();
    let rp2 = RescoreParams { mode: 1, filter_hits: true, cov: p.cov, min_seq_id: p.min_seq_id, ..rp1 };
    let r2 = rescore(db, &red, &filtered, &rp2, residues(db, &red), threads);
    let filt_hits: usize = if prof { filtered.iter().map(|v| v.len()).sum() } else { 0 };
    drop(filtered);
    let tr2 = t0.elapsed().as_secs_f64();
    let sub = sub_db(db, &red);
    let mut local = vec![u32::MAX; n];
    for (i, &k) in red.iter().enumerate() {
        local[k as usize] = i as u32;
    }
    let r2_hits: usize = if prof { r2.iter().map(|v| v.len()).sum() } else { 0 };
    let pref_local: Vec<Vec<PrefHit>> = r2
        .into_iter()
        .map(|v| v.into_iter().map(|h| PrefHit { target: local[h.target as usize], ..h }).collect())
        .collect();
    drop(local);
    let tsub = t0.elapsed().as_secs_f64();
    let (non_self_q, non_self_p): (usize, usize) = if prof {
        (
            pref_local.iter().enumerate().filter(|(qi, v)| v.iter().any(|h| h.target as usize != *qi)).count(),
            pref_local.iter().enumerate().map(|(qi, v)| v.iter().filter(|h| h.target as usize != qi).count()).sum(),
        )
    } else {
        (0, 0)
    };
    let aln = (eng.align)(&sub, &pref_local, p);
    drop(pref_local);
    drop(sub);
    let taln = t0.elapsed().as_secs_f64();
    let red_len = red.len();
    log(p, &format!("linclust: alignment of {red_len} sequences {:.2}s", taln));
    let sub_lens: Vec<u32> = red.iter().map(|&k| db.len[k as usize]).collect();
    let sets2 = aln_sets(aln, &red, p.similarity_type);
    let c2 = clust(&red, &sub_lens, &sets2, aln_empty_score(p.similarity_type), p.cluster_mode, MAX_ITERATIONS);
    drop(sets2);
    drop(sub_lens);
    drop(red);
    let tc2 = t0.elapsed().as_secs_f64();
    if prof {
        eprintln!(
            "  [prof linclust] rescore1={:.3}s (hits={r1_hits}) clust1={:.3}s filter={:.3}s (hits={filt_hits}) rescore2={:.3}s (hits={r2_hits}) sub_db={:.3}s align={:.3}s (q_nonself={non_self_q}/{red_len} pairs_nonself={non_self_p}) clust2={:.3}s",
            tr1 - tk, tc1 - tr1, tf - tc1, tr2 - tf, tsub - tr2, taln - tsub, tc2 - taln
        );
    }
    vec![pre, c2]
}

/// Port of the cascaded `cluster` workflow (cascaded_clustering.sh without --cluster-reassign).
/// `p` must be resolved (see `cluster_automagic`): `p.sensitivity` is the target sensitivity.
pub fn cascaded_cluster_with(db: &SeqDb, p: &Params, eng: &Engines) -> Clustering {
    assert!(!p.cluster_reassign, "cluster: --cluster-reassign is not supported");
    assert!(!p.single_step_clustering, "cluster: --single-step-clustering is not supported");
    assert!(p.cluster_steps >= 1, "cluster: --cluster-steps must be >= 1");
    let n = db.n();
    let t0 = std::time::Instant::now();
    // linclust redundancy step: linclust gets the workflow parameters with k = 0, alph 13, mask 0
    let lp = Params { kmer_size: 0, mask: false, ..p.clone() };
    let lin = linclust(db, &lp);
    let mut steps: Vec<Vec<Cluster>> = vec![lin.clusters];
    let mut input = reps(&steps[0]);
    let target = p.sensitivity;
    let nsteps = p.cluster_steps;
    let step_size = (target - 1.0) / (nsteps as f32 - 1.0);
    let prof = crate::util::prof_enabled();
    for step in 0..nsteps {
        let ts0 = std::time::Instant::now();
        let sub = sub_db(db, &input);
        let ts1 = ts0.elapsed().as_secs_f64();
        let mut sp = p.clone();
        let opts;
        if step == 0 {
            sp.sensitivity = if nsteps - 1 == 0 { target } else { 1.0 };
            sp.min_ungapped_score = 0;
            sp.comp_bias_corr = false;
            opts = PrefStep { diag_score: false };
        } else {
            sp.sensitivity = (1.0f64 + (step_size * step as f32) as f64) as f32;
            sp.comp_bias_corr = true;
            opts = PrefStep { diag_score: true };
        }
        let pref = (eng.prefilter)(&sub, &sp, opts);
        let ts2 = ts0.elapsed().as_secs_f64();
        let aln = (eng.align)(&sub, &pref, &sp);
        let phits: usize = if prof { pref.iter().map(|v| v.len()).sum() } else { 0 };
        drop(pref);
        drop(sub);
        let ts3 = ts0.elapsed().as_secs_f64();
        let lens: Vec<u32> = input.iter().map(|&k| db.len[k as usize]).collect();
        let ahits: usize = if prof { aln.iter().map(|v| v.len()).sum() } else { 0 };
        let sets = aln_sets(aln, &input, p.similarity_type);
        let c = clust(&input, &lens, &sets, aln_empty_score(p.similarity_type), p.cluster_mode, MAX_ITERATIONS);
        drop(sets);
        drop(lens);
        let ts4 = ts0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "  [prof clu step {step}] sub={:.3}s pref={:.3}s (hits={phits}) aln={:.3}s (hits={ahits}) clust={:.3}s",
                ts1, ts2 - ts1, ts3 - ts2, ts4 - ts3
            );
        }
        log(p, &format!("cluster: step {step} -s {} {} -> {} clusters {:.2}s", sp.sensitivity, input.len(), c.len(), t0.elapsed().as_secs_f64()));
        input = reps(&c);
        steps.push(c);
    }
    merge_owned(n, steps)
}

/// Write `<prefix>_cluster.tsv`, `<prefix>_rep_seq.fasta`, `<prefix>_all_seqs.fasta` as
/// easycluster.sh does (cluster order = representative key order, i.e. upstream with 1 thread).
/// Writes all three files concurrently with large buffered I/O and zero `fmt` overhead.
pub fn write_easy_outputs(db: &SeqDb, c: &Clustering, prefix: &str) -> std::io::Result<()> {
    use std::io::Write;
    let p_tsv = format!("{prefix}_cluster.tsv");
    let p_rep = format!("{prefix}_rep_seq.fasta");
    let p_all = format!("{prefix}_all_seqs.fasta");
    let (r1, r2, r3) = std::thread::scope(|s| {
        let h_tsv = s.spawn(|| -> std::io::Result<()> {
            let mut w = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&p_tsv)?);
            for cl in &c.clusters {
                let rid = db.id_bytes(cl[0] as usize);
                for &m in cl {
                    w.write_all(rid)?;
                    w.write_all(b"\t")?;
                    w.write_all(db.id_bytes(m as usize))?;
                    w.write_all(b"\n")?;
                }
            }
            w.flush()
        });
        let h_rep = s.spawn(|| -> std::io::Result<()> {
            let mut w = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&p_rep)?);
            for cl in &c.clusters {
                let r = cl[0] as usize;
                w.write_all(b">")?;
                w.write_all(db.header_bytes(r))?;
                w.write_all(b" \n")?;
                w.write_all(db.raw_seq(r))?;
                w.write_all(b"\n")?;
            }
            w.flush()
        });
        let h_all = s.spawn(|| -> std::io::Result<()> {
            let mut w = std::io::BufWriter::with_capacity(4 << 20, std::fs::File::create(&p_all)?);
            for cl in &c.clusters {
                let r = cl[0] as usize;
                w.write_all(b">")?;
                w.write_all(db.id_bytes(r))?;
                w.write_all(b"\n")?;
                for &m in cl {
                    let m = m as usize;
                    w.write_all(b">")?;
                    w.write_all(db.header_bytes(m))?;
                    w.write_all(b"\n")?;
                    w.write_all(db.raw_seq(m))?;
                    w.write_all(b"\n")?;
                }
            }
            w.flush()
        });
        (h_tsv.join().unwrap(), h_rep.join().unwrap(), h_all.join().unwrap())
    });
    r1?;
    r2?;
    r3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auto(seq_id: f32, cov_mode: u8, set: &[&str]) -> Params {
        let mut p = Params { min_seq_id: seq_id, cov_mode, ..easy_cluster_params() };
        let set: Vec<String> = set.iter().map(|s| s.to_string()).collect();
        cluster_automagic(&mut p, &ClusterAutoSet::from_options(&set));
        p
    }

    #[test]
    fn automagic_matches_upstream_float_thresholds() {
        // values printed by upstream "Set cluster sensitivity to -s ..."
        assert_eq!((auto(0.0, 0, &[]).sensitivity, auto(0.0, 0, &[]).cluster_steps), (6.0, 3));
        assert_eq!(auto(0.3, 0, &[]).sensitivity, 5.0);
        assert_eq!(auto(0.5, 0, &[]).sensitivity, 3.0);
        let p8 = auto(0.8, 0, &[]);
        assert_eq!((p8.sensitivity, p8.cluster_steps), (1.0, 1));
        let p7 = auto(0.7, 0, &[]);
        assert!(p7.comp_bias_corr && p7.min_ungapped_score == 15);
        let p9 = auto(0.9, 0, &[]);
        assert!(!p9.comp_bias_corr && p9.min_ungapped_score == 60);
        assert_eq!(auto(0.3, 2, &[]).cluster_mode, 3);
        let user = auto(0.3, 2, &["-s", "--cluster-mode"]);
        assert_eq!((user.sensitivity, user.cluster_mode), (4.0, 0));
    }

    #[test]
    fn linclust_cluster_mode_follows_cov_mode() {
        for (cov_mode, want) in [(0, 0), (1, 3), (2, 3), (3, 0)] {
            let mut p = Params { cov_mode, ..easy_linclust_params() };
            linclust_automagic(&mut p, false);
            assert_eq!(p.cluster_mode, want);
        }
        let mut p = Params { cov_mode: 2, cluster_mode: 1, ..easy_linclust_params() };
        linclust_automagic(&mut p, true);
        assert_eq!(p.cluster_mode, 1);
    }
}

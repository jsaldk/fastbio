//! clustalo-fast: native reimplementation of the Clustal Omega 1.2.4 alignment pipeline
//! (k-tuple distances, mBed + bisecting k-means guide tree, UPGMA, HHalign MAC profile-profile
//! progressive alignment) producing the same alignments as the reference implementation.

pub mod align;
pub mod ftw;
pub mod gonnet;
pub mod gpu;
pub mod guide;
pub mod hhmath;
pub mod hmm;
pub mod kmeans;
pub mod ktuple;
pub mod rng;
pub mod seqio;
pub mod simd;
pub mod tree;

use guide::{build_guide_tree, DistCtx};
use ktuple::{KSeq, PROTEIN_PARAM};
use seqio::{is_gap, Record, SeqType};
use tree::Tree;

static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[inline(always)]
pub fn profile_enabled() -> bool {
    *PROFILE.get_or_init(|| std::env::var_os("CLUSTALO_FAST_PROFILE").is_some())
}

/// Stage timing to stderr when CLUSTALO_FAST_PROFILE is set.
pub fn prof(label: &str, t: std::time::Instant) {
    if profile_enabled() {
        eprintln!(
            "[profile] {:<32} {:9.3} s",
            label,
            t.elapsed().as_secs_f64()
        );
    }
}

/// Accumulated CPU-time counters (nanoseconds) for profiling hot stages across threads.
pub mod pacc {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static HMM: AtomicU64 = AtomicU64::new(0);
    pub static FWD: AtomicU64 = AtomicU64::new(0);
    pub static BWD: AtomicU64 = AtomicU64::new(0);
    pub static MAC: AtomicU64 = AtomicU64::new(0);
    pub static ASM: AtomicU64 = AtomicU64::new(0);
    pub static FILT: AtomicU64 = AtomicU64::new(0);
    pub static K1: AtomicU64 = AtomicU64::new(0);
    pub static K2: AtomicU64 = AtomicU64::new(0);
    pub static K3: AtomicU64 = AtomicU64::new(0);
    pub static T1: AtomicU64 = AtomicU64::new(0);
    pub static T2: AtomicU64 = AtomicU64::new(0);
    pub static T3: AtomicU64 = AtomicU64::new(0);
    pub static T4: AtomicU64 = AtomicU64::new(0);
    pub static FTM: AtomicU64 = AtomicU64::new(0);
    pub static FTID: AtomicU64 = AtomicU64::new(0);
    #[inline(always)]
    pub fn now() -> Option<std::time::Instant> {
        if super::profile_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        }
    }
    #[inline(always)]
    pub fn add(c: &AtomicU64, t: Option<std::time::Instant>) {
        if let Some(t) = t {
            c.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    pub fn report() {
        if !super::profile_enabled() {
            return;
        }
        let o = Ordering::Relaxed;
        super::prof_val("kt pairs", crate::ktuple::PAIRS.load(o) as f64);
        super::prof_val("kt rows", crate::ktuple::ROWS.load(o) as f64);
        super::prof_val("kt scan", crate::ktuple::SCAN.load(o) as f64);
        super::prof_val("kt hits", crate::ktuple::HITS.load(o) as f64);
        super::prof_val("ft tasks (count)", crate::ftw::TASKS.load(o) as f64);
        super::prof_val("ft work m*nv (G)", crate::ftw::WORK.load(o) as f64 * 1e-9);
        super::prof_val("ft work m*l (G)", crate::ftw::WORKL.load(o) as f64 * 1e-9);
        for (n, c) in [
            ("hmm build", &HMM),
            ("forward", &FWD),
            ("backward", &BWD),
            ("mac+bt", &MAC),
            ("assemble", &ASM),
            ("  filter2", &FILT),
            ("  ft m-state", &FTM),
            ("  ft i+d-state", &FTID),
            ("  kt diag count", &K1),
            ("  kt sort+slopes", &K2),
            ("  kt fragments", &K3),
            ("    task setup", &T1),
            ("    task gather", &T2),
            ("    task weights", &T3),
            ("    task neff", &T4),
        ] {
            super::prof_val(
                &format!("cpu {}", n),
                c.load(Ordering::Relaxed) as f64 * 1e-9,
            );
        }
    }
}

pub fn prof_val(label: &str, v: f64) {
    if profile_enabled() {
        eprintln!("[profile] {:<32} {:9.3} s", label, v);
    }
}

pub struct Options {
    pub dealign: bool,
    pub use_mbed: bool,
    pub cluster_size: usize,
    pub verbose: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            dealign: false,
            use_mbed: true,
            cluster_size: 100,
            verbose: 0,
        }
    }
}

pub struct AlignResult {
    pub rows: Vec<Vec<u8>>,
    pub tree: Tree,
}

/// Align unaligned protein sequences. Returns rows in input order.
pub fn align(
    recs: &[Record],
    opts: &Options,
    gpu: Option<&gpu::GpuCtx>,
) -> Result<AlignResult, String> {
    let n = recs.len();
    if n <= 1 {
        return Err(format!(
            "input contains {} sequence{}, nothing to align",
            n,
            if n == 1 { "" } else { "s" }
        ));
    }
    for r in recs {
        if r.seq.is_empty() {
            return Err(format!("Sequence '{}' has 0 residues", r.name));
        }
    }
    match seqio::seqtype(&recs[0].seq) {
        SeqType::Protein => {}
        SeqType::Unknown => return Err("Couldn't guess sequence type from first sequence".into()),
        t => {
            return Err(format!(
                "sequence type {:?} is not supported by clustalo-fast (protein only)",
                t
            ))
        }
    }
    if !opts.dealign {
        let same_len = recs.iter().all(|r| r.seq.len() == recs[0].seq.len());
        let any_gap = recs.iter().any(|r| r.seq.iter().any(|&c| is_gap(c)));
        if same_len && any_gap {
            return Err(
                "input sequences are aligned; aligned-input mode (HMM background from the input \
                        alignment) is not implemented, re-run with --dealign"
                    .into(),
            );
        }
    }
    let mut work: Vec<Vec<u8>> = recs
        .iter()
        .map(|r| {
            let mut s = if opts.dealign {
                r.seq.iter().copied().filter(|&c| !is_gap(c)).collect()
            } else {
                r.seq.clone()
            };
            seqio::convert_unknown(&mut s);
            s
        })
        .collect();
    let t0 = std::time::Instant::now();
    let kseqs: Vec<KSeq> = work
        .iter()
        .map(|s| KSeq::new(s, false, &PROTEIN_PARAM))
        .collect();
    let ctx = DistCtx {
        seqs: &kseqs,
        param: PROTEIN_PARAM,
        gpu,
    };
    let use_mbed = opts.use_mbed && n > opts.cluster_size;
    let tree = build_guide_tree(&ctx, n, opts.cluster_size, use_mbed);
    drop(kseqs);
    if opts.verbose > 0 {
        eprintln!(
            "Guide tree ({}) computed in {:.3} s",
            if use_mbed { "mBed" } else { "full" },
            t0.elapsed().as_secs_f64()
        );
    }
    let t1 = std::time::Instant::now();
    for s in work.iter_mut() {
        seqio::sanitise(s);
    }
    let mut rows = align::progressive(work, &tree);
    for (r, rec) in rows.iter_mut().zip(recs) {
        seqio::restore_original(r, &rec.seq);
    }
    pacc::report();
    if opts.verbose > 0 {
        eprintln!(
            "Progressive alignment computed in {:.3} s",
            t1.elapsed().as_secs_f64()
        );
    }
    Ok(AlignResult { rows, tree })
}

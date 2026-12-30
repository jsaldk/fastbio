//! Core data structures, a 1:1 mapping of the FastTree 2.1.8 C structs
//! (double-precision build, `-DUSE_DOUBLE`).
//!
//! Conventions used throughout the port:
//! * C `numeric_t` == `f64` (upstream reference binaries are USE_DOUBLE builds).
//! * Node indices stay `i32` with `-1` meaning "none", exactly like the C code.
//! * `profile_t *` == [`ProfileRef`] (`Arc<Profile>`), `NULL` == `None`.
//! * An empty `Vec` stands in for a C `NULL` array pointer inside [`Profile`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_PROFILE_ID_BLOCK: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LOCAL_ID_CUR: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static LOCAL_ID_END: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Strictly unique non-zero monotonic profile/generation ID (amortized 1 atomic / 4096 IDs).
#[inline]
pub fn next_profile_id() -> u64 {
    LOCAL_ID_CUR.with(|cur| {
        let v = cur.get();
        let end = LOCAL_ID_END.with(|e| e.get());
        if v < end {
            cur.set(v + 1);
            v
        } else {
            let base = NEXT_PROFILE_ID_BLOCK.fetch_add(4096, Ordering::Relaxed);
            cur.set(base + 1);
            LOCAL_ID_END.with(|e| e.set(base + 4096));
            base
        }
    })
}

pub const MAXCODES: usize = 20;
pub const NOCODE: u8 = 127;
/// Sequence lines may be longer, but FASTA header lines must fit (C BUFFER_SIZE).
pub const BUFFER_SIZE: usize = 5000;

/* Maximum likelihood constants (USE_DOUBLE values) */
pub const LK_UNDERFLOW: f64 = 1.0e-4;
pub const LK_UNDERFLOW_INV: f64 = 1.0e4;
pub const LOG_LK_UNDERFLOW: f64 = 9.21034037197618;
pub const LOG2: f64 = 0.693147180559945;
pub const ML_MIN_BRANCH_LENGTH_TOLERANCE: f64 = 1.0e-9;
pub const ML_FTOL_BRANCH_LENGTH: f64 = 0.001;
pub const ML_MIN_BRANCH_LENGTH: f64 = 5.0e-9;
pub const ML_MIN_REL_BRANCH_LENGTH: f64 = 2.5e-9;
pub const F_POST_TOTAL_TOLERANCE: f64 = 1.0e-20;
pub const N_DEFAULT_RATE_CATS: i32 = 20;

pub const INLINE_MASK_WORDS: usize = 24;

/// 64-bit position bitmask: inline for alignments <= 1536 columns (zero heap
/// allocs in hot quartet/posterior paths), heap-backed for wider alignments.
#[derive(Clone, Debug)]
pub enum MaskBits {
    Inline { len: u16, data: [u64; INLINE_MASK_WORDS] },
    Heap(Vec<u64>),
}

impl Default for MaskBits {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl MaskBits {
    #[inline]
    pub const fn empty() -> Self {
        MaskBits::Inline { len: 0, data: [0u64; INLINE_MASK_WORDS] }
    }

    #[inline]
    pub fn zeroed(nw: usize) -> Self {
        if nw <= INLINE_MASK_WORDS {
            MaskBits::Inline { len: nw as u16, data: [0u64; INLINE_MASK_WORDS] }
        } else {
            MaskBits::Heap(vec![0u64; nw])
        }
    }

    #[inline]
    pub fn all_ones(n_pos: usize) -> Self {
        let nw = Profile::mask_words(n_pos);
        let mut m = if nw <= INLINE_MASK_WORDS {
            MaskBits::Inline { len: nw as u16, data: [!0u64; INLINE_MASK_WORDS] }
        } else {
            MaskBits::Heap(vec![!0u64; nw])
        };
        let rem = n_pos & 63;
        if rem != 0 && nw > 0 {
            m[nw - 1] = (1u64 << rem) - 1;
        }
        m
    }
}

impl std::ops::Deref for MaskBits {
    type Target = [u64];
    #[inline(always)]
    fn deref(&self) -> &[u64] {
        match self {
            MaskBits::Inline { len, data } => &data[..*len as usize],
            MaskBits::Heap(v) => v.as_slice(),
        }
    }
}

impl std::ops::DerefMut for MaskBits {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u64] {
        match self {
            MaskBits::Inline { len, data } => &mut data[..*len as usize],
            MaskBits::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// For each position: weight (% non-gapped) and a frequency vector (eigenspace
/// if a matrix is used). `codes[pos] != NOCODE` means a simple position.
/// `vectors` holds `n_codes` values for each position with `weight>0 && code==NOCODE`
/// (empty == C NULL). `code_dist` is `n_pos*n_codes` (empty == NULL).
/// `n_on`/`n_off` are per-constraint counts (empty if no constraints).
#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub weights: Vec<f64>,
    pub codes: Vec<u8>,
    pub vectors: Vec<f64>,
    pub n_vectors: i32,
    pub code_dist: Vec<f64>,
    pub n_on: Vec<i32>,
    pub n_off: Vec<i32>,
    /// Bit i = 1 iff !(weights[i] == 0.0 && codes[i] == NOCODE). Tail bits >= n_pos are 0.
    pub active_mask: MaskBits,
    /// Bit i = 1 iff weights[i] > 0.0 && codes[i] == NOCODE. Tail bits >= n_pos are 0.
    pub vec_mask: MaskBits,
    /// True when every byte of `codes` is guaranteed to equal `NOCODE` (skips refill on reuse).
    pub(crate) codes_all_nocode: bool,
    /// Unique profile identity for provenance memoization in ME-NNI / SPR / ML-NNI.
    pub(crate) id: u64,
    /// Provenance when created by `average_profile(p1, p2, bw)`: `(p1.id, p2.id, bw.to_bits())`.
    pub(crate) avg_src: Option<(u64, u64, u64)>,
    /// Provenance when created by exact `posterior_profile`: `(p1.id, p2.id, l1_bits, l2_bits, sig)`.
    pub(crate) post_src: Option<(u64, u64, u64, u64, u64)>,
}

struct RecycledProfileBufs {
    weights: Vec<f64>,
    codes: Vec<u8>,
    vectors: Vec<f64>,
    all_nocode: bool,
}

const MAX_RECYCLE_SLOTS: usize = 4;
const MAX_RECYCLE_ELEMS: usize = 1 << 20;

thread_local! {
    static PROFILE_POOL: std::cell::RefCell<Vec<RecycledProfileBufs>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Drop for Profile {
    fn drop(&mut self) {
        if self.weights.capacity() == 0
            || self.weights.capacity() > MAX_RECYCLE_ELEMS
            || self.vectors.capacity() > MAX_RECYCLE_ELEMS
        {
            return;
        }
        let _ = PROFILE_POOL.try_with(|cell| {
            if let Ok(mut pool) = cell.try_borrow_mut() {
                if pool.len() < MAX_RECYCLE_SLOTS {
                    pool.push(RecycledProfileBufs {
                        weights: std::mem::take(&mut self.weights),
                        codes: std::mem::take(&mut self.codes),
                        vectors: std::mem::take(&mut self.vectors),
                        all_nocode: self.codes_all_nocode,
                    });
                }
            }
        });
    }
}

impl Profile {
    /// Take recycled `(weights, codes, vectors)` buffers from the calling thread's
    /// pool, initializing `weights` to `init_w`, `codes` to all `NOCODE`, and
    /// `vectors` to length `vec_len` (uninitialized elements overwritten by kernel).
    pub(crate) fn take_recycled_bufs(np: usize, vec_len: usize, init_w: f64) -> (Vec<f64>, Vec<u8>, Vec<f64>) {
        let max_vcap = vec_len.saturating_add(vec_len >> 3).saturating_add(160);
        let popped = PROFILE_POOL.with(|cell| {
            let mut pool = cell.borrow_mut();
            if pool.is_empty() {
                return None;
            }
            let mut best_fit: Option<(usize, usize)> = None;
            let mut any_np: Option<usize> = None;
            for (idx, b) in pool.iter().enumerate() {
                if b.weights.capacity() >= np
                    && b.weights.capacity() <= np + 64
                    && b.codes.capacity() >= np
                    && b.codes.capacity() <= np + 64
                {
                    if any_np.is_none() {
                        any_np = Some(idx);
                    }
                    let vc = b.vectors.capacity();
                    if vc >= vec_len && vc <= max_vcap {
                        if best_fit.map_or(true, |(_, cap)| vc < cap) {
                            best_fit = Some((idx, vc));
                        }
                    }
                }
            }
            best_fit.map(|(i, _)| i).or(any_np).map(|i| pool.swap_remove(i))
        });
        if let Some(mut b) = popped {
            b.weights.clear();
            b.weights.resize(np, init_w);
            if !(b.all_nocode && b.codes.len() == np) {
                b.codes.clear();
                b.codes.resize(np, NOCODE);
            }
            let vc = b.vectors.capacity();
            let vectors = if vec_len == 0 {
                Vec::new()
            } else if vc >= vec_len && vc <= max_vcap {
                b.vectors.clear();
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { b.vectors.set_len(vec_len) };
                b.vectors
            } else {
                let mut v = Vec::with_capacity(vec_len);
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { v.set_len(vec_len) };
                v
            };
            (b.weights, b.codes, vectors)
        } else {
            let mut v = Vec::with_capacity(vec_len);
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { v.set_len(vec_len) };
            (vec![init_w; np], vec![NOCODE; np], v)
        }
    }

    /// Take recycled `(weights, codes, candidate_vectors)` when `vec_len` is not yet known.
    pub(crate) fn take_recycled_wc(np: usize) -> (Vec<f64>, Vec<u8>, Vec<f64>) {
        let popped = PROFILE_POOL.with(|cell| {
            let mut pool = cell.borrow_mut();
            let pos = pool.iter().position(|b| {
                b.weights.capacity() >= np
                    && b.weights.capacity() <= np + 64
                    && b.codes.capacity() >= np
                    && b.codes.capacity() <= np + 64
            });
            pos.map(|i| pool.swap_remove(i))
        });
        if let Some(mut b) = popped {
            b.weights.clear();
            b.weights.resize(np, 0.0);
            if !(b.all_nocode && b.codes.len() == np) {
                b.codes.clear();
                b.codes.resize(np, NOCODE);
            }
            (b.weights, b.codes, b.vectors)
        } else {
            (vec![0.0; np], vec![NOCODE; np], Vec::new())
        }
    }

    /// Fit a candidate recycled vector buffer to exact `vec_len` (uninit, written by kernel).
    #[inline]
    pub(crate) fn fit_recycled_vec(mut v: Vec<f64>, vec_len: usize) -> Vec<f64> {
        if vec_len == 0 {
            return Vec::new();
        }
        let max_vcap = vec_len.saturating_add(vec_len >> 3).saturating_add(160);
        if v.capacity() >= vec_len && v.capacity() <= max_vcap {
            v.clear();
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { v.set_len(vec_len) };
            v
        } else {
            let mut fresh = Vec::with_capacity(vec_len);
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { fresh.set_len(vec_len) };
            fresh
        }
    }

    #[inline]
    pub fn mask_words(n_pos: usize) -> usize {
        (n_pos + 63) >> 6
    }

    pub fn fill_all_ones_masks(&mut self, n_pos: usize) {
        let m = MaskBits::all_ones(n_pos);
        self.vec_mask = m.clone();
        self.active_mask = m;
    }

    pub fn rebuild_masks(&mut self) {
        let n = self.weights.len();
        let nw = Self::mask_words(n);
        let mut active = MaskBits::zeroed(nw);
        let mut vecm = MaskBits::zeroed(nw);
        for w in 0..nw {
            let start = w << 6;
            let end = (start + 64).min(n);
            let mut am = 0u64;
            let mut vm = 0u64;
            for i in start..end {
                let wt = self.weights[i];
                let c = self.codes[i];
                let bit = 1u64 << (i - start);
                if !(wt == 0.0 && c == NOCODE) {
                    am |= bit;
                }
                if wt > 0.0 && c == NOCODE {
                    vm |= bit;
                }
            }
            active[w] = am;
            vecm[w] = vm;
        }
        self.active_mask = active;
        self.vec_mask = vecm;
    }
}

pub type ProfileRef = Arc<Profile>;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BestHit {
    pub i: i32,
    pub j: i32,
    pub weight: f64,
    pub dist: f64,
    pub criterion: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Children {
    pub n_child: i32,
    pub child: [i32; 3],
}

#[derive(Clone, Debug)]
pub struct DistanceMatrix {
    pub distances: [[f64; MAXCODES]; MAXCODES],
    pub eigeninv: [[f64; MAXCODES]; MAXCODES],
    pub eigenval: [f64; MAXCODES],
    pub eigentot: [f64; MAXCODES],
    pub code_freq: [[f64; MAXCODES]; MAXCODES],
    pub gap_freq: [f64; MAXCODES],
}

impl Default for DistanceMatrix {
    fn default() -> Self {
        DistanceMatrix {
            distances: [[0.0; MAXCODES]; MAXCODES],
            eigeninv: [[0.0; MAXCODES]; MAXCODES],
            eigenval: [0.0; MAXCODES],
            eigentot: [0.0; MAXCODES],
            code_freq: [[0.0; MAXCODES]; MAXCODES],
            gap_freq: [0.0; MAXCODES],
        }
    }
}

/// See the long comment above `transition_matrix_t` in FastTree.c.
#[derive(Clone, Debug)]
pub struct TransMat {
    pub stat: [f64; MAXCODES],
    pub statinv: [f64; MAXCODES],
    /// `[NOCODE+1][MAXCODES]`; row NOCODE is the gap entry.
    pub code_freq: [[f64; MAXCODES]; NOCODE as usize + 1],
    pub eigeninv: [[f64; MAXCODES]; MAXCODES],
    pub eigeninv_t: [[f64; MAXCODES]; MAXCODES],
    pub eigenval: [f64; MAXCODES],
    pub near_p: [[f64; MAXCODES]; MAXCODES],
    pub near_freq: [[f64; MAXCODES]; MAXCODES],
}

impl Default for TransMat {
    fn default() -> Self {
        TransMat {
            stat: [0.0; MAXCODES],
            statinv: [0.0; MAXCODES],
            code_freq: [[0.0; MAXCODES]; NOCODE as usize + 1],
            eigeninv: [[0.0; MAXCODES]; MAXCODES],
            eigeninv_t: [[0.0; MAXCODES]; MAXCODES],
            eigenval: [0.0; MAXCODES],
            near_p: [[0.0; MAXCODES]; MAXCODES],
            near_freq: [[0.0; MAXCODES]; MAXCODES],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Rates {
    pub n_rate_categories: i32,
    pub rates: Vec<f64>,
    pub ratecat: Vec<u32>,
    pub(crate) gen: u64,
}

/// `NJ_t`. (`seqs` is not stored: upstream only reads it inside InitNJ.)
#[derive(Clone, Debug, Default)]
pub struct Nj {
    pub n_seq: i32,
    pub n_pos: i32,
    pub distance_matrix: Option<DistanceMatrix>,
    pub transmat: Option<Box<TransMat>>,
    pub n_constraints: i32,
    /// Indexed by unique sequence; `None` == C NULL string. Empty Vec if no constraints.
    pub constraint_seqs: Vec<Option<Vec<u8>>>,

    pub maxnode: i32,
    pub maxnodes: i32,
    pub profiles: Vec<Option<ProfileRef>>,
    pub diameter: Vec<f64>,
    pub var_diameter: Vec<f64>,
    pub selfdist: Vec<f64>,
    pub selfweight: Vec<f64>,

    pub outprofile: Option<Box<Profile>>,
    pub totdiam: f64,

    pub out_distances: Vec<f64>,
    pub n_out_dist_active: Vec<i32>,

    pub root: i32,
    /// Empty Vec == C `NJ->parent == NULL` (only during InitNJ).
    pub parent: Vec<i32>,
    pub child: Vec<Children>,
    pub branchlength: Vec<f64>,
    pub support: Vec<f64>,

    pub rates: Rates,
}

impl Nj {
    #[inline]
    pub fn prof(&self, node: i32) -> &Profile {
        self.profiles[node as usize].as_deref().expect("missing profile")
    }
}

/// Upstream `nni_t`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Nni {
    ABvsCD = 0,
    ACvsBD = 1,
    ADvsBC = 2,
}

/// `quartet_pair_t`
pub const Q_AB: usize = 0;
pub const Q_AC: usize = 1;
pub const Q_AD: usize = 2;
pub const Q_BC: usize = 3;
pub const Q_BD: usize = 4;
pub const Q_CD: usize = 5;

/// `quartet_length_t`
pub const LEN_A: usize = 0;
pub const LEN_B: usize = 1;
pub const LEN_C: usize = 2;
pub const LEN_D: usize = 3;
pub const LEN_I: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct SprStep {
    pub nodes: [i32; 2],
    pub delta_length: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hit {
    pub j: i32,
    pub dist: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TopHitsList {
    pub n_hits: i32,
    /// Empty == C NULL
    pub hits: Vec<Hit>,
    pub hit_source: i32,
    pub age: i32,
}

#[derive(Clone, Debug, Default)]
pub struct TopHits {
    pub m: i32,
    pub q: i32,
    pub maxnodes: i32,
    pub top_hits_lists: Vec<TopHitsList>,
    pub visible: Vec<Hit>,
    pub n_top_visible: i32,
    pub topvisible: Vec<i32>,
    pub topvisible_age: i32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NniStats {
    pub age: i32,
    pub subtree_age: i32,
    pub delta: f64,
    pub support: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SplitCount {
    pub n_bad_splits: i32,
    pub n_constraint_violations: i32,
    pub n_bad_both: i32,
    pub n_splits: i32,
    pub d_worst_delta_unconstrained: f64,
    pub d_worst_delta_constrained: f64,
}

/// `siteratelk_t`
#[derive(Clone, Debug, Default)]
pub struct SiteRateLk<'a> {
    pub mult: f64,
    pub alpha: f64,
    pub n_pos: i32,
    pub n_rate_cats: i32,
    pub rates: &'a [f64],
    pub site_loglk: &'a [f64],
}

/// `alignment_t`; names/seqs are raw bytes (no trailing NUL).
#[derive(Clone, Debug, Default)]
pub struct Alignment {
    pub n_pos: i32,
    pub n_seq: i32,
    pub names: Vec<Vec<u8>>,
    pub seqs: Vec<Vec<u8>>,
}

/// `uniquify_t`; `unique_seq[iUnique]` is an index into `Alignment::seqs`.
#[derive(Clone, Debug, Default)]
pub struct Uniquify {
    pub n_seq: i32,
    pub n_unique: i32,
    pub unique_first: Vec<i32>,
    pub aln_next: Vec<i32>,
    pub aln_to_uniq: Vec<i32>,
    pub unique_seq: Vec<usize>,
}

/// `upProfiles` array (indexed by node, `None` == NULL)
pub type UpProfiles = Vec<Option<ProfileRef>>;
/// `traversal_t`
pub type Traversal = Vec<bool>;

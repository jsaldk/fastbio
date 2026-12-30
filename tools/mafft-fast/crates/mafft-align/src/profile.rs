/// Profile-to-profile (group-to-group) alignment.
///
/// Ports the C `MSalignmm()` from MSalignmm.c.
///
/// Aligns two groups of sequences by computing position-specific frequency
/// matrices (profiles) and running affine-gap DP on the profile scores.

use mafft_types::fp::fmadd;
use std::cell::RefCell;

use crate::dp::{AlignOp, Alignment, GapModel};

// §C.2 path-(1) allocation arena: amortise the two big 2D DP matrices
// (`h` and `ijp`) across calls to `profile_align_imp_with_boundary`.
// Per `PROFILING.md`, ~9% of FFT-NS-i `--maxiterate 50` runtime is in
// `Vec` allocator churn inside the profile DP; pooling `h` (n×m f64,
// typically ~3 MB) and `ijp` (n×m i32, ~1.5 MB) is the cheapest lever
// because the per-cell DP body never reads stale data — every read
// cell is written by either the boundary init (line 631-632) or the
// DP body before any traceback read.
//
// Thread-local so rayon workers don't contend; each worker gets its
// own pool. Growth-only resize (matches C `A__align`'s `static TLS`
// buffer amortisation — see `MAFFT_UPSTREAM_REPORT.md` for the
// downstream effect on tied-cell traceback). RefCell because the DP
// body needs `&mut` to the rows.
/// Per-thread scratch buffers reused across `profile_align_imp_multimtx`
/// calls. Mirrors C `A__align`'s `static TLS` strategy — every field is
/// either fully overwritten before read on each call, or explicitly
/// reset by the function before use, so cross-call data carried in the
/// buffer never leaks into the alignment.
///
/// Profile (BB30004 post-const-generic-split, 2026-06-02) showed the
/// per-call vec allocations inside `profile_align_imp_multimtx` summing
/// to ~3–4 % of total runtime: `cpmx{1,2}_sparse` (nested
/// `Vec<Vec<(usize, f64)>>` allocations), four gap-cost Vecs of size
/// `n+1` / `m+1`, plus six per-row dense Vecs (`mj`, `mpj`, `currentw`,
/// `previousw`, `initverticalw`, `lastverticalw`), plus `scarr`
/// (allocated *per row* inside `match_calc_row`, so `~n` allocs per DP
/// call), plus six warp-state Vecs when `try_warp == true`. All of them
/// move here.
#[derive(Default)]
struct DpScratch {
    ogcp1: Vec<f64>,
    fgcp1: Vec<f64>,
    ogcp2: Vec<f64>,
    fgcp2: Vec<f64>,
    initverticalw: Vec<f64>,
    currentw: Vec<f64>,
    previousw: Vec<f64>,
    lastverticalw: Vec<f64>,
    mj: Vec<f64>,
    mpj: Vec<i32>,
    /// Copy of `prof2.nongap_freq` (length `m + 1` with `boundary.tail2` at
    /// index `m`) placed on its own page offset (see `pool::coloured_window`).
    ngf2: Vec<f64>,
    scarr: Vec<f64>,
    /// Transposed profile-2 layout for AVX2 `mrowblk_avx2`.
    dense_cpmx2: crate::simd_dp::DenseCpmx2,
    /// Boundary-init match buffer (`initverticalw` / `currentw` row 0).
    bcarr: Vec<f64>,
    /// Sparse (C `cpmxpd`/`cpmxpdn`) views of the two profiles, as one flat
    /// entry list per profile plus a `len + 1` offsets table: column `j`'s
    /// non-zero `(alphabet_index, freq)` pairs are
    /// `entries[offsets[j]..offsets[j + 1]]`, in alphabet order.
    cpmx1_sparse_offsets: Vec<usize>,
    cpmx1_sparse_entries: Vec<(usize, f64)>,
    cpmx2_sparse_offsets: Vec<usize>,
    cpmx2_sparse_entries: Vec<(usize, f64)>,
    wmrecords: Vec<f64>,
    prevwmrecords: Vec<f64>,
    warpi: Vec<i32>,
    warpj: Vec<i32>,
    prevwarpi: Vec<i32>,
    prevwarpj: Vec<i32>,
    warpis: Vec<i32>,
    warpjs: Vec<i32>,
}

impl DpScratch {
    const fn new() -> Self {
        Self {
            ogcp1: Vec::new(),
            fgcp1: Vec::new(),
            ogcp2: Vec::new(),
            fgcp2: Vec::new(),
            initverticalw: Vec::new(),
            currentw: Vec::new(),
            previousw: Vec::new(),
            lastverticalw: Vec::new(),
            mj: Vec::new(),
            mpj: Vec::new(),
            ngf2: Vec::new(),
            scarr: Vec::new(),
            dense_cpmx2: crate::simd_dp::DenseCpmx2::new(),
            bcarr: Vec::new(),
            cpmx1_sparse_offsets: Vec::new(),
            cpmx1_sparse_entries: Vec::new(),
            cpmx2_sparse_offsets: Vec::new(),
            cpmx2_sparse_entries: Vec::new(),
            wmrecords: Vec::new(),
            prevwmrecords: Vec::new(),
            warpi: Vec::new(),
            warpj: Vec::new(),
            prevwarpi: Vec::new(),
            prevwarpj: Vec::new(),
            warpis: Vec::new(),
            warpjs: Vec::new(),
        }
    }
}

thread_local! {
    /// Flat row-major `(n + 1) x (m + 1)` DP score / traceback matrices
    /// (stride `m + 1`), pooled across calls on this thread.
    static DP_H_POOL: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static DP_IJP_POOL: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
    static DP_SCRATCH: RefCell<DpScratch> = const { RefCell::new(DpScratch::new()) };
    /// `--c-compat` opt-in: mirrors C's `static TLS` memoization in
    /// `Salignmm.c::A__align` (lines 1091-1094, 1446-1450, 2203-2206).
    /// When `Profile::from_aligned_with_memo` is called repeatedly with
    /// matching `(firstmem, lgth, icyc == previous_icyc + 1)`, the new
    /// profile is built via `cpmx_calc_add`-equivalent semantics
    /// (multiply existing freqs by orieff, add neweff for the new
    /// sequence) instead of `cpmx_calc_new` (zero + rebuild). The two
    /// paths produce mathematically equivalent results but differ in
    /// FP precision — and that 1-ULP drift biases C's tied-DP-cell
    /// selection. To reproduce C bit-for-bit on tied cells, we must
    /// replicate the same per-thread state machine.
    static CPMX_MEMO: RefCell<CpmxMemoState> = const { RefCell::new(CpmxMemoState::new()) };
}

/// Per-thread cpmx memoization state mirroring C `Salignmm.c` statics
/// `previousfirstlen` / `previousicyc` / `previousfirstmem` /
/// `previouscall` plus the static `cpmx1` buffer. Activated only when
/// the engine is built with `c_compat=true`.
struct CpmxMemoState {
    /// True if at least one prior `from_aligned_with_memo` ran on this
    /// thread. Mirrors C `previouscall` (set via `calledbyfulltreebase`
    /// in C; here we only ever set it when c_compat is on, so the
    /// presence-of-prior-call is the bit we need).
    previous_call: bool,
    previous_firstmem: i32,
    previous_icyc: usize,
    previous_first_len: usize,
    /// Persistent cpmx buffer: `freqs[pos][k]` for pos in
    /// `[0..previous_first_len)`, k in `[0..nalphabets)`. Sized to the
    /// largest `lgth` × `nalphabets` seen, grown but never shrunk.
    freqs: Vec<Vec<f64>>,
    gap_freq: Vec<f64>,
    opening: Vec<f64>,
    closing: Vec<f64>,
}

impl CpmxMemoState {
    const fn new() -> Self {
        Self {
            previous_call: false,
            previous_firstmem: -1,
            previous_icyc: 0,
            previous_first_len: 0,
            freqs: Vec::new(),
            gap_freq: Vec::new(),
            opening: Vec::new(),
            closing: Vec::new(),
        }
    }
}

/// Drop pooled DP buffers on this thread. The engine calls this between
/// retree passes when investigating cross-pass state leak; in production
/// it's a no-op for correctness (the DP body writes every cell in the
/// active region before reading) but a small perf hit (re-allocates on
/// next call).
pub fn reset_dp_pools() {
    DP_H_POOL.with_borrow_mut(|p| p.clear());
    DP_IJP_POOL.with_borrow_mut(|p| p.clear());
    DP_SCRATCH.with_borrow_mut(|s| *s = DpScratch::new());
}

/// Reset C-compat memoization on this thread. Engine calls this at the
/// start of each retree pass to mirror C's `Salignmm.c:1365-1366` where
/// `previousfirstlen = -1; previousicyc = -1;` is set after a buffer
/// resize (effectively per-pass).
pub fn reset_cpmx_memo() {
    CPMX_MEMO.with_borrow_mut(|s| {
        s.previous_call = false;
        s.previous_firstmem = -1;
        s.previous_icyc = 0;
        s.previous_first_len = 0;
    });
}

/// Add one new sequence's opening / closing gap counts to existing
/// per-thread accumulators, matching `st_OpeningGapAdd` /
/// `st_FinalGapAdd` in `mltaln9.c:12795,12906`. Scales existing by
/// `orieff`, adds `neweff`-weighted transitions for the new sequence.
fn cpmx_add_opening_closing(
    new_seq: &[u8],
    neweff: f64,
    orieff: f64,
    opening: &mut [f64],
    closing: &mut [f64],
    lgth: usize,
) {
    for j in 0..lgth {
        opening[j] *= orieff;
        closing[j] *= orieff;
    }
    let n = new_seq.len().min(lgth);
    let mut gc_prev = false;
    for pos in 0..n {
        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        let ch = unsafe { *new_seq.get_unchecked(pos) };
        let is_gap = ch == b'-' || ch == b'.';
        if is_gap {
            if !gc_prev { opening[pos] += neweff; }
        } else if gc_prev && pos > 0 {
            closing[pos - 1] += neweff;
        }
        gc_prev = is_gap;
    }
    if n < lgth && !gc_prev { opening[n] += neweff; }
    if n > 0 && gc_prev { closing[n - 1] += neweff; }
}

/// Build the sparse (C `cpmxpd`/`cpmxpdn`) view of `freqs[..len]`: for
/// each position, the non-zero `(alphabet_index, freq)` pairs with
/// `alphabet_index < nalpha`, in alphabet order, appended to one flat
/// `entries` list; `offsets` gets `len + 1` entries so column `j` is
/// `entries[offsets[j]..offsets[j + 1]]`.
pub(crate) fn build_sparse_cpmx(
    freqs: &[Vec<f64>],
    len: usize,
    nalpha: usize,
    offsets: &mut Vec<usize>,
    entries: &mut Vec<(usize, f64)>,
) {
    offsets.clear();
    offsets.reserve(len + 1);
    entries.clear();
    for col in &freqs[..len] {
        offsets.push(entries.len());
        for (l, &v) in col[..nalpha].iter().enumerate() {
            if v != 0.0 {
                entries.push((l, v));
            }
        }
    }
    offsets.push(entries.len());
}

/// A position-specific frequency matrix (profile).
///
/// `freq[position][alphabet_index]` = weighted frequency of residue at that position.
#[derive(Debug, Clone)]
pub struct Profile {
    /// Frequency matrix: `freqs[pos][residue_idx]`.
    pub freqs: Vec<Vec<f64>>,
    /// Gap frequency at each position (0.0 = no gaps, 1.0 = all gaps).
    pub gap_freq: Vec<f64>,
    /// Non-gap frequency at each position (= 1.0 - gap_freq). Used for
    /// cross-weighting in gap cost computation.
    pub nongap_freq: Vec<f64>,
    /// Opening gap cost profile: weighted count of gap-opening transitions
    /// (non-gap → gap) at each position, modulated by penalty and nongap_freq.
    /// Formula: `ogcp[i] = 0.5 * (1.0 - opening_count[i]) * penalty * nongap_freq[i]`
    pub ogcp: Vec<f64>,
    /// Final gap cost profile: weighted count of gap-closing transitions
    /// (gap → non-gap) at each position.
    /// Formula: `fgcp[i] = 0.5 * (1.0 - closing_count[i]) * penalty * nongap_freq[i]`
    pub fgcp: Vec<f64>,
    /// Number of positions (alignment columns).
    pub length: usize,
    /// Alphabet size.
    pub nalphabets: usize,
}

/// Column sums of `Profile::from_aligned` over one column range.
struct ColumnAccum {
    freqs: Vec<Vec<f64>>,
    gap_freq: Vec<f64>,
    opening: Vec<f64>,
    closing: Vec<f64>,
}

impl ColumnAccum {
    fn zeroed(ncols: usize, nalphabets: usize) -> Self {
        Self {
            freqs: vec![vec![0.0f64; nalphabets]; ncols],
            gap_freq: vec![0.0f64; ncols],
            opening: vec![0.0f64; ncols],
            closing: vec![0.0f64; ncols],
        }
    }
}

/// Accumulate columns `[a, b)` of the weighted residue frequencies, gap
/// frequency, gap-opening count and gap-closing count of `sequences`
/// into `acc` (whose index 0 is column `a`). One fused walk per sequence,
/// adding in sequence order.
///
/// Semantics (those of the original three-pass code, kept exactly):
///
///   - opening[pos] += w when the previous position was non-gap AND the
///     current position IS gap. The position before 0 counts as non-gap.
///   - closing[pos] += w when position `pos` IS gap AND the next position
///     is non-gap (recorded at the gap's `pos`). Past the end counts as
///     non-gap.
///   - A sequence shorter than `length` is out of bounds from `seq.len()`
///     on: that first out-of-bounds position is a single gap (opening
///     fires there if the last in-bounds residue was non-gap; closing
///     fires at `seq.len() - 1` if it was a gap) and nothing fires beyond.
///
/// With several ranges, a closing that the walk records one column back
/// across a range boundary belongs to the earlier range, which looks one
/// column ahead at its end; the later range skips that first write. The
/// opening at an out-of-bounds `seq.len()` belongs to the range holding
/// that column.
#[allow(clippy::too_many_arguments)]
fn accumulate_columns(
    sequences: &[&[u8]],
    weights: &[f64],
    amino_map: &[u8; 256],
    nalphabets: usize,
    length: usize,
    a: usize,
    b: usize,
    acc: &mut ColumnAccum,
) {
    let is_gap = |ch: u8| ch == b'-' || ch == b'.';
    let ColumnAccum { freqs, gap_freq, opening, closing } = acc;
    for (seq, &w) in sequences.iter().zip(weights.iter()) {
        let n = seq.len().min(length);
        let lo = a;
        let hi = b.min(n);
        if lo >= hi {
            // No in-bounds column in this range. The out-of-bounds opening
            // at `n` is ours when `n` lies in the range.
            if n >= a && n < b && n < length {
                let gc_prev = n > 0 && is_gap(seq[n - 1]);
                if !gc_prev {
                    opening[n - a] += w;
                }
            }
            continue;
        }
        // State at `lo - 1`: non-gap before column 0, else that column.
        let mut gc_prev = lo > 0 && is_gap(seq[lo - 1]);
        for pos in lo..hi {
            // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
            let ch = unsafe { *seq.get_unchecked(pos) };
            let gap = is_gap(ch);
            if gap {
                gap_freq[pos - a] += w;
                if !gc_prev {
                    opening[pos - a] += w;
                }
            } else if gc_prev && pos > lo {
                // closing recorded at the GAP position (pos-1), not at
                // the non-gap position we're visiting. At `pos == lo > 0`
                // that column belongs to the previous range, which
                // records it below.
                closing[pos - 1 - a] += w;
            }
            let idx = amino_map[ch as usize] as usize;
            if idx < nalphabets {
                freqs[pos - a][idx] += w;
            }
            gc_prev = gap;
        }
        if hi < n {
            // The range ends inside the sequence: record the closing the
            // next column's visit would have written at `hi - 1`.
            if gc_prev && !is_gap(seq[hi]) {
                closing[hi - 1 - a] += w;
            }
        } else {
            // `hi == n`: the sequence ends here. Opening fires at the
            // first out-of-bounds column when it is in this range;
            // a trailing gap run closes at `n - 1`.
            if n < length && n < b && !gc_prev {
                opening[n - a] += w;
            }
            if gc_prev {
                closing[n - 1 - a] += w;
            }
        }
    }
}

impl Profile {
    /// Build a profile from a group of aligned sequences with weights.
    ///
    /// - `sequences`: aligned sequences (same length, with gaps as '-').
    /// - `weights`: per-sequence weights (must sum to ~1.0 for best results).
    /// - `amino_map`: ASCII char → internal residue index.
    /// - `nalphabets`: alphabet size (20 for protein, 26 with ambiguity).
    pub fn from_aligned(
        sequences: &[&[u8]],
        weights: &[f64],
        amino_map: &[u8; 256],
        nalphabets: usize,
    ) -> Self {
        assert_eq!(sequences.len(), weights.len());
        if sequences.is_empty() {
            return Self {
                freqs: Vec::new(),
                gap_freq: Vec::new(),
                nongap_freq: Vec::new(),
                ogcp: Vec::new(),
                fgcp: Vec::new(),
                length: 0,
                nalphabets,
            };
        }

        let length = sequences[0].len();

        // Opening gap count (non-gap → gap transitions) and final gap count
        // (gap → non-gap transitions), matching C's st_OpeningGapCount/st_FinalGapCount.
        //
        // The columns are accumulated by `accumulate_columns`, a single
        // fused walk of each sequence over a column range. A large group
        // (the root-path merges of a big progressive alignment) is split
        // into column ranges that run on the pool: every column's sums are
        // still added in sequence order, so the result is the same as the
        // single-range walk on any thread count.
        // Below this many cells (rows x columns) the walk is shorter than
        // a pool dispatch; a range narrower than this is dominated by its
        // per-sequence setup.
        const PAR_CELLS: usize = 1 << 16;
        const MIN_CHUNK: usize = 256;
        let threads = rayon::current_num_threads();
        let (mut freqs, mut gap_freq, mut opening_count, mut closing_count);
        if length * sequences.len() >= PAR_CELLS
            && length >= 2 * MIN_CHUNK
            && crate::parallel_enabled()
        {
            use rayon::prelude::*;
            let chunk = MIN_CHUNK.max(length.div_ceil(4 * threads));
            let nchunks = length.div_ceil(chunk);
            let parts: Vec<ColumnAccum> = (0..nchunks)
                .into_par_iter()
                .map(|c| {
                    let a = c * chunk;
                    let b = (a + chunk).min(length);
                    let mut acc = ColumnAccum::zeroed(b - a, nalphabets);
                    accumulate_columns(sequences, weights, amino_map, nalphabets, length, a, b, &mut acc);
                    acc
                })
                .collect();
            freqs = Vec::with_capacity(length);
            gap_freq = Vec::with_capacity(length);
            opening_count = Vec::with_capacity(length);
            closing_count = Vec::with_capacity(length);
            for part in parts {
                freqs.extend(part.freqs);
                gap_freq.extend(part.gap_freq);
                opening_count.extend(part.opening);
                closing_count.extend(part.closing);
            }
        } else if length * sequences.len() >= PAR_CELLS
            && length >= 2 * MIN_CHUNK
            && crate::dphelp::idle_helpers() > 0
        {
            let hthreads = crate::dphelp::pool_threads();
            let chunk = MIN_CHUNK.max(length.div_ceil(4 * hthreads));
            let nchunks = length.div_ceil(chunk);
            struct SyncSlots<T>(Vec<std::cell::UnsafeCell<Option<T>>>);
            unsafe impl<T: Send> Sync for SyncSlots<T> {}
            impl<T> SyncSlots<T> {
                #[inline]
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe fn set(&self, idx: usize, val: T) {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe { *self.0[idx].get() = Some(val); }
                }
            }
            let slots = SyncSlots((0..nchunks).map(|_| std::cell::UnsafeCell::new(None)).collect());
            crate::dphelp::dphelp_for(
                nchunks,
                1,
                (length * sequences.len()) as f64,
                PAR_CELLS as f64,
                |lo, hi| {
                    for c in lo..hi {
                        let a = c * chunk;
                        let b = (a + chunk).min(length);
                        let mut acc = ColumnAccum::zeroed(b - a, nalphabets);
                        accumulate_columns(sequences, weights, amino_map, nalphabets, length, a, b, &mut acc);
                        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                        unsafe { slots.set(c, acc); }
                    }
                },
            );
            freqs = Vec::with_capacity(length);
            gap_freq = Vec::with_capacity(length);
            opening_count = Vec::with_capacity(length);
            closing_count = Vec::with_capacity(length);
            for cell in slots.0 {
                let part = cell.into_inner().expect("column chunk accumulated");
                freqs.extend(part.freqs);
                gap_freq.extend(part.gap_freq);
                opening_count.extend(part.opening);
                closing_count.extend(part.closing);
            }
        } else {
            let mut acc = ColumnAccum::zeroed(length, nalphabets);
            accumulate_columns(sequences, weights, amino_map, nalphabets, length, 0, length, &mut acc);
            ColumnAccum { freqs, gap_freq, opening: opening_count, closing: closing_count } = acc;
        }

        // C: nongap_freq = 1.0 - gap_freq (no clamping).
        // C's convention is that weights sum to 1.0 (normalized before passing),
        // but we preserve C's exact formula even with unnormalized weights
        // to match cpmx_calc_new + gapcountf + st_*GapCount behavior exactly.
        let nongap_freq: Vec<f64> = gap_freq.iter().map(|&g| 1.0 - g).collect();

        // Store raw opening/closing counts; actual ogcp/fgcp are computed
        // in profile_align when the penalty parameter is known.
        Self {
            freqs,
            gap_freq,
            nongap_freq,
            ogcp: opening_count,
            fgcp: closing_count,
            length,
            nalphabets,
        }
    }

    /// `--c-compat` opt-in: build a profile using C's `cpmx_calc_add` /
    /// `st_OpeningGapAdd` / `st_FinalGapAdd` / `gapcountadd` semantics
    /// when the memo conditions match the prior call, OR fall back to
    /// `from_aligned` semantics otherwise.
    ///
    /// `firstmem`/`icyc`/`lgth` are C-style identifiers for the cluster
    /// being built: `firstmem` is the global index of the first member,
    /// `icyc` is the cluster size (number of sequences), `lgth` is the
    /// aligned-sequence length.
    ///
    /// Memo activates when: `previous_call == true && firstmem ==
    /// previous_firstmem && lgth == previous_first_len && icyc ==
    /// previous_icyc + 1`. Mirrors `Salignmm.c:1447`.
    ///
    /// When activated, only the **last** sequence (`sequences[icyc-1]`)
    /// is incrementally added to the per-thread persistent buffer via
    /// `cpmx_calc_add` semantics: existing freqs scaled by `orieff =
    /// 1.0 - neweff`, new sequence's residue gets `neweff` added per
    /// column. Same for opening / closing / gap_freq.
    pub fn from_aligned_with_memo(
        sequences: &[&[u8]],
        weights: &[f64],
        amino_map: &[u8; 256],
        nalphabets: usize,
        firstmem: i32,
        icyc: usize,
        lgth: usize,
    ) -> Self {
        assert_eq!(sequences.len(), weights.len());
        assert_eq!(sequences.len(), icyc);
        if sequences.is_empty() || lgth == 0 {
            return Self::from_aligned(sequences, weights, amino_map, nalphabets);
        }
        // C's `cpmx_calc_add` requires `lgth` to match the prior call's
        // and `icyc == previous_icyc + 1`. Otherwise fall back to
        // from-scratch — but we must also UPDATE the memo so the next
        // call sees correct previous_* values. (Hence we can't just
        // delegate to `from_aligned` for the else branch.)
        CPMX_MEMO.with_borrow_mut(|s| {
            let activate = s.previous_call
                && firstmem >= 0
                && firstmem == s.previous_firstmem
                && lgth == s.previous_first_len
                && icyc == s.previous_icyc + 1;
            let nalpha = nalphabets;
            // Ensure buffers sized to lgth × nalpha.
            if s.freqs.len() < nalpha {
                s.freqs.resize_with(nalpha, Vec::new);
            }
            for row in s.freqs.iter_mut().take(nalpha) {
                if row.len() < lgth {
                    row.resize(lgth, 0.0);
                }
            }
            if s.gap_freq.len() < lgth {
                s.gap_freq.resize(lgth, 0.0);
            }
            if s.opening.len() < lgth {
                s.opening.resize(lgth, 0.0);
            }
            if s.closing.len() < lgth {
                s.closing.resize(lgth, 0.0);
            }
            if activate {
                // `cpmx_calc_add` (tddis.c:160): scale existing by orieff,
                // add `neweff` to new sequence's slot per column.
                let newmem = icyc - 1;
                let neweff = weights[newmem];
                let orieff = 1.0 - neweff;
                let new_seq = sequences[newmem];
                for j in 0..lgth {
                    for i in 0..nalpha {
                        s.freqs[i][j] *= orieff;
                    }
                    if j < new_seq.len() {
                        let ch = new_seq[j];
                        let idx = amino_map[ch as usize] as usize;
                        if idx < nalpha {
                            s.freqs[idx][j] += neweff;
                        }
                    }
                }
                // `gapcountadd` (mltaln9.c:15109): mirror of gapcountf
                // for one new sequence: gap_freq[j] = orieff * gap_freq[j]
                // + neweff * (1 if gap at j else 0). Stored as gap freq
                // (NOT 1.0 - gap), C does the 1.0 - flip in A__align.
                for j in 0..lgth {
                    s.gap_freq[j] *= orieff;
                    if j < new_seq.len() && (new_seq[j] == b'-' || new_seq[j] == b'.') {
                        s.gap_freq[j] += neweff;
                    }
                }
                // `st_OpeningGapAdd` / `st_FinalGapAdd` (mltaln9.c:12795/12906):
                // incremental versions of *Count. Need same transition logic
                // as from_aligned but only for the newly added sequence,
                // scaled by orieff/neweff.
                cpmx_add_opening_closing(
                    new_seq, neweff, orieff, &mut s.opening, &mut s.closing, lgth);
            } else {
                // From-scratch: zero+fill (matches cpmx_calc_new etc.)
                for j in 0..lgth {
                    s.gap_freq[j] = 0.0;
                    s.opening[j] = 0.0;
                    s.closing[j] = 0.0;
                    for i in 0..nalpha { s.freqs[i][j] = 0.0; }
                }
                for (seq, &w) in sequences.iter().zip(weights.iter()) {
                    let n = seq.len().min(lgth);
                    let mut gc_prev = false;
                    for pos in 0..n {
                        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
                        let ch = unsafe { *seq.get_unchecked(pos) };
                        let is_gap = ch == b'-' || ch == b'.';
                        if is_gap {
                            s.gap_freq[pos] += w;
                            if !gc_prev { s.opening[pos] += w; }
                        } else if gc_prev && pos > 0 {
                            s.closing[pos - 1] += w;
                        }
                        let idx = amino_map[ch as usize] as usize;
                        if idx < nalpha { s.freqs[idx][pos] += w; }
                        gc_prev = is_gap;
                    }
                    if n < lgth && !gc_prev { s.opening[n] += w; }
                    if n > 0 && gc_prev { s.closing[n - 1] += w; }
                }
            }
            // Update memo state for next call.
            s.previous_call = true;
            s.previous_firstmem = firstmem;
            s.previous_icyc = icyc;
            s.previous_first_len = lgth;
            // Snapshot into a fresh Profile (lengths trimmed to current lgth).
            let mut freqs = vec![vec![0.0f64; nalpha]; lgth];
            for j in 0..lgth {
                for k in 0..nalpha { freqs[j][k] = s.freqs[k][j]; }
            }
            let gap_freq = s.gap_freq[..lgth].to_vec();
            let nongap_freq: Vec<f64> = gap_freq.iter().map(|&g| 1.0 - g).collect();
            Self {
                freqs,
                gap_freq,
                nongap_freq,
                ogcp: s.opening[..lgth].to_vec(),
                fgcp: s.closing[..lgth].to_vec(),
                length: lgth,
                nalphabets: nalpha,
            }
        })
    }

    /// Compute the match score between position `i` of this profile and
    /// position `j` of another profile, using the given scoring matrix.
    ///
    /// Uses a two-pass approach (matching C's `match_calc`) that enables
    /// SIMD auto-vectorization:
    /// 1. Build `scarr[b] = sum_a(freq1[a] * matrix[a][b])` — branchless
    /// 2. Dot-product `sum_b(scarr[b] * freq2[b])` — branchless, contiguous
    #[inline]
    pub fn match_score(
        &self,
        i: usize,
        other: &Profile,
        j: usize,
        matrix: &[Vec<f64>],
    ) -> f64 {
        let nalpha = self.nalphabets.min(other.nalphabets).min(matrix.len());
        let freq1 = &self.freqs[i];
        let freq2 = &other.freqs[j];

        // `fmadd` mirrors the reference C build's contraction of
        // `scarr[l] += matrix * cpmx`: arm64 clang fuses it into a single
        // rounding, baseline x86-64 gcc rounds twice (see `mafft_types::fp`).
        // Getting the rounding count wrong diverges from C by 1 ULP per
        // term — surfaces as anchor-selection differences for matrices with
        // flat score landscapes (e.g. `--tm 200 --bl 50`). See TODO §4/§5.
        let mut scarr = [0.0f64; 32]; // covers nalphabets <= 26
        for a in 0..nalpha {
            let f1 = freq1[a];
            let row = &matrix[a];
            let row_len = nalpha.min(row.len());
            for b in 0..row_len {
                scarr[b] = fmadd(f1, row[b], scarr[b]);
            }
        }

        let mut score = 0.0f64;
        for b in 0..nalpha {
            score = fmadd(scarr[b], freq2[b], score);
        }
        score
    }

    /// Extract a sub-profile (slice of positions from `start` to `end`).
    pub fn sub_profile(&self, start: usize, end: usize) -> Profile {
        let end = end.min(self.length);
        let start = start.min(end);
        Profile {
            freqs: self.freqs[start..end].to_vec(),
            gap_freq: self.gap_freq[start..end].to_vec(),
            nongap_freq: self.nongap_freq[start..end].to_vec(),
            ogcp: self.ogcp[start..end].to_vec(),
            fgcp: self.fgcp[start..end].to_vec(),
            length: end - start,
            nalphabets: self.nalphabets,
        }
    }
}

/// Align two profiles using anchor points, running DP within each segment.
///
/// Mirrors C's `Falign` segment-DP loop (`Falign.c:684-705`): builds cuts
/// `cut1 = [0, a1₀, a1₁, …, prof1.length]` and `cut2 = [0, a2₀, a2₁, …,
/// prof2.length]`, then runs `count - 1` independent profile DPs over
/// segments `[cut1[i], cut1[i+1]) × [cut2[i], cut2[i+1])`. Anchor
/// positions are segment BOUNDARIES — they are the START of the next
/// segment, NOT forced match cells. Within each segment the DP decides
/// match/gap freely.
///
/// Segment gap handling (Falign.c:686-687):
///   - First segment       (i == 0):           headgp = outgap, tailgp = 1
///   - Intermediate:                            headgp = 1,      tailgp = 1
///   - Last segment        (i == count - 2):   headgp = 1,      tailgp = outgap
///
/// With outgap=0 (the mafft script's `-O` for FFT-NS-2/L-INS-i/E-INS-i):
///   first → head_gap=false, last → tail_gap=false, middle → both true.
/// With outgap=1 (G-INS-i, --parttree — script omits `-O`):
///   ALL segments → head_gap=true, tail_gap=true.
///
/// Defaults to outgap=0; see `align_with_anchors_outgap` for the
/// outgap=1 variant used by `--parttree`.
pub fn align_with_anchors(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    anchors: &[(usize, usize)],
) -> Alignment {
    align_with_anchors_outgap(prof1, prof2, matrix, gap, anchors, false)
}

/// Variant of [`align_with_anchors`] that explicitly takes the C
/// `outgap` flag (`true` = penalize term gaps).
pub fn align_with_anchors_outgap(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    anchors: &[(usize, usize)],
    outgap: bool,
) -> Alignment {
    align_with_anchors_inner(prof1, prof2, matrix, gap, anchors, outgap, false)
}

/// Same cuts as [`align_with_anchors_outgap`], but each segment is
/// `MSalignmm` (`Falign_udpari_long`, `Falign.c:3348`).
pub fn align_with_anchors_outgap_msalign(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    anchors: &[(usize, usize)],
    outgap: bool,
) -> Alignment {
    align_with_anchors_inner(prof1, prof2, matrix, gap, anchors, outgap, true)
}

fn align_with_anchors_inner(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    anchors: &[(usize, usize)],
    outgap: bool,
    use_msalign: bool,
) -> Alignment {
    // Build cut1/cut2 mirroring C's Falign: bracket anchors with [0, …, length].
    let mut cut1: Vec<usize> = Vec::with_capacity(anchors.len() + 2);
    let mut cut2: Vec<usize> = Vec::with_capacity(anchors.len() + 2);
    cut1.push(0);
    cut2.push(0);
    for &(a1, a2) in anchors {
        // Skip anchors that lie at or past either profile end (boundary
        // collision with the trailing length cut). Also skip if the anchor
        // would not advance both cursors (defensive — shouldn't happen with
        // a well-formed anchor list from `find_fft_anchors` since
        // `block_align` enforces monotonic ordering).
        if a1 >= prof1.length || a2 >= prof2.length { continue; }
        let prev1 = *cut1.last().unwrap();
        let prev2 = *cut2.last().unwrap();
        if a1 < prev1 || a2 < prev2 { continue; }
        if a1 == prev1 && a2 == prev2 { continue; }
        cut1.push(a1);
        cut2.push(a2);
    }
    cut1.push(prof1.length);
    cut2.push(prof2.length);
    let count = cut1.len();

    let align_segment = |i: usize| -> Option<Alignment> {
        let p1 = cut1[i];
        let p2 = cut2[i];
        let q1 = cut1[i + 1];
        let q2 = cut2[i + 1];

        // C's Falign.c:686-687:
        //   headgp = (i == 0) ? outgap : 1
        //   tailgp = (i == count-2) ? outgap : 1
        let head_gap = if i == 0 { outgap } else { true };
        let tail_gap = if i == count - 2 { outgap } else { true };

        if q1 > p1 || q2 > p2 {
            // `Falign.c:1562-1578`: `sgap` is the column before the cut and
            // `egap` is the column at the cut (the first column of the next
            // segment). `outgapcount` then flips those to nongap fractions.
            // A cut at 0 or at the profile length uses the sentinel `'o'`,
            // whose nongap fraction is 1.0.
            let boundary = BoundaryFreqs {
                head1: if p1 > 0 { prof1.nongap_freq[p1 - 1] } else { 1.0 },
                head2: if p2 > 0 { prof2.nongap_freq[p2 - 1] } else { 1.0 },
                tail1: if q1 < prof1.length { prof1.nongap_freq[q1] } else { 1.0 },
                tail2: if q2 < prof2.length { prof2.nongap_freq[q2] } else { 1.0 },
            };
            // `Falign_udpari_long` hands the same `sgap`/`egap` cut copies
            // to `MSalignmm` (`Falign.c:3354`), which reads them the same
            // way (`MSalignmm.c:2341-2350`).
            Some(if use_msalign {
                let mut sub1 = prof1.sub_profile(p1, q1);
                let mut sub2 = prof2.sub_profile(p2, q2);
                if q1 > p1 && q1 < prof1.length {
                    sub1.fgcp[q1 - p1 - 1] = prof1.gap_freq[q1 - 1];
                }
                if q2 > p2 && q2 < prof2.length {
                    sub2.fgcp[q2 - p2 - 1] = prof2.gap_freq[q2 - 1];
                }
                crate::msalign::msalignmm_with_boundary(
                    &sub1, &sub2, matrix, gap, head_gap, tail_gap, boundary,
                )
            } else {
                // Zero-copy slice view into `prof1`/`prof2` (eliminates cloning
                // `(q1 - p1) + (q2 - p2)` Vec<f64>s per FFT segment).
                profile_align_slice_view(
                    ProfileSlice::sub(prof1, p1, q1),
                    ProfileSlice::sub(prof2, p2, q2),
                    matrix, gap, head_gap, tail_gap,
                    None, false, boundary, None,
                )
            })
        } else {
            None
        }
    };
    // The segments' DPs are independent of each other; on a multi-thread
    // pool they run in parallel, each into its own slot, and are then
    // concatenated and summed in segment order exactly as in the serial loop.
    let segments: Vec<Option<Alignment>> = if count > 2 && crate::parallel_enabled() {
        use rayon::prelude::*;
        (0..count - 1).into_par_iter().map(align_segment).collect()
    } else if count > 2 && crate::dphelp::idle_helpers() > 0 {
        let nseg = count - 1;
        struct SyncSegs(Vec<std::cell::UnsafeCell<Option<Alignment>>>);
        unsafe impl Sync for SyncSegs {}
        impl SyncSegs {
            #[inline]
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe fn set(&self, idx: usize, val: Option<Alignment>) {
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe { *self.0[idx].get() = val; }
            }
        }
        let slots = SyncSegs((0..nseg).map(|_| std::cell::UnsafeCell::new(None)).collect());
        crate::dphelp::dphelp_for(
            nseg,
            1,
            (prof1.length.saturating_mul(prof2.length)) as f64,
            16_384.0,
            |lo, hi| {
                for i in lo..hi {
                    let res = align_segment(i);
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe { slots.set(i, res); }
                }
            },
        );
        slots.0.into_iter().map(std::cell::UnsafeCell::into_inner).collect()
    } else {
        (0..count - 1).map(align_segment).collect()
    };

    let mut all_ops = Vec::new();
    let mut total_score = 0.0;
    for seg_aln in segments.into_iter().flatten() {
        total_score += seg_aln.score;
        all_ops.extend(seg_aln.operations);
    }

    Alignment {
        seq1: Vec::new(),
        seq2: Vec::new(),
        score: total_score,
        operations: all_ops,
    }
}

/// Align two profiles using affine gap DP.
///
/// Gap penalties are modulated by gap frequency: positions where many
/// sequences already have gaps receive reduced gap opening penalties.
///
/// Returns the alignment operations and score.
pub fn profile_align(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
) -> Alignment {
    profile_align_imp(prof1, prof2, matrix, gap, head_gap, tail_gap, None)
}

/// Profile alignment with optional per-cell importance bonuses.
///
/// `impmtx[i][j]` is added to the match score at DP cell `(i, j)`. Mirrors
/// C's `imp_match_out_vead` calls in `Salignmm.c::A__align` (lines 1700-1849)
/// where `currentw[j] += impmtx[i][j]` is applied before each row's cell
/// updates. Used by L-INS-i / E-INS-i to weight DP cells by local-homology
/// importance.
pub fn profile_align_imp(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    impmtx: Option<&[Vec<f64>]>,
) -> Alignment {
    profile_align_imp_with_tiebreak(prof1, prof2, matrix, gap, head_gap, tail_gap, impmtx, false)
}

/// Boundary nongap-frequencies for partA__align-style segment alignment.
///
/// Mirrors C's `headgapfreq{1,2}` (sgap-derived; column [start-1] of full
/// alignment) and `gapfreq{1,2}[lgth]` (egap-derived; column [end] of full
/// alignment) used in `partSalignmm.c::partA__align` and `Salignmm.c::A__align`
/// when `sgap1/egap1` parameters are provided. All values are *nongap* fractions
/// in [0.0, 1.0] (after C's `1.0 - outgapcount` flip), defaulting to 1.0 when
/// the segment is at the global boundary.
#[derive(Debug, Clone, Copy)]
pub struct BoundaryFreqs {
    pub head1: f64,
    pub head2: f64,
    pub tail1: f64,
    pub tail2: f64,
}

impl Default for BoundaryFreqs {
    fn default() -> Self {
        Self { head1: 1.0, head2: 1.0, tail1: 1.0, tail2: 1.0 }
    }
}

/// Clone a profile with `nongap_freq` overridden to all 1.0 and
/// `gap_freq` to all 0.0 — what C's `legacygapcost = 1` branch
/// (`Salignmm.c:1604-1610`) produces when computing the per-column
/// gap-frequency arrays for the profile DP.
fn legacy_gap_profile(p: &Profile) -> Profile {
    let mut clone = p.clone();
    clone.nongap_freq = vec![1.0; p.length];
    clone.gap_freq = vec![0.0; p.length];
    clone
}

/// Like `profile_align_imp` but with control over the prept-vs-mi/mjpt
/// tie-break rule. When `strict_part_tiebreak == false`, uses C's
/// `A__align` semantics (`>=`, ties update mi/mjpt — Salignmm.c:1926,1946).
/// When `true`, uses C's `partA__align` semantics (`>`, ties keep older
/// mi/mjpt — partSalignmm.c:1218,1235; commented "2018/Apr").
///
/// The refinement FFT-segmented constraint path (`Falign_localhom`) uses
/// `partA__align` per segment; the progressive constraint path uses
/// `A__align`. The DPs are otherwise identical.
pub fn profile_align_imp_with_tiebreak(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    impmtx: Option<&[Vec<f64>]>,
    strict_part_tiebreak: bool,
) -> Alignment {
    profile_align_imp_with_boundary(
        prof1, prof2, matrix, gap, head_gap, tail_gap, impmtx,
        strict_part_tiebreak, BoundaryFreqs::default(),
    )
}

/// Profile DP with strict tie-break and explicit boundary nongap-frequencies.
///
/// Used by the refinement FFT-segmented constraint path so that interior
/// segments propagate the sgap/egap-derived nongap fractions of the column
/// just before/after the segment in the *full* alignment. Mirrors C's
/// `partA__align` (partSalignmm.c:678) when `sgap1/egap1/...` are non-NULL.
pub fn profile_align_imp_with_boundary(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    impmtx: Option<&[Vec<f64>]>,
    strict_part_tiebreak: bool,
    boundary: BoundaryFreqs,
) -> Alignment {
    profile_align_imp_multimtx(prof1, prof2, matrix, gap, head_gap, tail_gap, impmtx, strict_part_tiebreak, boundary, None)
}

/// `profile_align_imp_with_boundary` with an optional multi-distance-class
/// match context (`--allowshift` refinement, C `partA__align_variousdist`).
/// When `multi` is `Some`, the per-cell substitution score comes from
/// [`crate::multimtx::MultiMtx::match_row`] (per-class cpmx add + spurious-pair
/// del) instead of the single `matrix`; everything else (gaps, imp, warp,
/// traceback) is identical. When `None`, behaviour is byte-for-byte the
/// original single-matrix path.
/// Batch `match_calc` for a single row of the profile DP — extracted
/// from `profile_align_imp_multimtx` so the body can be a plain function
/// (rather than a closure) and the caller can keep mutable ownership of
/// the pooled `scarr` buffer across calls. Mirrors C's `match_calc`
/// (Salignmm.c lines 216-223) plus the partA__align variant when
/// `multi` is `Some`. Writes into `output[0..m]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn match_calc_row_into(
    row_pos: usize,
    output: &mut [f64],
    scarr: &mut [f64],
    multi: Option<&crate::multimtx::MultiMtx>,
    n: usize, m: usize, nalpha: usize,
    matrix: &[Vec<f64>],
    prof1_freqs: &[Vec<f64>],
    cpmx2_sparse_offsets: &[usize],
    cpmx2_sparse_entries: &[(usize, f64)],
) {
    if let Some(mm) = multi {
        // Multi-distance-class match (C partA__align_variousdist). C's
        // calloc'd arrays give zeros for row_pos >= n (tail row).
        if row_pos >= n {
            for j in 0..m { output[j] = 0.0; }
        } else {
            // match_row_into reuses caller's buffer (avoids per-row
            // Vec allocation; hot path in --allowshift refinement).
            mm.match_row_into(row_pos, &mut output[..m]);
        }
        return;
    }
    if row_pos >= n {
        // Out-of-bounds: C's calloc'd arrays produce zeros here
        for j in 0..m {
            output[j] = 0.0;
        }
        return;
    }
    // Exact-length views: one checked slice each per row call, after which
    // every index in the loops below is within a statically known bound.
    let prof1_row = &prof1_freqs[row_pos][..nalpha];
    let scarr = &mut scarr[..nalpha];
    let output = &mut output[..m];
    let offsets = &cpmx2_sparse_offsets[..=m];
    debug_assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
    debug_assert_eq!(offsets[m], cpmx2_sparse_entries.len());

    // scarr[l] = sum_j matrix[j][l] * prof1[row_pos][j], accumulated over j
    // in ascending order for every l (C `match_calc`, Salignmm.c:216-223).
    // The nest is j-outer / l-inner where C is l-outer / j-inner: each
    // scarr[l] still sees exactly the same ordered sequence of
    // multiply-adds (fused or not per `mafft_types::fp`), so the result is
    // bit-identical, while the inner loop
    // walks `matrix[j]` contiguously with no per-cell bounds checks.
    scarr.fill(0.0);
    for (row, &f1) in matrix[..nalpha].iter().zip(prof1_row) {
        for (s, &mv) in scarr.iter_mut().zip(&row[..nalpha]) {
            // C's match_calc `scarr[l] += a * b`: arm64 clang fuses it
            // into a single-rounding FMA, baseline x86-64 gcc rounds twice.
            // `fmadd` follows the per-target policy in `mafft_types::fp`
            // so the bit pattern matches whichever C build is the reference.
            *s = fmadd(mv, f1, *s);
        }
    }
    // output[j] = sum over column j's non-zero cpmx2 entries (alphabet
    // order) of scarr[k] * v — C's `cpmxpd`/`cpmxpdn` walk. The entries
    // are consumed sequentially from one flat list; `offsets` is monotone
    // by construction (`build_sparse_cpmx`), so `take(count)` never
    // over-reads, and `scarr[k]` is in bounds because every k was emitted
    // from `0..nalpha`.
    let mut entries = cpmx2_sparse_entries.iter();
    for (out, w) in output.iter_mut().zip(offsets.windows(2)) {
        let mut acc = 0.0f64;
        for &(k, v) in entries.by_ref().take(w[1] - w[0]) {
            acc = fmadd(scarr[k], v, acc);
        }
        *out = acc;
    }
}

/// Const-generic specialisation of the profile DP inner j-loop body.
///
/// This is the hot kernel inside `profile_align_imp_multimtx` — called
/// once per outer-i row. The two `const bool` parameters lift what would
/// otherwise be per-cell runtime branches on `try_warp` and
/// `strict_part_tiebreak` into codegen-time choices:
///
/// - `TW = false` → the warp DP code is dead and LLVM strips it. This
///   removes ~25 lines of body, ~12 register pressures (warp state vars),
///   and the i-cache footprint of the warp arithmetic from the FFT-NS-i /
///   L/G/E-INS-i hot path. In that branch the warp slices arrive as
///   `&[]` / `&mut []` (cheap, valid, never accessed).
/// - `STRICT = true` → use strict `>` for the `mi`/`mj` tie-break
///   (mirrors C's `partA__align`). `false` → use `>=` (mirrors C's
///   `A__align`). Per-cell branch becomes a const choice.
///
/// The caller (the outer i-loop) dispatches once per row with
/// `match (try_warp, strict_part_tiebreak) { ... }` — a single
/// fully-predicted branch amortised over `m` cells.
///
/// SAFETY invariants (apply to every `get_unchecked` call below):
///   - `j` ranges `1..=m`.
///   - `prev_s`, `cur_s`, `ogcp2_s`, `fgcp2_s`, `mj_s`, `mpj_s`,
///     `h_row`, `ijp_row` are sized `m+1`, so indices in `{0..=m}` are
///     in-bounds.
///   - `prof2_ngf` is sized `m`; `j-1` always in `0..=m-1 < m`; the read
///     at index `j` is guarded `if j < m`.
///   - Under `TW = true`: `wmrecords`, `prevwmrecords`, `warpi`,
///     `warpj`, `prevwarpi`, `prevwarpj` are sized `m+1`; the
///     `warpis[warpn-1]` / `warpjs[warpn-1]` reads are inside the
///     `warpn > 0` guard.
///   - Under `TW = false`: every warp-state access is statically gated
///     behind `if TW { ... }` and never executes — the empty-slice args
///     are inert.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn j_loop<const TW: bool, const STRICT: bool>(
    m: usize, i: usize,
    h_row: &mut [f64], ijp_row: &mut [i32],
    cur_s: &mut [f64], prev_s: &[f64],
    ogcp2_s: &[f64], fgcp2_s: &[f64],
    mj_s: &mut [f64], mpj_s: &mut [i32],
    prof2_ngf: &[f64],
    gf1_i: f64, gf1_im1: f64,
    fgcp1_im1: f64, ogcp1_i: f64,
    boundary_tail2: f64, f_ext: f64,
    mi: &mut f64, mpi: &mut i32,
    // warp state (only touched when TW == true):
    fpenalty_shift: f64, warpbase: i32,
    wmrecords: &mut [f64], prevwmrecords: &[f64],
    warpi: &mut [i32], warpj: &mut [i32],
    prevwarpi: &[i32], prevwarpj: &[i32],
    warpis: &mut Vec<i32>, warpjs: &mut Vec<i32>,
    warpn: &mut usize,
) {
    let mut mi_v = *mi;
    let mut mpi_v = *mpi;
    for j in 1..=m {
        // Out-of-bounds positions in nongap_freq correspond to C's
        // gapfreq1[lgth1] / gapfreq2[lgth2] which take on egap-derived
        // values when partA__align is given sgap/egap
        // (boundary.tail{1,2}) and 1.0 otherwise.
        let gf2_j = if j < m {
            // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
            unsafe { *prof2_ngf.get_unchecked(j) }
        } else { boundary_tail2 };
        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        let gf2_jm1 = unsafe { *prof2_ngf.get_unchecked(j - 1) };

        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        let prevw_jm1 = unsafe { *prev_s.get_unchecked(j - 1) };
        let mut wm = prevw_jm1;
        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        unsafe { *ijp_row.get_unchecked_mut(j) = 0; }

        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        let g_jskip = unsafe { fmadd(*fgcp2_s.get_unchecked(j - 1), gf1_i, mi_v) };
        if g_jskip > wm {
            wm = g_jskip;
            // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
            unsafe { *ijp_row.get_unchecked_mut(j) = -(j as i32 - mpi_v); }
        }

        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        let g = unsafe { fmadd(*ogcp2_s.get_unchecked(j), gf1_im1, prevw_jm1) };
        let mi_update = if STRICT { g > mi_v } else { g >= mi_v };
        if mi_update {
            mi_v = g;
            mpi_v = (j - 1) as i32;
        }
        // C `Salignmm.c:1933`: `mi += fpenalty_ex;` — unconditional.
        mi_v += f_ext;

        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        let mj_j = unsafe { *mj_s.get_unchecked(j) };
        let g_iskip = fmadd(fgcp1_im1, gf2_j, mj_j);
        if g_iskip > wm {
            wm = g_iskip;
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe {
                *ijp_row.get_unchecked_mut(j) =
                    i as i32 - *mpj_s.get_unchecked(j);
            }
        }

        let g = fmadd(ogcp1_i, gf2_jm1, prevw_jm1);
        let mj_update = if STRICT { g > mj_j } else { g >= mj_j };
        if mj_update {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe {
                *mj_s.get_unchecked_mut(j) = g;
                *mpj_s.get_unchecked_mut(j) = (i - 1) as i32;
            }
        }
        // C `Salignmm.c:1953`: `m[j] += fpenalty_ex;` — unconditional.
        // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
        unsafe { *mj_s.get_unchecked_mut(j) += f_ext; }

        // Warp candidate (`Salignmm.c:1957-2003`). `if TW` is a
        // codegen-time choice; LLVM strips this entire block in the
        // TW=false specialisation.
        if TW {
            // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
            let pwi_jm1 = unsafe { *prevwarpi.get_unchecked(j - 1) };
            // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
            let pwj_jm1 = unsafe { *prevwarpj.get_unchecked(j - 1) };
            // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
            let pwm_jm1 = unsafe { *prevwmrecords.get_unchecked(j - 1) };
            let fpenalty_tmp = fpenalty_shift
                + f_ext * ((i as i32 - pwi_jm1) as f64
                         + (j as i32 - pwj_jm1) as f64);
            let g = pwm_jm1 + fpenalty_tmp;
            if g > wm {
                if *warpn > 0
                    // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
                    && pwi_jm1 == unsafe { *warpis.get_unchecked(*warpn - 1) }
                    // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
                    && pwj_jm1 == unsafe { *warpjs.get_unchecked(*warpn - 1) }
                {
                    // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
                    unsafe { *ijp_row.get_unchecked_mut(j) = warpbase + (*warpn as i32) - 1; }
                } else {
                    // SAFETY: in-bounds raw-pointer/slice access verified by caller dimension and alignment invariants.
                    unsafe { *ijp_row.get_unchecked_mut(j) = warpbase + (*warpn as i32); }
                    warpis.push(pwi_jm1);
                    warpjs.push(pwj_jm1);
                    *warpn += 1;
                }
                wm = g;
            }
        }

        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            let c = cur_s.get_unchecked_mut(j);
            *c += wm;
            *h_row.get_unchecked_mut(j) = *c;
        }

        // Update wmrecords[j] / warpi[j] / warpj[j] (`Salignmm.c:1987-1998`).
        // TW=false strips this whole block too.
        if TW {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe {
                let wmr_jm1 = *wmrecords.get_unchecked(j - 1);
                let wmr_j = wmrecords.get_unchecked_mut(j);
                if wmr_jm1 > *wmr_j {
                    *wmr_j = wmr_jm1;
                    *warpi.get_unchecked_mut(j) = *warpi.get_unchecked(j - 1);
                    *warpj.get_unchecked_mut(j) = *warpj.get_unchecked(j - 1);
                }
                let curm = *cur_s.get_unchecked(j);
                if curm > *wmr_j {
                    *wmr_j = curm;
                    *warpi.get_unchecked_mut(j) = i as i32;
                    *warpj.get_unchecked_mut(j) = j as i32;
                }
            }
        }
    }
    *mi = mi_v;
    *mpi = mpi_v;
}

/// Read-only view of a per-cell importance matrix `impmtx[i][j]` for the
/// profile DP. The DP only ever reads `impmtx[i][0]`, `impmtx[0][j]` and
/// whole rows `impmtx[i][0..m]`, so the matrix does not have to be a
/// `Vec<Vec<f64>>`: a pooled flat buffer (`Flat`) or a gathered window of
/// a larger flat matrix (`Gather`, C's `imp_match_out_vead_gapmap`,
/// `partSalignmm.c:71-83`) gives the DP the same `f64` values, added in
/// the same order, without allocating one row per DP row.
#[derive(Clone, Copy)]
pub enum ImpMtx<'a> {
    /// One `Vec` per row (ragged rows allowed; the original API).
    Rows(&'a [Vec<f64>]),
    /// Dense row-major `rows x cols`.
    Flat { data: &'a [f64], rows: usize, cols: usize },
    /// Cell `(i, j)` is `data[row_idx[i] * stride + col_idx[j]]`.
    Gather { data: &'a [f64], stride: usize, row_idx: &'a [usize], col_idx: &'a [usize] },
}

impl<'a> ImpMtx<'a> {
    #[inline]
    pub fn nrows(&self) -> usize {
        match *self {
            ImpMtx::Rows(r) => r.len(),
            ImpMtx::Flat { rows, .. } => rows,
            ImpMtx::Gather { row_idx, .. } => row_idx.len(),
        }
    }
    /// Length of row `i`.
    #[inline]
    pub fn ncols(&self, i: usize) -> usize {
        match *self {
            ImpMtx::Rows(r) => r[i].len(),
            ImpMtx::Flat { cols, .. } => cols,
            ImpMtx::Gather { col_idx, .. } => col_idx.len(),
        }
    }
    /// `impmtx[i][j]`; panics when out of range, like indexing the rows.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        match *self {
            ImpMtx::Rows(r) => r[i][j],
            ImpMtx::Flat { data, rows, cols } => {
                assert!(i < rows && j < cols, "ImpMtx::Flat index out of range");
                data[i * cols + j]
            }
            ImpMtx::Gather { data, stride, row_idx, col_idx } => {
                data[row_idx[i] * stride + col_idx[j]]
            }
        }
    }
    /// `out[j] += impmtx[i][j]` for `j < min(m, row length)`, in increasing
    /// `j` -- the DP's per-row `imp_match_out_vead`.
    #[inline]
    fn add_row_into(&self, i: usize, out: &mut [f64], m: usize) {
        match *self {
            ImpMtx::Rows(r) => {
                let row = &r[i];
                for j in 0..m.min(row.len()) {
                    out[j] += row[j];
                }
            }
            ImpMtx::Flat { data, cols, .. } => {
                let row = &data[i * cols..(i + 1) * cols];
                for j in 0..m.min(cols) {
                    out[j] += row[j];
                }
            }
            ImpMtx::Gather { data, stride, row_idx, col_idx } => {
                let base = row_idx[i] * stride;
                let row = &data[base..base + stride];
                for j in 0..m.min(col_idx.len()) {
                    out[j] += row[col_idx[j]];
                }
            }
        }
    }
}

pub fn profile_align_imp_multimtx(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    impmtx: Option<&[Vec<f64>]>,
    strict_part_tiebreak: bool,
    boundary: BoundaryFreqs,
    multi: Option<&crate::multimtx::MultiMtx>,
) -> Alignment {
    profile_align_imp_view(
        prof1, prof2, matrix, gap, head_gap, tail_gap,
        impmtx.map(ImpMtx::Rows), strict_part_tiebreak, boundary, multi,
    )
}

/// Zero-copy borrowed slice view of a [`Profile`] (with optional override of
/// the last column's `fgcp` for `Falign` segment boundaries).
#[derive(Clone, Copy)]
struct ProfileSlice<'a> {
    freqs: &'a [Vec<f64>],
    nongap_freq: &'a [f64],
    ogcp: &'a [f64],
    fgcp: &'a [f64],
    tail_fgcp: Option<f64>,
    length: usize,
    nalphabets: usize,
}

impl<'a> ProfileSlice<'a> {
    #[inline]
    fn full(p: &'a Profile) -> Self {
        Self {
            freqs: &p.freqs[..p.length],
            nongap_freq: &p.nongap_freq[..p.length],
            ogcp: &p.ogcp[..p.length],
            fgcp: &p.fgcp[..p.length],
            tail_fgcp: None,
            length: p.length,
            nalphabets: p.nalphabets,
        }
    }

    #[inline]
    fn sub(p: &'a Profile, start: usize, end: usize) -> Self {
        let end = end.min(p.length);
        let start = start.min(end);
        let len = end - start;
        let tail_fgcp = if len > 0 && end < p.length {
            Some(p.gap_freq[end - 1])
        } else {
            None
        };
        Self {
            freqs: &p.freqs[start..end],
            nongap_freq: &p.nongap_freq[start..end],
            ogcp: &p.ogcp[start..end],
            fgcp: &p.fgcp[start..end],
            tail_fgcp,
            length: len,
            nalphabets: p.nalphabets,
        }
    }

    #[inline]
    fn fgcp_at(&self, i: usize) -> f64 {
        if i + 1 == self.length {
            self.tail_fgcp.unwrap_or(self.fgcp[i])
        } else {
            self.fgcp[i]
        }
    }
}

/// [`profile_align_imp_multimtx`] taking the importance matrix as an
/// [`ImpMtx`] view (flat / gathered buffers, no per-row allocation).
pub fn profile_align_imp_view(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    impmtx: Option<ImpMtx<'_>>,
    strict_part_tiebreak: bool,
    boundary: BoundaryFreqs,
    multi: Option<&crate::multimtx::MultiMtx>,
) -> Alignment {
    if prof1.length == 0 || prof2.length == 0 {
        return Alignment::against_gaps(prof1.length, prof2.length);
    }
    if gap.legacy_gap_cost {
        let p1 = legacy_gap_profile(prof1);
        let p2 = legacy_gap_profile(prof2);
        let mut gap_clean = gap.clone();
        gap_clean.legacy_gap_cost = false;
        return profile_align_slice_view(
            ProfileSlice::full(&p1), ProfileSlice::full(&p2),
            matrix, &gap_clean, head_gap, tail_gap, impmtx,
            strict_part_tiebreak, BoundaryFreqs::default(), None,
        );
    }
    profile_align_slice_view(
        ProfileSlice::full(prof1), ProfileSlice::full(prof2),
        matrix, gap, head_gap, tail_gap, impmtx,
        strict_part_tiebreak, boundary, multi,
    )
}

#[allow(clippy::too_many_arguments)]
fn profile_align_slice_view(
    prof1: ProfileSlice<'_>,
    prof2: ProfileSlice<'_>,
    matrix: &[Vec<f64>],
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    impmtx: Option<ImpMtx<'_>>,
    strict_part_tiebreak: bool,
    boundary: BoundaryFreqs,
    multi: Option<&crate::multimtx::MultiMtx>,
) -> Alignment {
    let n = prof1.length;
    let m = prof2.length;

    if n == 0 || m == 0 {
        return Alignment::against_gaps(n, m);
    }

    if gap.legacy_gap_cost {
        let ones1 = vec![1.0f64; n];
        let ones2 = vec![1.0f64; m];
        let s1 = ProfileSlice { nongap_freq: &ones1, ..prof1 };
        let s2 = ProfileSlice { nongap_freq: &ones2, ..prof2 };
        let mut gap_clean = gap.clone();
        gap_clean.legacy_gap_cost = false;
        return profile_align_slice_view(
            s1, s2, matrix, &gap_clean, head_gap, tail_gap, impmtx,
            strict_part_tiebreak, BoundaryFreqs::default(), None,
        );
    }

    // Take all per-call scratch from the thread-local pool. The Vecs are
    // pre-allocated from prior calls, sized to whatever the largest input
    // on this thread has been so far. We then `clear()` + `push` or
    // `resize` each one as needed; the underlying buffer is reused when
    // the capacity already fits. Matches the C `A__align` static-TLS
    // amortisation. Put back into the pool at the bottom of the function.
    //
    // The eight rows the inner loop walks column by column (`ogcp2`,
    // `fgcp2`, `ngf2`, `currentw`, `previousw`, `mj`, `mpj` and the
    // reused row of `h`) are windows of their pooled buffers that start
    // on distinct offsets within a 4 KiB page (`pool::coloured_window`),
    // so the loop's stores and loads never share their low address bits
    // whatever addresses the allocator handed out.
    let DpScratch {
        mut ogcp1, mut fgcp1, ogcp2: mut ogcp2_buf, fgcp2: mut fgcp2_buf,
        mut initverticalw, currentw: mut currentw_buf, previousw: mut previousw_buf,
        mut lastverticalw,
        mj: mut mj_buf, mpj: mut mpj_buf, ngf2: mut ngf2_buf, mut scarr, mut dense_cpmx2, mut bcarr,
        cpmx1_sparse_offsets, cpmx1_sparse_entries,
        mut cpmx2_sparse_offsets, mut cpmx2_sparse_entries,
        mut wmrecords, mut prevwmrecords,
        mut warpi, mut warpj, mut prevwarpi, mut prevwarpj,
        mut warpis, mut warpjs,
    } = DP_SCRATCH.with_borrow_mut(std::mem::take);

    // Compute position-specific gap cost profiles matching C's formula:
    // ogcp[i] = 0.5 * (1.0 - opening_count[i]) * penalty * nongap_freq[i]
    // fgcp[i] = 0.5 * (1.0 - closing_count[i]) * penalty * nongap_freq[i]
    //
    // C allocates these arrays with size lgth+2 (via AllocateFloatVec),
    // so positions beyond the profile length are 0.0 (from calloc).
    // The DP loop accesses ogcp2[j] where j goes 1..lgth2, so the last
    // element accessed is ogcp2[lgth2] = 0.0. We add a trailing 0.0
    // to match this behavior. Pooled — `clear()` releases stale contents
    // but keeps the heap buffer; `push` reuses capacity when sufficient.
    let penalty = gap.open;
    ogcp1.clear(); ogcp1.reserve(n + 1);
    for i in 0..n { ogcp1.push(0.5 * (1.0 - prof1.ogcp[i]) * penalty * prof1.nongap_freq[i]); }
    ogcp1.push(0.0); // C's calloc padding
    fgcp1.clear(); fgcp1.reserve(n + 1);
    for i in 0..n { fgcp1.push(0.5 * (1.0 - prof1.fgcp_at(i)) * penalty * prof1.nongap_freq[i]); }
    fgcp1.push(0.0);
    let at = crate::pool::coloured_window(&mut ogcp2_buf, m + 1, 0.0, 0);
    let ogcp2: &mut [f64] = &mut ogcp2_buf[at..at + m + 1];
    for j in 0..m { ogcp2[j] = 0.5 * (1.0 - prof2.ogcp[j]) * penalty * prof2.nongap_freq[j]; }
    ogcp2[m] = 0.0;
    let at = crate::pool::coloured_window(&mut fgcp2_buf, m + 1, 0.0, 1);
    let fgcp2: &mut [f64] = &mut fgcp2_buf[at..at + m + 1];
    for j in 0..m { fgcp2[j] = 0.5 * (1.0 - prof2.fgcp_at(j)) * penalty * prof2.nongap_freq[j]; }
    fgcp2[m] = 0.0;
    let at = crate::pool::coloured_window(&mut ngf2_buf, m + 1, 0.0, 2);
    let ngf2: &mut [f64] = &mut ngf2_buf[at..at + m + 1];
    ngf2[..m].copy_from_slice(&prof2.nongap_freq[..m]);
    ngf2[m] = boundary.tail2;

    let hgf1: f64 = boundary.head1;
    let hgf2: f64 = boundary.head2;
    let gf1_0 = prof1.nongap_freq.first().copied().unwrap_or(1.0);
    let gf2_0 = prof2.nongap_freq.first().copied().unwrap_or(1.0);
    let nalpha = prof1.nalphabets.min(prof2.nalphabets).min(matrix.len());

    let simd_enabled = crate::simd_dp::simd_dp_enabled();
    let simd_check = crate::simd_dp::simd_dp_check();
    let fused4 = crate::simd_dp::fused4_enabled();
    let use_mrowblk = simd_enabled && multi.is_none() && nalpha <= 32 && m >= 8;
    let mut cpmx2_sparse_built = false;
    if use_mrowblk {
        dense_cpmx2.build(prof2.freqs, m, nalpha);
    } else if multi.is_none() {
        build_sparse_cpmx(
            prof2.freqs, m, nalpha,
            &mut cpmx2_sparse_offsets, &mut cpmx2_sparse_entries,
        );
        cpmx2_sparse_built = true;
    }

    if scarr.len() < nalpha {
        scarr.resize(nalpha, 0.0);
    }

    // `match_calc_row_into` (module-level helper below) computes the
    // batch match-score row for row index `row_pos`, writing into
    // `output[0..m]`. Reusable scratch (`scarr`) is passed in by &mut
    // so the helper doesn't allocate.

    // h matrix (need full for traceback) and ijp.
    //
    // §C.2 path-(1): take these from thread-local pools (the dominant
    // allocations per call — ~3 MB for h, ~1.5 MB for ijp at typical
    // sizes). Grow-only resize, no per-cell zero (every read cell is
    // unconditionally written by the boundary init below or the DP
    // body before any traceback read). The pool is restored at the
    // end of the function before constructing the return value.
    //
    // Flat row-major layout, stride `m + 1`: cell (i, j) is `[i * stride + j]`.
    // One allocation per matrix instead of `n + 1` row Vecs, and the DP body
    // takes each row as a contiguous sub-slice.
    // Grow-only (like the previous per-row pool): a call smaller than its
    // predecessor reuses the buffer without re-zeroing it.
    let stride = m + 1;
    let cells = (n + 1) * stride;
    // The score matrix `h` is write-only except for (a) the last computed
    // row (end-point search / best score below) and (b) the forensic dumps
    // (`RS_H_DUMP`, `RS_DP_CORNER`, `RS_IJP_DUMP_PREFIX`), which print
    // arbitrary cells. C's `A__align` keeps no such matrix (only `ijp` and
    // rolling rows). Without a dump requested, keep one row of `h`
    // (`stride` cells, row index 0) that every DP row overwrites; the
    // values written are unchanged, so the result is bit-identical.
    let keep_full_h = std::env::var_os("RS_H_DUMP").is_some()
        || std::env::var_os("RS_DP_CORNER").is_some()
        || std::env::var_os("RS_IJP_DUMP_PREFIX").is_some();
    let mut h: Vec<f64> = DP_H_POOL.with_borrow_mut(std::mem::take);
    let mut ijp: Vec<i32> = DP_IJP_POOL.with_borrow_mut(std::mem::take);
    // Start of the single reused row (`h_base..h_base + stride`) when the
    // full matrix is not kept; 0 with the full matrix.
    let h_base = if keep_full_h {
        crate::pool::grow_pooled(&mut h, cells, 0.0);
        0
    } else {
        crate::pool::coloured_window(&mut h, stride, 0.0, 7)
    };
    crate::pool::grow_pooled(&mut ijp, cells, 0);

    // initverticalw (C line 776): match_calc(cpmx2pt, cpmx1pt, 0, lgth1, initverticalw)
    // C fills initverticalw[0..lgth1-1] (0-based), then adds gap to [1..lgth1].
    // Result: [0] = pure match score (no gap), [1..n-1] = match + gap, [n] = 0 + gap.
    //
    // NOTE: uses `fmadd` for the same FMA-rounding reason as
    // `match_calc_row` above. Without this, --tm 200 / flat-landscape
    // matrices accumulate 1-ULP boundary differences that flip DP
    // tie-breaks in the first retree pass (§B.2).
    //
    // Pooled: resize-to-fill (n+1 zeros). Entry [n] is C's calloc padding;
    // entries [0..n] are explicitly overwritten by the if/else below.
    initverticalw.clear();
    initverticalw.resize(n + 1, 0.0);
    if let Some(mm) = multi {
        // C `partSalignmm.c:1764-1769`: fillzero + swapped per-class add/del.
        let col = mm.match_col(n);
        initverticalw[..n].copy_from_slice(&col[..n]);
    } else {
        // Pooled boundary-init match buffer (nalpha slots; every slot is
        // overwritten by the `for l` loop before it is read).
        bcarr.clear();
        bcarr.resize(nalpha, 0.0);
        for l in 0..nalpha {
            bcarr[l] = 0.0;
            for j in 0..nalpha {
                bcarr[l] = fmadd(matrix[j][l], prof2.freqs[0][j], bcarr[l]);
            }
        }
        for i in 0..n {
            let mut acc = 0.0f64;
            for (k, &v) in prof1.freqs[i][..nalpha].iter().enumerate() {
                if v != 0.0 {
                    acc = fmadd(bcarr[k], v, acc);
                }
            }
            initverticalw[i] = acc;
        }
    }
    // C: imp_match_out_vead_tate(initverticalw, 0, lgth1) — add impmtx[i][0] to initverticalw[i].
    if let Some(imp) = impmtx {
        for i in 0..n {
            initverticalw[i] += imp.get(i, 0);
        }
    }
    if head_gap {
        for i in 1..=n {
            // C `Salignmm.c:1793`:
            //   initverticalw[i] += (ogcp1[0]*headgapfreq2 + fgcp1[i-1]*gapfreq2pt[0]);
            // Apple clang at -O3 with FP_CONTRACT=on lowers this to:
            //   fmul d3, fgcp1, gapfreq2pt0   ; t1 = fgcp1[i-1] * gf2_0 (plain mul)
            //   fmadd d0, ogcp1, hgf2, d3     ; t2 = ogcp1[0]*hgf2 + t1 (single FMA)
            //   fadd d0, initvert, d0         ; initverticalw += t2 (plain add)
            // The nested-`fmadd` form `fma(C,D, fma(A,B, init))` differs in
            // FP rounding from clang's `init + (A*B + C*D)` order — and that
            // 1-ULP boundary mismatch propagates into refinement DP
            // tie-breaks when `--exp` is non-zero (which adds a per-row
            // `fpenalty_ex * i` term that amplifies the drift). Match
            // clang's order exactly here, identical to the `currentw`
            // init below.
            let t1 = fgcp1[i - 1] * gf2_0;
            let t2 = fmadd(ogcp1[0], hgf2, t1);
            initverticalw[i] += t2;
            // C `Salignmm.c:1795`: `initverticalw[i] += fpenalty_ex * i;`
            initverticalw[i] = fmadd(gap.extend, i as f64, initverticalw[i]);
        }
    }

    // currentw (C line 779): match_calc with prof1 pos 0 vs all prof2 positions.
    // C fills currentw[0..lgth2-1] (0-based), then adds gap to [1..lgth2].
    // Result: [0] = pure match score (no gap), [1..m-1] = match + gap, [m] = 0 + gap.
    // Pooled.
    let at = crate::pool::coloured_window(&mut currentw_buf, m + 1, 0.0, 3);
    let mut currentw: &mut [f64] = &mut currentw_buf[at..at + m + 1];
    currentw.fill(0.0);
    if let Some(mm) = multi {
        let row = mm.match_row(0, m);
        currentw[..m].copy_from_slice(&row[..m]);
    } else {
        bcarr.clear();
        bcarr.resize(nalpha, 0.0);
        let mut row0_done = false;
        #[cfg(target_arch = "x86_64")]
        if use_mrowblk {
            let (rmask, finite) = crate::simd_dp::compute_scarr_and_mask(
                &prof1.freqs[0], matrix, nalpha, &mut bcarr[..nalpha],
            );
            if finite {
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe {
                    crate::simd_dp::mrowblk_avx2(&dense_cpmx2, &bcarr[..nalpha], rmask, &mut currentw[..m]);
                }
                row0_done = true;
            }
        }
        if !row0_done {
            for l in 0..nalpha {
                bcarr[l] = 0.0;
                for j in 0..nalpha {
                    bcarr[l] = fmadd(matrix[j][l], prof1.freqs[0][j], bcarr[l]);
                }
            }
            if cpmx2_sparse_built {
                for j in 0..m {
                    let mut acc = 0.0f64;
                    let (start, end) = (cpmx2_sparse_offsets[j], cpmx2_sparse_offsets[j + 1]);
                    for &(k, v) in &cpmx2_sparse_entries[start..end] {
                        acc = fmadd(bcarr[k], v, acc);
                    }
                    currentw[j] = acc;
                }
            } else {
                for j in 0..m {
                    let mut acc = 0.0f64;
                    for (k, &v) in prof2.freqs[j][..nalpha].iter().enumerate() {
                        if v != 0.0 {
                            acc = fmadd(bcarr[k], v, acc);
                        }
                    }
                    currentw[j] = acc;
                }
            }
        }
    }
    // §E.1 forensic: dump currentw[0..5] BEFORE imp_match_out_vead so the
    // impmtx[0][·] contribution can be isolated (= post-imp minus pre-imp).
    // Mirrors C `Salignmm.c` `C_INITROW_PREIMP` instrumentation.
    if let Ok(path) = std::env::var("RS_H_DUMP") {
        let shape_ok = std::env::var("RS_H_DUMP_SHAPE")
            .ok()
            .and_then(|s| {
                let parts: Vec<&str> = s.split(',').collect();
                if parts.len() >= 2 {
                    let sn: usize = parts[0].parse().ok()?;
                    let sm: usize = parts[1].parse().ok()?;
                    Some(n == sn && m == sm)
                } else { None }
            })
            .unwrap_or(false);
        if shape_ok {
            use std::io::Write;
            if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                let lim = m.min(5);
                let _ = write!(fp, "R_INITROW_PREIMP");
                for k in 0..lim { let _ = write!(fp, " {:.17e}", currentw[k]); }
                let _ = writeln!(fp);
            }
        }
    }
    // C: imp_match_out_vead(currentw, 0, lgth2) — add impmtx[0][j] to currentw[j].
    if let Some(imp) = impmtx {
        for j in 0..m {
            currentw[j] += imp.get(0, j);
        }
    }
    if head_gap {
        for j in 1..=m {
            // C `Salignmm.c:1747`:
            //   currentw[j] += (ogcp2[0]*headgapfreq1 + fgcp2[j-1]*gapfreq1pt[0]);
            // Apple clang at -O3 with FP_CONTRACT=on lowers this to:
            //   fmul d3, fgcp2, gapfreq1pt0   ; t1 = fgcp2[j-1] * gapfreq1pt[0] (plain mul)
            //   fmadd d0, ogcp2, hgf1, d3     ; t2 = ogcp2[0]*hgf1 + t1 (single FMA)
            //   fadd d0, currentw, d0         ; currentw += t2 (plain add)
            let t1 = fgcp2[j - 1] * gf1_0;
            let t2 = fmadd(ogcp2[0], hgf1, t1);
            currentw[j] += t2;
            // C `Salignmm.c:1749`: `currentw[j] += fpenalty_ex * j;`
            currentw[j] = fmadd(gap.extend, j as f64, currentw[j]);
        }
    }

    h[h_base..=h_base + m].copy_from_slice(&currentw[..=m]);
    if keep_full_h {
        for i in 0..=n { h[i * stride] = initverticalw[i]; }
    } else {
        h[h_base] = initverticalw[0];
    }

    // Pooled. The DP body reads mj[j] / mpj[j] only for j in 1..=m, so
    // mj[0]/mpj[0] never matter. mj[1..=m] is initialised by the loop
    // immediately below; mpj[1..=m] gets written there too.
    let at = crate::pool::coloured_window(&mut mj_buf, m + 1, 0.0, 5);
    let mj: &mut [f64] = &mut mj_buf[at..at + m + 1];
    mj.fill(f64::NEG_INFINITY);
    let at = crate::pool::coloured_window(&mut mpj_buf, m + 1, 0, 6);
    let mpj: &mut [i32] = &mut mpj_buf[at..at + m + 1];
    mpj.fill(0);
    for j in 1..=m {
        let gf2_jm1 = prof2.nongap_freq.get(j - 1).copied().unwrap_or(0.0);
        // FMA: same rationale as the inner DP gap-candidate computations
        // above (see line 655). Without FMA the column tracker `mj[j]`
        // starts 1-ULP off C's value for flat-landscape matrices (TM
        // PAM 200), and that drift propagates into tie-break decisions.
        mj[j] = fmadd(ogcp1[1], gf2_jm1, currentw[j - 1]);
        mpj[j] = 0;
    }

    // §E.1-style FP-ordering forensic: dump the pre-loop DP state at
    // full %.17e precision so the C/Rust divergence source can be
    // pinned. Gated on RS_H_DUMP + RS_H_DUMP_SHAPE. Mirrors the C-side
    // dumps so each value can be diffed directly by prefix.
    if let Ok(path) = std::env::var("RS_H_DUMP") {
        use std::io::Write;
        let shape_ok = std::env::var("RS_H_DUMP_SHAPE")
            .ok()
            .and_then(|s| {
                let parts: Vec<&str> = s.split(',').collect();
                if parts.len() >= 2 {
                    let sn: usize = parts[0].parse().ok()?;
                    let sm: usize = parts[1].parse().ok()?;
                    Some(n == sn && m == sm)
                } else { None }
            })
            .unwrap_or(false);
        if shape_ok {
            if let Ok(mut fp) = std::fs::OpenOptions::new()
                .create(true).append(true).open(&path)
            {
                fn dump_vec(fp: &mut std::fs::File, label: &str, v: &[f64]) {
                    let _ = write!(fp, "{}", label);
                    for x in v { let _ = write!(fp, " {:.17e}", x); }
                    let _ = writeln!(fp);
                }
                fn dump_scalar(fp: &mut std::fs::File, label: &str, x: f64) {
                    let _ = writeln!(fp, "{} {:.17e}", label, x);
                }
                dump_vec(&mut fp, "R_INITROW", &currentw[..m]);
                dump_vec(&mut fp, "R_INITVERT", &initverticalw[..n]);
                dump_vec(&mut fp, "R_OGCP1", &ogcp1[..n]);
                dump_vec(&mut fp, "R_FGCP1", &fgcp1[..n]);
                dump_vec(&mut fp, "R_OGCP2", &ogcp2[..m]);
                dump_vec(&mut fp, "R_FGCP2", &fgcp2[..m]);
                dump_vec(&mut fp, "R_NONGAP1", &prof1.nongap_freq[..n]);
                dump_vec(&mut fp, "R_NONGAP2", &prof2.nongap_freq[..m]);
                dump_scalar(&mut fp, "R_FPENALTY", penalty);
                dump_scalar(&mut fp, "R_FPENALTY_EX", gap.extend);
                dump_scalar(&mut fp, "R_FPENALTY_SHIFT", gap.shift.unwrap_or(0.0));
                dump_scalar(&mut fp, "R_HGF1", hgf1);
                dump_scalar(&mut fp, "R_HGF2", hgf2);
                dump_vec(&mut fp, "R_MJ_INIT", &mj[1..=m]);
                // impmtx is added to currentw inside the if-let above (line
                // ~963). Dump impmtx[0][0..5] and impmtx[i][0] for a few i
                // to compare against C's imp_match_out_vead behaviour.
                if let Some(imp) = impmtx {
                    if imp.nrows() > 0 {
                        let n0 = imp.ncols(0).min(5);
                        let row0: Vec<f64> = (0..n0).map(|j| imp.get(0, j)).collect();
                        dump_vec(&mut fp, "R_IMP_ROW0_HEAD", &row0);
                    }
                    let nrows = imp.nrows().min(5);
                    let mut col0: Vec<f64> = Vec::with_capacity(nrows);
                    for i in 0..nrows {
                        col0.push(if imp.ncols(i) > 0 { imp.get(i, 0) } else { 0.0 });
                    }
                    dump_vec(&mut fp, "R_IMP_COL0_HEAD", &col0);
                }
                // Verify the cpmx col-0 weight at residue 12 (M) is exactly 1.0
                // for our 1-seq cluster; if not, weight scaling is the source.
                if !prof1.freqs.is_empty() && prof1.freqs[0].len() > 12 {
                    dump_scalar(&mut fp, "R_PROF1_F0_M", prof1.freqs[0][12]);
                }
                if !prof2.freqs.is_empty() && prof2.freqs[0].len() > 12 {
                    dump_scalar(&mut fp, "R_PROF2_F0_M", prof2.freqs[0][12]);
                }
            }
        }
    }

    for i in 0..=n { ijp[i * stride] = i as i32 + 1; }
    for j in 0..=m { ijp[j] = -(j as i32 + 1); }

    // Pooled. previousw is fully overwritten by the i-loop swap (mem::swap
    // with currentw), then index 0 is set from initverticalw[i-1]; the rest
    // is overwritten by match_calc_row. The first iteration's swap makes
    // previousw = (the freshly-built currentw); the initial contents of
    // previousw[1..m] are never read. Zero-fill is cosmetic but cheap.
    let at = crate::pool::coloured_window(&mut previousw_buf, m + 1, 0.0, 4);
    let mut previousw: &mut [f64] = &mut previousw_buf[at..at + m + 1];
    previousw.fill(0.0);
    // lastverticalw[0] is set immediately below; lastverticalw[i] is set
    // each row (`lastverticalw[i] = currentw[m - 1];`). Resize-with-zero
    // is fine.
    lastverticalw.clear();
    lastverticalw.resize(n + 1, 0.0);
    lastverticalw[0] = currentw[m - 1];

    // Warp DP state (`Salignmm.c:1255-1281,1888-2022`). Activates when
    // `gap.shift` is `Some` (penalty_shift_factor < 10 → trywarp = 1). Mirrors
    // the same recurrence already ported into `global.rs` for `G__align11`.
    // Required for `--allowshift` byte-identity in the progressive merge.
    let try_warp = gap.shift.is_some();
    let fpenalty_shift = gap.shift.unwrap_or(0.0);
    let f_ext = gap.extend;
    let warpbase: i32 = (n + m) as i32;
    let neg_warpbase: i32 = -warpbase;
    let mut warpn: usize = 0;
    // Pooled. `warpis` / `warpjs` start empty and grow as warp anchors are
    // discovered; previous-call entries must NOT carry over. `clear()`
    // truncates length to 0 while keeping the heap buffer (capacity), so
    // subsequent `push` calls don't reallocate as long as the anchor count
    // doesn't exceed the high-water mark.
    warpis.clear();
    warpjs.clear();
    // C uses `AllocateFloatVec` (calloc) → zero-init, then explicitly sets
    // `wmrecords[i] = 0.0` / `prevwmrecords[i] = 0.0` (Salignmm.c:1276-1277).
    //
    // Pooled. When `try_warp == false` the inner loop's warp paths are
    // statically gated (TW=false specialisation strips them), so the
    // get_unchecked reads against empty Vecs are never executed. We leave
    // the pooled buffers untouched in that case — no work at all.
    // When `try_warp == true`, resize/fill each buffer (initialising to
    // 0.0 / neg_warpbase as C does).
    if try_warp {
        wmrecords.clear();
        wmrecords.resize(m + 1, 0.0);
        prevwmrecords.clear();
        prevwmrecords.resize(m + 1, 0.0);
        warpi.clear();
        warpi.resize(m + 1, neg_warpbase);
        warpj.clear();
        warpj.resize(m + 1, neg_warpbase);
        prevwarpi.clear();
        prevwarpi.resize(m + 1, neg_warpbase);
        prevwarpj.clear();
        prevwarpj.resize(m + 1, neg_warpbase);
    } else {
        // Force-empty so the inner-loop slices (`&mut wmrecords` etc.) are
        // zero-length. The TW=false specialisation never reads them, but
        // zero-length is the only safe state for a never-read slice.
        wmrecords.clear();
        prevwmrecords.clear();
        warpi.clear();
        warpj.clear();
        prevwarpi.clear();
        prevwarpj.clear();
    }

    // C pads gapfreq1pt[lgth1] = 1.0 and gapfreq2pt[lgth2] = 1.0 (tditeration.c's
    // `for(i=0;i<lgth+1;i++) gapfreq[i] = 1.0 - gapfreq[i];` with calloc'd 0 → 1).
    // Our DP needs these boundary values when i==n or j==m.
    let lasti = if tail_gap { n + 1 } else { n };

    // Row-block match scores. `match_calc_row_into` is a pure function
    // of row `i` of `prof1`, the matrix and `prof2`'s sparse cpmx, and it
    // is about a third of the DP, so on a big matrix (a no-anchor merge
    // of two wide profiles, the serial root path of a large progressive
    // alignment) a block of rows is scored on the pool ahead of the
    // recurrence, which then copies each row in. The scores are the same
    // bytes the per-row call would have written into `currentw`.
    // Only matrices where a block of rows is enough scoring work to
    // amortise a pool dispatch; 64 rows keep the block within ~1 MiB at
    // the widths seen here.
    const PAR_MATCH_CELLS: usize = 1 << 21;
    const MATCH_BLOCK_ROWS: usize = 64;
    let par_match = multi.is_none()
        && n.saturating_mul(m) >= PAR_MATCH_CELLS
        && crate::parallel_enabled();
    let mut match_block: Vec<f64> = Vec::new();
    let mut match_block_start = 0usize;
    let mut match_block_rows = 0usize;

    let dp_all_finite = simd_enabled
        && !try_warp
        && f_ext == 0.0
        && m >= 4
        && n < (1 << 28)
        && m < (1 << 28)
        && penalty.is_finite()
        && boundary.head1.is_finite()
        && boundary.head2.is_finite()
        && boundary.tail1.is_finite()
        && boundary.tail2.is_finite()
        && ogcp1.iter().all(|x| x.is_finite())
        && ogcp2.iter().all(|x| x.is_finite())
        && fgcp1.iter().all(|x| x.is_finite())
        && fgcp2.iter().all(|x| x.is_finite())
        && prof1.nongap_freq[..n].iter().all(|x| x.is_finite())
        && ngf2.iter().all(|x| x.is_finite())
        && initverticalw.iter().all(|x| x.is_finite())
        && currentw.iter().all(|x| x.is_finite());

    let mut tiled_ijp: Option<crate::simd_dp::TiledIjp> = None;
    #[cfg(target_arch = "x86_64")]
    if dp_all_finite
        && use_mrowblk
        && multi.is_none()
        && impmtx.is_none()
        && !keep_full_h
        && !simd_check
        && lasti >= 3
        && crate::simd_dp::should_try_tiled(lasti - 1, m)
        && prof1.freqs[..n]
            .iter()
            .all(|row| row[..nalpha].iter().all(|x| x.is_finite()))
    {
        let nrows = lasti - 1;
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        tiled_ijp = unsafe {
            if strict_part_tiebreak {
                crate::simd_dp::adp_tiled_avx2::<true>(
                    n, m, nrows, nalpha, matrix, prof1.freqs, prof1.nongap_freq,
                    boundary.tail1, &dense_cpmx2, currentw, previousw, mj, mpj, &mut ijp,
                    &ogcp1, &fgcp1, ogcp2, fgcp2, ngf2, &initverticalw, &mut lastverticalw,
                )
            } else {
                crate::simd_dp::adp_tiled_avx2::<false>(
                    n, m, nrows, nalpha, matrix, prof1.freqs, prof1.nongap_freq,
                    boundary.tail1, &dense_cpmx2, currentw, previousw, mj, mpj, &mut ijp,
                    &ogcp1, &fgcp1, ogcp2, fgcp2, ngf2, &initverticalw, &mut lastverticalw,
                )
            }
        };
        if tiled_ijp.is_some() {
            let last_row = if (nrows & 1) == 0 { &currentw[..=m] } else { &previousw[..=m] };
            h[h_base..=h_base + m].copy_from_slice(last_row);
        }
    }

    let mut dp_cancel_hit = false;
    if tiled_ijp.is_none() {
    for i in 1..lasti {
        if (i & 31) == 0 && crate::dp_cancelled() {
            dp_cancel_hit = true;
            break;
        }
        std::mem::swap(&mut previousw, &mut currentw);
        previousw[0] = initverticalw[i - 1];

        let gf1_im1 = prof1.nongap_freq[i - 1];
        let gf1_i = if i < n { prof1.nongap_freq[i] } else { boundary.tail1 };
        let fgcp1_im1 = fgcp1[i - 1];
        let ogcp1_i = ogcp1[i];
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let mut mi = unsafe {
            fmadd(*ogcp2.get_unchecked(1), gf1_im1, *previousw.get_unchecked(0))
        };
        let mut mpi: i32 = 0;

        // Fast path: fuse <= 4 active-letter match scoring straight into the
        // 4-lane AVX2 Hillis-Steele DP loop (eliminating the separate mrowblk
        // store + reload pass on 100% of canonical DNA rows and sparse protein rows).
        #[cfg(target_arch = "x86_64")]
        if dp_all_finite
            && use_mrowblk
            && fused4
            && !par_match
            && !simd_check
            && impmtx.is_none()
            && i < n
            && mi.is_finite()
        {
            let (rmask, finite) = crate::simd_dp::compute_scarr_and_mask(
                &prof1.freqs[i], matrix, nalpha, &mut scarr[..nalpha],
            );
            if finite {
                currentw[0] = initverticalw[i];
                let row_start = i * stride;
                let ijp_row: &mut [i32] = &mut ijp[row_start..row_start + stride];
                if rmask != 0 && rmask.count_ones() <= 4 {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        if strict_part_tiebreak {
                            crate::simd_dp::adp_row_avx2_fused4::<true>(
                                &dense_cpmx2, &scarr[..nalpha], rmask,
                                m, i, ijp_row, currentw, previousw, ogcp2, fgcp2,
                                mj, mpj, ngf2, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                                &mut mi, &mut mpi,
                            );
                        } else {
                            crate::simd_dp::adp_row_avx2_fused4::<false>(
                                &dense_cpmx2, &scarr[..nalpha], rmask,
                                m, i, ijp_row, currentw, previousw, ogcp2, fgcp2,
                                mj, mpj, ngf2, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                                &mut mi, &mut mpi,
                            );
                        }
                    }
                } else {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        crate::simd_dp::mrowblk_avx2(&dense_cpmx2, &scarr[..nalpha], rmask, &mut currentw[..m]);
                    }
                    currentw[m] = 0.0;
                    currentw[0] = initverticalw[i];
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        if strict_part_tiebreak {
                            crate::simd_dp::adp_row_avx2::<true>(
                                m, i, ijp_row, currentw, previousw, ogcp2, fgcp2,
                                mj, mpj, ngf2, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                                &mut mi, &mut mpi,
                            );
                        } else {
                            crate::simd_dp::adp_row_avx2::<false>(
                                m, i, ijp_row, currentw, previousw, ogcp2, fgcp2,
                                mj, mpj, ngf2, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                                &mut mi, &mut mpi,
                            );
                        }
                    }
                }
                if keep_full_h {
                    h[row_start..row_start + stride].copy_from_slice(&currentw[..=m]);
                } else if i == lasti - 1 {
                    h[h_base..=h_base + m].copy_from_slice(&currentw[..=m]);
                }
                lastverticalw[i] = currentw[m - 1];
                continue;
            }
        }

        // Batch match_calc for row i (C line 816: ist+i)
        // Fills currentw[0..m-1]. Position m doesn't exist in prof2.
        if par_match {
            if i >= match_block_start + match_block_rows {
                use rayon::prelude::*;
                if !cpmx2_sparse_built {
                    build_sparse_cpmx(
                        prof2.freqs, m, nalpha,
                        &mut cpmx2_sparse_offsets, &mut cpmx2_sparse_entries,
                    );
                    cpmx2_sparse_built = true;
                }
                match_block_start = i;
                match_block_rows = MATCH_BLOCK_ROWS.min(lasti - i);
                match_block.resize(match_block_rows * m, 0.0);
                let (offsets, entries) = (&cpmx2_sparse_offsets, &cpmx2_sparse_entries);
                let dense_ref = &dense_cpmx2;
                match_block.par_chunks_mut(m).enumerate().for_each(|(r, out)| {
                    let mut row_scarr = vec![0.0f64; nalpha];
                    let rp = match_block_start + r;
                    #[cfg(target_arch = "x86_64")]
                    if use_mrowblk && rp < n {
                        let (rmask, finite) = crate::simd_dp::compute_scarr_and_mask(
                            &prof1.freqs[rp], matrix, nalpha, &mut row_scarr,
                        );
                        if finite {
                            // SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
                            unsafe { crate::simd_dp::mrowblk_avx2(dense_ref, &row_scarr, rmask, out); }
                            return;
                        }
                    }
                    match_calc_row_into(
                        rp, out, &mut row_scarr,
                        None, n, m, nalpha, matrix, prof1.freqs,
                        offsets, entries,
                    );
                });
            }
            let off = (i - match_block_start) * m;
            currentw[..m].copy_from_slice(&match_block[off..off + m]);
        } else {
            let mut mrow_done = false;
            #[cfg(target_arch = "x86_64")]
            if use_mrowblk && i < n {
                let (rmask, finite) = crate::simd_dp::compute_scarr_and_mask(
                    &prof1.freqs[i], matrix, nalpha, &mut scarr[..nalpha],
                );
                if finite {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        crate::simd_dp::mrowblk_avx2(&dense_cpmx2, &scarr[..nalpha], rmask, &mut currentw[..m]);
                    }
                    mrow_done = true;
                }
            }
            if !mrow_done {
                if !cpmx2_sparse_built && multi.is_none() {
                    build_sparse_cpmx(
                        prof2.freqs, m, nalpha,
                        &mut cpmx2_sparse_offsets, &mut cpmx2_sparse_entries,
                    );
                    cpmx2_sparse_built = true;
                }
                match_calc_row_into(
                    i, &mut currentw, &mut scarr[..nalpha],
                    multi, n, m, nalpha, matrix, prof1.freqs,
                    &cpmx2_sparse_offsets, &cpmx2_sparse_entries,
                );
            }
        }
        // C: imp_match_out_vead(currentw, i, lgth2) — add impmtx[i][:] (Salignmm.c:1848).
        if let Some(imp) = impmtx {
            if i < imp.nrows() {
                imp.add_row_into(i, &mut currentw, m);
            }
        }
        currentw[m] = 0.0; // padding: no substitution score beyond prof2
        currentw[0] = initverticalw[i];

        let row_start = i * stride;
        let h_row: &mut [f64] = if keep_full_h {
            &mut h[row_start..row_start + stride]
        } else {
            h[h_base] = initverticalw[i];
            &mut h[h_base..h_base + stride]
        };
        let ijp_row: &mut [i32] = &mut ijp[row_start..row_start + stride];
        let prof2_ngf: &[f64] = ngf2;
        let ogcp2_s: &[f64] = ogcp2;
        let fgcp2_s: &[f64] = fgcp2;
        let mj_s: &mut [f64] = mj;
        let mpj_s: &mut [i32] = mpj;
        let prev_s: &mut [f64] = previousw;
        let cur_s: &mut [f64] = currentw;

        #[cfg(target_arch = "x86_64")]
        let simd_row_ok = dp_all_finite && mi.is_finite();
        #[cfg(not(target_arch = "x86_64"))]
        let simd_row_ok = false;

        if simd_row_ok {
            #[cfg(target_arch = "x86_64")]
            {
                if simd_check {
                    let mut ref_cur = cur_s.to_vec();
                    let mut ref_mj = mj_s.to_vec();
                    let mut ref_mpj = mpj_s.to_vec();
                    let mut ref_ijp = ijp_row.to_vec();
                    let mut ref_h = h_row.to_vec();
                    let mut ref_mi = mi;
                    let mut ref_mpi = mpi;
                    if strict_part_tiebreak {
                        j_loop::<false, true>(
                            m, i, &mut ref_h, &mut ref_ijp, &mut ref_cur, prev_s,
                            ogcp2_s, fgcp2_s, &mut ref_mj, &mut ref_mpj, prof2_ngf,
                            gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, boundary.tail2, f_ext,
                            &mut ref_mi, &mut ref_mpi, fpenalty_shift, warpbase,
                            &mut wmrecords, &prevwmrecords, &mut warpi, &mut warpj,
                            &prevwarpi, &prevwarpj, &mut warpis, &mut warpjs, &mut warpn,
                        );
                        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                        unsafe {
                            crate::simd_dp::adp_row_avx2::<true>(
                                m, i, ijp_row, cur_s, prev_s, ogcp2_s, fgcp2_s,
                                mj_s, mpj_s, prof2_ngf, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                                &mut mi, &mut mpi,
                            );
                        }
                    } else {
                        j_loop::<false, false>(
                            m, i, &mut ref_h, &mut ref_ijp, &mut ref_cur, prev_s,
                            ogcp2_s, fgcp2_s, &mut ref_mj, &mut ref_mpj, prof2_ngf,
                            gf1_i, gf1_im1, fgcp1_im1, ogcp1_i, boundary.tail2, f_ext,
                            &mut ref_mi, &mut ref_mpi, fpenalty_shift, warpbase,
                            &mut wmrecords, &prevwmrecords, &mut warpi, &mut warpj,
                            &prevwarpi, &prevwarpj, &mut warpis, &mut warpjs, &mut warpn,
                        );
                        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                        unsafe {
                            crate::simd_dp::adp_row_avx2::<false>(
                                m, i, ijp_row, cur_s, prev_s, ogcp2_s, fgcp2_s,
                                mj_s, mpj_s, prof2_ngf, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                                &mut mi, &mut mpi,
                            );
                        }
                    }
                    assert_eq!(mi.to_bits(), ref_mi.to_bits(), "DP_CHECK mi mismatch row={i}");
                    assert_eq!(mpi, ref_mpi, "DP_CHECK mpi mismatch row={i}");
                    for j in 1..=m {
                        assert_eq!(cur_s[j].to_bits(), ref_cur[j].to_bits(), "DP_CHECK cur mismatch row={i} col={j}");
                        assert_eq!(mj_s[j].to_bits(), ref_mj[j].to_bits(), "DP_CHECK mj mismatch row={i} col={j}");
                        assert_eq!(mpj_s[j], ref_mpj[j], "DP_CHECK mpj mismatch row={i} col={j}");
                        assert_eq!(ijp_row[j], ref_ijp[j], "DP_CHECK ijp mismatch row={i} col={j}");
                    }
                } else if strict_part_tiebreak {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        crate::simd_dp::adp_row_avx2::<true>(
                            m, i, ijp_row, cur_s, prev_s, ogcp2_s, fgcp2_s,
                            mj_s, mpj_s, prof2_ngf, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                            &mut mi, &mut mpi,
                        );
                    }
                } else {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        crate::simd_dp::adp_row_avx2::<false>(
                            m, i, ijp_row, cur_s, prev_s, ogcp2_s, fgcp2_s,
                            mj_s, mpj_s, prof2_ngf, gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                            &mut mi, &mut mpi,
                        );
                    }
                }
                if keep_full_h || i == lasti - 1 {
                    h_row[..=m].copy_from_slice(&cur_s[..=m]);
                }
            }
        } else {
            match (try_warp, strict_part_tiebreak) {
                (false, false) => j_loop::<false, false>(
                    m, i, h_row, ijp_row, cur_s, prev_s,
                    ogcp2_s, fgcp2_s, mj_s, mpj_s, prof2_ngf,
                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                    boundary.tail2, f_ext,
                    &mut mi, &mut mpi,
                    fpenalty_shift, warpbase,
                    &mut wmrecords, &prevwmrecords,
                    &mut warpi, &mut warpj,
                    &prevwarpi, &prevwarpj,
                    &mut warpis, &mut warpjs, &mut warpn,
                ),
                (false, true) => j_loop::<false, true>(
                    m, i, h_row, ijp_row, cur_s, prev_s,
                    ogcp2_s, fgcp2_s, mj_s, mpj_s, prof2_ngf,
                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                    boundary.tail2, f_ext,
                    &mut mi, &mut mpi,
                    fpenalty_shift, warpbase,
                    &mut wmrecords, &prevwmrecords,
                    &mut warpi, &mut warpj,
                    &prevwarpi, &prevwarpj,
                    &mut warpis, &mut warpjs, &mut warpn,
                ),
                (true, false) => j_loop::<true, false>(
                    m, i, h_row, ijp_row, cur_s, prev_s,
                    ogcp2_s, fgcp2_s, mj_s, mpj_s, prof2_ngf,
                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                    boundary.tail2, f_ext,
                    &mut mi, &mut mpi,
                    fpenalty_shift, warpbase,
                    &mut wmrecords, &prevwmrecords,
                    &mut warpi, &mut warpj,
                    &prevwarpi, &prevwarpj,
                    &mut warpis, &mut warpjs, &mut warpn,
                ),
                (true, true) => j_loop::<true, true>(
                    m, i, h_row, ijp_row, cur_s, prev_s,
                    ogcp2_s, fgcp2_s, mj_s, mpj_s, prof2_ngf,
                    gf1_i, gf1_im1, fgcp1_im1, ogcp1_i,
                    boundary.tail2, f_ext,
                    &mut mi, &mut mpi,
                    fpenalty_shift, warpbase,
                    &mut wmrecords, &prevwmrecords,
                    &mut warpi, &mut warpj,
                    &prevwarpi, &prevwarpj,
                    &mut warpis, &mut warpjs, &mut warpn,
                ),
            }
        }
        lastverticalw[i] = currentw[m - 1];

        // End of row: snapshot wmrecords/warpi/warpj to prev*
        // (`Salignmm.c:2017-2022`, `fltncpy(prevwmrecords, wmrecords, lastj)`
        // where lastj = lgth2 + 1). copy_from_slice lowers to memcpy.
        if try_warp {
            prevwmrecords.copy_from_slice(&wmrecords);
            prevwarpi.copy_from_slice(&warpi);
            prevwarpj.copy_from_slice(&warpj);
        }
    }
    } // if tiled_ijp.is_none()

    let mut ops: Vec<AlignOp> = Vec::new();
    let mut best_score = 0.0f64;
    'traceback: {
    if dp_cancel_hit {
        break 'traceback;
    }
    if let Ok(path) = std::env::var("RS_H_DUMP") {
        use std::io::Write;
        let shape_ok = std::env::var("RS_H_DUMP_SHAPE")
            .ok()
            .and_then(|s| {
                let parts: Vec<&str> = s.split(',').collect();
                if parts.len() == 4 {
                    let sn: usize = parts[0].parse().ok()?;
                    let sm: usize = parts[1].parse().ok()?;
                    Some(n == sn && m == sm)
                } else { None }
            })
            .unwrap_or(false);
        if shape_ok {
            if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                // Dump prof1.freqs[0] and prof2.freqs[0] for input diffing.
                let nalpha = prof1.nalphabets.min(prof2.nalphabets).min(matrix.len());
                let _ = write!(fp, "R_PROF1_F0");
                for k in 0..nalpha { let _ = write!(fp, " {:.17e}", prof1.freqs[0][k]); }
                let _ = writeln!(fp);
                let _ = write!(fp, "R_PROF2_F0");
                for k in 0..nalpha { let _ = write!(fp, " {:.17e}", prof2.freqs[0][k]); }
                let _ = writeln!(fp);
                let _ = write!(fp, "R_MATRIX_R0");
                for k in 0..nalpha { let _ = write!(fp, " {:.17e}", matrix[0][k]); }
                let _ = writeln!(fp);
                // Row 12 = M (col-0 residue of both BB12003 seq3/seq4):
                // if MATRIX_R0 matches but R12 differs, makedynamicmtx is
                // applying a non-uniform shift; if R12 also matches, the
                // divergence is in the match_calc summation order.
                let _ = write!(fp, "R_MATRIX_R12");
                for k in 0..nalpha { let _ = write!(fp, " {:.17e}", matrix[12][k]); }
                let _ = writeln!(fp);
                // EFF cannot be dumped here — profile_align_imp_with_boundary
                // doesn't see the weights vector. They're captured upstream
                // (refinement.rs) into prof.freqs.
                for ii in 1..=n {
                    let _ = write!(fp, "R_H i={}", ii);
                    for jj in 0..m {
                        let _ = write!(fp, " {:.17e}", h[ii * stride + jj]);
                    }
                    let _ = writeln!(fp);
                }
            }
        }
    }

    // Tail gap handling.
    //
    // C has TWO different scan implementations:
    //   - `Atracking` (Salignmm.c:891-925, no-constraint path): strict `>`,
    //     wm initialized BELOW corner, scans row+col EXCLUDING corner with
    //     decreasing indices, then explicit corner fallback. Among tied
    //     cells the HIGHEST index wins; corner wins only if strictly greater.
    //   - `Atracking_localhom` (Salignmm.c:434-457, constraint path): `>=`,
    //     wm initialized to lastverticalw[0], scans col+row INCLUDING corner
    //     with increasing indices. Among tied cells the LATEST update wins
    //     — i.e. the corner (scanned last in the row pass) wins all ties.
    //
    // The progressive merge for L-INS-i / G-INS-i / E-INS-i uses the
    // constraint path (`A__align` with constraint != 0), so we must mirror
    // `Atracking_localhom` when `impmtx` is supplied. The non-constraint
    // path keeps `Atracking` semantics — this was the BL50 step 24 fix.
    //
    // TERMGAPFAC and TERMGAPFAC_EX are both 0.0 (Salignmm.c:12-13), so the
    // additive correction terms drop out.
    // Best end-point score for `!tail_gap` (C stores it in `h[n][m]`).
    let mut best_wm: Option<f64> = None;
    if !tail_gap {
        // Row n-1 is the last row the DP computed (row 0 when n == 1); with
        // the single-row `h` it is the only row kept.
        let last_row_start = if keep_full_h { (n - 1) * stride } else { h_base };
        let last_row_corner = h[last_row_start + m - 1];
        if impmtx.is_some() {
            // Atracking_localhom port: forward scan, `>=`, includes corner.
            let mut wm = lastverticalw[0];
            let mut corner_val = if let Some(t) = tiled_ijp {
                t.get(n, m, &ijp)
            } else {
                ijp[n * stride + m]
            };
            for i in 0..n {
                if lastverticalw[i] >= wm {
                    wm = lastverticalw[i];
                    corner_val = (n - i) as i32;
                }
            }
            for j in 0..m {
                let h_last_j = h[last_row_start + j];
                if h_last_j >= wm {
                    wm = h_last_j;
                    corner_val = -((m - j) as i32);
                }
            }
            if let Some(t) = tiled_ijp {
                t.set(n, m, &mut ijp, corner_val);
            } else {
                ijp[n * stride + m] = corner_val;
            }
            if keep_full_h { h[n * stride + m] = wm; }
            best_wm = Some(wm);
        } else {
            // Atracking port: reverse scan, strict `>`, excludes corner,
            // then corner fallback.
            let mut wm = last_row_corner - 1.0;
            let mut corner_val = if let Some(t) = tiled_ijp {
                t.get(n, m, &ijp)
            } else {
                ijp[n * stride + m]
            };
            for j in (0..m - 1).rev() {
                let g = h[last_row_start + j];
                if g > wm {
                    wm = g;
                    corner_val = -((m - j) as i32);
                }
            }
            for i in (0..n - 1).rev() {
                let g = lastverticalw[i];
                if g > wm {
                    wm = g;
                    corner_val = (n - i) as i32;
                }
            }
            if last_row_corner > wm {
                wm = last_row_corner;
                corner_val = 0;
            }
            if let Some(t) = tiled_ijp {
                t.set(n, m, &mut ijp, corner_val);
            } else {
                ijp[n * stride + m] = corner_val;
            }
            if keep_full_h { h[n * stride + m] = wm; }
            best_wm = Some(wm);
        }
    }

    // Traceback  (C lines 581-617)
    let mut gaptable1 = Vec::new(); // 'o' = content, '-' = gap
    let mut gaptable2 = Vec::new();

    let (mut iin, mut jin) = (n as i32, m as i32);
    let klim = n + m;
    let mut k = 0;
    while k <= klim {
        let (ifi, jfi): (i32, i32);
        let v = if let Some(t) = tiled_ijp {
            t.get(iin as usize, jin as usize, &ijp)
        } else {
            ijp[iin as usize * stride + jin as usize]
        };
        if v >= warpbase {
            // Warp transition (`Salignmm.c:479-482`). Jump to anchor
            // (warpis[idx], warpjs[idx]).
            let idx = (v - warpbase) as usize;
            ifi = warpis[idx];
            jfi = warpjs[idx];
        } else if v < 0 {
            // Deletion: skip columns
            ifi = iin - 1;
            jfi = jin + v;
        } else if v > 0 {
            // Insertion: skip rows
            ifi = iin - v;
            jfi = jin - 1;
        } else {
            // Diagonal
            ifi = iin - 1;
            jfi = jin - 1;
        }

        // C `Salignmm.c:496-514`: handle uninitialized warp source by
        // emitting all remaining iin/jin residues as gaps and exiting.
        if v >= warpbase && ifi == neg_warpbase && jfi == neg_warpbase {
            let mut l = iin;
            while l > 0 {
                l -= 1;
                gaptable1.push(b'o');
                gaptable2.push(b'-');
            }
            let mut l = jin;
            while l > 0 {
                l -= 1;
                gaptable1.push(b'-');
                gaptable2.push(b'o');
            }
            break;
        }

        // Emit gap in prof2 for skipped rows (insertion in prof1).
        // For warp: emit (iin - ifi - 1) cells (no extra for first cell).
        // For non-warp gap-k: emit (k-1) cells, with `l > 1` condition.
        let mut l = iin - ifi;
        while l > 1 {
            gaptable1.push(b'o');
            gaptable2.push(b'-');
            k += 1;
            l -= 1;
        }
        // Emit gap in prof1 for skipped columns (deletion in prof2)
        let mut l = jin - jfi;
        while l > 1 {
            gaptable1.push(b'-');
            gaptable2.push(b'o');
            k += 1;
            l -= 1;
        }

        if iin <= 0 || jin <= 0 { break; }
        // Emit diagonal match
        gaptable1.push(b'o');
        gaptable2.push(b'o');
        k += 1;
        iin = ifi;
        jin = jfi;
    }

    // Convert gaptable (built in reverse) to AlignOps
    gaptable1.reverse();
    gaptable2.reverse();

    ops = Vec::with_capacity(gaptable1.len());
    for k in 0..gaptable1.len() {
        match (gaptable1[k], gaptable2[k]) {
            (b'o', b'o') => ops.push(AlignOp::Match),
            (b'o', b'-') => ops.push(AlignOp::Delete),  // gap in prof2
            (b'-', b'o') => ops.push(AlignOp::Insert),  // gap in prof1
            _ => {}
        }
    }

    // `tail_gap`: the DP's own cell (n, m), i.e. the last computed row.
    best_score = match best_wm {
        Some(w) => w,
        None if keep_full_h => h[n * stride + m],
        None => h[h_base + m],
    };

    if let Ok(f) = std::env::var("RS_DP_CORNER") {
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALL_NO: AtomicUsize = AtomicUsize::new(0);
        let cn = CALL_NO.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
            let corner = h[(n - 1) * stride + m - 1];
            let _ = writeln!(fp, "call={} constraint={} wm={:.18e} h[n-1][m-1]={:.18e} h[n][m]={:.18e}",
                cn, if impmtx.is_some() {1} else {0}, best_score, corner, h[n * stride + m]);
        }
    }
    if let Ok(prefix) = std::env::var("RS_IJP_DUMP_PREFIX") {
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALL_NO2: AtomicUsize = AtomicUsize::new(0);
        let cn = CALL_NO2.fetch_add(1, Ordering::SeqCst);
        let target_call: usize = std::env::var("RS_IJP_DUMP_CALL")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        if cn == target_call {
            let fname = format!("{}_call_{}.txt", prefix, cn);
            if let Ok(mut fp) = std::fs::File::create(&fname) {
                let _ = writeln!(fp, "n={} m={} corner_h={:.18e} best={:.18e}", n, m, h[(n - 1) * stride + m - 1], best_score);
                for i in 0..=n {
                    for j in 0..=m {
                        let c = i * stride + j;
                        let _ = writeln!(fp, "ijp[{}][{}]={} h[{}][{}]={:.18e}", i, j, ijp[c], i, j, h[c]);
                    }
                }
            }
        }
    }

    } // 'traceback
    // Return h/ijp to the thread-local pools so the next call avoids
    // re-allocating them. (See the §C.2 path-(1) comment at the top of
    // the function for rationale.) Swap-in/swap-out matches C
    // `A__align`'s `static TLS` buffer amortisation strategy without
    // breaking determinism — h/ijp are write-then-read inside this
    // function, so stale data carried across calls cannot leak into
    // the alignment.
    DP_H_POOL.with_borrow_mut(|p| std::mem::swap(p, &mut h));
    DP_IJP_POOL.with_borrow_mut(|p| std::mem::swap(p, &mut ijp));

    // Return the scratch Vecs to the thread-local pool too. Each one
    // keeps its current capacity, so the next call on this thread
    // benefits from amortised allocation when input sizes are
    // comparable. We destructured the pool at function entry, so here we
    // only need to put each named local back.
    DP_SCRATCH.with_borrow_mut(|s| {
        *s = DpScratch {
            ogcp1, fgcp1, ogcp2: ogcp2_buf, fgcp2: fgcp2_buf,
            initverticalw, currentw: currentw_buf, previousw: previousw_buf,
            lastverticalw,
            mj: mj_buf, mpj: mpj_buf, ngf2: ngf2_buf, scarr, dense_cpmx2, bcarr,
            cpmx1_sparse_offsets, cpmx1_sparse_entries,
            cpmx2_sparse_offsets, cpmx2_sparse_entries,
            wmrecords, prevwmrecords,
            warpi, warpj, prevwarpi, prevwarpj,
            warpis, warpjs,
        };
    });
    if dp_cancel_hit {
        // Abandoned by the caller (`dp_cancel_scope`): the result is
        // discarded, so any well-formed alignment will do.
        return Alignment::against_gaps(n, m);
    }

    Alignment {
        seq1: Vec::new(),
        seq2: Vec::new(),
        score: best_score,
        operations: ops,
    }
}

/// Pairwise alignment for single-sequence pairs.
///
/// Ports C's `G__align11()` from Galign11.c. Uses character-indexed scoring
/// matrix and flat gap penalties (no position-specific ogcp/fgcp weighting).
/// C uses this instead of MSalignmm when both groups have exactly 1 sequence.
pub fn pairwise_align11(
    seq1: &[u8],
    seq2: &[u8],
    matrix: &[Vec<f64>],
    amino_map: &[u8; 256],
    penalty: f64,
    head_gap: bool,
    tail_gap: bool,
) -> Alignment {
    pairwise_align11_ex(
        seq1, seq2, matrix, amino_map, penalty, 0.0, head_gap, tail_gap,
    )
}

/// Extended form of [`pairwise_align11`] that takes a separate
/// gap-extension penalty (`penalty_ex`, C `fpenalty_ex`). Mirrors
/// C `Galign11.c::G__align11` lines 1362-1384 which add
/// `fpenalty_ex_i` to `mi` and `fpenalty_ex` to `m[j]` after the
/// diagonal update each cell. With `penalty_ex = 0` this is
/// identical to `pairwise_align11`.
///
/// Closes R-1b: without this per-cell gap-extension contribution,
/// `--nofft --exp > 0` diverged from C at tied-trace gap positions
/// (the missing `penalty_ex` accumulation changed which cells were
/// chosen as gap-region maxima).
pub fn pairwise_align11_ex(
    seq1: &[u8],
    seq2: &[u8],
    matrix: &[Vec<f64>],
    amino_map: &[u8; 256],
    penalty: f64,
    penalty_ex: f64,
    head_gap: bool,
    tail_gap: bool,
) -> Alignment {
    let n = seq1.len();
    let m = seq2.len();
    if n == 0 || m == 0 {
        return Alignment { seq1: Vec::new(), seq2: Vec::new(), score: 0.0, operations: Vec::new() };
    }

    let nalpha = matrix.len();

    // match_calc_mtx: score = amino_dynamicmtx[seq1[i]][seq2[j]]
    // Which equals matrix[amino_map[seq1[i]]][amino_map[seq2[j]]]
    let score_pair = |c1: u8, c2: u8| -> f64 {
        let i = amino_map[c1 as usize] as usize;
        let j = amino_map[c2 as usize] as usize;
        if i < nalpha && j < nalpha { matrix[i][j] } else { 0.0 }
    };

    // initverticalw: match_calc_mtx(seq2, seq1, 0, lgth1)
    // C fills initverticalw[0..lgth1-1] (0-based), then adds gap to [1..lgth1].
    // Result: [0] = pure match score (no gap), [1..n-1] = match + gap, [n] = 0 + gap.
    let mut initverticalw = vec![0.0f64; n + 1];
    for i in 0..n {
        initverticalw[i] = score_pair(seq1[i], seq2[0]);
    }
    if head_gap {
        for i in 1..=n {
            initverticalw[i] += penalty; // flat penalty, C line 1180
        }
    }

    // currentw: match_calc_mtx(seq1, seq2, 0, lgth2)
    // C fills currentw[0..lgth2-1] (0-based), then adds gap to [1..lgth2].
    let mut currentw = vec![0.0f64; m + 1];
    for j in 0..m {
        currentw[j] = score_pair(seq1[0], seq2[j]);
    }
    if head_gap {
        for j in 1..=m {
            currentw[j] += penalty; // flat penalty, C line 1188
        }
    }

    // Traceback matrix `ijp`, flat row-major with stride `m + 1`, taken
    // from the same per-thread pool as the profile DP. C `G__align11`
    // and `A__align` share one grow-only `commonIP` int matrix
    // (`Galign11.c:1136-1161`, `Salignmm.c:1416-1425`), and neither
    // keeps a score matrix: the DP only needs the rolling `currentw` /
    // `previousw` rows, and the end-point search reads the last
    // computed row. A full `(n + 1) x (m + 1)` f64 `h` plus per-row
    // `Vec`s for `ijp` cost 12 bytes per cell in `2 (n + 1)` separate
    // allocations per call (~32 MB and ~3000 allocations per 1-vs-1
    // merge at 16S rRNA lengths); their churn kept the peak footprint
    // ~70 MB above C in `--parttree` mode, where no FFT anchoring
    // shortens the DP. Every `ijp` cell read by the traceback is
    // written below before it is read (boundaries, the DP body, and
    // the explicit `(n, m)` reset for `!tail_gap`), so stale pool
    // contents cannot leak into the alignment.
    let stride = m + 1;
    let cells = (n + 1) * stride;
    let mut ijp: Vec<i32> = DP_IJP_POOL.with_borrow_mut(std::mem::take);
    // Same growth policy as the profile DP that shares this pool: drop
    // and re-allocate with a little headroom instead of `realloc`.
    crate::pool::grow_pooled(&mut ijp, cells, 0);

    // m[j] = currentw[j-1], NO ogcp multiplication (C line 1218)
    let mut mj = vec![f64::NEG_INFINITY; m + 1];
    let mut mpj = vec![0i32; m + 1];
    for j in 1..=m {
        mj[j] = currentw[j - 1];
        mpj[j] = 0;
    }

    for i in 0..=n { ijp[i * stride] = i as i32 + 1; }
    for j in 0..=m { ijp[j] = -(j as i32 + 1); }

    let mut previousw = vec![0.0f64; m + 1];
    let mut lastverticalw = vec![0.0f64; n + 1];
    if m > 0 { lastverticalw[0] = currentw[m - 1]; }

    let seq2_idx: Vec<usize> = seq2
        .iter()
        .map(|&c| {
            let idx = amino_map[c as usize] as usize;
            if idx < nalpha { idx } else { usize::MAX }
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    let use_gdp_avx2 = penalty_ex == 0.0
        && crate::simd_dp::simd_dp_enabled()
        && m >= 4
        && n < (1 << 28)
        && m < (1 << 28)
        && penalty.is_finite();

    let lasti = if tail_gap { n + 1 } else { n };
    for i in 1..lasti {
        std::mem::swap(&mut previousw, &mut currentw);
        previousw[0] = initverticalw[i - 1];

        // match_calc_mtx for row i (C line 1252: uses index i, not i-1)
        // C fills currentw[0..lgth2-1]. Position m is padding (0).
        if i < n {
            let r1 = amino_map[seq1[i] as usize] as usize;
            if r1 < nalpha {
                let row = &matrix[r1];
                for j in 0..m {
                    let c2 = seq2_idx[j];
                    currentw[j] = if c2 < nalpha { row[c2] } else { 0.0 };
                }
            } else {
                currentw[..m].fill(0.0);
            }
        } else {
            currentw[..m].fill(0.0);
        }
        currentw[m] = 0.0; // padding: no substitution score beyond seq2
        currentw[0] = initverticalw[i];

        // mi = previousw[0], NO ogcp2 multiplication (C line 1275)
        let mut mi = previousw[0];
        let mut mpi: i32 = 0;

        let fpenalty_ex_i = if i < n { penalty_ex } else { 0.0 };
        let ijp_row = &mut ijp[i * stride..(i + 1) * stride];
        #[cfg(target_arch = "x86_64")]
        if use_gdp_avx2 && mi.is_finite() {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe {
                crate::simd_dp::gdp_row_avx2(
                    m + 1, i, penalty, ijp_row, &mut currentw, &previousw,
                    &mut mj, &mut mpj, &mut mi, &mut mpi,
                );
            }
            if m > 0 { lastverticalw[i] = currentw[m - 1]; }
            continue;
        }
        for j in 1..=m {
            let mut wm = previousw[j - 1];
            ijp_row[j] = 0;

            // Deletion: mi + fpenalty (flat, C line 1306)
            let g = mi + penalty;
            if g > wm {
                wm = g;
                ijp_row[j] = -(j as i32 - mpi);
            }
            // Open from diagonal (C line 1311)
            let g = previousw[j - 1];
            if g >= mi {
                mi = g;
                mpi = (j - 1) as i32;
            }
            // C `Galign11.c:1362-1363`: `mi += fpenalty_ex_i`
            // — per-cell in-row gap extension contribution.
            mi += fpenalty_ex_i;

            // Insertion: m[j] + fpenalty (flat, C line 1325)
            let g = mj[j] + penalty;
            if g > wm {
                wm = g;
                ijp_row[j] = i as i32 - mpj[j];
            }
            // Open from diagonal (C line 1330)
            let g = previousw[j - 1];
            if g >= mj[j] {
                mj[j] = g;
                mpj[j] = (i - 1) as i32;
            }
            // C `Galign11.c:1381-1384`: `if (j < lgth2) m[j] += fpenalty_ex;`
            // — per-cell in-col gap extension contribution, gated on
            // not being the tail column.
            if j < m {
                mj[j] += penalty_ex;
            }

            currentw[j] += wm;
        }
        if m > 0 { lastverticalw[i] = currentw[m - 1]; }
    }

    // Tail gap handling. After the loop `currentw` holds the last computed
    // row: row `n` when `tail_gap` (its cell `m` is the score), otherwise
    // row `n - 1` (row 0 when `n == 1`), which is C's `lasthorizontalw`.
    let score = if tail_gap {
        currentw[m]
    } else {
        let mut wm = lastverticalw[0];
        ijp[n * stride + m] = 0;
        for i in 0..n {
            if lastverticalw[i] >= wm {
                wm = lastverticalw[i];
                ijp[n * stride + m] = (n - i) as i32;
            }
        }
        for j in 0..m {
            if currentw[j] >= wm {
                wm = currentw[j];
                ijp[n * stride + m] = -((m - j) as i32);
            }
        }
        wm
    };

    // Traceback (same ijp format as MSalignmm)
    let mut gaptable1 = Vec::new();
    let mut gaptable2 = Vec::new();
    let (mut iin, mut jin) = (n as i32, m as i32);
    let klim = n + m;
    let mut k = 0;
    while k <= klim {
        let v = ijp[iin as usize * stride + jin as usize];
        let (ifi, jfi): (i32, i32) = if v < 0 {
            (iin - 1, jin + v)
        } else if v > 0 {
            (iin - v, jin - 1)
        } else {
            (iin - 1, jin - 1)
        };
        let mut l = iin - ifi;
        while l > 1 { gaptable1.push(b'o'); gaptable2.push(b'-'); k += 1; l -= 1; }
        let mut l = jin - jfi;
        while l > 1 { gaptable1.push(b'-'); gaptable2.push(b'o'); k += 1; l -= 1; }
        if iin <= 0 || jin <= 0 { break; }
        gaptable1.push(b'o'); gaptable2.push(b'o'); k += 1;
        iin = ifi; jin = jfi;
    }

    gaptable1.reverse();
    gaptable2.reverse();
    let mut ops = Vec::with_capacity(gaptable1.len());
    for k in 0..gaptable1.len() {
        match (gaptable1[k], gaptable2[k]) {
            (b'o', b'o') => ops.push(AlignOp::Match),
            (b'o', b'-') => ops.push(AlignOp::Delete),
            (b'-', b'o') => ops.push(AlignOp::Insert),
            _ => {}
        }
    }

    DP_IJP_POOL.with_borrow_mut(|p| std::mem::swap(p, &mut ijp));

    Alignment { seq1: Vec::new(), seq2: Vec::new(), score, operations: ops }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_setup() -> (Vec<Vec<f64>>, [u8; 256]) {
        let mut mtx = vec![vec![-100.0f64; 5]; 5];
        for i in 0..4 { mtx[i][i] = 100.0; }
        let mut map = [0xFFu8; 256];
        map[b'A' as usize] = 0;
        map[b'C' as usize] = 1;
        map[b'G' as usize] = 2;
        map[b'T' as usize] = 3;
        map[b'-' as usize] = 4;
        (mtx, map)
    }

    #[test]
    fn profile_from_single_sequence() {
        let (_, map) = simple_setup();
        let seqs: Vec<&[u8]> = vec![b"ACGT"];
        let prof = Profile::from_aligned(&seqs, &[1.0], &map, 5);
        assert_eq!(prof.length, 4);
        assert!((prof.freqs[0][0] - 1.0).abs() < 1e-10); // A at pos 0
        assert!((prof.freqs[1][1] - 1.0).abs() < 1e-10); // C at pos 1
    }

    #[test]
    fn profile_match_score_identical() {
        let (mtx, map) = simple_setup();
        let seqs: Vec<&[u8]> = vec![b"ACGT"];
        let prof = Profile::from_aligned(&seqs, &[1.0], &map, 5);
        // Score of position 0 vs position 0 should be 100 (A vs A)
        let score = prof.match_score(0, &prof, 0, &mtx);
        assert!((score - 100.0).abs() < 1e-6);
    }

    #[test]
    fn profile_align_identical() {
        let (mtx, map) = simple_setup();
        let seqs: Vec<&[u8]> = vec![b"ACGT"];
        let prof = Profile::from_aligned(&seqs, &[1.0], &map, 5);
        let gap = GapModel::new(-200.0, -10.0);
        let aln = profile_align(&prof, &prof, &mtx, &gap, true, true);
        assert!((aln.score - 400.0).abs() < 1e-6);
        assert_eq!(aln.operations.len(), 4);
        assert!(aln.operations.iter().all(|op| *op == AlignOp::Match));
    }

    #[test]
    fn profile_with_gaps_reduces_penalty() {
        let (_mtx, map) = simple_setup();
        // Two sequences, one has a gap at position 1
        let seqs: Vec<&[u8]> = vec![b"A-GT", b"ACGT"];
        let prof = Profile::from_aligned(&seqs, &[0.5, 0.5], &map, 5);
        assert!((prof.gap_freq[1] - 0.5).abs() < 1e-10); // 50% gap at pos 1
    }

    #[test]
    fn cpmx_memo_first_call_matches_from_aligned() {
        // Without any prior memo state, from_aligned_with_memo should
        // produce results equivalent to from_aligned (within FP).
        super::reset_cpmx_memo();
        let (_mtx, map) = simple_setup();
        let seqs: Vec<&[u8]> = vec![b"ACGT", b"ACGT", b"AC-T"];
        let w = vec![1.0 / 3.0; 3];
        let p1 = Profile::from_aligned(&seqs, &w, &map, 5);
        let p2 = Profile::from_aligned_with_memo(&seqs, &w, &map, 5, 0, 3, 4);
        // FROM-SCRATCH path → bit-identical to from_aligned.
        for pos in 0..4 {
            for k in 0..5 {
                let a = p1.freqs[pos][k];
                let b = p2.freqs[pos][k];
                assert_eq!(a, b, "freqs[{}][{}]: from_aligned={a:e} memo={b:e}", pos, k);
            }
        }
        for pos in 0..4 {
            assert_eq!(p1.gap_freq[pos], p2.gap_freq[pos]);
            assert_eq!(p1.ogcp[pos], p2.ogcp[pos]);
            assert_eq!(p1.fgcp[pos], p2.fgcp[pos]);
        }
    }

    #[test]
    fn cpmx_memo_incremental_matches_from_scratch_for_extension() {
        // When the memo activates (extension by one sequence), the
        // incremental and from-scratch paths should produce the same
        // mathematical result (modulo 1-ULP FP precision).
        super::reset_cpmx_memo();
        let (_mtx, map) = simple_setup();
        let two_seqs: Vec<&[u8]> = vec![b"ACGT", b"AC-T"];
        let w2 = vec![0.5, 0.5];
        // First call: cluster of 2 sequences.
        let _p2 = Profile::from_aligned_with_memo(
            &two_seqs, &w2, &map, 5, 0 /*firstmem*/, 2 /*icyc*/, 4 /*lgth*/);
        // Second call: cluster of 3 sequences (extends with one more).
        // C's effective normalized weights are 1/3 each. In incremental
        // form (per cpmx_calc_add): new cpmx = old * (1 - 1/3) + 1/3 * delta_new.
        // But we passed prev weights as [0.5, 0.5], so the existing cpmx
        // values match a 2-way profile. To extend, the caller normally
        // re-normalizes weights to sum to 1.0 within the new cluster.
        let three_seqs: Vec<&[u8]> = vec![b"ACGT", b"AC-T", b"AGGT"];
        let w3 = vec![1.0 / 3.0; 3];
        let p3_incr = Profile::from_aligned_with_memo(
            &three_seqs, &w3, &map, 5, 0, 3, 4);
        // Compare to from-scratch on the 3-way cluster.
        let p3_scratch = Profile::from_aligned(&three_seqs, &w3, &map, 5);
        // Note: incremental path uses the old cpmx (built from 2 seqs
        // with weights [0.5,0.5]) scaled by (1 - 1/3) = 2/3, then adds
        // 1/3 * delta_new. The scaled-old equals from-scratch on 2 seqs
        // with weights [0.5*2/3, 0.5*2/3] = [1/3, 1/3]. Plus 1/3 for
        // the 3rd seq. Net: matches from-scratch on 3 seqs with [1/3,
        // 1/3, 1/3]. Mathematically equal; FP-differently arrived at.
        let mut max_diff: f64 = 0.0;
        for pos in 0..4 {
            for k in 0..5 {
                let d = (p3_incr.freqs[pos][k] - p3_scratch.freqs[pos][k]).abs();
                max_diff = max_diff.max(d);
            }
        }
        // Allow up to a few ULP — the incremental path has different
        // FP rounding than from-scratch.
        assert!(max_diff < 1e-14,
            "incremental vs from-scratch diverge by {:.3e}", max_diff);
    }
}

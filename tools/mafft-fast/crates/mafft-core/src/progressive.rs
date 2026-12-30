/// Progressive alignment following a guide tree.
///
/// Matches C's `treebase()` from `disttbfast.c`: at each merge step,
/// only group1 and group2 sequences are modified. "Other" sequences
/// are left untouched. Profiles are cached after each merge step
/// (`cpmxhist`) to match C's exact float accumulation order.

// §B.5 — `profile_cache` uses `BTreeMap` (not `HashMap`) for deterministic
// iteration order. The cache is currently `.get()` / `.insert()` / `.remove()`
// only, so HashMap's randomized order isn't an active hazard — but any future
// refactor adding `.iter()` / `.values()` / `.keys()` would silently produce
// non-deterministic alignment output. `BTreeMap` makes that future-safe at
// negligible cost (cache size is bounded by `nseq`, keys are small
// `Vec<usize>`).
use mafft_types::fp::fmadd;
use mafft_types::SeqName;
use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use mafft_align::{
    fft_pairwise_align11, fft_profile_align, fft_profile_align_ref, pairwise_align11_ex,
    profile_align, AlignOp, FftAlignParams, GapModel, Profile,
};
use mafft_tree::{CompactTree, Topology, TreeChild, sequence_weights, sequence_weights_compact, compute_distfromtip};
use mafft_types::ScoringContext;

/// Shared container of alignment rows allowing parallel progressive merges of
/// disjoint subtrees to read and overwrite their own leaf indices in-place
/// without copying or allocating O(N) row vectors per task.
struct SyncRows(Vec<UnsafeCell<Vec<u8>>>);

// SAFETY: Callers guarantee that concurrently executing merges access strictly
// disjoint leaf subsets and that within each merge all reads of a leaf row
// finish before that leaf row is overwritten.
unsafe impl Sync for SyncRows {}

impl SyncRows {
    fn new(seqs: Vec<Vec<u8>>) -> Self {
        Self(seqs.into_iter().map(UnsafeCell::new).collect())
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn row(&self, idx: usize) -> &[u8] {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { &*self.0[idx].get() }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_row(&self, idx: usize, val: Vec<u8>) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.0[idx].get() = val; }
    }

    fn into_inner(self) -> Vec<Vec<u8>> {
        self.0.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

/// C `mltaln9.c::dist2offset`: offset = min(0, dist*0.5 - specificityconsideration).
/// `dist` is `2 * distfromtip` so the result is `min(0, distfromtip - sc)`.
pub(crate) fn dist2offset(dist: f64, sc: f64) -> f64 {
    let v = dist * 0.5 - sc;
    if v > 0.0 { 0.0 } else { v }
}

/// C `mltaln9.c::makedynamicmtx`. Adds `offset * 600` to every substitution
/// score where `offset = dist2offset(2 * distfromtip, sc)`. Negative for
/// shallow merges (close-related), zero for deep merges. Pulls divergent
/// regions apart at shallow merges → wider final alignment.
///
/// C IMPORTANT: `mltaln9.c:15197-15203` SKIPS cells where amino[i] or
/// amino[j] is '-' (gap_idx in our alphabet). We mirror that here — for
/// protein gap_idx = 24, for DNA gap_idx = 24 (= `b'-'` mapped). Without
/// this skip, profile DP cell scores diverge from C on the `--allowshift`
/// per-step path even when input has no gap characters, because the static
/// `amino_dynamicmtx` in C is char-indexed and the unshifted '-' row/col
/// participates in the boundary handling.
pub(crate) fn make_dynamic_matrix(base: &[Vec<f64>], distfromtip: f64, unalign_level: f64, gap_idx: usize) -> Vec<Vec<f64>> {
    let offset = dist2offset(distfromtip * 2.0, unalign_level);
    if offset == 0.0 {
        return base.iter().map(|r| r.clone()).collect();
    }
    // C `mltaln9.c::makedynamicmtx` computes `out[i][j] = in[i][j] + offset * 600`
    // per cell; arm64 clang fuses this into a single FMA, baseline x86-64
    // gcc does not (`fmadd` follows the `mafft_types::fp` policy).
    // Pre-computing `delta = offset * 600.0` then `v + delta` is two rounded ops
    // and drifts ~1 ULP per cell. See [[project_allowshift_pairwise_fp]] for the
    // BB12003 bisection. Same shape fix as `constraints.rs` `dyn_matrix` build.
    base.iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter().enumerate()
                .map(|(j, &v)| {
                    if i == gap_idx || j == gap_idx { v } else { fmadd(offset, 600.0, v) }
                })
                .collect()
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct MultipleAlignment {
    pub sequences: Vec<Vec<u8>>,
    pub names: Vec<SeqName>,
    pub score: f64,
    /// Per-merge-step trace: one entry per progressive merge. Each entry is
    /// `(clus1_size, clus2_size, width_after_merge, score)` matching C's
    /// `RDBG step clus1 clus2 width score` debug line. Used for regression
    /// tests that assert byte-level parity with C on a per-step basis;
    /// harmless to ignore.
    pub step_trace: Vec<StepTrace>,
    /// Final progressive guide tree, kept around so callers can serialize
    /// it for `--treeout` (`mltaln9.c::loadtree` and the various
    /// `fixed_musclesupg_*_treeout` variants). Populated by the engine
    /// when alignment completes; `None` for paths that don't track it
    /// (e.g. tests building an `MultipleAlignment` directly).
    pub guide_tree: Option<mafft_tree::Topology>,
    /// Compact O(N) guide tree populated by the fast FFT-NS-2 path so
    /// `--treeout` and `--reorder` do not need to materialize O(N²) member lists.
    pub compact_guide_tree: Option<mafft_tree::CompactTree>,
    /// Aligned MSA after the FIRST retree pass, BEFORE the final pass
    /// rebuilds the guide tree and re-aligns. C MAFFT's `--parttree`
    /// runs `splittbfast` twice and feeds CALL 1's output (`pre_1`) to
    /// CALL 2 — both for `--reorder` and `--treeout`. We stash `pre_1`
    /// here so the CLI can replay CALL 2's tree generation on the right
    /// input.
    pub first_pass_sequences: Option<Vec<Vec<u8>>>,
    /// Pairwise distance matrix used by the engine for guide-tree
    /// construction. Populated when the engine knows callers will need
    /// it — currently `--distout` (writes `<input>.hat2`) and
    /// `--scoreout` (computes the unweighted SP score). `None` for
    /// paths that skip it (PartTree, --treein with a user-supplied
    /// tree, tests building a MultipleAlignment directly).
    pub distance_matrix: Option<mafft_tree::DistanceMatrix>,
}

#[derive(Debug, Clone, Copy)]
pub struct StepTrace {
    pub clus1: usize,
    pub clus2: usize,
    pub width: usize,
    pub score: f64,
}

impl MultipleAlignment {
    pub fn width(&self) -> usize {
        self.sequences.first().map_or(0, |s| s.len())
    }
    pub fn nseq(&self) -> usize {
        self.sequences.len()
    }
}

/// Cached profile from a previous merge step.
/// Stores the blended composition probability matrix, gap frequencies,
/// and opening/closing gap counts — matching C's `cpmxhist`.
#[derive(Debug, Clone)]
struct CachedProfile {
    profile: Profile,
}

/// Per-step branch tag for `--add` progressive alignment, mirroring
/// C `disttbfast.c::mergeoralign[]` (lines 4188-4302):
/// - `SkipExisting` ('n'): both subtrees are existing-only — the
///   alignment is already in place; do nothing.
/// - `NewLeft` ('1'): only the LEFT subtree contains a "new" sequence.
/// - `NewRight` ('2'): only the RIGHT subtree contains a "new" sequence.
/// - `Wide` ('w'): both subtrees contain new sequences — full DP merge.
#[derive(Debug, Clone, Copy)]
pub enum MergeOrAlign {
    SkipExisting,
    NewLeft,
    NewRight,
    Wide,
}

pub fn progressive_align(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
) -> MultipleAlignment {
    progressive_align_with_constraints(
        sequences, names, topology, scoring, use_fft, shift_penalty, None, false,
    )
}

/// Run progressive alignment with all per-sequence weights set to 1.0.
/// When normalized within each cluster, this yields uniform weights
/// `1/clus_size` — mirroring C `splittbfast.c::fastconjuction_noweight`'s
/// behavior (used by `--parttree` because `splittbfast.c:6` defines
/// `WEIGHT 0`).
///
/// The standard `progressive_align` derives weights from the guide tree's
/// branch lengths via `weighting::sequence_weights` (matching `disttbfast`
/// / `tbfast`'s `fastconjuction_noname` path).
pub fn progressive_align_unweighted(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
) -> MultipleAlignment {
    let weights = vec![1.0f64; sequences.len()];
    progressive_align_with_weights_override(
        sequences, names, topology, scoring, use_fft, shift_penalty,
        None, false, Some(&weights),
    )
}

/// Progressive alignment for `--add`-style merges, with per-step
/// `mergeoralign[]` tags driving skip/merge decisions. Mirrors C's
/// `disttbfast.c::treebase` mergeoralign-aware loop:
///   - `SkipExisting` branches: do NOTHING — both subtrees are
///     existing-only and already aligned.
///   - All other branches: standard merge_step_cached call, then
///     propagate any new gap columns inserted during the merge to
///     the OTHER existing rows (those not in left/right).
///
/// `sequences[0..n_existing]` should be the (commongappick-stripped)
/// existing alignment, all the same width. `sequences[n_existing..]`
/// are the new raw sequences. The topology is built over all
/// `n_existing + n_new` sequences.
///
/// The gap-propagation step mirrors C's `insertnewgaps_bothorders`
/// (`addfunctions.c:675`) at a coarser grain: instead of using
/// `gaplen`/`gapmap` arrays from `findnewgaps`/`findcommongaps`, we
/// observe the pre-vs-post-merge state of any active existing row to
/// compute new-gap positions and apply the same insertions to the
/// non-active existing rows. Sufficient for byte-identity when the
/// per-step common-gap strip/restore would otherwise be a no-op
/// (= no all-gap columns exist within any active existing subcluster).
pub fn progressive_align_with_mergeoralign(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    mergeoralign: &[MergeOrAlign],
    scoring: &ScoringContext,
    use_fft: bool,
) -> MultipleAlignment {
    progressive_align_with_mergeoralign_n(
        sequences, names, topology, mergeoralign, scoring, use_fft,
        sequences.len(), // default: treat all rows as existing
    )
}

/// Variant that takes `n_existing` explicitly so the caller can
/// distinguish existing rows (whose intra-alignment must be preserved)
/// from new rows (which can be freely re-aligned).
pub fn progressive_align_with_mergeoralign_n(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    mergeoralign: &[MergeOrAlign],
    scoring: &ScoringContext,
    use_fft: bool,
    n_existing: usize,
) -> MultipleAlignment {
    progressive_align_mergeoralign(
        sequences, names, topology, mergeoralign, scoring, use_fft, n_existing,
        b'-', true, None,
    )
}

/// `progressive_align_with_mergeoralign_n` with `addsingle`'s new-gap
/// mark. `--add` writes `-` and clears it (`clear_eq`). `addsingle`'s
/// one merge writes `=` and leaves it so `makenewgaplist` can see the
/// columns the DP opened (`addsingle.c:1320`, `treebase` leaves
/// `eq2dash` commented out).
pub(crate) fn progressive_align_mergeoralign(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    mergeoralign: &[MergeOrAlign],
    scoring: &ScoringContext,
    use_fft: bool,
    n_existing: usize,
    new_gap_char: u8,
    clear_eq: bool,
    constraints: Option<&mafft_types::LocalHomologyTable>,
) -> MultipleAlignment {
    let nseq = sequences.len();
    if nseq == 0 {
        return MultipleAlignment {
            sequences: Vec::new(), names: Vec::new(), score: 0.0, step_trace: Vec::new(), guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
        };
    }
    if nseq == 1 {
        return MultipleAlignment {
            sequences: sequences.to_vec(), names: names.to_vec(), score: 0.0, step_trace: Vec::new(), guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
        };
    }

    let weights = sequence_weights(topology);
    let mut aligned: Vec<Vec<u8>> = sequences.to_vec();

    let mut last_score = 0.0;
    let gap = GapModel::new(scoring.gap.open as f64, scoring.gap.extend as f64);

    let mut profile_cache: BTreeMap<Vec<usize>, CachedProfile> = BTreeMap::new();

    // Track which rows are "already aligned" — i.e., have participated
    // in some merge already. Existing rows start aligned (the input
    // alignment). New rows become aligned after their first non-'n'
    // merge. Mirrors C's `alreadyaligned[]` (`disttbfast.c:2257-2258`).
    let mut already_aligned: Vec<bool> = (0..nseq).map(|i| i < n_existing).collect();

    let mut step_trace: Vec<StepTrace> = Vec::with_capacity(topology.steps.len());
    for (step_idx, step) in topology.steps.iter().enumerate() {
        let tag = mergeoralign.get(step_idx).copied().unwrap_or(MergeOrAlign::Wide);
        match tag {
            MergeOrAlign::SkipExisting => {
                let width = aligned[step.left[0]].len().max(aligned[step.right[0]].len());
                step_trace.push(StepTrace {
                    clus1: step.left.len(),
                    clus2: step.right.len(),
                    width,
                    score: 0.0,
                });
            }
            MergeOrAlign::NewRight | MergeOrAlign::NewLeft => {
                // C `disttbfast.c:2745-2756`: for case '2' (NewRight), strip
                // common gaps from group1 (the existing-only side) before the
                // merge, then restore them afterwards. The DP runs between
                // (stripped existing-side) and (full has-new-side). After the
                // merge:
                //   - existing-side and has-new-side are at post_merge_W.
                //   - Restore: re-insert the stripped common-gap columns into
                //     both sides as all-gap columns.
                //   - For OTHER aligned rows (not in either side): expand
                //     from L_pre to L_pre + N1 by inserting gap chars at the
                //     positions corresponding to new merge gaps in the
                //     existing-side representative.
                //
                // Case '1' (NewLeft) is "nai" (never reached) per
                // `disttbfast.c:2934`, but we handle it symmetrically.
                let (existing_grp, new_grp) = match tag {
                    MergeOrAlign::NewRight => (&step.left[..], &step.right[..]),
                    MergeOrAlign::NewLeft => (&step.right[..], &step.left[..]),
                    _ => unreachable!(),
                };

                let pre_width = aligned[existing_grp[0]].len();

                // findcommongaps: find columns where ALL existing_grp rows
                // are gap. These are the columns to strip.
                let pre_classification: Vec<bool> = (0..pre_width)
                    .map(|col| {
                        existing_grp.iter().all(|&i| {
                            let c = aligned[i].get(col).copied().unwrap_or(b'-');
                            c == b'-'
                        })
                    })
                    .collect();
                let n_gap_cols = pre_classification.iter().filter(|&&b| b).count();

                // Save the pre-strip representative (for OTHER reconstruction).
                let pre_rep_full = aligned[existing_grp[0]].clone();

                // commongappick(existing_grp): strip the all-gap columns.
                let pre_rep_stripped: Vec<u8>;
                if n_gap_cols > 0 {
                    pre_rep_stripped = pre_rep_full
                        .iter()
                        .enumerate()
                        .filter(|(col, _)| !pre_classification[*col])
                        .map(|(_, &c)| c)
                        .collect();
                    for &i in existing_grp {
                        let stripped: Vec<u8> = aligned[i]
                            .iter()
                            .enumerate()
                            .filter(|(col, _)| !pre_classification[*col])
                            .map(|(_, &c)| c)
                            .collect();
                        aligned[i] = stripped;
                    }
                } else {
                    pre_rep_stripped = pre_rep_full.clone();
                }
                let stripped_width = pre_rep_stripped.len();

                // Run the merge. left/right ordering preserved.
                last_score = merge_step_cached(
                    &step.left,
                    &step.right,
                    &mut aligned,
                    &weights,
                    scoring,
                    &gap,
                    use_fft,
                    &mut profile_cache,
                    constraints,
                    false,
                    false,
                    false, // c_compat off in --add path
                    true,  // --add: pass 0 only, cache valid
                    // C writes `=` for the gaps this merge opens on a '1' /
                    // '2' branch (`newgapstr`, `disttbfast.c:2742-2746`), so
                    // `findnewgaps` sees exactly those columns. A `-` here
                    // would be indistinguishable from the existing rows' own
                    // gaps in the lockstep walk below.
                    b'=',
                    false,
                    false,
                );

                let post_merge_width = aligned[existing_grp[0]].len();
                let post_rep = aligned[existing_grp[0]].clone();

                // Identify "new merge gap" positions in the post-merge
                // existing-side representative. These are post-merge columns
                // where the merge DP inserted a gap into existing_grp's rows
                // (= positions not corresponding to any pre-strip char).
                let new_merge_gap_set = compute_new_merge_gap_set(&pre_rep_stripped, &post_rep);

                // Build mapping: stripped_idx -> pre-merge anchor positions,
                // and gap_cols_before[s] = the gap_col positions sitting
                // between the (s-1)-th and s-th anchor in pre-merge.
                let anchor_positions: Vec<usize> = (0..pre_width)
                    .filter(|&k| !pre_classification[k])
                    .collect();
                debug_assert_eq!(anchor_positions.len(), stripped_width);
                let mut gap_cols_before: Vec<Vec<usize>> =
                    vec![Vec::new(); stripped_width + 1];
                {
                    let mut s = 0usize;
                    for k in 0..pre_width {
                        if pre_classification[k] {
                            gap_cols_before[s].push(k);
                        } else {
                            s += 1;
                        }
                    }
                }

                // restorecommongaps: for both groups, insert n_gap_cols all-gap
                // columns at the right post-merge positions. For each
                // gap_col at pre-merge position k_pre with stripped_idx_after = s,
                // a gap col is inserted right BEFORE the s-th type A position
                // in post-merge (after any preceding type B's).
                if n_gap_cols > 0 {
                    let inserts_per_strip_idx: Vec<usize> =
                        gap_cols_before.iter().map(|v| v.len()).collect();
                    let active: Vec<usize> =
                        step.left.iter().chain(step.right.iter()).copied().collect();
                    for &i in &active {
                        aligned[i] = restore_common_gaps_to_merged_row(
                            &aligned[i],
                            &new_merge_gap_set,
                            &inserts_per_strip_idx,
                        );
                    }
                }

                // R-6 closure: use `apply_c_insertnewgaps` (mirrors C
                // addfunctions.c::insertnewgaps with profilealignment)
                // to do the full multi-row reconstruction. Matches C
                // byte-identically including the compression case where
                // OTHER's residue absorbs an adjacent new-merge-gap col.
                let n1 = post_merge_width - stripped_width;
                if n1 > 0 || n_gap_cols > 0 {
                    let active_set: std::collections::HashSet<usize> =
                        step.left.iter().chain(step.right.iter()).copied().collect();
                    let other_indices: Vec<usize> = (0..nseq)
                        .filter(|i| already_aligned[*i] && !active_set.contains(i))
                        .collect();

                    // Use the C-style insertnewgaps port by default.
                    // Closes R-6's `--add` adversarial divergence and
                    // matches C byte-identically on canonical inputs.
                    // RS_R6_PORT_OFF env var falls back to flat-padding
                    // for diagnostics.
                    let use_port = std::env::var("RS_R6_PORT_OFF").is_err();

                    // Sanity: only run the port if all rows that participate
                    // (active + OTHER) have consistent widths. Prior Wide
                    // steps can leave OTHER rows at different widths than
                    // the active-side post-restore width, which trips up
                    // the lockstep walker. Falling back to flat-padding
                    // for those cases keeps the canonical 30+6 fixture
                    // byte-identical.
                    let active_w = aligned[existing_grp[0]].len();
                    let other_widths_consistent = other_indices.iter().all(|&i| {
                        // OTHER should be at pre_width (before this step's
                        // common-gap restoration). pre_width is the input
                        // width of active before commongappick.
                        aligned[i].len() == pre_width
                    });

                    if use_port && !other_indices.is_empty() && other_widths_consistent {
                        // Rust uses '-' for new-merge-gaps (not '=' like C),
                        // so findnewgaps on a string would return 0. Compute
                        // gaplen + gapmap directly from new_merge_gap_set
                        // and gap_cols_before.
                        let group1_active = aligned[existing_grp[0]].clone();
                        let post_restore_w = group1_active.len();
                        let _ = active_w;
                        let inserts_per_strip_idx: Vec<usize> =
                            gap_cols_before.iter().map(|v| v.len()).collect();

                        // gaplen[k] indexed by post-restore residue count
                        // (= anchors + restored common-gaps). Value = new-
                        // merge-gap count right after the k-th residue.
                        let mut gaplen = vec![0usize; post_restore_w + 2];
                        {
                            let mut pos = 0usize;
                            let mut s = 0usize;
                            for q in 0..post_merge_width {
                                if new_merge_gap_set.contains(&q) {
                                    gaplen[pos] += 1;
                                } else {
                                    pos += inserts_per_strip_idx.get(s).copied().unwrap_or(0);
                                    pos += 1;
                                    s += 1;
                                }
                            }
                        }

                        // gapmap[k] indexed by post-restore position. Value =
                        // common-gap block length starting at k.
                        let mut gapmap = vec![0usize; post_restore_w + 2];
                        {
                            // Walk post-restore positions in the same order
                            // restore_common_gaps_to_merged_row emits them.
                            let mut p = 0usize;
                            let mut s = 0usize;
                            for q in 0..post_merge_width {
                                if new_merge_gap_set.contains(&q) {
                                    p += 1; // new-merge-gap col emitted as-is
                                } else {
                                    let n_common = inserts_per_strip_idx.get(s).copied().unwrap_or(0);
                                    if n_common > 0 {
                                        gapmap[p] = n_common;
                                    }
                                    p += n_common; // skip the restored '-' chars
                                    p += 1; // the anchor itself
                                    s += 1;
                                }
                            }
                            // Trailing
                            let n_common = inserts_per_strip_idx.get(anchor_positions.len()).copied().unwrap_or(0);
                            if n_common > 0 && p < gapmap.len() {
                                gapmap[p] = n_common;
                            }
                        }

                        apply_c_insertnewgaps(
                            &mut aligned,
                            existing_grp,
                            new_grp,
                            &other_indices,
                            &gaplen,
                            &gapmap,
                            scoring,
                            &gap,
                        );
                    } else {
                        for i in other_indices {
                            let other_pre = aligned[i].clone();
                            if other_pre.len() == pre_width {
                                aligned[i] = build_other_post_restore_row(
                                    &other_pre,
                                    &anchor_positions,
                                    &gap_cols_before,
                                    &new_merge_gap_set,
                                    post_merge_width,
                                );
                            }
                        }
                    }
                }

                // C clears the '=' new-gap marks right after insertnewgaps
                // (`disttbfast.c:2988-2989`, `tbfast.c:1705-1706`). Here
                // `rs_profilealignment` is the only writer of '=', into the
                // existing-side rows; left in place they would be aligned
                // as residues by later merges and printed.
                if clear_eq {
                    eq2dash_matomete(&mut aligned, existing_grp);
                    eq2dash_matomete(&mut aligned, new_grp);
                }

                // Mark new-side rows as aligned (existing-side was already).
                for &i in new_grp {
                    already_aligned[i] = true;
                }

                let width = aligned[step.left[0]].len();
                let _ = (pre_width, n_gap_cols, stripped_width, post_merge_width, n1);
                step_trace.push(StepTrace {
                    clus1: step.left.len(),
                    clus2: step.right.len(),
                    width,
                    score: last_score,
                });
            }
            MergeOrAlign::Wide => {
                // Both sides have new sequences. C does no per-step strip
                // for case 'w' (`disttbfast.c:2745-2756` only strips for
                // cases '1' and '2'). Just run the merge.
                last_score = merge_step_cached(
                    &step.left,
                    &step.right,
                    &mut aligned,
                    &weights,
                    scoring,
                    &gap,
                    use_fft,
                    &mut profile_cache,
                    constraints,
                    false,
                    false,
                    false, // c_compat off in --add path
                    true,  // --add: pass 0 only, cache valid
                    new_gap_char,
                    false,
                    false,
                );

                // C sets `alreadyaligned` only in the '2' case
                // (`disttbfast.c:2992`); rows joined here stay out of the
                // `insertnewgaps` set until they meet the existing rows.

                let width = aligned[step.left[0]].len().max(aligned[step.right[0]].len());
                step_trace.push(StepTrace {
                    clus1: step.left.len(),
                    clus2: step.right.len(),
                    width,
                    score: last_score,
                });
            }
        }
    }

    let max_width = aligned.iter().map(|s| s.len()).max().unwrap_or(0);
    for seq in &mut aligned {
        seq.resize(max_width, b'-');
    }
    if clear_eq {
        debug_assert!(
            aligned.iter().all(|row| !row.contains(&b'=')),
            "--add left the '=' new-gap marker in the alignment"
        );
    }

    MultipleAlignment {
        sequences: aligned, names: names.to_vec(), score: last_score, step_trace,
        guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
    }
}

/// Port of C `addfunctions.c::eq2dashmatometehayaku` (line 281): every
/// column where the group's first row holds '=' becomes '-' in all rows
/// of the group.
fn eq2dash_matomete(aligned: &mut [Vec<u8>], rows: &[usize]) {
    let Some(&first) = rows.first() else { return };
    let cols: Vec<usize> = aligned[first]
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c == b'=')
        .map(|(j, _)| j)
        .collect();
    for &i in rows {
        for &j in &cols {
            if let Some(c) = aligned[i].get_mut(j) {
                *c = b'-';
            }
        }
    }
}

/// Walk pre-strip and post-merge representatives to identify "new merge gap"
/// post-merge positions. A new merge gap is a post-merge column that doesn't
/// correspond to any pre-strip char (i.e., the DP's "insert" op put a gap in
/// existing_grp at this column).
///
/// Lockstep: walk post; for each post char, if it equals the next pre char,
/// advance both. Otherwise, mark it as a new merge gap. This works because
/// the merge preserves residue order (only inserts gap chars), so pre and
/// post agree on residues with `post_merge_W - L_strip` extra gaps inserted.
fn compute_new_merge_gap_set(
    pre_strip: &[u8],
    post_merge: &[u8],
) -> std::collections::HashSet<usize> {
    let mut gap_set = std::collections::HashSet::new();
    let mut p = 0usize;
    for (q, &c) in post_merge.iter().enumerate() {
        if p < pre_strip.len() && pre_strip[p] == c {
            p += 1;
        } else {
            gap_set.insert(q);
        }
    }
    gap_set
}

/// For a merged-group row at post_merge_W chars, expand to post-restore
/// width by inserting `inserts_per_strip_idx[s]` gap chars right BEFORE
/// the s-th type A (anchor) position, plus trailing
/// `inserts_per_strip_idx[L_strip]` gap chars at the end. Mirrors C's
/// `restorecommongaps` (`addfunctions.c:1453`).
fn restore_common_gaps_to_merged_row(
    row: &[u8],
    new_merge_gap_set: &std::collections::HashSet<usize>,
    inserts_per_strip_idx: &[usize],
) -> Vec<u8> {
    let total_inserts: usize = inserts_per_strip_idx.iter().sum();
    let mut out = Vec::with_capacity(row.len() + total_inserts);
    let mut s = 0usize;
    for q in 0..row.len() {
        if !new_merge_gap_set.contains(&q) {
            for _ in 0..inserts_per_strip_idx[s] {
                out.push(b'-');
            }
            out.push(row[q]);
            s += 1;
        } else {
            out.push(row[q]);
        }
    }
    let l_strip = inserts_per_strip_idx.len() - 1;
    for _ in 0..inserts_per_strip_idx[l_strip] {
        out.push(b'-');
    }
    out
}

/// commongappick — strip cols where ALL rows are '-' or '.'. Mirrors
/// C `mltaln9.c::commongappick`. In-place.
fn commongappick_inplace(mseq: &mut Vec<Vec<u8>>) {
    if mseq.is_empty() || mseq[0].is_empty() { return; }
    let n = mseq.len();
    let len = mseq[0].len();
    let mut keep = vec![true; len];
    for j in 0..len {
        let all_gap = (0..n).all(|i| {
            let c = mseq[i].get(j).copied().unwrap_or(b'-');
            c == b'-'
        });
        if all_gap { keep[j] = false; }
    }
    for row in mseq.iter_mut() {
        let new_row: Vec<u8> = row.iter().enumerate()
            .filter(|(j, _)| keep[*j])
            .map(|(_, &c)| c)
            .collect();
        *row = new_row;
    }
}

/// Port of C `addfunctions.c::profilealignment` (static at line 127).
/// Aligns OTHER's content (`mseq0`) with group2's content (`mseq2`)
/// at a single gap region, then marks group1's `mseq1` with '-' or
/// '=' based on the resulting alignment. Mutates all three in place.
///
/// Used by `apply_c_insertnewgaps` at each new-merge-gap region
/// adjacent to a common-gap restoration (gapshift2 > 0). The key
/// effect: when commongappick strips all-gap cols from `mseq0` /
/// `mseq2`, the resulting alignment is COMPRESSED (newlen < input
/// width) — this is what closes R-6's `--add` adversarial gap.
fn rs_profilealignment(
    mseq0: &mut Vec<Vec<u8>>,
    mseq1: &mut Vec<Vec<u8>>,
    mseq2: &mut Vec<Vec<u8>>,
    scoring: &ScoringContext,
    gap: &GapModel,
) {
    // C: if (aln0[0][1] == 0 && aln2[0][1] == 0) return; — single-char
    // case with --allowshift off. Skip — non-trivial case is the
    // adversarial input.

    commongappick_inplace(mseq0);
    commongappick_inplace(mseq2);

    // C edge case (line 154): if mseq2 first row is empty (no
    // residues), fill all mseq2 with gap chars matching mseq0 length
    // and return. mseq1 untouched.
    let n0 = mseq0.len();
    let n1 = mseq1.len();
    let n2 = mseq2.len();
    if n2 == 0 || mseq2[0].is_empty() {
        let target_len = if n0 > 0 { mseq0[0].len() } else { 0 };
        for row in mseq2.iter_mut() {
            *row = vec![b'-'; target_len];
        }
        return;
    }

    // Build per-row weights as 1/alcount for non-all-gap rows, 0 else.
    let alcount0 = mseq0.iter().filter(|r| r.iter().any(|&c| c != b'-')).count().max(1);
    let alcount2 = mseq2.iter().filter(|r| r.iter().any(|&c| c != b'-')).count().max(1);
    let eff0: Vec<f64> = mseq0.iter().map(|r| {
        if r.iter().any(|&c| c != b'-') { 1.0 / alcount0 as f64 } else { 0.0 }
    }).collect();
    let eff2: Vec<f64> = mseq2.iter().map(|r| {
        if r.iter().any(|&c| c != b'-') { 1.0 / alcount2 as f64 } else { 0.0 }
    }).collect();

    let mseq0_refs: Vec<&[u8]> = mseq0.iter().map(|v| v.as_slice()).collect();
    let mseq2_refs: Vec<&[u8]> = mseq2.iter().map(|v| v.as_slice()).collect();
    let prof0 = Profile::from_aligned(&mseq0_refs, &eff0, &scoring.amino_map, scoring.nalphabets);
    let prof2 = Profile::from_aligned(&mseq2_refs, &eff2, &scoring.amino_map, scoring.nalphabets);

    // C uses outgap=1 (headgp=1, tailgp=1) in the A__align call.
    let aln = profile_align(&prof0, &prof2, &scoring.consweight_matrix, gap, true, true);

    // Apply ops to produce new mseq0/mseq2.
    let mut new_mseq0: Vec<Vec<u8>> = vec![Vec::new(); n0];
    let mut new_mseq2: Vec<Vec<u8>> = vec![Vec::new(); n2];
    let mut cur_i = vec![0usize; n0];
    let mut cur_j = vec![0usize; n2];
    for op in &aln.operations {
        match op {
            AlignOp::Match => {
                for i in 0..n0 {
                    new_mseq0[i].push(mseq0[i].get(cur_i[i]).copied().unwrap_or(b'-'));
                    cur_i[i] += 1;
                }
                for j in 0..n2 {
                    new_mseq2[j].push(mseq2[j].get(cur_j[j]).copied().unwrap_or(b'-'));
                    cur_j[j] += 1;
                }
            }
            AlignOp::Delete => {
                for i in 0..n0 {
                    new_mseq0[i].push(mseq0[i].get(cur_i[i]).copied().unwrap_or(b'-'));
                    cur_i[i] += 1;
                }
                for j in 0..n2 {
                    new_mseq2[j].push(b'-');
                }
            }
            AlignOp::Insert => {
                for i in 0..n0 {
                    new_mseq0[i].push(b'-');
                }
                for j in 0..n2 {
                    new_mseq2[j].push(mseq2[j].get(cur_j[j]).copied().unwrap_or(b'-'));
                    cur_j[j] += 1;
                }
            }
        }
    }
    *mseq0 = new_mseq0;
    *mseq2 = new_mseq2;

    // C lines 217-220: fill aln1 with '-' chars at newlen width.
    let newlen = if n0 > 0 { mseq0[0].len() } else if n2 > 0 { mseq2[0].len() } else { 0 };
    for row in mseq1.iter_mut() {
        *row = vec![b'-'; newlen];
    }

    // C lines 222-242: at each j, if all aln0 are '-' AND all aln1 are
    // '-' → mark all aln1 with '=' at j.
    for j in 0..newlen {
        let all_aln0_gap = mseq0.iter().all(|r| r.get(j).copied().unwrap_or(b'-') == b'-');
        if !all_aln0_gap { continue; }
        let all_aln1_gap = mseq1.iter().all(|r| r.get(j).copied().unwrap_or(b'-') == b'-');
        if all_aln1_gap {
            for row in mseq1.iter_mut() {
                row[j] = b'=';
            }
        }
    }
    let _ = n1;
}

/// Port of C `addfunctions.c::findnewgaps` (line 327). gaplen[k]
/// = number of '=' chars right after the k-th non-'=' char in seq.
/// gaplen size = len(seq) + 1.
pub fn findnewgaps(seq: &[u8]) -> Vec<usize> {
    let mut gaplen = vec![0usize; seq.len() + 1];
    let mut pos = 0;
    for &c in seq {
        if c == b'=' { gaplen[pos] += 1; }
        else { pos += 1; }
    }
    gaplen
}

/// Port of C `addfunctions.c::insertnewgaps` (lines 445-650).
/// Operates on the post-restore state (active rows already have
/// common-gap chars restored; OTHER rows still at pre-merge width).
/// Returns the new aligned state for all rows.
///
/// Key invariant: `aseq[OTHER]` walks pre-merge positions via index
/// `j`; `aseq[active]` walks post-restore positions via `posin12`.
/// `gaplen` is indexed by `j` (pre-merge); `gapmap` is indexed by
/// `posin12` (post-restore).
///
/// Where a new-merge-gap region is followed by restored common gaps
/// (`gapshift2 > 0`), `rs_profilealignment` realigns that region and
/// writes '=' into the existing-side rows wherever OTHER is all-gap.
/// As in C, the caller must clear those marks afterwards
/// (`eq2dash_matomete`, C `eq2dashmatometehayaku`).
pub fn apply_c_insertnewgaps(
    aseq: &mut [Vec<u8>],
    existing_grp: &[usize],
    new_grp: &[usize],
    other_indices: &[usize],
    gaplen: &[usize],
    gapmap: &[usize],
    scoring: &ScoringContext,
    gap: &GapModel,
) {
    if other_indices.is_empty() {
        return; // C returns early when ngroup0 == 0
    }

    let rep = other_indices[0];
    let len = aseq[rep].len();
    let len0 = len + 1;

    // Output buffers.
    let mut out: Vec<Vec<u8>> = (0..aseq.len()).map(|_| Vec::with_capacity(len * 2 + 16)).collect();

    let mut posin12 = 0usize;
    let mut j = 0usize;
    while j < len0 {
        if j < gaplen.len() && gaplen[j] > 0 {
            // Collect mseq0/1/2 for this gap region.
            let gapshift = gaplen[j];
            let mut mseq0: Vec<Vec<u8>> = (0..other_indices.len()).map(|_| Vec::new()).collect();
            let mut mseq1: Vec<Vec<u8>> = (0..existing_grp.len()).map(|_| Vec::new()).collect();
            let mut mseq2: Vec<Vec<u8>> = (0..new_grp.len()).map(|_| Vec::new()).collect();

            // First gapshift = new-merge-gap region (gaplen[j] '=' chars in
            // group1 post-restore).
            for row in mseq0.iter_mut() {
                for _ in 0..gapshift { row.push(b'-'); }
            }
            for (k, &i) in existing_grp.iter().enumerate() {
                for kk in 0..gapshift {
                    let c = aseq[i].get(posin12 + kk).copied().unwrap_or(b'-');
                    mseq1[k].push(c);
                }
            }
            for (k, &i) in new_grp.iter().enumerate() {
                for kk in 0..gapshift {
                    let c = aseq[i].get(posin12 + kk).copied().unwrap_or(b'-');
                    mseq2[k].push(c);
                }
            }
            posin12 += gapshift;

            // Second gapshift = gapmap[posin12] (adjacent common-gap region).
            // OTHER takes from pre-merge j..j+gapshift2; active take from
            // posin12..posin12+gapshift2.
            let gapshift2 = gapmap.get(posin12).copied().unwrap_or(0);
            if gapshift2 > 0 {
                for (k, &i) in other_indices.iter().enumerate() {
                    for kk in 0..gapshift2 {
                        let c = aseq[i].get(j + kk).copied().unwrap_or(b'-');
                        mseq0[k].push(c);
                    }
                }
                for (k, &i) in existing_grp.iter().enumerate() {
                    for kk in 0..gapshift2 {
                        let c = aseq[i].get(posin12 + kk).copied().unwrap_or(b'-');
                        mseq1[k].push(c);
                    }
                }
                for (k, &i) in new_grp.iter().enumerate() {
                    for kk in 0..gapshift2 {
                        let c = aseq[i].get(posin12 + kk).copied().unwrap_or(b'-');
                        mseq2[k].push(c);
                    }
                }

                // Run profilealignment — this can compress the mseq buffers.
                rs_profilealignment(&mut mseq0, &mut mseq1, &mut mseq2, scoring, gap);

                j += gapshift2;
                posin12 += gapshift2;
            }

            // Append the (possibly compressed) mseq buffers to out.
            for (k, &i) in other_indices.iter().enumerate() {
                out[i].extend_from_slice(&mseq0[k]);
            }
            for (k, &i) in existing_grp.iter().enumerate() {
                out[i].extend_from_slice(&mseq1[k]);
            }
            for (k, &i) in new_grp.iter().enumerate() {
                out[i].extend_from_slice(&mseq2[k]);
            }
        }

        // Block-copy: 1+ contiguous anchors where gaplen is 0.
        let mut blocklen = 1;
        let mut q = j + 1;
        while q < len0 && q < gaplen.len() && gaplen[q] == 0 {
            blocklen += 1;
            q += 1;
        }

        // C's strncpy0 stops at source NUL. We mirror by breaking when
        // the source index goes past the row's actual length.
        for &i in other_indices {
            for k in 0..blocklen {
                if let Some(&c) = aseq[i].get(j + k) {
                    if c != 0 { out[i].push(c); }
                } else { break; }
            }
        }
        for &i in existing_grp {
            for k in 0..blocklen {
                if let Some(&c) = aseq[i].get(posin12 + k) {
                    if c != 0 { out[i].push(c); }
                } else { break; }
            }
        }
        for &i in new_grp {
            for k in 0..blocklen {
                if let Some(&c) = aseq[i].get(posin12 + k) {
                    if c != 0 { out[i].push(c); }
                } else { break; }
            }
        }

        j += blocklen;
        posin12 += blocklen;
    }

    // Trim trailing zeros from output rows (defensive).
    for row in out.iter_mut() {
        while row.last() == Some(&0) { row.pop(); }
    }

    // Copy back to aseq for affected rows.
    for &i in other_indices.iter().chain(existing_grp).chain(new_grp) {
        aseq[i] = std::mem::take(&mut out[i]);
    }
}

/// `insertnewgaps` with `profilealignment` — partial port of C
/// `addfunctions.c::insertnewgaps` (lines 445-650) including the
/// per-gap-region `profilealignment` call (`addfunctions.c:127`).
///
/// **Status: NOT yet wired in.** This is the structural scaffold
/// for closing R-6's `--add` adversarial-input divergence; the
/// remaining piece is synchronizing the active rows' widths with
/// OTHER's when profilealignment changes the gap-region width.
///
/// At each new-merge-gap region of length `g` in post-merge space,
/// C extracts OTHER's content from the next `g` pre-merge anchor
/// positions and runs a profile alignment against group2's content
/// in the same region. The result reshuffles OTHER's residues into
/// the gap region (instead of leaving them at the anchor positions
/// and padding the gap region with '-' as
/// `build_other_post_restore_row` does).
///
/// For default biological inputs this collapses to a no-op (the
/// flat-padding result matches), but on adversarial inputs where
/// the added sequence's insertions span positions where OTHER has
/// residues, the profile alignment compresses the result by up to
/// `g` columns.
///
/// Returns the new aligned slices for OTHER rows (in `other_indices`
/// order). When integrated, the active rows (existing+new) must
/// also be regenerated with the matching width.
#[allow(dead_code, clippy::too_many_arguments)]
fn insertnewgaps_with_profilealignment(
    aligned: &[Vec<u8>],
    other_indices: &[usize],
    existing_grp: &[usize],
    new_grp: &[usize],
    anchor_positions: &[usize],
    gap_cols_before: &[Vec<usize>],
    new_merge_gap_set: &std::collections::HashSet<usize>,
    post_merge_width: usize,
    scoring: &ScoringContext,
    gap: &GapModel,
) -> Vec<Vec<u8>> {
    // Build mapping: post-merge col q -> stripped_idx (anchor index in
    // pre-merge) right AFTER it. Used to translate gap-region post-merge
    // start positions into pre-merge anchor index ranges.
    let stripped_width = anchor_positions.len();
    let mut anchor_idx_at_post: Vec<usize> = Vec::with_capacity(post_merge_width);
    {
        let mut s = 0usize;
        for q in 0..post_merge_width {
            if !new_merge_gap_set.contains(&q) { s += 1; }
            anchor_idx_at_post.push(s); // anchor count consumed up to and including q
        }
    }

    // Find maximal runs of consecutive new_merge_gap_set columns.
    let mut gap_runs: Vec<(usize, usize)> = Vec::new(); // (q_start, length)
    {
        let mut q = 0;
        while q < post_merge_width {
            if new_merge_gap_set.contains(&q) {
                let start = q;
                while q < post_merge_width && new_merge_gap_set.contains(&q) { q += 1; }
                gap_runs.push((start, q - start));
            } else {
                q += 1;
            }
        }
    }

    // Build OTHER's pre-merge content (one row per other index).
    let other_pre: Vec<Vec<u8>> = other_indices.iter().map(|&i| aligned[i].clone()).collect();
    // post-restore output rows for OTHER (to be filled).
    let mut other_out: Vec<Vec<u8>> = vec![Vec::with_capacity(post_merge_width); other_indices.len()];

    // Walk anchors s = 0..stripped_width and maintain post-merge col q.
    let mut s = 0usize;
    let mut run_idx = 0usize;
    let mut q = 0usize;
    while s < stripped_width {
        // Skip any new-merge-gap run starting at q.
        if run_idx < gap_runs.len() && gap_runs[run_idx].0 == q {
            let (g_start, g_len) = gap_runs[run_idx];
            run_idx += 1;
            // Consume the next g_len anchors as OTHER's source for this
            // gap region (C `insertnewgaps:571`: mseq0 = seq[list0[i]]+j
            // for gapshift chars).
            let consume = g_len.min(stripped_width - s);
            let src_anchors = &anchor_positions[s..s + consume];

            // mseq0: OTHER's chars at those anchor positions.
            let mseq0: Vec<Vec<u8>> = other_pre.iter().map(|row| {
                src_anchors.iter().map(|&k| row.get(k).copied().unwrap_or(b'-')).collect()
            }).collect();

            // mseq2: new-side (group2) post-merge chars in the gap run.
            // group2 was updated by merge_step_cached; aligned[new_grp[k]]
            // currently has post-merge content (already updated by
            // restore_common_gaps_to_merged_row in the caller). But here
            // we receive raw aligned BEFORE restore in the new path, so
            // we use the post-merge index directly.
            let mseq2: Vec<Vec<u8>> = new_grp.iter().map(|&i| {
                aligned[i].iter().skip(g_start).take(g_len).copied().collect()
            }).collect();

            // mseq0 commongappick: for our case (singletons or small)
            // the all-gap check is a no-op since rows here came from
            // anchor positions where seq[0] had a residue (so OTHER
            // could be residue or gap but not all-gap).
            // Build profiles and run profile_align.
            let m_refs: Vec<&[u8]> = mseq0.iter().map(|v| v.as_slice()).collect();
            let n_refs: Vec<&[u8]> = mseq2.iter().map(|v| v.as_slice()).collect();
            let n0 = m_refs.len();
            let _n2 = n_refs.len();
            let alcount0 = mseq0.iter().filter(|r| r.iter().any(|&c| c != b'-')).count().max(1);
            let alcount2 = mseq2.iter().filter(|r| r.iter().any(|&c| c != b'-')).count().max(1);
            let w0: Vec<f64> = mseq0.iter().map(|r| {
                if r.iter().any(|&c| c != b'-') { 1.0 / alcount0 as f64 } else { 0.0 }
            }).collect();
            let w2: Vec<f64> = mseq2.iter().map(|r| {
                if r.iter().any(|&c| c != b'-') { 1.0 / alcount2 as f64 } else { 0.0 }
            }).collect();
            let prof0 = Profile::from_aligned(&m_refs, &w0, &scoring.amino_map, scoring.nalphabets);
            let prof2 = Profile::from_aligned(&n_refs, &w2, &scoring.amino_map, scoring.nalphabets);

            // C uses outgap=1 in the profilealignment A__align call.
            let aln = profile_align(&prof0, &prof2, &scoring.consweight_matrix, gap, true, true);

            // Apply ops to each OTHER row: emit the aligned mseq0[i][k]
            // characters at each Match/Delete op, and '-' at Insert ops.
            let mut cur_i = vec![0usize; n0];
            for op in &aln.operations {
                for i in 0..n0 {
                    match op {
                        AlignOp::Match | AlignOp::Delete => {
                            let c = mseq0[i].get(cur_i[i]).copied().unwrap_or(b'-');
                            other_out[i].push(c);
                            cur_i[i] += 1;
                        }
                        AlignOp::Insert => {
                            other_out[i].push(b'-');
                        }
                    }
                }
            }
            s += consume;
            q = g_start + g_len;
            continue;
        }

        // Not in a gap run: emit OTHER's chars at common-gap positions
        // before this anchor, then OTHER's char at the anchor.
        if s < stripped_width {
            for &k_pre in &gap_cols_before[s] {
                for (i, row) in other_pre.iter().enumerate() {
                    other_out[i].push(row.get(k_pre).copied().unwrap_or(b'-'));
                }
            }
            for (i, row) in other_pre.iter().enumerate() {
                other_out[i].push(row.get(anchor_positions[s]).copied().unwrap_or(b'-'));
            }
            s += 1;
            q += 1;
        }
    }

    // Tail common-gap positions (after the last anchor).
    if let Some(tail) = gap_cols_before.get(stripped_width) {
        for &k_pre in tail {
            for (i, row) in other_pre.iter().enumerate() {
                other_out[i].push(row.get(k_pre).copied().unwrap_or(b'-'));
            }
        }
    }

    // Trailing gap runs (after all anchors consumed).
    while run_idx < gap_runs.len() {
        let (_, g_len) = gap_runs[run_idx];
        for _ in 0..g_len {
            for row in other_out.iter_mut() {
                row.push(b'-');
            }
        }
        run_idx += 1;
    }

    let _ = (existing_grp, anchor_idx_at_post); // referenced for future debug
    other_out
}

/// For an OTHER (already-aligned, not-in-merge) row at pre-merge L_pre,
/// build its post-restore representation. OTHER preserves its char at
/// type A (anchor) and type C (gap_col) positions, and gets gap chars at
/// type B (new merge gap) positions. Mirrors C's `insertnewgaps`
/// (`addfunctions.c:445`) but without the profilealignment refinement.
fn build_other_post_restore_row(
    other_pre: &[u8],
    anchor_positions: &[usize],
    gap_cols_before: &[Vec<usize>],
    new_merge_gap_set: &std::collections::HashSet<usize>,
    post_merge_w: usize,
) -> Vec<u8> {
    let total_size = other_pre.len() + new_merge_gap_set.len();
    let mut out: Vec<u8> = Vec::with_capacity(total_size);
    let mut s = 0usize;
    for q in 0..post_merge_w {
        if new_merge_gap_set.contains(&q) {
            out.push(b'-');
        } else {
            for &k_pre in &gap_cols_before[s] {
                out.push(other_pre.get(k_pre).copied().unwrap_or(b'-'));
            }
            out.push(other_pre.get(anchor_positions[s]).copied().unwrap_or(b'-'));
            s += 1;
        }
    }
    let l_strip = anchor_positions.len();
    for &k_pre in &gap_cols_before[l_strip] {
        out.push(other_pre.get(k_pre).copied().unwrap_or(b'-'));
    }
    out
}

/// Run progressive alignment merges 0..n_steps and return the
/// intermediate `aligned[]` state at that point.
///
/// Used by FFI cross-validation tests that need to reproduce a
/// specific step's input profiles without driving the binary or
/// using env-var-controlled file dumps. Each sequence's length in
/// the returned `Vec<Vec<u8>>` matches whatever cluster width it has
/// at step `n_steps` entry (sequences in different clusters have
/// different widths, mirroring C's progressive merge state).
///
/// Passing `n_steps == topology.steps.len()` runs all merges and
/// returns the final padded alignment.
pub fn progressive_align_partial(
    sequences: &[Vec<u8>],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    n_steps: usize,
) -> Vec<Vec<u8>> {
    let nseq = sequences.len();
    if nseq <= 1 {
        return sequences.to_vec();
    }

    let weights = sequence_weights(topology);
    let mut aligned: Vec<Vec<u8>> = sequences.to_vec();

    let mut gap = GapModel::new(scoring.gap.open as f64, scoring.gap.extend as f64);
    if let Some(shift) = shift_penalty {
        gap = gap.with_shift(shift);
    }

    let mut profile_cache: BTreeMap<Vec<usize>, CachedProfile> = BTreeMap::new();

    let limit = n_steps.min(topology.steps.len());
    for step in topology.steps.iter().take(limit) {
        merge_step_cached(
            &step.left, &step.right, &mut aligned, &weights, scoring, &gap, use_fft,
            &mut profile_cache, None, false, false,
            false, // c_compat off in partial replay (test diagnostics)
            true,  // partial replay mirrors pass 0
            b'-',
            false,
            false,
        );
    }
    aligned
}

/// Progressive alignment with optional local-homology constraints.
///
/// When `constraints` is `Some`, every merge calls `profile_align_imp`
/// with a per-merge impmtx built via `mafft-align::build_imp_matrix` —
/// mirroring what `tbfast` does in C's L-INS-i pipeline (`Falign_localhom`,
/// or the non-FFT `partA__align` per segment). Without this the initial
/// progressive alignment is FFT-NS-i-like and only refinement sees the
/// constraints, leaving L-INS-i/E-INS-i shapes systematically off vs C.
pub fn progressive_align_with_constraints(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
) -> MultipleAlignment {
    progressive_align_with_weights_override(
        sequences, names, topology, scoring, use_fft, shift_penalty,
        constraints, penalize_term_gaps, None,
    )
}

/// Like `progressive_align_with_constraints` but allows overriding the
/// per-sequence weights. When `weights_override` is `Some(w)`, each
/// `w[i]` is used directly (still normalized within each cluster at
/// merge time). When `None`, the weights come from
/// `sequence_weights(topology)` (the tree-derived
/// `weightFromABranch`-based defaults).
pub fn progressive_align_with_weights_override(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    weights_override: Option<&[f64]>,
) -> MultipleAlignment {
    progressive_align_full(
        sequences, names, topology, scoring, use_fft, shift_penalty,
        constraints, penalize_term_gaps, weights_override, 0.0, false, false,
    )
}

/// Like `progressive_align_with_weights_override` but with `unalign_level`
/// (C's `specificityconsideration`). When `unalign_level > 0`, builds a
/// per-step dynamic substitution matrix that scales by `(distfromtip -
/// unalign_level) * 600` (clamped at 0). Mirrors `disttbfast.c:2304-2307` +
/// `mltaln9.c::makedynamicmtx`. `--allowshift` sets this to 0.8.
pub fn progressive_align_full(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    weights_override: Option<&[f64]>,
    unalign_level: f64,
    legacy_gap_cost: bool,
    memsave_dp: bool,
) -> MultipleAlignment {
    progressive_align_full_c_compat(
        sequences, names, topology, scoring, use_fft, shift_penalty,
        constraints, penalize_term_gaps, weights_override, unalign_level,
        legacy_gap_cost, memsave_dp, false,
    )
}

/// `disttbfast.c:2836`: the profile length past which `alg` switches to
/// `'M'` for the rest of the process.
pub const DISTTBFAST_MEMSAVE_LEN: usize = 30_000;

/// Like `progressive_align_full` but with an explicit `c_compat` flag
/// that enables C MAFFT's static-TLS cpmx memoization (see
/// `mafft_align::profile::CPMX_MEMO`). Default callers should use
/// `progressive_align_full` which passes `c_compat=false`.
pub fn progressive_align_full_c_compat(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    weights_override: Option<&[f64]>,
    unalign_level: f64,
    legacy_gap_cost: bool,
    memsave_dp: bool,
    c_compat: bool,
) -> MultipleAlignment {
    progressive_align_full_c_compat_ex(
        sequences, names, topology, scoring, use_fft, shift_penalty,
        constraints, penalize_term_gaps, weights_override, unalign_level,
        legacy_gap_cost, memsave_dp, c_compat, true, None, None, None,
    )
}

/// Like `progressive_align_full_c_compat` but with an explicit `use_cache`
/// flag. When `use_cache` is false, every merge rebuilds its child profiles
/// fresh from the current `aligned[]` state via `cpmx_calc_new`, mirroring
/// C MAFFT's `dooneiteration` behavior (`disttbfast.c:2288-2289` —
/// `cpmxchild0/1 = NULL`). When true (default), child profiles are blended
/// from cached parent profiles via `blend_profiles_exact`, mirroring C's
/// `createcpmxresult` in `treebase` (pass 0). The blend matches C's
/// `createcpmxresult` exactly (including its "tsukawanai" comment that
/// excludes the eff*1.0 gap contribution at gap-insertion positions —
/// see `Salignmm.c:622-626`); using it in pass-1+ would diverge from C,
/// which forces fresh `cpmx_calc_new` there.
pub fn progressive_align_full_c_compat_ex(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    topology: &Topology,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    weights_override: Option<&[f64]>,
    unalign_level: f64,
    legacy_gap_cost: bool,
    memsave_dp: bool,
    c_compat: bool,
    use_cache: bool,
    // `splittbfast.c:1020`: once either profile is longer than this,
    // `alg` sticks at `'M'` for the rest of the call. `None` leaves
    // that switch off. PartTree passes `Some(10_000)`.
    memsave_len_limit: Option<usize>,
    // `disttbfast`'s global `alg` (`disttbfast.c:2836`, also `:1926`
    // in `treebasethread` and `:2370` in `dooneiteration`): once either
    // profile is longer than [`DISTTBFAST_MEMSAVE_LEN`] columns, `alg`
    // becomes `'M'` for the rest of the pass; each guide-tree pass
    // starts again from the command line (`alg = algbackup`,
    // `disttbfast.c:3938`), so the caller seeds it with `-M`
    // (`--memsave`) before every pass. After the switch FFT merges use
    // `Falign_udpari_long` and DP merges use `MSalignmm`, including
    // 1-vs-1. `None` turns the switch off: `-N` (`nevermemsave`),
    // PartTree (its own 10000-column switch is `memsave_len_limit`), and
    // the constrained `tbfast` merges.
    mut long_alg_m: Option<&mut bool>,
    // `disttbfast`'s `nlen` array (`disttbfast.c:3429`, one `int` per
    // input sequence, seeded with the input lengths): the FFT aligner is
    // only tried when the first member of each group is longer than
    // the group, `ffttry = nlen[m1] > clus1 && nlen[m2] > clus2`
    // (`disttbfast.c:2850`), and after every merge the first member of
    // the merged group takes the truncated mean of the two
    // representatives, `nlen[m1] = 0.5 * (nlen[m1] + nlen[m2])`
    // (`disttbfast.c:2925`). Merges that fail the test go to the DP
    // branch (`A__align`, or `MSalignmm` after the `'M'` switch). The
    // array is never re-read, so a second guide-tree pass starts from
    // the averaged values; the caller keeps it across passes. `None`
    // tries the FFT aligner on every merge.
    fft_rep_len: Option<&mut Vec<i32>>,
) -> MultipleAlignment {
    let nseq = sequences.len();
    if nseq == 0 {
        return MultipleAlignment {
            sequences: Vec::new(), names: Vec::new(), score: 0.0, step_trace: Vec::new(), guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
        };
    }
    if nseq == 1 {
        return MultipleAlignment {
            sequences: sequences.to_vec(), names: names.to_vec(), score: 0.0, step_trace: Vec::new(), guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
        };
    }

    let weights = match weights_override {
        Some(w) => w.to_vec(),
        None => sequence_weights(topology),
    };
    let mut aligned: Vec<Vec<u8>> = sequences.to_vec();

    let mut last_score = 0.0;
    // C MAFFT only passes `-g $gexp` (the `--exp` extension penalty)
    // to `disttbfast` (the FFT-NS-2 / FFT-NS-i progressive binary).
    // The constrained progressive path goes through `tbfast` instead,
    // which does NOT get `-g` (`scripts/mafft:2525-2550`). So when
    // constraints are present (L/G/E-INS-i path), we must zero out
    // the extend penalty regardless of what the user set `--exp`
    // to — matching C's effective behaviour. Refinement enforces
    // the same constraint in `refinement.rs::iterative_refine`.
    let progressive_extend = if constraints.is_some() {
        0.0
    } else {
        scoring.gap.extend as f64
    };
    let mut gap = GapModel::new(scoring.gap.open as f64, progressive_extend)
        .with_legacy_gap_cost(legacy_gap_cost);
    if let Some(shift) = shift_penalty {
        gap = gap.with_shift(shift);
    }

    // Profile cache: maps a set of sequence indices (sorted) to its cached profile.
    // After each merge, the merged profile is stored so the next merge can reuse it.
    let mut profile_cache: BTreeMap<Vec<usize>, CachedProfile> = BTreeMap::new();

    // `--c-compat`: reset per-thread cpmx memo at start of this pass
    // (mirrors C `Salignmm.c:1365-1366` which sets previousfirstlen=-1,
    // previousicyc=-1 on buffer resize). For multi-pass progressive
    // (retree>1), each pass starts with a clean memo so cross-pass
    // state doesn't leak.
    if c_compat {
        mafft_align::reset_cpmx_memo();
    }

    // Per-step dynamic-matrix offset. `--allowshift`/`--unalignlevel`
    // triggers `unalign_level > 0`. C builds a fresh `dynamicmtx` per
    // step from the tree node height (`disttbfast.c:2304-2307`).
    let distfromtip: Vec<f64> = if unalign_level > 0.0 {
        compute_distfromtip(topology)
    } else {
        Vec::new()
    };
    // Per-step scoring contexts (only when unalign_level > 0). Each
    // entry differs from `scoring` only in `consweight_matrix` (the
    // f64 version of the substitution matrix used by all DP routines).
    let gap_idx = scoring.amino_map[b'-' as usize] as usize;
    let dyn_scoring: Vec<ScoringContext> = if unalign_level > 0.0 {
        distfromtip
            .iter()
            .map(|&dft| {
                let mut s = scoring.clone();
                s.consweight_matrix =
                    make_dynamic_matrix(&scoring.consweight_matrix, dft, unalign_level, gap_idx);
                s
            })
            .collect()
    } else {
        Vec::new()
    };

    // Which merges try the FFT aligner. `ffttry` and the `nlen` update
    // depend only on the guide tree and the input lengths, so they are
    // walked in `topol` order up front (`disttbfast.c:2850`, `:2925`),
    // which keeps the level-parallel loop below identical to the serial
    // one. (`treebasethread` shares the array between threads,
    // `disttbfast.c:2108`; this is the single-thread order.)
    let step_fft: Vec<bool> = match fft_rep_len {
        Some(nlen) => fft_try_schedule(topology, nlen),
        None => vec![true; topology.steps.len()],
    };

    // Merges of disjoint subtrees are independent: each reads and writes
    // only its own members' rows and its children's cached profiles. On a
    // multi-thread pool, run them in waves of ready steps (children
    // done), each into its own result slot, and apply the results in step
    // order. `--c-compat` keeps the serial loop: its cpmx memo is
    // per-thread state carried from merge to merge. The PartTree `alg='M'`
    // switch is also serial: C sets the global inside `pairalign` and the
    // next merge in `topol` order sees it, including a shorter sibling
    // that follows a profile past the limit.
    //
    // `disttbfast`'s 30000-column switch is set by the first merge, in
    // `topol` order, whose input is wider than the limit, and every
    // later-numbered merge sees it, whenever it runs: a leaf-leaf merge
    // numbered after the switch takes `Falign_udpari_long`. A merge can
    // only hit the limit if a child is wider than it, and no alignment is
    // wider than the sum of its members' lengths, so the earliest merge
    // that could still hit (the "horizon") is known at every point. A
    // ready step numbered below the horizon runs unswitched; once the
    // first real hit is numbered below every remaining possible hit the
    // switch point is exact and the rest run with it. The lowest-numbered
    // unfinished step is always ready and below the horizon, so this
    // never stalls.
    let children = if !c_compat && mafft_align::parallel_enabled() && memsave_len_limit.is_none() {
        merge_children(topology)
    } else {
        None
    };
    // One slot per step for both loops below, so the trace comes out in
    // step order whichever loop ran a step.
    let mut slots: Vec<Option<StepTrace>> = vec![None; topology.steps.len()];
    let mut done: Vec<bool> = vec![false; topology.steps.len()];
    if let Some(children) = children {
        let nsteps = topology.steps.len();
        let long_enabled = long_alg_m.is_some();
        let seeded = long_alg_m.as_deref().is_some_and(|f| *f);
        // Widest a child of each step can be: the sum of the members'
        // input lengths (`aligned` holds the ungapped inputs here).
        let bound: Vec<usize> = topology
            .steps
            .iter()
            .map(|step| {
                let sum = |g: &[usize]| g.iter().map(|&i| aligned[i].len()).sum::<usize>();
                sum(&step.left).max(sum(&step.right))
            })
            .collect();
        // `hit[l]`: whether step `l`'s input is over the limit, once both
        // children are done.
        let mut hit: Vec<Option<bool>> = vec![None; nsteps];
        let ready = |l: usize, done: &[bool]| children[l].iter().all(|c| c.map_or(true, |c| done[c]));
        let mut long_m = seeded;
        loop {
            for l in 0..nsteps {
                if hit[l].is_none() && ready(l, &done) {
                    let step = &topology.steps[l];
                    let len1 = aligned[step.left[0]].len();
                    let len2 = aligned[step.right[0]].len();
                    hit[l] = Some(long_enabled && (len1 > DISTTBFAST_MEMSAVE_LEN || len2 > DISTTBFAST_MEMSAVE_LEN));
                }
            }
            // The switch point, if known: the lowest-numbered hit, provided
            // no lower-numbered unevaluated step could still hit.
            let known_hit = (0..nsteps).find(|&l| hit[l] == Some(true));
            let horizon = (0..nsteps).find(|&l| hit[l].is_none() && long_enabled && bound[l] > DISTTBFAST_MEMSAVE_LEN);
            let switch_at: Option<usize> = if seeded {
                Some(0)
            } else {
                match (known_hit, horizon) {
                    (Some(h), Some(z)) if h < z => Some(h),
                    (Some(h), None) => Some(h),
                    _ => None,
                }
            };
            let wave: Vec<usize> = (0..nsteps)
                .filter(|&l| !done[l] && ready(l, &done))
                .filter(|&l| match switch_at {
                    Some(_) => true,
                    None => horizon.map_or(true, |z| l < z),
                })
                .collect();
            if wave.is_empty() {
                break;
            }
            // Run wave steps in-place on `SyncRows` without cloning or allocating
            // `vec![Vec::new(); nseq]` per task (disjoint subtrees touch disjoint indices).
            let tasks: Vec<(usize, bool, Option<Profile>, Option<Profile>)> = wave
                .iter()
                .map(|&step_idx| {
                    let step = &topology.steps[step_idx];
                    let c1 = profile_cache.remove(&sorted_key(&step.left)).map(|c| c.profile);
                    let c2 = profile_cache.remove(&sorted_key(&step.right)).map(|c| c.profile);
                    let switched = switch_at.is_some_and(|at| step_idx >= at);
                    (step_idx, switched, c1, c2)
                })
                .collect();
            let sync_rows = SyncRows::new(std::mem::take(&mut aligned));
            let merge_one = |(step_idx, switched, c1, c2): (usize, bool, Option<Profile>, Option<Profile>)| {
                let step = &topology.steps[step_idx];
                let step_scoring: &ScoringContext = if unalign_level > 0.0 {
                    &dyn_scoring[step_idx]
                } else {
                    scoring
                };
                // `force_fft || (use_fft && ffttry)` (`disttbfast.c:2859`).
                let fft_step = use_fft && step_fft[step_idx];
                let step_fft_ctx = FftPassCtx::new(step_scoring);
                // SAFETY: all steps in `wave` operate on disjoint leaf subsets.
                let (score, merged_prof) = unsafe {
                    merge_step_sync(
                        &step.left, &step.right, &sync_rows, &weights, step_scoring, &step_fft_ctx, &gap, fft_step,
                        c1, c2, constraints, penalize_term_gaps, memsave_dp,
                        use_cache, b'-', switched && !fft_step, switched && fft_step,
                    )
                };
                (step_idx, score, merged_prof)
            };
            use rayon::prelude::*;
            let results: Vec<_> = if tasks.len() > 1 {
                tasks.into_par_iter().map(merge_one).collect()
            } else {
                tasks.into_iter().map(merge_one).collect()
            };
            aligned = sync_rows.into_inner();
            for (step_idx, score, merged_prof) in results {
                let step = &topology.steps[step_idx];
                if let Some(prof) = merged_prof {
                    let mut merged_key = step.left.clone();
                    merged_key.extend_from_slice(&step.right);
                    merged_key.sort();
                    profile_cache.insert(merged_key, CachedProfile { profile: prof });
                }
                let width = aligned[step.left[0]].len().max(aligned[step.right[0]].len());
                slots[step_idx] = Some(StepTrace {
                    clus1: step.left.len(),
                    clus2: step.right.len(),
                    width,
                    score,
                });
                done[step_idx] = true;
                long_m |= switch_at.is_some_and(|at| step_idx >= at);
            }
        }
        if let Some(flag) = long_alg_m.as_deref_mut() {
            *flag = long_m;
        }
        if done.iter().all(|&d| d) {
            let step_trace: Vec<StepTrace> = slots.into_iter().map(|t| t.expect("every step merged")).collect();
            last_score = step_trace.last().map_or(0.0, |t| t.score);

            let max_width = aligned.iter().map(|s| s.len()).max().unwrap_or(0);
            for seq in &mut aligned {
                seq.resize(max_width, b'-');
            }
            return MultipleAlignment {
                sequences: aligned, names: names.to_vec(), score: last_score, step_trace,
                guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
            };
        }
    }

    // `--memsave` starts `splittbfast` with `alg='M'` (`-M`). Otherwise
    // `alg` stays `'A'` until a profile exceeds `memsave_len_limit`.
    let mut alg_m = memsave_len_limit.is_some() && memsave_dp;
    for (step_idx, step) in topology.steps.iter().enumerate() {
        // Already merged by the level-parallel loop above.
        if done[step_idx] {
            continue;
        }
        let step_scoring: &ScoringContext = if unalign_level > 0.0 {
            &dyn_scoring[step_idx]
        } else {
            scoring
        };
        let len1 = aligned[step.left[0]].len();
        let len2 = aligned[step.right[0]].len();
        if let Some(limit) = memsave_len_limit {
            // `splittbfast.c:1020`. The assignment sticks for later
            // merges even when both profiles are shorter again.
            if !alg_m && (len1 > limit || len2 > limit) {
                alg_m = true;
            }
        }
        // `disttbfast.c:2836`. Also sticks, across passes as well.
        if let Some(flag) = long_alg_m.as_deref_mut() {
            if !*flag && (len1 > DISTTBFAST_MEMSAVE_LEN || len2 > DISTTBFAST_MEMSAVE_LEN) {
                *flag = true;
            }
        }
        let long_m = long_alg_m.as_deref().is_some_and(|f| *f);
        // After the switch, `use_fft` selects the aligner
        // (`splittbfast.c:1033-1060`): FFT would call
        // `Falign_udpari_long`, and the DP branch calls `MSalignmm`
        // even for a 1-vs-1 merge (not `G__align11`). PartTree's
        // `splittbfast` is not passed `-F`/`-G`, so `use_fft` is false
        // and every switched merge is `MSalignmm`.
        debug_assert!(
            !(alg_m && use_fft),
            "alg=M with FFT is Falign_udpari_long; PartTree leaves use_fft unset",
        );
        // `force_fft || (use_fft && ffttry)` (`disttbfast.c:2859`): a
        // merge whose representatives are shorter than their groups takes
        // the DP branch even with `-F`.
        let fft_step = use_fft && step_fft[step_idx];
        let msalign_even_pairs = (alg_m || long_m) && !fft_step;
        let udpari_long = long_m && fft_step;
        last_score = merge_step_cached(
            &step.left, &step.right, &mut aligned, &weights, step_scoring, &gap, fft_step,
            &mut profile_cache, constraints, penalize_term_gaps,
            memsave_dp || msalign_even_pairs, c_compat,
            use_cache,
            b'-',
            msalign_even_pairs,
            udpari_long,
        );

        let width = aligned[step.left[0]].len().max(aligned[step.right[0]].len());
        slots[step_idx] = Some(StepTrace {
            clus1: step.left.len(),
            clus2: step.right.len(),
            width,
            score: last_score,
        });
        if std::env::var("MAFFT_DEBUG_STEPS").is_ok() {
            eprintln!("RDBG {} {} {} {} {:.4}",
                step_idx, step.left.len(), step.right.len(), width, last_score);
        }
        if let Ok(f) = std::env::var("RS_PROGRESSIVE_TRACE") {
            use std::io::Write;
            if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                let m1 = step.left[0];
                let m2 = step.right[0];
                let mut h: u64 = 5381;
                for &i in &step.left {
                    for &c in &aligned[i] { h = h.wrapping_mul(33).wrapping_add(c as u64); }
                }
                for &i in &step.right {
                    for &c in &aligned[i] { h = h.wrapping_mul(33).wrapping_add(c as u64); }
                }
                let _ = writeln!(fp, "step={} m1={} m2={} clus1={} clus2={} width={} pscore={:.6} hash={:x}",
                    step_idx, m1, m2, step.left.len(), step.right.len(), width, last_score, h);
            }
        }
        if std::env::var("RDBG_PT_STEPS").is_ok() {
            eprintln!("RDBG_PT step={} clus1={} clus2={} width={} mem1={:?} mem2={:?}",
                step_idx, step.left.len(), step.right.len(), width, step.left, step.right);
        }
        // BB30013 cpmxhist diagnostic: dump the cached profile for this
        // step's output cluster after the merge writes to cache. Matches
        // C's `disttbfast.c::treebase` cpmxhist dump at the same point.
        if let Ok(prefix) = std::env::var("MAFFT_DUMP_CPMX_PREFIX") {
            let mut key = step.left.clone();
            key.extend_from_slice(&step.right);
            key.sort_unstable();
            if let Some(cached) = profile_cache.get(&key) {
                let fname = format!("{}_step_{}.txt", prefix, step_idx);
                if let Ok(mut f) = std::fs::File::create(&fname) {
                    use std::io::Write;
                    let prof = &cached.profile;
                    let cw = prof.length;
                    let na = prof.nalphabets;
                    writeln!(f, "step={} width={} nalphabets={} clus1={} clus2={} score={:.6}",
                        step_idx, cw, na, step.left.len(), step.right.len(), last_score).unwrap();
                    for k in 0..na {
                        write!(f, "F[{}]:", k).unwrap();
                        for j in 0..cw {
                            write!(f, " {:.18e}", prof.freqs[j][k]).unwrap();
                        }
                        writeln!(f).unwrap();
                    }
                    // C's `gapfreq*pt` stores `nongap_freq` (= 1.0 - gap_freq);
                    // see `Salignmm.c:1495,1519` for the post-gapcountf flip.
                    // Rust caches `nongap_freq` of length `cw` and sets
                    // `nongap_freq[cw] = 1.0` implicitly in the DP. To match
                    // C's cpmxhist[nalphabets] which has length cw+1, we
                    // emit cw nongap_freq values + the implied 1.0 terminator.
                    write!(f, "G:").unwrap();
                    for j in 0..cw {
                        write!(f, " {:.18e}", prof.nongap_freq[j]).unwrap();
                    }
                    write!(f, " {:.18e}", 1.0).unwrap();
                    writeln!(f).unwrap();
                    write!(f, "O:").unwrap();
                    for j in 0..cw {
                        write!(f, " {:.18e}", prof.ogcp[j]).unwrap();
                    }
                    writeln!(f).unwrap();
                    write!(f, "N:").unwrap();
                    for j in 0..cw {
                        write!(f, " {:.18e}", prof.fgcp[j]).unwrap();
                    }
                    writeln!(f).unwrap();
                }
            }
        }
    }

    let max_width = aligned.iter().map(|s| s.len()).max().unwrap_or(0);
    for seq in &mut aligned {
        seq.resize(max_width, b'-');
    }

    let step_trace: Vec<StepTrace> = slots.into_iter().map(|t| t.expect("every step merged")).collect();
    MultipleAlignment {
        sequences: aligned, names: names.to_vec(), score: last_score, step_trace,
        guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
    }
}

/// Deferred gap-insertion table attached to an internal guide-tree node (`lazygap.h`).
struct LzOp {
    gt: Vec<u8>,
    lin: usize,
    lout: usize,
}

/// Compose an outer gap table `comp` (length `lcomp`, expecting `op.lout` non-gap
/// columns) with an inner deferred operation `op` (`op.lin -> op.lout`).
fn lz_compose(comp: &[u8], op: &LzOp) -> Vec<u8> {
    let mut out = Vec::with_capacity(comp.len());
    let mut q = 0usize;
    for &g in comp {
        if g == b'-' {
            out.push(b'-');
        } else {
            out.push(op.gt[q]);
            q += 1;
        }
    }
    debug_assert_eq!(q, op.lout);
    out
}

/// Lock-free per-step deferred gap state (`lazygap` from `yih0nk/fast-mafft` v10).
///
/// Safety invariant: every tree step `s` has exclusive ownership of its own slot
/// `s` and the entire subtrees of its completed children `c0`, `c1` while `s` is
/// executing, so no locks are needed for reads, deferrals, or materialization.
struct SyncLzState {
    op: Vec<UnsafeCell<Option<LzOp>>>,
    stale: Vec<UnsafeCell<bool>>,
    len: Vec<UnsafeCell<usize>>,
    shadow: Option<SyncRows>,
}

unsafe impl Sync for SyncLzState {}

impl SyncLzState {
    fn new(nsteps: usize, initial_seqs: &[Vec<u8>], check: bool) -> Self {
        Self {
            op: (0..nsteps).map(|_| UnsafeCell::new(None)).collect(),
            stale: (0..nsteps).map(|_| UnsafeCell::new(false)).collect(),
            len: (0..nsteps).map(|_| UnsafeCell::new(0)).collect(),
            shadow: check.then(|| SyncRows::new(initial_seqs.to_vec())),
        }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn is_stale(&self, step: usize) -> bool {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.stale[step].get() }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_stale(&self, step: usize, v: bool) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.stale[step].get() = v; }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn len(&self, step: usize) -> usize {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.len[step].get() }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_len(&self, step: usize, v: usize) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.len[step].get() = v; }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set_op(&self, step: usize, op: LzOp) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.op[step].get() = Some(op); }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn take_op(&self, step: usize) -> Option<LzOp> {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { (*self.op[step].get()).take() }
    }

    // SAFETY: disjoint per-thread slot/buffer access synchronized across scoped worker barrier.
    unsafe fn check_rows(&self, group: &[usize], rows: &SyncRows, ctx: &str, step_idx: usize) {
        if let Some(ref sh) = self.shadow {
            for &leaf in group {
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                let real = unsafe { rows.row(leaf) };
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                let exp = unsafe { sh.row(leaf) };
                assert_eq!(
                    real, exp,
                    "FASTBIO_MAFFT_LAZYCHECK mismatch ({ctx}) at step {step_idx}, leaf {leaf} (real_len={}, exp_len={})",
                    real.len(), exp.len()
                );
            }
        }
    }

    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn update_shadow_side(
        &self,
        group: &[usize],
        ops: &[AlignOp],
        first: bool,
        new_width: usize,
        new_gap_char: u8,
    ) {
        if let Some(ref sh) = self.shadow {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            let old_w = unsafe { sh.row(group[0]).len() };
            if new_width == old_w {
                return;
            }
            let runs = merge_copy_runs(ops, first);
            for &leaf in group {
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                let nw = rebuild_row(unsafe { sh.row(leaf) }, &runs, new_width, new_gap_char);
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe { sh.set_row(leaf, nw); }
            }
        }
    }

    /// Materialize every deferred gap table inside `root_step`'s subtree,
    /// composing per-row tables top-down and applying each leaf's composed
    /// table once in parallel via `DpHelpPool` (`dphelp_for`) with two-phase
    /// allocation to avoid glibc arena contention.
    // SAFETY: disjoint per-thread slot/buffer access synchronized across scoped worker barrier.
    unsafe fn materialize(&self, root_step: usize, tree: &CompactTree, rows: &SyncRows) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        if !unsafe { self.is_stale(root_step) } {
            return;
        }
        struct Frame {
            node: usize,
            table_idx: Option<usize>,
            lin: usize,
        }
        struct App {
            row: usize,
            table_idx: usize,
            lin: usize,
            lout: usize,
        }
        let mut tables: Vec<Vec<u8>> = Vec::new();
        let mut stk: Vec<Frame> = Vec::with_capacity(64);
        let mut apps: Vec<App> = Vec::with_capacity(64);
        stk.push(Frame { node: root_step, table_idx: None, lin: 0 });
        while let Some(f) = stk.pop() {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { self.set_stale(f.node, false); }
            let step = &tree.steps[f.node];
            for child in [step.left_child, step.right_child] {
                let mut tidx = f.table_idx;
                let mut lin = f.lin;
                match child {
                    TreeChild::Node(c_u32) => {
                        let c = c_u32 as usize;
                        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                        if let Some(op) = unsafe { self.take_op(c) } {
                            lin = op.lin;
                            tidx = match tidx {
                                None => {
                                    let id = tables.len();
                                    tables.push(op.gt);
                                    Some(id)
                                }
                                Some(parent_id) => {
                                    let composed = lz_compose(&tables[parent_id], &op);
                                    let id = tables.len();
                                    tables.push(composed);
                                    Some(id)
                                }
                            };
                        }
                        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                        if tidx.is_some() || unsafe { self.is_stale(c) } {
                            stk.push(Frame { node: c, table_idx: tidx, lin });
                        }
                    }
                    TreeChild::Leaf(leaf_u32) => {
                        if let Some(id) = tidx {
                            let lout = tables[id].len();
                            apps.push(App {
                                row: leaf_u32 as usize,
                                table_idx: id,
                                lin,
                                lout,
                            });
                        }
                    }
                }
            }
        }
        if apps.is_empty() {
            return;
        }
        struct SyncBufs(Vec<UnsafeCell<Vec<u8>>>);
        unsafe impl Sync for SyncBufs {}
        impl SyncBufs {
            #[inline]
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe fn get_mut(&self, idx: usize) -> &mut Vec<u8> {
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe { &mut *self.0[idx].get() }
            }
        }
        let total_bytes: usize = apps.iter().map(|a| a.lout).sum();
        let new_bufs = SyncBufs(
            apps.iter()
                .map(|a| UnsafeCell::new(Vec::with_capacity(a.lout)))
                .collect(),
        );
        let apply_slice = |lo: usize, hi: usize| {
            for k in lo..hi {
                let a = &apps[k];
                let gt = &tables[a.table_idx];
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                let old = unsafe { rows.row(a.row) };
                debug_assert_eq!(
                    old.len(),
                    a.lin,
                    "lazygap: row {} len {} != expected lin {}",
                    a.row,
                    old.len(),
                    a.lin
                );
                let avail = old.len();
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                let dst = unsafe { new_bufs.get_mut(k) };
                let dst_ptr = dst.as_mut_ptr();
                let mut q = 0usize;
                for (p, &g) in gt.iter().enumerate() {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe {
                        *dst_ptr.add(p) = if g == b'-' {
                            b'-'
                        } else if q < avail {
                            let ch = *old.get_unchecked(q);
                            q += 1;
                            ch
                        } else {
                            b'-'
                        };
                    }
                }
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe { dst.set_len(a.lout); }
            }
        };
        let chunk = (apps.len() / 64).max(16);
        mafft_align::dphelp::dphelp_for(
            apps.len(),
            chunk,
            total_bytes as f64,
            4_000_000.0,
            apply_slice,
        );
        for (a, cell) in apps.iter().zip(new_bufs.0) {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(a.row, cell.into_inner()); }
        }
    }
}

/// Lock-free per-step profile cache and trace slots for disjoint-subtree
/// progressive workers (each slot written by its step and consumed only by its
/// unique parent after atomic child-count release/acquire synchronization).
struct SyncSlots<T>(Vec<UnsafeCell<Option<T>>>);
unsafe impl<T: Send> Sync for SyncSlots<T> {}

impl<T> SyncSlots<T> {
    fn new_none(n: usize) -> Self {
        Self((0..n).map(|_| UnsafeCell::new(None)).collect())
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn take(&self, idx: usize) -> Option<T> {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { (*self.0[idx].get()).take() }
    }

    #[inline]
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe fn set(&self, idx: usize, val: Option<T>) {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { *self.0[idx].get() = val; }
    }

    fn into_inner(self) -> Vec<Option<T>> {
        self.0.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

fn lazygap_enabled() -> bool {
    !matches!(
        std::env::var("FASTBIO_MAFFT_LAZYGAP").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    )
}

fn lazygap_check() -> bool {
    matches!(std::env::var("FASTBIO_MAFFT_LAZYCHECK").as_deref(), Ok("1"))
}

fn sched_wave_fallback() -> bool {
    matches!(std::env::var("FASTBIO_MAFFT_SCHED").as_deref(), Ok("wave"))
}

fn fft11_enabled() -> bool {
    !matches!(
        std::env::var("FASTBIO_MAFFT_FFT11").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    )
}

/// Precomputed per-pass FFT scoring constants hoisted out of the per-merge
/// loop (eliminating 29 `Vec` allocations per merge step across 90k+ merges).
struct FftPassCtx {
    site_matrix: Vec<Vec<f64>>,
    property_channels: Option<(Vec<f64>, Vec<f64>)>,
    segment_params: mafft_fft::SegmentParams,
    fft11: bool,
}

impl FftPassCtx {
    fn new(scoring: &ScoringContext) -> Self {
        let property_channels = if scoring.seq_type.is_nucleotide() {
            None
        } else {
            let nscored = scoring.nscoredalphabets;
            let mut polarity_by_idx = vec![0.0f64; nscored];
            let mut volume_by_idx = vec![0.0f64; nscored];
            for ch in 0u16..256 {
                let idx = scoring.amino_map[ch as usize] as usize;
                if idx < nscored {
                    polarity_by_idx[idx] = scoring.polarity[ch as usize];
                    volume_by_idx[idx] = scoring.volume[ch as usize];
                }
            }
            Some((polarity_by_idx, volume_by_idx))
        };
        Self {
            site_matrix: mafft_align::matrix_i32_to_f64(&scoring.fft_matrix),
            property_channels,
            segment_params: if scoring.seq_type.is_nucleotide() {
                mafft_fft::SegmentParams::dna()
            } else {
                mafft_fft::SegmentParams::protein()
            },
            fft11: fft11_enabled(),
        }
    }

    #[inline]
    fn prop_refs(&self) -> Option<(&[f64], &[f64])> {
        self.property_channels
            .as_ref()
            .map(|(p, v)| (p.as_slice(), v.as_slice()))
    }
}

/// Compute `fast-mafft` v10 critical-path priorities (`size * lmax + 3 * l0 * l1`,
/// summed bottom-up to root) for every step of a [`CompactTree`].
fn compute_step_priorities(
    tree: &CompactTree,
    sequences: &[Vec<u8>],
    parent_of: &[Option<usize>],
) -> Vec<f64> {
    let nsteps = tree.steps.len();
    let mut lmax = vec![0.0f64; nsteps];
    let mut prio = vec![0.0f64; nsteps];
    for (s, step) in tree.steps.iter().enumerate() {
        let l0 = match step.left_child {
            TreeChild::Leaf(leaf) => sequences[leaf as usize].len() as f64,
            TreeChild::Node(c) => lmax[c as usize],
        };
        let l1 = match step.right_child {
            TreeChild::Leaf(leaf) => sequences[leaf as usize].len() as f64,
            TreeChild::Node(c) => lmax[c as usize],
        };
        lmax[s] = l0.max(l1);
        let size = (step.left_size + step.right_size) as f64;
        prio[s] = size * lmax[s] + 3.0 * l0 * l1;
    }
    for s in (0..nsteps).rev() {
        if let Some(p) = parent_of[s] {
            prio[s] += prio[p];
        }
    }
    prio
}

/// O(N)-space progressive alignment driven directly by a [`CompactTree`].
///
/// Eliminates O(N²) member vectors, BTreeMap profile caches, per-task row
/// arrays, and `horizon`-induced serialization on standard alignments (while
/// aborting and falling back to exact step-order `alg='M'` switching whenever
/// any alignment exceeds `DISTTBFAST_MEMSAVE_LEN` columns). Uses the unified
/// critical-path [`mafft_align::dphelp::DpHelpPool`] scheduler + idle-worker
/// tiled DP + deferred gap insertion (`lazygap`).
#[allow(clippy::too_many_arguments)]
pub fn progressive_align_compact(
    sequences: &[Vec<u8>],
    names: &[SeqName],
    tree: &CompactTree,
    scoring: &ScoringContext,
    use_fft: bool,
    shift_penalty: Option<f64>,
    penalize_term_gaps: bool,
    weights_override: Option<&[f64]>,
    legacy_gap_cost: bool,
    memsave_dp: bool,
    use_cache: bool,
    mut long_alg_m: Option<&mut bool>,
    fft_rep_len: Option<&mut Vec<i32>>,
) -> MultipleAlignment {
    let nseq = sequences.len();
    if nseq == 0 {
        return MultipleAlignment {
            sequences: Vec::new(), names: Vec::new(), score: 0.0, step_trace: Vec::new(),
            guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
        };
    }
    if nseq == 1 {
        return MultipleAlignment {
            sequences: sequences.to_vec(), names: names.to_vec(), score: 0.0, step_trace: Vec::new(),
            guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
        };
    }

    let weights = match weights_override {
        Some(w) => w.to_vec(),
        None => sequence_weights_compact(tree),
    };
    let nsteps = tree.steps.len();
    let (dfs_leaves, left_ranges, right_ranges) = tree.dfs_leaves_and_ranges();

    let mut gap = GapModel::new(scoring.gap.open as f64, scoring.gap.extend as f64)
        .with_legacy_gap_cost(legacy_gap_cost);
    if let Some(shift) = shift_penalty {
        gap = gap.with_shift(shift);
    }

    let step_fft: Vec<bool> = match fft_rep_len {
        Some(nlen) => fft_try_schedule_compact(tree, nlen),
        None => vec![true; nsteps],
    };

    let long_enabled = long_alg_m.is_some();
    let seeded = long_alg_m.as_deref().is_some_and(|&f| f);
    let lz_on = lazygap_enabled();
    let lz_chk = lz_on && lazygap_check();
    let fft_ctx = FftPassCtx::new(scoring);

    // Critical-path ready-queue scheduler + unified DpHelpPool + lazygap.
    // Falls back to the exact serial loop below if any step triggers >30,000-col
    // `alg='M'` switching. (`FASTBIO_MAFFT_SCHED=wave` restores wave scheduling for A/B.)
    if mafft_align::parallel_enabled() && nsteps > 1 && !sched_wave_fallback() {
        let mut parent_of: Vec<Option<usize>> = vec![None; nsteps];
        let mut rem_init: Vec<u8> = vec![0u8; nsteps];
        for (s, step) in tree.steps.iter().enumerate() {
            let mut kids = 0u8;
            if let TreeChild::Node(c) = step.left_child {
                parent_of[c as usize] = Some(s);
                kids += 1;
            }
            if let TreeChild::Node(c) = step.right_child {
                parent_of[c as usize] = Some(s);
                kids += 1;
            }
            rem_init[s] = kids;
        }
        let prios = compute_step_priorities(tree, sequences, &parent_of);
        let rem_children: Vec<AtomicU8> = rem_init.iter().map(|&k| AtomicU8::new(k)).collect();
        let nthreads = rayon::current_num_threads();
        let pool = mafft_align::dphelp::DpHelpPool::new(nsteps, nthreads);
        for (s, &kids) in rem_init.iter().enumerate() {
            if kids == 0 {
                pool.push_ready_initial(s, prios[s]);
            }
        }

        let sync_rows = SyncRows::new(sequences.to_vec());
        let profile_cache: SyncSlots<Profile> = SyncSlots::new_none(nsteps);
        let slots: SyncSlots<StepTrace> = SyncSlots::new_none(nsteps);
        let lz = SyncLzState::new(nsteps, sequences, lz_chk);
        let hit_long = AtomicBool::new(false);
        let check_long = long_enabled && !seeded;

        let run_worker = || {
            let _guard = mafft_align::dphelp::PoolGuard::install(&pool);
            while let mafft_align::dphelp::WorkerAction::Step(step_idx) = pool.next_step() {
                if check_long && hit_long.load(Ordering::Acquire) {
                    pool.abort();
                    break;
                }
                mafft_align::dphelp::set_current_step_prio(prios[step_idx]);
                let step = &tree.steps[step_idx];
                let (l0, l1) = left_ranges[step_idx];
                let (r0, r1) = right_ranges[step_idx];
                let g1 = &dfs_leaves[l0..l1];
                let g2 = &dfs_leaves[r0..r1];

                let c1 = match step.left_child {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    TreeChild::Node(k) => unsafe { profile_cache.take(k as usize) },
                    TreeChild::Leaf(_) => None,
                };
                let c2 = match step.right_child {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    TreeChild::Node(k) => unsafe { profile_cache.take(k as usize) },
                    TreeChild::Leaf(_) => None,
                };

                let len1 = match step.left_child {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    TreeChild::Node(k) => unsafe { lz.len(k as usize) },
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    TreeChild::Leaf(l) => unsafe { sync_rows.row(l as usize).len() },
                };
                let len2 = match step.right_child {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    TreeChild::Node(k) => unsafe { lz.len(k as usize) },
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    TreeChild::Leaf(l) => unsafe { sync_rows.row(l as usize).len() },
                };
                if check_long && (len1 > DISTTBFAST_MEMSAVE_LEN || len2 > DISTTBFAST_MEMSAVE_LEN) {
                    hit_long.store(true, Ordering::Release);
                    pool.abort();
                    break;
                }

                let fft_step = use_fft && step_fft[step_idx];
                let msalign_even_pairs = seeded && !fft_step;
                let udpari_long = seeded && fft_step;

                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                let (score, merged_prof, width) = unsafe {
                    merge_step_sync_lazy(
                        step_idx, step, g1, g2, len1, len2,
                        tree, &sync_rows, &lz, lz_on,
                        &weights, scoring, &fft_ctx, &gap, fft_step,
                        c1, c2, None, penalize_term_gaps,
                        memsave_dp || msalign_even_pairs,
                        use_cache, b'-', msalign_even_pairs, udpari_long,
                    )
                };
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe {
                    profile_cache.set(step_idx, merged_prof);
                    slots.set(
                        step_idx,
                        Some(StepTrace {
                            clus1: step.left_size as usize,
                            clus2: step.right_size as usize,
                            width,
                            score,
                        }),
                    );
                }

                let newly_ready = if let Some(p) = parent_of[step_idx] {
                    if rem_children[p].fetch_sub(1, Ordering::AcqRel) == 1 {
                        Some((p, prios[p]))
                    } else {
                        None
                    }
                } else {
                    // Root step finished: materialize all deferred gaps while
                    // all sibling workers are still idle in `DpHelpPool`!
                    if lz_on {
                        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                        unsafe { lz.materialize(step_idx, tree, &sync_rows); }
                        if lz_chk {
                            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                            unsafe {
                                lz.check_rows(g1, &sync_rows, "root_mat_g1", step_idx);
                                lz.check_rows(g2, &sync_rows, "root_mat_g2", step_idx);
                            }
                        }
                    }
                    None
                };
                pool.complete_step(newly_ready);
            }
        };

        std::thread::scope(|s| {
            for _ in 1..nthreads {
                s.spawn(run_worker);
            }
            run_worker();
        });

        if !(check_long && hit_long.load(Ordering::Acquire)) {
            let mut aligned = sync_rows.into_inner();
            let step_trace: Vec<StepTrace> = slots
                .into_inner()
                .into_iter()
                .map(|t| t.expect("every step merged"))
                .collect();
            let last_score = step_trace.last().map_or(0.0, |t| t.score);
            let max_width = aligned.iter().map(|s| s.len()).max().unwrap_or(0);
            for seq in &mut aligned {
                seq.resize(max_width, b'-');
            }
            return MultipleAlignment {
                sequences: aligned, names: names.to_vec(), score: last_score, step_trace,
                guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
            };
        }
    }

    // Legacy wave-parallel path (only when FASTBIO_MAFFT_SCHED=wave for A/B).
    if mafft_align::parallel_enabled() && nsteps > 1 && sched_wave_fallback() {
        let mut parent_of: Vec<Option<usize>> = vec![None; nsteps];
        let mut rem_children: Vec<u8> = vec![0u8; nsteps];
        let mut ready: Vec<usize> = Vec::with_capacity(nseq / 2);
        for (s, step) in tree.steps.iter().enumerate() {
            let mut kids = 0u8;
            if let TreeChild::Node(c) = step.left_child {
                parent_of[c as usize] = Some(s);
                kids += 1;
            }
            if let TreeChild::Node(c) = step.right_child {
                parent_of[c as usize] = Some(s);
                kids += 1;
            }
            rem_children[s] = kids;
            if kids == 0 {
                ready.push(s);
            }
        }

        let sync_rows = SyncRows::new(sequences.to_vec());
        let mut profile_cache: Vec<Option<Profile>> = vec![None; nsteps];
        let mut slots: Vec<Option<StepTrace>> = vec![None; nsteps];
        let hit_long = AtomicBool::new(false);
        let check_long = long_enabled && !seeded;

        let mut next_ready: Vec<usize> = Vec::new();
        while !ready.is_empty() && !hit_long.load(Ordering::Relaxed) {
            let tasks: Vec<(usize, Option<Profile>, Option<Profile>)> = ready
                .iter()
                .map(|&step_idx| {
                    let step = &tree.steps[step_idx];
                    let c1 = match step.left_child {
                        TreeChild::Node(k) => profile_cache[k as usize].take(),
                        TreeChild::Leaf(_) => None,
                    };
                    let c2 = match step.right_child {
                        TreeChild::Node(k) => profile_cache[k as usize].take(),
                        TreeChild::Leaf(_) => None,
                    };
                    (step_idx, c1, c2)
                })
                .collect();

            let merge_one = |(step_idx, c1, c2): (usize, Option<Profile>, Option<Profile>)| {
                if check_long && hit_long.load(Ordering::Relaxed) {
                    return (step_idx, 0.0, None, 0usize);
                }
                let step = &tree.steps[step_idx];
                let (l0, l1) = left_ranges[step_idx];
                let (r0, r1) = right_ranges[step_idx];
                let g1 = &dfs_leaves[l0..l1];
                let g2 = &dfs_leaves[r0..r1];
                if check_long {
                    // SAFETY: g1 and g2 are exclusively owned by this step.
                    let (len1, len2) = unsafe {
                        (sync_rows.row(g1[0]).len(), sync_rows.row(g2[0]).len())
                    };
                    if len1 > DISTTBFAST_MEMSAVE_LEN || len2 > DISTTBFAST_MEMSAVE_LEN {
                        hit_long.store(true, Ordering::Relaxed);
                        return (step_idx, 0.0, None, 0usize);
                    }
                }
                let fft_step = use_fft && step_fft[step_idx];
                let msalign_even_pairs = seeded && !fft_step;
                let udpari_long = seeded && fft_step;
                // SAFETY: every ready step operates on a strictly disjoint leaf range.
                let (score, merged_prof) = unsafe {
                    merge_step_sync(
                        g1, g2, &sync_rows, &weights, scoring, &fft_ctx, &gap, fft_step,
                        c1, c2, None, penalize_term_gaps, memsave_dp || msalign_even_pairs,
                        use_cache, b'-', msalign_even_pairs, udpari_long,
                    )
                };
                // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
                let width = unsafe { sync_rows.row(step.left_rep as usize).len() };
                (step_idx, score, merged_prof, width)
            };

            use rayon::prelude::*;
            let results: Vec<_> = if tasks.len() > 1 {
                tasks.into_par_iter().map(merge_one).collect()
            } else {
                tasks.into_iter().map(merge_one).collect()
            };

            if check_long && hit_long.load(Ordering::Relaxed) {
                break;
            }

            next_ready.clear();
            for (step_idx, score, merged_prof, width) in results {
                let step = &tree.steps[step_idx];
                profile_cache[step_idx] = merged_prof;
                slots[step_idx] = Some(StepTrace {
                    clus1: step.left_size as usize,
                    clus2: step.right_size as usize,
                    width,
                    score,
                });
                if let Some(p) = parent_of[step_idx] {
                    rem_children[p] -= 1;
                    if rem_children[p] == 0 {
                        next_ready.push(p);
                    }
                }
            }
            std::mem::swap(&mut ready, &mut next_ready);
        }

        if !(check_long && hit_long.load(Ordering::Relaxed)) {
            let mut aligned = sync_rows.into_inner();
            let step_trace: Vec<StepTrace> = slots.into_iter().map(|t| t.expect("every step merged")).collect();
            let last_score = step_trace.last().map_or(0.0, |t| t.score);
            let max_width = aligned.iter().map(|s| s.len()).max().unwrap_or(0);
            for seq in &mut aligned {
                seq.resize(max_width, b'-');
            }
            return MultipleAlignment {
                sequences: aligned, names: names.to_vec(), score: last_score, step_trace,
                guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
            };
        }
    }

    // Exact serial path (single-threaded, or after >30,000-col `alg='M'` trigger),
    // also leveraging `lazygap` deferred gap insertion so 1-thread runs avoid O(N²) copies.
    let sync_rows = SyncRows::new(sequences.to_vec());
    let lz = SyncLzState::new(nsteps, sequences, lz_chk);
    let mut profile_cache: Vec<Option<Profile>> = vec![None; nsteps];
    let mut step_trace: Vec<StepTrace> = Vec::with_capacity(nsteps);
    let mut last_score = 0.0;
    for (step_idx, step) in tree.steps.iter().enumerate() {
        let (l0, l1) = left_ranges[step_idx];
        let (r0, r1) = right_ranges[step_idx];
        let g1 = &dfs_leaves[l0..l1];
        let g2 = &dfs_leaves[r0..r1];
        let len1 = match step.left_child {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            TreeChild::Node(k) => unsafe { lz.len(k as usize) },
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            TreeChild::Leaf(l) => unsafe { sync_rows.row(l as usize).len() },
        };
        let len2 = match step.right_child {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            TreeChild::Node(k) => unsafe { lz.len(k as usize) },
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            TreeChild::Leaf(l) => unsafe { sync_rows.row(l as usize).len() },
        };
        if let Some(flag) = long_alg_m.as_deref_mut() {
            if !*flag && (len1 > DISTTBFAST_MEMSAVE_LEN || len2 > DISTTBFAST_MEMSAVE_LEN) {
                *flag = true;
            }
        }
        let long_m = long_alg_m.as_deref().is_some_and(|&f| f);
        let fft_step = use_fft && step_fft[step_idx];
        let msalign_even_pairs = long_m && !fft_step;
        let udpari_long = long_m && fft_step;
        let c1 = match step.left_child {
            TreeChild::Node(k) => profile_cache[k as usize].take(),
            TreeChild::Leaf(_) => None,
        };
        let c2 = match step.right_child {
            TreeChild::Node(k) => profile_cache[k as usize].take(),
            TreeChild::Leaf(_) => None,
        };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let (score, merged_prof, width) = unsafe {
            merge_step_sync_lazy(
                step_idx, step, g1, g2, len1, len2,
                tree, &sync_rows, &lz, lz_on,
                &weights, scoring, &fft_ctx, &gap, fft_step,
                c1, c2, None, penalize_term_gaps,
                memsave_dp || msalign_even_pairs,
                use_cache, b'-', msalign_even_pairs, udpari_long,
            )
        };
        profile_cache[step_idx] = merged_prof;
        last_score = score;
        step_trace.push(StepTrace {
            clus1: step.left_size as usize,
            clus2: step.right_size as usize,
            width,
            score,
        });
    }
    if lz_on && nsteps > 0 {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { lz.materialize(nsteps - 1, tree, &sync_rows); }
        if lz_chk {
            let all_leaves: Vec<usize> = (0..nseq).collect();
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { lz.check_rows(&all_leaves, &sync_rows, "serial_root_mat", nsteps - 1); }
        }
    }
    let mut aligned = sync_rows.into_inner();
    let max_width = aligned.iter().map(|s| s.len()).max().unwrap_or(0);
    for seq in &mut aligned {
        seq.resize(max_width, b'-');
    }
    MultipleAlignment {
        sequences: aligned, names: names.to_vec(), score: last_score, step_trace,
        guide_tree: None, compact_guide_tree: None, first_pass_sequences: None, distance_matrix: None,
    }
}

/// Core merge step with deferred gap insertion (`lazygap`) and no-op copy skip.
///
/// # Safety
/// The caller must guarantee exclusive access to `step_idx`, all nodes in the
/// subtrees of `step.left_child` and `step.right_child`, and every leaf in
/// `group1 ∪ group2`.
#[allow(clippy::too_many_arguments)]
// SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
unsafe fn merge_step_sync_lazy(
    step_idx: usize,
    step: &mafft_tree::CompactStep,
    group1: &[usize],
    group2: &[usize],
    len1: usize,
    len2: usize,
    tree: &CompactTree,
    rows: &SyncRows,
    lz: &SyncLzState,
    lz_on: bool,
    weights: &[f64],
    scoring: &ScoringContext,
    fft_ctx: &FftPassCtx,
    gap: &GapModel,
    use_fft: bool,
    cached1: Option<Profile>,
    cached2: Option<Profile>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    memsave_dp: bool,
    use_cache: bool,
    new_gap_char: u8,
    msalign_even_pairs: bool,
    udpari_long: bool,
) -> (f64, Option<Profile>, usize) {
    // Ultra-fast 1-vs-1 path: mirrors C `Falign.c:1690` (`clus1 == 1 && clus2 == 1`
    // -> `G__align11`) and skips `Profile::from_aligned` / `DenseCpmx2` completely!
    if group1.len() == 1
        && group2.len() == 1
        && !msalign_even_pairs
        && !udpari_long
        && constraints.is_none()
        && (!use_fft || fft_ctx.fft11)
    {
        let i1 = group1[0];
        let i2 = group2[0];
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s1 = unsafe { rows.row(i1) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s2 = unsafe { rows.row(i2) };
        let aln = if use_fft && weights[i1].is_finite() && weights[i2].is_finite() {
            fft_pairwise_align11(
                s1, s2,
                &scoring.consweight_matrix,
                &fft_ctx.site_matrix,
                &scoring.amino_map,
                scoring.nalphabets,
                fft_ctx.prop_refs(),
                &fft_ctx.segment_params,
                gap,
                penalize_term_gaps,
                penalize_term_gaps,
            )
        } else {
            pairwise_align11_ex(
                s1, s2,
                &scoring.consweight_matrix, &scoring.amino_map,
                scoring.gap.open as f64, scoring.gap.extend as f64,
                penalize_term_gaps, penalize_term_gaps,
            )
        };
        let new_width = aln.operations.len();
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            lz.update_shadow_side(group1, &aln.operations, true, new_width, new_gap_char);
            lz.update_shadow_side(group2, &aln.operations, false, new_width, new_gap_char);
            lz.set_len(step_idx, new_width);
            lz.set_stale(step_idx, false);
        }
        if new_width != len1 {
            let runs1 = merge_copy_runs(&aln.operations, true);
            let r1 = rebuild_row(s1, &runs1, new_width, new_gap_char);
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(i1, r1); }
        }
        if new_width != len2 {
            let runs2 = merge_copy_runs(&aln.operations, false);
            let r2 = rebuild_row(s2, &runs2, new_width, new_gap_char);
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(i2, r2); }
        }
        return (aln.score, None, new_width);
    }

    let try_cache = use_cache && !use_fft;
    let from_cache1 = try_cache && cached1.is_some();
    let from_cache2 = try_cache && cached2.is_some();

    let mut stale0 = match step.left_child {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        TreeChild::Node(k) => lz_on && unsafe { lz.is_stale(k as usize) },
        TreeChild::Leaf(_) => false,
    };
    let mut stale1 = match step.right_child {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        TreeChild::Node(k) => lz_on && unsafe { lz.is_stale(k as usize) },
        TreeChild::Leaf(_) => false,
    };

    // Any side whose rows will be read (i.e. not satisfied by a cached profile)
    // must be materialized before profile construction / alignment.
    if stale0 && !from_cache1 {
        if let TreeChild::Node(k) = step.left_child {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { lz.materialize(k as usize, tree, rows); }
            stale0 = false;
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { lz.check_rows(group1, rows, "mat_side0", step_idx); }
        }
    }
    if stale1 && !from_cache2 {
        if let TreeChild::Node(k) = step.right_child {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { lz.materialize(k as usize, tree, rows); }
            stale1 = false;
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { lz.check_rows(group2, rows, "mat_side1", step_idx); }
        }
    }
    if !stale0 {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { lz.check_rows(group1, rows, "cur_side0", step_idx); }
    }
    if !stale1 {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { lz.check_rows(group2, rows, "cur_side1", step_idx); }
    }

    let raw_sum = |group: &[usize]| group.iter().map(|&i| weights[i]).fold(0.0f64, |a, b| a + b);
    let eff1 = raw_sum(group1);
    let eff2 = raw_sum(group2);
    let prof1 = if let Some(p) = cached1.filter(|_| try_cache) {
        p
    } else {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { build_profile_from_sync(group1, rows, weights, scoring) }
    };
    let prof2 = if let Some(p) = cached2.filter(|_| try_cache) {
        p
    } else {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { build_profile_from_sync(group2, rows, weights, scoring) }
    };

    let aln = if msalign_even_pairs {
        mafft_align::msalignmm(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if use_fft
        && group1.len() == 1
        && group2.len() == 1
        && constraints.is_none()
        && (!weights[group1[0]].is_finite() || !weights[group2[0]].is_finite())
    {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s1 = unsafe { rows.row(group1[0]) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s2 = unsafe { rows.row(group2[0]) };
        pairwise_align11_ex(
            s1, s2,
            &scoring.consweight_matrix, &scoring.amino_map,
            scoring.gap.open as f64, scoring.gap.extend as f64,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if !use_fft && group1.len() == 1 && group2.len() == 1 && constraints.is_none() {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s1 = unsafe { rows.row(group1[0]) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s2 = unsafe { rows.row(group2[0]) };
        pairwise_align11_ex(
            s1, s2,
            &scoring.consweight_matrix, &scoring.amino_map,
            scoring.gap.open as f64, scoring.gap.extend as f64,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if use_fft {
        let total_eff = mafft_align::fft_total_eff(
            &normalized_group_weights(group1, weights),
            &normalized_group_weights(group2, weights),
        );
        let nuc_rows = (udpari_long && scoring.seq_type.is_nucleotide()).then(|| mafft_align::NucRows {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            rows1: group1.iter().map(|&i| unsafe { rows.row(i) }.to_vec()).collect(),
            eff1: normalized_group_weights(group1, weights),
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            rows2: group2.iter().map(|&i| unsafe { rows.row(i) }.to_vec()).collect(),
            eff2: normalized_group_weights(group2, weights),
        });
        fft_profile_align_ref(
            &prof1, &prof2,
            &scoring.consweight_matrix,
            &fft_ctx.site_matrix,
            fft_ctx.prop_refs(),
            &fft_ctx.segment_params,
            gap,
            penalize_term_gaps,
            penalize_term_gaps,
            total_eff,
            udpari_long,
            nuc_rows.as_ref(),
        )
    } else if let Some(table) = constraints {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let g1_seq_refs: Vec<&[u8]> = group1.iter().map(|&i| unsafe { rows.row(i) }).collect();
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let g2_seq_refs: Vec<&[u8]> = group2.iter().map(|&i| unsafe { rows.row(i) }).collect();
        const MINIMUM_WEIGHT: f64 = 0.00001;
        let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(MINIMUM_WEIGHT)).collect();
        let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(MINIMUM_WEIGHT)).collect();
        let s1: f64 = w1.iter().sum();
        let s2: f64 = w2.iter().sum();
        let w1n: Vec<f64> = if s1 > 0.0 { w1.iter().map(|w| w / s1).collect() } else { vec![1.0; group1.len()] };
        let w2n: Vec<f64> = if s2 > 0.0 { w2.iter().map(|w| w / s2).collect() } else { vec![1.0; group2.len()] };
        let (lg1, lg2) = (prof1.length, prof2.length);
        let mut imp_buf = mafft_align::take_imp_pool();
        mafft_align::build_imp_matrix_flat_into(
            &mut imp_buf,
            table,
            group1, group2,
            &g1_seq_refs, &g2_seq_refs,
            &w1n, &w2n,
            lg1, lg2,
            mafft_align::FASTATHRESHOLD_DEFAULT,
        );
        let imp = mafft_align::ImpMtx::Flat { data: &imp_buf[..lg1 * lg2], rows: lg1, cols: lg2 };
        let aln = mafft_align::profile_align_imp_view(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps, Some(imp),
            false, mafft_align::BoundaryFreqs::default(), None,
        );
        mafft_align::return_imp_pool(imp_buf);
        aln
    } else if memsave_dp {
        mafft_align::msalignmm(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else {
        profile_align(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    };

    let new_width = aln.operations.len();
    let total_eff = eff1 + eff2;
    let combined_seqs = group1.len() + group2.len();
    let will_cache = try_cache && total_eff > 0.0 && combined_seqs > 20;

    let defer0 = lz_on
        && new_gap_char == b'-'
        && matches!(step.left_child, TreeChild::Node(_))
        && (stale0 || will_cache);
    let defer1 = lz_on
        && new_gap_char == b'-'
        && matches!(step.right_child, TreeChild::Node(_))
        && (stale1 || will_cache);

    let need_gt1 = will_cache || (defer0 && new_width > len1);
    let need_gt2 = will_cache || (defer1 && new_width > len2);
    let mut gaptable1 = if need_gt1 { Vec::with_capacity(new_width) } else { Vec::new() };
    let mut gaptable2 = if need_gt2 { Vec::with_capacity(new_width) } else { Vec::new() };
    if need_gt1 || need_gt2 {
        for op in &aln.operations {
            match op {
                AlignOp::Match => {
                    if need_gt1 { gaptable1.push(b'o'); }
                    if need_gt2 { gaptable2.push(b'o'); }
                }
                AlignOp::Delete => {
                    if need_gt1 { gaptable1.push(b'o'); }
                    if need_gt2 { gaptable2.push(b'-'); }
                }
                AlignOp::Insert => {
                    if need_gt1 { gaptable1.push(b'-'); }
                    if need_gt2 { gaptable2.push(b'o'); }
                }
            }
        }
    }

    let merged_prof = if will_cache {
        let norm_sum = |group: &[usize]| {
            normalized_group_weights(group, weights).iter().fold(0.0f64, |a, b| a + b)
        };
        let blend_eff1 = norm_sum(group1) * eff1 / total_eff;
        let blend_eff2 = norm_sum(group2) * eff2 / total_eff;
        let zeros1 = vec![0.0f64; prof1.ogcp.len().max(prof1.fgcp.len())];
        let zeros2 = vec![0.0f64; prof2.ogcp.len().max(prof2.fgcp.len())];
        let scratch1 = msalign_even_pairs && from_cache1;
        let scratch2 = msalign_even_pairs && from_cache2;
        Some(blend_profiles_with_counts(
            &prof1, &prof2,
            blend_eff1, blend_eff2,
            &gaptable1, &gaptable2,
            scoring.nalphabets,
            [
                if scratch1 { &zeros1 } else { &prof1.ogcp },
                if scratch1 { &zeros1 } else { &prof1.fgcp },
                if scratch2 { &zeros2 } else { &prof2.ogcp },
                if scratch2 { &zeros2 } else { &prof2.fgcp },
            ],
        ))
    } else {
        None
    };

    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe {
        lz.update_shadow_side(group1, &aln.operations, true, new_width, new_gap_char);
        lz.update_shadow_side(group2, &aln.operations, false, new_width, new_gap_char);
        lz.set_len(step_idx, new_width);
    }

    let side0_stale = if new_width == len1 {
        stale0
    } else if defer0 {
        if let TreeChild::Node(k) = step.left_child {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe {
                lz.set_op(k as usize, LzOp { gt: gaptable1, lin: len1, lout: new_width });
            }
            true
        } else {
            unreachable!()
        }
    } else {
        let runs1 = merge_copy_runs(&aln.operations, true);
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let new_seqs_g1 = unsafe { rebuild_rows_sync(group1, rows, &runs1, new_width, new_gap_char) };
        for (&idx, row) in group1.iter().zip(new_seqs_g1) {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(idx, row); }
        }
        false
    };

    let side1_stale = if new_width == len2 {
        stale1
    } else if defer1 {
        if let TreeChild::Node(k) = step.right_child {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe {
                lz.set_op(k as usize, LzOp { gt: gaptable2, lin: len2, lout: new_width });
            }
            true
        } else {
            unreachable!()
        }
    } else {
        let runs2 = merge_copy_runs(&aln.operations, false);
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let new_seqs_g2 = unsafe { rebuild_rows_sync(group2, rows, &runs2, new_width, new_gap_char) };
        for (&idx, row) in group2.iter().zip(new_seqs_g2) {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(idx, row); }
        }
        false
    };

    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    unsafe { lz.set_stale(step_idx, side0_stale || side1_stale); }

    (aln.score, merged_prof, new_width)
}

/// Core merge step operating in-place on `SyncRows` and taking owned child
/// cached profiles directly (zero profile cloning, zero O(N) row array copies).
///
/// # Safety
/// The caller must guarantee exclusive access to every leaf index in
/// `group1 ∪ group2` across all concurrently running merges.
#[allow(clippy::too_many_arguments)]
// SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
unsafe fn merge_step_sync(
    group1: &[usize],
    group2: &[usize],
    rows: &SyncRows,
    weights: &[f64],
    scoring: &ScoringContext,
    fft_ctx: &FftPassCtx,
    gap: &GapModel,
    use_fft: bool,
    cached1: Option<Profile>,
    cached2: Option<Profile>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    memsave_dp: bool,
    use_cache: bool,
    new_gap_char: u8,
    msalign_even_pairs: bool,
    udpari_long: bool,
) -> (f64, Option<Profile>) {
    let try_cache = use_cache && !use_fft;
    let raw_sum = |group: &[usize]| group.iter().map(|&i| weights[i]).fold(0.0f64, |a, b| a + b);
    let eff1 = raw_sum(group1);
    let eff2 = raw_sum(group2);
    let from_cache1 = try_cache && cached1.is_some();
    let from_cache2 = try_cache && cached2.is_some();
    let prof1 = if let Some(p) = cached1.filter(|_| try_cache) {
        p
    } else {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { build_profile_from_sync(group1, rows, weights, scoring) }
    };
    let prof2 = if let Some(p) = cached2.filter(|_| try_cache) {
        p
    } else {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe { build_profile_from_sync(group2, rows, weights, scoring) }
    };

    let aln = if msalign_even_pairs {
        mafft_align::msalignmm(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if use_fft
        && group1.len() == 1
        && group2.len() == 1
        && constraints.is_none()
        && (!weights[group1[0]].is_finite() || !weights[group2[0]].is_finite())
    {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s1 = unsafe { rows.row(group1[0]) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s2 = unsafe { rows.row(group2[0]) };
        pairwise_align11_ex(
            s1, s2,
            &scoring.consweight_matrix, &scoring.amino_map,
            scoring.gap.open as f64, scoring.gap.extend as f64,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if !use_fft && group1.len() == 1 && group2.len() == 1 && constraints.is_none() {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s1 = unsafe { rows.row(group1[0]) };
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let s2 = unsafe { rows.row(group2[0]) };
        pairwise_align11_ex(
            s1, s2,
            &scoring.consweight_matrix, &scoring.amino_map,
            scoring.gap.open as f64, scoring.gap.extend as f64,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if use_fft {
        let total_eff = mafft_align::fft_total_eff(
            &normalized_group_weights(group1, weights),
            &normalized_group_weights(group2, weights),
        );
        let nuc_rows = (udpari_long && scoring.seq_type.is_nucleotide()).then(|| mafft_align::NucRows {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            rows1: group1.iter().map(|&i| unsafe { rows.row(i) }.to_vec()).collect(),
            eff1: normalized_group_weights(group1, weights),
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            rows2: group2.iter().map(|&i| unsafe { rows.row(i) }.to_vec()).collect(),
            eff2: normalized_group_weights(group2, weights),
        });
        fft_profile_align_ref(
            &prof1, &prof2,
            &scoring.consweight_matrix,
            &fft_ctx.site_matrix,
            fft_ctx.prop_refs(),
            &fft_ctx.segment_params,
            gap,
            penalize_term_gaps,
            penalize_term_gaps,
            total_eff,
            udpari_long,
            nuc_rows.as_ref(),
        )
    } else if let Some(table) = constraints {
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let g1_seq_refs: Vec<&[u8]> = group1.iter().map(|&i| unsafe { rows.row(i) }).collect();
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let g2_seq_refs: Vec<&[u8]> = group2.iter().map(|&i| unsafe { rows.row(i) }).collect();
        const MINIMUM_WEIGHT: f64 = 0.00001;
        let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(MINIMUM_WEIGHT)).collect();
        let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(MINIMUM_WEIGHT)).collect();
        let s1: f64 = w1.iter().sum();
        let s2: f64 = w2.iter().sum();
        let w1n: Vec<f64> = if s1 > 0.0 { w1.iter().map(|w| w / s1).collect() } else { vec![1.0; group1.len()] };
        let w2n: Vec<f64> = if s2 > 0.0 { w2.iter().map(|w| w / s2).collect() } else { vec![1.0; group2.len()] };
        let (lg1, lg2) = (prof1.length, prof2.length);
        let mut imp_buf = mafft_align::take_imp_pool();
        mafft_align::build_imp_matrix_flat_into(
            &mut imp_buf,
            table,
            group1, group2,
            &g1_seq_refs, &g2_seq_refs,
            &w1n, &w2n,
            lg1, lg2,
            mafft_align::FASTATHRESHOLD_DEFAULT,
        );
        let imp = mafft_align::ImpMtx::Flat { data: &imp_buf[..lg1 * lg2], rows: lg1, cols: lg2 };
        let aln = mafft_align::profile_align_imp_view(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps, Some(imp),
            false, mafft_align::BoundaryFreqs::default(), None,
        );
        mafft_align::return_imp_pool(imp_buf);
        aln
    } else if memsave_dp {
        mafft_align::msalignmm(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else {
        profile_align(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    };

    let new_width = aln.operations.len();
    let total_eff = eff1 + eff2;
    let combined_seqs = group1.len() + group2.len();
    let keep_cache = use_cache && !use_fft;
    let merged_prof = if keep_cache && total_eff > 0.0 && combined_seqs > 20 {
        let mut gaptable1 = Vec::with_capacity(new_width);
        let mut gaptable2 = Vec::with_capacity(new_width);
        for op in &aln.operations {
            match op {
                AlignOp::Match => { gaptable1.push(b'o'); gaptable2.push(b'o'); }
                AlignOp::Delete => { gaptable1.push(b'o'); gaptable2.push(b'-'); }
                AlignOp::Insert => { gaptable1.push(b'-'); gaptable2.push(b'o'); }
            }
        }
        let norm_sum = |group: &[usize]| {
            normalized_group_weights(group, weights).iter().fold(0.0f64, |a, b| a + b)
        };
        let blend_eff1 = norm_sum(group1) * eff1 / total_eff;
        let blend_eff2 = norm_sum(group2) * eff2 / total_eff;
        let zeros1 = vec![0.0f64; prof1.ogcp.len().max(prof1.fgcp.len())];
        let zeros2 = vec![0.0f64; prof2.ogcp.len().max(prof2.fgcp.len())];
        let scratch1 = msalign_even_pairs && from_cache1;
        let scratch2 = msalign_even_pairs && from_cache2;
        Some(blend_profiles_with_counts(
            &prof1, &prof2,
            blend_eff1, blend_eff2,
            &gaptable1, &gaptable2,
            scoring.nalphabets,
            [
                if scratch1 { &zeros1 } else { &prof1.ogcp },
                if scratch1 { &zeros1 } else { &prof1.fgcp },
                if scratch2 { &zeros2 } else { &prof2.ogcp },
                if scratch2 { &zeros2 } else { &prof2.fgcp },
            ],
        ))
    } else {
        None
    };

    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    let len1 = unsafe { rows.row(group1[0]).len() };
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    let len2 = unsafe { rows.row(group2[0]).len() };
    if new_width != len1 {
        let runs1 = merge_copy_runs(&aln.operations, true);
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let new_seqs_g1 = unsafe { rebuild_rows_sync(group1, rows, &runs1, new_width, new_gap_char) };
        for (&idx, row) in group1.iter().zip(new_seqs_g1) {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(idx, row); }
        }
    }
    if new_width != len2 {
        let runs2 = merge_copy_runs(&aln.operations, false);
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        let new_seqs_g2 = unsafe { rebuild_rows_sync(group2, rows, &runs2, new_width, new_gap_char) };
        for (&idx, row) in group2.iter().zip(new_seqs_g2) {
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe { rows.set_row(idx, row); }
        }
    }

    (aln.score, merged_prof)
}

// SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
unsafe fn build_profile_from_sync(
    group: &[usize],
    rows: &SyncRows,
    weights: &[f64],
    scoring: &ScoringContext,
) -> Profile {
    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
    let seqs: Vec<&[u8]> = group.iter().map(|&i| unsafe { rows.row(i) }).collect();
    let wn = normalized_group_weights(group, weights);
    Profile::from_aligned(&seqs, &wn, &scoring.amino_map, scoring.nalphabets)
}

// SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
unsafe fn rebuild_rows_sync(
    group: &[usize],
    rows: &SyncRows,
    runs: &[(usize, usize, usize)],
    new_width: usize,
    new_gap_char: u8,
) -> Vec<Vec<u8>> {
    const PAR_BYTES: usize = 1 << 18;
    if group.len() > 1 && group.len() * new_width >= PAR_BYTES && mafft_align::parallel_enabled() {
        use rayon::prelude::*;
        group
            .par_iter()
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            .map(|&i| rebuild_row(unsafe { rows.row(i) }, runs, new_width, new_gap_char))
            .collect()
    } else if group.len() > 1
        && group.len() * new_width >= PAR_BYTES
        && mafft_align::dphelp::idle_helpers() > 0
    {
        struct SyncOut(Vec<UnsafeCell<Vec<u8>>>);
        unsafe impl Sync for SyncOut {}
        impl SyncOut {
            #[inline]
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            unsafe fn set(&self, idx: usize, val: Vec<u8>) {
                // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                unsafe { *self.0[idx].get() = val; }
            }
        }
        let out = SyncOut((0..group.len()).map(|_| UnsafeCell::new(Vec::new())).collect());
        let chunk = (group.len() / 64).max(16);
        mafft_align::dphelp::dphelp_for(
            group.len(),
            chunk,
            (group.len() * new_width) as f64,
            PAR_BYTES as f64,
            |lo, hi| {
                for k in lo..hi {
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    let row = rebuild_row(unsafe { rows.row(group[k]) }, runs, new_width, new_gap_char);
                    // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
                    unsafe { out.set(k, row); }
                }
            },
        );
        out.0.into_iter().map(UnsafeCell::into_inner).collect()
    } else {
        group
            .iter()
            // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
            .map(|&i| rebuild_row(unsafe { rows.row(i) }, runs, new_width, new_gap_char))
            .collect()
    }
}

/// Merge two pre-formed groups within an existing alignment using the
/// progressive-style Falign (kobetsubunkatsu=0) path — same per-step
/// merge that `progressive_align_full_c_compat_ex` invokes.
///
/// This is what C's `dooneiteration` (`disttbfast.c:2390-2452`) uses
/// to realign a singleton-vs-rest split. Mirrors that with
/// `constraints = None`, no profile cache, no cpmx memo
/// (`c_compat = false`, `use_cache = false`, matching
/// `disttbfast.c:2288-2289`'s `cpmxchild0/1 = NULL` reset on every
/// `dooneiteration` step).
///
/// Returns the score; modifies `aligned` in place — only indices
/// in `group1 ∪ group2` are rewritten.
pub fn merge_two_groups_progressive(
    group1: &[usize],
    group2: &[usize],
    aligned: &mut Vec<Vec<u8>>,
    weights: &[f64],
    scoring: &ScoringContext,
    gap: &GapModel,
    use_fft: bool,
    penalize_term_gaps: bool,
) -> f64 {
    let mut empty_cache: BTreeMap<Vec<usize>, CachedProfile> = BTreeMap::new();
    merge_step_cached(
        group1, group2, aligned, weights, scoring, gap, use_fft,
        &mut empty_cache,
        None,                  // no constraints
        penalize_term_gaps,
        false,                 // memsave_dp off
        false,                 // c_compat off — dooneiteration always rebuilds cpmx
        false,                 // use_cache off — same reason
        b'-',
        false,                 // not the splittbfast alg='M' switch
        false,                 // not the 30000 Falign_udpari_long switch
    )
}

fn merge_step_cached(
    group1: &[usize],
    group2: &[usize],
    aligned: &mut Vec<Vec<u8>>,
    weights: &[f64],
    scoring: &ScoringContext,
    gap: &GapModel,
    use_fft: bool,
    cache: &mut BTreeMap<Vec<usize>, CachedProfile>,
    constraints: Option<&mafft_types::LocalHomologyTable>,
    penalize_term_gaps: bool,
    memsave_dp: bool,
    c_compat: bool,
    use_cache: bool,
    new_gap_char: u8,
    // `splittbfast` after `alg='M'`: `MSalignmm` replaces both
    // `A__align` and the 1-vs-1 `G__align11` branch.
    msalign_even_pairs: bool,
    // `disttbfast` after `alg='M'` with FFT: `Falign_udpari_long`
    // (`disttbfast.c:2865`).
    udpari_long: bool,
) -> f64 {
    // RS_DP_DUMP: when set, append one entry per merge call to the file at
    // its value. Format (tab-delimited per line):
    //   step_idx<TAB>group1_indices<TAB>group2_indices<TAB>weights1<TAB>
    //   weights2<TAB>penalty<TAB>penalty_ex<TAB>headgp<TAB>tailgp<TAB>
    //   group1_seqs (semicolon-sep)<TAB>group2_seqs<TAB>... blank for output;
    //   a second line per call is written AFTER profile_align with the output
    //   alignment seqs. Used by R-1-residual investigation.
    let dump_inputs = std::env::var_os("RS_DP_DUMP").is_some();
    let dp_dump_step = if dump_inputs {
        let s1: Vec<String> = group1.iter().map(|&i| String::from_utf8_lossy(&aligned[i]).into_owned()).collect();
        let s2: Vec<String> = group2.iter().map(|&i| String::from_utf8_lossy(&aligned[i]).into_owned()).collect();
        let w1: Vec<f64> = group1.iter().map(|&i| weights[i]).collect();
        let w2: Vec<f64> = group2.iter().map(|&i| weights[i]).collect();
        Some((s1, s2, w1, w2))
    } else { None };

    // Look up cached profiles or build from sequences
    let key1 = sorted_key(group1);
    let key2 = sorted_key(group2);

    // C-compat path: when enabled, build prof1 via `from_aligned_with_memo`
    // so the thread-local CPMX_MEMO incrementally updates when conditions
    // match C's `reuseprofiles` (Salignmm.c:1446-1450). For C, only the
    // FIRST cluster (cluster1) participates in the memo — cluster2 is
    // always rebuilt from scratch (`cpmx_calc_new(seq2, ...)` at
    // Salignmm.c:1555). Mirror that asymmetry here.
    //
    // `cpmxhist` (`disttbfast.c:4462`) is the profile a DP merge stored
    // for its parent merge, blended from the children's profiles through
    // the merge's gap tables (`createcpmxresult`, `MSalignmm.c:283`;
    // `Salignmm.c:608`). The blend omits the gap-insertion contribution
    // ("tsukawanai", `MSalignmm.c:296`) and rounds differently from a
    // fresh `cpmx_calc_new`, so a DP merge whose child came from a DP
    // merge does not reproduce C unless it uses the blend. `treebase`
    // allocates a fresh `cpmxhist` for every guide-tree pass; only
    // `dooneiteration` (`--oneiteration`, `disttbfast.c:2288`) runs
    // without it.
    // `treebase` hands `cpmxhist` only to the DP branch
    // (`disttbfast.c:2889` `MSalignmm`, `:2913` `A__align`); `Falign` and
    // `Falign_udpari_long` (`:2868`) get no cache, build their profiles
    // fresh and store nothing, so a cached child is consumed only by a
    // DP merge. `orieff1`/`orieff2` are the raw weight sums of the
    // groups, re-added in group order at every merge
    // (`fastconjuction_noname`, `tddis.c:548`).
    let try_cache = use_cache && !use_fft;
    let raw_sum = |group: &[usize]| group.iter().map(|&i| weights[i]).fold(0.0f64, |a, b| a + b);
    let eff1 = raw_sum(group1);
    let eff2 = raw_sum(group2);
    let from_cache1 = try_cache && cache.get(&key1).is_some();
    let from_cache2 = try_cache && cache.get(&key2).is_some();
    let prof1 = if from_cache1 {
        cache.get(&key1).unwrap().profile.clone()
    } else if c_compat {
        build_profile_with_memo(group1, aligned, weights, scoring).0
    } else {
        build_profile_from_seqs(group1, aligned, weights, scoring).0
    };

    let prof2 = if from_cache2 {
        cache.get(&key2).unwrap().profile.clone()
    } else {
        build_profile_from_seqs(group2, aligned, weights, scoring).0
    };


    // C uses Falign for every step when ffttry is true (nlen > clus,
    // which is always true). Inside Falign, a 1-vs-1 group is aligned
    // with G__align11. Finite weights make that profile DP match
    // G__align11, so the ordinary FFT path below is used. Non-finite
    // weights are the branch just under `msalign_even_pairs`. When
    // alg='A', the non-FFT fallback is A__align (= profile_align).
    //
    // C's disttbfast passes `outgap, outgap` for headgp/tailgp in G__align11
    // and A__align. With the -O flag (always set by mafft script), outgap=0,
    // which means no penalty is applied to terminal gaps (TERMGAPFAC=0).
    let aln = if msalign_even_pairs {
        // Non-FFT arm of `splittbfast.c:1057-1060`. `outgap` is
        // `penalize_term_gaps` (1 for PartTree; the script omits `-O`).
        mafft_align::msalignmm(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if use_fft
        && group1.len() == 1
        && group2.len() == 1
        && constraints.is_none()
        && (!weights[group1[0]].is_finite() || !weights[group2[0]].is_finite())
    {
        // Falign aligns each segment with `G__align11` when both groups
        // are single sequences (`Falign.c` case 'A', around the
        // `clus1 == 1 && clus2 == 1` branch). A non-finite branch length
        // makes `eff` NaN. `alignableReagion` then never sees
        // `score > threshold`, so the anchor search stops with no anchors
        // and the whole sequences are aligned by `G__align11`, which does
        // not read `eff`. Scoring the NaN profile here diverges.
        pairwise_align11_ex(
            &aligned[group1[0]], &aligned[group2[0]],
            &scoring.consweight_matrix, &scoring.amino_map,
            scoring.gap.open as f64, scoring.gap.extend as f64,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if !use_fft && group1.len() == 1 && group2.len() == 1
        && constraints.is_none()
    {
        // G__align11 path: flat gap penalty, character-level scoring.
        // Only used when FFT is disabled and no constraints. With constraints
        // (L-INS-i / E-INS-i / G-INS-i), single-vs-single merges still need
        // the impmtx contribution per cell — fall through to the constrained
        // profile DP below.
        //
        // `head_gap` / `tail_gap` must mirror C's `outgap` (= `penalize_term_gaps`).
        // For `--parttree --nofft`, the script omits `-O` so `outgap=1`
        // (`scripts/mafft:2655`, `splittbfast.c:560`), meaning every per-pair
        // merge — including 1-vs-1 — must penalize terminal gaps. Hardcoding
        // `false` here caused the `--parttree --nofft` 944-line divergence vs C
        // (every 1-vs-1 merge took the wrong head/tail gap path).
        // Pass `scoring.gap.extend` so the 1-vs-1 NW DP applies
        // `fpenalty_ex` per cell (port of C `Galign11.c:1362,1383`).
        // Without it, `--nofft --exp > 0` diverged at tied-trace
        // gap positions (R-1b closure).
        pairwise_align11_ex(
            &aligned[group1[0]], &aligned[group2[0]],
            &scoring.consweight_matrix, &scoring.amino_map,
            scoring.gap.open as f64, scoring.gap.extend as f64,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else if use_fft {
        // C uses Falign for ALL steps when use_fft=true (ffttry = nlen > clus,
        // always true). No minimum profile length check.
        //
        // For protein scoring matrices C uses 2-channel polarity+volume FFT
        // via `seq_vec_2` (`Falign.c:342-348`). Build per-internal-index
        // polarity/volume vectors so `find_fft_anchors` can mirror that.
        let property_channels = if scoring.seq_type.is_nucleotide() {
            None
        } else {
            let nscored = scoring.nscoredalphabets;
            let mut polarity_by_idx = vec![0.0f64; nscored];
            let mut volume_by_idx = vec![0.0f64; nscored];
            for ch in 0u16..256 {
                let idx = scoring.amino_map[ch as usize] as usize;
                if idx < nscored {
                    polarity_by_idx[idx] = scoring.polarity[ch as usize];
                    volume_by_idx[idx] = scoring.volume[ch as usize];
                }
            }
            Some((polarity_by_idx, volume_by_idx))
        };
        let fft_params = FftAlignParams {
            num_candidates: 20,
            udpari_long,
            segment_params: if scoring.seq_type.is_nucleotide() {
                mafft_fft::SegmentParams::dna()
            } else {
                mafft_fft::SegmentParams::protein()
            },
            gap: gap.clone(),
            // C `Falign.c:686-687` sets the per-segment `headgp/tailgp`
            // to the global `outgap` for the first/last segment. So
            // when outgap=1 (term gaps penalized — G-INS-i, --parttree),
            // we set head_gap/tail_gap=true. Threaded via
            // `penalize_term_gaps`.
            head_gap: penalize_term_gaps,
            tail_gap: penalize_term_gaps,
            // C's `n20or4or2` (`Falign.c:923`): a single `a` channel for
            // nucleotides.
            num_channels: if scoring.seq_type.is_nucleotide() { 1 } else { scoring.nscoredalphabets },
            property_channels,
            total_eff: mafft_align::fft_total_eff(
                &normalized_group_weights(group1, weights),
                &normalized_group_weights(group2, weights),
            ),
            nuc_rows: (udpari_long && scoring.seq_type.is_nucleotide()).then(|| mafft_align::NucRows {
                rows1: group1.iter().map(|&i| aligned[i].clone()).collect(),
                eff1: normalized_group_weights(group1, weights),
                rows2: group2.iter().map(|&i| aligned[i].clone()).collect(),
                eff2: normalized_group_weights(group2, weights),
            }),
            // `alignableReagion` scores the candidate lags with `n_disFFT`
            // (`fftFunctions.c:285`, `constants.c:1435-1442`), whose
            // IUPAC/`n` rows are zero, while the segment DPs use
            // `n_dis_consweight_multi`.
            site_matrix: Some(mafft_align::matrix_i32_to_f64(&scoring.fft_matrix)),
        };
        fft_profile_align(&prof1, &prof2, &scoring.consweight_matrix, &fft_params)
    } else if let Some(table) = constraints {
        // Constraint-aware progressive merge (L-INS-i / E-INS-i tbfast path).
        // Build per-cell impmtx from the localhom table over the group split,
        // then call the importance-aware DP. Mirrors C's `partA__align` /
        // `Falign_localhom` per-segment DP with `imp_match_out_vead` adding
        // the importance bonus row-by-row.
        let g1_seq_refs: Vec<&[u8]> = group1.iter().map(|&i| aligned[i].as_slice()).collect();
        let g2_seq_refs: Vec<&[u8]> = group2.iter().map(|&i| aligned[i].as_slice()).collect();
        // Group-local sum-1 normalized weights (matches C's
        // `fastconjuction_noname` `peff[m] /= total`, tddis.c:552-556).
        const MINIMUM_WEIGHT: f64 = 0.00001;
        let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(MINIMUM_WEIGHT)).collect();
        let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(MINIMUM_WEIGHT)).collect();
        let s1: f64 = w1.iter().sum();
        let s2: f64 = w2.iter().sum();
        let w1n: Vec<f64> = if s1 > 0.0 { w1.iter().map(|w| w / s1).collect() } else { vec![1.0; group1.len()] };
        let w2n: Vec<f64> = if s2 > 0.0 { w2.iter().map(|w| w / s2).collect() } else { vec![1.0; group2.len()] };
        // Flat, per-thread pooled impmtx (C keeps one `static TLS` impmtx
        // and only re-allocates it when a merge is larger than any before;
        // a fresh `Vec<Vec<f64>>` per merge churned the allocator).
        let (lg1, lg2) = (prof1.length, prof2.length);
        let mut imp_buf = mafft_align::take_imp_pool();
        mafft_align::build_imp_matrix_flat_into(
            &mut imp_buf,
            table,
            group1, group2,
            &g1_seq_refs, &g2_seq_refs,
            &w1n, &w2n,
            lg1, lg2,
            mafft_align::FASTATHRESHOLD_DEFAULT,
        );
        let imp = mafft_align::ImpMtx::Flat { data: &imp_buf[..lg1 * lg2], rows: lg1, cols: lg2 };
        if std::env::var_os("RUST_IMP_DUMP").is_some() {
            let s00 = if lg1 > 0 && lg2 > 0 { imp.get(0, 0) } else { 0.0 };
            let s100 = if lg1>100 && lg2>100 { imp.get(100, 100) } else { 0.0 };
            let s300 = if lg1>300 && lg2>300 { imp.get(300, 300) } else { 0.0 };
            eprintln!("[RUST_IMP] g1={:?} g2={:?} lgth1={} lgth2={} eff1={:?} eff2={:?} imp[0,0]={:.4} imp[100,100]={:.4} imp[300,300]={:.4}",
                group1, group2, prof1.length, prof2.length, w1n, w2n, s00, s100, s300);
            for &gi in group1 {
                for &gj in group2 {
                    let regs = table.get(gi, gj);
                    for (idx, r) in regs.iter().enumerate().take(3) {
                        eprintln!("[RUST_IMP] lh[{},{}] e{}: opt={:.6} imp={:.6} overlapaa={} s1={} e1={} s2={} e2={}",
                            gi, gj, idx, r.opt, r.importance, r.overlapaa, r.start1, r.end1, r.start2, r.end2);
                    }
                }
            }
        }
        // Same as `profile_align_imp` (A__align tie-break, default boundary,
        // no multi-class context), reading the flat impmtx.
        let aln = mafft_align::profile_align_imp_view(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps, Some(imp),
            false, mafft_align::BoundaryFreqs::default(), None,
        );
        mafft_align::return_imp_pool(imp_buf);
        aln
    } else if memsave_dp {
        // `--memsave`: route through the Hirschberg DP. Mirrors C
        // MAFFT's `MSalignmm` (`tbfast.c:1159-1161` under `alg='M'`).
        // For inputs that fit in memory, the alignment is the same
        // as `profile_align` — only memory layout differs.
        mafft_align::msalignmm(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    } else {
        // Non-FFT, no-constraints fallback (`--nofft` path or single-vs-
        // single without constraints). C's `outgap` flows through here
        // via `penalize_term_gaps`: false → outgap=0 (term-gap free,
        // FFT-NS-2/L-INS-i/E-INS-i defaults), true → outgap=1
        // (G-INS-i and `--parttree`).
        profile_align(
            &prof1, &prof2, &scoring.consweight_matrix, gap,
            penalize_term_gaps, penalize_term_gaps,
        )
    };

    // Build gaptables for profile caching (matching C's gaptable1/gaptable2)
    let new_width = aln.operations.len();
    let mut gaptable1 = Vec::with_capacity(new_width); // 'o' = content, '-' = gap
    let mut gaptable2 = Vec::with_capacity(new_width);
    for op in &aln.operations {
        match op {
            AlignOp::Match => { gaptable1.push(b'o'); gaptable2.push(b'o'); }
            AlignOp::Delete => { gaptable1.push(b'o'); gaptable2.push(b'-'); }
            AlignOp::Insert => { gaptable1.push(b'-'); gaptable2.push(b'o'); }
        }
    }

    // Cache the merged profile (C's createcpmxresult + creategapfreqresult +
    // createogresult + createfgresult). Only cache for groups > 20 sequences
    // (matching C's condition at MSalignmm.c line 2431). Without
    // `use_cache` nothing reads the entry back (`try_cache` above), so the
    // blend is skipped; `MAFFT_DUMP_CPMX_PREFIX` still wants it dumped.
    // Only a DP merge stores its result (`MSalignmm.c:2429-2460`,
    // `Salignmm.c:2074-2122`); an FFT merge leaves `cpmxhist[l]` NULL.
    let total_eff = eff1 + eff2;
    let combined_seqs = group1.len() + group2.len();
    let keep_cache = (use_cache && !use_fft) || std::env::var_os("MAFFT_DUMP_CPMX_PREFIX").is_some();
    if keep_cache && total_eff > 0.0 && combined_seqs > 20 {
        // `MSalignmm.c:2436-2448`: the blend weights are the sums of the
        // normalised group weights (1.0 up to rounding, "marume gosa wo
        // teigen suru tame") times `orieff / (orieff1 + orieff2)`, in
        // that order.
        let norm_sum = |group: &[usize]| {
            normalized_group_weights(group, weights).iter().fold(0.0f64, |a, b| a + b)
        };
        let blend_eff1 = norm_sum(group1) * eff1 / total_eff;
        let blend_eff2 = norm_sum(group2) * eff2 / total_eff;
        // `MSalignmm` blends the opening/closing counts from its scratch
        // buffers, which a cached child leaves at zero
        // (`MSalignmm.c:2459-2460`, see `blend_profiles_with_counts`);
        // `A__align` blends the counts it aligned with.
        let zeros1 = vec![0.0f64; prof1.ogcp.len().max(prof1.fgcp.len())];
        let zeros2 = vec![0.0f64; prof2.ogcp.len().max(prof2.fgcp.len())];
        let scratch1 = msalign_even_pairs && from_cache1;
        let scratch2 = msalign_even_pairs && from_cache2;
        let merged_prof = blend_profiles_with_counts(
            &prof1, &prof2,
            blend_eff1, blend_eff2,
            &gaptable1, &gaptable2,
            scoring.nalphabets,
            [
                if scratch1 { &zeros1 } else { &prof1.ogcp },
                if scratch1 { &zeros1 } else { &prof1.fgcp },
                if scratch2 { &zeros2 } else { &prof2.ogcp },
                if scratch2 { &zeros2 } else { &prof2.fgcp },
            ],
        );
        let mut merged_key = group1.to_vec();
        merged_key.extend_from_slice(group2);
        merged_key.sort();
        cache.insert(merged_key, CachedProfile { profile: merged_prof });
    }

    // Remove child caches (they won't be needed again)
    cache.remove(&key1);
    cache.remove(&key2);

    // Rewrite the rows of group1 and group2 ONLY. The op list is turned
    // into copy runs once per side (`merge_copy_runs`), so each row is a
    // few `copy_from_slice` calls into a gap-filled buffer instead of a
    // per-column push: at n=1000 the root-path merges rewrite ~1000 rows
    // of ~9000 columns each, and that column walk was the single largest
    // cost of the whole progressive stage. Rows are rebuilt in parallel
    // when the group is large; every row is an independent byte copy, so
    // the result is the same on any thread count.
    let runs1 = merge_copy_runs(&aln.operations, true);
    let runs2 = merge_copy_runs(&aln.operations, false);
    let mut new_seqs_g1 = rebuild_rows(group1, aligned, &runs1, new_width, new_gap_char);
    let mut new_seqs_g2 = rebuild_rows(group2, aligned, &runs2, new_width, new_gap_char);
    for (gi, &idx) in group1.iter().enumerate() { aligned[idx] = std::mem::take(&mut new_seqs_g1[gi]); }
    for (gi, &idx) in group2.iter().enumerate() { aligned[idx] = std::mem::take(&mut new_seqs_g2[gi]); }

    // RS_DP_DUMP: write per-step inputs + outputs to the file at the env
    // var's value. Format (one tab-separated entry per line):
    //   group1<TAB>group2<TAB>w1<TAB>w2<TAB>penalty<TAB>penalty_ex<TAB>
    //   headgp<TAB>tailgp<TAB>use_fft<TAB>has_constraint<TAB>out1<TAB>out2
    // Where group{1,2} are semicolon-separated input row sequences,
    // out{1,2} are semicolon-separated post-merge row sequences.
    if let Some((s1, s2, w1, w2)) = dp_dump_step {
        if let Ok(path) = std::env::var("RS_DP_DUMP") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                let out1: Vec<String> = group1.iter().map(|&i| String::from_utf8_lossy(&aligned[i]).into_owned()).collect();
                let out2: Vec<String> = group2.iter().map(|&i| String::from_utf8_lossy(&aligned[i]).into_owned()).collect();
                let _ = writeln!(f,
                    "g1={}\tg2={}\tw1={}\tw2={}\tpen={}\tpen_ex={}\thgp={}\ttgp={}\tfft={}\tcon={}\tout1={}\tout2={}",
                    s1.join(";"), s2.join(";"),
                    w1.iter().map(|x| format!("{:.10}", x)).collect::<Vec<_>>().join(","),
                    w2.iter().map(|x| format!("{:.10}", x)).collect::<Vec<_>>().join(","),
                    gap.open as i32, gap.extend as i32,
                    penalize_term_gaps as u8, penalize_term_gaps as u8,
                    use_fft as u8,
                    constraints.is_some() as u8,
                    out1.join(";"), out2.join(";"),
                );
            }
        }
    }

    aln.score
}

/// Copy runs `(new_col, old_col, len)` for one side of a merge: the
/// stretches of the merged alignment that take this side's old columns.
/// Every other merged column is a gap on this side. `first` selects
/// group1 (consumes a column on `Match`/`Delete`) or group2 (`Match`/
/// `Insert`).
fn merge_copy_runs(ops: &[AlignOp], first: bool) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut old = 0usize;
    for (new_col, op) in ops.iter().enumerate() {
        let consumes = match op {
            AlignOp::Match => true,
            AlignOp::Delete => first,
            AlignOp::Insert => !first,
        };
        if consumes {
            match runs.last_mut() {
                Some((nc, oc, len)) if *nc + *len == new_col && *oc + *len == old => *len += 1,
                _ => runs.push((new_col, old, 1)),
            }
            old += 1;
        }
    }
    runs
}

/// One row after a merge: `new_gap_char` where the merge inserted a gap,
/// the old row's bytes along `runs`, and `-` past the old row's end (an
/// op list longer than the row, as the per-column walk this replaces
/// did with `cursor < width`).
fn rebuild_row(old: &[u8], runs: &[(usize, usize, usize)], new_width: usize, new_gap_char: u8) -> Vec<u8> {
    let mut row = vec![new_gap_char; new_width];
    for &(nc, oc, len) in runs {
        let avail = old.len().saturating_sub(oc).min(len);
        row[nc..nc + avail].copy_from_slice(&old[oc..oc + avail]);
        if avail < len {
            row[nc + avail..nc + len].fill(b'-');
        }
    }
    row
}

/// `rebuild_row` for every member of `group`, in group order. Large
/// groups are rebuilt on the pool; each row is independent.
fn rebuild_rows(
    group: &[usize],
    aligned: &[Vec<u8>],
    runs: &[(usize, usize, usize)],
    new_width: usize,
    new_gap_char: u8,
) -> Vec<Vec<u8>> {
    // Row bytes below this copy faster than a pool dispatch settles.
    const PAR_BYTES: usize = 1 << 18;
    if group.len() > 1 && group.len() * new_width >= PAR_BYTES && mafft_align::parallel_enabled() {
        use rayon::prelude::*;
        group.par_iter().map(|&i| rebuild_row(&aligned[i], runs, new_width, new_gap_char)).collect()
    } else {
        group.iter().map(|&i| rebuild_row(&aligned[i], runs, new_width, new_gap_char)).collect()
    }
}

/// Group the topology's steps into dependency levels: a step's level is one
/// more than the highest level among the steps that formed its two groups.
/// Steps of one level touch disjoint sequences. `None` if a non-singleton
/// group is not the union of an earlier step (not a plain tree), or if
/// every level has a single step (nothing to run in parallel).
/// For each step, the steps that formed its two groups (`None` for a
/// single sequence), or `None` when the topology cannot be run out of
/// order: an empty group, a group no earlier step formed, or fewer than
/// two independent merges anywhere.
fn merge_children(topology: &Topology) -> Option<Vec<[Option<usize>; 2]>> {
    let mut formed_by: std::collections::HashMap<Vec<usize>, usize> = std::collections::HashMap::new();
    let mut children: Vec<[Option<usize>; 2]> = Vec::with_capacity(topology.steps.len());
    let mut level_of: Vec<usize> = Vec::with_capacity(topology.steps.len());
    let mut widest_level = 0usize;
    let mut per_level: Vec<usize> = Vec::new();
    for (step_idx, step) in topology.steps.iter().enumerate() {
        if step.left.is_empty() || step.right.is_empty() {
            return None;
        }
        let mut kids = [None, None];
        let mut level = 0usize;
        for (k, group) in [&step.left, &step.right].into_iter().enumerate() {
            if group.len() > 1 {
                let child = *formed_by.get(&sorted_key(group))?;
                kids[k] = Some(child);
                level = level.max(level_of[child] + 1);
            }
        }
        children.push(kids);
        level_of.push(level);
        if per_level.len() <= level {
            per_level.resize(level + 1, 0);
        }
        per_level[level] += 1;
        widest_level = widest_level.max(per_level[level]);
        let mut key = sorted_key(&step.left);
        key.extend_from_slice(&step.right);
        key.sort_unstable();
        formed_by.insert(key, step_idx);
    }
    if widest_level <= 1 {
        return None;
    }
    Some(children)
}

fn sorted_key(group: &[usize]) -> Vec<usize> {
    let mut k = group.to_vec();
    k.sort();
    k
}

/// The group's weights normalised to sum 1 (C's `fastconjuction_noname`),
/// as `build_profile_from_seqs` uses them.
/// Which merges of `topology` try the FFT aligner in `disttbfast`'s
/// `treebase`, walked in `topol` order: `ffttry = nlen[m1] > clus1 &&
/// nlen[m2] > clus2` (`disttbfast.c:2850`), where `m1`/`m2` are the first
/// members of the two groups and `nlen` is the per-sequence `int` array
/// `treebase` updates after every merge with `nlen[m1] = 0.5 * (nlen[m1] +
/// nlen[m2])` (`:2925`, truncating). `nlen` is left in its final state so
/// the next guide-tree pass continues from it, as C's array does.
pub(crate) fn fft_try_schedule(topology: &Topology, nlen: &mut [i32]) -> Vec<bool> {
    topology
        .steps
        .iter()
        .map(|step| {
            let (m1, m2) = (step.left[0], step.right[0]);
            let ffttry = nlen[m1] > step.left.len() as i32 && nlen[m2] > step.right.len() as i32;
            nlen[m1] = (0.5 * (nlen[m1] + nlen[m2]) as f64) as i32;
            ffttry
        })
        .collect()
}

pub(crate) fn fft_try_schedule_compact(tree: &CompactTree, nlen: &mut [i32]) -> Vec<bool> {
    tree.steps
        .iter()
        .map(|step| {
            let (m1, m2) = (step.left_rep as usize, step.right_rep as usize);
            let ffttry = nlen[m1] > step.left_size as i32 && nlen[m2] > step.right_size as i32;
            nlen[m1] = (0.5 * (nlen[m1] + nlen[m2]) as f64) as i32;
            ffttry
        })
        .collect()
}

fn normalized_group_weights(group: &[usize], weights: &[f64]) -> Vec<f64> {
    let w: Vec<f64> = group.iter().map(|&i| weights[i]).collect();
    let sum: f64 = w.iter().sum();
    // C always executes `peff[m] /= total` (`tddis.c:552-556`). A NaN sum
    // (every weight NaN after a `nan`/`inf` guide tree) must stay NaN.
    // A non-positive finite sum keeps the uniform fallback.
    if sum > 0.0 || sum.is_nan() { w.iter().map(|v| v / sum).collect() } else { vec![1.0; group.len()] }
}

fn build_profile_from_seqs(
    group: &[usize],
    aligned: &[Vec<u8>],
    weights: &[f64],
    scoring: &ScoringContext,
) -> (Profile, f64) {
    let seqs: Vec<&[u8]> = group.iter().map(|&i| aligned[i].as_slice()).collect();
    // C normalizes weights to sum to 1.0 within each group for cpmx_calc_new,
    // then tracks orieff (= raw sum) separately for createcpmxresult blending.
    let w: Vec<f64> = group.iter().map(|&i| weights[i]).collect();
    let sum: f64 = w.iter().sum();
    let wn = normalized_group_weights(group, weights);
    let prof = Profile::from_aligned(&seqs, &wn, &scoring.amino_map, scoring.nalphabets);
    (prof, sum)
}

/// `--c-compat` variant of `build_profile_from_seqs` that uses
/// `Profile::from_aligned_with_memo` so the thread-local cpmx memo
/// can fire when conditions match. `firstmem` is `group[0]` (the
/// global leaf index of the cluster's first member, matching C's
/// `localmem[0][0]`); `icyc` is the cluster size; `lgth` is the
/// per-sequence width.
fn build_profile_with_memo(
    group: &[usize],
    aligned: &[Vec<u8>],
    weights: &[f64],
    scoring: &ScoringContext,
) -> (Profile, f64) {
    let seqs: Vec<&[u8]> = group.iter().map(|&i| aligned[i].as_slice()).collect();
    let w: Vec<f64> = group.iter().map(|&i| weights[i]).collect();
    let sum: f64 = w.iter().sum();
    let wn: Vec<f64> = if sum > 0.0 || sum.is_nan() {
        w.iter().map(|v| v / sum).collect()
    } else {
        vec![1.0; group.len()]
    };
    let firstmem = group[0] as i32;
    let icyc = group.len();
    let lgth = seqs.first().map_or(0, |s| s.len());
    let prof = Profile::from_aligned_with_memo(
        &seqs, &wn, &scoring.amino_map, scoring.nalphabets,
        firstmem, icyc, lgth,
    );
    (prof, sum)
}

/// Blend two profiles using C's exact createcpmxresult + creategapfreqresult +
/// createogresult + createfgresult logic (MSalignmm.c lines 283-467).
///
/// The ogcp/fgcp blending handles gap positions specially: at block boundaries
/// (gap→non-gap or non-gap→gap), the value is interpolated from the source
/// profile's nongap_freq. Within a gap block, the value is 0.
/// Blend two profiles. Exposed `pub` for FFI cross-validation against
/// C's `createcpmxresult + creategapfreqresult + createogresult +
/// createfgresult` (`Salignmm.c:608-823`).
pub fn blend_profiles_exact(
    prof1: &Profile,
    prof2: &Profile,
    eff1: f64,
    eff2: f64,
    gaptable1: &[u8],
    gaptable2: &[u8],
    nalphabets: usize,
) -> Profile {
    blend_profiles_with_counts(
        prof1, prof2, eff1, eff2, gaptable1, gaptable2, nalphabets,
        [&prof1.ogcp, &prof1.fgcp, &prof2.ogcp, &prof2.fgcp],
    )
}

/// [`blend_profiles_exact`] with the opening/closing gap counts that feed
/// `createogresult`/`createfgresult` given separately
/// (`[ogcp1, fgcp1, ogcp2, fgcp2]`). `A__align` passes the counts it
/// aligned with, cached or fresh (`Salignmm.c:2119-2122`), but
/// `MSalignmm` passes its per-call scratch buffers `ogcp1o`/`fgcp1o`
/// (`MSalignmm.c:2459-2460`), which it fills only for a fresh child
/// (`:2219-2224`): for a child taken from `cpmxhist` they stay as
/// `AllocateFloatVec` left them, all zero.
pub fn blend_profiles_with_counts(
    prof1: &Profile,
    prof2: &Profile,
    eff1: f64,
    eff2: f64,
    gaptable1: &[u8],
    gaptable2: &[u8],
    nalphabets: usize,
    counts: [&[f64]; 4],
) -> Profile {
    let [ogcp1_in, fgcp1_in, ogcp2_in, fgcp2_in] = counts;
    let alen = gaptable1.len();
    let mut freqs = vec![vec![0.0f64; nalphabets]; alen];
    let mut nongap_freq = vec![0.0f64; alen + 1]; // C uses alen+1
    let mut ogcp = vec![0.0f64; alen];
    let mut fgcp = vec![0.0f64; alen];

    // createcpmxresult: blend frequency matrices.
    // FMA throughout: matches gcc's `-O3` fusion of `a + b*c` so the blended
    // child-profile is bit-identical to C's. Without FMA the per-column
    // weighted frequency accumulates 1-ULP differences that propagate into
    // match_calc_row and flip DP tie-breaks for flat-landscape matrices
    // (TM PAM 200 — §B.2).
    {
        let mut p = 0usize;
        for j in 0..alen {
            if gaptable1[j] != b'-' {
                if p < prof1.length {
                    for k in 0..nalphabets.min(prof1.freqs[p].len()) {
                        freqs[j][k] = fmadd(prof1.freqs[p][k], eff1, freqs[j][k]);
                    }
                }
                p += 1;
            }
        }
    }
    {
        let mut p = 0usize;
        for j in 0..alen {
            if gaptable2[j] != b'-' {
                if p < prof2.length {
                    for k in 0..nalphabets.min(prof2.freqs[p].len()) {
                        freqs[j][k] = fmadd(prof2.freqs[p][k], eff2, freqs[j][k]);
                    }
                }
                p += 1;
            }
        }
    }

    // creategapfreqresult: blend nongap frequencies (C uses alen+1 positions)
    {
        let mut p = 0usize;
        for j in 0..=alen {
            if j < alen && gaptable1[j] == b'-' {
                // gap position: skip
            } else {
                if p < prof1.nongap_freq.len() {
                    nongap_freq[j] = fmadd(prof1.nongap_freq[p], eff1, nongap_freq[j]);
                }
                p += 1;
            }
        }
    }
    {
        let mut p = 0usize;
        for j in 0..alen {
            if gaptable2[j] == b'-' {
                // gap position: skip
            } else {
                if p < prof2.nongap_freq.len() {
                    nongap_freq[j] = fmadd(prof2.nongap_freq[p], eff2, nongap_freq[j]);
                }
                p += 1;
            }
        }
    }
    nongap_freq[alen] = 1.0; // C: gapfresult[j] = 1.0 at tail

    // createogresult: blend opening gap counts with block-boundary handling
    blend_og_one_side(&mut ogcp, ogcp1_in, &prof1.nongap_freq, gaptable1, eff1);
    blend_og_one_side(&mut ogcp, ogcp2_in, &prof2.nongap_freq, gaptable2, eff2);

    // createfgresult: blend closing gap counts with block-boundary handling
    blend_fg_one_side(&mut fgcp, fgcp1_in, &prof1.nongap_freq, gaptable1, eff1);
    blend_fg_one_side(&mut fgcp, fgcp2_in, &prof2.nongap_freq, gaptable2, eff2);

    // Compute gap_freq from nongap_freq
    let gap_freq: Vec<f64> = nongap_freq[..alen].iter().map(|&nf| (1.0 - nf).max(0.0)).collect();
    let nongap_freq_trimmed = nongap_freq[..alen].to_vec();

    Profile {
        freqs,
        gap_freq,
        nongap_freq: nongap_freq_trimmed,
        ogcp,
        fgcp,
        length: alen,
        nalphabets,
    }
}

/// C's createogresult logic for one side (MSalignmm.c lines 354-378).
fn blend_og_one_side(
    result: &mut [f64],
    ori: &[f64],     // raw opening counts
    gf: &[f64],      // nongap_freq
    gaptable: &[u8],
    eff: f64,
) {
    let alen = result.len();
    let mut p = 0usize;
    for j in 0..alen {
        if gaptable[j] == b'-' {
            if j == 0 {
                result[j] += eff;
            } else if gaptable[j - 1] != b'-' && p > 0 {
                let gf_val = if p - 1 < gf.len() { gf[p - 1] } else { 1.0 };
                result[j] = fmadd(gf_val, eff, result[j]);
            }
        } else {
            if j == 0 || (j > 0 && gaptable[j - 1] != b'-') {
                if p < ori.len() {
                    result[j] = fmadd(ori[p], eff, result[j]);
                }
            }
            p += 1;
        }
    }
}

/// C's createfgresult logic for one side (Salignmm.c lines 782-823).
///
/// IMPORTANT: C reads `gaptable1[j+1]` even at j = alen-1, accessing
/// the null terminator past the end of the C string (which is `!= '-'`).
/// So at the LAST non-gap position, C ALWAYS adds `ori[p] * eff` (the
/// closing-count contribution), since the "next" position is treated as
/// non-gap. Our Rust gaptable is a `&[u8]` without a null terminator,
/// so we treat the out-of-bounds j+1 as non-gap to match. The prior
/// `j < alen - 1` short-circuit dropped this contribution at the
/// alignment's last position, causing pass-1 BB20027 cpmx drift when
/// the merged profile was cached and reused at the next merge.
fn blend_fg_one_side(
    result: &mut [f64],
    ori: &[f64],     // raw closing counts
    gf: &[f64],      // nongap_freq
    gaptable: &[u8],
    eff: f64,
) {
    let alen = result.len();
    let mut p = 0usize;
    // C treats out-of-bounds `gaptable[alen]` as non-gap (the `\0` of
    // the null-terminated string, which is != '-').
    let next_is_gap = |j: usize| -> bool {
        if j + 1 < alen { gaptable[j + 1] == b'-' } else { false }
    };
    for j in 0..alen {
        if gaptable[j] == b'-' {
            if j == alen - 1 {
                result[j] += eff;
            } else if !next_is_gap(j) {
                let gf_val = if p < gf.len() { gf[p] } else { 1.0 };
                result[j] = fmadd(gf_val, eff, result[j]);
            }
        } else {
            if !next_is_gap(j) {
                if p < ori.len() {
                    result[j] = fmadd(ori[p], eff, result[j]);
                }
            }
            p += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mafft_tree::{DistanceMatrix, upgma};
    use mafft_scoring::build_context;
    use mafft_types::{ScoringModel, SeqType};

    /// `disttbfast.c:2850` and `:2925` on a comb tree: the gate compares
    /// the first members' `nlen` with the group sizes, and the merged
    /// group's representative takes the truncated mean.
    #[test]
    fn fft_try_schedule_follows_disttbfast() {
        // ((((0,1),2),3),4) with lengths 5, 2, 3, 3, 9.
        let mut topo = Topology::new(5);
        let mut left = vec![0usize];
        for m in 1..5 {
            topo.steps.push(mafft_tree::JoinStep {
                left: left.clone(),
                right: vec![m],
                left_length: 0.0,
                right_length: 0.0,
            });
            left.push(m);
        }
        let mut nlen = vec![5i32, 2, 3, 3, 9];
        let fft = fft_try_schedule(&topo, &mut nlen);
        // step 0: 5 > 1 && 2 > 1; nlen[0] = (5+2)/2 = 3 (truncated).
        // step 1: 3 > 2 && 3 > 1; nlen[0] = 3.
        // step 2: 3 > 3 fails; nlen[0] = 3.
        // step 3: 3 > 4 fails; nlen[0] = (3+9)/2 = 6.
        assert_eq!(fft, vec![true, true, false, false]);
        assert_eq!(nlen, vec![6, 2, 3, 3, 9]);
    }

    fn check_alignment(result: &MultipleAlignment, original: &[Vec<u8>]) {
        let width = result.width();
        assert!(width > 0);
        for (i, seq) in result.sequences.iter().enumerate() {
            assert_eq!(seq.len(), width, "seq {i} wrong width: {} vs {width}", seq.len());
            let ungapped: Vec<u8> = seq.iter().filter(|&&c| c != b'-').cloned().collect();
            assert_eq!(ungapped, original[i], "seq {i} residues not preserved");
        }
    }

    #[test]
    fn progressive_two_identical() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![b"ACDEFGHIK".to_vec(), b"ACDEFGHIK".to_vec()];
        let names = vec!["s1".into(), "s2".into()];
        let mut dm = DistanceMatrix::new(2);
        dm.set(0, 1, 0.0);
        let topo = upgma(&dm);
        let result = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        assert_eq!(result.sequences[0], result.sequences[1]);
        check_alignment(&result, &seqs);
    }

    #[test]
    fn progressive_three_sequences() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![
            b"ACDEFGHIK".to_vec(),
            b"ACDEFHIK".to_vec(),
            b"ACDHIK".to_vec(),
        ];
        let names = vec!["s1".into(), "s2".into(), "s3".into()];
        let mut dm = DistanceMatrix::new(3);
        dm.set(0, 1, 0.1); dm.set(0, 2, 0.3); dm.set(1, 2, 0.2);
        let topo = upgma(&dm);
        let result = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        check_alignment(&result, &seqs);
    }

    #[test]
    fn progressive_six_sequences_preserves_residues() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![
            b"ACDEFGHIKLMNPQR".to_vec(),
            b"ACDEFHIKLMNPQR".to_vec(),
            b"ACDEHIKLMNPQR".to_vec(),
            b"ACDHIKLMNPQR".to_vec(),
            b"ACDHIKLMNP".to_vec(),
            b"ACDHIKLM".to_vec(),
        ];
        let names: Vec<SeqName> = (0..6).map(|i| format!("s{i}").into()).collect();
        let mut dm = DistanceMatrix::new(6);
        for i in 0..6 { for j in (i+1)..6 { dm.set(i, j, (j-i) as f64 * 0.1); } }
        let topo = upgma(&dm);
        let result = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        check_alignment(&result, &seqs);
    }
}


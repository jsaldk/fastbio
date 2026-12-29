/// Iterative refinement (tree-dependent iteration).
///
/// Ports the C `TreeDependentIteration()` from tditeration.c.
///
/// Repeatedly re-aligns pairs of groups defined by the guide tree,
/// accepting improvements and rejecting regressions, until convergence.
///
/// Key insight from the C code: at each tree branch, ALL sequences are
/// split into two groups (subtree vs everything else). There are never
/// "uninvolved" sequences — every sequence is in one group or the other.
///
/// Branch enumeration matches C exactly:
/// - For each topology step, both sides (k=0: left, k=1: right) are
///   processed, EXCEPT the root step (last step) where only k=1 (right)
///   is used (since at the root, left-vs-complement and right-vs-complement
///   produce the same split, just flipped).
/// - Even iterations traverse steps forward (0 → N-1), odd iterations
///   traverse backward (N-1 → 0). Within each step, k always goes 0→1.
/// - Total branches per iteration: (nseq-1)*2 - 1.

use mafft_types::fp::fmadd;
use mafft_align::{
    profile_align, profile_align_imp,
    profile_align_imp_with_boundary,
    BoundaryFreqs, MultiMtx,
    build_imp_diagonal, build_imp_matrix, FASTATHRESHOLD_DEFAULT,
    Profile, GapModel, AlignOp,
    alignable_site_scores, fft_total_eff, matrix_i32_to_f64,
};
use mafft_fft::{alignable_segments, SegmentParams};
use mafft_tree::{Topology, BranchWeights};
use mafft_types::{ScoringContext, LocalHomologyTable};

use crate::progressive::MultipleAlignment;

/// Parameters controlling iterative refinement.
#[derive(Debug, Clone)]
pub struct RefinementParams {
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Score improvement threshold (fraction of old score).
    /// C default is 0.0 (accept only strict improvements).
    pub cut: f64,
    /// Whether to use FFT-accelerated alignment during refinement.
    pub use_fft: bool,
    /// `--leavegappyregion` / `--legacygappenalty` — propagated into
    /// the inner `GapModel` so the profile DP treats every column as
    /// fully nongap (`legacygapcost = 1`, `Salignmm.c:1604-1610`).
    pub legacy_gap_cost: bool,
    /// `--allowshift` warp/shift penalty for the refinement DP. C's
    /// `dvtditr` receives `-Q 2.0` → `penalty_shift_factor = 2.0` (< 10)
    /// → `trywarp = 1`, so the warp DP fires in refinement with
    /// `penalty_shift = 2.0 * penalty`. `None` = no warp (default).
    pub shift: Option<f64>,
    /// `--allowshift` `specificityconsideration` (C `dvtditr -s 0.8`).
    /// When `> 0`, each refinement branch scores sequence pairs with
    /// distance-binned matrices (the `_variousdist` multi-matrix DP).
    /// 0.0 = disabled (single matrix).
    pub unalign_level: f64,
    /// Floor for per-sequence weights in the intergroup-score
    /// accumulation. Mirrors C's `tbfast -W $minimumweight`
    /// (`scripts/mafft:1029` / default 0.00001). Sequences with weight
    /// below this floor get clamped up. Set to the C default if not
    /// otherwise overridden by `--minimumweight`.
    pub minimum_weight: f64,
    /// `--bestfirst` parallelisation strategy. C MAFFT's BAATARI2
    /// (default) walks each branch sequentially in topology order and
    /// accepts improvements immediately. BESTFIRST evaluates all
    /// branches against the same baseline alignment, picks the one
    /// with the largest gain, applies it, repeats. C's BESTFIRST is
    /// deterministic across thread counts (verified --thread 1, 4,
    /// 8 produce byte-identical output) — threads only parallelise
    /// the per-branch evaluation.
    pub bestfirst: bool,
    /// Per-(step, side) skip flags for `--skipiterate F` small-F mode.
    /// `skip_branches[step_idx]` is `(skip_left, skip_right)` —
    /// when a side is `true`, that branch's realign attempt is
    /// skipped entirely (mirrors C `dvtditr.c:999/1004`'s
    /// `skipthisbranch[j][k] = 1`). Empty = no skips (default
    /// refinement). Populated by the caller from
    /// `mafft_tree::generate_subalignments_table` output.
    pub skip_branches: Vec<(bool, bool)>,
    /// Use C's `athread` refinement rules instead of the single-threaded
    /// `TreeDependentIteration` ones.
    ///
    /// C picks the refinement implementation on `nthread > 0`
    /// (`tditeration.c:1433`). With one worker thread `athread` is fully
    /// deterministic, but it walks the tree and stops by different rules
    /// than the single-threaded loop, and every one of them is modelled
    /// here:
    ///
    /// * **Branch order.** `TreeDependentIteration` alternates direction:
    ///   even cycles walk `l = 0 .. locnjob-2`, odd cycles walk it in
    ///   reverse (`tditeration.c:1641-1648`). `athread` hands out
    ///   `branchtable[jobpos]` for `jobpos = 0 .. nbranch` (`:728-730`),
    ///   and `branchtable` is the identity unless `randomseed != 0`
    ///   shuffles it (`:522`, default seed 0) — so the ascending order is
    ///   used in **every** cycle.
    /// * **Convergence.** `TreeDependentIteration` checks
    ///   `converged >= locnjob * 2` after **every branch** and `goto end`s
    ///   immediately, mid-cycle (`:2328-2342`). `athread`'s collector
    ///   checks once per **cycle** whether any branch gained
    ///   (`maxgain > 0.0`, `:590`); if none did it prints `Converged.` and
    ///   sets `*collectingpt = -1`, which only takes effect at the top of
    ///   the next cycle (`:527-551`), so the converging cycle always runs
    ///   to completion.
    /// * **Oscillation.** `TreeDependentIteration` compares each branch's
    ///   `tscore` with the same branch's score 2, 4, 6 … cycles earlier and
    ///   exits immediately (`:2345-2372`). `athread` has two different
    ///   checks, both of which stop at the **end** of the cycle: the worker
    ///   compares the branch's `tscore` with the same branch's score in
    ///   **every** earlier cycle `<= iterate-2` (step 1, `:1217-1230`) and
    ///   raises `*finishpt` (`Converged2.`, `:636-637`); the collector
    ///   compares the `tscore` of the **last accepted** branch of the cycle
    ///   (`tscorelist[thread]`, `:1184`) with the same quantity from cycles
    ///   `1 .. iterate-1` (`Oscillating?`, `:609-619`).
    /// * **Skipped branches** (`--skipiterate`) are not aligned but still
    ///   record `tscore = mscore` (`:1064-1067`, `:1234`), so they take part
    ///   in the `Converged2.` check.
    ///
    /// The convergence difference is visible in C's own output: at
    /// `maxiterate 2`, 22 of 85 segments print `Converged.` alone
    /// (converged in cycle 0, so cycle 1 never starts), 56 print
    /// `Converged.` and `Reached 2` (converged in the last cycle, so the
    /// loop ended normally), and 7 print `Reached 2` alone. The order
    /// difference is what separated `--thread 1` from C on
    /// `mtb_cds_120x1400.fa` by one gap column in one sequence (`s97`).
    pub per_cycle_convergence: bool,
}

impl Default for RefinementParams {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            cut: 0.0,
            use_fft: false,
            legacy_gap_cost: false,
            shift: None,
            unalign_level: 0.0,
            minimum_weight: 0.00001,
            bestfirst: false,
            skip_branches: Vec::new(),
            per_cycle_convergence: false,
        }
    }
}

/// Per-branch input for the `--allowshift` multi-distance-class refinement
/// DP. `distarr[leaf]` is the tree distance from each leaf to the branch
/// being refined (`BranchWeights::dist_from_a_branch`); pairs are binned by
/// `distarr[g1[i]] + distarr[g2[j]]` (C `smalldistmtx`, `USEDISTONTREE=1`).
struct MultiMtxInput<'a> {
    distarr: &'a [f64],
    unalign_level: f64,
}

/// Per-branch multi-distance-class context (C `makescoringmatrices` +
/// `classifypairs` + masklists), computed once per `realign_all_constrained_fft`
/// and reused across all FFT segments. Only the per-segment cpmx column
/// profiles (`cpmx1s`/`cpmx2s`), which depend on the stripped segment, are
/// rebuilt per segment; class assignment and matrices are branch-global.
struct MmBranchCtx {
    /// `matrices[c]` — substitution matrix for distance class `c`.
    matrices: Vec<Vec<Vec<f64>>>,
    /// `eff1s[c][i]` / `eff2s[c][j]` — per-class member weights (0 if member
    /// is in no pair of class `c`).
    eff1s: Vec<Vec<f64>>,
    eff2s: Vec<Vec<f64>>,
    /// Spurious-pair masks per class for `match_calc_del`.
    mask1: Vec<Vec<usize>>,
    mask2: Vec<Vec<usize>>,
}

/// A branch identifier for oscillation tracking: (step_index, side).
/// side 0 = left, side 1 = right.
type BranchId = (usize, usize);

/// Build the per-step branch splits from a topology, matching C's enumeration.
///
/// For each topology step, both sides (k=0: left vs complement, k=1: right vs
/// complement) are included — EXCEPT the root step (last step) where only k=1
/// is included. At the root, left-vs-complement and right-vs-complement are
/// identical splits (just flipped), so C skips the redundant one.
///
/// Returns: `branch_map[step_idx]` = list of `(side, group1, group2)`.
/// Total branches = `(nseq - 1) * 2 - 1`.
fn build_branch_map(
    topology: &Topology,
    nseq: usize,
) -> Vec<Vec<(usize, Vec<usize>, Vec<usize>)>> {
    let nsteps = topology.steps.len();
    let root_idx = nsteps - 1;
    let all_indices: Vec<usize> = (0..nseq).collect();

    let mut branch_map: Vec<Vec<(usize, Vec<usize>, Vec<usize>)>> = Vec::with_capacity(nsteps);
    for (step_idx, step) in topology.steps.iter().enumerate() {
        let is_root = step_idx == root_idx;
        let mut sides = Vec::new();

        if !is_root {
            // Side 0: step.left vs complement
            let complement: Vec<usize> = all_indices
                .iter()
                .filter(|i| !step.left.contains(i))
                .copied()
                .collect();
            if !step.left.is_empty() && !complement.is_empty() {
                sides.push((0, step.left.clone(), complement));
            }
        }

        // Side 1: step.right vs complement
        let complement: Vec<usize> = all_indices
            .iter()
            .filter(|i| !step.right.contains(i))
            .copied()
            .collect();
        if !step.right.is_empty() && !complement.is_empty() {
            sides.push((1, step.right.clone(), complement));
        }

        branch_map.push(sides);
    }
    branch_map
}

/// Is `MAFFT_RS_REFINE_STATS` set? When it is, the refinement entry points
/// print a one-line work summary to stderr.
///
/// C's `dvtditr` reports its refinement work directly (`Segment n/N`, then a
/// `IIII-BBBB-S ... accepted/rejected` line per branch), so the two sides can
/// be compared cycle-for-cycle. Rust had no equivalent, which made
/// "did both run the same number of cycles?" unanswerable from outside and
/// any speed comparison meaningless. Off by default, so CLI output and the
/// `Progress` sink are unchanged.
#[derive(Default)]
struct RefineCounters {
    /// Branches visited (the re-alignment DP ran). Comparable to the count of
    /// `IIII-BBBB-S` lines C's `dvtditr` prints.
    visited: usize,
    /// Of those, branches whose re-alignment actually changed the columns —
    /// C prints these as `accepted.`/`rejected.` rather than `identical`.
    branches: usize,
    accepted: usize,
    /// Why the cycle loop ended: `maxiter`, `converged` or `oscillation`.
    exit: &'static str,
}

fn refine_stats_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAFFT_RS_REFINE_STATS").is_some())
}

/// Iteratively refine a multiple alignment.
///
/// At each tree branch, splits ALL sequences into two groups (subtree vs
/// rest), re-aligns the two groups, and accepts improvements.
pub fn iterative_refine(
    alignment: &mut MultipleAlignment,
    topology: &Topology,
    scoring: &ScoringContext,
    params: &RefinementParams,
    constraints: Option<&LocalHomologyTable>,
) -> usize {
    let (iterations, report) =
        iterative_refine_reported(alignment, topology, scoring, params, constraints);
    if let Some(line) = report {
        eprintln!("{line}");
    }
    iterations
}

/// `iterative_refine` returning its `MAFFT_RS_REFINE_STATS` line instead
/// of printing it, so callers refining independent segments in parallel
/// can print the lines in segment order.
fn iterative_refine_reported(
    alignment: &mut MultipleAlignment,
    topology: &Topology,
    scoring: &ScoringContext,
    params: &RefinementParams,
    constraints: Option<&LocalHomologyTable>,
) -> (usize, Option<String>) {
    // Thin reporting wrapper so every exit path (max-iterations, convergence,
    // oscillation) is counted in one place — see `refine_stats_enabled`.
    let nseq0 = alignment.nseq();
    let len0 = alignment.sequences.first().map_or(0, |s| s.len());
    let mut counters = RefineCounters { exit: "maxiter", ..Default::default() };
    let iterations =
        iterative_refine_inner(alignment, topology, scoring, params, constraints, &mut counters);
    let report = refine_stats_enabled().then(|| format!(
        "refine: nseq={nseq0} len={len0} cycles={iterations}/{} visited={} changed={} accepted={} exit={}",
        params.max_iterations, counters.visited, counters.branches, counters.accepted, counters.exit,
    ));
    (iterations, report)
}

/// Everything one refinement branch computes from the alignment it is
/// evaluated against: the current split score (`mscore`) and, if the
/// branch was re-aligned, the outcome. A pure function of
/// `(alignment, branch)` — see `evaluate_branch`.
struct BranchEval {
    old_score: f64,
    outcome: BranchOutcome,
}

enum BranchOutcome {
    /// `--skipiterate` branch under the `athread` rule: scored, not aligned.
    Skipped,
    /// `realign_all` declined (an empty stripped profile).
    NoRealign,
    /// Re-aligned; both representative rows unchanged (C's identity test).
    Unchanged,
    /// Re-aligned and changed: the new rows and their split score `tscore`.
    Changed { new_seqs: Vec<Vec<u8>>, tscore: f64 },
}

/// Pre-converted integer scoring matrix for exact fast `pairwise_score`
/// via `mafft_align::batch::pair_score_i32`.
struct IntScoreCtx {
    mtx: Vec<i32>,
    stride: usize,
    penalty: i32,
    gapcode: u8,
    code: [u8; 256],
}

impl IntScoreCtx {
    fn from_scoring(scoring: &ScoringContext) -> Option<Self> {
        let n = scoring.consweight_matrix.len();
        if n == 0 || n > 250 { return None; }
        let stride = n + 1;
        let mut mtx = vec![0i32; stride * stride];
        for i in 0..n {
            for j in 0..n {
                let v = scoring.consweight_matrix[i].get(j).copied().unwrap_or(0.0);
                if !v.is_finite() || v.abs() >= (1 << 24) as f64 || (v as i32) as f64 != v {
                    return None;
                }
                mtx[i * stride + j] = v as i32;
            }
        }
        let gapcode = (n + 1) as u8;
        let mut code = [n as u8; 256]; // n = unscored zero row/col
        for c in 0..256 {
            let idx = scoring.amino_map[c] as usize;
            if idx < n { code[c] = idx as u8; }
        }
        code[b'-' as usize] = gapcode;
        Some(Self { mtx, stride, penalty: scoring.gap.open, gapcode, code })
    }

    #[inline]
    fn encode_seq(&self, seq: &[u8]) -> Vec<u8> {
        seq.iter().map(|&c| self.code[c as usize]).collect()
    }
}

/// Alignment snapshot plus per-snapshot cached metadata (`res_pos` for
/// `build_imp_matrix_flat_with_pos` and `encoded` for `pair_score_i32`),
/// built once per accepted alignment and shared across all branches.
struct SnapshotData {
    seqs: Vec<Vec<u8>>,
    res_pos: Vec<Vec<u32>>,
    encoded: Option<Vec<Vec<u8>>>,
}

impl SnapshotData {
    fn new(seqs: Vec<Vec<u8>>, need_pos: bool, int_score: Option<&IntScoreCtx>) -> Self {
        let res_pos = if need_pos {
            seqs.iter().map(|s| mafft_align::compute_residue_positions(s)).collect()
        } else {
            Vec::new()
        };
        let encoded = int_score.map(|sc| seqs.iter().map(|s| sc.encode_seq(s)).collect());
        Self { seqs, res_pos, encoded }
    }
}

/// Static per-call context shared by every branch evaluation.
struct BranchCtx<'a> {
    topology: &'a Topology,
    scoring: &'a ScoringContext,
    params: &'a RefinementParams,
    constraints: Option<&'a LocalHomologyTable>,
    branch_weights: &'a BranchWeights,
    global_weights: &'a [f64],
    use_global_weights: bool,
    gap: &'a GapModel,
    int_score: Option<IntScoreCtx>,
    compact_hom: Option<mafft_align::CompactHomTable>,
}

/// Score and (unless `skipped`) re-align one branch against `sequences`.
///
/// Reads nothing but its arguments, so evaluating it for several branches
/// of a cycle in parallel against the same alignment gives each branch
/// exactly the result the sequential walk would compute — provided no
/// earlier branch of the batch was accepted, which the caller checks.
fn evaluate_branch(
    ctx: &BranchCtx<'_>,
    snap: &SnapshotData,
    iter: usize,
    step_idx: usize,
    side: usize,
    group1: &[usize],
    group2: &[usize],
    skipped: bool,
) -> BranchEval {
    evaluate_branch_cancellable(ctx, snap, iter, step_idx, side, group1, group2, skipped, None)
        .expect("evaluation without a cancel hook always completes")
}

/// `evaluate_branch` for a speculative evaluation: returns `None` as soon
/// as `cancel()` reports (at a phase boundary) that the result is no
/// longer wanted. `cancel` must stay true once it has become true.
#[allow(clippy::too_many_arguments)]
fn evaluate_branch_cancellable(
    ctx: &BranchCtx<'_>,
    snap: &SnapshotData,
    iter: usize,
    step_idx: usize,
    side: usize,
    group1: &[usize],
    group2: &[usize],
    skipped: bool,
    cancel: Option<&dyn Fn() -> bool>,
) -> Option<BranchEval> {
    let cancelled = || cancel.is_some_and(|c| c());
    let sequences = snap.seqs.as_slice();
    let BranchCtx { topology, scoring, params, constraints, branch_weights, .. } = *ctx;

    if let Ok(f) = std::env::var("RS_DISTARR_DUMP") {
        use std::io::Write;
        let da = branch_weights.dist_from_a_branch(topology, step_idx, side);
        if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
            let _ = write!(fp, "DISTARR iter={} l={} k={}:", iter, step_idx, side);
            for v in &da { let _ = write!(fp, " {:.17e}", v); }
            let _ = writeln!(fp);
        }
    }

    if let Ok(f) = std::env::var("RS_PRE_BRANCH") {
        use std::io::Write;
        if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
            let _ = writeln!(fp, "R_PREBR iter={} step={} side={} clus1={} clus2={}", iter, step_idx, side, group1.len(), group2.len());
            for (i, s) in sequences.iter().enumerate() {
                let mut h: u64 = 5381;
                for &c in s { h = h.wrapping_mul(33).wrapping_add(c as u64); }
                let _ = writeln!(fp, "  R_seq[{}] len={} hash={:x}", i, s.len(), h);
            }
        }
    }

    let weights = if ctx.use_global_weights {
        ctx.global_weights.to_vec()
    } else {
        branch_weights.weights_for_branch(topology, step_idx, side)
    };

    if let Ok(f) = std::env::var("RS_BRANCH_WEIGHTS") {
        use std::io::Write;
        if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
            let _ = writeln!(fp, "R_BW iter={} step={} side={}", iter, step_idx, side);
            for (i, &w) in weights.iter().enumerate() {
                let _ = writeln!(fp, "  R_bw[{}]={:.17e}", i, w);
            }
        }
    }

    // Group-local sum-1 normalized weights (matches C's
    // fastconjuction_noname). Used both for `compute_impmatch_diagonal`
    // and any future per-cluster averaging. Floor is C's
    // `minimumweight` (`scripts/mafft:1029`, overridable via
    // `--minimumweight`).
    let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(params.minimum_weight)).collect();
    let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(params.minimum_weight)).collect();
    let s1w: f64 = w1.iter().sum();
    let s2w: f64 = w2.iter().sum();
    let w1n: Vec<f64> = if s1w > 0.0 { w1.iter().map(|w| w / s1w).collect() } else { vec![1.0; group1.len()] };
    let w2n: Vec<f64> = if s2w > 0.0 { w2.iter().map(|w| w / s2w).collect() } else { vec![1.0; group2.len()] };

    // C's mscore = oimpmatchdouble + tmpdouble (tditeration.c:953):
    // intergroup substitution score + impmatch (sum of impmtx[i][i]
    // over the current alignment's columns). We compute the same.
    let old_sub = { let _p = mafft_align::prof::span(0); compute_split_score_fast(
        group1, group2, sequences, snap.encoded.as_deref(), ctx.int_score.as_ref(),
        &w1n, &w2n, scoring,
    ) };

    // When we are going to run constrained FFT realignment (`!skipped && params.use_fft`),
    // build `global_imp` ONCE here from cached `snap.res_pos` and read `old_imp` directly
    // from its diagonal in O(width), avoiding a second full O(|g1|*|g2|*regions) walk.
    let width = sequences[group1[0]].len();
    let mut prebuilt_imp_buf: Option<Vec<f64>> = None;
    let old_imp = if let Some(lh) = constraints {
        if !skipped && params.use_fft && width > 0 && std::env::var_os("RS_IMPMTX_DUMP").is_none() {
            let _p = mafft_align::prof::span(4);
            let mut buf = mafft_align::take_imp_pool();
            if let Some(ref compact) = ctx.compact_hom {
                mafft_align::build_imp_matrix_flat_compact(
                    &mut buf, compact, group1, group2, &snap.res_pos, &w1n, &w2n,
                    width, width, FASTATHRESHOLD_DEFAULT,
                );
            } else {
                mafft_align::build_imp_matrix_flat_with_pos(
                    &mut buf, lh, group1, group2, &snap.res_pos, &w1n, &w2n,
                    width, width, FASTATHRESHOLD_DEFAULT,
                );
            }
            let mut total = 0.0f64;
            for k in (0..width).rev() {
                total += buf[k * width + k];
            }
            prebuilt_imp_buf = Some(buf);
            total
        } else {
            let _p = mafft_align::prof::span(1);
            compute_impmatch_diagonal_with_pos(
                group1, group2, sequences, &snap.res_pos, &w1n, &w2n, lh,
            )
        }
    } else { 0.0 };
    let old_score = old_sub + old_imp;

    if skipped {
        if let Some(buf) = prebuilt_imp_buf { mafft_align::return_imp_pool(buf); }
        return Some(BranchEval { old_score, outcome: BranchOutcome::Skipped });
    }
    if cancelled() {
        if let Some(buf) = prebuilt_imp_buf { mafft_align::return_imp_pool(buf); }
        return None;
    }

    // `--allowshift`: per-branch distances-from-tip drive the
    // multi-distance-class matrix selection (C `distFromABranch`
    // + `classifypairs`). Computed here where `branch_weights`,
    // `topology`, and the branch `(step_idx, side)` are in scope.
    let mm_distarr: Option<Vec<f64>> = if params.unalign_level > 0.0 {
        Some(branch_weights.dist_from_a_branch(topology, step_idx, side))
    } else {
        None
    };
    let mm_input = mm_distarr.as_ref().map(|d| MultiMtxInput {
        distarr: d,
        unalign_level: params.unalign_level,
    });

    let realign_res = realign_all(
        group1, group2, sequences, &weights, scoring, ctx.gap,
        constraints, params.use_fft, mm_input.as_ref(),
        params.minimum_weight,
        prebuilt_imp_buf.as_deref().map(|b| &b[..width * width]),
    );
    if let Some(buf) = prebuilt_imp_buf { mafft_align::return_imp_pool(buf); }
    let Some(realign_out) = realign_res else {
        return Some(BranchEval { old_score, outcome: BranchOutcome::NoRealign });
    };
    if cancelled() {
        return None;
    }
    let (new_seqs, _new_score, dp_impmatch) = match realign_out {
        RealignOut::Unchanged => {
            return Some(BranchEval { old_score, outcome: BranchOutcome::Unchanged });
        }
        RealignOut::Aligned(seqs, sc, imp) => (seqs, sc, imp),
    };

    // C's identity check (tditeration.c:2184-2185): compare only
    // the representative sequences s1=memlist1[0], s2=memlist2[0].
    let s1 = group1[0];
    let s2 = group2[0];
    let changed = sequences[s1] != new_seqs[s1]
        || sequences[s2] != new_seqs[s2];
    if !changed {
        return Some(BranchEval { old_score, outcome: BranchOutcome::Unchanged });
    }

    // C's tscore = impmatchdouble + tmpdouble (tditeration.c:1094):
    // intergroup score + new alignment's impmatch.
    let new_sub = { let _p = mafft_align::prof::span(0); compute_split_score_fast(
        group1, group2, &new_seqs, None, ctx.int_score.as_ref(),
        &w1n, &w2n, scoring,
    ) };
    let new_imp = if let Some(lh) = constraints {
        // Prefer the impmatch accumulated DURING the
        // segmented DP (C's `Falign_localhom` totalimpmatch:
        // per-segment backward sum, forward across segments).
        // This reproduces C's FP summation order exactly,
        // unlike a global diagonal sum which merges all
        // segments into one sweep (BB30028 fingerprint).
        // Fall back to the global diagonal sum only on the
        // non-FFT path (dvtditr always uses -F, so the
        // fallback is not hit by default L-INS-i).
        dp_impmatch.unwrap_or_else(|| compute_impmatch_diagonal(
            group1, group2, &new_seqs, &w1n, &w2n, lh,
        ))
    } else { 0.0 };
    let tscore = new_sub + new_imp;
    Some(BranchEval { old_score, outcome: BranchOutcome::Changed { new_seqs, tscore } })
}

/// How many branches of a cycle to evaluate at once against the same
/// alignment. More than one only when the call runs on a multi-thread
/// rayon pool and no forensic trace is requested (those append to files
/// from inside the evaluation, and a speculative evaluation that is later
/// discarded would add lines the sequential walk never writes).
fn speculation_width() -> usize {
    if mafft_align::parallel_enabled() { rayon::current_num_threads() } else { 1 }
}

/// One refinement cycle's decision state.
///
/// `commit` is the body of the sequential walk for one branch. It must be
/// called for the cycle's branches in order, each with the evaluation made
/// against the alignment that the previous calls produced; it then makes
/// exactly the decisions of the `--thread 1` walk (C `athread` rules when
/// `per_cycle_convergence`, `TreeDependentIteration` rules otherwise).
struct Committer<'c> {
    params: &'c RefinementParams,
    iter: usize,
    history: &'c [std::collections::HashMap<BranchId, f64>],
    convergence_target: usize,
    iter_scores: std::collections::HashMap<BranchId, f64>,
    last_accepted_tscore: Option<f64>,
    converged_count: usize,
    athread_finish: bool,
    any_change: bool,
    visited: usize,
    branches: usize,
    accepted: usize,
    /// Set when the walk stops right after the committed branch
    /// (`converged` / `oscillation`), mid-cycle, as
    /// `TreeDependentIteration` does.
    stop: Option<&'static str>,
}

struct CommitOut {
    /// The accepted re-alignment, which becomes the current alignment.
    new_seqs: Option<Vec<Vec<u8>>>,
    /// Stop the walk after this branch.
    stop: bool,
}

/// `(step_idx, side, group1, group2, skipped)`.
type CycleEntry<'a> = (usize, usize, &'a [usize], &'a [usize], bool);

impl Committer<'_> {
    fn commit(&mut self, entry: CycleEntry<'_>, eval: Option<BranchEval>) -> CommitOut {
        let params = self.params;
        let iter = self.iter;
        let (step_idx, side, group1, group2, _) = entry;
        let branch_id: BranchId = (step_idx, side);

        // Skipped branches are silently dropped — they do NOT
        // count toward the convergence target, mirroring C
        // `tditeration.c:2358` (`identity = 1; tscore = mscore`
        // for skipped branches, which `tditeration.c:2255-2256`
        // then treats as "no improvement" without bumping the
        // converge counter).
        let Some(BranchEval { old_score, outcome }) = eval else {
            self.iter_scores.insert(branch_id, 0.0);
            return CommitOut { new_seqs: None, stop: false };
        };

        let mut accepted: Option<Vec<Vec<u8>>> = None;
        match outcome {
            BranchOutcome::Skipped | BranchOutcome::NoRealign => {
                if matches!(outcome, BranchOutcome::NoRealign) {
                    self.visited += 1;
                }
                self.iter_scores.insert(branch_id, old_score);
                self.converged_count += 1;
            }
            BranchOutcome::Unchanged => {
                self.visited += 1;
                // Identical — no change, count toward convergence
                let tscore = old_score;
                if let Ok(f) = std::env::var("RS_REFINE_TRACE") {
                    use std::io::Write;
                    if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                        let _ = writeln!(fp, "NOTHREAD pid={} niter={} iter={} l={} k={} clus1={} clus2={} mscore={:.6} tscore={:.6} accept=0",
                            std::process::id(), params.max_iterations, iter, step_idx, side, group1.len(), group2.len(), old_score, tscore);
                    }
                }
                self.iter_scores.insert(branch_id, tscore);
                self.converged_count += 1;
            }
            BranchOutcome::Changed { new_seqs, tscore } => {
                self.visited += 1;
                let threshold = old_score - params.cut / 100.0 * old_score;
                self.branches += 1;
                if tscore > threshold { self.accepted += 1; }
                if std::env::var("RUST_MAFFT_TRACE").is_ok() {
                    eprintln!("ACCEPT iter={iter} step={step_idx} side={side} old={:.3} new={:.3} accept={}",
                        old_score, tscore, tscore > threshold);
                }
                if let Ok(f) = std::env::var("RS_REFINE_TRACE") {
                    use std::io::Write;
                    if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                        let _ = writeln!(fp, "NOTHREAD pid={} niter={} iter={} l={} k={} clus1={} clus2={} mscore={:.6} tscore={:.6} accept={}",
                            std::process::id(), params.max_iterations, iter, step_idx, side, group1.len(), group2.len(), old_score, tscore,
                            if tscore > threshold { 1 } else { 0 });
                    }
                }
                if tscore > threshold {
                    if let Ok(f) = std::env::var("RS_ALIGN_HASH") {
                        use std::io::Write;
                        if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                            let mut h: u64 = 5381;
                            for s in &new_seqs {
                                for &c in s { h = h.wrapping_mul(33).wrapping_add(c as u64); }
                            }
                            let w = new_seqs.first().map_or(0, |s| s.len());
                            let _ = writeln!(fp, "ACCEPT iter={} step={} side={} width={} hash={:x}", iter, step_idx, side, w, h);
                        }
                    }
                    self.any_change = true;
                    self.last_accepted_tscore = Some(tscore);
                    self.converged_count = 0;
                    self.iter_scores.insert(branch_id, tscore);
                    accepted = Some(new_seqs);
                } else {
                    self.converged_count += 1;
                    // C `tditeration.c:2336`: on reject, `tscore = mscore`
                    // before `history[iterate][l][k] = tscore`. Storing the
                    // (unchanged) mscore makes oscillation detection fire
                    // when the same branch's mscore equals an earlier
                    // iteration's mscore — which is what closes BB12019 /
                    // BB12029 / BB30018 / BB40043's 4-line residuals.
                    self.iter_scores.insert(branch_id, old_score);
                }
            }
        }

        if !params.per_cycle_convergence && self.converged_count >= self.convergence_target {
            self.stop = Some("converged");
            return CommitOut { new_seqs: accepted, stop: true };
        }

        if params.per_cycle_convergence {
            // `athread` worker, `tditeration.c:1217-1230`: the
            // branch's tscore equals its tscore in ANY earlier cycle
            // `ii <= iterate-2` (step 1, not 2) -> `*finishpt = 1`.
            // The collector turns that into `Converged2.` at the end
            // of the cycle (`:636-637`); the cycle itself completes.
            if iter >= 2 && !self.athread_finish {
                let tscore = self.iter_scores[&branch_id];
                for ii in (0..=iter - 2).rev() {
                    if let Some(&prev_score) = self.history[ii].get(&branch_id) {
                        if tscore == prev_score {
                            self.athread_finish = true;
                            break;
                        }
                    }
                }
            }
        } else if iter >= 2 {
            // Oscillation detection: check if this branch's score matches
            // the score from 2, 4, 6... iterations ago (same branch).
            let tscore = self.iter_scores[&branch_id];
            let mut oscillating = false;
            let mut ii = self.history.len() as isize - 2; // iterate-2
            while ii >= 0 {
                if let Some(&prev_score) = self.history[ii as usize].get(&branch_id) {
                    if tscore == prev_score {
                        oscillating = true;
                        break;
                    }
                }
                ii -= 2;
            }
            if oscillating {
                self.stop = Some("oscillation");
                return CommitOut { new_seqs: accepted, stop: true };
            }
        }
        CommitOut { new_seqs: accepted, stop: false }
    }
}

/// One refinement cycle on a work-conserving, ordered-commit schedule.
///
/// The previous schedule evaluated `width` consecutive branches as one
/// rayon batch and waited for the slowest before committing any of them.
/// Branch costs differ by an order of magnitude (leaf vs. near-root
/// splits), so on n = 500 the workers sat idle a third of the time.
///
/// Here at most `width` rayon tasks are in flight. Each takes the lowest
/// branch in `[commit, commit + window)` with no evaluation against the
/// current alignment and evaluates it against an immutable snapshot of
/// that alignment. The task that completes the branch at the commit point
/// commits it, and every completed branch after it, in cycle order, through
/// `Committer` (under the mutex), then tops the pool up with new tasks. An
/// accepted branch installs its re-alignment as the new snapshot and bumps
/// `version`; every outstanding evaluation was made against the replaced
/// alignment, so all of them are dropped, and running ones stop at their
/// next check (`evaluate_branch_cancellable`'s phase boundaries and
/// `mafft_align::dp_cancel_scope` inside the DP, the analogue of C's
/// `chudan`). A committed evaluation therefore always saw exactly the
/// alignment the sequential walk gives it, and the result equals
/// `--thread 1` whatever the timing.
fn async_cycle(
    ctx: &BranchCtx<'_>,
    cycle: &[CycleEntry<'_>],
    iter: usize,
    sequences: &mut Vec<Vec<u8>>,
    cm: &mut Committer<'_>,
    width: usize,
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    enum Slot {
        Empty,
        Running,
        Done(Option<BranchEval>),
    }
    struct State<'a, 'c> {
        cm: &'a mut Committer<'c>,
        snapshot: Arc<SnapshotData>,
        commit: usize,
        slots: Vec<Slot>,
        in_flight: usize,
        done: bool,
    }
    struct Shared<'e, 'a, 'c, 'x> {
        ctx: &'e BranchCtx<'x>,
        cycle: &'e [CycleEntry<'e>],
        iter: usize,
        state: Mutex<State<'a, 'c>>,
        /// Number of accepted branches so far in this cycle; an evaluation
        /// is current iff it was started at the present value.
        version: AtomicU64,
        width: usize,
        window: usize,
    }
    type Job = (usize, u64, Arc<SnapshotData>);

    /// Commit everything committable, then hand out new work.
    fn advance(g: &mut State<'_, '_>, ctx: &BranchCtx<'_>, sh_cycle: &[CycleEntry<'_>], version: &AtomicU64,
               width: usize, window: usize) -> Vec<Job> {
        let n = sh_cycle.len();
        while !g.done && g.commit < n && matches!(g.slots[g.commit], Slot::Done(_)) {
            let Slot::Done(eval) = std::mem::replace(&mut g.slots[g.commit], Slot::Empty) else {
                unreachable!()
            };
            let k = g.commit;
            g.commit += 1;
            let out = g.cm.commit(sh_cycle[k], eval);
            if let Some(new_seqs) = out.new_seqs {
                g.snapshot = Arc::new(SnapshotData::new(new_seqs, ctx.constraints.is_some(), ctx.int_score.as_ref()));
                version.fetch_add(1, Ordering::AcqRel);
                // Everything outstanding was (or is being) evaluated
                // against the replaced alignment.
                for slot in &mut g.slots[g.commit..] {
                    *slot = Slot::Empty;
                }
            }
            if out.stop {
                g.done = true;
            }
        }
        if g.commit >= n {
            g.done = true;
        }
        let mut jobs = Vec::new();
        if !g.done {
            let v = version.load(Ordering::Acquire);
            let end = (g.commit + window).min(n);
            for j in g.commit..end {
                if g.in_flight >= width {
                    break;
                }
                if matches!(g.slots[j], Slot::Empty) {
                    g.slots[j] = Slot::Running;
                    g.in_flight += 1;
                    jobs.push((j, v, Arc::clone(&g.snapshot)));
                }
            }
        }
        jobs
    }

    fn run<'s, 'e: 's, 'a: 'e, 'c: 'e, 'x: 'e>(
        s: &rayon::Scope<'s>,
        sh: &'e Shared<'e, 'a, 'c, 'x>,
        job: Job,
    ) {
        let (k, v, snapshot) = job;
        let stale = || sh.version.load(Ordering::Acquire) != v;
        // `None`: abandoned. `Some(None)`: a skipped branch (no evaluation).
        let mut result: Option<Option<BranchEval>> = None;
        if !stale() {
            let (step_idx, side, group1, group2, skipped) = sh.cycle[k];
            result = if skipped && !sh.ctx.params.per_cycle_convergence {
                Some(None)
            } else {
                let _dp_cancel = mafft_align::dp_cancel_scope(&sh.version, v);
                evaluate_branch_cancellable(
                    sh.ctx, &snapshot, sh.iter, step_idx, side, group1, group2, skipped, Some(&stale),
                )
                .map(Some)
            };
        }
        drop(snapshot);
        let jobs = {
            let mut g = sh.state.lock().unwrap();
            g.in_flight -= 1;
            if let Some(eval) = result {
                // `version` only grows, so equality means no branch was
                // accepted since this evaluation started.
                if !g.done && sh.version.load(Ordering::Acquire) == v {
                    g.slots[k] = Slot::Done(eval);
                }
            }
            advance(&mut g, sh.ctx, sh.cycle, &sh.version, sh.width, sh.window)
        };
        // Spawn the highest index first so that this thread, which pops its
        // own deque LIFO, continues with the lowest one.
        for job in jobs.into_iter().rev() {
            s.spawn(move |s| run(s, sh, job));
        }
    }

    let n = cycle.len();
    let sh = Shared {
        ctx,
        cycle,
        iter,
        state: Mutex::new(State {
            cm,
            snapshot: Arc::new(SnapshotData::new(std::mem::take(sequences), ctx.constraints.is_some(), ctx.int_score.as_ref())),
            commit: 0,
            slots: (0..n).map(|_| Slot::Empty).collect(),
            in_flight: 0,
            done: n == 0,
        }),
        version: AtomicU64::new(0),
        width,
        // Lookahead past the commit point. Replaying the n = 250 trajectory
        // with its measured branch costs, 2 x width already keeps the
        // workers busy; more only adds discarded work.
        window: 2 * width,
    };
    rayon::scope(|s| {
        let jobs = {
            let mut g = sh.state.lock().unwrap();
            advance(&mut g, sh.ctx, sh.cycle, &sh.version, sh.width, sh.window)
        };
        let sh = &sh;
        for job in jobs.into_iter().rev() {
            s.spawn(move |s| run(s, sh, job));
        }
    });
    let state = sh.state.into_inner().unwrap();
    debug_assert_eq!(state.in_flight, 0);
    *sequences = match Arc::try_unwrap(state.snapshot) { Ok(sd) => sd.seqs, Err(a) => a.seqs.clone() };
}

fn iterative_refine_inner(
    alignment: &mut MultipleAlignment,
    topology: &Topology,
    scoring: &ScoringContext,
    params: &RefinementParams,
    constraints: Option<&LocalHomologyTable>,
    counters: &mut RefineCounters,
) -> usize {

    let nseq = alignment.nseq();
    // C refines two sequences too: `dvtditr.c:704-708` sets
    // `weight = 0; niter = 1` for `njob == 2` rather than skipping, and
    // `tditeration.c:1425` gates branch-weight computation on
    // `locnjob > 2`, so the pair is refined once, unweighted.
    // `BranchWeights` already yields uniform weights at nseq <= 2 and the
    // engine caps the iteration count, so only the early-return had to go.
    if nseq < 2 || topology.steps.is_empty() {
        return 0;
    }

    let branch_weights = BranchWeights::new(topology);
    let global_weights = mafft_tree::sequence_weights(topology);
    let use_global_weights = std::env::var("RUST_MAFFT_GLOBAL_WEIGHTS").is_ok();
    // C MAFFT's `dvtditr` invocation in `scripts/mafft` does NOT pass
    // `-g $gexp` (the `--exp` extension penalty). Only `disttbfast`
    // gets `-g`. As a result C's refinement DP always sees
    // `penalty_ex = 0`, regardless of what `--exp` the user passed —
    // confirmed by C's progress output showing `alg=A, ..., -0.00,
    // -0.00` for the refinement-phase alignment vs `..., -0.00,
    // +0.10` for the progressive disttbfast phase. Match that: zero
    // out the extend penalty in refinement's GapModel so we mirror
    // C exactly. Without this our refinement keeps shortening the
    // alignment under non-zero `--exp` while C's keeps the
    // progressive width.
    let mut gap = GapModel::new(scoring.gap.open as f64, 0.0)
        .with_legacy_gap_cost(params.legacy_gap_cost);
    if let Some(s) = params.shift {
        gap = gap.with_shift(s);
    }

    let ctx = BranchCtx {
        topology,
        scoring,
        params,
        constraints,
        branch_weights: &branch_weights,
        global_weights: &global_weights,
        use_global_weights,
        gap: &gap,
        int_score: IntScoreCtx::from_scoring(scoring),
        compact_hom: constraints.and_then(mafft_align::CompactHomTable::from_table),
    };
    let width = speculation_width();

    let mut converged_count = 0usize;
    let convergence_target = nseq * 2;

    let nsteps = topology.steps.len();
    let branch_map = build_branch_map(topology, nseq);

    // Per-branch score history for oscillation detection.
    // history[iteration][(step_idx, side)] = score after processing that branch.
    let mut history: Vec<std::collections::HashMap<BranchId, f64>> = Vec::new();

    // `athread` bookkeeping (only read when `params.per_cycle_convergence`):
    // C's `*finishpt` (`tditeration.c:1230`), and `tscorehistory[iterate]`
    // = tscore of the cycle's last accepted branch (`:619`).
    let mut athread_finish = false;
    let mut athread_tscorehistory: Vec<f64> = Vec::new();

    let mut iteration = 0;
    for iter in 0..params.max_iterations {
        iteration = iter + 1;
        let any_change = false;
        let iter_scores: std::collections::HashMap<BranchId, f64> = std::collections::HashMap::new();
        // C `tscorelist[thread_no]` (`tditeration.c:1184`): reset per cycle
        // (`:520`), overwritten on every accept.
        let last_accepted_tscore: Option<f64> = None;

        // The cycle's branches in visiting order, with their
        // `--skipiterate` small-F flag (port of C `dvtditr.c:1059-1066`'s
        // `skipthisbranch[]`).
        let cycle: Vec<(usize, usize, &[usize], &[usize], bool)> =
            step_order(iter, nsteps, params.per_cycle_convergence)
                .into_iter()
                .flat_map(|step_idx| {
                    branch_map[step_idx].iter().map(move |(side, group1, group2)| {
                        let skipped = params.skip_branches.get(step_idx)
                            .map(|&(l, r)| if *side == 0 { l } else { r })
                            .unwrap_or(false);
                        (step_idx, *side, group1.as_slice(), group2.as_slice(), skipped)
                    })
                })
                .collect();

        // Branches are decided strictly in `cycle` order by `Committer`.
        // Every committed evaluation was made against exactly the alignment
        // the sequential walk gives that branch, so the outcome does not
        // depend on the schedule or on the thread count.
        let mut cm = Committer {
            params,
            iter,
            history: &history,
            convergence_target,
            iter_scores,
            last_accepted_tscore,
            converged_count,
            athread_finish,
            any_change,
            visited: 0,
            branches: 0,
            accepted: 0,
            stop: None,
        };
        if width > 1 && cycle.len() > 1 {
            async_cycle(&ctx, &cycle, iter, &mut alignment.sequences, &mut cm, width);
        } else {
            let mut snap = SnapshotData::new(
                std::mem::take(&mut alignment.sequences),
                ctx.constraints.is_some(),
                ctx.int_score.as_ref(),
            );
            for &entry in &cycle {
                let (step_idx, side, group1, group2, skipped) = entry;
                let eval = (!skipped || params.per_cycle_convergence).then(|| evaluate_branch(
                    &ctx, &snap, iter, step_idx, side, group1, group2, skipped,
                ));
                let out = cm.commit(entry, eval);
                if let Some(new_seqs) = out.new_seqs {
                    snap = SnapshotData::new(new_seqs, ctx.constraints.is_some(), ctx.int_score.as_ref());
                }
                if out.stop {
                    break;
                }
            }
            alignment.sequences = snap.seqs;
        }
        counters.visited += cm.visited;
        counters.branches += cm.branches;
        counters.accepted += cm.accepted;
        converged_count = cm.converged_count;
        athread_finish = cm.athread_finish;
        let any_change = cm.any_change;
        let last_accepted_tscore = cm.last_accepted_tscore;
        let stop = cm.stop;
        let iter_scores = cm.iter_scores;
        if let Some(exit) = stop {
            counters.exit = exit;
            return iteration;
        }

        history.push(iter_scores);

        // C's `TreeDependentIteration` does NOT exit on "no branches accepted
        // this iteration". It keeps iterating until either the cumulative
        // `converged` counter hits `nseq*2` (line 250 above) or oscillation
        // triggers (line 270). Adding an early `!any_change` exit here makes
        // Rust skip iterations C would have run — sometimes including one with
        // identical branches that don't change the score but still bump the
        // converged counter. The BB12019 / BB12029 / BB30018 / BB40043
        // 4-line FFT-NS-i divergences come from that early exit.
        if params.per_cycle_convergence {
            // C `athread` collector (`tditeration.c:588-640`). Every stop
            // here lands before the NEXT cycle (`:527-551`), so the cycle we
            // just finished always counts.
            match last_accepted_tscore {
                // No branch gained (`maxgain > 0.0` false) -> `Converged.`
                None => {
                    counters.exit = "converged";
                    return iteration;
                }
                // Some gain: compare the last accepted branch's tscore with
                // the same quantity from cycles `iterate-1 .. 1` (`:609-619`,
                // `i > 0`, so cycle 0 is never compared), then record it.
                Some(tscore) => {
                    let oscillating = (1..iter).rev().any(|i| athread_tscorehistory[i] == tscore);
                    athread_tscorehistory.push(tscore);
                    debug_assert_eq!(athread_tscorehistory.len(), iter + 1);
                    if oscillating {
                        counters.exit = "oscillation";
                        return iteration;
                    }
                }
            }
            // `*finishpt` raised by a worker this cycle -> `Converged2.`
            // (`:636-637`).
            if athread_finish {
                counters.exit = "converged2";
                return iteration;
            }
        }
        let _ = any_change;
    }

    iteration
}

/// The order in which a refinement cycle visits the tree's steps.
///
/// C `TreeDependentIteration` alternates direction: even cycles walk
/// `l = 0 .. locnjob-2`, odd cycles walk it in reverse
/// (`tditeration.c:1641-1648`). `athread` never does: it consumes
/// `branchtable[0..nbranch]`, which is the identity permutation under the
/// default `randomseed = 0` (`:522`, `:728-730`), so every cycle is a
/// forward walk. This is what separated `--thread 1` from C by one gap
/// column on `mtb_cds_120x1400.fa`.
fn step_order(iter: usize, nsteps: usize, athread: bool) -> Vec<usize> {
    if athread || iter % 2 == 0 {
        (0..nsteps).collect()
    } else {
        (0..nsteps).rev().collect()
    }
}

/// Re-align all sequences split into two groups.
///
/// Since group1 + group2 = ALL sequences, there are no "other" sequences
/// to worry about. Every sequence is in exactly one group.
///
/// When `use_fft` is true (matching C's Falign path in tditeration.c):
/// 1. Strip per-group gap columns → build stripped profiles
/// 2. Run FFT anchor detection on stripped profiles (clean, residue-rich data)
/// 3. Map anchors back to non-stripped coordinates via kept1/kept2
/// 4. Build non-stripped profiles from full sequences
/// 5. Run anchored DP on non-stripped profiles (matching C's input)
///
/// The anchor mapping ensures the FFT sees clean data for good anchor
/// detection, while the DP operates on the same non-stripped profiles C
/// uses. Anchors constrain the DP so width growth is bounded.
///
/// If FFT finds no anchors, falls back to profile_align on the full
/// non-stripped sequences (matching C's single-segment fallback in
/// Falign.c lines 1377-1421), bounded by alloclen.
enum RealignOut {
    Unchanged,
    Aligned(Vec<Vec<u8>>, f64, Option<f64>),
}

fn realign_all(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    weights: &[f64],
    scoring: &ScoringContext,
    gap: &GapModel,
    constraints: Option<&LocalHomologyTable>,
    use_fft: bool,
    mm_input: Option<&MultiMtxInput>,
    min_weight: f64,
    prebuilt_imp: Option<&[f64]>,
) -> Option<RealignOut> {
    let width = sequences[0].len();

    // Per-group gap stripping.
    let gap1 = group_all_gap_columns(group1, sequences, width);
    let gap2 = group_all_gap_columns(group2, sequences, width);
    let kept1: Vec<usize> = (0..width).filter(|&c| !gap1[c]).collect();
    let kept2: Vec<usize> = (0..width).filter(|&c| !gap2[c]).collect();

    // C clamps per-sequence weights to `minimumweight` (default 0.00001
    // from `scripts/mafft:1029`, overridable via `--minimumweight`).
    // Applied in `fastconjuction_noname` at `tddis.c:548`.
    let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(min_weight)).collect();
    let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(min_weight)).collect();
    let sum1: f64 = w1.iter().sum();
    let sum2: f64 = w2.iter().sum();
    let w1n: Vec<f64> = if sum1 > 0.0 { w1.iter().map(|w| w / sum1).collect() } else { vec![1.0; group1.len()] };
    let w2n: Vec<f64> = if sum2 > 0.0 { w2.iter().map(|w| w / sum2).collect() } else { vec![1.0; group2.len()] };

    if let Ok(path) = std::env::var("RS_H_DUMP") {
        if let Ok(shape) = std::env::var("RS_H_DUMP_SHAPE") {
            let parts: Vec<&str> = shape.split(',').collect();
            if parts.len() == 4 {
                let sc1: usize = parts[2].parse().unwrap_or(0);
                let sc2: usize = parts[3].parse().unwrap_or(0);
                if group1.len() == sc1 && group2.len() == sc2 {
                    use std::io::Write;
                    if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                        let _ = write!(fp, "R_EFF1");
                        for &w in &w1n { let _ = write!(fp, " {:.17e}", w); }
                        let _ = writeln!(fp);
                        let _ = write!(fp, "R_EFF2");
                        for &w in &w2n { let _ = write!(fp, " {:.17e}", w); }
                        let _ = writeln!(fp);
                        let _ = write!(fp, "R_GROUP2_GLOBAL_IDX");
                        for &g in group2 { let _ = write!(fp, " {}", g); }
                        let _ = writeln!(fp);
                        let _ = write!(fp, "R_WEIGHTS_RAW");
                        for &g in group2 { let _ = write!(fp, " {:.17e}", weights[g]); }
                        let _ = writeln!(fp);
                    }
                }
            }
        }
    }

    if kept1.is_empty() || kept2.is_empty() {
        return None;
    }

    if let Some(lh_table) = constraints {
        if use_fft {
            return realign_all_constrained_fft(
                group1, group2, sequences, &w1n, &w2n,
                scoring, gap, lh_table, mm_input, prebuilt_imp,
            );
        }
    }

    // Build stripped sequences and profiles (used for unconstrained / non-FFT alignment).
    let stripped1: Vec<Vec<u8>> = group1.iter()
        .map(|&i| kept1.iter().map(|&c| sequences[i][c]).collect())
        .collect();
    let stripped2: Vec<Vec<u8>> = group2.iter()
        .map(|&i| kept2.iter().map(|&c| sequences[i][c]).collect())
        .collect();
    let s1_refs: Vec<&[u8]> = stripped1.iter().map(|s| s.as_slice()).collect();
    let s2_refs: Vec<&[u8]> = stripped2.iter().map(|s| s.as_slice()).collect();
    let stripped_prof1 = Profile::from_aligned(&s1_refs, &w1n, &scoring.amino_map, scoring.nalphabets);
    let stripped_prof2 = Profile::from_aligned(&s2_refs, &w2n, &scoring.amino_map, scoring.nalphabets);

    if let Some(lh_table) = constraints {
        // Non-FFT constraint path (L-INS-i without -F, single full DP).
        // Mirrors C's `A__align(..., constraint=1, ...)` (Salignmm.c:1086):
        // build the per-cell importance matrix `impmtx` once, then do the
        // standard profile DP with `currentw[j] += impmtx[i][j]` applied
        // row-by-row inside the DP (Salignmm.c:1700-1849).
        let g1_seq_refs: Vec<&[u8]> = stripped1.iter().map(|s| s.as_slice()).collect();
        let g2_seq_refs: Vec<&[u8]> = stripped2.iter().map(|s| s.as_slice()).collect();
        let imp = build_imp_matrix(
            lh_table,
            group1, group2,
            &g1_seq_refs, &g2_seq_refs,
            &w1n, &w2n,
            stripped_prof1.length, stripped_prof2.length,
            FASTATHRESHOLD_DEFAULT,
        );
        let aln = profile_align_imp(
            &stripped_prof1, &stripped_prof2,
            &scoring.consweight_matrix,
            gap,
            true, true,
            Some(&imp),
        );
        // Non-FFT constraint path: impmatch is folded into the DP score,
        // not accumulated separately, so return None — caller falls back to
        // `compute_impmatch_diagonal`. (dvtditr always passes -F, so this
        // path is not exercised by the default L-INS-i pipeline.)
        return build_result_from_stripped(
            &aln, group1, group2, sequences, &kept1, &kept2,
            &stripped_prof1, &stripped_prof2,
        ).map(|(seqs, score)| RealignOut::Aligned(seqs, score, None));
    }

    if use_fft {
        // C's Falign path for dvtditr (kobetsubunkatsu=1 in dvtditr.c:54):
        // 1. SKIP the FFT block (Falign.c:1110 `if(!kobetsubunkatsu)` is skipped)
        // 2. alignableReagion runs ONCE with lag=0 (Falign.c:1299 maxk=1,kouho[0]=0)
        // 3. Collected segments define cut points: [0, center0, center1, ..., width]
        // 4. Per segment, commongappick strips per-group all-gap columns
        //    (Falign.c:1610 `if(kobetsubunkatsu && fftkeika)`)
        // 5. MSalignmm aligns the stripped segment
        // 6. Results concatenated
        let width = sequences[0].len();
        let full_prof1 = Profile::from_aligned(
            &group1.iter().map(|&i| sequences[i].as_slice()).collect::<Vec<_>>(),
            &w1n, &scoring.amino_map, scoring.nalphabets);
        let full_prof2 = Profile::from_aligned(
            &group2.iter().map(|&i| sequences[i].as_slice()).collect::<Vec<_>>(),
            &w2n, &scoring.amino_map, scoring.nalphabets);

        // mafft.tmpl passes `-z 50` to dvtditr, setting fftThreshold=50 for the
        // alignableReagion sliding window (default from constants.c is 80, but
        // the script overrides it). Match that here.
        let segment_params = if scoring.seq_type.is_nucleotide() {
            SegmentParams::dna().with_threshold(50.0)
        } else {
            SegmentParams::protein().with_threshold(50.0)
        };

        // Step 1: Compute per-position site scores at lag=0 (C's alignableReagion,
        // fftFunctions.c:243-288). For refinement, prof1.length == prof2.length,
        // so we score pairwise at matching columns. C scores the columns
        // with `n_disFFT` (`constants.c:1435-1442`), NOT with the DP matrix
        // `n_dis_consweight_multi`: only the scored block (10x10 for
        // nucleotides, 20x20 for protein) is filled, so an IUPAC ambiguity
        // code such as `r` adds nothing to a site score even though it
        // scores against `a`/`g` in the DP. Scoring the sites with
        // `consweight_matrix` instead puts the cuts elsewhere than C
        // whenever such a column sits in a window at the threshold.
        // `fft_matrix` is the port of `n_disFFT`; `alignable_site_scores`
        // keeps C's summation order and `fft_total_eff` its `totaleff`.
        let site_matrix = matrix_i32_to_f64(&scoring.fft_matrix);
        let site_scores = alignable_site_scores(
            &full_prof1, &full_prof2, &site_matrix, fft_total_eff(&w1n, &w2n),
        );

        // Step 2: Find alignable segments via the sliding window threshold test.
        let segments = alignable_segments(&site_scores, &segment_params);

        // Step 3: Build cut points from segment centers (Falign.c:1414).
        // kobetsubunkatsu=1: cut1[i+1] = sortedseg1[i]->center, plus [0] and [len].
        // For refinement (lag=0), cut1[i] == cut2[i], so a single cut list suffices.
        let mut cuts: Vec<usize> = Vec::with_capacity(segments.len() + 2);
        cuts.push(0);
        for seg in &segments {
            cuts.push(seg.center.min(width));
        }
        cuts.push(width);
        // Ensure strictly increasing (segments might overlap/coincide — dedupe).
        cuts.sort();
        cuts.dedup();

        if let Ok(f) = std::env::var("RS_FFT_CUTS") {
            use std::io::Write;
            use std::sync::atomic::{AtomicUsize, Ordering};
            static CALL_NO: AtomicUsize = AtomicUsize::new(0);
            let cn = CALL_NO.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                let cuts_str: Vec<String> = cuts.iter().map(|c| c.to_string()).collect();
                let _ = writeln!(fp, "R_FALIGN call={} clus1={} clus2={} len={} nsegs={} cut={}",
                    cn, group1.len(), group2.len(), width, cuts.len(), cuts_str.join(","));
            }
        }

        // Step 4-5: Per-segment strip + align, then concatenate.
        let mut new_sequences: Vec<Vec<u8>> = vec![Vec::new(); sequences.len()];
        let mut total_score = 0.0f64;
        for (seg_idx, win) in cuts.windows(2).enumerate() {
            let a = win[0];
            let b = win[1];
            if a >= b { continue; }

            // Slice the segment [a, b) from each sequence.
            let seg1: Vec<Vec<u8>> = group1.iter()
                .map(|&i| sequences[i][a..b].to_vec()).collect();
            let seg2: Vec<Vec<u8>> = group2.iter()
                .map(|&i| sequences[i][a..b].to_vec()).collect();

            // commongappick on the segment: strip columns where all sequences in
            // THIS GROUP have a gap within THIS SEGMENT. (C's commongappick)
            let seg_width = b - a;
            let seg_gap1: Vec<bool> = (0..seg_width)
                .map(|c| seg1.iter().all(|s| s[c] == b'-')).collect();
            let seg_gap2: Vec<bool> = (0..seg_width)
                .map(|c| seg2.iter().all(|s| s[c] == b'-')).collect();
            let seg_kept1: Vec<usize> = (0..seg_width).filter(|&c| !seg_gap1[c]).collect();
            let seg_kept2: Vec<usize> = (0..seg_width).filter(|&c| !seg_gap2[c]).collect();

            let stripped_seg1: Vec<Vec<u8>> = seg1.iter()
                .map(|s| seg_kept1.iter().map(|&c| s[c]).collect()).collect();
            let stripped_seg2: Vec<Vec<u8>> = seg2.iter()
                .map(|s| seg_kept2.iter().map(|&c| s[c]).collect()).collect();

            if stripped_seg1.is_empty() || stripped_seg1[0].is_empty() ||
               stripped_seg2.is_empty() || stripped_seg2[0].is_empty() {
                // One side is empty — emit gaps for both as-is (only possible
                // when whole segment is all-gap for one group in every column).
                let len1 = if stripped_seg1.is_empty() { 0 } else { stripped_seg1[0].len() };
                let len2 = if stripped_seg2.is_empty() { 0 } else { stripped_seg2[0].len() };
                for (k, &i) in group1.iter().enumerate() {
                    new_sequences[i].extend_from_slice(&stripped_seg1[k]);
                    new_sequences[i].extend(std::iter::repeat(b'-').take(len2));
                }
                for (k, &i) in group2.iter().enumerate() {
                    new_sequences[i].extend(std::iter::repeat(b'-').take(len1));
                    new_sequences[i].extend_from_slice(&stripped_seg2[k]);
                }
                continue;
            }

            let s1_refs: Vec<&[u8]> = stripped_seg1.iter().map(|s| s.as_slice()).collect();
            let s2_refs: Vec<&[u8]> = stripped_seg2.iter().map(|s| s.as_slice()).collect();
            if let Ok(f) = std::env::var("RS_FFT_CUTS") {
                use std::io::Write;
                if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
                    let mut h1: u64 = 5381;
                    let mut h2: u64 = 5381;
                    for s in &stripped_seg1 { for &c in s { h1 = h1.wrapping_mul(33).wrapping_add(c as u64); } }
                    for s in &stripped_seg2 { for &c in s { h2 = h2.wrapping_mul(33).wrapping_add(c as u64); } }
                    let _ = writeln!(fp, "R_FSEG seg={} c1raw={} c2raw={} w1strip={} w2strip={} h1={:x} h2={:x}",
                        seg_idx, b - a, b - a, stripped_seg1[0].len(), stripped_seg2[0].len(), h1, h2);
                    for (j, s) in stripped_seg2.iter().enumerate() {
                        let mut ph: u64 = 5381;
                        for &c in s { ph = ph.wrapping_mul(33).wrapping_add(c as u64); }
                        let first10: String = s.iter().take(10).map(|&c| c as char).collect();
                        let _ = writeln!(fp, "  R_clus2[{}] len={} hash={:x} first10={}", j, s.len(), ph, first10);
                    }
                }
            }
            let mut prof_seg1 = Profile::from_aligned(&s1_refs, &w1n, &scoring.amino_map, scoring.nalphabets);
            let mut prof_seg2 = Profile::from_aligned(&s2_refs, &w2n, &scoring.amino_map, scoring.nalphabets);

            // C's Falign segment loop (lines 1549-1565):
            //   sgap[j] = (cut1[i]  > 0)    ? (seq[j][cut1[i]-1]   == '-') : 'o'
            //   egap[j] = (cut1[i+1] != len)? (seq[j][cut1[i+1]]   == '-') : 'o'
            // These per-sequence boundary gap states are passed to MSalignmm,
            // which switches from `st_OpeningGapCount` to `new_OpeningGapCount`
            // (mltaln9.c:12557): a sequence already in a gap just before the
            // segment's first column does NOT count as "opening" at position 0.
            // `Profile::from_aligned` applies `st_OpeningGapCount` semantics
            // (gc starts at 0), so we correct the first/last counts here.
            let sgap_inside = a > 0;
            if sgap_inside {
                if !prof_seg1.ogcp.is_empty() {
                    for (k, &idx) in group1.iter().enumerate() {
                        if sequences[idx][a - 1] == b'-'
                            && !stripped_seg1[k].is_empty()
                            && stripped_seg1[k][0] == b'-'
                        {
                            prof_seg1.ogcp[0] -= w1n[k];
                        }
                    }
                }
                if !prof_seg2.ogcp.is_empty() {
                    for (k, &idx) in group2.iter().enumerate() {
                        if sequences[idx][a - 1] == b'-'
                            && !stripped_seg2[k].is_empty()
                            && stripped_seg2[k][0] == b'-'
                        {
                            prof_seg2.ogcp[0] -= w2n[k];
                        }
                    }
                }
            }
            // NOTE: do NOT correct fgcp[last] for the egap boundary. C's
            // `new_FinalGapCount` (mltaln9.c:12794-12828, the compiled
            // `#if 1` branch) effectively ignores `egappat` at the last
            // position — its post-loop block is dead code because the
            // inner loop's final iteration reads the null terminator
            // and sets gc=0, so `gb && !gc` never fires.
            // `Profile::from_aligned`'s closing-tail increment already
            // matches the resulting C value (= sum of weights for
            // sequences ending in a gap). The earlier code that did
            // `prof_seg.fgcp[last] -= wn[k]` mirrored the *disabled*
            // `#if 0` C branch and over-subtracted at the segment tail.

            // C's Falign segment loop (lines 1521-1522):
            //   headgp = (i==0) ? outgap : 1   ;   tailgp = (i==count-2) ? outgap : 1
            // outgap=1 in dvtditr.c:73, so headgp=tailgp=1 for every segment.
            //
            // Boundary frequencies (Salignmm.c:1585-1622):
            //   outgapcount(headgapfreq, sgap, eff) is the weighted gap
            //   fraction at the segment's left/right boundary column in
            //   the parent, then inverted to non-gap fraction
            //   (legacygapcost=0). Used by the inner DP at `g_iskip` and
            //   head_gap initialization. `BoundaryFreqs::default() = 1.0`
            //   is correct only for the first segment (where sgap[*]='o'
            //   so outgapcount=0 → invert=1.0). Inner segments need the
            //   actual gap fraction at the parent's a-1 / b columns to
            //   match C bit-for-bit (BB30013 86-seq divergence cause).
            let outgap_count = |grp: &[usize], col: Option<usize>| -> f64 {
                match col {
                    None => 1.0,
                    Some(c) => {
                        let wn: &[f64] = if std::ptr::eq(grp.as_ptr(), group1.as_ptr()) { &w1n } else { &w2n };
                        let mut gap_frac = 0.0f64;
                        for (k, &idx) in grp.iter().enumerate() {
                            if sequences[idx][c] == b'-' { gap_frac += wn[k]; }
                        }
                        1.0 - gap_frac
                    }
                }
            };
            let left_col = if a > 0 { Some(a - 1) } else { None };
            let right_col = if b < width { Some(b) } else { None };
            let bf = BoundaryFreqs {
                head1: outgap_count(group1, left_col),
                head2: outgap_count(group2, left_col),
                tail1: outgap_count(group1, right_col),
                tail2: outgap_count(group2, right_col),
            };
            let seg_aln = profile_align_imp_with_boundary(
                &prof_seg1, &prof_seg2, &scoring.consweight_matrix, gap,
                true, true, None, false, bf,
            );
            total_score += seg_aln.score;

            // Reconstruct the segment's output by applying ops to the stripped segments.
            append_aligned_rows(
                &seg_aln.operations, group1, &stripped_seg1, group2, &stripped_seg2,
                &mut new_sequences,
            );
        }

        return Some(RealignOut::Aligned(new_sequences, total_score, None));
    }

    // Non-FFT path: profile_align on stripped profiles.
    let aln = profile_align(
        &stripped_prof1, &stripped_prof2,
        &scoring.consweight_matrix, gap, true, true,
    );
    build_result_from_stripped(
        &aln, group1, group2, sequences, &kept1, &kept2,
        &stripped_prof1, &stripped_prof2,
    ).map(|(seqs, score)| RealignOut::Aligned(seqs, score, None))
}

/// Constraint-aware FFT-segmented refinement, port of C's
/// `Falign_localhom` (Falign_localhom.c:163, kobetsubunkatsu=1 path).
///
/// Mirrors the unconstrained FFT-segmented refinement in
/// `realign_all`'s `use_fft` branch but per-segment calls
/// `profile_align_imp` with the local impmtx slice rather than the
/// unconstrained `profile_align`. The impmtx is built once for the full
/// alignment width using the localhom regions; each segment's local
/// view is the rectangle covering the segment's parent column range,
/// indexed by the per-group strip kept-column lists (= C's `gapmap1` /
/// `gapmap2`).
///
/// The cut points are computed from `alignable_segments` at lag=0 just
/// like the unconstrained path (C's `alignableReagion` with maxk=1 in
/// kobetsubunkatsu mode).
#[allow(clippy::too_many_arguments)]
fn realign_all_constrained_fft(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    w1n: &[f64],
    w2n: &[f64],
    scoring: &ScoringContext,
    gap: &GapModel,
    lh_table: &LocalHomologyTable,
    mm_input: Option<&MultiMtxInput>,
    prebuilt_imp: Option<&[f64]>,
) -> Option<RealignOut> {
    let width = sequences[group1[0]].len();
    if width == 0 { return None; }
    let _pseg = mafft_align::prof::span(3);

    // Build full-alignment profiles for site-score / segment detection
    // (matches the unconstrained FFT path). For refinement,
    // prof1.length == prof2.length == width.
    let full_prof1 = Profile::from_aligned(
        &group1.iter().map(|&i| sequences[i].as_slice()).collect::<Vec<_>>(),
        w1n, &scoring.amino_map, scoring.nalphabets,
    );
    let full_prof2 = Profile::from_aligned(
        &group2.iter().map(|&i| sequences[i].as_slice()).collect::<Vec<_>>(),
        w2n, &scoring.amino_map, scoring.nalphabets,
    );

    let segment_params = if scoring.seq_type.is_nucleotide() {
        SegmentParams::dna().with_threshold(50.0)
    } else {
        SegmentParams::protein().with_threshold(50.0)
    };

    // Per-position site scores at lag=0 (C's alignableReagion), scored
    // with `n_disFFT` (`fft_matrix`), not the DP matrix — see the
    // unconstrained path above.
    let site_matrix = matrix_i32_to_f64(&scoring.fft_matrix);
    let site_scores = alignable_site_scores(
        &full_prof1, &full_prof2, &site_matrix, fft_total_eff(w1n, w2n),
    );
    let segments = alignable_segments(&site_scores, &segment_params);

    // Cut points (C's `cut1[i+1] = sortedseg1[i]->center` plus 0 and len).
    let mut cuts: Vec<usize> = Vec::with_capacity(segments.len() + 2);
    cuts.push(0);
    for seg in &segments { cuts.push(seg.center.min(width)); }
    cuts.push(width);
    cuts.sort();
    cuts.dedup();
    if let Ok(f) = std::env::var("RS_FFT_CUTS") {
        use std::io::Write;
        if let Ok(mut fp) = std::fs::OpenOptions::new().create(true).append(true).open(&f) {
            let cuts_str: Vec<String> = cuts.iter().map(|c| c.to_string()).collect();
            let _ = writeln!(fp, "R_FLH clus1={} clus2={} len={} ncut={} cut={}",
                group1.len(), group2.len(), width, cuts.len(), cuts_str.join(","));
        }
    }

    // Build the GLOBAL impmtx for the full non-stripped alignment
    // (width × width). C does this via `part_imp_match_init_strict(...,
    // length, length, mseq1, mseq2, ...)` once per branch realign.
    // Each per-segment partA__align then reads `impmtx[start1+gapmap1[i]][start2+gapmap2[j]]`.
    let g1_full: Vec<&[u8]> = group1.iter().map(|&i| sequences[i].as_slice()).collect();
    let g2_full: Vec<&[u8]> = group2.iter().map(|&i| sequences[i].as_slice()).collect();
    // Flat `width x width`, from the per-thread pool (C's `static TLS`
    // impmtx in partSalignmm.c is likewise allocated once and reused).
    drop(_pseg);
    let mut owned_imp_buf: Option<Vec<f64>> = None;
    let global_imp: &[f64] = if let Some(imp) = prebuilt_imp {
        imp
    } else {
        let _pimp = mafft_align::prof::span(4);
        let mut buf = mafft_align::take_imp_pool();
        mafft_align::build_imp_matrix_flat_into(
            &mut buf,
            lh_table,
            group1, group2,
            &g1_full, &g2_full,
            w1n, w2n,
            width, width,
            FASTATHRESHOLD_DEFAULT,
        );
        owned_imp_buf = Some(buf);
        &owned_imp_buf.as_ref().unwrap()[..width * width]
    };

    // `--allowshift`: precompute this branch's multi-distance-class context
    // (C `makescoringmatrices` + `classifypairs` + masklists). Class
    // assignment uses member-level tree distances `distarr[group{1,2}[·]]`,
    // which are constant across FFT segments; only the per-segment cpmx
    // profiles differ, so this is built once here.
    let mm_ctx: Option<MmBranchCtx> = mm_input.map(|mi| {
        let n1 = group1.len();
        let n2 = group2.len();
        let max_dc = crate::varidist::calc_max_dist_class(mi.unalign_level);
        let gap_idx = scoring.amino_map[b'-' as usize] as usize;
        let matrices = crate::varidist::make_scoring_matrices(
            &scoring.consweight_matrix, mi.unalign_level, gap_idx, max_dc,
        );
        // smalldist[i][j] = distFromABranch(group1[i]) + distFromABranch(group2[j])
        // (C `OneClusterAndTheOther_fast` with `USEDISTONTREE = 1`).
        let smalldist: Vec<Vec<f64>> = (0..n1)
            .map(|i| (0..n2).map(|j| mi.distarr[group1[i]] + mi.distarr[group2[j]]).collect())
            .collect();
        let pc = crate::varidist::classify_pairs(w1n, w2n, &smalldist, max_dc);
        // Spurious-pair masks: pairs landing in class c's cpmx product whose
        // true class differs (subtracted by `match_calc_del`). i-major, j-minor.
        let mut mask1 = vec![Vec::new(); max_dc];
        let mut mask2 = vec![Vec::new(); max_dc];
        for c in 0..max_dc {
            for i in 0..n1 {
                for j in 0..n2 {
                    if pc.eff1s[c][i] * pc.eff2s[c][j] != 0.0 && c != pc.matnum[i][j] {
                        mask1[c].push(i);
                        mask2[c].push(j);
                    }
                }
            }
        }
        MmBranchCtx { matrices, eff1s: pc.eff1s, eff2s: pc.eff2s, mask1, mask2 }
    });

    // Track only the two representative rows (`group1[0]`, `group2[0]`) during
    // the segment loop, plus the compact per-segment reconstruction recipe.
    // On unchanged branches (~80% of refinement), we return `Unchanged`
    // without ever allocating or copying the remaining N-2 sequences.
    enum SegRecipe {
        Empty { a: usize, gapmap1: Vec<usize>, gapmap2: Vec<usize> },
        Aligned { a: usize, gapmap1: Vec<usize>, gapmap2: Vec<usize>, ops: Vec<AlignOp> },
    }
    let rep1_idx = group1[0];
    let rep2_idx = group2[0];
    let mut rep1_out: Vec<u8> = Vec::with_capacity(width + 16);
    let mut rep2_out: Vec<u8> = Vec::with_capacity(width + 16);
    let mut recipes: Vec<SegRecipe> = Vec::with_capacity(cuts.len());
    let mut total_score = 0.0f64;
    let mut total_impmatch = 0.0f64;

    for win in cuts.windows(2) {
        let a = win[0];
        let b = win[1];
        if a >= b { continue; }
        let seg_width = b - a;

        // commongappick directly on sequences[i][a..b] without copying seg1/seg2.
        let mut gapmap1: Vec<usize> = Vec::with_capacity(seg_width);
        let mut gapmap2: Vec<usize> = Vec::with_capacity(seg_width);
        for c in 0..seg_width {
            let col = a + c;
            if group1.iter().any(|&i| sequences[i][col] != b'-') {
                gapmap1.push(c);
            }
            if group2.iter().any(|&i| sequences[i][col] != b'-') {
                gapmap2.push(c);
            }
        }

        // Edge case: one side completely empty after strip.
        if gapmap1.is_empty() || gapmap2.is_empty() {
            let len1 = gapmap1.len();
            let len2 = gapmap2.len();
            for &c in &gapmap1 { rep1_out.push(sequences[rep1_idx][a + c]); }
            rep1_out.resize(rep1_out.len() + len2, b'-');
            rep2_out.resize(rep2_out.len() + len1, b'-');
            for &c in &gapmap2 { rep2_out.push(sequences[rep2_idx][a + c]); }
            recipes.push(SegRecipe::Empty { a, gapmap1, gapmap2 });
            continue;
        }

        let full1 = gapmap1.len() == seg_width;
        let full2 = gapmap2.len() == seg_width;
        let stripped_seg1_owned: Vec<Vec<u8>> = if full1 {
            Vec::new()
        } else {
            group1.iter().map(|&i| {
                let s = &sequences[i][a..b];
                gapmap1.iter().map(|&c| s[c]).collect()
            }).collect()
        };
        let stripped_seg2_owned: Vec<Vec<u8>> = if full2 {
            Vec::new()
        } else {
            group2.iter().map(|&i| {
                let s = &sequences[i][a..b];
                gapmap2.iter().map(|&c| s[c]).collect()
            }).collect()
        };
        let s1_refs: Vec<&[u8]> = if full1 {
            group1.iter().map(|&i| &sequences[i][a..b]).collect()
        } else {
            stripped_seg1_owned.iter().map(|s| s.as_slice()).collect()
        };
        let s2_refs: Vec<&[u8]> = if full2 {
            group2.iter().map(|&i| &sequences[i][a..b]).collect()
        } else {
            stripped_seg2_owned.iter().map(|s| s.as_slice()).collect()
        };

        let seg_rows: Vec<usize> = gapmap1.iter().map(|&g| a + g).collect();
        let seg_cols: Vec<usize> = gapmap2.iter().map(|&g| a + g).collect();
        let local_imp = mafft_align::ImpMtx::Gather {
            data: global_imp, stride: width, row_idx: &seg_rows, col_idx: &seg_cols,
        };

        let _pprof = mafft_align::prof::span(2);
        let mut prof_seg1 = Profile::from_aligned(&s1_refs, w1n, &scoring.amino_map, scoring.nalphabets);
        let mut prof_seg2 = Profile::from_aligned(&s2_refs, w2n, &scoring.amino_map, scoring.nalphabets);
        drop(_pprof);

        let sgap_inside = a > 0;
        if sgap_inside {
            if !prof_seg1.ogcp.is_empty() {
                for (k, &idx) in group1.iter().enumerate() {
                    if sequences[idx][a - 1] == b'-' && !s1_refs[k].is_empty() && s1_refs[k][0] == b'-' {
                        prof_seg1.ogcp[0] -= w1n[k];
                    }
                }
            }
            if !prof_seg2.ogcp.is_empty() {
                for (k, &idx) in group2.iter().enumerate() {
                    if sequences[idx][a - 1] == b'-' && !s2_refs[k].is_empty() && s2_refs[k][0] == b'-' {
                        prof_seg2.ogcp[0] -= w2n[k];
                    }
                }
            }
        }

        let head1 = if a > 0 {
            let s: f64 = group1.iter().enumerate()
                .filter(|&(_, &idx)| sequences[idx][a - 1] == b'-')
                .map(|(k, _)| w1n[k]).sum();
            1.0 - s
        } else { 1.0 };
        let head2 = if a > 0 {
            let s: f64 = group2.iter().enumerate()
                .filter(|&(_, &idx)| sequences[idx][a - 1] == b'-')
                .map(|(k, _)| w2n[k]).sum();
            1.0 - s
        } else { 1.0 };
        let tail1 = if b < width {
            let s: f64 = group1.iter().enumerate()
                .filter(|&(_, &idx)| sequences[idx][b] == b'-')
                .map(|(k, _)| w1n[k]).sum();
            1.0 - s
        } else { 1.0 };
        let tail2 = if b < width {
            let s: f64 = group2.iter().enumerate()
                .filter(|&(_, &idx)| sequences[idx][b] == b'-')
                .map(|(k, _)| w2n[k]).sum();
            1.0 - s
        } else { 1.0 };
        let boundary = BoundaryFreqs { head1, head2, tail1, tail2 };
        let seg_aln = if let Some(ctx) = mm_ctx.as_ref() {
            let nc = ctx.matrices.len();
            let cpmx1s: Vec<Vec<Vec<f64>>> = (0..nc)
                .map(|c| Profile::from_aligned(
                    &s1_refs, &ctx.eff1s[c], &scoring.amino_map, scoring.nalphabets,
                ).freqs)
                .collect();
            let cpmx2s: Vec<Vec<Vec<f64>>> = (0..nc)
                .map(|c| Profile::from_aligned(
                    &s2_refs, &ctx.eff2s[c], &scoring.amino_map, scoring.nalphabets,
                ).freqs)
                .collect();
            let sparsify = |dense: &Vec<Vec<Vec<f64>>>| -> Vec<Vec<Vec<(u8, f64)>>> {
                dense.iter().map(|class| {
                    class.iter().map(|col| {
                        let mut v: Vec<(u8, f64)> = Vec::with_capacity(col.len());
                        for (l, &x) in col.iter().enumerate() {
                            if x != 0.0 { v.push((l as u8, x)); }
                        }
                        v
                    }).collect()
                }).collect()
            };
            let cpmx1s_sparse = sparsify(&cpmx1s);
            let cpmx2s_sparse = sparsify(&cpmx2s);
            let mm = MultiMtx {
                matrices: &ctx.matrices,
                cpmx1s: &cpmx1s,
                cpmx2s: &cpmx2s,
                cpmx1s_sparse: &cpmx1s_sparse,
                cpmx2s_sparse: &cpmx2s_sparse,
                mask1: &ctx.mask1,
                mask2: &ctx.mask2,
                seq1: &s1_refs,
                seq2: &s2_refs,
                eff1: w1n,
                eff2: w2n,
                amino_map: &scoring.amino_map,
                nalpha: scoring.nalphabets,
            };
            let _pdp = mafft_align::prof::span(5);
            mafft_align::profile_align_imp_view(
                &prof_seg1, &prof_seg2, &scoring.consweight_matrix, gap,
                true, true, Some(local_imp), true, boundary, Some(&mm),
            )
        } else {
            let _pdp = mafft_align::prof::span(5);
            mafft_align::profile_align_imp_view(
                &prof_seg1, &prof_seg2, &scoring.consweight_matrix, gap,
                true, true, Some(local_imp), true, boundary, None,
            )
        };
        let _prows = mafft_align::prof::span(6);
        total_score += seg_aln.score;

        // Per-segment impmatch in backward traceback order.
        {
            let mut mi1 = 0usize;
            let mut mi2 = 0usize;
            let mut match_cells: Vec<(usize, usize)> = Vec::with_capacity(seg_aln.operations.len());
            for op in &seg_aln.operations {
                match op {
                    AlignOp::Match => { match_cells.push((mi1, mi2)); mi1 += 1; mi2 += 1; }
                    AlignOp::Delete => { mi1 += 1; }
                    AlignOp::Insert => { mi2 += 1; }
                }
            }
            let mut seg_imp = 0.0f64;
            for &(ci, cj) in match_cells.iter().rev() {
                seg_imp += local_imp.get(ci, cj);
            }
            total_impmatch += seg_imp;
        }

        // Advance only the two representative rows first.
        {
            let mut c1 = 0usize;
            let mut c2 = 0usize;
            let r1 = s1_refs[0];
            let r2 = s2_refs[0];
            for op in &seg_aln.operations {
                match op {
                    AlignOp::Match => { rep1_out.push(r1[c1]); rep2_out.push(r2[c2]); c1 += 1; c2 += 1; }
                    AlignOp::Delete => { rep1_out.push(r1[c1]); rep2_out.push(b'-'); c1 += 1; }
                    AlignOp::Insert => { rep1_out.push(b'-'); rep2_out.push(r2[c2]); c2 += 1; }
                }
            }
        }
        recipes.push(SegRecipe::Aligned { a, gapmap1, gapmap2, ops: seg_aln.operations });
    }

    if let Some(buf) = owned_imp_buf {
        mafft_align::return_imp_pool(buf);
    }

    // Fast exit on unchanged branches (C's two-representative identity test):
    if rep1_out == sequences[rep1_idx] && rep2_out == sequences[rep2_idx] {
        return Some(RealignOut::Unchanged);
    }

    // Materialize full `new_sequences` only when changed.
    let _prows = mafft_align::prof::span(6);
    let new_width = rep1_out.len();
    let mut new_sequences: Vec<Vec<u8>> = (0..sequences.len())
        .map(|_| Vec::with_capacity(new_width))
        .collect();
    for recipe in &recipes {
        match recipe {
            SegRecipe::Empty { a, gapmap1, gapmap2 } => {
                let len1 = gapmap1.len();
                let len2 = gapmap2.len();
                for &i in group1 {
                    let s = &sequences[i];
                    for &c in gapmap1 { new_sequences[i].push(s[a + c]); }
                    let nl = new_sequences[i].len() + len2; new_sequences[i].resize(nl, b'-');
                }
                for &i in group2 {
                    let s = &sequences[i];
                    let nl = new_sequences[i].len() + len1; new_sequences[i].resize(nl, b'-');
                    for &c in gapmap2 { new_sequences[i].push(s[a + c]); }
                }
            }
            SegRecipe::Aligned { a, gapmap1, gapmap2, ops } => {
                for &i in group1 {
                    let s = &sequences[i];
                    let out = &mut new_sequences[i];
                    let mut c1 = 0usize;
                    for op in ops {
                        match op {
                            AlignOp::Match | AlignOp::Delete => { out.push(s[a + gapmap1[c1]]); c1 += 1; }
                            AlignOp::Insert => { out.push(b'-'); }
                        }
                    }
                }
                for &i in group2 {
                    let s = &sequences[i];
                    let out = &mut new_sequences[i];
                    let mut c2 = 0usize;
                    for op in ops {
                        match op {
                            AlignOp::Match | AlignOp::Insert => { out.push(s[a + gapmap2[c2]]); c2 += 1; }
                            AlignOp::Delete => { out.push(b'-'); }
                        }
                    }
                }
            }
        }
    }
    for (i, s) in new_sequences.iter_mut().enumerate() {
        if s.is_empty() && !group1.contains(&i) && !group2.contains(&i) {
            *s = sequences[i].clone();
        }
        if s.len() < new_width {
            s.resize(new_width, b'-');
        }
    }
    Some(RealignOut::Aligned(new_sequences, total_score, Some(total_impmatch)))
}

/// Build result sequences from an alignment on stripped profiles.
/// Maps alignment operations back to original column positions via kept1/kept2.
fn build_result_from_stripped(
    aln: &mafft_align::Alignment,
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    kept1: &[usize],
    kept2: &[usize],
    prof1: &Profile,
    prof2: &Profile,
) -> Option<(Vec<Vec<u8>>, f64)> {
    let consumed1 = aln.operations.iter()
        .filter(|op| matches!(op, AlignOp::Match | AlignOp::Delete)).count();
    let consumed2 = aln.operations.iter()
        .filter(|op| matches!(op, AlignOp::Match | AlignOp::Insert)).count();
    if consumed1 != prof1.length || consumed2 != prof2.length {
        return None;
    }

    // Row by row (see `append_aligned_rows`): each output row is written
    // sequentially while gathering from its own input row through the
    // kept-column map, instead of one byte into every row per column.
    let ncols = aln.operations.len();
    let mut new_sequences = vec![Vec::with_capacity(ncols); sequences.len()];
    for &i in group1 {
        let src = &sequences[i];
        let out = &mut new_sequences[i];
        let mut c1 = 0usize;
        for op in &aln.operations {
            match op {
                AlignOp::Match | AlignOp::Delete => { out.push(src[kept1[c1]]); c1 += 1; }
                AlignOp::Insert => out.push(b'-'),
            }
        }
    }
    for &i in group2 {
        let src = &sequences[i];
        let out = &mut new_sequences[i];
        let mut c2 = 0usize;
        for op in &aln.operations {
            match op {
                AlignOp::Match | AlignOp::Insert => { out.push(src[kept2[c2]]); c2 += 1; }
                AlignOp::Delete => out.push(b'-'),
            }
        }
    }
    Some((new_sequences, aln.score))
}

/// Appends one aligned segment to the rows of both groups.
///
/// `rows1[k]` is the (gap-stripped) segment of `group1[k]`, consumed by
/// `Match` and `Delete`; `rows2[k]` that of `group2[k]`, consumed by
/// `Match` and `Insert`; the other operation writes a gap. The op list is
/// turned into runs once, then every row is filled with slice copies and
/// gap fills, so each output row and each input row is streamed
/// sequentially. The previous column-major walk pushed one byte into
/// every row per column; with hundreds of rows that touches hundreds of
/// buffers per column and its speed depended on where the allocator had
/// placed them (the refinement rows of the same alignment are all the
/// same length). The bytes appended to each row, and their order, are
/// unchanged.
fn append_aligned_rows(
    ops: &[AlignOp],
    group1: &[usize],
    rows1: &[Vec<u8>],
    group2: &[usize],
    rows2: &[Vec<u8>],
    out: &mut [Vec<u8>],
) {
    // (op, run length), consecutive equal ops merged.
    let mut runs: Vec<(AlignOp, usize)> = Vec::new();
    for &op in ops {
        match runs.last_mut() {
            Some((last, n)) if *last == op => *n += 1,
            _ => runs.push((op, 1)),
        }
    }
    let ncols = ops.len();
    for (k, &idx) in group1.iter().enumerate() {
        let src = &rows1[k];
        let dst = &mut out[idx];
        dst.reserve(ncols);
        let mut i1 = 0usize;
        for &(op, n) in &runs {
            match op {
                AlignOp::Match | AlignOp::Delete => {
                    dst.extend_from_slice(&src[i1..i1 + n]);
                    i1 += n;
                }
                AlignOp::Insert => dst.resize(dst.len() + n, b'-'),
            }
        }
    }
    for (k, &idx) in group2.iter().enumerate() {
        let src = &rows2[k];
        let dst = &mut out[idx];
        dst.reserve(ncols);
        let mut i2 = 0usize;
        for &(op, n) in &runs {
            match op {
                AlignOp::Match | AlignOp::Insert => {
                    dst.extend_from_slice(&src[i2..i2 + n]);
                    i2 += n;
                }
                AlignOp::Delete => dst.resize(dst.len() + n, b'-'),
            }
        }
    }
}

fn group_all_gap_columns(group: &[usize], sequences: &[Vec<u8>], width: usize) -> Vec<bool> {
    // Match C's commongappick: only '-' counts as gap (not '.').
    let mut all_gap = vec![true; width];
    for &idx in group {
        for (col, &ch) in sequences[idx].iter().enumerate() {
            if ch != b'-' {
                all_gap[col] = false;
            }
        }
    }
    all_gap
}

/// Sum the impmatch (constraint-importance bonus) across the diagonal of
/// the current alignment. Mirrors C's `oimpmatchdouble = sum imp_match_out_sc(i,i)`
/// loop (tditeration.c:925) for the existing alignment's `impmtx`.
///
/// `eff1`, `eff2` are group-local sum-1-normalized weights matching
/// what `imp_match_init_strict` is called with in C (= `effarr1`/`effarr2`
/// after `fastconjuction_noname` per-cluster normalization).
fn compute_impmatch_diagonal(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    eff1: &[f64],
    eff2: &[f64],
    lh_table: &LocalHomologyTable,
) -> f64 {
    let width = sequences[group1[0]].len();
    if width == 0 { return 0.0; }
    let g1_seqs: Vec<&[u8]> = group1.iter().map(|&i| sequences[i].as_slice()).collect();
    let g2_seqs: Vec<&[u8]> = group2.iter().map(|&i| sequences[i].as_slice()).collect();
    // Only the diagonal is read, so build just that (same per-cell fmadd
    // sequence as the full matrix). `RS_IMPMTX_DUMP` traces every full
    // `build_imp_matrix` call, so keep the full build when it is set.
    let diag: Vec<f64> = if std::env::var_os("RS_IMPMTX_DUMP").is_some() {
        let imp = build_imp_matrix(
            lh_table,
            group1, group2,
            &g1_seqs, &g2_seqs,
            eff1, eff2,
            width, width,
            FASTATHRESHOLD_DEFAULT,
        );
        (0..width).map(|i| imp[i][i]).collect()
    } else {
        build_imp_diagonal(
            lh_table,
            group1, group2,
            &g1_seqs, &g2_seqs,
            eff1, eff2,
            width, width,
            FASTATHRESHOLD_DEFAULT,
        )
    };
    // C `tditeration.c:891`: `for(i=length-1; i>=0; i--) oimpmatchdouble += imp_match_out_scD(i,i);`
    // — sums BACKWARD. Match the iteration direction; FP addition is not
    // associative, and forward summation drifts by ~1 ULP per step, which
    // cascades into a flipped accept/reject at BB20004 iter=4 l=36 k=1.
    let mut total = 0.0f64;
    for &v in diag.iter().rev() {
        total += v;
    }
    total
}


fn compute_impmatch_diagonal_with_pos(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    all_pos: &[Vec<u32>],
    eff1: &[f64],
    eff2: &[f64],
    lh_table: &LocalHomologyTable,
) -> f64 {
    let width = sequences[group1[0]].len();
    if width == 0 { return 0.0; }
    if std::env::var_os("RS_IMPMTX_DUMP").is_some() || all_pos.is_empty() {
        return compute_impmatch_diagonal(group1, group2, sequences, eff1, eff2, lh_table);
    }
    let diag = mafft_align::build_imp_diagonal_with_pos(
        lh_table, group1, group2, all_pos, eff1, eff2, width, width, FASTATHRESHOLD_DEFAULT,
    );
    let mut total = 0.0f64;
    for &v in diag.iter().rev() {
        total += v;
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn compute_split_score_fast(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    pre_encoded: Option<&[Vec<u8>]>,
    int_score: Option<&IntScoreCtx>,
    w1n: &[f64],
    w2n: &[f64],
    scoring: &ScoringContext,
) -> f64 {
    if let Some(sc) = int_score {
        let mut total = 0.0f64;
        if let Some(enc) = pre_encoded {
            for (i_local, &i) in group1.iter().enumerate() {
                let wi = w1n[i_local];
                let s1 = &enc[i];
                for (j_local, &j) in group2.iter().enumerate() {
                    let s = mafft_align::batch::pair_score_i32(
                        s1, &enc[j], &sc.mtx, sc.stride, sc.penalty, sc.gapcode,
                    ) as f64;
                    total = fmadd(s * wi, w2n[j_local], total);
                }
            }
        } else {
            let e1: Vec<Vec<u8>> = group1.iter().map(|&i| sc.encode_seq(&sequences[i])).collect();
            let e2: Vec<Vec<u8>> = group2.iter().map(|&j| sc.encode_seq(&sequences[j])).collect();
            for (i_local, s1) in e1.iter().enumerate() {
                let wi = w1n[i_local];
                for (j_local, s2) in e2.iter().enumerate() {
                    let s = mafft_align::batch::pair_score_i32(
                        s1, s2, &sc.mtx, sc.stride, sc.penalty, sc.gapcode,
                    ) as f64;
                    total = fmadd(s * wi, w2n[j_local], total);
                }
            }
        }
        return total;
    }
    let mut total = 0.0f64;
    for (i_local, &i) in group1.iter().enumerate() {
        let wi = w1n[i_local];
        for (j_local, &j) in group2.iter().enumerate() {
            let s_wi = pairwise_score(&sequences[i], &sequences[j], scoring) * wi;
            total = fmadd(s_wi, w2n[j_local], total);
        }
    }
    total
}

fn compute_split_score(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    weights: &[f64],
    scoring: &ScoringContext,
    min_weight: f64,
) -> f64 {
    // Port of C's intergroup_score flow: weights are per-group normalized
    // by fastconjuction_noname (tddis.c line 548) before being passed.
    // Apply the same normalization here: each group's weights sum to 1.0.
    // `min_weight` is C's `minimumweight` (default 0.00001, overridable
    // via `--minimumweight`).
    let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(min_weight)).collect();
    let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(min_weight)).collect();
    let s1: f64 = w1.iter().sum();
    let s2: f64 = w2.iter().sum();
    let w1n: Vec<f64> = if s1 > 0.0 { w1.iter().map(|w| w / s1).collect() } else { vec![1.0; group1.len()] };
    let w2n: Vec<f64> = if s2 > 0.0 { w2.iter().map(|w| w / s2).collect() } else { vec![1.0; group2.len()] };

    // Sequential sum to match C's deterministic accumulation order.
    // par_iter gives non-deterministic summation order, which causes
    // small FP divergence that cascades into accept/reject decisions.
    //
    // FMA: clang at -O3 with FP_CONTRACT=on lowers
    //   total += score * wi * wj
    // to one plain mul (score * wi) plus one fma (acc += (score*wi)*wj),
    // i.e. 2 roundings. Plain Rust `*` and `+=` give 3 roundings, and
    // the resulting sub-ULP per-pair drift accumulates over (clus1 *
    // clus2) pairs into a multi-unit mscore drift that flips
    // accept/reject decisions late in iterative refinement (BB30028
    // L-INS-i iter=3 l=5 k=1 fingerprint).
    let mut total = 0.0f64;
    for (i_local, &i) in group1.iter().enumerate() {
        let wi = w1n[i_local];
        for (j_local, &j) in group2.iter().enumerate() {
            let wj = w2n[j_local];
            let s_wi = pairwise_score(&sequences[i], &sequences[j], scoring) * wi;
            total = fmadd(s_wi, wj, total);
        }
    }
    total
}

/// Branchless pairwise scoring for auto-vectorization.
///
/// The gap check is converted to a mask multiply: if either residue is '-',
/// the score contribution is 0. This eliminates branches that prevent SIMD.
#[inline]
fn pairwise_score(seq1: &[u8], seq2: &[u8], scoring: &ScoringContext) -> f64 {
    let map = &scoring.amino_map;
    let mtx = &scoring.consweight_matrix;
    let mtx_size = mtx.len();

    // Port of C's intergroup_score (mltaln9.c lines 404-475):
    // - Gap-gap positions: skipped (continue).
    // - Match positions: add amino_dis[c1][c2].
    // - Gap in seq1: add `penalty` (gap open), then consume all consecutive
    //   '-' in seq1. Same for seq2.
    // - amino_dis_consweight_multi[gap][*] = 0, so gap-region positions
    //   contribute only the single gap-open penalty per gap run.
    //
    // A previous attempt to rewrite this as a per-cell branchless state
    // machine (2026-05-18) failed because C's `while (seq1[k] == '-')`
    // consume loop crosses both-gap positions (it only looks at seq1),
    // while a naive per-cell rule that resets state on both-gap would
    // re-charge penalty when an A-gap-run is interrupted by a both-gap
    // column. The minimum branchless formulation that matches C exactly
    // is a 3-state machine (Neutral / AGapRun / BGapRun) — still has
    // branches, no clean SIMD path. Keeping the C-style structure.
    let penalty = scoring.gap.open as f64;
    let len = seq1.len().min(seq2.len());
    let mut score = 0.0f64;
    let mut k = 0;
    while k < len {
        let a = seq1[k];
        let b = seq2[k];
        if a == b'-' && b == b'-' {
            k += 1;
            continue;
        }
        if a == b'-' {
            score += penalty;
            // Consume all consecutive gaps in seq1 (C's while-loop at line 448).
            k += 1;
            while k < len && seq1[k] == b'-' {
                k += 1;
            }
            continue;
        }
        if b == b'-' {
            score += penalty;
            k += 1;
            while k < len && seq2[k] == b'-' {
                k += 1;
            }
            continue;
        }
        let i = map[a as usize] as usize;
        let j = map[b as usize] as usize;
        if i < mtx_size && j < mtx_size {
            score += mtx[i][j];
        }
        k += 1;
    }
    score
}

/// Find anchor column positions for segmenting a multiple alignment, mirroring
/// C `searchAnchors` (`mltaln9.c:11318`).
///
/// For each column, computes the average pairwise substitution score. Slides a
/// window of `div_win_size` (=20) columns; where the windowed sum exceeds
/// `div_threshold_pct/100 * 600 * div_win_size` (=7800 by default), marks an
/// anchor region. Returns the centers of those regions, framed by `[0, len]`
/// so consecutive entries define the segment boundaries dvtditr.c:1085 uses.
fn search_anchors_aa(
    sequences: &[Vec<u8>],
    matrix: &[Vec<i32>],
    amino_map: &[u8; 256],
    div_win_size: usize,
    div_threshold_pct: i32,
) -> Vec<usize> {
    const SEGMENTSIZE: usize = 150;

    let nseq = sequences.len();
    let len = sequences.first().map_or(0, |s| s.len());
    if nseq < 2 || len < div_win_size + 2 {
        return vec![0, len];
    }
    let threshold = (div_threshold_pct as f64 / 100.0) * 600.0 * div_win_size as f64;
    let n_pairs = (nseq * (nseq - 1) / 2) as f64;
    let mtx_size = matrix.len();

    // Per-column average pairwise substitution score (stra[i] in C).
    let mut stra = vec![0.0f64; len];
    for i in 0..len {
        let mut sum = 0.0f64;
        for k in 0..(nseq - 1) {
            let ki = amino_map[sequences[k][i] as usize] as usize;
            for j in (k + 1)..nseq {
                let ji = amino_map[sequences[j][i] as usize] as usize;
                if ki < mtx_size && ji < mtx_size {
                    sum += matrix[ki][ji] as f64;
                }
            }
        }
        stra[i] = sum / n_pairs;
    }

    let mut centers: Vec<usize> = Vec::new();
    let mut score: f64 = stra[..div_win_size].iter().sum();
    let mut status = false;
    let mut start_i: usize = 0;
    let mut length: usize = 0;

    // C loops `for( i=1; i<len-divWinSize; i++ )` and then flushes a still-open
    // region with `seg->end = i` (`mltaln9.c:11359`), where `i` is the loop's
    // EXIT value `len - divWinSize` — one past the last iterated column, not
    // the last iterated column itself. Using the last iterated `i` shifted
    // the trailing anchor left by one whenever `start + len` is even
    // (mtb_cds first 8 seqs, `--retree 2 --maxiterate 1000`: C 1412, we 1411).
    for i in 1..(len - div_win_size) {
        score = score - stra[i - 1] + stra[i + div_win_size - 1];
        if score > threshold {
            if !status {
                status = true;
                start_i = i;
                length = 0;
            }
            length += 1;
        }
        if score <= threshold || length > SEGMENTSIZE {
            if status {
                let end_i = i;
                let center = (start_i + end_i + div_win_size) / 2;
                centers.push(center);
                length = 0;
                status = false;
            }
        }
    }
    if status {
        let end_i = len - div_win_size;
        let center = (start_i + end_i + div_win_size) / 2;
        centers.push(center);
    }

    let mut anchors: Vec<usize> = Vec::with_capacity(centers.len() + 2);
    anchors.push(0);
    anchors.extend(centers.into_iter().filter(|&c| c < len));
    anchors.push(len);
    anchors.dedup();
    anchors
}

/// Iteratively refine a multiple alignment, mirroring C MAFFT's FFT-NS-i
/// behaviour: split the alignment at high-conservation anchors and run
/// `iterative_refine` on each column-slice independently, then re-concatenate.
///
/// Mirrors the segmented loop in `dvtditr.c:1085` driven by `searchAnchors`.
/// BESTFIRST refinement strategy — port of C MAFFT's
/// `parallelizationstrategy = BESTFIRST` (`tditeration.c:595-619`).
///
/// Where BAATARI2 (the default in both C and rust) walks each branch
/// sequentially in topology order and accepts improvements immediately,
/// BESTFIRST evaluates all branches against the **same baseline**
/// alignment per iteration, picks the one with the largest gain, applies
/// it, and repeats. The result is deterministic (verified C's BESTFIRST
/// gives byte-identical output across `--thread 1`, `--thread 4`, and
/// `--thread 8`) — multi-threading in C only parallelises the per-branch
/// evaluation, never reorders the global pick.
///
/// Terminates when no branch yields positive gain (converged) or
/// `max_iterations` is reached.
pub fn bestfirst_refine(
    alignment: &mut MultipleAlignment,
    topology: &Topology,
    scoring: &ScoringContext,
    params: &RefinementParams,
    constraints: Option<&LocalHomologyTable>,
) -> usize {
    let nseq = alignment.nseq();
    // `nseq == 2` is refined too — see `iterative_refine` (C `dvtditr.c:704-708`).
    if nseq < 2 || topology.steps.is_empty() {
        return 0;
    }

    let branch_weights = BranchWeights::new(topology);
    let global_weights = mafft_tree::sequence_weights(topology);
    let use_global_weights = std::env::var("RUST_MAFFT_GLOBAL_WEIGHTS").is_ok();
    // Same C-mirroring zero-out as `iterative_refine` (dvtditr without -g).
    let mut gap = GapModel::new(scoring.gap.open as f64, 0.0)
        .with_legacy_gap_cost(params.legacy_gap_cost);
    if let Some(s) = params.shift {
        gap = gap.with_shift(s);
    }

    let nsteps = topology.steps.len();
    let branch_map = build_branch_map(topology, nseq);

    let mut iterations = 0usize;
    for _iter in 0..params.max_iterations {
        iterations += 1;
        // Snapshot baseline — every branch evaluates against this, NOT
        // against an updated mastercopy. That's the BESTFIRST signature
        // vs BAATARI2's eager-accept loop.
        let baseline_seqs = alignment.sequences.clone();

        // For each branch: compute baseline old_score, run realign, compute
        // new_score, record (branch_id, gain, new_seqs) if gain > 0.
        let mut best: Option<(f64, Vec<Vec<u8>>)> = None;
        for step_idx in 0..nsteps {
            for (_side, group1, group2) in &branch_map[step_idx] {
                let weights = if use_global_weights {
                    global_weights.clone()
                } else {
                    branch_weights.weights_for_branch(topology, step_idx, *_side)
                };
                let w1: Vec<f64> = group1.iter().map(|&i| weights[i].max(params.minimum_weight)).collect();
                let w2: Vec<f64> = group2.iter().map(|&i| weights[i].max(params.minimum_weight)).collect();
                let s1w: f64 = w1.iter().sum();
                let s2w: f64 = w2.iter().sum();
                let w1n: Vec<f64> = if s1w > 0.0 { w1.iter().map(|w| w / s1w).collect() } else { vec![1.0; group1.len()] };
                let w2n: Vec<f64> = if s2w > 0.0 { w2.iter().map(|w| w / s2w).collect() } else { vec![1.0; group2.len()] };

                let old_sub = compute_split_score(
                    group1, group2, &baseline_seqs, &weights, scoring,
                    params.minimum_weight,
                );
                let old_imp = if let Some(lh) = constraints {
                    compute_impmatch_diagonal(
                        group1, group2, &baseline_seqs, &w1n, &w2n, lh,
                    )
                } else { 0.0 };
                let old_score = old_sub + old_imp;

                let mm_distarr: Option<Vec<f64>> = if params.unalign_level > 0.0 {
                    Some(branch_weights.dist_from_a_branch(topology, step_idx, *_side))
                } else {
                    None
                };
                let mm_input = mm_distarr.as_ref().map(|d| MultiMtxInput {
                    distarr: d,
                    unalign_level: params.unalign_level,
                });

                if let Some(RealignOut::Aligned(new_seqs, _, dp_impmatch)) = realign_all(
                    group1, group2, &baseline_seqs, &weights, scoring, &gap,
                    constraints, params.use_fft, mm_input.as_ref(),
                    params.minimum_weight, None,
                ) {
                    // C `tditeration.c:2185`: `identity = !strcmp(localcopy[s1], mastercopy[s1])`
                    // ANDed with the s2 comparison. When identical, `tscore = mscore`
                    // and gain = 0 — never accepted by `gain > 0` test. Skip the score
                    // recompute (matches C's branch and avoids FP drift around zero).
                    let s1 = group1[0];
                    let s2 = group2[0];
                    let changed = baseline_seqs[s1] != new_seqs[s1]
                        || baseline_seqs[s2] != new_seqs[s2];
                    if !changed {
                        continue;
                    }
                    let new_sub = compute_split_score(
                        group1, group2, &new_seqs, &weights, scoring,
                        params.minimum_weight,
                    );
                    let new_imp = if let Some(lh) = constraints {
                        dp_impmatch.unwrap_or_else(|| compute_impmatch_diagonal(
                            group1, group2, &new_seqs, &w1n, &w2n, lh,
                        ))
                    } else { 0.0 };
                    let new_score = new_sub + new_imp;
                    let gain = new_score - old_score;
                    if gain > 0.0 {
                        match &best {
                            None => best = Some((gain, new_seqs)),
                            Some((bg, _)) if gain > *bg => best = Some((gain, new_seqs)),
                            _ => {}
                        }
                    }
                }
            }
        }

        match best {
            Some((_gain, new_seqs)) => {
                alignment.sequences = new_seqs;
            }
            None => break, // converged: no branch improves
        }
    }
    iterations
}

/// `intergroup_score` clone that mirrors C's
/// `mltaln9.c::intergroup_score` (lines 404-477) FP-order EXACTLY:
/// the C code precomputes `efficient = eff1[i] * eff2[j]` THEN does
/// `*value += tmpscore * efficient` (one mul outside, then one fma).
/// This differs from `compute_split_score` which inlines as
/// `(tmpscore * wi) * wj + total` (a different product order).
///
/// The two formulations are mathematically equivalent but FP-different;
/// the difference is below the tie-break threshold for the
/// tree-dependent refinement (`iterative_refine` matches C byte-exactly
/// with `compute_split_score`), but for `dooneiteration`'s pure
/// leave-one-out splits the per-pair sub-ULP drift cumulates across
/// 36*2 iterations and flips two accept decisions on the 36-seq sample
/// (rust width 715 vs C 713 with `compute_split_score`).
///
/// Weights are normalised per-group exactly like
/// `fastconjuction_noname` (`tddis.c:548`) with `mineff = 0.0`.
fn intergroup_score_c_order(
    group1: &[usize],
    group2: &[usize],
    sequences: &[Vec<u8>],
    weights: &[f64],
    scoring: &ScoringContext,
) -> f64 {
    let w1: Vec<f64> = group1.iter().map(|&i| weights[i]).collect();
    let w2: Vec<f64> = group2.iter().map(|&i| weights[i]).collect();
    let s1: f64 = w1.iter().sum();
    let s2: f64 = w2.iter().sum();
    let w1n: Vec<f64> = if s1 > 0.0 { w1.iter().map(|w| w / s1).collect() } else { vec![1.0; group1.len()] };
    let w2n: Vec<f64> = if s2 > 0.0 { w2.iter().map(|w| w / s2).collect() } else { vec![1.0; group2.len()] };

    let mut total = 0.0f64;
    for (i_local, &i) in group1.iter().enumerate() {
        let wi = w1n[i_local];
        for (j_local, &j) in group2.iter().enumerate() {
            let wj = w2n[j_local];
            // C `mltaln9.c:426`: `efficient = eff1[i] * eff2[j]`
            // (one rounding), then `mltaln9.c:466`:
            // `*value += (double)tmpscore * (double)efficient`
            // (one fma under arm64 clang, two roundings under baseline
            // x86-64 gcc — `fmadd` follows the `mafft_types::fp` policy).
            let efficient = wi * wj;
            let tmpscore = pairwise_score(&sequences[i], &sequences[j], scoring);
            total = fmadd(tmpscore, efficient, total);
        }
    }
    total
}

/// `--oneiteration` "one-vs-others" refinement — port of
/// `disttbfast.c::dooneiteration` (lines 2217-2538). Runs AFTER
/// the progressive merge but BEFORE the regular tree-dependent
/// refinement (`iterative_refine` / `segmented_iterative_refine`).
///
/// Only triggered from the disttbfast-path modes (FFT-NS-2 and
/// FFT-NS-i); L/G/E-INS-i pipelines do not call this function in C
/// because they go through `pairlocalalign → tbfast → dvtditr`
/// and `scripts/mafft:2673` passes `-r` only to `disttbfast`.
///
/// ## Algorithm
///
/// `ITERATIVECYCLE = 2` (disttbfast.c:11) full passes over the
/// alignment. Each pass walks every sequence index `l in 0..nseq`
/// in order; for each `l` we treat the singleton `{l}` as group 1
/// and all other sequences as group 2, then attempt a fresh
/// realignment of that split. We compute the C
/// `intergroup_score` (substitution score between groups, no
/// constraints) before AND after the realign and KEEP the new
/// alignment iff the new score is at least as good as the
/// baseline (C's `if( nscore < oscore )` revert at
/// `disttbfast.c:2457`).
///
/// Constraints are NOT used (disttbfast path never sees
/// `constraint != 0`); `gap.extend = 0.0` matches the fact that
/// `dvtditr` is not invoked here — the gap-extension penalty
/// `--exp` is only baked into the progressive DP via disttbfast's
/// `-g $gexp`, not into this refinement step (`scripts/mafft`
/// only passes `-r ` for oneiteration, never `-g`).
///
/// `min_weight = 0.0` (matches C `fastconjuction_noname` call at
/// `disttbfast.c:2321-2322` with `mineff = 0.0`).
pub fn one_vs_others_refine(
    alignment: &mut MultipleAlignment,
    topology: &Topology,
    scoring: &ScoringContext,
    params: &RefinementParams,
) {
    let nseq = alignment.nseq();
    if nseq <= 2 {
        return;
    }

    // C `disttbfast.c:11` `#define ITERATIVECYCLE 2`. Each cycle
    // walks every sequence index once.
    const ITERATIVE_CYCLE: usize = 2;

    let weights = mafft_tree::sequence_weights(topology);
    // `gap.extend = 0.0`: disttbfast itself does pass `-g $gexp`
    // for progressive, but `dooneiteration` calls `Falign`/`A__align`
    // with the in-process `penalty_ex` global, which `scripts/mafft`
    // does not reset before invoking `disttbfast -r`. The progressive
    // step left it at the user's `-g` value, so we mirror by reading
    // `scoring.gap.extend` (NOT zeroing). Keep the legacy/shift
    // pieces from `params` so `--allowshift` interactions are
    // forwarded correctly.
    let mut gap = GapModel::new(scoring.gap.open as f64, scoring.gap.extend as f64)
        .with_legacy_gap_cost(params.legacy_gap_cost);
    if let Some(s) = params.shift {
        gap = gap.with_shift(s);
    }

    let total_iters = nseq * ITERATIVE_CYCLE;
    for ll in 0..total_iters {
        let l = ll % nseq;
        // group1 = singleton {l}, group2 = the rest, preserving
        // sequence order (matches C's loop at disttbfast.c:2298-2300:
        // `for( i=0,j=0; i<njob; i++ ) if( i != l ) localmem[1][j++] = i;`).
        let group1 = vec![l];
        let group2: Vec<usize> = (0..nseq).filter(|&i| i != l).collect();

        // Baseline `intergroup_score` BEFORE commongappick. C also
        // commongappicks the groups before the realign DP, but
        // intergroup_score skips gap-gap columns anyway so the
        // baseline value is invariant to that stripping. No
        // constraints (disttbfast path), so impmatch = 0.
        let oscore = intergroup_score_c_order(
            &group1, &group2, &alignment.sequences, &weights, scoring,
        );


        // Mirror C `dooneiteration` exactly: per-group commongappick
        // FIRST, THEN call progressive-Falign on the stripped data.
        // For singleton group1, commongappick strips every column
        // where seq[l] is a gap → result is the gap-free singleton.
        // For group2, strips columns where ALL N-1 seqs are gap.
        let width = alignment.sequences[0].len();
        let g1_gap_cols: Vec<bool> = (0..width)
            .map(|c| group1.iter().all(|&i| alignment.sequences[i][c] == b'-'))
            .collect();
        let g2_gap_cols: Vec<bool> = (0..width)
            .map(|c| group2.iter().all(|&i| alignment.sequences[i][c] == b'-'))
            .collect();
        // Build a transient "candidate" workspace where each group has
        // its common-gap columns removed. For sequences NOT in either
        // group we keep raw bytes (they're irrelevant to the merge).
        let mut candidate: Vec<Vec<u8>> = alignment.sequences.iter()
            .map(|s| s.clone()).collect();
        for &i in &group1 {
            let stripped: Vec<u8> = (0..width)
                .filter(|&c| !g1_gap_cols[c])
                .map(|c| alignment.sequences[i][c])
                .collect();
            candidate[i] = stripped;
        }
        for &i in &group2 {
            let stripped: Vec<u8> = (0..width)
                .filter(|&c| !g2_gap_cols[c])
                .map(|c| alignment.sequences[i][c])
                .collect();
            candidate[i] = stripped;
        }
        // Now merge the two stripped groups via the progressive
        // Falign-equivalent (kobetsubunkatsu=0). After this call,
        // candidate[i] for i ∈ group1 ∪ group2 holds the new
        // alignment row; other indices keep their pre-strip data
        // (and we never read them again before discarding).
        let _ = crate::progressive::merge_two_groups_progressive(
            &group1, &group2, &mut candidate, &weights, scoring, &gap,
            params.use_fft,
            // C `disttbfast` is invoked with `-O` ($termgapopt) for
            // FFT-NS-2/i, meaning `outgap = 0` (terminal gaps NOT
            // penalised). Matches the progressive merge call site
            // in `engine.rs` which passes `penalize_term_gaps=false`
            // for non-G-INS-i / non-parttree modes.
            false,
        );

        let nscore = intergroup_score_c_order(
            &group1, &group2, &candidate, &weights, scoring,
        );
        // C `disttbfast.c:2457`: if( nscore < oscore ) revert.
        // Equivalent to accept-when-nscore-≥-oscore.
        if nscore >= oscore {
            alignment.sequences = candidate;
        }
    }
}

/// Falls back to whole-alignment refinement when no anchors are found.
///
/// `constraints` is intentionally not sliced — C's segmented path uses
/// `kobetsubunkatsu=1` which goes single-segment whenever `constraint != 0`,
/// so this function is only called from non-constraint modes (FFT-NS-i).
pub fn segmented_iterative_refine(
    alignment: &mut MultipleAlignment,
    topology: &Topology,
    scoring: &ScoringContext,
    params: &RefinementParams,
    constraints: Option<&LocalHomologyTable>,
) -> usize {
    let nseq = alignment.nseq();
    // `nseq == 2` is refined too — see `iterative_refine` (C `dvtditr.c:704-708`).
    if nseq < 2 || topology.steps.is_empty() {
        return 0;
    }

    let anchors = search_anchors_aa(
        &alignment.sequences,
        &scoring.substitution_matrix,
        &scoring.amino_map,
        20, 65,
    );
    if anchors.len() <= 2 {
        // No anchors found → behave like single-segment refinement.
        if refine_stats_enabled() {
            eprintln!("refine-segments: anchors={} segments=1 (unsegmented)", anchors.len());
        }
        return iterative_refine(alignment, topology, scoring, params, constraints);
    }
    if refine_stats_enabled() {
        eprintln!(
            "refine-segments: anchors={} segments={} len={}",
            anchors.len(),
            anchors.windows(2).filter(|w| w[0] < w[1]).count(),
            alignment.sequences.first().map_or(0, |s| s.len()),
        );
    }

    // Segments are refined independently of each other (each starts from
    // its own slice of the input alignment), so they run on the pool; the
    // results land in per-segment slots and are concatenated in order.
    use rayon::prelude::*;
    let windows: Vec<(usize, usize)> = anchors.windows(2)
        .map(|w| (w[0], w[1]))
        .filter(|&(start, end)| start < end)
        .collect();
    let refine_segment = |&(start, end): &(usize, usize)| {
        let seg_seqs: Vec<Vec<u8>> = alignment.sequences.iter()
            .map(|s| s[start..end].to_vec())
            .collect();
        let mut seg_msa = MultipleAlignment {
            sequences: seg_seqs,
            names: alignment.names.clone(),
            score: 0.0,
            step_trace: Vec::new(),
            guide_tree: None,
            compact_guide_tree: None,
            first_pass_sequences: None, distance_matrix: None,
        };
        let (iters, report) =
            iterative_refine_reported(&mut seg_msa, topology, scoring, params, constraints);
        (seg_msa.sequences, iters, report)
    };
    let segments: Vec<(Vec<Vec<u8>>, usize, Option<String>)> = if speculation_width() > 1 {
        windows.par_iter().map(refine_segment).collect()
    } else {
        windows.iter().map(refine_segment).collect()
    };

    let mut total_iters = 0usize;
    let mut concat: Vec<Vec<u8>> = vec![Vec::new(); nseq];
    for (seg_seqs, iters, report) in segments {
        if let Some(line) = report {
            eprintln!("{line}");
        }
        total_iters += iters;
        for (i, seq) in seg_seqs.iter().enumerate() {
            concat[i].extend_from_slice(seq);
        }
    }

    alignment.sequences = concat;
    total_iters
}

#[cfg(test)]
mod tests {
    use super::*;
    use mafft_tree::{DistanceMatrix, upgma};
    use mafft_scoring::build_context;
    use mafft_types::{ScoringModel, SeqType};
    use crate::progressive::progressive_align;

    /// Helper: build a 6-sequence UPGMA topology for branch-enumeration tests.
    fn make_6seq_topology() -> (Topology, usize) {
        let nseq = 6;
        let mut dm = DistanceMatrix::new(nseq);
        for i in 0..nseq {
            for j in (i + 1)..nseq {
                dm.set(i, j, (j - i) as f64 * 0.1);
            }
        }
        (upgma(&dm), nseq)
    }

    /// Guard: `search_anchors_aa` closes a region that is still open when
    /// the sliding-window loop ends with `end = len - divWinSize` — the
    /// loop's exit value of `i` in C `searchAnchors` (`mltaln9.c`) — not
    /// with the last iterated column.
    ///
    /// Fully conserved 2-row alignment, every column scores 1000, so every
    /// window (20 * 1000) clears the 7800 threshold. Region 1 opens at
    /// `i = 1` and is closed by `length > SEGMENTSIZE` at `i = 151`
    /// (center `(1 + 151 + 20) / 2 = 86`); region 2 opens at 152 and is
    /// still open when the loop stops after `i = 179`. C flushes it with
    /// `end = 180` → center `(152 + 180 + 20) / 2 = 176`. Using `end = 179`
    /// gives 175, which is what shifted the last refinement segment of
    /// `mtb_cds_first8` one column left (C 1412 vs 1411).
    #[test]
    fn search_anchors_trailing_flush_uses_loop_exit_index() {
        let len = 200;
        let seqs = vec![vec![b'a'; len], vec![b'a'; len]];
        let matrix = vec![vec![1000i32]];
        let mut amino_map = [255u8; 256];
        amino_map[b'a' as usize] = 0;
        let anchors = search_anchors_aa(&seqs, &matrix, &amino_map, 20, 65);
        assert_eq!(anchors, vec![0, 86, 176, len]);
    }

    // ---------------------------------------------------------------
    // Regression guards for the iterative-refinement fixes.
    // Each test targets one specific behavior ported from C's
    // TreeDependentIteration() in tditeration.c. If any of these
    // are accidentally reverted, at least one test will fail.
    // ---------------------------------------------------------------

    /// Guard: branch count = (nseq-1)*2 - 1, matching C's nbranch formula.
    ///
    /// C computes `nbranch = (njob-1) * 2 - 1` (tditeration.c line 1458).
    /// The root step contributes only 1 branch (side 1), all others contribute
    /// 2 (sides 0 and 1). Reverting the root-step skip would produce
    /// (nseq-1)*2 branches instead.
    #[test]
    fn branch_count_matches_c_formula() {
        let (topo, nseq) = make_6seq_topology();
        let branch_map = build_branch_map(&topo, nseq);
        let total: usize = branch_map.iter().map(|sides| sides.len()).sum();
        let expected = (nseq - 1) * 2 - 1;
        assert_eq!(total, expected,
            "branch count should be (nseq-1)*2-1 = {expected}, got {total}");
    }

    /// Guard: root step has exactly 1 branch (side 1 only).
    ///
    /// C forces `k = 1` at the root step (tditeration.c line 1667:
    /// `if( l == locnjob-2 ) k = 1`), skipping side 0 because at the
    /// root left-vs-complement and right-vs-complement are identical
    /// splits. Reverting would give the root step 2 branches.
    #[test]
    fn root_step_has_single_branch() {
        let (topo, nseq) = make_6seq_topology();
        let branch_map = build_branch_map(&topo, nseq);
        let root_branches = branch_map.last().unwrap();
        assert_eq!(root_branches.len(), 1,
            "root step should have 1 branch (side 1 only), got {}", root_branches.len());
        assert_eq!(root_branches[0].0, 1, "root branch should be side 1");
    }

    /// Guard: non-root steps each have exactly 2 branches (sides 0 and 1).
    #[test]
    fn non_root_steps_have_two_branches() {
        let (topo, nseq) = make_6seq_topology();
        let branch_map = build_branch_map(&topo, nseq);
        for (step_idx, sides) in branch_map.iter().enumerate() {
            if step_idx < branch_map.len() - 1 {
                assert_eq!(sides.len(), 2,
                    "non-root step {step_idx} should have 2 branches, got {}", sides.len());
            }
        }
    }

    /// Guard: default cut is 0.0 (accept only strict improvements).
    ///
    /// C's dvtditr.c sets `cut = 0.0` (line 71). The acceptance test is
    /// `tscore > mscore - cut/100*mscore`, so with cut=0 only strictly
    /// improving moves are accepted. Reverting to a nonzero cut would
    /// accept non-improving moves.
    #[test]
    fn default_cut_is_zero() {
        let params = RefinementParams::default();
        assert_eq!(params.cut, 0.0,
            "default cut must be 0.0 (strict improvement only), matching C's dvtditr.c");
    }

    /// Guard: even iterations traverse steps forward, odd iterations reverse.
    ///
    /// C alternates direction (tditeration.c lines 1641-1648):
    ///   even → lin=0, ldf=+1 (forward)
    ///   odd  → lin=locnjob-2, ldf=-1 (reverse)
    /// This test verifies the first branch processed differs between
    /// iteration 0 (forward) and iteration 1 (reverse).
    #[test]
    fn alternating_direction_between_iterations() {
        let (topo, _) = make_6seq_topology();
        let nsteps = topo.steps.len();

        let forward: Vec<usize> = (0..nsteps).collect();
        let reverse: Vec<usize> = (0..nsteps).rev().collect();
        assert_eq!(step_order(0, nsteps, false), forward, "even cycle walks forward");
        assert_eq!(step_order(1, nsteps, false), reverse, "odd cycle walks in reverse");
        assert_eq!(step_order(2, nsteps, false), forward);
        assert_eq!(step_order(3, nsteps, false), reverse);
        // They must differ (nsteps > 1 for any nseq > 2)
        assert_ne!(forward, reverse,
            "forward and reverse step orders must differ for alternation");
    }

    /// Guard: C's `athread` (selected by `nthread > 0`) never reverses.
    ///
    /// The worker takes `branchtable[jobpos]` for `jobpos = 0 .. nbranch`
    /// (`tditeration.c:728-730`) and `branchtable` is only shuffled when
    /// `randomseed != 0` (`:522`; the script's default is 0), so every
    /// cycle walks the steps in ascending order. Reversing the odd cycles
    /// as the single-threaded loop does moved one gap column in one
    /// sequence of `mtb_cds_120x1400.fa` under `--thread 1`.
    #[test]
    fn athread_never_reverses_the_walk() {
        let (topo, _) = make_6seq_topology();
        let nsteps = topo.steps.len();
        let forward: Vec<usize> = (0..nsteps).collect();
        for iter in 0..5 {
            assert_eq!(step_order(iter, nsteps, true), forward,
                "athread cycle {iter} must walk forward");
        }
    }

    /// Guard: oscillation detection terminates refinement early.
    ///
    /// C checks per-branch score history (tditeration.c lines 2343-2371)
    /// and stops if a branch's score at iteration N matches the score
    /// from iteration N-2. We verify that iterative_refine returns in
    /// fewer than max_iterations when running on inputs that converge
    /// quickly (which will produce identical scores across iterations).
    #[test]
    fn refinement_terminates_not_at_max_iterations() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        // Three nearly-identical sequences: refinement should converge fast,
        // well before hitting 100 iterations.
        let seqs = vec![
            b"ACDEFGHIK".to_vec(),
            b"ACDEFGHIK".to_vec(),
            b"ACDEFGHIK".to_vec(),
        ];
        let names = vec!["s1".into(), "s2".into(), "s3".into()];

        let mut dm = DistanceMatrix::new(3);
        dm.set(0, 1, 0.001);
        dm.set(0, 2, 0.001);
        dm.set(1, 2, 0.001);
        let topo = upgma(&dm);

        let mut msa = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        let params = RefinementParams {
            max_iterations: 100,
            ..Default::default()
        };

        let iters = iterative_refine(&mut msa, &topo, &scoring, &params, None);
        // Identical sequences must converge immediately — either via the
        // identity check or via the convergence counter (nseq * 2 = 6).
        assert!(iters < 100,
            "expected early termination (convergence/oscillation), got {iters} iterations");
        assert!(iters <= 2,
            "identical sequences should converge in 1-2 iterations, got {iters}");
    }

    // ---------------------------------------------------------------
    // Original functional tests (preserved).
    // ---------------------------------------------------------------

    #[test]
    fn refinement_converges() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![
            b"ACDEFGHIK".to_vec(),
            b"ACDEFHIK".to_vec(),
            b"ACDHIK".to_vec(),
        ];
        let names = vec!["s1".into(), "s2".into(), "s3".into()];

        let mut dm = DistanceMatrix::new(3);
        dm.set(0, 1, 0.1);
        dm.set(0, 2, 0.3);
        dm.set(1, 2, 0.2);
        let topo = upgma(&dm);

        let mut msa = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        let params = RefinementParams {
            max_iterations: 10,
            ..Default::default()
        };

        let iters = iterative_refine(&mut msa, &topo, &scoring, &params, None);
        assert!(iters <= 10);

        let width = msa.width();
        for seq in &msa.sequences {
            assert_eq!(seq.len(), width);
        }

        let ungapped: Vec<Vec<u8>> = msa.sequences.iter()
            .map(|s| s.iter().filter(|&&c| c != b'-').cloned().collect())
            .collect();
        assert_eq!(ungapped[0], b"ACDEFGHIK");
        assert_eq!(ungapped[1], b"ACDEFHIK");
        assert_eq!(ungapped[2], b"ACDHIK");
    }

    #[test]
    fn refinement_preserves_width_consistency() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![
            b"ACDEFGHIKLMNP".to_vec(),
            b"ACDEFHIKLMNP".to_vec(),
            b"ACDEHIKLMNP".to_vec(),
            b"ACDHIKLMNP".to_vec(),
        ];
        let names: Vec<mafft_types::SeqName> = (0..4).map(|i| format!("s{i}").into()).collect();

        let mut dm = DistanceMatrix::new(4);
        dm.set(0, 1, 0.1); dm.set(0, 2, 0.2); dm.set(0, 3, 0.3);
        dm.set(1, 2, 0.15); dm.set(1, 3, 0.25); dm.set(2, 3, 0.15);
        let topo = upgma(&dm);

        let mut msa = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        let params = RefinementParams { max_iterations: 5, ..Default::default() };

        iterative_refine(&mut msa, &topo, &scoring, &params, None);

        let width = msa.width();
        assert!(width > 0);
        for (i, seq) in msa.sequences.iter().enumerate() {
            assert_eq!(seq.len(), width, "sequence {i} has wrong width");
        }

        // Verify residue preservation
        for (i, seq) in msa.sequences.iter().enumerate() {
            let residue_count = seq.iter().filter(|&&c| c != b'-').count();
            assert_eq!(residue_count, seqs[i].len(),
                "sequence {i} lost residues: {} vs {}", residue_count, seqs[i].len());
        }
    }

    #[test]
    fn refinement_six_sequences() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![
            b"ACDEFGHIKLMNPQR".to_vec(),
            b"ACDEFHIKLMNPQR".to_vec(),
            b"ACDEHIKLMNPQR".to_vec(),
            b"ACDHIKLMNPQR".to_vec(),
            b"ACDHIKLMNP".to_vec(),
            b"ACDHIKLM".to_vec(),
        ];
        let names: Vec<mafft_types::SeqName> = (0..6).map(|i| format!("s{i}").into()).collect();

        let mut dm = DistanceMatrix::new(6);
        for i in 0..6 {
            for j in (i + 1)..6 {
                dm.set(i, j, (j - i) as f64 * 0.1);
            }
        }
        let topo = upgma(&dm);

        let mut msa = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        let params = RefinementParams { max_iterations: 3, ..Default::default() };

        iterative_refine(&mut msa, &topo, &scoring, &params, None);

        let width = msa.width();
        for (i, seq) in msa.sequences.iter().enumerate() {
            assert_eq!(seq.len(), width, "sequence {i} has wrong width after refinement");
            let residues = seq.iter().filter(|&&c| c != b'-').count();
            assert_eq!(residues, seqs[i].len(),
                "sequence {i} lost residues during refinement");
        }
    }

    /// Guard: FFT-accelerated refinement produces valid results and
    /// does not cause width explosion.
    ///
    /// C always uses Falign (FFT) in refinement. This test verifies that
    /// use_fft=true in RefinementParams produces a valid alignment with
    /// bounded width growth (no exponential blow-up).
    #[test]
    fn refinement_fft_no_width_explosion() {
        let scoring = build_context(ScoringModel::Blosum(62), SeqType::Protein);
        let seqs = vec![
            b"ACDEFGHIKLMNPQRSTVWY".to_vec(),
            b"ACDEFHIKLMNPQRSTVWY".to_vec(),
            b"ACDEHIKLMNPQRSTVWY".to_vec(),
            b"ACDHIKLMNPQRSTVWY".to_vec(),
            b"ACDHIKLMNPQR".to_vec(),
            b"ACDHIKLM".to_vec(),
        ];
        let names: Vec<mafft_types::SeqName> = (0..6).map(|i| format!("s{i}").into()).collect();

        let mut dm = DistanceMatrix::new(6);
        for i in 0..6 {
            for j in (i + 1)..6 {
                dm.set(i, j, (j - i) as f64 * 0.1);
            }
        }
        let topo = upgma(&dm);

        let mut msa = progressive_align(&seqs, &names, &topo, &scoring, false, None);
        let pre_width = msa.width();

        let params = RefinementParams {
            max_iterations: 5,
            use_fft: true,
            ..Default::default()
        };

        iterative_refine(&mut msa, &topo, &scoring, &params, None);

        let post_width = msa.width();
        // Width should not blow up — allow at most 2x growth for reasonable
        // refinement (C typically keeps width within ~10% of progressive).
        assert!(post_width <= pre_width * 2,
            "width explosion: {} -> {} (>2x growth)", pre_width, post_width);

        for (i, seq) in msa.sequences.iter().enumerate() {
            assert_eq!(seq.len(), post_width, "sequence {i} has wrong width");
            let residues = seq.iter().filter(|&&c| c != b'-').count();
            assert_eq!(residues, seqs[i].len(),
                "sequence {i} lost residues during FFT refinement");
        }
    }
}

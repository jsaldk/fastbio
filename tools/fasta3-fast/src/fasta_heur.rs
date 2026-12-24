//! Clean-room Pearson & Lipman (1988) FASTA k-tuple diagonal seeding,
//! ungapped diagonal rescoring (init1), colinear diagonal joining (initn),
//! and banded Smith-Waterman refinement (opt).

use crate::matrix::{ScoringMatrix, SeqKind};
use crate::simd::sw_banded_scalar;

#[derive(Clone, Copy, Debug)]
pub struct FastaDiagScore {
    pub initn: i32,
    pub init1: i32,
    pub opt: i32,
    pub best_d: i32,
}

#[derive(Clone, Copy, Debug)]
struct DiagRun {
    d: i32,
    score: i32,
    q_start: i32,
    q_end: i32,
}

/// Precomputed k-tuple index for one query sequence.
pub struct QueryKtupIndex {
    pub ktup: usize,
    pub is_dna: bool,
    pub qlen: usize,
    pub offsets: Vec<u32>,
    pub positions: Vec<u32>,
    pub ktup_bonus: Vec<i32>,
}

impl QueryKtupIndex {
    pub fn build(q: &[u8], kind: SeqKind, ktup: usize, mat: &ScoringMatrix) -> Self {
        let is_dna = kind == SeqKind::Dna;
        let qlen = q.len();
        let num_buckets = if is_dna {
            1usize << (2 * ktup)
        } else if ktup == 1 {
            24
        } else {
            24 * 24
        };
        let mut ktup_bonus = vec![(ktup as i32) * 5; num_buckets];
        if !is_dna {
            if ktup == 1 {
                for a in 0..24 {
                    ktup_bonus[a] = mat.score(a as u8, a as u8).max(1);
                }
            } else {
                for a in 0..24 {
                    let sa = mat.score(a as u8, a as u8).max(1);
                    for b in 0..24 {
                        ktup_bonus[a * 24 + b] = sa + mat.score(b as u8, b as u8).max(1);
                    }
                }
            }
        }
        let mut counts = vec![0u32; num_buckets];
        if qlen >= ktup {
            for i in 0..=(qlen - ktup) {
                if let Some(code) = encode_ktup(&q[i..i + ktup], is_dna) {
                    counts[code] += 1;
                }
            }
        }
        let mut offsets = vec![0u32; num_buckets + 1];
        for b in 0..num_buckets {
            offsets[b + 1] = offsets[b] + counts[b];
        }
        let total = offsets[num_buckets] as usize;
        let mut positions = vec![0u32; total];
        let mut cursor = offsets[..num_buckets].to_vec();
        if qlen >= ktup {
            for i in 0..=(qlen - ktup) {
                if let Some(code) = encode_ktup(&q[i..i + ktup], is_dna) {
                    let pos = cursor[code] as usize;
                    positions[pos] = i as u32;
                    cursor[code] += 1;
                }
            }
        }
        Self {
            ktup,
            is_dna,
            qlen,
            offsets,
            positions,
            ktup_bonus,
        }
    }
}

#[inline]
fn encode_ktup(slice: &[u8], is_dna: bool) -> Option<usize> {
    if is_dna {
        let mut code = 0usize;
        for &b in slice {
            let v = match b {
                0 => 0,
                1 => 1,
                2 => 2,
                3 | 4 => 3, // T or U
                _ => return None,
            };
            code = (code << 2) | v;
        }
        Some(code)
    } else if slice.len() == 1 {
        let a = slice[0] as usize;
        if a < 24 { Some(a) } else { None }
    } else {
        let a = slice[0] as usize;
        let b = slice[1] as usize;
        if a < 24 && b < 24 {
            Some(a * 24 + b)
        } else {
            None
        }
    }
}

/// Reusable per-thread workspace for FASTA diagonal seeding (O(1) clear via epoch stamp).
pub struct FastaScratch {
    epoch: u32,
    diag_epoch: Vec<u32>,
    diag_last_t: Vec<i32>,
    diag_score: Vec<i32>,
    diag_best: Vec<i32>,
    touched_diags: Vec<usize>,
    pub sw_buf: Vec<i32>,
}

impl FastaScratch {
    pub fn new() -> Self {
        Self {
            epoch: 1,
            diag_epoch: Vec::new(),
            diag_last_t: Vec::new(),
            diag_score: Vec::new(),
            diag_best: Vec::new(),
            touched_diags: Vec::new(),
            sw_buf: Vec::new(),
        }
    }

    fn prepare(&mut self, n_diags: usize) {
        if self.diag_epoch.len() < n_diags {
            self.diag_epoch.resize(n_diags, 0);
            self.diag_last_t.resize(n_diags, 0);
            self.diag_score.resize(n_diags, 0);
            self.diag_best.resize(n_diags, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.diag_epoch.fill(0);
            self.epoch = 1;
        }
        self.touched_diags.clear();
    }
}

impl Default for FastaScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute exact best ungapped local segment (Kadane max subarray) along diagonal `d = j - i`.
#[inline]
fn rescore_diagonal(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    d: i32,
) -> DiagRun {
    let qlen = q.len() as i32;
    let tlen = t.len() as i32;
    let i_start = (-d).max(0);
    let i_end = (qlen - 1).min(tlen - 1 - d);
    if i_start > i_end {
        return DiagRun {
            d,
            score: 0,
            q_start: 0,
            q_end: 0,
        };
    }
    let alpha = mat.alpha_size;
    let scores = &mat.scores;

    let mut cur = 0i32;
    let mut cur_start = i_start;
    let mut best = 0i32;
    let mut best_start = i_start;
    let mut best_end = i_start;

    let mut i = i_start;
    while i <= i_end {
        let j = i + d;
        let sc = scores[(q[i as usize] as usize) * alpha + (t[j as usize] as usize)] as i32;
        cur += sc;
        if cur <= 0 {
            cur = 0;
            cur_start = i + 1;
        } else if cur > best {
            best = cur;
            best_start = cur_start;
            best_end = i;
        }
        i += 1;
    }

    DiagRun {
        d,
        score: best,
        q_start: best_start,
        q_end: best_end,
    }
}

/// Run stage 1-3 of FASTA (ktup diagonal seeding -> top-10 exact diagonal rescore -> init1/initn).
/// Returns `(initn, init1, best_d)`.
pub fn fasta_seed_target(
    q: &[u8],
    q_idx: &QueryKtupIndex,
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
    ws: &mut FastaScratch,
) -> (i32, i32, i32) {
    let qlen = q.len();
    let tlen = t.len();
    let ktup = q_idx.ktup;
    if qlen < ktup || tlen < ktup {
        return (0, 0, 0);
    }

    let n_diags = qlen + tlen + 1;
    ws.prepare(n_diags);
    let epoch = ws.epoch;
    let is_dna = q_idx.is_dna;

    let mut j = 0usize;
    while j + ktup <= tlen {
        if let Some(code) = encode_ktup(&t[j..j + ktup], is_dna) {
            let start = q_idx.offsets[code] as usize;
            let end = q_idx.offsets[code + 1] as usize;
            if start < end {
                let bonus = q_idx.ktup_bonus[code];
                let j_i32 = j as i32;
                for p in start..end {
                    let i_i32 = q_idx.positions[p] as i32;
                    let d_idx = (j_i32 - i_i32 + qlen as i32) as usize;
                    if ws.diag_epoch[d_idx] != epoch {
                        ws.diag_epoch[d_idx] = epoch;
                        ws.diag_last_t[d_idx] = j_i32;
                        ws.diag_score[d_idx] = bonus;
                        ws.diag_best[d_idx] = bonus;
                        ws.touched_diags.push(d_idx);
                    } else {
                        let gap = j_i32 - ws.diag_last_t[d_idx];
                        let next_sc = if gap <= ktup as i32 {
                            // Overlapping k-tuple: add proportional increment
                            ws.diag_score[d_idx] + (bonus * gap) / (ktup as i32)
                        } else {
                            let decay = if is_dna { (gap - ktup as i32) * 2 } else { gap - ktup as i32 };
                            let decayed = ws.diag_score[d_idx] - decay;
                            if decayed > 0 {
                                decayed + bonus
                            } else {
                                bonus
                            }
                        };
                        ws.diag_score[d_idx] = next_sc;
                        ws.diag_last_t[d_idx] = j_i32;
                        if next_sc > ws.diag_best[d_idx] {
                            ws.diag_best[d_idx] = next_sc;
                        }
                    }
                }
            }
        }
        j += 1;
    }

    if ws.touched_diags.is_empty() {
        return (0, 0, 0);
    }

    // Select top-20 candidate diagonals by heuristic diagonal score
    const TOP_K: usize = 20;
    let mut top: [(i32, usize); TOP_K] = [(0, 0); TOP_K];
    let mut top_len = 0usize;
    for &d_idx in &ws.touched_diags {
        let sc = ws.diag_best[d_idx];
        if top_len < TOP_K {
            top[top_len] = (sc, d_idx);
            top_len += 1;
            let mut k = top_len - 1;
            while k > 0 && (top[k].0 > top[k - 1].0 || (top[k].0 == top[k - 1].0 && top[k].1 < top[k - 1].1)) {
                top.swap(k, k - 1);
                k -= 1;
            }
        } else if sc > top[TOP_K - 1].0 || (sc == top[TOP_K - 1].0 && d_idx < top[TOP_K - 1].1) {
            top[TOP_K - 1] = (sc, d_idx);
            let mut k = TOP_K - 1;
            while k > 0 && (top[k].0 > top[k - 1].0 || (top[k].0 == top[k - 1].0 && top[k].1 < top[k - 1].1)) {
                top.swap(k, k - 1);
                k -= 1;
            }
        }
    }

    // Exact ungapped rescoring of the top candidate diagonals
    let mut runs = [DiagRun {
        d: 0,
        score: 0,
        q_start: 0,
        q_end: 0,
    }; TOP_K];
    let mut n_runs = 0usize;
    let mut init1 = 0i32;
    let mut best_d = 0i32;

    for &(_, d_idx) in &top[..top_len] {
        let d = d_idx as i32 - qlen as i32;
        let run = rescore_diagonal(q, t, mat, d);
        if run.score > 0 {
            if run.score > init1 || (run.score == init1 && d < best_d) {
                init1 = run.score;
                best_d = d;
            }
            runs[n_runs] = run;
            n_runs += 1;
        }
    }

    if n_runs == 0 {
        return (0, 0, 0);
    }

    // Sort runs by q_start for colinear chaining -> initn
    runs[..n_runs].sort_by(|a, b| a.q_start.cmp(&b.q_start).then(a.d.cmp(&b.d)));
    let mut dp = [0i32; TOP_K];
    let mut initn = init1;
    let join_pen_base = (gap_first + 2 * gap_ext).max(20);
    for a in 0..n_runs {
        dp[a] = runs[a].score;
        for b in 0..a {
            // Colinear check: runs[b] ends before runs[a] starts in both q and t
            let b_t_end = runs[b].q_end + runs[b].d;
            let a_t_start = runs[a].q_start + runs[a].d;
            if runs[b].q_end < runs[a].q_start && b_t_end < a_t_start {
                let d_diff = (runs[a].d - runs[b].d).abs();
                let join_cost = join_pen_base + d_diff * gap_ext;
                let cand = dp[b] + runs[a].score - join_cost;
                if cand > dp[a] {
                    dp[a] = cand;
                }
            }
        }
        if dp[a] > initn {
            initn = dp[a];
        }
    }

    (initn, init1, best_d)
}

pub fn fasta_band_half(is_dna: bool, ktup: usize) -> i32 {
    if is_dna {
        16
    } else if ktup == 1 {
        32
    } else {
        16
    }
}

/// Score a target with full FASTA heuristic (seed + banded SW).
#[allow(clippy::too_many_arguments)]
pub fn fasta_score_target(
    q: &[u8],
    q_idx: &QueryKtupIndex,
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
    opt_cut: i32,
    band_half: i32,
    ws: &mut FastaScratch,
) -> FastaDiagScore {
    let (initn, init1, best_d) = fasta_seed_target(q, q_idx, t, mat, gap_first, gap_ext, ws);
    let opt = if initn >= opt_cut && init1 > 0 {
        let bsw = sw_banded_scalar(
            q,
            t,
            &mat.scores,
            mat.alpha_size,
            gap_first,
            gap_ext,
            best_d,
            band_half,
            &mut ws.sw_buf,
        );
        bsw.max(init1)
    } else {
        initn
    };
    FastaDiagScore {
        initn,
        init1,
        opt,
        best_d,
    }
}

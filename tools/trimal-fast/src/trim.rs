use crate::alignment::Alignment;
use crate::simd::PairwiseIdentities;
use crate::stats::{round_int, ConservationStats, GapStats};

#[derive(Debug, Clone, Copy)]
pub struct TrimOptions {
    pub complementary: bool,
    pub terminal_only: bool,
    pub keep_seqs: bool,
    pub block_size: Option<usize>,
}

fn remove_smaller_blocks(keep_cols: &mut [bool], block_size: usize) {
    if block_size == 0 {
        return;
    }
    let l = keep_cols.len();
    let mut pos = 0usize;
    let mut block = 0usize;
    for i in 0..l {
        if keep_cols[i] {
            block += 1;
        } else {
            if block < block_size {
                keep_cols[pos..=i].fill(false);
            }
            pos = i + 1;
            block = 0;
        }
    }
    if block < block_size {
        keep_cols[pos..l].fill(false);
    }
}

fn apply_terminal_only(keep_cols: &mut [bool], gaps_window: &[i32]) {
    let l = keep_cols.len();
    let mut left = 0usize;
    while left < l && gaps_window[left] != 0 {
        left += 1;
    }
    let mut right = l;
    while right > 0 && gaps_window[right - 1] != 0 {
        right -= 1;
    }
    if left < right {
        keep_cols[left..right].fill(true);
    }
}

struct FinalizeSpec<'a> {
    flip_cols: bool,
    flip_seqs: bool,
    gaps_window: Option<&'a [i32]>,
    apply_block_and_terminal: bool,
}

fn finalize_alignment(
    aln: &Alignment,
    mut keep_seqs: Vec<bool>,
    mut keep_cols: Vec<bool>,
    opts: TrimOptions,
    spec: FinalizeSpec<'_>,
) -> Alignment {
    if spec.apply_block_and_terminal {
        if let Some(bs) = opts.block_size {
            remove_smaller_blocks(&mut keep_cols, bs);
        }
        if opts.terminal_only {
            if let Some(gw) = spec.gaps_window {
                apply_terminal_only(&mut keep_cols, gw);
            }
        }
    }

    if opts.complementary {
        if spec.flip_cols {
            for k in &mut keep_cols {
                *k = !*k;
            }
        }
        if spec.flip_seqs {
            for k in &mut keep_seqs {
                *k = !*k;
            }
        }
    }

    // Remove all-gap columns and all-gap sequences using sequential row-major passes.
    let n_seqs = aln.n_seqs();
    let n_cols = aln.n_cols();
    let mut warnings = false;

    let mut col_non_gaps = vec![0usize; n_cols];
    let mut kept_seq_count = 0usize;
    for (s, &ks) in keep_seqs.iter().enumerate() {
        if !ks {
            continue;
        }
        kept_seq_count += 1;
        for (c, &b) in aln.sequences[s].iter().enumerate() {
            if b != b'-' {
                col_non_gaps[c] += 1;
            }
        }
    }

    for c in 0..n_cols {
        if keep_cols[c] && (kept_seq_count == 0 || col_non_gaps[c] == 0) {
            if !warnings {
                eprintln!();
                warnings = true;
            }
            eprintln!("WARNING: Removing column '{c}' composed only by gaps");
            keep_cols[c] = false;
        }
    }

    let mut col_runs: Vec<(usize, usize)> = Vec::new();
    let mut c = 0usize;
    let mut kept_col_count = 0usize;
    while c < n_cols {
        if keep_cols[c] {
            let start = c;
            while c < n_cols && keep_cols[c] {
                c += 1;
            }
            kept_col_count += c - start;
            col_runs.push((start, c));
        } else {
            c += 1;
        }
    }

    for (s, ks) in keep_seqs.iter_mut().enumerate().take(n_seqs) {
        if !*ks {
            continue;
        }
        let seq = &aln.sequences[s];
        let mut has_non_gap = false;
        'scan: for &(start, end) in &col_runs {
            for &b in &seq[start..end] {
                if b != b'-' {
                    has_non_gap = true;
                    break 'scan;
                }
            }
        }
        if kept_col_count == 0 || !has_non_gap {
            if !warnings {
                eprintln!();
                warnings = true;
            }
            if opts.keep_seqs {
                eprintln!(
                    "WARNING: Keeping sequence '{}' composed only by gaps",
                    aln.seq_names[s]
                );
            } else {
                eprintln!(
                    "WARNING: Removing sequence '{}' composed only by gaps",
                    aln.seq_names[s]
                );
                *ks = false;
            }
        }
    }
    if warnings {
        eprintln!();
    }

    aln.subset(&keep_seqs, &keep_cols)
}

/// Outward block-recovery loop used when `-cons` requires conserving more columns.
fn recover_columns<F>(keep_cols: &mut [bool], mut oth: i32, accept: F)
where
    F: Fn(usize) -> bool,
{
    let l = keep_cols.len() as isize;
    if l == 0 || oth <= 0 {
        return;
    }
    let k_start = round_int(0.005 * (l as f64)) as isize;
    let mut k = k_start;
    while k >= 0 && oth > 0 {
        let mut i = l / 2;
        let mut j = i + 1;
        while (i > 0 || j < l - 1) && oth > 0 {
            let mut jn = i;
            while jn >= 0 && keep_cols[jn as usize] && oth > 0 {
                jn -= 1;
            }
            if (i - jn) >= k {
                while jn >= 0 && !keep_cols[jn as usize] && oth > 0 {
                    if accept(jn as usize) {
                        keep_cols[jn as usize] = true;
                        oth -= 1;
                        jn -= 1;
                    } else {
                        break;
                    }
                }
            }
            i = jn;

            let mut jn = j;
            while jn < l && keep_cols[jn as usize] && oth > 0 {
                jn += 1;
            }
            if (jn - j) >= k {
                while jn < l && !keep_cols[jn as usize] && oth > 0 {
                    if accept(jn as usize) {
                        keep_cols[jn as usize] = true;
                        oth -= 1;
                        jn += 1;
                    } else {
                        break;
                    }
                }
            }
            j = jn;

            i -= 1;
            j += 1;
        }
        k -= 1;
    }
}

pub fn clean_by_gaps(
    aln: &Alignment,
    gap_stats: &GapStats,
    mut cut: f64,
    base_line: f32,
    opts: TrimOptions,
) -> Alignment {
    let l = aln.n_cols();
    let gw = &gap_stats.gaps_window;
    let mut keep_cols = vec![true; l];
    let mut retained = 0usize;
    for i in 0..l {
        if (gw[i] as f64) <= cut {
            retained += 1;
        } else {
            keep_cols[i] = false;
        }
    }

    let oth = round_int(((base_line / 100.0) - (retained as f32 / l as f32)) as f64 * l as f64);
    if oth > 0 {
        let mut sorted = gw.clone();
        sorted.sort_unstable();
        let idx = (((l - 1) as f32) * base_line / 100.0) as usize;
        cut = sorted[idx.min(l - 1)] as f64;
        recover_columns(&mut keep_cols, oth, |c| (gw[c] as f64) <= cut);
    }

    finalize_alignment(
        aln,
        vec![true; aln.n_seqs()],
        keep_cols,
        opts,
        FinalizeSpec {
            flip_cols: true,
            flip_seqs: false,
            gaps_window: Some(gw),
            apply_block_and_terminal: true,
        },
    )
}

pub fn clean_gaps(
    aln: &Alignment,
    gap_stats: &GapStats,
    base_line: f32,
    gap_pct: f32,
    opts: TrimOptions,
) -> Alignment {
    let cut = gap_stats.calc_cut_point(base_line, gap_pct);
    clean_by_gaps(aln, gap_stats, cut, base_line, opts)
}

pub fn clean_no_all_gaps(aln: &Alignment, gap_stats: &GapStats, opts: TrimOptions) -> Alignment {
    let cut = (aln.n_seqs().saturating_sub(1)) as f64;
    clean_by_gaps(aln, gap_stats, cut, 0.0, opts)
}

pub fn clean_gappyout(aln: &Alignment, gap_stats: &GapStats, opts: TrimOptions) -> Alignment {
    let cut = gap_stats.calc_cut_point_2nd_slope() as f64;
    clean_by_gaps(aln, gap_stats, cut, 0.0, opts)
}

pub fn clean_conservation(
    aln: &Alignment,
    gap_stats: &GapStats,
    cons_stats: &ConservationStats,
    base_line: f32,
    sim_threshold: f32,
    opts: TrimOptions,
) -> Alignment {
    let l = aln.n_cols();
    let mdkw = &cons_stats.mdk_window;
    let cut = cons_stats.calc_cut_point(base_line, sim_threshold);
    let mut keep_cols = vec![true; l];
    let mut retained = 0usize;
    for i in 0..l {
        if mdkw[i] > cut {
            retained += 1;
        } else {
            keep_cols[i] = false;
        }
    }

    let oth = round_int(((base_line / 100.0) - (retained as f32 / l as f32)) as f64 * l as f64);
    if oth > 0 {
        recover_columns(&mut keep_cols, oth, |c| mdkw[c] >= cut);
    }

    finalize_alignment(
        aln,
        vec![true; aln.n_seqs()],
        keep_cols,
        opts,
        FinalizeSpec {
            flip_cols: true,
            flip_seqs: false,
            gaps_window: Some(&gap_stats.gaps_window),
            apply_block_and_terminal: true,
        },
    )
}

pub fn clean_combined(
    aln: &Alignment,
    gap_stats: &GapStats,
    cons_stats: &ConservationStats,
    base_line: f32,
    gap_pct: f32,
    sim_threshold: f32,
    opts: TrimOptions,
) -> Alignment {
    let l = aln.n_cols();
    let gw = &gap_stats.gaps_window;
    let mdkw = &cons_stats.mdk_window;
    let cut_gaps = gap_stats.calc_cut_point(base_line, gap_pct);
    let cut_cons = cons_stats.calc_cut_point(base_line, sim_threshold);

    let mut keep_cols = vec![true; l];
    let mut retained = 0usize;
    for i in 0..l {
        if mdkw[i] > cut_cons && (gw[i] as f64) <= cut_gaps {
            retained += 1;
        } else {
            keep_cols[i] = false;
        }
    }

    let oth = round_int(((base_line / 100.0) - (retained as f32 / l as f32)) as f64 * l as f64);
    if oth > 0 {
        let mut sorted_cons = mdkw.clone();
        let mut sorted_gaps = gw.clone();
        sorted_cons.sort_by(|a, b| a.total_cmp(b));
        sorted_gaps.sort_unstable();
        let bl_cons =
            sorted_cons[(((l - 1) as f32) * (100.0 - base_line) / 100.0) as usize];
        let bl_gaps = sorted_gaps[(((l - 1) as f32) * base_line / 100.0) as usize];
        recover_columns(&mut keep_cols, oth, |c| {
            mdkw[c] >= bl_cons || gw[c] <= bl_gaps
        });
    }

    finalize_alignment(
        aln,
        vec![true; aln.n_seqs()],
        keep_cols,
        opts,
        FinalizeSpec {
            flip_cols: true,
            flip_seqs: false,
            gaps_window: Some(gw),
            apply_block_and_terminal: true,
        },
    )
}

/// `-strict` (`variable = false`) and `-strictplus` (`variable = true`).
pub fn clean_strict(
    aln: &Alignment,
    gap_stats: &GapStats,
    cons_stats: &ConservationStats,
    variable_block: bool,
    opts: TrimOptions,
) -> Alignment {
    let l = aln.n_cols();
    let gw = &gap_stats.gaps_window;
    let mdkw = &cons_stats.mdk_window;

    let gap_cut = gap_stats.calc_cut_point_2nd_slope();

    let mut selected_sim: Vec<f32> = Vec::with_capacity(l);
    for i in 0..l {
        if gw[i] <= gap_cut {
            selected_sim.push(mdkw[i]);
        }
    }
    selected_sim.sort_by(|a, b| a.total_cmp(b));

    let acm = selected_sim.len();
    let mut first20 = 0.0f32;
    let mut last80 = 0.0f32;
    if acm > 0 {
        for (j_zero, &val) in selected_sim.iter().rev().enumerate() {
            let j = j_zero + 1;
            // Match C++ `(((float) j / acm) * 100.0) <= 20.0` with f64 promotion.
            let pct = ((j as f32 / acm as f32) as f64) * 100.0;
            if pct <= 20.0 {
                first20 = val;
            }
            if pct <= 80.0 {
                last80 = val;
            }
        }
    }

    let inic = (first20 as f64).log10();
    let fin = (last80 as f64).log10();
    let vlr = ((inic - fin) / 10.0) + fin;
    let sim_cut = 10.0f64.powf(vlr) as f32;

    let mut keep_cols = vec![true; l];
    for i in 0..l {
        if gw[i] > gap_cut || mdkw[i] < sim_cut {
            keep_cols[i] = false;
        }
    }

    // Special boundary rules for column 1 and column L-2 (matches trimAl v1.4.rev15).
    if l >= 4 {
        keep_cols[1] = keep_cols[0] && keep_cols[2] && keep_cols[3];
        keep_cols[l - 2] = keep_cols[l - 1] && keep_cols[l - 3] && keep_cols[l - 4];

        // In-place left-to-right 3-of-4 neighbor rescue.
        for i in 2..(l - 2) {
            if !keep_cols[i] {
                let mut num = 0usize;
                if keep_cols[i - 2] {
                    num += 1;
                }
                if keep_cols[i - 1] {
                    num += 1;
                }
                if keep_cols[i + 1] {
                    num += 1;
                }
                if keep_cols[i + 2] {
                    num += 1;
                }
                if num >= 3 {
                    keep_cols[i] = true;
                }
            }
        }
    }

    let default_block = if !variable_block {
        5usize
    } else {
        let b = round_int(l as f64 * 0.01).max(0) as usize;
        b.clamp(3, 12)
    };
    let effective_block = opts.block_size.unwrap_or(default_block);
    let strict_opts = TrimOptions {
        block_size: Some(effective_block),
        ..opts
    };

    finalize_alignment(
        aln,
        vec![true; aln.n_seqs()],
        keep_cols,
        strict_opts,
        FinalizeSpec {
            flip_cols: true,
            flip_seqs: false,
            gaps_window: Some(gw),
            apply_block_and_terminal: true,
        },
    )
}

/// Exact O(N * L) 3-class algebraic reformulation of trimAl's O(N^2 * L)
/// `-resoverlap` / `-seqoverlap` filter.
pub fn clean_spurious_seq(
    aln: &Alignment,
    res_overlap: f32,
    seq_overlap_pct: f32,
    opts: TrimOptions,
) -> Alignment {
    let n = aln.n_seqs();
    let l = aln.n_cols();
    let indet = aln.seq_type.indet_byte();

    let float_overlap = res_overlap * ((n.saturating_sub(1)) as f32);
    let mut min_hits = (res_overlap * ((n.saturating_sub(1)) as f32)) as i32;
    if float_overlap > (min_hits as f32) {
        min_hits += 1;
    }

    let mut n_gap = vec![0i32; l];
    let mut n_indet = vec![0i32; l];
    for seq in &aln.sequences {
        for (c, &b) in seq.iter().enumerate() {
            if b == b'-' {
                n_gap[c] += 1;
            } else if b == indet {
                n_indet[c] += 1;
            }
        }
    }
    let n_res: Vec<i32> = (0..l)
        .map(|c| (n as i32) - n_gap[c] - n_indet[c])
        .collect();

    let min_overlap_frac = seq_overlap_pct / 100.0;
    let mut keep_seqs = vec![true; n];
    for (s, seq) in aln.sequences.iter().enumerate() {
        let mut good_cols = 0i32;
        for (c, &b) in seq.iter().enumerate() {
            let hits = if b == b'-' {
                n_gap[c] - 1
            } else if b == indet {
                n_indet[c] - 1
            } else {
                n_res[c] - 1
            };
            if hits >= min_hits {
                good_cols += 1;
            }
        }
        let frac = good_cols as f32 / l as f32;
        if frac < min_overlap_frac {
            keep_seqs[s] = false;
        }
    }

    let step1 = finalize_alignment(
        aln,
        keep_seqs,
        vec![true; l],
        opts,
        FinalizeSpec {
            flip_cols: false,
            flip_seqs: true,
            gaps_window: None,
            apply_block_and_terminal: false,
        },
    );

    // When not complementary, finalize_alignment already stripped all-gap columns and sequences.
    if !opts.complementary || step1.n_seqs() == 0 || step1.n_cols() == 0 {
        return step1;
    }
    let gs2 = GapStats::compute(&step1);
    clean_no_all_gaps(
        &step1,
        &gs2,
        TrimOptions {
            complementary: false,
            ..opts
        },
    )
}

pub fn remove_columns(
    aln: &Alignment,
    ranges: &[(usize, usize)],
    opts: TrimOptions,
) -> Alignment {
    let mut keep_cols = vec![true; aln.n_cols()];
    for &(lo, hi) in ranges {
        for c in lo..=hi {
            if c < keep_cols.len() {
                keep_cols[c] = false;
            }
        }
    }
    finalize_alignment(
        aln,
        vec![true; aln.n_seqs()],
        keep_cols,
        opts,
        FinalizeSpec {
            flip_cols: true,
            flip_seqs: false,
            gaps_window: None,
            apply_block_and_terminal: false,
        },
    )
}

pub fn remove_sequences(
    aln: &Alignment,
    ranges: &[(usize, usize)],
    opts: TrimOptions,
) -> Alignment {
    let mut keep_seqs = vec![true; aln.n_seqs()];
    for &(lo, hi) in ranges {
        for s in lo..=hi {
            if s < keep_seqs.len() {
                keep_seqs[s] = false;
            }
        }
    }
    let step1 = finalize_alignment(
        aln,
        keep_seqs,
        vec![true; aln.n_cols()],
        opts,
        FinalizeSpec {
            flip_cols: false,
            flip_seqs: true,
            gaps_window: None,
            apply_block_and_terminal: false,
        },
    );
    if !opts.complementary || step1.n_seqs() == 0 || step1.n_cols() == 0 {
        return step1;
    }
    let gs2 = GapStats::compute(&step1);
    clean_no_all_gaps(
        &step1,
        &gs2,
        TrimOptions {
            complementary: false,
            ..opts
        },
    )
}

fn quicksort_pairs(v: &mut [(usize, usize)], ini: isize, fin: isize) {
    if ini >= fin || fin < 0 {
        return;
    }
    let pivot = v[fin as usize].0;
    let mut i = ini - 1;
    let mut j = fin;
    loop {
        loop {
            i += 1;
            if v[i as usize].0 >= pivot || i == fin {
                break;
            }
        }
        loop {
            j -= 1;
            if v[j as usize].0 <= pivot || j == 0 {
                break;
            }
        }
        if i < j {
            v.swap(i as usize, j as usize);
        } else {
            break;
        }
    }
    v.swap(i as usize, fin as usize);
    quicksort_pairs(v, ini, i - 1);
    quicksort_pairs(v, i + 1, fin);
}

fn sorted_seq_lengths(aln: &Alignment) -> Vec<(usize, usize)> {
    let mut seqs: Vec<(usize, usize)> = aln
        .sequences
        .iter()
        .enumerate()
        .map(|(i, s)| (s.iter().filter(|&&b| b != b'-').count(), i))
        .collect();
    if !seqs.is_empty() {
        let last = seqs.len() as isize - 1;
        quicksort_pairs(&mut seqs, 0, last);
    }
    seqs
}

pub fn representative_seqs(aln: &Alignment, ident: &PairwiseIdentities, max_id: f32) -> Vec<usize> {
    let n = aln.n_seqs();
    if n == 0 {
        return Vec::new();
    }
    let seqs = sorted_seq_lengths(aln);
    let mut cluster = Vec::with_capacity(n);
    cluster.push(seqs[n - 1].1);

    for i in (0..(n - 1)).rev() {
        let s_idx = seqs[i].1;
        let mut matched = false;
        for &rep in &cluster {
            if ident.get_ident(s_idx, rep) > max_id {
                matched = true;
                break;
            }
        }
        if !matched {
            cluster.push(s_idx);
        }
    }
    cluster
}

pub fn cut_point_clusters(
    aln: &Alignment,
    ident: &PairwiseIdentities,
    cluster_number: usize,
) -> f32 {
    let n = aln.n_seqs();
    if cluster_number == n {
        return 1.0;
    } else if cluster_number <= 1 {
        return 0.0;
    }

    let mut g_max = 0.0f32;
    let mut g_min = 1.0f32;
    let mut starting_point = 0.0f32;

    for i in 0..n {
        let mut mx = 0.0f32;
        let mut mn = 1.0f32;
        let mut avg = 0.0f32;
        for j in 0..n {
            if i == j {
                continue;
            }
            let v = ident.get_ident(i, j);
            if mx < v {
                mx = v;
            }
            if mn > v {
                mn = v;
            }
            avg += v;
        }
        starting_point += avg / (n - 1) as f32;
        if mx > g_max {
            g_max = mx;
        }
        if mn < g_min {
            g_min = mn;
        }
    }
    starting_point /= n as f32;

    let seqs = sorted_seq_lengths(aln);
    let mut cluster = Vec::with_capacity(n);
    let mut prev_value = 0.0f32;
    let mut iter = 0usize;

    loop {
        cluster.clear();
        cluster.push(seqs[n - 1].1);
        for i in (0..(n - 1)).rev() {
            let s_idx = seqs[i].1;
            let mut matched = false;
            for &rep in &cluster {
                if ident.get_ident(s_idx, rep) > starting_point {
                    matched = true;
                    break;
                }
            }
            if !matched {
                cluster.push(s_idx);
            }
        }

        if cluster.len() == cluster_number {
            break;
        }
        if (prev_value - starting_point).abs() < 1e-7 {
            iter += 1;
            if iter > 10 {
                break;
            }
        } else {
            iter = 0;
        }
        prev_value = starting_point;

        if cluster.len() < cluster_number {
            g_min = starting_point;
            starting_point = (g_max + starting_point) / 2.0;
        } else {
            g_max = starting_point;
            starting_point = (g_min + starting_point) / 2.0;
        }
    }

    starting_point
}

pub fn clean_clustering(
    aln: &Alignment,
    ident: &PairwiseIdentities,
    max_id: f32,
    opts: TrimOptions,
) -> Alignment {
    let reps = representative_seqs(aln, ident, max_id);
    keep_representatives(aln, reps, opts)
}

fn streamed_reps(aln: &Alignment, max_id: f32) -> Vec<usize> {
    let order: Vec<_> = sorted_seq_lengths(aln)
        .into_iter()
        .rev()
        .map(|(_, i)| i)
        .collect();
    crate::simd::greedy_representatives(aln, &order, max_id)
}

pub fn clean_max_identity(aln: &Alignment, max_id: f32, opts: TrimOptions) -> Alignment {
    keep_representatives(aln, streamed_reps(aln, max_id), opts)
}

fn keep_representatives(aln: &Alignment, reps: Vec<usize>, opts: TrimOptions) -> Alignment {
    let mut keep_seqs = vec![false; aln.n_seqs()];
    for r in reps {
        keep_seqs[r] = true;
    }
    let step1 = aln.subset(&keep_seqs, &vec![true; aln.n_cols()]);
    if step1.n_seqs() == 0 || step1.n_cols() == 0 {
        return step1;
    }
    let gs2 = GapStats::compute(&step1);
    clean_no_all_gaps(
        &step1,
        &gs2,
        TrimOptions {
            complementary: false,
            ..opts
        },
    )
}

#[cfg(test)]
mod max_identity_tests {
    use super::*;
    use crate::alignment::{Format, SeqType};
    use crate::simd::compute_pairwise_identities;

    fn fixture(seq_type: SeqType, n: usize, cols: usize) -> Alignment {
        let mut state = 17u32;
        let alphabet = b"ACGTNX--?";
        let sequences = (0..n)
            .map(|r| {
                (0..cols)
                    .map(|c| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        match r % 11 {
                            0 => b'-',
                            1 => seq_type.indet_byte(),
                            2 | 3 => b'A',
                            4 if c % 2 == 0 => b'A',
                            4 => b'C',
                            _ => alphabet[(state >> 16) as usize % alphabet.len()],
                        }
                    })
                    .collect()
            })
            .collect();
        let names: Vec<_> = (0..n).map(|i| format!("s{i}")).collect();
        Alignment {
            filename: String::new(),
            seq_names: names.clone(),
            seq_headers: names,
            sequences,
            n_cols: cols,
            input_format: Format::Fasta,
            seq_type,
            col_map: (0..cols).collect(),
            seq_map: (0..n).collect(),
        }
    }

    #[test]
    fn streamed_max_identity_matches_dense() {
        // Initialize C dispatch serially before exercising Rayon.
        let _ = crate::simd_level();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            // A covers B and B covers C, but A cannot cover C. Only
            // representatives may suppress later rows in the same batch.
            let mut chain = fixture(SeqType::Aa, 128, 320);
            for row in &mut chain.sequences {
                row[..160].fill(b'A');
                row[160..].fill(b'C');
            }
            chain.sequences[0].fill(b'A');
            chain.sequences[2].fill(b'C');
            let order: Vec<_> = (0..128).collect();
            assert_eq!(
                crate::simd::greedy_representatives(&chain, &order, 0.49),
                vec![0, 2],
            );


            for (n, cols) in [(0, 1), (1, 1), (23, 63), (25, 64), (29, 65), (257, 192)] {
                for seq_type in [SeqType::Aa, SeqType::Dna] {
                    let aln = fixture(seq_type, n, cols);
                    let dense = compute_pairwise_identities(&aln, true);
                    for cut in [0.0, 0.1, 0.49999997, 0.5, 0.9, 1.0] {
                        assert_eq!(
                            streamed_reps(&aln, cut),
                            representative_seqs(&aln, &dense, cut),
                            "n={n}, cols={cols}, type={seq_type:?}, cut={cut}",
                        );
                    }
                }
            }
        });
    }
}

use crate::params::{
    Params, RefineMode, GAP_EXT, GAP_OPEN, GAP_SYM, GAP_TERM_EXT, GAP_TERM_OPEN, NO_AMINOACIDS,
};
use crate::profile::{align_two_profiles, apply_path_to_gapped_seqs, DpScratch, Profile};
use crate::rng::Mt19937;
use crate::sequence::GappedSeq;

/// Reusable scratch buffers for zero-malloc iterative refinement.
#[derive(Default)]
pub struct RefineScratch {
    dp: DpScratch,
    gap_matrix: Vec<u32>,
    gap_ranges: Vec<u32>,
    gap_positions: Vec<(usize, usize)>,
    gap_len_active: Vec<bool>,
}

/// Compute 1-based gap count per column (index 0 unused, 1..=width).
fn get_gap_stats(seqs: &[GappedSeq], width: usize, stats: &mut Vec<usize>) {
    stats.clear();
    stats.resize(width + 1, seqs.len());
    for gs in seqs {
        let mut pos = 0usize;
        // col 0 is guard
        stats[0] = stats[0].saturating_sub(1);
        pos += gs.n_gaps[0] as usize + 1;
        for i in 0..gs.symbols.len() {
            if pos <= width {
                stats[pos] -= 1;
            }
            pos += gs.n_gaps[i + 1] as usize + 1;
        }
    }
}

/// Remove all-gap columns and build `column_mapping` (0-based guard + surviving 1-based cols).
fn condense(seqs: &mut [GappedSeq], col_map: &mut Vec<i32>) {
    if seqs.is_empty() {
        col_map.clear();
        return;
    }
    let width = seqs[0].gapped_size;
    let card = seqs.len();
    let mut gap_stats = Vec::new();
    get_gap_stats(seqs, width, &mut gap_stats);

    let mut is_empty = vec![false; width + 1];
    let mut any_empty = false;
    col_map.clear();
    col_map.push(0);
    for c in 1..=width {
        if gap_stats[c] == card {
            is_empty[c] = true;
            any_empty = true;
        } else {
            col_map.push(c as i32);
        }
    }
    if !any_empty {
        return;
    }

    // Prefix sum of non-empty columns
    let mut old_to_new = vec![0u32; width + 1];
    let mut new_c = 0u32;
    for c in 1..=width {
        if !is_empty[c] {
            new_c += 1;
        }
        old_to_new[c] = new_c;
    }
    let new_width = new_c as usize;

    for gs in seqs.iter_mut() {
        if gs.symbols.is_empty() {
            gs.n_gaps[0] = new_width as u32;
            gs.gapped_size = new_width;
            continue;
        }
        let mut old_pos = gs.n_gaps[0] as usize + 1;
        let mut prev_new = old_to_new[old_pos];
        gs.n_gaps[0] = prev_new - 1;
        for i in 1..gs.symbols.len() {
            old_pos += gs.n_gaps[i] as usize + 1;
            let cur_new = old_to_new[old_pos];
            gs.n_gaps[i] = cur_new - prev_new - 1;
            prev_new = cur_new;
        }
        gs.n_gaps[gs.symbols.len()] = new_width as u32 - prev_new;
        gs.gapped_size = new_width;
    }
}

/// Exact FAMSA2 OptimizeGaps on a materialized set of GappedSeqs.
fn optimize_gaps(seqs: &mut [GappedSeq], params: &Params) {
    if !params.enable_gap_optimization || seqs.is_empty() {
        return;
    }
    let width = seqs[0].gapped_size;
    let n_seq = seqs.len();
    if width < 3 {
        return;
    }

    // Transposed gap bitmap: trans[col * n_seq + j] == 1 if gap, 0 if residue (1-based col)
    let mut trans = vec![1u8; (width + 1) * n_seq];
    let mut boundaries = vec![1u8; width + 1];

    for (i, gs) in seqs.iter().enumerate() {
        let mut pos = 1usize + gs.n_gaps[0] as usize;
        for j in 0..gs.symbols.len() {
            trans[pos * n_seq + i] = 0;
            if gs.n_gaps[j + 1] == 0 {
                boundaries[pos] = 0;
            }
            pos += 1 + gs.n_gaps[j + 1] as usize;
        }
    }

    let mut exch_cols: Vec<usize> = Vec::new();
    for (c, &b) in boundaries.iter().enumerate().take(width).skip(1) {
        if b != 0 {
            exch_cols.push(c);
        }
    }
    if exch_cols.is_empty() {
        return;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ExchType {
        Left,
        Right,
        Both,
        BothNotExtend,
        BothToLeft,
        BothToRight,
        None,
    }

    let mut max_possible_col = width;
    let mut exch_type = vec![ExchType::None; n_seq];
    let mut exch_ranges = vec![(0usize, 0usize); n_seq];
    let mut modified = false;

    while let Some(curr_col) = exch_cols.pop() {
        if curr_col + 2 > max_possible_col {
            continue;
        }

        for j in 0..n_seq {
            let g_l = trans[curr_col * n_seq + j] != 0;
            let g_r = trans[(curr_col + 1) * n_seq + j] != 0;
            if g_l && g_r {
                exch_type[j] = ExchType::Both;
                exch_ranges[j] = (1, 1);
            } else if g_l {
                exch_type[j] = ExchType::Left;
                exch_ranges[j] = (1, 0);
            } else if g_r {
                exch_type[j] = ExchType::Right;
                exch_ranges[j] = (0, 1);
            } else {
                exch_type[j] = ExchType::None;
                exch_ranges[j] = (0, 0);
            }
        }

        // Expand left
        let mut left_side = 2usize;
        while curr_col + 1 > left_side {
            let ex_col = curr_col + 1 - left_side;
            let row = &trans[ex_col * n_seq..(ex_col + 1) * n_seq];
            let mut stop = false;
            for j in 0..n_seq {
                match exch_type[j] {
                    ExchType::Left => {
                        if row[j] != 0 {
                            exch_ranges[j].0 = left_side;
                        } else {
                            stop = true;
                        }
                    }
                    ExchType::Both => {
                        if row[j] != 0 {
                            exch_ranges[j].0 = left_side;
                        } else {
                            exch_type[j] = ExchType::BothNotExtend;
                        }
                    }
                    _ => {}
                }
            }
            if stop {
                break;
            }
            left_side += 1;
        }

        for t in &mut exch_type {
            if *t == ExchType::BothNotExtend {
                *t = ExchType::Both;
            }
        }

        // Expand right
        let mut right_side = 2usize;
        while curr_col + right_side < max_possible_col {
            let ex_col = curr_col + right_side;
            let row = &trans[ex_col * n_seq..(ex_col + 1) * n_seq];
            let mut stop = false;
            for j in 0..n_seq {
                match exch_type[j] {
                    ExchType::Right => {
                        if row[j] != 0 {
                            exch_ranges[j].1 = right_side;
                        } else {
                            stop = true;
                        }
                    }
                    ExchType::Both => {
                        if row[j] != 0 {
                            exch_ranges[j].1 = right_side;
                        } else {
                            exch_type[j] = ExchType::BothNotExtend;
                        }
                    }
                    _ => {}
                }
            }
            if stop {
                break;
            }
            right_side += 1;
        }

        for t in &mut exch_type {
            if *t == ExchType::BothNotExtend {
                *t = ExchType::Both;
            }
        }

        let mut profitable = true;
        for j in 0..n_seq {
            if exch_type[j] == ExchType::Both {
                if exch_ranges[j].0 < left_side - 1 && exch_ranges[j].1 < right_side - 1 {
                    profitable = false;
                    break;
                } else if exch_ranges[j].0 >= left_side - 1 && exch_ranges[j].1 >= right_side - 1 {
                    // stays Both
                } else if exch_ranges[j].0 >= left_side - 1 {
                    exch_type[j] = ExchType::BothToLeft;
                } else {
                    exch_type[j] = ExchType::BothToRight;
                }
            }
        }
        if !profitable {
            continue;
        }
        if curr_col <= left_side || curr_col + right_side >= width {
            continue;
        }

        let left_col = curr_col - (left_side - 1);
        let right_col = curr_col + right_side;
        let row_l = &trans[left_col * n_seq..(left_col + 1) * n_seq];
        let row_r = &trans[right_col * n_seq..(right_col + 1) * n_seq];

        let mut balance = 0i32;
        for j in 0..n_seq {
            match exch_type[j] {
                ExchType::Left => {
                    if row_l[j] == 0 {
                        balance -= 1;
                    }
                    if row_r[j] == 0 {
                        balance += 1;
                    }
                }
                ExchType::Right => {
                    if row_r[j] == 0 {
                        balance -= 1;
                    }
                    if row_l[j] == 0 {
                        balance += 1;
                    }
                }
                ExchType::BothToLeft => {
                    if row_r[j] == 0 {
                        balance += 1;
                    }
                }
                ExchType::BothToRight => {
                    if row_l[j] == 0 {
                        balance += 1;
                    }
                }
                _ => {}
            }
        }

        if balance < 0 {
            // Apply column block swap on dense representation of affected sequences
            let l_len = left_side - 1;
            let r_len = right_side - 1;
            let seg_start = left_col + 1;
            let seg_end = right_col - 1; // inclusive, length = l_len + r_len

            for j in 0..n_seq {
                let do_swap = matches!(
                    exch_type[j],
                    ExchType::Left | ExchType::BothToLeft | ExchType::Right | ExchType::BothToRight
                );
                if do_swap {
                    let mut dense = Vec::with_capacity(width);
                    seqs[j].decode_symbols(&mut dense);
                    // Rotate [seg_start-1 .. seg_end] left by l_len (moves left block to right, right block to left)
                    dense[(seg_start - 1)..seg_end].rotate_left(l_len);
                    // Re-encode n_gaps
                    let mut ng_idx = 0usize;
                    let mut run = 0u32;
                    for &sym in &dense {
                        if sym == GAP_SYM {
                            run += 1;
                        } else {
                            seqs[j].n_gaps[ng_idx] = run;
                            ng_idx += 1;
                            run = 0;
                        }
                    }
                    seqs[j].n_gaps[ng_idx] = run;
                }
            }
            let _ = r_len;
            max_possible_col = left_col;
            modified = true;
        }
    }
    let _ = modified;
}

/// Exact FAMSA2 Sum-of-Pairs Total Score (matching CProfile::CalculateTotalScore).
pub fn calculate_total_score(
    profile: &Profile,
    seqs: &[GappedSeq],
    params: &Params,
    scratch: &mut RefineScratch,
) -> i64 {
    if !params.enable_total_score_calculation {
        return 0;
    }
    let width = profile.width;
    let size = seqs.len() as i64;
    let sm = params.matrix_type.table();

    let mut score = 0i64;
    let mut n_gap_open = 0i64;
    let mut n_gap_term_open = 0i64;
    let mut n_gap_ext = 0i64;
    let mut n_gap_term_ext = 0i64;

    for i in 1..=width {
        let c = &profile.counters[i];
        for c1 in 0..NO_AMINOACIDS {
            let cnt1 = c[c1] as i64;
            if cnt1 != 0 {
                for c2 in (c1 + 1)..NO_AMINOACIDS {
                    let cnt2 = c[c2] as i64;
                    if cnt2 != 0 {
                        score += sm[c1][c2] * cnt1 * cnt2;
                    }
                }
                score += sm[c1][c1] * cnt1 * (cnt1 - 1) / 2;
            }
        }
        let n_gaps = (c[GAP_OPEN] + c[GAP_EXT]) as i64;
        let n_gaps_term = (c[GAP_TERM_OPEN] + c[GAP_TERM_EXT]) as i64;
        let n_sym = size - n_gaps - n_gaps_term;
        n_gap_ext += n_sym * n_gaps;
        n_gap_term_ext += n_sym * n_gaps_term;
    }

    if width == 0 {
        return score;
    }

    // Triangular indexing for gap_matrix[len][pos] (1 <= len <= width, 1 <= pos <= width - len + 1)
    let mut row_offsets = vec![0usize; width + 2];
    let mut off = 0usize;
    for (len, slot) in row_offsets.iter_mut().enumerate().take(width + 1).skip(1) {
        *slot = off;
        off += width + 2 - len; // index 0..=width-len+1
    }
    scratch.gap_matrix.resize(off, 0);
    scratch.gap_ranges.resize(off, 0);
    scratch.gap_len_active.clear();
    scratch.gap_len_active.resize(width + 1, false);
    scratch.gap_positions.clear();

    for gs in seqs {
        let mut seq_pos = 1usize;
        for &gl in &gs.n_gaps {
            let gap_len = gl as usize;
            if gap_len > 0 {
                let r_off = row_offsets[gap_len];
                if !scratch.gap_len_active[gap_len] {
                    scratch.gap_len_active[gap_len] = true;
                    let slice = &mut scratch.gap_matrix[r_off..r_off + (width - gap_len + 2)];
                    slice.fill(0);
                }
                let cell = &mut scratch.gap_matrix[r_off + seq_pos];
                if *cell == 0 {
                    scratch.gap_positions.push((gap_len, seq_pos));
                }
                *cell += 1;
                seq_pos += gap_len + 1;
            } else {
                seq_pos += 1;
            }
        }
    }

    // gap_ranges[1]
    {
        let r1 = row_offsets[1];
        if scratch.gap_len_active[1] {
            for i in 1..=width {
                scratch.gap_ranges[r1 + i] = scratch.gap_matrix[r1 + i];
            }
        } else {
            for i in 1..=width {
                scratch.gap_ranges[r1 + i] = 0;
            }
        }
    }
    // gap_ranges[2]
    if width >= 2 {
        let r1 = row_offsets[1];
        let r2 = row_offsets[2];
        let active1 = scratch.gap_len_active[1];
        let active2 = scratch.gap_len_active[2];
        for i in 1..=(width - 1) {
            let g1 = if active1 {
                scratch.gap_matrix[r1 + i] + scratch.gap_matrix[r1 + i + 1]
            } else {
                0
            };
            let g2 = if active2 { scratch.gap_matrix[r2 + i] } else { 0 };
            scratch.gap_ranges[r2 + i] = g1 + g2;
        }
    }
    // gap_ranges[3..=width]: disjoint slice split enables LLVM AVX2 auto-vectorization.
    for len in 3..=width {
        let r_dst = row_offsets[len];
        let r_m1 = row_offsets[len - 1];
        let r_m2 = row_offsets[len - 2];
        let active = scratch.gap_len_active[len];
        let limit = width - len + 1;
        let (prev, rest) = scratch.gap_ranges.split_at_mut(r_dst);
        let dst = &mut rest[1..=limit];
        let m1_a = &prev[r_m1 + 1..r_m1 + 1 + limit];
        let m1_b = &prev[r_m1 + 2..r_m1 + 2 + limit];
        let m2_b = &prev[r_m2 + 2..r_m2 + 2 + limit];
        if active {
            let mat = &scratch.gap_matrix[r_dst + 1..r_dst + 1 + limit];
            for i in 0..limit {
                dst[i] = m1_a[i] + m1_b[i] - m2_b[i] + mat[i];
            }
        } else {
            for i in 0..limit {
                dst[i] = m1_a[i] + m1_b[i] - m2_b[i];
            }
        }
    }

    let total_all = scratch.gap_ranges[row_offsets[width] + 1] as i64;
    for &(len, pos) in &scratch.gap_positions {
        let mut n_inside = total_all;
        if len > 2 {
            n_inside += scratch.gap_ranges[row_offsets[len - 2] + pos + 1] as i64;
        }
        if pos + len > 2 {
            n_inside -= scratch.gap_ranges[row_offsets[pos + len - 2] + 1] as i64;
        }
        if pos < width {
            n_inside -= scratch.gap_ranges[row_offsets[width - pos] + pos + 1] as i64;
        }
        let cur_n = scratch.gap_matrix[row_offsets[len] + pos] as i64;
        n_inside -= cur_n;

        if pos == 1 || pos + len - 1 == width {
            n_gap_term_open += (size - cur_n - n_inside) * cur_n;
        } else {
            n_gap_open += (size - cur_n - n_inside) * cur_n;
        }
    }

    n_gap_ext -= n_gap_open;
    n_gap_term_ext -= n_gap_term_open;

    score += n_gap_ext * params.gap_ext
        + n_gap_open * params.gap_open
        + n_gap_term_ext * params.gap_term_ext
        + n_gap_term_open * params.gap_term_open;

    score
}

/// Exact FAMSA2 Iterative Refinement (RefineAlignment with MT19937(5489)).
pub fn refine_alignment(seqs: &mut Vec<GappedSeq>, params: &Params) {
    if params.refinement_mode == RefineMode::Off
        || (params.refinement_mode == RefineMode::Auto && seqs.len() > params.thr_refinement)
        || seqs.len() < 2
    {
        return;
    }

    let mut rng = Mt19937::new(5489);
    let n_seq = seqs.len();
    let mut n_ref = params.n_refinements;
    if n_ref > 2 * n_seq {
        n_ref = 2 * n_seq;
    }
    if n_ref > 0 && n_ref < 100 && n_seq < 100 {
        n_ref = 100;
    }
    if n_ref == 0 {
        return;
    }

    let mut scratch = RefineScratch::default();
    let mut cur_prof = Profile::from_gapped_seqs(seqs, params);
    let mut prev_total_score = calculate_total_score(&cur_prof, seqs, params, &mut scratch);

    seqs.sort_by(|a, b| a.id.cmp(&b.id));

    let mut gap_stats: Vec<usize> = Vec::new();
    let mut valid_gap_stats = false;
    let mut dest_prof_id: Vec<u8> = Vec::with_capacity(n_seq);
    let mut old_dest_prof_ids: Vec<Vec<u8>> = Vec::new();
    let mut col_map1: Vec<i32> = Vec::new();
    let mut col_map2: Vec<i32> = Vec::new();

    let mut i_succ_ref = 0usize;
    let mut i_ref = 0usize;

    while i_succ_ref < n_ref && i_ref < 20 * n_ref {
        i_ref += 1;

        let width = seqs[0].gapped_size;
        dest_prof_id.clear();
        if !valid_gap_stats {
            get_gap_stats(seqs, width, &mut gap_stats);
            valid_gap_stats = true;
        }

        let mut tmp: Vec<(usize, usize)> = Vec::new();
        for (c, &gs) in gap_stats.iter().enumerate().take(width + 1).skip(1) {
            let x = gs.min(n_seq - gs);
            if x > 0 {
                tmp.push((c, x));
            }
        }
        tmp.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        if tmp.is_empty() {
            // RefineRandom
            for _ in 0..n_seq {
                dest_prof_id.push((rng.next_u32() % 2) as u8);
            }
            let c0 = dest_prof_id.iter().filter(|&&v| v == 0).count();
            if c0 == 0 || c0 == n_seq {
                let id = (rng.next_u32() as usize) % n_seq;
                dest_prof_id[id] ^= 1;
            }
        } else {
            let col_id = tmp[(rng.next_u32() as usize) % tmp.len()].0;
            let mut first_id = 0u8;
            let mut second_id = 1u8;
            if seqs[0].get_symbol_1based(col_id) == GAP_SYM {
                std::mem::swap(&mut first_id, &mut second_id);
            }
            for gs in seqs.iter() {
                if gs.get_symbol_1based(col_id) == GAP_SYM {
                    dest_prof_id.push(first_id);
                } else {
                    dest_prof_id.push(second_id);
                }
            }
        }

        if old_dest_prof_ids.iter().any(|old| old == &dest_prof_id) {
            continue;
        }

        let mut seqs1: Vec<GappedSeq> = Vec::new();
        let mut seqs2: Vec<GappedSeq> = Vec::new();
        for (i, &d) in dest_prof_id.iter().enumerate() {
            if d != 0 {
                seqs1.push(seqs[i].clone());
            } else {
                seqs2.push(seqs[i].clone());
            }
        }

        condense(&mut seqs1, &mut col_map1);
        condense(&mut seqs2, &mut col_map2);

        let p1 = Profile::from_gapped_seqs(&seqs1, params);
        let p2 = Profile::from_gapped_seqs(&seqs2, params);

        optimize_gaps(&mut seqs1, params);
        optimize_gaps(&mut seqs2, params);

        let (merged_prof, path, swapped) = align_two_profiles(
            &p1,
            &p2,
            params,
            Some(&col_map1),
            Some(&col_map2),
            &mut scratch.dp,
        );

        let mut new_seqs = apply_path_to_gapped_seqs(&seqs1, &seqs2, &path, swapped);
        new_seqs.sort_by(|a, b| a.id.cmp(&b.id));

        let same = new_seqs.len() == seqs.len()
            && new_seqs.iter().zip(seqs.iter()).all(|(a, b)| a.eq_alignment(b));

        if !same {
            let new_score = calculate_total_score(&merged_prof, &new_seqs, params, &mut scratch);
            if new_score >= prev_total_score {
                prev_total_score = new_score;
                *seqs = new_seqs;
                cur_prof = merged_prof;
                old_dest_prof_ids.clear();
                valid_gap_stats = false;
            }
        }

        old_dest_prof_ids.push(dest_prof_id.clone());
        i_succ_ref += 1;
    }
    let _ = cur_prof;
}

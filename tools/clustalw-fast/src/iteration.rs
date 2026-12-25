use crate::dist_matrix::SymMatrix;
use crate::io::{AlignmentData, SeqRecord};
use crate::matrices::get_aln_score_matrix;
use crate::params::{ClusterAlg, IterationMode, UserParams, GAP_POS1, GAP_POS2, INT_SCALE_FACTOR, MAX_AA};
use crate::profile_align::align_two_profiles;
use crate::tree_nj::{format_phylip_tree_nj, generate_nj_tree, GuideTree};
use crate::tree_upgma::run_upgma;

pub fn objective_score(aln: &AlignmentData, params: &UserParams) -> i64 {
    let n = aln.num_seqs();
    if n < 2 {
        return 0;
    }
    let matrix = get_aln_score_matrix();

    // Normalised sequence weights
    let mut sum_w = 0i32;
    let w_len = aln.seq_weights.len().saturating_sub(1).min(n);
    for i in 0..w_len {
        sum_w += aln.seq_weights[i];
    }
    let mut norm_w = vec![0.0f32; n];
    if sum_w > 0 {
        for (dst, &w) in norm_w.iter_mut().zip(aln.seq_weights.iter()).take(w_len) {
            *dst = (w as f32) / (sum_w as f32);
        }
    } else {
        for w in &mut norm_w {
            *w = 1.0 / (n as f32);
        }
    }

    let mut score_total = 0.0f32;
    for s1 in 1..=n {
        let w1 = norm_w[s1 - 1];
        let a = &aln.seqs[s1 - 1].encoded;
        let len1 = a.len().saturating_sub(1);
        for s2 in (s1 + 1)..=n {
            let w2 = norm_w[s2 - 1];
            let b = &aln.seqs[s2 - 1].encoded;
            let len2 = b.len().saturating_sub(1);
            if len1 != len2 || len1 == 0 {
                continue;
            }
            let mut col_start = 1usize;
            for c in 1..len1 {
                let g1 = a[c] == GAP_POS1 || a[c] == GAP_POS2 || (a[c] as usize) > MAX_AA;
                let g2 = b[c] == GAP_POS1 || b[c] == GAP_POS2 || (b[c] as usize) > MAX_AA;
                if !g1 || !g2 {
                    col_start = c;
                    break;
                }
            }
            let mut col_end = len1;
            for c in (1..=len1).rev() {
                let g1 = a[c] == GAP_POS1 || a[c] == GAP_POS2 || (a[c] as usize) > MAX_AA;
                let g2 = b[c] == GAP_POS1 || b[c] == GAP_POS2 || (b[c] as usize) > MAX_AA;
                if !g1 || !g2 {
                    col_end = c;
                    break;
                }
            }

            let mut letters = 0.0f32;
            let mut gaps = 0.0f32;
            let mut in_g1 = false;
            let mut in_g2 = false;
            for c in col_start..=col_end {
                let r1 = a[c] as usize;
                let r2 = b[c] as usize;
                letters += matrix[r1][r2] as f32;
                let g1 = a[c] == GAP_POS1 || a[c] == GAP_POS2 || r1 > MAX_AA;
                let g2 = b[c] == GAP_POS1 || b[c] == GAP_POS2 || r2 > MAX_AA;
                if g1 && g2 {
                    continue;
                }
                if g1 {
                    if !in_g1 {
                        gaps += params.gap_open;
                        in_g1 = true;
                    } else {
                        gaps += params.gap_ext;
                    }
                    continue;
                } else if g2 {
                    if !in_g2 {
                        gaps += params.gap_open;
                        in_g2 = true;
                    } else {
                        gaps += params.gap_ext;
                    }
                    continue;
                }
                in_g1 = false;
                in_g2 = false;
            }
            score_total += (w1 * w2) * (letters + gaps);
        }
    }

    score_total as i64
}

fn remove_gap_only_cols(seqs: &mut [Vec<u8>]) {
    if seqs.is_empty() {
        return;
    }
    let max_len = seqs.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
    let mut keep = Vec::with_capacity(max_len);
    for col in 1..=max_len {
        let mut all_gap = true;
        for s in seqs.iter() {
            if col < s.len() {
                let v = s[col];
                if v != GAP_POS1 && v != GAP_POS2 && (v as usize) <= MAX_AA {
                    all_gap = false;
                    break;
                }
            }
        }
        if !all_gap {
            keep.push(col);
        }
    }
    for s in seqs.iter_mut() {
        let mut ns = Vec::with_capacity(keep.len() + 1);
        ns.push(0);
        for &c in &keep {
            ns.push(if c < s.len() { s[c] } else { GAP_POS1 });
        }
        *s = ns;
    }
}

pub fn remove_first_iterate(aln: &mut AlignmentData, params: &UserParams) -> Result<(), String> {
    let n = aln.num_seqs();
    if n <= 2 {
        return Ok(());
    }
    let mut no_iter_params = params.clone();
    no_iter_params.iteration = IterationMode::None;

    let mut best_score = objective_score(aln, &no_iter_params);
    let mut best_aln = aln.clone();
    let mut improved_any = false;

    for _iter in 0..params.num_iterations {
        let mut improved_round = false;
        for i in 0..n {
            // Reorder: sequence i as profile1 (1 seq), rest as profile2 (n-1 seqs)
            let mut cand = aln.clone();
            let picked = cand.seqs.remove(i);
            cand.seqs.insert(0, picked);

            // Remove gap-only columns from profile1 and profile2 separately
            let mut p1_vecs = vec![cand.seqs[0].encoded.clone()];
            remove_gap_only_cols(&mut p1_vecs);
            cand.seqs[0].encoded = p1_vecs.pop().unwrap();

            let mut p2_vecs: Vec<Vec<u8>> = cand.seqs[1..].iter().map(|s| s.encoded.clone()).collect();
            remove_gap_only_cols(&mut p2_vecs);
            for (k, v) in p2_vecs.into_iter().enumerate() {
                cand.seqs[1 + k].encoded = v;
            }

            // Calculate simple distance matrix directly from cand (matching Iteration.cpp)
            let mut full_dm = SymMatrix::new(n);
            for a in 1..=n {
                for b in (a + 1)..=n {
                    let dscore = cand.countid(a, b) as f64;
                    full_dm.set(a, b, (100.0 - dscore) / 100.0);
                }
            }

            let mut sub_aln = AlignmentData {
                seqs: cand.seqs[1..].to_vec(),
                seq_weights: vec![0; n],
                output_index: (1..n).collect(),
                max_names: cand.max_names,
                max_aln_len: cand.max_aln_len,
            };
            sub_aln.calculate_max_lengths();
            let mut sub_dm = SymMatrix::new(n - 1);
            for a in 1..=(n - 1) {
                for b in (a + 1)..=(n - 1) {
                    sub_dm.set(a, b, full_dm.get(a + 1, b + 1));
                }
            }

            let p2_weights = if params.cluster_alg == ClusterAlg::Upgma {
                let res = run_upgma(&sub_dm, &sub_aln, params.no_weights, params.distance_tree);
                full_dm.make_similarity_matrix();
                res.seq_weights
            } else {
                let mut dm_work = sub_dm.clone();
                let mut tree = generate_nj_tree(&mut dm_work, 1, n - 1);
                let newick = format_phylip_tree_nj(
                    &mut tree,
                    &sub_aln,
                    &sub_dm,
                    1,
                    n - 1,
                    None,
                    &[],
                    true,
                );
                let gt = GuideTree::from_newick(&newick, &sub_aln)?;
                let sw = gt.calc_seq_weights(n - 1, params.no_weights);
                let mut sim_sub = SymMatrix::new(n - 1);
                gt.calc_similarities(n - 1, &mut sim_sub);
                for a in 1..=(n - 1) {
                    for b in (a + 1)..=(n - 1) {
                        full_dm.set(a + 1, b + 1, sim_sub.get(a, b));
                    }
                }
                sw
            };

            // Initial equal-weight alignment (MSA::calcPairwiseForProfileAlign)
            let eq_w = (INT_SCALE_FACTOR / (n as i32)).max(1);
            let mut init_params = no_iter_params.clone();
            init_params.distance_tree = false;
            let init_g1 = vec![(1usize, cand.seqs[0].encoded.clone(), eq_w)];
            let init_g2: Vec<(usize, Vec<u8>, i32)> = (2..=n)
                .map(|id| (id, cand.seqs[id - 1].encoded.clone(), eq_w))
                .collect();
            let dummy_dm = SymMatrix::new(n);
            let (_, init_o1, init_o2) =
                align_two_profiles(&init_g1, &init_g2, &dummy_dm, &init_params)?;

            let mut tmp_aln = cand.clone();
            for (id, enc) in init_o1.into_iter().chain(init_o2.into_iter()) {
                tmp_aln.seqs[id - 1].encoded = enc;
            }
            for a in 1..=n {
                for b in (a + 1)..=n {
                    let d = tmp_aln.countid(a, b) as f64;
                    full_dm.set(a, b, d);
                }
            }

            // Compute final profile weights (MSA::doProfileAlign)
            let mut w_fin = vec![0i32; n + 1];
            let mut max1 = 0i32;
            for j in 2..=n {
                let s = full_dm.get(1, j) as i32;
                if s > max1 {
                    max1 = s;
                }
            }
            w_fin[0] = max1 * INT_SCALE_FACTOR;
            for j in 1..n {
                let s = full_dm.get(j + 1, 1) as i32;
                w_fin[j] = s * p2_weights[j - 1];
            }
            let mut sum_w: i32 = w_fin[..n].iter().sum();
            if sum_w == 0 {
                for w in w_fin.iter_mut().take(n) {
                    *w = 1;
                }
                sum_w = n as i32;
            }
            for w in w_fin.iter_mut().take(n) {
                *w = (*w * INT_SCALE_FACTOR) / sum_w;
                if *w < 1 {
                    *w = 1;
                }
            }

            let fin_g1 = vec![(1usize, cand.seqs[0].encoded.clone(), w_fin[0])];
            let fin_g2: Vec<(usize, Vec<u8>, i32)> = (2..=n)
                .map(|id| (id, cand.seqs[id - 1].encoded.clone(), w_fin[id - 1]))
                .collect();
            let (_, fin_o1, fin_o2) =
                align_two_profiles(&fin_g1, &fin_g2, &full_dm, &no_iter_params)?;
            for (id, enc) in fin_o1.into_iter().chain(fin_o2.into_iter()) {
                cand.seqs[id - 1].encoded = enc;
            }
            cand.calculate_max_lengths();

            let sc = objective_score(&cand, &no_iter_params);
            if sc < best_score {
                best_score = sc;
                best_aln = cand;
                improved_round = true;
                improved_any = true;
            }
        }
        if !improved_round {
            break;
        }
    }

    if improved_any {
        for s in &mut aln.seqs {
            if let Some(found) = best_aln.seqs.iter().find(|b| b.unique_id == s.unique_id) {
                s.encoded = found.encoded.clone();
            }
        }
        aln.calculate_max_lengths();
    }
    Ok(())
}

pub fn iterate_tree_node(
    out1: &mut [(usize, Vec<u8>)],
    out2: &mut [(usize, Vec<u8>)],
    params: &UserParams,
) -> Result<(), String> {
    let total = out1.len() + out2.len();
    if total <= 2 {
        return Ok(());
    }
    let mut seqs = Vec::with_capacity(total);
    for (idx, (id, enc)) in out1.iter().chain(out2.iter()).enumerate() {
        seqs.push(SeqRecord {
            name: format!("S{}", idx + 1),
            title: String::new(),
            encoded: enc.clone(),
            raw_chars: Vec::new(),
            unique_id: *id,
        });
    }
    let mut sub = AlignmentData {
        seqs,
        seq_weights: vec![(INT_SCALE_FACTOR / (total as i32)).max(1); total + 1],
        output_index: (1..=total).collect(),
        max_names: 8,
        max_aln_len: 0,
    };
    sub.calculate_max_lengths();
    remove_first_iterate(&mut sub, params)?;
    for (id, enc) in out1.iter_mut().chain(out2.iter_mut()) {
        if let Some(s) = sub.seqs.iter().find(|r| r.unique_id == *id) {
            *enc = s.encoded.clone();
        }
    }
    Ok(())
}

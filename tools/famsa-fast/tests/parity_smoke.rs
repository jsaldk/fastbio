use famsa_fast::cuda_loader::CudaBackend;
use famsa_fast::lcs::{
    calc_dist_f64, calc_pid_f32, famsa_cpu_build_bitmasks_u64, famsa_cpu_build_pair_masks_u128,
    famsa_cpu_dp_row_profprof, famsa_cpu_dp_row_profprof_avx2, famsa_cpu_dp_row_profprof_avx512,
    famsa_cpu_dp_row_profprof_scalar, famsa_cpu_dp_row_seqprof, famsa_cpu_dp_row_seqprof_avx2,
    famsa_cpu_dp_row_seqprof_avx512, famsa_cpu_dp_row_seqprof_scalar, famsa_cpu_dp_row_seqseq,
    famsa_cpu_dp_row_seqseq_avx2, famsa_cpu_dp_row_seqseq_avx512, famsa_cpu_dp_row_seqseq_scalar,
    famsa_cpu_lcs_one_vs_many, famsa_cpu_lcs_one_vs_many_pm, famsa_cpu_lcs_scalar,
};
use famsa_fast::params::{DistanceMeasure, GuideTreeHeuristic, GuideTreeMethod, MedoidParams, Params};
use famsa_fast::profile::{run_progressive_alignment, run_progressive_alignment_with_info};
use famsa_fast::refine::refine_alignment;
use famsa_fast::sequence::{sort_sequences, GappedSeq, Sequence};
use famsa_fast::tree::{build_guide_tree, build_guide_tree_checked};
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn make_seq(id: &str, raw: &[u8], idx: usize) -> Sequence {
    let mut data = Vec::with_capacity(raw.len());
    let mut uppercase = Vec::with_capacity(raw.len());
    for &b in raw {
        let c = famsa_fast::sequence::CHAR_LUT[b as usize];
        data.push(if c == 255 { 22 } else { c });
        uppercase.push(true);
    }
    Sequence {
        id: format!(">{}", id),
        original_no: idx,
        sequence_no: idx,
        data,
        uppercase,
        extra_symbols: Vec::new(),
    }
}

#[test]
fn lcs_simd_matches_scalar_multiword() {
    let q_bytes = b"ARNDCQEGHILKMFPSTWYVARNDCQEGHILKMFPSTWYVARNDCQEGHILKMFPSTWYVARNDCQEGHILKMFPSTWYV";
    let q = make_seq("q", q_bytes, 0);
    let mut targets = Vec::new();
    for k in 0..17 {
        let mut s = q_bytes.to_vec();
        if k % 2 == 0 {
            s.rotate_left(k);
        } else {
            s.truncate(20 + k * 3);
        }
        targets.push(make_seq(&format!("t{}", k), &s, k + 1));
    }

    let w = (q.data.len() as u32).div_ceil(64).max(1);
    let mut u_buf = vec![0u64; 25 * w as usize];
    unsafe {
        famsa_cpu_build_bitmasks_u64(q.data.as_ptr(), q.data.len() as u32, u_buf.as_mut_ptr(), w);
    }

    let ptrs: Vec<*const u8> = targets.iter().map(|t| t.data.as_ptr()).collect();
    let lens: Vec<u32> = targets.iter().map(|t| t.data.len() as u32).collect();
    let mut out_scalar = vec![0u32; targets.len()];
    let mut out_simd = vec![0u32; targets.len()];

    unsafe {
        famsa_cpu_lcs_scalar(
            u_buf.as_ptr(),
            w,
            ptrs.as_ptr(),
            lens.as_ptr(),
            targets.len() as u32,
            out_scalar.as_mut_ptr(),
        );
        famsa_cpu_lcs_one_vs_many(
            u_buf.as_ptr(),
            w,
            ptrs.as_ptr(),
            lens.as_ptr(),
            targets.len() as u32,
            out_simd.as_mut_ptr(),
        );
    }
    assert_eq!(out_scalar, out_simd);
    assert_eq!(out_simd[0], q.data.len() as u32);
}

#[test]
fn lcs_pair_mask_matches_scalar_across_widths() {
    let alphabet = b"ARNDCQEGHILKMFPSTWYVBZX*";
    for w_target in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15] {
        let q_len = (w_target - 1) * 64 + 17;
        let q_raw: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + w_target) % alphabet.len()]).collect();
        let q = make_seq("q", &q_raw, 0);
        let mut targets = Vec::new();
        for k in 0..19usize {
            let t_len = (q_len / 2 + k * 7).max(5);
            let t_raw: Vec<u8> = (0..t_len)
                .map(|i| alphabet[(i * 5 + k * 3 + w_target) % alphabet.len()])
                .collect();
            targets.push(make_seq(&format!("t{k}"), &t_raw, k + 1));
        }
        let w = (q.data.len() as u32).div_ceil(64).max(1);
        let mut u_buf = vec![0u64; 25 * w as usize];
        let mut pair_buf = vec![0u64; 24 * 24 * (w as usize) * 2];
        unsafe {
            famsa_cpu_build_bitmasks_u64(q.data.as_ptr(), q.data.len() as u32, u_buf.as_mut_ptr(), w);
            famsa_cpu_build_pair_masks_u128(u_buf.as_ptr(), w, pair_buf.as_mut_ptr());
        }
        let ptrs: Vec<*const u8> = targets.iter().map(|t| t.data.as_ptr()).collect();
        let lens: Vec<u32> = targets.iter().map(|t| t.data.len() as u32).collect();
        let mut out_scalar = vec![0u32; targets.len()];
        let mut out_direct = vec![0u32; targets.len()];
        let mut out_pm = vec![0u32; targets.len()];
        unsafe {
            famsa_cpu_lcs_scalar(
                u_buf.as_ptr(), w, ptrs.as_ptr(), lens.as_ptr(),
                targets.len() as u32, out_scalar.as_mut_ptr(),
            );
            famsa_cpu_lcs_one_vs_many(
                u_buf.as_ptr(), w, ptrs.as_ptr(), lens.as_ptr(),
                targets.len() as u32, out_direct.as_mut_ptr(),
            );
            famsa_cpu_lcs_one_vs_many_pm(
                u_buf.as_ptr(), pair_buf.as_ptr(), w, ptrs.as_ptr(), lens.as_ptr(),
                targets.len() as u32, out_pm.as_mut_ptr(),
            );
        }
        assert_eq!(out_scalar, out_direct, "direct SIMD LCS mismatch at W={w}");
        assert_eq!(out_scalar, out_pm, "pair-mask LCS mismatch at W={w}");
    }
}

#[test]
fn dp_row_simd_matches_scalar_with_ties() {
    let n = 67usize; // odd tail length across AVX2 (4) and AVX-512 (8)
    let mut prev_d = vec![0i64; n];
    let mut prev_h = vec![0i64; n];
    let mut prev_v = vec![0i64; n];
    let mut t_row = vec![0i64; n];
    let mut g2 = vec![0i64; n];
    let mut p2_n = vec![0i64; n];
    let mut h_s = vec![0i64; n];
    let mut h_c = vec![0i64; n];
    let mut v_s = vec![0i64; n];
    let mut v_c = vec![0i64; n];

    // Seed with deterministic pseudo-random + deliberate tie patterns (equal d/h/v values)
    let mut st = 0x1234_5678_9abc_def0u64;
    let mut next_i64 = || -> i64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 33) as i64) - (1i64 << 30)
    };
    for j in 0..n {
        if j % 5 == 0 {
            let v = (next_i64() % 1000) * 100;
            prev_d[j] = v;
            prev_h[j] = v;
            prev_v[j] = v;
        } else {
            prev_d[j] = (next_i64() % 5000) * 100;
            prev_h[j] = (next_i64() % 5000) * 100;
            prev_v[j] = (next_i64() % 5000) * 100;
        }
        t_row[j] = (next_i64() % 2000) * 100;
        g2[j] = if j % 3 == 0 { 0 } else { (next_i64() % 50) * 100 };
        p2_n[j] = ((j as i64) * 7 + 1) % 37;
        h_s[j] = -14850 * p2_n[j];
        h_c[j] = -1250 * p2_n[j];
        v_s[j] = -14850 * ((j as i64 % 5) + 1);
        v_c[j] = -1250 * ((j as i64 % 5) + 1);
    }

    let score_row: [i64; 24] = famsa_fast::matrices::PFASUM43[0];
    let seq2_syms: Vec<u8> = (0..n).map(|j| (j % 24) as u8).collect();

    for &(j_start, j_end) in &[(2u32, (n - 1) as u32), (2, 2), (2, 5), (7, 33)] {
        let mut cd_s = vec![0i64; n];
        let mut ch_s = vec![0i64; n];
        let mut cv_s = vec![0i64; n];
        let mut dp_s = vec![0u8; n];
        cd_s[(j_start - 1) as usize] = -50000;
        ch_s[(j_start - 1) as usize] = -50000;
        cv_s[(j_start - 1) as usize] = -50000;

        let mut cd_v = cd_s.clone();
        let mut ch_v = ch_s.clone();
        let mut cv_v = cv_s.clone();
        let mut dp_v = dp_s.clone();

        unsafe {
            famsa_cpu_dp_row_seqseq_scalar(
                prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                cd_s.as_mut_ptr(), ch_s.as_mut_ptr(), cv_s.as_mut_ptr(),
                score_row.as_ptr(), seq2_syms.as_ptr(),
                -14850, -1250, -14850, -1250, j_start, j_end, dp_s.as_mut_ptr(),
            );
            famsa_cpu_dp_row_seqseq(
                prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                cd_v.as_mut_ptr(), ch_v.as_mut_ptr(), cv_v.as_mut_ptr(),
                score_row.as_ptr(), seq2_syms.as_ptr(),
                -14850, -1250, -14850, -1250, j_start, j_end, dp_v.as_mut_ptr(),
            );
        }
        assert_eq!(cd_s, cd_v);
        assert_eq!(ch_s, ch_v);
        assert_eq!(cv_s, cv_v);
        assert_eq!(dp_s, dp_v);

        cd_s.fill(0); ch_s.fill(0); cv_s.fill(0); dp_s.fill(0);
        cd_s[(j_start - 1) as usize] = -50000;
        ch_s[(j_start - 1) as usize] = -50000;
        cv_s[(j_start - 1) as usize] = -50000;
        cd_v = cd_s.clone(); ch_v = ch_s.clone(); cv_v = cv_s.clone(); dp_v = dp_s.clone();

        unsafe {
            famsa_cpu_dp_row_seqprof_scalar(
                prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                cd_s.as_mut_ptr(), ch_s.as_mut_ptr(), cv_s.as_mut_ptr(),
                t_row.as_ptr(), g2.as_ptr(), h_s.as_ptr(), h_c.as_ptr(),
                v_s.as_ptr(), v_c.as_ptr(), j_start, j_end, dp_s.as_mut_ptr(),
            );
            famsa_cpu_dp_row_seqprof(
                prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                cd_v.as_mut_ptr(), ch_v.as_mut_ptr(), cv_v.as_mut_ptr(),
                t_row.as_ptr(), g2.as_ptr(), h_s.as_ptr(), h_c.as_ptr(),
                v_s.as_ptr(), v_c.as_ptr(), j_start, j_end, dp_v.as_mut_ptr(),
            );
        }
        assert_eq!(cd_s, cd_v);
        assert_eq!(ch_s, ch_v);
        assert_eq!(cv_s, cv_v);
        assert_eq!(dp_s, dp_v);

        for &(c1_ng, r_dt, r_hs, r_hc) in &[
            (0i64, 0i64, -14850i64, -1250i64),
            (1, 0, -14850, -1250),
            (17, 13600 * 3, -14850 * 11 - 1250 * 6, -1250 * 17),
            (251, -13600 * 9, -660 * 251, -660 * 251),
        ] {
            cd_s.fill(0); ch_s.fill(0); cv_s.fill(0); dp_s.fill(0);
            cd_s[(j_start - 1) as usize] = 123400;
            ch_s[(j_start - 1) as usize] = 123400;
            cv_s[(j_start - 1) as usize] = 123400;
            cd_v = cd_s.clone(); ch_v = ch_s.clone(); cv_v = cv_s.clone(); dp_v = dp_s.clone();

            unsafe {
                famsa_cpu_dp_row_profprof_scalar(
                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                    cd_s.as_mut_ptr(), ch_s.as_mut_ptr(), cv_s.as_mut_ptr(),
                    t_row.as_ptr(), g2.as_ptr(), p2_n.as_ptr(), v_s.as_ptr(), v_c.as_ptr(),
                    c1_ng, r_dt, r_hs, r_hc, j_start, j_end, dp_s.as_mut_ptr(),
                );
                famsa_cpu_dp_row_profprof(
                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                    cd_v.as_mut_ptr(), ch_v.as_mut_ptr(), cv_v.as_mut_ptr(),
                    t_row.as_ptr(), g2.as_ptr(), p2_n.as_ptr(), v_s.as_ptr(), v_c.as_ptr(),
                    c1_ng, r_dt, r_hs, r_hc, j_start, j_end, dp_v.as_mut_ptr(),
                );
            }
            assert_eq!(cd_s, cd_v);
            assert_eq!(ch_s, ch_v);
            assert_eq!(cv_s, cv_v);
            assert_eq!(dp_s, dp_v);
        }
    }
}

#[test]
fn distance_and_pid_exact() {
    assert_eq!(calc_pid_f32(10, 10, 15), 1.0);
    assert_eq!(calc_dist_f64(10, 10, 10, DistanceMeasure::Indel075DivLcs), 0.0);
    assert_eq!(calc_dist_f64(10, 10, 10, DistanceMeasure::IndelDivLcs), 0.0);
}

#[test]
fn end_to_end_mst_progressive_and_refine() {
    let _g = ENV_LOCK.lock().unwrap();
    let seqs = [
        make_seq("s0", b"LWTTPDTSPNCRIDQDKDSKLSLVLTKCGSQILANVSLIVV", 0),
        make_seq("s1", b"LWTTPDTSPNCRIDQDKDSKLSLVLTKCGSQILANVSLIV", 1),
        make_seq("s2", b"LWTTPDTSPNCRIDQDKDSKLSLVLTKCGSQILNVSLIVV", 2),
        make_seq("s3", b"MWTTPDTSPNCRIDQDKDSKLSLVLTKCGSQILANVSLVV", 3),
        make_seq("s4", b"LWTTPDTSPNCRIDQDKDSKLSLLTKCGSQILANVSLIVV", 4),
    ];
    let refs: Vec<&Sequence> = seqs.iter().collect();
    let mut params = Params::default();
    params.adjust_for_n_seqs(seqs.len());

    let (tree, mst_w) = build_guide_tree(
        &refs,
        GuideTreeMethod::Sl,
        GuideTreeHeuristic::None,
        DistanceMeasure::Indel075DivLcs,
        &MedoidParams::default(),
        None,
    );
    assert_eq!(tree.len(), 2 * seqs.len() - 1);
    assert!(mst_w.unwrap() > 0.0);

    let (width, col_maps, _prof) = run_progressive_alignment(&refs, &tree, &params, None);
    assert!(width >= seqs[0].len());
    assert_eq!(col_maps.len(), seqs.len());

    let mut gapped: Vec<GappedSeq> = refs
        .iter()
        .enumerate()
        .map(|(i, s)| GappedSeq::from_col_map(s, &col_maps[i], width))
        .collect();
    refine_alignment(&mut gapped, &params);

    // Every sequence preserves its exact ungapped residues after refinement
    let final_w = gapped[0].gapped_size;
    for gs in &gapped {
        assert_eq!(gs.gapped_size, final_w);
        assert_eq!(gs.symbols, seqs[gs.original_no].data);
    }
}

#[test]
fn single_linkage_tied_ids_and_child_order() {
    let _g = ENV_LOCK.lock().unwrap();
    // An all-equal matrix chooses the greatest pair first, then joins
    // successively smaller leaves. Keep repeats as in -keep_duplicates.
    for n in [4usize, 64, 256] {
        let seqs: Vec<_> = (0..n).map(|i| make_seq(&format!("s{i}"), b"ARND", i)).collect();
        let refs: Vec<_> = seqs.iter().collect();
        for method in [GuideTreeMethod::Sl, GuideTreeMethod::Slink] {
            let (tree, _) = build_guide_tree(
                &refs, method, GuideTreeHeuristic::None, DistanceMeasure::Indel075DivLcs,
                &MedoidParams::default(), None,
            );
            let mut merged = (n - 1) as i32;
            for (step, leaf) in (0..n as i32 - 1).rev().enumerate() {
                let children = if method == GuideTreeMethod::Sl && leaf != 0 {
                    (merged, leaf)
                } else {
                    (leaf, merged)
                };
                assert_eq!(tree[n + step], children);
                merged = (n + step) as i32;
            }
        }
    }
}

#[test]
fn unordered_mst_edges_follow_prim_root() {
    use famsa_fast::tree::{mst_edges_to_tree, MstEdge};
    let edges = vec![
        MstEdge { u: 1, v: 2, dist: 0.1 },
        MstEdge { u: 3, v: 0, dist: 0.3 },
        MstEdge { u: 2, v: 3, dist: 0.2 },
    ];
    let tree = mst_edges_to_tree(4, edges);
    assert_eq!(&tree[4..], &[(2, 1), (3, 4), (0, 5)]);
}

#[test]
fn p450_regression_count_non_zeros_includes_gap_sym_for_swap_order() {
    use famsa_fast::params::{GAP_SYM, NO_AMINOACIDS_AND_GAPS};
    use famsa_fast::profile::{align_two_profiles, DpScratch, Profile};

    let mut params = Params::default();
    params.adjust_for_n_seqs(4);
    let mut scratch = DpScratch::default();

    // p1: width 10, 2 internal gap columns where GAP_SYM (index 30) is nonzero.
    // nnz in 0..30 = 12, nnz in 0..32 (with GAP_SYM) = 14.
    let a1 = Profile::from_single_seq(&make_seq("a1", b"CCWWDDCCWW", 0), &params);
    let a2 = Profile::from_single_seq(&make_seq("a2", b"CCWWCCWW", 1), &params);
    let (p1, _, _) = align_two_profiles(&a1, &a2, &params, None, None, &mut scratch);
    assert_eq!(p1.width, 10);

    // p2: width 10, zero gaps (GAP_SYM == 0 everywhere), 3 mismatch columns => nnz = 13.
    let b1 = Profile::from_single_seq(&make_seq("b1", b"CCWWAAACCW", 2), &params);
    let b2 = Profile::from_single_seq(&make_seq("b2", b"CCWWDDDCCW", 3), &params);
    let (p2, _, _) = align_two_profiles(&b1, &b2, &params, None, None, &mut scratch);
    assert_eq!(p2.width, 10);

    let nnz30_p1: usize = (1..=p1.width)
        .map(|col| p1.counters[col][..NO_AMINOACIDS_AND_GAPS].iter().filter(|&&v| v != 0).count())
        .sum();
    let gap_sym_cols_p1: usize = (1..=p1.width)
        .filter(|&col| p1.counters[col][GAP_SYM as usize] != 0)
        .count();
    assert_eq!(gap_sym_cols_p1, 2);
    assert_eq!(nnz30_p1, 12);
    assert_eq!(p1.count_non_zeros(), 14, "count_non_zeros must include GAP_SYM (index 30)");
    assert_eq!(p2.count_non_zeros(), 13);

    // Stock FAMSA 2.5.2 swaps iff nnz(p1)*w2 >= nnz(p2)*w1:
    // 14*10 >= 13*10 => swapped == true (whereas buggy 0..30 gave 12*10 < 13*10 => false).
    let (_merged, _path, swapped) = align_two_profiles(&p1, &p2, &params, None, None, &mut scratch);
    assert!(swapped, "should_swap_profiles must swap when GAP_SYM makes p1 denser than p2");
}

#[test]
fn p450_regression_seqseq_uses_th_ge_tv_and_two_way_gaps() {
    use famsa_fast::profile::{align_two_profiles, DpScratch, Profile, DIR_D, DIR_H, DIR_V};

    let mut params = Params::default();
    params.adjust_for_n_seqs(2);
    let mut scratch = DpScratch::default();

    // Part A: 2-way H/V rule in Stock FAMSA 2.5.2 AlignSeqSeq forbids interior H<->V switches.
    // On "WWWWXXWWWW" vs "WWWWXXWWWW", AlignProfProf switches V->H inside the XX core
    // (-32200 vs 2*(-20404) = -40808), producing width 12 (WWWWXX--WWWW / WWWW--XXWWWW),
    // whereas Stock AlignSeqSeq keeps [DIR_D; 10] of width 10.
    let wxxw1 = Profile::from_single_seq(&make_seq("wxxw1", b"WWWWXXWWWW", 0), &params);
    let wxxw2 = Profile::from_single_seq(&make_seq("wxxw2", b"WWWWXXWWWW", 1), &params);
    let (merged_wxxw, path_wxxw, _) =
        align_two_profiles(&wxxw1, &wxxw2, &params, None, None, &mut scratch);
    assert_eq!(merged_wxxw.width, 10, "AlignSeqSeq must not allow interior H<->V switches");
    assert_eq!(path_wxxw, vec![DIR_D; 10]);

    // Part B: Exact t_H == t_V tie in AlignSeqSeq (PFASUM43: T-T == V-V == 4142).
    // Shifting T20 together (ends middle block on DIR_H) and shifting V20 together
    // (ends middle block on DIR_V) have identical optimal DP scores (+5640 over direct).
    // Stock AlignSeqSeq breaks ties with t_H >= t_V => DIR_H at entry to trailing WWWW
    // (putting 20 V-gaps first, then 20 D matches on T, then 20 H-gaps before trailing WWWW).
    let mut raw1 = b"WWWW".to_vec();
    raw1.extend_from_slice(&[b'T'; 20]);
    raw1.extend_from_slice(&[b'V'; 20]);
    raw1.extend_from_slice(b"WWWW");
    let mut raw2 = b"WWWW".to_vec();
    raw2.extend_from_slice(&[b'V'; 20]);
    raw2.extend_from_slice(&[b'T'; 20]);
    raw2.extend_from_slice(b"WWWW");
    let p1 = Profile::from_single_seq(&make_seq("tv1", &raw1, 0), &params);
    let p2 = Profile::from_single_seq(&make_seq("tv2", &raw2, 1), &params);
    let (merged_tv, path_tv, swapped) =
        align_two_profiles(&p1, &p2, &params, None, None, &mut scratch);
    assert!(!swapped);
    assert_eq!(merged_tv.width, 68);
    // Path [D4, V20, D20, H20, D4] enters trailing WWWW via DIR_H (t_H >= t_V).
    let mut expected_path = Vec::with_capacity(68);
    expected_path.extend_from_slice(&[DIR_D; 4]);
    expected_path.extend_from_slice(&[DIR_V; 20]);
    expected_path.extend_from_slice(&[DIR_D; 20]);
    expected_path.extend_from_slice(&[DIR_H; 20]);
    expected_path.extend_from_slice(&[DIR_D; 4]);
    assert_eq!(
        path_tv, expected_path,
        "AlignSeqSeq must break t_H == t_V ties in favor of DIR_H (t_H >= t_V)"
    );
}

#[test]
fn cpu_mst_duplicates_and_multithread_match_exact_prim() {
    use famsa_fast::sequence::sort_sequences;
    use famsa_fast::tree::{cpu_boruvka_mst, mst_edges_to_tree};

    // Build ~900 sequences with max_w >= 6 so n >= 256 and work_est >= 4_000_000
    // (guaranteed to exercise the parallel MST path) with heavy duplicate runs
    // at index 0, middle, and tail.
    let alphabet = b"ARNDCQEGHILKMFPSTWYV";
    let mut seqs: Vec<Sequence> = Vec::new();
    let mut st = 0xfeed_beef_1234_5678u64;
    let mut next_u64 = || -> u64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        st
    };
    let mut idx = 0usize;
    for grp in 0..260usize {
        let len = 30 + ((grp * 23) % 340);
        let raw: Vec<u8> = (0..len)
            .map(|_| alphabet[(next_u64() >> 33) as usize % alphabet.len()])
            .collect();
        let copies = if grp == 0 || grp == 17 || grp == 259 { 7 } else if grp % 5 == 0 { 5 } else { 3 };
        for _ in 0..copies {
            seqs.push(make_seq(&format!("s{idx}"), &raw, idx));
            idx += 1;
        }
    }
    sort_sequences(&mut seqs);
    for (i, s) in seqs.iter_mut().enumerate() {
        s.sequence_no = i;
    }
    let refs: Vec<&Sequence> = seqs.iter().collect();
    let n = refs.len();
    let max_w = refs.iter().map(|s| s.data.len().div_ceil(64)).max().unwrap_or(1);
    assert!(n >= 256 && (n as u64) * (n as u64) * (max_w as u64) >= 4_000_000);

    // Reference exact single-threaded Prim using scalar LCS directly (no pruning, no dup-skip).
    let measure = DistanceMeasure::Indel075DivLcs;
    let mut in_tree = vec![false; n];
    let mut best_d = vec![f64::MAX; n];
    let mut best_k = vec![u64::MAX; n];
    let mut best_p = vec![0u32; n];
    in_tree[0] = true;
    let mut cur = 0usize;
    let mut ref_edges = Vec::with_capacity(n - 1);
    let mut u_buf = Vec::<u64>::new();
    let mut out_lcs = vec![0u32; n];
    let ptrs: Vec<*const u8> = refs.iter().map(|s| s.data.as_ptr()).collect();
    let lens: Vec<u32> = refs.iter().map(|s| s.data.len() as u32).collect();
    for _ in 0..(n - 1) {
        let q_len = lens[cur];
        let w = q_len.div_ceil(64).max(1);
        u_buf.resize(25 * w as usize, 0);
        unsafe {
            famsa_cpu_build_bitmasks_u64(refs[cur].data.as_ptr(), q_len, u_buf.as_mut_ptr(), w);
            famsa_cpu_lcs_scalar(
                u_buf.as_ptr(), w, ptrs.as_ptr(), lens.as_ptr(), n as u32, out_lcs.as_mut_ptr(),
            );
        }
        let mut min_d = f64::MAX;
        let mut min_k = u64::MAX;
        let mut next_u = 0usize;
        for u in 1..n {
            if in_tree[u] {
                continue;
            }
            let d = calc_dist_f64(out_lcs[u], q_len, lens[u], measure);
            let a = (cur as u32).min(u as u32);
            let b = (cur as u32).max(u as u32);
            let key = !(((a as u64) << 32) | (b as u64));
            if d < best_d[u] || (d == best_d[u] && key < best_k[u]) {
                best_d[u] = d;
                best_k[u] = key;
                best_p[u] = cur as u32;
            }
            if best_d[u] < min_d || (best_d[u] == min_d && best_k[u] < min_k) {
                min_d = best_d[u];
                min_k = best_k[u];
                next_u = u;
            }
        }
        in_tree[next_u] = true;
        let p = best_p[next_u];
        ref_edges.push(famsa_fast::tree::MstEdge {
            u: p.min(next_u as u32),
            v: p.max(next_u as u32),
            dist: min_d,
        });
        cur = next_u;
    }
    let ref_tree = mst_edges_to_tree(n, ref_edges);

    let edges_mt = cpu_boruvka_mst(&refs, measure);
    let tree_mt = mst_edges_to_tree(n, edges_mt);
    assert_eq!(tree_mt, ref_tree, "parallel cpu_boruvka_mst diverged from exact Prim reference");

    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let tree_1t = pool1.install(|| {
        let edges_1t = cpu_boruvka_mst(&refs, measure);
        mst_edges_to_tree(n, edges_1t)
    });
    assert_eq!(tree_1t, ref_tree, "1t cpu_boruvka_mst diverged from exact Prim reference");
}

#[test]
fn streaming_fasta_writer_preserves_order_wrapping_and_trimming() {
    use famsa_fast::sequence::write_fasta_from_col_maps;
    use std::fs;

    // 140 sequences across multiple batches/chunks, width 135 (3 wrapped lines: 60 + 60 + 15),
    // shuffled original_no vs sorted index.
    let width = 135usize;
    let n = 140usize;
    let mut sorted_seqs = Vec::with_capacity(n);
    let mut col_maps = Vec::with_capacity(n);
    for si in 0..n {
        let orig = n - 1 - si;
        let raw = b"ARNDCQEGHILKMFPSTWYV";
        let mut s = make_seq(&format!("seq_{orig}"), raw, orig);
        s.sequence_no = si;
        sorted_seqs.push(s);
        let base = si % 5;
        let cmap: Vec<u32> = (0..raw.len()).map(|k| (base + k * 6) as u32).collect();
        col_maps.push(cmap);
    }
    let s2u: Vec<usize> = (0..n).collect();
    let tmp_dir = std::env::temp_dir();
    let out_path = tmp_dir.join(format!("famsa_stream_test_{}.fa", std::process::id()));
    let trim_path = tmp_dir.join(format!("famsa_stream_trim_{}.fa", std::process::id()));

    write_fasta_from_col_maps(
        out_path.to_str().unwrap(),
        &sorted_seqs,
        &s2u,
        &col_maps,
        width,
        false,
        0,
        None,
    )
    .unwrap();
    let written = fs::read_to_string(&out_path).unwrap();
    let _ = fs::remove_file(&out_path);

    let mut expected = String::new();
    for orig in 0..n {
        let si = n - 1 - orig;
        let mut row = vec![b'-'; width];
        let mut extra = 0usize;
        for (pos, &col) in col_maps[si].iter().enumerate() {
            row[col as usize] = sorted_seqs[si].decode_residue(pos, &mut extra);
        }
        expected.push_str(&sorted_seqs[si].id);
        expected.push('\n');
        for line in row.chunks(60) {
            expected.push_str(std::str::from_utf8(line).unwrap());
            expected.push('\n');
        }
    }
    assert_eq!(written, expected);

    write_fasta_from_col_maps(
        trim_path.to_str().unwrap(),
        &sorted_seqs,
        &s2u,
        &col_maps,
        width,
        false,
        0,
        Some(0.25),
    )
    .unwrap();
    let trimmed = fs::read_to_string(&trim_path).unwrap();
    let _ = fs::remove_file(&trim_path);
    // Every column has at most 28/140 = 0.20 < 0.25 occupancy, so trimmed lines are empty after header.
    let expected_trim: String = (0..n).map(|orig| format!(">seq_{orig}\n")).collect();
    assert_eq!(trimmed, expected_trim);
}

// Point FAMSA_252_TEST_DIR at FAMSA v2.5.2's test/adeno_fiber directory.
// Compare complete Newick bytes, not just the undirected MST weight.
#[test]
#[ignore = "requires an offline FAMSA 2.5.2 fixture"]
fn upstream_ordered_trees() {
    use std::{env, fs, path::PathBuf, process::Command};
    let root = PathBuf::from(env::var_os("FAMSA_252_TEST_DIR").expect("fixture path"));
    for method in ["sl", "slink"] {
        let expected = fs::read(root.join(format!("{method}.dnd"))).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_famsa-fast"))
            .args(["--device", "cpu", "-t", "1", "-gt", method, "-gt_export"])
            .arg(root.join("adeno_fiber"))
            .arg("STDOUT")
            .output()
            .unwrap();
        assert!(result.status.success());
        assert!(result.stdout == expected, "guide tree mismatch for {method}");
    }
}

fn host_has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn host_has_avx512_famsa() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vpopcntdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[test]
fn dp_row_forced_isa_matches_scalar_all_types_ties_and_boundaries() {
    let n = 73usize;
    let mut prev_d = vec![0i64; n];
    let mut prev_h = vec![0i64; n];
    let mut prev_v = vec![0i64; n];
    let mut t_row = vec![0i64; n];
    let mut g2 = vec![0i64; n];
    let mut p2_n = vec![0i64; n];
    let mut h_s = vec![0i64; n];
    let mut h_c = vec![0i64; n];
    let mut v_s = vec![0i64; n];
    let mut v_c = vec![0i64; n];

    let mut st = 0xfeed_face_cafe_beefu64;
    let mut next_i64 = || -> i64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 33) as i64) - (1i64 << 30)
    };
    for j in 0..n {
        if j % 4 == 0 {
            let v = (next_i64() % 500) * 100;
            prev_d[j] = v;
            prev_h[j] = v;
            prev_v[j] = v;
        } else {
            prev_d[j] = (next_i64() % 2000) * 100;
            prev_h[j] = (next_i64() % 2000) * 100;
            prev_v[j] = (next_i64() % 2000) * 100;
        }
        t_row[j] = (next_i64() % 1000) * 100;
        g2[j] = if j % 3 == 0 { 0 } else { (next_i64() % 40) * 100 };
        p2_n[j] = ((j as i64) * 5 + 1) % 29;
        h_s[j] = -14850 * p2_n[j];
        h_c[j] = -1250 * p2_n[j];
        v_s[j] = -14850 * ((j as i64 % 4) + 1);
        v_c[j] = -1250 * ((j as i64 % 4) + 1);
    }

    let score_row: [i64; 24] = famsa_fast::matrices::PFASUM43[3];
    let seq2_syms: Vec<u8> = (0..n).map(|j| ((j * 3 + 1) % 24) as u8).collect();

    // Cover exact vector boundaries: 1, 3, 4, 5 (AVX2=4), 7, 8, 9, 15, 16, 17 (AVX-512=8), and long tail 65
    for &(j_start, j_end) in &[
        (2u32, 2u32), (2, 4), (2, 5), (2, 6), (2, 8), (2, 9), (2, 10),
        (2, 16), (2, 17), (2, 18), (5, 70),
    ] {
        // Large left seed on curr_h[j_start-1] forces horizontal carry across multiple vector chunks
        for &seed_h in &[-50_000i64, 50_000_000i64] {
            let init_row = || {
                let mut cd = vec![0i64; n];
                let mut ch = vec![0i64; n];
                let mut cv = vec![0i64; n];
                let dp = vec![0xAAu8; n];
                cd[(j_start - 1) as usize] = 10_000;
                ch[(j_start - 1) as usize] = seed_h;
                cv[(j_start - 1) as usize] = 10_000;
                (cd, ch, cv, dp)
            };

            // 1. seqseq
            let (mut cd_s, mut ch_s, mut cv_s, mut dp_s) = init_row();
            unsafe {
                famsa_cpu_dp_row_seqseq_scalar(
                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                    cd_s.as_mut_ptr(), ch_s.as_mut_ptr(), cv_s.as_mut_ptr(),
                    score_row.as_ptr(), seq2_syms.as_ptr(),
                    -14850, -1250, -14850, -1250, j_start, j_end, dp_s.as_mut_ptr(),
                );
            }
            if host_has_avx2() {
                let (mut cd, mut ch, mut cv, mut dp) = init_row();
                unsafe {
                    famsa_cpu_dp_row_seqseq_avx2(
                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                        cd.as_mut_ptr(), ch.as_mut_ptr(), cv.as_mut_ptr(),
                        score_row.as_ptr(), seq2_syms.as_ptr(),
                        -14850, -1250, -14850, -1250, j_start, j_end, dp.as_mut_ptr(),
                    );
                }
                assert_eq!((cd, ch, cv, dp), (cd_s.clone(), ch_s.clone(), cv_s.clone(), dp_s.clone()),
                    "seqseq AVX2 mismatch j={j_start}..={j_end} seed={seed_h}");
            }
            if host_has_avx512_famsa() {
                let (mut cd, mut ch, mut cv, mut dp) = init_row();
                unsafe {
                    famsa_cpu_dp_row_seqseq_avx512(
                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                        cd.as_mut_ptr(), ch.as_mut_ptr(), cv.as_mut_ptr(),
                        score_row.as_ptr(), seq2_syms.as_ptr(),
                        -14850, -1250, -14850, -1250, j_start, j_end, dp.as_mut_ptr(),
                    );
                }
                assert_eq!((cd, ch, cv, dp), (cd_s, ch_s, cv_s, dp_s),
                    "seqseq AVX512 mismatch j={j_start}..={j_end} seed={seed_h}");
            }

            // 2. seqprof
            let (mut cd_s, mut ch_s, mut cv_s, mut dp_s) = init_row();
            unsafe {
                famsa_cpu_dp_row_seqprof_scalar(
                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                    cd_s.as_mut_ptr(), ch_s.as_mut_ptr(), cv_s.as_mut_ptr(),
                    t_row.as_ptr(), g2.as_ptr(), h_s.as_ptr(), h_c.as_ptr(),
                    v_s.as_ptr(), v_c.as_ptr(), j_start, j_end, dp_s.as_mut_ptr(),
                );
            }
            if host_has_avx2() {
                let (mut cd, mut ch, mut cv, mut dp) = init_row();
                unsafe {
                    famsa_cpu_dp_row_seqprof_avx2(
                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                        cd.as_mut_ptr(), ch.as_mut_ptr(), cv.as_mut_ptr(),
                        t_row.as_ptr(), g2.as_ptr(), h_s.as_ptr(), h_c.as_ptr(),
                        v_s.as_ptr(), v_c.as_ptr(), j_start, j_end, dp.as_mut_ptr(),
                    );
                }
                assert_eq!((cd, ch, cv, dp), (cd_s.clone(), ch_s.clone(), cv_s.clone(), dp_s.clone()),
                    "seqprof AVX2 mismatch j={j_start}..={j_end} seed={seed_h}");
            }
            if host_has_avx512_famsa() {
                let (mut cd, mut ch, mut cv, mut dp) = init_row();
                unsafe {
                    famsa_cpu_dp_row_seqprof_avx512(
                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                        cd.as_mut_ptr(), ch.as_mut_ptr(), cv.as_mut_ptr(),
                        t_row.as_ptr(), g2.as_ptr(), h_s.as_ptr(), h_c.as_ptr(),
                        v_s.as_ptr(), v_c.as_ptr(), j_start, j_end, dp.as_mut_ptr(),
                    );
                }
                assert_eq!((cd, ch, cv, dp), (cd_s, ch_s, cv_s, dp_s),
                    "seqprof AVX512 mismatch j={j_start}..={j_end} seed={seed_h}");
            }

            // 3. profprof
            let (mut cd_s, mut ch_s, mut cv_s, mut dp_s) = init_row();
            unsafe {
                famsa_cpu_dp_row_profprof_scalar(
                    prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                    cd_s.as_mut_ptr(), ch_s.as_mut_ptr(), cv_s.as_mut_ptr(),
                    t_row.as_ptr(), g2.as_ptr(), p2_n.as_ptr(), v_s.as_ptr(), v_c.as_ptr(),
                    17, 13600 * 3, -14850 * 11, -1250 * 17, j_start, j_end, dp_s.as_mut_ptr(),
                );
            }
            if host_has_avx2() {
                let (mut cd, mut ch, mut cv, mut dp) = init_row();
                unsafe {
                    famsa_cpu_dp_row_profprof_avx2(
                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                        cd.as_mut_ptr(), ch.as_mut_ptr(), cv.as_mut_ptr(),
                        t_row.as_ptr(), g2.as_ptr(), p2_n.as_ptr(), v_s.as_ptr(), v_c.as_ptr(),
                        17, 13600 * 3, -14850 * 11, -1250 * 17, j_start, j_end, dp.as_mut_ptr(),
                    );
                }
                assert_eq!((cd, ch, cv, dp), (cd_s.clone(), ch_s.clone(), cv_s.clone(), dp_s.clone()),
                    "profprof AVX2 mismatch j={j_start}..={j_end} seed={seed_h}");
            }
            if host_has_avx512_famsa() {
                let (mut cd, mut ch, mut cv, mut dp) = init_row();
                unsafe {
                    famsa_cpu_dp_row_profprof_avx512(
                        prev_d.as_ptr(), prev_h.as_ptr(), prev_v.as_ptr(),
                        cd.as_mut_ptr(), ch.as_mut_ptr(), cv.as_mut_ptr(),
                        t_row.as_ptr(), g2.as_ptr(), p2_n.as_ptr(), v_s.as_ptr(), v_c.as_ptr(),
                        17, 13600 * 3, -14850 * 11, -1250 * 17, j_start, j_end, dp.as_mut_ptr(),
                    );
                }
                assert_eq!((cd, ch, cv, dp), (cd_s, ch_s, cv_s, dp_s),
                    "profprof AVX512 mismatch j={j_start}..={j_end} seed={seed_h}");
            }
        }
    }
}

/// Deterministic fixture that discriminates `Indel075DivLcs` (pow075) from `IndelDivLcs` (linear),
/// plus exact duplicates, equal-distance ties, and zero-common-symbol sequences (lcs == 0).
fn make_dist_mode_regression_fixture() -> Vec<Sequence> {
    let mut seqs = vec![
        // Pair 1 (alphabet {A,R,N,D}, len=4, lcs=2, indel=4):
        //   IndelDivLcs = 4/2 = 2.000, Indel075DivLcs = 4^0.75/2 = 1.4142
        make_seq("a1", b"AARR", 0),
        make_seq("a2", b"AANN", 1),
        // Equal-distance tie with (a1, a2)
        make_seq("a3", b"AADD", 2),
        // Pair 2 (disjoint alphabet {C,E,G,H,I,L,K,M,F,P,S}, len=20, lcs=9, indel=22):
        //   IndelDivLcs = 22/9 = 2.4444 (> 2.0), Indel075DivLcs = 22^0.75/9 = 1.1286 (< 1.4142)
        //   -> merges AFTER Pair 1 under IndelDivLcs, BEFORE Pair 1 under Indel075DivLcs!
        make_seq("b1", b"CEGHILKMFPPPPPPPPPPP", 3),
        make_seq("b2", b"CEGHILKMFSSSSSSSSSSS", 4),
        // Exact duplicate of b1 (zero-distance r == 0)
        make_seq("b1_dup", b"CEGHILKMFPPPPPPPPPPP", 5),
        // Completely disjoint singleton (lcs == 0 against every other sequence -> nextafter(DBL_MAX, 0))
        make_seq("z_disjoint", b"WWWWWW", 6),
    ];
    sort_sequences(&mut seqs);
    for (i, s) in seqs.iter_mut().enumerate() {
        s.sequence_no = i;
    }
    seqs
}

#[test]
fn dist_mode_indel075_vs_indel_regression_fixture_and_fail_closed() {
    let _g = ENV_LOCK.lock().unwrap();
    let seqs = make_dist_mode_regression_fixture();
    let refs: Vec<&Sequence> = seqs.iter().collect();

    std::env::remove_var("FAMSA_CUDA_MST");
    let (tree_075, w_075, info_075) = build_guide_tree_checked(
        &refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
        DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), None,
    ).expect("cpu Indel075DivLcs must succeed");
    let (tree_lin, w_lin, info_lin) = build_guide_tree_checked(
        &refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
        DistanceMeasure::IndelDivLcs, &MedoidParams::default(), None,
    ).expect("cpu IndelDivLcs must succeed");

    assert_eq!(info_075.backend, "cpu");
    assert_eq!(info_lin.backend, "cpu");
    assert!(info_075.fallback_reason.is_none());
    assert!(w_075.unwrap() > 0.0 && w_lin.unwrap() > 0.0);
    // Prove the fixture actually distinguishes Indel075DivLcs from IndelDivLcs (the p450 bug!)
    assert_ne!(
        tree_075, tree_lin,
        "regression fixture must induce distinct trees under Indel075DivLcs vs IndelDivLcs"
    );

    // Forced GPU MST backends must fail closed when CUDA is unavailable, and invalid env fails closed
    for bad in ["prim", "boruvka", "bogus_backend"] {
        std::env::set_var("FAMSA_CUDA_MST", bad);
        let res = build_guide_tree_checked(
            &refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), None,
        );
        assert!(res.is_err(), "FAMSA_CUDA_MST={bad} without CUDA must fail closed");
    }
    std::env::remove_var("FAMSA_CUDA_MST");
}

#[test]
fn gpu_prim_vs_boruvka_vs_cpu_parity_and_boundaries() {
    let _g = ENV_LOCK.lock().unwrap();
    let Some(gpu) = CudaBackend::try_load(0) else {
        eprintln!("skipping GPU Prim parity test (no CUDA runtime/device visible)");
        return;
    };

    let clear_env = || {
        for k in [
            "FAMSA_CUDA_MST",
            "FAMSA_GPU_WAVE_DP",
            "FAMSA_PRIM_FORCE_NOCACHE",
            "FAMSA_PRIM_FORCE_NODIRECT",
            "FAMSA_PRIM_FORCE_TRI",
        ] {
            std::env::remove_var(k);
        }
    };
    clear_env();

    // 1. Regression fixture across BOTH distance modes, duplicates, ties, zero LCS, and internal Prim modes
    let seqs = make_dist_mode_regression_fixture();
    let refs: Vec<&Sequence> = seqs.iter().collect();
    let mut params = Params::default();
    params.adjust_for_n_seqs(seqs.len());

    for measure in [DistanceMeasure::Indel075DivLcs, DistanceMeasure::IndelDivLcs] {
        clear_env();
        let (t_cpu, w_cpu, _) = build_guide_tree_checked(
            &refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None, measure, &MedoidParams::default(), None,
        ).unwrap();
        let (w_aln_cpu, cm_cpu, _) = run_progressive_alignment(&refs, &t_cpu, &params, None);

        // Forced Boruvka
        std::env::set_var("FAMSA_CUDA_MST", "boruvka");
        let (t_bor, w_bor, info_bor) = build_guide_tree_checked(
            &refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None, measure, &MedoidParams::default(), Some(&gpu),
        ).unwrap();
        assert_eq!(info_bor.backend, "cuda_boruvka");
        assert_eq!(t_bor, t_cpu, "Boruvka tree mismatch ({measure:?})");
        assert!(
            w_bor.unwrap() == w_cpu.unwrap() || (w_bor.unwrap() - w_cpu.unwrap()).abs() <= 1e-9,
            "Boruvka weight mismatch: {:?} vs {:?}", w_bor, w_cpu
        );

        // Forced Prim across default direct, !direct, !cache, and tri modes
        for (mode_name, env_k) in [
            ("direct", None),
            ("nodirect", Some("FAMSA_PRIM_FORCE_NODIRECT")),
            ("nocache", Some("FAMSA_PRIM_FORCE_NOCACHE")),
            ("tri", Some("FAMSA_PRIM_FORCE_TRI")),
        ] {
            clear_env();
            std::env::set_var("FAMSA_CUDA_MST", "prim");
            if let Some(k) = env_k {
                std::env::set_var(k, "1");
            }
            let (t_prim, w_prim, info_prim) = build_guide_tree_checked(
                &refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None, measure, &MedoidParams::default(), Some(&gpu),
            ).unwrap_or_else(|e| panic!("Prim {mode_name} ({measure:?}) failed: {e}"));
            assert_eq!(info_prim.backend, "cuda_prim");
            assert!(info_prim.fallback_reason.is_none());
            assert_eq!(t_prim, t_cpu, "Prim {mode_name} tree mismatch ({measure:?})");
            assert!(
                w_prim.unwrap() == w_cpu.unwrap() || (w_prim.unwrap() - w_cpu.unwrap()).abs() <= 1e-9,
                "Prim {mode_name} weight mismatch: {:?} vs {:?}", w_prim, w_cpu
            );
            let (w_aln_p, cm_p, _) = run_progressive_alignment(&refs, &t_prim, &params, Some(&gpu));
            assert_eq!((w_aln_p, &cm_p), (w_aln_cpu, &cm_cpu), "alignment mismatch ({mode_name}, {measure:?})");
        }
    }

    // 2. 128-step CUDA graph capture boundary (n = 132 > kBatch = 128) + MaxW=24 tier (len = 300)
    clear_env();
    let alph = b"ARNDCQEGHILKMFPSTWYV";
    let mut batch_seqs: Vec<Sequence> = (0..132usize)
        .map(|i| {
            let len = if i == 0 { 300 } else { 20 + (i * 7) % 280 };
            let raw: Vec<u8> = (0..len).map(|p| alph[(p * 5 + i * 3) % alph.len()]).collect();
            make_seq(&format!("b{i}"), &raw, i)
        })
        .collect();
    sort_sequences(&mut batch_seqs);
    for (i, s) in batch_seqs.iter_mut().enumerate() {
        s.sequence_no = i;
    }
    let batch_refs: Vec<&Sequence> = batch_seqs.iter().collect();
    let (t_b_cpu, _, _) = build_guide_tree_checked(
        &batch_refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
        DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), None,
    ).unwrap();
    for env_k in [None, Some("FAMSA_PRIM_FORCE_NODIRECT"), Some("FAMSA_PRIM_FORCE_NOCACHE")] {
        clear_env();
        std::env::set_var("FAMSA_CUDA_MST", "prim");
        if let Some(k) = env_k {
            std::env::set_var(k, "1");
        }
        let (t_b_prim, _, info) = build_guide_tree_checked(
            &batch_refs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), Some(&gpu),
        ).unwrap();
        assert_eq!(info.backend, "cuda_prim");
        assert_eq!(t_b_prim, t_b_cpu, "kBatch=128 / MaxW=24 Prim tree mismatch ({env_k:?})");
    }

    // 3. Length boundaries: 2303 & 2304 succeed on Prim; 2305 fails closed under forced prim and falls back cleanly under auto
    for len in [2303usize, 2304] {
        clear_env();
        let s0: Vec<u8> = (0..len).map(|p| alph[p % 20]).collect();
        let s1: Vec<u8> = (0..len).map(|p| alph[(p + 1) % 20]).collect();
        let s2: Vec<u8> = (0..(len - 5)).map(|p| alph[(p * 3) % 20]).collect();
        let mut lseqs = vec![make_seq("l0", &s0, 0), make_seq("l1", &s1, 1), make_seq("l2", &s2, 2)];
        sort_sequences(&mut lseqs);
        for (i, s) in lseqs.iter_mut().enumerate() { s.sequence_no = i; }
        let lrefs: Vec<&Sequence> = lseqs.iter().collect();
        let (t_cpu, _, _) = build_guide_tree_checked(
            &lrefs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), None,
        ).unwrap();
        std::env::set_var("FAMSA_CUDA_MST", "prim");
        let (t_prim, _, info) = build_guide_tree_checked(
            &lrefs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), Some(&gpu),
        ).unwrap();
        assert_eq!(info.backend, "cuda_prim");
        assert_eq!(t_prim, t_cpu, "Prim failed parity at len={len}");
    }

    {
        let len = 2305usize;
        let s0: Vec<u8> = (0..len).map(|p| alph[p % 20]).collect();
        let s1: Vec<u8> = (0..len).map(|p| alph[(p + 1) % 20]).collect();
        let s2: Vec<u8> = (0..(len - 5)).map(|p| alph[(p * 3) % 20]).collect();
        let mut lseqs = vec![make_seq("l0", &s0, 0), make_seq("l1", &s1, 1), make_seq("l2", &s2, 2)];
        sort_sequences(&mut lseqs);
        for (i, s) in lseqs.iter_mut().enumerate() { s.sequence_no = i; }
        let lrefs: Vec<&Sequence> = lseqs.iter().collect();

        // Forced prim MUST fail closed (unsupported length > 2304, rc=-20)
        clear_env();
        std::env::set_var("FAMSA_CUDA_MST", "prim");
        let err = build_guide_tree_checked(
            &lrefs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), Some(&gpu),
        ).expect_err("forced prim must fail closed at maxlen=2305");
        assert!(err.contains("-20") || err.contains("prim_unsupported_shape"), "unexpected error: {err}");

        // Auto mode falls back to cuda_boruvka with explicit fallback_reason and exact parity
        clear_env();
        let (t_cpu, _, _) = build_guide_tree_checked(
            &lrefs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), None,
        ).unwrap();
        let (t_auto, _, info_auto) = build_guide_tree_checked(
            &lrefs, GuideTreeMethod::Sl, GuideTreeHeuristic::None,
            DistanceMeasure::Indel075DivLcs, &MedoidParams::default(), Some(&gpu),
        ).unwrap();
        assert_eq!(info_auto.backend, "cuda_boruvka");
        assert_eq!(info_auto.fallback_reason.as_deref(), Some("prim_unsupported_shape"));
        assert_eq!(t_auto, t_cpu);
    }

    // 4. MedoidTree forced-Prim fail-closed (threshold=2000, n=2000 with one len=2305 sequence)
    //    plus concurrent multi-threaded GPU MST calls returning independent per-call diagnostics
    //    plus small FAMSA_GPU_WAVE_DP=1 (< 32,768 cells) reporting cpu_wave_fallback, NOT cuda_wave_dp.
    {
        clear_env();
        let mut med_seqs: Vec<Sequence> = (0..600usize)
            .map(|i| {
                let len = if i == 0 { 2305 } else { 24 + (i % 16) };
                let raw: Vec<u8> = (0..len).map(|p| alph[(p * 3 + i) % alph.len()]).collect();
                make_seq(&format!("m{i}"), &raw, i)
            })
            .collect();
        sort_sequences(&mut med_seqs);
        for (i, s) in med_seqs.iter_mut().enumerate() {
            s.sequence_no = i;
        }
        let med_refs: Vec<&Sequence> = med_seqs.iter().collect();
        let mut mp = MedoidParams::default();
        mp.threshold = 600;
        std::env::set_var("FAMSA_CUDA_MST", "prim");
        let err = build_guide_tree_checked(
            &med_refs,
            GuideTreeMethod::Sl,
            GuideTreeHeuristic::MedoidTree,
            DistanceMeasure::Indel075DivLcs,
            &mp,
            Some(&gpu),
        )
        .expect_err("forced FAMSA_CUDA_MST=prim must fail closed in medoidtree on len=2305");
        assert!(
            err.contains("-20") || err.contains("prim_unsupported_shape"),
            "unexpected medoidtree forced-prim error: {err}"
        );

        // Concurrent multi-threaded mst_with_info calls (no data race, independent diagnostics)
        clear_env();
        let short_seqs: Vec<Sequence> = (0..64usize)
            .map(|i| {
                let raw: Vec<u8> = (0..40).map(|p| alph[(p * 7 + i * 5) % alph.len()]).collect();
                make_seq(&format!("cs{i}"), &raw, i)
            })
            .collect();
        let long_seqs: Vec<Sequence> = (0..8usize)
            .map(|i| {
                let len = if i == 0 { 2305 } else { 40 };
                let raw: Vec<u8> = (0..len).map(|p| alph[(p * 3 + i * 2) % alph.len()]).collect();
                make_seq(&format!("cl{i}"), &raw, i)
            })
            .collect();
        let short_refs: Vec<&Sequence> = short_seqs.iter().collect();
        let long_refs: Vec<&Sequence> = long_seqs.iter().collect();
        let (sf, so, sl) = famsa_fast::lcs::pack_seqs_flat(&short_refs);
        let (lf, lo, ll) = famsa_fast::lcs::pack_seqs_flat(&long_refs);

        let n_short = short_refs.len() as u32;
        let n_long = long_refs.len() as u32;

        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for tid in 0..6 {
                let g = &gpu;
                let (sf, so, sl) = (&sf, &so, &sl);
                let (lf, lo, ll) = (&lf, &lo, &ll);
                hs.push(s.spawn(move || {
                    if tid % 2 == 0 {
                        let ((_, _, _), backend, reason) = g
                            .mst_with_info(n_short, sf, so, sl, 1)
                            .expect("short MST must succeed");
                        assert_eq!(backend, "cuda_prim", "concurrent short thread got wrong backend");
                        assert!(reason.is_empty(), "concurrent short thread got spurious reason: {reason}");
                    } else {
                        let ((_, _, _), backend, reason) = g
                            .mst_with_info(n_long, lf, lo, ll, 1)
                            .expect("long auto MST must fall back to boruvka");
                        assert_eq!(backend, "cuda_boruvka", "concurrent long thread got wrong backend");
                        assert_eq!(reason, "prim_unsupported_shape");
                    }
                }));
            }
            for h in hs {
                h.join().unwrap();
            }
        });

        // Small 2-seq (100 aa, 10,000 cells < 32,768) under FAMSA_GPU_WAVE_DP=1 must report
        // actual executed backend `cpu_wave_fallback` (gpu_waves == 0), never `cuda_wave_dp`.
        clear_env();
        std::env::set_var("FAMSA_GPU_WAVE_DP", "1");
        let s_a = make_seq("wa", &(0..100).map(|i| alph[i % 20]).collect::<Vec<_>>(), 0);
        let s_b = make_seq("wb", &(0..100).map(|i| alph[(i * 3 + 1) % 20]).collect::<Vec<_>>(), 1);
        let wrefs = [&s_a, &s_b];
        let wtree = vec![(-1, -1), (-1, -1), (0, 1)];
        let mut wparams = Params::default();
        wparams.adjust_for_n_seqs(2);
        let (_, _, _, s2_info) =
            run_progressive_alignment_with_info(&wrefs, &wtree, &wparams, Some(&gpu));
        assert_eq!(s2_info.gpu_waves, 0);
        assert_eq!(s2_info.cpu_waves, 1);
        assert_eq!(s2_info.backend, "cpu_wave_fallback");
        std::env::remove_var("FAMSA_GPU_WAVE_DP");
    }

    clear_env();
}

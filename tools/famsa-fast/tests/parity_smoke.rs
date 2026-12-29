use famsa_fast::lcs::{
    calc_dist_f64, calc_pid_f32, famsa_cpu_build_bitmasks_u64, famsa_cpu_dp_row_profprof,
    famsa_cpu_dp_row_profprof_scalar, famsa_cpu_dp_row_seqprof, famsa_cpu_dp_row_seqprof_scalar,
    famsa_cpu_dp_row_seqseq, famsa_cpu_dp_row_seqseq_scalar, famsa_cpu_lcs_one_vs_many,
    famsa_cpu_lcs_scalar,
};
use famsa_fast::params::{DistanceMeasure, GuideTreeHeuristic, GuideTreeMethod, MedoidParams, Params};
use famsa_fast::profile::run_progressive_alignment;
use famsa_fast::refine::refine_alignment;
use famsa_fast::sequence::{GappedSeq, Sequence};
use famsa_fast::tree::build_guide_tree;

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

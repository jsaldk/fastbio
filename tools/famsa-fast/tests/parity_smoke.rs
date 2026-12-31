use famsa_fast::lcs::{
    calc_dist_f64, calc_pid_f32, famsa_cpu_build_bitmasks_u64, famsa_cpu_lcs_one_vs_many,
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

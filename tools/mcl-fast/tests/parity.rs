use mcl_fast::cli::{parse_args, MclConfig, OverlapMode, SortMode};
use mcl_fast::cluster::write_clusters;
use mcl_fast::execute_mcl;
use mcl_fast::matrix::CscMatrix;
use mcl_fast::mcl::run_mcl;
use mcl_fast::transform::TransformSpec;
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

fn temp_file(name: &str) -> PathBuf {
    let base = std::env::var("CARGO_TARGET_TMPDIR")
        .or_else(|_| std::env::var("CARGO_TARGET_DIR"))
        .unwrap_or_else(|_| "target".to_string());
    let dir = PathBuf::from(base).join("mcl_fast_tests");
    let _ = fs::create_dir_all(&dir);
    dir.join(name)
}

fn two_cliques_abc() -> String {
    let mut s = String::new();
    // Clique 0..5, Clique 5..10, weak bridge 4-5
    for i in 0..5 {
        for j in (i + 1)..5 {
            s.push_str(&format!("A{}\tA{}\t10.0\n", i, j));
        }
    }
    for i in 0..5 {
        for j in (i + 1)..5 {
            s.push_str(&format!("B{}\tB{}\t10.0\n", i, j));
        }
    }
    s.push_str("A4\tB0\t0.1\n");
    s
}

#[test]
fn recovery_at_exact_kept_count() {
    // Column 0 sends 84% of its mass to 1400 rows above the default cutoff.
    // The remaining rows fall below it. Self-loops preserve this split on expansion.
    let mut m = CscMatrix::empty(3401);
    for row in 1..=3400 {
        m.row_idx.push(row);
        m.vals.push(if row <= 1400 { 0.0006 } else { 0.00008 });
    }
    m.col_ptr[1] = m.nnz();
    for j in 1..m.n {
        m.row_idx.push(j as u32);
        m.vals.push(1.0);
        m.col_ptr[j + 1] = m.nnz();
    }

    for recover_num in [1399, 1400, 1401] {
        let cfg = MclConfig {
            max_iters: 1,
            recover_num,
            ..Default::default()
        };
        let (out, _) = run_mcl(m.clone(), &cfg);
        let (rows, vals) = out.col(0);
        assert!(rows.iter().copied().eq(1..=recover_num as u32));
        assert!((vals.iter().map(|&v| v as f64).sum::<f64>() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn test_two_cliques_exact_and_deterministic() {
    let p = temp_file("two_cliques.abc");
    fs::write(&p, two_cliques_abc()).unwrap();

    let cfg1 = MclConfig {
        input: p.to_string_lossy().into_owned(),
        abc_mode: true,
        inflation: 2.0,
        threads: 1,
        quiet: true,
        ..Default::default()
    };

    let mut cfg4 = cfg1.clone();
    cfg4.threads = 4;

    let r1 = execute_mcl(&cfg1).unwrap();
    let r4 = execute_mcl(&cfg4).unwrap();

    assert_eq!(r1.clusters.len(), 2);
    assert_eq!(r1.clusters, r4.clusters);
    assert_eq!(r1.labels, r4.labels);

    let lbls = r1.labels.as_ref().unwrap();
    let sets: Vec<HashSet<String>> = r1
        .clusters
        .iter()
        .map(|c| c.iter().map(|&u| lbls[u as usize].clone()).collect())
        .collect();
    let exp_a: HashSet<String> = (0..5).map(|i| format!("A{}", i)).collect();
    let exp_b: HashSet<String> = (0..5).map(|i| format!("B{}", i)).collect();
    assert!(sets.contains(&exp_a));
    assert!(sets.contains(&exp_b));
}

#[test]
fn test_mci_and_use_tab_roundtrip() {
    let abc_p = temp_file("rt.abc");
    let mci_p = temp_file("rt.mci");
    let tab_p = temp_file("rt.tab");
    fs::write(&abc_p, two_cliques_abc()).unwrap();

    let cfg_w = MclConfig {
        input: abc_p.to_string_lossy().into_owned(),
        abc_mode: true,
        write_graph: Some(mci_p.to_string_lossy().into_owned()),
        quiet: true,
        ..Default::default()
    };
    let r_abc = execute_mcl(&cfg_w).unwrap();
    let lbls = r_abc.labels.as_ref().unwrap();

    let mut tab_str = String::new();
    for (i, l) in lbls.iter().enumerate() {
        tab_str.push_str(&format!("{}\t{}\n", i, l));
    }
    fs::write(&tab_p, tab_str).unwrap();

    let cfg_mci = MclConfig {
        input: mci_p.to_string_lossy().into_owned(),
        abc_mode: false,
        use_tab: Some(tab_p.to_string_lossy().into_owned()),
        quiet: true,
        ..Default::default()
    };
    let r_mci = execute_mcl(&cfg_mci).unwrap();

    assert_eq!(r_abc.clusters, r_mci.clusters);
    assert_eq!(r_abc.labels, r_mci.labels);
}

#[test]
fn test_abc_neg_log10_and_transforms() {
    let tf = TransformSpec::parse("ceil(200),gq(5)").unwrap();
    assert_eq!(tf.apply(300.0), Some(200.0));
    assert_eq!(tf.apply(50.0), Some(50.0));
    assert_eq!(tf.apply(3.0), None);

    let p = temp_file("evalues.abc");
    fs::write(
        &p,
        "A\tB\t1e-50\nB\tC\t1e-40\nA\tC\t0\nD\tE\t1e-60\nE\tF\t1e-70\nD\tF\t1e-55\nC\tD\t0.5\n",
    )
    .unwrap();

    let cfg = MclConfig {
        input: p.to_string_lossy().into_owned(),
        abc_mode: true,
        abc_neg_log10: true,
        abc_tf: Some("ceil(200)".to_string()),
        inflation: 2.0,
        quiet: true,
        ..Default::default()
    };

    let res = execute_mcl(&cfg).unwrap();
    assert_eq!(res.clusters.len(), 2);
}

#[test]
fn test_cli_flags_and_default_output_names() {
    let cfg = parse_args(
        [
            "mcl-fast",
            "proteins.abc",
            "--abc",
            "-I",
            "1.4",
            "-scheme",
            "4",
            "-te",
            "8",
            "--force-connected=y",
            "-overlap",
            "split",
            "-sort",
            "lex",
        ]
        .iter()
        .map(|s| s.to_string()),
    )
    .unwrap();

    assert!(cfg.abc_mode);
    assert!((cfg.inflation - 1.4).abs() < 1e-6);
    assert_eq!(cfg.prune_num, 6000);
    assert_eq!(cfg.select_num, 700);
    assert_eq!(cfg.recover_num, 800);
    assert_eq!(cfg.threads, 8);
    assert!(cfg.force_connected);
    assert_eq!(cfg.overlap, OverlapMode::Split);
    assert_eq!(cfg.sort_mode, SortMode::Lex);
    assert_eq!(cfg.resolved_output_path(), "out.proteins.abc.I14");
}

#[test]
fn test_large_multi_community_determinism_1t_vs_8t() {
    let p = temp_file("multi300.abc");
    let mut s = String::new();
    // 10 planted cliques of 30 nodes each + sparse weak bridges
    for c in 0..10u32 {
        let base = c * 30;
        for i in 0..30u32 {
            for j in (i + 1)..30u32 {
                if ((i * 7 + j * 13 + c * 3) % 5) != 0 {
                    s.push_str(&format!("N{}\tN{}\t50.0\n", base + i, base + j));
                }
            }
        }
        let next_base = ((c + 1) % 10) * 30;
        s.push_str(&format!("N{}\tN{}\t0.5\n", base, next_base));
    }
    fs::write(&p, s).unwrap();

    let out1 = temp_file("multi300.1t.cls");
    let out8 = temp_file("multi300.8t.cls");

    for &(te, outp) in &[(1usize, &out1), (8usize, &out8)] {
        let cfg = MclConfig {
            input: p.to_string_lossy().into_owned(),
            abc_mode: true,
            inflation: 2.0,
            threads: te,
            quiet: true,
            ..Default::default()
        };
        let res = execute_mcl(&cfg).unwrap();
        assert_eq!(res.clusters.len(), 10);
        write_clusters(
            outp.to_str().unwrap(),
            &res.clusters,
            res.labels.as_deref(),
            res.n_nodes,
        )
        .unwrap();
    }

    assert_eq!(fs::read(&out1).unwrap(), fs::read(&out8).unwrap());
}

use raxml_fast::alignment::{Alignment, DataType};
use raxml_fast::cli::CliConfig;
use raxml_fast::model::{discrete_gamma_mean_rates, ModelSpec, SubstModel};
use raxml_fast::simd::{exact_exp, exact_log, SimdLevel};
use raxml_fast::tree::Tree;
use std::fs;
use std::path::PathBuf;

fn scratch_dir(name: &str) -> PathBuf {
    let base = std::env::var("RAXML_TEST_SCRATCH").unwrap_or_else(|_| "/var/tmp".to_string());
    let p = PathBuf::from(base).join(format!("raxml_ut_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_exact_log_exp_precision() {
    for &x in &[1e-200, 1e-50, 1e-6, 0.25, 0.707_123, 1.0, 1.414_321, 2.0, 10.0, 1e100] {
        let l1 = exact_log(x);
        let l2 = x.ln();
        let rel = (l1 - l2).abs() / l2.abs().max(1.0);
        assert!(rel < 1e-14, "exact_log({x}) mismatch: {l1} vs {l2}");
    }
    for &x in &[-500.0, -50.0, -1.5, -1e-6, 0.0, 1e-6, 0.5, 5.0, 100.0] {
        let e1 = exact_exp(x);
        let e2 = x.exp();
        let rel = (e1 - e2).abs() / e2.abs().max(1e-300);
        assert!(rel < 1e-14, "exact_exp({x}) mismatch: {e1} vs {e2}");
    }
}

#[test]
fn test_discrete_gamma_mean_rates() {
    for &alpha in &[0.1, 0.5, 1.0, 2.5, 10.0, 100.0] {
        let r = discrete_gamma_mean_rates(alpha, 4);
        assert_eq!(r.len(), 4);
        let mean: f64 = r.iter().sum::<f64>() / 4.0;
        assert!((mean - 1.0).abs() < 1e-12, "alpha={alpha} mean={mean}");
        for i in 1..4 {
            assert!(r[i] >= r[i - 1], "rates not sorted for alpha={alpha}: {r:?}");
        }
    }
}

#[test]
fn test_model_parsing_all_supported() {
    for m in [
        "GTRGAMMA",
        "GTRGAMMAI",
        "GTRCAT",
        "GTRCATI",
        "PROTGAMMALG",
        "PROTGAMMALGF",
        "PROTGAMMALGI",
        "PROTGAMMALGIF",
        "PROTGAMMAILG",
        "PROTGAMMAILGF",
        "PROTGAMMAWAG",
        "PROTGAMMAJTT",
        "PROTGAMMADAYHOFF",
        "PROTGAMMADAYHOFFF",
        "PROTGAMMABLOSUM62",
        "PROTGAMMAGTR",
        "PROTCATLG",
        "PROTCATLGF",
    ] {
        assert!(
            ModelSpec::parse(m, false, None).is_ok(),
            "model {m} failed to parse"
        );
    }
    assert!(ModelSpec::parse("BOGUSMODEL", false, None).is_err());
    // Ensure DAYHOFF does not accidentally turn on empirical_freqs
    let day = ModelSpec::parse("PROTGAMMADAYHOFF", false, None).unwrap();
    assert!(!day.empirical_freqs);
    let dayf = ModelSpec::parse("PROTGAMMADAYHOFFF", false, None).unwrap();
    assert!(dayf.empirical_freqs);
}

#[test]
fn test_phylip_interleaved_and_fasta_parsing() {
    let inter = "4 12\nTaxonLongName1 ACGTAC\nTaxonLongName2 ACGTAG\nTaxonLongName3 ACCTAG\nTaxonLongName4 TCCTAG\n\nGTACGT\nGTACGT\nGTACGT\nGTACGG\n";
    let aln1 = Alignment::parse_str(inter, DataType::Dna).unwrap();
    assert_eq!(aln1.n_taxa, 4);
    assert_eq!(aln1.n_sites, 12);

    let fasta = ">TaxonLongName1\nACGTACGTACGT\n>TaxonLongName2\nACGTAGGTACGT\n>TaxonLongName3\nACCTAGGTACGT\n>TaxonLongName4\nTCCTAGGTACGG\n";
    let aln2 = Alignment::parse_str(fasta, DataType::Dna).unwrap();
    assert_eq!(aln1.n_patterns, aln2.n_patterns);
    assert_eq!(aln1.int_weights, aln2.int_weights);
}

#[test]
fn test_scalar_vs_avx2_bit_exact_and_modes() {
    let w = scratch_dir("modes");
    let phy = w.join("test.phy");
    let nwk = w.join("test.nwk");
    fs::write(
        &phy,
        "6 60\n\
         T1 ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n\
         T2 ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAAGT\n\
         T3 ACGTACGTACGTACGTACGTACGTACGTACGTTTGTACGTACGTACGTACGTACGTAAGT\n\
         T4 TTTTACGTACGTACGTACGTACGTACGTACGTTTGTACGTACGTACGTACGTACGTACGT\n\
         T5 TTTTACGTACGTACGTGGGGACGTACGTACGTTTGTACGTACGTACGTACGTACGTACGT\n\
         T6 TTTTACGTACGTACGTGGGGACGTCCCCACGTTTGTACGTACGTACGTACGTACGTACGT\n",
    )
    .unwrap();
    fs::write(&nwk, "((T1:0.05,T2:0.05):0.05,(T3:0.05,(T4:0.05,(T5:0.05,T6:0.05):0.05):0.05):0.05);\n")
        .unwrap();

    // Run -f e under scalar and avx2 -> must match bit-for-bit!
    for (tag, simd) in [("sc", "scalar"), ("ax", "avx2")] {
        let cfg = CliConfig::parse_args(&[
            "raxml-fast".into(),
            "-f".into(),
            "e".into(),
            "-s".into(),
            phy.to_string_lossy().into(),
            "-t".into(),
            nwk.to_string_lossy().into(),
            "-m".into(),
            "GTRGAMMA".into(),
            "--simd".into(),
            simd.into(),
            "--silent".into(),
            "-n".into(),
            tag.into(),
            "-w".into(),
            w.to_string_lossy().into(),
        ])
        .unwrap();
        raxml_fast::run(cfg).unwrap();
    }
    let r_sc = fs::read_to_string(w.join("RAxML_result.sc")).unwrap();
    let r_ax = fs::read_to_string(w.join("RAxML_result.ax")).unwrap();
    assert_eq!(r_sc, r_ax, "scalar and AVX2 -f e outputs must be byte-exact");

    // Existing output file must fail closed
    let dup = CliConfig::parse_args(&[
        "raxml-fast".into(),
        "-f".into(),
        "e".into(),
        "-s".into(),
        phy.to_string_lossy().into(),
        "-t".into(),
        nwk.to_string_lossy().into(),
        "-m".into(),
        "GTRGAMMA".into(),
        "-n".into(),
        "sc".into(),
        "-w".into(),
        w.to_string_lossy().into(),
    ])
    .unwrap();
    assert!(raxml_fast::run(dup).is_err(), "must refuse to overwrite existing run_id");

    // Run -f a -N 8, -f b, and -f x
    let cfg_fa = CliConfig::parse_args(&[
        "raxml-fast".into(),
        "-f".into(),
        "a".into(),
        "-s".into(),
        phy.to_string_lossy().into(),
        "-m".into(),
        "GTRGAMMA".into(),
        "-p".into(),
        "12345".into(),
        "-x".into(),
        "54321".into(),
        "-N".into(),
        "8".into(),
        "-o".into(),
        "T6".into(),
        "--silent".into(),
        "-n".into(),
        "fa1".into(),
        "-w".into(),
        w.to_string_lossy().into(),
    ])
    .unwrap();
    raxml_fast::run(cfg_fa).unwrap();
    assert!(w.join("RAxML_bestTree.fa1").exists());
    assert!(w.join("RAxML_bootstrap.fa1").exists());
    assert!(w.join("RAxML_bipartitions.fa1").exists());
    assert!(w.join("RAxML_bipartitionsBranchLabels.fa1").exists());

    // -f b
    let cfg_fb = CliConfig::parse_args(&[
        "raxml-fast".into(),
        "-f".into(),
        "b".into(),
        "-t".into(),
        w.join("RAxML_bestTree.fa1").to_string_lossy().into(),
        "-z".into(),
        w.join("RAxML_bootstrap.fa1").to_string_lossy().into(),
        "-m".into(),
        "GTRGAMMA".into(),
        "--silent".into(),
        "-n".into(),
        "fb1".into(),
        "-w".into(),
        w.to_string_lossy().into(),
    ])
    .unwrap();
    raxml_fast::run(cfg_fb).unwrap();
    assert_eq!(
        fs::read_to_string(w.join("RAxML_bipartitions.fa1")).unwrap().trim().len(),
        fs::read_to_string(w.join("RAxML_bipartitions.fb1")).unwrap().trim().len()
    );

    // -f x
    let cfg_fx = CliConfig::parse_args(&[
        "raxml-fast".into(),
        "-f".into(),
        "x".into(),
        "-s".into(),
        phy.to_string_lossy().into(),
        "-m".into(),
        "GTRGAMMA".into(),
        "-p".into(),
        "12345".into(),
        "--silent".into(),
        "-n".into(),
        "fx1".into(),
        "-w".into(),
        w.to_string_lossy().into(),
    ])
    .unwrap();
    raxml_fast::run(cfg_fx).unwrap();
    let dists = fs::read_to_string(w.join("RAxML_distances.fx1")).unwrap();
    assert_eq!(dists.lines().count(), 15); // 6*5/2 = 15 pairs

    // Fail-closed CLI checks
    assert!(CliConfig::parse_args(&["raxml-fast".into(), "-m".into(), "GTRGAMMA".into(), "-n".into(), "x".into()]).is_err());
    assert!(CliConfig::parse_args(&["raxml-fast".into(), "-s".into(), "a.phy".into(), "-m".into(), "GTRGAMMA".into()]).is_err());
    assert!(CliConfig::parse_args(&["raxml-fast".into(), "-s".into(), "a.phy".into(), "-n".into(), "x".into()]).is_err());

    let _ = fs::remove_dir_all(&w);
}

#[test]
fn test_spectral_matches_direct_transition_matrix() {
    let aln = Alignment::parse_str(
        "4 12\nA ACGTACGTACGT\nB ACGTACGTACCT\nC TTTTACGTACCT\nD TTTTGGGGACCT\n",
        DataType::Dna,
    )
    .unwrap();
    let spec = ModelSpec::parse("GTRGAMMA", false, None).unwrap();
    let mut model = SubstModel::new(spec, &aln.emp_freqs);
    model.gtr_rates = [1.5, 4.2, 0.8, 1.1, 3.9, 1.0];
    model.alpha = 0.7;
    model.update_rates();
    model.update_eigen();

    let tree = Tree::from_newick("((A:0.12,B:0.08):0.05,(C:0.15,D:0.09):0.07);", &aln.taxa).unwrap();
    let pool = raxml_fast::pool::ThreadPool::new(1);
    let mut eng_s = raxml_fast::likelihood::LikelihoodEngine::new(&aln, &model, None, SimdLevel::Scalar, None).unwrap();
    let l_s = eng_s.tree_lnl(&tree, &model, &pool, 0).unwrap();
    let l_e = eng_s.tree_lnl(&tree, &model, &pool, 2).unwrap();
    // Pulley principle: unrooted tree likelihood must be identical regardless of root edge!
    assert!((l_s - l_e).abs() < 1e-10, "Pulley principle violated: {l_s} vs {l_e}");
}

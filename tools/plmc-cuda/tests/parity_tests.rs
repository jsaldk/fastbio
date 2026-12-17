use plmc_cuda::cpu_engine::{
    count_pair_marginals_cpu, reweight_counts_cpu, CpuBackendF32, CpuBackendF64,
};
use plmc_cuda::lbfgs::{run_lbfgs, LbfgsParams};
use plmc_cuda::msa::{
    build_seq_transposed, count_single_marginals, exact_reweight_cutoff, init_params, read_msa,
    ReadOptions, CODES_AA,
};
use plmc_cuda::output::{
    compute_coupling_scores, read_params_full, write_params_full, OutputMeta,
};
use plmc_cuda::{run_plmc, DevicePref, PlmcOptions, Precision};
use std::path::Path;
use std::time::Instant;

#[test]
fn test_reweight_exact_vs_naive() {
    let path = match std::env::var("PLMC_TEST_DHFR") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let path = path.as_path();
    if !path.exists() {
        return;
    }
    let opts = ReadOptions {
        alphabet: CODES_AA,
        is_default_aa: true,
        target: Some("DYR_ECOLI"),
        gap_reduce: true,
        force_a3m: false,
        quiet: true,
    };
    let ali = read_msa(path, &opts).unwrap();
    assert_eq!(ali.n_sites, 159);
    assert_eq!(ali.n_seqs, 3616);
    assert_eq!(ali.n_skipped_seqs, 13);
    assert_eq!(ali.n_codes, 20);
    assert_eq!(ali.offsets[0], 1);
    assert_eq!(ali.offsets[158], 171);

    let counts = reweight_counts_cpu(&ali, 0.20);
    let n_eff: f64 = counts.iter().map(|&c| 1.0 / (c as f64)).sum();
    // Matches reference upstream PLMC DHFR nEff = 1568.1042...
    assert!(
        (n_eff - 1568.104248).abs() < 1e-3,
        "unexpected DHFR nEff: {n_eff}"
    );

    // Check exact match against naive O(N^2 L) on first 40 sequences
    let cutoff = exact_reweight_cutoff(0.20, ali.n_sites);
    for s in 0..40 {
        let mut expected = 1u32;
        let rs = &ali.seq_row_major[s * ali.n_sites..(s + 1) * ali.n_sites];
        for t in 0..ali.n_seqs {
            if s == t {
                continue;
            }
            let rt = &ali.seq_row_major[t * ali.n_sites..(t + 1) * ali.n_sites];
            let id: i32 = rs.iter().zip(rt).filter(|(a, b)| a == b).count() as i32;
            if id >= cutoff {
                expected += 1;
            }
        }
        assert_eq!(counts[s], expected, "mismatch at seq {s}");
    }
}

#[test]
fn test_gradient_finite_difference_standard_and_gapreduce() {
    let dir = std::env::temp_dir().join("plmc_cuda_grad_test");
    let _ = std::fs::create_dir_all(&dir);
    let fasta = dir.join("tiny.a2m");
    std::fs::write(
        &fasta,
        ">s1\n-ACD\n>s2\nAAC-\n>s3\nCD-A\n>s4\n-DDA\n>s5\nACDA\n>s6\nCCDD\n",
    )
    .unwrap();

    for &(gap_reduce, lambda_group) in &[(false, 0.0), (true, 0.0), (false, 0.5), (true, 0.5)] {
        let ro = ReadOptions {
            alphabet: "-ACD",
            is_default_aa: false,
            target: None,
            gap_reduce,
            force_a3m: false,
            quiet: true,
        };
        let mut ali = read_msa(&fasta, &ro).unwrap();
        ali.weights = vec![1.0, 0.5, 0.75, 1.25, 0.8, 0.6];
        ali.n_eff = ali.weights.iter().sum();
        count_single_marginals(&mut ali, gap_reduce);
        let seq_t = build_seq_transposed(&ali, gap_reduce);
        let l = ali.n_sites;
        let q = ali.n_codes;
        let n_pairs = l * (l - 1) / 2;
        let mut x = init_params(&ali, false);
        for (idx, v) in x.iter_mut().enumerate() {
            *v += 0.07 * ((idx as f64 * 1.37).sin());
        }
        let lh = vec![0.15; l];
        let le = vec![2.5; n_pairs];

        let mut be = CpuBackendF64::new(
            l,
            ali.n_seqs,
            q,
            gap_reduce,
            seq_t,
            ali.weights.clone(),
            lh,
            le,
            lambda_group,
            0,
            &x,
        );
        let mut g = vec![0.0f64; x.len()];
        let (_fx, _) = be.eval_external(&x, &mut g);

        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for k in 0..x.len() {
            let orig = x[k];
            x[k] = orig + eps;
            let (fp, _) = be.eval_external(&x, &mut vec![0.0; x.len()]);
            x[k] = orig - eps;
            let (fm, _) = be.eval_external(&x, &mut vec![0.0; x.len()]);
            x[k] = orig;
            let num_g = (fp - fm) / (2.0 * eps);
            let err = (num_g - g[k]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-7,
            "finite-diff gradient mismatch (gap_reduce={gap_reduce}, lg={lambda_group}): max_err={max_err}"
        );
    }
}

#[test]
fn test_cpu_fp64_vs_fp32_and_params_roundtrip() {
    let path = match std::env::var("PLMC_TEST_POTTS3") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let path = path.as_path();
    if !path.exists() {
        return;
    }
    let dir = std::env::temp_dir().join("plmc_cuda_potts_test");
    let _ = std::fs::create_dir_all(&dir);
    let params_path = dir.join("potts3.params");
    let ec_path = dir.join("potts3.ec");

    let mut opts64 = PlmcOptions::default();
    opts64.align_file = path.to_path_buf();
    opts64.alphabet = "_*^".to_string();
    opts64.is_default_aa = false;
    opts64.theta = -1.0;
    opts64.lambda_h = 1.0;
    opts64.lambda_e = 1.0;
    opts64.max_iter = 20;
    opts64.device = DevicePref::Cpu;
    opts64.precision = Precision::Fp64;
    opts64.output_file = Some(params_path.clone());
    opts64.couplings_file = Some(ec_path.clone());
    opts64.quiet = true;

    let res64 = run_plmc(&opts64).unwrap();
    let s64 = res64.summary.unwrap();
    // Exact match with reference upstream PLMC iter 20: fx = 6808.1, -loglk = 5460.3
    assert!(
        (s64.fx - 6808.08).abs() < 0.2,
        "potts3 fp64 fx mismatch: {}",
        s64.fx
    );

    let mut opts32 = opts64.clone();
    opts32.precision = Precision::Fp32;
    opts32.output_file = None;
    opts32.couplings_file = None;
    let res32 = run_plmc(&opts32).unwrap();
    let s32 = res32.summary.unwrap();
    assert!(
        (s32.fx - s64.fx).abs() < 0.5,
        "potts3 fp32 vs fp64 fx mismatch: {} vs {}",
        s32.fx,
        s64.fx
    );

    // Check binary .params roundtrip
    let pf = read_params_full(&params_path).unwrap();
    assert_eq!(pf.n_sites, 60);
    assert_eq!(pf.n_codes, 3);
    assert_eq!(pf.n_seqs, 500);
    assert_eq!(pf.n_skipped_seqs, 0);
    assert_eq!(pf.alphabet, b"_*^");
    assert_eq!(pf.hi.len(), 60 * 3);
    assert_eq!(pf.eij.len(), (60 * 59 / 2) * 9);
    assert_eq!(pf.fij.len(), (60 * 59 / 2) * 9);

    // Check top coupling is nearest-neighbor (i, i+1)
    let scores = compute_coupling_scores(&res64.x, &res64.ali, false);
    assert!((scores[0] - 3.362079).abs() < 1e-4, "pair (1,2) score={}", scores[0]);

    // Check CpuBackendF32 direct L-BFGS convergence
    let mut ali = res64.ali.clone();
    let seq_t = build_seq_transposed(&ali, false);
    let fij = count_pair_marginals_cpu(&seq_t, &ali.weights, ali.n_eff, 60, 500, 3, false);
    ali.fij = Some(fij);
    let x0 = init_params(&ali, false);
    let mut be32 = CpuBackendF32::new(
        60,
        500,
        3,
        false,
        seq_t,
        &ali.weights,
        vec![1.0; 60],
        vec![1.0; 60 * 59 / 2],
        0.0,
        0,
        &x0,
    );
    let lp = LbfgsParams {
        max_iterations: 5,
        quiet: true,
        ..LbfgsParams::default()
    };
    let s5 = run_lbfgs(&mut be32, &lp, Instant::now()).unwrap();
    assert!(s5.fx < 12000.0);

    // Also test write_params_full directly
    let p2 = dir.join("potts3_2.params");
    write_params_full(
        &p2,
        &res64.x,
        &ali,
        &OutputMeta {
            max_iter: 20,
            theta: -1.0,
            scale: 1.0,
            lambda_h: 1.0,
            lambda_e: 1.0,
            lambda_group: 0.0,
            gap_reduce: false,
            zero_apc: false,
        },
    )
    .unwrap();
    assert_eq!(
        std::fs::metadata(&params_path).unwrap().len(),
        std::fs::metadata(&p2).unwrap().len()
    );
}

#[test]
fn test_a3m_auto_strip_insertions() {
    let dir = std::env::temp_dir().join("plmc_cuda_a3m_test");
    let _ = std::fs::create_dir_all(&dir);
    let a3m = dir.join("test.a3m");
    std::fs::write(&a3m, ">q\nACDE\n>h1\nAabCDE\n>h2\n-CDxyzE\n").unwrap();
    let ro = ReadOptions {
        alphabet: CODES_AA,
        is_default_aa: true,
        target: None,
        gap_reduce: false,
        force_a3m: false,
        quiet: true,
    };
    let ali = read_msa(&a3m, &ro).unwrap();
    assert_eq!(ali.n_sites, 4);
    assert_eq!(ali.n_seqs, 3);
}

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use dialignt_fast::cli::{parse_args, Action, DeviceMode, SeqMode, SimdMode};
use dialignt_fast::conf::{pair_log_f_q16, ProbTables, ScoreMatrix};
use dialignt_fast::engine::run;
use dialignt_fast::fasta::read_fasta;
use dialignt_fast::simd::{scan_pair_cpu, PairScanScratch, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR};

fn tmp_dir(tag: &str) -> PathBuf {
    let root = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".to_string());
    let base = PathBuf::from(root).join("dialignt_fast_tests").join(format!(
        "{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

fn check_msa_invariants(in_seqs: &[(&str, &str)], out_fasta: &str) -> Vec<String> {
    let mut recs: Vec<(String, String)> = Vec::new();
    let mut cur_h = String::new();
    let mut cur_s = String::new();
    for line in out_fasta.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Some(h) = l.strip_prefix('>') {
            if !cur_h.is_empty() {
                recs.push((std::mem::take(&mut cur_h), std::mem::take(&mut cur_s)));
            }
            cur_h = h.to_string();
        } else {
            cur_s.push_str(l);
        }
    }
    if !cur_h.is_empty() {
        recs.push((cur_h, cur_s));
    }
    assert_eq!(recs.len(), in_seqs.len(), "sequence count mismatch");
    let aln_len = recs[0].1.len();
    assert!(aln_len > 0, "empty alignment");
    let mut rows = Vec::new();
    for ((eh, es), (gh, gs)) in in_seqs.iter().zip(recs.iter()) {
        assert_eq!(gh, eh, "header mismatch");
        assert_eq!(gs.len(), aln_len, "row length mismatch for {gh}");
        let unaligned: String = gs
            .chars()
            .filter(|&c| c != '-')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        assert_eq!(unaligned, *es, "sequence residue preservation failed for {gh}");
        rows.push(gs.clone());
    }
    rows
}

#[test]
fn test_simd_bit_exact_scalar_avx2_avx512() {
    let smat = ScoreMatrix::builtin_protein(0);
    let (probs, _) = ProbTables::compute_from_matrix(&smat, 40, false);
    let sa = smat.encode_seq(
        b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE",
    );
    let sb = smat.encode_seq(
        b"AAAAMKTAYVAKQRQISFVKSYFSRQLEERLGLIEVQAPILSRVGQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQLAAALE",
    );
    let log_f = pair_log_f_q16(sa.len(), sb.len());
    let min_sc = probs.compute_min_score_for_len(1, smat.max_single_score, log_f, 0);

    let mut sc1 = PairScanScratch::new(128);
    let mut sc2 = PairScanScratch::new(128);
    let mut sc3 = PairScanScratch::new(128);

    let r_scalar = scan_pair_cpu(
        SIMD_SCALAR, &sa, &sb, &smat, &probs, &min_sc, 1, log_f, 0, 4, 16, &mut sc1,
    )
    .to_vec();
    let r_avx2 = scan_pair_cpu(
        SIMD_AVX2, &sa, &sb, &smat, &probs, &min_sc, 1, log_f, 0, 4, 16, &mut sc2,
    )
    .to_vec();
    let r_avx512 = scan_pair_cpu(
        SIMD_AVX512, &sa, &sb, &smat, &probs, &min_sc, 1, log_f, 0, 4, 16, &mut sc3,
    )
    .to_vec();

    assert!(!r_scalar.is_empty(), "expected non-empty fragments");
    assert_eq!(r_scalar, r_avx2, "AVX2 differs from scalar");
    assert_eq!(r_scalar, r_avx512, "AVX-512 differs from scalar");

    // Also test DNA identity fast path
    let dmat = ScoreMatrix::builtin_dna(0);
    let (dprobs, _) = ProbTables::compute_from_matrix(&dmat, 40, true);
    let da = dmat.encode_seq(b"ATGCGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTACGATCGATCGATCG");
    let db = dmat.encode_seq(b"TTTTATGCGATCGTTCGATCGATCGTAGCTAGCTTGCTAGCTAGCTACGATCGATCGATCGAAAA");
    let dlog_f = pair_log_f_q16(da.len(), db.len());
    let dmin_sc = dprobs.compute_min_score_for_len(1, dmat.max_single_score, dlog_f, 0);

    let dr_scalar = scan_pair_cpu(
        SIMD_SCALAR, &da, &db, &dmat, &dprobs, &dmin_sc, 1, dlog_f, 0, 4, 1, &mut sc1,
    )
    .to_vec();
    let dr_avx2 = scan_pair_cpu(
        SIMD_AVX2, &da, &db, &dmat, &dprobs, &dmin_sc, 1, dlog_f, 0, 4, 1, &mut sc2,
    )
    .to_vec();
    let dr_avx512 = scan_pair_cpu(
        SIMD_AVX512, &da, &db, &dmat, &dprobs, &dmin_sc, 1, dlog_f, 0, 4, 1, &mut sc3,
    )
    .to_vec();
    assert!(!dr_scalar.is_empty(), "expected non-empty DNA fragments");
    assert_eq!(dr_scalar, dr_avx2, "DNA AVX2 differs from scalar");
    assert_eq!(dr_scalar, dr_avx512, "DNA AVX-512 differs from scalar");
}

#[test]
fn test_protein_and_dna_alignment_and_determinism() {
    let dir = tmp_dir("prot_dna");
    let p_in = dir.join("p.fa");
    let p_seqs = [
        ("s1", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE"),
        ("s2", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQLAAALE"),
        ("s3", "AAAAMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEGGGG"),
        ("s4", "MKTAYVAKQRQISFVKSYFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIA"),
    ];
    let mut fasta_body = String::new();
    for (h, s) in &p_seqs {
        fasta_body.push_str(&format!(">{h}\n{s}\n"));
    }
    fs::write(&p_in, &fasta_body).unwrap();

    let out_1t = dir.join("p_1t.afa");
    let out_4t = dir.join("p_4t.afa");
    let out_scalar = dir.join("p_scalar.afa");

    for (out, threads, simd) in [
        (&out_1t, "1", "auto"),
        (&out_4t, "4", "auto"),
        (&out_scalar, "1", "scalar"),
    ] {
        let args: Vec<String> = vec![
            "--builtin-conf",
            "--threads",
            threads,
            "--simd",
            simd,
            p_in.to_str().unwrap(),
            out.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from)
        .collect();
        match parse_args(&args).unwrap() {
            Action::Run(cfg) => run(&cfg).unwrap(),
            _ => panic!("expected Run"),
        }
    }

    let s_1t = fs::read_to_string(&out_1t).unwrap();
    let s_4t = fs::read_to_string(&out_4t).unwrap();
    let s_sc = fs::read_to_string(&out_scalar).unwrap();
    assert_eq!(s_1t, s_4t, "1t != 4t");
    assert_eq!(s_1t, s_sc, "auto != scalar");

    let rows = check_msa_invariants(&p_seqs, &s_1t);
    // Core conserved motif must be uppercase aligned
    assert!(rows[0].contains("MKTAYI"));
    assert!(rows[2].starts_with("aaaaMKTAYI"));

    // DNA -D test
    let d_in = dir.join("d.fa");
    let d_seqs = [
        ("d1", "ATGCGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTACGATCGATCGATCG"),
        ("d2", "ATGCGATCGATCGATCGTAGCTAGCTAGCTAGCTACGATCGATCGATCG"),
        ("d3", "TTTTATGCGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTAGCTACGATCGATCGATCGAAAA"),
        ("d4", "ATGCGATCGTTCGATCGATCGTAGCTAGCTTGCTAGCTAGCTACGATCGATCGATCG"),
    ];
    let mut dfasta = String::new();
    for (h, s) in &d_seqs {
        dfasta.push_str(&format!(">{h}\n{s}\n"));
    }
    fs::write(&d_in, &dfasta).unwrap();

    let d_out = dir.join("d.afa");
    let args: Vec<String> = vec![
        "-D",
        "--builtin-conf",
        "--threads",
        "2",
        d_in.to_str().unwrap(),
        d_out.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_args(&args).unwrap() {
        Action::Run(cfg) => run(&cfg).unwrap(),
        _ => panic!("expected Run"),
    }
    let d_txt = fs::read_to_string(&d_out).unwrap();
    let drows = check_msa_invariants(&d_seqs, &d_txt);
    assert!(drows[0].chars().filter(|c| c.is_ascii_uppercase()).count() >= 40);

    // DNA translation -T and -T -P
    let t_out = dir.join("d_T.afa");
    let args_t: Vec<String> = vec![
        "-T",
        "--builtin-conf",
        d_in.to_str().unwrap(),
        t_out.to_str().unwrap(),
    ]
    .into_iter()
    .map(String::from)
    .collect();
    match parse_args(&args_t).unwrap() {
        Action::Run(cfg) => run(&cfg).unwrap(),
        _ => panic!("expected Run"),
    }
    let t_txt = fs::read_to_string(&t_out).unwrap();
    assert!(t_txt.contains(">d1"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gzip_input_and_compute_prob_table() {
    let dir = tmp_dir("gz_prob");
    let fa = dir.join("in.fa");
    let gz = dir.join("in.fa.gz");
    fs::write(&fa, ">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n>b\nMKTAYVAKQRQISFVKSYFSRQLEERLGLIEVQ\n").unwrap();
    let st = Command::new("gzip")
        .arg("-c")
        .arg(&fa)
        .output()
        .expect("gzip command");
    assert!(st.status.success());
    fs::write(&gz, &st.stdout).unwrap();

    let recs = read_fasta(&gz, 100).unwrap();
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].header, "a");

    // -C probability table generation
    let conf_dir = dir.join("conf");
    fs::create_dir_all(&conf_dir).unwrap();
    fs::write(
        conf_dir.join("dna_matrix.scr"),
        "A T G C #\n1 0 0 0 A\n1 0 0 T\n1 0 G\n1 C\n",
    )
    .unwrap();
    let args: Vec<String> = vec!["-D", "-C", "--max-frag-len", "10", conf_dir.to_str().unwrap()]
        .into_iter()
        .map(String::from)
        .collect();
    match parse_args(&args).unwrap() {
        Action::Run(cfg) => run(&cfg).unwrap(),
        _ => panic!("expected Run"),
    }
    let pt = fs::read_to_string(conf_dir.join("prob_table")).unwrap();
    assert!(pt.starts_with("10\n1 0 1.000000e0") || pt.starts_with("10\n1 0 1.000000e+00"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fail_closed_cli() {
    assert!(parse_args(&[]).is_err());
    assert!(parse_args(&["-Z".into(), "conf".into(), "in.fa".into()]).is_err());
    assert!(parse_args(&["--device".into(), "tpu".into(), "conf".into(), "in.fa".into()]).is_err());
    assert!(parse_args(&["--threads".into(), "0".into(), "conf".into(), "in.fa".into()]).is_err());
    assert!(parse_args(&["only_one_arg".into()]).is_err());

    // Valid parse check for default device = Cpu, threads = 1
    let a = parse_args(&["--builtin-conf".into(), "in.fa".into()]).unwrap();
    if let Action::Run(cfg) = a {
        assert_eq!(cfg.device, DeviceMode::Cpu);
        assert_eq!(cfg.threads, 1);
        assert_eq!(cfg.simd, SimdMode::Auto);
        assert_eq!(cfg.seq_mode, SeqMode::Protein);
    } else {
        panic!("expected Run");
    }
}

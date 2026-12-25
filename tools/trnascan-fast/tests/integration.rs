use std::fs;
use std::path::PathBuf;
use std::process::Command;

use trnascan_fast::cli::{parse_args, CliConfig, DomainMode};
use trnascan_fast::engine::run_scan;
use trnascan_fast::fasta::parse_fasta_bytes;
use trnascan_fast::report::{format_acedb, format_stats, format_structures, format_tabular};
use trnascan_fast::simd::{scan_blocks_cpu, SimdMode};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_trnascan-fast"))
}

fn revcomp(s: &str) -> String {
    s.bytes()
        .rev()
        .map(|b| match b {
            b'A' | b'a' => 'T',
            b'T' | b't' => 'A',
            b'C' | b'c' => 'G',
            b'G' | b'g' => 'C',
            _ => 'N',
        })
        .collect()
}

/// Synthetic canonical Type I Gly-GCC tRNA (75 bp, textbook cloverleaf)
const SYNTH_GLY_GCC: &str =
    "GCGGGCGTAGCTCAGTGGTAGAGCGGCTGCTTGCCATGCAGCAGGTCGCGGGTTCGAGTCCCGTCGCCCGCTCCA";

/// Synthetic Type II long-variable-arm Ser-GGA tRNA (92 bp)
const SYNTH_SER_GGA: &str =
    "GGAAGGGTGGCCGAGCGGTCGAAGGCGCGGCGCTGGAAACGCCGTGTACCCCGTTTGGGGTACCGAGGGTTCGAATCCCTCCCCTTCCGCCA";

/// Synthetic Selenocysteine SeC(p) TCA tRNA (95 bp, 8bp acceptor stem)
const SYNTH_SEC_TCA: &str =
    "GGGAGAGGTTGGCCGGCTGGTGCCGCCCCGGGACTTCAAATCCCGTGGGAGGTCCCGCAAGGGAGCTCCGGAGGGTTCGATTCCCTCCCTCTCCC";

/// Synthetic archaeal/eukaryotic intron-containing Met-CAT tRNA (110 bp, 36-nt canonical 37/38 intron)
const SYNTH_MET_INTRON: &str =
    "GCCGGGGTGGCTCAGCTGGTTAGAGCGCACGGCTCATAGGGTAACTAAGCGTGCTCTGACTTTTTTCCTGGGATACCGTGAGATCGCGGGTTCGAGTCCCGCTCCCGGCT";

#[test]
fn cli_fail_closed_validation() {
    assert!(parse_args(&[]).is_err());
    assert!(parse_args(&["-B".into(), "-A".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["-B".into(), "-E".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["-X".into(), "notanumber".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["-X".into(), "9999".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["--thread".into(), "0".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["-t".into(), "0".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["--device".into(), "tpu".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["--gpu".into(), "2".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["--simd".into(), "neon".into(), "x.fa".into()]).is_err());
    assert!(parse_args(&["--unknown-flag".into(), "x.fa".into()]).is_err());

    // Missing input file must exit non-zero
    let st = Command::new(bin_path())
        .arg("-B")
        .arg("/nonexistent/path/to/genome.fa")
        .output()
        .expect("spawn binary");
    assert!(!st.status.success());

    // --device gpu with no visible GPU must fail closed
    let st_gpu = Command::new(bin_path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["-B", "--device", "gpu", "/nonexistent/path/to/genome.fa"])
        .output()
        .expect("spawn binary");
    assert!(!st_gpu.status.success());
}

#[test]
fn detects_type1_type2_sec_intron_both_strands() {
    let pad = "ACGTCTAGCTGACTGATCGTAGCTAGCTGATCGATCGATGCTAGCTGACTGATCGATGCTAGCTGATCGA".repeat(3);
    let rc_gly = revcomp(SYNTH_GLY_GCC);
    let rc_intron = revcomp(SYNTH_MET_INTRON);

    // Test Bacterial mode: Type I (+ and -), Type II Ser, and SeC(p)
    let fa_bact = format!(
        ">bact_test\n{pad}{SYNTH_GLY_GCC}{pad}{SYNTH_SER_GGA}{pad}{SYNTH_SEC_TCA}{pad}{rc_gly}{pad}\n"
    );
    let contigs_b = parse_fasta_bytes(fa_bact.as_bytes()).unwrap();
    let cfg_b = CliConfig {
        domain: DomainMode::Bacterial,
        threads: 2,
        ..Default::default()
    };
    let sum_b = run_scan(&cfg_b, &contigs_b).unwrap();
    let hits_b = &sum_b.results[0].hits;
    assert_eq!(hits_b.len(), 4, "expected 4 bacterial tRNAs, got {hits_b:#?}");
    assert_eq!(hits_b[0].trna_type, "Gly");
    assert_eq!(hits_b[0].anticodon, "GCC");
    assert!(hits_b[0].is_forward);
    assert_eq!(hits_b[1].trna_type, "Ser");
    assert_eq!(hits_b[1].anticodon, "GGA");
    assert!(hits_b[1].is_forward);
    assert_eq!(hits_b[2].trna_type, "SeC(p)");
    assert_eq!(hits_b[2].anticodon, "TCA");
    assert!(hits_b[2].is_forward);
    assert_eq!(hits_b[3].trna_type, "Gly");
    assert_eq!(hits_b[3].anticodon, "GCC");
    assert!(!hits_b[3].is_forward);
    assert!(hits_b[3].begin > hits_b[3].end);

    // Test Archaeal mode: intron-containing Met-CAT on both '+' and '-' strands
    let fa_arch = format!(">arch_test\n{pad}{SYNTH_MET_INTRON}{pad}{rc_intron}{pad}\n");
    let contigs_a = parse_fasta_bytes(fa_arch.as_bytes()).unwrap();
    let cfg_a = CliConfig {
        domain: DomainMode::Archaeal,
        threads: 2,
        ..Default::default()
    };
    let sum_a = run_scan(&cfg_a, &contigs_a).unwrap();
    let hits_a = &sum_a.results[0].hits;
    assert_eq!(hits_a.len(), 2, "expected 2 intron tRNAs, got {hits_a:#?}");
    assert_eq!(hits_a[0].trna_type, "Met");
    assert_eq!(hits_a[0].anticodon, "CAT");
    assert!(hits_a[0].intron_begin > 0 && hits_a[0].intron_end > hits_a[0].intron_begin);
    assert_eq!(hits_a[1].trna_type, "Met");
    assert_eq!(hits_a[1].anticodon, "CAT");
    assert!(hits_a[1].intron_begin > 0 && hits_a[1].intron_begin > hits_a[1].intron_end);
}

#[test]
fn simd_backends_and_thread_counts_are_byte_exact() {
    let pad = "CGATCGATTAGCTAGCTGATCGATCGATGCTAGCTGACTGATCGTAGCTGATCGAT".repeat(8);
    let rc_ser = revcomp(SYNTH_SER_GGA);
    let fa = format!(
        ">c1\n{pad}{SYNTH_GLY_GCC}{pad}{rc_ser}{pad}\n>c2\n{pad}{SYNTH_MET_INTRON}{pad}\n"
    );
    let contigs = parse_fasta_bytes(fa.as_bytes()).unwrap();

    // Direct Stage 1 block-flag bit-exact check across scalar, avx2, avx512 (bounded by host)
    for c in &contigs {
        let nb = c.enc.len().div_ceil(64);
        let mut fl_sc = vec![0u8; nb];
        let mut fl_a2 = vec![0u8; nb];
        let mut fl_a5 = vec![0u8; nb];
        scan_blocks_cpu(SimdMode::Scalar, &c.enc, nb, 192, 50, 72, 98, 24, &mut fl_sc);
        scan_blocks_cpu(SimdMode::Avx2, &c.enc, nb, 192, 50, 72, 98, 24, &mut fl_a2);
        scan_blocks_cpu(SimdMode::Avx512, &c.enc, nb, 192, 50, 72, 98, 24, &mut fl_a5);
        assert_eq!(fl_sc, fl_a2, "scalar vs avx2 mismatch on {}", c.name);
        assert_eq!(fl_sc, fl_a5, "scalar vs avx512 mismatch on {}", c.name);
    }

    // End-to-end report determinism across 1t, 4t, scalar, avx2
    let mut base_tab = String::new();
    let mut base_ss = String::new();
    for &(threads, simd) in &[
        (1, SimdMode::Scalar),
        (4, SimdMode::Scalar),
        (1, SimdMode::Avx2),
        (4, SimdMode::Auto),
    ] {
        let cfg = CliConfig {
            domain: DomainMode::General,
            threads,
            simd,
            show_hmm_2str: true,
            ..Default::default()
        };
        let sum = run_scan(&cfg, &contigs).unwrap();
        let tab = format_tabular(&cfg, &sum);
        let ss = format_structures(&sum);
        let acedb = format_acedb(&sum);
        let stats = format_stats(&cfg, &sum);
        assert!(acedb.contains("Brief_identification"));
        assert!(stats.contains("Total tRNAs:"));
        if base_tab.is_empty() {
            base_tab = tab;
            base_ss = ss;
        } else {
            assert_eq!(tab, base_tab);
            assert_eq!(ss, base_ss);
        }
    }
}

#[test]
fn cli_end_to_end_plain_and_gzip_and_auto_fallback() {
    let tmp = std::env::temp_dir().join(format!("trnascan_fast_it_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let pad = "GATCGATCGCTAGCTGATCGATCGATGCTAGCTGACTGATCGTAGCTGATCGAT".repeat(5);
    let fa_str = format!(">seqA\n{pad}{SYNTH_GLY_GCC}{pad}\n>empty_seq\n{pad}\n");
    let fa_path = tmp.join("test.fa");
    let gz_path = tmp.join("test.fa.gz");
    let out_plain = tmp.join("plain.out");
    let out_gz = tmp.join("gz.out");
    let out_ss = tmp.join("plain.ss");
    let out_stats = tmp.join("plain.stats");
    let out_missed = tmp.join("missed.fa");
    fs::write(&fa_path, &fa_str).unwrap();

    // Compress via system gzip if present, else verify plain run directly
    let has_gzip = Command::new("gzip")
        .args(["-c", fa_path.to_str().unwrap()])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| fs::write(&gz_path, o.stdout).unwrap())
        .is_some();

    let st1 = Command::new(bin_path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-B",
            "-q",
            "--device",
            "auto",
            "-t",
            "2",
            "-o",
            out_plain.to_str().unwrap(),
            "-f",
            out_ss.to_str().unwrap(),
            "-m",
            out_stats.to_str().unwrap(),
            "-M",
            out_missed.to_str().unwrap(),
            fa_path.to_str().unwrap(),
        ])
        .output()
        .expect("run plain");
    assert!(st1.status.success(), "stderr: {}", String::from_utf8_lossy(&st1.stderr));
    let plain_txt = fs::read_to_string(&out_plain).unwrap();
    assert!(plain_txt.contains("Gly\tGCC"));
    let ss_txt = fs::read_to_string(&out_ss).unwrap();
    assert!(ss_txt.contains("Seq: "));
    assert!(ss_txt.contains("Str: "));
    let missed_txt = fs::read_to_string(&out_missed).unwrap();
    assert!(missed_txt.contains(">empty_seq"));
    assert!(!missed_txt.contains(">seqA"));

    if has_gzip {
        let st2 = Command::new(bin_path())
            .args([
                "-B",
                "-q",
                "-t",
                "2",
                "-o",
                out_gz.to_str().unwrap(),
                gz_path.to_str().unwrap(),
            ])
            .output()
            .expect("run gz");
        assert!(st2.status.success());
        let gz_txt = fs::read_to_string(&out_gz).unwrap();
        assert_eq!(plain_txt, gz_txt, "gzip vs plain output mismatch");
    }

    // --device gpu with CUDA_VISIBLE_DEVICES="" MUST fail closed on a real file too
    let st_fail = Command::new(bin_path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["-B", "--device", "gpu", fa_path.to_str().unwrap()])
        .output()
        .expect("run gpu fail-closed");
    assert!(!st_fail.status.success());

    let _ = fs::remove_dir_all(&tmp);
}

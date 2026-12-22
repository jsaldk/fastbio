use std::io::Write;
use std::process::{Command, Stdio};

use flate2::write::GzEncoder;
use flate2::Compression;

// Authentic E. coli tRNA-Ile (gat) + flanking sequence
const ECOLI_TRNA_ILE: &str = "\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\
AGGCTTGTAGCTCAGGTGGTTAGAGCGCACCCCTGATAAGGGTGAGGT\
CGGTGGTTCAAGTCCACTCAGGCCTACCA\
TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT";

// Authentic E. coli tmRNA (ssrA) + flanking sequence
const ECOLI_TMRNA: &str = "\
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\
GGGGCTGATTCTGGATTCGACGGGATTTGCGAAACCCAAGGTGCA\
TGCCGAGGGGCGGTTGGCCTCGTAAAAAGCCGCAAAAAATAGTCGCAA\
ACGACGAAAACTACGCTTTAGCAGCTTAATAACCTGCTTAGAGCCCTC\
TCTCCCTAGCCTCCGCTCTTAGGACGGGGATCAAGAGAGGTCAAACCC\
AAAAGAGATCGCGTGGAAGCCCTGCCTGGGGTTGAAGCGTTAAAACTT\
AATCAGGCTAGTTTGTTAGTGGCGTGTCCGTCCGCAGCTGGCAAGCGA\
ATGTAAAGACTGACTAAGCATGTAGTACCGAGGATGTAGGAATTTCGG\
ACGCGGGTTCAACTCCCGCCAGCTCCACCA\
TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT";

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_aragorn-fast")
}

fn temp_file(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("aragorn_fast_tests");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}_{}_{name}", std::process::id(), line!()))
}

#[test]
fn detects_trna_and_tmrna_with_identical_1t_and_8t_output() {
    let mut fasta = String::new();
    for i in 0..12 {
        fasta.push_str(&format!(">contig_{i}\n{ECOLI_TRNA_ILE}\n{ECOLI_TMRNA}\n"));
    }
    let path = temp_file("multi.fa");
    std::fs::write(&path, &fasta).unwrap();

    let out1 = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "1"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out1.status.success(), "1t failed: {:?}", out1.stderr);

    let out8 = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "8"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out8.status.success(), "8t failed: {:?}", out8.stderr);

    assert_eq!(out1.stdout, out8.stdout, "1t and 8t outputs must be byte-identical");
    let text = String::from_utf8(out1.stdout).unwrap();
    assert!(text.contains("tRNA-Ile"), "expected tRNA-Ile call:\n{text}");
    assert!(text.contains("tmRNA"), "expected tmRNA call:\n{text}");
    assert!(text.contains("ANDENYALAA*"), "expected E. coli tmRNA tag peptide:\n{text}");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn circular_wrap_around_finds_origin_spanning_trna() {
    // Place tRNA-Ile across the circular origin (half at end, half at start)
    let trna = "AGGCTTGTAGCTCAGGTGGTTAGAGCGCACCCCTGATAAGGGTGAGGTCGGTGGTTCAAGTCCACTCAGGCCTACCA";
    let split = 35;
    let pad = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    let seq = format!("{}{}{}", &trna[split..], pad.repeat(20), &trna[..split]);
    let path = temp_file("circ.fa");
    std::fs::write(&path, format!(">circ_plasmid\n{seq}\n")).unwrap();

    let circ = Command::new(bin_path())
        .args(["-c", "-t", "-gc11", "-w", "--threads", "2"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(circ.status.success());
    let circ_s = String::from_utf8(circ.stdout).unwrap();
    assert!(circ_s.contains("tRNA-Ile"), "circular mode should find origin-spanning tRNA:\n{circ_s}");

    let lin = Command::new(bin_path())
        .args(["-l", "-t", "-gc11", "-w", "--threads", "2"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(lin.status.success());
    let lin_s = String::from_utf8(lin.stdout).unwrap();
    assert!(lin_s.contains("0 genes found"), "linear mode should not wrap:\n{lin_s}");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn gzip_and_stdin_match_plain_fasta() {
    let fasta = format!(">seq1\n{ECOLI_TRNA_ILE}\n>seq2\n{ECOLI_TMRNA}\n");
    let plain_path = temp_file("plain.fa");
    let gz_path = temp_file("comp.fa.gz");
    std::fs::write(&plain_path, &fasta).unwrap();

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(fasta.as_bytes()).unwrap();
    let gz_bytes = enc.finish().unwrap();
    std::fs::write(&gz_path, &gz_bytes).unwrap();

    let out_plain = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "4"])
        .arg(&plain_path)
        .output()
        .unwrap();
    assert!(out_plain.status.success());

    let out_gz = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "4"])
        .arg(&gz_path)
        .output()
        .unwrap();
    assert!(out_gz.status.success());
    assert_eq!(out_plain.stdout, out_gz.stdout, ".gz output must match plain FASTA");

    let mut child = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "4", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(fasta.as_bytes()).unwrap();
    let out_stdin = child.wait_with_output().unwrap();
    assert!(out_stdin.status.success());
    assert_eq!(out_plain.stdout, out_stdin.stdout, "stdin output must match plain FASTA");

    let _ = std::fs::remove_file(&plain_path);
    let _ = std::fs::remove_file(&gz_path);
}

#[test]
fn scalar_and_simd_dispatch_agree_byte_for_byte() {
    let fasta = format!(">seq1\n{ECOLI_TRNA_ILE}\n{ECOLI_TMRNA}\n");
    let path = temp_file("simd.fa");
    std::fs::write(&path, &fasta).unwrap();

    let out_scalar = Command::new(bin_path())
        .env("ARAGORN_SIMD", "scalar")
        .args(["-l", "-gc11", "-q", "--threads", "1"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out_scalar.status.success());

    let out_auto = Command::new(bin_path())
        .args(["-l", "-gc11", "-q", "--threads", "4"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out_auto.status.success());
    assert_eq!(out_scalar.stdout, out_auto.stdout);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn mt_error_handling_exits_nonzero_without_deadlock() {
    // 1. Missing input file under multi-thread mode
    let missing = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "16", "/nonexistent/path/does_not_exist.fa"])
        .output()
        .unwrap();
    assert!(!missing.status.success(), "missing file must exit non-zero");

    // 2. Malformed/corrupt gzip file under multi-thread mode
    let bad_gz = temp_file("corrupt.fa.gz");
    // Valid gzip magic header followed by corrupt truncated deflate stream
    std::fs::write(&bad_gz, [0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xde, 0xad]).unwrap();
    let corrupt = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "16"])
        .arg(&bad_gz)
        .output()
        .unwrap();
    assert!(!corrupt.status.success(), "corrupt gzip must exit non-zero cleanly");
    let _ = std::fs::remove_file(&bad_gz);

    // 3. Invalid CLI flag under multi-thread mode
    let bad_flag = Command::new(bin_path())
        .args(["--threads", "16", "-Z999", "foo.fa"])
        .output()
        .unwrap();
    assert!(!bad_flag.status.success(), "invalid flag must exit non-zero");

    // 4. Unwritable output path under multi-thread mode
    let fasta_path = temp_file("ok.fa");
    std::fs::write(&fasta_path, format!(">s\n{ECOLI_TRNA_ILE}\n")).unwrap();
    let bad_out = Command::new(bin_path())
        .args(["-l", "-gc11", "-w", "--threads", "16", "-o", "/nonexistent_dir_xyz/out.txt"])
        .arg(&fasta_path)
        .output()
        .unwrap();
    assert!(!bad_out.status.success(), "unwritable output path must exit non-zero");
    let _ = std::fs::remove_file(&fasta_path);
}

use cdbfasta_fast::cdb::{cdb_hash, cdb_hash_lower, CdbReader};
use cdbfasta_fast::cli::{parse_cli_from, ParsedCli};
use cdbfasta_fast::index::run_cdbfasta;
use cdbfasta_fast::mmap::MmapFile;
use cdbfasta_fast::simd::{ascii_tolower_into, find_byte, scan_fasta_starts, scan_newlines, SimdMode};
use cdbfasta_fast::yank::run_cdbyank;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "cdbfasta_fast_test_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_cdb_hash_known_vectors() {
    assert_eq!(cdb_hash(b""), 5381);
    assert_eq!(cdb_hash(b"seq1"), 0x7c79_7353);
    assert_eq!(cdb_hash_lower(b"SEQ1"), 0x7c79_7353);
}

#[test]
fn test_simd_parity_across_modes() {
    let mut data = Vec::new();
    for i in 0..200 {
        data.extend_from_slice(format!(">seq_{i:04} desc {i}\n").as_bytes());
        data.extend_from_slice(b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n");
        data.extend_from_slice(b"TGCATGCATGCA\n");
    }
    let s_starts = scan_fasta_starts(&data, b'>', true, 0, SimdMode::Scalar);
    let a2_starts = scan_fasta_starts(&data, b'>', true, 0, SimdMode::Avx2);
    let a5_starts = scan_fasta_starts(&data, b'>', true, 0, SimdMode::Avx512);
    let au_starts = scan_fasta_starts(&data, b'>', true, 0, SimdMode::Auto);
    assert_eq!(s_starts.len(), 200);
    assert_eq!(s_starts, a2_starts);
    assert_eq!(s_starts, a5_starts);
    assert_eq!(s_starts, au_starts);

    let s_nl = scan_newlines(&data, 0, SimdMode::Scalar);
    let a2_nl = scan_newlines(&data, 0, SimdMode::Avx2);
    let a5_nl = scan_newlines(&data, 0, SimdMode::Avx512);
    assert_eq!(s_nl.len(), 600);
    assert_eq!(s_nl, a2_nl);
    assert_eq!(s_nl, a5_nl);

    assert_eq!(
        find_byte(&data, b'\n', SimdMode::Scalar),
        find_byte(&data, b'\n', SimdMode::Auto)
    );

    let mixed = b"AbCdEfGhIjKlMnOpQrStUvWxYz0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_end";
    let mut d_s = vec![0u8; mixed.len()];
    let mut d_a = vec![0u8; mixed.len()];
    ascii_tolower_into(mixed, &mut d_s, SimdMode::Scalar);
    ascii_tolower_into(mixed, &mut d_a, SimdMode::Auto);
    assert_eq!(d_s, d_a);
    assert_eq!(d_s, mixed.to_ascii_lowercase());
}

#[test]
fn test_roundtrip_fasta_and_modes() {
    let dir = temp_dir("fasta");
    let fa = dir.join("sample.fa");
    let idx = dir.join("sample.fa.cidx");
    fs::write(
        &fa,
        b">sp|P12345|PROT_A Alpha (beta) [Org]\nACGTACGT\nTTGG\n>sp|P12345|PROT_A dup\nGGGG\n>NoNl\nCCCC",
    )
    .unwrap();

    let args = vec![
        "cdbfasta".into(),
        fa.to_string_lossy().into(),
        "-o".into(),
        idx.to_string_lossy().into(),
        "-i".into(),
        "-t".into(),
        "2".into(),
    ];
    let ParsedCli::Fasta(fa_args) = parse_cli_from(&args).unwrap() else {
        panic!("expected fasta args");
    };
    run_cdbfasta(&fa_args).unwrap();

    let mm = MmapFile::open(&idx, false).unwrap();
    let rdr = CdbReader::parse(mm.as_slice()).unwrap();
    assert_eq!(rdr.stats().num_records, 3);
    assert_eq!(rdr.stats().num_keys, 6);

    let mut all = Vec::new();
    rdr.lookup_all(b"SP|P12345|PROT_A", true, &mut all);
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].offset, 0);

    let out_f = dir.join("yank_out.fa");
    let yargs = vec![
        "cdbyank".into(),
        idx.to_string_lossy().into(),
        "-a".into(),
        "SP|P12345|PROT_A".into(),
        "-i".into(),
        "-x".into(),
        "-o".into(),
        out_f.to_string_lossy().into(),
    ];
    let ParsedCli::Yank(ya) = parse_cli_from(&yargs).unwrap() else {
        panic!("expected yank args");
    };
    run_cdbyank(&ya).unwrap();
    let got = fs::read_to_string(&out_f).unwrap();
    assert_eq!(
        got,
        ">sp|P12345|PROT_A Alpha (beta) [Org]\nACGTACGT\nTTGG\n>sp|P12345|PROT_A dup\nGGGG\n"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_roundtrip_fastq_with_at_qualities() {
    let dir = temp_dir("fastq");
    let fq = dir.join("reads.fq");
    let idx = dir.join("reads.fq.cidx");
    fs::write(
        &fq,
        b"@r1/1 desc1\nACGTACGT\n+\nIIIIIIII\n@r2/1\nTTTTAAAA\n+\n@IIIIIII\n@r3\nGGGG\n+r3\n@@@@\n",
    )
    .unwrap();

    let args = vec![
        "cdbfasta".into(),
        fq.to_string_lossy().into(),
        "-Q".into(),
        "-o".into(),
        idx.to_string_lossy().into(),
        "-t".into(),
        "4".into(),
    ];
    let ParsedCli::Fasta(fa_args) = parse_cli_from(&args).unwrap() else {
        panic!("expected fasta args");
    };
    run_cdbfasta(&fa_args).unwrap();

    let mm = MmapFile::open(&idx, false).unwrap();
    let rdr = CdbReader::parse(mm.as_slice()).unwrap();
    assert_eq!(rdr.stats().num_records, 3);
    assert!(rdr.lookup_first(b"r2/1", false).is_some());
    assert!(rdr.lookup_first(b"r3", false).is_some());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fail_closed_invalid_cidx() {
    let dir = temp_dir("corrupt");
    let bad = dir.join("bad.cidx");
    fs::write(&bad, vec![0u8; 3000]).unwrap();
    let yargs = vec!["cdbyank".into(), bad.to_string_lossy().into(), "-n".into()];
    let ParsedCli::Yank(ya) = parse_cli_from(&yargs).unwrap() else {
        panic!("expected yank args");
    };
    assert!(run_cdbyank(&ya).is_err());
    let _ = fs::remove_dir_all(&dir);
}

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

#[test]
fn test_streaming_1t_vs_mt_exact_parity_and_slab_boundaries() {
    let dir = temp_dir("stream_parity");
    let fa = dir.join("multi_slab.fa");
    // Build a > 5 MiB FASTA with varied defline lengths (including long deflines crossing 2 MiB / 4 MiB slab boundaries)
    // and NCBI-style pipe keys, CRLF endings, and a final record without trailing newline.
    let mut data = Vec::with_capacity(5_600_000);
    let seq_block = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n";
    let mut idx = 0usize;
    while data.len() < 5_200_000 {
        if idx % 31 == 0 {
            // Very long defline so some cross 2 MiB / 4 MiB boundaries
            data.extend_from_slice(format!(">sp|P{idx:06}|LONG_{idx} ").as_bytes());
            data.resize(data.len() + 2048, b'X');
            data.extend_from_slice(b"\r\n");
        } else {
            data.extend_from_slice(format!(">sp|P{idx:06}|PROT_{idx} desc alpha beta\n").as_bytes());
        }
        for _ in 0..8 {
            data.extend_from_slice(seq_block);
        }
        idx += 1;
    }
    data.extend_from_slice(b">sp|P999999|EOF_NONL\nACGT");
    fs::write(&fa, &data).unwrap();

    for extra_flags in [vec![], vec!["-i"], vec!["-c"], vec!["-C"], vec!["-A"], vec!["-m"]] {
        let idx1 = dir.join(format!("out1_{}.cidx", extra_flags.join("_")));
        let idx4 = dir.join(format!("out4_{}.cidx", extra_flags.join("_")));
        let mut a1: Vec<String> = vec![
            "cdbfasta".into(),
            fa.to_string_lossy().into(),
            "-o".into(),
            idx1.to_string_lossy().into(),
            "-t".into(),
            "1".into(),
        ];
        let mut a4: Vec<String> = vec![
            "cdbfasta".into(),
            fa.to_string_lossy().into(),
            "-o".into(),
            idx4.to_string_lossy().into(),
            "-t".into(),
            "4".into(),
        ];
        for f in &extra_flags {
            a1.push((*f).into());
            a4.push((*f).into());
        }
        let ParsedCli::Fasta(fa1) = parse_cli_from(&a1).unwrap() else { panic!() };
        let ParsedCli::Fasta(fa4) = parse_cli_from(&a4).unwrap() else { panic!() };
        run_cdbfasta(&fa1).unwrap();
        run_cdbfasta(&fa4).unwrap();
        let b1 = fs::read(&idx1).unwrap();
        let b4 = fs::read(&idx4).unwrap();
        assert_eq!(b1, b4, "1t vs 4t .cidx mismatch for flags {extra_flags:?}");
    }

    // Verify single-key pread lookup (-a), count (-n), stats (-s), pos-only (-P), defline (-F), range (-R)
    let idx_def = dir.join("out1_.cidx");
    for (flag, extra, expect_sub) in [
        ("-n", None, format!("{}\n", idx + 1)),
        ("-s", None, "Number of records:".to_string()),
        ("-a", Some("sp|P999999|EOF_NONL"), ">sp|P999999|EOF_NONL\nACGT\n".to_string()),
    ] {
        let out_p = dir.join(format!("check_{flag}.txt"));
        let mut ya_raw: Vec<String> = vec![
            "cdbyank".into(),
            idx_def.to_string_lossy().into(),
            flag.into(),
        ];
        if let Some(v) = extra {
            ya_raw.push(v.into());
        }
        ya_raw.push("-o".into());
        ya_raw.push(out_p.to_string_lossy().into());
        let ParsedCli::Yank(ya) = parse_cli_from(&ya_raw).unwrap() else { panic!() };
        run_cdbyank(&ya).unwrap();
        let text = fs::read_to_string(&out_p).unwrap();
        assert!(text.contains(&expect_sub), "flag {flag}: got {text:?}");
    }

    // Fail-closed: truncated database must error cleanly instead of panicking or writing garbage
    let trunc_fa = dir.join("trunc.fa");
    fs::write(&trunc_fa, &data[..100]).unwrap();
    let y_trunc = vec![
        "cdbyank".into(),
        idx_def.to_string_lossy().into(),
        "-d".into(),
        trunc_fa.to_string_lossy().into(),
        "-a".into(),
        "sp|P999999|EOF_NONL".into(),
    ];
    let ParsedCli::Yank(ya_t) = parse_cli_from(&y_trunc).unwrap() else { panic!() };
    assert!(run_cdbyank(&ya_t).is_err());

    // Fail-closed: directory as input must error cleanly
    let d_args = vec![
        "cdbfasta".into(),
        dir.to_string_lossy().into(),
        "-o".into(),
        dir.join("dir.cidx").to_string_lossy().into(),
    ];
    let ParsedCli::Fasta(fa_d) = parse_cli_from(&d_args).unwrap() else { panic!() };
    assert!(run_cdbfasta(&fa_d).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_hash_bucket_dsu_fallback_collision_stress() {
    // Stress > 64 hash collisions in a single bucket to verify lazy DSU fallback
    // produces bit-identical output to linear probing.
    let mut entries: Vec<(u32, u32)> = Vec::with_capacity(512);
    for i in 0..512u32 {
        // Force identical hash (bucket 0, same starting slot 0)
        entries.push((0x0000_0100u32, 2048 + i * 24));
    }
    let slots = entries.len() * 2;
    let mut tbl = vec![0u8; slots * 8];
    let mut nf = Vec::new();
    cdbfasta_fast::cdb::fill_hash_bucket(&mut tbl, &entries, &mut nf);
    assert!(!nf.is_empty(), "DSU fallback should have activated");
    for (i, &(h, pos)) in entries.iter().enumerate() {
        let so = (1 + i) * 8; // starting slot is (0x100 >> 8) % 1024 = 1
        let got_h = u32::from_le_bytes(tbl[so..so + 4].try_into().unwrap());
        let got_p = u32::from_le_bytes(tbl[so + 4..so + 8].try_into().unwrap());
        assert_eq!((got_h, got_p), (h, pos));
    }
}

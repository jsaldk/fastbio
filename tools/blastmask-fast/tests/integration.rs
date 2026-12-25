use blastmask_fast::cli::{self, DeviceMode, OutFmt, Program};
use blastmask_fast::dust::{self, DustParams};
use blastmask_fast::fasta;
use blastmask_fast::seg::{self, SegParams, SegScratch};
use blastmask_fast::simd::{self, SimdLevel};

#[test]
fn test_simd_encode_aa_matches_scalar() {
    let input: Vec<u8> = (0u8..=127u8).cycle().take(517).collect();
    let mut ref_out = vec![0u8; input.len()];
    simd::encode_aa(&input, &mut ref_out, SimdLevel::Scalar);
    for lvl in [SimdLevel::Avx2, SimdLevel::Avx512] {
        let actual = SimdLevel::from_override(Some(lvl));
        let mut out = vec![0u8; input.len()];
        simd::encode_aa(&input, &mut out, actual);
        assert_eq!(out, ref_out, "encode_aa mismatch for {:?}", actual);
    }
}

#[test]
fn test_simd_encode_dna_and_triplets_matches_scalar() {
    let alphabet = b"ACGTacgtUuRrYySsWwKkMmBbDdHhVvNn-";
    let mut input = Vec::with_capacity(513);
    for i in 0..513 {
        input.push(alphabet[i % alphabet.len()]);
    }
    let mut ref_dna = vec![0u8; input.len()];
    let ref_has_n = simd::encode_dna(&input, &mut ref_dna, SimdLevel::Scalar);
    assert!(ref_has_n);

    for lvl in [SimdLevel::Avx2, SimdLevel::Avx512] {
        let actual = SimdLevel::from_override(Some(lvl));
        let mut dna = vec![0u8; input.len()];
        let has_n = simd::encode_dna(&input, &mut dna, actual);
        assert_eq!(has_n, ref_has_n);
        assert_eq!(dna, ref_dna);
    }

    // Pure ACGT triplet packing
    let pure: Vec<u8> = (0..500).map(|i| b"ACGT"[i % 4]).collect();
    let mut dna = vec![0u8; pure.len()];
    assert!(!simd::encode_dna(&pure, &mut dna, SimdLevel::detect()));
    let mut ref_tri = vec![0u8; pure.len() - 2];
    let mut simd_tri = vec![0u8; pure.len() - 2];
    simd::pack_triplets(&dna, &mut ref_tri, SimdLevel::Scalar);
    simd::pack_triplets(&dna, &mut simd_tri, SimdLevel::detect());
    assert_eq!(simd_tri, ref_tri);
}

#[test]
fn test_seg_known_intervals() {
    let params = SegParams::new(12, 2.2, 2.5);
    let mut sc = SegScratch::new();
    let seq = b"MAAAAAAAAAAAAAAAAAAAAAAAAAAAAACDEFGHIKLMNPQRSTVWY";
    let ivs = seg::mask_protein(seq, &params, SimdLevel::detect(), &mut sc);
    assert_eq!(ivs, vec![(1, 29)]);

    let high = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let ivs2 = seg::mask_protein(high, &params, SimdLevel::detect(), &mut sc);
    assert!(ivs2.is_empty());

    let short = b"AAAAA";
    assert!(seg::mask_protein(short, &params, SimdLevel::detect(), &mut sc).is_empty());

    // Ambiguous X/B/Z/U/O/J run must not trigger
    let amb = b"MXXXXXXXXXXXXXXXBBBBBBBBBBBBBBZZZZZZZZZZZZZZ";
    assert!(seg::mask_protein(amb, &params, SimdLevel::detect(), &mut sc).is_empty());
}

#[test]
fn test_dust_known_intervals_and_parallel_equivalence() {
    let params = DustParams::new(64, 20, 1);
    let seq = b"ACGTACGTACGTAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACGTACGTACGTACGTACGTACGT";
    let ivs = dust::mask_dna_sequence(seq, params, SimdLevel::detect(), 1);
    assert_eq!(ivs, vec![(12, 82)]);

    // Build a 200 Kbp synthetic genome with repeats crossing tile boundaries and verify 1t == 4t
    let mut big = Vec::with_capacity(200_000);
    let mut x = 0x12345678u32;
    for i in 0..200_000 {
        if (49_950..50_150).contains(&i) || (131_000..131_300).contains(&i) {
            big.push(b'A');
        } else if (99_900..100_100).contains(&i) {
            big.push(if (i & 1) == 0 { b'C' } else { b'A' });
        } else {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            big.push(b"ACGT"[((x >> 24) & 3) as usize]);
        }
    }
    let iv1 = dust::mask_dna_sequence(&big, params, SimdLevel::Scalar, 1);
    let iv4 = dust::mask_dna_sequence(&big, params, SimdLevel::detect(), 4);
    assert_eq!(iv1, iv4);
    assert!(iv1.len() >= 3);
}

#[test]
fn test_fasta_parser_crlf_and_multiline() {
    let raw = b">seq1 desc\r\nACDEF\r\nGHIKL\r\n>seq2\nMNPQ\n";
    let arena = fasta::parse_fasta(raw);
    assert_eq!(arena.len(), 2);
    assert_eq!(arena.header(0), b"seq1 desc");
    assert_eq!(arena.seq(0), b"ACDEFGHIKL");
    assert_eq!(arena.header(1), b"seq2");
    assert_eq!(arena.seq(1), b"MNPQ");
}

#[test]
fn test_cli_dispatch_and_validation() {
    let seg_cfg = cli::parse_args(&[
        "segmasker".into(),
        "-in".into(),
        "a.fa".into(),
        "-window".into(),
        "15".into(),
        "-locut".into(),
        "2.0".into(),
        "-hicut".into(),
        "2.4".into(),
        "-outfmt".into(),
        "fasta".into(),
    ])
    .unwrap();
    assert_eq!(seg_cfg.program, Program::Segmasker);
    assert_eq!(seg_cfg.seg_window, 15);
    assert_eq!(seg_cfg.outfmt, OutFmt::Fasta);
    assert_eq!(seg_cfg.device, DeviceMode::Cpu);

    let dust_cfg = cli::parse_args(&[
        "/usr/local/bin/dustmasker".into(),
        "-window".into(),
        "64".into(),
        "-level".into(),
        "15".into(),
        "-linker".into(),
        "3".into(),
        "--gpu".into(),
        "1".into(),
    ])
    .unwrap();
    assert_eq!(dust_cfg.program, Program::Dustmasker);
    assert_eq!(dust_cfg.dust_level, 15);
    assert_eq!(dust_cfg.dust_linker, 3);
    assert_eq!(dust_cfg.device, DeviceMode::Gpu);

    // Fail-closed checks
    assert!(cli::parse_args(&["segmasker".into(), "-outfmt".into(), "bogus".into()]).is_err());
    assert!(cli::parse_args(&["segmasker".into(), "-window".into(), "0".into()]).is_err());
    assert!(cli::parse_args(&["segmasker".into(), "-locut".into(), "3.0".into(), "-hicut".into(), "2.0".into()]).is_err());
    assert!(cli::parse_args(&["dustmasker".into(), "-window".into(), "2".into()]).is_err());
    assert!(cli::parse_args(&["dustmasker".into(), "-level".into(), "0".into()]).is_err());
    assert!(cli::parse_args(&["segmasker".into(), "-level".into(), "20".into()]).is_err());
    assert!(cli::parse_args(&["dustmasker".into(), "-locut".into(), "2.2".into()]).is_err());
}

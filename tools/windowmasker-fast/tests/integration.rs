use windowmasker_fast::cli::{self, Mode, OutFmt, SFormat};
use windowmasker_fast::counts::{self, revcomp_code, select_unit_len, UnitCounts};
use windowmasker_fast::dust::{self, DustParams};
use windowmasker_fast::fasta;
use windowmasker_fast::format;
use windowmasker_fast::mask::{self, MaskParams, ScoreTable};
use windowmasker_fast::simd::{self, SimdLevel};

#[test]
fn test_select_unit_len_boundaries() {
    assert_eq!(select_unit_len(10), 1);
    assert_eq!(select_unit_len(80), 3);
    assert_eq!(select_unit_len(319), 3);
    assert_eq!(select_unit_len(320), 4);
    assert_eq!(select_unit_len(1_310_719), 9);
    assert_eq!(select_unit_len(1_310_720), 10);
    assert_eq!(select_unit_len(5_242_879), 10);
    assert_eq!(select_unit_len(5_242_880), 11);
    assert_eq!(select_unit_len(20_971_519), 11);
    assert_eq!(select_unit_len(20_971_520), 12);
    assert_eq!(select_unit_len(83_886_079), 12);
    assert_eq!(select_unit_len(83_886_080), 13);
    assert_eq!(select_unit_len(335_544_319), 13);
    assert_eq!(select_unit_len(335_544_320), 14);
    assert_eq!(select_unit_len(1_342_177_279), 14);
    assert_eq!(select_unit_len(1_342_177_280), 15);
}

#[test]
fn test_revcomp_code_exact() {
    // ACGT (0x1b) is palindrome
    assert_eq!(revcomp_code(0x1b, 4), 0x1b);
    // AAAA (0x00) <-> TTTT (0xff)
    assert_eq!(revcomp_code(0x00, 4), 0xff);
    assert_eq!(revcomp_code(0xff, 4), 0x00);
    // AAAC (0x01) <-> GTTT (0xbf)
    assert_eq!(revcomp_code(0x01, 4), 0xbf);
    assert_eq!(revcomp_code(0xbf, 4), 0x01);
    // Involution across all lengths 1..=16
    for l in 1..=16u32 {
        let mask = if l == 16 { u32::MAX } else { (1u32 << (2 * l)) - 1 };
        for x in [0u32, 1, 7, 0x1234_5678, 0xdead_beef] {
            let v = x & mask;
            assert_eq!(revcomp_code(revcomp_code(v, l), l), v);
        }
    }
}

#[test]
fn test_pass1_palindrome_and_n_and_roundtrip() {
    let fa = b">s1\nAAAANAAAacgt\n";
    let arena = fasta::parse_fasta(fa);
    let uc = counts::mk_counts_cpu(&arena, 4, Some(1), Some(100), None, 1, SimdLevel::Scalar);
    assert_eq!(uc.ecodes, Some(7));
    assert_eq!(uc.entries, vec![(0x0, 2), (0x1, 1), (0x6, 1), (0x1b, 2)]);
    assert_eq!(uc.t_low, 2);
    assert_eq!(uc.t_high, 2);

    // Roundtrip ascii and binary
    let mut ascii_buf = Vec::new();
    counts::write_counts(&mut ascii_buf, &uc, SFormat::Ascii).unwrap();
    let parsed_ascii = counts::read_counts_bytes(&ascii_buf).unwrap();
    assert_eq!(parsed_ascii.unit_len, uc.unit_len);
    assert_eq!(parsed_ascii.entries, uc.entries);
    assert_eq!(parsed_ascii.t_low, uc.t_low);
    assert_eq!(parsed_ascii.t_high, uc.t_high);

    let mut bin_buf = Vec::new();
    counts::write_counts(&mut bin_buf, &uc, SFormat::Binary).unwrap();
    let parsed_bin = counts::read_counts_bytes(&bin_buf).unwrap();
    assert_eq!(parsed_bin.unit_len, uc.unit_len);
    assert_eq!(parsed_bin.entries, uc.entries);
    assert_eq!(parsed_bin.t_low, uc.t_low);
    assert_eq!(parsed_bin.t_extend, uc.t_extend);
    assert_eq!(parsed_bin.t_threshold, uc.t_threshold);
    assert_eq!(parsed_bin.t_high, uc.t_high);
}

#[test]
fn test_pass2_bridging_and_parallel_equivalence() {
    let uc = UnitCounts {
        unit_len: 4,
        t_low: 5,
        t_extend: 10,
        t_threshold: 20,
        t_high: 100,
        meta: None,
        entries: vec![(0x0, 100), (0x11, 15)],
        ecodes: None,
        hist_501: None,
        store_low: 5,
    };
    let params = MaskParams::resolve(&uc, None, None, None, None, None, None, None).unwrap();
    let table = ScoreTable::build(&uc, &params, 1);

    // Construct a 200 KB sequence with repeat clusters and ACAC bridges spanning thread tiles
    let mut seq = Vec::with_capacity(210_000);
    let bg = b"CGTGCGTGCGTGCGTG";
    for i in 0..4000 {
        seq.extend_from_slice(bg);
        if i % 50 == 0 {
            seq.extend_from_slice(b"AAAA");
            for _ in 0..10 {
                seq.extend_from_slice(b"ACAC");
            }
            seq.extend_from_slice(b"AAAA");
        } else if i % 73 == 0 {
            seq.extend_from_slice(b"AAAANAAAA");
        }
    }

    let iv_1t_scalar = mask::mask_single_seq(&seq, &table, &params, 1, SimdLevel::Scalar);
    let iv_4t_auto = mask::mask_single_seq(&seq, &table, &params, 4, SimdLevel::detect());
    assert!(!iv_1t_scalar.is_empty());
    assert_eq!(iv_1t_scalar, iv_4t_auto);
}

#[test]
fn test_simd_levels_exact_parity() {
    let seq = b"acgtACGTNNNRYSWacgtAAAACCCCGGGGTTTTaaaaCCCCggggttttACGTACGTACGTACGTACGTACGTACGTACGT";
    let hw = SimdLevel::detect();
    let mut d_sc = vec![0u8; seq.len()];
    let mut d_hw = vec![0u8; seq.len()];
    let r_sc = simd::encode_dna_strict(seq, &mut d_sc, SimdLevel::Scalar);
    let r_hw = simd::encode_dna_strict(seq, &mut d_hw, hw);
    assert_eq!(r_sc, r_hw);
    assert_eq!(d_sc, d_hw);

    let clean = vec![0u8, 1, 2, 3, 0, 0, 1, 1, 2, 2, 3, 3, 1, 2, 3, 0, 3, 2, 1, 0, 0, 1, 2, 3, 0, 1, 2, 3, 1, 1, 2, 2, 3, 3, 0, 0];
    for ul in [4u32, 10, 12, 13, 16] {
        let mut c_sc = vec![0u32; clean.len() - ul as usize + 1];
        let mut c_hw = vec![0u32; clean.len() - ul as usize + 1];
        simd::extract_canon_batch(&clean, ul, &mut c_sc, SimdLevel::Scalar);
        simd::extract_canon_batch(&clean, ul, &mut c_hw, hw);
        assert_eq!(c_sc, c_hw, "extract_canon mismatch for unit_len={ul}");
    }
}

#[test]
fn test_dust_union_and_output_formats() {
    let a = vec![(10u32, 20u32), (30, 40)];
    let b = vec![(21u32, 29u32), (50, 60)];
    let u = dust::union_merge_intervals(&a, &b);
    assert_eq!(u, vec![(10, 40), (50, 60)]);

    let fa = b">seq1 test desc\nCGTGCGTGCGTGAAAACGTGCGTGCGTG\n";
    let arena = fasta::parse_fasta(fa);
    let masks = vec![vec![(8u32, 19u32)]];
    let mut cfg = cli::Config {
        mode: Mode::Ustat,
        ..Default::default()
    };

    for fmt in [
        OutFmt::Interval,
        OutFmt::Fasta,
        OutFmt::Acclist,
        OutFmt::MaskInfoAsn1Text,
        OutFmt::SeqLocAsn1Text,
    ] {
        cfg.outfmt = fmt;
        let mut out = Vec::new();
        format::write_results(&mut out, &arena, &masks, &cfg, SimdLevel::Scalar).unwrap();
        assert!(!out.is_empty());
    }

    // Check SDUST basic homopolymer trigger
    let poly = b"CGTGCGTGCGTGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACGTGCGTGCGTG";
    let d_iv = dust::mask_dna_sequence(poly, DustParams::new(64, 20, 1), SimdLevel::Scalar, 1);
    assert!(!d_iv.is_empty());
}

#[test]
fn test_cli_fail_closed() {
    let bad_cases: &[&[&str]] = &[
        &["windowmasker-fast"],
        &["windowmasker-fast", "-mk_counts"],
        &["windowmasker-fast", "-mk_counts", "-ustat", "x", "-in", "y"],
        &["windowmasker-fast", "-mk_counts", "-unit", "0", "-in", "x"],
        &["windowmasker-fast", "-mk_counts", "-unit", "17", "-in", "x"],
        &["windowmasker-fast", "-ustat", "x", "-window", "0"],
        &["windowmasker-fast", "-ustat", "x", "-outfmt", "bogus"],
        &["windowmasker-fast", "-ustat", "x", "--device", "tpu"],
        &["windowmasker-fast", "-ustat", "x", "-t", "0"],
        &["windowmasker-fast", "--bogus"],
    ];
    for case in bad_cases {
        let args: Vec<String> = case.iter().map(|s| s.to_string()).collect();
        assert!(cli::parse_args(&args).is_err(), "expected err for {case:?}");
    }
}

use fimo_fast::cli::{parse_args, CliAction};
use fimo_fast::fasta::{build_protein_split, parse_fasta_bytes, parse_genomic_coord};
use fimo_fast::gzip::decompress_gzip;
use fimo_fast::meme::{parse_meme_str, Alphabet};
use fimo_fast::pssm::{
    benjamini_hochberg, combined_pvalue_product, seq_pvalue_from_pos, Pssm,
};
use fimo_fast::simd::{scan_dna_motif_range, scan_prot_motif_range, RawHit};

const DNA_MEME: &str = r#"MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies (from uniform background):
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF M1 TATA_box
letter-probability matrix: alength= 4 w= 6 nsites= 20 E= 1.2e-10
 0.05 0.05 0.05 0.85
 0.85 0.05 0.05 0.05
 0.05 0.05 0.05 0.85
 0.85 0.05 0.05 0.05
 0.80 0.05 0.05 0.10
 0.80 0.05 0.05 0.10

MOTIF M2 GC_box
letter-probability matrix: alength= 4 w= 6 nsites= 20 E= 3.4e-8
 0.05 0.05 0.85 0.05
 0.05 0.05 0.85 0.05
 0.05 0.05 0.85 0.05
 0.05 0.85 0.05 0.05
 0.05 0.05 0.85 0.05
 0.05 0.05 0.85 0.05
"#;

const PROT_MEME: &str = r#"MEME version 5

ALPHABET= ACDEFGHIKLMNPQRSTVWY

Background letter frequencies (from uniform background):
A 0.05 C 0.05 D 0.05 E 0.05 F 0.05 G 0.05 H 0.05 I 0.05 K 0.05 L 0.05
M 0.05 N 0.05 P 0.05 Q 0.05 R 0.05 S 0.05 T 0.05 V 0.05 W 0.05 Y 0.05

MOTIF CAT_TRIAD active_site
letter-probability matrix: alength= 20 w= 5 nsites= 25 E= 1e-15
 0.01 0.01 0.01 0.01 0.01 0.81 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01
 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.81
 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.81 0.01 0.01 0.01 0.01
 0.01 0.01 0.01 0.01 0.01 0.81 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01
 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.01 0.81
"#;

#[test]
fn test_meme_parse_dna_and_prot() {
    let dm = parse_meme_str(DNA_MEME, "dna.meme").unwrap();
    assert_eq!(dm.alphabet, Alphabet::Dna);
    assert!(dm.both_strands);
    assert_eq!(dm.motifs.len(), 2);
    assert_eq!(dm.motifs[0].id, "M1");
    assert_eq!(dm.motifs[0].alt_id, "TATA_box");
    assert_eq!(dm.motifs[0].consensus(Alphabet::Dna), "TATAAA");
    assert_eq!(dm.motifs[1].consensus(Alphabet::Dna), "GGGCGG");

    let pm = parse_meme_str(PROT_MEME, "prot.meme").unwrap();
    assert_eq!(pm.alphabet, Alphabet::Protein);
    assert!(!pm.both_strands);
    assert_eq!(pm.motifs.len(), 1);
    assert_eq!(pm.motifs[0].consensus(Alphabet::Protein), "GYSGY");

    assert!(parse_meme_str("not a meme file", "bad.meme").is_err());
}

#[test]
fn test_pssm_dp_cdf_and_u8_upper_bound_exactness() {
    let dm = parse_meme_str(DNA_MEME, "dna.meme").unwrap();
    let bg = Alphabet::Dna.uniform_background();
    let pssm = Pssm::build(0, &dm.motifs[0], Alphabet::Dna, &bg, &bg, 0.1, false, 1e-2);

    // CDF[0] must be 1.0 and monotonically non-increasing
    assert!((pssm.cdf[0] - 1.0).abs() < 1e-9);
    for w in pssm.cdf.windows(2) {
        assert!(w[0] >= w[1] - 1e-15);
    }
    // Best possible 6-mer under uniform 0.25 has exact p = 1/4096
    let p_best = pssm.pvalue(pssm.max_scaled_score);
    assert!((p_best - (1.0 / 4096.0)).abs() < 1e-9);
    // Unscaled score for TATAAA matches ~10.39 bits
    let sc = pssm.unscaled_score(pssm.max_scaled_score);
    assert!((sc - 10.39).abs() < 0.02, "got {sc}");

    // Verify u8 upper-bound never underestimates exact score and never saturates > 254
    let mut max_u8_sum = 0u32;
    for j in 0..pssm.width {
        let mut col_m = 0u8;
        for a in 0..4 {
            let exact = pssm.q_fwd[j * 5 + a] as u32;
            let u = pssm.u8_fwd[j * 16 + a] as u32;
            assert!(u * pssm.u8_div >= exact);
            col_m = col_m.max(u as u8);
        }
        max_u8_sum += col_m as u32;
    }
    assert!(max_u8_sum <= 254);
}

#[test]
fn test_simd_vs_naive_dna_and_protein() {
    let dm = parse_meme_str(DNA_MEME, "dna.meme").unwrap();
    let bg = Alphabet::Dna.nrdb_background();
    let pssm = Pssm::build(0, &dm.motifs[0], Alphabet::Dna, &bg, &bg, 0.1, true, 0.05);

    // Construct a 200-bp DNA sequence with hits on both strands, N's, and tail residues
    let fasta = b">s1\nACGTACGTATAAAACGTTAGGGGCGGNNNNNNTTTTATACGTACGTACGTACGTACGTACGTACGTACGTATAAAAGGGGGCCCCCTTTTATAAAACGTACGTACGTACGTACGTACGTACGT\n";
    let seqs = parse_fasta_bytes(fasta, "t.fa", Alphabet::Dna, false).unwrap();
    let seq = &seqs[0];
    let n_pos = (seq.len - pssm.width + 1) as u32;

    let mut simd_hits: Vec<RawHit> = Vec::new();
    let mut simd_bf = i32::MIN;
    let mut simd_br = i32::MIN;
    scan_dna_motif_range(
        &seq.encoded,
        0,
        n_pos,
        0,
        &pssm,
        true,
        true,
        true,
        true,
        &mut simd_bf,
        &mut simd_br,
        &mut simd_hits,
    );

    // Naive reference
    let mut ref_hits = Vec::new();
    let mut ref_bf = i32::MIN;
    let mut ref_br = i32::MIN;
    for pos in 0..n_pos as usize {
        let mut sf = 0i32;
        let mut sr = 0i32;
        for j in 0..pssm.width {
            let c = seq.encoded[pos + j].min(4) as usize;
            sf += pssm.q_fwd[j * 5 + c] as i32;
            sr += pssm.q_rev[j * 5 + c] as i32;
        }
        ref_bf = ref_bf.max(sf);
        ref_br = ref_br.max(sr);
        if sf >= pssm.min_scaled_score {
            ref_hits.push((pos as u32, 0u8, sf));
        }
        if sr >= pssm.min_scaled_score {
            ref_hits.push((pos as u32, 1u8, sr));
        }
    }
    assert_eq!(simd_bf, ref_bf);
    assert_eq!(simd_br, ref_br);
    let mut simd_tuples: Vec<(u32, u8, i32)> =
        simd_hits.iter().map(|h| (h.pos, h.strand, h.score)).collect();
    simd_tuples.sort_unstable();
    ref_hits.sort_unstable();
    assert_eq!(simd_tuples, ref_hits);

    // Protein test
    let pm = parse_meme_str(PROT_MEME, "prot.meme").unwrap();
    let pbg = Alphabet::Protein.nrdb_background();
    let ppssm = Pssm::build(0, &pm.motifs[0], Alphabet::Protein, &pbg, &pbg, 0.1, false, 1e-2);
    let pfasta = b">p1\nMKKLLVVAAAGGYSGYKKLLVVAAAGXYSGYKKLLVVAAAACDEFGHIKLMNPQRSTVWYGYSGYMKKLLVVAAAGGYSGYKKLLVVAAA\n";
    let pseqs = parse_fasta_bytes(pfasta, "p.fa", Alphabet::Protein, false).unwrap();
    let pseq = &pseqs[0];
    let (lo, hi) = build_protein_split(&pseq.encoded);
    let pn_pos = (pseq.len - ppssm.width + 1) as u32;
    let mut phits = Vec::new();
    let mut pbest = i32::MIN;
    scan_prot_motif_range(
        &pseq.encoded,
        &lo,
        &hi,
        0,
        pn_pos,
        0,
        &ppssm,
        false,
        true,
        &mut pbest,
        &mut phits,
    );
    let mut pref_hits = Vec::new();
    let mut pref_best = i32::MIN;
    for pos in 0..pn_pos as usize {
        let mut s = 0i32;
        let mut bad = false;
        for j in 0..ppssm.width {
            let c = pseq.encoded[pos + j] as usize;
            if c >= 20 {
                bad = true;
                break;
            }
            s += ppssm.q_fwd[j * 21 + c] as i32;
        }
        if bad {
            continue;
        }
        pref_best = pref_best.max(s);
        if s >= ppssm.min_scaled_score {
            pref_hits.push((pos as u32, s));
        }
    }
    assert_eq!(pbest, pref_best);
    assert_eq!(pbest, ppssm.max_scaled_score);
    let mut psimd_tuples: Vec<(u32, i32)> = phits.iter().map(|h| (h.pos, h.score)).collect();
    psimd_tuples.sort_unstable();
    pref_hits.sort_unstable();
    assert_eq!(psimd_tuples, pref_hits);
    assert!(phits.len() >= 3);
}

#[test]
fn test_mast_combined_pvalue_and_bh_qvalues() {
    // Exact check from Bailey & Gribskov 1998: m=2, p1=0.03762, p2=0.01163 -> Q_2(P) ~ 0.003822
    let p1 = seq_pvalue_from_pos(4.26e-4, 90);
    let p2 = seq_pvalue_from_pos(1.30e-4, 90);
    let q2 = combined_pvalue_product(&[p1, p2]);
    assert!((3.0 * q2 - 0.0115).abs() < 0.001, "got E={}", 3.0 * q2);

    // Extreme underflow stress: 40 motifs each with p=1e-15 (product 1e-600 would underflow f64!)
    let extreme = combined_pvalue_product(&[1e-15; 40]);
    assert!(extreme.is_finite() && extreme >= 0.0 && extreme < 1e-100);

    // BH q-values monotonicity
    let qs = benjamini_hochberg(&[1e-6, 1e-5, 2e-5, 2e-5], 1000);
    assert!((qs[0] - 0.001).abs() < 1e-12);
    assert!((qs[1] - 0.005).abs() < 1e-12);
    assert!((qs[2] - 0.005).abs() < 1e-12);
    assert!((qs[3] - 0.005).abs() < 1e-12);
}

#[test]
fn test_genomic_coord_and_cli_fail_closed() {
    assert_eq!(
        parse_genomic_coord("chr1:100-200"),
        Some(("chr1".to_string(), 99))
    );
    assert_eq!(parse_genomic_coord("seq1"), None);
    assert_eq!(parse_genomic_coord("chr1:200-100"), None);

    // Unknown flag must fail closed
    assert!(parse_args(&[
        "fimo".into(),
        "--bogus-flag".into(),
        "m.meme".into(),
        "s.fa".into()
    ])
    .is_err());
    assert!(parse_args(&[
        "mast".into(),
        "-bogus".into(),
        "m.meme".into(),
        "s.fa".into()
    ])
    .is_err());

    // Valid argv[0] dispatch
    let act = parse_args(&["mast".into(), "-hit_list".into(), "m.meme".into(), "s.fa".into()])
        .unwrap();
    assert!(matches!(act, CliAction::Run(fimo_fast::cli::ToolConfig::Mast(_))));

    // Malformed gzip must fail closed
    assert!(decompress_gzip(&[0x1f, 0x8b, 0x08, 0x00, 0x00]).is_err());
}

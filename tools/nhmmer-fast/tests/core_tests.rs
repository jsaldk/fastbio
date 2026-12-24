use nhmmer_fast::alphabet::{detect_alphabet_from_bytes, nt_comp, revcomp_dsq, Alphabet, SENTINEL};
use nhmmer_fast::bg::Bg;
use nhmmer_fast::hmm::{write_hmm_ascii, HmmReader};
use nhmmer_fast::hmmbuild::{build_hmm_from_msa, BuildConfig};
use nhmmer_fast::msa_io::{Msa, MsaSeq};
use nhmmer_fast::msv::{isa_width, ssv_scan_subwindows, ssv_subwin_reference, MsvProfile};
use nhmmer_fast::profile::{Mode, Profile};
use nhmmer_fast::simd::{detect, hmmer_fp_init, Isa};

#[test]
fn test_alphabet_revcomp_and_detect() {
    assert_eq!(nt_comp(0), 3); // A -> T
    assert_eq!(nt_comp(1), 2); // C -> G
    assert_eq!(nt_comp(2), 1); // G -> C
    assert_eq!(nt_comp(3), 0); // T -> A
    assert_eq!(nt_comp(5), 6); // R -> Y
    assert_eq!(nt_comp(15), 15); // N -> N

    let dsq = vec![SENTINEL, 0, 1, 2, 3, 0, SENTINEL]; // ACGTA
    let rc = revcomp_dsq(&dsq, 5);
    assert_eq!(rc, vec![SENTINEL, 3, 0, 1, 2, 3, SENTINEL]); // TACGT

    assert_eq!(detect_alphabet_from_bytes([b"ACGTACGTACGT".as_slice()]), Alphabet::Dna);
    assert_eq!(detect_alphabet_from_bytes([b"ACGUACGUACGU".as_slice()]), Alphabet::Rna);
    assert_eq!(detect_alphabet_from_bytes([b"MKTAYIAKQRQISFVKSHFSRQ".as_slice()]), Alphabet::Amino);
}

#[test]
fn test_ssv_subwindow_matches_scalar_reference() {
    hmmer_fp_init();
    let s = b"AAACGTTGGCCAAATTTGGGCCCAAACGTTGGCCAAATTTGGGCCCAAACGTTGGCCAAATTTG";
    let msa = Msa {
        name: "test_nt".into(),
        acc: None,
        desc: None,
        alen: s.len(),
        seqs: vec![
            MsaSeq { name: "s1".into(), acc: None, desc: None, weight: 1.0, aseq: s.to_vec(), pp: None },
            MsaSeq { name: "s2".into(), acc: None, desc: None, weight: 1.0, aseq: s.to_vec(), pp: None },
            MsaSeq { name: "s3".into(), acc: None, desc: None, weight: 1.0, aseq: s.to_vec(), pp: None },
        ],
        rf: None, cs: None, mm: None, pp_cons: None,
    };
    let isa = detect();
    let cfg = BuildConfig::default();
    let hmm = build_hmm_from_msa(&msa, Alphabet::Dna, None, &cfg, isa, 1).unwrap();
    assert_eq!(hmm.alph, Alphabet::Dna);
    assert!(hmm.has_stats);
    assert!(hmm.max_length >= hmm.m as i32);

    let bg = Bg::new(Alphabet::Dna);
    let gm = Profile::config_mode(&hmm, &bg, hmm.max_length as usize, Mode::MultiLocal);
    let mut msv = MsvProfile::new(&gm);
    msv.build_tables(isa_width(Isa::Portable));
    msv.build_tables(isa_width(isa));

    // Build synthetic 1000 bp sequence containing the motif at position 300
    let mut seg = vec![1u8; 1000];
    let inmap = Alphabet::Dna.seq_inmap();
    for (idx, &b) in s.iter().enumerate() {
        seg[300 + idx] = inmap[b as usize];
    }

    for sub_step in [64usize, 128, 250] {
        let ref_out = ssv_subwin_reference(&msv, &seg, sub_step);
        let mut p_out = vec![0u8; ref_out.len()];
        let mut fast_out = vec![0u8; ref_out.len()];
        ssv_scan_subwindows(&msv, Isa::Portable, &seg, sub_step, &mut p_out);
        ssv_scan_subwindows(&msv, isa, &seg, sub_step, &mut fast_out);
        assert_eq!(p_out, ref_out, "portable mismatch at sub_step={sub_step}");
        assert_eq!(fast_out, ref_out, "SIMD mismatch at sub_step={sub_step}");
    }
}

#[test]
fn test_hmm_roundtrip_dna_and_amino() {
    hmmer_fp_init();
    let isa = detect();
    let cfg = BuildConfig::default();
    let msa_dna = Msa {
        name: "dna_rt".into(),
        acc: Some("PF99999".into()),
        desc: Some("DNA roundtrip test".into()),
        alen: 32,
        seqs: vec![
            MsaSeq { name: "a".into(), acc: None, desc: None, weight: 1.0, aseq: b"ACGTACGTACGTACGTACGTACGTACGTACGT".to_vec(), pp: None },
            MsaSeq { name: "b".into(), acc: None, desc: None, weight: 1.0, aseq: b"ACGTACGTACGAACGTACGTACGTACGTACGT".to_vec(), pp: None },
        ],
        rf: None, cs: None, mm: None, pp_cons: None,
    };
    let h1 = build_hmm_from_msa(&msa_dna, Alphabet::Dna, None, &cfg, isa, 1).unwrap();
    let mut buf = Vec::new();
    write_hmm_ascii(&mut buf, &h1).unwrap();
    let mut rdr = HmmReader::new(std::io::Cursor::new(&buf), "<mem>", true);
    let mut hs = Vec::new();
    while let Some(h) = rdr.read().unwrap() {
        hs.push(h);
    }
    assert_eq!(hs.len(), 1);
    assert_eq!(hs[0].name, "dna_rt");
    assert_eq!(hs[0].alph, Alphabet::Dna);
    assert_eq!(hs[0].m, 32);
    assert_eq!(hs[0].max_length, h1.max_length);
    assert!(hs[0].has_stats);

    let msa_aa = Msa {
        name: "aa_rt".into(),
        acc: None,
        desc: None,
        alen: 24,
        seqs: vec![
            MsaSeq { name: "p1".into(), acc: None, desc: None, weight: 1.0, aseq: b"MKTAYIAKQRQISFVKSHFSRQLE".to_vec(), pp: None },
            MsaSeq { name: "p2".into(), acc: None, desc: None, weight: 1.0, aseq: b"MKTAYIAKQRQISFVKSHFSRQLD".to_vec(), pp: None },
        ],
        rf: None, cs: None, mm: None, pp_cons: None,
    };
    let h2 = build_hmm_from_msa(&msa_aa, Alphabet::Amino, None, &cfg, isa, 2).unwrap();
    assert_eq!(h2.alph, Alphabet::Amino);
    assert_eq!(h2.m, 24);
    assert!(h2.has_stats);
}

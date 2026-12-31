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

#[test]
fn test_read_all_fast_parallel_multi_and_single_contig_parity() {
    use nhmmer_fast::seqio::{read_all, read_all_fast};
    use std::io::Write;

    let tmp = std::env::temp_dir().join(format!("nhmmer_fast_seqio_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1) Multi-record regular FASTA > 1.2 MiB (exercises parallel pread boundary splitting)
    let multi_path = tmp.join("multi.fna");
    {
        let mut f = std::fs::File::create(&multi_path).unwrap();
        let line = b"ACGTACGTACGTNNACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n";
        for r in 0..400usize {
            writeln!(f, ">seq_{r:04} desc_{r} len=3200").unwrap();
            for _ in 0..40 {
                f.write_all(line).unwrap();
            }
        }
    }
    let b_ref = read_all(multi_path.to_str().unwrap(), Alphabet::Dna).unwrap();
    let b_fast = read_all_fast(multi_path.to_str().unwrap(), Alphabet::Dna, 4).unwrap();
    assert_eq!(b_ref.names, b_fast.names);
    assert_eq!(b_ref.descs, b_fast.descs);
    assert_eq!(b_ref.off, b_fast.off);
    assert_eq!(b_ref.len, b_fast.len);
    assert_eq!(b_ref.dsq, b_fast.dsq);

    // 2) Single-record chromosome FASTA > 1.2 MiB (regression guard: no EOF boundary hang!)
    let single_path = tmp.join("single.fna");
    {
        let mut f = std::fs::File::create(&single_path).unwrap();
        writeln!(f, ">chr1 whole chromosome").unwrap();
        let line = b"GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGC\n";
        for _ in 0..16_000 {
            f.write_all(line).unwrap();
        }
    }
    let s_ref = read_all(single_path.to_str().unwrap(), Alphabet::Dna).unwrap();
    let s_fast = read_all_fast(single_path.to_str().unwrap(), Alphabet::Dna, 4).unwrap();
    assert_eq!(s_ref.names, s_fast.names);
    assert_eq!(s_ref.descs, s_fast.descs);
    assert_eq!(s_ref.off, s_fast.off);
    assert_eq!(s_ref.len, s_fast.len);
    assert_eq!(s_ref.dsq, s_fast.dsq);

    // 3) Illegal character rejected identically
    let bad_path = tmp.join("bad.fna");
    {
        let mut f = std::fs::File::create(&bad_path).unwrap();
        writeln!(f, ">bad1").unwrap();
        let line = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC\n";
        for _ in 0..14_000 {
            f.write_all(line).unwrap();
        }
        writeln!(f, "ACGT$ACGT").unwrap();
    }
    assert!(read_all(bad_path.to_str().unwrap(), Alphabet::Dna).is_err());
    assert!(read_all_fast(bad_path.to_str().unwrap(), Alphabet::Dna, 4).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_nhmmer_and_hmmalign_deterministic_1t_eq_4t() {
    use nhmmer_fast::hmmalign::run_hmmalign;
    use nhmmer_fast::nhmmer::run_nhmmer;
    use std::io::Write;

    hmmer_fp_init();
    let tmp = std::env::temp_dir().join(format!("nhmmer_fast_det_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Build a small DNA HMM with calibration and write it to disk
    let motif = b"AAACGTTGGCCAAATTTGGGCCCAAACGTTGGCCAAATTTGGGCCCAAACGTTGGCCAAATTTG";
    let msa = Msa {
        name: "det_motif".into(),
        acc: None,
        desc: None,
        alen: motif.len(),
        seqs: vec![
            MsaSeq { name: "m1".into(), acc: None, desc: None, weight: 1.0, aseq: motif.to_vec(), pp: None },
            MsaSeq { name: "m2".into(), acc: None, desc: None, weight: 1.0, aseq: motif.to_vec(), pp: None },
            MsaSeq { name: "m3".into(), acc: None, desc: None, weight: 1.0, aseq: motif.to_vec(), pp: None },
        ],
        rf: None, cs: None, mm: None, pp_cons: None,
    };
    let hmm = build_hmm_from_msa(&msa, Alphabet::Dna, None, &BuildConfig::default(), detect(), 1).unwrap();
    let hmm_path = tmp.join("m.hmm");
    {
        let mut f = std::fs::File::create(&hmm_path).unwrap();
        write_hmm_ascii(&mut f, &hmm).unwrap();
    }

    // Create target FASTA containing forward + revcomp hits plus sequences with inserts & tails
    let target_path = tmp.join("targets.fna");
    let motif_rc: Vec<u8> = motif
        .iter()
        .rev()
        .map(|&b| match b {
            b'A' => b'T',
            b'T' => b'A',
            b'C' => b'G',
            b'G' => b'C',
            other => other,
        })
        .collect();
    {
        let mut f = std::fs::File::create(&target_path).unwrap();
        let pad = "CCCCCCCCCC".repeat(20);
        for i in 0..8usize {
            writeln!(f, ">fwd_{i} plus strand hit").unwrap();
            writeln!(f, "{pad}{}{pad}", std::str::from_utf8(motif).unwrap()).unwrap();
            writeln!(f, ">rev_{i} minus strand hit").unwrap();
            writeln!(f, "{pad}{}{pad}", std::str::from_utf8(&motif_rc).unwrap()).unwrap();
        }
    }

    let tbl1 = tmp.join("out1.tbl");
    let tbl4 = tmp.join("out4.tbl");
    let main1 = tmp.join("out1.txt");
    let main4 = tmp.join("out4.txt");
    run_nhmmer(&[
        "--cpu".into(), "1".into(),
        "--tblout".into(), tbl1.to_str().unwrap().into(),
        "-o".into(), main1.to_str().unwrap().into(),
        hmm_path.to_str().unwrap().into(),
        target_path.to_str().unwrap().into(),
    ]).unwrap();
    run_nhmmer(&[
        "--cpu".into(), "4".into(),
        "--tblout".into(), tbl4.to_str().unwrap().into(),
        "-o".into(), main4.to_str().unwrap().into(),
        hmm_path.to_str().unwrap().into(),
        target_path.to_str().unwrap().into(),
    ]).unwrap();
    let b1 = std::fs::read(&tbl1).unwrap();
    let b4 = std::fs::read(&tbl4).unwrap();
    assert_eq!(b1, b4, "nhmmer --tblout differed between --cpu 1 and --cpu 4");
    assert!(std::str::from_utf8(&b1).unwrap().contains("fwd_0"));
    assert!(std::str::from_utf8(&b1).unwrap().contains("rev_0"));

    // Verify hmmalign sparse-insert arena 1t == 4t determinism on sequences with inserts + tails
    let ali_seq_path = tmp.join("ali_seqs.fna");
    {
        let mut f = std::fs::File::create(&ali_seq_path).unwrap();
        let m_str = std::str::from_utf8(motif).unwrap();
        writeln!(f, ">s_exact\n{m_str}").unwrap();
        writeln!(f, ">s_ins_tails\nTTTT{}GGGG{}AAAA", &m_str[..20], &m_str[20..]).unwrap();
        writeln!(f, ">s_short\n{}", &m_str[10..50]).unwrap();
    }
    let sto1 = tmp.join("ali1.sto");
    let sto4 = tmp.join("ali4.sto");
    run_hmmalign(&[
        "--cpu".into(), "1".into(),
        "-o".into(), sto1.to_str().unwrap().into(),
        hmm_path.to_str().unwrap().into(),
        ali_seq_path.to_str().unwrap().into(),
    ]).unwrap();
    run_hmmalign(&[
        "--cpu".into(), "4".into(),
        "-o".into(), sto4.to_str().unwrap().into(),
        hmm_path.to_str().unwrap().into(),
        ali_seq_path.to_str().unwrap().into(),
    ]).unwrap();
    assert_eq!(std::fs::read(&sto1).unwrap(), std::fs::read(&sto4).unwrap());

    let _ = std::fs::remove_dir_all(&tmp);
}

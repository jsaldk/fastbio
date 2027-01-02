pub mod align;
pub mod alphabet;
pub mod emit;
pub mod fasta;
pub mod ffi;
pub mod hmm;
pub mod msa;
pub mod pool;
pub mod profile_build;

#[cfg(test)]
mod tests {
    use super::align::{align_sequences, format_alignment, AlignOpts, OutFormat};
    use super::alphabet::Alphabet;
    use super::emit::{emit, EmitOpts};
    use super::fasta::SeqRecord;
    use super::ffi;
    use super::hmm::{crc32_combine, crc32_seqs, crc32_slice, parse_hmmer3};
    use super::msa::{
        parse_aligned_fasta, parse_stockholm, parse_stockholm_block_flat, read_aligned_fasta_flat,
        split_stockholm_blocks, FlatMsa,
    };
    use super::profile_build::{
        build_profile, build_profile_flat, build_profile_legacy_ref, BuildOpts, PriorMode,
        WeightMode,
    };

    fn naive_crc32(bytes: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in bytes {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn test_crc32_slice_and_combine_match_bitwise_reference() {
        let payload: Vec<u8> = (0..4099usize).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let expected = naive_crc32(&payload);
        assert_eq!(crc32_slice(&payload), expected);

        for split in [0usize, 1, 7, 8, 15, 31, 512, 2047, payload.len()] {
            let c1 = crc32_slice(&payload[..split]);
            let c2 = crc32_slice(&payload[split..]);
            assert_eq!(crc32_combine(c1, c2, payload.len() - split), expected, "split={split}");
        }

        let seqs: Vec<Vec<u8>> = payload.chunks(137).map(|c| c.to_vec()).collect();
        assert_eq!(crc32_seqs(&seqs), expected);
    }

    #[test]
    fn test_flat_msa_and_profile_build_bit_exact_across_threads_and_formats() {
        // Multi-MSA Stockholm with #=GF ID, #=GS WT, #=GC RF, wrapped blocks, gaps & inserts.
        let sto = "\
# STOCKHOLM 1.0
#=GF ID fam_alpha
#=GS s1 WT 1.5
#=GS s2 WT 0.5
#=GS s3 WT 1.0
#=GS s4 WT 2.0
s1  ACDEFGHIKL--MN
s2  ACDEFGHVKL--MN
s3  AC-EFGHIKLAAMN
s4  ACDEF-HIKL--MN

s1  PQRSTVWY
s2  PQRSTVWF
s3  PQ-STVWY
s4  PQRSTVWY
#=GC RF xxxxxxxxxx..xxxxxxxxxx
//
# STOCKHOLM 1.0
#=GF ID fam_beta
a1  GCTAGCTA--GCTA
a2  GCTAGCTATTGCTA
a3  GCTAGCTA--GCTA
//
";
        let legacy_msas = parse_stockholm(sto, "def").unwrap();
        let blocks = split_stockholm_blocks(sto.as_bytes());
        assert_eq!(legacy_msas.len(), 2);
        assert_eq!(blocks.len(), 2);

        for (idx, (leg, blk)) in legacy_msas.iter().zip(blocks.iter()).enumerate() {
            let flat = parse_stockholm_block_flat(blk, "def").unwrap().unwrap();
            assert_eq!(flat.name, leg.name);
            assert_eq!(flat.nseq, leg.nseq());
            assert_eq!(flat.alen, leg.alen());
            assert_eq!(flat.rf, leg.rf);
            assert_eq!(flat.weights, leg.weights);

            for &(hand, wmode) in &[
                (false, WeightMode::Pb),
                (false, WeightMode::None),
                (idx == 0, WeightMode::Given),
            ] {
                let mut opts1 = BuildOpts::default();
                opts1.hand = hand;
                opts1.weight_mode = wmode;
                opts1.cpu = 1;
                opts1.simd = ffi::SIMD_SCALAR;
                let h_leg = build_profile_legacy_ref(leg, &opts1)
                    .unwrap()
                    .to_hmmer3_string();
                let h_flat1 = build_profile_flat(&flat, &opts1).unwrap().to_hmmer3_string();
                assert_eq!(h_leg, h_flat1);

                let mut opts4 = opts1.clone();
                opts4.cpu = 4;
                opts4.simd = ffi::SIMD_AUTO;
                let h_flat4 = build_profile_flat(&flat, &opts4).unwrap().to_hmmer3_string();
                assert_eq!(h_flat1, h_flat4);
            }
        }

        // Large synthetic aligned FASTA (>4096 seqs) to exercise multi-block parallel Pass 1/2/3.
        let dir = std::env::temp_dir().join(format!("hmmbuild_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa_path = dir.join("big.afa");
        let mut fa = String::new();
        let aas = b"ACDEFGHIKLMNPQRSTVWY-";
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as usize
        };
        for s in 0..5000usize {
            fa.push_str(&format!(">s{s}\n"));
            for c in 0..64usize {
                let ch = if c == 20 || c == 21 {
                    if next() % 4 == 0 { aas[next() % 20] } else { b'-' }
                } else if next() % 10 == 0 {
                    b'-'
                } else {
                    aas[next() % 20]
                };
                fa.push(ch as char);
            }
            fa.push('\n');
        }
        std::fs::write(&fa_path, &fa).unwrap();

        let flat = read_aligned_fasta_flat(&fa_path).unwrap();
        let leg = parse_aligned_fasta(&fa, "big").unwrap();
        assert_eq!(flat.nseq, leg.nseq());
        assert_eq!(flat.alen, leg.alen());

        let mut o1 = BuildOpts::default();
        o1.cpu = 1;
        let s_leg = build_profile_legacy_ref(&leg, &o1).unwrap().to_hmmer3_string();
        let s1 = build_profile_flat(&flat, &o1).unwrap().to_hmmer3_string();
        assert_eq!(s_leg, s1, "flat 1t != legacy on 5000-seq build");
        let mut o8 = BuildOpts::default();
        o8.cpu = 8;
        let s8 = build_profile_flat(&flat, &o8).unwrap().to_hmmer3_string();
        assert_eq!(s1, s8, "1t != 8t on 5000-seq multi-block build");

        // Verify emitted HMM round-trips through parse_hmmer3 cleanly.
        let parsed = parse_hmmer3(&s8).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].nseq, 5000);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_align_length_sorted_batch8_matches_scalar_exact() {
        let afa = "\
>s1
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY
>s2
ACDEFGHVKLMNPQRSTVWFACDEFGHVKLMNPQRSTVWF
>s3
ACDEFGHIKLM-PQRSTVWYACDEFGHIKLM-PQRSTVWY
>s4
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY
";
        let msa = parse_aligned_fasta(afa, "tiny").unwrap();
        let flat = FlatMsa::from_msa(&msa);
        let hmm = build_profile_flat(&flat, &BuildOpts::default()).unwrap();

        // Mix very short, empty, medium, and long sequences across 25 records (exercises
        // length-sorted batch8 + remainder + original-order scatter).
        let base = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let lens = [
            0usize, 40, 12, 65, 5, 39, 18, 40, 2, 55, 40, 27, 1, 41, 30, 8, 40, 60, 15, 38, 40,
            22, 11, 44, 33,
        ];
        let mut seqs = Vec::new();
        for (i, &l) in lens.iter().enumerate() {
            let mut s = Vec::with_capacity(l);
            for k in 0..l {
                s.push(base[(k + i) % base.len()]);
            }
            seqs.push(SeqRecord {
                name: format!("q{i:02}"),
                seq: s,
            });
        }

        let mut opts_scalar = AlignOpts::default();
        opts_scalar.cpu = 1;
        opts_scalar.simd = ffi::SIMD_SCALAR;
        opts_scalar.trim = true;
        let aln_scalar = align_sequences(&hmm, &seqs, &opts_scalar).unwrap();
        let out_scalar = format_alignment(&hmm, &aln_scalar, OutFormat::Stockholm);

        let mut opts_auto = AlignOpts::default();
        opts_auto.cpu = 4;
        opts_auto.simd = ffi::SIMD_AUTO;
        opts_auto.trim = true;
        let aln_auto = align_sequences(&hmm, &seqs, &opts_auto).unwrap();
        let out_auto = format_alignment(&hmm, &aln_auto, OutFormat::Stockholm);

        assert_eq!(out_scalar, out_auto, "length-sorted batch8 != scalar");
    }

    #[test]
    fn test_emit_deterministic_and_valid() {
        let afa = ">s1\nACDEFGHIKLMNPQRSTVWY\n>s2\nACDEFGHVKLMNPQRSTVWF\n";
        let msa = parse_aligned_fasta(afa, "em").unwrap();
        let hmm = build_profile(&msa, &BuildOpts::default()).unwrap();

        let mut opts = EmitOpts::default();
        opts.count = 50;
        opts.seed = 42;
        let a = emit(&hmm, &opts);
        let b = emit(&hmm, &opts);
        assert_eq!(a, b);
        assert_eq!(a.matches(">em-sample").count(), 50);

        opts.alignment = true;
        let sto = emit(&hmm, &opts);
        assert!(sto.starts_with("# STOCKHOLM 1.0\n"));
        assert!(sto.ends_with("//\n"));

        let mut c_opts = EmitOpts::default();
        c_opts.consensus = true;
        let cons = emit(&hmm, &c_opts);
        assert!(cons.starts_with(">em-consensus\n"));
    }

    #[test]
    fn test_alphabet_luts_match_standard_encoding() {
        assert_eq!(Alphabet::Amino.encode(b'a'), 0);
        assert_eq!(Alphabet::Amino.encode(b'Y'), 19);
        assert_eq!(Alphabet::Amino.encode(b'-'), 20);
        assert_eq!(Alphabet::Dna.encode(b't'), 3);
        assert_eq!(Alphabet::Rna.encode(b'u'), 3);
        assert!(Alphabet::is_gap(b'-'));
        assert!(Alphabet::is_gap(b'.'));
        assert!(Alphabet::is_gap(b'_'));
        assert!(!Alphabet::is_gap(b'A'));
    }

    #[test]
    fn test_symfrac_exact_half_threshold_preserves_consensus() {
        let mut fa = String::new();
        for i in 0..49 {
            fa.push_str(&format!(">a{i}\nAC\n"));
        }
        for i in 0..49 {
            fa.push_str(&format!(">b{i}\nA-\n"));
        }
        let leg = parse_aligned_fasta(&fa, "half").unwrap();
        let flat = FlatMsa::from_msa(&leg);
        let opts = BuildOpts::default();
        let p_leg = build_profile_legacy_ref(&leg, &opts).unwrap();
        let p_flat = build_profile_flat(&flat, &opts).unwrap();
        assert_eq!(p_leg.length, 2);
        assert_eq!(p_flat.length, 2);
        assert_eq!(p_leg.to_hmmer3_string(), p_flat.to_hmmer3_string());
    }

    #[test]
    fn test_alphabet_guess_samples_letters_past_64kib_gaps() {
        let mut fa = String::new();
        let gaps: String = std::iter::repeat('-').take(255).collect();
        for i in 0..256 {
            fa.push_str(&format!(">dna{i}\nA{gaps}\n"));
        }
        let e_row: String = std::iter::repeat('E').take(256).collect();
        for i in 0..256 {
            fa.push_str(&format!(">aa{i}\n{e_row}\n"));
        }
        let leg = parse_aligned_fasta(&fa, "gap_heavy").unwrap();
        let flat = FlatMsa::from_msa(&leg);
        let opts = BuildOpts::default();
        let p_leg = build_profile_legacy_ref(&leg, &opts).unwrap();
        let p_flat = build_profile_flat(&flat, &opts).unwrap();
        assert_eq!(p_leg.alphabet, Alphabet::Amino);
        assert_eq!(p_flat.alphabet, Alphabet::Amino);
        assert_eq!(p_leg.to_hmmer3_string(), p_flat.to_hmmer3_string());
    }

    #[test]
    fn test_sequential_weight_order_tiebreak_matches_legacy() {
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID tiebreak\n");
        for i in 0..5000 {
            sto.push_str(&format!("#=GS s{i} WT 0.1\n"));
        }
        for i in 0..2500 {
            sto.push_str(&format!("s{i}  AAAAAAAAAAAAAAAAAAAA\n"));
        }
        for i in 2500..5000 {
            sto.push_str(&format!("s{i}  CCCCCCCCCCCCCCCCCCCC\n"));
        }
        sto.push_str("//\n");

        let leg = parse_stockholm(&sto, "tiebreak").unwrap().pop().unwrap();
        let flat = parse_stockholm_block_flat(sto.as_bytes(), "tiebreak")
            .unwrap()
            .unwrap();

        let mut opts1 = BuildOpts::default();
        opts1.alphabet = Some(Alphabet::Dna);
        opts1.weight_mode = WeightMode::Given;
        opts1.prior_mode = PriorMode::None;
        opts1.cpu = 1;

        let p_leg = build_profile_legacy_ref(&leg, &opts1).unwrap();
        let p_flat1 = build_profile_flat(&flat, &opts1).unwrap();
        let mut opts8 = opts1.clone();
        opts8.cpu = 8;
        let p_flat8 = build_profile_flat(&flat, &opts8).unwrap();

        assert_eq!(p_leg.cons[1], b'A');
        assert_eq!(p_flat1.cons[1], b'A');
        assert_eq!(p_flat8.cons[1], b'A');
        assert_eq!(p_leg.to_hmmer3_string(), p_flat1.to_hmmer3_string());
        assert_eq!(p_flat1.to_hmmer3_string(), p_flat8.to_hmmer3_string());
    }
}

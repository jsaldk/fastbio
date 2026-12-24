use gffread_fast::simd;

#[test]
fn simd_parity_revcomp_upper_translate_scan() {
    let seq = b"atgCGTAACCGGTTaatgcgttacgatcgatcgtagctagctagctagcgatcgtacgATGTAATAGTGAacgtacgtNnRrYySsWwKkMmBbDdHhVv".to_vec();
    let max_lvl = unsafe { simd::gff_simd_detect() };

    let mut up_ref = vec![0u8; seq.len()];
    let mut rc_ref = vec![0u8; seq.len()];
    simd::dna_upper_copy(&seq, &mut up_ref, 0);
    simd::dna_revcomp_copy(&seq, &mut rc_ref, 0);

    let mut prot_ref = Vec::new();
    simd::translate_codons(&up_ref, &mut prot_ref, 0);

    let stop_ref = simd::find_stop(&prot_ref, 0);

    let line = b"chr1\ttest\texon\t100\t200\t.\t+\t.\tID=t1;Parent=g1\n";
    let nl_ref = simd::find_newline(line, 0);
    let mut s_ref = [0usize; 10];
    let mut l_ref = [0usize; 10];
    let nf_ref = simd::split_tabs(line, &mut s_ref, &mut l_ref, 0);

    for lvl in 1..=max_lvl {
        let mut up = vec![0u8; seq.len()];
        let mut rc = vec![0u8; seq.len()];
        simd::dna_upper_copy(&seq, &mut up, lvl);
        simd::dna_revcomp_copy(&seq, &mut rc, lvl);
        assert_eq!(up, up_ref, "upper mismatch at simd level {lvl}");
        assert_eq!(rc, rc_ref, "revcomp mismatch at simd level {lvl}");

        let mut prot = Vec::new();
        simd::translate_codons(&up, &mut prot, lvl);
        assert_eq!(prot, prot_ref, "translate mismatch at simd level {lvl}");
        assert_eq!(simd::find_stop(&prot, lvl), stop_ref, "find_stop mismatch at simd level {lvl}");
        assert_eq!(simd::find_newline(line, lvl), nl_ref, "find_newline mismatch at simd level {lvl}");

        let mut s = [0usize; 10];
        let mut l = [0usize; 10];
        let nf = simd::split_tabs(line, &mut s, &mut l, lvl);
        assert_eq!(nf, nf_ref);
        assert_eq!(&s[..nf], &s_ref[..nf_ref]);
        assert_eq!(&l[..nf], &l_ref[..nf_ref]);
    }
}

#[test]
fn simd_revcomp_exact_64b_and_32b_boundaries() {
    let base = b"ACGTNacgtnACGTNacgtnACGTNacgtnACGTNacgtnACGTNacgtnACGTNacgtnACGT"; // 64 bytes
    let max_lvl = unsafe { simd::gff_simd_detect() };
    for len in [0, 1, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 128] {
        let mut inp = Vec::with_capacity(len);
        for i in 0..len {
            inp.push(base[i % base.len()]);
        }
        let mut rc_ref = vec![0u8; len];
        simd::dna_revcomp_copy(&inp, &mut rc_ref, 0);
        for lvl in 1..=max_lvl {
            let mut rc = vec![0u8; len];
            simd::dna_revcomp_copy(&inp, &mut rc, lvl);
            assert_eq!(rc, rc_ref, "revcomp boundary mismatch len={len} lvl={lvl}");
        }
    }
}

use abyss_fast::cli::parse_args;
use abyss_fast::dbg::assemble;
use abyss_fast::seqio::ReadSet;
use abyss_fast::simd;

#[test]
fn simd_modes_agree_on_encode_and_revcomp() {
    let seq = b"ACGTacgtUUNNXYZacgtACGTACGTacgtACGTACGTACGTacgtACGTACGTacgtACGTACGTacgtACGTACG";
    let cap = simd::detected_mode();
    let mut modes = vec!["scalar"];
    if cap >= simd::SIMD_AVX2 {
        modes.push("avx2");
    }
    if cap >= simd::SIMD_AVX512 {
        modes.push("avx512");
    }
    let mut results = Vec::new();
    let mut rc_results = Vec::new();
    for mode in modes {
        simd::set_mode(mode).unwrap();
        let enc = simd::encode_2bit(seq);
        let rc = simd::revcomp_2bit(&enc);
        results.push(enc);
        rc_results.push(rc);
    }
    for i in 1..results.len() {
        assert_eq!(results[0], results[i], "scalar vs simd encode mismatch");
        assert_eq!(rc_results[0], rc_results[i], "scalar vs simd revcomp mismatch");
    }
    simd::set_mode("auto").unwrap();
}

#[test]
fn assemble_synthetic_genome_and_determinism() {
    // Non-repetitive deterministic 160 bp sequence tiled with overlapping 50 bp reads.
    let bases = [b'A', b'C', b'G', b'T'];
    let mut state: u64 = 0x1234_5678_9ABC_DEF1;
    let mut ref_seq = Vec::with_capacity(160);
    for _ in 0..160 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ref_seq.push(bases[((state >> 32) & 3) as usize]);
    }
    let mut data = Vec::new();
    let mut offsets = vec![0usize];
    let mut starts: Vec<usize> = (0..=(ref_seq.len() - 50)).step_by(5).collect();
    if *starts.last().unwrap() != ref_seq.len() - 50 {
        starts.push(ref_seq.len() - 50);
    }
    for start in starts {
        for _ in 0..5 {
            data.extend_from_slice(&ref_seq[start..start + 50]);
            offsets.push(data.len());
        }
    }
    let reads = ReadSet { data, offsets };
    let args: Vec<String> = vec!["-k", "31", "-c", "2", "-b", "0", "-t", "0", "dummy.fa"]
        .into_iter()
        .map(String::from)
        .collect();
    let mut cfg1 = parse_args(&args).unwrap().unwrap();
    cfg1.threads = 1;
    let (u1, _) = assemble(&reads, &cfg1, None).unwrap();
    assert_eq!(u1.len(), 1, "expected single unitig");
    assert_eq!(u1[0].0.len(), ref_seq.len(), "expected full length recovery");

    let mut cfg4 = cfg1.clone();
    cfg4.threads = 4;
    let (u4, _) = assemble(&reads, &cfg4, None).unwrap();
    assert_eq!(u1, u4, "1t and 4t output must be bit-exact identical");
}

#[test]
fn fail_closed_on_invalid_k() {
    let even: Vec<String> = vec!["-k", "30", "a.fa"].into_iter().map(String::from).collect();
    assert!(parse_args(&even).is_err(), "even k must fail closed");

    let large: Vec<String> = vec!["-k", "33", "a.fa"].into_iter().map(String::from).collect();
    assert!(parse_args(&large).is_err(), "k > 31 must fail closed");

    let small: Vec<String> = vec!["-k", "11", "a.fa"].into_iter().map(String::from).collect();
    assert!(parse_args(&small).is_err(), "k < 13 must fail closed");
}

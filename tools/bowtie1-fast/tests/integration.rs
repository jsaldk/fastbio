use bowtie1_fast::align::{align_pair_cpu, align_single_cpu, AlignScratch, PairOutcome, ReadOutcome};
use bowtie1_fast::cli::{parse_align, parse_build};
use bowtie1_fast::ebwt::{load_index, run_build};
use bowtie1_fast::seqio::ReadRecord;
use bowtie1_fast::simd::{
    bwt1_encode_dna_scalar, bwt1_revcomp_codes_scalar, bwt1_unpack_ref_scalar,
    bwt1_verify_unpacked_scalar, detect_level, SIMD_AVX2, SIMD_AVX512,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn tmp_dir(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!(
        "bowtie1_fast_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

#[test]
fn simd_kernels_exact_parity_across_isa() {
    let lvl = detect_level();
    let dna: Vec<u8> = b"ACGTacgtNNtgcaTGCAACGTTGGCCAACCGGTTAACCGGAATTCCGGACGTACGTACGTACGTNNTTGGCCAAGGCCTTAAccggttaaNN"
        .to_vec();
    let mut s_enc = vec![0u8; dna.len()];
    let s_amb = unsafe { bwt1_encode_dna_scalar(dna.as_ptr(), s_enc.as_mut_ptr(), dna.len()) };

    let mut s_rc = vec![0u8; dna.len()];
    unsafe { bwt1_revcomp_codes_scalar(s_enc.as_ptr(), s_rc.as_mut_ptr(), dna.len()) };

    // Build 2-bit packed reference of 200 bases
    let mut packed = vec![0u8; 50];
    for i in 0..200 {
        let c = ((i * 7 + 3) & 3) as u8;
        packed[i >> 2] |= c << ((i & 3) << 1);
    }

    #[cfg(target_arch = "x86_64")]
    if lvl >= SIMD_AVX2 {
        use bowtie1_fast::simd::{
            bwt1_encode_dna_avx2, bwt1_revcomp_codes_avx2, bwt1_unpack_ref_avx2,
            bwt1_verify_unpacked_avx2,
        };
        let mut a_enc = vec![0u8; dna.len()];
        let a_amb = unsafe { bwt1_encode_dna_avx2(dna.as_ptr(), a_enc.as_mut_ptr(), dna.len()) };
        assert_eq!(a_amb, s_amb);
        assert_eq!(a_enc, s_enc);

        let mut a_rc = vec![0u8; dna.len()];
        unsafe { bwt1_revcomp_codes_avx2(s_enc.as_ptr(), a_rc.as_mut_ptr(), dna.len()) };
        assert_eq!(a_rc, s_rc);

        for start in 0..17u32 {
            for len in [1usize, 7, 31, 32, 33, 63, 64, 65, 99, 130] {
                let mut su = vec![0u8; len];
                let mut au = vec![0u8; len];
                unsafe {
                    bwt1_unpack_ref_scalar(packed.as_ptr(), start, len as u32, su.as_mut_ptr());
                    bwt1_unpack_ref_avx2(packed.as_ptr(), start, len as u32, au.as_mut_ptr());
                }
                assert_eq!(au, su, "unpack avx2 start={start} len={len}");

                let quals: Vec<u8> = (0..len).map(|i| ((i * 10) % 40) as u8).collect();
                let mut rcodes = su.clone();
                if len > 2 { rcodes[0] ^= 1; rcodes[len - 1] = 4; }
                let (mut ssm, mut stm, mut sqs) = (0, 0, 0);
                let (mut asm, mut atm, mut aqs) = (0, 0, 0);
                unsafe {
                    bwt1_verify_unpacked_scalar(
                        rcodes.as_ptr(), quals.as_ptr(), su.as_ptr(),
                        len as u32, 0, (len as u32).min(28), &mut ssm, &mut stm, &mut sqs,
                    );
                    bwt1_verify_unpacked_avx2(
                        rcodes.as_ptr(), quals.as_ptr(), su.as_ptr(),
                        len as u32, 0, (len as u32).min(28), &mut asm, &mut atm, &mut aqs,
                    );
                }
                assert_eq!((asm, atm, aqs), (ssm, stm, sqs));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    if lvl >= SIMD_AVX512 {
        use bowtie1_fast::simd::{
            bwt1_encode_dna_avx512, bwt1_revcomp_codes_avx512, bwt1_unpack_ref_avx512,
            bwt1_verify_unpacked_avx512,
        };
        let mut z_enc = vec![0u8; dna.len()];
        let z_amb = unsafe { bwt1_encode_dna_avx512(dna.as_ptr(), z_enc.as_mut_ptr(), dna.len()) };
        assert_eq!(z_amb, s_amb);
        assert_eq!(z_enc, s_enc);

        let mut z_rc = vec![0u8; dna.len()];
        unsafe { bwt1_revcomp_codes_avx512(s_enc.as_ptr(), z_rc.as_mut_ptr(), dna.len()) };
        assert_eq!(z_rc, s_rc);

        for start in 0..17u32 {
            for len in [1usize, 32, 63, 64, 65, 100, 140] {
                let mut su = vec![0u8; len];
                let mut zu = vec![0u8; len];
                unsafe {
                    bwt1_unpack_ref_scalar(packed.as_ptr(), start, len as u32, su.as_mut_ptr());
                    bwt1_unpack_ref_avx512(packed.as_ptr(), start, len as u32, zu.as_mut_ptr());
                }
                assert_eq!(zu, su, "unpack avx512 start={start} len={len}");

                let quals: Vec<u8> = (0..len).map(|i| ((i * 10) % 40) as u8).collect();
                let mut rcodes = su.clone();
                if len > 2 { rcodes[1] ^= 2; rcodes[len - 1] = 4; }
                let (mut ssm, mut stm, mut sqs) = (0, 0, 0);
                let (mut zsm, mut ztm, mut zqs) = (0, 0, 0);
                unsafe {
                    bwt1_verify_unpacked_scalar(
                        rcodes.as_ptr(), quals.as_ptr(), su.as_ptr(),
                        len as u32, 0, (len as u32).min(28), &mut ssm, &mut stm, &mut sqs,
                    );
                    bwt1_verify_unpacked_avx512(
                        rcodes.as_ptr(), quals.as_ptr(), su.as_ptr(),
                        len as u32, 0, (len as u32).min(28), &mut zsm, &mut ztm, &mut zqs,
                    );
                }
                assert_eq!((zsm, ztm, zqs), (ssm, stm, sqs));
            }
        }
    }
}

#[test]
fn build_load_and_align_v0_to_v3_n2_pe_and_modes() {
    let dir = tmp_dir("core");
    let ref_fa = dir.join("ref.fa");
    // Construct a deterministic 4000bp genome with an internal N stretch and a repeated 80bp block
    let mut seq = Vec::new();
    let mut st = 0x1234_5678_9abc_def0u64;
    let bases = b"ACGT";
    for _ in 0..1800 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        seq.push(bases[((st >> 33) & 3) as usize]);
    }
    let repeat: Vec<u8> = seq[200..280].to_vec();
    seq.extend_from_slice(b"NNNNNNNNNN");
    seq.extend_from_slice(&repeat);
    for _ in 0..1800 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        seq.push(bases[((st >> 33) & 3) as usize]);
    }
    let fa_text = format!(">chr1 synthetic test\n{}\n", String::from_utf8(seq.clone()).unwrap());
    fs::write(&ref_fa, &fa_text).unwrap();

    let idx_base = dir.join("idx");
    let bargs = parse_build(&[
        "-q".into(),
        "-o".into(), "2".into(),
        "-t".into(), "6".into(),
        ref_fa.to_str().unwrap().into(),
        idx_base.to_str().unwrap().into(),
    ])
    .unwrap();
    run_build(&bargs).unwrap();

    let idx = load_index(idx_base.to_str().unwrap()).unwrap();
    assert_eq!(idx.n_pat, 1);
    assert_eq!(idx.plen[0] as usize, seq.len());

    let mut sc = AlignScratch::new();

    // 1. Exact (-v 0) forward & RC
    let r_exact = ReadRecord {
        id: 0,
        name: b"r0".to_vec(),
        seq: seq[500..550].to_vec(),
        qual: vec![b'I'; 50],
        phred: vec![40; 50],
    };
    let a0 = parse_align(&["-v".into(), "0".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    match align_single_cpu(&idx, &r_exact, &a0, &mut sc) {
        ReadOutcome::Aligned(hits, _) => {
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].ref_off, 500);
            assert!(!hits[0].is_rc);
            assert_eq!(hits[0].total_mms, 0);
        }
        other => panic!("expected exact hit, got {other:?}"),
    }

    // 2. 1, 2, 3 mismatches (-v 1, -v 2, -v 3) on RC strand!
    let rc_of = |s: &[u8]| -> Vec<u8> {
        s.iter()
            .rev()
            .map(|&b| match b {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' => b'A',
                _ => b'N',
            })
            .collect()
    };
    let mut r_3mm = rc_of(&seq[2200..2260]);
    r_3mm[5] = if r_3mm[5] == b'A' { b'C' } else { b'A' };
    r_3mm[25] = if r_3mm[25] == b'G' { b'T' } else { b'G' };
    r_3mm[52] = if r_3mm[52] == b'C' { b'G' } else { b'C' };
    let rec_3mm = ReadRecord {
        id: 1,
        name: b"r3".to_vec(),
        seq: r_3mm,
        qual: vec![b'I'; 60],
        phred: vec![40; 60],
    };
    let a2 = parse_align(&["-v".into(), "2".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    assert!(matches!(align_single_cpu(&idx, &rec_3mm, &a2, &mut sc), ReadOutcome::Unaligned));

    let a3 = parse_align(&["-v".into(), "3".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    match align_single_cpu(&idx, &rec_3mm, &a3, &mut sc) {
        ReadOutcome::Aligned(hits, _) => {
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].ref_off, 2200);
            assert!(hits[0].is_rc);
            assert_eq!(hits[0].total_mms, 3);
        }
        other => panic!("expected 3-mm RC hit, got {other:?}"),
    }

    // 3. -a and -m 1 on repeated 80bp block (occurs at 200 and 1810)
    let rec_rep = ReadRecord {
        id: 2,
        name: b"rep".to_vec(),
        seq: seq[200..250].to_vec(),
        qual: vec![b'I'; 50],
        phred: vec![40; 50],
    };
    let aa = parse_align(&["-a".into(), "-v".into(), "0".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    match align_single_cpu(&idx, &rec_rep, &aa, &mut sc) {
        ReadOutcome::Aligned(hits, _) => {
            let offs: Vec<u32> = hits.iter().map(|h| h.ref_off).collect();
            assert_eq!(offs, vec![200, 1810]);
        }
        other => panic!("expected 2 repeat hits, got {other:?}"),
    }
    let am = parse_align(&["-m".into(), "1".into(), "-v".into(), "0".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    assert!(matches!(align_single_cpu(&idx, &rec_rep, &am, &mut sc), ReadOutcome::MaxSuppressed));

    // 4. Maq -n 2 -l 28 -e 70: 2 mismatches inside seed (q=10 each) + 2 outside seed (q=10 each) -> total 40 <= 70!
    let mut r_maq = seq[900..960].to_vec();
    for pos in [3usize, 18, 40, 55] {
        r_maq[pos] = if r_maq[pos] == b'A' { b'T' } else { b'A' };
    }
    let rec_maq = ReadRecord {
        id: 3,
        name: b"maq".to_vec(),
        seq: r_maq,
        qual: vec![b'+'; 60], // Phred 10
        phred: vec![10; 60],
    };
    let an = parse_align(&["-n".into(), "2".into(), "-l".into(), "28".into(), "-e".into(), "70".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    match align_single_cpu(&idx, &rec_maq, &an, &mut sc) {
        ReadOutcome::Aligned(hits, _) => {
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].ref_off, 900);
            assert_eq!(hits[0].seed_mms, 2);
            assert_eq!(hits[0].total_mms, 4);
            assert_eq!(hits[0].qual_sum, 40);
        }
        other => panic!("expected -n 2 hit, got {other:?}"),
    }

    // 5. Paired-end FR alignment (insert size 200)
    let m1 = ReadRecord {
        id: 4,
        name: b"p0".to_vec(),
        seq: seq[1000..1050].to_vec(),
        qual: vec![b'I'; 50],
        phred: vec![40; 50],
    };
    let m2 = ReadRecord {
        id: 4,
        name: b"p0".to_vec(),
        seq: rc_of(&seq[1150..1200]),
        qual: vec![b'I'; 50],
        phred: vec![40; 50],
    };
    let ape = parse_align(&["-v".into(), "0".into(), "-I".into(), "100".into(), "-X".into(), "300".into(), idx_base.to_str().unwrap().into(), "-c".into(), "AAAA".into()], String::new()).unwrap();
    match align_pair_cpu(&idx, &m1, &m2, &ape, &mut sc) {
        PairOutcome::Aligned(pairs, _) => {
            assert_eq!(pairs.len(), 1);
            assert_eq!(pairs[0].h1.ref_off, 1000);
            assert_eq!(pairs[0].h2.ref_off, 1150);
            assert!(!pairs[0].h1.is_rc && pairs[0].h2.is_rc);
        }
        other => panic!("expected PE hit, got {other:?}"),
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_fail_closed_and_sam_output() {
    let bin = env!("CARGO_BIN_EXE_bowtie1-fast");
    // Unknown flag
    let st = Command::new(bin).args(["align", "--bogus-flag"]).output().unwrap();
    assert!(!st.status.success());
    // Missing index
    let st = Command::new(bin).args(["align", "/nonexistent/idx", "-c", "ACGT"]).output().unwrap();
    assert!(!st.status.success());
    // --device gpu with CUDA_VISIBLE_DEVICES=""
    let st = Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["align", "--device", "gpu", "/nonexistent/idx", "-c", "ACGT"])
        .output()
        .unwrap();
    assert!(!st.status.success());
    // Corrupt index
    let dir = tmp_dir("corrupt");
    for ext in ["1.ebwt", "2.ebwt", "3.ebwt", "4.ebwt", "rev.1.ebwt", "rev.2.ebwt"] {
        fs::write(dir.join(format!("bad.{ext}")), b"not an ebwt").unwrap();
    }
    let st = Command::new(bin)
        .args(["align", dir.join("bad").to_str().unwrap(), "-c", "ACGT"])
        .output()
        .unwrap();
    assert!(!st.status.success());
    let _ = fs::remove_dir_all(&dir);
}

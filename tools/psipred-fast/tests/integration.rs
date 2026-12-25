use std::fs;
use std::process::Command;

use psipred_fast::chkparse::parse_checkpoint_bytes;
use psipred_fast::mtx::{build_stage1_feat_slab, parse_mtx_bytes};
use psipred_fast::seq2mtx::{format_mtx, parse_single_sequence_str, seq_to_mtx_profile};
use psipred_fast::simd::{detected_simd_level, SimdMode};
use psipred_fast::stage1::{format_ss, run_stage1_cpu};
use psipred_fast::stage2::{format_horiz, format_ss2, parse_ss_files, run_stage2_single_cpu};
use psipred_fast::weights::{
    parse_f32_exact, Stage1Weights, Stage2Weights, S1_B1_LEN, S1_B2_LEN, S1_B3_LEN, S1_W1_LEN,
    S1_W2_LEN, S1_W3_LEN, S2_B1_LEN, S2_B2_LEN, S2_W1_LEN, S2_W2_LEN,
};

fn lcg_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5f32;
        out.push(u * scale);
    }
    out
}

fn synth_s1_weights(seed: u64) -> Stage1Weights {
    Stage1Weights {
        w1: lcg_vec(seed + 1, S1_W1_LEN, 0.05),
        b1: lcg_vec(seed + 2, S1_B1_LEN, 0.1),
        w2: lcg_vec(seed + 3, S1_W2_LEN, 0.05),
        b2: lcg_vec(seed + 4, S1_B2_LEN, 0.1),
        w3: lcg_vec(seed + 5, S1_W3_LEN, 0.2),
        b3: lcg_vec(seed + 6, S1_B3_LEN, 0.1),
    }
}

fn synth_s2_weights(seed: u64) -> Stage2Weights {
    Stage2Weights {
        w1: lcg_vec(seed + 11, S2_W1_LEN, 0.1),
        b1: lcg_vec(seed + 12, S2_B1_LEN, 0.1),
        w2: lcg_vec(seed + 13, S2_W2_LEN, 0.2),
        b2: lcg_vec(seed + 14, S2_B2_LEN, 0.1),
    }
}

#[test]
fn test_seq2mtx_roundtrip() {
    let fasta = ">test_prot synthetic\nPKALIVYGSTTGNTEYTAETIARQLANAGYEVDSRDAASV\n";
    let seq = parse_single_sequence_str(fasta).unwrap();
    assert_eq!(seq.len(), 40);
    let mtx = format_mtx(&seq);
    let parsed = parse_mtx_bytes(mtx.as_bytes()).unwrap();
    assert_eq!(parsed.seq, seq);
    let direct = seq_to_mtx_profile(seq);
    assert_eq!(parsed.profile, direct.profile);
}

#[test]
fn test_parse_f32_exact_parity() {
    let samples = [
        "0",
        "-0.0",
        "0.028132025",
        "-0.014706567",
        "1.2345678e-05",
        "-4.9714704",
        "3.5e+02",
        "1e-30",
        "-9.9999999999999999999e-01",
        "0.00000000000000123456",
    ];
    for s in samples {
        let fast = parse_f32_exact(s.as_bytes()).unwrap();
        let refv = s.parse::<f64>().unwrap() as f32;
        assert_eq!(fast.to_bits(), refv.to_bits(), "mismatch on '{s}'");
    }
}

#[test]
fn test_chkparse_asn1_and_ascii_pssm() {
    // Minimal 6-residue valid ASN.1 PssmWithParameters
    let mut asn = String::from(
        "PssmWithParameters ::= {\n  pssm {\n    numColumns 6,\n    query {\n      seq {\n        inst {\n          seq-data ncbistdaa '010304050607'H\n        }\n      }\n    },\n    intermediateData {\n      freqRatios {\n",
    );
    for _i in 0..6 {
        for j in 0..28 {
            if j == 1 {
                asn.push_str("        { 150000, 10, -6 },\n");
            } else {
                asn.push_str("        { 0, 10, 0 },\n");
            }
        }
    }
    asn.push_str("      }\n    },\n    finalData {\n      scores {\n");
    for _i in 0..6 {
        for j in 0..28 {
            if j == 1 {
                asn.push_str("        2,\n");
            } else {
                asn.push_str("        -1,\n");
            }
        }
    }
    asn.push_str("      }\n    }\n  }\n}\n");
    let mtx = parse_checkpoint_bytes(asn.as_bytes()).unwrap();
    let prof = parse_mtx_bytes(mtx.as_bytes()).unwrap();
    assert_eq!(prof.seq, b"ACDEFG");
    assert_eq!(prof.profile.len(), 6);

    // Minimal 6-residue BLAST+ ASCII PSSM
    let ascii = "\nLast position-specific scoring matrix computed, weighted observed percentages rounded down\n\
                 \x20          A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V\n\
                 \x20   1 A   4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0\n\
                 \x20   2 C   0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1\n\
                 \x20   3 D  -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3\n\
                 \x20   4 E  -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2\n\
                 \x20   5 F  -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1\n\
                 \x20   6 G   0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3\n";
    let mtx2 = parse_checkpoint_bytes(ascii.as_bytes()).unwrap();
    let prof2 = parse_mtx_bytes(mtx2.as_bytes()).unwrap();
    assert_eq!(prof2.seq, b"ACDEFG");
    assert_eq!(prof2.profile[0][0], 400);
    assert_eq!(prof2.profile[1][4], 900);

    // Corrupt checkpoint must fail closed
    assert!(parse_checkpoint_bytes(b"NOT_A_CHECKPOINT").is_err());
}

#[test]
fn test_simd_and_thread_bit_exact_parity() {
    let seq1 = b"PKALIVYGSTTGNTEYTAETIARQLANAGYEVDSRDAASVEAGGLFEGFDLVLLGCSTWGDDSIELQDDFIPLFDSLE".to_vec();
    let seq2 = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR".to_vec();
    let profiles = vec![seq_to_mtx_profile(seq1.clone()), seq_to_mtx_profile(seq2.clone())];
    let slab = build_stage1_feat_slab(&profiles);
    let models = vec![synth_s1_weights(100), synth_s1_weights(200)];
    let s2w = synth_s2_weights(300);

    let ref_s1 = run_stage1_cpu(&slab, &models, 0, 1);
    let ref_s1_4t = run_stage1_cpu(&slab, &models, 0, 4);
    assert_eq!(ref_s1.len(), seq1.len() + seq2.len());
    for i in 0..ref_s1.len() {
        for c in 0..3 {
            assert_eq!(ref_s1[i][c].to_bits(), ref_s1_4t[i][c].to_bits());
        }
    }

    let avail = detected_simd_level();
    if avail >= 1 {
        let avx2_s1 = run_stage1_cpu(&slab, &models, 1, 4);
        for i in 0..ref_s1.len() {
            for c in 0..3 {
                assert_eq!(
                    ref_s1[i][c].to_bits(),
                    avx2_s1[i][c].to_bits(),
                    "Stage-1 scalar vs AVX2 bit diff at res {i} ch {c}"
                );
            }
        }
    }
    if avail >= 2 {
        let avx512_s1 = run_stage1_cpu(&slab, &models, 2, 4);
        for i in 0..ref_s1.len() {
            for c in 0..3 {
                assert_eq!(
                    ref_s1[i][c].to_bits(),
                    avx512_s1[i][c].to_bits(),
                    "Stage-1 scalar vs AVX-512 bit diff at res {i} ch {c}"
                );
            }
        }
    }

    // Stage 2 scalar vs AVX2 / AVX-512
    let p1 = &ref_s1[..seq1.len()];
    let r_sc = run_stage2_single_cpu(p1, &s2w, 2, 1.0, 1.0, 0);
    if avail >= 1 {
        let r_a2 = run_stage2_single_cpu(p1, &s2w, 2, 1.0, 1.0, 1);
        assert_eq!(r_sc.preds, r_a2.preds);
        for i in 0..seq1.len() {
            for c in 0..3 {
                assert_eq!(r_sc.scores[i][c].to_bits(), r_a2.scores[i][c].to_bits());
            }
        }
    }
    if avail >= 2 {
        let r_a5 = run_stage2_single_cpu(p1, &s2w, 2, 1.0, 1.0, 2);
        assert_eq!(r_sc.preds, r_a5.preds);
        for i in 0..seq1.len() {
            for c in 0..3 {
                assert_eq!(r_sc.scores[i][c].to_bits(), r_a5.scores[i][c].to_bits());
            }
        }
    }

    // Formatting sanity
    let ss_txt = format_ss(&seq1, p1);
    let tmp = std::env::temp_dir().join("psipred_fast_test_parse.ss");
    fs::write(&tmp, &ss_txt).unwrap();
    let (pseq, pvals) = parse_ss_files(std::slice::from_ref(&tmp)).unwrap();
    let _ = fs::remove_file(&tmp);
    assert_eq!(pseq, seq1);
    assert_eq!(pvals.len(), seq1.len());

    let ss2_txt = format_ss2(&seq1, &r_sc);
    assert!(ss2_txt.starts_with("# PSIPRED VFORMAT (PSIPRED V4.0)\n\n"));
    let horiz_txt = format_horiz(&seq1, &r_sc);
    assert!(horiz_txt.starts_with("# PSIPRED HFORMAT (PSIPRED V4.0)\n"));
}

#[test]
fn test_cli_fail_closed() {
    let bin = env!("CARGO_BIN_EXE_psipred-fast");

    // Unknown subcommand
    let st = Command::new(bin).arg("nonexistent").output().unwrap();
    assert!(!st.status.success());

    // Missing args
    let st = Command::new(bin).arg("psipred").output().unwrap();
    assert!(!st.status.success());
    let st = Command::new(bin).arg("psipass2").output().unwrap();
    assert!(!st.status.success());
    let st = Command::new(bin).arg("seq2mtx").output().unwrap();
    assert!(!st.status.success());
    let st = Command::new(bin).arg("chkparse").output().unwrap();
    assert!(!st.status.success());

    // Missing input file
    let st = Command::new(bin)
        .args(["seq2mtx", "/nonexistent/does_not_exist.fa"])
        .output()
        .unwrap();
    assert!(!st.status.success());

    // Corrupt weight file must fail closed
    let td = std::env::temp_dir().join("psipred_fast_cli_fail");
    let _ = fs::create_dir_all(&td);
    let fa = td.join("t.fa");
    let mtx = td.join("t.mtx");
    let bad_w = td.join("bad_weights.dat");
    fs::write(&fa, ">t\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    let out = Command::new(bin).args(["seq2mtx", fa.to_str().unwrap()]).output().unwrap();
    assert!(out.status.success());
    fs::write(&mtx, &out.stdout).unwrap();
    fs::write(&bad_w, "0.1\n0.2\nnot_a_number\n").unwrap();

    let st = Command::new(bin)
        .args(["psipred", mtx.to_str().unwrap(), bad_w.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!st.status.success());

    // --device gpu with CUDA_VISIBLE_DEVICES="" must fail closed
    let st = Command::new(bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "psipred",
            "--device",
            "gpu",
            mtx.to_str().unwrap(),
            bad_w.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!st.status.success());

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn test_simd_mode_parsing() {
    assert_eq!(SimdMode::parse("auto").unwrap(), SimdMode::Auto);
    assert_eq!(SimdMode::parse("scalar").unwrap(), SimdMode::Scalar);
    assert_eq!(SimdMode::parse("avx2").unwrap(), SimdMode::Avx2);
    assert_eq!(SimdMode::parse("avx512").unwrap(), SimdMode::Avx512);
    assert!(SimdMode::parse("neon").is_err());
}

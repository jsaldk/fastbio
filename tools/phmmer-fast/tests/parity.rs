use phmmer_fast::fasta::encode_aa;
use phmmer_fast::ffi::{
    cpu_simd_level, msv_u8, viterbi_i32, StripedMsvProfile, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR,
};
use phmmer_fast::matrix::{build_single_seq_profile, SCORE_SCALE};
use phmmer_fast::null2::{compute_null2_bias, null2_prior_bias, Null2Work, NULL2_OMEGA};

#[test]
fn msv_striped_and_viterbi_simd_bit_exact() {
    let cap = cpu_simd_level();
    let levels: Vec<i32> = if cap >= SIMD_AVX512 {
        vec![SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512]
    } else if cap >= SIMD_AVX2 {
        vec![SIMD_SCALAR, SIMD_AVX2]
    } else {
        vec![SIMD_SCALAR]
    };

    for &(k_alpha, m_len, seq_len) in &[
        (20usize, 1usize, 15usize),
        (20, 31, 40),
        (20, 32, 45),
        (20, 33, 50),
        (20, 63, 80),
        (20, 64, 80),
        (20, 65, 90),
        (20, 173, 210),
        (20, 513, 120),
        (4, 33, 120),
        (4, 129, 250),
    ] {
        let mut emit_u8 = vec![0u8; (k_alpha + 1) * m_len];
        let mut emit_i32 = vec![0i32; (k_alpha + 1) * m_len];
        for a in 0..=k_alpha {
            for j in 0..m_len {
                let h = ((a * 37 + j * 131 + k_alpha * 17) % 16) as i32;
                emit_u8[a * m_len + j] = h as u8;
                emit_i32[a * m_len + j] = (h - 4) * 512;
            }
        }
        let seq: Vec<u8> = (0..seq_len).map(|t| ((t * 7 + 3) % (k_alpha + 1)) as u8).collect();

        let mut work_u8 = vec![0u8; 2 * (m_len + 65)];
        let ref_msv = msv_u8(&seq, &emit_u8, m_len, k_alpha, 4, 4, 2, &mut work_u8, SIMD_SCALAR);
        let mut work_i32 = vec![0i32; 4 * (m_len + 1)];
        let ref_vit = viterbi_i32(&seq, &emit_i32, m_len, k_alpha, 5779, 1354, &mut work_i32, SIMD_SCALAR);

        for &lv in &levels {
            let striped = StripedMsvProfile::pack(&emit_u8, m_len, k_alpha, lv);
            let mut swork = vec![0u8; striped.work_bytes()];
            let m = striped.score(&seq, 4, &mut swork);
            assert_eq!(m, ref_msv, "striped MSV mismatch k={k_alpha} m={m_len} s={seq_len} lv={lv}");
            let v = viterbi_i32(&seq, &emit_i32, m_len, k_alpha, 5779, 1354, &mut work_i32, lv);
            assert_eq!(v, ref_vit, "Viterbi mismatch k={k_alpha} m={m_len} s={seq_len} lv={lv}");
        }
    }
}

#[test]
fn null2_penalizes_biased_composition_and_preserves_balanced() {
    let balanced_raw = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\
                         ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let biased_raw = b"AGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGS\
                       AGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGS";

    let bal_enc: Vec<u8> = balanced_raw.iter().map(|&b| encode_aa(b)).collect();
    let bias_enc: Vec<u8> = biased_raw.iter().map(|&b| encode_aa(b)).collect();

    let bal_prof = build_single_seq_profile(
        "bal".into(), "-".into(), "".into(), &bal_enc, 0.02, 0.4, "BLOSUM62",
    );
    let bias_prof = build_single_seq_profile(
        "bias".into(), "-".into(), "".into(), &bias_enc, 0.02, 0.4, "BLOSUM62",
    );

    let mut work_i32 = vec![0i32; 4 * (bal_prof.m_len + 1)];
    let mut n2_work = Null2Work::default();

    let (sc_bal, em_bal, et_bal) = viterbi_i32(
        &bal_enc, &bal_prof.emit_i32, bal_prof.m_len, bal_prof.k_alpha,
        bal_prof.gap_open, bal_prof.gap_ext, &mut work_i32, SIMD_SCALAR,
    );
    let r_bal = compute_null2_bias(
        &bal_enc, &bal_prof.emit_i32, bal_prof.m_len, bal_prof.k_alpha,
        bal_prof.gap_open, bal_prof.gap_ext, em_bal, et_bal, &mut n2_work,
    );

    let (sc_bias, em_bias, et_bias) = viterbi_i32(
        &bias_enc, &bias_prof.emit_i32, bias_prof.m_len, bias_prof.k_alpha,
        bias_prof.gap_open, bias_prof.gap_ext, &mut work_i32, SIMD_SCALAR,
    );
    let r_bias = compute_null2_bias(
        &bias_enc, &bias_prof.emit_i32, bias_prof.m_len, bias_prof.k_alpha,
        bias_prof.gap_open, bias_prof.gap_ext, em_bias, et_bias, &mut n2_work,
    );

    assert!(sc_bal > 0 && sc_bias > 0);
    assert!(r_bal.from_m >= 1 && r_bal.from_m <= em_bal);
    assert!(r_bal.from_t >= 1 && r_bal.from_t <= et_bal);
    assert!(r_bias.from_m >= 1 && r_bias.from_m <= em_bias);
    assert!(r_bias.from_t >= 1 && r_bias.from_t <= et_bias);
    assert!(r_bal.bias_bits < 1.0, "balanced bias too high: {}", r_bal.bias_bits);
    assert!(
        r_bias.bias_bits > 20.0,
        "biased decoy should receive strong null2 penalty, got {} (raw {:.1})",
        r_bias.bias_bits,
        sc_bias as f64 / SCORE_SCALE
    );
    assert!(null2_prior_bias(0.0, NULL2_OMEGA) < 0.01);
    assert!(null2_prior_bias(32.0, NULL2_OMEGA) > null2_prior_bias(16.0, NULL2_OMEGA));
}

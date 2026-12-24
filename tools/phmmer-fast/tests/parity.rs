use phmmer_fast::ffi::{
    cpu_simd_level, msv_u8, viterbi_i32, StripedMsvProfile, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR,
};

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

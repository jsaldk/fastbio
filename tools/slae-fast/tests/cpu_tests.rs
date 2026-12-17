use slae_fast::cpu_engine::{
    cpu_caps, pool_embeddings, slae_cpu_amx_gemm_bf16, slae_cpu_amx_pack_b_bf16,
    slae_cpu_avx512_gemm_bf16, slae_cpu_f32_to_bf16, CpuBackend, CpuEncoder, CpuPrecision,
    SLAE_CPU_AMX_BF16, SLAE_CPU_AVX512_BF16,
};
use slae_fast::graph::{build_radius_graph, DEFAULT_MAX_NUM_NEIGHBORS};
use slae_fast::output::{f32_to_bf16_bits, f32_to_f16_bits};
use slae_fast::pdb::parse_structure_file;
use slae_fast::quantize::quantize_residues;
use slae_fast::weights::{Codebook, SlaeWeights};
use std::path::Path;

#[test]
fn test_cell_list_matches_bruteforce() {
    // Deterministic pseudo-random coordinates
    let n = 300;
    let mut pos = Vec::with_capacity(n);
    let mut seed: u64 = 123456789;
    let mut next_f32 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 20.0
    };
    for _ in 0..n {
        pos.push([next_f32(), next_f32(), next_f32()]);
    }
    let r = 6.0f32;
    let g = build_radius_graph(&pos, r, DEFAULT_MAX_NUM_NEIGHBORS).unwrap();
    let r2 = r * r;
    for i in 0..n {
        let mut expected = Vec::new();
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = pos[i][0] - pos[j][0];
            let dy = pos[i][1] - pos[j][1];
            let dz = pos[i][2] - pos[j][2];
            if dx * dx + dy * dy + dz * dz < r2 {
                expected.push(j as u32);
            }
        }
        let s = g.row_ptr[i] as usize;
        let e = g.row_ptr[i + 1] as usize;
        let mut got = g.col_idx[s..e].to_vec();
        got.sort_unstable();
        assert_eq!(got.as_slice(), expected.as_slice());
    }
}

#[test]
fn test_amx_and_avx512_bf16_gemm_silu() {
    let caps = cpu_caps();
    let m_real = 45usize;
    let m_pad = (m_real + 31) & !31;
    let k = 128usize;
    let n = 64usize;

    let mut a_f32 = vec![0.0f32; m_pad * k];
    let mut w_nk = vec![0.0f32; n * k];
    for i in 0..m_real * k {
        a_f32[i] = ((i * 17) % 101) as f32 * 0.01 - 0.5;
    }
    for i in 0..n * k {
        w_nk[i] = ((i * 31) % 97) as f32 * 0.01 - 0.48;
    }

    let mut a_bf16 = vec![0u16; m_pad * k];
    unsafe {
        slae_cpu_f32_to_bf16(a_f32.as_ptr(), a_bf16.as_mut_ptr(), m_pad * k);
    }
    let mut b_packed = vec![0u16; n * k];
    unsafe {
        slae_cpu_amx_pack_b_bf16(w_nk.as_ptr(), b_packed.as_mut_ptr(), n as i32, k as i32);
    }

    // Naive FP32 reference with SiLU
    let mut ref_c = vec![0.0f32; m_real * n];
    for m in 0..m_real {
        for nn in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a_f32[m * k + kk] * w_nk[nn * k + kk];
            }
            ref_c[m * n + nn] = acc / (1.0 + (-acc).exp());
        }
    }

    if (caps & SLAE_CPU_AMX_BF16) != 0 {
        let mut c_f32 = vec![0.0f32; m_pad * n];
        let mut c_bf16 = vec![0u16; m_pad * n];
        unsafe {
            slae_cpu_amx_gemm_bf16(
                m_pad as i32,
                n as i32,
                k as i32,
                a_bf16.as_ptr(),
                k as i32,
                b_packed.as_ptr(),
                c_f32.as_mut_ptr(),
                n as i32,
                c_bf16.as_mut_ptr(),
                n as i32,
                1,
            );
        }
        let mut max_err = 0.0f32;
        for i in 0..m_real * n {
            max_err = max_err.max((c_f32[i] - ref_c[i]).abs());
        }
        assert!(max_err < 0.05, "AMX BF16 GEMM+SiLU max_err too high: {max_err}");
    }

    if (caps & SLAE_CPU_AVX512_BF16) != 0 {
        let mut c_f32 = vec![0.0f32; m_real * n];
        unsafe {
            slae_cpu_avx512_gemm_bf16(
                m_real as i32,
                n as i32,
                k as i32,
                a_bf16.as_ptr(),
                k as i32,
                b_packed.as_ptr(),
                c_f32.as_mut_ptr(),
                n as i32,
                std::ptr::null_mut(),
                0,
                1,
            );
        }
        let mut max_err = 0.0f32;
        for i in 0..m_real * n {
            max_err = max_err.max((c_f32[i] - ref_c[i]).abs());
        }
        assert!(max_err < 0.05, "AVX512 BF16 GEMM+SiLU max_err too high: {max_err}");
    }
}

#[test]
fn test_real_pdb_cpu_fp32_vs_amx_and_codebook() {
    let wpath = match std::env::var("SLAE_TEST_WEIGHTS") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let pdb_path = match std::env::var("SLAE_TEST_PDB") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let cb64_path = std::env::var("SLAE_TEST_CODEBOOK_64")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let wpath = wpath.as_path();
    let pdb_path = pdb_path.as_path();
    let cb64_path = cb64_path.as_path();
    if !wpath.is_file() || !pdb_path.is_file() {
        return;
    }
    let weights = SlaeWeights::load(wpath).unwrap();
    let st = parse_structure_file(pdb_path, None).unwrap();
    let graph = build_radius_graph(&st.pos, 6.0, DEFAULT_MAX_NUM_NEIGHBORS).unwrap();

    let enc_fp32 = CpuEncoder::new(&weights, CpuBackend::Blas, CpuPrecision::Fp32);
    let atoms_fp32 = enc_fp32.encode_atoms(&st, &graph);
    let (res_fp32, _prot_fp32) = pool_embeddings(&atoms_fp32, &st.res_atom_ptr, false);

    let enc_amx = CpuEncoder::new(&weights, CpuBackend::Auto, CpuPrecision::Bf16);
    let atoms_amx = enc_amx.encode_atoms(&st, &graph);
    let (res_amx, _prot_amx) = pool_embeddings(&atoms_amx, &st.res_atom_ptr, false);

    // Check cosine similarity per residue between AMX BF16 and OpenBLAS FP32
    let mut min_cos = 1.0f32;
    for r in 0..st.n_residues {
        let a = &res_fp32[r * 128..(r + 1) * 128];
        let b = &res_amx[r * 128..(r + 1) * 128];
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        min_cos = min_cos.min(cos);
    }
    eprintln!(
        "AF-P00372 ({} res, {} atoms, {} edges): {} vs {}, min_cos={:.6}",
        st.n_residues,
        st.pos.len(),
        graph.col_idx.len(),
        enc_fp32.mode_name(),
        enc_amx.mode_name(),
        min_cos
    );
    assert!(min_cos > 0.999, "AMX BF16 vs FP32 min_cos too low: {min_cos}");

    if cb64_path.is_dir() {
        let cb = Codebook::load(cb64_path).unwrap();
        let codes_fp32 = quantize_residues(&res_fp32, &st.plddt, &cb, Some(70.0));
        let codes_amx = quantize_residues(&res_amx, &st.plddt, &cb, Some(70.0));
        let agree = codes_fp32
            .iter()
            .zip(codes_amx.iter())
            .filter(|(a, b)| a == b)
            .count();
        let frac = agree as f32 / codes_fp32.len() as f32;
        eprintln!("code64 agreement AMX vs FP32: {agree}/{} ({:.2}%)", codes_fp32.len(), frac * 100.0);
        assert!(frac >= 0.99, "code64 agreement too low: {frac}");

        // Verify zero-OpenBLAS SIMD FP32 fallback matches OpenBLAS FP32 (min_cos > 0.999999, 100% code64)
        let enc_simd = CpuEncoder::new(&weights, CpuBackend::Simd, CpuPrecision::Fp32);
        let atoms_simd = enc_simd.encode_atoms(&st, &graph);
        let (res_simd, _) = pool_embeddings(&atoms_simd, &st.res_atom_ptr, false);
        let mut simd_min_cos = 1.0f32;
        for r in 0..st.n_residues {
            let a = &res_fp32[r * 128..(r + 1) * 128];
            let b = &res_simd[r * 128..(r + 1) * 128];
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            simd_min_cos = simd_min_cos.min(dot / (na * nb + 1e-12));
        }
        let codes_simd = quantize_residues(&res_simd, &st.plddt, &cb, Some(70.0));
        let simd_agree = codes_fp32.iter().zip(codes_simd.iter()).filter(|(a, b)| a == b).count();
        eprintln!("AF-P00372 {} vs {}: min_cos={:.7}, code64={}/{}", enc_simd.mode_name(), enc_fp32.mode_name(), simd_min_cos, simd_agree, codes_fp32.len());
        assert!(simd_min_cos > 0.999999, "SIMD FP32 fallback min_cos too low: {simd_min_cos}");
        assert_eq!(simd_agree, codes_fp32.len(), "SIMD FP32 code64 mismatch");
    }
}

#[test]
fn test_bf16_f16_converters_and_quantize_blas_vs_scalar() {
    // BF16 round-to-nearest-even & special values
    assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
    assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
    assert_eq!(f32_to_bf16_bits(-2.0), 0xc000);
    assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7f80);
    assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xff80);
    assert_ne!(f32_to_bf16_bits(f32::NAN) & 0x007f, 0);
    // Heavy-tailed SLAE value (1e5 overflows f16, stays finite in bf16)
    let bf_big = f32::from_bits((f32_to_bf16_bits(100_000.0) as u32) << 16);
    assert!(bf_big.is_finite() && (bf_big - 100_000.0).abs() / 100_000.0 < 1e-2);
    assert_eq!(f32_to_f16_bits(100_000.0), 0x7c00); // +Inf in f16
    assert_eq!(f32_to_f16_bits(1.0), 0x3c00);

    // Batched BLAS quantization (n_valid >= 16) matches 1-row scalar quantization bit-for-bit
    let cb64_path = std::env::var("SLAE_TEST_CODEBOOK_64")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    if cb64_path.is_dir() {
        let cb = Codebook::load(&cb64_path).unwrap();
        let n_res = 64usize;
        let mut embs = vec![0.0f32; n_res * 128];
        let mut plddt = vec![90.0f32; n_res];
        for r in 0..n_res {
            for d in 0..128 {
                embs[r * 128 + d] = ((r * 37 + d * 13) % 97) as f32 * 0.1 - 4.8;
            }
        }
        plddt[3] = 50.0;
        plddt[7] = f32::NAN;
        embs[11 * 128 + 5] = f32::INFINITY;

        let batched = quantize_residues(&embs, &plddt, &cb, Some(70.0));
        assert_eq!(batched[3], -1);
        assert_eq!(batched[7], -1);
        assert_eq!(batched[11], -1);
        for r in 0..n_res {
            let single = quantize_residues(&embs[r * 128..(r + 1) * 128], &plddt[r..r + 1], &cb, Some(70.0));
            assert_eq!(batched[r], single[0], "mismatch at residue {r}");
        }
    }
}

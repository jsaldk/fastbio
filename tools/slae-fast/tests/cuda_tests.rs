use slae_fast::cpu_engine::{pool_embeddings, CpuBackend, CpuEncoder, CpuPrecision};
use slae_fast::cuda_engine::{CudaEngine, SLAE_PREC_BF16, SLAE_PREC_FP16, SLAE_PREC_FP32};
use slae_fast::graph::{build_radius_graph, DEFAULT_MAX_NUM_NEIGHBORS};
use slae_fast::pdb::parse_structure_file;
use slae_fast::weights::SlaeWeights;
use std::path::Path;

#[test]
#[ignore] // Run on a CUDA GPU node: cargo test --test cuda_tests -- --ignored --nocapture
fn test_cuda_gemm_and_encoder_parity() {
    // 1. Isolated non-square cuBLASLt GEMM test
    let (m, n, k) = (64, 96, 128);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 13) % 97) as f32 * 0.01 - 0.5).collect();
    let b: Vec<f32> = (0..n * k).map(|i| ((i * 29) % 89) as f32 * 0.01 - 0.45).collect();
    let mut ref_c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for l in 0..k {
                s += a[i * k + l] * b[j * k + l];
            }
            ref_c[i * n + j] = s;
        }
    }
    let c_fp32 = CudaEngine::test_gemm(0, SLAE_PREC_FP32, m as i32, n as i32, k as i32, &a, &b).unwrap();
    let max_err_fp32 = c_fp32.iter().zip(ref_c.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    eprintln!("cuBLASLt FP32 GEMM max_abs_err={max_err_fp32:.3e}");
    assert!(max_err_fp32 < 1e-4, "cuBLASLt FP32 GEMM mismatch: {max_err_fp32}");

    let c_bf16 = CudaEngine::test_gemm(0, SLAE_PREC_BF16, m as i32, n as i32, k as i32, &a, &b).unwrap();
    let max_err_bf16 = c_bf16.iter().zip(ref_c.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    eprintln!("cuBLASLt BF16 GEMM max_abs_err={max_err_bf16:.3e}");
    assert!(max_err_bf16 < 0.05, "cuBLASLt BF16 GEMM mismatch: {max_err_bf16}");

    let c_fp16 = CudaEngine::test_gemm(0, SLAE_PREC_FP16, m as i32, n as i32, k as i32, &a, &b).unwrap();
    let max_err_fp16 = c_fp16.iter().zip(ref_c.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    eprintln!("cuBLASLt FP16 GEMM max_abs_err={max_err_fp16:.3e}");
    assert!(max_err_fp16 < 0.01, "cuBLASLt FP16 GEMM mismatch: {max_err_fp16}");

    // 2. Full encoder parity: CUDA FP32 and CUDA BF16 vs CPU OpenBLAS FP32 on AFDB PDB
    let wpath = match std::env::var("SLAE_TEST_WEIGHTS") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let pdb_path = match std::env::var("SLAE_TEST_PDB") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let wpath = wpath.as_path();
    let pdb_path = pdb_path.as_path();
    let weights = SlaeWeights::load(wpath).unwrap();
    let st = parse_structure_file(pdb_path, None).unwrap();
    let graph = build_radius_graph(&st.pos, 6.0, DEFAULT_MAX_NUM_NEIGHBORS).unwrap();

    let cpu = CpuEncoder::new(&weights, CpuBackend::Blas, CpuPrecision::Fp32);
    let atoms_cpu = cpu.encode_atoms(&st, &graph);
    let (res_cpu, _) = pool_embeddings(&atoms_cpu, &st.res_atom_ptr, false);

    let mut cuda_fp32 = CudaEngine::new(&weights, 0, SLAE_PREC_FP32).unwrap();
    let atoms_g32 = cuda_fp32.pack_and_encode_batch(&weights, &[(&st, &graph)]).unwrap().pop().unwrap();
    let (res_g32, _) = pool_embeddings(&atoms_g32, &st.res_atom_ptr, false);

    let mut cuda_fp16 = CudaEngine::new(&weights, 0, SLAE_PREC_FP16).unwrap();
    let atoms_gf16 = cuda_fp16.pack_and_encode_batch(&weights, &[(&st, &graph)]).unwrap().pop().unwrap();
    let (res_gf16, _) = pool_embeddings(&atoms_gf16, &st.res_atom_ptr, false);

    let mut cuda_bf16 = CudaEngine::new(&weights, 0, SLAE_PREC_BF16).unwrap();
    let atoms_g16 = cuda_bf16.pack_and_encode_batch(&weights, &[(&st, &graph)]).unwrap().pop().unwrap();
    let (res_g16, _) = pool_embeddings(&atoms_g16, &st.res_atom_ptr, false);

    let check = |name: &str, got: &[f32], min_cos_req: f32| {
        let mut max_err = 0.0f32;
        let mut min_cos = 1.0f32;
        for r in 0..st.n_residues {
            let a = &res_cpu[r * 128..(r + 1) * 128];
            let b = &got[r * 128..(r + 1) * 128];
            let mut dot = 0.0f32;
            let mut na = 0.0f32;
            let mut nb = 0.0f32;
            for j in 0..128 {
                max_err = max_err.max((a[j] - b[j]).abs());
                dot += a[j] * b[j];
                na += a[j] * a[j];
                nb += b[j] * b[j];
            }
            min_cos = min_cos.min(dot / (na.sqrt() * nb.sqrt() + 1e-12));
        }
        eprintln!("{name} vs CPU FP32: max_abs_err={max_err:.3e}, min_cos={min_cos:.7}");
        assert!(min_cos >= min_cos_req, "{name} min_cos {min_cos} < {min_cos_req}");
    };
    check("CUDA FP32", &res_g32, 0.999999);
    check("CUDA FP16", &res_gf16, 0.9999);
    check("CUDA BF16", &res_g16, 0.999);
}

pub mod cuda;
pub mod engine;
pub mod io;
pub mod tables;

#[cfg(test)]
mod tests {
    use super::engine::run_gemme;
    use super::io::{extract_prot_name, Alignment, MutationSpec};
    use super::tables::{aa_to_idx, blosum62_sorted, ReducedAlphabet, GAP_IDX};

    #[test]
    fn test_prot_name_extraction() {
        assert_eq!(extract_prot_name(">BLAT_ECOLX/24-286 "), "BLAT");
        assert_eq!(extract_prot_name(">DYR123|desc"), "DYR123");
    }

    #[test]
    fn test_blosum62_sums_to_one() {
        let (_bgp, bg) = blosum62_sorted();
        let total: f64 = bg.iter().sum();
        assert!((total - 0.9987).abs() < 1e-6, "bg sum = {}", total);
    }

    #[test]
    fn test_small_alignment_single_and_multi_thread_parity() {
        let seqs = ["ACDEF", "ACDEF", "ACDEG", "ACDEW", "GCDEF", "GCDEG", "AC--F"];
        let npos = 5;
        let mut data = Vec::with_capacity(seqs.len() * npos);
        for s in seqs {
            for b in s.bytes() {
                data.push(aa_to_idx(b));
            }
        }
        let wt = data[..npos].to_vec();
        let ali = Alignment {
            prot: "TEST".to_string(),
            n_seqs: seqs.len(),
            npos,
            data,
            wt,
        };
        let trace = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let alph = ReducedAlphabet::lz_bl_7();

        let r1 = run_gemme(&ali, &trace, None, 0.6, &alph, 5.0, 1).unwrap();
        let r4 = run_gemme(&ali, &trace, None, 0.6, &alph, 5.0, 4).unwrap();

        let m1 = r1.norm_pred_combi_mat.as_ref().unwrap();
        let m4 = r4.norm_pred_combi_mat.as_ref().unwrap();
        for (a, b) in m1.iter().zip(m4.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-15, "1t={} vs 4t={}", a, b);
            }
        }

        // Check mutations mode consistency with single-mutant matrix
        let muts = vec![
            MutationSpec {
                raw: "F5G".to_string(),
                positions: vec![4],
                target_aas: vec![aa_to_idx(b'G')],
            },
            MutationSpec {
                raw: "A1G,F5G".to_string(),
                positions: vec![0, 4],
                target_aas: vec![aa_to_idx(b'G'), aa_to_idx(b'G')],
            },
        ];
        let rm = run_gemme(&ali, &trace, Some(&muts), 0.6, &alph, 5.0, 2).unwrap();
        let v_combi = rm.norm_pred_combi_vec.as_ref().unwrap();
        let g = aa_to_idx(b'G') as usize;
        assert!((v_combi[0] - m1[g * npos + 4]).abs() < 1e-12);
        assert!((v_combi[1] - (m1[g * npos + 0] + m1[g * npos + 4])).abs() < 1e-12);
        assert_eq!(aa_to_idx(b'-'), GAP_IDX);
    }

    /// Deterministic random alignment with duplicated rows (exercises min1 == min2 ties).
    fn random_alignment(n_seqs: usize, npos: usize, seed: u64) -> (Alignment, Vec<f64>) {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let mut data = Vec::with_capacity(n_seqs * npos);
        let query: Vec<u8> = (0..npos).map(|_| (next() % 20) as u8).collect();
        data.extend_from_slice(&query);
        for k in 1..n_seqs {
            if k % 7 == 0 {
                let prev = data[(k - 1) * npos..k * npos].to_vec();
                data.extend_from_slice(&prev);
                continue;
            }
            for j in 0..npos {
                let r = next() % 100;
                data.push(if r < 60 { query[j] } else if r < 70 { GAP_IDX } else { (next() % 20) as u8 });
            }
        }
        let trace: Vec<f64> = (0..npos).map(|_| (next() % 1000) as f64 / 97.0).collect();
        let ali = Alignment { prot: "RND".into(), n_seqs, npos, data, wt: query };
        (ali, trace)
    }

    #[test]
    fn test_column_stats_identical_across_simd_levels_and_threads() {
        use super::engine::{column_stats_cpu, trace_squared, CpuSimd};
        for &(n, l) in &[(1usize, 5usize), (2, 70), (300, 129), (5000, 263)] {
            let (ali, trace) = random_alignment(n, l, n as u64 * 31 + l as u64);
            let t2 = trace_squared(&ali, &trace).unwrap();
            let reference = column_stats_cpu(&ali, &t2, 1, CpuSimd::Scalar);
            for simd in [CpuSimd::detect(), CpuSimd::Avx2, CpuSimd::Scalar] {
                if simd != CpuSimd::Scalar && CpuSimd::detect() == CpuSimd::Scalar {
                    continue;
                }
                if simd == CpuSimd::Avx2 && !std::arch::is_x86_feature_detected!("avx2") {
                    continue;
                }
                for threads in [1, 3, 8] {
                    let st = column_stats_cpu(&ali, &t2, threads, simd);
                    assert!(st == reference, "n={n} l={l} {simd:?} t={threads}");
                }
            }
        }
    }

    /// GPU == CPU bit for bit when a CUDA backend is available (`GEMME_FAST_CUDA_DIR` or next to
    /// the test binary); silently skipped otherwise.
    #[test]
    fn test_cuda_column_stats_equal_cpu_when_available() {
        use super::cuda::Gpu;
        use super::engine::{column_stats_cpu, trace_squared, CpuSimd};
        let gpu = match Gpu::load(0) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping CUDA parity test: {e}");
                return;
            }
        };
        for &(n, l) in &[(1usize, 5usize), (2, 70), (300, 129), (20000, 263)] {
            let (ali, trace) = random_alignment(n, l, n as u64 + 3);
            let t2 = trace_squared(&ali, &trace).unwrap();
            let cpu = column_stats_cpu(&ali, &t2, 4, CpuSimd::detect());
            let (g, _) = gpu.column_stats(&ali, &t2).unwrap();
            assert!(g == cpu, "GPU != CPU for n={n} l={l}");
        }
    }
}


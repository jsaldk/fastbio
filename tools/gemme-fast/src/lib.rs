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
        assert!((v_combi[1] - (m1[g * npos] + m1[g * npos + 4])).abs() < 1e-12);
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
            for &q in &query {
                let r = next() % 100;
                data.push(if r < 60 { q } else if r < 70 { GAP_IDX } else { (next() % 20) as u8 });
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_simd_aa_decode_matches_lut_all_256_bytes() {
        use super::io::{decode_ascii_run_avx2, decode_ascii_run_avx512};
        use super::tables::{AA_PARSE_LUT, WS_IDX};

        // 1. All printable ASCII bytes (0x21..=0x7F) packed into 32- and 64-byte runs.
        let mut printable: Vec<u8> = (0x21u8..=0x7Fu8).collect();
        while printable.len() < 128 {
            printable.push(b'A');
        }
        let expected: Vec<u8> = printable
            .iter()
            .map(|&b| {
                let v = AA_PARSE_LUT[b as usize];
                assert_ne!(v, WS_IDX);
                v
            })
            .collect();

        if std::arch::is_x86_feature_detected!("avx2") {
            let mut out = vec![0xEEu8; printable.len()];
            let n = unsafe { decode_ascii_run_avx2(printable.as_ptr(), out.as_mut_ptr(), printable.len()) };
            assert_eq!(n, 128);
            assert_eq!(out, expected);

            // 2. Every byte <= 0x20 or >= 0x80 must stop the AVX2 run before its position.
            for bad_byte in (0x00u8..=0x20u8).chain(0x80u8..=0xFFu8) {
                let mut block = [b'A'; 64];
                let bad_pos = 32 + (bad_byte as usize % 32);
                block[bad_pos] = bad_byte;
                let mut dst = [0xEEu8; 64];
                let decoded = unsafe { decode_ascii_run_avx2(block.as_ptr(), dst.as_mut_ptr(), 64) };
                assert!(
                    decoded <= bad_pos,
                    "byte 0x{bad_byte:02x} at {bad_pos} was not rejected (decoded={decoded})"
                );
                assert!(dst[..decoded].iter().all(|&v| v == 0));
            }
        }

        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            let mut out = vec![0xEEu8; printable.len()];
            let n = unsafe { decode_ascii_run_avx512(printable.as_ptr(), out.as_mut_ptr(), printable.len()) };
            assert_eq!(n, 128);
            assert_eq!(out, expected);

            for bad_byte in (0x00u8..=0x20u8).chain(0x80u8..=0xFFu8) {
                let mut block = [b'A'; 128];
                let bad_pos = 64 + (bad_byte as usize % 64);
                block[bad_pos] = bad_byte;
                let mut dst = [0xEEu8; 128];
                let decoded = unsafe { decode_ascii_run_avx512(block.as_ptr(), dst.as_mut_ptr(), 128) };
                let expected_decoded = bad_pos & !15;
                assert_eq!(
                    decoded, expected_decoded,
                    "byte 0x{bad_byte:02x} at {bad_pos} expected decoded={expected_decoded}, got {decoded}"
                );
                assert!(decoded <= bad_pos);
                assert!(dst[..decoded].iter().all(|&v| v == 0));
            }
        }
    }

    #[test]
    fn test_streaming_matches_buffered_across_formats_and_threads() {
        use super::engine::{column_stats_cpu, trace_squared, CpuSimd};
        use super::io::{open_fasta_query, read_fasta_alignment, stream_fasta_column_stats_cpu};
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!("gemme_stream_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // Case 1: Mixed wrapped CRLF, blank lines, leading whitespace before '>', >512 KiB so
        // parallel pread chunking (>256 KiB) is exercised deterministically.
        let p_multi = dir.join("multi_wrapped.fasta");
        let npos = 137usize;
        let n_seqs = 4500usize; // ~660 KiB
        let (ali_src, trace) = random_alignment(n_seqs, npos, 98765);
        let alphabet_chars = b"ACDEFGHIKLMNPQRSTVWY-";
        {
            let mut f = std::fs::File::create(&p_multi).unwrap();
            writeln!(f, "\r").unwrap();
            for s in 0..n_seqs {
                if s % 11 == 0 {
                    write!(f, "  >SEQ_{s}|desc\r\n").unwrap();
                } else {
                    write!(f, ">SEQ_{s}\n").unwrap();
                }
                let row = &ali_src.data[s * npos..(s + 1) * npos];
                let line: Vec<u8> = row
                    .iter()
                    .enumerate()
                    .map(|(j, &idx)| {
                        let ch = alphabet_chars[idx as usize];
                        if (s + j) % 5 == 0 {
                            ch.to_ascii_lowercase()
                        } else {
                            ch
                        }
                    })
                    .collect();
                if s % 3 == 0 {
                    // 40-col wrapped with CRLF
                    for chunk in line.chunks(40) {
                        f.write_all(chunk).unwrap();
                        f.write_all(b"\r\n").unwrap();
                    }
                } else {
                    f.write_all(&line).unwrap();
                    f.write_all(b"\n").unwrap();
                }
                if s % 17 == 0 {
                    f.write_all(b"   \n").unwrap();
                }
            }
        }

        let buffered = read_fasta_alignment(&p_multi).unwrap();
        assert_eq!(buffered.n_seqs, n_seqs);
        assert_eq!(buffered.npos, npos);
        let t2 = trace_squared(&buffered, &trace).unwrap();
        let ref_stats = column_stats_cpu(&buffered, &t2, 1, CpuSimd::Scalar);

        for simd in [CpuSimd::Scalar, CpuSimd::detect()] {
            for threads in [1usize, 3, 8] {
                let handle = open_fasta_query(&p_multi).unwrap();
                assert_eq!(handle.prot, buffered.prot);
                assert_eq!(handle.wt, buffered.wt);
                let (got_n, got_stats) = stream_fasta_column_stats_cpu(handle, &t2, threads, simd).unwrap();
                assert_eq!(got_n, n_seqs, "threads={threads} simd={simd:?}");
                assert!(got_stats == ref_stats, "streaming != buffered threads={threads} simd={simd:?}");
            }
        }

        // Case 2: Single-sequence alignment (query only, no trailing newline).
        let p_one = dir.join("one.fasta");
        std::fs::write(&p_one, b">ONLY_1\nACDEFGHIK").unwrap();
        let b1 = read_fasta_alignment(&p_one).unwrap();
        let t2_1 = vec![1.0; 9];
        let r1 = column_stats_cpu(&b1, &t2_1, 1, CpuSimd::Scalar);
        let h1 = open_fasta_query(&p_one).unwrap();
        let (n1, s1) = stream_fasta_column_stats_cpu(h1, &t2_1, 4, CpuSimd::detect()).unwrap();
        assert_eq!(n1, 1);
        assert!(s1 == r1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_streaming_error_cases_and_fifo() {
        use super::engine::{column_stats_cpu, CpuSimd};
        use super::io::{open_fasta_query, read_fasta_alignment, stream_fasta_column_stats_cpu};

        let dir = std::env::temp_dir().join(format!("gemme_err_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // Empty file
        let p_empty = dir.join("empty.fa");
        std::fs::write(&p_empty, b"  \n\t\r\n").unwrap();
        assert!(open_fasta_query(&p_empty).is_err());

        // Missing '>'
        let p_bad = dir.join("bad.fa");
        std::fs::write(&p_bad, b"ACDEF\n").unwrap();
        assert!(open_fasta_query(&p_bad).is_err());

        // Query contains gap
        let p_gap = dir.join("qgap.fa");
        std::fs::write(&p_gap, b">Q\nAC-EF\n>S2\nACDEF\n").unwrap();
        assert!(open_fasta_query(&p_gap).is_err());

        // Inconsistent homolog length deep inside a >300 KiB parallel-chunked file
        let p_short = dir.join("short_deep.fa");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&p_short).unwrap();
            let seq = "ACDEFGHIKLMNPQRSTVWY".repeat(5); // 100 aa
            writeln!(f, ">Q\n{seq}").unwrap();
            for k in 1..3200 {
                if k == 2500 {
                    writeln!(f, ">S{k}\n{}", &seq[..95]).unwrap();
                } else {
                    writeln!(f, ">S{k}\n{seq}").unwrap();
                }
            }
        }
        let h_short = open_fasta_query(&p_short).unwrap();
        let t2_100 = vec![1.0; 100];
        assert!(stream_fasta_column_stats_cpu(h_short, &t2_100, 4, CpuSimd::detect()).is_err());

        // Overlong homolog deep inside a >300 KiB parallel-chunked file
        let p_long = dir.join("long_deep.fa");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&p_long).unwrap();
            let seq = "ACDEFGHIKLMNPQRSTVWY".repeat(5);
            writeln!(f, ">Q\n{seq}").unwrap();
            for k in 1..3200 {
                if k == 2100 {
                    writeln!(f, ">S{k}\n{seq}A").unwrap();
                } else {
                    writeln!(f, ">S{k}\n{seq}").unwrap();
                }
            }
        }
        let h_long = open_fasta_query(&p_long).unwrap();
        assert!(stream_fasta_column_stats_cpu(h_long, &t2_100, 4, CpuSimd::detect()).is_err());

        // Premature EOF on a regular file truncated at a complete record boundary beyond 64 KiB
        // must fail closed in single-thread streaming mode (not return partial counts).
        let p_trunc = dir.join("trunc_after_open.fa");
        let trunc_len: u64;
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&p_trunc).unwrap();
            let seq = "ACDEFGHIKLMNPQRSTVWY".repeat(5); // 100 aa
            writeln!(f, ">Q\n{seq}").unwrap();
            let mut cut_at = 0u64;
            for k in 1..1500 {
                writeln!(f, ">S{k}\n{seq}").unwrap();
                if k == 800 {
                    f.flush().unwrap();
                    cut_at = f.metadata().unwrap().len();
                }
            }
            assert!(cut_at > 64 * 1024);
            trunc_len = cut_at;
        }
        let h_trunc = open_fasta_query(&p_trunc).unwrap();
        {
            let f = std::fs::OpenOptions::new().write(true).open(&p_trunc).unwrap();
            f.set_len(trunc_len).unwrap();
        }
        let trunc_err = stream_fasta_column_stats_cpu(h_trunc, &t2_100, 1, CpuSimd::detect())
            .expect_err("truncated regular file must fail closed in single-thread mode");
        assert!(
            trunc_err.contains("unexpected EOF"),
            "expected unexpected EOF error, got: {trunc_err}"
        );

        // Non-seekable Unix FIFO (single-open, no reopen hang/data loss)
        #[cfg(unix)]
        {
            let fifo = dir.join("pipe.fa");
            let status = std::process::Command::new("mkfifo").arg(&fifo).status();
            if status.map(|s| s.success()).unwrap_or(false) {
                let mut payload = String::from(">Q_FIFO\nACDEFGHIKLMNPQRSTVWY\n");
                for k in 1..=200 {
                    payload.push_str(&format!(">S{k}\nACDEFGHIKLMNPQRSTVW{}\n", if k % 2 == 0 { 'Y' } else { 'F' }));
                }
                let p_ref = dir.join("pipe_ref.fa");
                std::fs::write(&p_ref, &payload).unwrap();
                let ref_ali = read_fasta_alignment(&p_ref).unwrap();
                let t2_20 = vec![1.0; 20];
                let ref_st = column_stats_cpu(&ref_ali, &t2_20, 1, CpuSimd::Scalar);

                let fifo_w = fifo.clone();
                let payload_w = payload.clone();
                let writer = std::thread::spawn(move || {
                    std::fs::write(&fifo_w, payload_w.as_bytes()).unwrap();
                });

                let h = open_fasta_query(&fifo).unwrap();
                let (n, st) = stream_fasta_column_stats_cpu(h, &t2_20, 4, CpuSimd::detect()).unwrap();
                writer.join().unwrap();
                assert_eq!(n, ref_ali.n_seqs);
                assert!(st == ref_st);
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}


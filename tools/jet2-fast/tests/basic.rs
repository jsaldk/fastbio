use std::io::Write;
use std::path::PathBuf;

use jet2_fast::jet::{run_jet, write_jet_res, JetConfig};
use jet2_fast::msa::{filter_and_bin, read_msa};
use jet2_fast::rng::Rng;

fn make_temp_fasta(name: &str, content: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("jet2_fast_tests");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(name);
    let mut f = std::fs::File::create(&path).expect("create temp fasta");
    f.write_all(content.as_bytes()).expect("write temp fasta");
    path
}

fn synthetic_msa() -> String {
    // 25-column protein where cols 0..5 are strictly conserved (ACDEF)
    // and cols 5..25 vary systematically to form distinct phylogenetic clades.
    let mut out = String::new();
    let query = "ACDEFGHIKLMNPQRSTVWYACDEF";
    out.push_str(">query/1-25\n");
    out.push_str(query);
    out.push('\n');

    let q_bytes = query.as_bytes();
    let aas = b"ACDEFGHIKLMNPQRSTVWY";
    for i in 0..80usize {
        let mut s = q_bytes.to_vec();
        // Vary between 2 and 16 positions in 5..25 (never touch 0..5!).
        let n_mut = 2 + (i % 15);
        for m in 0..n_mut {
            let pos = 5 + ((i * 7 + m * 3) % 20);
            let new_aa = aas[(i + m * 5) % 20];
            if new_aa != q_bytes[pos] {
                s[pos] = new_aa;
            } else {
                s[pos] = aas[(i + m * 5 + 1) % 20];
            }
        }
        // Add a few gaps in one clade.
        if i % 9 == 0 {
            s[24] = b'-';
        }
        out.push_str(&format!(">seq_{}/1-25\n{}\n", i, std::str::from_utf8(&s).unwrap()));
    }
    out
}

#[test]
fn rng_determinism_and_partial_shuffle() {
    let mut r1 = Rng::for_tree(42, 1, 7);
    let mut r2 = Rng::for_tree(42, 1, 7);
    let mut a: Vec<usize> = (0..100).collect();
    let mut b: Vec<usize> = (0..100).collect();
    r1.partial_shuffle(&mut a, 20);
    r2.partial_shuffle(&mut b, 20);
    assert_eq!(&a[..20], &b[..20]);
    let mut uniq = a[..20].to_vec();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), 20);
}

#[test]
fn a2m_stripping_matches_fasta() {
    let fasta = ">q/1-10\nACDEFGHIKL\n>h1/1-10\nACDEFGHIKM\n>h2/1-10\nACDEYGHIKL\n";
    let a2m = ">q/1-10\nacAC.DEFGHIKL\n>h1/1-10\n..ACDEFggGHIKM\n>h2/1-10\nACDEY..GHIKL\n";
    let pf = make_temp_fasta("strip_f.fasta", fasta);
    let pa = make_temp_fasta("strip_a.a2m", a2m);
    let mf = read_msa(&pf, 100).unwrap();
    let ma = read_msa(&pa, 100).unwrap();
    assert_eq!(mf.aln_len, ma.aln_len);
    assert_eq!(mf.query, ma.query);
    assert_eq!(mf.homologs, ma.homologs);
    assert_eq!(mf.identities, ma.identities);
}

#[test]
fn conserved_positions_highest_and_thread_determinism() {
    let path = make_temp_fasta("synth.fasta", &synthetic_msa());
    let msa = read_msa(&path, 1000).unwrap();
    let bins1 = filter_and_bin(&msa, 20, 98);
    let bins8 = filter_and_bin(&msa, 20, 98);

    let cfg1 = JetConfig {
        n_iter: 2,
        n_seqs: 1000,
        seed: 123,
        threads: 1,
        ..JetConfig::default()
    };
    let cfg8 = JetConfig {
        threads: 8,
        ..cfg1.clone()
    };

    let r1 = run_jet(&msa, bins1, &cfg1).unwrap();
    let r8 = run_jet(&msa, bins8, &cfg8).unwrap();

    // Conserved prefix (0..5) must have trace_max == 1.0 and beat variable positions.
    for j in 0..5 {
        assert!((r1.trace_max[j] - 1.0).abs() < 1e-12, "pos {} trace={}", j, r1.trace_max[j]);
    }
    let avg_var: f64 = r1.trace_max[5..].iter().sum::<f64>() / 20.0;
    assert!(avg_var < 0.99, "variable positions should score below invariant: {}", avg_var);

    // Exact bit-for-bit equality between 1 thread and 8 threads.
    assert_eq!(r1.tr.len(), r8.tr.len());
    for j in 0..r1.tr.len() {
        assert_eq!(r1.tr[j].to_bits(), r8.tr[j].to_bits());
        assert_eq!(r1.freq[j].to_bits(), r8.freq[j].to_bits());
        assert_eq!(r1.trace_max[j].to_bits(), r8.trace_max[j].to_bits());
    }

    // Write output and check header format.
    let out1 = std::env::temp_dir().join("jet2_fast_tests").join("t1_jet.res");
    let out8 = std::env::temp_dir().join("jet2_fast_tests").join("t8_jet.res");
    write_jet_res(&out1, &r1, "A").unwrap();
    write_jet_res(&out8, &r8, "A").unwrap();
    let s1 = std::fs::read_to_string(&out1).unwrap();
    let s8 = std::fs::read_to_string(&out8).unwrap();
    assert_eq!(s1, s8);
    let hdr: Vec<&str> = s1.lines().next().unwrap().split_whitespace().collect();
    assert_eq!(hdr, vec!["AA", "pos", "chain", "pc", "tr", "freq", "trace0", "trace1", "traceMax"]);
}

#[test]
fn explicit_cuda_pairs() {
    let path = make_temp_fasta("cuda-synth.fasta", &synthetic_msa());
    let msa = read_msa(&path, 1000).unwrap();
    let bins = filter_and_bin(&msa, 20, 98);
    for seed in [0, 123, u64::MAX] {
        let cfg = JetConfig {
            threads: 3,
            seed,
            n_iter: 3,
            ..JetConfig::default()
        };
        let res = jet2_fast::jet::run_jet_cuda(&msa, bins.clone(), &cfg);
        #[cfg(not(feature = "cuda"))]
        assert!(matches!(res, Err(e) if e.contains("CUDA pairs unavailable")));
        #[cfg(feature = "cuda")]
        {
            let gpu = res.unwrap();
            let cpu = run_jet(&msa, bins.clone(), &cfg).unwrap();
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&gpu.tr), bits(&cpu.tr));
            assert_eq!(bits(&gpu.freq), bits(&cpu.freq));
            assert_eq!(bits(&gpu.trace_max), bits(&cpu.trace_max));
            assert_eq!(gpu.traces.len(), cpu.traces.len());
            for (a, b) in gpu.traces.iter().zip(&cpu.traces) {
                assert_eq!(bits(a), bits(b));
            }
        }
    }
}

#[test]
fn cli_parity_file_and_warm_repeat() {
    let path = make_temp_fasta("warm-synth.fasta", &synthetic_msa());
    let out = path.with_extension("res");
    let bits = path.with_extension(format!("{}.bits", std::process::id()));
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_jet2-fast"))
        .arg("--ali").arg(&path).arg("-o").arg(&out)
        .arg("--trace-bits").arg(&bits)
        .args(["--benchmark-warm", "3", "-t", "1"])
        .output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{}", stderr);
    assert_eq!(stderr.matches("jet2-fast: warm_scoring_ns=").count(), 3);
    let bytes = std::fs::read(&bits).unwrap();
    std::fs::remove_file(bits).unwrap();
    assert_eq!(&bytes[..8], b"JET2BIT1");
    assert_eq!(&bytes[8..16], &25_u64.to_le_bytes());
    assert_eq!(&bytes[16..24], &2_u64.to_le_bytes());
    assert_eq!(bytes.len(), 24 + 25 * 6 * 8);
    let msa = read_msa(&path, 20_000).unwrap();
    let expected = run_jet(&msa, filter_and_bin(&msa, 20, 98), &JetConfig::default()).unwrap();
    let values = [&expected.pc, &expected.tr, &expected.freq, &expected.trace_max]
        .into_iter().chain(expected.traces.iter()).flatten();
    for (actual, value) in bytes[24..].chunks_exact(8).zip(values) {
        assert_eq!(actual, &value.to_bits().to_le_bytes());
    }
}

#[test]
fn simd_pair_scoring_exact_parity_over_chunk_boundary() {
    use jet2_fast::matrices::{BLOSUM62, GAP_IDX, GONNET};
    use jet2_fast::simd::{score_pairs_batch_i32, transpose_seqs, MatI8, BATCH_STRIDE};

    let m = 51usize;
    let aln_len = 2055usize; // Crosses CHUNK=2000 flush boundary.
    let mut seqs = Vec::with_capacity(m * aln_len);
    let mut state = 0x1234_5678_9abc_def0_u64;
    for _ in 0..(m * aln_len) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = ((state >> 33) % 25) as u8; // Covers 0..=24 including GAP/EXT.
        seqs.push(r);
    }
    let mut seqs_t = Vec::new();
    transpose_seqs(&seqs, m, aln_len, &mut seqs_t);

    for sm in [&BLOSUM62, &GONNET] {
        let mat_i8 = MatI8::from_i32(&sm.scores_i32);
        let mut got_sc = vec![0i32; m * BATCH_STRIDE];
        let mut got_al = vec![0u32; m * BATCH_STRIDE];
        score_pairs_batch_i32(
            &seqs,
            &seqs_t,
            m,
            aln_len,
            (&sm.scores_i32, &mat_i8),
            &mut got_sc,
            &mut got_al,
        );
        for i in 0..m {
            let si = &seqs[i * aln_len..(i + 1) * aln_len];
            for j in (i + 1)..m {
                let sj = &seqs[j * aln_len..(j + 1) * aln_len];
                let mut ref_sc = 0i32;
                let mut ref_al = 0u32;
                for (&a, &b) in si.iter().zip(sj.iter()) {
                    if a < GAP_IDX && b < GAP_IDX {
                        ref_sc += sm.scores_i32[(a as usize) * 24 + (b as usize)];
                        ref_al += 1;
                    }
                }
                assert_eq!(got_sc[i * BATCH_STRIDE + j], ref_sc, "{} pair ({},{})", sm.name, i, j);
                assert_eq!(got_al[i * BATCH_STRIDE + j], ref_al, "{} al ({},{})", sm.name, i, j);
            }
        }
    }
}

use idba_fast::dbg::{count_edges_cpu, run_idba_ud, IdbaConfig};
use idba_fast::cli::DeviceMode;
use idba_fast::kmer::Kmer;
use idba_fast::seqio::{self, ReadLib};
use idba_fast::simd;

#[test]
fn test_simd_encode_and_revcomp_parity() {
    let alphabet = b"ACGTNacgtuRYSWKMBDHV0123456789@#!";
    for &len in &[0usize, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 199, 513] {
        let mut src = Vec::with_capacity(len);
        for i in 0..len {
            src.push(alphabet[(i * 7 + 3) % alphabet.len()]);
        }

        simd::set_mode("scalar").unwrap();
        let enc_s = simd::encode_2bit(&src);
        let rc_s = simd::revcomp_2bit(&enc_s);

        let det = simd::detected_mode();
        if det >= simd::SIMD_AVX2 {
            simd::set_mode("avx2").unwrap();
            let enc_a2 = simd::encode_2bit(&src);
            let rc_a2 = simd::revcomp_2bit(&enc_a2);
            assert_eq!(enc_s, enc_a2, "encode avx2 mismatch at len={}", len);
            assert_eq!(rc_s, rc_a2, "revcomp avx2 mismatch at len={}", len);
        }
        if det >= simd::SIMD_AVX512 {
            simd::set_mode("avx512").unwrap();
            let enc_a5 = simd::encode_2bit(&src);
            let rc_a5 = simd::revcomp_2bit(&enc_a5);
            assert_eq!(enc_s, enc_a5, "encode avx512 mismatch at len={}", len);
            assert_eq!(rc_s, rc_a5, "revcomp avx512 mismatch at len={}", len);
        }
        simd::set_mode("auto").unwrap();
    }
}

#[test]
fn test_kmer_roundtrip_and_edges() {
    for &k in &[11usize, 20, 31, 32, 40, 63, 64, 80, 100] {
        let ek = k + 1;
        let seq: Vec<u8> = (0..ek).map(|i| ((i * 3 + 1) & 3) as u8).collect();
        let km = Kmer::from_2bit_msb_first(&seq).unwrap();
        assert_eq!(km.to_2bit_vec(ek), seq);

        let rc = km.revcomp(ek);
        assert_eq!(rc.revcomp(ek), km);

        let pref = km.edge_prefix();
        let suff = km.edge_suffix(k);
        assert_eq!(pref.to_2bit_vec(k), seq[..k]);
        assert_eq!(suff.to_2bit_vec(k), seq[1..]);

        let mut fwd = Kmer::zero();
        let mut rrc = Kmer::zero();
        for &b in &seq {
            fwd = fwd.push_right_masked(b, ek);
            rrc = rrc.push_left_masked(3 - b, ek);
        }
        assert_eq!(fwd, km);
        assert_eq!(rrc, rc);
    }
}

#[test]
fn test_edge_count_matches_single_and_multi_thread() {
    let mut lib = ReadLib::new();
    let seq = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    for _ in 0..5000 {
        lib.push_ascii(seq);
    }
    for &k in &[20usize, 40, 80] {
        let e1 = count_edges_cpu(&lib, &[], k, 2, 1);
        let e4 = count_edges_cpu(&lib, &[], k, 2, 4);
        assert!(!e1.is_empty());
        assert_eq!(e1, e4, "edge count mismatch at k={}", k);
    }
}

#[test]
fn test_fq2fa_merge_filter_and_assembly_determinism() {
    let base = std::env::temp_dir().join(format!("idba_fast_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // Build a deterministic 2000 bp reference and tile 100 bp reads across it.
    let mut ref_seq = Vec::with_capacity(2000);
    let mut state = 0x123456789ABCDEF0u64;
    for _ in 0..2000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let b = b"ACGT"[((state >> 32) & 3) as usize];
        ref_seq.push(b);
    }

    let r1 = base.join("r1.fq");
    let r2 = base.join("r2.fq");
    let merged = base.join("merged.fa");
    let mut s1 = String::new();
    let mut s2 = String::new();
    let qual = "I".repeat(100);
    for (i, pos) in (0..(ref_seq.len() - 100)).step_by(10).enumerate() {
        let read = std::str::from_utf8(&ref_seq[pos..pos + 100]).unwrap();
        s1.push_str(&format!("@r{}/1\n{}\n+\n{}\n", i, read, qual));
        s2.push_str(&format!("@r{}/2\n{}\n+\n{}\n", i, read, qual));
    }
    // Add one N-read pair to verify --filter drops both mates.
    s1.push_str(&format!("@bad/1\n{}N\n+\n{}\n", &"A".repeat(99), qual));
    s2.push_str(&format!("@bad/2\n{}\n+\n{}\n", &"C".repeat(100), qual));
    std::fs::write(&r1, s1).unwrap();
    std::fs::write(&r2, s2).unwrap();

    seqio::run_fq2fa(
        true,
        false,
        true,
        &[r1.to_string_lossy().into(), r2.to_string_lossy().into()],
        merged.to_str().unwrap(),
    )
    .unwrap();
    let fa_text = std::fs::read_to_string(&merged).unwrap();
    assert!(!fa_text.contains("@bad"), "filter should drop N read pair");

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: merged.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 20,
            maxk: 60,
            step: 20,
            min_count: 2,
            min_support: 1,
            seed_kmer: 30,
            min_contig: 200,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }

    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    assert_eq!(c1, c4, "1t vs 4t assembly must be bit-exact");
    assert!(c1.contains(">contig-60_0"), "expected >contig-60_0 header");
    assert!(out1.join("scaffold.fa").exists(), "expected scaffold.fa");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_fail_closed_cli() {
    let rc = idba_fast::run_cli(&["idba_ud".into(), "--bogus-flag".into()]);
    assert_ne!(rc, 0);
    let rc2 = idba_fast::run_cli(&["idba_ud".into(), "-r".into(), "/nonexistent/file.fa".into()]);
    assert_ne!(rc2, 0);
    let rc3 = idba_fast::run_cli(&[
        "idba_ud".into(),
        "-r".into(),
        "x.fa".into(),
        "--mink".into(),
        "80".into(),
        "--maxk".into(),
        "40".into(),
    ]);
    assert_ne!(rc3, 0);
}

#[test]
fn test_multik_k81_kmer3_and_error_reads_determinism() {
    let base = std::env::temp_dir().join(format!("idba_fast_k81_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let bases = b"ACGT";
    let mut state = 0xDEAD_BEEF_1357_2468u64;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    let mut ref_seq = Vec::with_capacity(4000);
    for _ in 0..4000 {
        ref_seq.push(bases[((next_u64() >> 32) & 3) as usize]);
    }
    let comp = |b: u8| match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'A',
    };

    let fa_path = base.join("pe.fa");
    let mut fa = String::new();
    let read_len = 125usize;
    let ins = 350usize;
    // Generate enough bases (>200k) to exercise the 2-pass SeenFilter + Kmer3 (k=81) path.
    let n_pairs = 1000usize;
    for i in 0..n_pairs {
        let pos = (next_u64() as usize) % (ref_seq.len() - ins);
        let mut r1 = ref_seq[pos..pos + read_len].to_vec();
        let mut r2: Vec<u8> = ref_seq[pos + ins - read_len..pos + ins]
            .iter()
            .rev()
            .map(|&b| comp(b))
            .collect();
        for r in [&mut r1, &mut r2] {
            for b in r.iter_mut() {
                if (next_u64() % 500) == 0 {
                    let cur = match *b {
                        b'A' => 0usize,
                        b'C' => 1,
                        b'G' => 2,
                        _ => 3,
                    };
                    *b = bases[(cur + 1 + ((next_u64() >> 16) as usize % 3)) & 3];
                }
            }
        }
        fa.push_str(&format!(
            ">r{}/1\n{}\n>r{}/2\n{}\n",
            i,
            std::str::from_utf8(&r1).unwrap(),
            i,
            std::str::from_utf8(&r2).unwrap()
        ));
    }
    std::fs::write(&fa_path, fa).unwrap();

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: fa_path.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 21,
            maxk: 81,
            step: 20,
            min_count: 2,
            min_support: 1,
            seed_kmer: 30,
            min_contig: 200,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }

    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    let s1 = std::fs::read_to_string(out1.join("scaffold.fa")).unwrap();
    let s4 = std::fs::read_to_string(out4.join("scaffold.fa")).unwrap();
    assert_eq!(c1, c4, "1t vs 4t k=21..81 contigs must be bit-exact");
    assert_eq!(s1, s4, "1t vs 4t k=21..81 scaffolds must be bit-exact");
    let max_len = c1
        .lines()
        .filter(|l| !l.starts_with('>'))
        .map(|l| l.len())
        .max()
        .unwrap_or(0);
    assert!(
        max_len >= 3800,
        "expected >= 3800 bp contig on 4kb error-PE genome at k=21..81, got {}",
        max_len
    );

    let _ = std::fs::remove_dir_all(&base);
}

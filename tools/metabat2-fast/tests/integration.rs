use metabat2_fast::cli::{parse_args, CliAction, DeviceMode, SimdMode};
use metabat2_fast::graph::build_knn_csr;
use metabat2_fast::gzip::decompress_gzip;
use metabat2_fast::run_pipeline;
use metabat2_fast::simd::resolve_simd;
use metabat2_fast::tnf::{build_canon_lut, clamped_inv_len, extract_tnf_parallel, TNF_DIM};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn synth_genome(len: usize, gc: f64, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut next_f64 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    };
    let bases = [b'A', b'C', b'G', b'T'];
    let mut trans = [[0.25f64; 4]; 16];
    for row in &mut trans {
        let p_gc = (gc + (next_f64() - 0.5) * 0.30).clamp(0.12, 0.88);
        let p_c = p_gc * (0.30 + 0.40 * next_f64());
        let p_g = p_gc - p_c;
        let p_a = (1.0 - p_gc) * (0.30 + 0.40 * next_f64());
        let p_t = 1.0 - p_gc - p_a;
        *row = [p_a, p_c, p_g, p_t];
    }
    let mut seq = Vec::with_capacity(len);
    let mut b0 = (next_f64() * 4.0) as usize % 4;
    let mut b1 = (next_f64() * 4.0) as usize % 4;
    seq.push(bases[b0]);
    seq.push(bases[b1]);
    for _ in 2..len {
        let probs = trans[b0 * 4 + b1];
        let x = next_f64();
        let mut acc = 0.0;
        let mut chosen = 3usize;
        for (b, &prob) in probs.iter().enumerate() {
            acc += prob;
            if x <= acc {
                chosen = b;
                break;
            }
        }
        seq.push(bases[chosen]);
        b0 = b1;
        b1 = chosen;
    }
    seq
}

#[test]
fn test_canon_136_lut() {
    let lut = build_canon_lut();
    let mut seen = [false; TNF_DIM];
    for &id in &lut {
        assert!((id as usize) < TNF_DIM);
        seen[id as usize] = true;
    }
    assert!(seen.iter().all(|&x| x));
    // Verify reverse complement invariance: AAAA (0x00) == TTTT (0xFF), ACGT (0x1B) == ACGT (0x1B)
    assert_eq!(lut[0x00], lut[0xFF]);
    assert_eq!(lut[0x01], lut[0xBF]); // AAAC <-> GTTT
}

#[test]
fn test_cli_fail_closed() {
    let err1 = parse_args(&["metabat2-fast".into()]);
    assert!(err1.is_err());

    let err2 = parse_args(&[
        "metabat2-fast".into(),
        "-i".into(),
        "a.fa".into(),
        "-o".into(),
        "out".into(),
        "-m".into(),
        "1000".into(),
    ]);
    assert!(err2.is_err());

    let err3 = parse_args(&[
        "metabat2-fast".into(),
        "-i".into(),
        "a.fa".into(),
        "-o".into(),
        "out".into(),
        "--minS".into(),
        "120".into(),
    ]);
    assert!(err3.is_err());

    let ok = parse_args(&[
        "metabat2-fast".into(),
        "-i".into(),
        "a.fa".into(),
        "-o".into(),
        "out".into(),
    ]);
    assert!(matches!(ok, Ok(CliAction::Run(cfg)) if cfg.device == DeviceMode::Cpu));
}

#[test]
fn test_simd_scalar_vs_avx2_exact() {
    let g1 = synth_genome(120_000, 0.34, 11);
    let g2 = synth_genome(120_000, 0.66, 22);
    let mut seqs: Vec<&[u8]> = Vec::new();
    for k in 0..20 {
        seqs.push(&g1[k * 5000..(k + 1) * 5000]);
        seqs.push(&g2[k * 5000..(k + 1) * 5000]);
    }
    let n = seqs.len();
    let inv_len: Vec<f32> = seqs.iter().map(|s| clamped_inv_len(s.len())).collect();
    let (tnf_q14, _) = extract_tnf_parallel(&seqs, 2);

    let mut mean = Vec::with_capacity(n * 3);
    let mut var = Vec::with_capacity(n * 3);
    for i in 0..n {
        if i % 2 == 0 {
            mean.extend_from_slice(&[40.0, 5.0, 60.0]);
            var.extend_from_slice(&[60.0, 8.0, 90.0]);
        } else {
            mean.extend_from_slice(&[8.0, 75.0, 12.0]);
            var.extend_from_slice(&[12.0, 110.0, 18.0]);
        }
    }

    let g_scalar = build_knn_csr(
        &tnf_q14, &inv_len, &mean, &var, n, 3, 200, 60.0, 95.0, 0.0, 1.0, 1,
        resolve_simd(SimdMode::Scalar).unwrap(), None,
    )
    .unwrap();

    let g_auto = build_knn_csr(
        &tnf_q14, &inv_len, &mean, &var, n, 3, 200, 60.0, 95.0, 0.0, 1.0, 4,
        resolve_simd(SimdMode::Auto).unwrap(), None,
    )
    .unwrap();

    assert_eq!(g_scalar.row_ptr, g_auto.row_ptr);
    assert_eq!(g_scalar.col_idx, g_auto.col_idx);
    assert_eq!(g_scalar.weight_u32, g_auto.weight_u32);
    assert_eq!(g_scalar.p_tnf_pct.to_bits(), g_auto.p_tnf_pct.to_bits());
}

#[test]
fn test_gzip_roundtrip_via_system_gzip() {
    let payload = b">c1\nACGTACGTACGTACGT\n>c2\nTTTTGGGGCCCCAAAA\n".repeat(200);
    let out = Command::new("gzip")
        .arg("-c")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            child.stdin.as_mut().unwrap().write_all(&payload)?;
            child.wait_with_output()
        });
    if let Ok(res) = out {
        if res.status.success() {
            let dec = decompress_gzip(&res.stdout).unwrap();
            assert_eq!(dec, payload);
        }
    }
}

#[test]
fn test_end_to_end_3_genomes_modes() {
    let scratch = std::env::var("SCRATCH").unwrap_or_else(|_| "/var/tmp".to_string());
    let base = PathBuf::from(format!("{scratch}/mb2_unit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let genomes = [
        ("sp1", 0.34, [55.0f32, 8.0, 4.0, 80.0], 101u64),
        ("sp2", 0.51, [6.0, 65.0, 45.0, 3.0], 202u64),
        ("sp3", 0.69, [25.0, 20.0, 85.0, 35.0], 303u64),
    ];

    let mut fa = String::new();
    let mut depth = String::from("contigName\tcontigLen\ttotalAvgDepth\ts1\ts1-var\ts2\ts2-var\ts3\ts3-var\ts4\ts4-var\n");
    let mut cvext = String::from("contigName\ts1\ts2\ts3\ts4\n");

    let mut cid = 0usize;
    for (name, gc, covs, seed) in genomes {
        let seq = synth_genome(260_000, gc, seed);
        for chunk in seq.chunks(5000) {
            if chunk.len() < 4000 {
                continue;
            }
            cid += 1;
            let cname = format!("{name}_c{cid}");
            fa.push_str(&format!(">{cname}\n{}\n", std::str::from_utf8(chunk).unwrap()));
            let tot: f32 = covs.iter().sum();
            depth.push_str(&format!(
                "{cname}\t{}\t{tot:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\n",
                chunk.len(),
                covs[0], covs[0] * 1.4,
                covs[1], covs[1] * 1.4,
                covs[2], covs[2] * 1.4,
                covs[3], covs[3] * 1.4
            ));
            cvext.push_str(&format!(
                "{cname}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\n",
                covs[0], covs[1], covs[2], covs[3]
            ));
        }
    }

    let fa_path = base.join("contigs.fa");
    let depth_path = base.join("depth.txt");
    let cvext_path = base.join("cvext.txt");
    fs::write(&fa_path, &fa).unwrap();
    fs::write(&depth_path, &depth).unwrap();
    fs::write(&cvext_path, &cvext).unwrap();

    // 1. Standard depth mode
    let out1 = base.join("out_std/bin");
    let CliAction::Run(cfg1) = parse_args(&[
        "metabat2-fast".into(),
        "-i".into(), fa_path.to_string_lossy().into(),
        "-a".into(), depth_path.to_string_lossy().into(),
        "-o".into(), out1.to_string_lossy().into(),
        "--saveCls".into(),
        "--unbinned".into(),
        "--seed".into(), "42".into(),
        "-t".into(), "2".into(),
    ]).unwrap() else { unreachable!() };
    let s1 = run_pipeline(&cfg1).unwrap();
    assert_eq!(s1.num_bins, 3);
    assert!(out1.exists());
    assert!(base.join("out_std/bin.1.fa").exists());

    // 2. cvExt mode
    let out2 = base.join("out_cvext/bin");
    let CliAction::Run(cfg2) = parse_args(&[
        "metabat2-fast".into(),
        "-i".into(), fa_path.to_string_lossy().into(),
        "-a".into(), cvext_path.to_string_lossy().into(),
        "--cvExt".into(),
        "-o".into(), out2.to_string_lossy().into(),
        "-l".into(),
        "--seed".into(), "42".into(),
        "-t".into(), "2".into(),
    ]).unwrap() else { unreachable!() };
    let s2 = run_pipeline(&cfg2).unwrap();
    assert_eq!(s2.num_bins, 3);
    assert!(base.join("out_cvext/bin.1").exists());

    // 3. TNF-only mode (no -a)
    let out3 = base.join("out_tnf/bin");
    let CliAction::Run(cfg3) = parse_args(&[
        "metabat2-fast".into(),
        "-i".into(), fa_path.to_string_lossy().into(),
        "-o".into(), out3.to_string_lossy().into(),
        "--saveCls".into(),
        "--noAdd".into(),
        "--seed".into(), "42".into(),
        "-t".into(), "2".into(),
    ]).unwrap() else { unreachable!() };
    let s3 = run_pipeline(&cfg3).unwrap();
    assert_eq!(s3.num_bins, 3);

    let _ = fs::remove_dir_all(&base);
}

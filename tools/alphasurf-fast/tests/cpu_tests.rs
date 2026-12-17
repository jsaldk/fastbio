use alphasurf_fast::cpu_engine::{
    compute_spectral_basis_cpu, pool_protein_embeddings, pool_residue_embeddings, CpuEngine,
    CpuPrecision,
};
use alphasurf_fast::output::{
    f32_to_bf16_bits, seq_hash64, write_alphasurf_npz, write_mmap_codes, OutDtype,
};
use alphasurf_fast::pdb::{load_structure, LoadOptions, DEFAULT_PROBE_RADIUS};
use alphasurf_fast::quantize::quantize_residues;
use alphasurf_fast::rt::regular_triangulation;
use alphasurf_fast::surface::build_surface;
use alphasurf_fast::weights::{AlphaSurfWeights, Codebook};
use alphasurf_fast::{AlphaSurfEngine, DeviceMode, EncodeConfig, PrecisionMode};
use std::path::{Path, PathBuf};

#[test]
fn test_rt_engulfed_ball_and_duplicates() {
    // Regular tetrahedron vertices + one engulfed interior ball + one exact duplicate with larger radius
    let coords: Vec<f64> = vec![
        0.0, 0.0, 0.0, // 0
        4.0, 0.0, 0.0, // 1
        0.0, 4.0, 0.0, // 2
        0.0, 0.0, 4.0, // 3
        1.0, 1.0, 1.0, // 4: small ball engulfed by huge ball at 0
        0.0, 0.0, 0.0, // 5: exact duplicate of 0 with LARGER radius (should replace 0!)
    ];
    let radii = vec![1.0, 4.5, 4.5, 4.5, 0.1, 4.5];
    let rt = regular_triangulation(&coords, &radii).expect("rt should succeed");
    assert!(!rt.tetrahedra.is_empty());
    // Vertex 0 must be dropped in favor of larger duplicate vertex 5; vertex 4 must be engulfed
    for tet in &rt.tetrahedra {
        for &v in tet {
            assert_ne!(v, 0, "smaller duplicate vertex 0 should not appear");
            assert_ne!(v, 4, "engulfed vertex 4 should not appear");
        }
    }
    let has_5 = rt.tetrahedra.iter().any(|t| t.contains(&5));
    assert!(has_5, "larger duplicate vertex 5 must appear");
}

#[test]
fn test_rt_cospherical_cube_deterministic() {
    // 8 vertices of a cube (maximally cospherical — tests exact SoS tie-breaking!)
    let mut coords = Vec::new();
    for x in [0.0, 2.0] {
        for y in [0.0, 2.0] {
            for z in [0.0, 2.0] {
                coords.extend_from_slice(&[x, y, z]);
            }
        }
    }
    let radii = vec![1.5; 8];
    let rt1 = regular_triangulation(&coords, &radii).expect("cube rt1");
    let rt2 = regular_triangulation(&coords, &radii).expect("cube rt2");
    assert_eq!(rt1.tetrahedra, rt2.tetrahedra, "SoS must be deterministic");
    // Volume of unit-scaled 2x2x2 cube = 8; sum of tet volumes must equal 8.0
    let mut vol = 0.0f64;
    for t in &rt1.tetrahedra {
        let p = |i: i32| {
            let o = 3 * i as usize;
            [coords[o], coords[o + 1], coords[o + 2]]
        };
        let a = p(t[0]);
        let b = p(t[1]);
        let c = p(t[2]);
        let d = p(t[3]);
        let sub = |u: [f64; 3], v: [f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
        let rb = sub(b, a);
        let rc = sub(c, a);
        let rd = sub(d, a);
        let det = rb[0] * (rc[1] * rd[2] - rc[2] * rd[1])
            - rb[1] * (rc[0] * rd[2] - rc[2] * rd[0])
            + rb[2] * (rc[0] * rd[1] - rc[1] * rd[0]);
        vol += det.abs() / 6.0;
    }
    assert!((vol - 8.0).abs() < 1e-10, "cube tet volume sum {vol} != 8.0");
}

#[test]
fn test_afdb_surface_spectral_and_encoder_parity_smoke() {
    let pdb = match std::env::var("ALPHASURF_TEST_PDB") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let pdb = pdb.as_path();
    if !pdb.exists() {
        return;
    }
    let atoms = load_structure(pdb, LoadOptions::default()).expect("load AFDB pdb");
    assert_eq!(atoms.n_atoms(), 1118);
    assert_eq!(atoms.n_residues(), 154);

    let surf = build_surface(&atoms, 0.0, DEFAULT_PROBE_RADIUS).expect("build surface");
    assert_eq!(surf.n_vertices, 674);
    assert_eq!(surf.n_faces, 1420);
    assert_eq!(surf.features_17.len(), surf.n_vertices * 17);
    assert!(surf.features_17.iter().all(|v| v.is_finite()));

    let basis = compute_spectral_basis_cpu(&surf, 64).expect("spectral basis");
    assert_eq!(basis.k, 64);
    assert!(basis.eigenvalues[0] >= 0.0 && basis.eigenvalues[0] < 1e-6);
    for j in 1..64 {
        assert!(basis.eigenvalues[j] >= basis.eigenvalues[j - 1] - 1e-7);
    }
    // Check M-orthonormality of eigenvectors: Phi^T M Phi == I
    let mut max_orth_err = 0.0f64;
    for a in 0..8 {
        for b in 0..8 {
            let mut dot = 0.0f64;
            for i in 0..surf.n_vertices {
                dot += (basis.eigenvectors[i * 64 + a] as f64)
                    * (basis.eigenvectors[i * 64 + b] as f64)
                    * surf.mass[i];
            }
            let target = if a == b { 1.0 } else { 0.0 };
            max_orth_err = max_orth_err.max((dot - target).abs());
        }
    }
    assert!(
        max_orth_err < 1e-5,
        "M-orthonormality error too large: {max_orth_err}"
    );

    let wpath = AlphaSurfWeights::resolve_default_path(None).expect("default weights");
    let weights = AlphaSurfWeights::load(&wpath).expect("load weights");
    let cpu = CpuEngine::new(weights, CpuPrecision::Fp32);
    let vemb = cpu.encode_surface(&surf, &basis).expect("encode surface");
    assert_eq!(vemb.len(), surf.n_vertices * 512);
    assert!(vemb.iter().all(|v| v.is_finite()));

    let pooled = pool_protein_embeddings(&vemb, 512);
    assert_eq!(pooled.len(), 2048);
    assert!(pooled.iter().all(|v| v.is_finite()));

    let (res_emb, res_area, res_cnt) = pool_residue_embeddings(
        &vemb,
        &surf.vertex_area,
        &surf.vertex_residue,
        atoms.n_residues(),
        512,
    );
    assert_eq!(res_emb.len(), atoms.n_residues() * 512);
    assert!(res_area.iter().sum::<f32>() > 100.0);

    if let Some(cb_path) = Codebook::resolve_default_code64() {
        let cb = Codebook::load(&cb_path).expect("load code64");
        let codes = quantize_residues(&res_emb, &res_cnt, &atoms.residue_plddt, &cb, None, true);
        assert_eq!(codes.len(), atoms.n_residues());
        let valid = codes.iter().filter(|&&c| c >= 0 && c < 64).count();
        assert!(valid > 100, "expected most residues to receive valid codes 0..63, got {valid}");
    }
}

#[test]
fn test_pdb_mmcif_gz_format_parity_and_outputs() {
    let dir = match std::env::var("ALPHASURF_TEST_FORMATS_DIR") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    let p_pdb = dir.join("1fbl.pdb");
    let p_gz = dir.join("1fbl.pdb.gz");
    let p_cif = dir.join("1fbl.cif");
    let p_cif_gz = dir.join("1fbl.cif.gz");
    if !p_pdb.exists() || !p_cif_gz.exists() {
        return;
    }
    let a1 = load_structure(&p_pdb, LoadOptions::default()).expect("1fbl.pdb");
    let a2 = load_structure(&p_gz, LoadOptions::default()).expect("1fbl.pdb.gz");
    let a3 = load_structure(&p_cif, LoadOptions::default()).expect("1fbl.cif");
    let a4 = load_structure(&p_cif_gz, LoadOptions::default()).expect("1fbl.cif.gz");
    assert_eq!(a1.n_atoms(), a2.n_atoms());
    assert_eq!(a1.n_atoms(), a3.n_atoms());
    assert_eq!(a3.n_atoms(), a4.n_atoms());
    assert_eq!(a1.coords, a2.coords);
    assert_eq!(a3.coords, a4.coords);

    // Verify BF16 conversion + seq_hash64 + NPZ + Mmap writers
    assert_eq!(f32_to_bf16_bits(1.0f32), 0x3f80);
    assert_ne!(seq_hash64(&a1.sequence), 0);

    let engine = AlphaSurfEngine::new(None, DeviceMode::Cpu, PrecisionMode::Fp32, 0).expect("cpu engine");
    let cb = Codebook::resolve_default_code64().and_then(|p| Codebook::load(&p).ok());
    let cfg = EncodeConfig {
        need_vertex: false,
        need_residue: true,
        need_codes: cb.is_some(),
        ..Default::default()
    };
    let (res, errs) = engine
        .encode_paths(&[PathBuf::from(&p_pdb)], cb.as_ref(), &cfg)
        .expect("encode");
    assert!(errs.is_empty());
    assert_eq!(res.len(), 1);

    let tmp = PathBuf::from("/var/tmp/alphasurf-fast/test_out");
    let _ = std::fs::remove_dir_all(&tmp);
    write_alphasurf_npz(&tmp.join("out.npz"), &res, OutDtype::Bf16, None).expect("write npz");
    assert!(tmp.join("out.npz").exists());
    if cb.is_some() {
        write_mmap_codes(&tmp.join("mmap"), &res, 64).expect("write mmap");
        assert!(tmp.join("mmap/keys.npy").exists());
        assert!(tmp.join("mmap/offs.npy").exists());
        assert!(tmp.join("mmap/vals.npy").exists());
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

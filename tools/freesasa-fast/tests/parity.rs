use freesasa_fast::backend::{ComputeBackend, SimdIsa};
use freesasa_fast::classifier::{classify_atom, AtomClass, ClassifierKind};
use freesasa_fast::output::{format_result, OutputFormat};
use freesasa_fast::pdb::{parse_pdb_bytes, ParseOptions, Structure};
use freesasa_fast::sasa::{calc_coords, calc_structure, Algorithm, Parameters};
use std::f64::consts::PI;

#[test]
fn isolated_sphere_exact_lr_and_sr() {
    let r = 1.7_f64;
    let probe = 1.4_f64;
    let expected = 4.0 * PI * (r + probe) * (r + probe);

    for alg in [Algorithm::LeeRichards, Algorithm::ShrakeRupley] {
        let params = Parameters {
            algorithm: alg,
            probe_radius: probe,
            n_slices: 20,
            n_points: 100,
            n_threads: 1,
            backend: ComputeBackend::default(),
        };
        let areas = calc_coords(&[0.0], &[0.0], &[0.0], &[r], &params);
        assert_eq!(areas.len(), 1);
        assert!(
            (areas[0] - expected).abs() < 1e-12,
            "{:?}: got {}, expected {}",
            alg,
            areas[0],
            expected
        );
    }
}

#[test]
fn buried_atom_and_zero_radius() {
    let x = [0.0, 0.2, 50.0];
    let y = [0.0, 0.0, 0.0];
    let z = [0.0, 0.0, 0.0];
    let radii = [3.0, 0.5, 0.0]; // atom 1 is fully inside atom 0; atom 2 has radius 0

    for alg in [Algorithm::LeeRichards, Algorithm::ShrakeRupley] {
        let params = Parameters {
            algorithm: alg,
            probe_radius: 1.4,
            n_slices: 20,
            n_points: 100,
            n_threads: 1,
            backend: ComputeBackend::default(),
        };
        let areas = calc_coords(&x, &y, &z, &radii, &params);
        let expected0 = 4.0 * PI * (3.0 + 1.4_f64).powi(2);
        assert!((areas[0] - expected0).abs() < 1e-12);
        assert_eq!(areas[1], 0.0);
        assert_eq!(areas[2], 0.0);
    }
}

#[test]
fn simd_matches_scalar_on_dense_cluster() {
    // Deterministic 150-atom synthetic protein-like globular cluster
    let n = 150;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_f = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for i in 0..n {
        x.push(next_f() * 14.0);
        y.push(next_f() * 14.0);
        z.push(next_f() * 14.0);
        r.push(1.4 + 0.5 * ((i % 4) as f64) / 3.0);
    }

    for alg in [Algorithm::LeeRichards, Algorithm::ShrakeRupley] {
        let p_scalar = Parameters {
            algorithm: alg,
            probe_radius: 1.4,
            n_slices: 20,
            n_points: 100,
            n_threads: 1,
            backend: ComputeBackend::CpuSimd(SimdIsa::Scalar),
        };
        let p_auto = Parameters {
            backend: ComputeBackend::CpuSimd(SimdIsa::Auto),
            ..p_scalar
        };
        let p_mt = Parameters {
            n_threads: 4,
            ..p_auto
        };

        let a_scalar = calc_coords(&x, &y, &z, &r, &p_scalar);
        let a_auto = calc_coords(&x, &y, &z, &r, &p_auto);
        let a_mt = calc_coords(&x, &y, &z, &r, &p_mt);

        let tol = match alg {
            Algorithm::LeeRichards => 1e-4,
            Algorithm::ShrakeRupley => 1e-12,
        };
        for i in 0..n {
            let diff_isa = (a_scalar[i] - a_auto[i]).abs();
            assert!(
                diff_isa < tol,
                "{:?} atom {}: scalar={} auto={} diff={}",
                alg,
                i,
                a_scalar[i],
                a_auto[i],
                diff_isa
            );
            assert_eq!(
                a_auto[i].to_bits(),
                a_mt[i].to_bits(),
                "{:?} atom {}: multi-thread differed from 1-thread",
                alg,
                i
            );
        }
    }
}

#[test]
fn pdb_parsing_altloc_hydrogen_hetatm_models_and_formats() {
    let pdb = b"\
MODEL        1
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA AALA A   1       1.458   0.000   0.000  0.50  0.00           C
ATOM      3  CA BALA A   1       1.558   0.000   0.000  0.50  0.00           C
ATOM      4  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      5  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      6  CB  ALA A   1       1.986  -0.760  -1.210  1.00  0.00           C
ATOM      7  H   ALA A   1      -0.400   0.900   0.000  1.00  0.00           H
HETATM    8  O   HOH A 101      10.000   0.000   0.000  1.00  0.00           O
ENDMDL
MODEL        2
ATOM      9  N   GLY B   1      20.000   0.000   0.000  1.00  0.00           N
ENDMDL
";

    let default_sts = parse_pdb_bytes(pdb, "test.pdb", &ParseOptions::default()).unwrap();
    assert_eq!(default_sts.len(), 1);
    assert_eq!(default_sts[0].n_atoms(), 5); // altloc B, H, HETATM, model 2 skipped

    let het_opts = ParseOptions {
        hetatm: true,
        hydrogen: true,
        join_models: true,
        ..ParseOptions::default()
    };
    let joined = parse_pdb_bytes(pdb, "test.pdb", &het_opts).unwrap();
    assert_eq!(joined.len(), 1);
    assert_eq!(joined[0].n_atoms(), 8);

    let params = Parameters::default();
    let res = calc_structure(&default_sts[0], &params, ClassifierKind::ProtOr);
    assert!(res.total > 100.0);
    assert!(res.classes.polar > 0.0 && res.classes.apolar > 0.0);

    for fmt in [
        OutputFormat::Log,
        OutputFormat::Res,
        OutputFormat::Seq,
        OutputFormat::Pdb,
        OutputFormat::Rsa,
        OutputFormat::Json,
        OutputFormat::Tsv,
    ] {
        let txt = format_result(fmt, &default_sts[0], &res, &params, ClassifierKind::ProtOr, true);
        assert!(!txt.is_empty(), "empty output for {:?}", fmt);
    }
}

#[test]
fn classifiers_match_standard_tables() {
    let p_cys = classify_atom(ClassifierKind::ProtOr, "CYS", "SG", "S");
    assert_eq!(p_cys.radius, 1.77);
    assert_eq!(p_cys.class, AtomClass::Polar);

    let n_cys = classify_atom(ClassifierKind::Naccess, "CYS", "SG", "S");
    assert_eq!(n_cys.radius, 1.85);
    assert_eq!(n_cys.class, AtomClass::Apolar);

    let o_c = classify_atom(ClassifierKind::Oons, "ALA", "C", "C");
    assert_eq!(o_c.radius, 1.55);
    assert_eq!(o_c.class, AtomClass::Polar);

    let zn = classify_atom(ClassifierKind::ProtOr, "ZN", "ZN", "ZN");
    assert!(!zn.known);
    assert_eq!(zn.radius, 1.39);
}

#[test]
fn c_abi_calc_coord_matches_rust() {
    let xyz = [0.0_f64, 0.0, 0.0, 3.0, 0.0, 0.0];
    let rad = [1.7_f64, 1.7];
    let mut areas = [0.0_f64; 2];
    let mut total = 0.0_f64;
    let rc = unsafe {
        freesasa_fast::freesasa_fast_calc_coord(
            2,
            xyz.as_ptr(),
            rad.as_ptr(),
            0,
            1.4,
            20,
            1,
            areas.as_mut_ptr(),
            &mut total,
        )
    };
    assert_eq!(rc, 0);
    let st = Structure::from_coords(&[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], &rad);
    let res = calc_structure(&st, &Parameters::default(), ClassifierKind::ProtOr);
    assert!((total - res.total).abs() < 1e-12);
    assert!((areas[0] - res.atom_areas[0]).abs() < 1e-12);
}

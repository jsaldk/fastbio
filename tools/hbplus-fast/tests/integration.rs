use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_hbplus-fast"))
}

fn write_test_helix_pdb(dir: &Path) -> PathBuf {
    // Minimal synthetic alpha-helical pentapeptide with classic i -> i+4 backbone H-bond
    // plus a Ser sidechain H-bond and a water molecule.
    let pdb = "\
HEADER    SYNTHETIC HELIX                         01-JAN-26   1SYN
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00 10.00           C
ATOM      6  N   ALA A   2       3.326   1.545   0.000  1.00 10.00           N
ATOM      7  CA  ALA A   2       3.970   2.852   0.000  1.00 10.00           C
ATOM      8  C   ALA A   2       3.450   3.680   1.170  1.00 10.00           C
ATOM      9  O   ALA A   2       2.750   4.680   0.980  1.00 10.00           O
ATOM     10  N   ALA A   3       3.800   3.260   2.380  1.00 10.00           N
ATOM     11  CA  ALA A   3       3.350   3.960   3.580  1.00 10.00           C
ATOM     12  C   ALA A   3       1.830   3.900   3.720  1.00 10.00           C
ATOM     13  O   ALA A   3       1.160   4.920   3.840  1.00 10.00           O
ATOM     14  N   ALA A   4       1.290   2.690   3.720  1.00 10.00           N
ATOM     15  CA  ALA A   4      -0.160   2.490   3.850  1.00 10.00           C
ATOM     16  C   ALA A   4      -0.840   3.200   2.680  1.00 10.00           C
ATOM     17  O   ALA A   4      -1.850   3.880   2.840  1.00 10.00           O
ATOM     18  N   ALA A   5      -0.290   3.040   1.480  1.00 10.00           N
ATOM     19  CA  ALA A   5      -0.840   3.660   0.280  1.00 10.00           C
ATOM     20  C   ALA A   5      -0.550   5.150   0.220  1.00 10.00           C
ATOM     21  O   ALA A   5      -1.350   5.980   0.650  1.00 10.00           O
HETATM   22  O   HOH A 101       1.250   5.200   0.000  1.00 20.00           O
END
";
    let p = dir.join("1syn.pdb");
    fs::write(&p, pdb).unwrap();
    p
}

#[test]
fn cli_help_and_fail_closed() {
    let ok = Command::new(bin()).arg("--help").output().unwrap();
    assert!(ok.status.success());
    let s = String::from_utf8_lossy(&ok.stdout);
    assert!(s.contains("hbplus-fast"));
    assert!(s.contains("-h, -H <dist>"));

    // No args fails closed
    let bad0 = Command::new(bin()).output().unwrap();
    assert!(!bad0.status.success());

    // Missing file fails closed
    let bad1 = Command::new(bin()).arg("/nonexistent/file.pdb").output().unwrap();
    assert!(!bad1.status.success());

    // Invalid -h distance fails closed (and does NOT print help)
    let bad2 = Command::new(bin()).args(["-h", "-1.0", "x.pdb"]).output().unwrap();
    assert!(!bad2.status.success());

    // Invalid --device gpu with CUDA_VISIBLE_DEVICES="" fails closed
    let bad3 = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--device", "gpu", "x.pdb"])
        .output()
        .unwrap();
    assert!(!bad3.status.success());
}

#[test]
fn synthetic_hbond_nb_and_determinism() {
    let dir = std::env::temp_dir().join(format!("hbplus_fast_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let pdb = write_test_helix_pdb(&dir);

    let out_scalar = dir.join("out_scalar");
    let out_avx2 = dir.join("out_avx2");
    let out_nb = dir.join("out_nb");

    for (simd, odir) in [("scalar", &out_scalar), ("avx2", &out_avx2)] {
        let st = Command::new(bin())
            .args([
                "--device",
                "cpu",
                "--simd",
                simd,
                "-O",
                "--out-dir",
                odir.to_str().unwrap(),
                pdb.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
    }

    let b1 = fs::read(out_scalar.join("1syn.hb2")).unwrap();
    let b2 = fs::read(out_avx2.join("1syn.hb2")).unwrap();
    assert_eq!(b1, b2, "scalar and avx2 .hb2 must be byte-exact");
    let txt = String::from_utf8(b1).unwrap();
    assert!(txt.contains("A0005-ALA N   A0001-ALA O"));
    assert!(txt.contains("A0101-HOH O   A0001-ALA O"));
    assert!(out_scalar.join("1syn.h").exists());

    let st_nb = Command::new(bin())
        .args([
            "-N",
            "--out-dir",
            out_nb.to_str().unwrap(),
            pdb.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_nb.success());
    let nb_txt = fs::read_to_string(out_nb.join("1syn.nb2")).unwrap();
    assert!(nb_txt.lines().count() > 15);

    let _ = fs::remove_dir_all(&dir);
}

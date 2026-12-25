use std::process::Command;

use propka_fast::math::{decode_hybrid36, rotate_vector_around_axis, Vec3};
use propka_fast::params::Parameters;
use propka_fast::profile::get_pi;
use propka_fast::{parse_titrate_only, run_pdb_str, run_structure_str, Options};

const MINI_PEPTIDE_PDB: &str = "\
ATOM      1  N   ASP A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ASP A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ASP A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ASP A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ASP A   1       1.986  -0.760  -1.217  1.00 10.00           C
ATOM      6  CG  ASP A   1       3.500  -0.760  -1.217  1.00 10.00           C
ATOM      7  OD1 ASP A   1       4.100   0.330  -1.217  1.00 10.00           O
ATOM      8  OD2 ASP A   1       4.100  -1.850  -1.217  1.00 10.00           O
ATOM      9  N   LYS A   2       3.330   1.550   0.000  1.00 10.00           N
ATOM     10  CA  LYS A   2       3.980   2.850   0.000  1.00 10.00           C
ATOM     11  C   LYS A   2       5.490   2.700   0.000  1.00 10.00           C
ATOM     12  O   LYS A   2       6.050   1.610   0.000  1.00 10.00           O
ATOM     13  CB  LYS A   2       3.550   3.680  -1.210  1.00 10.00           C
ATOM     14  CG  LYS A   2       4.120   3.150  -2.510  1.00 10.00           C
ATOM     15  CD  LYS A   2       3.700   1.710  -2.750  1.00 10.00           C
ATOM     16  CE  LYS A   2       4.250   1.150  -4.050  1.00 10.00           C
ATOM     17  NZ  LYS A   2       3.950  -0.300  -4.100  1.00 10.00           N
ATOM     18  N   CYS A   3       6.150   3.850   0.000  1.00 10.00           N
ATOM     19  CA  CYS A   3       7.600   3.850   0.000  1.00 10.00           C
ATOM     20  C   CYS A   3       8.150   5.270   0.000  1.00 10.00           C
ATOM     21  O   CYS A   3       7.400   6.250   0.000  1.00 10.00           O
ATOM     22  CB  CYS A   3       8.150   3.100   1.220  1.00 10.00           C
ATOM     23  SG  CYS A   3       9.950   3.100   1.220  1.00 10.00           S
ATOM     24  N   CYS A   4       9.470   5.350   0.000  1.00 10.00           N
ATOM     25  CA  CYS A   4      10.150   6.640   0.000  1.00 10.00           C
ATOM     26  C   CYS A   4      11.660   6.450   0.000  1.00 10.00           C
ATOM     27  O   CYS A   4      12.200   5.350   0.000  1.00 10.00           O
ATOM     28  OXT CYS A   4      12.300   7.520   0.000  1.00 10.00           O
ATOM     29  CB  CYS A   4       9.800   5.100   1.220  1.00 10.00           C
ATOM     30  SG  CYS A   4      10.100   3.300   3.220  1.00 10.00           S
TER
HETATM   31 ZN    ZN A  10       6.000  -1.000  -1.200  1.00 10.00          ZN
HETATM   32  O   HOH A  20       0.000   5.000   5.000  1.00 10.00           O
END
";

const MINI_PEPTIDE_CIF: &str = "\
data_mini
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ASP A 1 ? 0.000 0.000 0.000 1
ATOM 2 C CA . ASP A 1 ? 1.458 0.000 0.000 1
ATOM 3 C C . ASP A 1 ? 2.009 1.420 0.000 1
ATOM 4 O O . ASP A 1 ? 1.251 2.390 0.000 1
ATOM 5 C CB . ASP A 1 ? 1.986 -0.760 -1.217 1
ATOM 6 C CG . ASP A 1 ? 3.500 -0.760 -1.217 1
ATOM 7 O OD1 . ASP A 1 ? 4.100 0.330 -1.217 1
ATOM 8 O OD2 . ASP A 1 ? 4.100 -1.850 -1.217 1
ATOM 9 N N . LYS A 2 ? 3.330 1.550 0.000 1
ATOM 10 C CA . LYS A 2 ? 3.980 2.850 0.000 1
ATOM 11 C C . LYS A 2 ? 5.490 2.700 0.000 1
ATOM 12 O O . LYS A 2 ? 6.050 1.610 0.000 1
ATOM 13 C CB . LYS A 2 ? 3.550 3.680 -1.210 1
ATOM 14 C CG . LYS A 2 ? 4.120 3.150 -2.510 1
ATOM 15 C CD . LYS A 2 ? 3.700 1.710 -2.750 1
ATOM 16 C CE . LYS A 2 ? 4.250 1.150 -4.050 1
ATOM 17 N NZ . LYS A 2 ? 3.950 -0.300 -4.100 1
ATOM 18 N N . CYS A 3 ? 6.150 3.850 0.000 1
ATOM 19 C CA . CYS A 3 ? 7.600 3.850 0.000 1
ATOM 20 C C . CYS A 3 ? 8.150 5.270 0.000 1
ATOM 21 O O . CYS A 3 ? 7.400 6.250 0.000 1
ATOM 22 C CB . CYS A 3 ? 8.150 3.100 1.220 1
ATOM 23 S SG . CYS A 3 ? 9.950 3.100 1.220 1
ATOM 24 N N . CYS A 4 ? 9.470 5.350 0.000 1
ATOM 25 C CA . CYS A 4 ? 10.150 6.640 0.000 1
ATOM 26 C C . CYS A 4 ? 11.660 6.450 0.000 1
ATOM 27 O O . CYS A 4 ? 12.200 5.350 0.000 1
ATOM 28 O OXT . CYS A 4 ? 12.300 7.520 0.000 1
ATOM 29 C CB . CYS A 4 ? 9.800 5.100 1.220 1
ATOM 30 S SG . CYS A 4 ? 10.100 3.300 3.220 1
HETATM 31 ZN ZN . ZN A 10 ? 6.000 -1.000 -1.200 1
HETATM 32 O O . HOH A 20 ? 0.000 5.000 5.000 1
";

const ALTLOC_PDB: &str = "\
ATOM      1  N   ASP A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ASP A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ASP A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ASP A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ASP A   1       1.986  -0.760  -1.217  1.00 10.00           C
ATOM      6  CG AASP A   1       3.500  -0.760  -1.217  0.50 10.00           C
ATOM      7  OD1AASP A   1       4.100   0.330  -1.217  0.50 10.00           O
ATOM      8  OD2AASP A   1       4.100  -1.850  -1.217  0.50 10.00           O
ATOM      9  CG BASP A   1       3.500  -0.760  -2.217  0.50 10.00           C
ATOM     10  OD1BASP A   1       4.100   0.330  -2.217  0.50 10.00           O
ATOM     11  OD2BASP A   1       4.100  -1.850  -2.217  0.50 10.00           O
ATOM     12  OXT ASP A   1       3.250   1.500   0.000  1.00 10.00           O
END
";

#[test]
fn hybrid36_roundtrip_and_errors() {
    assert_eq!(decode_hybrid36("  123").unwrap(), 123);
    assert_eq!(decode_hybrid36("99999").unwrap(), 99999);
    assert_eq!(decode_hybrid36("A0000").unwrap(), 100000);
    assert_eq!(decode_hybrid36("A0001").unwrap(), 100001);
    assert_eq!(decode_hybrid36("a0000").unwrap(), 43770016);
    assert_eq!(decode_hybrid36("-42").unwrap(), -42);
    assert!(decode_hybrid36("").is_err());
    assert!(decode_hybrid36("Aa000").is_err());
}

#[test]
fn vector_rotation_handles_axes_and_collinear_input() {
    let v = Vec3::new(1.0, 0.0, 0.0);
    let r = rotate_vector_around_axis(std::f64::consts::FRAC_PI_2, Vec3::new(0.0, 0.0, 1.0), v);
    assert!((r.x).abs() < 1e-12);
    assert!((r.y - 1.0).abs() < 1e-12);
    assert!((r.z).abs() < 1e-12);

    // Zero axis must not produce NaN.
    let zero = rotate_vector_around_axis(1.0, Vec3::new(0.0, 0.0, 0.0), v);
    assert!(zero.x.is_finite() && zero.y.is_finite() && zero.z.is_finite());
}

#[test]
fn mini_peptide_disulfide_ion_and_cif_parity() {
    let params = Parameters::default_propka35();
    let opts = Options::default();
    let res_pdb = run_pdb_str(MINI_PEPTIDE_PDB, "mini", &params, &opts).unwrap();
    let res_cif = run_structure_str(MINI_PEPTIDE_CIF, "mini", true, &params, &opts).unwrap();

    // Disulfide CYS 3 and CYS 4 must both report 99.99.
    let cys3 = res_pdb
        .average
        .groups
        .iter()
        .find(|g| g.label.as_str() == "CYS   3 A")
        .expect("CYS 3 A present");
    let cys4 = res_pdb
        .average
        .groups
        .iter()
        .find(|g| g.label.as_str() == "CYS   4 A")
        .expect("CYS 4 A present");
    assert_eq!(cys3.pka_value, 99.99);
    assert_eq!(cys4.pka_value, 99.99);

    // ZN ion shifts ASP 1 down via Coulombic attraction.
    let asp1 = res_pdb
        .average
        .groups
        .iter()
        .find(|g| g.label.as_str() == "ASP   1 A")
        .expect("ASP 1 A present");
    assert!(
        asp1.det_coulomb.iter().any(|d| d.label.as_str().starts_with("ZN")),
        "ASP 1 should feel ZN Coulomb determinant"
    );
    assert!(asp1.pka_value < asp1.model_pka);

    // PDB and mmCIF must produce identical pKa values for every group.
    assert_eq!(res_pdb.average.groups.len(), res_cif.average.groups.len());
    for (gp, gc) in res_pdb.average.groups.iter().zip(res_cif.average.groups.iter()) {
        assert_eq!(gp.label, gc.label);
        assert!(
            (gp.pka_value - gc.pka_value).abs() < 1e-12,
            "PDB vs mmCIF mismatch for {}: {} vs {}",
            gp.label,
            gp.pka_value,
            gc.pka_value
        );
    }

    let (pi_f, pi_u) = get_pi(&res_pdb.average);
    assert!(pi_f > 0.0 && pi_f < 14.0);
    assert!(pi_u > 0.0 && pi_u < 14.0);
    assert!(res_pdb.pka_text.contains("SUMMARY OF THIS PREDICTION"));
    assert!(res_pdb.pka_text.contains("The pI is"));
}

#[test]
fn altloc_conformations_and_titrate_only() {
    let params = Parameters::default_propka35();
    let opts = Options::default();
    let res = run_pdb_str(ALTLOC_PDB, "alt", &params, &opts).unwrap();
    assert!(res.average.groups.iter().any(|g| g.label.as_str() == "ASP   1 A"));
    assert!(res.average.groups.iter().any(|g| g.label.as_str() == "N+    1 A"));
    assert!(res.average.groups.iter().any(|g| g.label.as_str() == "C-    1 A"));

    let only_opts = Options {
        titrate_only: Some(parse_titrate_only("A:1").unwrap()),
        ..Default::default()
    };
    let res_only = run_pdb_str(MINI_PEPTIDE_PDB, "mini", &params, &only_opts).unwrap();
    // Only residue 1 groups (N+ 1, ASP 1) remain titratable.
    assert!(res_only.average.groups.iter().all(|g| g.res_num == 1));
}

#[test]
fn cli_flags_and_batch_mode() {
    let bin = env!("CARGO_BIN_EXE_propka-fast");

    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    let ver_s = String::from_utf8_lossy(&ver.stdout);
    assert!(ver_s.contains("3.5.1"));

    let info = Command::new(bin).arg("--info").output().unwrap();
    assert!(info.status.success());
    let info_s = String::from_utf8_lossy(&info.stdout);
    assert!(info_s.contains("LGPL-2.1"));

    let base_tmp = std::env::var_os("TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let tmp_dir = base_tmp.join(format!("propka_fast_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let p1 = tmp_dir.join("mini1.pdb");
    let p2 = tmp_dir.join("mini2.cif");
    let list_path = tmp_dir.join("batch.list");
    std::fs::write(&p1, MINI_PEPTIDE_PDB).unwrap();
    std::fs::write(&p2, MINI_PEPTIDE_CIF).unwrap();
    std::fs::write(&list_path, format!("{}\n{}\n", p1.display(), p2.display())).unwrap();

    let out = Command::new(bin)
        .args(["-q", "--threads", "2", "--out-dir"])
        .arg(&tmp_dir)
        .arg("-F")
        .arg(&list_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "batch CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(tmp_dir.join("mini1.pka").is_file());
    assert!(tmp_dir.join("mini2.pka").is_file());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

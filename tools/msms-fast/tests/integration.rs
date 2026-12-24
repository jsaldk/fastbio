use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_msms-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var("MSMS_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("msms_fast_tests"));
    let dir = base.join(format!("{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn analytical_one_two_three_atoms() {
    let dir = temp_dir("analytical");
    let one = dir.join("one.xyzr");
    let two = dir.join("two.xyzr");
    let three = dir.join("three.xyzr");
    fs::write(&one, "0.0 0.0 0.0 1.8\n").unwrap();
    fs::write(&two, "0.0 0.0 0.0 1.8\n2.5 0.0 0.0 1.8\n").unwrap();
    fs::write(&three, "0.0 0.0 0.0 1.8\n2.5 0.0 0.0 1.8\n1.25 2.165 0.0 1.8\n").unwrap();

    // 1 atom: exact 4*pi*r^2 = 40.715, 4*pi*(r+1.5)^2 = 136.848
    let out1 = Command::new(bin())
        .args(["-if", one.to_str().unwrap(), "-af", dir.join("a1").to_str().unwrap(), "-surface", "ases", "-free_vertices"])
        .output()
        .unwrap();
    assert!(out1.status.success(), "1-atom failed: {:?}", out1);
    let s1 = String::from_utf8_lossy(&out1.stdout);
    assert!(s1.contains("40.715") && s1.contains("136.848"), "unexpected 1-atom stdout:\n{}", s1);

    // 2 atoms: exact SES = 67.792, SAS = 188.684
    let out2 = Command::new(bin())
        .args(["-if", two.to_str().unwrap(), "-of", dir.join("m2").to_str().unwrap(), "-af", dir.join("a2").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out2.status.success(), "2-atom failed: {:?}", out2);
    let s2 = String::from_utf8_lossy(&out2.stdout);
    assert!(s2.contains("67.792") && s2.contains("188.684"), "unexpected 2-atom stdout:\n{}", s2);
    assert!(dir.join("m2.vert").exists() && dir.join("m2.face").exists() && dir.join("a2.area").exists());

    // 3 atoms: exact reent = 1.273, toric = 20.136, contact = 65.529, SES = 86.938, SAS = 220.249
    let out3 = Command::new(bin())
        .args(["-if", three.to_str().unwrap(), "-of", dir.join("m3").to_str().unwrap(), "-af", dir.join("a3").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out3.status.success(), "3-atom failed: {:?}", out3);
    let s3 = String::from_utf8_lossy(&out3.stdout);
    assert!(s3.contains("86.938") && s3.contains("220.249"), "unexpected 3-atom stdout:\n{}", s3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_flags_and_determinism() {
    let dir = temp_dir("flags");
    let xyzrn = dir.join("mol.xyzrn");
    fs::write(
        &xyzrn,
        "# comment line\n\
         0.0 0.0 0.0 1.8 CA_ALA_1\n\
         2.4 0.0 0.0 1.7 N_ALA_1\n\
         1.2 2.0 0.0 1.4 O_ALA_1\n\
         1.2 0.7 1.8 1.2 H_ALA_1\n",
    )
    .unwrap();

    // Determinism across threads and SIMD modes
    let run_case = |tag: &str, extra: &[&str]| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let of = dir.join(tag);
        let af = dir.join(tag);
        let mut cmd = Command::new(bin());
        cmd.args(["-if", xyzrn.to_str().unwrap(), "-of", of.to_str().unwrap(), "-af", af.to_str().unwrap()]);
        cmd.args(extra);
        let st = cmd.output().unwrap();
        assert!(st.status.success(), "case {} failed: {}", tag, String::from_utf8_lossy(&st.stderr));
        (
            fs::read(dir.join(format!("{}.vert", tag))).unwrap(),
            fs::read(dir.join(format!("{}.face", tag))).unwrap(),
            fs::read(dir.join(format!("{}.area", tag))).unwrap(),
        )
    };

    let ref_1t = run_case("t1_scalar", &["-t", "1", "--simd", "scalar"]);
    let t4_auto = run_case("t4_auto", &["-t", "4", "--simd", "auto"]);
    let t2_avx2 = run_case("t2_avx2", &["-t", "2", "--simd", "avx2"]);
    assert_eq!(ref_1t, t4_auto, "1t scalar != 4t auto");
    assert_eq!(ref_1t, t2_avx2, "1t scalar != 2t avx2");

    // Verify atom names preserved in .vert and .area
    let vert_s = String::from_utf8(ref_1t.0).unwrap();
    assert!(vert_s.contains("CA_ALA_1") || vert_s.contains("N_ALA_1"));
    let area_s = String::from_utf8(ref_1t.2).unwrap();
    assert!(area_s.contains("H_ALA_1"));

    // -noh drops radius 1.2 hydrogen atom
    let noh_out = Command::new(bin())
        .args(["-if", xyzrn.to_str().unwrap(), "-af", dir.join("noh").to_str().unwrap(), "-noh", "-surface", "ases"])
        .output()
        .unwrap();
    assert!(noh_out.status.success());
    let noh_area = fs::read_to_string(dir.join("noh.area")).unwrap();
    assert!(!noh_area.contains("H_ALA_1"));

    // -no_header omits the 3 header lines
    let noh_hdr = Command::new(bin())
        .args(["-if", xyzrn.to_str().unwrap(), "-of", dir.join("nohdr").to_str().unwrap(), "-no_header", "-no_area"])
        .output()
        .unwrap();
    assert!(noh_hdr.status.success());
    let first_line = fs::read_to_string(dir.join("nohdr.vert")).unwrap();
    assert!(!first_line.starts_with('#'));

    // Direct PDB input
    let pdb = dir.join("mini.pdb");
    fs::write(
        &pdb,
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N\n\
         ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C\n\
         ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C\n\
         ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O\n\
         END\n",
    )
    .unwrap();
    let pdb_st = Command::new(bin())
        .args(["-if", pdb.to_str().unwrap(), "-of", dir.join("pdb_out").to_str().unwrap(), "-af", dir.join("pdb_out").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(pdb_st.status.success(), "PDB input failed: {}", String::from_utf8_lossy(&pdb_st.stderr));
    assert!(dir.join("pdb_out.vert").exists() && dir.join("pdb_out.area").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_on_invalid_inputs() {
    let dir = temp_dir("failclosed");
    let bad = dir.join("bad.xyzr");
    fs::write(&bad, "1.0 2.0 notanumber 1.5\n").unwrap();
    let ok = dir.join("ok.xyzr");
    fs::write(&ok, "0.0 0.0 0.0 1.8\n").unwrap();

    // Missing -if
    assert!(!Command::new(bin()).output().unwrap().status.success());
    // Missing input file
    assert!(!Command::new(bin()).args(["-if", "/nonexistent/file.xyzr"]).output().unwrap().status.success());
    // Invalid probe radius <= 0
    assert!(!Command::new(bin()).args(["-if", ok.to_str().unwrap(), "-probe_radius", "0"]).output().unwrap().status.success());
    assert!(!Command::new(bin()).args(["-if", ok.to_str().unwrap(), "-probe_radius", "-1.5"]).output().unwrap().status.success());
    // Invalid density <= 0
    assert!(!Command::new(bin()).args(["-if", ok.to_str().unwrap(), "-density", "0"]).output().unwrap().status.success());
    // Malformed xyzr
    assert!(!Command::new(bin()).args(["-if", bad.to_str().unwrap()]).output().unwrap().status.success());
    // Unknown flag
    assert!(!Command::new(bin()).args(["-if", ok.to_str().unwrap(), "--bogus"]).output().unwrap().status.success());
    // --device gpu with no visible GPU must fail closed
    let gpu_fail = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["-if", ok.to_str().unwrap(), "--device", "gpu"])
        .output()
        .unwrap();
    assert!(!gpu_fail.status.success(), "--device gpu must fail when CUDA_VISIBLE_DEVICES is empty");

    let _ = fs::remove_dir_all(&dir);
}

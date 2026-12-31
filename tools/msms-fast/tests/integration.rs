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

#[test]
fn multislab_parity_across_threads_simd_and_components() {
    let dir = temp_dir("multislab_parity");
    let inp = dir.join("cluster240.xyzr");
    let mut text = String::new();
    // Component 1: dense 5x5x8 globular core with buried interior atoms (200 atoms)
    let mut idx = 0usize;
    for ix in 0..5 {
        for iy in 0..5 {
            for iz in 0..8 {
                let jitter = ((idx * 37 % 17) as f64 - 8.0) * 0.03;
                let x = ix as f64 * 2.1 + jitter;
                let y = iy as f64 * 2.1 - jitter * 0.7;
                let z = iz as f64 * 2.1 + jitter * 0.5;
                let r = 1.55 + ((idx % 5) as f64) * 0.12;
                text.push_str(&format!("{:.4} {:.4} {:.4} {:.3}\n", x, y, z, r));
                idx += 1;
            }
        }
    }
    // Component 2: separated 40-atom cluster to exercise -all_components & component sorting
    for ix in 0..4 {
        for iy in 0..5 {
            for iz in 0..2 {
                let x = 25.0 + ix as f64 * 2.2;
                let y = iy as f64 * 2.2;
                let z = iz as f64 * 2.2;
                text.push_str(&format!("{:.4} {:.4} {:.4} 1.750\n", x, y, z));
            }
        }
    }
    fs::write(&inp, text).unwrap();

    let run_case = |tag: &str, extra: &[&str]| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let of = dir.join(tag);
        let af = dir.join(tag);
        let mut cmd = Command::new(bin());
        cmd.args([
            "-if", inp.to_str().unwrap(),
            "-of", of.to_str().unwrap(),
            "-af", af.to_str().unwrap(),
            "-density", "2.0",
        ]);
        cmd.args(extra);
        let st = cmd.output().unwrap();
        assert!(st.status.success(), "case {} failed: {}", tag, String::from_utf8_lossy(&st.stderr));
        (
            fs::read(dir.join(format!("{}.vert", tag))).unwrap(),
            fs::read(dir.join(format!("{}.face", tag))).unwrap(),
            fs::read(dir.join(format!("{}.area", tag))).unwrap(),
        )
    };

    let ref_1t_scalar = run_case("t1_scalar", &["-t", "1", "--simd", "scalar"]);
    let t4_scalar = run_case("t4_scalar", &["-t", "4", "--simd", "scalar"]);
    let t1_avx2 = run_case("t1_avx2", &["-t", "1", "--simd", "avx2"]);
    let t4_avx2 = run_case("t4_avx2", &["-t", "4", "--simd", "avx2"]);
    let t8_auto = run_case("t8_auto", &["-t", "8", "--simd", "auto"]);
    assert_eq!(ref_1t_scalar, t4_scalar, "1t scalar != 4t scalar");
    assert_eq!(ref_1t_scalar, t1_avx2, "1t scalar != 1t avx2");
    assert_eq!(ref_1t_scalar, t4_avx2, "1t scalar != 4t avx2");
    assert_eq!(ref_1t_scalar, t8_auto, "1t scalar != 8t auto");

    // Multi-component (-all_components) exact parity
    let ac_1t = run_case("ac_t1", &["-t", "1", "--simd", "scalar", "-all_components"]);
    let ac_4t = run_case("ac_t4", &["-t", "4", "--simd", "auto", "-all_components"]);
    assert_eq!(ac_1t, ac_4t, "-all_components 1t scalar != 4t auto");
    // Component 1 files must exist
    assert!(dir.join("ac_t4_1.vert").exists() && dir.join("ac_t4_1.face").exists());
    assert_eq!(
        fs::read(dir.join("ac_t1_1.vert")).unwrap(),
        fs::read(dir.join("ac_t4_1.vert")).unwrap(),
        "component 1 .vert mismatch"
    );
    assert_eq!(
        fs::read(dir.join("ac_t1_1.face")).unwrap(),
        fs::read(dir.join("ac_t4_1.face")).unwrap(),
        "component 1 .face mismatch"
    );

    // Hidden-GPU --device auto must cleanly fall back to CPU and match byte-for-byte
    let auto_nogpu = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-if", inp.to_str().unwrap(),
            "-of", dir.join("auto_nogpu").to_str().unwrap(),
            "-af", dir.join("auto_nogpu").to_str().unwrap(),
            "-density", "2.0",
            "-t", "4",
            "--device", "auto",
        ])
        .output()
        .unwrap();
    assert!(
        auto_nogpu.status.success(),
        "--device auto with hidden GPU failed: {}",
        String::from_utf8_lossy(&auto_nogpu.stderr)
    );
    assert_eq!(ref_1t_scalar.0, fs::read(dir.join("auto_nogpu.vert")).unwrap());
    assert_eq!(ref_1t_scalar.1, fs::read(dir.join("auto_nogpu.face")).unwrap());
    assert_eq!(ref_1t_scalar.2, fs::read(dir.join("auto_nogpu.area")).unwrap());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parallel_parsers_utf8_and_error_lines() {
    let dir = temp_dir("par_parsers");

    // 1. >70 KiB .xyzrn with scientific notation, high-precision floats, comments, and CRLF
    let big_xyzr = dir.join("big.xyzrn");
    let mut s = String::from("# header comment\r\n");
    for i in 0..2400 {
        let x = (i % 20) as f64 * 2.5 + 1.2345678901234567e-2;
        let y = ((i / 20) % 20) as f64 * 2.5;
        let z = (i / 400) as f64 * 2.5;
        if i % 3 == 0 {
            s.push_str(&format!("{:.6e} {:.4} {:.12} 1.7000 ATOM_{}\r\n", x, y, z, i));
        } else {
            s.push_str(&format!("{:.4} {:.4} {:.4} 1.70 ATOM_{}\n", x, y, z, i));
        }
    }
    assert!(s.len() > 70_000);
    fs::write(&big_xyzr, &s).unwrap();

    let run_area = |inp: &PathBuf, tag: &str, t: &str| -> Vec<u8> {
        let af = dir.join(tag);
        let st = Command::new(bin())
            .args(["-if", inp.to_str().unwrap(), "-af", af.to_str().unwrap(), "-surface", "ases", "-t", t])
            .output()
            .unwrap();
        assert!(st.status.success(), "{} failed: {}", tag, String::from_utf8_lossy(&st.stderr));
        fs::read(dir.join(format!("{}.area", tag))).unwrap()
    };
    assert_eq!(run_area(&big_xyzr, "xyzr_1t", "1"), run_area(&big_xyzr, "xyzr_4t", "4"));

    // 2. Malformed line past 65 KiB boundary must fail closed with exact line number
    let mut bad_s = s.clone();
    let bad_line_num = bad_s.lines().count() + 1;
    bad_s.push_str("1.0 2.0 bad_z 1.7\n");
    let bad_xyzr = dir.join("bad_big.xyzr");
    fs::write(&bad_xyzr, bad_s).unwrap();
    let bad_out = Command::new(bin())
        .args(["-if", bad_xyzr.to_str().unwrap(), "-surface", "ases", "-t", "4"])
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    let err_msg = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        err_msg.contains(&format!("line {}", bad_line_num)),
        "expected line {} in error, got: {}",
        bad_line_num,
        err_msg
    );

    // 3. >70 KiB .pdb including a multibyte UTF-8 line splitting fixed columns 12..20
    let big_pdb = dir.join("big.pdb");
    let mut pdb = String::new();
    // Multibyte UTF-8 inside atom/resname columns must be skipped safely without UB/panic
    pdb.push_str("ATOM      0  µµµ ALA A   0       0.000   0.000   0.000  1.00 10.00           C\n");
    for i in 0..1100 {
        let x = (i % 15) as f64 * 2.4;
        let y = ((i / 15) % 15) as f64 * 2.4;
        let z = (i / 225) as f64 * 2.4;
        pdb.push_str(&format!(
            "ATOM  {:5}  CA  ALA A{:4}    {:8.3}{:8.3}{:8.3}  1.00 10.00           C\n",
            i + 1,
            (i % 999) + 1,
            x,
            y,
            z
        ));
    }
    assert!(pdb.len() > 70_000);
    fs::write(&big_pdb, pdb).unwrap();
    assert_eq!(run_area(&big_pdb, "pdb_1t", "1"), run_area(&big_pdb, "pdb_4t", "4"));

    // 4. >70 KiB .cif file
    let big_cif = dir.join("big.cif");
    let mut cif = String::from(
        "data_test\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n\
         _atom_site.label_comp_id\n_atom_site.label_alt_id\n_atom_site.auth_seq_id\n\
         _atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n",
    );
    for i in 0..2400 {
        let x = (i % 18) as f64 * 2.4;
        let y = ((i / 18) % 18) as f64 * 2.4;
        let z = (i / 324) as f64 * 2.4;
        cif.push_str(&format!("ATOM CA ALA . {} {:.3} {:.3} {:.3}\n", i + 1, x, y, z));
    }
    assert!(cif.len() > 70_000);
    fs::write(&big_cif, cif).unwrap();
    assert_eq!(run_area(&big_cif, "cif_1t", "1"), run_area(&big_cif, "cif_4t", "4"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pair_arc_equal_start_tiebreak_ses_parity() {
    let dir = temp_dir("pair_tiebreak");
    let inp = dir.join("tie4.xyzr");
    fs::write(
        &inp,
        "-1.5 0.0 0.0 1.0\n1.5 0.0 0.0 1.0\n0.0 3.0 -2.0 1.5\n0.0 1.5 0.0 1.0\n",
    )
    .unwrap();

    let run_mode = |tag: &str, simd: &str| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let of = dir.join(tag);
        let af = dir.join(tag);
        let out = Command::new(bin())
            .args([
                "-if",
                inp.to_str().unwrap(),
                "-of",
                of.to_str().unwrap(),
                "-af",
                af.to_str().unwrap(),
                "-density",
                "3.0",
                "-t",
                "1",
                "--simd",
                simd,
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "msms-fast --simd {simd} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        (
            fs::read(dir.join(format!("{tag}.vert"))).unwrap(),
            fs::read(dir.join(format!("{tag}.face"))).unwrap(),
            fs::read(dir.join(format!("{tag}.area"))).unwrap(),
        )
    };

    let ref_scalar = run_mode("scalar", "scalar");
    for simd in ["avx2", "avx512", "auto"] {
        let got = run_mode(simd, simd);
        assert_eq!(ref_scalar.2, got.2, "per-atom .area mismatch for --simd {simd}");
        assert_eq!(ref_scalar.0, got.0, ".vert mismatch for --simd {simd}");
        assert_eq!(ref_scalar.1, got.1, ".face mismatch for --simd {simd}");
    }

    let _ = fs::remove_dir_all(&dir);
}

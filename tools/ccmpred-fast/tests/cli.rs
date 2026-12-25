use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ccmpred-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var("CARGO_TARGET_TMPDIR")
        .or_else(|_| std::env::var("TMPDIR"))
        .unwrap_or_else(|_| "/var/tmp".to_string());
    let p = PathBuf::from(base).join(format!(
        "ccmpred_fast_test_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn sample_aln() -> String {
    // 24 sequences of length 12 with correlated pairs (0,5) and (2,9)
    let mut s = String::new();
    let templates = [
        "ARNDCEQGHILK",
        "ARNDCFQGHILK",
        "WRNDCAQGHILV",
        "WRNDCAQGHILV",
        "AR-DCEQGHILK",
        "WRNDCAQGH-LV",
        "ARNDCEQGHI-K",
        "WRNDCAQGHILV",
        "KRNDCEQGHILD",
        "KRNDCEQGHILD",
        "ARNDCFQGHIMK",
        "WRNDCAQGHVLV",
    ];
    for rep in 0..2 {
        for t in &templates {
            if rep == 0 {
                s.push_str(t);
            } else {
                // slight variation
                let mut b: Vec<u8> = t.as_bytes().to_vec();
                b[6] = if b[6] == b'Q' { b'E' } else { b'Q' };
                s.push_str(std::str::from_utf8(&b).unwrap());
            }
            s.push('\n');
        }
    }
    s
}

#[test]
fn help_and_version_succeed() {
    let h = Command::new(bin()).arg("-h").output().unwrap();
    assert!(h.status.success());
    let out = String::from_utf8_lossy(&h.stdout);
    assert!(out.contains("Usage:"));
    assert!(out.contains("-w IDTHRES"));
    assert!(out.contains("--device"));

    let v = Command::new(bin()).arg("-V").output().unwrap();
    assert!(v.status.success());
    assert!(String::from_utf8_lossy(&v.stdout).contains("ccmpred-fast"));
}

#[test]
fn fail_closed_on_invalid_inputs() {
    let dir = temp_dir("fail");
    let out_mat = dir.join("out.mat");

    // Missing arguments
    assert!(!Command::new(bin()).output().unwrap().status.success());

    // Missing input file
    assert!(!Command::new(bin())
        .args([dir.join("missing.aln").to_str().unwrap(), out_mat.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // Empty file
    let empty = dir.join("empty.aln");
    fs::write(&empty, "").unwrap();
    assert!(!Command::new(bin())
        .args([empty.to_str().unwrap(), out_mat.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // Mismatched sequence lengths
    let bad = dir.join("bad.aln");
    fs::write(&bad, "ACDEF\nACDE\n").unwrap();
    assert!(!Command::new(bin())
        .args([bad.to_str().unwrap(), out_mat.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());

    // Invalid numeric flags
    let ok = dir.join("ok.aln");
    fs::write(&ok, sample_aln()).unwrap();
    for bad_args in [
        vec!["-w", "1.5"],
        vec!["-w", "-0.1"],
        vec!["-l", "-1.0"],
        vec!["-t", "0"],
        vec!["-k", "0"],
        vec!["-n", "-5"],
        vec!["-e", "nan"],
        vec!["--device", "tpu"],
        vec!["--simd", "neon"],
        vec!["--unknown-flag"],
    ] {
        let mut cmd = Command::new(bin());
        cmd.args(&bad_args);
        cmd.args([ok.to_str().unwrap(), out_mat.to_str().unwrap()]);
        assert!(
            !cmd.output().unwrap().status.success(),
            "expected failure for {:?}",
            bad_args
        );
    }

    // Explicit --device gpu with CUDA_VISIBLE_DEVICES="" MUST fail closed
    let gpu_fail = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--device", "gpu", ok.to_str().unwrap(), out_mat.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!gpu_fail.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn determinism_and_format_equivalence() {
    let dir = temp_dir("det");
    let aln_text = sample_aln();
    let aln_path = dir.join("test.aln");
    fs::write(&aln_path, &aln_text).unwrap();

    // Equivalent FASTA and A3M (with lowercase insertions)
    let mut fa_text = String::new();
    let mut a3m_text = String::new();
    for (idx, line) in aln_text.lines().enumerate() {
        fa_text.push_str(&format!(">seq_{}\n{}\n", idx, line));
        a3m_text.push_str(&format!(">seq_{}\n{}abc..def\n", idx, line));
    }
    let fa_path = dir.join("test.fa");
    let a3m_path = dir.join("test.a3m");
    fs::write(&fa_path, &fa_text).unwrap();
    fs::write(&a3m_path, &a3m_text).unwrap();

    let m_t1 = dir.join("m_t1.mat");
    let m_t4 = dir.join("m_t4.mat");
    let m_sc = dir.join("m_scalar.mat");
    let m_fa = dir.join("m_fa.mat");
    let m_a3m = dir.join("m_a3m.mat");
    let m_auto = dir.join("m_auto.mat");
    let raw_path = dir.join("raw.mat");
    let m_init = dir.join("m_init.mat");

    assert!(Command::new(bin())
        .args(["-q", "-t", "1", "-r", raw_path.to_str().unwrap(), aln_path.to_str().unwrap(), m_t1.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .args(["-q", "-t", "4", aln_path.to_str().unwrap(), m_t4.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .args(["-q", "-t", "1", "--simd", "scalar", aln_path.to_str().unwrap(), m_sc.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .args(["-q", "-t", "2", fa_path.to_str().unwrap(), m_fa.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .args(["-q", "-t", "2", a3m_path.to_str().unwrap(), m_a3m.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["-q", "--device", "auto", "-t", "2", aln_path.to_str().unwrap(), m_auto.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let b_t1 = fs::read(&m_t1).unwrap();
    assert_eq!(b_t1, fs::read(&m_t4).unwrap(), "-t 1 vs -t 4 mismatch");
    assert_eq!(b_t1, fs::read(&m_sc).unwrap(), "auto SIMD vs scalar mismatch");
    assert_eq!(b_t1, fs::read(&m_fa).unwrap(), ".aln vs .fa mismatch");
    assert_eq!(b_t1, fs::read(&m_a3m).unwrap(), ".aln vs .a3m mismatch");
    assert_eq!(b_t1, fs::read(&m_auto).unwrap(), "cpu vs --device auto fallback mismatch");

    // Verify -i INIFILE round-trip with -n 0 reproduces exact same score matrix
    assert!(Command::new(bin())
        .args(["-q", "-n", "0", "-i", raw_path.to_str().unwrap(), aln_path.to_str().unwrap(), m_init.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert_eq!(b_t1, fs::read(&m_init).unwrap(), "-r / -i -n 0 round-trip mismatch");

    // Verify -A and -R produce valid symmetric matrices with zero diagonal
    let m_r = dir.join("m_renorm.mat");
    assert!(Command::new(bin())
        .args(["-q", "-A", "-R", aln_path.to_str().unwrap(), m_r.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let txt = fs::read_to_string(&m_r).unwrap();
    let rows: Vec<Vec<f64>> = txt
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse::<f64>().unwrap()).collect())
        .collect();
    assert_eq!(rows.len(), 12);
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), 12);
        assert_eq!(row[i], 0.0);
        for (j, &val) in row.iter().enumerate() {
            assert!((val - rows[j][i]).abs() < 1e-12);
            if i != j {
                mn = mn.min(val);
                mx = mx.max(val);
            }
        }
    }
    assert!(mn.abs() < 1e-12, "renorm min should be 0, got {}", mn);
    assert!((mx - 1.0).abs() < 1e-12, "renorm max should be 1, got {}", mx);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tiny_l20_n5_auto_simd_regression() {
    // Regression for 96-byte row stride (32B-aligned, not 64B-aligned) on AVX-512 hosts.
    let dir = temp_dir("tiny_avx512");
    let tiny = dir.join("tiny.aln");
    fs::write(
        &tiny,
        "ACDEFGHIKLMNPQRSTVWY\n\
         ACDEFGHIKLMNPQRSTVWY\n\
         ACDEFGHIKLMNPQRSTVWF\n\
         ACDEYGHIKLMNPQRSTVWY\n\
         ACDEFGHIKLMNPQRSTVWF\n",
    )
    .unwrap();

    let out_auto = dir.join("auto.mat");
    let out_scalar = dir.join("scalar.mat");
    assert!(Command::new(bin())
        .args(["-n", "5", "-t", "2", tiny.to_str().unwrap(), out_auto.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin())
        .args(["--simd", "scalar", "-n", "5", "-t", "2", tiny.to_str().unwrap(), out_scalar.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert_eq!(
        fs::read(&out_auto).unwrap(),
        fs::read(&out_scalar).unwrap(),
        "auto SIMD vs scalar mismatch on L=20, N=5 alignment"
    );

    let _ = fs::remove_dir_all(&dir);
}

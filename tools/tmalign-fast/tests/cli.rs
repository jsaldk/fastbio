//! End-to-end checks against outputs of the upstream TM-align executable.
use std::path::PathBuf;
use std::process::{Command, Output};

fn data() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("data")
}

fn run(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_tmalign-fast"));
    c.current_dir(data()).args(args).env("CUDA_VISIBLE_DEVICES", "");
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().expect("run tmalign-fast");
    assert!(o.status.success(), "exit status {:?}: {}", o.status, String::from_utf8_lossy(&o.stderr));
    o
}

fn expected(name: &str) -> String {
    std::fs::read_to_string(data().join(name)).unwrap()
}

fn stdout(o: &Output) -> String {
    String::from_utf8(o.stdout.clone()).unwrap()
}

#[test]
fn single_pair_matches_upstream() {
    let o = run(&["AF-A1W893.pdb", "AF-A1WXD7.pdb"], &[]);
    assert_eq!(stdout(&o), expected("expected_pair.txt"));
}

#[test]
fn options_and_matrix_match_upstream() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("tmalign-fast-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let m = dir.join("matrix.txt");
    let o = run(&["AF-A1WVA4.pdb", "AF-A1WVS9.pdb", "-a", "T", "-L", "100", "-d", "3.5", "-m", m.to_str().unwrap()], &[]);
    assert_eq!(stdout(&o), expected("expected_options.txt"));
    assert_eq!(std::fs::read_to_string(&m).unwrap(), expected("expected_matrix.txt"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn batch_dir_equals_upstream_per_pair() {
    let o = run(&["-dir", "./", "list.txt", "--device", "cpu"], &[]);
    assert_eq!(stdout(&o), expected("expected_dir.txt"));
}

#[test]
fn thread_count_and_isa_do_not_change_results() {
    let base = stdout(&run(&["-dir", "./", "list.txt", "--threads", "1"], &[]));
    for t in ["2", "8"] {
        assert_eq!(stdout(&run(&["-dir", "./", "list.txt", "--threads", t], &[])), base);
    }
    for isa in ["scalar", "avx2", "avx512"] {
        assert_eq!(stdout(&run(&["-dir", "./", "list.txt"], &[("TMALIGN_FAST_ISA", isa)])), base);
    }
    assert_eq!(stdout(&run(&["-dir", "./", "list.txt"], &[("TMALIGN_FAST_NOMEMO", "1")])), base);
}

#[test]
fn outfmt2_table_is_consistent() {
    let o = stdout(&run(&["-dir", "./", "list.txt", "-outfmt", "2"], &[]));
    let lines: Vec<&str> = o.lines().collect();
    assert!(lines[0].starts_with("#PDBchain1"));
    assert_eq!(lines.len(), 1 + 6);
    // TM1 / TM2 columns agree with the full report of the same pair
    let full = expected("expected_pair.txt");
    let row = lines.iter().find(|l| l.starts_with("AF-A1W893.pdb") && l.contains("AF-A1WXD7.pdb")).unwrap();
    let cols: Vec<&str> = row.split('\t').collect();
    let tm1: f64 = cols[2].parse().unwrap();
    let want = full.lines().find(|l| l.starts_with("TM-score=")).unwrap();
    let want: f64 = want.split_whitespace().nth(1).unwrap().parse().unwrap();
    assert!((tm1 - want).abs() < 1e-4, "{} vs {}", tm1, want);
}

#[test]
fn cpu_fallback_without_gpus() {
    let o = run(&["-dir", "./", "list.txt", "--device", "auto", "--threads", "8"], &[]);
    assert_eq!(stdout(&o), expected("expected_dir.txt"));
    let info = stdout(&run(&["--info"], &[]));
    assert!(info.contains("cpu simd"));
}

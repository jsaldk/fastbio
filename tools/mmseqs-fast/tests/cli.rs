//! Command-line behaviour of the binary: backtrace columns turn on `-a`, unsupported options
//! exit 1 with an error message.

use std::process::{Command, Output};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
}

fn scratch(name: &str) -> String {
    let d = format!("{}/cli_{name}", env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mmseqs-fast")).args(args).arg("--threads").arg("2").arg("-v").arg("1").output().unwrap()
}

#[test]
fn backtrace_columns_enable_backtrace() {
    let d = scratch("cigar");
    let fa = fixture("synth.fasta");
    let fmt = "query,target,bits,cigar,qaln,taln";
    let auto = format!("{d}/auto.m8");
    let manual = format!("{d}/manual.m8");
    let o = run(&["easy-search", &fa, &fa, &auto, &format!("{d}/tmp"), "--format-output", fmt]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let o = run(&["easy-search", &fa, &fa, &manual, &format!("{d}/tmp"), "--format-output", fmt, "-a"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let a = std::fs::read_to_string(&auto).unwrap();
    assert!(!a.is_empty());
    assert!(a.lines().all(|l| l.split('\t').nth(3).is_some_and(|c| c.ends_with('M'))), "cigar column missing");
    assert_eq!(a, std::fs::read_to_string(&manual).unwrap());
}

#[test]
fn explicit_linear_mask_is_supported() {
    let d = scratch("mask");
    let fa = fixture("synth.fasta");
    let o = run(&["easy-linsearch", &fa, &fa, &format!("{d}/mask.m8"), &format!("{d}/tmp"), "--mask", "1"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn unsupported_options_exit_1() {
    let d = scratch("unsupported");
    let fa = fixture("synth.fasta");
    let out = format!("{d}/o");
    let tmp = format!("{d}/tmp");
    let cases: &[&[&str]] = &[
        &["easy-search", &fa, &fa, &out, &tmp, "--gap-open", "10"],
        &["easy-search", &fa, &fa, &out, &tmp, "--gap-extend", "2"],
        &["easy-cluster", &fa, &out, &tmp, "--cluster-reassign", "1"],
        &["easy-cluster", &fa, &out, &tmp, "--gap-open", "aa:9,nucl:5"],
        &["easy-linclust", &fa, &out, &tmp, "--gap-extend", "2"],
        &["easy-search", &fa, &fa, &out, &tmp, "--format-output", "query,taxid"],
        &["easy-linsearch", &fa, &fa, &out, &tmp, "--pick-n-sim-kmer", "2"],
        &["easy-linsearch", &fa, &fa, &out, &tmp, "--result-direction", "2"],
        &["easy-linsearch", &fa, &fa, &out, &tmp, "--mask-lower-case", "1"],
    ];
    for args in cases {
        let o = run(args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{args:?}: {err}");
        assert!(err.starts_with("Error: ") && !err.contains("panicked"), "{args:?}: {err}");
    }
}

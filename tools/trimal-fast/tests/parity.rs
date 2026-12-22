use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_trimal-fast");

const PROT_MSA: &str = "\
>seq1 desc1 extra
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY----ACDEFGHIKLMNPQRSTVWY
>seq2 desc2
ACDEFGHIKL--PQRSTVWYACDEFGHIKLMNPQRSTVWY----ACDEFGHIKLMNPQRSTVWY
>seq3
AC---GHIKLMNPQ--TVWYACDEFGHIKLMNPQRSTVWY----ACDEFGHIKLMNPQRSTVWY
>seq4_longname_12345
ACDEF--IKLMNPQRST---ACDEFGHIKLMNPQRSTVWY----ACDEFGHIKLMNPQRSTVWY
>seq5
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY----ACDEFGHIKLMNPQRSTVWY
";

const DNA_MSA: &str = "\
>d1 alpha
ACGTACGTACGTACGTACGT----ACGTACGTACGTACGT
>d2 beta
ACGTACGTACGTACGTACGA----ACGTACGTACGTACGT
>d3 gamma
ACGTACGT--GTACGTACGT----ACGTACGTAC--ACGT
>d4 delta
ACGTACGTACGTAC--ACGT----ACGTACGTACGTACGT
>d5 epsilon
TCGTACGTACGTACGTACGT----ACGTACGTACGTACGT
";

fn run_stdin(args: &[&str], input: &str, simd: Option<&str>) -> (i32, String, String) {
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(s) = simd {
        cmd.env("TRIMAL_FAST_SIMD", s);
    }
    let mut child = cmd.spawn().expect("spawn trimal-fast");
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait trimal-fast");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

#[test]
fn version_and_info_succeed() {
    let v = Command::new(BIN).arg("--version").output().unwrap();
    assert!(v.status.success());
    assert!(String::from_utf8_lossy(&v.stdout).contains("trimAl v1.4.rev15"));

    let info = Command::new(BIN).arg("--info").output().unwrap();
    assert!(info.status.success());
    assert!(String::from_utf8_lossy(&info.stdout).contains("simd:"));
}

#[test]
fn protein_modes_and_colnumbering_work() {
    for mode in [
        vec!["-automated1"],
        vec!["-gappyout"],
        vec!["-strict"],
        vec!["-strictplus"],
        vec!["-nogaps"],
        vec!["-noallgaps"],
        vec!["-gt", "0.6", "-cons", "50"],
        vec!["-st", "0.01"],
        vec!["-resoverlap", "0.75", "-seqoverlap", "80"],
        vec!["-selectcols", "{", "0,2,4-6", "}"],
        vec!["-selectseqs", "{", "0,2", "}"],
        vec!["-maxidentity", "0.85"],
        vec!["-clusters", "3"],
        vec!["-keepheader", "-gappyout"],
        vec!["-automated1", "-colnumbering"],
    ] {
        let (rc, out, _err) = run_stdin(&mode, PROT_MSA, None);
        assert_eq!(rc, 0, "mode {mode:?} failed");
        assert!(!out.is_empty(), "mode {mode:?} produced empty stdout");
    }
}

#[test]
fn dna_modes_work() {
    for mode in [
        vec!["-automated1"],
        vec!["-gappyout"],
        vec!["-strict"],
        vec!["-strictplus"],
        vec!["-noallgaps"],
        vec!["-nogaps"],
    ] {
        let (rc, out, _err) = run_stdin(&mode, DNA_MSA, None);
        assert_eq!(rc, 0, "dna mode {mode:?} failed");
        assert!(out.contains(">d1"), "dna mode {mode:?} missing >d1");
        assert!(!out.contains("----"), "dna mode {mode:?} retained all-gap block");
    }
}

#[test]
fn simd_scalar_matches_auto_and_threads_deterministic() {
    for mode in [
        vec!["-automated1", "-colnumbering"],
        vec!["-strict", "-colnumbering"],
        vec!["-strictplus", "-colnumbering"],
        vec!["-sident"],
    ] {
        let (rc_auto, out_auto, _) = run_stdin(&mode, PROT_MSA, None);
        let (rc_sc, out_sc, _) = run_stdin(&mode, PROT_MSA, Some("scalar"));
        let mut m1 = mode.clone();
        m1.extend_from_slice(&["-threads", "1"]);
        let (rc_1, out_1, _) = run_stdin(&m1, PROT_MSA, None);
        let mut m4 = mode.clone();
        m4.extend_from_slice(&["-threads", "4"]);
        let (rc_4, out_4, _) = run_stdin(&m4, PROT_MSA, None);

        assert_eq!(rc_auto, 0);
        assert_eq!(rc_sc, 0);
        assert_eq!(rc_1, 0);
        assert_eq!(rc_4, 0);
        assert_eq!(out_auto, out_sc, "scalar vs auto mismatch on {mode:?}");
        assert_eq!(out_1, out_4, "1t vs 4t mismatch on {mode:?}");
    }
}

#[test]
fn format_roundtrips_preserve_trimmed_alignment() {
    let (rc, ref_fa, _) = run_stdin(&["-noallgaps", "-fasta"], PROT_MSA, None);
    assert_eq!(rc, 0);

    for fmt in ["-clustal", "-phylip", "-phylip3.2", "-nexus", "-nbrf", "-mega"] {
        let (rc1, encoded, _) = run_stdin(&["-noallgaps", fmt], PROT_MSA, None);
        assert_eq!(rc1, 0, "encode {fmt} failed");
        let (rc2, back_fa, _) = run_stdin(&["-fasta"], &encoded, None);
        assert_eq!(rc2, 0, "decode {fmt} failed");
        assert_eq!(ref_fa, back_fa, "roundtrip mismatch for {fmt}");
    }
}

#[test]
fn rejects_unsupported_and_invalid_flag_combinations() {
    for bad in [
        vec!["-backtrans", "cds.fa"],
        vec!["-compareset", "list.txt"],
        vec!["-gw", "2", "-strict"],
        vec!["-resoverlap", "0.5"],
    ] {
        let (rc, _out, err) = run_stdin(&bad, PROT_MSA, None);
        assert_ne!(rc, 0, "expected error for {bad:?}");
        assert!(err.contains("ERROR:"), "missing ERROR message for {bad:?}");
    }
}

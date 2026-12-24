use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_psiblast-fast"))
}

fn scratch_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("psiblast_fast_itest_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn cli_version_and_help_succeed() {
    let v = Command::new(bin_path()).arg("-version").output().unwrap();
    assert!(v.status.success());
    let s = String::from_utf8_lossy(&v.stdout);
    assert!(s.contains("2.9.0+") && s.contains("psiblast-fast"));

    let h = Command::new(bin_path()).arg("-help").output().unwrap();
    assert!(h.status.success());
    assert!(String::from_utf8_lossy(&h.stdout).contains("-num_iterations"));
}

#[test]
fn cli_fail_closed_on_bad_inputs() {
    let d = scratch_dir("failclosed");
    let q = d.join("q.faa");
    fs::write(&q, ">q1\nMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM\n").unwrap();

    // Unsupported -outfmt 5 (XML)
    let r = Command::new(bin_path())
        .args(["-query", q.to_str().unwrap(), "-subject", q.to_str().unwrap(), "-outfmt", "5"])
        .output()
        .unwrap();
    assert!(!r.status.success(), "must fail closed on -outfmt 5");

    // Unsupported -outfmt 11 (ASN.1)
    let r = Command::new(bin_path())
        .args(["-query", q.to_str().unwrap(), "-subject", q.to_str().unwrap(), "-outfmt", "11"])
        .output()
        .unwrap();
    assert!(!r.status.success(), "must fail closed on -outfmt 11");

    // Unknown flag
    let r = Command::new(bin_path())
        .args(["-query", q.to_str().unwrap(), "-subject", q.to_str().unwrap(), "-bogus_flag", "1"])
        .output()
        .unwrap();
    assert!(!r.status.success(), "must fail closed on unknown flag");

    // Missing file
    let r = Command::new(bin_path())
        .args(["-query", "/nonexistent/file.faa", "-subject", q.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r.status.success(), "must fail closed on missing query");

    // Malformed FASTA
    let bad = d.join("bad.faa");
    fs::write(&bad, "NOT_A_FASTA_HEADER\nMKTLL\n").unwrap();
    let r = Command::new(bin_path())
        .args(["-query", bad.to_str().unwrap(), "-subject", q.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r.status.success(), "must fail closed on malformed FASTA");

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn iterative_psiblast_and_ascii_pssm_roundtrip_and_determinism() {
    let d = scratch_dir("iter");
    let q = d.join("q.faa");
    let s = d.join("s.faa");
    let out1 = d.join("out_1t.tsv");
    let out4 = d.join("out_4t.tsv");
    let pssm_out = d.join("q.pssm");
    let out_inpssm = d.join("out_inpssm.tsv");
    let msa = d.join("q.msa");
    let out_msa = d.join("out_msa.tsv");

    fs::write(
        &q,
        ">q1 test enzyme\nMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM\n",
    )
    .unwrap();
    fs::write(
        &s,
        ">s1 exact\nMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM\n\
         >s2 close\nMKTLLVFLAGLVAAQAPQSTVGYWVNDRKPGHCFYWMKTLLVFLAGLVAAQAPQSTVGYWVNDRKPGHCFYWM\n\
         >s3 remote\nMKTVLIFVGGLVAAQAPESTVGFWLNDRKPGHCFYFMKTVLIFVGGLVAAQAPESTVGFWLNDRKPGHCFYF\n\
         >s4 unrelated\nDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD\n",
    )
    .unwrap();

    // 3 iterations, 1 thread + ASCII PSSM
    let r1 = Command::new(bin_path())
        .args([
            "-query", q.to_str().unwrap(),
            "-subject", s.to_str().unwrap(),
            "-num_iterations", "3",
            "-outfmt", "6 std qlen slen qcovs qcovhsp btop stitle qtitle",
            "-out", out1.to_str().unwrap(),
            "-out_ascii_pssm", pssm_out.to_str().unwrap(),
            "-save_pssm_after_last_round",
            "-num_threads", "1",
        ])
        .output()
        .unwrap();
    assert!(r1.status.success(), "stderr: {}", String::from_utf8_lossy(&r1.stderr));

    // 3 iterations, 4 threads -> byte-exact match!
    let r4 = Command::new(bin_path())
        .args([
            "-query", q.to_str().unwrap(),
            "-subject", s.to_str().unwrap(),
            "-num_iterations", "3",
            "-outfmt", "6 std qlen slen qcovs qcovhsp btop stitle qtitle",
            "-out", out4.to_str().unwrap(),
            "-num_threads", "4",
        ])
        .output()
        .unwrap();
    assert!(r4.status.success());
    assert_eq!(fs::read(&out1).unwrap(), fs::read(&out4).unwrap(), "1t vs 4t byte mismatch");

    let tsv = fs::read_to_string(&out1).unwrap();
    assert!(tsv.contains("s1") && tsv.contains("s2") && tsv.contains("s3"));
    assert!(tsv.contains("Search has CONVERGED!"));

    // Verify ASCII PSSM format and feed back into -in_pssm
    let pssm_txt = fs::read_to_string(&pssm_out).unwrap();
    assert!(pssm_txt.contains("Last position-specific scoring matrix computed"));
    assert!(pssm_txt.contains("PSI Ungapped"));

    let r_pssm = Command::new(bin_path())
        .args([
            "-in_pssm", pssm_out.to_str().unwrap(),
            "-subject", s.to_str().unwrap(),
            "-outfmt", "7",
            "-out", out_inpssm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(r_pssm.status.success(), "stderr: {}", String::from_utf8_lossy(&r_pssm.stderr));
    let f7 = fs::read_to_string(&out_inpssm).unwrap();
    assert!(f7.contains("# PSIBLAST 2.9.0+") && f7.contains("s1"));

    // Verify -in_msa
    fs::write(
        &msa,
        ">m1\nMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM\n>m2\nMKTLLVFLAGLVAAQAPQSTVGYWVNDRKPGHCFYWM\n",
    )
    .unwrap();
    let r_msa = Command::new(bin_path())
        .args([
            "-in_msa", msa.to_str().unwrap(),
            "-subject", s.to_str().unwrap(),
            "-outfmt", "6",
            "-out", out_msa.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(r_msa.status.success(), "stderr: {}", String::from_utf8_lossy(&r_msa.stderr));
    assert!(fs::read_to_string(&out_msa).unwrap().contains("s1"));

    let _ = fs::remove_dir_all(&d);
}

use std::path::PathBuf;
use std::process::Command;

use star_fast::simd;

#[test]
fn test_simd_kernels_basic() {
    let a = [0u8, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
    let mut b = a;
    assert_eq!(simd::lcp_len(&a, &b), a.len());
    b[20] = 3;
    assert_eq!(simd::lcp_len(&a, &b), 20);
    b[5] = 4; // N breaks exact seed LCP
    assert_eq!(simd::lcp_len(&a, &b), 5);

    let (sc, m, mm, n) = simd::ungapped_score(&a, &b);
    assert_eq!(n, 1);
    assert_eq!(mm, 1);
    assert_eq!(m, (a.len() - 2) as u32);
    assert_eq!(sc, (m as i32) - (mm as i32));

    let mut rc = Vec::new();
    simd::revcomp_enc_into(&a, &mut rc);
    assert_eq!(rc.len(), a.len());
    assert_eq!(rc[0], 0); // RC of 3 (T) is 0 (A)
    assert_eq!(rc[rc.len() - 1], 3); // RC of 0 (A) is 3 (T)

    // Banded SW with 2bp deletion in read
    let ref_seq: Vec<u8> = (0..40).map(|i| (i % 4) as u8).collect();
    let mut qry_seq = ref_seq[..18].to_vec();
    qry_seq.extend_from_slice(&ref_seq[20..38]);
    let (sw_sc, q_end, r_end) = simd::banded_sw(&qry_seq, &ref_seq, 10, -2, -2, -2, -2);
    // 36 matches - (del_open 2 + 2*del_base 4) = 30
    assert_eq!(sw_sc, 30);
    assert_eq!(q_end, 36);
    assert_eq!(r_end, 38);
}

#[test]
fn test_fail_closed_cli() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_star-fast"));
    // Unknown flag
    let out = Command::new(&bin)
        .args(["--bogusFlag", "123"])
        .output()
        .unwrap();
    assert!(!out.status.success());

    // Missing genome index
    let out2 = Command::new(&bin)
        .args([
            "--runMode",
            "alignReads",
            "--genomeDir",
            "/var/tmp/nonexistent_star_fast_idx_xyz",
            "--readFilesIn",
            "/var/tmp/nonexistent_star_fast_reads.fq",
        ])
        .output()
        .unwrap();
    assert!(!out2.status.success());

    // --version prints star-fast 0.3.0 (STAR 2.7.1a)
    let out3 = Command::new(&bin).arg("--version").output().unwrap();
    assert!(out3.status.success());
    let ver = String::from_utf8_lossy(&out3.stdout);
    assert!(ver.contains("0.3.0") && ver.contains("2.7.1a"), "unexpected --version: {ver}");
}

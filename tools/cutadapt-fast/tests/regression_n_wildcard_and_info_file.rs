use std::fs;
use std::process::Command;

#[test]
fn test_info_file_created_and_matches_cutadapt_tsv() {
    let bin = env!("CARGO_BIN_EXE_cutadapt-fast");
    let dir = std::env::temp_dir().join(format!(
        "cutadapt_fast_info_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let in_fq = dir.join("in.fq");
    let out1_fq = dir.join("out1.fq");
    let out4_fq = dir.join("out4.fq");
    let info1 = dir.join("info1.tsv");
    let info4 = dir.join("info4.tsv");

    let fq_content = concat!(
        "@r1 extra\n",
        "AAAAACGTACGTTTTT\n",
        "+\n",
        "IIIIIIIIIIIIIIII\n",
        "@r2 untrimmed\n",
        "CCCCCCCCCCCCCCCC\n",
        "+\n",
        "JJJJJJJJJJJJJJJJ\n",
    );
    fs::write(&in_fq, fq_content).unwrap();

    for (cores, out_fq, info_p) in [
        ("1", &out1_fq, &info1),
        ("4", &out4_fq, &info4),
    ] {
        let status = Command::new(bin)
            .args([
                "-j",
                cores,
                "-a",
                "AD1=ACGTACGT",
                "--info-file",
                info_p.to_str().unwrap(),
                "-o",
                out_fq.to_str().unwrap(),
                in_fq.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "cutadapt-fast -j {} failed", cores);
        assert!(info_p.exists(), "info-file was not created for -j {}", cores);
    }

    let tsv1 = fs::read_to_string(&info1).unwrap();
    let tsv4 = fs::read_to_string(&info4).unwrap();
    assert_eq!(tsv1, tsv4, "-j 1 and -j 4 info-file output diverged");

    let expected = concat!(
        "r1 extra\t0\t4\t12\tAAAA\tACGTACGT\tTTTT\tAD1\tIIII\tIIIIIIII\tIIII\n",
        "r2 untrimmed\t-1\tCCCCCCCCCCCCCCCC\tJJJJJJJJJJJJJJJJ\n",
    );
    assert_eq!(tsv1, expected);

    // Also verify linked adapter ;1 / ;2 info-file output and 5p/3p N-wildcard CLI
    let in_linked = dir.join("linked.fq");
    let out_linked = dir.join("linked_out.fq");
    let info_linked = dir.join("linked.info.tsv");
    fs::write(
        &in_linked,
        "@rL\nACGTACGTGGGGGGTTTTGGGG\n+\nIIIIIIIIIIIIIIIIIIIIII\n",
    )
    .unwrap();
    let status = Command::new(bin)
        .args([
            "-a",
            "L1=ACGTACGT...TTTTGGGG",
            "--info-file",
            info_linked.to_str().unwrap(),
            "-o",
            out_linked.to_str().unwrap(),
            in_linked.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let linked_tsv = fs::read_to_string(&info_linked).unwrap();
    let expected_linked = concat!(
        "rL\t0\t0\t8\t\tACGTACGT\tGGGGGGTTTTGGGG\tL1;1\t\tIIIIIIII\tIIIIIIIIIIIIII\n",
        "rL\t0\t6\t14\tGGGGGG\tTTTTGGGG\t\tL1;2\tIIIIII\tIIIIIIII\t\n",
    );
    assert_eq!(linked_tsv, expected_linked);

    let _ = fs::remove_dir_all(&dir);
}

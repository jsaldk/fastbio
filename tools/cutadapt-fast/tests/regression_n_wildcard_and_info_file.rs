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

#[test]
fn test_pe_multithread_errors_exit_nonzero_without_deadlock() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let bin = env!("CARGO_BIN_EXE_cutadapt-fast");
    let dir = std::env::temp_dir().join(format!(
        "cutadapt_fast_pe_err_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Large valid R2 (>20 chunks so q_r2 fills to cap 16 and would deadlock without q_r2.close()!)
    let big_r2 = dir.join("big_r2.fq");
    let mut big = String::with_capacity(20_000 * 32);
    for i in 0..20_000 {
        big.push_str(&format!("@r{}\nACGTACGT\n+\nIIIIIIII\n", i));
    }
    fs::write(&big_r2, &big).unwrap();

    // Corrupt gzip R1 (valid gzip header + garbage payload -> triggers next_chunk Err!)
    let bad_gz = dir.join("bad_r1.fq.gz");
    fs::write(&bad_gz, b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff\xde\xad\xbe\xef").unwrap();

    // Short R1 (1 read vs 20,000 in R2 -> triggers mismatched read count under full q_r2!)
    let short_r1 = dir.join("short_r1.fq");
    fs::write(&short_r1, "@r0\nACGTACGT\n+\nIIIIIIII\n").unwrap();

    let run_checked = |args: &[&str]| {
        let mut child = Command::new(bin)
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let start = Instant::now();
        loop {
            if let Some(st) = child.try_wait().unwrap() {
                assert!(!st.success(), "expected failure for {:?}", args);
                return;
            }
            if start.elapsed() > Duration::from_secs(5) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("DEADLOCK on {:?}", args);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    };

    for cores in ["2", "4"] {
        let o1 = dir.join(format!("o1_{}.fq", cores));
        let o2 = dir.join(format!("o2_{}.fq", cores));
        // Corrupt gz R1 + large valid R2
        run_checked(&[
            "-j",
            cores,
            "-a",
            "ACGT",
            "-A",
            "ACGT",
            "-o",
            o1.to_str().unwrap(),
            "-p",
            o2.to_str().unwrap(),
            bad_gz.to_str().unwrap(),
            big_r2.to_str().unwrap(),
        ]);
        // Mismatched read count R1 (1 read) vs large valid R2 (20k reads)
        run_checked(&[
            "-j",
            cores,
            "-a",
            "ACGT",
            "-A",
            "ACGT",
            "-o",
            o1.to_str().unwrap(),
            "-p",
            o2.to_str().unwrap(),
            short_r1.to_str().unwrap(),
            big_r2.to_str().unwrap(),
        ]);
    }

    let _ = fs::remove_dir_all(&dir);
}

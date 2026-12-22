use std::fs;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn run_with_timeout(bin: &str, args: &[&str], timeout: Duration) -> i32 {
    let mut child = Command::new(bin)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn trimmomatic-fast");

    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            return status.code().unwrap_or(-1);
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "DEADLOCK: trimmomatic-fast {:?} exceeded {:?}",
                args, timeout
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn test_malformed_fastq_exits_nonzero_without_deadlock_se_and_pe() {
    let bin = env!("CARGO_BIN_EXE_trimmomatic-fast");
    let dir = std::env::temp_dir().join(format!(
        "trimmomatic_fast_deadlock_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let bad_len = dir.join("bad_len.fq");
    let bad_hdr = dir.join("bad_hdr.fq");
    let bad_eof = dir.join("bad_eof.fq");
    let good = dir.join("good.fq");
    let mid_bad = dir.join("mid_bad.fq");
    let mid_good = dir.join("mid_good.fq");

    fs::write(&bad_len, "@r1\nACGTACGT\n+\nIIII\n").unwrap();
    fs::write(&bad_hdr, ">r1\nACGTACGT\n+\nIIIIIIII\n").unwrap();
    fs::write(&bad_eof, "@r1\nACGTACGT\n+\n").unwrap();
    fs::write(&good, "@r1\nACGTACGT\n+\nIIIIIIII\n").unwrap();

    // Multi-chunk fixture (>10,000 valid records followed by a malformed record) to exercise full queues
    let mut big_good = String::with_capacity(12_000 * 32);
    for i in 0..12_000 {
        big_good.push_str(&format!("@r{}\nACGTACGT\n+\nIIIIIIII\n", i));
    }
    fs::write(&mid_good, &big_good).unwrap();
    let mut big_bad = big_good;
    big_bad.push_str("@r_corrupt\nACGTACGT\n+\nIII\n");
    fs::write(&mid_bad, &big_bad).unwrap();

    let timeout = Duration::from_secs(5);

    for threads in ["1", "2", "4"] {
        for (label, bad_file) in [
            ("len_mismatch", &bad_len),
            ("bad_header", &bad_hdr),
            ("trunc_eof", &bad_eof),
            ("mid_file_bad", &mid_bad),
        ] {
            let out_se = dir.join(format!("se_{}_{}.fq", label, threads));
            let rc = run_with_timeout(
                bin,
                &[
                    "SE",
                    "-threads",
                    threads,
                    "-phred33",
                    bad_file.to_str().unwrap(),
                    out_se.to_str().unwrap(),
                    "MINLEN:4",
                ],
                timeout,
            );
            assert_ne!(
                rc, 0,
                "SE {} -threads {} unexpectedly succeeded",
                label, threads
            );
        }

        // PE: bad R1 + good R2, good R1 + bad R2, and mid-file bad R1 + large valid R2 (queue backpressure!)
        let pe_cases = [
            ("r1_bad", &bad_len, &good),
            ("r2_bad", &good, &bad_len),
            ("r1_mid_bad", &mid_bad, &mid_good),
            ("r2_mid_bad", &mid_good, &mid_bad),
            ("r1_bad_vs_big_r2", &bad_len, &mid_good),
        ];
        for (label, f1, f2) in pe_cases {
            let p1 = dir.join(format!("pe_{}_{}_1p.fq", label, threads));
            let u1 = dir.join(format!("pe_{}_{}_1u.fq", label, threads));
            let p2 = dir.join(format!("pe_{}_{}_2p.fq", label, threads));
            let u2 = dir.join(format!("pe_{}_{}_2u.fq", label, threads));
            let rc = run_with_timeout(
                bin,
                &[
                    "PE",
                    "-threads",
                    threads,
                    "-phred33",
                    f1.to_str().unwrap(),
                    f2.to_str().unwrap(),
                    p1.to_str().unwrap(),
                    u1.to_str().unwrap(),
                    p2.to_str().unwrap(),
                    u2.to_str().unwrap(),
                    "MINLEN:4",
                ],
                timeout,
            );
            assert_ne!(
                rc, 0,
                "PE {} -threads {} unexpectedly succeeded",
                label, threads
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

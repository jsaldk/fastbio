use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_seqkit-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "seqkit_fast_it_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn varlen_l_minus_2_and_q10_plus_fastq() {
    let dir = temp_dir("varlen_q10");
    let fq = dir.join("varlen.fq");
    let mut f = fs::File::create(&fq).unwrap();

    // Reads shrinking L -> L-2 with Q=10 ('+') and '@' quality lines
    let mut seq_len = 200usize;
    let mut expected_seqs = 0u64;
    let mut expected_sum = 0u64;
    for i in 0..80 {
        let bases = b"ACGTACGTNN";
        let mut seq = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            seq.push(bases[(i + k) % bases.len()]);
        }
        let qchar = if i % 3 == 0 {
            b'+' // Q=10
        } else if i % 3 == 1 {
            b'@' // Q=31
        } else {
            b'I' // Q=40
        };
        let qual = vec![qchar; seq_len];
        writeln!(f, "@read_{} len={}", i, seq_len).unwrap();
        f.write_all(&seq).unwrap();
        f.write_all(b"\n+\n").unwrap();
        f.write_all(&qual).unwrap();
        f.write_all(b"\n").unwrap();

        expected_seqs += 1;
        expected_sum += seq_len as u64;
        if seq_len >= 12 {
            seq_len -= 2;
        }
    }
    drop(f);

    for threads in ["1", "4"] {
        let out = Command::new(bin_path())
            .args(["stats", "-a", "-T", "-j", threads, fq.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8(out.stdout).unwrap();
        let line = stdout.lines().nth(1).unwrap();
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols[1], "FASTQ");
        assert_eq!(cols[3].parse::<u64>().unwrap(), expected_seqs);
        assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum);
    }

    // Verify seq -rp preserves all 80 reads cleanly
    let out = Command::new(bin_path())
        .args(["seq", "-r", "-p", "-j", "4", fq.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let lines: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), (expected_seqs * 4) as usize);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_fastq_fails_fast_without_deadlock() {
    let dir = temp_dir("malformed_fq");

    // Case 1: len(seq) != len(qual) after many valid records (multi-chunk trigger)
    let mismatch_fq = dir.join("mismatch.fq");
    {
        let mut f = fs::File::create(&mismatch_fq).unwrap();
        for i in 0..8000 {
            writeln!(f, "@r{}", i).unwrap();
            writeln!(f, "{}", "ACGT".repeat(30)).unwrap();
            writeln!(f, "+").unwrap();
            writeln!(f, "{}", "I".repeat(120)).unwrap();
        }
        writeln!(f, "@bad").unwrap();
        writeln!(f, "ACGTACGT").unwrap();
        writeln!(f, "+").unwrap();
        writeln!(f, "IIII").unwrap();
    }

    // Case 2: truncated record at EOF
    let trunc_fq = dir.join("trunc.fq");
    {
        let mut f = fs::File::create(&trunc_fq).unwrap();
        for i in 0..8000 {
            writeln!(f, "@r{}", i).unwrap();
            writeln!(f, "{}", "ACGT".repeat(30)).unwrap();
            writeln!(f, "+").unwrap();
            writeln!(f, "{}", "I".repeat(120)).unwrap();
        }
        writeln!(f, "@trunc").unwrap();
        writeln!(f, "ACGTACGT").unwrap();
        writeln!(f, "+").unwrap();
    }

    for path in [&mismatch_fq, &trunc_fq] {
        for threads in ["1", "2", "4"] {
            for subcmd in [&["stats", "-a", "-T"][..], &["seq", "-r", "-p"][..], &["fq2fa"][..], &["rmdup", "-s"][..]] {
                let t0 = Instant::now();
                let mut cmd = Command::new(bin_path());
                cmd.args(subcmd).args(["-j", threads, path.to_str().unwrap()]);
                let out = cmd.output().unwrap();
                let elapsed = t0.elapsed();
                assert!(
                    !out.status.success(),
                    "expected non-zero exit for {:?} -j {} on {:?}",
                    subcmd, threads, path
                );
                assert!(
                    elapsed < Duration::from_secs(2),
                    "took {:?} (possible deadlock) for {:?} -j {}",
                    elapsed, subcmd, threads
                );
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_fq_gz_fails_fast_without_deadlock() {
    let dir = temp_dir("corrupt_gz");
    let gz_path = dir.join("corrupt.fq.gz");
    {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        for i in 0..10000 {
            writeln!(enc, "@r{}\n{}\n+\n{}", i, "ACGT".repeat(30), "I".repeat(120)).unwrap();
        }
        let mut bytes = enc.finish().unwrap();
        // Truncate mid-stream and flip bytes to corrupt deflate stream & trailer
        let half = bytes.len() / 2;
        bytes.truncate(half);
        if half > 20 {
            bytes[half - 5] ^= 0xFF;
            bytes[half - 3] ^= 0xAA;
        }
        fs::write(&gz_path, &bytes).unwrap();
    }

    for threads in ["1", "2", "4"] {
        for subcmd in [&["stats", "-a", "-T"][..], &["seq", "-r", "-p"][..], &["fx2tab", "-l", "-g"][..], &["grep", "-s", "-p", "ACGT"][..]] {
            let t0 = Instant::now();
            let out = Command::new(bin_path())
                .args(subcmd)
                .args(["-j", threads, gz_path.to_str().unwrap()])
                .output()
                .unwrap();
            let elapsed = t0.elapsed();
            assert!(
                !out.status.success(),
                "expected failure on corrupt .fq.gz for {:?} -j {}",
                subcmd, threads
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "corrupt .fq.gz took {:?} for {:?} -j {}",
                elapsed, subcmd, threads
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn determinism_threads_and_simd_dispatch() {
    let dir = temp_dir("det");
    let fq = dir.join("big.fq");
    {
        let mut f = fs::File::create(&fq).unwrap();
        for i in 0..8000 {
            let seq = format!(
                "{}{}{}",
                if i % 2 == 0 { "ACGTacgt" } else { "GGCCttaa" },
                "ACGTRYMKWSBDHVN".repeat(4),
                if i % 5 == 0 { "ATGCGTAACTAG" } else { "CCGGAATTCCGG" }
            );
            let qual = "I5+!@HJI".repeat(seq.len() / 8 + 1);
            writeln!(f, "@read_{} desc={}", i, i % 7).unwrap();
            writeln!(f, "{}", seq).unwrap();
            writeln!(f, "+").unwrap();
            writeln!(f, "{}", &qual[..seq.len()]).unwrap();
        }
    }

    let cmds: Vec<Vec<&str>> = vec![
        vec!["stats", "-a", "-T"],
        vec!["seq", "-r", "-p"],
        vec!["seq", "-u"],
        vec!["fx2tab", "-H", "-l", "-g", "-G", "-q"],
        vec!["fq2fa", "-w", "60"],
        vec!["grep", "-s", "-p", "ATGCGTAACTAG"],
        vec!["rmdup", "-s", "--quiet"],
        vec!["translate", "-f", "6", "-F"],
        vec!["sliding", "-W", "25", "-s", "15"],
        vec!["locate", "-p", "ATGCGTAACTAG", "-P"],
    ];

    for c in &cmds {
        let out_1_scalar = Command::new(bin_path())
            .env("SEQKIT_SIMD", "scalar")
            .args(c)
            .args(["-j", "1", fq.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(out_1_scalar.status.success(), "{:?} stderr: {}", c, String::from_utf8_lossy(&out_1_scalar.stderr));

        let out_8_avx2 = Command::new(bin_path())
            .env("SEQKIT_SIMD", "avx2")
            .args(c)
            .args(["-j", "8", fq.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(out_8_avx2.status.success(), "{:?} stderr: {}", c, String::from_utf8_lossy(&out_8_avx2.stderr));

        assert_eq!(
            out_1_scalar.stdout, out_8_avx2.stdout,
            "mismatch between scalar/-j1 and avx2/-j8 for {:?}",
            c
        );
    }

    // Parallel .fq.gz output determinism
    let gz1 = dir.join("out1.fq.gz");
    let gz8 = dir.join("out8.fq.gz");
    assert!(Command::new(bin_path())
        .args(["seq", "-r", "-p", "-j", "1", "-o", gz1.to_str().unwrap(), fq.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["seq", "-r", "-p", "-j", "8", "-o", gz8.to_str().unwrap(), fq.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read(&gz1).unwrap(), fs::read(&gz8).unwrap());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bt_bugs_12a_through_12e_regressions() {
    let dir = temp_dir("bt12");

    // #12A: subseq --chr filters strictly to matching ID with -r and formats >chr_s-e chr
    let fa = dir.join("multi.fa");
    fs::write(&fa, ">chr1\nACGTACGTACGTACGT\n>chr10 desc\nTTTTGGGGCCCCAAAA\n").unwrap();
    let out = Command::new(bin_path())
        .args(["subseq", "--chr", "chr10", "-r", "2:12", fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        ">chr10_2-12 chr10\nTTTGGGGCCCC\n"
    );

    // #12B: seq -s prints unwrapped 1 line per sequence even for >60bp FASTA
    let long_fa = dir.join("long.fa");
    let seq120 = "ACGT".repeat(30);
    fs::write(&long_fa, format!(">s1\n{}\n", seq120)).unwrap();
    let out = Command::new(bin_path())
        .args(["seq", "-s", long_fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), format!("{}\n", seq120));

    // #12C: sliding -W 10 -s 7 -g on 30bp emits final tail window 29-30
    let s30 = dir.join("s30.fa");
    fs::write(&s30, ">chr1\nACGTACGTACACGTACGTACACGTACGTAC\n").unwrap();
    let out = Command::new(bin_path())
        .args(["sliding", "-W", "10", "-s", "7", "-g", s30.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let txt = String::from_utf8(out.stdout).unwrap();
    assert!(txt.contains(">chr1_sliding:29-30\nAC\n"), "missing tail window: {}", txt);

    // #12D: rmdup -s and common -s preserve RNA U distinct from DNA T
    let d_fa = dir.join("dna.fa");
    let r_fa = dir.join("rna.fa");
    let m_fa = dir.join("mix.fa");
    fs::write(&d_fa, ">d\nATGAAATAG\n").unwrap();
    fs::write(&r_fa, ">r\nAUGAAAUAG\n").unwrap();
    fs::write(&m_fa, ">d\nATGAAATAG\n>r\nAUGAAAUAG\n").unwrap();
    let out = Command::new(bin_path())
        .args(["rmdup", "-s", "-q", m_fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        ">d\nATGAAATAG\n>r\nAUGAAAUAG\n"
    );
    let out = Command::new(bin_path())
        .args(["common", "-s", d_fa.to_str().unwrap(), r_fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty(), "RNA must not match DNA in common -s");

    // #12E: fx2tab -G half-away-from-zero (3.125 -> 3.13) and subseq -r -10:-1 on 2bp -> empty seq
    let skew_fa = dir.join("skew.fa");
    let skew_seq = format!("{}{}{}", "G".repeat(33), "C".repeat(31), "A".repeat(86));
    fs::write(&skew_fa, format!(">s\n{}\n", skew_seq)).unwrap();
    let out = Command::new(bin_path())
        .args(["fx2tab", "-n", "-G", skew_fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "s\t3.13\n");

    let tiny_fa = dir.join("tiny.fa");
    fs::write(&tiny_fa, ">tiny\nAT\n").unwrap();
    let out = Command::new(bin_path())
        .args(["subseq", "-r", "-10:-1", tiny_fa.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), ">tiny\n\n");

    let _ = fs::remove_dir_all(&dir);
}

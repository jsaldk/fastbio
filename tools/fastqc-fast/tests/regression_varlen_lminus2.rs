use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::process::Command;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_fastqc-fast")
}

#[test]
fn test_varlen_l_minus_2_and_plus_qual_no_crash_or_corruption() {
    let dir = std::env::temp_dir().join(format!(
        "fastqc_fast_lminus2_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Exact 44-byte L=10 -> L=8 reproducer + 100->98, 150->148, and Q=10 ('+') start quality
    let cases = [
        (
            "l10_to_8",
            "@r1\nAAAAAAAAAA\n+\nIIIIIIIIII\n@r2\nCCCCCCCC\n+\nIIIIIIII\n".to_string(),
            2usize,
            "8-10",
            44usize,
        ),
        (
            "l10_to_8_plus_qual",
            // Quality of r2 starts with '+' (Phred Q=10): would silently corrupt under speculative skip!
            "@r1\nAAAAAAAAAA\n+\nIIIIIIIIII\n@r2\nCCCCCCCC\n+\n+IIIIIII\n".to_string(),
            2usize,
            "8-10",
            44usize,
        ),
        (
            "l150_to_148_plus_qual",
            format!(
                "@r1\n{}\n+\n{}\n@r2\n{}\n+\n+{}\n",
                "A".repeat(150),
                "I".repeat(150),
                "G".repeat(148),
                "I".repeat(147),
            ),
            2usize,
            "148-150",
            49usize,
        ),
    ];

    for (name, content, expected_n, expected_len_range, expected_gc) in cases {
        let fq = dir.join(format!("{}.fastq", name));
        let fq_gz = dir.join(format!("{}.fastq.gz", name));
        fs::write(&fq, &content).unwrap();
        let mut enc = GzEncoder::new(fs::File::create(&fq_gz).unwrap(), Compression::fast());
        enc.write_all(content.as_bytes()).unwrap();
        enc.finish().unwrap();

        for (tag, path) in [("raw", &fq), ("gz", &fq_gz)] {
            for threads in ["1", "4"] {
                let outdir = dir.join(format!("out_{}_{}_{}", name, tag, threads));
                fs::create_dir_all(&outdir).unwrap();
                let out = Command::new(bin_path())
                    .args([
                        "-q",
                        "--extract",
                        "-t",
                        threads,
                        "-o",
                        outdir.to_str().unwrap(),
                        path.to_str().unwrap(),
                    ])
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "failed on {} {} -t {}: {}",
                    name,
                    tag,
                    threads,
                    String::from_utf8_lossy(&out.stderr)
                );
                let data = fs::read_to_string(
                    outdir.join(format!("{}_fastqc/fastqc_data.txt", name)),
                )
                .unwrap();
                assert!(
                    data.contains(&format!("Total Sequences\t{}\n", expected_n)),
                    "{} {} t={} wrong Total Sequences:\n{}",
                    name,
                    tag,
                    threads,
                    &data[..data.len().min(400)]
                );
                assert!(
                    data.contains(&format!("Sequence length\t{}\n", expected_len_range)),
                    "{} {} t={} wrong Sequence length (possible silent corruption):\n{}",
                    name,
                    tag,
                    threads,
                    &data[..data.len().min(400)]
                );
                assert!(
                    data.contains(&format!("%GC\t{}\n", expected_gc)),
                    "{} {} t={} wrong %GC:\n{}",
                    name,
                    tag,
                    threads,
                    &data[..data.len().min(400)]
                );
            }
        }
    }

    // Large multi-chunk variable-length FASTQ (12,000 reads with frequent L->L-2 transitions and Q=10 '+' quals)
    let big_fq = dir.join("big_varlen.fastq");
    let big_gz = dir.join("big_varlen.fastq.gz");
    let mut big = String::with_capacity(12_000 * 240);
    let lens = [150usize, 148, 100, 98, 76, 74, 52, 50, 32, 30, 10, 8];
    for i in 0..12_000 {
        let l = lens[i % lens.len()];
        let seq = if i % 2 == 0 {
            "A".repeat(l)
        } else {
            "C".repeat(l)
        };
        let qual = if i % 3 == 0 {
            format!("+{}", "I".repeat(l - 1))
        } else {
            "I".repeat(l)
        };
        big.push_str(&format!("@read_{}\n{}\n+\n{}\n", i, seq, qual));
    }
    fs::write(&big_fq, &big).unwrap();
    let mut enc = GzEncoder::new(fs::File::create(&big_gz).unwrap(), Compression::fast());
    enc.write_all(big.as_bytes()).unwrap();
    enc.finish().unwrap();

    for (tag, path) in [("raw", &big_fq), ("gz", &big_gz)] {
        let o1 = dir.join(format!("big_{}_t1", tag));
        let o4 = dir.join(format!("big_{}_t4", tag));
        fs::create_dir_all(&o1).unwrap();
        fs::create_dir_all(&o4).unwrap();
        for (t, od) in [("1", &o1), ("4", &o4)] {
            let st = Command::new(bin_path())
                .args([
                    "-q",
                    "--extract",
                    "-t",
                    t,
                    "-o",
                    od.to_str().unwrap(),
                    path.to_str().unwrap(),
                ])
                .status()
                .unwrap();
            assert!(st.success(), "big varlen {} -t {} failed", tag, t);
        }
        let d1 = fs::read_to_string(o1.join("big_varlen_fastqc/fastqc_data.txt")).unwrap();
        let d4 = fs::read_to_string(o4.join("big_varlen_fastqc/fastqc_data.txt")).unwrap();
        assert_eq!(d1, d4, "big varlen {} -t 1 vs -t 4 diverged", tag);
        assert!(d1.contains("Total Sequences\t12000\n"));
        assert!(d1.contains("Sequence length\t8-150\n"));
    }

    let _ = fs::remove_dir_all(&dir);
}

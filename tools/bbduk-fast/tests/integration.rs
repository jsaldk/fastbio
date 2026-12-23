use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_bbduk-fast")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let mut p = std::env::temp_dir();
        p.push(format!("bbduk_fast_test_{}_{}_{}", tag, pid, id));
        fs::create_dir_all(&p).expect("create temp test dir");
        Self { path: p }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_gz(path: &PathBuf, data: &[u8]) {
    let f = fs::File::create(path).expect("create gz");
    let mut enc = GzEncoder::new(f, Compression::fast());
    enc.write_all(data).expect("write gz");
    enc.finish().expect("finish gz");
}

fn read_gz(path: &PathBuf) -> Vec<u8> {
    let f = fs::File::open(path).expect("open gz");
    let mut dec = MultiGzDecoder::new(f);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).expect("decompress gz");
    out
}

#[test]
fn test_varlen_l_minus_2_and_q10_plus_sign() {
    let dir = TempDir::new("varlen_q10");
    let inp = dir.file("in.fq");
    let out = dir.file("out.fq");

    // Mix of lengths L -> L-2 -> L+5 and Phred Q=10 ('+' = ASCII 43) quality strings!
    // Speculative fixed-length newline skipping or naive '+' scanning would break this.
    let mut fq = String::new();
    let seq1 = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"; // len 40
    let qual1 = "+".repeat(40); // all Q=10 ('+')!
    let seq2 = "TGCATGCATGCATGCATGCATGCATGCATGCATGCATG"; // len 38 (L - 2)
    let qual2 = "+I+I+I+I+I+I+I+I+I+I+I+I+I+I+I+I+I+I+I"; // starts with '+'
    let seq3 = "GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAG"; // len 45
    let qual3 = "I".repeat(45);

    for i in 0..200 {
        fq.push_str(&format!("@r{}_a\n{}\n+comment_a\n{}\n", i, seq1, qual1));
        fq.push_str(&format!("@r{}_b\n{}\n+\n{}\n", i, seq2, qual2));
        fq.push_str(&format!("@r{}_c\n{}\n+\n{}\n", i, seq3, qual3));
    }
    fs::write(&inp, &fq).unwrap();

    let st = Command::new(bin_path())
        .args([
            "-Xmx4g",
            "-da",
            "-eoom",
            &format!("in={}", inp.display()),
            &format!("out={}", out.display()),
            "minlen=10",
            "t=4",
        ])
        .status()
        .expect("run bbduk-fast");
    assert!(st.success());

    let res = fs::read_to_string(&out).unwrap();
    let lines: Vec<&str> = res.lines().collect();
    assert_eq!(lines.len(), 600 * 4);
    assert_eq!(lines[0], "@r0_a");
    assert_eq!(lines[1], seq1);
    assert_eq!(lines[2], "+");
    assert_eq!(lines[3], qual1);
    assert_eq!(lines[4], "@r0_b");
    assert_eq!(lines[5], seq2);
    assert_eq!(lines[7], qual2);
    assert_eq!(lines[8], "@r0_c");
    assert_eq!(lines[9], seq3);
    assert_eq!(lines[11], qual3);
}

#[test]
fn test_fail_fast_malformed_fastq_and_corrupt_gz_se_and_pe() {
    let dir = TempDir::new("failfast");

    // 1. Malformed FASTQ (truncated / bad quality length after several valid chunks)
    let bad_fq = dir.file("bad.fq");
    let good_fq = dir.file("good.fq");
    let mut good_data = String::new();
    for i in 0..5000 {
        good_data.push_str(&format!(
            "@read_{}\nACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n",
            i
        ));
    }
    let mut bad_data = good_data.clone();
    bad_data.push_str("@bad_read\nACGTACGTACGT\n+\nIII\n"); // length mismatch!
    fs::write(&good_fq, &good_data).unwrap();
    fs::write(&bad_fq, &bad_data).unwrap();

    // 2. Corrupt .fq.gz (valid gzip header followed by garbage / truncated deflate)
    let corrupt_gz = dir.file("corrupt.fq.gz");
    let good_gz = dir.file("good.fq.gz");
    write_gz(&good_gz, good_data.as_bytes());
    let mut raw_gz = fs::read(&good_gz).unwrap();
    let trunc_len = (raw_gz.len() / 2).max(20);
    raw_gz.truncate(trunc_len);
    for b in raw_gz.iter_mut().skip(15) {
        *b ^= 0xA5;
    }
    fs::write(&corrupt_gz, &raw_gz).unwrap();

    for threads in [2, 4] {
        // SE malformed FASTQ
        let out_se = dir.file(&format!("se_bad_t{}.fq", threads));
        let t0 = Instant::now();
        let out = Command::new(bin_path())
            .args([
                &format!("in={}", bad_fq.display()),
                &format!("out={}", out_se.display()),
                &format!("t={}", threads),
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "SE malformed FASTQ must fail at t={}", threads);
        assert!(t0.elapsed().as_secs_f64() < 2.0, "SE malformed FASTQ hung at t={}", threads);

        // PE malformed FASTQ
        let out_p1 = dir.file(&format!("pe_bad1_t{}.fq", threads));
        let out_p2 = dir.file(&format!("pe_bad2_t{}.fq", threads));
        let t0 = Instant::now();
        let out = Command::new(bin_path())
            .args([
                &format!("in={}", good_fq.display()),
                &format!("in2={}", bad_fq.display()),
                &format!("out={}", out_p1.display()),
                &format!("out2={}", out_p2.display()),
                &format!("t={}", threads),
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "PE malformed FASTQ must fail at t={}", threads);
        assert!(t0.elapsed().as_secs_f64() < 2.0, "PE malformed FASTQ hung at t={}", threads);

        // SE corrupt .fq.gz
        let out_gz_se = dir.file(&format!("se_gz_t{}.fq", threads));
        let t0 = Instant::now();
        let out = Command::new(bin_path())
            .args([
                &format!("in={}", corrupt_gz.display()),
                &format!("out={}", out_gz_se.display()),
                &format!("t={}", threads),
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "SE corrupt .fq.gz must fail at t={}", threads);
        assert!(t0.elapsed().as_secs_f64() < 2.0, "SE corrupt .fq.gz hung at t={}", threads);

        // PE corrupt .fq.gz
        let out_gz_p1 = dir.file(&format!("pe_gz1_t{}.fq", threads));
        let out_gz_p2 = dir.file(&format!("pe_gz2_t{}.fq", threads));
        let t0 = Instant::now();
        let out = Command::new(bin_path())
            .args([
                &format!("in={}", good_gz.display()),
                &format!("in2={}", corrupt_gz.display()),
                &format!("out={}", out_gz_p1.display()),
                &format!("out2={}", out_gz_p2.display()),
                &format!("t={}", threads),
            ])
            .output()
            .unwrap();
        assert!(!out.status.success(), "PE corrupt .fq.gz must fail at t={}", threads);
        assert!(t0.elapsed().as_secs_f64() < 2.0, "PE corrupt .fq.gz hung at t={}", threads);
    }
}

#[test]
fn test_ktrim_tpe_tbo_qtrim_and_determinism() {
    let dir = TempDir::new("determinism");
    let ref_fa = dir.file("adapters.fa");
    let in1 = dir.file("r1.fq.gz");
    let in2 = dir.file("r2.fq.gz");

    let adapter = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCA";
    fs::write(&ref_fa, format!(">TruSeq_R1\n{}\n", adapter)).unwrap();

    // Generate 10,000 paired reads (multiple chunks) with adapter tails, short inserts (overlap), and low-Q tails
    let mut r1_buf = String::new();
    let mut r2_buf = String::new();
    let bases = [b'A', b'C', b'G', b'T'];
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for i in 0..10_000 {
        let mut s1 = Vec::with_capacity(120);
        let mut s2 = Vec::with_capacity(120);
        for _ in 0..80 {
            s1.push(bases[(next_u64() & 3) as usize]);
        }
        if i % 3 == 0 {
            // Overlap pair of insert length 70 with adapter readthrough
            let mut rc = Vec::with_capacity(70);
            for &b in s1[..70].iter().rev() {
                rc.push(match b {
                    b'A' => b'T',
                    b'C' => b'G',
                    b'G' => b'C',
                    _ => b'A',
                });
            }
            s1.truncate(70);
            s1.extend_from_slice(&adapter.as_bytes()[..20]);
            s2.extend_from_slice(&rc);
            s2.extend_from_slice(&adapter.as_bytes()[..20]);
        } else {
            for _ in 0..90 {
                s2.push(bases[(next_u64() & 3) as usize]);
            }
            s1.extend_from_slice(&adapter.as_bytes()[..10]);
        }
        let mut q1 = vec![b'I'; s1.len()];
        let q2 = vec![b'I'; s2.len()];
        if i % 5 == 0 {
            for q in q1.iter_mut().rev().take(12) {
                *q = b'#'; // Q=2
            }
        }
        r1_buf.push_str(&format!(
            "@p{}/1\n{}\n+\n{}\n",
            i,
            std::str::from_utf8(&s1).unwrap(),
            std::str::from_utf8(&q1).unwrap()
        ));
        r2_buf.push_str(&format!(
            "@p{}/2\n{}\n+\n{}\n",
            i,
            std::str::from_utf8(&s2).unwrap(),
            std::str::from_utf8(&q2).unwrap()
        ));
    }
    write_gz(&in1, r1_buf.as_bytes());
    write_gz(&in2, r2_buf.as_bytes());

    let out1_t1 = dir.file("out1_t1.fq.gz");
    let out2_t1 = dir.file("out2_t1.fq.gz");
    let out1_t4 = dir.file("out1_t4.fq.gz");
    let out2_t4 = dir.file("out2_t4.fq.gz");
    let out1_scalar = dir.file("out1_scalar.fq.gz");
    let out2_scalar = dir.file("out2_scalar.fq.gz");

    let run = |o1: &PathBuf, o2: &PathBuf, t: usize, simd_env: Option<&str>| {
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "-Xmx4g",
            &format!("in={}", in1.display()),
            &format!("in2={}", in2.display()),
            &format!("out={}", o1.display()),
            &format!("out2={}", o2.display()),
            &format!("ref={}", ref_fa.display()),
            "ktrim=r",
            "k=23",
            "mink=11",
            "hdist=1",
            "qtrim=rl",
            "trimq=10",
            "minlen=50",
            "tpe",
            "tbo",
            &format!("t={}", t),
        ]);
        if let Some(s) = simd_env {
            cmd.env("BBDUK_SIMD", s);
        }
        let st = cmd.status().unwrap();
        assert!(st.success());
    };

    run(&out1_t1, &out2_t1, 1, None);
    run(&out1_t4, &out2_t4, 4, None);
    run(&out1_scalar, &out2_scalar, 4, Some("scalar"));

    // Byte-identical compressed AND decompressed outputs across t=1, t=4, and scalar vs SIMD!
    assert_eq!(fs::read(&out1_t1).unwrap(), fs::read(&out1_t4).unwrap());
    assert_eq!(fs::read(&out2_t1).unwrap(), fs::read(&out2_t4).unwrap());
    assert_eq!(read_gz(&out1_t1), read_gz(&out1_scalar));
    assert_eq!(read_gz(&out2_t1), read_gz(&out2_scalar));
}

#[test]
fn test_kfilter_stats_and_filters() {
    let dir = TempDir::new("kfilter");
    let inp = dir.file("in.fq");
    let out = dir.file("clean.fq");
    let outm = dir.file("matched.fq");
    let stats = dir.file("stats.txt");

    let target = "ACGTACGTACGTACGTACGTACGTACGTACG"; // 31bp
    let clean_div = "ATGCTAGCATCGATCGATGCTAGCATCGATCGTAGCTAGC"; // 40bp
    let poly_g = format!("{}GGGGGGGGGG", clean_div);
    let low_ent = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

    let fq = format!(
        "@hit\n{}AAAA\n+\n{}\n\
         @clean\n{}\n+\n{}\n\
         @polyg\n{}\n+\n{}\n\
         @lowent\n{}\n+\n{}\n",
        target,
        "I".repeat(target.len() + 4),
        clean_div,
        "I".repeat(clean_div.len()),
        poly_g,
        "I".repeat(poly_g.len()),
        low_ent,
        "I".repeat(low_ent.len()),
    );
    fs::write(&inp, fq).unwrap();

    let st = Command::new(bin_path())
        .args([
            &format!("in={}", inp.display()),
            &format!("out={}", out.display()),
            &format!("outm={}", outm.display()),
            &format!("literal={}", target),
            &format!("stats={}", stats.display()),
            "k=31",
            "hdist=1",
            "trimpolyg=8",
            "entropy=0.5",
            "t=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let clean_txt = fs::read_to_string(&out).unwrap();
    let match_txt = fs::read_to_string(&outm).unwrap();
    let stats_txt = fs::read_to_string(&stats).unwrap();

    assert!(clean_txt.contains("@clean\n"));
    assert!(clean_txt.contains("@polyg\n"));
    assert!(!clean_txt.contains("GGGGGGGGGG"), "poly-G tail should be trimmed");
    assert!(!clean_txt.contains("@hit\n"));
    assert!(!clean_txt.contains("@lowent\n"));
    assert!(match_txt.contains("@hit\n"));
    assert!(match_txt.contains("@lowent\n"));
    assert!(stats_txt.contains("#Name\tReads\tReadsPct"));
    assert!(stats_txt.contains("literal_1\t1\t25.00000%"));
}

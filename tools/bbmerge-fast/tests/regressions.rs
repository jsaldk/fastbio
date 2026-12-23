use bbmerge_fast::cli::{parse_args, CliAction};
use bbmerge_fast::pipeline::run_pipeline;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_test_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("bbmerge_fast_test_{pid}_{id}_{tag}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter()
        .rev()
        .map(|&b| match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' => b'A',
            _ => b'N',
        })
        .collect()
}

fn run_args(args: Vec<String>) -> Result<bbmerge_fast::stats::MergeStats, String> {
    match parse_args(args)? {
        CliAction::Run(cfg) => run_pipeline(&cfg),
        _ => Err("expected Run action".to_string()),
    }
}

fn write_fq(path: &Path, records: &[(&str, &[u8], &[u8])]) {
    let mut buf = Vec::new();
    for (h, s, q) in records {
        buf.push(b'@');
        buf.extend_from_slice(h.as_bytes());
        buf.push(b'\n');
        buf.extend_from_slice(s);
        buf.extend_from_slice(b"\n+\n");
        buf.extend_from_slice(q);
        buf.push(b'\n');
    }
    fs::write(path, buf).expect("write fq");
}

#[test]
fn test_variable_length_l_to_l_minus_2_and_q10_plus_quality_lines() {
    let dir = temp_test_dir("varlen_q10");
    let tmpl = b"GCTAGACCTTGGCAATGCTACGGTACATGCTAGTCGAACCTTGAGCTAACGTTGCAAGTCCATGCTAGCGTAAACTTCGAGGCTATGCCGATTACGGACTAGCTTGCAATGGTCACCGTAAGCTTGGACCAGTCAATGCTAGCGAATTCG";
    assert_eq!(tmpl.len(), 150);

    // Quality string composed exclusively of '+' (ASCII 43 = Phred Q=10)
    // and variable lengths L=100 -> L=98 -> L=100 -> L=96 -> L=98
    let mut r1_recs = Vec::new();
    let mut r2_recs = Vec::new();
    let lengths = [100usize, 98, 100, 96, 98, 94, 100, 98];

    for (i, &l) in lengths.iter().enumerate() {
        let s1 = tmpl[..l].to_vec();
        let s2 = revcomp(&tmpl[150 - l..150]);
        let q = vec![b'+'; l]; // Q=10 ('+' character!)
        r1_recs.push((format!("r{i} 1:N:0:AAA"), s1, q.clone()));
        r2_recs.push((format!("r{i} 2:N:0:AAA"), s2, q));
    }

    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    let fout = dir.join("out.fq");
    let r1_ref: Vec<(&str, &[u8], &[u8])> = r1_recs
        .iter()
        .map(|(h, s, q)| (h.as_str(), s.as_slice(), q.as_slice()))
        .collect();
    let r2_ref: Vec<(&str, &[u8], &[u8])> = r2_recs
        .iter()
        .map(|(h, s, q)| (h.as_str(), s.as_slice(), q.as_slice()))
        .collect();
    write_fq(&f1, &r1_ref);
    write_fq(&f2, &r2_ref);

    let stats = run_args(vec![
        format!("in1={}", f1.display()),
        format!("in2={}", f2.display()),
        format!("out={}", fout.display()),
        "t=2".to_string(),
        "ordered=t".to_string(),
    ])
    .expect("merge varlen Q=10");

    assert_eq!(stats.pairs, lengths.len() as u64);
    assert_eq!(stats.joined, lengths.len() as u64);

    let content = fs::read_to_string(&fout).expect("read merged");
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), lengths.len() * 4);
    for i in 0..lengths.len() {
        assert_eq!(lines[i * 4 + 1].as_bytes(), tmpl);
        assert_eq!(lines[i * 4 + 2], "+");
        assert_eq!(lines[i * 4 + 3].len(), 150);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_malformed_fastq_seq_qual_mismatch_fail_fast_mt() {
    for &threads in &[2usize, 4] {
        let dir = temp_test_dir(&format!("bad_len_t{threads}"));
        let f1 = dir.join("r1.fq");
        let f2 = dir.join("r2.fq");
        let fout = dir.join("out.fq");

        // Write 50 valid records then 1 malformed record (seq len != qual len)
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        for i in 0..50 {
            b1.extend_from_slice(format!("@ok{i}\nACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIII\n").as_bytes());
            b2.extend_from_slice(format!("@ok{i}\nACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIII\n").as_bytes());
        }
        b1.extend_from_slice(b"@bad\nACGTACGTACGT\n+\nIIIII\n");
        b2.extend_from_slice(b"@bad\nACGTACGTACGT\n+\nIIIIIIIIIIII\n");
        fs::write(&f1, b1).unwrap();
        fs::write(&f2, b2).unwrap();

        let t0 = Instant::now();
        let res = run_args(vec![
            format!("in1={}", f1.display()),
            format!("in2={}", f2.display()),
            format!("out={}", fout.display()),
            format!("t={threads}"),
        ]);
        let dt = t0.elapsed();
        assert!(res.is_err(), "expected error on seq/qual mismatch at t={threads}");
        assert!(
            dt < Duration::from_secs(2),
            "fail-fast took too long ({dt:?}) at t={threads}"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_truncated_fastq_fail_fast_mt() {
    for &threads in &[2usize, 4] {
        let dir = temp_test_dir(&format!("trunc_t{threads}"));
        let f1 = dir.join("r1.fq");
        let f2 = dir.join("r2.fq");
        let fout = dir.join("out.fq");

        fs::write(&f1, b"@r1\nACGTACGTACGTACGT\n+\n").unwrap();
        fs::write(&f2, b"@r1\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n").unwrap();

        let t0 = Instant::now();
        let res = run_args(vec![
            format!("in1={}", f1.display()),
            format!("in2={}", f2.display()),
            format!("out={}", fout.display()),
            format!("t={threads}"),
        ]);
        let dt = t0.elapsed();
        assert!(res.is_err(), "expected error on truncated FASTQ at t={threads}");
        assert!(dt < Duration::from_secs(2));
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_r1_r2_count_mismatch_fail_fast_mt() {
    for &threads in &[2usize, 4] {
        let dir = temp_test_dir(&format!("cnt_t{threads}"));
        let f1 = dir.join("r1.fq");
        let f2 = dir.join("r2.fq");
        let fout = dir.join("out.fq");

        fs::write(
            &f1,
            b"@r1\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n@r2\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n",
        )
        .unwrap();
        fs::write(&f2, b"@r1\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n").unwrap();

        let t0 = Instant::now();
        let res = run_args(vec![
            format!("in1={}", f1.display()),
            format!("in2={}", f2.display()),
            format!("out={}", fout.display()),
            format!("t={threads}"),
        ]);
        let dt = t0.elapsed();
        assert!(res.is_err(), "expected error on R1/R2 count mismatch at t={threads}");
        assert!(dt < Duration::from_secs(2));
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_corrupt_gz_fail_fast_mt() {
    for &threads in &[2usize, 4] {
        let dir = temp_test_dir(&format!("corrupt_gz_t{threads}"));
        let f1 = dir.join("r1.fq.gz");
        let f2 = dir.join("r2.fq.gz");
        let fout = dir.join("out.fq");

        // Write valid gzip header followed by garbage bytes
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(b"@r1\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n")
            .unwrap();
        let mut gz = enc.finish().unwrap();
        let valid_copy = gz.clone();
        // Corrupt middle payload bytes + truncate trailer
        if gz.len() > 16 {
            gz[12] ^= 0xFF;
            gz[13] ^= 0xAA;
            gz.truncate(gz.len() - 4);
        }
        fs::write(&f1, &gz).unwrap();
        fs::write(&f2, &valid_copy).unwrap();

        let t0 = Instant::now();
        let res = run_args(vec![
            format!("in1={}", f1.display()),
            format!("in2={}", f2.display()),
            format!("out={}", fout.display()),
            format!("t={threads}"),
        ]);
        let dt = t0.elapsed();
        assert!(res.is_err(), "expected error on corrupt .fq.gz at t={threads}");
        assert!(dt < Duration::from_secs(2));
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_determinism_t1_vs_t4_and_gz() {
    let dir = temp_test_dir("det");
    let tmpl = b"GCTAGACCTTGGCAATGCTACGGTACATGCTAGTCGAACCTTGAGCTAACGTTGCAAGTCCATGCTAGCGTAAACTTCGAGGCTATGCCGATTACGGACTAGCTTGCAATGGTCACCGTAAGCTTGGACCAGTCAATGCTAGCGAATTCG";
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    let s1 = &tmpl[..100];
    let s2 = revcomp(&tmpl[50..150]);
    let q = vec![b'I'; 100];
    for i in 0..5000 {
        b1.extend_from_slice(format!("@read_{i}\n").as_bytes());
        b1.extend_from_slice(s1);
        b1.extend_from_slice(b"\n+\n");
        b1.extend_from_slice(&q);
        b1.push(b'\n');

        b2.extend_from_slice(format!("@read_{i}\n").as_bytes());
        b2.extend_from_slice(&s2);
        b2.extend_from_slice(b"\n+\n");
        b2.extend_from_slice(&q);
        b2.push(b'\n');
    }
    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    fs::write(&f1, &b1).unwrap();
    fs::write(&f2, &b2).unwrap();

    let o1 = dir.join("o1.fq.gz");
    let o4 = dir.join("o4.fq.gz");
    let st1 = run_args(vec![
        format!("in1={}", f1.display()),
        format!("in2={}", f2.display()),
        format!("out={}", o1.display()),
        "t=1".to_string(),
        "ordered=t".to_string(),
    ])
    .unwrap();
    let st4 = run_args(vec![
        format!("in1={}", f1.display()),
        format!("in2={}", f2.display()),
        format!("out={}", o4.display()),
        "t=4".to_string(),
        "ordered=t".to_string(),
    ])
    .unwrap();

    assert_eq!(st1.joined, 5000);
    assert_eq!(st4.joined, 5000);
    assert_eq!(fs::read(&o1).unwrap(), fs::read(&o4).unwrap());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_qtrim_boundary_q_eq_trimq_trimmed() {
    // Regression for Bug #10A: stock BBMerge Mott qtrim trims boundary bases with Q <= trimq.
    // At trimq=10, Q=9 ('*') and Q=10 ('+') at pos 0 must be trimmed (merged len 98),
    // while Q=11 (',') must be kept (merged len 100).
    let dir = temp_test_dir("qtrim_eq");
    let frag = b"GCTAGACCTTGGCAATGCTACGGTACATGCTAGTCGAACCTTGAGCTAACGTTGCAAGTCCATGCTAGCGTAAACTTCGAGGCTATGCCGATTACGGACT";
    assert_eq!(frag.len(), 100);
    let s1 = &frag[..70];
    let s2 = revcomp(&frag[30..100]);
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    for (nm, qch) in [("q9", b'*'), ("q10", b'+'), ("q11", b',')] {
        let mut q = vec![b'I'; 70];
        q[0] = qch;
        b1.extend_from_slice(format!("@{nm}/1\n").as_bytes());
        b1.extend_from_slice(s1);
        b1.extend_from_slice(b"\n+\n");
        b1.extend_from_slice(&q);
        b1.push(b'\n');

        b2.extend_from_slice(format!("@{nm}/2\n").as_bytes());
        b2.extend_from_slice(&s2);
        b2.extend_from_slice(b"\n+\n");
        b2.extend_from_slice(&q);
        b2.push(b'\n');
    }
    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    let out = dir.join("m.fq");
    fs::write(&f1, &b1).unwrap();
    fs::write(&f2, &b2).unwrap();

    let st = run_args(vec![
        format!("in1={}", f1.display()),
        format!("in2={}", f2.display()),
        format!("out={}", out.display()),
        "qtrim=rl".to_string(),
        "trimq=10".to_string(),
        "t=1".to_string(),
    ])
    .unwrap();
    assert_eq!(st.joined, 3);
    let txt = fs::read_to_string(&out).unwrap();
    let ls: Vec<&str> = txt.lines().collect();
    assert_eq!(ls.len(), 12);
    assert_eq!(ls[1].len(), 98, "q9 must trim both boundary ends");
    assert_eq!(ls[5].len(), 98, "q10 (Q==trimq) must trim both boundary ends");
    assert_eq!(ls[9].len(), 100, "q11 (Q>trimq) must not trim");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fast_preset_thresholds_applied() {
    // Regression for Bug #10B: fast=t must apply stock BBMerge fast preset thresholds.
    let CliAction::Run(cfg) = parse_args(vec![
        "in1=a.fq".to_string(),
        "in2=b.fq".to_string(),
        "out=c.fq".to_string(),
        "fast=t".to_string(),
    ])
    .unwrap() else {
        panic!("expected Run action");
    };
    assert!((cfg.max_ratio - 0.08).abs() < 1e-6);
    assert!((cfg.ratio_margin - 2.5).abs() < 1e-6);
    assert!((cfg.min_second_ratio - 0.08).abs() < 1e-6);
    assert!((cfg.efilter - 8.0).abs() < 1e-6);
    assert!((cfg.pfilter - 0.0002).abs() < 1e-7);
    assert_eq!(cfg.min_entropy, 39);
    assert_eq!(cfg.min_insert0, 50);
    assert_eq!(cfg.min_overlap, 9);
}

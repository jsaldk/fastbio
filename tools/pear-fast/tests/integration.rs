use pear_fast::cli::{parse_args, SimdMode};
use pear_fast::engine::run;
use pear_fast::stats::oes_p_value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".into());
    let dir = PathBuf::from(base).join(format!("pear_fast_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn rc(s: &str) -> String {
    s.bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'C' => 'G',
            b'G' => 'C',
            b'T' => 'A',
            _ => 'N',
        })
        .collect()
}

fn write_fq(path: &PathBuf, recs: &[(&str, &str, &str)]) {
    let mut buf = String::new();
    for (h, s, q) in recs {
        buf.push('@');
        buf.push_str(h);
        buf.push('\n');
        buf.push_str(s);
        buf.push_str("\n+\n");
        buf.push_str(q);
        buf.push('\n');
    }
    fs::write(path, buf).unwrap();
}

#[test]
fn test_basic_overlap_and_quality_merge() {
    let dir = temp_dir("basic");
    let frag = "ACGTACGTACGTTAGCTAGCTAGCATGCATGCATGCATGCTAGCTAGCTAGCATCGATCGATCGATCGATCGTAGCTAGCTAGCATGCATGCATGCATGC";
    let mut r1: Vec<u8> = frag[..70].as_bytes().to_vec();
    let mut r2_rc: Vec<u8> = frag[30..].as_bytes().to_vec();
    let mut q1 = vec![35u8; 70];
    let mut q2_rc = vec![35u8; 70];

    // Match 10+15=25
    q1[30] = 10;
    q2_rc[0] = 15;
    // Match 25+25=40 (cap 40)
    q1[31] = 25;
    q2_rc[1] = 25;
    // Mismatch A(30) vs C(10) -> A(30)
    r1[35] = b'A';
    r2_rc[5] = b'C';
    q1[35] = 30;
    q2_rc[5] = 10;
    // Mismatch tie A(20) vs C(20) -> C(20)
    r1[37] = b'A';
    r2_rc[7] = b'C';
    q1[37] = 20;
    q2_rc[7] = 20;
    // N vs G -> G
    r1[40] = b'N';
    r2_rc[10] = b'G';
    q1[40] = 2;
    q2_rc[10] = 30;
    // T vs N -> T
    r1[41] = b'T';
    r2_rc[11] = b'N';
    q1[41] = 10;
    q2_rc[11] = 35;
    // N vs N -> N, min(20, 15)=15
    r1[42] = b'N';
    r2_rc[12] = b'N';
    q1[42] = 20;
    q2_rc[12] = 15;

    let r1_s = String::from_utf8(r1).unwrap();
    let r2_s = rc(&String::from_utf8(r2_rc).unwrap());
    let q1_s: String = q1.iter().map(|&q| (33 + q) as char).collect();
    let q2_s: String = q2_rc.iter().rev().map(|&q| (33 + q) as char).collect();

    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    let out = dir.join("out");
    write_fq(&f1, &[("read1/1", &r1_s, &q1_s)]);
    write_fq(&f2, &[("read1/2", &r2_s, &q2_s)]);

    let cfg = parse_args([
        "-f".into(),
        f1.to_string_lossy().into(),
        "-r".into(),
        f2.to_string_lossy().into(),
        "-o".into(),
        out.to_string_lossy().into(),
    ])
    .unwrap();
    let sum = run(&cfg).unwrap();
    assert_eq!(sum.assembled, 1);
    assert_eq!(sum.unassembled, 0);
    assert_eq!(sum.discarded, 0);

    let asm = fs::read_to_string(dir.join("out.assembled.fastq")).unwrap();
    let lines: Vec<&str> = asm.lines().collect();
    assert_eq!(lines[0], "@read1/1");
    assert_eq!(lines[1].len(), 100);
    let qb = lines[3].as_bytes();
    assert_eq!(qb[30] - 33, 25);
    assert_eq!(qb[31] - 33, 40);
    assert_eq!(lines[1].as_bytes()[35], b'A');
    assert_eq!(qb[35] - 33, 30);
    assert_eq!(lines[1].as_bytes()[37], b'C');
    assert_eq!(qb[37] - 33, 20);
    assert_eq!(lines[1].as_bytes()[40], b'G');
    assert_eq!(qb[40] - 33, 30);
    assert_eq!(lines[1].as_bytes()[41], b'T');
    assert_eq!(qb[41] - 33, 10);
    assert_eq!(lines[1].as_bytes()[42], b'N');
    assert_eq!(qb[42] - 33, 15);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_read_through_short_insert() {
    let dir = temp_dir("rt");
    let ins = "ACGTACGTACGTTAGCTAGCTAGCATGCATGCATGCATGCTAGCTAGCTAGCATC"; // 55 bp
    let r1 = format!("{ins}GGGGGGGGGGGGGGGGGGGGGGGGG");
    let r2 = format!("{}CCCCCCCCCCCCCCCCCCCCCCCCC", rc(ins));
    let q = "I".repeat(80);
    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    let out = dir.join("out");
    write_fq(&f1, &[("rt1", &r1, &q)]);
    write_fq(&f2, &[("rt1", &r2, &q)]);

    let cfg = parse_args([
        "-f".into(),
        f1.to_string_lossy().into(),
        "-r".into(),
        f2.to_string_lossy().into(),
        "-o".into(),
        out.to_string_lossy().into(),
        "-n".into(),
        "20".into(),
    ])
    .unwrap();
    let sum = run(&cfg).unwrap();
    assert_eq!(sum.assembled, 1);
    let asm = fs::read_to_string(dir.join("out.assembled.fastq")).unwrap();
    let lines: Vec<&str> = asm.lines().collect();
    assert_eq!(lines[1], ins);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_trimming_keep_original_and_uncalled() {
    let dir = temp_dir("trim");
    let r1 = "ACGTGCATGCATCGATCGATCGTAGCTAGCTAGCATGCATGCATCGATCGATCGTAGCTA"; // 60bp
    let r2 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"; // 60bp
    let q1 = format!("{}{}", "I".repeat(40), "&".repeat(20)); // low Q=5 at 40..60
    let q2 = "I".repeat(60);

    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    write_fq(&f1, &[("u1/1", r1, &q1)]);
    write_fq(&f2, &[("u1/2", r2, &q2)]);

    // Default orientation (RC reverse) + trim -q 20 -t 10
    let out1 = dir.join("o1");
    let cfg1 = parse_args([
        "-f".into(),
        f1.to_string_lossy().into(),
        "-r".into(),
        f2.to_string_lossy().into(),
        "-o".into(),
        out1.to_string_lossy().into(),
        "-q".into(),
        "20".into(),
        "-t".into(),
        "10".into(),
    ])
    .unwrap();
    let s1 = run(&cfg1).unwrap();
    assert_eq!(s1.unassembled, 1);
    let ufwd = fs::read_to_string(dir.join("o1.unassembled.forward.fastq")).unwrap();
    let urev = fs::read_to_string(dir.join("o1.unassembled.reverse.fastq")).unwrap();
    assert_eq!(ufwd.lines().nth(1).unwrap().len(), 41);
    assert!(urev.lines().nth(1).unwrap().starts_with("TTTTTT"));

    // With -k (keep original orientation of unassembled reverse)
    let out2 = dir.join("o2");
    let cfg2 = parse_args([
        "-f".into(),
        f1.to_string_lossy().into(),
        "-r".into(),
        f2.to_string_lossy().into(),
        "-o".into(),
        out2.to_string_lossy().into(),
        "-k".into(),
    ])
    .unwrap();
    let _ = run(&cfg2).unwrap();
    let urev2 = fs::read_to_string(dir.join("o2.unassembled.reverse.fastq")).unwrap();
    assert!(urev2.lines().nth(1).unwrap().starts_with("AAAAAA"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gzip_and_determinism_scalar_vs_avx2_and_threads() {
    let dir = temp_dir("gz_det");
    let mut recs1 = Vec::new();
    let mut recs2 = Vec::new();
    let bases = [b'A', b'C', b'G', b'T'];
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for idx in 0..400usize {
        let mut frag = String::with_capacity(180);
        for _ in 0..180 {
            frag.push(bases[(next_u64() & 3) as usize] as char);
        }
        let r1 = frag[..110].to_string();
        let r2 = if idx % 4 == 0 {
            // non-overlapping
            let mut s = String::with_capacity(110);
            for _ in 0..110 {
                s.push(bases[(next_u64() & 3) as usize] as char);
            }
            s
        } else {
            rc(&frag[70..])
        };
        let q1 = "I".repeat(110);
        let q2 = "H".repeat(110);
        recs1.push((format!("r{idx}/1"), r1, q1));
        recs2.push((format!("r{idx}/2"), r2, q2));
    }

    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    {
        let r1_refs: Vec<(&str, &str, &str)> = recs1
            .iter()
            .map(|(a, b, c)| (a.as_str(), b.as_str(), c.as_str()))
            .collect();
        let r2_refs: Vec<(&str, &str, &str)> = recs2
            .iter()
            .map(|(a, b, c)| (a.as_str(), b.as_str(), c.as_str()))
            .collect();
        write_fq(&f1, &r1_refs);
        write_fq(&f2, &r2_refs);
    }

    // Compress copies with system gzip
    let f1_gz = dir.join("r1.fq.gz");
    let f2_gz = dir.join("r2.fq.gz");
    let st1 = Command::new("gzip")
        .args(["-c", f1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st1.status.success());
    fs::write(&f1_gz, st1.stdout).unwrap();
    let st2 = Command::new("gzip")
        .args(["-c", f2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st2.status.success());
    fs::write(&f2_gz, st2.stdout).unwrap();

    // Run scalar 1t on plain
    let o_scalar = dir.join("o_scalar");
    let mut c_scalar = parse_args([
        "-f".into(),
        f1.to_string_lossy().into(),
        "-r".into(),
        f2.to_string_lossy().into(),
        "-o".into(),
        o_scalar.to_string_lossy().into(),
        "-j".into(),
        "1".into(),
    ])
    .unwrap();
    c_scalar.simd = SimdMode::Scalar;
    run(&c_scalar).unwrap();

    // Run auto SIMD 4t on .gz
    let o_gz = dir.join("o_gz");
    let c_gz = parse_args([
        "-f".into(),
        f1_gz.to_string_lossy().into(),
        "-r".into(),
        f2_gz.to_string_lossy().into(),
        "-o".into(),
        o_gz.to_string_lossy().into(),
        "-j".into(),
        "4".into(),
    ])
    .unwrap();
    run(&c_gz).unwrap();

    for ext in [
        ".assembled.fastq",
        ".unassembled.forward.fastq",
        ".unassembled.reverse.fastq",
        ".discarded.fastq",
    ] {
        let a = fs::read(format!("{}{ext}", o_scalar.display())).unwrap();
        let b = fs::read(format!("{}{ext}", o_gz.display())).unwrap();
        assert_eq!(a, b, "mismatch in {ext} between scalar-1t plain and auto-4t gzip");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fail_closed_validation() {
    // Missing args
    assert!(parse_args(["-f".into(), "a.fq".into()]).is_err());
    // Invalid p-value
    assert!(parse_args([
        "-f".into(),
        "a.fq".into(),
        "-r".into(),
        "b.fq".into(),
        "-o".into(),
        "o".into(),
        "-p".into(),
        "0.02".into()
    ])
    .is_err());
    // Invalid -g
    assert!(parse_args([
        "-f".into(),
        "a.fq".into(),
        "-r".into(),
        "b.fq".into(),
        "-o".into(),
        "o".into(),
        "-g".into(),
        "3".into()
    ])
    .is_err());
    // Check OES p-value monotonicity
    assert!(oes_p_value(5, 0.25, 5) <= 0.01);
    assert!(oes_p_value(5, 0.25, 4) > 0.01);
    assert!(oes_p_value(5, 0.25, 7) <= 0.001);
    assert!(oes_p_value(5, 0.25, 10) <= 0.0001);
}

#[test]
fn test_mismatched_read_counts_and_malformed_fastq_fail_closed() {
    let dir = temp_dir("bad");
    let f1 = dir.join("r1.fq");
    let f2 = dir.join("r2.fq");
    let out = dir.join("out");
    write_fq(
        &f1,
        &[("r1", "ACGTACGTACGT", "IIIIIIIIIIII"), ("r2", "ACGTACGTACGT", "IIIIIIIIIIII")],
    );
    write_fq(&f2, &[("r1", "ACGTACGTACGT", "IIIIIIIIIIII")]);
    let cfg = parse_args([
        "-f".into(),
        f1.to_string_lossy().into(),
        "-r".into(),
        f2.to_string_lossy().into(),
        "-o".into(),
        out.to_string_lossy().into(),
        "-e".into(),
    ])
    .unwrap();
    assert!(run(&cfg).is_err());

    // Malformed FASTQ (seq len != qual len)
    fs::write(&f2, "@r1\nACGTACGTACGT\n+\nIIII\n").unwrap();
    assert!(run(&cfg).is_err());

    let _ = fs::remove_dir_all(&dir);
}

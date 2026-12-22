use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_kallisto-fast"))
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!(
        "kallisto_fast_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

fn gen_seq(seed: u64, len: usize) -> String {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut x = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(BASES[((x >> 32) & 3) as usize]);
    }
    String::from_utf8(out).unwrap()
}

fn revcomp(s: &str) -> String {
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

fn write_gz(path: &Path, data: &[u8]) {
    let f = fs::File::create(path).unwrap();
    let mut enc = GzEncoder::new(f, Compression::fast());
    enc.write_all(data).unwrap();
    enc.finish().unwrap();
}

#[test]
fn test_version_and_cite() {
    let out = Command::new(bin_path()).arg("version").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "kallisto, version 0.43.0"
    );

    let out = Command::new(bin_path()).arg("cite").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("Nature Biotechnology"));
}

#[test]
fn test_variable_length_l_to_l_minus_2_and_determinism() {
    let dir = temp_test_dir("varlen_det");
    let e1 = gen_seq(101, 300);
    let e2 = gen_seq(202, 250);
    let e3 = gen_seq(303, 250);
    let e4 = gen_seq(404, 200);
    let iso1 = format!("{}{}{}", e1, e2, e4);
    let iso2 = format!("{}{}{}", e1, e3, e4);
    let unique_tx = gen_seq(505, 450);

    let fa = dir.join("tx.fa");
    fs::write(
        &fa,
        format!(">iso1\n{}\n>iso2\n{}\n>uniq\n{}\n", iso1, iso2, unique_tx),
    )
    .unwrap();

    let idx = dir.join("tx.idx");
    let st = Command::new(bin_path())
        .args(["index", "-i"])
        .arg(&idx)
        .args(["-t", "2"])
        .arg(&fa)
        .status()
        .unwrap();
    assert!(st.success());

    // Build variable-length PE reads with explicit L -> L-2 transitions (75, 73, 71, 75, 48, 73...)
    let lengths = [75usize, 73, 71, 75, 73, 60, 58, 75, 73, 45];
    let mut r1 = String::new();
    let mut r2 = String::new();
    let mut rid = 0usize;
    for (tx_seq, count) in [(&iso1, 80usize), (&iso2, 40usize), (&unique_tx, 60usize)] {
        let tlen = tx_seq.len();
        for i in 0..count {
            let l1 = lengths[rid % lengths.len()];
            let l2 = lengths[(rid + 1) % lengths.len()];
            let fl = 180 + (i * 7) % 41;
            let pos = (i * 13) % (tlen - fl);
            let frag = &tx_seq[pos..pos + fl];
            let s1 = &frag[..l1];
            let s2 = revcomp(&frag[fl - l2..]);
            r1.push_str(&format!("@r{}/1\n{}\n+\n{}\n", rid, s1, "I".repeat(l1)));
            r2.push_str(&format!("@r{}/2\n{}\n+\n{}\n", rid, s2, "I".repeat(l2)));
            rid += 1;
        }
    }

    let r1_gz = dir.join("r1.fq.gz");
    let r2_gz = dir.join("r2.fq.gz");
    write_gz(&r1_gz, r1.as_bytes());
    write_gz(&r2_gz, r2.as_bytes());

    // Run at -t 1, -t 4, and scalar SIMD fallback: all 3 must match bit-for-bit!
    let o1 = dir.join("q_t1");
    let o4 = dir.join("q_t4");
    let oscalar = dir.join("q_scalar");
    for (out_dir, t, simd) in [(&o1, "1", ""), (&o4, "4", ""), (&oscalar, "2", "scalar")] {
        let mut cmd = Command::new(bin_path());
        cmd.args(["quant", "-i"])
            .arg(&idx)
            .args(["-o"])
            .arg(out_dir)
            .args(["-t", t, "-b", "5", "--seed", "77", "--plaintext"])
            .arg(&r1_gz)
            .arg(&r2_gz);
        if !simd.is_empty() {
            cmd.env("KALLISTO_FAST_SIMD", simd);
        }
        let st = cmd.status().unwrap();
        assert!(st.success());
    }

    let a1 = fs::read_to_string(o1.join("abundance.tsv")).unwrap();
    let a4 = fs::read_to_string(o4.join("abundance.tsv")).unwrap();
    let asc = fs::read_to_string(oscalar.join("abundance.tsv")).unwrap();
    assert_eq!(a1, a4, "-t 1 and -t 4 abundance.tsv must match bit-for-bit");
    assert_eq!(a1, asc, "SIMD and scalar abundance.tsv must match bit-for-bit");

    for b in 0..5 {
        let b1 = fs::read_to_string(o1.join(format!("bs_abundance_{}.tsv", b))).unwrap();
        let b4 = fs::read_to_string(o4.join(format!("bs_abundance_{}.tsv", b))).unwrap();
        assert_eq!(b1, b4, "Bootstrap {} must be deterministic across threads", b);
    }

    // Check strandedness: --fr-stranded aligns all 180, --rf-stranded aligns 0
    let o_fr = dir.join("q_fr");
    let o_rf = dir.join("q_rf");
    assert!(Command::new(bin_path())
        .args(["quant", "-i"])
        .arg(&idx)
        .args(["-o"])
        .arg(&o_fr)
        .args(["--fr-stranded", "-t", "2"])
        .arg(&r1_gz)
        .arg(&r2_gz)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["quant", "-i"])
        .arg(&idx)
        .args(["-o"])
        .arg(&o_rf)
        .args(["--rf-stranded", "-t", "2"])
        .arg(&r1_gz)
        .arg(&r2_gz)
        .status()
        .unwrap()
        .success());
    assert!(fs::read_to_string(o_fr.join("run_info.json"))
        .unwrap()
        .contains("\"n_pseudoaligned\": 180"));
    assert!(fs::read_to_string(o_rf.join("run_info.json"))
        .unwrap()
        .contains("\"n_pseudoaligned\": 0"));

    // Check inspect + GFA + pseudo
    let gfa = dir.join("tx.gfa");
    assert!(Command::new(bin_path())
        .args(["inspect", "--gfa"])
        .arg(&gfa)
        .arg(&idx)
        .status()
        .unwrap()
        .success());
    assert!(fs::read_to_string(&gfa).unwrap().starts_with("H\tVN:Z:1.0"));

    let p_dir = dir.join("pseudo_out");
    assert!(Command::new(bin_path())
        .args(["pseudo", "-i"])
        .arg(&idx)
        .args(["-o"])
        .arg(&p_dir)
        .args(["-t", "2"])
        .arg(&r1_gz)
        .arg(&r2_gz)
        .status()
        .unwrap()
        .success());
    assert!(p_dir.join("pseudoalignments.ec").exists());
    assert!(p_dir.join("pseudoalignments.tsv").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_malformed_fastq_and_corrupt_gz_no_deadlock_multithreaded() {
    let dir = temp_test_dir("no_deadlock");
    let tx = gen_seq(999, 500);
    let fa = dir.join("tx.fa");
    fs::write(&fa, format!(">t0\n{}\n", tx)).unwrap();
    let idx = dir.join("tx.idx");
    assert!(Command::new(bin_path())
        .args(["index", "-i"])
        .arg(&idx)
        .arg(&fa)
        .status()
        .unwrap()
        .success());

    // 1. Malformed FASTQ (bad separator / mismatched qual length after 10,000 valid reads so queue fills!)
    let mut bad_fq = String::new();
    let s = &tx[10..85];
    for i in 0..10_000 {
        bad_fq.push_str(&format!("@ok{}\n{}\n+\n{}\n", i, s, "I".repeat(75)));
    }
    bad_fq.push_str("@bad_read\nACGTACGT\n+\nIII\n");
    let bad_fq_path = dir.join("malformed.fq");
    fs::write(&bad_fq_path, &bad_fq).unwrap();

    // 2. Corrupt / truncated gzip stream after valid compressed blocks
    let mut valid_gz_buf = Vec::new();
    {
        let mut enc = GzEncoder::new(&mut valid_gz_buf, Compression::fast());
        for i in 0..10_000 {
            write!(enc, "@ok{}\n{}\n+\n{}\n", i, s, "I".repeat(75)).unwrap();
        }
        enc.finish().unwrap();
    }
    // Truncate in the middle and corrupt trailing bytes
    let cut = valid_gz_buf.len() / 2;
    valid_gz_buf.truncate(cut);
    if let Some(last) = valid_gz_buf.last_mut() {
        *last ^= 0xFF;
    }
    let corrupt_gz_path = dir.join("corrupt.fq.gz");
    fs::write(&corrupt_gz_path, &valid_gz_buf).unwrap();

    for (label, path) in [("malformed_fq", &bad_fq_path), ("corrupt_gz", &corrupt_gz_path)] {
        for threads in ["2", "4"] {
            let out_dir = dir.join(format!("out_{}_{}", label, threads));
            let t0 = Instant::now();
            let out = Command::new(bin_path())
                .args(["quant", "-i"])
                .arg(&idx)
                .args(["-o"])
                .arg(&out_dir)
                .args(["--single", "-l", "200", "-s", "20", "-t", threads])
                .arg(path)
                .output()
                .unwrap();
            let dt = t0.elapsed();
            assert!(
                !out.status.success(),
                "{} at -t {} must fail cleanly",
                label,
                threads
            );
            assert!(
                dt < Duration::from_secs(5),
                "{} at -t {} took too long ({:?}) — possible deadlock",
                label,
                threads,
                dt
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_internal_repeat_contig_exit_se_quant_and_pseudo() {
    let dir = temp_test_dir("repeat_exit");
    // Construct A(120) + R(60) + B(120) + R(60) + C(160) = 520 bp with internal repeat R (|R| >= k=31)
    let a = gen_seq(101, 120);
    let r = gen_seq(202, 60);
    let b = gen_seq(303, 120);
    let c = gen_seq(404, 160);
    let tx = format!("{}{}{}{}{}", a, r, b, r, c);
    assert_eq!(tx.len(), 520);

    let fa = dir.join("tx_repeat.fa");
    fs::write(&fa, format!(">tx_repeat\n{}\n", tx)).unwrap();
    let idx = dir.join("tx_repeat.idx");
    assert!(Command::new(bin_path())
        .args(["index", "-i"])
        .arg(&idx)
        .arg(&fa)
        .status()
        .unwrap()
        .success());

    // Entering R (A->R, B->R) and exiting R (R->B, R->C) must ALL align at --single -l 200 -s 20,
    // while C_end (pos=400, 400+200>=520) must be filtered out, matching stock kallisto v0.43.0.
    // Also verify RC boundary: end_pos == fl_bound (200) must align while end_pos == 199 must not.
    let rc_eq_200 = revcomp(&tx[100..200]);
    let rc_199 = revcomp(&tx[99..199]);
    let cases = [
        ("A_to_R", &tx[80..180], true),
        ("R_to_B", &tx[140..240], true),
        ("B_to_R", &tx[260..360], true),
        ("R_to_C", &tx[320..420], true),
        ("R_only", &tx[125..175], true),
        ("C_end", &tx[400..500], false),
        ("RC_end_200", rc_eq_200.as_str(), true),
        ("RC_end_199", rc_199.as_str(), false),
    ];

    for (name, seq, expect_aligned) in cases {
        let fq = dir.join(format!("{}.fq", name));
        fs::write(&fq, format!("@{}\n{}\n+\n{}\n", name, seq, "I".repeat(seq.len()))).unwrap();

        let q_out = dir.join(format!("quant_{}", name));
        assert!(Command::new(bin_path())
            .args(["quant", "-i"])
            .arg(&idx)
            .args(["-o"])
            .arg(&q_out)
            .args(["--single", "-l", "200", "-s", "20", "-t", "1"])
            .arg(&fq)
            .status()
            .unwrap()
            .success());
        let ri = fs::read_to_string(q_out.join("run_info.json")).unwrap();
        let expected_str = if expect_aligned {
            "\"n_pseudoaligned\": 1"
        } else {
            "\"n_pseudoaligned\": 0"
        };
        assert!(
            ri.contains(expected_str),
            "quant {} expected {}, got: {}",
            name,
            expected_str,
            ri
        );

        let p_out = dir.join(format!("pseudo_{}", name));
        assert!(Command::new(bin_path())
            .args(["pseudo", "-i"])
            .arg(&idx)
            .args(["-o"])
            .arg(&p_out)
            .args(["--single", "-l", "200", "-s", "20", "-t", "1"])
            .arg(&fq)
            .status()
            .unwrap()
            .success());
        let p_tsv = fs::read_to_string(p_out.join("pseudoalignments.tsv")).unwrap();
        let expected_p = if expect_aligned { "0\t1" } else { "0\t0" };
        assert_eq!(
            p_tsv.trim(),
            expected_p,
            "pseudo {} mismatch: got {:?}",
            name,
            p_tsv
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

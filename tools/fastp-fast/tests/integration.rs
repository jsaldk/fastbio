use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::Read;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fastp-fast"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "fastp_fast_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn rc(s: &str) -> String {
    s.bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'T' => 'A',
            b'C' => 'G',
            b'G' => 'C',
            _ => b as char,
        })
        .collect()
}

fn run_with_timeout(cmd: &mut Command, timeout: Duration) -> std::process::Output {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn failed");
    let start = Instant::now();
    loop {
        if let Some(_status) = child.try_wait().expect("try_wait failed") {
            return child.wait_with_output().expect("wait_with_output failed");
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            panic!("Process timed out (possible deadlock!) after {:?}", timeout);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn test_variable_length_l_to_l_minus_2() {
    let d = temp_dir("varlen");
    let inp = d.join("varlen.fq");
    let mut fq = String::new();
    // Mix of L=150, L-2=148, L=75, L=73, L=31, L=29 across 10,000 reads
    let lens = [150usize, 148, 146, 150, 148, 75, 73, 150, 148, 41, 39];
    for i in 0..10_000usize {
        let len = lens[i % lens.len()];
        let seq: String = (0..len)
            .map(|k| match (i + k) % 4 {
                0 => 'A',
                1 => 'C',
                2 => 'G',
                _ => 'T',
            })
            .collect();
        let qual = "I".repeat(len);
        fq.push_str(&format!("@var_{}_len{}\n{}\n+\n{}\n", i, len, seq, qual));
    }
    fs::write(&inp, &fq).unwrap();

    let o1 = d.join("out_w1.fq");
    let o4 = d.join("out_w4.fq");
    let j1 = d.join("j1.json");
    let j4 = d.join("j4.json");
    let h1 = d.join("h1.html");
    let h4 = d.join("h4.html");

    let st1 = Command::new(bin_path())
        .args(["-i", inp.to_str().unwrap(), "-o", o1.to_str().unwrap(), "-j", j1.to_str().unwrap(), "-h", h1.to_str().unwrap(), "-w", "1", "-A", "-G"])
        .output()
        .unwrap();
    assert!(st1.status.success(), "w1 failed: {}", String::from_utf8_lossy(&st1.stderr));

    let st4 = Command::new(bin_path())
        .args(["-i", inp.to_str().unwrap(), "-o", o4.to_str().unwrap(), "-j", j4.to_str().unwrap(), "-h", h4.to_str().unwrap(), "-w", "4", "-A", "-G"])
        .output()
        .unwrap();
    assert!(st4.status.success(), "w4 failed: {}", String::from_utf8_lossy(&st4.stderr));

    let b1 = fs::read(&o1).unwrap();
    let b4 = fs::read(&o4).unwrap();
    assert_eq!(b1, fq.as_bytes());
    assert_eq!(b1, b4, "deterministic -w 1 == -w 4 failed on variable-length reads");

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_malformed_fastq_no_deadlock_multithreaded() {
    let d = temp_dir("malformed");
    let inp = d.join("bad.fq");
    // Put 12,000 good records (multiple chunks) followed by a malformed record (seq/qual len mismatch)
    let mut data = String::new();
    for i in 0..12_000usize {
        data.push_str(&format!("@r{}\n{}\n+\n{}\n", i, "ACGT".repeat(25), "I".repeat(100)));
    }
    data.push_str("@bad_read\nACGTACGTACGTACGT\n+\nIIIII\n");
    fs::write(&inp, &data).unwrap();

    for threads in ["2", "4"] {
        let out = d.join(format!("out_{}.fq", threads));
        let js = d.join(format!("j_{}.json", threads));
        let ht = d.join(format!("h_{}.html", threads));
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "-i", inp.to_str().unwrap(),
            "-o", out.to_str().unwrap(),
            "-j", js.to_str().unwrap(),
            "-h", ht.to_str().unwrap(),
            "-w", threads, "-A", "-G",
        ]);
        let res = run_with_timeout(&mut cmd, Duration::from_secs(10));
        assert!(
            !res.status.success(),
            "malformed FASTQ should exit non-zero at -w {}",
            threads
        );
    }

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_corrupt_gz_no_deadlock_multithreaded() {
    let d = temp_dir("corrupt_gz");
    let inp = d.join("corrupt.fastq.gz");
    // Write valid gzipped data then truncate/corrupt the middle & tail
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    for i in 0..12_000usize {
        writeln!(enc, "@r{}\n{}\n+\n{}", i, "ACGT".repeat(25), "I".repeat(100)).unwrap();
    }
    let mut gz = enc.finish().unwrap();
    // Truncate and corrupt tail bytes so decompression fails mid-stream
    let cut = gz.len() / 2;
    gz.truncate(cut);
    gz.extend_from_slice(&[0xFF, 0x00, 0xDE, 0xAD, 0xBE, 0xEF, 0x13, 0x37]);
    fs::write(&inp, &gz).unwrap();

    for threads in ["2", "4"] {
        let out = d.join(format!("out_{}.fastq.gz", threads));
        let js = d.join(format!("j_{}.json", threads));
        let ht = d.join(format!("h_{}.html", threads));
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "-i", inp.to_str().unwrap(),
            "-o", out.to_str().unwrap(),
            "-j", js.to_str().unwrap(),
            "-h", ht.to_str().unwrap(),
            "-w", threads, "-A", "-G",
        ]);
        let res = run_with_timeout(&mut cmd, Duration::from_secs(10));
        assert!(
            !res.status.success(),
            "corrupt .gz should exit non-zero without deadlock at -w {}",
            threads
        );
    }

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_pe_overlap_correction_merge_and_gz_determinism() {
    let d = temp_dir("pe_full");
    let in1 = d.join("r1.fastq.gz");
    let in2 = d.join("r2.fastq.gz");

    let ins80 = "ACGTACGTCTAGCTGATCGATCGTAGCTAGCTAGCATCGATCGATCGTAGTGCATGCATGCTAGCTAGCTAGCATCGATC";
    let r1_ov = &ins80[..60];
    let r2_ov = rc(&ins80[20..80]);
    let mut r2_mm = r2_ov.as_bytes().to_vec();
    r2_mm[30] = if r2_mm[30] != b'A' { b'A' } else { b'C' };
    let r2_mm_str = String::from_utf8(r2_mm).unwrap();
    let q1 = "I".repeat(60);
    let mut q2 = vec![b'I'; 60];
    q2[30] = b'/'; // Q14 -> should be corrected when paired with Q40
    let q2_str = String::from_utf8(q2).unwrap();

    let mut e1 = GzEncoder::new(Vec::new(), Compression::fast());
    let mut e2 = GzEncoder::new(Vec::new(), Compression::fast());
    for i in 0..5000usize {
        writeln!(e1, "@p{} 1:N:0:1\n{}\n+\n{}", i, r1_ov, q1).unwrap();
        writeln!(e2, "@p{} 2:N:0:1\n{}\n+\n{}", i, r2_mm_str, q2_str).unwrap();
    }
    fs::write(&in1, e1.finish().unwrap()).unwrap();
    fs::write(&in2, e2.finish().unwrap()).unwrap();

    // Run -c at -w 1 and -w 4 outputting .fastq.gz and verify decompressed bytes match 100%
    let o1_w1 = d.join("o1_w1.fastq.gz");
    let o2_w1 = d.join("o2_w1.fastq.gz");
    let o1_w4 = d.join("o1_w4.fastq.gz");
    let o2_w4 = d.join("o2_w4.fastq.gz");
    let js1 = d.join("j1.json");
    let ht1 = d.join("h1.html");
    let js4 = d.join("j4.json");
    let ht4 = d.join("h4.html");

    let st1 = Command::new(bin_path())
        .args([
            "-i", in1.to_str().unwrap(), "-I", in2.to_str().unwrap(),
            "-o", o1_w1.to_str().unwrap(), "-O", o2_w1.to_str().unwrap(),
            "-c", "-G", "-w", "1", "-j", js1.to_str().unwrap(), "-h", ht1.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st1.status.success(), "PE -w 1 failed: {}", String::from_utf8_lossy(&st1.stderr));

    let st4 = Command::new(bin_path())
        .args([
            "-i", in1.to_str().unwrap(), "-I", in2.to_str().unwrap(),
            "-o", o1_w4.to_str().unwrap(), "-O", o2_w4.to_str().unwrap(),
            "-c", "-G", "-w", "4", "-j", js4.to_str().unwrap(), "-h", ht4.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st4.status.success(), "PE -w 4 failed: {}", String::from_utf8_lossy(&st4.stderr));

    let gunzip = |p: &PathBuf| -> Vec<u8> {
        let mut dec = MultiGzDecoder::new(fs::File::open(p).unwrap());
        let mut out = Vec::new();
        dec.read_to_end(&mut out).unwrap();
        out
    };
    let d1_w1 = gunzip(&o1_w1);
    let d2_w1 = gunzip(&o2_w1);
    let d1_w4 = gunzip(&o1_w4);
    let d2_w4 = gunzip(&o2_w4);
    assert_eq!(d1_w1, d1_w4);
    assert_eq!(d2_w1, d2_w4);
    // Verify correction happened: r2 should now equal original r2_ov
    let d2_text = String::from_utf8(d2_w1).unwrap();
    let first_r2_seq = d2_text.lines().nth(1).unwrap();
    assert_eq!(first_r2_seq, r2_ov);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_simd_modes_and_both_failed_pe() {
    let d = temp_dir("simd_fail");
    let in1 = d.join("r1.fq");
    let in2 = d.join("r2.fq");
    let mut b1 = String::new();
    let mut b2 = String::new();
    for i in 0..200usize {
        if i % 10 == 0 {
            // Both reads fail length check
            b1.push_str(&format!("@f{}\nACGTAC\n+\nIIIIII\n", i));
            b2.push_str(&format!("@f{}\nACGTAC\n+\nIIIIII\n", i));
        } else {
            b1.push_str(&format!("@p{}\n{}\n+\n{}\n", i, "ACGT".repeat(25), "I".repeat(100)));
            b2.push_str(&format!("@p{}\n{}\n+\n{}\n", i, "TGCA".repeat(25), "I".repeat(100)));
        }
    }
    fs::write(&in1, &b1).unwrap();
    fs::write(&in2, &b2).unwrap();

    let mut ref_out1: Option<Vec<u8>> = None;
    let mut ref_out2: Option<Vec<u8>> = None;
    let mut ref_fail: Option<Vec<u8>> = None;
    for mode in ["auto", "avx512", "avx2", "scalar"] {
        let o1 = d.join(format!("o1_{}.fq", mode));
        let o2 = d.join(format!("o2_{}.fq", mode));
        let fo = d.join(format!("fail_{}.fq", mode));
        let st = Command::new(bin_path())
            .args([
                "--simd", mode,
                "-i", in1.to_str().unwrap(), "-I", in2.to_str().unwrap(),
                "-o", o1.to_str().unwrap(), "-O", o2.to_str().unwrap(),
                "--failed_out", fo.to_str().unwrap(),
                "-c", "-G", "-w", "2",
                "-j", "/dev/null", "-h", "/dev/null",
            ])
            .output()
            .unwrap();
        assert!(st.status.success(), "simd={} failed: {}", mode, String::from_utf8_lossy(&st.stderr));
        let d1 = fs::read(&o1).unwrap();
        let d2 = fs::read(&o2).unwrap();
        let df = fs::read(&fo).unwrap();
        // 20 pairs * 2 reads * 4 lines = 160 lines in failed_out
        assert_eq!(df.iter().filter(|&&b| b == b'\n').count(), 160, "both-failed PE reads missing in failed_out");
        if let Some(ref r1) = ref_out1 {
            assert_eq!(&d1, r1, "out1 mismatch for --simd {}", mode);
            assert_eq!(&d2, ref_out2.as_ref().unwrap(), "out2 mismatch for --simd {}", mode);
            assert_eq!(&df, ref_fail.as_ref().unwrap(), "failed_out mismatch for --simd {}", mode);
        } else {
            ref_out1 = Some(d1);
            ref_out2 = Some(d2);
            ref_fail = Some(df);
        }
    }

    let _ = fs::remove_dir_all(&d);
}

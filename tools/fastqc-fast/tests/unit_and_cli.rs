use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_fastqc-fast")
}

#[test]
fn test_version_and_help() {
    let out = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "FastQC v0.11.2 (fastqc-fast 0.3.0)"
    );

    let out = Command::new(bin_path()).arg("--help").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("SYNOPSIS"));
}

#[test]
fn test_fastq_stdin_and_extract() {
    let dir = std::env::temp_dir().join(format!("fastqc_fast_test_stdin_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mut fastq = String::new();
    for i in 0..200 {
        let seq = if i < 20 {
            "AAAAAGATCGGAAGAGCACACGTCTGAACTCCAGTCACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        } else {
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
        };
        let qual = format!("?{}", "I".repeat(seq.len() - 1));
        fastq.push_str(&format!(
            "@INST:1:FC:1:1101:{}:100 1:N:0:ACT\n{}\n+\n{}\n",
            i, seq, qual
        ));
    }

    let mut child = Command::new(bin_path())
        .args(["-q", "--extract", "-o", dir.to_str().unwrap(), "stdin"])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(fastq.as_bytes()).unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());

    let data = fs::read_to_string(dir.join("stdin_fastqc/fastqc_data.txt")).unwrap();
    let summary = fs::read_to_string(dir.join("stdin_fastqc/summary.txt")).unwrap();
    assert!(data.contains("##FastQC\t0.11.2"));
    assert!(data.contains("Total Sequences\t200"));
    assert!(data.contains("Encoding\tSanger / Illumina 1.9"));
    assert!(data.contains(">>Adapter Content\t"));
    assert!(summary.contains("PASS\tBasic Statistics\tstdin"));
    assert!(dir.join("stdin_fastqc.zip").exists());
    assert!(dir.join("stdin_fastqc.html").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_sam_and_nogroup_and_determinism() {
    let dir = std::env::temp_dir().join(format!("fastqc_fast_test_sam_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let sam_path = dir.join("reads.sam");
    let mut sam = String::from("@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:1000\n");
    for i in 0..150 {
        let flag = if i % 2 == 0 { 0 } else { 16 };
        let seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let qual = format!("?{}", "I".repeat(seq.len() - 1));
        sam.push_str(&format!(
            "R{}\t{}\tchr1\t10\t60\t76M\t*\t0\t0\t{}\t{}\n",
            i, flag, seq, qual
        ));
    }
    fs::write(&sam_path, sam).unwrap();

    let st = Command::new(bin_path())
        .args([
            "-q",
            "--extract",
            "--nogroup",
            "-f",
            "sam",
            "-o",
            dir.to_str().unwrap(),
            sam_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let data = fs::read_to_string(dir.join("reads_fastqc/fastqc_data.txt")).unwrap();
    assert!(data.contains("Total Sequences\t150"));
    assert!(data.contains("Encoding\tSanger / Illumina 1.9"));
    assert!(data.contains("\n40\t40.0\t40.0\t40.0\t40.0\t40.0\t40.0\n"));
    assert!(data.contains("\n76\t35.0\t"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_parallel_determinism_1t_vs_4t() {
    let dir = std::env::temp_dir().join(format!("fastqc_fast_test_det_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let out1 = dir.join("out1");
    let out4 = dir.join("out4");
    fs::create_dir_all(&out1).unwrap();
    fs::create_dir_all(&out4).unwrap();

    // Generate >10,000 reads so OverRep freezes at 8,000 and Phase B runs in parallel
    let fq_path = dir.join("det.fastq");
    let mut f = fs::File::create(&fq_path).unwrap();
    let bases = [b'A', b'C', b'G', b'T'];
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut seq = [0u8; 100];
    let qual = "I".repeat(100);
    for i in 0..12_000u64 {
        for s in seq.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *s = bases[(state as usize) & 3];
        }
        let s_str = std::str::from_utf8(&seq).unwrap();
        writeln!(
            f,
            "@INST:1:FC:1:{}:{}:100 1:N:0:ACT\n{}\n+\n{}",
            1101 + (i % 5),
            i,
            s_str,
            qual
        )
        .unwrap();
    }
    drop(f);

    assert!(Command::new(bin_path())
        .args([
            "-q",
            "--extract",
            "-t",
            "1",
            "-o",
            out1.to_str().unwrap(),
            fq_path.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args([
            "-q",
            "--extract",
            "-t",
            "4",
            "-o",
            out4.to_str().unwrap(),
            fq_path.to_str().unwrap()
        ])
        .status()
        .unwrap()
        .success());

    let d1 = fs::read_to_string(out1.join("det_fastqc/fastqc_data.txt")).unwrap();
    let d4 = fs::read_to_string(out4.join("det_fastqc/fastqc_data.txt")).unwrap();
    assert_eq!(d1, d4, "-t 1 and -t 4 must produce bit-identical fastqc_data.txt");

    let s1 = fs::read_to_string(out1.join("det_fastqc/summary.txt")).unwrap();
    let s4 = fs::read_to_string(out4.join("det_fastqc/summary.txt")).unwrap();
    assert_eq!(s1, s4, "-t 1 and -t 4 must produce bit-identical summary.txt");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_malformed_fastq_gz_multithread_no_deadlock() {
    use flate2::write::GzEncoder;
    use flate2::Compression;

    let dir = std::env::temp_dir().join(format!("fastqc_fast_test_badgz_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Generate >8,500 valid unique reads so Phase B starts, then inject malformed FASTQ records
    // across many chunks to verify bounded queue closes cleanly without hanging.
    let gz_path = dir.join("malformed.fastq.gz");
    let f = fs::File::create(&gz_path).unwrap();
    let mut gz = GzEncoder::new(f, Compression::fast());
    let bases = [b'A', b'C', b'G', b'T'];
    let mut state: u64 = 0xdead_beef_cafe_babe;
    let mut seq = [0u8; 80];
    let qual = format!("?{}", "I".repeat(79));
    for i in 0..9_000u64 {
        for s in seq.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *s = bases[(state as usize) & 3];
        }
        writeln!(
            gz,
            "@INST:1:FC:1:1101:{}:100 1:N:0:ACT\n{}\n+\n{}",
            i,
            std::str::from_utf8(&seq).unwrap(),
            qual
        )
        .unwrap();
    }
    // Inject malformed records (missing '+' midline and bad header) followed by many more reads
    for i in 0..10_000u64 {
        writeln!(gz, "BAD_HEADER_{}\nACGTACGT\nBAD_MID\nIIIIIIII", i).unwrap();
    }
    gz.finish().unwrap();

    let out = Command::new(bin_path())
        .args(["-q", "-t", "4", "-o", dir.to_str().unwrap(), gz_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "malformed fastq.gz should fail cleanly with non-zero exit"
    );

    let _ = fs::remove_dir_all(&dir);
}


use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_seqtk-fast"))
}

fn run_cmd(args: &[&str], stdin_data: Option<&[u8]>) -> (i32, Vec<u8>, Vec<u8>) {
    let mut cmd = Command::new(bin());
    cmd.args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().expect("spawn seqtk-fast");
    if let Some(data) = stdin_data {
        if let Some(mut sin) = child.stdin.take() {
            let _ = sin.write_all(data);
        }
    }
    let out = child.wait_with_output().expect("wait seqtk-fast");
    (out.status.code().unwrap_or(-1), out.stdout, out.stderr)
}

#[test]
fn test_info_and_usage() {
    let (code, out, _err) = run_cmd(&["--info"], None);
    assert_eq!(code, 0);
    let s = String::from_utf8_lossy(&out);
    assert!(s.contains("seqtk-fast"), "unexpected --info: {}", s);

    let (code, _out, err) = run_cmd(&[], None);
    assert_eq!(code, 1);
    let e = String::from_utf8_lossy(&err);
    assert!(e.contains("Usage:   seqtk <command>"));
}

#[test]
fn test_revcomp_and_seq_flags() {
    let fq = b"@r1 desc here\nACGTacgtRYKMSWBDHVN\n+\nIIIIIIIIIIIIIIIIIII\n@r2\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\n!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II!!II\n";

    let (code, out, _) = run_cmd(&["seq", "-r", "-"], Some(fq));
    assert_eq!(code, 0);
    let s = String::from_utf8(out).unwrap();
    assert!(s.contains("@r1 desc here\nNBDHVWSKMRYacgtACGT\n"));

    let (code, out, _) = run_cmd(&["seq", "-A", "-q", "20", "-n", "N", "-"], Some(fq));
    assert_eq!(code, 0);
    let s = String::from_utf8(out).unwrap();
    assert!(s.starts_with(">r1 desc here\n"));
    assert!(s.contains(">r2\nNN"));
}

#[test]
fn test_comp_and_fqchk_determinism_mt() {
    let mut fq = Vec::new();
    for i in 0..20_000 {
        fq.extend_from_slice(
            format!(
                "@read_{} cmt\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTCG\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n",
                i
            )
            .as_bytes(),
        );
    }
    let dir = std::env::temp_dir().join(format!("seqtk_fast_ut_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let p = dir.join("det.fq");
    fs::write(&p, &fq).unwrap();
    let ps = p.to_str().unwrap();

    for cmd in &["comp", "fqchk", "trimfq"] {
        let (c1, o1, _) = run_cmd(&["-@", "1", cmd, ps], None);
        let (c4, o4, _) = run_cmd(&["-@", "4", cmd, ps], None);
        assert_eq!(c1, 0);
        assert_eq!(c4, 0);
        assert_eq!(o1, o4, "1t != 4t on {}", cmd);
    }

    let (c1, o1, _) = run_cmd(&["-@", "1", "seq", "-r", ps], None);
    let (c4, o4, _) = run_cmd(&["-@", "4", "seq", "-r", ps], None);
    assert_eq!(c1, 0);
    assert_eq!(c4, 0);
    assert_eq!(o1, o4, "1t != 4t on seq -r");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_malformed_input_multithread_no_deadlock() {
    // Regression test: malformed/corrupt gzip and truncated FASTQ under multi-threading
    // MUST terminate promptly without deadlocking on bounded queues.
    let dir = std::env::temp_dir().join(format!("seqtk_fast_malformed_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);

    // 1. Corrupt/truncated gzip stream (magic header followed by garbage)
    let bad_gz = dir.join("corrupt.fq.gz");
    let mut gz_bytes = vec![0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03];
    gz_bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33]);
    fs::write(&bad_gz, &gz_bytes).unwrap();

    // 2. Truncated FASTQ (quality shorter than sequence, plus trailing partial record)
    let trunc_fq = dir.join("trunc.fq");
    let mut bad_fq = Vec::new();
    for i in 0..5000 {
        bad_fq.extend_from_slice(
            format!("@r{}\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n", i).as_bytes(),
        );
    }
    bad_fq.extend_from_slice(b"@broken\nACGTACGTACGTACGT\n+\nIIII\n@partial_only\nACGT");
    fs::write(&trunc_fq, &bad_fq).unwrap();

    for (path, label) in &[(&bad_gz, "corrupt.gz"), (&trunc_fq, "trunc.fq")] {
        for sub in &[
            vec!["-@", "4", "comp", path.to_str().unwrap()],
            vec!["-@", "4", "fqchk", path.to_str().unwrap()],
            vec!["-@", "4", "seq", "-r", path.to_str().unwrap()],
            vec!["-@", "4", "trimfq", path.to_str().unwrap()],
        ] {
            let t0 = Instant::now();
            let mut child = Command::new(bin())
                .args(sub)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn");
            let deadline = Duration::from_secs(10);
            loop {
                match child.try_wait().expect("try_wait") {
                    Some(_status) => break,
                    None => {
                        if t0.elapsed() > deadline {
                            let _ = child.kill();
                            panic!(
                                "DEADLOCK on malformed input {} with args {:?}",
                                label, sub
                            );
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_broken_pipe_multithread_no_deadlock() {
    // Closing stdout early while multi-threaded workers are running must exit cleanly without hang
    let dir = std::env::temp_dir().join(format!("seqtk_fast_epipe_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let p = dir.join("big.fq");
    let mut fq = Vec::with_capacity(4 * 1024 * 1024);
    for i in 0..15_000 {
        fq.extend_from_slice(
            format!("@read_{}\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n", i).as_bytes(),
        );
    }
    fs::write(&p, &fq).unwrap();

    let t0 = Instant::now();
    let mut child = Command::new(bin())
        .args(["-@", "4", "seq", "-r", p.to_str().unwrap()])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    // Drop stdout immediately to trigger EPIPE
    drop(child.stdout.take());
    loop {
        match child.try_wait().expect("try_wait") {
            Some(_) => break,
            None => {
                if t0.elapsed() > Duration::from_secs(10) {
                    let _ = child.kill();
                    panic!("DEADLOCK on broken stdout pipe under MT");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

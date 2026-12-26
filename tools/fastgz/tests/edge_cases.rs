use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_fastgz");
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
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

fn run_cmd_stdin(program: &str, args: &[&str], input: &[u8]) -> Vec<u8> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {program}: {e}"));
    let mut stdin = child.stdin.take().expect("stdin");
    let data = input.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let out = child
        .wait_with_output()
        .unwrap_or_else(|e| panic!("wait {program}: {e}"));
    writer.join().expect("stdin writer thread");
    assert!(
        out.status.success(),
        "{program} {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let stdout = run_cmd_stdin("sha256sum", &[], bytes);
    String::from_utf8(stdout)
        .expect("utf8 sha256sum")
        .split_whitespace()
        .next()
        .expect("digest")
        .to_string()
}

fn run_fastgz(args: &[&str], input: &[u8]) -> Vec<u8> {
    run_cmd_stdin(BIN, args, input)
}

fn run_decompress_file(program: &str, args: &[&str], path: &Path) -> Vec<u8> {
    let file = fs::File::open(path).expect("open compressed file");
    let out = Command::new(program)
        .args(args)
        .stdin(Stdio::from(file))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap_or_else(|e| panic!("spawn {program}: {e}"));
    assert!(
        out.status.success(),
        "{program} {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn tool_exists(name: &str) -> bool {
    Command::new("which")
        .arg(name)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn check_roundtrip_and_interop(label: &str, raw: &[u8], bgzf: bool) {
    let dir = TempDir::new(label);
    let expected_sha = sha256_bytes(raw);
    let mut comp_args = vec!["-c", "-6", "-p", "2"];
    if bgzf {
        comp_args.push("--bgzf");
    }
    let compressed = run_fastgz(&comp_args, raw);
    let gz_path = dir.file(if bgzf { "data.bgzf" } else { "data.gz" });
    fs::write(&gz_path, &compressed).expect("write compressed");

    let dec_pipe = run_fastgz(&["-dc"], &compressed);
    assert_eq!(
        sha256_bytes(&dec_pipe),
        expected_sha,
        "{label} pipe SHA-256 mismatch"
    );

    let dec_file_1 = run_decompress_file(BIN, &["-dc", "-p", "1"], &gz_path);
    assert_eq!(
        sha256_bytes(&dec_file_1),
        expected_sha,
        "{label} file 1t SHA-256 mismatch"
    );

    let gz_str = gz_path.to_str().expect("utf8 path");
    let dec_file_4 = Command::new(BIN)
        .args(["-dc", "-p", "4", gz_str])
        .output()
        .expect("spawn fastgz file");
    assert!(dec_file_4.status.success(), "{label} fastgz -dc -p 4 failed");
    assert_eq!(
        sha256_bytes(&dec_file_4.stdout),
        expected_sha,
        "{label} file 4t SHA-256 mismatch"
    );

    if tool_exists("gzip") {
        let dec_gzip = run_decompress_file("gzip", &["-dc"], &gz_path);
        assert_eq!(
            sha256_bytes(&dec_gzip),
            expected_sha,
            "{label} gzip -dc SHA-256 mismatch"
        );
    }

    if bgzf && tool_exists("bgzip") {
        let dec_bgzip = run_decompress_file("bgzip", &["-dc"], &gz_path);
        assert_eq!(
            sha256_bytes(&dec_bgzip),
            expected_sha,
            "{label} bgzip -dc SHA-256 mismatch"
        );
    }
}

#[test]
fn empty_input_roundtrip_and_interop() {
    check_roundtrip_and_interop("empty_gzip", b"", false);
    check_roundtrip_and_interop("empty_bgzf", b"", true);
}

#[test]
fn single_byte_input_roundtrip_and_interop() {
    check_roundtrip_and_interop("one_byte_gzip", b"A", false);
    check_roundtrip_and_interop("one_byte_bgzf", b"A", true);
}

#[test]
fn bgzf_exact_64k_boundary_roundtrip_and_interop() {
    let pattern = b"ACGTN0123456789\n";
    let exact_64k: Vec<u8> = pattern.iter().copied().cycle().take(65_536).collect();
    let exact_max_block: Vec<u8> = pattern.iter().copied().cycle().take(65_280).collect();
    check_roundtrip_and_interop("bgzf_65536", &exact_64k, true);
    check_roundtrip_and_interop("bgzf_65280", &exact_max_block, true);
}

#[test]
fn concatenated_multimember_gzip_roundtrip_and_interop() {
    let dir = TempDir::new("concat_multimember");
    let mut part_large = Vec::with_capacity(900_000);
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let bases = b"ACGT";
    for i in 0..8_000u32 {
        part_large.extend_from_slice(format!("@R{i:05}\n").as_bytes());
        for _ in 0..50 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            part_large.push(bases[((state >> 32) & 3) as usize]);
        }
        part_large.extend_from_slice(b"\n+\n");
        for _ in 0..50 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            part_large.push(b'!' + ((state >> 32) % 40) as u8);
        }
        part_large.push(b'\n');
    }
    let parts: Vec<&[u8]> = vec![b"", b"X", b"hello\n", &part_large];

    let mut raw = Vec::new();
    let mut concat_gz = Vec::new();
    for (idx, part) in parts.iter().enumerate() {
        raw.extend_from_slice(part);
        let member = if idx == 2 && tool_exists("gzip") {
            run_cmd_stdin("gzip", &["-c", "-6"], part)
        } else {
            run_fastgz(&["-c", "-6", "-p", "1", "-b", "128K"], part)
        };
        concat_gz.extend_from_slice(&member);
    }

    let expected_sha = sha256_bytes(&raw);
    assert!(
        concat_gz.len() >= 128 * 1024,
        "concatenated stream ({} bytes) must trigger parallel scan",
        concat_gz.len()
    );
    let gz_path = dir.file("concat.gz");
    fs::write(&gz_path, &concat_gz).expect("write concat.gz");
    let gz_str = gz_path.to_str().expect("utf8 path");

    for threads in ["1", "4"] {
        let out = Command::new(BIN)
            .args(["-dc", "-p", threads, gz_str])
            .output()
            .expect("spawn fastgz");
        assert!(
            out.status.success(),
            "fastgz -dc -p {threads} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            sha256_bytes(&out.stdout),
            expected_sha,
            "concatenated multi-member SHA-256 mismatch at {threads}t"
        );
    }

    let pipe_out = run_fastgz(&["-dc"], &concat_gz);
    assert_eq!(
        sha256_bytes(&pipe_out),
        expected_sha,
        "concatenated multi-member pipe SHA-256 mismatch"
    );

    if tool_exists("gzip") {
        let gzip_out = run_decompress_file("gzip", &["-dc"], &gz_path);
        assert_eq!(
            sha256_bytes(&gzip_out),
            expected_sha,
            "concatenated multi-member gzip -dc SHA-256 mismatch"
        );
    }
}

#[test]
fn balanced_is_level_four_and_respects_explicit_block_size() {
    let raw: Vec<u8> = (0..220_000).map(|i| (i % 251) as u8).collect();
    for block in ["1M", "256K"] {
        let balanced = run_fastgz(&["-c", "--balanced", "-b", block, "-p1"], &raw);
        let explicit = run_fastgz(&["-c", "-4", "-b", block, "-p1"], &raw);
        assert_eq!(balanced, explicit);
        assert_eq!(run_fastgz(&["-dc"], &balanced), raw);
    }
    // A later explicit level wins, like the existing --fast/--best switches.
    let balanced_then_nine = run_fastgz(&["-c", "--balanced", "-9"], &raw);
    assert_eq!(balanced_then_nine, run_fastgz(&["-c", "-9"], &raw));
}

#[test]
fn experimental_decoder_options_require_valid_mode_and_budget() {
    for args in [
        vec!["--parallel-large"],
        vec!["--rapidgzip"],
        vec!["-dc", "--rapidgzip", "--parallel-large"],
        vec!["-d", "--rapidgzip", "missing.gz"],
        vec!["-dc", "--parallel-large"],
        vec!["-dc", "--rapidgzip"],
    ] {
        let status = Command::new(BIN).args(args).stdin(Stdio::null())
            .stdout(Stdio::null()).stderr(Stdio::null()).status().unwrap();
        assert!(!status.success());
    }
    let dir = TempDir::new("rapidgzip_budget");
    let file = dir.file("sample.gz");
    fs::write(&file, run_fastgz(&["-c"], b"test")).unwrap();
    let status = Command::new(BIN).args(["-dc", "--rapidgzip", "-p1"])
        .arg(&file).stdout(Stdio::null()).stderr(Stdio::null()).status().unwrap();
    assert!(!status.success());
}

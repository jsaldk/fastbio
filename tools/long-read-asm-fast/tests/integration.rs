use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use long_read_asm_fast::adapters::flye::FlyeConfig;
use long_read_asm_fast::adapters::hifiasm::HifiasmConfig;
use long_read_asm_fast::checkpoint::{
    build_params_key, compute_input_fingerprint, read_checkpoint, verify_checkpoint,
    write_checkpoint_atomic, CheckpointRecord, CHECKPOINT_SCHEMA,
};
use long_read_asm_fast::device::{DeviceChoice, DeviceReport};
use long_read_asm_fast::fastq::parse_records_from_reader;
use long_read_asm_fast::minimizer::{extract_hpc_minimizers_into, homopolymer_compress_into};
use long_read_asm_fast::profiler::{compute_nxx, profile_reads, ProfileConfig, TriageStatus};
use long_read_asm_fast::sha256::sha256_bytes;

fn make_synthetic_genome(len: usize, seed: u64) -> Vec<u8> {
    let bases = [b'A', b'C', b'G', b'T'];
    let mut x = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(bases[((x >> 33) as usize) & 3]);
    }
    out
}

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "long_read_asm_fast_test_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

#[test]
fn sha256_known_vector() {
    assert_eq!(
        sha256_bytes(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn exact_n50_n90_l50_l90() {
    // Lengths desc: [100, 80, 60, 40, 20], total = 300.
    // 50% threshold = 150 -> 100 + 80 = 180 >= 150 => N50=80, L50=2.
    // 90% threshold = 270 -> 100 + 80 + 60 + 40 = 280 >= 270 => N90=40, L90=4.
    let lens = vec![100, 80, 60, 40, 20];
    assert_eq!(compute_nxx(&lens, 300, 50), (80, 2));
    assert_eq!(compute_nxx(&lens, 300, 90), (40, 4));
    assert_eq!(compute_nxx(&[], 0, 50), (0, 0));
}

#[test]
fn hpc_collapses_homopolymers_and_matches_minimizers() {
    let mut a = Vec::new();
    let mut b = Vec::new();
    homopolymer_compress_into(b"AAAACCCCGGTTTAA", &mut a);
    homopolymer_compress_into(b"ACGGTAAA", &mut b);
    assert_eq!(a, b"ACGTA");
    assert_eq!(b, b"ACGTA");

    let s1 = b"ACGTACGTACGTACGTTAGCGATCGATACGTA";
    let s2 = b"AAACCCGGGTTTACGTACGTACGTTAGCGATCGATACGTA";
    let mut hpc = Vec::new();
    let mut win = VecDeque::new();
    let mut m1 = Vec::new();
    let mut m2 = Vec::new();
    extract_hpc_minimizers_into(s1, 9, 5, &mut hpc, &mut win, &mut m1);
    extract_hpc_minimizers_into(s2, 9, 5, &mut hpc, &mut win, &mut m2);
    assert!(!m1.is_empty());
    assert_eq!(
        m1.iter().map(|h| h.hash).collect::<Vec<_>>(),
        m2.iter().map(|h| h.hash).collect::<Vec<_>>()
    );
}

#[test]
fn triage_overlap_graph_and_thread_determinism() {
    let genome = make_synthetic_genome(8000, 42);
    let mut fq = String::new();
    // 20 overlapping HiFi-like reads (~1200 bp, ~400 bp step, Q30 = '?')
    for i in 0..20usize {
        let start = i * 320;
        let end = (start + 1200).min(genome.len());
        let seq = std::str::from_utf8(&genome[start..end]).unwrap();
        let qual = "?".repeat(seq.len());
        fq.push_str(&format!("@hifi_{i}\n{seq}\n+\n{qual}\n"));
    }
    // 1 exact duplicate of read 0
    let dup_seq = std::str::from_utf8(&genome[0..1200]).unwrap();
    fq.push_str(&format!("@dup_0\n{dup_seq}\n+\n{}\n", "?".repeat(1200)));
    // 1 short read
    fq.push_str("@short_0\nACGTACGT\n+\n????????\n");
    // 1 low-quality read (Q5 = '&')
    fq.push_str(&format!("@lowq_0\n{dup_seq}\n+\n{}\n", "&".repeat(1200)));

    let (fmt, recs) = parse_records_from_reader(fq.as_bytes()).expect("parse fastq");
    assert_eq!(fmt, long_read_asm_fast::fastq::SeqFormat::Fastq);

    let mut json_outputs = Vec::new();
    for t in [1usize, 8, 16] {
        let cfg = ProfileConfig {
            k: 13,
            w: 7,
            min_len: 500,
            min_q: 20.0,
            min_shared: 3,
            max_bucket: 64,
            threads: t,
            device: DeviceChoice::Gpu,
        };
        let rep = profile_reads("synthetic.fastq", "fastq", &recs, &cfg);
        assert_eq!(rep.total_reads, 23);
        assert_eq!(rep.kept_reads, 20);
        assert_eq!(rep.filtered_low_len, 1);
        assert_eq!(rep.filtered_low_q, 1);
        assert_eq!(rep.filtered_duplicate, 1);
        assert!(rep.device.fallback_used);
        assert_eq!(rep.device.active, "cpu");
        assert!(rep.graph.edges > 0);
        assert_eq!(rep.graph.components, 1);
        assert!(rep.sketch.peak_coverage >= 2);
        assert_eq!(rep.per_read[20].status, TriageStatus::Duplicate);
        assert_eq!(rep.per_read[21].status, TriageStatus::LowLength);
        assert_eq!(rep.per_read[22].status, TriageStatus::LowQuality);

        // Normalize threads_used field before byte-exact equality check.
        let normalized = rep
            .to_json()
            .replace(&format!("\"threads_used\": {},", rep.threads_used), "\"threads_used\": X,");
        json_outputs.push(normalized);
    }
    assert_eq!(json_outputs[0], json_outputs[1]);
    assert_eq!(json_outputs[1], json_outputs[2]);
}

#[test]
fn checkpoint_atomic_roundtrip_and_mismatch_fail_closed() {
    let dir = make_temp_dir("ckpt");
    let fq_path = dir.join("reads.fq");
    let cp_path = dir.join("profile.ckpt");
    fs::write(&fq_path, "@r1\nACGTACGTACGT\n+\n????????????\n").unwrap();

    let sha = compute_input_fingerprint(&fq_path).unwrap();
    let params = build_params_key(15, 10, 0, 0.0, 3, 64);
    let rec = CheckpointRecord {
        schema: CHECKPOINT_SCHEMA.to_string(),
        input_sha256: sha.clone(),
        params_key: params.clone(),
        report_json: "{\"ok\":true}\n".to_string(),
    };
    write_checkpoint_atomic(&cp_path, &rec).unwrap();
    let loaded = read_checkpoint(&cp_path).unwrap();
    verify_checkpoint(&loaded, &sha, &params).unwrap();

    // Mutate params -> must fail closed.
    let wrong_params = build_params_key(17, 10, 0, 0.0, 3, 64);
    assert!(verify_checkpoint(&loaded, &sha, &wrong_params).is_err());

    // Mutate input -> must fail closed.
    fs::write(&fq_path, "@r1\nACGTACGTACGA\n+\n????????????\n").unwrap();
    let new_sha = compute_input_fingerprint(&fq_path).unwrap();
    assert!(verify_checkpoint(&loaded, &new_sha, &params).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adapters_keep_separate_licenses_and_cli_semantics() {
    let flye_args = [
        "--nano-hq",
        "ont.fastq",
        "--out-dir",
        "out_flye",
        "--threads",
        "8",
        "--genome-size",
        "5m",
        "--iterations",
        "2",
        "--meta",
        "--device",
        "gpu",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    let flye_cfg = FlyeConfig::parse_args(&flye_args).expect("parse flye args");
    let flye_json = flye_cfg.render_manifest_json();
    assert!(flye_json.contains("\"assembler\": \"flye\""));
    assert!(flye_json.contains("\"upstream_license\": \"BSD-3-Clause\""));
    assert!(flye_json.contains("\"source_bundled\": false"));
    assert!(flye_json.contains("\"fallback_used\":true"));
    assert!(flye_json.contains("\"--nano-hq\""));

    let hifi_args = [
        "-o",
        "asm_hifi",
        "-t",
        "16",
        "-k",
        "51",
        "-w",
        "51",
        "--primary",
        "--device",
        "auto",
        "hifi.fastq",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    let hifi_cfg = HifiasmConfig::parse_args(&hifi_args).expect("parse hifiasm args");
    let hifi_json = hifi_cfg.render_manifest_json();
    assert!(hifi_json.contains("\"assembler\": \"hifiasm\""));
    assert!(hifi_json.contains("\"upstream_license\": \"MIT\""));
    assert!(hifi_json.contains("\"source_bundled\": false"));
    assert!(hifi_json.contains("\"active\":\"cpu\""));
    assert!(hifi_json.contains("\"--primary\""));

    let dev_cpu = DeviceReport::resolve(DeviceChoice::Cpu);
    assert!(!dev_cpu.fallback_used);
    assert!(DeviceChoice::parse("tpu").is_err());
}

#[test]
fn cli_smoke_profile_filter_and_error_paths() {
    let bin = env!("CARGO_BIN_EXE_long-read-asm-fast");
    let dir = make_temp_dir("cli");
    let fq_path = dir.join("in.fq");
    let out_fq = dir.join("out.fq");
    let cp_path = dir.join("in.ckpt");
    let genome = make_synthetic_genome(4000, 7);
    let mut fq = String::new();
    for i in 0..8 {
        let s = i * 300;
        let e = (s + 1000).min(genome.len());
        let seq = std::str::from_utf8(&genome[s..e]).unwrap();
        fq.push_str(&format!("@r{i}\n{seq}\n+\n{}\n", "I".repeat(seq.len())));
    }
    fq.push_str("@tiny\nACGT\n+\nIIII\n");
    fs::write(&fq_path, &fq).unwrap();

    let out = Command::new(bin)
        .args([
            "filter",
            "--min-len",
            "500",
            "--json",
            "--out-fastq",
            out_fq.to_str().unwrap(),
            "--checkpoint",
            cp_path.to_str().unwrap(),
            fq_path.to_str().unwrap(),
        ])
        .output()
        .expect("run filter");
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"kept\": 8"));
    assert!(stdout.contains("\"filtered_low_len\": 1"));
    assert!(out_fq.exists());
    assert!(cp_path.exists());

    let verify = Command::new(bin)
        .args([
            "profile",
            "--min-len",
            "500",
            "--verify-checkpoint",
            "--checkpoint",
            cp_path.to_str().unwrap(),
            fq_path.to_str().unwrap(),
        ])
        .output()
        .expect("verify ckpt");
    assert!(verify.status.success());

    let bad = Command::new(bin)
        .args(["flye-plan", "--bogus-flag"])
        .output()
        .expect("run bad flye-plan");
    assert!(!bad.status.success());

    let _ = fs::remove_dir_all(&dir);
}

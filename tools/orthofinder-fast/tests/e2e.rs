use std::fs;
use std::path::PathBuf;
use std::process::Command;

use orthofinder_fast::adapters::{
    check_mcl_fast_graph_guard, resolve_device, BackendKind, BackendProbe, DeviceRequest, Stage,
    DEFAULT_MCL_FAST_SAFE_EDGES,
};
use orthofinder_fast::fasta::ingest_proteomes;
use orthofinder_fast::mcl::{cluster_mcl, MclParams};
use orthofinder_fast::normalize::{build_normalized_graph, parse_outfmt6_hits, NormParams};
use orthofinder_fast::sha256::sha256_hex;
use orthofinder_fast::synthetic::generate_synthetic_dataset;

fn temp_test_dir(tag: &str) -> PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join(format!("orthofinder_fast_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn sha256_matches_nist_abc() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn device_gpu_reports_honest_cpu_fallback() {
    let rep = resolve_device(DeviceRequest::Gpu);
    assert_eq!(rep.selected, "cpu");
    assert!(rep
        .fallback_reason
        .as_deref()
        .unwrap_or("")
        .contains("CPU-only"));
}

#[test]
fn mcl_fast_issue_20_guard_blocks_large_graph_unless_opted_in() {
    let probe = BackendProbe {
        stage: Stage::Cluster,
        name: "mcl-fast".to_string(),
        kind: BackendKind::FastBio,
        path: Some(PathBuf::from("/usr/bin/false")),
        version: Some("0.2.0".to_string()),
        qualified: true,
        notes: None,
    };
    assert!(check_mcl_fast_graph_guard(&probe, DEFAULT_MCL_FAST_SAFE_EDGES, false).is_ok());
    assert!(check_mcl_fast_graph_guard(&probe, DEFAULT_MCL_FAST_SAFE_EDGES + 1, false).is_err());
    assert!(check_mcl_fast_graph_guard(&probe, DEFAULT_MCL_FAST_SAFE_EDGES + 1, true).is_ok());
}

#[test]
fn normalize_is_byte_deterministic_across_threads_and_recovers_families() {
    let dir = temp_test_dir("norm_det");
    generate_synthetic_dataset(&dir, 4, 30, 0.5, 1337).expect("generate synthetic");
    let index = ingest_proteomes(&dir.join("proteomes")).expect("ingest");
    let (hits, total) = parse_outfmt6_hits(&dir.join("blast_hits.tsv"), &index, 1e-3).expect("parse");
    assert!(total > 0);

    let g1 = build_normalized_graph(
        &index,
        &hits,
        &NormParams {
            threads: 1,
            ..NormParams::default()
        },
    );
    let g4 = build_normalized_graph(
        &index,
        &hits,
        &NormParams {
            threads: 4,
            ..NormParams::default()
        },
    );
    assert_eq!(g1.edges.len(), g4.edges.len());
    for (a, b) in g1.edges.iter().zip(g4.edges.iter()) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2.to_bits(), b.2.to_bits());
    }

    let clusters = cluster_mcl(
        index.sequences.len(),
        &g1.edges,
        MclParams {
            inflation: 1.5,
            ..MclParams::default()
        },
    );
    let assigned: usize = clusters.iter().filter(|c| c.len() >= 2).count();
    assert!(
        (28..=34).contains(&assigned),
        "expected ~30 recovered families, got {assigned}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_e2e_and_checkpoint_resume() {
    let dir = temp_test_dir("cli_e2e");
    let data = dir.join("data");
    let out = dir.join("out");
    generate_synthetic_dataset(&data, 6, 24, 0.5, 7).expect("generate");

    let bin = env!("CARGO_BIN_EXE_orthofinder-fast");
    let st1 = Command::new(bin)
        .args([
            "-f",
            data.join("proteomes").to_str().unwrap(),
            "--blast-hits",
            data.join("blast_hits.tsv").to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "-t",
            "4",
            "--builtin-mcl",
            "--device",
            "gpu",
        ])
        .output()
        .expect("run cli");
    assert!(st1.status.success(), "stderr: {}", String::from_utf8_lossy(&st1.stderr));
    let stderr1 = String::from_utf8_lossy(&st1.stderr);
    assert!(stderr1.contains("device fallback"), "expected honest fallback message");

    let og_tsv = fs::read_to_string(out.join("Orthogroups/Orthogroups.tsv")).expect("read OGs");
    assert!(og_tsv.starts_with("Orthogroup\tspecies_00\tspecies_01"));
    assert!(og_tsv.contains("OG0000000"));
    let manifest = fs::read_to_string(
        out.join("Comparative_Genomics_Statistics/orthofinder_fast_manifest.json"),
    )
    .expect("read manifest");
    assert!(manifest.contains("\"selected\": \"cpu\""));
    assert!(manifest.contains("\"cached\": false"));

    // Second run should hit content-addressed checkpoints.
    let st2 = Command::new(bin)
        .args([
            "-f",
            data.join("proteomes").to_str().unwrap(),
            "--blast-hits",
            data.join("blast_hits.tsv").to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "-t",
            "4",
            "--builtin-mcl",
        ])
        .output()
        .expect("run cli resume");
    assert!(st2.status.success());
    let manifest2 = fs::read_to_string(
        out.join("Comparative_Genomics_Statistics/orthofinder_fast_manifest.json"),
    )
    .expect("read manifest2");
    assert!(manifest2.contains("\"stage\": \"normalize\", \"elapsed_ms\":"));
    assert!(manifest2.contains("\"cached\": true"));

    // Third run with --no-resume must succeed and recompute without cached hits.
    let st3 = Command::new(bin)
        .args([
            "-f",
            data.join("proteomes").to_str().unwrap(),
            "--blast-hits",
            data.join("blast_hits.tsv").to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "-t",
            "2",
            "--builtin-mcl",
            "--no-resume",
        ])
        .output()
        .expect("run cli no-resume");
    assert!(st3.status.success(), "stderr: {}", String::from_utf8_lossy(&st3.stderr));
    let manifest3 = fs::read_to_string(
        out.join("Comparative_Genomics_Statistics/orthofinder_fast_manifest.json"),
    )
    .expect("read manifest3");
    assert!(!manifest3.contains("\"cached\": true"));

    let _ = fs::remove_dir_all(&dir);
}

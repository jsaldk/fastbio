use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gtdbtk-checkm2-fast")
}

fn unique_test_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "gtdbtk_checkm2_fast_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

#[test]
fn cli_rejects_truncated_and_corrupted_manifests() {
    let dir = unique_test_dir("bad_manifest");
    let cases = [
        (
            "empty.env",
            "",
            "missing required key PIPELINE",
        ),
        (
            "truncated_kv.env",
            "PIPELINE=gtdbtk\nRELEASE_VERSION=2.3.2\nDATA_REL",
            "expected KEY=VALUE",
        ),
        (
            "missing_keys.env",
            "PIPELINE=gtdbtk\nRELEASE_VERSION=2.3.2\n",
            "missing required key",
        ),
    ];

    for (name, content, expected_err) in cases {
        let path = dir.join(name);
        fs::write(&path, content).expect("write manifest");
        let out = Command::new(bin())
            .args([
                "validate-manifest",
                "--pipeline",
                "gtdbtk",
                "--manifest",
                path.to_str().expect("utf8 path"),
                "--schema-only",
            ])
            .output()
            .expect("run validate-manifest");
        assert_eq!(out.status.code(), Some(1), "case {name} expected exit 1");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_err),
            "case {name} stderr '{stderr}' did not contain '{expected_err}'"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_rejects_manifest_version_drift() {
    let dir = unique_test_dir("version_drift");
    let path = dir.join("gtdbtk.env");
    fs::write(
        &path,
        "\
PIPELINE=gtdbtk
RELEASE_VERSION=2.3.2
UPSTREAM_COMMIT=pinned-commit
DATA_RELEASE=r214
DATA_ROOT=/nonexistent/gtdbtk_r214
LICENSE=GPL-3.0
",
    )
    .expect("write manifest");

    let out = Command::new(bin())
        .args([
            "validate-manifest",
            "--pipeline",
            "gtdbtk",
            "--manifest",
            path.to_str().expect("utf8 path"),
            "--schema-only",
            "--pin-data-version",
            "r226",
        ])
        .output()
        .expect("run validate-manifest");

    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("data version mismatch") && stderr.contains("r226") && stderr.contains("r214"),
        "unexpected stderr: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_smoke_checkpoint_leaves_no_stale_temp_files() {
    let dir = unique_test_dir("smoke_ckpt");
    let out = Command::new(bin())
        .args([
            "smoke",
            "--checkpoint-dir",
            dir.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run smoke");

    assert!(
        out.status.success(),
        "smoke failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let ckpt_dir = dir.join("checkm2");
    let entries: Vec<String> = fs::read_dir(&ckpt_dir)
        .expect("read checkm2 ckpt dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["bin_A.ckpt".to_string()]);

    let _ = fs::remove_dir_all(&dir);
}

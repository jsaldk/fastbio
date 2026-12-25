use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use crate::sha256::sha256_file;

pub const CHECKPOINT_SCHEMA: &str = "long-read-asm-fast.checkpoint.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointRecord {
    pub schema: String,
    pub input_sha256: String,
    pub params_key: String,
    pub report_json: String,
}

pub fn build_params_key(k: usize, w: usize, min_len: usize, min_q: f64, min_shared: usize, max_bucket: usize) -> String {
    format!("k={k};w={w};min_len={min_len};min_q={min_q:.4};min_shared={min_shared};max_bucket={max_bucket}")
}

pub fn compute_input_fingerprint(path: &Path) -> Result<String, String> {
    sha256_file(path).map_err(|e| format!("failed to hash '{}': {e}", path.display()))
}

pub fn write_checkpoint_atomic(path: &Path, rec: &CheckpointRecord) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create checkpoint dir '{}': {e}", parent.display()))?;
        }
    }
    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    let mut content = String::with_capacity(rec.report_json.len() + 256);
    content.push_str("schema=");
    content.push_str(&rec.schema);
    content.push('\n');
    content.push_str("input_sha256=");
    content.push_str(&rec.input_sha256);
    content.push('\n');
    content.push_str("params_key=");
    content.push_str(&rec.params_key);
    content.push('\n');
    content.push_str("---REPORT_JSON---\n");
    content.push_str(&rec.report_json);
    if !rec.report_json.ends_with('\n') {
        content.push('\n');
    }

    let mut file = File::create(&tmp_path)
        .map_err(|e| format!("failed to create temp checkpoint '{}': {e}", tmp_path.display()))?;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("failed to write temp checkpoint '{}': {e}", tmp_path.display()))?;
    file.sync_all()
        .map_err(|e| format!("failed to sync temp checkpoint '{}': {e}", tmp_path.display()))?;
    drop(file);

    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to rename checkpoint '{}' -> '{}': {e}",
            tmp_path.display(),
            path.display()
        )
    })
}

pub fn read_checkpoint(path: &Path) -> Result<CheckpointRecord, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read checkpoint '{}': {e}", path.display()))?;
    let sep = "---REPORT_JSON---\n";
    let (header, report_json) = raw
        .split_once(sep)
        .ok_or_else(|| format!("malformed checkpoint '{}': missing report marker", path.display()))?;

    let mut schema = None;
    let mut input_sha256 = None;
    let mut params_key = None;
    for line in header.lines() {
        if let Some(v) = line.strip_prefix("schema=") {
            schema = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("input_sha256=") {
            input_sha256 = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("params_key=") {
            params_key = Some(v.to_string());
        }
    }

    let schema = schema
        .ok_or_else(|| format!("malformed checkpoint '{}': missing schema", path.display()))?;
    if schema != CHECKPOINT_SCHEMA {
        return Err(format!(
            "checkpoint schema mismatch: expected '{CHECKPOINT_SCHEMA}', found '{schema}'"
        ));
    }
    let input_sha256 = input_sha256
        .ok_or_else(|| format!("malformed checkpoint '{}': missing input_sha256", path.display()))?;
    let params_key = params_key
        .ok_or_else(|| format!("malformed checkpoint '{}': missing params_key", path.display()))?;

    Ok(CheckpointRecord {
        schema,
        input_sha256,
        params_key,
        report_json: report_json.to_string(),
    })
}

pub fn verify_checkpoint(
    rec: &CheckpointRecord,
    expected_sha256: &str,
    expected_params_key: &str,
) -> Result<(), String> {
    if rec.input_sha256 != expected_sha256 {
        return Err(format!(
            "checkpoint input SHA-256 mismatch: stored={} current={expected_sha256}",
            rec.input_sha256
        ));
    }
    if rec.params_key != expected_params_key {
        return Err(format!(
            "checkpoint parameters mismatch: stored='{}' current='{expected_params_key}'",
            rec.params_key
        ));
    }
    Ok(())
}

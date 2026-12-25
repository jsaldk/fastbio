//! Content-addressed per-genome checkpoint/resume state.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::manifest::PipelineKind;
use crate::sha256::sha256_bytes;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointKey {
    pub pipeline: PipelineKind,
    pub genome_id: String,
    pub input_sha256: String,
    pub manifest_sha256: String,
    pub component_sig: String,
    pub digest: String,
}

impl CheckpointKey {
    pub fn from_hashes(
        pipeline: PipelineKind,
        genome_id: &str,
        input_sha256: String,
        manifest_sha256: &str,
        component_sig: &str,
    ) -> Self {
        let payload = format!(
            "v1|{}|{}|{}|{}|{}",
            pipeline.as_str(),
            genome_id,
            input_sha256,
            manifest_sha256,
            component_sig
        );
        let digest = sha256_bytes(payload.as_bytes());
        Self {
            pipeline,
            genome_id: genome_id.to_string(),
            input_sha256,
            manifest_sha256: manifest_sha256.to_string(),
            component_sig: component_sig.to_string(),
            digest,
        }
    }

    pub fn marker_path(&self, root: &Path) -> PathBuf {
        root.join(self.pipeline.as_str())
            .join(format!("{}.ckpt", sanitize_id(&self.genome_id)))
    }
}

pub fn is_completed(root: &Path, key: &CheckpointKey) -> bool {
    let path = key.marker_path(root);
    let Ok(existing) = fs::read_to_string(&path) else {
        return false;
    };
    existing
        .lines()
        .find_map(|l| l.strip_prefix("DIGEST="))
        .map(|d| d.trim() == key.digest)
        .unwrap_or(false)
}

pub fn record_completed(root: &Path, key: &CheckpointKey, summary: &str) -> io::Result<()> {
    let target = key.marker_path(root);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = target.with_extension(format!("ckpt.tmp.{}", std::process::id()));
    let body = format!(
        "DIGEST={}\nPIPELINE={}\nGENOME_ID={}\nINPUT_SHA256={}\nMANIFEST_SHA256={}\nCOMPONENTS={}\nSUMMARY={}\n",
        key.digest,
        key.pipeline.as_str(),
        key.genome_id,
        key.input_sha256,
        key.manifest_sha256,
        key.component_sig,
        summary
    );
    fs::write(&tmp, body)?;
    fs::rename(&tmp, &target)?;
    Ok(())
}

fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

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
    fn atomic_resume_skips_completed_without_overwrite_and_leaves_no_tmp() {
        let root = unique_test_dir("ckpt_resume");
        let key = CheckpointKey::from_hashes(
            PipelineKind::CheckM2,
            "bin_A",
            "input-hash-1".to_string(),
            "manifest-hash-1",
            "prodigal,hmmer",
        );

        assert!(!is_completed(&root, &key));
        record_completed(&root, &key, "initial-summary").expect("record initial checkpoint");
        assert!(is_completed(&root, &key));

        if !is_completed(&root, &key) {
            record_completed(&root, &key, "overwrite-summary").expect("should be skipped");
        }

        let target = key.marker_path(&root);
        let body = fs::read_to_string(&target).expect("read checkpoint");
        assert!(body.contains("SUMMARY=initial-summary"));
        assert!(!body.contains("overwrite-summary"));

        let entries: Vec<String> = fs::read_dir(target.parent().expect("parent"))
            .expect("read dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["bin_A.ckpt".to_string()]);

        let drifted = CheckpointKey::from_hashes(
            PipelineKind::CheckM2,
            "bin_A",
            "input-hash-1".to_string(),
            "manifest-hash-2",
            "prodigal,hmmer",
        );
        assert!(!is_completed(&root, &drifted));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupted_checkpoint_is_treated_as_incomplete() {
        let root = unique_test_dir("ckpt_corrupt");
        let key = CheckpointKey::from_hashes(
            PipelineKind::GtdbTk,
            "bin_B",
            "input-hash-b".to_string(),
            "manifest-hash-b",
            "none",
        );
        let target = key.marker_path(&root);
        fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
        fs::write(&target, "DIGEST=truncated\n").expect("write corrupt ckpt");

        assert!(!is_completed(&root, &key));

        let _ = fs::remove_dir_all(&root);
    }
}

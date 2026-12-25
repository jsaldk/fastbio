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

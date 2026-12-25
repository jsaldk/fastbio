use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::sha256::Sha256;

#[derive(Debug, Clone)]
pub struct StageRecord {
    pub key: String,
    pub outputs: Vec<(String, String)>,
}

#[derive(Debug, Clone, Default)]
pub struct CheckpointStore {
    path: PathBuf,
    records: BTreeMap<String, StageRecord>,
}

impl CheckpointStore {
    pub fn empty(working_dir: &Path) -> Self {
        Self {
            path: working_dir.join("checkpoints.tsv"),
            records: BTreeMap::new(),
        }
    }

    pub fn load(working_dir: &Path) -> Self {
        let path = working_dir.join("checkpoints.tsv");
        let mut records = BTreeMap::new();
        if let Ok(text) = fs::read_to_string(&path) {
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let mut parts = line.split('\t');
                let Some(stage) = parts.next() else { continue };
                let Some(key) = parts.next() else { continue };
                let mut outputs = Vec::new();
                for pair in parts {
                    if let Some((rel, hash)) = pair.split_once('=') {
                        outputs.push((rel.to_string(), hash.to_string()));
                    }
                }
                records.insert(
                    stage.to_string(),
                    StageRecord {
                        key: key.to_string(),
                        outputs,
                    },
                );
            }
        }
        Self { path, records }
    }

    pub fn is_valid(&self, stage: &str, expected_key: &str, base_dir: &Path) -> bool {
        let Some(rec) = self.records.get(stage) else {
            return false;
        };
        if rec.key != expected_key {
            return false;
        }
        for (rel, expected_hash) in &rec.outputs {
            let p = base_dir.join(rel);
            match hash_file(&p) {
                Ok(actual) if &actual == expected_hash => {}
                _ => return false,
            }
        }
        true
    }

    pub fn record(&mut self, stage: &str, key: &str, base_dir: &Path, output_rels: &[&str]) -> io::Result<()> {
        let mut outputs = Vec::with_capacity(output_rels.len());
        for rel in output_rels {
            let p = base_dir.join(rel);
            let h = hash_file(&p)?;
            outputs.push(((*rel).to_string(), h));
        }
        self.records.insert(
            stage.to_string(),
            StageRecord {
                key: key.to_string(),
                outputs,
            },
        );
        self.save()
    }

    pub fn save(&self) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = String::from("# stage\tkey\toutput=sha256...\n");
        for (stage, rec) in &self.records {
            out.push_str(stage);
            out.push('\t');
            out.push_str(&rec.key);
            for (rel, h) in &rec.outputs {
                out.push('\t');
                out.push_str(rel);
                out.push('=');
                out.push_str(h);
            }
            out.push('\n');
        }
        fs::write(&self.path, out)
    }
}

pub fn hash_file(path: &Path) -> io::Result<String> {
    use std::io::Read;
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

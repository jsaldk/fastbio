use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::sha256::Sha256;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchHit {
    pub signature: String,
    pub description: String,
    pub evalue: String,
    pub score: String,
    pub start: u32,
    pub end: u32,
    pub adapter: String,
}

impl MatchHit {
    pub fn to_cache_line(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.signature,
            self.description,
            self.evalue,
            self.score,
            self.start,
            self.end,
            self.adapter
        )
    }

    pub fn from_cache_line(line: &str) -> Option<Self> {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 7 {
            return None;
        }
        let start = cols[4].parse::<u32>().ok()?;
        let end = cols[5].parse::<u32>().ok()?;
        Some(Self {
            signature: cols[0].to_string(),
            description: cols[1].to_string(),
            evalue: cols[2].to_string(),
            score: cols[3].to_string(),
            start,
            end,
            adapter: cols[6].to_string(),
        })
    }
}

pub struct ContentCache {
    root: PathBuf,
}

impl ContentCache {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn key_for(
        release: &str,
        seq_sha256: &str,
        member: &str,
        db_version: &str,
        flags: &str,
        adapter: &str,
    ) -> String {
        let mut h = Sha256::new();
        h.update(release.as_bytes());
        h.update(&[0]);
        h.update(seq_sha256.as_bytes());
        h.update(&[0]);
        h.update(member.as_bytes());
        h.update(&[0]);
        h.update(db_version.as_bytes());
        h.update(&[0]);
        h.update(flags.as_bytes());
        h.update(&[0]);
        h.update(adapter.as_bytes());
        h.finalize_hex()
    }

    pub fn entry_path(&self, key: &str) -> PathBuf {
        let shard = &key[..2];
        self.root.join(shard).join(format!("{key}.tsv"))
    }

    pub fn get(&self, key: &str) -> Option<Vec<MatchHit>> {
        let path = self.entry_path(key);
        let text = fs::read_to_string(path).ok()?;
        let mut lines = text.lines();
        let header = lines.next()?;
        if !header.starts_with("# key=") {
            return None;
        }
        let mut hits = Vec::new();
        for line in lines {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(hit) = MatchHit::from_cache_line(line) {
                hits.push(hit);
            }
        }
        Some(hits)
    }

    pub fn put(
        &self,
        key: &str,
        seq_sha256: &str,
        member: &str,
        db_version: &str,
        hits: &[MatchHit],
    ) -> Result<(), String> {
        let target = self.entry_path(key);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create cache dir '{}': {e}", parent.display())
            })?;
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = target.with_extension(format!("tsv.tmp.{}.{seq}", std::process::id()));
        {
            let mut f = File::create(&tmp)
                .map_err(|e| format!("failed to create cache tmp '{}': {e}", tmp.display()))?;
            writeln!(
                f,
                "# key={key} member={member} db_version={db_version} seq_sha256={seq_sha256}"
            )
            .map_err(|e| format!("cache write error: {e}"))?;
            for hit in hits {
                writeln!(f, "{}", hit.to_cache_line())
                    .map_err(|e| format!("cache write error: {e}"))?;
            }
            f.flush()
                .map_err(|e| format!("cache flush error: {e}"))?;
        }
        fs::rename(&tmp, &target).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!(
                "failed to commit cache entry '{}': {e}",
                target.display()
            )
        })
    }

    pub fn stats(&self) -> Result<(usize, u64), String> {
        if !self.root.exists() {
            return Ok((0, 0));
        }
        let mut count = 0usize;
        let mut bytes = 0u64;
        walk_cache(&self.root, &mut count, &mut bytes)?;
        Ok((count, bytes))
    }

    pub fn clear(&self) -> Result<usize, String> {
        if !self.root.exists() {
            return Ok(0);
        }
        let (count, _) = self.stats()?;
        fs::remove_dir_all(&self.root).map_err(|e| {
            format!("failed to remove cache dir '{}': {e}", self.root.display())
        })?;
        Ok(count)
    }
}

fn walk_cache(dir: &Path, count: &mut usize, bytes: &mut u64) -> Result<(), String> {
    let rd = fs::read_dir(dir)
        .map_err(|e| format!("failed to read cache dir '{}': {e}", dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("cache dir entry error: {e}"))?;
        let path = entry.path();
        let meta = entry
            .metadata()
            .map_err(|e| format!("cache stat error '{}': {e}", path.display()))?;
        if meta.is_dir() {
            walk_cache(&path, count, bytes)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("tsv") {
            *count += 1;
            *bytes += meta.len();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_changes_with_flags_and_db_version() {
        let k1 = ContentCache::key_for("5.48-83.0", "abc", "Pfam", "33.1", "--cut_ga", "hmmsearch");
        let k2 = ContentCache::key_for("5.48-83.0", "abc", "Pfam", "33.2", "--cut_ga", "hmmsearch");
        let k3 = ContentCache::key_for("5.48-83.0", "abc", "Pfam", "33.1", "--cut_tc", "hmmsearch");
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_eq!(k1.len(), 64);
    }

    #[test]
    fn roundtrip_cache_entry() {
        let dir = std::env::temp_dir().join(format!(
            "interproscan_fast_cache_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let cache = ContentCache::new(dir.clone());
        let key = ContentCache::key_for("5.48-83.0", "deadbeef", "Pfam", "33.1", "--cut_ga", "hmmsearch");
        assert!(cache.get(&key).is_none());

        let hits = vec![MatchHit {
            signature: "PF00128.24".to_string(),
            description: "Alpha-amylase".to_string(),
            evalue: "1.2e-50".to_string(),
            score: "172.4".to_string(),
            start: 10,
            end: 312,
            adapter: "hmmer-fast-hmmsearch".to_string(),
        }];
        cache.put(&key, "deadbeef", "Pfam", "33.1", &hits).unwrap();
        assert_eq!(cache.get(&key).unwrap(), hits);

        let (count, bytes) = cache.stats().unwrap();
        assert_eq!(count, 1);
        assert!(bytes > 0);
        let _ = fs::remove_dir_all(&dir);
    }
}

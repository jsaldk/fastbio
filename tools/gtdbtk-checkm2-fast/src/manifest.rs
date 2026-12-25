//! Separate, pinned GTDB-Tk and CheckM2 release/data manifest validation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::sha256::sha256_bytes;

pub const GTDBTK_REQUIRED_SUBDIRS: &[&str] = &[
    "fastani",
    "markers",
    "mash",
    "masks",
    "metadata",
    "mrca_red",
    "msa",
    "pplacer",
    "radii",
    "taxonomy",
];

pub const CHECKM2_REQUIRED_MODELS: &[&str] = &[
    "cosine_table.pkl",
    "general_model_COMP.gbm",
    "model_CONT.gbm",
    "scaler.sav",
    "specific_model_COMP.hd5",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineKind {
    GtdbTk,
    CheckM2,
}

impl PipelineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GtdbTk => "gtdbtk",
            Self::CheckM2 => "checkm2",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gtdbtk" | "gtdb-tk" => Ok(Self::GtdbTk),
            "checkm2" | "checkm-2" => Ok(Self::CheckM2),
            other => Err(format!("unknown pipeline kind '{other}' (expected gtdbtk or checkm2)")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ValidatedManifest {
    pub kind: PipelineKind,
    pub release_version: String,
    pub upstream_commit: String,
    pub data_version: String,
    pub license: String,
    pub manifest_sha256: String,
    pub fs_checked: bool,
}

impl ValidatedManifest {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"pipeline\":\"{}\",\"release_version\":\"{}\",\"upstream_commit\":\"{}\",\"data_version\":\"{}\",\"license\":\"{}\",\"manifest_sha256\":\"{}\",\"fs_checked\":{}}}",
            json_escape(self.kind.as_str()),
            json_escape(&self.release_version),
            json_escape(&self.upstream_commit),
            json_escape(&self.data_version),
            json_escape(&self.license),
            json_escape(&self.manifest_sha256),
            self.fs_checked
        )
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub fn parse_kv_manifest(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            return Err(format!("line {}: expected KEY=VALUE, got '{}'", idx + 1, trimmed));
        };
        let key = k.trim().to_ascii_uppercase();
        let val = v.trim().to_string();
        if key.is_empty() || val.is_empty() {
            return Err(format!("line {}: empty key or value", idx + 1));
        }
        if map.insert(key.clone(), val).is_some() {
            return Err(format!("line {}: duplicate manifest key '{}'", idx + 1, key));
        }
    }
    Ok(map)
}

pub fn validate_manifest_str(
    expected: PipelineKind,
    text: &str,
    check_fs: bool,
    expected_data_version: Option<&str>,
) -> Result<ValidatedManifest, String> {
    let fields = parse_kv_manifest(text)?;

    let declared_raw = fields
        .get("PIPELINE")
        .ok_or_else(|| "missing required key PIPELINE".to_string())?;
    let declared = PipelineKind::parse(declared_raw)?;
    if declared != expected {
        return Err(format!(
            "manifest pipeline mismatch: expected '{}', manifest declares '{}' (manifests are strictly separate)",
            expected.as_str(),
            declared.as_str()
        ));
    }

    let release_version = require_nonempty(&fields, "RELEASE_VERSION")?;
    let upstream_commit = require_nonempty(&fields, "UPSTREAM_COMMIT")?;
    let license = require_nonempty(&fields, "LICENSE")?;
    let data_root = PathBuf::from(require_nonempty(&fields, "DATA_ROOT")?);

    let data_version = match expected {
        PipelineKind::GtdbTk => {
            if fields.contains_key("MODEL_VERSION") || fields.contains_key("DIAMOND_DB") {
                return Err(
                    "gtdbtk manifest must not contain CheckM2-only keys (MODEL_VERSION, DIAMOND_DB)"
                        .to_string(),
                );
            }
            let dv = require_nonempty(&fields, "DATA_RELEASE")?;
            if check_fs {
                check_gtdbtk_layout(&data_root, &dv)?;
            }
            dv
        }
        PipelineKind::CheckM2 => {
            if fields.contains_key("DATA_RELEASE") {
                return Err(
                    "checkm2 manifest must not contain GTDB-Tk-only key DATA_RELEASE".to_string(),
                );
            }
            let mv = require_nonempty(&fields, "MODEL_VERSION")?;
            let db_rel = require_nonempty(&fields, "DIAMOND_DB")?;
            if check_fs {
                check_checkm2_layout(&data_root, &db_rel, fields.get("MODELS_DIR").map(String::as_str))?;
            }
            mv
        }
    };

    if let Some(pin) = expected_data_version {
        if data_version != pin {
            return Err(format!(
                "data version mismatch for '{}': expected '{}', manifest has '{}'",
                expected.as_str(),
                pin,
                data_version
            ));
        }
    }

    let canonical = fields
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("\n");
    let manifest_sha256 = sha256_bytes(canonical.as_bytes());

    Ok(ValidatedManifest {
        kind: expected,
        release_version,
        upstream_commit,
        data_version,
        license,
        manifest_sha256,
        fs_checked: check_fs,
    })
}

pub fn validate_manifest_file(
    expected: PipelineKind,
    path: &Path,
    check_fs: bool,
    expected_data_version: Option<&str>,
) -> Result<ValidatedManifest, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read manifest '{}': {e}", path.display()))?;
    validate_manifest_str(expected, &text, check_fs, expected_data_version)
}

fn require_nonempty(fields: &BTreeMap<String, String>, key: &str) -> Result<String, String> {
    fields
        .get(key)
        .cloned()
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| format!("missing required key {key}"))
}

fn check_gtdbtk_layout(root: &Path, expected_release: &str) -> Result<(), String> {
    if !root.is_dir() {
        return Err(format!("GTDB-Tk DATA_ROOT does not exist: {}", root.display()));
    }
    let mut missing = Vec::new();
    for sub in GTDBTK_REQUIRED_SUBDIRS {
        if !root.join(sub).is_dir() {
            missing.push(*sub);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "GTDB-Tk DATA_ROOT '{}' missing required subdirs: {}",
            root.display(),
            missing.join(", ")
        ));
    }
    let meta = root.join("metadata").join("metadata.txt");
    if meta.is_file() {
        let content = fs::read_to_string(&meta)
            .map_err(|e| format!("failed reading {}: {e}", meta.display()))?;
        if let Some(found) = content
            .lines()
            .find_map(|l| l.trim().strip_prefix("VERSION_DATA="))
        {
            if found.trim() != expected_release {
                return Err(format!(
                    "GTDB-Tk metadata VERSION_DATA='{}' does not match manifest DATA_RELEASE='{}'",
                    found.trim(),
                    expected_release
                ));
            }
        }
    }
    Ok(())
}

fn check_checkm2_layout(
    root: &Path,
    diamond_db: &str,
    models_dir: Option<&str>,
) -> Result<(), String> {
    if !root.is_dir() {
        return Err(format!("CheckM2 DATA_ROOT does not exist: {}", root.display()));
    }
    let db_path = if Path::new(diamond_db).is_absolute() {
        PathBuf::from(diamond_db)
    } else {
        root.join(diamond_db)
    };
    if !db_path.is_file() {
        return Err(format!("CheckM2 DIAMOND_DB not found: {}", db_path.display()));
    }
    if let Some(mdir) = models_dir {
        let mp = if Path::new(mdir).is_absolute() {
            PathBuf::from(mdir)
        } else {
            root.join(mdir)
        };
        if !mp.is_dir() {
            return Err(format!("CheckM2 MODELS_DIR not found: {}", mp.display()));
        }
        let mut missing = Vec::new();
        for f in CHECKM2_REQUIRED_MODELS {
            if !mp.join(f).is_file() {
                missing.push(*f);
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "CheckM2 MODELS_DIR '{}' missing required model files: {}",
                mp.display(),
                missing.join(", ")
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GTDB_OK: &str = "\
PIPELINE=gtdbtk
RELEASE_VERSION=2.3.2
UPSTREAM_COMMIT=unpinned-local
DATA_RELEASE=r214
DATA_ROOT=/nonexistent/gtdbtk_r214
LICENSE=GPL-3.0
";

    const CHECKM2_OK: &str = "\
PIPELINE=checkm2
RELEASE_VERSION=1.0.1
UPSTREAM_COMMIT=unpinned-local
MODEL_VERSION=checkm2-v1.0.1
DATA_ROOT=/nonexistent/checkm2
DIAMOND_DB=CheckM2_database/uniref100.KO.1.dmnd
LICENSE=GPL-3.0
";

    #[test]
    fn accepts_distinct_manifests_schema_only() {
        let g = validate_manifest_str(PipelineKind::GtdbTk, GTDB_OK, false, Some("r214")).unwrap();
        assert_eq!(g.kind, PipelineKind::GtdbTk);
        assert_eq!(g.data_version, "r214");

        let c = validate_manifest_str(PipelineKind::CheckM2, CHECKM2_OK, false, None).unwrap();
        assert_eq!(c.kind, PipelineKind::CheckM2);
        assert_eq!(c.data_version, "checkm2-v1.0.1");
        assert_ne!(g.manifest_sha256, c.manifest_sha256);
    }

    #[test]
    fn rejects_conflated_manifests() {
        let err = validate_manifest_str(PipelineKind::GtdbTk, CHECKM2_OK, false, None).unwrap_err();
        assert!(err.contains("mismatch"), "unexpected error: {err}");

        let err2 = validate_manifest_str(PipelineKind::CheckM2, GTDB_OK, false, None).unwrap_err();
        assert!(err2.contains("mismatch"), "unexpected error: {err2}");
    }

    #[test]
    fn rejects_cross_pipeline_keys() {
        let bad = format!("{GTDB_OK}MODEL_VERSION=v1\n");
        assert!(validate_manifest_str(PipelineKind::GtdbTk, &bad, false, None).is_err());

        let bad2 = format!("{CHECKM2_OK}DATA_RELEASE=r214\n");
        assert!(validate_manifest_str(PipelineKind::CheckM2, &bad2, false, None).is_err());
    }

    #[test]
    fn rejects_version_pin_mismatch() {
        let err = validate_manifest_str(PipelineKind::GtdbTk, GTDB_OK, false, Some("r226")).unwrap_err();
        assert!(err.contains("r226") && err.contains("r214"));
    }
}

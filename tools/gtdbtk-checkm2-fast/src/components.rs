//! Explicit FastBio component qualification registry and device policy.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ComponentId {
    Prodigal,
    Hmmer,
    Diamond,
    FastAni,
    Mash,
}

impl ComponentId {
    pub fn key(self) -> &'static str {
        match self {
            Self::Prodigal => "prodigal",
            Self::Hmmer => "hmmer",
            Self::Diamond => "diamond",
            Self::FastAni => "fastani",
            Self::Mash => "mash",
        }
    }

    pub fn fastbio_binary(self) -> &'static str {
        match self {
            Self::Prodigal => "prodigal-fast",
            Self::Hmmer => "hmmer-fast",
            Self::Diamond => "diamond-fast",
            Self::FastAni => "fastani-fast",
            Self::Mash => "mash-fast",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prodigal" | "prodigal-fast" => Ok(Self::Prodigal),
            "hmmer" | "hmmer-fast" => Ok(Self::Hmmer),
            "diamond" | "diamond-fast" => Ok(Self::Diamond),
            "fastani" | "fastani-fast" => Ok(Self::FastAni),
            "mash" | "mash-fast" => Ok(Self::Mash),
            other => Err(format!("unknown component '{other}'")),
        }
    }

    pub fn all() -> &'static [ComponentId] {
        &[
            Self::Prodigal,
            Self::Hmmer,
            Self::Diamond,
            Self::FastAni,
            Self::Mash,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceRequest {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceRequest {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!("invalid --device '{other}' (expected cpu, gpu, or auto)")),
        }
    }

    pub fn resolve_cpu_only(self) -> (&'static str, Option<&'static str>) {
        match self {
            Self::Cpu => ("cpu", None),
            Self::Auto => ("cpu", Some("pure-CPU build; auto selected cpu")),
            Self::Gpu => ("cpu", Some("pure-CPU build; falling back to cpu")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ComponentSelection {
    pub id: ComponentId,
    pub qualified: bool,
    pub mode: &'static str,
    pub resolved_path: Option<PathBuf>,
    pub note: String,
}

pub fn parse_qualified_set(spec: &str) -> Result<BTreeSet<ComponentId>, String> {
    let mut set = BTreeSet::new();
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Ok(set);
    }
    if trimmed.eq_ignore_ascii_case("all") {
        for &c in ComponentId::all() {
            set.insert(c);
        }
        return Ok(set);
    }
    for part in trimmed.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            set.insert(ComponentId::parse(p)?);
        }
    }
    Ok(set)
}

pub fn resolve_components(
    qualified: &BTreeSet<ComponentId>,
    bin_dir: Option<&Path>,
) -> Vec<ComponentSelection> {
    let mut out = Vec::with_capacity(ComponentId::all().len());
    for &id in ComponentId::all() {
        let is_q = qualified.contains(&id);
        let found = find_binary(id.fastbio_binary(), bin_dir);
        let (mode, note) = match (is_q, &found) {
            (true, Some(_)) => (
                "fastbio",
                "qualified for FastBio adapter swap".to_string(),
            ),
            (true, None) => (
                "stock-fallback",
                format!("qualified but '{}' not found; retain stock path", id.fastbio_binary()),
            ),
            (false, Some(_)) => (
                "stock",
                "binary present but not qualified via --allow-fastbio; retain stock path".to_string(),
            ),
            (false, None) => (
                "stock",
                "not qualified and binary not found; retain stock path".to_string(),
            ),
        };
        out.push(ComponentSelection {
            id,
            qualified: is_q,
            mode,
            resolved_path: found,
            note,
        });
    }
    out
}

pub fn qualification_signature(qualified: &BTreeSet<ComponentId>) -> String {
    if qualified.is_empty() {
        return "stock".to_string();
    }
    qualified
        .iter()
        .map(|c| c.key())
        .collect::<Vec<_>>()
        .join(",")
}

fn find_binary(name: &str, extra_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = extra_dir {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qualification_sets() {
        let s = parse_qualified_set("prodigal,diamond,fastani").unwrap();
        assert_eq!(qualification_signature(&s), "prodigal,diamond,fastani");
        assert!(parse_qualified_set("none").unwrap().is_empty());
        assert_eq!(parse_qualified_set("all").unwrap().len(), 5);
        assert!(parse_qualified_set("bogus").is_err());
    }

    #[test]
    fn gpu_request_falls_back_cleanly() {
        let (dev, note) = DeviceRequest::Gpu.resolve_cpu_only();
        assert_eq!(dev, "cpu");
        assert!(note.unwrap().contains("falling back"));
    }
}

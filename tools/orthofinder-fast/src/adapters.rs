use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Maximum edge count allowed on `mcl-fast` without explicit opt-in while
/// upstream large-graph issue #20 remains open.
pub const DEFAULT_MCL_FAST_SAFE_EDGES: usize = 500_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceRequest {
    Cpu,
    Gpu,
    Auto,
}

impl DeviceRequest {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu" | "cuda" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "invalid --device value '{other}'; expected cpu|gpu|auto"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceReport {
    pub requested: DeviceRequest,
    pub selected: &'static str,
    pub fallback_reason: Option<String>,
}

pub fn resolve_device(requested: DeviceRequest) -> DeviceReport {
    match requested {
        DeviceRequest::Cpu => DeviceReport {
            requested,
            selected: "cpu",
            fallback_reason: None,
        },
        DeviceRequest::Gpu => DeviceReport {
            requested,
            selected: "cpu",
            fallback_reason: Some(
                "native orthofinder-fast normalization/graph pipeline is CPU-only; fell back from gpu to cpu"
                    .to_string(),
            ),
        },
        DeviceRequest::Auto => DeviceReport {
            requested,
            selected: "cpu",
            fallback_reason: Some(
                "no GPU backend enabled for native orthofinder-fast stages; selected cpu".to_string(),
            ),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Search,
    Cluster,
    Msa,
    Tree,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Cluster => "cluster",
            Self::Msa => "msa",
            Self::Tree => "tree",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    FastBio,
    Stock,
    Builtin,
    Missing,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FastBio => "fastbio",
            Self::Stock => "stock",
            Self::Builtin => "builtin",
            Self::Missing => "missing",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackendProbe {
    pub stage: Stage,
    pub name: String,
    pub kind: BackendKind,
    pub path: Option<PathBuf>,
    pub version: Option<String>,
    pub qualified: bool,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct BackendOverrides {
    pub search_bin: Option<PathBuf>,
    pub mcl_bin: Option<PathBuf>,
    pub msa_bin: Option<PathBuf>,
    pub tree_bin: Option<PathBuf>,
}

pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() && is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .map(|m| m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn probe_version(path: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new(path).args(args).output().ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let first = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    Some(first.chars().take(120).collect())
}

fn probe_explicit(
    stage: Stage,
    name: &str,
    path: &Path,
    version_args: &[&str],
    allow_unqualified: bool,
) -> BackendProbe {
    if !path.is_file() {
        return BackendProbe {
            stage,
            name: name.to_string(),
            kind: BackendKind::Missing,
            path: Some(path.to_path_buf()),
            version: None,
            qualified: false,
            notes: Some("explicit binary path does not exist".to_string()),
        };
    }
    let version = probe_version(path, version_args);
    let is_fast = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.contains("fast"))
        .unwrap_or(false);
    let kind = if is_fast {
        BackendKind::FastBio
    } else {
        BackendKind::Stock
    };
    let qualified = !is_fast || allow_unqualified || version.is_some();
    BackendProbe {
        stage,
        name: name.to_string(),
        kind,
        path: Some(path.to_path_buf()),
        version,
        qualified,
        notes: if is_fast && !allow_unqualified {
            Some("FastBio drop-in detected; version probe passed".to_string())
        } else {
            None
        },
    }
}

pub fn probe_all(
    search_tool: &str,
    msa_tool: &str,
    tree_tool: &str,
    overrides: &BackendOverrides,
    allow_unqualified: bool,
) -> Vec<BackendProbe> {
    let search_probe = if let Some(ref p) = overrides.search_bin {
        probe_explicit(Stage::Search, search_tool, p, &["version"], allow_unqualified)
    } else if search_tool.eq_ignore_ascii_case("builtin") {
        BackendProbe {
            stage: Stage::Search,
            name: "builtin-kmer".to_string(),
            kind: BackendKind::Builtin,
            path: None,
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            qualified: true,
            notes: Some("built-in pure-Rust k-mer similarity search".to_string()),
        }
    } else if let Some(p) = find_in_path("diamond-fast") {
        probe_explicit(Stage::Search, "diamond-fast", &p, &["version"], allow_unqualified)
    } else if let Some(p) = find_in_path("diamond") {
        probe_explicit(Stage::Search, "diamond", &p, &["version"], allow_unqualified)
    } else {
        BackendProbe {
            stage: Stage::Search,
            name: search_tool.to_string(),
            kind: BackendKind::Missing,
            path: None,
            version: None,
            qualified: false,
            notes: Some("neither diamond-fast nor diamond found on PATH".to_string()),
        }
    };

    let cluster_probe = if let Some(ref p) = overrides.mcl_bin {
        probe_explicit(Stage::Cluster, "mcl", p, &["--info"], allow_unqualified)
    } else if let Some(p) = find_in_path("mcl-fast") {
        let mut pr = probe_explicit(Stage::Cluster, "mcl-fast", &p, &["--info"], allow_unqualified);
        pr.notes = Some(format!(
            "guarded above {DEFAULT_MCL_FAST_SAFE_EDGES} edges (issue #20) unless --allow-unqualified-backends"
        ));
        pr
    } else if let Some(p) = find_in_path("mcl") {
        probe_explicit(Stage::Cluster, "mcl", &p, &["--version"], allow_unqualified)
    } else {
        BackendProbe {
            stage: Stage::Cluster,
            name: "builtin-mcl".to_string(),
            kind: BackendKind::Builtin,
            path: None,
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            qualified: true,
            notes: Some("built-in pure-Rust sparse MCL fallback".to_string()),
        }
    };

    let msa_probe = if let Some(ref p) = overrides.msa_bin {
        probe_explicit(Stage::Msa, msa_tool, p, &["--version"], allow_unqualified)
    } else {
        let candidates: &[(&str, &[&str])] = match msa_tool.to_ascii_lowercase().as_str() {
            "muscle" => &[("muscle-fast", &["-version"]), ("muscle", &["-version"])],
            "famsa" => &[("famsa-fast", &["-help"]), ("famsa", &["-help"])],
            _ => &[("mafft-fast", &["--version"]), ("mafft", &["--version"])],
        };
        candidates
            .iter()
            .find_map(|(name, args)| {
                find_in_path(name).map(|p| probe_explicit(Stage::Msa, name, &p, args, allow_unqualified))
            })
            .unwrap_or_else(|| BackendProbe {
                stage: Stage::Msa,
                name: msa_tool.to_string(),
                kind: BackendKind::Missing,
                path: None,
                version: None,
                qualified: false,
                notes: Some(format!("no MSA binary found for '{msa_tool}'")),
            })
    };

    let tree_probe = if let Some(ref p) = overrides.tree_bin {
        probe_explicit(Stage::Tree, tree_tool, p, &["--version"], allow_unqualified)
    } else {
        let candidates: &[(&str, &[&str])] = match tree_tool.to_ascii_lowercase().as_str() {
            "iqtree" | "iqtree2" => &[("iqtree-fast", &["--version"]), ("iqtree", &["--version"])],
            _ => &[("fasttree-fast", &["-help"]), ("FastTree", &["-help"]), ("fasttree", &["-help"])],
        };
        candidates
            .iter()
            .find_map(|(name, args)| {
                find_in_path(name).map(|p| probe_explicit(Stage::Tree, name, &p, args, allow_unqualified))
            })
            .unwrap_or_else(|| BackendProbe {
                stage: Stage::Tree,
                name: tree_tool.to_string(),
                kind: BackendKind::Missing,
                path: None,
                version: None,
                qualified: false,
                notes: Some(format!("no tree binary found for '{tree_tool}'")),
            })
    };

    vec![search_probe, cluster_probe, msa_probe, tree_probe]
}

/// Returns Ok if `mcl-fast` is allowed to run on a graph of `edge_count` edges.
pub fn check_mcl_fast_graph_guard(
    probe: &BackendProbe,
    edge_count: usize,
    allow_unqualified: bool,
) -> Result<(), String> {
    if probe.kind == BackendKind::FastBio
        && probe.name.contains("mcl-fast")
        && edge_count > DEFAULT_MCL_FAST_SAFE_EDGES
        && !allow_unqualified
    {
        return Err(format!(
            "refusing mcl-fast on {edge_count} edges (> safe limit {DEFAULT_MCL_FAST_SAFE_EDGES}, issue #20); \
             pass --allow-unqualified-backends or --builtin-mcl or --mcl-bin <stock mcl>"
        ));
    }
    Ok(())
}

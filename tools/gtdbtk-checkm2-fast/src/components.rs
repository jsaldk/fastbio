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

/// Default upper bound on concurrent CPU threads across all components.
pub const DEFAULT_MAX_THREADS: usize = 24;

/// Shared thread budget ensuring `jobs * threads_per_job <= total_threads`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadBudget {
    pub total_threads: usize,
    pub jobs: usize,
    pub threads_per_job: usize,
}

/// Computes a shared thread budget capped by `min(24, available, slurm, cgroup)`.
///
/// A lower manual `requested_threads` is honored; a higher value is clamped to the cap.
/// `jobs` is clamped to `1..=total_threads` so `jobs * threads_per_job <= total_threads`.
pub fn compute_thread_budget(
    requested_threads: Option<usize>,
    requested_jobs: Option<usize>,
    available: Option<usize>,
    slurm_cpus: Option<usize>,
    cgroup_cpus: Option<usize>,
) -> ThreadBudget {
    let mut cap = DEFAULT_MAX_THREADS;
    for limit in [available, slurm_cpus, cgroup_cpus].into_iter().flatten() {
        if limit > 0 {
            cap = cap.min(limit);
        }
    }
    let total_threads = match requested_threads {
        Some(n) if n > 0 => n.min(cap),
        _ => cap,
    };
    let jobs = requested_jobs.unwrap_or(1).clamp(1, total_threads);
    let threads_per_job = (total_threads / jobs).max(1);
    ThreadBudget {
        total_threads,
        jobs,
        threads_per_job,
    }
}

fn parse_cgroup_v2_cpu_max(content: &str) -> Option<usize> {
    let mut parts = content.split_whitespace();
    let quota_str = parts.next()?;
    let period_str = parts.next()?;
    if quota_str == "max" {
        return None;
    }
    let quota = quota_str.parse::<u64>().ok()?;
    let period = period_str.parse::<u64>().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    Some((quota.saturating_add(period - 1) / period).max(1) as usize)
}

fn parse_cgroup_v1_cpu_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota = quota_str.trim().parse::<i64>().ok()?;
    let period = period_str.trim().parse::<i64>().ok()?;
    if quota <= 0 || period <= 0 {
        return None;
    }
    let q = quota as u64;
    let p = period as u64;
    Some((q.saturating_add(p - 1) / p).max(1) as usize)
}

fn detect_cgroup_cpus() -> Option<usize> {
    if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        if let Some(n) = parse_cgroup_v2_cpu_max(&text) {
            return Some(n);
        }
    }
    let quota = std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").ok()?;
    let period = std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us").ok()?;
    parse_cgroup_v1_cpu_quota(&quota, &period)
}

pub fn plan_thread_budget(
    requested_threads: Option<usize>,
    requested_jobs: Option<usize>,
) -> ThreadBudget {
    let available = std::thread::available_parallelism()
        .ok()
        .map(std::num::NonZeroUsize::get);
    let slurm_cpus = std::env::var("SLURM_CPUS_PER_TASK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    let cgroup_cpus = detect_cgroup_cpus();
    compute_thread_budget(
        requested_threads,
        requested_jobs,
        available,
        slurm_cpus,
        cgroup_cpus,
    )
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

    #[test]
    fn thread_budget_splits_evenly_without_oversubscription() {
        let b = compute_thread_budget(None, Some(4), Some(8), None, None);
        assert_eq!(
            b,
            ThreadBudget {
                total_threads: 8,
                jobs: 4,
                threads_per_job: 2,
            }
        );
        assert!(b.jobs * b.threads_per_job <= b.total_threads);

        let capped = compute_thread_budget(None, Some(1), Some(128), None, None);
        assert_eq!(capped.total_threads, 24);
        assert_eq!(capped.jobs, 1);
        assert_eq!(capped.threads_per_job, 24);

        let slurm_limited = compute_thread_budget(None, Some(3), Some(128), Some(10), Some(16));
        assert_eq!(slurm_limited.total_threads, 10);
        assert_eq!(slurm_limited.jobs, 3);
        assert_eq!(slurm_limited.threads_per_job, 3);
        assert!(slurm_limited.jobs * slurm_limited.threads_per_job <= slurm_limited.total_threads);

        let cgroup_limited = compute_thread_budget(None, Some(2), Some(128), Some(16), Some(6));
        assert_eq!(cgroup_limited.total_threads, 6);
        assert_eq!(cgroup_limited.jobs, 2);
        assert_eq!(cgroup_limited.threads_per_job, 3);

        let manual_lower = compute_thread_budget(Some(3), Some(1), Some(128), Some(16), Some(12));
        assert_eq!(manual_lower.total_threads, 3);
        assert_eq!(manual_lower.threads_per_job, 3);

        let manual_clamped = compute_thread_budget(Some(64), Some(4), Some(128), Some(12), None);
        assert_eq!(manual_clamped.total_threads, 12);
        assert_eq!(manual_clamped.jobs, 4);
        assert_eq!(manual_clamped.threads_per_job, 3);

        let jobs_clamped = compute_thread_budget(Some(3), Some(8), Some(128), None, None);
        assert_eq!(jobs_clamped.total_threads, 3);
        assert_eq!(jobs_clamped.jobs, 3);
        assert_eq!(jobs_clamped.threads_per_job, 1);
    }

    #[test]
    fn parses_cgroup_cpu_quotas() {
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("800000 100000\n"), Some(8));
        assert_eq!(parse_cgroup_v2_cpu_max("250000 100000\n"), Some(3));
        assert_eq!(parse_cgroup_v2_cpu_max("0 100000\n"), None);

        assert_eq!(parse_cgroup_v1_cpu_quota("-1", "100000"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("400000", "100000"), Some(4));
        assert_eq!(parse_cgroup_v1_cpu_quota("150000", "100000"), Some(2));
    }
}

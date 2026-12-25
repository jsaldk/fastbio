use std::path::Path;
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchMethod {
    Diamond,
    Mmseqs,
    Hmmer,
    NoSearch,
}

impl SearchMethod {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "diamond" => Ok(Self::Diamond),
            "mmseqs" => Ok(Self::Mmseqs),
            "hmmer" => Ok(Self::Hmmer),
            "no_search" => Ok(Self::NoSearch),
            other => Err(format!(
                "unsupported search method '{other}'; expected diamond, mmseqs, hmmer, or no_search"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Diamond => "diamond",
            Self::Mmseqs => "mmseqs",
            Self::Hmmer => "hmmer",
            Self::NoSearch => "no_search",
        }
    }

    pub fn fastbio_binary_name(self) -> Option<&'static str> {
        match self {
            Self::Diamond => Some("diamond-fast"),
            Self::Mmseqs => Some("mmseqs-fast"),
            Self::Hmmer => Some("hmmsearch-fast"),
            Self::NoSearch => None,
        }
    }
}

pub struct SearchRequest<'a> {
    pub method: SearchMethod,
    pub input_fasta: &'a Path,
    pub database: &'a Path,
    pub output_hits: &'a Path,
    pub cpu: usize,
    pub evalue: f64,
    pub score: f64,
    pub qualify_backend: bool,
    pub device: &'a str,
}

pub fn probe_backend(binary_name: &str) -> Result<String, String> {
    let out = Command::new(binary_name)
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to probe '{binary_name}': {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let line = stdout
        .lines()
        .chain(stderr.lines())
        .next()
        .unwrap_or("unknown")
        .trim()
        .to_string();
    Ok(line)
}

pub fn run_search_adapter(req: &SearchRequest<'_>) -> Result<(), String> {
    let Some(bin) = req.method.fastbio_binary_name() else {
        return Ok(());
    };
    if !req.qualify_backend {
        return Err(format!(
            "refusing to invoke external search adapter '{bin}' without --qualify-search-backend (version and scientific-semantics qualification required)"
        ));
    }
    if !req.input_fasta.is_file() {
        return Err(format!(
            "search input FASTA does not exist: {}",
            req.input_fasta.display()
        ));
    }
    if !req.database.exists() {
        return Err(format!(
            "search database does not exist: {}",
            req.database.display()
        ));
    }

    let version = probe_backend(bin)?;
    eprintln!(
        "[eggnog-mapper-fast] qualified search backend: {bin} ({version}), device={}",
        req.device
    );

    let cpu_str = req.cpu.to_string();
    let evalue_str = format!("{}", req.evalue);
    let status = match req.method {
        SearchMethod::Diamond => Command::new(bin)
            .args([
                "blastp",
                "-d",
                &req.database.to_string_lossy(),
                "-q",
                &req.input_fasta.to_string_lossy(),
                "-o",
                &req.output_hits.to_string_lossy(),
                "--threads",
                &cpu_str,
                "--evalue",
                &evalue_str,
                "--min-score",
                &format!("{}", req.score),
                "--outfmt",
                "6",
                "qseqid",
                "sseqid",
                "evalue",
                "bitscore",
                "--max-target-seqs",
                "1",
            ])
            .status(),
        SearchMethod::Mmseqs => Command::new(bin)
            .args([
                "easy-search",
                &req.input_fasta.to_string_lossy(),
                &req.database.to_string_lossy(),
                &req.output_hits.to_string_lossy(),
                &req.output_hits.with_extension("mmseqs_tmp").to_string_lossy(),
                "--threads",
                &cpu_str,
                "-e",
                &evalue_str,
                "--format-output",
                "query,target,evalue,bits",
                "--max-seqs",
                "1",
            ])
            .status(),
        SearchMethod::Hmmer => Command::new(bin)
            .args([
                "--cpu",
                &cpu_str,
                "-E",
                &evalue_str,
                "--tblout",
                &req.output_hits.to_string_lossy(),
                &req.database.to_string_lossy(),
                &req.input_fasta.to_string_lossy(),
            ])
            .status(),
        SearchMethod::NoSearch => return Ok(()),
    }
    .map_err(|e| format!("failed to execute '{bin}': {e}"))?;

    if !status.success() {
        return Err(format!(
            "search adapter '{bin}' exited with status {status}"
        ));
    }
    Ok(())
}

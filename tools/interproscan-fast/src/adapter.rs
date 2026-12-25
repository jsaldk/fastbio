use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::cache::MatchHit;
use crate::fasta::SequenceRecord;
use crate::manifest::{AdapterKind, MemberSpec};

pub struct BatchRunOutput {
    pub hits_by_seq_sha: BTreeMap<String, Vec<MatchHit>>,
}

pub fn run_member_batch(
    member: &MemberSpec,
    install_root: &str,
    batch_seqs: &[&SequenceRecord],
    threads: usize,
    work_dir: &Path,
    batch_tag: &str,
    dry_run: bool,
) -> Result<BatchRunOutput, String> {
    let mut hits_by_seq_sha: BTreeMap<String, Vec<MatchHit>> = BTreeMap::new();
    for rec in batch_seqs {
        hits_by_seq_sha.entry(rec.sha256.clone()).or_default();
    }

    if dry_run {
        return Ok(BatchRunOutput { hits_by_seq_sha });
    }

    fs::create_dir_all(work_dir)
        .map_err(|e| format!("failed to create work dir '{}': {e}", work_dir.display()))?;

    let fasta_path = work_dir.join(format!("{batch_tag}.fa"));
    let out_path = work_dir.join(format!("{batch_tag}.out"));
    write_batch_fasta(&fasta_path, batch_seqs)?;

    let exec_path = member.resolved_exec_path(install_root);
    let db_path = member.resolved_db_path(install_root);
    let extra_flags = member.flag_vec();

    let status_res = match member.adapter {
        AdapterKind::HmmerFastHmmsearch => {
            let mut cmd = Command::new(&exec_path);
            cmd.arg("--domtblout")
                .arg(&out_path)
                .arg("--cpu")
                .arg(threads.max(1).to_string());
            for f in &extra_flags {
                cmd.arg(f);
            }
            cmd.arg(&db_path).arg(&fasta_path);
            run_command(&mut cmd, &member.name, &exec_path)
        }
        AdapterKind::HmmerFastHmmscan => {
            let mut cmd = Command::new(&exec_path);
            cmd.arg("--domtblout")
                .arg(&out_path)
                .arg("--cpu")
                .arg(threads.max(1).to_string());
            for f in &extra_flags {
                cmd.arg(f);
            }
            cmd.arg(&db_path).arg(&fasta_path);
            run_command(&mut cmd, &member.name, &exec_path)
        }
        AdapterKind::PhmmerFast => {
            let mut cmd = Command::new(&exec_path);
            cmd.arg("--domtblout")
                .arg(&out_path)
                .arg("--cpu")
                .arg(threads.max(1).to_string());
            for f in &extra_flags {
                cmd.arg(f);
            }
            cmd.arg(&fasta_path).arg(&db_path);
            run_command(&mut cmd, &member.name, &exec_path)
        }
        AdapterKind::Passthrough => {
            let mut cmd = Command::new(&exec_path);
            for f in &extra_flags {
                cmd.arg(f);
            }
            cmd.env("INTERPROSCAN_BATCH_FASTA", &fasta_path)
                .env("INTERPROSCAN_OUT_TSV", &out_path)
                .env("INTERPROSCAN_DB_PATH", &db_path)
                .env("INTERPROSCAN_MEMBER", &member.name)
                .env("INTERPROSCAN_DB_VERSION", &member.db_version)
                .env("INTERPROSCAN_THREADS", threads.max(1).to_string());
            run_command(&mut cmd, &member.name, &exec_path)
        }
    };

    let cleanup = |p: &PathBuf| {
        let _ = fs::remove_file(p);
    };

    if let Err(e) = status_res {
        cleanup(&fasta_path);
        cleanup(&out_path);
        return Err(e);
    }

    let parse_res = match member.adapter {
        AdapterKind::HmmerFastHmmsearch | AdapterKind::PhmmerFast => {
            parse_domtblout(&out_path, true, member.adapter.as_str(), batch_seqs, &mut hits_by_seq_sha)
        }
        AdapterKind::HmmerFastHmmscan => {
            parse_domtblout(&out_path, false, member.adapter.as_str(), batch_seqs, &mut hits_by_seq_sha)
        }
        AdapterKind::Passthrough => {
            parse_passthrough_tsv(&out_path, member.adapter.as_str(), batch_seqs, &mut hits_by_seq_sha)
        }
    };

    cleanup(&fasta_path);
    cleanup(&out_path);
    parse_res?;

    Ok(BatchRunOutput { hits_by_seq_sha })
}

fn write_batch_fasta(path: &Path, seqs: &[&SequenceRecord]) -> Result<(), String> {
    let mut f = File::create(path)
        .map_err(|e| format!("failed to create batch FASTA '{}': {e}", path.display()))?;
    for rec in seqs {
        // Use sequence SHA-256 as the batch FASTA identifier so duplicate IDs never collide.
        writeln!(f, ">{}", rec.sha256)
            .map_err(|e| format!("failed to write batch FASTA header: {e}"))?;
        for chunk in rec.seq.chunks(80) {
            f.write_all(chunk)
                .and_then(|()| f.write_all(b"\n"))
                .map_err(|e| format!("failed to write batch FASTA sequence: {e}"))?;
        }
    }
    f.flush()
        .map_err(|e| format!("failed to flush batch FASTA: {e}"))
}

fn run_command(cmd: &mut Command, member: &str, exec_path: &Path) -> Result<(), String> {
    let output = cmd.output().map_err(|e| {
        format!(
            "member '{member}': failed to spawn '{}': {e}",
            exec_path.display()
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let snippet: String = stderr.trim().chars().take(300).collect();
        return Err(format!(
            "member '{member}': '{}' exited with {}: {}",
            exec_path.display(),
            output.status,
            snippet
        ));
    }
    Ok(())
}

pub fn parse_domtblout(
    path: &Path,
    target_is_seq: bool,
    adapter_name: &str,
    batch_seqs: &[&SequenceRecord],
    hits_by_seq_sha: &mut BTreeMap<String, Vec<MatchHit>>,
) -> Result<(), String> {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            return Err(format!(
                "failed to read domtblout '{}': {e}",
                path.display()
            ));
        }
    };
    parse_domtblout_str(&text, target_is_seq, adapter_name, batch_seqs, hits_by_seq_sha)
}

pub fn parse_domtblout_str(
    text: &str,
    target_is_seq: bool,
    adapter_name: &str,
    _batch_seqs: &[&SequenceRecord],
    hits_by_seq_sha: &mut BTreeMap<String, Vec<MatchHit>>,
) -> Result<(), String> {
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 22 {
            continue;
        }
        let (seq_key, signature, acc) = if target_is_seq {
            (cols[0], cols[3], cols[4])
        } else {
            (cols[3], cols[0], cols[1])
        };
        let sig_final = if acc != "-" && !acc.is_empty() {
            acc
        } else {
            signature
        };
        let evalue = cols[12];
        let score = cols[13];
        let start = cols[19].parse::<u32>().unwrap_or(0);
        let end = cols[20].parse::<u32>().unwrap_or(0);
        let desc = if cols.len() > 22 {
            cols[22..].join(" ")
        } else {
            "-".to_string()
        };
        if let Some(bucket) = hits_by_seq_sha.get_mut(seq_key) {
            bucket.push(MatchHit {
                signature: sig_final.to_string(),
                description: desc,
                evalue: evalue.to_string(),
                score: score.to_string(),
                start,
                end,
                adapter: adapter_name.to_string(),
            });
        }
    }
    Ok(())
}

fn parse_passthrough_tsv(
    path: &Path,
    adapter_name: &str,
    _batch_seqs: &[&SequenceRecord],
    hits_by_seq_sha: &mut BTreeMap<String, Vec<MatchHit>>,
) -> Result<(), String> {
    if !path.exists() {
        return Ok(());
    }
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read passthrough TSV '{}': {e}", path.display()))?;
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 7 {
            continue;
        }
        let seq_key = cols[0];
        if let Some(bucket) = hits_by_seq_sha.get_mut(seq_key) {
            bucket.push(MatchHit {
                signature: cols[1].to_string(),
                description: cols[2].to_string(),
                evalue: cols[3].to_string(),
                score: cols[4].to_string(),
                start: cols[5].parse::<u32>().unwrap_or(0),
                end: cols[6].parse::<u32>().unwrap_or(0),
                adapter: adapter_name.to_string(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hmmsearch_domtblout_line() {
        let mut map = BTreeMap::new();
        map.insert("abc123".to_string(), Vec::new());
        let line = "abc123 - 350 Alpha-amylase PF00128.24 280 1e-50 170.0 0.0 1 1 1e-51 1.2e-50 169.5 0.0 1 280 12 310 10 312 0.98 Alpha amylase, catalytic domain\n";
        parse_domtblout_str(line, true, "hmmer-fast-hmmsearch", &[], &mut map).unwrap();
        let hits = &map["abc123"];
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].signature, "PF00128.24");
        assert_eq!(hits[0].start, 10);
        assert_eq!(hits[0].end, 312);
        assert_eq!(hits[0].evalue, "1.2e-50");
        assert_eq!(hits[0].score, "169.5");
        assert_eq!(hits[0].description, "Alpha amylase, catalytic domain");
    }

    #[test]
    fn parses_hmmscan_domtblout_line() {
        let mut map = BTreeMap::new();
        map.insert("def456".to_string(), Vec::new());
        let line = "Alpha-amylase PF00128.24 280 def456 - 350 1e-50 170.0 0.0 1 1 1e-51 1.2e-50 169.5 0.0 1 280 12 310 10 312 0.98 Alpha amylase\n";
        parse_domtblout_str(line, false, "hmmer-fast-hmmscan", &[], &mut map).unwrap();
        let hits = &map["def456"];
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].signature, "PF00128.24");
        assert_eq!(hits[0].start, 10);
        assert_eq!(hits[0].end, 312);
    }
}

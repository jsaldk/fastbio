use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::process;

use trnascan_fast::cli::{help_text, parse_args};
use trnascan_fast::engine::run_scan;
use trnascan_fast::fasta::{decode_base, read_fasta_files};
use trnascan_fast::report::{format_acedb, format_stats, format_structures, format_tabular};

fn write_or_stdout(path: Option<&str>, content: &str) -> Result<(), String> {
    if let Some(p) = path {
        let f = fs::File::create(p).map_err(|e| format!("failed to write output file '{p}': {e}"))?;
        let mut w = BufWriter::with_capacity(64 * 1024, f);
        w.write_all(content.as_bytes())
            .map_err(|e| format!("failed to write output file '{p}': {e}"))?;
        w.flush()
            .map_err(|e| format!("failed to flush output file '{p}': {e}"))?;
    } else {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(content.as_bytes())
            .map_err(|e| format!("failed to write stdout: {e}"))?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = parse_args(&args)?;

    if cfg.show_help {
        print!("{}", help_text());
        return Ok(());
    }
    if cfg.show_version {
        println!("trnascan-fast 0.2.0");
        return Ok(());
    }

    let contigs = read_fasta_files(
        &cfg.input_files,
        cfg.name_filter.as_deref(),
        cfg.start_from.as_deref(),
    )?;

    let summary = run_scan(&cfg, &contigs)?;

    let main_out = if cfg.acedb_format {
        format_acedb(&summary)
    } else {
        format_tabular(&cfg, &summary)
    };
    write_or_stdout(cfg.out_file.as_deref(), &main_out)?;

    if let Some(ref sf) = cfg.struct_file {
        let s = format_structures(&summary);
        fs::write(sf, s).map_err(|e| format!("failed to write structure file '{sf}': {e}"))?;
    }

    if let Some(ref mf) = cfg.stats_file {
        let s = format_stats(&cfg, &summary);
        fs::write(mf, s).map_err(|e| format!("failed to write stats file '{mf}': {e}"))?;
    }

    if let Some(ref lf) = cfg.log_file {
        let log_txt = format!(
            "trnascan-fast v0.2.0\nmode={}\nbackend={}\nseqs={}\nbases={}\ncandidates={}\nhits={}\ntime={:.4}s\n",
            cfg.domain.label(),
            summary.backend_label,
            summary.results.len(),
            summary.total_bases,
            summary.total_candidates,
            summary.results.iter().map(|r| r.hits.len()).sum::<usize>(),
            summary.total_secs
        );
        fs::write(lf, log_txt).map_err(|e| format!("failed to write log file '{lf}': {e}"))?;
    }

    if let Some(ref missed_path) = cfg.missed_file {
        let mut buf = String::new();
        for (c, r) in contigs.iter().zip(summary.results.iter()) {
            if r.hits.is_empty() {
                buf.push('>');
                buf.push_str(&c.name);
                buf.push('\n');
                for chunk in c.enc.chunks(70) {
                    for &b in chunk {
                        buf.push(decode_base(b) as char);
                    }
                    buf.push('\n');
                }
            }
        }
        fs::write(missed_path, buf)
            .map_err(|e| format!("failed to write missed sequences file '{missed_path}': {e}"))?;
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("trnascan-fast error: {e}");
        process::exit(1);
    }
}

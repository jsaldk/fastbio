mod cli;
mod fastq;
mod kmer;
mod pipeline;
mod simd;
mod trim;

use cli::{parse_args, print_help, CliAction, Config, KtrimMode, QtrimMode};
use kmer::KmerTable;
use pipeline::{run_pipeline, RunStats};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

fn to_percent(num: u64, denom: u64) -> String {
    let pct = if denom == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (denom as f64)
    };
    format!("{:.2}%", pct)
}

fn write_stats_file(cfg: &Config, table: &KmerTable, stats: &RunStats) -> Result<(), String> {
    let Some(ref path) = cfg.stats else {
        return Ok(());
    };
    if !cfg.overwrite && Path::new(path).exists() {
        return Err(format!(
            "Stats file '{}' already exists and overwrite=f",
            path
        ));
    }

    struct ScafRow<'a> {
        name: &'a str,
        reads: u64,
        bases: u64,
    }

    let mut rows = Vec::new();
    let mut rsum = 0u64;
    let mut bsum = 0u64;
    for i in 1..table.scaffold_names.len() {
        let r = stats.scaffold_read_counts[i];
        let b = stats.scaffold_base_counts[i];
        if r > 0 || !cfg.print_nonzero_only {
            rsum += r;
            bsum += b;
            rows.push(ScafRow {
                name: &table.scaffold_names[i],
                reads: r,
                bases: b,
            });
        }
    }

    // Match BBTools StringCount.compareTo: bases desc, reads desc, name asc
    rows.sort_by(|a, b| {
        b.bases
            .cmp(&a.bases)
            .then_with(|| b.reads.cmp(&a.reads))
            .then_with(|| a.name.cmp(b.name))
    });

    let rmult = 100.0 / (if stats.reads_in > 0 { stats.reads_in } else { 1 }) as f64;
    let bmult = 100.0 / (if stats.bases_in > 0 { stats.bases_in } else { 1 }) as f64;

    let f = File::create(path).map_err(|e| format!("Failed to create stats '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);

    let in1 = cfg.in1.as_deref().unwrap_or("");
    if let Some(ref in2) = cfg.in2 {
        writeln!(w, "#File\t{}\t{}", in1, in2).map_err(|e| e.to_string())?;
    } else {
        writeln!(w, "#File\t{}", in1).map_err(|e| e.to_string())?;
    }

    if cfg.stats_columns == 3 {
        writeln!(w, "#Total\t{}", stats.reads_in).map_err(|e| e.to_string())?;
        writeln!(w, "#Matched\t{}\t{:.5}%", rsum, (rsum as f64) * rmult)
            .map_err(|e| e.to_string())?;
        writeln!(w, "#Name\tReads\tReadsPct").map_err(|e| e.to_string())?;
        for row in &rows {
            writeln!(
                w,
                "{}\t{}\t{:.5}%",
                row.name,
                row.reads,
                (row.reads as f64) * rmult
            )
            .map_err(|e| e.to_string())?;
        }
    } else {
        writeln!(w, "#Total\t{}\t{}", stats.reads_in, stats.bases_in).map_err(|e| e.to_string())?;
        writeln!(
            w,
            "#Matched\t{}\t{:.5}%\t{}\t{:.5}%",
            rsum,
            (rsum as f64) * rmult,
            bsum,
            (bsum as f64) * bmult
        )
        .map_err(|e| e.to_string())?;
        writeln!(w, "#Name\tReads\tReadsPct\tBases\tBasesPct").map_err(|e| e.to_string())?;
        for row in &rows {
            writeln!(
                w,
                "{}\t{}\t{:.5}%\t{}\t{:.5}%",
                row.name,
                row.reads,
                (row.reads as f64) * rmult,
                row.bases,
                (row.bases as f64) * bmult
            )
            .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn print_summary(cfg: &Config, stats: &RunStats, elapsed_secs: f64) {
    if cfg.silent {
        return;
    }
    let has_ref = !cfg.refs.is_empty() || !cfg.literals.is_empty();
    let is_ktrim = cfg.ktrim != KtrimMode::None;

    eprintln!(
        "\nInput:                  \t{} reads \t\t{} bases.",
        stats.reads_in, stats.bases_in
    );
    if has_ref && !is_ktrim {
        eprintln!(
            "Contaminants:           \t{} reads ({}) \t{} bases ({})",
            stats.reads_kfiltered,
            to_percent(stats.reads_kfiltered, stats.reads_in),
            stats.bases_kfiltered,
            to_percent(stats.bases_kfiltered, stats.bases_in)
        );
    }
    if cfg.qtrim != QtrimMode::None {
        eprintln!(
            "QTrimmed:               \t{} reads ({}) \t{} bases ({})",
            stats.reads_qtrimmed,
            to_percent(stats.reads_qtrimmed, stats.reads_in),
            stats.bases_qtrimmed,
            to_percent(stats.bases_qtrimmed, stats.bases_in)
        );
    }
    if cfg.trim_poly_a > 0
        || cfg.trim_poly_g_left > 0
        || cfg.trim_poly_g_right > 0
        || cfg.filter_poly_g > 0
        || cfg.trim_poly_c_left > 0
        || cfg.trim_poly_c_right > 0
        || cfg.filter_poly_c > 0
    {
        eprintln!(
            "Polymer-trimmed:        \t{} reads ({}) \t{} bases ({})",
            stats.reads_polytrimmed,
            to_percent(stats.reads_polytrimmed, stats.reads_in),
            stats.bases_polytrimmed,
            to_percent(stats.bases_polytrimmed, stats.bases_in)
        );
    }
    if cfg.force_trim_left > 0
        || cfg.force_trim_right > 0
        || cfg.force_trim_right2 > 0
        || cfg.force_trim_modulo > 0
    {
        eprintln!(
            "FTrimmed:               \t{} reads ({}) \t{} bases ({})",
            stats.reads_ftrimmed,
            to_percent(stats.reads_ftrimmed, stats.reads_in),
            stats.bases_ftrimmed,
            to_percent(stats.bases_ftrimmed, stats.bases_in)
        );
    }
    if is_ktrim {
        let label = if cfg.ktrim == KtrimMode::Mask {
            "KMasked: "
        } else {
            "KTrimmed:"
        };
        eprintln!(
            "{}               \t{} reads ({}) \t{} bases ({})",
            label,
            stats.reads_ktrimmed,
            to_percent(stats.reads_ktrimmed, stats.reads_in),
            stats.bases_ktrimmed,
            to_percent(stats.bases_ktrimmed, stats.bases_in)
        );
    }
    if cfg.trim_by_overlap {
        eprintln!(
            "Trimmed by overlap:     \t{} reads ({}) \t{} bases ({})",
            stats.reads_tbo,
            to_percent(stats.reads_tbo, stats.reads_in),
            stats.bases_tbo,
            to_percent(stats.bases_tbo, stats.bases_in)
        );
    }
    if cfg.min_gc > 0.0 || cfg.max_gc < 1.0 {
        eprintln!(
            "Filtered by GC:         \t{} reads ({}) \t{} bases ({})",
            stats.reads_badgc,
            to_percent(stats.reads_badgc, stats.reads_in),
            stats.bases_badgc,
            to_percent(stats.bases_badgc, stats.bases_in)
        );
    }
    if cfg.min_avg_quality > 0.0 || cfg.min_base_quality > 0 || cfg.max_ns >= 0 {
        eprintln!(
            "Low quality discards:   \t{} reads ({}) \t{} bases ({})",
            stats.reads_qfiltered,
            to_percent(stats.reads_qfiltered, stats.reads_in),
            stats.bases_qfiltered,
            to_percent(stats.bases_qfiltered, stats.bases_in)
        );
    }
    if cfg.entropy_cutoff >= 0.0 {
        eprintln!(
            "Low entropy discards:   \t{} reads ({}) \t{} bases ({})",
            stats.reads_efiltered,
            to_percent(stats.reads_efiltered, stats.reads_in),
            stats.bases_efiltered,
            to_percent(stats.bases_efiltered, stats.bases_in)
        );
    }

    let reads_removed = stats.reads_in.saturating_sub(stats.reads_out);
    let bases_removed = stats.bases_in.saturating_sub(stats.bases_out);
    eprintln!(
        "Total Removed:          \t{} reads ({}) \t{} bases ({})",
        reads_removed,
        to_percent(reads_removed, stats.reads_in),
        bases_removed,
        to_percent(bases_removed, stats.bases_in)
    );
    eprintln!(
        "Result:                 \t{} reads ({}) \t{} bases ({})",
        stats.reads_out,
        to_percent(stats.reads_out, stats.reads_in),
        stats.bases_out,
        to_percent(stats.bases_out, stats.bases_in)
    );
    eprintln!(
        "\nTime:                         \t{:.3} seconds. (SIMD: {}, threads: {})",
        elapsed_secs,
        simd::simd_name(),
        cfg.threads
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(args) {
        Ok(CliAction::Help) => {
            print_help();
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            println!("bbduk-fast 0.1.0 (BBDuk 38.94 compatible)");
            ExitCode::SUCCESS
        }
        Ok(CliAction::Info) => {
            println!(
                "bbduk-fast 0.1.0 | simd={} (level={}) | backend=rust+c11+zlib-rs",
                simd::simd_name(),
                simd::simd_level()
            );
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(cfg)) => {
            let t0 = Instant::now();
            let table = match KmerTable::build(&cfg) {
                Ok(t) => Arc::new(t),
                Err(e) => {
                    eprintln!("Error: {}", e);
                    return ExitCode::FAILURE;
                }
            };
            match run_pipeline(&cfg, Arc::clone(&table)) {
                Ok(stats) => {
                    if let Err(e) = write_stats_file(&cfg, &table, &stats) {
                        eprintln!("Error: {}", e);
                        return ExitCode::FAILURE;
                    }
                    print_summary(&cfg, &stats, t0.elapsed().as_secs_f64());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {}", e);
                    ExitCode::FAILURE
                }
            }
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            ExitCode::FAILURE
        }
    }
}

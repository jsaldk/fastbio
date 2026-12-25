use crate::adapter::Adapter;
use crate::cli::{Config, ReportType};
use crate::simd;
use crate::trim::RunStats;
use std::io::{self, Write};
use std::time::Duration;

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn pct(part: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        (part as f64) * 100.0 / (total as f64)
    }
}

pub fn write_report(cfg: &Config, stats: &RunStats, elapsed: Duration) -> io::Result<()> {
    if cfg.quiet {
        return Ok(());
    }

    // Match Cutadapt 3.1: when -o is given (and not "-"), summary goes to stdout;
    // when writing trimmed reads to stdout, summary goes to stderr!
    let to_stdout = matches!(cfg.output.as_deref(), Some(p) if p != "-");
    let mut buf = String::with_capacity(2048);

    match cfg.report_type {
        ReportType::Minimal => {
            if cfg.is_paired {
                buf.push_str(
                    "status\tin_reads\tin_bp\ttoo_short\ttoo_long\ttoo_many_n\tout_reads\tw/adapters\tqualtrim_bp\tout_bp\tw/adapters2\tqualtrim2_bp\tout2_bp\n",
                );
                buf.push_str(&format!(
                    "OK\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    stats.reads_processed,
                    stats.r1_bp_in + stats.r2_bp_in,
                    stats.reads_too_short,
                    stats.reads_too_long,
                    stats.reads_too_many_n,
                    stats.reads_written,
                    stats.r1_with_adapters,
                    stats.r1_bp_qual_trimmed,
                    stats.r1_bp_written,
                    stats.r2_with_adapters,
                    stats.r2_bp_qual_trimmed,
                    stats.r2_bp_written,
                ));
            } else {
                buf.push_str(
                    "status\tin_reads\tin_bp\ttoo_short\ttoo_long\ttoo_many_n\tout_reads\tw/adapters\tqualtrim_bp\tout_bp\n",
                );
                buf.push_str(&format!(
                    "OK\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    stats.reads_processed,
                    stats.r1_bp_in,
                    stats.reads_too_short,
                    stats.reads_too_long,
                    stats.reads_too_many_n,
                    stats.reads_written,
                    stats.r1_with_adapters,
                    stats.r1_bp_qual_trimmed,
                    stats.r1_bp_written,
                ));
            }
        }
        ReportType::Full => {
            let secs = elapsed.as_secs_f64().max(1e-6);
            let us_per_read = if stats.reads_processed > 0 {
                (secs * 1e6) / (stats.reads_processed as f64)
            } else {
                0.0
            };
            let m_per_min = (stats.reads_processed as f64) / 1e6 / (secs / 60.0);

            buf.push_str(&format!(
                "This is cutadapt 3.1 (cutadapt-fast 0.2.0, SIMD: {})\n",
                simd::simd_name()
            ));
            buf.push_str(&format!(
                "Command line parameters: {}\n",
                cfg.raw_args.join(" ")
            ));
            buf.push_str(&format!(
                "Processing reads on {} core{} in {} mode ...\n",
                cfg.cores,
                if cfg.cores == 1 { "" } else { "s" },
                if cfg.is_paired {
                    "paired-end"
                } else {
                    "single-end"
                }
            ));
            buf.push_str(&format!(
                "Finished in {:.2} s ({:.2} us/read; {:.2} M reads/minute).\n\n",
                secs, us_per_read, m_per_min
            ));

            buf.push_str("=== Summary ===\n\n");
            let n = stats.reads_processed;
            if cfg.is_paired {
                buf.push_str(&format!(
                    "Total read pairs processed: {:>14}\n",
                    fmt_commas(n)
                ));
                buf.push_str(&format!(
                    "  Read 1 with adapter:      {:>14} ({:.1}%)\n",
                    fmt_commas(stats.r1_with_adapters),
                    pct(stats.r1_with_adapters, n)
                ));
                buf.push_str(&format!(
                    "  Read 2 with adapter:      {:>14} ({:.1}%)\n",
                    fmt_commas(stats.r2_with_adapters),
                    pct(stats.r2_with_adapters, n)
                ));
            } else {
                buf.push_str(&format!(
                    "Total reads processed:      {:>14}\n",
                    fmt_commas(n)
                ));
                buf.push_str(&format!(
                    "Reads with adapters:        {:>14} ({:.1}%)\n",
                    fmt_commas(stats.r1_with_adapters),
                    pct(stats.r1_with_adapters, n)
                ));
            }

            if cfg.revcomp {
                buf.push_str(&format!(
                    "Reverse-complemented:       {:>14} ({:.1}%)\n",
                    fmt_commas(stats.r1_revcomp),
                    pct(stats.r1_revcomp, n)
                ));
            }
            if cfg.min_length.0.is_some() || cfg.min_length.1.is_some() {
                buf.push_str(&format!(
                    "Reads that were too short:  {:>14} ({:.1}%)\n",
                    fmt_commas(stats.reads_too_short),
                    pct(stats.reads_too_short, n)
                ));
            }
            if cfg.max_length.0.is_some() || cfg.max_length.1.is_some() {
                buf.push_str(&format!(
                    "Reads that were too long:   {:>14} ({:.1}%)\n",
                    fmt_commas(stats.reads_too_long),
                    pct(stats.reads_too_long, n)
                ));
            }
            if cfg.max_n.is_some() {
                buf.push_str(&format!(
                    "Reads with too many N:      {:>14} ({:.1}%)\n",
                    fmt_commas(stats.reads_too_many_n),
                    pct(stats.reads_too_many_n, n)
                ));
            }
            buf.push_str(&format!(
                "{:<28}{:>14} ({:.1}%)\n\n",
                if cfg.is_paired {
                    "Pairs written (passing filters):"
                } else {
                    "Reads written (passing filters):"
                },
                fmt_commas(stats.reads_written),
                pct(stats.reads_written, n)
            ));

            let bp_in = stats.r1_bp_in + stats.r2_bp_in;
            let bp_out = stats.r1_bp_written + stats.r2_bp_written;
            let bp_qt = stats.r1_bp_qual_trimmed + stats.r2_bp_qual_trimmed;
            buf.push_str(&format!(
                "Total basepairs processed:  {:>14} bp\n",
                fmt_commas(bp_in)
            ));
            if cfg.is_paired {
                buf.push_str(&format!(
                    "  Read 1: {:>14} bp\n  Read 2: {:>14} bp\n",
                    fmt_commas(stats.r1_bp_in),
                    fmt_commas(stats.r2_bp_in)
                ));
            }
            if cfg.qual_cutoff_3p.is_some()
                || cfg.qual_cutoff_5p.is_some()
                || cfg.nextseq_trim.is_some()
            {
                buf.push_str(&format!(
                    "Quality-trimmed:            {:>14} bp ({:.1}%)\n",
                    fmt_commas(bp_qt),
                    pct(bp_qt, bp_in)
                ));
            }
            buf.push_str(&format!(
                "Total written (filtered):   {:>14} bp ({:.1}%)\n",
                fmt_commas(bp_out),
                pct(bp_out, bp_in)
            ));
            if cfg.is_paired {
                buf.push_str(&format!(
                    "  Read 1: {:>14} bp\n  Read 2: {:>14} bp\n",
                    fmt_commas(stats.r1_bp_written),
                    fmt_commas(stats.r2_bp_written)
                ));
            }

            append_adapter_section(&mut buf, &cfg.adapters_r1, &stats.r1_adapter_counts, "First read: ");
            if cfg.is_paired {
                append_adapter_section(&mut buf, &cfg.adapters_r2, &stats.r2_adapter_counts, "Second read: ");
            }
        }
    }

    if to_stdout {
        let mut out = io::stdout().lock();
        out.write_all(buf.as_bytes())?;
        out.flush()
    } else {
        let mut err = io::stderr().lock();
        err.write_all(buf.as_bytes())?;
        err.flush()
    }
}

fn append_adapter_section(buf: &mut String, adapters: &[Adapter], counts: &[u64], label: &str) {
    for (i, ad) in adapters.iter().enumerate() {
        let cnt = counts.get(i).copied().unwrap_or(0);
        match ad {
            Adapter::Single(s) => {
                buf.push_str(&format!("\n=== {}Adapter {} ===\n\n", label, s.name));
                buf.push_str(&format!(
                    "Sequence: {}; Type: {}; Length: {}; Trimmed: {} times\n",
                    String::from_utf8_lossy(&s.seq),
                    s.kind.type_label(),
                    s.seq.len(),
                    cnt
                ));
            }
            Adapter::Linked {
                name, front, back, ..
            } => {
                buf.push_str(&format!("\n=== {}Adapter {} ===\n\n", label, name));
                buf.push_str(&format!(
                    "Sequence: {}...{}; Type: linked; Length: {}+{}; Trimmed: {} times\n",
                    String::from_utf8_lossy(&front.seq),
                    String::from_utf8_lossy(&back.seq),
                    front.seq.len(),
                    back.seq.len(),
                    cnt
                ));
            }
        }
    }
}

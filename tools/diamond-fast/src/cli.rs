//! Drop-in DIAMOND 2.1.24 CLI parser (fail-closed on unsupported subcommands or invalid flags).

use std::path::PathBuf;
use std::time::Instant;

use crate::align::{OutCol, DEFAULT_OUTFMT6_COLS};
use crate::cuda::GpuBackend;
use crate::db::{build_dmnd_threads, resolve_makedb_path};
use crate::engine::{run_blastp, DeviceMode, SearchConfig};
use crate::scoring::Sensitivity;
use crate::simd;

pub const VERSION_STR: &str = concat!("diamond-fast ", env!("CARGO_PKG_VERSION"), " (DIAMOND 2.1.24 compatible drop-in)");

fn print_help() {
    println!(
        "{VERSION_STR}\n\
         \n\
         Usage:\n\
         \x20 diamond-fast makedb --in <proteins.fa[.gz]> -d <db> [OPTIONS]\n\
         \x20 diamond-fast blastp -q <query.fa[.gz]> -d <db> [-o <out.tsv>] [OPTIONS]\n\
         \x20 diamond-fast --info | --version | --help\n\
         \n\
         Supported subcommands: makedb, blastp, version, help\n\
         \n\
         blastp options:\n\
         \x20 -q, --query <FILE>           Query protein FASTA (.fa/.faa/.gz)\n\
         \x20 -d, --db <FILE>              Target .dmnd database or direct FASTA(.gz)\n\
         \x20 -o, --out <FILE>             Output TSV file (default: stdout)\n\
         \x20 -p, --threads <N>            CPU threads (default: available cores)\n\
         \x20 -f, --outfmt 6 [cols...]     Tabular output (default 12 BLAST cols; supports qlen, slen,\n\
         \x20                              qcovhsp, scovhsp, cigar, qtitle, stitle, nident, positive, ppos, gaps, score, qseq, sseq)\n\
         \x20 -e, --evalue <F>             Maximum E-value (default: 0.001)\n\
         \x20 --min-score <F>              Minimum bit score (overrides --evalue)\n\
         \x20 -k, --max-target-seqs <N>    Max target sequences per query (default: 25; 0 = unlimited)\n\
         \x20 --id <F>                     Minimum percent identity (default: 0)\n\
         \x20 --query-cover <F>            Minimum query coverage % (default: 0)\n\
         \x20 --subject-cover <F>          Minimum subject coverage % (default: 0)\n\
         \x20 --faster | --fast | --mid-sensitive | --sensitive | --more-sensitive | --very-sensitive | --ultra-sensitive\n\
         \x20 --gapopen <N>                Gap open penalty (default: 11)\n\
         \x20 --gapextend <N>              Gap extension penalty (default: 1)\n\
         \x20 --masking <none|tantan|seg>  Low-complexity masking (default: tantan)\n\
         \x20 -b, --block-size <F>         Block size hint in billions of letters (default: 2.0)\n\
         \x20 --device <cpu|gpu|auto>      Execution backend (default: cpu)\n\
         \x20 --gpu <N>                    CUDA device ordinal (default: 0)\n\
         \x20 --quiet                      Suppress progress output\n\
         \x20 --verbose                    Print stage timings to stderr"
    );
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing argument value for {flag}"));
    }
    *i += 1;
    Ok(&args[*i])
}

fn run_makedb(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut db_arg: Option<String> = None;
    let mut threads = default_threads();
    let mut quiet = false;
    let mut mask = true;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--in" | "-i" => in_path = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-d" | "--db" => db_arg = Some(next_val(args, &mut i, a)?.to_string()),
            "-p" | "--threads" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {v}"))?;
                if n == 0 {
                    return Err("--threads must be >= 1".into());
                }
                threads = n;
            }
            "--masking" => {
                let v = next_val(args, &mut i, a)?;
                mask = v != "none" && v != "0";
            }
            "--quiet" => quiet = true,
            "--verbose" | "--ignore-warnings" | "--no-parse-seqids" | "--no-unlink" => {}
            "--tmpdir" | "--file-buffer-size" => {
                let _ = next_val(args, &mut i, a)?;
            }
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            _ => return Err(format!("unsupported makedb option: {a}")),
        }
        i += 1;
    }

    let in_p = in_path.ok_or_else(|| "makedb requires --in <proteins.fa[.gz]>".to_string())?;
    let db = db_arg.ok_or_else(|| "makedb requires -d/--db <db>".to_string())?;
    let out_p = resolve_makedb_path(&db);

    let t0 = Instant::now();
    let (nseq, nlet) = build_dmnd_threads(&in_p, &out_p, mask, threads)?;
    if !quiet {
        eprintln!(
            "Processed {nseq} sequences, {nlet} letters in {:.3}s -> {}",
            t0.elapsed().as_secs_f64(),
            out_p.display()
        );
    }
    Ok(())
}

fn run_blastp_cmd(args: &[String]) -> Result<(), String> {
    let mut query_path: Option<PathBuf> = None;
    let mut db_arg: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut threads = default_threads();
    let mut out_cols: Vec<OutCol> = DEFAULT_OUTFMT6_COLS.to_vec();
    let mut evalue = 0.001f64;
    let mut min_score: Option<f64> = None;
    let mut max_target_seqs = 25usize;
    let mut min_id = 0.0f64;
    let mut min_qcov = 0.0f64;
    let mut min_scov = 0.0f64;
    let mut sensitivity = Sensitivity::Default;
    let mut gap_open = 11i32;
    let mut gap_extend = 1i32;
    let mut mask_low_complexity = true;
    let mut comp_based_stats = true;
    let mut block_size_billions = 2.0f64;
    let mut device = DeviceMode::Cpu;
    let mut gpu_id = 0i32;
    let mut quiet = false;
    let mut verbose = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-q" | "--query" => query_path = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-d" | "--db" => db_arg = Some(next_val(args, &mut i, a)?.to_string()),
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-p" | "--threads" => {
                let v = next_val(args, &mut i, a)?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {v}"))?;
                if n == 0 {
                    return Err("--threads must be >= 1".into());
                }
                threads = n;
            }
            "-e" | "--evalue" => {
                let v = next_val(args, &mut i, a)?;
                evalue = v
                    .parse()
                    .map_err(|_| format!("invalid --evalue value: {v}"))?;
                if !evalue.is_finite() || evalue < 0.0 {
                    return Err(format!("invalid --evalue value: {v}"));
                }
            }
            "--min-score" => {
                let v = next_val(args, &mut i, a)?;
                let ms: f64 = v
                    .parse()
                    .map_err(|_| format!("invalid --min-score value: {v}"))?;
                min_score = Some(ms);
            }
            "-k" | "--max-target-seqs" => {
                let v = next_val(args, &mut i, a)?;
                max_target_seqs = v
                    .parse()
                    .map_err(|_| format!("invalid --max-target-seqs value: {v}"))?;
            }
            "--id" => {
                let v = next_val(args, &mut i, a)?;
                min_id = v.parse().map_err(|_| format!("invalid --id value: {v}"))?;
            }
            "--query-cover" => {
                let v = next_val(args, &mut i, a)?;
                min_qcov = v
                    .parse()
                    .map_err(|_| format!("invalid --query-cover value: {v}"))?;
            }
            "--subject-cover" => {
                let v = next_val(args, &mut i, a)?;
                min_scov = v
                    .parse()
                    .map_err(|_| format!("invalid --subject-cover value: {v}"))?;
            }
            "-f" | "--outfmt" => {
                let fmt = next_val(args, &mut i, a)?;
                let parts: Vec<&str> = fmt.split_whitespace().collect();
                if parts.is_empty() || parts[0] != "6" {
                    return Err(format!(
                        "unsupported --outfmt '{fmt}': only tabular format 6 is supported"
                    ));
                }
                if parts.len() > 1 {
                    out_cols.clear();
                    for col in &parts[1..] {
                        out_cols.push(OutCol::parse(col)?);
                    }
                } else {
                    // Consume following non-flag tokens as DIAMOND outfmt 6 column names.
                    let mut extra = Vec::new();
                    while i + 1 < args.len() && !args[i + 1].starts_with('-') {
                        i += 1;
                        extra.push(OutCol::parse(&args[i])?);
                    }
                    if !extra.is_empty() {
                        out_cols = extra;
                    } else {
                        out_cols = DEFAULT_OUTFMT6_COLS.to_vec();
                    }
                }
            }
            "--faster" => sensitivity = Sensitivity::Faster,
            "--fast" => sensitivity = Sensitivity::Fast,
            "--mid-sensitive" => sensitivity = Sensitivity::MidSensitive,
            "--sensitive" => sensitivity = Sensitivity::Sensitive,
            "--more-sensitive" => sensitivity = Sensitivity::MoreSensitive,
            "--very-sensitive" => sensitivity = Sensitivity::VerySensitive,
            "--ultra-sensitive" => sensitivity = Sensitivity::UltraSensitive,
            "--gapopen" => {
                let v = next_val(args, &mut i, a)?;
                gap_open = v
                    .parse()
                    .map_err(|_| format!("invalid --gapopen value: {v}"))?;
            }
            "--gapextend" => {
                let v = next_val(args, &mut i, a)?;
                gap_extend = v
                    .parse()
                    .map_err(|_| format!("invalid --gapextend value: {v}"))?;
            }
            "--matrix" => {
                let v = next_val(args, &mut i, a)?;
                if !v.eq_ignore_ascii_case("BLOSUM62") {
                    return Err(format!("unsupported --matrix '{v}': currently only BLOSUM62 is supported"));
                }
            }
            "--masking" => {
                let v = next_val(args, &mut i, a)?;
                mask_low_complexity = match v {
                    "none" | "0" => false,
                    "tantan" | "seg" | "1" => true,
                    _ => return Err(format!("invalid --masking value: {v}")),
                };
            }
            "-b" | "--block-size" => {
                let v = next_val(args, &mut i, a)?;
                block_size_billions = v
                    .parse()
                    .map_err(|_| format!("invalid --block-size value: {v}"))?;
            }
            "--comp-based-stats" => {
                let v = next_val(args, &mut i, a)?;
                comp_based_stats = v != "0";
            }
            "-c" | "--index-chunks" | "--max-hsps" | "--tmpdir" => {
                let _ = next_val(args, &mut i, a)?;
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                device = match v {
                    "auto" => DeviceMode::Auto,
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --device '{v}' (expected auto|cpu|gpu)")),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                gpu_id = v.parse().map_err(|_| format!("invalid --gpu value: {v}"))?;
            }
            "--quiet" => quiet = true,
            "--verbose" => verbose = true,
            "--ignore-warnings" => {}
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            _ => return Err(format!("unsupported blastp option: {a}")),
        }
        i += 1;
    }

    let query_path = query_path.ok_or_else(|| "blastp requires -q/--query <query.fa>".to_string())?;
    let db_arg = db_arg.ok_or_else(|| "blastp requires -d/--db <db>".to_string())?;

    let cfg = SearchConfig {
        query_path,
        db_arg,
        out_path,
        threads,
        out_cols,
        evalue,
        min_score,
        max_target_seqs,
        min_id,
        min_qcov,
        min_scov,
        sensitivity,
        gap_open,
        gap_extend,
        mask_low_complexity,
        comp_based_stats,
        block_size_billions,
        device,
        gpu_id,
        quiet,
        verbose,
    };

    let stats = run_blastp(&cfg)?;
    if !quiet {
        eprintln!(
            "Reported {} pairwise alignments ({} queries vs {} targets) [{}]",
            stats.num_hits, stats.num_queries, stats.num_targets, stats.backend
        );
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        print_help();
        return Err("missing subcommand (expected makedb or blastp)".into());
    }
    match args[0].as_str() {
        "--version" | "-v" | "version" => {
            println!("{VERSION_STR}");
            Ok(())
        }
        "--help" | "-h" | "help" => {
            print_help();
            Ok(())
        }
        "--info" => {
            println!("{VERSION_STR}");
            println!("CPU SIMD ISA: {}", simd::isa_name());
            match GpuBackend::load(0) {
                Ok(g) => println!(
                    "GPU backend: {} ({} SMs, {:.1} GiB) via {}",
                    g.name,
                    g.sm_count,
                    g.total_mem as f64 / (1024.0 * 1024.0 * 1024.0),
                    g.lib_path
                ),
                Err(e) => println!("GPU backend: unavailable ({e})"),
            }
            Ok(())
        }
        "makedb" => run_makedb(&args[1..]),
        "blastp" => run_blastp_cmd(&args[1..]),
        other => Err(format!(
            "unsupported subcommand '{other}': diamond-fast supports 'makedb' and 'blastp' only"
        )),
    }
}

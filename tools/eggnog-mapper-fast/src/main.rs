mod annot;
mod db;
mod output;
mod search;
mod sha256;

#[cfg(test)]
mod tests;

use annot::{annotate_hits_parallel, parse_and_filter_seed_hits, parse_go_evidence, AnnotParams, TargetOrthologs};
use db::{AnnotIndex, UPSTREAM_COMMIT_PIN, UPSTREAM_VERSION_PIN};
use output::{write_annotations, write_orthologs, write_seed_orthologs};
use search::{run_search_adapter, SearchMethod, SearchRequest};
use sha256::sha256_hex;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "eggnog-mapper-fast {TOOL_VERSION} (upstream pin: eggNOG-mapper {UPSTREAM_VERSION_PIN} / {UPSTREAM_COMMIT_PIN})\n\
         Zero-dependency Rust indexed annotation expansion and seed-ortholog filtering engine.\n\n\
         USAGE:\n\
           eggnog-mapper-fast build-index --tsv-dir <DIR> --out <INDEX.enmx>\n\
           eggnog-mapper-fast annotate [OPTIONS] --annotate_hits_table <HITS> --index-file <INDEX.enmx> -o <PREFIX>\n\
           eggnog-mapper-fast filter-hits --hits <HITS> -o <OUT> [--seed_ortholog_evalue F] [--seed_ortholog_score F]\n\
           eggnog-mapper-fast [OPTIONS] -o <PREFIX>\n\n\
         CORE OPTIONS:\n\
           -i, --input <FASTA>                Query FASTA for search adapters\n\
           -o, --output <PREFIX>              Output file prefix\n\
           --output_dir <DIR>                 Output directory (default: .)\n\
           -m, --method <METHOD>              diamond | mmseqs | hmmer | no_search (default: no_search)\n\
           --annotate_hits_table <FILE>       Existing seed-ortholog hits TSV (skips search)\n\
           --database <PATH>                  Search database path for qualified external backend\n\
           --index-file <FILE>                Compact binary ENMX annotation index\n\
           --tsv-dir <DIR>                    Raw TSV index dir (prots.tsv, og.tsv, events.tsv)\n\
           --cpu <N>                          Worker threads (default: 1)\n\
           --seed_ortholog_evalue <F>         Max seed-ortholog e-value (default: 0.001)\n\
           --seed_ortholog_score <F>          Min seed-ortholog bit-score (default: 60.0)\n\
           --tax_scope <LEVEL>                Preferred taxonomic scope level\n\
           --target_orthologs <MODE>          one2one | many2one | one2many | many2many | all (default: all)\n\
           --target_taxa <LIST>               Comma-separated allowed tax IDs\n\
           --excluded_taxa <LIST>             Comma-separated excluded tax IDs\n\
           --go_evidence <SPEC>               all | non-electronic | experimental | comma list (default: non-electronic)\n\
           --go_excluded <LIST>               Comma-separated excluded GO evidence codes\n\
           --no_file_comments                 Suppress ## comment headers/footers\n\
           --no_annot                         Write only .emapper.seed_orthologs\n\
           --no_search                        Skip search phase\n\
           --report_orthologs                 Write .emapper.orthologs\n\
           --md5                              Append md5 column placeholder to annotations\n\
           --resume                           Reuse content-addressed cached outputs when key matches\n\
           --override                         Overwrite existing outputs even with --resume\n\
           --cache_dir <DIR>                  Directory for content-addressed annotation cache\n\
           --device <cpu|gpu|auto>            Compute device request (default: cpu; honest CPU fallback)\n\
           --qualify-search-backend           Explicitly allow invoking diamond-fast/mmseqs-fast/hmmer-fast\n\
           --manifest-out <FILE>              Write pinned DB/run manifest JSON\n\
           --version                          Print version and upstream pin\n\
           -h, --help                         Show this help"
    );
}

#[derive(Default)]
struct Cli {
    subcmd: Option<String>,
    input: Option<PathBuf>,
    output: Option<String>,
    output_dir: PathBuf,
    method: Option<String>,
    hits_table: Option<PathBuf>,
    database: Option<PathBuf>,
    index_file: Option<PathBuf>,
    tsv_dir: Option<PathBuf>,
    out_path: Option<PathBuf>,
    cpu: usize,
    seed_evalue: f64,
    seed_score: f64,
    tax_scope: Option<String>,
    target_orthologs: String,
    target_taxa: Option<String>,
    excluded_taxa: Option<String>,
    go_evidence: String,
    go_excluded: Option<String>,
    no_file_comments: bool,
    no_annot: bool,
    no_search: bool,
    report_orthologs: bool,
    md5: bool,
    resume: bool,
    override_out: bool,
    cache_dir: Option<PathBuf>,
    device: String,
    qualify_backend: bool,
    manifest_out: Option<PathBuf>,
}

fn parse_csv_set(spec: &Option<String>) -> Option<HashSet<String>> {
    let raw = spec.as_deref()?.trim();
    if raw.is_empty() {
        return None;
    }
    let set: HashSet<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if set.is_empty() { None } else { Some(set) }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_cli(args: &[String]) -> Result<Option<Cli>, String> {
    if args.is_empty() {
        print_help();
        return Ok(None);
    }

    let mut cli = Cli {
        output_dir: PathBuf::from("."),
        cpu: 1,
        seed_evalue: 0.001,
        seed_score: 60.0,
        target_orthologs: "all".to_string(),
        go_evidence: "non-electronic".to_string(),
        device: "cpu".to_string(),
        ..Default::default()
    };

    let mut i = 0usize;
    if matches!(
        args[0].as_str(),
        "build-index" | "annotate" | "filter-hits"
    ) {
        cli.subcmd = Some(args[0].clone());
        i = 1;
    }

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--version" => {
                println!(
                    "eggnog-mapper-fast {TOOL_VERSION} (upstream eggNOG-mapper {UPSTREAM_VERSION_PIN} commit {UPSTREAM_COMMIT_PIN})"
                );
                return Ok(None);
            }
            "-i" | "--input" => cli.input = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-o" | "--output" => {
                let v = next_val(args, &mut i, a)?;
                cli.output = Some(v.to_string());
                cli.out_path = Some(PathBuf::from(v));
            }
            "--out" => cli.out_path = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--output_dir" => cli.output_dir = PathBuf::from(next_val(args, &mut i, a)?),
            "-m" | "--method" => cli.method = Some(next_val(args, &mut i, a)?.to_string()),
            "--annotate_hits_table" | "--hits" => {
                cli.hits_table = Some(PathBuf::from(next_val(args, &mut i, a)?))
            }
            "--database" => cli.database = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--index-file" => cli.index_file = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--tsv-dir" => cli.tsv_dir = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--cpu" => {
                let v = next_val(args, &mut i, a)?;
                cli.cpu = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --cpu '{v}': {e}"))?
                    .max(1);
            }
            "--seed_ortholog_evalue" => {
                let v = next_val(args, &mut i, a)?;
                cli.seed_evalue = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --seed_ortholog_evalue '{v}': {e}"))?;
            }
            "--seed_ortholog_score" => {
                let v = next_val(args, &mut i, a)?;
                cli.seed_score = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --seed_ortholog_score '{v}': {e}"))?;
            }
            "--tax_scope" => cli.tax_scope = Some(next_val(args, &mut i, a)?.to_string()),
            "--target_orthologs" => cli.target_orthologs = next_val(args, &mut i, a)?.to_string(),
            "--target_taxa" => cli.target_taxa = Some(next_val(args, &mut i, a)?.to_string()),
            "--excluded_taxa" => cli.excluded_taxa = Some(next_val(args, &mut i, a)?.to_string()),
            "--go_evidence" => cli.go_evidence = next_val(args, &mut i, a)?.to_string(),
            "--go_excluded" => cli.go_excluded = Some(next_val(args, &mut i, a)?.to_string()),
            "--no_file_comments" => cli.no_file_comments = true,
            "--no_annot" => cli.no_annot = true,
            "--no_search" => cli.no_search = true,
            "--report_orthologs" => cli.report_orthologs = true,
            "--md5" => cli.md5 = true,
            "--resume" => cli.resume = true,
            "--override" => cli.override_out = true,
            "--dbmem" => {
                // Native index is always loaded in compact memory.
            }
            "--cache_dir" => cli.cache_dir = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--device" => cli.device = next_val(args, &mut i, a)?.to_ascii_lowercase(),
            "--qualify-search-backend" => cli.qualify_backend = true,
            "--manifest-out" => cli.manifest_out = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--excel" => {
                return Err("unsupported mode '--excel'; use stock emapper.py for XLSX output".to_string());
            }
            "--pfam_realign" => {
                let mode = next_val(args, &mut i, a)?;
                if mode != "none" {
                    return Err(format!(
                        "unsupported --pfam_realign '{mode}'; use stock emapper.py for HMMER PFAM realignment"
                    ));
                }
            }
            "--itype" => {
                let it = next_val(args, &mut i, a)?;
                if it != "proteins" {
                    return Err(format!(
                        "unsupported --itype '{it}'; protein inputs only in native engine (use prodigal-fast or stock emapper.py)"
                    ));
                }
            }
            unknown => return Err(format!("unknown argument '{unknown}'")),
        }
        i += 1;
    }

    Ok(Some(cli))
}

fn resolve_device(requested: &str) -> Result<&'static str, String> {
    match requested {
        "cpu" => Ok("cpu"),
        "auto" => {
            eprintln!("[eggnog-mapper-fast] device=auto selected cpu (no native CUDA annotation kernel in this build)");
            Ok("cpu")
        }
        "gpu" => {
            eprintln!("[eggnog-mapper-fast] WARNING: --device gpu requested, but native annotation expansion is CPU-only; falling back to cpu");
            Ok("cpu")
        }
        other => Err(format!(
            "invalid --device '{other}'; expected cpu, gpu, or auto"
        )),
    }
}

struct ManifestInfo<'a> {
    db_version: &'a str,
    index_sha: &'a str,
    input_sha: &'a str,
    params_sha: &'a str,
    device: &'a str,
    queries_scanned: usize,
    rows_annotated: usize,
    load_ms: f64,
    expand_ms: f64,
}

fn write_manifest(path: &Path, info: &ManifestInfo<'_>) -> Result<(), String> {
    let json = format!(
        "{{\n\
         \"tool\": \"eggnog-mapper-fast\",\n\
         \"tool_version\": \"{TOOL_VERSION}\",\n\
         \"upstream_pin\": \"eggnog-mapper {UPSTREAM_VERSION_PIN}\",\n\
         \"upstream_commit\": \"{UPSTREAM_COMMIT_PIN}\",\n\
         \"db_version\": \"{}\",\n\
         \"index_sha256\": \"{}\",\n\
         \"input_sha256\": \"{}\",\n\
         \"params_sha256\": \"{}\",\n\
         \"device_effective\": \"{}\",\n\
         \"queries_scanned\": {},\n\
         \"rows_annotated\": {},\n\
         \"load_ms\": {:.3},\n\
         \"expand_ms\": {:.3}\n\
         }}\n",
        info.db_version,
        info.index_sha,
        info.input_sha,
        info.params_sha,
        info.device,
        info.queries_scanned,
        info.rows_annotated,
        info.load_ms,
        info.expand_ms
    );
    fs::write(path, json).map_err(|e| format!("failed to write manifest {}: {e}", path.display()))
}

fn run(cli: Cli) -> Result<(), String> {
    let device_effective = resolve_device(&cli.device)?;

    if cli.subcmd.as_deref() == Some("build-index") {
        let tsv_dir = cli
            .tsv_dir
            .as_deref()
            .ok_or_else(|| "build-index requires --tsv-dir <DIR>".to_string())?;
        let out_path = cli
            .out_path
            .as_deref()
            .ok_or_else(|| "build-index requires --out <INDEX.enmx>".to_string())?;
        let t0 = Instant::now();
        let idx = AnnotIndex::from_tsv_dir(tsv_dir)?;
        idx.save_enmx(out_path)?;
        eprintln!(
            "[eggnog-mapper-fast] built ENMX index: prots={}, ogs={}, events={}, db_version={}, sha256={}, out={}, elapsed_ms={:.3}",
            idx.prot_count(),
            idx.og_count(),
            idx.event_count(),
            idx.db_version,
            &idx.content_sha256[..16],
            out_path.display(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        return Ok(());
    }

    if cli.subcmd.as_deref() == Some("filter-hits") {
        let hits_path = cli
            .hits_table
            .as_deref()
            .ok_or_else(|| "filter-hits requires --hits <FILE>".to_string())?;
        let out_path = cli
            .out_path
            .as_deref()
            .ok_or_else(|| "filter-hits requires -o/--out <FILE>".to_string())?;
        let (hits, total_rows) =
            parse_and_filter_seed_hits(hits_path, cli.seed_evalue, cli.seed_score)?;
        write_seed_orthologs(
            out_path,
            &hits,
            cli.no_file_comments,
            &format!("eggnog-mapper-fast {TOOL_VERSION} filter-hits"),
        )?;
        eprintln!(
            "[eggnog-mapper-fast] filtered {total_rows} hit rows -> {} best seed orthologs",
            hits.len()
        );
        return Ok(());
    }

    let prefix = cli
        .output
        .as_deref()
        .ok_or_else(|| "missing required -o/--output <PREFIX>".to_string())?;
    fs::create_dir_all(&cli.output_dir)
        .map_err(|e| format!("failed to create output_dir {}: {e}", cli.output_dir.display()))?;

    let seed_out = cli.output_dir.join(format!("{prefix}.emapper.seed_orthologs"));
    let annot_out = cli.output_dir.join(format!("{prefix}.emapper.annotations"));
    let orth_out = cli.output_dir.join(format!("{prefix}.emapper.orthologs"));

    let method = match cli.method.as_deref() {
        Some(m) => SearchMethod::parse(m)?,
        None if cli.hits_table.is_some() || cli.no_search => SearchMethod::NoSearch,
        None => SearchMethod::NoSearch,
    };

    let hits_path = if let Some(ref p) = cli.hits_table {
        p.clone()
    } else if method != SearchMethod::NoSearch && !cli.no_search {
        let input_fasta = cli
            .input
            .as_deref()
            .ok_or_else(|| "search mode requires -i/--input <FASTA>".to_string())?;
        let database = cli
            .database
            .as_deref()
            .ok_or_else(|| "search mode requires --database <PATH>".to_string())?;
        let req = SearchRequest {
            method,
            input_fasta,
            database,
            output_hits: &seed_out,
            cpu: cli.cpu,
            evalue: cli.seed_evalue,
            score: cli.seed_score,
            qualify_backend: cli.qualify_backend,
            device: device_effective,
        };
        run_search_adapter(&req)?;
        seed_out.clone()
    } else {
        return Err(
            "no hits input provided; pass --annotate_hits_table <FILE> or enable a qualified search backend"
                .to_string(),
        );
    };

    let hits_bytes = fs::read(&hits_path)
        .map_err(|e| format!("failed to read hits file {}: {e}", hits_path.display()))?;
    let input_sha = sha256_hex(&hits_bytes);

    let (hits, total_hit_rows) =
        parse_and_filter_seed_hits(&hits_path, cli.seed_evalue, cli.seed_score)?;
    let call_info = format!(
        "eggnog-mapper-fast {TOOL_VERSION} (upstream {UPSTREAM_VERSION_PIN}/{UPSTREAM_COMMIT_PIN}) method={} cpu={} device={device_effective}",
        method.as_str(),
        cli.cpu
    );
    write_seed_orthologs(&seed_out, &hits, cli.no_file_comments, &call_info)?;

    if cli.no_annot {
        eprintln!(
            "[eggnog-mapper-fast] --no_annot set: wrote {} ({total_hit_rows} -> {} hits)",
            seed_out.display(),
            hits.len()
        );
        return Ok(());
    }

    let load_t0 = Instant::now();
    let db = if let Some(ref idx_path) = cli.index_file {
        AnnotIndex::load_enmx(idx_path)?
    } else if let Some(ref tsv_dir) = cli.tsv_dir {
        AnnotIndex::from_tsv_dir(tsv_dir)?
    } else {
        return Err("annotation requires --index-file <INDEX.enmx> or --tsv-dir <DIR>".to_string());
    };
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let target_orthologs = TargetOrthologs::parse(&cli.target_orthologs)?;
    let params_key = format!(
        "ev={}|sc={}|scope={:?}|to={}|tt={:?}|et={:?}|go={}|gx={:?}|md5={}|nc={}",
        cli.seed_evalue,
        cli.seed_score,
        cli.tax_scope,
        target_orthologs.as_str(),
        cli.target_taxa,
        cli.excluded_taxa,
        cli.go_evidence,
        cli.go_excluded,
        cli.md5,
        cli.no_file_comments
    );
    let params_sha = sha256_hex(params_key.as_bytes());
    let cache_key = sha256_hex(
        format!("{TOOL_VERSION}|{}|{input_sha}|{params_sha}", db.content_sha256).as_bytes(),
    );

    if cli.resume && !cli.override_out {
        if let Some(ref cdir) = cli.cache_dir {
            let cached_annot = cdir.join(format!("{cache_key}.annotations"));
            if cached_annot.is_file() {
                fs::copy(&cached_annot, &annot_out).map_err(|e| {
                    format!("failed to copy cached annotations: {e}")
                })?;
                eprintln!(
                    "[eggnog-mapper-fast] cache hit ({}): restored {}",
                    &cache_key[..16],
                    annot_out.display()
                );
                if let Some(ref mp) = cli.manifest_out {
                    write_manifest(
                        mp,
                        &ManifestInfo {
                            db_version: &db.db_version,
                            index_sha: &db.content_sha256,
                            input_sha: &input_sha,
                            params_sha: &params_sha,
                            device: device_effective,
                            queries_scanned: hits.len(),
                            rows_annotated: hits.len(),
                            load_ms,
                            expand_ms: 0.0,
                        },
                    )?;
                }
                return Ok(());
            }
        }
    }

    let params = AnnotParams {
        tax_scope: cli.tax_scope,
        target_orthologs,
        target_taxa: parse_csv_set(&cli.target_taxa),
        excluded_taxa: parse_csv_set(&cli.excluded_taxa),
        target_go_ev: parse_go_evidence(&cli.go_evidence),
        excluded_go_ev: parse_csv_set(&cli.go_excluded).map(|s| {
            s.into_iter().map(|c| c.to_ascii_uppercase()).collect()
        }),
        cpu: cli.cpu,
    };

    let exp_t0 = Instant::now();
    let rows = annotate_hits_parallel(&hits, &db, &params);
    let expand_secs = exp_t0.elapsed().as_secs_f64();
    let expand_ms = expand_secs * 1000.0;

    let written = write_annotations(
        &annot_out,
        &rows,
        cli.no_file_comments,
        &call_info,
        expand_secs,
        cli.md5,
    )?;

    if cli.report_orthologs {
        write_orthologs(&orth_out, &rows, cli.no_file_comments, &call_info)?;
    }

    if let Some(ref cdir) = cli.cache_dir {
        fs::create_dir_all(cdir)
            .map_err(|e| format!("failed to create cache_dir {}: {e}", cdir.display()))?;
        let cached_annot = cdir.join(format!("{cache_key}.annotations"));
        fs::copy(&annot_out, &cached_annot)
            .map_err(|e| format!("failed to populate cache {}: {e}", cached_annot.display()))?;
    }

    if let Some(ref mp) = cli.manifest_out {
        write_manifest(
            mp,
            &ManifestInfo {
                db_version: &db.db_version,
                index_sha: &db.content_sha256,
                input_sha: &input_sha,
                params_sha: &params_sha,
                device: device_effective,
                queries_scanned: hits.len(),
                rows_annotated: written,
                load_ms,
                expand_ms,
            },
        )?;
    }

    eprintln!(
        "[eggnog-mapper-fast] done: device={device_effective}, cpu={}, hits={}/{total_hit_rows}, annotated={written}, load_ms={load_ms:.3}, expand_ms={expand_ms:.3}",
        cli.cpu,
        hits.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_cli(&args) {
        Ok(Some(cli)) => match run(cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(None) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

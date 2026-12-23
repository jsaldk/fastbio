use foldseek_fast::align::align_hits;
use foldseek_fast::cli::{parse_args, usage_main, Command, VERSION};
use foldseek_fast::cluster::{run_clustering, write_cluster_db, write_easy_cluster_outputs};
use foldseek_fast::fsdb::{is_foldseek_db, load_structures, read_foldseek_db, write_foldseek_db};
use foldseek_fast::output::{read_aln_db, write_aln_db, write_m8};
use foldseek_fast::prefilter::run_prefilter;
use foldseek_fast::util::effective_threads;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    match parse_args(&args)? {
        Command::Help(_) => {
            print!("{}", usage_main());
            Ok(())
        }
        Command::Version => {
            println!("foldseek-fast {VERSION}");
            Ok(())
        }
        Command::CreateDb(cfg) => {
            let threads = effective_threads(cfg.threads);
            let db = load_structures(&cfg.inputs, cfg.parse_opts, threads)?;
            write_foldseek_db(&cfg.out_db, &db, cfg.coord_store_mode, cfg.write_lookup)?;
            if cfg.verbosity >= 3 {
                eprintln!("createdb: wrote {} chains to {}", db.n(), cfg.out_db);
            }
            Ok(())
        }
        Command::EasySearch(mut cfg) => {
            let threads = effective_threads(cfg.pref.threads);
            let qdb = load_structures(&cfg.query_inputs, cfg.parse_opts, threads)?;
            let same_path = cfg.query_inputs.len() == 1 && cfg.query_inputs[0] == cfg.target_input;
            let tdb_owned;
            let tdb = if same_path {
                cfg.pref.same_db = true;
                cfg.align.same_db = true;
                &qdb
            } else {
                tdb_owned = load_structures(&[cfg.target_input.clone()], cfg.parse_opts, threads)?;
                &tdb_owned
            };
            let pref = run_prefilter(&qdb, tdb, &cfg.pref)?;
            let alns = align_hits(&qdb, tdb, &pref, &cfg.align)?;
            write_m8(&cfg.out_path, &qdb, tdb, &alns, cfg.format_mode, &cfg.format_cols)?;
            if cfg.verbosity >= 3 {
                let nh: usize = alns.iter().map(|v| v.len()).sum();
                eprintln!(
                    "easy-search: {} queries x {} targets -> {} alignments written to {}",
                    qdb.n(),
                    tdb.n(),
                    nh,
                    cfg.out_path
                );
            }
            let _ = &cfg.tmp_dir;
            Ok(())
        }
        Command::Search(mut cfg) => {
            let qpath = cfg.query_inputs.first().ok_or("missing queryDB")?.clone();
            if !is_foldseek_db(&qpath) {
                return Err(format!("queryDB '{qpath}' is not a valid Foldseek structure DB (missing .dbtype/_ss.dbtype)"));
            }
            if !is_foldseek_db(&cfg.target_input) {
                return Err(format!(
                    "targetDB '{}' is not a valid Foldseek structure DB (missing .dbtype/_ss.dbtype)",
                    cfg.target_input
                ));
            }
            let qdb = read_foldseek_db(&qpath)?;
            let same_path = qpath == cfg.target_input;
            let tdb_owned;
            let tdb = if same_path {
                cfg.pref.same_db = true;
                cfg.align.same_db = true;
                &qdb
            } else {
                tdb_owned = read_foldseek_db(&cfg.target_input)?;
                &tdb_owned
            };
            let pref = run_prefilter(&qdb, tdb, &cfg.pref)?;
            let alns = align_hits(&qdb, tdb, &pref, &cfg.align)?;
            write_aln_db(&cfg.out_path, &qdb, tdb, &alns, cfg.add_backtrace)?;
            if cfg.verbosity >= 3 {
                let nh: usize = alns.iter().map(|v| v.len()).sum();
                eprintln!("search: {} alignments written to {}", nh, cfg.out_path);
            }
            let _ = &cfg.tmp_dir;
            Ok(())
        }
        Command::ConvertAlis(cfg) => {
            let qdb = read_foldseek_db(&cfg.query_db)?;
            let tdb_owned;
            let tdb = if cfg.query_db == cfg.target_db {
                &qdb
            } else {
                tdb_owned = read_foldseek_db(&cfg.target_db)?;
                &tdb_owned
            };
            let need_metrics = cfg.format_cols.iter().any(|c| c.needs_struct_metrics());
            let alns = read_aln_db(&cfg.aln_db, &qdb, tdb, need_metrics)?;
            write_m8(&cfg.out_path, &qdb, tdb, &alns, cfg.format_mode, &cfg.format_cols)?;
            let _ = cfg.threads;
            if cfg.verbosity >= 3 {
                let nh: usize = alns.iter().map(|v| v.len()).sum();
                eprintln!("convertalis: {} rows written to {}", nh, cfg.out_path);
            }
            Ok(())
        }
        Command::EasyCluster(cfg) => {
            let threads = effective_threads(cfg.params.pref.threads);
            let db = load_structures(&cfg.inputs, cfg.parse_opts, threads)?;
            let clusters = run_clustering(&db, &cfg.params)?;
            write_easy_cluster_outputs(&cfg.out_prefix, &db, &clusters)?;
            if cfg.verbosity >= 3 {
                eprintln!(
                    "easy-cluster: {} structures -> {} clusters ({}_cluster.tsv)",
                    db.n(),
                    clusters.len(),
                    cfg.out_prefix
                );
            }
            let _ = &cfg.tmp_dir;
            Ok(())
        }
        Command::Cluster(cfg) => {
            let in_db = cfg.inputs.first().ok_or("missing input DB")?;
            if !is_foldseek_db(in_db) {
                return Err(format!("input '{in_db}' is not a valid Foldseek structure DB"));
            }
            let db = read_foldseek_db(in_db)?;
            let clusters = run_clustering(&db, &cfg.params)?;
            write_cluster_db(&cfg.out_prefix, &db, &clusters)?;
            if cfg.verbosity >= 3 {
                eprintln!("cluster: {} structures -> {} clusters written to {}", db.n(), clusters.len(), cfg.out_prefix);
            }
            let _ = &cfg.tmp_dir;
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("foldseek-fast: error: {e}");
            ExitCode::FAILURE
        }
    }
}

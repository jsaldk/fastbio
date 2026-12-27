use foldseek_fast::align::align_hits;
use foldseek_fast::cli::{parse_args, usage_main, Command, VERSION};
use foldseek_fast::cluster::{run_clustering, write_cluster_db, write_easy_cluster_outputs};
use foldseek_fast::fsdb::{defer_target_ca, load_target_ca, is_foldseek_db, load_structures, load_structures_opts, read_foldseek_db_opts, write_foldseek_db};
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
            let t0 = std::time::Instant::now();
            let threads = effective_threads(cfg.pref.threads);
            let need_ca = cfg.align.need_struct_metrics
                || cfg.align.sort_by_structure_bits
                || cfg.align.tmscore_thr > 0.0
                || cfg.align.lddt_thr > 0.0
                || cfg.align.alignment_type == 1;
            let qdb = load_structures_opts(&cfg.query_inputs, cfg.parse_opts, need_ca, threads)?;
            let t_q = t0.elapsed();
            let same_path = cfg.query_inputs.len() == 1 && cfg.query_inputs[0] == cfg.target_input;
            let defer = need_ca && !same_path && defer_target_ca(&cfg.target_input);
            let mut tdb_owned = if same_path {
                cfg.pref.same_db = true;
                cfg.align.same_db = true;
                None
            } else {
                Some(load_structures_opts(&[cfg.target_input.clone()], cfg.parse_opts, need_ca && !defer, threads)?)
            };
            let t_load = t0.elapsed();
            let pref = run_prefilter(&qdb, tdb_owned.as_ref().unwrap_or(&qdb), &cfg.pref)?;
            let t_pref = t0.elapsed();
            if let Some(target) = tdb_owned.as_mut().filter(|_| defer) {
                let targets = pref.iter().flatten().map(|hit| hit.target as usize);
                load_target_ca(target, &cfg.target_input, targets)?;
            }
            let tdb = tdb_owned.as_ref().unwrap_or(&qdb);
            let t_coords = t0.elapsed();
            let alns = align_hits(&qdb, tdb, &pref, &cfg.align)?;
            let t_aln = t0.elapsed();
            write_m8(&cfg.out_path, &qdb, tdb, &alns, cfg.format_mode, &cfg.format_cols)?;
            let t_end = t0.elapsed();
            if foldseek_fast::util::prof_enabled() {
                let npref: usize = pref.iter().map(|v| v.len()).sum();
                let naln: usize = alns.iter().map(|v| v.len()).sum();
                eprintln!(
                    "[PROF] easy-search total={:.3}s qload={:.3}s tload={:.3}s pref={:.3}s(hits={}) coords={:.3}s aln={:.3}s(hits={}) write={:.3}s",
                    t_end.as_secs_f64(),
                    t_q.as_secs_f64(),
                    (t_load - t_q).as_secs_f64(),
                    (t_pref - t_load).as_secs_f64(),
                    npref,
                    (t_coords - t_pref).as_secs_f64(),
                    (t_aln - t_coords).as_secs_f64(),
                    naln,
                    (t_end - t_aln).as_secs_f64()
                );
            }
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
            let threads = effective_threads(cfg.pref.threads);
            let need_ca = cfg.align.need_struct_metrics
                || cfg.align.sort_by_structure_bits
                || cfg.align.tmscore_thr > 0.0
                || cfg.align.lddt_thr > 0.0
                || cfg.align.alignment_type == 1;
            let qdb = read_foldseek_db_opts(&qpath, need_ca, threads)?;
            let same_path = qpath == cfg.target_input;
            let defer = need_ca && !same_path && defer_target_ca(&cfg.target_input);
            let mut tdb_owned = if same_path {
                cfg.pref.same_db = true;
                cfg.align.same_db = true;
                None
            } else {
                Some(read_foldseek_db_opts(&cfg.target_input, need_ca && !defer, threads)?)
            };
            let pref = run_prefilter(&qdb, tdb_owned.as_ref().unwrap_or(&qdb), &cfg.pref)?;
            if let Some(target) = tdb_owned.as_mut().filter(|_| defer) {
                let targets = pref.iter().flatten().map(|hit| hit.target as usize);
                load_target_ca(target, &cfg.target_input, targets)?;
            }
            let tdb = tdb_owned.as_ref().unwrap_or(&qdb);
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
            let need_metrics = cfg.format_cols.iter().any(|c| c.needs_struct_metrics());
            let threads = effective_threads(cfg.threads);
            let qdb = read_foldseek_db_opts(&cfg.query_db, need_metrics, threads)?;
            let tdb_owned;
            let tdb = if cfg.query_db == cfg.target_db {
                &qdb
            } else {
                tdb_owned = read_foldseek_db_opts(&cfg.target_db, need_metrics, threads)?;
                &tdb_owned
            };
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
            let need_ca = cfg.params.align.tmscore_thr > 0.0
                || cfg.params.align.lddt_thr > 0.0
                || cfg.params.align.alignment_type == 1;
            let db = load_structures_opts(&cfg.inputs, cfg.parse_opts, need_ca, threads)?;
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
            let t0 = std::time::Instant::now();
            let in_db = cfg.inputs.first().ok_or("missing input DB")?;
            if !is_foldseek_db(in_db) {
                return Err(format!("input '{in_db}' is not a valid Foldseek structure DB"));
            }
            let threads = effective_threads(cfg.params.pref.threads);
            let need_ca = cfg.params.align.tmscore_thr > 0.0
                || cfg.params.align.lddt_thr > 0.0
                || cfg.params.align.alignment_type == 1;
            let db = read_foldseek_db_opts(in_db, need_ca, threads)?;
            let t_load = t0.elapsed();
            let clusters = run_clustering(&db, &cfg.params)?;
            let t_clu = t0.elapsed();
            write_cluster_db(&cfg.out_prefix, &db, &clusters)?;
            let t_end = t0.elapsed();
            if foldseek_fast::util::prof_enabled() {
                eprintln!(
                    "[PROF] cluster total={:.3}s load={:.3}s clu={:.3}s write={:.3}s n={} nclu={}",
                    t_end.as_secs_f64(),
                    t_load.as_secs_f64(),
                    (t_clu - t_load).as_secs_f64(),
                    (t_end - t_clu).as_secs_f64(),
                    db.n(),
                    clusters.len()
                );
            }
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

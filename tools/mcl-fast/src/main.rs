use mcl_fast::cli::{
    parse_args, print_help, print_schemes, print_settings, InfoAction,
};
use mcl_fast::cluster::write_clusters;
use mcl_fast::execute_mcl;
use mcl_fast::simd::simd_name;
use std::process;

fn main() {
    let cfg = match parse_args(std::env::args()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[mcl-fast] error: {}", e);
            process::exit(1);
        }
    };

    match cfg.info_action {
        InfoAction::HelpShort => {
            print_help(false);
            return;
        }
        InfoAction::HelpLong => {
            print_help(true);
            return;
        }
        InfoAction::Version => {
            println!("mcl-fast {} (MCL 14-137 compatible)", env!("CARGO_PKG_VERSION"));
            println!("Clean-room implementation of Stijn van Dongen's Markov Cluster Algorithm.");
            println!("Licensed under the GNU General Public License v3.0 or later.");
            return;
        }
        InfoAction::Info => {
            println!("mcl-fast {}", env!("CARGO_PKG_VERSION"));
            println!("simd: {}", simd_name());
            return;
        }
        InfoAction::ShowSchemes => {
            print_schemes();
            return;
        }
        InfoAction::ShowSettings => {
            print_settings(&cfg);
            return;
        }
        InfoAction::ShowOutputName => {
            print!("{}", cfg.resolved_output_path());
            return;
        }
        InfoAction::ShowOutputSuffix => {
            print!("{}", cfg.default_suffix());
            return;
        }
        InfoAction::None => {}
    }

    let result = match execute_mcl(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[mcl-fast] error: {}", e);
            process::exit(1);
        }
    };

    let out_path = cfg.resolved_output_path();
    if cfg.write_limit {
        if let Some(ref lim) = result.limit_matrix {
            if let Err(e) = lim.write_mci(&out_path) {
                eprintln!("[mcl-fast] error writing limit matrix '{}': {}", out_path, e);
                process::exit(1);
            }
        }
    } else if let Err(e) = write_clusters(
        &out_path,
        &result.clusters,
        result.labels.as_deref(),
        result.n_nodes,
    ) {
        eprintln!("[mcl-fast] error writing output '{}': {}", out_path, e);
        process::exit(1);
    }

    if !cfg.quiet {
        eprintln!(
            "[mcl-fast] {} clusters found ({} nodes, {} iterations, chaos={:.2e}, simd={})",
            result.clusters.len(),
            result.n_nodes,
            result.stats.iterations,
            result.stats.final_chaos,
            simd_name()
        );
        eprintln!("[mcl-fast] output is in {}", out_path);
    }
}

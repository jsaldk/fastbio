mod cli;
mod detect;
mod fastq;
mod filter;
mod pipeline;
mod report;
mod simd;
mod stats;
mod trim;

use std::process;
use std::time::Instant;

use cli::{parse_args, print_help, CliAction, FASTP_COMPAT_VERSION, FASTP_FAST_VERSION};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prog = args.first().map(|s| s.as_str()).unwrap_or("fastp-fast");

    let opt = match parse_args(&args) {
        Ok(CliAction::PrintVersion) => {
            println!("fastp {} (fastp-fast {})", FASTP_COMPAT_VERSION, FASTP_FAST_VERSION);
            return;
        }
        Ok(CliAction::PrintHelp) => {
            print_help(prog);
            return;
        }
        Ok(CliAction::Run(opt)) => opt,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            process::exit(1);
        }
    };

    match simd::set_simd_mode(&opt.simd_mode) {
        Ok((active, fell_back)) => {
            if fell_back {
                eprintln!(
                    "WARNING: requested --simd {} not supported on this CPU; using {}",
                    opt.simd_mode, active
                );
            }
        }
        Err(e) => {
            eprintln!("ERROR: {}", e);
            process::exit(1);
        }
    }

    let t0 = Instant::now();
    let (cfg, stats) = match pipeline::run_pipeline(&opt) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            process::exit(1);
        }
    };

    if let Err(e) = report::write_json_report(&opt, &cfg, &stats) {
        eprintln!("ERROR writing JSON report '{}': {}", opt.json_file, e);
        process::exit(1);
    }
    if let Err(e) = report::write_html_report(&opt, &cfg, &stats) {
        eprintln!("ERROR writing HTML report '{}': {}", opt.html_file, e);
        process::exit(1);
    }

    report::print_stderr_summary(&opt, &cfg, &stats, t0.elapsed().as_secs_f64());
}

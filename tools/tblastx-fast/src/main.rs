use std::fs::File;
use std::io::{self, BufWriter};
use std::process::ExitCode;

use tblastx_fast::cli::{parse_args, print_help};
use tblastx_fast::cuda::CudaBackend;
use tblastx_fast::engine::run_search;
use tblastx_fast::output::write_results;
use tblastx_fast::simd;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(1);
        }
    };

    if cfg.show_help {
        print_help();
        return ExitCode::SUCCESS;
    }

    if cfg.show_version {
        println!("tblastx: 2.9.0+ (tblastx-fast {})", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    if cfg.show_info {
        let det = simd::detect_level();
        let act = simd::active_level();
        println!(
            "tblastx-fast {} (NCBI BLAST+ 2.9.0 tblastx drop-in)",
            env!("CARGO_PKG_VERSION")
        );
        println!(
            "CPU SIMD: detected={} active={}",
            simd::level_name(det),
            simd::level_name(act)
        );
        match CudaBackend::try_load(0) {
            Ok(c) => println!(
                "CUDA GPU: available ({}, sm_{}{}, {:.2} GiB, lib={})",
                c.device_name,
                c.cc_major,
                c.cc_minor,
                (c.vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                c.lib_path
            ),
            Err(e) => println!("CUDA GPU: unavailable ({e})"),
        }
        return ExitCode::SUCCESS;
    }

    match run_search(&cfg) {
        Ok((results, mat, db_summary, threshold, window_size)) => {
            let write_res = if cfg.out == "-" {
                let stdout = io::stdout();
                let mut lock = BufWriter::new(stdout.lock());
                write_results(&mut lock, &results, &cfg, &mat, &db_summary, threshold, window_size)
            } else {
                match File::create(&cfg.out) {
                    Ok(f) => {
                        let mut bw = BufWriter::new(f);
                        write_results(&mut bw, &results, &cfg, &mat, &db_summary, threshold, window_size)
                    }
                    Err(e) => Err(format!("Cannot create output file '{}': {e}", cfg.out)),
                }
            };
            if let Err(e) = write_res {
                if e.contains("Broken pipe") || e.contains("os error 32") {
                    return ExitCode::SUCCESS;
                }
                eprintln!("{e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(1)
        }
    }
}

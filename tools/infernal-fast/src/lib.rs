//! `infernal-fast` — clean-room Rust + C SIMD accelerator for Infernal 1.1.2 `cmsearch` & `cmscan`.

pub mod alphabet;
pub mod cli;
pub mod cm_dp;
pub mod cm_model;
pub mod cm_parser;
pub mod fasta;
pub mod ffi;
pub mod gzip;
pub mod hmm_filter;
pub mod hmm_profile;
pub mod output;
pub mod pipeline;

use std::fs::File;
use std::io::{self, BufWriter};

use crate::cli::{help_text, parse_args, RunMode};
use crate::cm_parser::load_cm_file;
use crate::fasta::read_fasta;
use crate::ffi::ComputeDevice;
use crate::output::{write_main_output, write_tblout};
use crate::pipeline::run_pipeline;

pub fn cli_main(forced_mode: Option<RunMode>) -> i32 {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match parse_args(forced_mode, &args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}", e);
            return 2;
        }
    };

    if cfg.show_help {
        print!("{}", help_text(cfg.mode));
        return 0;
    }

    let device = ComputeDevice::detect_cpu();

    if cfg.show_version {
        println!(
            "infernal-fast 0.2.0 (Infernal 1.1.2 compatible; backend: {})",
            device.description()
        );
        return 0;
    }

    if cfg.show_info {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        println!("infernal-fast 0.2.0");
        println!("  algorithm : Infernal 1.1 (Nawrocki & Eddy, Bioinformatics 2013)");
        println!("  license   : BSD-3-Clause");
        println!("  device    : cpu ({})", device.description());
        println!("  ssv_width : {} lanes (u8)", device.ssv_width());
        println!("  f32_width : {} lanes (f32)", device.f32_width());
        println!("  cpu_cores : {}", cores);
        return 0;
    }

    let models = match load_cm_file(&cfg.cm_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "error: failed to load CM file '{}': {}",
                cfg.cm_path.display(),
                e
            );
            return 1;
        }
    };
    if models.is_empty() {
        eprintln!("error: no CM models found in '{}'", cfg.cm_path.display());
        return 1;
    }

    let seqs = match read_fasta(&cfg.seq_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "error: failed to read sequence file '{}': {}",
                cfg.seq_path.display(),
                e
            );
            return 1;
        }
    };

    let results = run_pipeline(&cfg, &models, &seqs, device);

    let main_res = if let Some(ref out_path) = cfg.output_path {
        File::create(out_path).and_then(|f| {
            let mut bw = BufWriter::new(f);
            write_main_output(&mut bw, &cfg, &models, &seqs, &results)
        })
    } else {
        let stdout = io::stdout();
        let mut bw = BufWriter::new(stdout.lock());
        write_main_output(&mut bw, &cfg, &models, &seqs, &results)
    };
    if let Err(e) = main_res {
        eprintln!("error writing output: {}", e);
        return 1;
    }

    if let Some(ref tbl_path) = cfg.tblout_path {
        let tbl_res = File::create(tbl_path).and_then(|f| {
            let mut bw = BufWriter::new(f);
            write_tblout(&mut bw, &cfg, &results)
        });
        if let Err(e) = tbl_res {
            eprintln!("error writing --tblout '{}': {}", tbl_path.display(), e);
            return 1;
        }
    }

    0
}

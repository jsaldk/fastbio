use std::fs::File;
use std::io::{self, Write};
use std::process::ExitCode;

use aragorn_fast::cli::{help_text, parse_args, CliAction};
use aragorn_fast::fasta::SequenceReader;
use aragorn_fast::parallel::run_pipeline;
use aragorn_fast::simd;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match parse_args(&args)? {
        CliAction::Help => {
            print!("{}", help_text());
            return Ok(());
        }
        CliAction::Version => {
            println!(
                "aragorn-fast {} (ARAGORN v1.2.36 compatible, SIMD: {})",
                env!("CARGO_PKG_VERSION"),
                simd::simd_name()
            );
            return Ok(());
        }
        CliAction::Run(cfg) => cfg,
    };

    let mut reader = if cfg.use_stdin {
        SequenceReader::from_stdin().map_err(|e| format!("Failed to read stdin: {e}"))?
    } else {
        let path = cfg
            .input_path
            .as_ref()
            .ok_or_else(|| "No sequence file specified".to_string())?;
        SequenceReader::from_path(path)
            .map_err(|e| format!("Could not open {}: {e}", path.display()))?
    };

    let res: io::Result<()> = if let Some(ref out_path) = cfg.output_path {
        let f = File::create(out_path)
            .map_err(|e| format!("Could not open {}: {e}", out_path.display()))?;
        run_pipeline(&mut reader, f, &cfg)
    } else {
        let stdout = io::stdout();
        let lock = stdout.lock();
        run_pipeline(&mut reader, lock, &cfg)
    };

    if let Err(e) = res {
        if e.kind() == io::ErrorKind::BrokenPipe {
            return Ok(());
        }
        return Err(format!("I/O error: {e}"));
    }

    let _ = io::stdout().flush();
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}

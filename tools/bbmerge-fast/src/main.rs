use bbmerge_fast::cli::{parse_args, usage_text, CliAction};
use bbmerge_fast::pipeline::run_pipeline;
use bbmerge_fast::simd;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args = std::env::args().skip(1);
    let action = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("bbmerge-fast: error: {e}");
            return ExitCode::from(1);
        }
    };

    match action {
        CliAction::PrintHelp => {
            print!("{}", usage_text());
            ExitCode::SUCCESS
        }
        CliAction::PrintVersion => {
            println!("bbmerge-fast {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        CliAction::PrintInfo => {
            println!(
                "bbmerge-fast {} (simd={} level={})",
                env!("CARGO_PKG_VERSION"),
                simd::simd_name(),
                simd::simd_level()
            );
            ExitCode::SUCCESS
        }
        CliAction::Run(cfg) => {
            let t0 = Instant::now();
            match run_pipeline(&cfg) {
                Ok(stats) => {
                    if let Some(ref ih) = cfg.ihist {
                        if let Err(e) = stats.write_ihist(ih, cfg.showhiststats) {
                            eprintln!("bbmerge-fast: error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                    if let Some(ref ada) = cfg.outadapter {
                        if let Err(e) = stats.write_outadapter(ada) {
                            eprintln!("bbmerge-fast: error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                    let elapsed = t0.elapsed().as_secs_f64();
                    let s = stats.summary_metrics();
                    let pct = |v: u64| -> f64 {
                        if stats.pairs > 0 {
                            100.0 * (v as f64) / (stats.pairs as f64)
                        } else {
                            0.0
                        }
                    };
                    eprintln!("bbmerge-fast {} (simd={})", env!("CARGO_PKG_VERSION"), simd::simd_name());
                    eprintln!("Total time:\t{:.3} seconds.", elapsed);
                    eprintln!("Pairs:\t\t{}", stats.pairs);
                    eprintln!("Joined:\t\t{}\t{:.3}%", stats.joined, pct(stats.joined));
                    eprintln!("Ambiguous:\t{}\t{:.3}%", stats.ambiguous, pct(stats.ambiguous));
                    eprintln!("No Solution:\t{}\t{:.3}%", stats.no_solution, pct(stats.no_solution));
                    eprintln!("Too Short:\t{}\t{:.3}%", stats.too_short, pct(stats.too_short));
                    if stats.joined > 0 {
                        eprintln!("Avg Insert:\t{:.1}", s.mean);
                        eprintln!("Standard Deviation:\t{:.1}", s.stdev);
                        eprintln!("Mode:\t\t{}", s.mode);
                        eprintln!("Insert range:\t{} - {}", s.min_ins, s.max_ins);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("bbmerge-fast: error: {e}");
                    ExitCode::from(1)
                }
            }
        }
    }
}

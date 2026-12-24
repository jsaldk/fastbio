use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = match canu_fast::cli::parse_args(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: {e}");
            eprintln!("{}", canu_fast::cli::usage());
            process::exit(2);
        }
    };

    if cfg.show_version {
        println!(
            "canu-fast v0.1.0 (Canu v1.4 compatible clean-room Rust + C11 SIMD + CUDA drop-in)"
        );
        return;
    }
    if cfg.show_help {
        print!("{}", canu_fast::cli::usage());
        return;
    }

    if let Err(e) = canu_fast::pipeline::run_pipeline(&cfg) {
        eprintln!("ERROR: {e}");
        process::exit(1);
    }
}

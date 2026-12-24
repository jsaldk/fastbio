use jackhmmer_fast::*;

fn main() {
    simd::malloc_tune();
    simd::hmmer_fp_init();
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().cloned().unwrap_or_else(|| "jackhmmer-fast".into());
    let base = std::path::Path::new(&argv0)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let (prog, rest, a0) = match base.as_str() {
        "phmmer" | "phmmer-fast" | "phmmer_fast" => ("phmmer", &args[1..], argv0.clone()),
        "jackhmmer" => ("jackhmmer", &args[1..], argv0.clone()),
        _ => match args.get(1).map(|s| s.as_str()) {
            Some("phmmer") => ("phmmer", &args[2..], "phmmer".to_string()),
            Some("jackhmmer") => ("jackhmmer", &args[2..], "jackhmmer".to_string()),
            Some("info") => ("info", &args[2..], argv0.clone()),
            Some("--info") => ("info", &args[2..], argv0.clone()),
            Some("-h" | "--help") => ("jackhmmer", &args[1..], argv0.clone()),
            Some("--version") => ("jackhmmer", &args[1..], argv0.clone()),
            // Default direct invocation of `jackhmmer-fast [options] <seqfile> <seqdb>` acts as `jackhmmer`
            Some(_) => ("jackhmmer", &args[1..], argv0.clone()),
            None => {
                eprintln!(
                    "jackhmmer-fast {}: HMMER 3.4 compatible phmmer/jackhmmer (pure CPU default, optional CUDA)",
                    env!("CARGO_PKG_VERSION")
                );
                eprintln!("usage: jackhmmer-fast <phmmer|jackhmmer|info> [options] <seqfile> <seqdb>");
                eprintln!("       (or invoke via phmmer / jackhmmer wrapper or symlink)");
                std::process::exit(1);
            }
        },
    };

    match prog {
        "phmmer" | "jackhmmer" => cli::run(prog, &a0, rest),
        "info" => {
            let mut a = rest.to_vec();
            a.push("--info".into());
            cli::run("jackhmmer", &a0, &a);
        }
        _ => unreachable!(),
    }
}

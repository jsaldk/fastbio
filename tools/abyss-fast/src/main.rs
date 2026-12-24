fn main() {
    if let Err(e) = abyss_fast::cli::run() {
        eprintln!("abyss-fast: error: {}", e);
        std::process::exit(1);
    }
}

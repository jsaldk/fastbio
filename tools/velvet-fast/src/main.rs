fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(e) = velvet_fast::cli::run(&args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

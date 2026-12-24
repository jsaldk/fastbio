fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match sga_fast::cli::run(&args) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("sga-fast: {}", e);
            std::process::exit(1);
        }
    }
}

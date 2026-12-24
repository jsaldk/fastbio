fn main() {
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(idba_fast::run_cli(&args));
}

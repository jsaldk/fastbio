fn main() {
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(kraken2_fast::run_main(args));
}

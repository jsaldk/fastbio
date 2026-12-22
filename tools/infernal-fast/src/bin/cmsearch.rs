use infernal_fast::cli::RunMode;

fn main() {
    std::process::exit(infernal_fast::cli_main(Some(RunMode::CmSearch)));
}

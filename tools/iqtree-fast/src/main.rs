use iqtree_fast::cli::{parse_args, usage_text, VERSION_STR};
use std::env;
use std::process;

fn main() {
    let args_vec: Vec<String> = env::args().collect();
    let cfg = match parse_args(&args_vec) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            process::exit(1);
        }
    };

    if cfg.show_version {
        println!("{}", VERSION_STR);
        return;
    }
    if cfg.show_help {
        print!("{}", usage_text());
        return;
    }

    if let Err(e) = iqtree_fast::execute(&cfg) {
        eprintln!("ERROR: {}", e);
        process::exit(1);
    }
}

mod cmds;
mod fasta;
mod simd;

use simd::SimdMode;
use std::env;
use std::io::{self, Write};

const MAIN_HELP: &str = "\
Usage: ufasta <cmd> [options] arg...
Where <cmd> is one of: one, sizes, head, tail, rc, n50, stats, extract, format, hsort, sort, dsort, rsort, split.
Options:
  --threads N|auto CPU workers for record-parallel commands (default 1, max 23)\n\
  --version        Display version
  --help           Display this message
";

fn worker_request(value: &str) -> Option<usize> {
    match value {
        "auto" => Some(0),
        _ => value.parse::<usize>().ok().filter(|&n| n > 0).map(|n| n.min(23)),
    }
}

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();

    let mut simd_mode = SimdMode::Auto;
    let mut threads: usize = 1;
    let mut sub_args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    let mut after_dd = false;

    while i < raw_args.len() {
        let a = &raw_args[i];
        if after_dd {
            sub_args.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_dd = true;
            sub_args.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--simd" {
            i += 1;
            let Some(v) = raw_args.get(i) else {
                eprintln!("ufasta-fast: missing value for --simd");
                std::process::exit(1);
            };
            match SimdMode::parse(v) {
                Ok(m) => simd_mode = m,
                Err(e) => {
                    eprintln!("ufasta-fast: {e}");
                    std::process::exit(1);
                }
            }
            i += 1;
            continue;
        }
        if let Some(v) = a.strip_prefix("--simd=") {
            match SimdMode::parse(v) {
                Ok(m) => simd_mode = m,
                Err(e) => {
                    eprintln!("ufasta-fast: {e}");
                    std::process::exit(1);
                }
            }
            i += 1;
            continue;
        }
        if a == "--threads" || a == "-j" {
            i += 1;
            let Some(v) = raw_args.get(i) else {
                eprintln!("ufasta-fast: missing value for {a}");
                std::process::exit(1);
            };
            match worker_request(v) {
                Some(t) => threads = t,
                _ => {
                    eprintln!("ufasta-fast: invalid thread count '{v}'");
                    std::process::exit(1);
                }
            }
            i += 1;
            continue;
        }
        if let Some(v) = a.strip_prefix("--threads=") {
            match worker_request(v) {
                Some(t) => threads = t,
                _ => {
                    eprintln!("ufasta-fast: invalid thread count '{v}'");
                    std::process::exit(1);
                }
            }
            i += 1;
            continue;
        }
        if a == "--device" {
            i += 1;
            let Some(v) = raw_args.get(i) else {
                eprintln!("ufasta-fast: missing value for --device");
                std::process::exit(1);
            };
            if v != "cpu" {
                eprintln!("ufasta-fast: only --device cpu is supported (got '{v}')");
                std::process::exit(1);
            }
            i += 1;
            continue;
        }
        if let Some(v) = a.strip_prefix("--device=") {
            if v != "cpu" {
                eprintln!("ufasta-fast: only --device cpu is supported (got '{v}')");
                std::process::exit(1);
            }
            i += 1;
            continue;
        }
        sub_args.push(a.clone());
        i += 1;
    }

    let _active = simd::init(simd_mode);

    let Some(cmd) = sub_args.first().map(|s| s.as_str()) else {
        let _ = io::stdout().write_all(MAIN_HELP.as_bytes());
        std::process::exit(1);
    };

    let rest = &sub_args[1..];
    let res = match cmd {
        "--help" | "-h" => {
            let _ = io::stdout().write_all(MAIN_HELP.as_bytes());
            Ok(())
        }
        "--version" | "-V" => {
            let _ = io::stdout().write_all(b"ufasta 0.0.3\n");
            Ok(())
        }
        "one" => cmds::cmd_one(rest, threads),
        "sizes" => cmds::cmd_sizes(rest, threads),
        "head" => cmds::cmd_head(rest),
        "tail" => cmds::cmd_tail(rest),
        "rc" => cmds::cmd_rc(rest, threads),
        "n50" | "stats" => cmds::cmd_n50(rest, threads),
        "extract" => cmds::cmd_extract(rest),
        "format" => cmds::cmd_format(rest, threads),
        "hsort" | "sort" => cmds::cmd_sort(rest),
        "dsort" => cmds::cmd_dsort(rest),
        "rsort" => cmds::cmd_rsort(rest),
        "split" => cmds::cmd_split(rest),
        other => {
            eprintln!("Unknown command '{other}'");
            let _ = io::stderr().write_all(MAIN_HELP.as_bytes());
            std::process::exit(1);
        }
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn worker_count_has_a_bounded_auto_sentinel() {
        use super::worker_request;
        assert_eq!(worker_request("auto"), Some(0));
        assert_eq!(worker_request("0"), None);
        assert_eq!(worker_request(""), None);
        assert_eq!(worker_request("-1"), None);
        assert_eq!(worker_request("1"), Some(1));
        assert_eq!(worker_request(&usize::MAX.to_string()), Some(23));
    }
}

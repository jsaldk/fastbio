mod gzip;

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAX_AUTO_THREADS: usize = 24;

struct Cli {
    decompress: bool,
    test: bool,
    stdout: bool,
    keep: bool,
    force: bool,
    bgzf: bool,
    level: u32,
    threads: usize,
    auto_threads: bool,
    block_size: Option<usize>,
    files: Vec<String>,
}

fn cgroup_cpu_limit() -> Option<usize> {
    // cgroup v2: "<quota|max> <period>"
    if let Ok(s) = fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        let mut parts = s.split_whitespace();
        if let (Some(q), Some(p)) = (parts.next(), parts.next()) {
            if q != "max" {
                if let (Ok(quota), Ok(period)) = (q.parse::<u64>(), p.parse::<u64>()) {
                    if quota > 0 && period > 0 {
                        return Some(quota.div_ceil(period).max(1) as usize);
                    }
                }
            }
        }
    }
    // cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    if let (Ok(qs), Ok(ps)) = (
        fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    ) {
        if let (Ok(quota), Ok(period)) = (qs.trim().parse::<i64>(), ps.trim().parse::<i64>()) {
            if quota > 0 && period > 0 {
                return Some(((quota as u64).div_ceil(period as u64)).max(1) as usize);
            }
        }
    }
    None
}

fn available_job_cpus() -> usize {
    let mut cap = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if let Ok(v) = env::var("SLURM_CPUS_PER_TASK") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n > 0 {
                cap = cap.min(n);
            }
        }
    }
    if let Some(cg) = cgroup_cpu_limit() {
        cap = cap.min(cg);
    }
    cap.max(1)
}

fn default_threads() -> usize {
    available_job_cpus().min(MAX_AUTO_THREADS)
}

/// Workload-aware auto thread sizing: small inputs stay 1t; larger inputs scale
/// with independent block count, capped at min(24, job-available CPUs).
/// Explicit manual `-p N` (auto_mode == false) is always honored as requested.
fn effective_threads_for_size(
    requested: usize,
    auto_mode: bool,
    input_len: u64,
    block_size: usize,
) -> usize {
    if !auto_mode {
        return requested.max(1);
    }
    let cap = default_threads();
    if input_len <= 256 * 1024 {
        return 1;
    }
    let bs = block_size.max(1) as u64;
    let blocks = input_len.div_ceil(bs).max(1) as usize;
    blocks.clamp(1, cap)
}

fn print_help() {
    println!(
        "fastgz {VERSION} - parallel RFC 1952 gzip and BGZF compressor/decompressor

Usage: fastgz [OPTIONS] [FILE]...

Options:
  -d, --decompress         Decompress
  -t, --test               Test compressed file integrity
  -c, --stdout             Write on standard output, keep original files
  -k, --keep               Keep (don't delete) input files
  -f, --force              Force overwrite of output file
  -p, --threads N          Number of worker threads (default: auto / 0=auto)
  -1..-9                   Compression level (default: 6)
      --fast               Compress faster (-1)
      --best               Compress better (-9)
      --bgzf               Compress using BGZF (64 KiB blocked gzip with BC header)
  -b, --block-size SIZE    Uncompressed block size (e.g. 1M, 256K, 65280)
  -q, --quiet              Suppress warnings
  -V, --version            Show version information
  -h, --help               Show this help message"
    );
}

fn parse_size(s: &str) -> Result<usize, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty block size".to_string());
    }
    let (num_str, mult) = if let Some(p) = s.strip_suffix(['K', 'k']) {
        (p, 1024usize)
    } else if let Some(p) = s.strip_suffix(['M', 'm']) {
        (p, 1024 * 1024usize)
    } else {
        (s, 1usize)
    };
    let n: usize = num_str
        .parse()
        .map_err(|_| format!("invalid block size '{s}'"))?;
    n.checked_mul(mult)
        .filter(|&v| v > 0)
        .ok_or_else(|| format!("block size out of range '{s}'"))
}

fn parse_args() -> Result<Cli, String> {
    let mut cli = Cli {
        decompress: false,
        test: false,
        stdout: false,
        keep: false,
        force: false,
        bgzf: false,
        level: 6,
        threads: default_threads(),
        auto_threads: true,
        block_size: None,
        files: Vec::new(),
    };

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    let mut end_opts = false;

    while i < args.len() {
        let arg = &args[i];
        if end_opts || arg == "-" || !arg.starts_with('-') {
            cli.files.push(arg.clone());
            i += 1;
            continue;
        }
        match arg.as_str() {
            "--" => end_opts = true,
            "-h" | "--help" => {
                print_help();
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("fastgz {VERSION}");
                process::exit(0);
            }
            "--decompress" => cli.decompress = true,
            "--test" => {
                cli.test = true;
                cli.decompress = true;
            }
            "--stdout" => cli.stdout = true,
            "--keep" => cli.keep = true,
            "--force" => cli.force = true,
            "--bgzf" => cli.bgzf = true,
            "--fast" => cli.level = 1,
            "--best" => cli.level = 9,
            "--quiet" => {}
            "--threads" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --threads".to_string())?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
                cli.threads = if n == 0 { default_threads() } else { n };
                cli.auto_threads = n == 0;
            }
            "--block-size" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --block-size".to_string())?;
                cli.block_size = Some(parse_size(v)?);
            }
            s if s.starts_with("--threads=") => {
                let v = &s["--threads=".len()..];
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
                cli.threads = if n == 0 { default_threads() } else { n };
                cli.auto_threads = n == 0;
            }
            s if s.starts_with("--block-size=") => {
                let v = &s["--block-size=".len()..];
                cli.block_size = Some(parse_size(v)?);
            }
            s if s.starts_with("--") => {
                return Err(format!("unknown option '{s}'"));
            }
            short => {
                let chars: Vec<char> = short[1..].chars().collect();
                let mut j = 0usize;
                while j < chars.len() {
                    match chars[j] {
                        'd' => cli.decompress = true,
                        't' => {
                            cli.test = true;
                            cli.decompress = true;
                        }
                        'c' => cli.stdout = true,
                        'k' => cli.keep = true,
                        'f' => cli.force = true,
                        'q' => {}
                        'h' => {
                            print_help();
                            process::exit(0);
                        }
                        'V' => {
                            println!("fastgz {VERSION}");
                            process::exit(0);
                        }
                        '1'..='9' => {
                            cli.level = (chars[j] as u8 - b'0') as u32;
                        }
                        'p' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            let v = if !rest.is_empty() {
                                rest
                            } else {
                                i += 1;
                                args.get(i)
                                    .ok_or_else(|| "missing value for -p".to_string())?
                                    .clone()
                            };
                            let n: usize = v
                                .parse()
                                .map_err(|_| format!("invalid thread count '{v}'"))?;
                            cli.threads = if n == 0 { default_threads() } else { n };
                            cli.auto_threads = n == 0;
                            break;
                        }
                        'b' => {
                            let rest: String = chars[j + 1..].iter().collect();
                            let v = if !rest.is_empty() {
                                rest
                            } else {
                                i += 1;
                                args.get(i)
                                    .ok_or_else(|| "missing value for -b".to_string())?
                                    .clone()
                            };
                            cli.block_size = Some(parse_size(&v)?);
                            break;
                        }
                        other => return Err(format!("unknown option '-{other}'")),
                    }
                    j += 1;
                }
            }
        }
        i += 1;
    }

    Ok(cli)
}

fn output_path_for_decompress(input: &Path) -> Result<PathBuf, String> {
    let s = input
        .to_str()
        .ok_or_else(|| "non-UTF-8 input path".to_string())?;
    for suffix in &[".gz", ".bgz", ".bgzf", ".z"] {
        if let Some(stem) = s.strip_suffix(suffix) {
            return Ok(PathBuf::from(stem));
        }
    }
    if let Some(stem) = s.strip_suffix(".tgz") {
        return Ok(PathBuf::from(format!("{stem}.tar")));
    }
    Err(format!("{s}: unknown suffix -- ignored"))
}

fn run_single_file(cli: &Cli, path_str: &str) -> io::Result<()> {
    let comp_cfg = gzip::CompressConfig {
        level: cli.level,
        threads: cli.threads,
        block_size: cli.block_size.unwrap_or(if cli.bgzf {
            gzip::BGZF_MAX_BLOCK_SIZE
        } else {
            gzip::DEFAULT_BLOCK_SIZE
        }),
        bgzf: cli.bgzf,
    };
    let dec_cfg = gzip::DecompressConfig {
        threads: cli.threads,
    };

    if path_str == "-" {
        let stdin = io::stdin();
        if cli.test {
            return gzip::decompress_stream_auto(stdin, io::sink(), dec_cfg);
        }
        let stdout = io::stdout();
        let out = stdout.lock();
        return if cli.decompress {
            gzip::decompress_stream_auto(stdin, out, dec_cfg)
        } else {
            gzip::compress_stream(stdin, out, comp_cfg)
        };
    }

    let in_path = Path::new(path_str);
    let mut in_file = File::open(in_path)?;
    let eff_block_size = comp_cfg.block_size;
    let file_len = in_file.metadata().map(|m| m.len()).unwrap_or(0);
    let eff_threads = effective_threads_for_size(
        cli.threads,
        cli.auto_threads,
        file_len,
        if cli.decompress {
            gzip::BGZF_MAX_BLOCK_SIZE
        } else {
            eff_block_size
        },
    );
    let comp_cfg = gzip::CompressConfig {
        threads: eff_threads,
        ..comp_cfg
    };
    let dec_cfg = gzip::DecompressConfig {
        threads: eff_threads,
    };

    if cli.test {
        return gzip::decompress_file(&mut in_file, io::sink(), dec_cfg);
    }

    if cli.stdout {
        let stdout = io::stdout();
        let out = stdout.lock();
        return if cli.decompress {
            gzip::decompress_file(&mut in_file, out, dec_cfg)
        } else {
            gzip::compress_stream(in_file, out, comp_cfg)
        };
    }

    let out_path = if cli.decompress {
        output_path_for_decompress(in_path)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?
    } else {
        PathBuf::from(format!("{path_str}.gz"))
    };

    if out_path.exists() && !cli.force {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{}: already exists; use -f to overwrite", out_path.display()),
        ));
    }

    let mut out_file = File::create(&out_path)?;
    let res = if cli.decompress {
        gzip::decompress_file(&mut in_file, &mut out_file, dec_cfg)
    } else {
        gzip::compress_stream(in_file, &mut out_file, comp_cfg)
    };
    if let Err(e) = res {
        let _ = fs::remove_file(&out_path);
        return Err(e);
    }
    out_file.flush()?;
    drop(out_file);

    if !cli.keep {
        fs::remove_file(in_path)?;
    }
    Ok(())
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("fastgz: {e}");
            process::exit(2);
        }
    };

    let targets: Vec<String> = if cli.files.is_empty() {
        vec!["-".to_string()]
    } else {
        cli.files.clone()
    };

    let mut had_error = false;
    for target in &targets {
        if let Err(e) = run_single_file(&cli, target) {
            eprintln!("fastgz: {target}: {e}");
            had_error = true;
        }
    }
    if had_error {
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt24_auto_thread_sizing_bounds() {
        // Tiny input stays single-threaded in auto mode.
        assert_eq!(effective_threads_for_size(24, true, 0, 1 << 20), 1);
        assert_eq!(effective_threads_for_size(24, true, 64 * 1024, 1 << 20), 1);
        assert_eq!(effective_threads_for_size(24, true, 256 * 1024, 1 << 20), 1);
        // Manual override is always honored.
        assert_eq!(effective_threads_for_size(3, false, 100 << 20, 1 << 20), 3);
        assert_eq!(effective_threads_for_size(1, false, 100 << 20, 1 << 20), 1);
        // default_threads() never exceeds MAX_AUTO_THREADS (24).
        assert!(default_threads() >= 1 && default_threads() <= MAX_AUTO_THREADS);
        // Multi-GB auto never exceeds default_threads().
        let eff = effective_threads_for_size(24, true, 4u64 << 30, 1 << 20);
        assert!(eff >= 1 && eff <= default_threads());
    }
}

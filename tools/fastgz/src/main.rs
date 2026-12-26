mod gzip;

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

struct Cli {
    decompress: bool,
    test: bool,
    stdout: bool,
    keep: bool,
    force: bool,
    bgzf: bool,
    parallel_large: bool,
    rapidgzip: bool,
    level: u32,
    threads: usize,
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
                        return Some((quota / period).max(1) as usize);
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
                return Some((quota / period).max(1) as usize);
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

/// Zero selects automatic sizing. All other values can only lower the budget.
fn thread_budget(requested: usize, available: usize) -> usize {
    let cap = available.clamp(1, gzip::MAX_THREADS);
    if requested == 0 {
        cap
    } else {
        requested.min(cap)
    }
}

/// Scale automatic jobs by useful work, allowing room for the reader and writer.
fn effective_threads_for_size(budget: usize, input_len: u64, block_size: usize) -> usize {
    if input_len <= gzip::TINY_INPUT {
        return 1;
    }
    let blocks = input_len.div_ceil(block_size.max(1) as u64);
    if blocks <= 1 {
        return 1;
    }
    blocks.saturating_add(2).min(budget as u64) as usize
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
  -p, --threads N          Total thread limit including I/O (0=auto, max 24)
  -1..-9                   Compression level (default: 6)
      --fast               Compress faster (-1)
      --best               Compress better (-9)
      --balanced           Level 4, default 1 MiB gzip members
      --parallel-large     Experimental bounded parallel large-member gzip read
      --rapidgzip          Experimental external verified decoder (regular files, -dc or -t)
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
        parallel_large: false,
        rapidgzip: false,
        level: 6,
        threads: 0,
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
            "--balanced" => cli.level = 4,
            "--parallel-large" => cli.parallel_large = true,
            "--rapidgzip" => cli.rapidgzip = true,
            "--quiet" => {}
            "--threads" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --threads".to_string())?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{v}'"))?;
                cli.threads = n;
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
                cli.threads = n;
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
                            cli.threads = n;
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

    if (cli.parallel_large || cli.rapidgzip) && !cli.decompress {
        return Err("decoder options require -d or -t".to_string());
    }
    if cli.parallel_large && cli.rapidgzip {
        return Err("choose one decoder option".to_string());
    }
    if cli.rapidgzip && !(cli.stdout || cli.test) {
        return Err("--rapidgzip requires -dc or -t (no automatic file replacement)".to_string());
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

fn decode_file<W: Write>(
    file: &mut File,
    writer: W,
    cfg: gzip::DecompressConfig,
    parallel_large: bool,
) -> io::Result<()> {
    if parallel_large {
        gzip::decompress_file_large_members(file, writer, cfg)
    } else {
        gzip::decompress_file(file, writer, cfg)
    }
}

/// Optional comparison/acceleration backend: the upstream executable must be
/// installed explicitly. It is never invoked by default. The conservative
/// worker request leaves room for the caller and upstream helper threads.
/// Actual aggregate thread peaks require qualification for the installed build.
fn run_rapidgzip(cli: &Cli, path_str: &str, budget: usize) -> io::Result<()> {
    if path_str == "-" {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "--rapidgzip requires a regular seekable input file"));
    }
    let input = File::open(path_str)?;
    if !input.metadata()?.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "--rapidgzip requires a regular seekable input file"));
    }
    if budget < 6 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "--rapidgzip requires a thread budget of at least 6; use the native decoder otherwise"));
    }
    // Reserve room for two possible worker pools and control/I/O helpers.
    let requested = (budget - 4) / 2;
    let stdout = if cli.test {
        process::Stdio::null()
    } else {
        process::Stdio::inherit()
    };
    let status = process::Command::new("rapidgzip")
        .args(["-d", "-c", "-f", "--verify", "-P"])
        .arg(requested.to_string())
        .stdin(process::Stdio::from(input))
        .stdout(stdout)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(format!("rapidgzip failed ({status})")))
    }
}

fn run_single_file(cli: &Cli, path_str: &str) -> io::Result<()> {
    let budget = thread_budget(cli.threads, available_job_cpus());
    if cli.rapidgzip {
        return run_rapidgzip(cli, path_str, budget);
    }
    let auto = cli.threads == 0;
    let block_size = if cli.bgzf {
        cli.block_size
            .unwrap_or(gzip::BGZF_MAX_BLOCK_SIZE)
            .clamp(1, gzip::BGZF_MAX_BLOCK_SIZE)
    } else {
        cli.block_size.unwrap_or(gzip::DEFAULT_BLOCK_SIZE).max(1024)
    };
    let mut comp_cfg = gzip::CompressConfig {
        level: cli.level,
        threads: budget,
        block_size,
        bgzf: cli.bgzf,
    };
    let mut dec_cfg = gzip::DecompressConfig { threads: budget };

    if path_str == "-" {
        if cli.parallel_large {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "--parallel-large requires a regular seekable input file"));
        }
        let stdin = io::stdin();
        if cli.test {
            return gzip::decompress_pipe(stdin, io::sink(), dec_cfg, auto);
        }
        let stdout = io::stdout();
        let out = stdout.lock();
        if cli.decompress {
            return gzip::decompress_pipe(stdin, out, dec_cfg, auto);
        }
        return gzip::compress_pipe(stdin, out, comp_cfg, auto);
    }

    let in_path = Path::new(path_str);
    let mut in_file = File::open(in_path)?;
    let meta = in_file.metadata()?;
    if auto && meta.is_file() {
        let len = meta.len();
        if cli.decompress {
            dec_cfg.threads = effective_threads_for_size(budget, len, gzip::BGZF_MAX_BLOCK_SIZE);
        } else {
            comp_cfg.threads = effective_threads_for_size(budget, len, block_size);
        }
    }

    if cli.parallel_large && !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "--parallel-large requires a regular seekable input file"));
    }
    if cli.test {
        return decode_file(&mut in_file, io::sink(), dec_cfg, cli.parallel_large);
    }

    if cli.stdout {
        let stdout = io::stdout();
        let out = stdout.lock();
        return if cli.decompress {
            decode_file(&mut in_file, out, dec_cfg, cli.parallel_large)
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
        decode_file(&mut in_file, &mut out_file, dec_cfg, cli.parallel_large)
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
    fn mt24_budget_includes_manual_overrides() {
        for available in [0, 1, 2, 4, 6, 16, 24, 128] {
            for request in [0, 1, 2, 3, 4, 16, 24, 64, usize::MAX] {
                let cap = available.clamp(1, 24);
                let actual = thread_budget(request, available);
                assert_eq!(actual, if request == 0 { cap } else { request.min(cap) });
            }
        }
    }

    #[test]
    fn mt24_auto_thread_sizing_bounds() {
        for size in [0, 64 * 1024, 256 * 1024, 256 * 1024 + 1, 1 << 20] {
            assert_eq!(effective_threads_for_size(24, size, 1 << 20), 1);
        }
        assert_eq!(effective_threads_for_size(24, 256 * 1024, 1024), 1);
        assert_eq!(effective_threads_for_size(24, 2 << 20, 1 << 20), 4);
        assert_eq!(effective_threads_for_size(6, 4u64 << 30, 1 << 20), 6);
        assert_eq!(effective_threads_for_size(24, u64::MAX, 1), 24);
    }
}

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
    level: u32,
    threads: usize,
    block_size: Option<usize>,
    files: Vec<String>,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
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
            return gzip::decompress_stream_single(stdin.lock(), io::sink());
        }
        let stdout = io::stdout();
        let out = stdout.lock();
        return if cli.decompress {
            gzip::decompress_stream_single(stdin.lock(), out)
        } else {
            gzip::compress_stream(stdin, out, comp_cfg)
        };
    }

    let in_path = Path::new(path_str);
    let mut in_file = File::open(in_path)?;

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

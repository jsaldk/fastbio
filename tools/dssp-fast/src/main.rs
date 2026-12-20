//! `mkdssp` drop-in CLI (DSSP 2.0.4 option syntax) with batch, device,
//! thread and output-format extensions.

use dssp_fast::driver::{self, Device, Format, Opts};
use dssp_fast::simd::Kernel;
use std::path::PathBuf;
use std::process::exit;

fn usage() -> String {
    format!(
        "DSSP {v} options:\n\
  -h [ --help ]            Display help message\n\
  -i [ --input ] arg       Input file (PDB or mmCIF, optionally .gz), or a\n\
                           directory / .list|.lst|.txt file for batch mode\n\
  -o [ --output ] arg      Output file (batch mode: output directory)\n\
  -v [ --verbose ]         Verbose output\n\
  --version                Print version\n\
  -d [ --debug ] arg       Debug level (for even more verbose output)\n\
  --output-format arg      dssp (default) | mmcif\n\
  --device arg             auto (default) | cuda | cpu\n\
  --threads arg            worker threads (default: all available CPUs)\n\
  --info                   Print build, CPU and GPU information\n\
\n\
Examples: \n\
\n\
To calculate the secondary structure for the file 1crn.pdb and\n\
write the result to a file called 1crn.dssp, you type:\n\
\n\
  dssp.exe -i 1crn.pdb -o 1crn.dssp\n\
\n\
Batch mode (one output file per input, <name>.dssp):\n\
\n\
  mkdssp-fast -i structures/ -o dssp_out/ --threads 16\n",
        v = dssp_fast::VERSION
    )
}

fn fail(msg: &str) -> ! {
    eprintln!("DSSP could not be created due to an error:\n{msg}");
    exit(1)
}

struct Cli {
    input: Option<String>,
    output: Option<String>,
    help: bool,
    version: bool,
    info: bool,
    verbose: i32,
    format: Format,
    device: Device,
    threads: Option<usize>,
}

fn parse_args() -> Cli {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut c = Cli {
        input: None,
        output: None,
        help: false,
        version: false,
        info: false,
        verbose: 0,
        format: Format::Dssp,
        device: Device::Auto,
        threads: None,
    };
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    let takes = |name: &str| matches!(name, "input" | "output" | "debug" | "output-format" | "device" | "threads");
    while i < args.len() {
        let a = &args[i];
        let (name, inline): (String, Option<String>) = if let Some(rest) = a.strip_prefix("--") {
            match rest.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (rest.to_string(), None),
            }
        } else if a.len() >= 2 && a.starts_with('-') && a != "-" {
            let short = &a[1..2];
            let long = match short {
                "h" => "help",
                "i" => "input",
                "o" => "output",
                "v" => "verbose",
                "d" => "debug",
                "t" => "threads",
                _ => {
                    eprintln!("unrecognised option '{a}'");
                    exit(1)
                }
            };
            let rest = &a[2..];
            (long.to_string(), if rest.is_empty() { None } else { Some(rest.to_string()) })
        } else {
            positional.push(a.clone());
            i += 1;
            continue;
        };
        let value = if takes(&name) {
            match inline {
                Some(v) => Some(v),
                None => {
                    i += 1;
                    match args.get(i) {
                        Some(v) => Some(v.clone()),
                        None => {
                            eprintln!("the required argument for option '--{name}' is missing");
                            exit(1)
                        }
                    }
                }
            }
        } else {
            None
        };
        match name.as_str() {
            "help" => c.help = true,
            "version" => c.version = true,
            "info" => c.info = true,
            "verbose" => c.verbose = c.verbose.max(1),
            "input" => c.input = value,
            "output" => c.output = value,
            "debug" => c.verbose = value.unwrap().parse().unwrap_or(1),
            "output-format" => {
                c.format = match value.unwrap().as_str() {
                    "dssp" => Format::Dssp,
                    "mmcif" | "cif" => Format::Mmcif,
                    v => {
                        eprintln!("invalid output format '{v}' (dssp|mmcif)");
                        exit(1)
                    }
                }
            }
            "device" => {
                c.device = match value.unwrap().as_str() {
                    "auto" => Device::Auto,
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    v => {
                        eprintln!("invalid device '{v}' (auto|cuda|cpu)");
                        exit(1)
                    }
                }
            }
            "threads" => {
                c.threads = match value.unwrap().parse::<usize>() {
                    Ok(n) if n > 0 => Some(n),
                    _ => {
                        eprintln!("invalid thread count");
                        exit(1)
                    }
                }
            }
            _ => {
                eprintln!("unrecognised option '--{name}'");
                exit(1)
            }
        }
        i += 1;
    }
    // positional: input, output (program_options: p.add("input",1); p.add("output",2))
    let mut pos = positional.into_iter();
    if c.input.is_none() {
        c.input = pos.next();
    }
    if c.output.is_none() {
        c.output = pos.next();
    }
    if pos.next().is_some() {
        eprintln!("too many positional options have been specified on the command line");
        exit(1);
    }
    c
}

fn main() {
    let cli = parse_args();
    if cli.version {
        println!("mkdssp version {}", dssp_fast::VERSION);
        exit(0);
    }
    let kern = Kernel::detect();
    let threads = cli.threads.unwrap_or_else(driver::default_threads);
    if cli.info {
        println!("dssp-fast {} (DSSP {} compatible)", dssp_fast::FAST_VERSION, dssp_fast::VERSION);
        println!("cpu_kernel: {}", kern.name());
        println!("threads: {}", threads);
        println!("{}", dssp_fast::gpu::info());
        exit(0);
    }
    if cli.help || cli.input.is_none() {
        eprintln!("{}", usage());
        exit(1);
    }
    let opts = Opts { threads, device: cli.device, format: cli.format, verbose: cli.verbose };
    let input = PathBuf::from(cli.input.unwrap());

    match driver::batch_inputs(&input) {
        Err(e) => fail(&e.0),
        Ok(Some(files)) => {
            let outdir = PathBuf::from(cli.output.unwrap_or_else(|| ".".into()));
            if std::fs::create_dir_all(&outdir).is_err() {
                fail("could not create output directory");
            }
            let t0 = std::time::Instant::now();
            let rep = driver::run_batch(&files, &outdir, &opts, kern);
            driver::prof::report();
            for (f, e) in &rep.failed {
                eprintln!("{}: {}", f.display(), e);
            }
            if opts.verbose > 0 || !rep.failed.is_empty() {
                eprintln!(
                    "dssp-fast: {} ok, {} failed, {:.3}s, device {}",
                    rep.ok,
                    rep.failed.len(),
                    t0.elapsed().as_secs_f64(),
                    rep.device
                );
            }
            exit(if rep.failed.is_empty() { 0 } else { 2 });
        }
        Ok(None) => {
            let r = (|| -> dssp_fast::util::Result<()> {
                let data = driver::load(&input)?;
                let p = driver::parse(&data, &input)?;
                let (p, a) = driver::compute_single(p, &opts, kern)?;
                let date = dssp_fast::output::local_date();
                let out = driver::render(&p, &a, opts.format, &date, &driver::entry_name(&input))?;
                match &cli.output {
                    Some(o) => driver::write_out(std::path::Path::new(o), &out),
                    None => {
                        use std::io::Write;
                        let so = std::io::stdout();
                        let mut l = so.lock();
                        l.write_all(&out).map_err(|e| dssp_fast::util::DsspError(e.to_string()))
                    }
                }
            })();
            if let Err(e) = r {
                fail(&e.0);
            }
        }
    }
}

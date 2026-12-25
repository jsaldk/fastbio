//! tmalign-fast: drop-in native TM-align.
//!
//! Single pair:  tmalign-fast A.pdb B.pdb [-a T] [-L n] [-d d0] [-m f] [-o f] [-i f|-I f]
//! Batch:        -dir DIR list | -dir1 DIR list1 B | A -dir2 DIR list2 | -dir1 .. -dir2 ..
//! Extensions:   -outfmt 0|1|2, -fast, -suffix S, -chain1 C, -chain2 C,
//!               --device auto|cuda|cpu, --threads N, --info

mod align;
mod ffi;
mod fortfmt;
mod gpu;
mod output;
mod structure;
mod superpose;

use align::PairResult;
use ffi::{TmfOpts, Workspace};
use output::ReportOpts;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use structure::Chain;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

struct Cli {
    pos: Vec<String>,
    outname: Option<String>,
    ave: bool,
    fix: Option<i32>,
    d0_fix: Option<f32>,
    aln_seed: Option<String>,
    aln_stick: Option<String>,
    matrix: Option<String>,
    fast: bool,
    outfmt: i32,
    dir: Option<String>,
    dir1: Option<String>,
    dir2: Option<String>,
    suffix: String,
    chain1: Option<String>,
    chain2: Option<String>,
    device: Device,
    threads: usize,
    info: bool,
}

fn die(msg: &str) -> ! {
    eprintln!("{}", msg);
    std::process::exit(1);
}

fn parse_device(s: &str) -> Device {
    match s {
        "auto" => Device::Auto,
        "cuda" | "gpu" => Device::Cuda,
        "cpu" => Device::Cpu,
        _ => die(&format!("ERROR! --device must be auto, cuda or cpu (got '{}')", s)),
    }
}

fn parse_cli(args: &[String]) -> Cli {
    let mut c = Cli {
        pos: Vec::new(),
        outname: None,
        ave: false,
        fix: None,
        d0_fix: None,
        aln_seed: None,
        aln_stick: None,
        matrix: None,
        fast: false,
        outfmt: 0,
        dir: None,
        dir1: None,
        dir2: None,
        suffix: String::new(),
        chain1: None,
        chain2: None,
        device: Device::Auto,
        threads: 0,
        info: false,
    };
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        args.get(*i).cloned().unwrap_or_default()
    };
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-o" => c.outname = Some(next(&mut i)),
            // the reference consumes (and ignores) the word after -a
            "-a" => {
                c.ave = true;
                i += 1;
            }
            "-L" => c.fix = Some(structure::ld_int(next(&mut i).as_bytes())),
            "-d" => c.d0_fix = Some(structure::ld_real(next(&mut i).as_bytes())),
            "-i" => c.aln_seed = Some(next(&mut i)),
            "-I" => c.aln_stick = Some(next(&mut i)),
            "-m" => c.matrix = Some(next(&mut i)),
            "-fast" => c.fast = true,
            "-outfmt" => c.outfmt = structure::ld_int(next(&mut i).as_bytes()),
            "-dir" => c.dir = Some(next(&mut i)),
            "-dir1" => c.dir1 = Some(next(&mut i)),
            "-dir2" => c.dir2 = Some(next(&mut i)),
            "-suffix" => c.suffix = next(&mut i),
            "-chain1" => c.chain1 = Some(next(&mut i)),
            "-chain2" => c.chain2 = Some(next(&mut i)),
            "--device" | "-device" => c.device = parse_device(&next(&mut i)),
            "--threads" | "-threads" | "-t" => {
                c.threads = next(&mut i).trim().parse().unwrap_or_else(|_| die("ERROR! --threads needs a positive integer"))
            }
            "--info" | "-info" => c.info = true,
            _ => {
                if let Some(v) = a.strip_prefix("--device=") {
                    c.device = parse_device(v);
                } else if let Some(v) = a.strip_prefix("--threads=") {
                    c.threads = v.trim().parse().unwrap_or_else(|_| die("ERROR! --threads needs a positive integer"));
                } else {
                    c.pos.push(a.to_string());
                }
            }
        }
        i += 1;
    }
    c
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn engine_opts(c: &Cli) -> TmfOpts {
    TmfOpts {
        stick: c.aln_stick.is_some() as i32,
        seed: c.aln_seed.is_some() as i32,
        fast: c.fast as i32,
        need_rot: (c.matrix.is_some() || c.outname.is_some()) as i32,
        ave: c.ave as i32,
        fix: c.fix.is_some() as i32,
        l_fix: c.fix.unwrap_or(0),
        dfix: c.d0_fix.is_some() as i32,
        d0_fix: c.d0_fix.unwrap_or(0.0),
        ninit_skip: 0,
    }
}

fn report_opts(c: &Cli) -> ReportOpts {
    ReportOpts {
        ave: c.ave,
        fix: c.fix,
        d0_fix: c.d0_fix,
        user_aln: c.aln_seed.is_some() || c.aln_stick.is_some(),
        need_rot: c.matrix.is_some() || c.outname.is_some(),
    }
}

#[allow(clippy::too_many_arguments)]
fn render(out: &mut String, fmt: i32, n1: &str, n2: &str, a: &Chain, b: &Chain, r: &PairResult, ro: &ReportOpts) {
    match fmt {
        1 => output::report_outfmt1(out, n1, n2, a, b, r, ro),
        2 => output::report_outfmt2(out, n1, n2, a, b, r),
        _ => output::report_fortran(out, n1, n2, a, b, r, ro),
    }
}

fn print_info(c: &Cli) {
    let threads = if c.threads > 0 { c.threads } else { default_threads() };
    println!("tmalign-fast {}", env!("CARGO_PKG_VERSION"));
    println!("engine      : TM-align (Fortran reference 20190822) port, bit-exact single/double precision");
    println!("cpu simd    : {}", ffi::simd_name());
    println!("threads     : {}", threads);
    match gpu::probe() {
        Ok(desc) => println!("gpu         : {}", desc),
        Err(e) => println!("gpu         : unavailable ({})", e),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let first = args.first().map(|s| s.as_str()).unwrap_or("");
    if first.trim().is_empty() || first == "?" || first == "-h" {
        print!("{}", output::HELP);
        return;
    }
    if first == "-v" {
        print!("{}", output::VERSION_LINE);
        return;
    }
    let cli = parse_cli(&args);
    if cli.info {
        print_info(&cli);
        return;
    }
    if cli.dir.is_some() || cli.dir1.is_some() || cli.dir2.is_some() {
        run_batch(&cli);
    } else {
        run_single(&cli);
    }
}

fn read_or_die(path: &str, sel: Option<&str>) -> Chain {
    match structure::read_chain(path, sel) {
        Ok(c) => c,
        Err(e) => die(&e),
    }
}

fn run_single(cli: &Cli) {
    if cli.pos.len() < 2 {
        die("ERROR! Please provide two structures");
    }
    let (p1, p2) = (cli.pos[0].as_str(), cli.pos[1].as_str());
    let a = read_or_die(p1, cli.chain1.as_deref());
    let b = read_or_die(p2, cli.chain2.as_deref());
    let mut pre = String::new();
    let ua = match cli.aln_stick.as_ref().or(cli.aln_seed.as_ref()) {
        Some(f) => match structure::read_user_alignment(f) {
            Ok((s1, s2)) => {
                if s1.len() != s2.len() {
                    pre.push_str(" Warning: FASTA format may be wrong, the length in alignment should be equal. But we run it anyway\n");
                }
                Some((s1, s2))
            }
            Err(e) => {
                println!("{}", e);
                std::process::exit(0);
            }
        },
        None => None,
    };
    let opts = engine_opts(cli);
    let ro = report_opts(cli);
    let ws = Workspace::new();
    let r = align::align(&ws, &a, &b, &opts, ua.as_ref());
    let mut out = pre;
    if cli.outfmt == 2 {
        out.push_str(output::OUTFMT2_HEADER);
    }
    render(&mut out, cli.outfmt, p1, p2, &a, &b, &r, &ro);
    let stdout = std::io::stdout();
    let mut lk = stdout.lock();
    let _ = lk.write_all(out.as_bytes());
    let _ = lk.flush();
    if let Some(m) = &cli.matrix {
        if let Err(e) = std::fs::write(m, output::matrix_text(&r)) {
            die(&format!("cannot write {}: {}", m, e));
        }
    }
    if let Some(o) = &cli.outname {
        let d0_out = cli.d0_fix.unwrap_or(5.0);
        if let Err(e) = superpose::write_superposition(
            o,
            [p1, p2],
            [a.iform, b.iform],
            [&a, &b],
            &r,
            r.rmsd,
            r.tm2,
            align::seq_id(&r),
            d0_out,
        ) {
            die(&e);
        }
    }
}

fn read_list(list: &str, dir: &str, suffix: &str) -> Vec<(String, String)> {
    let data = std::fs::read_to_string(list).unwrap_or_else(|e| die(&format!("Can not open file: {} ({})", list, e)));
    data.lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let name = format!("{}{}", l.trim(), suffix);
            (format!("{}{}", dir, name), name)
        })
        .collect()
}

/// A batch: unique structures plus the ordered list of pairs to align.
pub struct Batch {
    pub chains: Vec<Option<Arc<Chain>>>,
    pub names: Vec<String>,
    pub pairs: Vec<(u32, u32)>,
}

fn load_structures(paths: &[(String, String, Option<String>)], threads: usize) -> Vec<Option<Arc<Chain>>> {
    let n = paths.len();
    let next = AtomicUsize::new(0);
    let nt = threads.min(n.max(1));
    let mut per_thread: Vec<Vec<(usize, Option<Arc<Chain>>)>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..nt)
            .map(|_| {
                let next = &next;
                s.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n {
                            break;
                        }
                        let (path, _name, sel) = &paths[k];
                        match structure::read_chain(path, sel.as_deref()) {
                            Ok(c) if c.n >= 5 => local.push((k, Some(Arc::new(c)))),
                            Ok(_) => eprintln!("Warning! Sequence is too short (<5 residues): {}", path),
                            Err(e) => eprintln!("Warning! Cannot parse file: {} ({})", path, e),
                        }
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            per_thread.push(h.join().unwrap());
        }
    });
    let mut slots: Vec<Option<Arc<Chain>>> = vec![None; n];
    for local in per_thread {
        for (k, v) in local {
            slots[k] = v;
        }
    }
    slots
}

fn build_batch(cli: &Cli, threads: usize) -> Batch {
    if cli.matrix.is_some() || cli.outname.is_some() {
        die("-m or -o cannot be set with -dir, -dir1 or -dir2");
    }
    if cli.aln_seed.is_some() || cli.aln_stick.is_some() {
        die("-i or -I cannot be set with -dir, -dir1 or -dir2");
    }
    let mut entries: Vec<(String, String, Option<String>)> = Vec::new();
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    if let Some(d) = &cli.dir {
        if cli.dir1.is_some() || cli.dir2.is_some() {
            die("-dir cannot be set with -dir1 or -dir2");
        }
        let list = cli.pos.first().unwrap_or_else(|| die("ERROR! -dir needs a chain list"));
        for (p, n) in read_list(list, d, &cli.suffix) {
            entries.push((p, n, cli.chain1.clone()));
        }
        let n = entries.len() as u32;
        for i in 0..n {
            for j in (i + 1)..n {
                pairs.push((i, j));
            }
        }
    } else {
        let mut k = 0;
        let first: Vec<(String, String)> = match &cli.dir1 {
            Some(d) => {
                let l = cli.pos.get(k).unwrap_or_else(|| die("ERROR! -dir1 needs a chain list"));
                k += 1;
                read_list(l, d, &cli.suffix)
            }
            None => {
                let p = cli.pos.get(k).unwrap_or_else(|| die("Please provide input structures")).clone();
                k += 1;
                vec![(p.clone(), p)]
            }
        };
        let second: Vec<(String, String)> = match &cli.dir2 {
            Some(d) => {
                let l = cli.pos.get(k).unwrap_or_else(|| die("ERROR! -dir2 needs a chain list"));
                read_list(l, d, &cli.suffix)
            }
            None => {
                let p = cli.pos.get(k).unwrap_or_else(|| die("Please provide structure B")).clone();
                vec![(p.clone(), p)]
            }
        };
        let n1 = first.len() as u32;
        for (p, n) in first {
            entries.push((p, n, cli.chain1.clone()));
        }
        for (p, n) in second {
            entries.push((p, n, cli.chain2.clone()));
        }
        let n2 = entries.len() as u32 - n1;
        for i in 0..n1 {
            for j in 0..n2 {
                pairs.push((i, n1 + j));
            }
        }
    }
    let chains = load_structures(&entries, threads);
    let names = entries.into_iter().map(|e| e.1).collect();
    Batch { chains, names, pairs }
}

const CHUNK: usize = 4096;
const GPU_CHUNK: usize = 1 << 16;

fn run_batch(cli: &Cli) {
    let threads = if cli.threads > 0 { cli.threads } else { default_threads() };
    let verbose = std::env::var_os("TMALIGN_FAST_GPU_VERBOSE").is_some();
    let t0 = std::time::Instant::now();
    let batch = build_batch(cli, threads);
    if verbose {
        eprintln!("tmalign-fast: loaded {} structures in {:.3} s", batch.chains.len(), t0.elapsed().as_secs_f64());
    }
    let opts = engine_opts(cli);
    let ro = report_opts(cli);
    let mut gpu_engine = match cli.device {
        Device::Cpu => None,
        Device::Cuda => match gpu::Engine::open() {
            Ok(e) => Some(e),
            Err(e) => die(&format!("ERROR! --device cuda requested but no usable GPU: {}", e)),
        },
        Device::Auto => {
            if batch.pairs.len() >= gpu::AUTO_MIN_PAIRS {
                gpu::Engine::open().ok()
            } else {
                None
            }
        }
    };
    if verbose {
        eprintln!("tmalign-fast: engine ready at {:.3} s ({})", t0.elapsed().as_secs_f64(), if gpu_engine.is_some() { "gpu" } else { "cpu" });
    }
    let stdout = std::io::stdout();
    let mut lk = std::io::BufWriter::with_capacity(1 << 20, stdout.lock());
    if cli.outfmt == 2 {
        let _ = lk.write_all(output::OUTFMT2_HEADER.as_bytes());
    }
    let pairs: Vec<(u32, u32)> = batch
        .pairs
        .iter()
        .cloned()
        .filter(|&(i, j)| batch.chains[i as usize].is_some() && batch.chains[j as usize].is_some())
        .collect();
    let mut workspaces: Vec<std::sync::Mutex<Workspace>> = (0..threads).map(|_| std::sync::Mutex::new(Workspace::new())).collect();
    let chunk_len = if gpu_engine.is_some() { GPU_CHUNK } else { CHUNK };
    for chunk in pairs.chunks(chunk_len) {
        let mut results: Option<Vec<Option<PairResult>>> = None;
        if let Some(g) = gpu_engine.as_mut() {
            match g.align_chunk(&batch, chunk, &opts) {
                Ok(v) => results = Some(v.into_iter().map(Some).collect()),
                Err(e) => {
                    if cli.device == Device::Cuda {
                        die(&format!("ERROR! GPU alignment failed: {}", e));
                    }
                    eprintln!("Warning! GPU alignment failed ({}); continuing on the CPU", e);
                    gpu_engine = None;
                }
            }
        }
        let results = match results {
            Some(r) => r,
            None => cpu_align_chunk(&batch, chunk, &opts, &mut workspaces, threads),
        };
        if verbose {
            eprintln!("tmalign-fast: chunk of {} aligned at {:.3} s", chunk.len(), t0.elapsed().as_secs_f64());
        }
        let texts = render_chunk(&batch, chunk, &results, cli.outfmt, &ro, threads);
        for t in texts {
            let _ = lk.write_all(t.as_bytes());
        }
    }
    let _ = lk.flush();
}

fn cpu_align_chunk(
    batch: &Batch,
    chunk: &[(u32, u32)],
    opts: &TmfOpts,
    workspaces: &mut [std::sync::Mutex<Workspace>],
    threads: usize,
) -> Vec<Option<PairResult>> {
    let n = chunk.len();
    let next = AtomicUsize::new(0);
    let nt = threads.min(n).max(1);
    let mut per_thread: Vec<Vec<(usize, PairResult)>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let handles: Vec<_> = workspaces
            .iter()
            .take(nt)
            .map(|ws| {
                let next = &next;
                s.spawn(move || {
                    let ws = ws.lock().unwrap();
                    let mut local = Vec::with_capacity(n.div_ceil(nt));
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n {
                            break;
                        }
                        let (i, j) = chunk[k];
                        let a = batch.chains[i as usize].as_ref().unwrap();
                        let b = batch.chains[j as usize].as_ref().unwrap();
                        let r = align::align(&ws, a, b, opts, None);
                        local.push((k, r));
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            per_thread.push(h.join().unwrap());
        }
    });
    let mut slots: Vec<Option<PairResult>> = vec![None; n];
    for local in per_thread {
        for (k, r) in local {
            slots[k] = Some(r);
        }
    }
    slots
}

fn render_chunk(batch: &Batch, chunk: &[(u32, u32)], results: &[Option<PairResult>], fmt: i32, ro: &ReportOpts, threads: usize) -> Vec<String> {
    let n = chunk.len();
    let next = AtomicUsize::new(0);
    let nt = threads.min(n).max(1);
    let mut per_thread: Vec<Vec<(usize, String)>> = Vec::with_capacity(nt);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..nt)
            .map(|_| {
                let next = &next;
                s.spawn(move || {
                    let mut local = Vec::with_capacity(n.div_ceil(nt));
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n {
                            break;
                        }
                        let (i, j) = chunk[k];
                        let a = batch.chains[i as usize].as_ref().unwrap();
                        let b = batch.chains[j as usize].as_ref().unwrap();
                        let mut out = String::with_capacity(if fmt == 2 { 128 } else { 1536 });
                        if let Some(r) = &results[k] {
                            render(&mut out, fmt, &batch.names[i as usize], &batch.names[j as usize], a, b, r, ro);
                        }
                        local.push((k, out));
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            per_thread.push(h.join().unwrap());
        }
    });
    let mut slots: Vec<String> = vec![String::new(); n];
    for local in per_thread {
        for (k, out) in local {
            slots[k] = out;
        }
    }
    slots
}

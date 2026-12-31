use fpocket_fast::gpu::{CudaMc, HybridMc};
use fpocket_fast::params::{parse_args, Device, USAGE};
use fpocket_fast::run::{self, CpuMc, McBackend};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

fn out_dir_key(input: &str) -> PathBuf {
    let (outdir, _) = fpocket_fast::output::out_dir(input);
    let p = Path::new(&outdir);
    let parent = match p.parent() {
        Some(par) if !par.as_os_str().is_empty() => par,
        _ => Path::new("."),
    };
    match (parent.canonicalize(), p.file_name()) {
        (Ok(canon), Some(name)) => canon.join(name),
        _ => PathBuf::from(outdir),
    }
}

fn backend(dev: Device) -> Box<dyn McBackend> {
    match dev {
        Device::Cpu => Box::new(CpuMc),
        Device::Auto => Box::new(HybridMc::start(false)),
        // the device initialises while the first structures are parsed and
        // triangulated; the first volume evaluation waits for it (and exits
        // with status 2 if CUDA turns out to be unusable)
        Device::Cuda => Box::new(HybridMc::start(true)),
    }
}

fn info(p: &fpocket_fast::params::Params) {
    println!(
        "fpocket-fast {} (native fpocket 4.0 drop-in)",
        env!("CARGO_PKG_VERSION")
    );
    println!("cpu simd path : {}", fpocket_fast::volume::cpu_path());
    println!("threads       : {}", run::effective_threads(p));
    match CudaMc::load() {
        Ok(c) => println!(
            "cuda          : {} via {} (runtime {}, driver {})",
            c.device, c.library, c.runtime, c.driver
        ),
        Err(e) => println!("cuda          : unavailable ({})", e),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let p = match parse_args(&args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("! {}", e);
            print!("{}", USAGE);
            std::process::exit(1);
        }
    };
    if let Ok(v) = std::env::var("FPOCKET_FAST_SIMD") {
        let lvl = match v.as_str() {
            "scalar" => 1,
            "avx2" => 2,
            "avx512" => 3,
            _ => 0,
        };
        fpocket_fast::volume::cpu_force(lvl);
    }
    if p.info {
        info(&p);
        return;
    }
    if p.pdb_path.is_empty() && p.pdb_list.is_none() {
        print!("{}", USAGE);
        return;
    }
    if p.grid_calc {
        eprintln!("! fpocket-fast: -x (interaction energy grids) is not implemented; ignored");
    }
    if !p.topology_path.is_empty() {
        eprintln!("! fpocket-fast: -y (Amber topology) is not implemented; ignored");
    }
    if p.clustering_method != b's' {
        eprintln!("! fpocket-fast: only single-linkage clustering (-C s) is implemented; using it");
    }
    if p.distance_measure != b'e' && p.distance_measure != b'b' {
        eprintln!("! fpocket-fast: only euclidean (-e e) and cityblock (-e b) distances are implemented; using euclidean");
    }
    let threads = run::effective_threads(&p);
    let files = run::inputs(&p);
    let mc = backend(p.device);
    if std::env::var_os("FPOCKET_FAST_PROFILE").is_some() {
        eprintln!("[profile] volume backend: {}", mc.name());
    }
    if !p.db_run {
        println!("***** POCKET HUNTING BEGINS ***** ");
    }
    let batch = p.pdb_list.is_some() || std::path::Path::new(&p.pdb_path).is_dir();
    if batch && files.len() > 1 && !p.db_run {
        // Independent structures run in parallel, largest first. Each one may
        // also split its own stages over all threads: big structures started
        // early keep every core busy while small ones stream through.
        let outer = threads.min(files.len());
        let inner = (threads / outer).max(1);
        let n = files.len();
        let mut order: Vec<usize> = (0..n).collect();
        let size = |i: usize| std::fs::metadata(&files[i]).map(|m| m.len()).unwrap_or(0);
        let sizes: Vec<u64> = (0..n).map(size).collect();
        order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));
        let mc_ref: &dyn McBackend = mc.as_ref();
        run::par_map(outer, &order, |_, &i| {
            let f = &files[i];
            if !p.quiet {
                let mut o = std::io::stdout().lock();
                let _ = writeln!(o, "> Protein {} / {} : {}", i, n, f);
            }
            run::process(f, &p, inner, mc_ref);
        });
    } else if batch && files.len() > 1 && p.db_run && threads > 1 {
        // Bounded-memory parallel batch execution in -d mode with largest-first chunk
        // scheduling, exact deterministic input-order stdout, and serial output-file
        // writes for any inputs sharing an output stem.
        let mc_ref: &dyn McBackend = mc.as_ref();
        let chunk_size = (threads * 8).max(128);
        let stdout = std::io::stdout();
        let mut out = std::io::BufWriter::new(stdout.lock());
        let mut start = 0usize;
        while start < files.len() {
            let end = (start + chunk_size).min(files.len());
            let slice = &files[start..end];
            let clen = slice.len();
            let keys: Vec<PathBuf> = slice.iter().map(|f| out_dir_key(f)).collect();
            let mut key_counts: HashMap<&PathBuf, usize> = HashMap::with_capacity(clen);
            for k in &keys {
                *key_counts.entry(k).or_insert(0) += 1;
            }
            let defer: Vec<bool> = keys.iter().map(|k| key_counts[k] > 1).collect();

            let mut order: Vec<usize> = (0..clen).collect();
            let sizes: Vec<u64> = slice
                .iter()
                .map(|f| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0))
                .collect();
            order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));
            let outer = threads.min(clen);
            let inner = (threads / outer).max(1);
            let computed = run::par_map(outer, &order, |_, &local_i| {
                (
                    local_i,
                    run::process_db(&slice[local_i], &p, inner, mc_ref, defer[local_i]),
                )
            });
            let mut ordered: Vec<Option<run::DbResult>> = (0..clen).map(|_| None).collect();
            for (local_i, res) in computed {
                ordered[local_i] = Some(res);
            }
            for (local_i, item) in ordered.into_iter().enumerate() {
                if let Some(res) = item {
                    if !res.table.is_empty() {
                        if let Err(e) = out.write_all(&res.table) {
                            eprintln!("! Failed to write descriptor output: {}", e);
                            std::process::exit(1);
                        }
                    }
                    if let Some((det, env)) = res.deferred {
                        fpocket_fast::output::write_db_files(
                            &slice[local_i],
                            &det.pdb,
                            &det.pockets,
                            &det.verts,
                            &env,
                            threads,
                        );
                    }
                }
            }
            start = end;
        }
        if let Err(e) = out.flush() {
            eprintln!("! Failed to flush descriptor output: {}", e);
            std::process::exit(1);
        }
    } else if p.db_run {
        let stdout = std::io::stdout();
        let mut out = std::io::BufWriter::new(stdout.lock());
        for f in &files {
            let res = run::process_db(f, &p, threads, mc.as_ref(), false);
            if !res.table.is_empty() {
                if let Err(e) = out.write_all(&res.table) {
                    eprintln!("! Failed to write descriptor output: {}", e);
                    std::process::exit(1);
                }
            }
        }
        if let Err(e) = out.flush() {
            eprintln!("! Failed to flush descriptor output: {}", e);
            std::process::exit(1);
        }
    } else {
        for f in &files {
            run::process(f, &p, threads, mc.as_ref());
        }
    }
    if !p.db_run {
        println!("***** POCKET HUNTING ENDS ***** ");
    }
    if std::env::var_os("FPOCKET_FAST_PROFILE").is_some() {
        eprintln!("[profile] device pool bytes: {}", mc.device_bytes());
    }
}

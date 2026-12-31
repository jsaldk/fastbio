use fpocket_fast::gpu::{CudaMc, HybridMc};
use fpocket_fast::params::{parse_args, Device, USAGE};
use fpocket_fast::run::{self, CpuMc, McBackend};
use std::io::Write;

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
        // scheduling and exact deterministic input-order stdout.
        let mc_ref: &dyn McBackend = mc.as_ref();
        let chunk_size = (threads * 8).max(128);
        let stdout = std::io::stdout();
        let mut out = std::io::BufWriter::new(stdout.lock());
        let mut start = 0usize;
        while start < files.len() {
            let end = (start + chunk_size).min(files.len());
            let slice = &files[start..end];
            let clen = slice.len();
            let mut order: Vec<usize> = (0..clen).collect();
            let sizes: Vec<u64> = slice
                .iter()
                .map(|f| std::fs::metadata(f).map(|m| m.len()).unwrap_or(0))
                .collect();
            order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then(a.cmp(&b)));
            let outer = threads.min(clen);
            let inner = (threads / outer).max(1);
            let computed = run::par_map(outer, &order, |_, &local_i| {
                (local_i, run::process_db_to_vec(&slice[local_i], &p, inner, mc_ref))
            });
            let mut ordered: Vec<Vec<u8>> = vec![Vec::new(); clen];
            for (local_i, buf) in computed {
                ordered[local_i] = buf;
            }
            for b in ordered {
                if !b.is_empty() {
                    let _ = out.write_all(&b);
                }
            }
            start = end;
        }
        let _ = out.flush();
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

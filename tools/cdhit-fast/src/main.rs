//! cdhit-fast: drop-in CD-HIT 4.8.1 (cd-hit, cd-hit-est, cd-hit-2d, cd-hit-est-2d).

mod align;
mod cfmt;
mod check;
mod cluster;
mod cluster2d;
mod dense;
mod fasta;
mod gpu;
mod gz;
mod naa_stat;
mod options;
mod output;
mod par;
mod simd;
mod words;

use check::{Ctx, Worker};
use cluster::{limits, Engine, MemInput, Sorted};
use fasta::{Db, AA2IDX, NA2IDX};
use options::{Device, Options, Prog};
use output::Fmt;
use std::time::Instant;

fn fatal(msg: &str) -> ! {
    eprint!("\nFatal Error:\n{}\nProgram halted !!\n\n", msg);
    std::process::exit(1);
}

fn prog_from(name: &str) -> Option<Prog> {
    match name {
        "cd-hit" | "cdhit" | "aa" | "protein" => Some(Prog::Aa),
        "cd-hit-est" | "cdhit-est" | "est" => Some(Prog::Est),
        "cd-hit-2d" | "cdhit-2d" | "2d" => Some(Prog::Aa2d),
        "cd-hit-est-2d" | "cdhit-est-2d" | "est-2d" => Some(Prog::Est2d),
        _ => None,
    }
}

struct Stat {
    max_len: usize,
    min_len: usize,
    total_letter: u64,
    total_desc: u64,
    len_n50: usize,
}

fn db_stats(db: &Db, sorted_n50: bool) -> Stat {
    let n = db.recs.len();
    let mut max_len = 0usize;
    let mut min_len = usize::MAX;
    let mut total_letter = 0u64;
    let mut total_desc = 0u64;
    for i in 0..n {
        let l = db.len(i);
        total_letter += l as u64;
        max_len = max_len.max(l);
        min_len = min_len.min(l);
        total_desc += db.ident(i).len() as u64;
    }
    if n == 0 {
        min_len = 0;
    }
    let mut len_n50 = (max_len + min_len) / 2;
    if sorted_n50 && n > 0 {
        let mm = max_len - min_len + 1;
        let mut count = vec![0u64; mm];
        for i in 0..n {
            count[max_len - db.len(i)] += 1;
        }
        let mut sum: i64 = 0;
        for (k, &c) in count.iter().enumerate() {
            sum += (max_len - k) as i64 * c as i64;
            if sum >= (total_letter as i64 >> 1) {
                len_n50 = max_len - k;
                break;
            }
        }
    }
    Stat { max_len, min_len, total_letter, total_desc, len_n50 }
}

fn sorted_order(db: &Db) -> Vec<u32> {
    let mut v: Vec<u32> = (0..db.recs.len() as u32).collect();
    v.sort_by(|&a, &b| db.len(b as usize).cmp(&db.len(a as usize))); // stable: equal lengths keep input order
    v
}

fn read_db(path: &str, o: &Options, map: &[u8; 26]) -> Db {
    let db = fasta::read_and_parse(path, o.des_len, o.min_length, map).unwrap_or_else(|e| fatal(&e));
    for w in &db.warnings {
        print!("{}", w);
    }
    db
}

fn print_info() {
    println!("cdhit-fast {}", env!("CARGO_PKG_VERSION"));
    println!("cpu: {}", simd::describe());
    println!("cpus allowed: {} (system {})", cfmt::num_procs_allowed(), cfmt::num_procs_system());
    match gpu::Gpu::probe() {
        Some(g) => println!("gpu: {} (compute {}.{}, {} MiB, {})", g.name, g.cc / 10, g.cc % 10, g.mem >> 20, g.lib),
        None => println!("gpu: none (CPU path)"),
    }
}

/// `--device auto` initialises the GPU only from this many residues on. Short protein words
/// (-n 2/3, used for -c < 0.6) produce far more candidate pairs per residue, so the GPU pays
/// off on much smaller inputs.
fn auto_gpu_min_letters(naa: i32, est: bool) -> u64 {
    if !est && naa <= 3 {
        2_000_000
    } else {
        20_000_000
    }
}

fn main() {
    let prof = std::env::var("CDHIT_FAST_PROF").ok();
    if prof.is_some() {
        sprof::start();
    }
    real_main();
    if let Some(p) = prof {
        sprof::dump(&p);
    }
}

fn real_main() {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().cloned().unwrap_or_else(|| "cd-hit".into());
    let base = argv0.rsplit('/').next().unwrap_or("cd-hit").to_string();
    let (prog, rest, shown) = match prog_from(&base) {
        Some(p) => (p, args[1..].to_vec(), argv0.clone()),
        None => {
            if args.len() >= 2 {
                if let Some(p) = prog_from(&args[1]) {
                    (p, args[2..].to_vec(), format!("{} {}", argv0, args[1]))
                } else if args[1] == "--info" {
                    print_info();
                    return;
                } else if args[1] == "--version" || args[1] == "-V" {
                    println!("cdhit-fast {}", env!("CARGO_PKG_VERSION"));
                    return;
                } else {
                    (Prog::Aa, args[1..].to_vec(), argv0.clone())
                }
            } else {
                print!("{}", options::usage(Prog::Aa, &argv0));
                std::process::exit(1);
            }
        }
    };
    let mut o = Options::new(prog);
    if let Err(e) = o.parse(&rest) {
        if let Some(m) = e {
            fatal(&m);
        }
        print!("{}", options::usage(prog, &shown));
        std::process::exit(1);
    }
    if o.version {
        println!("cdhit-fast {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if o.info {
        print_info();
        if o.input.is_empty() {
            return;
        }
    }
    let min_args = if o.has2d { 6 } else { 4 };
    if rest.len() < min_args {
        print!("{}", options::usage(prog, &shown));
        std::process::exit(1);
    }
    if !o.quiet {
        println!("================================================================");
        println!("Program: cdhit-fast {} (CD-HIT 4.8.1 compatible)", env!("CARGO_PKG_VERSION"));
        println!("Command: {} {}", shown, rest.join(" "));
        println!("================================================================");
    }
    if let Err(m) = o.validate() {
        fatal(&m);
    }
    let t0 = Instant::now();
    let mut map = if o.is_est { NA2IDX } else { AA2IDX };
    for &c in &o.mask {
        map[(c - b'A') as usize] = 5;
    }
    let threads = o.threads.max(1);
    par::init(threads);
    // --device cuda: CUDA initialisation runs while the input is read, and clustering waits
    // for it. --device auto: clustering starts on the CPU and moves to the GPU at the next
    // window once initialisation has finished (large inputs only).
    if o.device == Device::Cuda && !o.has2d {
        gpu::start_probe();
    }
    let device = o.device;
    let auto_min = auto_gpu_min_letters(o.naa, o.is_est);
    let quiet = o.quiet;
    let stats_env = std::env::var("CDHIT_FAST_STATS").is_ok();
    let get_gpu = move |letters: u64| -> (Option<&'static gpu::Gpu>, bool) {
        match device {
            Device::Cuda => {
                let g = gpu::probe_wait();
                if g.is_none() && !quiet {
                    println!("Warning: --device cuda requested but no usable CUDA device; using CPU");
                }
                if let (Some(g), true) = (g, stats_env) {
                    eprintln!("[cdhit-fast] device {} ({}) init {:.3}s", g.name, g.lib, g.init_s);
                }
                (g, false)
            }
            Device::Auto if letters >= auto_min => {
                gpu::start_probe();
                (None, true)
            }
            _ => (None, false),
        }
    };
    let ctx = Ctx::new(&o);
    let naa = o.naa as usize;
    let naan = words::Encoder::new(naa, o.is_est).naan() as u64;
    let comp_size = if o.is_est && o.option_r != 0 { naan } else { 0 };
    let fmt = Fmt { est: o.is_est, print: o.print != 0 };

    if !o.has2d {
        let db = read_db(&o.input, &o, &map);
        let n = db.recs.len();
        if !o.quiet {
            println!("total seq: {}", n);
        }
        let s = db_stats(&db, true);
        if !o.quiet {
            println!("longest and shortest : {} and {}", s.max_len, s.min_len);
            println!("Total letters: {}", s.total_letter);
            println!("Sequences have been sorted");
        }
        let order = sorted_order(&db);
        let sorted = Sorted { seq: order.iter().map(|&i| db.seq(i as usize)).collect() };
        let mi = MemInput {
            n: n as u64,
            total_desc: s.total_desc,
            total_letter: s.total_letter,
            frag_no: n as u64,
            max_len: s.max_len as u64,
            extra: 0,
            naan,
            comp_size,
        };
        let lim = limits(&o, &mi, s.min_len as i64, s.len_n50 as i64).unwrap_or_else(|e| fatal(&e));
        let (gpu, late) = get_gpu(s.total_letter);
        let t1 = Instant::now();
        let mut eng = Engine::new(&ctx, &o, &sorted, threads, gpu, late);
        eng.run(&lim);
        let t2 = Instant::now();
        let nrep = eng.reps.len();
        if !o.quiet {
            println!("\n{:>9}  finished  {:>9}  clusters", n, nrep);
        }
        // map states back to input order
        let mut st = vec![cluster::SeqState::default(); n];
        for (k, &i) in order.iter().enumerate() {
            st[i as usize] = eng.st[k];
        }
        let mut reps: Vec<usize> = eng.reps.iter().map(|&k| order[k as usize] as usize).collect();
        let eng_stats = eng.stats;
        let eng_tm = eng.tm;
        let eng_gpu_info = eng.gpu.map(|g| (g.name.clone(), g.init_s, g.counters()));
        let eng_attached_at = eng.attached_at;
        drop(eng);
        drop(sorted);
        drop(order);
        if !o.quiet {
            println!("writing new database");
        }
        output::write_reps(&db, &mut reps, &o.output).unwrap_or_else(|e| fatal(&e));
        if !o.quiet {
            println!("writing clustering information");
        }
        output::write_clstr_1d(&db, &st, nrep, &fmt, &o.output, o.sort_output != 0, o.backup_file).unwrap_or_else(|e| fatal(&e));
        if stats_env {
            eprintln!(
                "[cdhit-fast] read+sort {:.3}s cluster {:.3}s write {:.3}s threads {} stats {:?} tm {:?}",
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64(),
                t2.elapsed().as_secs_f64(),
                threads,
                eng_stats,
                eng_tm
            );
            if let Some((name, init_s, counters)) = eng_gpu_info {
                eprintln!("[cdhit-fast] gpu {} init {:.3}s attached after {:.3}s; diag pairs, survivors {:?}", name, init_s, eng_attached_at, counters);
            }
        }
    } else {
        let db1 = read_db(&o.input, &o, &map);
        if !o.quiet {
            println!("total seq in db1: {}", db1.recs.len());
        }
        let db2 = read_db(&o.input2, &o, &map);
        if !o.quiet {
            println!("total seq in db2: {}", db2.recs.len());
        }
        let s1 = db_stats(&db1, true);
        let s2 = db_stats(&db2, false);
        let order1 = sorted_order(&db1);
        let sorted1 = Sorted { seq: order1.iter().map(|&i| db1.seq(i as usize)).collect() };
        let sorted2 = Sorted { seq: (0..db2.recs.len()).map(|i| db2.seq(i)).collect() };
        let mi = MemInput {
            n: db2.recs.len() as u64,
            total_desc: s2.total_desc,
            total_letter: s2.total_letter,
            frag_no: db1.recs.len() as u64,
            max_len: s2.max_len as u64,
            extra: s1.total_letter + s1.total_desc,
            naan,
            comp_size,
        };
        let lim = limits(&o, &mi, s2.min_len as i64, s2.len_n50 as i64).unwrap_or_else(|e| fatal(&e));
        let mut workers: Vec<Worker> = (0..threads).map(|_| Worker::new(naa, o.is_est)).collect();
        let r = cluster2d::run(&ctx, naa, &sorted1, &sorted2, &lim, &mut workers, o.quiet);
        let mut reps: Vec<usize> = (0..db2.recs.len()).filter(|&i| !r.st2[i].redundant).collect();
        if !o.quiet {
            println!("{} compared\t{} clustered", db2.recs.len(), db2.recs.len() - reps.len());
            println!("writing non-redundant sequences from db2");
        }
        output::write_reps(&db2, &mut reps, &o.output).unwrap_or_else(|e| fatal(&e));
        output::write_clstr_2d(&db1, &order1, &db2, &r.st2, &fmt, &o.output, o.backup_file).unwrap_or_else(|e| fatal(&e));
        if stats_env {
            eprintln!("[cdhit-fast] pid {} total {:.3}s stats {:?}", std::process::id(), t0.elapsed().as_secs_f64(), r.stats);
        }
    }
    if !o.quiet {
        println!("program completed !\n");
        println!("Total CPU time {:.2}", t0.elapsed().as_secs_f64());
    }
}

/// Built-in sampling profiler (env CDHIT_FAST_PROF=path): SIGPROF every 1 ms of CPU, record RIP.
mod sprof {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const N: usize = 1 << 20;
    static mut BUF: [usize; N] = [0; N];
    static POS: AtomicUsize = AtomicUsize::new(0);
    #[repr(C)]
    struct Itv {
        i_s: i64,
        i_us: i64,
        v_s: i64,
        v_us: i64,
    }
    #[repr(C)]
    struct SigAct {
        handler: usize,
        mask: [u64; 16],
        flags: i32,
        restorer: usize,
    }
    extern "C" {
        fn setitimer(w: i32, n: *const Itv, o: *mut Itv) -> i32;
        fn sigaction(s: i32, a: *const SigAct, o: *mut SigAct) -> i32;
    }
    extern "C" fn h(_s: i32, _i: *mut u8, uc: *mut u8) {
        // x86_64 ucontext: uc_mcontext.gregs at offset 40, REG_RIP = 16
        let rip = unsafe { *(uc.add(40 + 16 * 8) as *const usize) };
        let p = POS.fetch_add(1, Ordering::Relaxed);
        if p < N {
            unsafe { BUF[p] = rip };
        }
    }
    pub fn start() {
        let a = SigAct { handler: h as *const () as usize, mask: [0; 16], flags: 4 | 0x10000000, restorer: 0 };
        unsafe {
            sigaction(27, &a, std::ptr::null_mut());
            let t = Itv { i_s: 0, i_us: 1000, v_s: 0, v_us: 1000 };
            setitimer(2, &t, std::ptr::null_mut());
        }
    }
    pub fn dump(path: &str) {
        let n = POS.load(Ordering::Relaxed).min(N);
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        let exe = std::fs::read_link("/proc/self/exe").unwrap_or_default();
        let base = maps
            .lines()
            .find(|l| l.ends_with(&*exe.to_string_lossy()))
            .and_then(|l| usize::from_str_radix(l.split('-').next().unwrap(), 16).ok())
            .unwrap_or(0);
        let mut s = String::new();
        for &raw in unsafe { BUF[..n].iter() } {
            let v = if raw >= base { raw - base } else { raw };
            s.push_str(&format!("{:x}\n", v));
        }
        let _ = std::fs::write(path, s);
    }
}

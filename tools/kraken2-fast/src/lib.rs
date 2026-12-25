//! kraken2-fast: a native drop-in reimplementation of the Kraken 2.0.9-beta
//! classifier (Derrick E. Wood, Jennifer Lu, Ben Langmead; Genome Biology
//! 2019; MIT). Reads native `hash.k2d`/`opts.k2d`/`taxo.k2d` databases.

pub mod capi;
pub mod classify;
pub mod cli;
pub mod db;
pub mod fastmod;
pub mod gpu;
pub mod pipeline;
pub mod prof;
pub mod reader;
pub mod report;
pub mod scanner;
pub mod simd;
pub mod util;

use classify::ClassifyOpts;
use cli::{Cli, Device};
use db::{CompactHashTable, HashHeader, IndexOptions, Taxonomy};
use pipeline::{Ctx, Input, OutputNames, Outputs, RunTotals};
use reader::Compression;
use scanner::ScanParams;
use util::{c_format_f64, die_code, die_plain, prog_name, EX_USAGE, die_tool};

struct DbPaths {
    hash: String,
    taxo: String,
    opts: String,
}

fn detect_compression(c: &Cli) -> Compression {
    if c.gzip && c.bzip2 {
        die_plain(255, &format!("{}: can't use both gzip and bzip2 compression flags", prog_name()));
    }
    if c.gzip {
        return Compression::Gzip;
    }
    if c.bzip2 {
        return Compression::Bzip2;
    }
    if c.classify_mode {
        return Compression::None;
    }
    // auto-detect from the first file only, like the Perl wrapper
    if let Some(f) = c.files.first() {
        if std::fs::metadata(f).map(|m| m.is_file()).unwrap_or(false) {
            let mut magic = [0u8; 2];
            if let Ok(mut fh) = std::fs::File::open(f) {
                use std::io::Read;
                let n = fh.read(&mut magic).unwrap_or(0);
                if n == 2 && magic == [0x1f, 0x8b] {
                    return Compression::Gzip;
                }
                if n == 2 && &magic == b"BZ" {
                    return Compression::Bzip2;
                }
            }
        }
    }
    Compression::None
}

fn print_info(c: &Cli) {
    println!("kraken2-fast {}", cli::VERSION);
    println!("cpu_simd\t{}", simd::level_name());
    let (probe, log) = gpu::probe_devices();
    match probe {
        Some((path, ver, devs)) => {
            println!("cuda_lib\t{} ({})", path, ver);
            for d in devs {
                println!(
                    "cuda_device\t{}\t{}\tsm_{}{}\tfree {:.2} GiB / {:.2} GiB",
                    d.index,
                    d.name,
                    d.cc.0,
                    d.cc.1,
                    d.free as f64 / (1u64 << 30) as f64,
                    d.total as f64 / (1u64 << 30) as f64
                );
            }
        }
        None => {
            println!("cuda\tunavailable");
            for l in log {
                println!("cuda_note\t{}", l);
            }
        }
    }
    if c.db.is_some() || std::env::var("KRAKEN2_DEFAULT_DB").is_ok() {
        match cli::find_db(c.db.as_deref()) {
            Ok(p) => {
                let o = IndexOptions::load(&format!("{}/opts.k2d", p));
                let f = std::fs::File::open(format!("{}/hash.k2d", p)).ok();
                println!("db\t{}", p);
                println!(
                    "db_options\tk={} l={} dna={} spaced_seed_mask={:#x} toggle_mask={:#x} min_hash={} revcom_version={}",
                    o.k, o.l, o.dna_db, o.spaced_seed_mask, o.toggle_mask, o.minimum_acceptable_hash_value, o.revcom_version
                );
                if let Some(f) = f {
                    let h = HashHeader::read(&f);
                    println!(
                        "db_hash\tcapacity={} size={} key_bits={} value_bits={} bytes={} load={:.3}",
                        h.capacity,
                        h.size,
                        h.key_bits,
                        h.value_bits,
                        h.table_bytes(),
                        h.size as f64 / h.capacity.max(1) as f64
                    );
                }
                let t = Taxonomy::load(&format!("{}/taxo.k2d", p));
                println!("db_taxonomy\tnodes={}", t.nodes.len());
            }
            Err(e) => println!("db\terror: {}", e),
        }
    }
}

/// Entry point shared by the `kraken2-fast`, `kraken2` and `classify` names.
pub fn run_main(args: Vec<String>) -> i32 {
    let c = cli::parse(args);
    if c.info {
        print_info(&c);
        return 0;
    }
    let prog = prog_name();
    let paths = if c.classify_mode {
        DbPaths {
            hash: c.hash_file.clone().unwrap(),
            taxo: c.taxo_file.clone().unwrap(),
            opts: c.opts_file.clone().unwrap(),
        }
    } else {
        if c.files.is_empty() {
            eprintln!("Need to specify input filenames!");
            cli::usage(EX_USAGE);
        }
        let prefix = cli::find_db(c.db.as_deref()).unwrap_or_else(|e| die_plain(255, &format!("{}: {}", prog, e)));
        let p = DbPaths {
            hash: format!("{}/hash.k2d", prefix),
            taxo: format!("{}/taxo.k2d", prefix),
            opts: format!("{}/opts.k2d", prefix),
        };
        for f in [&p.taxo, &p.hash, &p.opts] {
            if !std::path::Path::new(f).exists() {
                die_plain(255, &format!("{}: {} does not exist!", prog, f));
            }
        }
        if c.paired && (!c.files.len().is_multiple_of(2) || c.files.is_empty()) {
            die_plain(255, &format!("{}: --paired requires positive and even number filenames", prog));
        }
        if c.confidence < 0.0 {
            die_plain(255, &format!("{}: confidence threshold must be nonnegative", prog));
        }
        if c.confidence > 1.0 {
            die_plain(255, &format!("{}: confidence threshold must be no greater than 1", prog));
        }
        if c.min_hit_groups < 0 {
            die_plain(255, &format!("{}: minimum number of hit groups must be nonnegative", prog));
        }
        p
    };
    let compression = detect_compression(&c);
    if c.paired && !c.single_file_pairs && c.files.is_empty() {
        die_code(EX_USAGE, "paired end processing used with no files specified");
    }

    eprint!("Loading database information...");
    let idx = IndexOptions::load(&paths.opts);
    let tax = Taxonomy::load(&paths.taxo);
    let params = ScanParams::from_index(&idx);
    let opts = ClassifyOpts {
        quick: c.quick,
        confidence: c.confidence,
        min_hit_groups: c.min_hit_groups,
        paired: c.paired,
        translated: !idx.dna_db,
        print_names: c.use_names,
        min_quality: c.min_base_quality,
        min_hash_value: idx.minimum_acceptable_hash_value,
    };

    let header = {
        let f = std::fs::File::open(&paths.hash).unwrap_or_else(|e| die_tool(66, &format!("{}: {}", paths.hash, e)));
        HashHeader::read(&f)
    };
    let mut gpu_engine = None;
    let device_note;
    if c.device != Device::Cpu {
        match gpu::GpuEngine::new(&paths.hash, &header, &params, &opts, c.threads.clamp(1, 4), c.gpu_index, c.threads.clamp(4, 16)) {
            Ok(g) => {
                device_note = format!(
                    "CUDA device {} ({}, {}), hash table {:.2} GiB resident in VRAM",
                    g.device_index,
                    g.device_name,
                    g.lib_version,
                    g.table_bytes as f64 / (1u64 << 30) as f64
                );
                gpu_engine = Some(g);
            }
            Err(e) => {
                if c.device == Device::Cuda {
                    eprintln!();
                    die_tool(69, &format!("--device cuda requested but unavailable: {}", e));
                }
                device_note = format!("CPU ({}); GPU not used: {}", simd::level_name(), e);
            }
        }
    } else {
        device_note = format!("CPU ({})", simd::level_name());
    }
    // GPU mode keeps a lazy mmap of the table for the rare fragment too long
    // for one GPU call (only the pages those lookups touch are ever read)
    let hash = if gpu_engine.is_some() || c.memory_mapping {
        CompactHashTable::map(&paths.hash)
    } else {
        CompactHashTable::load(&paths.hash, c.threads.clamp(4, 16), c.threads > 1)
    };
    eprintln!(" done.");
    if std::env::var_os("KRAKEN2_FAST_QUIET").is_none() {
        eprintln!("kraken2-fast: {}", device_note);
    }

    let names = OutputNames { kraken: c.output.clone(), classified: c.classified_out.clone(), unclassified: c.unclassified_out.clone() };
    let ctx = Ctx {
        opts: &opts,
        params: &params,
        hash: &hash,
        tax: &tax,
        gpu: gpu_engine.as_ref(),
        threads: c.threads,
        single_file_pairs: c.single_file_pairs,
        names: &names,
    };
    let mut outputs = Outputs::new();
    let mut totals = RunTotals { stats: Default::default(), calls: Default::default() };
    let t0 = std::time::Instant::now();
    let mut next_id = 0u64;
    let two_files = c.paired && !c.single_file_pairs;
    let open = |p: Option<&str>| -> reader::InStream {
        match p {
            Some(f) if std::fs::File::open(f).is_err() => {
                // upstream's ifstream silently yields no sequences
                eprintln!("{}: warning: unable to open {}", prog, f);
                reader::InStream::new(Box::new(std::io::empty()))
            }
            _ => reader::open_input(p, compression),
        }
    };
    if c.files.is_empty() {
        pipeline::process_input(&ctx, Input::Single(open(None)), &mut outputs, &mut totals, &mut next_id);
    } else {
        let mut i = 0;
        while i < c.files.len() {
            if two_files {
                if i + 1 == c.files.len() {
                    die_code(EX_USAGE, "paired end processing used with unpaired file");
                }
                let inp = Input::Pair(open(Some(&c.files[i])), open(Some(&c.files[i + 1])));
                pipeline::process_input(&ctx, inp, &mut outputs, &mut totals, &mut next_id);
                i += 2;
            } else {
                pipeline::process_input(&ctx, Input::Single(open(Some(&c.files[i]))), &mut outputs, &mut totals, &mut next_id);
                i += 1;
            }
        }
    }
    outputs.flush();
    let secs = t0.elapsed().as_secs_f64();
    drop(gpu_engine);
    report_stats(secs, &totals);
    prof::report();

    if let Some(r) = &c.report {
        let body = if c.mpa_style {
            report::mpa_report(&tax, &totals.calls, c.report_zero_counts)
        } else {
            let s = &totals.stats;
            report::kraken_report(&tax, &totals.calls, s.sequences, s.sequences - s.classified, c.report_zero_counts)
        };
        if let Err(e) = std::fs::write(r, body) {
            die_tool(73, &format!("unable to write report {}: {}", r, e));
        }
    }
    0
}

fn report_stats(seconds: f64, t: &RunTotals) {
    let s = &t.stats;
    let unclassified = s.sequences - s.classified;
    if unsafe { libc::isatty(2) } == 1 {
        eprint!("\r");
    }
    let mut line = format!("{} sequences (", s.sequences);
    line.push_str(&String::from_utf8_lossy(&c_format_f64(b"%.2f", s.bases as f64 / 1.0e6)));
    line.push_str(" Mbp) processed in ");
    line.push_str(&String::from_utf8_lossy(&c_format_f64(b"%.3f", seconds)));
    line.push_str("s (");
    line.push_str(&String::from_utf8_lossy(&c_format_f64(b"%.1f", s.sequences as f64 / 1.0e3 / (seconds / 60.0))));
    line.push_str(" Kseq/m, ");
    line.push_str(&String::from_utf8_lossy(&c_format_f64(b"%.2f", s.bases as f64 / 1.0e6 / (seconds / 60.0))));
    line.push_str(" Mbp/m).");
    eprintln!("{}", line);
    let pct = |n: u64| String::from_utf8_lossy(&c_format_f64(b"%.2f", n as f64 * 100.0 / std::hint::black_box(s.sequences as f64))).into_owned();
    eprintln!("  {} sequences classified ({}%)", s.classified, pct(s.classified));
    eprintln!("  {} sequences unclassified ({}%)", unclassified, pct(unclassified));
}

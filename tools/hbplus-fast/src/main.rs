//! hbplus-fast v0.2.0 — Clean-room MIT Rust + C11 AVX-512/AVX2 SIMD + optional
//! dual CUDA 13/12 acceleration of HBPLUS v3.2 hydrogen-bond and non-bonded
//! contact analysis (McDonald & Thornton, J. Mol. Biol. 1994, 238:777-793).

mod chem;
mod ffi;
mod gpu;
mod gzip;
mod output;
mod pdb;

use chem::{build_chemistry, ChemData};
use ffi::{
    detect_simd_name, eval_structure_cpu, simd_name, HbHit, HbParams, SIMD_AUTO, SIMD_AVX2,
    SIMD_AVX512, SIMD_SCALAR,
};
use gpu::{GpuEngine, PreparedItem};
use output::{write_hb_file, write_protonated_pdb};
use pdb::{build_covalent_graph, build_spatial_grid, parse_structure, SpatialGrid, Structure};
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const VERSION: &str = "0.2.0";

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

struct CliOpts {
    d_max: f64,
    h_max: f64,
    n_max: f64,
    ss_max: f64,
    dha_min: f64,
    haaa_min: f64,
    daaa_min: f64,
    min_cov_sep: i32,
    nb_mode: bool,
    cyh_mode: bool,
    exchange_flip: bool,
    write_h_pdb: bool,
    omit_disulphides: bool,
    bfac_max: Option<f32>,
    quiet: bool,
    threads: usize,
    threads_explicit: bool,
    device: DeviceMode,
    simd_mode: i32,
    out_dir: Option<PathBuf>,
    inputs: Vec<PathBuf>,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            d_max: 3.9,
            h_max: 2.5,
            n_max: 3.9,
            ss_max: 3.0,
            dha_min: 90.0,
            haaa_min: 90.0,
            daaa_min: 90.0,
            min_cov_sep: 3,
            nb_mode: false,
            cyh_mode: false,
            exchange_flip: false,
            write_h_pdb: false,
            omit_disulphides: false,
            bfac_max: None,
            quiet: false,
            threads: 1,
            threads_explicit: false,
            device: DeviceMode::Cpu,
            simd_mode: SIMD_AUTO,
            out_dir: None,
            inputs: Vec::new(),
        }
    }
}

fn print_usage() {
    println!(
        "hbplus-fast {} — Clean-room native acceleration of HBPLUS v3.2\n\
         \n\
         USAGE:\n\
           hbplus-fast [HBPLUS OPTIONS] [FASTBIO OPTIONS] <structure.pdb|cif[.gz]> [...]\n\
           hbplus-fast [OPTIONS] @listfile\n\
           hbplus-fast [OPTIONS] --dir <pdb_dir>\n\
         \n\
         UPSTREAM HBPLUS v3.2 OPTIONS (drop-in compatible):\n\
           -d, -D <dist>           Max D-A distance in Angstroms (default: 3.9)\n\
           -h, -H <dist>           Max H-A distance in Angstroms (default: 2.5)  [NOTE: -h is H-A, use --help for usage]\n\
           -a <angle>              Min D-H-A, H-A-AA, D-A-AA angles in degrees (default: 90.0)\n\
           -A <dha> <haaa> <daaa>  Individual minimum angles in degrees (default: 90 90 90)\n\
           -N                      Compute non-bonded contacts (.nb2 output)\n\
           -n <dist>               Max non-bonded contact distance (default: 3.9)\n\
           -S <dist>               Max S-S disulphide bridge distance (default: 3.0)\n\
           -s <int>                Min covalent bond separation (default: 3)\n\
           -c, -C                  Label reduced cysteines as CYH in output\n\
           -x                      Allow HIS/ASN/GLN sidechain flip exchange\n\
           -O                      Write protonated PDB file (<stem>.h)\n\
           -b, -B <bfac>           Max atomic B-factor cutoff\n\
           -o                      Omit disulphide bridge detection\n\
           -q                      Quiet mode (suppress summary stdout)\n\
           @<listfile>             Read input PDB/mmCIF paths from listfile\n\
         \n\
         FASTBIO EXTENSIONS (non-conflicting):\n\
           -t, --threads <N>       CPU worker threads (default: 1 for small PDB, auto for batch)\n\
           --device cpu|gpu|auto   Execution device (default: cpu; zero CUDA loads in cpu mode)\n\
           --gpu 0|1               Shortcut for --device cpu (0) or --device gpu (1)\n\
           --simd auto|avx512|avx2|scalar  CPU SIMD backend (detected: {})\n\
           --out-dir <dir>         Output directory for .hb2/.nb2/.h (default: current dir)\n\
           --dir <pdb_dir>         Process all .pdb/.ent/.cif[.gz] files in directory\n\
           --help                  Show this help and exit\n\
           --version               Show version and exit",
        VERSION,
        detect_simd_name()
    );
}

fn parse_pos_f64(flag: &str, val: &str) -> Result<f64, String> {
    let v: f64 = val
        .parse()
        .map_err(|_| format!("invalid numeric value '{}' for {}", val, flag))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{} requires a positive finite number, got '{}'", flag, val));
    }
    Ok(v)
}

fn parse_angle_f64(flag: &str, val: &str) -> Result<f64, String> {
    let v: f64 = val
        .parse()
        .map_err(|_| format!("invalid angle '{}' for {}", val, flag))?;
    if !v.is_finite() || !(0.0..=180.0).contains(&v) {
        return Err(format!("{} requires an angle in [0, 180], got '{}'", flag, val));
    }
    Ok(v)
}

fn collect_dir_inputs(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = fs::read_dir(dir)
        .map_err(|e| format!("failed to read --dir {}: {}", dir.display(), e))?;
    let mut found = Vec::new();
    for ent in rd {
        let ent = ent.map_err(|e| format!("dir entry error in {}: {}", dir.display(), e))?;
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let lo = name.to_ascii_lowercase();
            if lo.ends_with(".pdb")
                || lo.ends_with(".pdb.gz")
                || lo.ends_with(".ent")
                || lo.ends_with(".ent.gz")
                || lo.ends_with(".cif")
                || lo.ends_with(".cif.gz")
                || lo.ends_with(".mmcif")
                || lo.ends_with(".mmcif.gz")
            {
                found.push(p);
            }
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(format!("no PDB/mmCIF files found in {}", dir.display()));
    }
    out.extend(found);
    Ok(())
}

fn parse_args() -> Result<Option<CliOpts>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("no input PDB/mmCIF file specified".into());
    }

    let mut opts = CliOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        let next_arg = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            if *idx >= args.len() {
                Err(format!("missing argument for {}", flag))
            } else {
                Ok(args[*idx].clone())
            }
        };

        match a.as_str() {
            "--help" => {
                print_usage();
                return Ok(None);
            }
            "--version" => {
                println!("hbplus-fast {}", VERSION);
                return Ok(None);
            }
            "-d" | "-D" => {
                let v = next_arg(&mut i, a)?;
                opts.d_max = parse_pos_f64(a, &v)?;
            }
            "-h" | "-H" => {
                let v = next_arg(&mut i, a)?;
                opts.h_max = parse_pos_f64(a, &v)?;
            }
            "-a" => {
                let v = next_arg(&mut i, a)?;
                let ang = parse_angle_f64(a, &v)?;
                opts.dha_min = ang;
                opts.haaa_min = ang;
                opts.daaa_min = ang;
            }
            "-A" => {
                let v1 = next_arg(&mut i, "-A")?;
                let v2 = next_arg(&mut i, "-A")?;
                let v3 = next_arg(&mut i, "-A")?;
                opts.dha_min = parse_angle_f64("-A", &v1)?;
                opts.haaa_min = parse_angle_f64("-A", &v2)?;
                opts.daaa_min = parse_angle_f64("-A", &v3)?;
            }
            "-N" => opts.nb_mode = true,
            "-n" => {
                let v = next_arg(&mut i, "-n")?;
                opts.n_max = parse_pos_f64("-n", &v)?;
            }
            "-S" => {
                let v = next_arg(&mut i, "-S")?;
                opts.ss_max = parse_pos_f64("-S", &v)?;
            }
            "-s" => {
                let v = next_arg(&mut i, "-s")?;
                let sep: i32 = v
                    .parse()
                    .map_err(|_| format!("invalid integer '{}' for -s", v))?;
                if sep < 0 {
                    return Err(format!("-s must be >= 0, got {}", sep));
                }
                opts.min_cov_sep = sep;
            }
            "-c" | "-C" => opts.cyh_mode = true,
            "-x" => opts.exchange_flip = true,
            "-O" => opts.write_h_pdb = true,
            "-b" | "-B" => {
                let v = next_arg(&mut i, a)?;
                let bf: f32 = v
                    .parse()
                    .map_err(|_| format!("invalid B-factor '{}' for {}", v, a))?;
                if !bf.is_finite() || bf < 0.0 {
                    return Err(format!("{} requires a non-negative finite B-factor", a));
                }
                opts.bfac_max = Some(bf);
            }
            "-o" => opts.omit_disulphides = true,
            "-q" => opts.quiet = true,
            // Accepted compatible HBPLUS no-op/info flags
            "-R" | "-r" | "-i" | "-I" | "-l" | "-L" | "-P" | "-v" | "-V" | "-k" | "-K" | "-X" => {}
            "-t" | "--threads" => {
                let v = next_arg(&mut i, a)?;
                let t: usize = v
                    .parse()
                    .map_err(|_| format!("invalid thread count '{}' for {}", v, a))?;
                if t == 0 {
                    return Err(format!("{} must be >= 1", a));
                }
                opts.threads = t;
                opts.threads_explicit = true;
            }
            "--device" => {
                let v = next_arg(&mut i, "--device")?;
                opts.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{}' (expected cpu|gpu|auto)", v)),
                };
            }
            "--gpu" => {
                let v = next_arg(&mut i, "--gpu")?;
                opts.device = match v.as_str() {
                    "0" => DeviceMode::Cpu,
                    "1" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{}' (expected 0 or 1)", v)),
                };
            }
            "--simd" => {
                let v = next_arg(&mut i, "--simd")?;
                opts.simd_mode = match v.to_ascii_lowercase().as_str() {
                    "auto" => SIMD_AUTO,
                    "scalar" => SIMD_SCALAR,
                    "avx2" => SIMD_AVX2,
                    "avx512" | "avx-512" => SIMD_AVX512,
                    _ => {
                        return Err(format!(
                            "invalid --simd '{}' (expected auto|avx512|avx2|scalar)",
                            v
                        ))
                    }
                };
            }
            "--out-dir" => {
                let v = next_arg(&mut i, "--out-dir")?;
                opts.out_dir = Some(PathBuf::from(v));
            }
            "--dir" => {
                let v = next_arg(&mut i, "--dir")?;
                collect_dir_inputs(Path::new(&v), &mut opts.inputs)?;
            }
            s if s.starts_with('@') => {
                let list_path = &s[1..];
                if list_path.is_empty() {
                    return Err("empty @listfile path".into());
                }
                let content = fs::read_to_string(list_path)
                    .map_err(|e| format!("failed to read list file {}: {}", list_path, e))?;
                for line in content.lines() {
                    let t = line.trim();
                    if !t.is_empty() && !t.starts_with('#') {
                        opts.inputs.push(PathBuf::from(t));
                    }
                }
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown option '{}' (use --help for usage)", s));
            }
            _ => {
                opts.inputs.push(PathBuf::from(a));
            }
        }
        i += 1;
    }

    if opts.inputs.is_empty() {
        return Err("no input PDB/mmCIF file specified".into());
    }
    Ok(Some(opts))
}

fn output_stem(path: &Path) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let mut s = fname;
    if let Some(st) = s.strip_suffix(".gz") {
        s = st;
    }
    for ext in [".pdb", ".PDB", ".ent", ".ENT", ".cif", ".CIF", ".mmcif", ".MMCIF"] {
        if let Some(st) = s.strip_suffix(ext) {
            s = st;
            break;
        }
    }
    s.to_string()
}

fn out_path_for(input: &Path, out_dir: Option<&Path>, ext: &str) -> PathBuf {
    let fname = format!("{}.{}", output_stem(input), ext);
    match out_dir {
        Some(d) => d.join(fname),
        None => PathBuf::from(fname),
    }
}

struct PreparedStruct {
    st: Structure,
    chem: ChemData,
    grid: SpatialGrid,
    excl_off: Vec<i32>,
    excl_idx: Vec<i32>,
    in_path: PathBuf,
}

fn prepare_one(path: &Path, opts: &CliOpts, cutoff: f64) -> Result<PreparedStruct, String> {
    let st = parse_structure(path, opts.bfac_max, opts.ss_max, opts.omit_disulphides)?;
    let (adj, excl_off, excl_idx) = build_covalent_graph(&st, opts.min_cov_sep);
    let chem = build_chemistry(&st, &adj, opts.exchange_flip);
    let active = if opts.nb_mode {
        None
    } else {
        Some(chem.flags.as_slice())
    };
    let grid = build_spatial_grid(&st, cutoff, active);
    Ok(PreparedStruct {
        st,
        chem,
        grid,
        excl_off,
        excl_idx,
        in_path: path.to_path_buf(),
    })
}

fn emit_outputs(
    prep: &PreparedStruct,
    hits: &[HbHit],
    opts: &CliOpts,
) -> Result<PathBuf, String> {
    let ext = if opts.nb_mode { "nb2" } else { "hb2" };
    let out_p = out_path_for(&prep.in_path, opts.out_dir.as_deref(), ext);
    write_hb_file(&out_p, &prep.st, &prep.chem, hits, opts.cyh_mode)?;
    if opts.write_h_pdb {
        let hp = out_path_for(&prep.in_path, opts.out_dir.as_deref(), "h");
        write_protonated_pdb(&hp, &prep.st, &prep.chem)?;
    }
    Ok(out_p)
}

fn run(opts: &CliOpts) -> Result<(), String> {
    if let Some(dir) = &opts.out_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create --out-dir {}: {}", dir.display(), e))?;
    }

    let cutoff = if opts.nb_mode { opts.n_max } else { opts.d_max };
    let params = HbParams {
        d_max: cutoff,
        h_max: opts.h_max,
        dha_min: opts.dha_min,
        haaa_min: opts.haaa_min,
        daaa_min: opts.daaa_min,
        nb_mode: if opts.nb_mode { 1 } else { 0 },
    };

    // Only touch dlopen when device != Cpu (strictly zero CUDA loads in default CPU mode!)
    let gpu_engine: Option<GpuEngine> = match opts.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(GpuEngine::open()?),
        DeviceMode::Auto => GpuEngine::open().ok(),
    };

    let n_files = opts.inputs.len();
    let eff_threads = if opts.threads_explicit {
        opts.threads
    } else if n_files > 1 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(n_files)
            .min(16)
    } else {
        1
    };

    // GPU execution path (single or batched structures packed into one GPU launch per chunk)
    if let Some(ref gpu) = gpu_engine {
        // Prepare structures in parallel on CPU threads, then execute in packed GPU batches
        let prep_threads = eff_threads.max(1).min(n_files);
        let mut prepared: Vec<Result<PreparedStruct, String>> = (0..n_files)
            .map(|_| Err(String::new()))
            .collect();
        if prep_threads <= 1 {
            for (i, p) in opts.inputs.iter().enumerate() {
                prepared[i] = prepare_one(p, opts, cutoff);
            }
        } else {
            let slots: Vec<std::sync::Mutex<Option<Result<PreparedStruct, String>>>> =
                (0..n_files).map(|_| std::sync::Mutex::new(None)).collect();
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..prep_threads {
                    let next_ref = &next;
                    let slots_ref = &slots;
                    s.spawn(move || loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_files {
                            break;
                        }
                        let r = prepare_one(&opts.inputs[idx], opts, cutoff);
                        *slots_ref[idx].lock().unwrap() = Some(r);
                    });
                }
            });
            for (i, m) in slots.into_iter().enumerate() {
                prepared[i] = m.into_inner().unwrap().unwrap();
            }
        }

        let mut preps = Vec::with_capacity(n_files);
        for r in prepared {
            preps.push(r?);
        }

        let tot_atoms: usize = preps.iter().map(|p| p.st.atoms.len()).sum();
        let use_gpu_now = opts.device == DeviceMode::Gpu || tot_atoms >= 4096 || n_files >= 8;

        if use_gpu_now {
            // Pack up to ~1M atoms per GPU slab so 200-500 PDB batches run in ONE launch
            const MAX_BATCH_ATOMS: usize = 1_000_000;
            let mut start = 0usize;
            let mut total_hits: usize = 0;
            while start < preps.len() {
                let mut end = start;
                let mut acc_atoms = 0usize;
                while end < preps.len() {
                    let na = preps[end].st.atoms.len();
                    if end > start && acc_atoms + na > MAX_BATCH_ATOMS {
                        break;
                    }
                    acc_atoms += na;
                    end += 1;
                }
                let items: Vec<PreparedItem<'_>> = preps[start..end]
                    .iter()
                    .map(|p| PreparedItem {
                        chem: &p.chem,
                        grid: &p.grid,
                        excl_off: &p.excl_off,
                        excl_idx: &p.excl_idx,
                    })
                    .collect();
                let batch_hits = gpu.eval_batch(&items, &params)?;
                let chunk_len = end - start;
                total_hits += batch_hits.iter().map(|v| v.len()).sum::<usize>();
                if chunk_len == 1 {
                    let p = &preps[start];
                    let out_p = emit_outputs(p, &batch_hits[0], opts)?;
                    if !opts.quiet && n_files == 1 {
                        let label = if opts.nb_mode {
                            "neighbour interactions"
                        } else {
                            "hydrogen bonds"
                        };
                        println!(
                            "{} atoms selected from {} residues. {} {} found -> {} [GPU: {}]",
                            p.st.atoms.len(),
                            p.st.residues.len(),
                            batch_hits[0].len(),
                            label,
                            out_p.display(),
                            gpu.desc
                        );
                    }
                } else {
                    let out_threads = eff_threads.max(1).min(chunk_len);
                    let next_w = AtomicUsize::new(0);
                    let has_err = AtomicBool::new(false);
                    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
                    let preps_slice = &preps[start..end];
                    let hits_slice = &batch_hits;
                    std::thread::scope(|s| {
                        for _ in 0..out_threads {
                            let nw = &next_w;
                            let he = &has_err;
                            let err_ref = &first_err;
                            s.spawn(move || loop {
                                if he.load(Ordering::Relaxed) {
                                    break;
                                }
                                let k = nw.fetch_add(1, Ordering::Relaxed);
                                if k >= chunk_len {
                                    break;
                                }
                                if let Err(e) = emit_outputs(&preps_slice[k], &hits_slice[k], opts) {
                                    he.store(true, Ordering::Relaxed);
                                    let mut g = err_ref.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    break;
                                }
                            });
                        }
                    });
                    if let Some(e) = first_err.into_inner().unwrap() {
                        return Err(e);
                    }
                }
                start = end;
            }
            if !opts.quiet && n_files > 1 {
                let label = if opts.nb_mode {
                    "neighbour interactions"
                } else {
                    "hydrogen bonds"
                };
                println!(
                    "Processed {} structures ({} atoms): {} {} [GPU: {}]",
                    n_files, tot_atoms, total_hits, label, gpu.desc
                );
            }
            return Ok(());
        }
    }

    // Pure CPU execution path (single file or multi-file parallel batch)
    if n_files == 1 {
        let prep = prepare_one(&opts.inputs[0], opts, cutoff)?;
        let hits = eval_structure_cpu(
            &prep.chem,
            &prep.grid,
            &prep.excl_off,
            &prep.excl_idx,
            &params,
            opts.simd_mode,
            eff_threads,
        )?;
        let out_p = emit_outputs(&prep, &hits, opts)?;
        if !opts.quiet {
            let label = if opts.nb_mode {
                "neighbour interactions"
            } else {
                "hydrogen bonds"
            };
            println!(
                "{} atoms selected from {} residues. {} {} found -> {} [CPU/{}, {}t]",
                prep.st.atoms.len(),
                prep.st.residues.len(),
                hits.len(),
                label,
                out_p.display(),
                simd_name(opts.simd_mode),
                eff_threads
            );
        }
        return Ok(());
    }

    // Multi-file CPU batch: work-stealing across files (zero lock contention)
    let workers = eff_threads.max(1).min(n_files);
    let next = AtomicUsize::new(0);
    let total_atoms = AtomicUsize::new(0);
    let total_hits = AtomicUsize::new(0);
    let has_err = AtomicBool::new(false);
    let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..workers {
            let next_ref = &next;
            let ta_ref = &total_atoms;
            let th_ref = &total_hits;
            let he = &has_err;
            let err_ref = &first_err;
            s.spawn(move || loop {
                if he.load(Ordering::Relaxed) {
                    break;
                }
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= n_files {
                    break;
                }
                let res = (|| -> Result<(usize, usize), String> {
                    let prep = prepare_one(&opts.inputs[idx], opts, cutoff)?;
                    let hits = eval_structure_cpu(
                        &prep.chem,
                        &prep.grid,
                        &prep.excl_off,
                        &prep.excl_idx,
                        &params,
                        opts.simd_mode,
                        1,
                    )?;
                    emit_outputs(&prep, &hits, opts)?;
                    Ok((prep.st.atoms.len(), hits.len()))
                })();
                match res {
                    Ok((na, nh)) => {
                        ta_ref.fetch_add(na, Ordering::Relaxed);
                        th_ref.fetch_add(nh, Ordering::Relaxed);
                    }
                    Err(e) => {
                        he.store(true, Ordering::Relaxed);
                        let mut g = err_ref.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    if !opts.quiet {
        let label = if opts.nb_mode {
            "neighbour interactions"
        } else {
            "hydrogen bonds"
        };
        println!(
            "Processed {} structures ({} atoms): {} {} [CPU/{}, {}t]",
            n_files,
            total_atoms.load(Ordering::Relaxed),
            total_hits.load(Ordering::Relaxed),
            label,
            simd_name(opts.simd_mode),
            workers
        );
    }
    Ok(())
}

fn main() {
    let opts = match parse_args() {
        Ok(Some(o)) => o,
        Ok(None) => return,
        Err(e) => {
            eprintln!("hbplus-fast error: {}", e);
            process::exit(2);
        }
    };
    if let Err(e) = run(&opts) {
        eprintln!("hbplus-fast error: {}", e);
        process::exit(1);
    }
}

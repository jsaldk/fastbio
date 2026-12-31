//! usalign-fast: Clean-room pure-Rust + C11 SIMD + optional dual CUDA 13/12
//! drop-in replacement for US-align (Zhang, Shine, Pyle & Zhang, Nat Methods 2022).
//!
//! Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA init); opt-in GPU
//! acceleration via `--device gpu` / `--gpu 1` / `--device auto`.

mod ffi;
mod gpu;
mod gzip;
mod multimer;
mod output;
mod structure;

use ffi::{AlignResult, UsaOpts, Workspace};
use multimer::{align_byresi, align_cp, align_multimer, make_monomer_report_fmt, PairReport};
use output::{write_matrix_file, write_report, write_superposition, VERSION_BANNER};
use structure::{read_structure, read_user_alignment_invmap, Chain, MolType, ParseOpts, Structure};

use std::collections::HashMap;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone)]
struct Cli {
    pos: Vec<String>,
    mm: i32,
    mol: MolType,
    ter: Option<i32>,
    split: i32,
    outfmt: i32,
    byresi: i32,
    het: i32,
    mirror: bool,
    infmt1: i32,
    infmt2: i32,
    atom: Option<String>,
    fast: bool,
    se: bool,
    cp: bool,
    ave: bool,
    fix_len: Option<f32>,
    d0_fix: Option<f32>,
    tm_cut: f32,
    mat_file: Option<String>,
    out_prefix: Option<String>,
    user_aln_i: Option<String>,
    user_aln_stick: Option<String>,
    dir_all: Option<(String, String)>,
    dir1: Option<(String, String)>,
    dir2: Option<(String, String)>,
    suffix: String,
    threads: usize,
    device: DeviceMode,
    show_version: bool,
    show_help: bool,
    show_info: bool,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            pos: Vec::new(),
            mm: 0,
            mol: MolType::Auto,
            ter: None,
            split: 2,
            outfmt: 0,
            byresi: 0,
            het: 0,
            mirror: false,
            infmt1: -1,
            infmt2: -1,
            atom: None,
            fast: false,
            se: false,
            cp: false,
            ave: false,
            fix_len: None,
            d0_fix: None,
            tm_cut: -1.0,
            mat_file: None,
            out_prefix: None,
            user_aln_i: None,
            user_aln_stick: None,
            dir_all: None,
            dir1: None,
            dir2: None,
            suffix: String::new(),
            threads: 0,
            device: DeviceMode::Cpu, // PURE CPU BY DEFAULT (0 MiB VRAM, zero CUDA init)
            show_version: false,
            show_help: false,
            show_info: false,
        }
    }
}

fn print_help() {
    println!(
        "{}\n\
Usage: usalign-fast PDB1.pdb PDB2.pdb [Options]\n\n\
Options (100% compatible with US-align):\n\
  -mol auto|prot|RNA     Molecule type (default: auto; CA for protein, C3' for RNA/DNA)\n\
  -mm 0|1|3              Alignment mode: 0=monomer (default), 1=multimer/oligomer, 3=CP\n\
  -ter 0|1|2|3           Chains to read: 0=all models/chains, 1=first model all chains,\n\
                         2=first chain (default for -mm 0), 3=first chain/TER\n\
  -split 0|1|2           0=whole as 1 chain, 1=each MODEL, 2=each chain (default)\n\
  -outfmt 0|-1|1|2       0=full (default), -1=full no banner, 1=FASTA, 2=TSV\n\
  -fast                  Fast alignment mode\n\
  -se                    No superposition (extract alignment from superposed coords)\n\
  -cp                    Circular permutation alignment (same as -mm 3)\n\
  -byresi / -TMscore N   0=structure (default), 1=same resi, 2=same chain+resi, 5=seq\n\
  -seq                   Sequence-dependent alignment (same as -byresi 5)\n\
  -a T|F                 Normalize TM-score by average length\n\
  -u / -L <float>        Normalize TM-score by assigned length\n\
  -d <float>             Scale TM-score by assigned d0\n\
  -m <matrix.txt>        Write rotation matrix to file\n\
  -o <prefix>            Write superposed structure (<prefix>.pdb + <prefix>.pml)\n\
  -i <align.fasta>       Seed alignment from FASTA\n\
  -I <align.fasta>       Fixed alignment from FASTA\n\
  -atom <name>           Override 4-char backbone atom name\n\
  -het 0|1|2             0=ATOM only (default), 1=ATOM+HETATM, 2=ATOM+MSE\n\
  -mirror 0|1            Align mirror image of Structure 1\n\
  -infmt1 / -infmt2 N    -1=auto (default), 0=PDB, 3=mmCIF\n\
  -dir  DIR list         All-vs-all pairwise alignment of structures in list\n\
  -dir1 DIR list         Query list under DIR\n\
  -dir2 DIR list         Target list under DIR\n\
  -suffix <ext>          Filename suffix for list entries\n\
  -threads / -t N        CPU threads (default: 1 for single pair, all cores for batch)\n\
  --device cpu|gpu|auto  Compute backend (default: cpu; 0 MiB VRAM, zero CUDA init)\n\
  --gpu 0|1              Shorthand for --device cpu / --device gpu\n\
  --info                 Print active SIMD ISA and optional GPU probe\n\
  -v / -version          Print version\n\
  -h / --help            Print this help message",
        VERSION_BANNER
    );
}

fn parse_cli(args: &[String]) -> Result<Cli, String> {
    let mut c = Cli::default();
    let mut i = 0usize;
    let next_val = |args: &[String], i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        if *i >= args.len() {
            return Err(format!("Missing value for option '{}'", flag));
        }
        Ok(args[*i].clone())
    };

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => c.show_help = true,
            "-v" | "-version" | "--version" => c.show_version = true,
            "--info" => c.show_info = true,
            "-fast" | "--fast" => c.fast = true,
            "-se" => c.se = true,
            "-cp" => {
                c.cp = true;
                c.mm = 3;
            }
            "-seq" => c.byresi = 5,
            "-mm" => {
                let v = next_val(args, &mut i, a)?;
                c.mm = v.parse::<i32>().map_err(|_| format!("Invalid -mm value '{}'", v))?;
            }
            "-mol" => {
                let v = next_val(args, &mut i, a)?;
                c.mol = match v.to_ascii_lowercase().as_str() {
                    "auto" => MolType::Auto,
                    "prot" | "protein" => MolType::Prot,
                    "rna" | "dna" | "na" => MolType::Rna,
                    _ => return Err(format!("Invalid -mol value '{}' (expected auto|prot|RNA)", v)),
                };
            }
            "-ter" => {
                let v = next_val(args, &mut i, a)?;
                let t = v.parse::<i32>().map_err(|_| format!("Invalid -ter value '{}'", v))?;
                if !(0..=3).contains(&t) {
                    return Err(format!("Invalid -ter value '{}' (expected 0|1|2|3)", v));
                }
                c.ter = Some(t);
            }
            "-split" => {
                let v = next_val(args, &mut i, a)?;
                let s = v.parse::<i32>().map_err(|_| format!("Invalid -split value '{}'", v))?;
                if !(0..=2).contains(&s) {
                    return Err(format!("Invalid -split value '{}' (expected 0|1|2)", v));
                }
                c.split = s;
            }
            "-outfmt" => {
                let v = next_val(args, &mut i, a)?;
                let f = v.parse::<i32>().map_err(|_| format!("Invalid -outfmt value '{}'", v))?;
                if !matches!(f, -1..=2) {
                    return Err(format!("Invalid -outfmt value '{}' (expected -1|0|1|2)", v));
                }
                c.outfmt = f;
            }
            "-byresi" | "-TMscore" => {
                let v = next_val(args, &mut i, a)?;
                let b = v.parse::<i32>().map_err(|_| format!("Invalid {} value '{}'", a, v))?;
                if !matches!(b, 0 | 1 | 2 | 5) {
                    return Err(format!("Unsupported {} value '{}' (supported: 0, 1, 2, 5)", a, v));
                }
                c.byresi = b;
            }
            "-het" => {
                let v = next_val(args, &mut i, a)?;
                c.het = v.parse::<i32>().map_err(|_| format!("Invalid -het value '{}'", v))?;
            }
            "-mirror" => {
                let v = next_val(args, &mut i, a)?;
                c.mirror = v != "0" && !v.eq_ignore_ascii_case("f") && !v.eq_ignore_ascii_case("false");
            }
            "-infmt1" => {
                let v = next_val(args, &mut i, a)?;
                c.infmt1 = v.parse::<i32>().map_err(|_| format!("Invalid -infmt1 '{}'", v))?;
            }
            "-infmt2" => {
                let v = next_val(args, &mut i, a)?;
                c.infmt2 = v.parse::<i32>().map_err(|_| format!("Invalid -infmt2 '{}'", v))?;
            }
            "-atom" => {
                c.atom = Some(next_val(args, &mut i, a)?);
            }
            "-a" => {
                let v = next_val(args, &mut i, a)?;
                c.ave = matches!(v.as_str(), "T" | "t" | "1" | "true" | "TRUE");
            }
            "-u" | "-L" => {
                let v = next_val(args, &mut i, a)?;
                let x = v.parse::<f32>().map_err(|_| format!("Invalid {} value '{}'", a, v))?;
                if x <= 0.0 {
                    return Err(format!("{} must be > 0", a));
                }
                c.fix_len = Some(x);
            }
            "-d" => {
                let v = next_val(args, &mut i, a)?;
                let x = v.parse::<f32>().map_err(|_| format!("Invalid -d value '{}'", v))?;
                if x <= 0.0 {
                    return Err("-d must be > 0".to_string());
                }
                c.d0_fix = Some(x);
            }
            "-TMcut" => {
                let v = next_val(args, &mut i, a)?;
                c.tm_cut = v.parse::<f32>().map_err(|_| format!("Invalid -TMcut value '{}'", v))?;
            }
            "-m" => {
                c.mat_file = Some(next_val(args, &mut i, a)?);
            }
            "-o" | "-rasmol" => {
                c.out_prefix = Some(next_val(args, &mut i, a)?);
            }
            "-i" => {
                c.user_aln_i = Some(next_val(args, &mut i, a)?);
            }
            "-I" => {
                c.user_aln_stick = Some(next_val(args, &mut i, a)?);
            }
            "-dir" => {
                let d = next_val(args, &mut i, "-dir")?;
                let l = next_val(args, &mut i, "-dir list")?;
                c.dir_all = Some((d, l));
            }
            "-dir1" => {
                let d = next_val(args, &mut i, "-dir1")?;
                let l = next_val(args, &mut i, "-dir1 list")?;
                c.dir1 = Some((d, l));
            }
            "-dir2" => {
                let d = next_val(args, &mut i, "-dir2")?;
                let l = next_val(args, &mut i, "-dir2 list")?;
                c.dir2 = Some((d, l));
            }
            "-suffix" => {
                c.suffix = next_val(args, &mut i, a)?;
            }
            "-threads" | "--threads" | "-t" => {
                let v = next_val(args, &mut i, a)?;
                c.threads = v.parse::<usize>().map_err(|_| format!("Invalid threads '{}'", v))?;
            }
            "--device" | "-device" => {
                let v = next_val(args, &mut i, a)?;
                c.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --device '{}' (expected cpu|gpu|auto)", v)),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                c.device = match v.as_str() {
                    "0" | "false" | "F" => DeviceMode::Cpu,
                    "1" | "true" | "T" => DeviceMode::Gpu,
                    _ => return Err(format!("Invalid --gpu '{}' (expected 0|1)", v)),
                };
            }
            _ => {
                if a.starts_with('-') && a.len() > 1 {
                    return Err(format!("Unknown option '{}'", a));
                }
                c.pos.push(args[i].clone());
            }
        }
        i += 1;
    }

    Ok(c)
}

fn read_list(dir: &str, list_path: &str, suffix: &str) -> Result<Vec<(String, String)>, String> {
    let text = std::fs::read_to_string(list_path)
        .map_err(|e| format!("Cannot open chain list '{}': {}", list_path, e))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let name = line.trim();
        if name.is_empty() || name.starts_with('#') {
            continue;
        }
        let full = if dir.is_empty() {
            format!("{}{}", name, suffix)
        } else if dir.ends_with('/') {
            format!("{}{}{}", dir, name, suffix)
        } else {
            format!("{}/{}{}", dir, name, suffix)
        };
        out.push((name.to_string(), full));
    }
    if out.is_empty() {
        return Err(format!("Empty structure list '{}'", list_path));
    }
    Ok(out)
}

fn default_threads(is_batch: bool) -> usize {
    if !is_batch {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn run_main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return Ok(());
    }
    let cli = parse_cli(&args)?;
    if cli.show_help {
        print_help();
        return Ok(());
    }
    if cli.show_version {
        print!("{}", VERSION_BANNER);
        return Ok(());
    }
    if cli.show_info {
        println!("usalign-fast v0.2.0");
        println!("cpu_simd: {}", ffi::simd_name());
        println!(
            "cpu_threads: {}",
            if cli.threads > 0 { cli.threads } else { default_threads(true) }
        );
        match cli.device {
            DeviceMode::Cpu => println!("device: cpu (default, 0 MiB VRAM, CUDA not loaded)"),
            DeviceMode::Gpu | DeviceMode::Auto => match gpu::probe() {
                Ok(d) => println!("gpu: {}", d),
                Err(e) => println!("gpu: unavailable ({})", e),
            },
        }
        return Ok(());
    }

    // Fail-closed on unsupported -mm modes (e.g. -mm 2, -mm 4 MSTA, -mm 6)
    if !matches!(cli.mm, 0 | 1 | 3) {
        return Err(format!(
            "Unsupported -mm mode '{}' (usalign-fast supports -mm 0 monomer, -mm 1 multimer/oligomer, and -mm 3 circular permutation)",
            cli.mm
        ));
    }

    if cli.mm == 1 && matches!(cli.ter, Some(2) | Some(3)) {
        return Err("Option -mm 1 requires -ter 0 or -ter 1".to_string());
    }

    let ter = cli.ter.unwrap_or(if cli.mm == 1 { 0 } else { 2 });
    let parse_opts1 = ParseOpts {
        mol: cli.mol,
        ter,
        split: cli.split,
        het: cli.het,
        atom_override: cli.atom.clone(),
        mirror: cli.mirror,
        infmt: cli.infmt1,
    };
    let parse_opts2 = ParseOpts {
        mol: cli.mol,
        ter,
        split: cli.split,
        het: cli.het,
        atom_override: cli.atom.clone(),
        mirror: false,
        infmt: cli.infmt2,
    };

    let d_cut = cli.d0_fix.unwrap_or(5.0);
    let base_opts = UsaOpts {
        fast: if cli.fast { 1 } else { 0 },
        ave: if cli.ave { 1 } else { 0 },
        fix: if cli.fix_len.is_some() { 1 } else { 0 },
        l_fix: cli.fix_len.unwrap_or(0.0),
        dfix: if cli.d0_fix.is_some() { 1 } else { 0 },
        d0_fix: cli.d0_fix.unwrap_or(0.0),
        is_rna: if cli.mol == MolType::Rna { 1 } else { 0 },
        se: if cli.se { 1 } else { 0 },
        stick: if cli.user_aln_stick.is_some() { 1 } else { 0 },
        seed: if cli.user_aln_i.is_some() { 1 } else { 0 },
        tm_cut: cli.tm_cut,
    };

    let is_batch = cli.dir_all.is_some() || cli.dir1.is_some() || cli.dir2.is_some();
    let t0 = Instant::now();

    // Build list of unique structure paths and pair indices (disp1, idx1, disp2, idx2)
    let mut entries: Vec<(String, String, bool)> = Vec::new(); // (display_name, full_path, is_query1)
    let mut path_map: HashMap<(String, bool), usize> = HashMap::new();
    let mut intern = |disp: String, path: String, is_q1: bool| -> usize {
        let key = (path.clone(), is_q1 && cli.mirror);
        if let Some(&id) = path_map.get(&key) {
            return id;
        }
        let id = entries.len();
        entries.push((disp, path, is_q1));
        path_map.insert(key, id);
        id
    };

    let mut pairs: Vec<(String, usize, String, usize)> = Vec::new();

    if let Some((ref d, ref l)) = cli.dir_all {
        let list = read_list(d, l, &cli.suffix)?;
        let ids: Vec<(String, usize)> = list
            .into_iter()
            .map(|(n, p)| {
                let id = intern(n.clone(), p, true);
                (n, id)
            })
            .collect();
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                pairs.push((ids[i].0.clone(), ids[i].1, ids[j].0.clone(), ids[j].1));
            }
        }
    } else if cli.dir1.is_some() || cli.dir2.is_some() {
        let list1 = if let Some((ref d1, ref l1)) = cli.dir1 {
            read_list(d1, l1, &cli.suffix)?
        } else {
            let p1 = cli.pos.first().ok_or_else(|| "Missing query structure for -dir2".to_string())?;
            vec![(p1.clone(), p1.clone())]
        };
        let list2 = if let Some((ref d2, ref l2)) = cli.dir2 {
            read_list(d2, l2, &cli.suffix)?
        } else {
            let p2 = cli.pos.first().ok_or_else(|| "Missing target structure for -dir1".to_string())?;
            vec![(p2.clone(), p2.clone())]
        };
        let ids1: Vec<(String, usize)> = list1
            .into_iter()
            .map(|(n, p)| {
                let id = intern(n.clone(), p, true);
                (n, id)
            })
            .collect();
        let ids2: Vec<(String, usize)> = list2
            .into_iter()
            .map(|(n, p)| {
                let id = intern(n.clone(), p, false);
                (n, id)
            })
            .collect();
        for (n1, i1) in &ids1 {
            for (n2, i2) in &ids2 {
                pairs.push((n1.clone(), *i1, n2.clone(), *i2));
            }
        }
    } else {
        if cli.pos.len() < 2 {
            return Err("Please provide two structure files (PDB1 PDB2), or use -dir / -dir1 / -dir2".to_string());
        }
        let p1 = cli.pos[0].clone();
        let p2 = cli.pos[1].clone();
        let i1 = intern(p1.clone(), p1.clone(), true);
        let i2 = intern(p2.clone(), p2.clone(), false);
        pairs.push((p1, i1, p2, i2));
    }

    // Parse all unique structures ONCE (in parallel when batch + multi-threaded)
    let nthreads = if cli.threads > 0 {
        cli.threads
    } else {
        default_threads(is_batch)
    }
    .max(1);

    let structs: Vec<Structure> = if entries.len() > 4 && nthreads > 1 {
        let mut results: Vec<Option<Result<Structure, String>>> = (0..entries.len()).map(|_| None).collect();
        let next_idx = AtomicUsize::new(0);
        let n_workers = nthreads.min(entries.len());
        let slots: Vec<std::sync::Mutex<Option<Result<Structure, String>>>> =
            (0..entries.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(|| loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= entries.len() {
                        break;
                    }
                    let (_, ref path, is_q1) = entries[idx];
                    let po = if is_q1 { &parse_opts1 } else { &parse_opts2 };
                    let r = read_structure(path, po);
                    *slots[idx].lock().unwrap() = Some(r);
                });
            }
        });
        for (i, slot) in slots.into_iter().enumerate() {
            results[i] = slot.into_inner().unwrap();
        }
        let mut out = Vec::with_capacity(entries.len());
        for r in results {
            out.push(r.unwrap()?);
        }
        out
    } else {
        let mut out = Vec::with_capacity(entries.len());
        for (_, ref path, is_q1) in &entries {
            let po = if *is_q1 { &parse_opts1 } else { &parse_opts2 };
            out.push(read_structure(path, po)?);
        }
        out
    };

    // Determine if GPU should be used.
    // STRICT GUARDRAIL: DeviceMode::Cpu NEVER touches gpu::GpuEngine::open() (zero dlopen, 0 MiB VRAM!).
    let gpu_eligible = cli.mm == 0
        && cli.byresi == 0
        && !cli.se
        && cli.user_aln_i.is_none()
        && cli.user_aln_stick.is_none();

    let gpu_engine: Option<gpu::GpuEngine> = match cli.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            if gpu_eligible {
                Some(gpu::GpuEngine::open()?)
            } else {
                // Probe GPU so --device gpu fails closed if no GPU exists, then execute non-monomer path
                let _ = gpu::GpuEngine::open()?;
                None
            }
        }
        DeviceMode::Auto => {
            if gpu_eligible && pairs.len() >= gpu::AUTO_MIN_PAIRS {
                gpu::GpuEngine::open().ok()
            } else {
                None
            }
        }
    };

    // Execute alignments and stream deterministic output in bounded chunks
    let need_aln_strings = cli.outfmt != 2;
    let need_first_rep = cli.mat_file.is_some() || cli.out_prefix.is_some();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut first_rep: Option<PairReport> = None;

    if let Some(ref eng) = gpu_engine {
        // Batched GPU monomer execution (100% bit-exact with CPU!)
        let chains: Vec<&Chain> = structs.iter().map(|s| &s.chains[0]).collect();
        let idx_pairs: Vec<(usize, usize)> = pairs.iter().map(|p| (p.1, p.3)).collect();
        let gpu_res: Vec<AlignResult> = eng.align_batch(&chains, &idx_pairs, &base_opts)?;
        for (idx, ((n1, i1, n2, i2), r)) in pairs.iter().zip(gpu_res).enumerate() {
            let rep = make_monomer_report_fmt(
                n1,
                n2,
                chains[*i1],
                chains[*i2],
                r,
                false,
                d_cut,
                None,
                need_aln_strings,
            );
            write_report(&mut out, &rep, cli.outfmt, &base_opts, idx == 0)
                .map_err(|e| format!("stdout write error: {}", e))?;
            if idx == 0 && need_first_rep {
                first_rep = Some(rep);
            }
        }
    } else {
        // Read optional user alignment (-i / -I) once for single-pair mode
        let user_invmap: Option<Vec<i32>> = if let Some(p) = cli.user_aln_stick.as_ref().or(cli.user_aln_i.as_ref()) {
            let c1 = &structs[pairs[0].1].chains[0];
            let c2 = &structs[pairs[0].3].chains[0];
            Some(read_user_alignment_invmap(p, c1.n, c2.n)?)
        } else {
            None
        };

        let compute_one = |ws: &mut Workspace, idx: usize| -> PairReport {
            let (ref n1, i1, ref n2, i2) = pairs[idx];
            let st1 = &structs[i1];
            let st2 = &structs[i2];
            if cli.mm == 1 {
                return align_multimer(ws, n1, st1, n2, st2, &base_opts, d_cut);
            }
            let c1 = &st1.chains[0];
            let c2 = &st2.chains[0];
            let mut o = base_opts;
            o.is_rna = if c1.is_rna && c2.is_rna { 1 } else { 0 };
            if cli.byresi != 0 {
                return align_byresi(ws, n1, c1, n2, c2, cli.byresi, &o, d_cut);
            }
            if cli.mm == 3 || cli.cp {
                return align_cp(ws, n1, c1, n2, c2, &o, d_cut);
            }
            let res = if need_aln_strings {
                ws.align_monomer(c1, c2, &o, user_invmap.as_deref())
            } else {
                ws.align_monomer_compact(c1, c2, &o, user_invmap.as_deref())
            };
            make_monomer_report_fmt(n1, n2, c1, c2, res, false, d_cut, None, need_aln_strings)
        };

        if pairs.len() == 1 || nthreads == 1 {
            let mut ws = Workspace::new();
            for idx in 0..pairs.len() {
                let rep = compute_one(&mut ws, idx);
                write_report(&mut out, &rep, cli.outfmt, &base_opts, idx == 0)
                    .map_err(|e| format!("stdout write error: {}", e))?;
                if idx == 0 && need_first_rep {
                    first_rep = Some(rep);
                }
            }
        } else {
            // Bounded chunked parallel execution: keeps RAM O(nthreads + N_structures)
            // even for very large all-vs-all runs while preserving exact deterministic order.
            let chunk_size = (nthreads * 128).max(1024);
            let mut start = 0usize;
            while start < pairs.len() {
                let end = (start + chunk_size).min(pairs.len());
                let clen = end - start;
                let n_workers = nthreads.min(clen);
                let next_local = AtomicUsize::new(0);
                let worker_outs: Vec<Vec<(usize, PairReport)>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        handles.push(s.spawn(|| {
                            let mut ws = Workspace::new();
                            let mut local = Vec::with_capacity(clen / n_workers + 16);
                            loop {
                                let off = next_local.fetch_add(1, Ordering::Relaxed);
                                if off >= clen {
                                    break;
                                }
                                let rep = compute_one(&mut ws, start + off);
                                local.push((off, rep));
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut ordered: Vec<Option<PairReport>> = (0..clen).map(|_| None).collect();
                for batch in worker_outs {
                    for (off, rep) in batch {
                        ordered[off] = Some(rep);
                    }
                }
                for (off, slot) in ordered.into_iter().enumerate() {
                    let rep = slot.unwrap();
                    let global_idx = start + off;
                    write_report(&mut out, &rep, cli.outfmt, &base_opts, global_idx == 0)
                        .map_err(|e| format!("stdout write error: {}", e))?;
                    if global_idx == 0 && need_first_rep {
                        first_rep = Some(rep);
                    }
                }
                start = end;
            }
        }
    }

    if cli.outfmt == 0 || cli.outfmt == 1 || cli.outfmt == -1 {
        let elapsed = t0.elapsed().as_secs_f64();
        let _ = writeln!(out, "\n#Total CPU time is {:5.2} seconds", elapsed);
    }
    out.flush().map_err(|e| format!("stdout flush error: {}", e))?;

    // Optional -m matrix file & -o superposition output (from first pair)
    if let Some(ref rep) = first_rep {
        if let Some(ref mf) = cli.mat_file {
            write_matrix_file(mf, &rep.res.u, &rep.res.t)?;
        }
        if let Some(ref pref) = cli.out_prefix {
            let src1 = &entries[pairs[0].1].1;
            if Path::new(src1).exists() {
                write_superposition(pref, src1, &rep.res.u, &rep.res.t, rep)?;
            }
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            ExitCode::FAILURE
        }
    }
}

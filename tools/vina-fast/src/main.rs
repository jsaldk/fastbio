mod atom;
mod dock;
mod grid;
mod pdbqt;
mod scoring;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dock::{dock_ligand, DockedPose, SearchBox};
use grid::ReceptorGrid;
use pdbqt::{parse_ligands_file, parse_receptor_file, Ligand};

const VERSION: &str = "0.1.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Device {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Tsv,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    ScoreOnly,
    DockBatch,
}

struct Cli {
    receptor: PathBuf,
    ligand: Option<PathBuf>,
    ligand_dir: Option<PathBuf>,
    mode: Mode,
    center: Option<[f64; 3]>,
    size: [f64; 3],
    exhaustiveness: usize,
    num_modes: usize,
    threads: usize,
    seed: u64,
    device: Device,
    format: Format,
    out: Option<PathBuf>,
    bench_repeats: usize,
}

fn print_help() {
    println!(
        "vina-fast {VERSION}\n\
         Clean-room AutoDock Vina scoring, PDBQT parser, spatial grid culling,\n\
         and deterministic batch docking engine (MIT licensed).\n\n\
         USAGE:\n\
           vina-fast --receptor <file.pdbqt> (--ligand <file.pdbqt> | --ligand-dir <dir>) [OPTIONS]\n\n\
         OPTIONS:\n\
           --receptor FILE       Receptor PDBQT file (required)\n\
           --ligand FILE         Ligand PDBQT file (single or multi-MODEL)\n\
           --ligand-dir DIR      Directory of ligand .pdbqt files for batch mode\n\
           --score-only          Score input pose(s) without docking/moving\n\
           --dock-batch          Run Monte-Carlo + BFGS-lite batch docking (default)\n\
           --center-x F          Search box center X (Angstroms)\n\
           --center-y F          Search box center Y (Angstroms)\n\
           --center-z F          Search box center Z (Angstroms)\n\
           --size-x F            Search box size X (default: 20.0)\n\
           --size-y F            Search box size Y (default: 20.0)\n\
           --size-z F            Search box size Z (default: 20.0)\n\
           --exhaustiveness N    Independent MC runs per ligand (default: 8)\n\
           --num-modes N         Max distinct output modes per ligand (default: 9)\n\
           --threads N           Worker threads (default: 1)\n\
           --seed N              Deterministic PRNG seed (default: 0)\n\
           --device cpu|gpu|auto Compute device (default: cpu; gpu falls back to cpu)\n\
           --format tsv|json     Output format (default: tsv)\n\
           --out FILE            Write output to FILE instead of stdout\n\
           --bench-repeats N     Run N timed repeats and report medians to stderr\n\
           -V, --version         Print version and exit\n\
           -h, --help            Print help and exit"
    );
}

fn next_val(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_f64_flag(s: &str, flag: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("invalid float '{s}' for {flag}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float '{s}' for {flag}"));
    }
    Ok(v)
}

fn parse_usize_flag(s: &str, flag: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|_| format!("invalid integer '{s}' for {flag}"))
}

fn parse_args() -> Result<Option<Cli>, String> {
    let mut receptor: Option<PathBuf> = None;
    let mut ligand: Option<PathBuf> = None;
    let mut ligand_dir: Option<PathBuf> = None;
    let mut mode = Mode::DockBatch;
    let mut cx: Option<f64> = None;
    let mut cy: Option<f64> = None;
    let mut cz: Option<f64> = None;
    let mut size = [20.0, 20.0, 20.0];
    let mut exhaustiveness = 8usize;
    let mut num_modes = 9usize;
    let mut threads = 1usize;
    let mut seed = 0u64;
    let mut device = Device::Cpu;
    let mut format = Format::Tsv;
    let mut out: Option<PathBuf> = None;
    let mut bench_repeats = 1usize;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("vina-fast {VERSION}");
                return Ok(None);
            }
            "--receptor" => receptor = Some(PathBuf::from(next_val(&mut args, "--receptor")?)),
            "--ligand" => ligand = Some(PathBuf::from(next_val(&mut args, "--ligand")?)),
            "--ligand-dir" => ligand_dir = Some(PathBuf::from(next_val(&mut args, "--ligand-dir")?)),
            "--score-only" => mode = Mode::ScoreOnly,
            "--dock-batch" => mode = Mode::DockBatch,
            "--center-x" => cx = Some(parse_f64_flag(&next_val(&mut args, "--center-x")?, "--center-x")?),
            "--center-y" => cy = Some(parse_f64_flag(&next_val(&mut args, "--center-y")?, "--center-y")?),
            "--center-z" => cz = Some(parse_f64_flag(&next_val(&mut args, "--center-z")?, "--center-z")?),
            "--size-x" => size[0] = parse_f64_flag(&next_val(&mut args, "--size-x")?, "--size-x")?,
            "--size-y" => size[1] = parse_f64_flag(&next_val(&mut args, "--size-y")?, "--size-y")?,
            "--size-z" => size[2] = parse_f64_flag(&next_val(&mut args, "--size-z")?, "--size-z")?,
            "--exhaustiveness" => {
                exhaustiveness = parse_usize_flag(&next_val(&mut args, "--exhaustiveness")?, "--exhaustiveness")?.max(1);
            }
            "--num-modes" => {
                num_modes = parse_usize_flag(&next_val(&mut args, "--num-modes")?, "--num-modes")?.max(1);
            }
            "--threads" => {
                threads = parse_usize_flag(&next_val(&mut args, "--threads")?, "--threads")?.max(1);
            }
            "--seed" => {
                let s = next_val(&mut args, "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid seed '{s}'"))?;
            }
            "--device" => {
                let s = next_val(&mut args, "--device")?;
                device = match s.as_str() {
                    "cpu" => Device::Cpu,
                    "gpu" => Device::Gpu,
                    "auto" => Device::Auto,
                    other => return Err(format!("invalid --device '{other}' (expected cpu|gpu|auto)")),
                };
            }
            "--format" => {
                let s = next_val(&mut args, "--format")?;
                format = match s.as_str() {
                    "tsv" => Format::Tsv,
                    "json" => Format::Json,
                    other => return Err(format!("invalid --format '{other}' (expected tsv|json)")),
                };
            }
            "--out" => out = Some(PathBuf::from(next_val(&mut args, "--out")?)),
            "--bench-repeats" => {
                bench_repeats = parse_usize_flag(&next_val(&mut args, "--bench-repeats")?, "--bench-repeats")?.max(1);
            }
            other => return Err(format!("unknown option: {other}")),
        }
    }

    let receptor = receptor.ok_or_else(|| "missing required --receptor <file.pdbqt>".to_string())?;
    if ligand.is_none() && ligand_dir.is_none() {
        return Err("missing required --ligand <file.pdbqt> or --ligand-dir <dir>".to_string());
    }
    if size[0] <= 0.0 || size[1] <= 0.0 || size[2] <= 0.0 {
        return Err("search box sizes must be > 0".to_string());
    }
    let center = match (cx, cy, cz) {
        (Some(x), Some(y), Some(z)) => Some([x, y, z]),
        (None, None, None) => None,
        _ => return Err("specify all three of --center-x, --center-y, --center-z or none".to_string()),
    };

    Ok(Some(Cli {
        receptor,
        ligand,
        ligand_dir,
        mode,
        center,
        size,
        exhaustiveness,
        num_modes,
        threads,
        seed,
        device,
        format,
        out,
        bench_repeats,
    }))
}

fn load_ligands(cli: &Cli) -> Result<Vec<Ligand>, String> {
    let mut all = Vec::new();
    if let Some(ref path) = cli.ligand {
        all.extend(parse_ligands_file(path)?);
    }
    if let Some(ref dir) = cli.ligand_dir {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("failed to read ligand dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdbqt"))
            })
            .collect();
        files.sort();
        for f in files {
            all.extend(parse_ligands_file(&f)?);
        }
    }
    if all.is_empty() {
        return Err("no ligand structures loaded".to_string());
    }
    Ok(all)
}

fn run_batch(
    grid: &ReceptorGrid,
    ligands: &[Ligand],
    sbox: &SearchBox,
    cli: &Cli,
) -> Vec<(String, Vec<DockedPose>)> {
    let n = ligands.len();
    let n_threads = cli.threads.min(n).max(1);
    let next_idx = AtomicUsize::new(0);
    let mut slots: Vec<Option<Vec<DockedPose>>> = (0..n).map(|_| None).collect();

    if n_threads == 1 {
        for (i, lig) in ligands.iter().enumerate() {
            slots[i] = Some(eval_one(grid, lig, sbox, cli, i));
        }
    } else {
        // Split mutable slots across threads using atomic work stealing via a mutex-free
        // per-thread result bucket collected after join.
        let buckets: Vec<Vec<(usize, Vec<DockedPose>)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_idx = &next_idx;
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let poses = eval_one(grid, &ligands[i], sbox, cli, i);
                        local.push((i, poses));
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("worker thread panicked"))
                .collect()
        });
        for bucket in buckets {
            for (i, poses) in bucket {
                slots[i] = Some(poses);
            }
        }
    }

    ligands
        .iter()
        .zip(slots)
        .map(|(lig, p)| (lig.name.clone(), p.unwrap_or_default()))
        .collect()
}

fn eval_one(
    grid: &ReceptorGrid,
    lig: &Ligand,
    sbox: &SearchBox,
    cli: &Cli,
    lig_idx: usize,
) -> Vec<DockedPose> {
    match cli.mode {
        Mode::ScoreOnly => {
            let coords = lig.coords();
            let score = grid.score_pose(lig, &coords);
            vec![DockedPose {
                mode: 1,
                score,
                rmsd_lb: 0.0,
                coords,
            }]
        }
        Mode::DockBatch => dock_ligand(
            grid,
            lig,
            sbox,
            cli.exhaustiveness,
            cli.num_modes,
            cli.seed,
            lig_idx,
        ),
    }
}

fn write_tsv(results: &[(String, Vec<DockedPose>)], w: &mut impl Write) -> Result<(), String> {
    writeln!(
        w,
        "ligand\tmode\taffinity_kcal_mol\tinter_kcal_mol\tintra_kcal_mol\tgauss1\tgauss2\trepulsion\thydrophobic\thydrogen\tnum_rot\trmsd_lb"
    )
    .map_err(|e| e.to_string())?;
    for (name, poses) in results {
        for p in poses {
            let s = &p.score;
            let t = &s.terms;
            writeln!(
                w,
                "{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{:.3}",
                name,
                p.mode,
                s.affinity,
                s.inter,
                s.intra,
                t.gauss1,
                t.gauss2,
                t.repulsion,
                t.hydrophobic,
                t.hydrogen,
                s.num_rot,
                p.rmsd_lb,
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn write_json(
    results: &[(String, Vec<DockedPose>)],
    device_used: &str,
    cli: &Cli,
    w: &mut impl Write,
) -> Result<(), String> {
    writeln!(
        w,
        "{{\n  \"version\": \"{VERSION}\",\n  \"device\": \"{device_used}\",\n  \"seed\": {},\n  \"threads\": {},\n  \"results\": [",
        cli.seed, cli.threads
    )
    .map_err(|e| e.to_string())?;
    let mut first = true;
    for (name, poses) in results {
        for p in poses {
            let comma = if first { "" } else { "," };
            first = false;
            let s = &p.score;
            let t = &s.terms;
            writeln!(
                w,
                "{comma}\n    {{\"ligand\":\"{}\",\"mode\":{},\"affinity\":{:.6},\"inter\":{:.6},\"intra\":{:.6},\"gauss1\":{:.6},\"gauss2\":{:.6},\"repulsion\":{:.6},\"hydrophobic\":{:.6},\"hydrogen\":{:.6},\"num_rot\":{},\"rmsd_lb\":{:.3}}}",
                name,
                p.mode,
                s.affinity,
                s.inter,
                s.intra,
                t.gauss1,
                t.gauss2,
                t.repulsion,
                t.hydrophobic,
                t.hydrogen,
                s.num_rot,
                p.rmsd_lb,
            )
            .map_err(|e| e.to_string())?;
        }
    }
    writeln!(w, "\n  ]\n}}").map_err(|e| e.to_string())?;
    Ok(())
}

fn default_center(grid: &ReceptorGrid) -> [f64; 3] {
    let (lo, hi) = grid.receptor_bounds();
    [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ]
}

fn write_output(
    out_path: Option<&Path>,
    results: &[(String, Vec<DockedPose>)],
    device_used: &str,
    cli: &Cli,
) -> Result<(), String> {
    let mut buf = Vec::with_capacity(results.len() * 128);
    match cli.format {
        Format::Tsv => write_tsv(results, &mut buf)?,
        Format::Json => write_json(results, device_used, cli, &mut buf)?,
    }
    if let Some(p) = out_path {
        fs::write(p, &buf).map_err(|e| format!("failed to write {}: {e}", p.display()))?;
    } else {
        std::io::stdout()
            .write_all(&buf)
            .map_err(|e| format!("stdout write error: {e}"))?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };

    let device_used = match cli.device {
        Device::Cpu => "cpu",
        Device::Auto => {
            eprintln!("vina-fast: device=auto selected cpu (no CUDA kernel compiled in this build)");
            "cpu"
        }
        Device::Gpu => {
            eprintln!("vina-fast: warning: --device gpu requested, but no CUDA kernel is compiled in this build; falling back to cpu");
            "cpu"
        }
    };

    let t_load = Instant::now();
    let receptor = parse_receptor_file(&cli.receptor)?;
    let ligands = load_ligands(&cli)?;
    let t_grid = Instant::now();
    let grid = ReceptorGrid::build(&receptor);
    let grid_ms = t_grid.elapsed().as_secs_f64() * 1000.0;
    let load_ms = (t_grid - t_load).as_secs_f64() * 1000.0;

    let center = cli.center.unwrap_or_else(|| default_center(&grid));
    let sbox = SearchBox {
        center,
        size: cli.size,
    };

    let mut timings_ms = Vec::with_capacity(cli.bench_repeats);
    let mut results = Vec::new();
    for _ in 0..cli.bench_repeats {
        let t0 = Instant::now();
        results = run_batch(&grid, &ligands, &sbox, &cli);
        timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    write_output(cli.out.as_deref(), &results, device_used, &cli)?;

    if cli.bench_repeats > 1 {
        let mut sorted = timings_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median_ms = sorted[sorted.len() / 2];
        let total_poses: usize = results.iter().map(|(_, p)| p.len()).sum();
        let lig_per_s = if median_ms > 0.0 {
            ligands.len() as f64 / (median_ms / 1000.0)
        } else {
            0.0
        };
        let pose_per_s = if median_ms > 0.0 {
            total_poses as f64 / (median_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "vina-fast bench: device={device_used} threads={} ligands={} poses={} load_ms={load_ms:.3} grid_ms={grid_ms:.3} median_ms={median_ms:.3} ligands_per_s={lig_per_s:.1} poses_per_s={pose_per_s:.1}",
            cli.threads, ligands.len(), total_poses
        );
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

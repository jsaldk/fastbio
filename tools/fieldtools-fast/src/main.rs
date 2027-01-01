mod cuda;
mod kernel;
mod output;
mod simd;
mod topology;
mod trajectory;

use cuda::FieldGpu;
use kernel::{compute_fields, compute_fields_stream, Backend, Precision};
use output::{write_results, OutputFormat};
use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;
use topology::Topology;
use trajectory::{Trajectory, TrajectoryStream};

fn print_usage() {
    println!("|------------------------------------------------------------------------------------------------------------|");
    println!("|-------------                       fieldtools-fast (FieldTools Usage)                         -------------|");
    println!("|------------------------------------------------------------------------------------------------------------|");
    println!("|-nc             : Specify trajectory file (.nc NetCDF3, .dcd, .pdb, .pqr)                                   |");
    println!("|-parm           : Specify parameter/topology file (.parm7/.prmtop, .pqr, .pdb)                              |");
    println!("|-out            : Specify output file (.pkl default; .json/.tsv/.csv also supported)                        |");
    println!("|-energy_out     : Optional: Calculate Energies from Fields                                                  |");
    println!("|-target         : Specify target file (Amber masks :RES@ATOM or :RES@A1 :RES@A2)                            |");
    println!("|-solvent        : Optional: Comma separated list of non-protein residues              [default WAT,Na+,Cl- ]|");
    println!("|-exclude_atoms  : Optional: Specify what atoms will be excluded from Field calculation                      |");
    println!("|-TIP4P          : Optional: Recognize TIP4P waters                                    [default False       ]|");
    println!("|-verbose        : Optional: Display additional information                            [default False       ]|");
    println!("|-use_qm_charges : Optional: Specify if qmcharges should be read                       [default False       ]|");
    println!("|-qm_mask        : Optional: Specify qm region (amber selection mask)                                        |");
    println!("|-qm_charges     : Optional: Specify qmcharges file                                                          |");
    println!("|-qm_dict        : Optional: Specify qmdict file                                                             |");
    println!("|-t / --threads  : Optional: Number of CPU worker threads                              [default auto        ]|");
    println!("|--precision     : Optional: fp64 (exact reference, default) or fp32                   [default fp64        ]|");
    println!("|--format        : Optional: auto|pkl|json|tsv|csv                                     [default auto        ]|");
    println!("|--device        : Optional: auto|cuda|cpu (auto = CUDA for large jobs if available)   [default auto        ]|");
    println!("|--gpu           : Optional: CUDA device index                                         [default 0           ]|");
    println!("|------------------------------------------------------------------------------------------------------------|");
}

fn is_truthy(val: &str) -> bool {
    matches!(val.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
}

fn is_falsy_or_none(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "" | "false" | "none" | "0"
    )
}

struct CliArgs {
    nc: PathBuf,
    parm: PathBuf,
    out: PathBuf,
    energy_out: Option<PathBuf>,
    target: PathBuf,
    solvent: Vec<String>,
    exclude_atoms: Option<PathBuf>,
    tip4p: bool,
    verbose: bool,
    use_qm_charges: bool,
    qm_mask: Option<PathBuf>,
    qm_charges: Option<PathBuf>,
    qm_dict: Option<PathBuf>,
    threads: usize,
    precision: Precision,
    format: OutputFormat,
    device: Device,
    gpu_id: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Device {
    Auto,
    Cuda,
    Cpu,
}

/// `--device auto` cost model. Creating a CUDA context costs ~0.5 s per process and the CPU
/// SIMD kernels are fast, so the GPU is only picked when the CPU field pass is predicted to take
/// longer than this many seconds.
const AUTO_GPU_MIN_CPU_SECONDS: f64 = 1.0;
/// Measured single-core CPU cost per (frame, target, atom) term, field + energy (AVX2 / AVX-512).
const CPU_SECONDS_PER_PAIR: f64 = 2.5e-9;

/// Predicted CPU seconds of the field pass on `threads` threads (capped by the CPUs this process
/// may actually run on, e.g. under `taskset` or a cgroup quota).
fn predicted_cpu_seconds(pairs: usize, threads: usize) -> f64 {
    let usable = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    pairs as f64 * CPU_SECONDS_PER_PAIR / threads.min(usable).max(1) as f64
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 || matches!(args[1].as_str(), "-h" | "--help" | "-help") {
        print_usage();
        process::exit(0);
    }

    let mut nc: Option<PathBuf> = None;
    let mut parm: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut energy_out: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;
    let mut solvent = "WAT,Na+,Cl-".to_string();
    let mut exclude_atoms: Option<PathBuf> = None;
    let mut tip4p = false;
    let mut verbose = false;
    let mut use_qm_charges = false;
    let mut qm_mask: Option<PathBuf> = None;
    let mut qm_charges: Option<PathBuf> = None;
    let mut qm_dict: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut precision = Precision::Fp64;
    let mut format = OutputFormat::Auto;
    let mut device = Device::Auto;
    let mut gpu_id = 0i32;

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        if matches!(flag, "-h" | "--help" | "-help") {
            print_usage();
            process::exit(0);
        }
        if is_falsy_or_none(flag) {
            i += 1;
            continue;
        }
        if i + 1 >= args.len() {
            eprintln!("Error! Missing value for option {}", flag);
            process::exit(1);
        }
        let val = &args[i + 1];
        match flag {
            "-nc" | "--nc" => nc = Some(PathBuf::from(val)),
            "-parm" | "--parm" => parm = Some(PathBuf::from(val)),
            "-out" | "--out" => out = Some(PathBuf::from(val)),
            "-energy_out" | "--energy_out" => {
                if !is_falsy_or_none(val) {
                    energy_out = Some(PathBuf::from(val));
                }
            }
            "-target" | "--target" => target = Some(PathBuf::from(val)),
            "-solvent" | "--solvent" => solvent = val.clone(),
            "-exclude_atoms" | "--exclude_atoms" => {
                if !is_falsy_or_none(val) {
                    exclude_atoms = Some(PathBuf::from(val));
                }
            }
            "-TIP4P" | "--TIP4P" | "--tip4p" => tip4p = is_truthy(val),
            "-verbose" | "--verbose" => verbose = is_truthy(val),
            "-use_qm_charges" | "--use_qm_charges" => use_qm_charges = is_truthy(val),
            "-qm_mask" | "--qm_mask" => {
                if !is_falsy_or_none(val) {
                    qm_mask = Some(PathBuf::from(val));
                }
            }
            "-qm_charges" | "--qm_charges" => {
                if !is_falsy_or_none(val) {
                    qm_charges = Some(PathBuf::from(val));
                }
            }
            "-qm_dict" | "--qm_dict" => {
                if !is_falsy_or_none(val) {
                    qm_dict = Some(PathBuf::from(val));
                }
            }
            "-t" | "--threads" => {
                threads = Some(val.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("Error! Invalid thread count: {}", val);
                    process::exit(1);
                }));
            }
            "--precision" => {
                precision = match val.to_ascii_lowercase().as_str() {
                    "fp64" | "f64" | "double" => Precision::Fp64,
                    "fp32" | "f32" | "float" => Precision::Fp32,
                    _ => {
                        eprintln!("Error! Invalid --precision '{}': expected fp64 or fp32", val);
                        process::exit(1);
                    }
                };
            }
            "--format" => {
                format = match val.to_ascii_lowercase().as_str() {
                    "auto" => OutputFormat::Auto,
                    "pkl" | "pickle" => OutputFormat::Pickle,
                    "json" => OutputFormat::Json,
                    "tsv" => OutputFormat::Tsv,
                    "csv" => OutputFormat::Csv,
                    _ => {
                        eprintln!("Error! Invalid --format '{}'", val);
                        process::exit(1);
                    }
                };
            }
            "--device" => {
                device = match val.to_ascii_lowercase().as_str() {
                    "auto" => Device::Auto,
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    _ => {
                        eprintln!("Error! Invalid --device '{}': expected auto, cuda or cpu", val);
                        process::exit(1);
                    }
                };
            }
            "--gpu" => {
                gpu_id = val.parse::<i32>().unwrap_or_else(|_| {
                    eprintln!("Error! Invalid --gpu index: {}", val);
                    process::exit(1);
                });
            }
            _ => {
                eprintln!("Error! {} not a valid option.", flag);
                print_usage();
                process::exit(1);
            }
        }
        i += 2;
    }

    let mut missing = false;
    if nc.is_none() {
        eprintln!("ERROR. Please specify the name of the trajectory file with -nc");
        missing = true;
    }
    if parm.is_none() {
        eprintln!("ERROR. Please specify the name of the parameter file with -parm");
        missing = true;
    }
    if out.is_none() {
        eprintln!("ERROR. Please specify the name of the output file with -out");
        missing = true;
    }
    if target.is_none() {
        eprintln!("ERROR. Please specify the name of the target file with -target.");
        missing = true;
    }
    if use_qm_charges && (qm_charges.is_none() || qm_dict.is_none()) {
        eprintln!("ERROR. -use_qm_charges True requires -qm_charges and -qm_dict");
        missing = true;
    }
    if missing {
        print_usage();
        process::exit(1);
    }

    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32);

    let solvent_vec: Vec<String> = solvent
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    CliArgs {
        nc: nc.unwrap(),
        parm: parm.unwrap(),
        out: out.unwrap(),
        energy_out,
        target: target.unwrap(),
        solvent: solvent_vec,
        exclude_atoms,
        tip4p,
        verbose,
        use_qm_charges,
        qm_mask,
        qm_charges,
        qm_dict,
        threads: threads.unwrap_or(default_threads).max(1),
        precision,
        format,
        device,
        gpu_id,
    }
}

fn main() {
    let t0 = Instant::now();
    let cli = parse_args();

    // Create the CUDA context on a helper thread while the inputs are parsed. In auto mode only
    // when the cost model predicts a long CPU pass (trajectory size ~ 12 bytes per frame-atom).
    let traj_bytes = std::fs::metadata(&cli.nc).map(|m| m.len() as usize).unwrap_or(0);
    let n_target_lines = std::fs::read_to_string(&cli.target)
        .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(1);
    let early_gpu = match cli.device {
        Device::Cpu => false,
        Device::Cuda => true,
        Device::Auto => {
            predicted_cpu_seconds(traj_bytes / 12 * n_target_lines.max(1), cli.threads) >= AUTO_GPU_MIN_CPU_SECONDS
        }
    };
    let gpu_id = cli.gpu_id;
    let gpu_init = if early_gpu {
        Some(std::thread::spawn(move || {
            let t = Instant::now();
            FieldGpu::load(gpu_id).map(|g| (g, t.elapsed().as_secs_f64()))
        }))
    } else {
        None
    };

    let mut topo = Topology::load(&cli.parm).unwrap_or_else(|e| {
        eprintln!("Topology error: {}", e);
        process::exit(1);
    });

    let keep_mask = if cli.tip4p {
        Some(topo.apply_tip4p_filter())
    } else {
        None
    };

    let targets = topo
        .parse_targets(&cli.target, cli.exclude_atoms.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("Target error: {}", e);
            process::exit(1);
        });

    let qm_data = if cli.use_qm_charges {
        let _ = cli.qm_mask.as_ref();
        Some(
            topo.load_qm_charges(
                cli.qm_charges.as_ref().unwrap(),
                cli.qm_dict.as_ref().unwrap(),
            )
            .unwrap_or_else(|e| {
                eprintln!("QM charges error: {}", e);
                process::exit(1);
            }),
        )
    } else {
        None
    };

    // auto: the context was only created when the cost model predicted a long CPU pass; once it
    // exists, using it is the faster choice.
    let want_gpu = cli.device != Device::Cpu;
    let gpu = match gpu_init {
        Some(h) => match h.join().unwrap_or_else(|_| Err("CUDA init thread panicked".into())) {
            Ok(g) => Some(g),
            Err(e) if cli.device == Device::Cuda => {
                eprintln!("Error! --device cuda: no usable CUDA backend: {}", e);
                process::exit(1);
            }
            Err(e) => {
                if cli.verbose {
                    eprintln!("fieldtools-fast: CUDA unavailable, using CPU ({})", e);
                }
                None
            }
        },
        None => None,
    };

    let use_cpu_stream = !(want_gpu && gpu.is_some());
    let stream_opt = if use_cpu_stream {
        TrajectoryStream::open(&cli.nc, keep_mask.as_deref()).unwrap_or_else(|e| {
            eprintln!("Trajectory error: {}", e);
            process::exit(1);
        })
    } else {
        None
    };

    let (results, n_frames, compute_s) = if let Some(ref stream) = stream_opt {
        if stream.n_atoms() != topo.n_atoms() {
            eprintln!(
                "Error! Trajectory atom count ({}) != Topology atom count ({})",
                stream.n_atoms(),
                topo.n_atoms()
            );
            process::exit(1);
        }
        if cli.verbose {
            eprintln!(
                "fieldtools-fast: device cpu ({}, {} threads)",
                simd::SimdBackend::detect().name(),
                cli.threads
            );
        }
        let t_compute = Instant::now();
        let res = compute_fields_stream(
            &topo,
            stream,
            &targets,
            &cli.solvent,
            qm_data.as_ref(),
            cli.energy_out.is_some(),
            cli.precision,
            cli.threads,
        )
        .unwrap_or_else(|e| {
            eprintln!("Error! {}", e);
            process::exit(1);
        });
        (res, stream.n_frames(), t_compute.elapsed().as_secs_f64())
    } else {
        let traj = Trajectory::load(&cli.nc, keep_mask.as_deref(), cli.threads).unwrap_or_else(|e| {
            eprintln!("Trajectory error: {}", e);
            process::exit(1);
        });

        if traj.n_atoms != topo.n_atoms() {
            eprintln!(
                "Error! Trajectory atom count ({}) != Topology atom count ({})",
                traj.n_atoms,
                topo.n_atoms()
            );
            process::exit(1);
        }

        let t_compute = Instant::now();
        let mut results = None;
        if let (true, Some((g, init_s))) = (want_gpu, gpu.as_ref()) {
            match compute_fields(
                &topo,
                &traj,
                &targets,
                &cli.solvent,
                qm_data.as_ref(),
                cli.energy_out.is_some(),
                cli.precision,
                Backend::Cuda(g),
            ) {
                Ok(r) => {
                    if cli.verbose {
                        eprintln!(
                            "fieldtools-fast: device cuda ({}, {} SMs, {:.0} GiB, {}) init {:.3}s, GPU {:.3} ms, device buffers {:.1} MiB",
                            g.name,
                            g.sm_count,
                            g.total_mem as f64 / (1u64 << 30) as f64,
                            g.lib,
                            init_s,
                            g.last_ms.get(),
                            g.last_device_bytes() as f64 / 1048576.0
                        );
                    }
                    results = Some(r);
                }
                Err(e) if cli.device == Device::Cuda => {
                    eprintln!("Error! CUDA field computation failed: {}", e);
                    process::exit(1);
                }
                Err(e) => {
                    if cli.verbose {
                        eprintln!("fieldtools-fast: CUDA failed ({}), falling back to CPU", e);
                    }
                }
            }
        }
        let res = match results {
            Some(r) => r,
            None => {
                if cli.verbose {
                    eprintln!(
                        "fieldtools-fast: device cpu ({}, {} threads)",
                        simd::SimdBackend::detect().name(),
                        cli.threads
                    );
                }
                compute_fields(
                    &topo,
                    &traj,
                    &targets,
                    &cli.solvent,
                    qm_data.as_ref(),
                    cli.energy_out.is_some(),
                    cli.precision,
                    Backend::Cpu { threads: cli.threads },
                )
                .unwrap_or_else(|e| {
                    eprintln!("Error! {}", e);
                    process::exit(1);
                })
            }
        };
        (res, traj.frames.len(), t_compute.elapsed().as_secs_f64())
    };
    drop(gpu);
    write_results(
        &cli.out,
        &results.target_names,
        &results.component_names,
        &results.fields,
        cli.format,
        cli.threads,
    )
    .unwrap_or_else(|e| {
        eprintln!("Output error: {}", e);
        process::exit(1);
    });

    if let (Some(ref eout), Some(ref energies)) = (&cli.energy_out, &results.energies) {
        write_results(
            eout,
            &results.target_names,
            &results.component_names,
            energies,
            cli.format,
            cli.threads,
        )
        .unwrap_or_else(|e| {
            eprintln!("Energy output error: {}", e);
            process::exit(1);
        });
    }

    if cli.verbose {
        eprintln!(
            "fieldtools-fast: {} frames, {} atoms, {} targets, {} components; fields {:.3} ms, done in {:.3} ms",
            n_frames,
            topo.n_atoms(),
            targets.len(),
            results.component_names.len(),
            compute_s * 1000.0,
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::Topology;
    use crate::trajectory::{Frame, Trajectory};

    #[test]
    fn test_analytic_point_and_vector_field() {
        // Two-atom system:
        // Atom 0 (target, res 1): at (0, 0, 0), q = +1.0
        // Atom 1 (target2, res 1): at (2, 0, 0), q = 0.0
        // Atom 2 (source, res 2): at (1 + 0.529177249, 0, 0), q = +1.0
        // For vector target (atom 0 -> atom 1): Center = (1, 0, 0), VEC = (1, 0, 0).
        // Distance from Center to Atom 2 = 1 Bohr along +x.
        // Field at Center from +1e at +1 Bohr along +x points in -x, so projection onto +x = -5140.0 MV/cm.
        let bohr = 0.529_177_25_f32;
        let topo = Topology {
            atom_names: vec!["A1".into(), "A2".into(), "S1".into()],
            res_names: vec!["LIG".into(), "LIG".into(), "ASP".into()],
            res_ids: vec!["1".into(), "1".into(), "2".into()],
            charges: vec![1.0, 0.0, 1.0],
        };
        let traj = Trajectory {
            n_atoms: 3,
            frames: vec![Frame {
                xs: vec![0.0, 2.0, 1.0 + bohr],
                ys: vec![0.0, 0.0, 0.0],
                zs: vec![0.0, 0.0, 0.0],
            }],
        };
        let targets = vec![
            topology::Target {
                name: ":1@A1_:1@A2".into(),
                atoms: vec![0, 1],
                excluded_atoms: vec![true, true, false],
            },
            topology::Target {
                name: ":1@A1".into(),
                atoms: vec![0],
                excluded_atoms: vec![true, true, false],
            },
        ];
        let solvent = vec!["WAT".to_string()];
        let res = compute_fields(&topo, &traj, &targets, &solvent, None, true, Precision::Fp64, Backend::Cpu { threads: 2 }).unwrap();

        // Vector field at Center: exact f64 distance from stored f32 coordinate
        let dx_v = ((1.0_f32 + bohr) as f64) - 1.0;
        let expected_vf = -5140.0 / ((dx_v / 0.529177249).powi(2));
        let vf = res.fields[0][0][0];
        assert!((vf - expected_vf).abs() < 1e-10, "got {} expected {}", vf, expected_vf);

        // Point field at Atom 0: distance = (1.0_f32 + bohr) as f64
        let r_bohr = ((1.0_f32 + bohr) as f64) / 0.529177249;
        let expected_pf = -5140.0 / (r_bohr * r_bohr);
        let pf = res.fields[1][0][0];
        assert!((pf - expected_pf).abs() < 1e-10, "got {} expected {}", pf, expected_pf);

        // Energy at Atom 0: 1.0 * 1.0 / r_bohr * 2625.5
        let expected_e = 2625.5 / r_bohr;
        let pe = res.energies.as_ref().unwrap()[1][0][0];
        assert!((pe - expected_e).abs() < 1e-10, "got {} expected {}", pe, expected_e);
    }

    #[test]
    fn test_tip4p_filter() {
        let mut topo = Topology {
            atom_names: vec!["O".into(), "H1".into(), "H2".into(), "EPW".into()],
            res_names: vec!["WAT".into(), "WAT".into(), "WAT".into(), "WAT".into()],
            res_ids: vec!["1".into(), "1".into(), "1".into(), "1".into()],
            charges: vec![0.0, 0.5, 0.5, -1.0],
        };
        let mask = topo.apply_tip4p_filter();
        assert_eq!(mask, vec![false, true, true, true]);
        assert_eq!(topo.n_atoms(), 3);
        assert_eq!(topo.atom_names, vec!["H1", "H2", "EPW"]);
    }

    fn write_test_dcd(path: &std::path::Path, n_atoms: usize, n_frames: usize, with_uc: bool, big_endian: bool) {
        use std::io::Write;
        let enc_u32 = |v: u32| if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        let enc_f32 = |v: f32| if big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut buf = Vec::new();
        buf.extend_from_slice(&enc_u32(84));
        buf.extend_from_slice(b"CORD");
        for i in 0..20usize {
            let val = if i == 10 && with_uc { 1u32 } else if i == 0 { n_frames as u32 } else { 0u32 };
            buf.extend_from_slice(&enc_u32(val));
        }
        buf.extend_from_slice(&enc_u32(84));
        // Title block
        let title = b"TEST DCD";
        buf.extend_from_slice(&enc_u32(title.len() as u32));
        buf.extend_from_slice(title);
        buf.extend_from_slice(&enc_u32(title.len() as u32));
        // Natoms block
        buf.extend_from_slice(&enc_u32(4));
        buf.extend_from_slice(&enc_u32(n_atoms as u32));
        buf.extend_from_slice(&enc_u32(4));
        for f in 0..n_frames {
            if with_uc {
                buf.extend_from_slice(&enc_u32(48));
                buf.extend_from_slice(&[0u8; 48]);
                buf.extend_from_slice(&enc_u32(48));
            }
            for axis in 0..3 {
                buf.extend_from_slice(&enc_u32((n_atoms * 4) as u32));
                for a in 0..n_atoms {
                    let v = (f as f32) * 0.25 + (a as f32) * 1.1 + (axis as f32) * 3.5;
                    buf.extend_from_slice(&enc_f32(v));
                }
                buf.extend_from_slice(&enc_u32((n_atoms * 4) as u32));
            }
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }

    #[test]
    fn test_dcd_stream_matches_in_memory_and_fails_on_truncation() {
        let dir = std::env::temp_dir().join(format!("ft_dcd_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for &(with_uc, big_endian) in &[(false, false), (true, false), (false, true)] {
            let p = dir.join(format!("t_{}_{}.dcd", with_uc as u8, big_endian as u8));
            write_test_dcd(&p, 19, 11, with_uc, big_endian);
            let mask: Vec<bool> = (0..19).map(|i| i % 4 != 3).collect();
            for km in [None, Some(mask.as_slice())] {
                let traj = Trajectory::load(&p, km, 1).unwrap();
                let stream = TrajectoryStream::open(&p, km).unwrap().expect("expected DcdStream");
                assert_eq!(stream.n_frames(), traj.frames.len());
                assert_eq!(stream.n_atoms(), traj.n_atoms);
                let mut raw = Vec::new();
                let mut fr = Frame { xs: vec![], ys: vec![], zs: vec![] };
                for f in 0..stream.n_frames() {
                    stream.read_frame_into(f, &mut raw, &mut fr).unwrap();
                    assert_eq!(fr.xs, traj.frames[f].xs);
                    assert_eq!(fr.ys, traj.frames[f].ys);
                    assert_eq!(fr.zs, traj.frames[f].zs);
                }
            }
        }
        // Truncated DCD must fail closed
        let bad = dir.join("trunc.dcd");
        write_test_dcd(&bad, 19, 5, false, false);
        let bytes = std::fs::read(&bad).unwrap();
        std::fs::write(&bad, &bytes[..bytes.len() - 16]).unwrap();
        assert!(TrajectoryStream::open(&bad, None).is_err(), "truncated DCD must error");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_netcdf3_ssse3_decode_matches_scalar() {
        let dir = std::env::temp_dir().join(format!("ft_nc_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.nc");
        // Minimal valid NetCDF3 Classic file with coordinates(frame=3, atom=17, spatial=3) float32
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&3u32.to_be_bytes()); // numrecs
        // dims (tag 10, count 3)
        buf.extend_from_slice(&10u32.to_be_bytes());
        buf.extend_from_slice(&3u32.to_be_bytes());
        for (name, len) in [("frame", 0u32), ("atom", 17u32), ("spatial", 3u32)] {
            buf.extend_from_slice(&(name.len() as u32).to_be_bytes());
            buf.extend_from_slice(name.as_bytes());
            while buf.len() % 4 != 0 { buf.push(0); }
            buf.extend_from_slice(&len.to_be_bytes());
        }
        // global attrs absent
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        // vars (tag 11, count 1)
        buf.extend_from_slice(&11u32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        let vname = b"coordinates";
        buf.extend_from_slice(&(vname.len() as u32).to_be_bytes());
        buf.extend_from_slice(vname);
        while buf.len() % 4 != 0 { buf.push(0); }
        buf.extend_from_slice(&3u32.to_be_bytes()); // ndims
        for d in [0u32, 1, 2] { buf.extend_from_slice(&d.to_be_bytes()); }
        buf.extend_from_slice(&0u32.to_be_bytes()); // var attrs absent
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
        let vsize = (17 * 3 * 4) as u32;
        buf.extend_from_slice(&vsize.to_be_bytes());
        let begin_pos = buf.len();
        buf.extend_from_slice(&0u32.to_be_bytes()); // placeholder begin
        let begin = buf.len() as u32;
        buf[begin_pos..begin_pos + 4].copy_from_slice(&begin.to_be_bytes());
        for f in 0..3usize {
            for a in 0..17usize {
                let x = (f * 100 + a) as f32 * 0.5 - 3.25;
                let y = (f * 100 + a) as f32 * -0.75 + 1.5;
                let z = (f * 100 + a) as f32 * 0.125 + 9.0;
                buf.extend_from_slice(&x.to_be_bytes());
                buf.extend_from_slice(&y.to_be_bytes());
                buf.extend_from_slice(&z.to_be_bytes());
            }
        }
        std::fs::write(&p, &buf).unwrap();
        let stream = TrajectoryStream::open(&p, None).unwrap().expect("expected NetCdfStream");
        let mut raw = Vec::new();
        let mut fr = Frame { xs: vec![], ys: vec![], zs: vec![] };
        for f in 0..3usize {
            stream.read_frame_into(f, &mut raw, &mut fr).unwrap();
            for a in 0..17usize {
                let x = (f * 100 + a) as f32 * 0.5 - 3.25;
                let y = (f * 100 + a) as f32 * -0.75 + 1.5;
                let z = (f * 100 + a) as f32 * 0.125 + 9.0;
                assert_eq!(fr.xs[a].to_bits(), x.to_bits());
                assert_eq!(fr.ys[a].to_bits(), y.to_bits());
                assert_eq!(fr.zs[a].to_bits(), z.to_bits());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

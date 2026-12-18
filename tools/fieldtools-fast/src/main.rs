mod kernel;
mod output;
mod topology;
mod trajectory;

use kernel::{compute_fields, Precision};
use output::{write_results, OutputFormat};
use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;
use topology::Topology;
use trajectory::Trajectory;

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
    }
}

fn main() {
    let t0 = Instant::now();
    let cli = parse_args();

    let mut topo = Topology::load(&cli.parm).unwrap_or_else(|e| {
        eprintln!("Topology error: {}", e);
        process::exit(1);
    });

    let keep_mask = if cli.tip4p {
        Some(topo.apply_tip4p_filter())
    } else {
        None
    };

    let traj = Trajectory::load(&cli.nc, keep_mask.as_deref()).unwrap_or_else(|e| {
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

    let results = compute_fields(
        &topo,
        &traj,
        &targets,
        &cli.solvent,
        qm_data.as_ref(),
        cli.energy_out.is_some(),
        cli.precision,
        cli.threads,
    );

    write_results(
        &cli.out,
        &results.target_names,
        &results.component_names,
        &results.fields,
        cli.format,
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
        )
        .unwrap_or_else(|e| {
            eprintln!("Energy output error: {}", e);
            process::exit(1);
        });
    }

    if cli.verbose {
        eprintln!(
            "fieldtools-fast: {} frames, {} atoms, {} targets, {} components, {} threads, done in {:.3} ms",
            traj.frames.len(),
            topo.n_atoms(),
            targets.len(),
            results.component_names.len(),
            cli.threads,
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
        let bohr = 0.529177249_f32;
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
        let res = compute_fields(&topo, &traj, &targets, &solvent, None, true, Precision::Fp64, 2);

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
}

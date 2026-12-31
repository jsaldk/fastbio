//! msms-fast: Clean-room MIT Rust + C11 SIMD + optional dual CUDA 13/12
//! drop-in acceleration of MSMS v2.6.1.

mod ffi;
mod gpu;
mod grid;
mod gzip;
mod input;
mod output;
mod surface;

use ffi::{simd_name, MSMS_SIMD_AUTO, MSMS_SIMD_AVX2, MSMS_SIMD_AVX512, MSMS_SIMD_SCALAR};
use gpu::GpuEngine;
use input::load_atoms;
use output::{write_area_file, write_mesh_files};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;
use surface::{compute_surface, SurfaceConfig};

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

struct CliArgs {
    input_file: Option<PathBuf>,
    output_prefix: Option<String>,
    area_prefix: Option<String>,
    probe_radius: f64,
    density: f64,
    hdensity: f64,
    surface_mode: String,
    no_area: bool,
    no_header: bool,
    noh: bool,
    all_components: bool,
    free_vertices: bool,
    threads: usize,
    device: DeviceMode,
    simd_mode: i32,
}

fn print_help() {
    println!(
        "msms-fast {} — Clean-room MIT drop-in acceleration of MSMS v2.6.1\n\
Usage: msms-fast [MSMS options] [FastBio options]\n\n\
Upstream MSMS v2.6.1 options:\n\
  -if <file>             Input spheres (.xyzr, .xyzrn, .pdb, .cif, or .gz)\n\
  -of <prefix>           Output prefix for triangulated surface (.vert / .face)\n\
  -af <prefix>           Output prefix for per-atom SES & SAS area (.area)\n\
  -probe_radius <float>  Probe sphere radius in Angstroms [1.5]\n\
  -density <float>       Triangulation vertex density (vert/A^2) [1.0]\n\
  -hdensity <float>      High vertex density for small components [3.0]\n\
  -surface <tses|ases>   Triangulated (tses) or analytical (ases) SES [tses]\n\
  -no_area               Turn off analytical surface area calculation\n\
  -no_header             Omit 3-line headers from .vert and .face files\n\
  -noh                   Ignore atoms with radius 1.2 A (hydrogens)\n\
  -all_components        Compute all surface components (including cavities)\n\
  -free_vertices         Include isolated RS vertices\n\
  -no_rest               Disable restart on perturbation (accepted for compat)\n\
  -no_rest_on_pbr        Disable restart on PBR (accepted for compat)\n\
  -h, --help             Print this help and exit\n\
  --version              Print version and exit\n\n\
FastBio options:\n\
  -t, --threads <N>      CPU worker threads [1]\n\
  --device <cpu|gpu|auto> Compute device (default: cpu; zero CUDA loads)\n\
  --gpu <0|1>            Shorthand for --device cpu (0) or --device gpu (1)\n\
  --simd <auto|avx512|avx2|scalar> CPU SIMD kernel dispatch [auto]",
        env!("CARGO_PKG_VERSION")
    );
}

fn matches_msms_flag(arg: &str, full: &str, min_prefix: usize) -> bool {
    if !arg.starts_with('-') || arg.starts_with("--") {
        return false;
    }
    let a = &arg[1..];
    a.len() >= min_prefix && full.starts_with(a)
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() {
        return Err("missing required -if <filename> option (use -h for help)".to_string());
    }
    let mut cfg = CliArgs {
        input_file: None,
        output_prefix: None,
        area_prefix: None,
        probe_radius: 1.5,
        density: 1.0,
        hdensity: 3.0,
        surface_mode: "tses".to_string(),
        no_area: false,
        no_header: false,
        noh: false,
        all_components: false,
        free_vertices: false,
        threads: 1,
        device: DeviceMode::Cpu,
        simd_mode: MSMS_SIMD_AUTO,
    };

    let mut i = 0usize;
    while i < raw.len() {
        let a = raw[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--version" | "-V" => {
                println!("msms-fast {} (MSMS 2.6.1 compatible)", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "-t" | "--threads" => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for --threads")?;
                let n: usize = v.parse().map_err(|_| format!("invalid --threads '{}'", v))?;
                if n == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                cfg.threads = n;
            }
            "--device" => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for --device")?;
                cfg.device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("invalid --device '{}' (expected cpu|gpu|auto)", v)),
                };
            }
            "--gpu" => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for --gpu")?;
                cfg.device = match v.as_str() {
                    "0" => DeviceMode::Cpu,
                    "1" => DeviceMode::Gpu,
                    _ => return Err(format!("invalid --gpu '{}' (expected 0|1)", v)),
                };
            }
            "--simd" => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for --simd")?;
                cfg.simd_mode = match v.to_ascii_lowercase().as_str() {
                    "auto" => MSMS_SIMD_AUTO,
                    "scalar" => MSMS_SIMD_SCALAR,
                    "avx2" => MSMS_SIMD_AVX2,
                    "avx512" => MSMS_SIMD_AVX512,
                    _ => return Err(format!("invalid --simd '{}'", v)),
                };
            }
            _ if matches_msms_flag(a, "if", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing filename for -if")?;
                cfg.input_file = Some(PathBuf::from(v));
            }
            _ if matches_msms_flag(a, "of", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing prefix for -of")?;
                cfg.output_prefix = Some(v.clone());
            }
            _ if matches_msms_flag(a, "af", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing prefix for -af")?;
                cfg.area_prefix = Some(v.clone());
            }
            _ if matches_msms_flag(a, "probe_radius", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for -probe_radius")?;
                cfg.probe_radius = v
                    .parse()
                    .map_err(|_| format!("invalid -probe_radius '{}'", v))?;
            }
            _ if matches_msms_flag(a, "density", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for -density")?;
                cfg.density = v.parse().map_err(|_| format!("invalid -density '{}'", v))?;
            }
            _ if matches_msms_flag(a, "hdensity", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing value for -hdensity")?;
                cfg.hdensity = v.parse().map_err(|_| format!("invalid -hdensity '{}'", v))?;
            }
            _ if matches_msms_flag(a, "surface", 2) => {
                i += 1;
                let v = raw.get(i).ok_or("missing mode for -surface")?;
                let lo = v.to_ascii_lowercase();
                if lo != "tses" && lo != "ases" {
                    return Err(format!("invalid -surface '{}' (expected tses or ases)", v));
                }
                cfg.surface_mode = lo;
            }
            _ if matches_msms_flag(a, "no_area", 4) => cfg.no_area = true,
            _ if matches_msms_flag(a, "no_header", 4) => cfg.no_header = true,
            "-noh" => cfg.noh = true,
            _ if matches_msms_flag(a, "all_components", 3) => cfg.all_components = true,
            _ if matches_msms_flag(a, "free_vertices", 3) => cfg.free_vertices = true,
            "-no_rest" | "-no_rest_on_pbr" => {}
            _ => return Err(format!("unknown or unsupported option '{}'", a)),
        }
        i += 1;
    }

    if cfg.input_file.is_none() {
        return Err("missing required -if <filename> option".to_string());
    }
    if !cfg.probe_radius.is_finite() || cfg.probe_radius <= 0.0 {
        return Err(format!("invalid -probe_radius {} (must be > 0)", cfg.probe_radius));
    }
    if !cfg.density.is_finite() || cfg.density <= 0.0 {
        return Err(format!("invalid -density {} (must be > 0)", cfg.density));
    }
    if !cfg.hdensity.is_finite() || cfg.hdensity <= 0.0 {
        return Err(format!("invalid -hdensity {} (must be > 0)", cfg.hdensity));
    }
    Ok(Some(cfg))
}

fn run() -> Result<(), String> {
    let t0 = Instant::now();
    let Some(args) = parse_args()? else {
        return Ok(());
    };

    // Pure-CPU default NEVER calls GpuEngine::open() -> zero CUDA dlopen loads!
    let gpu_engine: Option<GpuEngine> = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(GpuEngine::open().map_err(|e| format!("GPU requested but unavailable: {}", e))?),
        DeviceMode::Auto => GpuEngine::open().ok(),
    };

    let input_path = args.input_file.as_ref().unwrap();
    let atoms = load_atoms(input_path, args.noh, args.threads)?;
    let input_label = input_path.to_string_lossy().to_string();

    println!(
        "MSMS-FAST {} (MSMS 2.6.1 compatible) backend={} simd={} threads={}",
        env!("CARGO_PKG_VERSION"),
        if let Some(ref g) = gpu_engine {
            format!("gpu [{}]", g.desc)
        } else {
            "cpu".to_string()
        },
        simd_name(args.simd_mode),
        args.threads
    );
    println!(
        "INPUT  {} {} spheres 0 collision only, radii {:6.3} to {:6.3}",
        input_label,
        atoms.len(),
        atoms.r_min,
        atoms.r_max
    );
    println!(
        "PARAM  Probe_radius {:6.3} density {:6.3} hdensity {:6.3}",
        args.probe_radius, args.density, args.hdensity
    );

    let triangulate = args.surface_mode == "tses";
    let scfg = SurfaceConfig {
        probe_radius: args.probe_radius,
        density: args.density,
        hdensity: args.hdensity,
        all_components: args.all_components,
        free_vertices: args.free_vertices,
        compute_area: !args.no_area,
        triangulate,
        threads: args.threads,
        simd_mode: args.simd_mode,
    };

    let res = compute_surface(&atoms, &scfg, gpu_engine.as_ref())?;

    if !args.no_area {
        println!("ANALYTICAL SURFACE AREA :");
        println!("    Comp. probe_radius,   reent,    toric,   contact    SES       SAS");
        let mut sum_ses = 0.0;
        let mut sum_sas = 0.0;
        for a in &res.areas {
            sum_ses += a.ses;
            sum_sas += a.sas;
            println!(
                "    {:3}    {:7.3}  {:10.3} {:9.3} {:9.3} {:9.3} {:9.3}",
                a.comp_id, args.probe_radius, a.reent, a.toric, a.contact, a.ses, a.sas
            );
        }
        println!("    Total ses_area: {:10.3}   Total sas_area: {:10.3}", sum_ses, sum_sas);
        if let Some(ref af) = args.area_prefix {
            write_area_file(af, &atoms, &res.areas)?;
        }
    }

    if triangulate {
        println!("TRIANGULATION...");
        for m in &res.meshes {
            println!("    Component {}", m.comp_id);
            println!("    component#, vertices,  edges,  faces, density");
            println!(
                "       {:3}       {:8} {:8} {:8} {:7.3}",
                m.comp_id,
                m.vx.len(),
                m.f_v1.len() * 3 / 2,
                m.f_v1.len(),
                m.actual_density
            );
            if let Some(ref of) = args.output_prefix {
                write_mesh_files(
                    of,
                    &input_label,
                    &atoms,
                    m,
                    args.density,
                    args.probe_radius,
                    args.no_header,
                    args.threads,
                )?;
            }
        }
        println!("NUMERICAL VOLUMES AND AREA");
        println!("    Comp. probe_radius SES_volume SES_area)");
        for m in &res.meshes {
            println!(
                "     {:3}     {:5.2}   {:10.3} {:10.3}",
                m.comp_id, args.probe_radius, m.ses_volume, m.ses_area
            );
        }
        println!("    Total ses_volume: {:10.3}", res.total_ses_volume);
    }

    println!("MSMS-FAST terminated normally");
    println!("Total Time real: {:.3}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("msms-fast error: {}", e);
            ExitCode::FAILURE
        }
    }
}

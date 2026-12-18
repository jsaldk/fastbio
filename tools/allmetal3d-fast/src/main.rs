mod ffi;
mod pdb;
mod postproc;
mod voxel;
mod weights;

use ffi::{
    am3d_cpu_id_forward_site, am3d_cpu_loc_create, am3d_cpu_loc_destroy, am3d_cpu_loc_forward_box,
    try_load_cuda, Am3dIdentityWeights, Am3dLocationWeights, CudaLib,
};
use pdb::load_structure;
use postproc::{
    aggregate_probability_grid, close_residues, find_non_neighbor_coordinates, find_unique_sites,
    write_cubefile, write_metal_pdb, write_water_pdb, GEOM_CLASSES, METAL_CLASSES,
};
use std::env;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;
use voxel::{voxelize_boxes_parallel, BOX_FLOATS, BOX_VOXELS};
use weights::WeightPack;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeviceMode {
    Auto,
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleMode {
    Fast,
    All,
    Site,
}

struct CliArgs {
    input: PathBuf,
    out_dir: PathBuf,
    weights_dir: PathBuf,
    device: DeviceMode,
    mode: SampleMode,
    water: bool,
    no_cube: bool,
    pthreshold: f64,
    threshold: f64,
    water_threshold: f64,
    batch_size: usize,
    threads: usize,
    central_residues: Vec<i32>,
    radius: f32,
    dump_boxes_dir: Option<PathBuf>,
}

fn default_weights_dir() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            if let Some(root) = bin_dir.parent() {
                let cand = root.join("weights");
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".cache/fastbio/allmetal3d-fast");
    }
    PathBuf::from("weights")
}

fn print_usage() {
    eprintln!(
        "allmetal3d-fast 0.1.0 — Standalone native AllMetal3D 0.7.3 (Rust + C SIMD + dual CUDA 13/12)

USAGE:
  allmetal3d-fast predict <pdb_or_dir> -o <out_dir> [OPTIONS]

OPTIONS:
  -o, --out-dir <DIR>         Output directory (required)
  --weights-dir <DIR>         Directory containing *.am3d weight packs
  --device <auto|cpu|cuda>    Compute device (default: auto)
  --mode <fast|all|site>      Probe sampling mode (default: fast)
  --central-residue <IDS>     Space/comma-separated residue IDs for --mode site
  --radius <FLOAT>            Radius around central residue in A (default: 8.0)
  --pthreshold <FLOAT>        Probability threshold (default: 0.25)
  --threshold <FLOAT>         Clustering distance threshold in A (default: 7.0)
  --water                     Also run Water3D model
  --no-cube                   Skip writing .cube density files
  --batch-size <N>            GPU batch size (default: 4)
  --threads <N>               CPU thread count (default: 8)
  --dump-boxes-dir <DIR>      Optional: dump raw input/output voxel boxes (.f32) for parity verification
  -h, --help                  Show this help"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(0);
    }
    let mut i = 1;
    if args[i] == "predict" {
        i += 1;
    }
    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut weights_dir = default_weights_dir();
    let mut device = DeviceMode::Auto;
    let mut mode = SampleMode::Fast;
    let mut water = false;
    let mut no_cube = false;
    let mut pthreshold = 0.25f64;
    let mut threshold = 7.0f64;
    let water_threshold = 4.0f64;
    let mut batch_size = 4usize;
    let mut threads = 8usize;
    let mut central_residues = Vec::new();
    let mut radius = 8.0f32;
    let mut dump_boxes_dir: Option<PathBuf> = None;

    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("missing -o value")?));
            }
            "--weights-dir" => {
                i += 1;
                weights_dir = PathBuf::from(args.get(i).ok_or("missing --weights-dir value")?);
            }
            "--device" => {
                i += 1;
                device = match args.get(i).ok_or("missing --device value")?.as_str() {
                    "auto" => DeviceMode::Auto,
                    "cpu" => DeviceMode::Cpu,
                    "cuda" | "gpu" => DeviceMode::Cuda,
                    other => return Err(format!("unknown --device {other}")),
                };
            }
            "--mode" | "-m" => {
                i += 1;
                mode = match args.get(i).ok_or("missing --mode value")?.as_str() {
                    "fast" => SampleMode::Fast,
                    "all" => SampleMode::All,
                    "site" => SampleMode::Site,
                    other => return Err(format!("unknown --mode {other}")),
                };
            }
            "--water" => water = true,
            "--no-cube" => no_cube = true,
            "--pthreshold" | "-p" => {
                i += 1;
                pthreshold = args.get(i).ok_or("missing --pthreshold")?.parse().map_err(|_| "bad pthreshold")?;
            }
            "--threshold" | "-t" => {
                i += 1;
                threshold = args.get(i).ok_or("missing --threshold")?.parse().map_err(|_| "bad threshold")?;
            }
            "--batch-size" | "-b" => {
                i += 1;
                batch_size = args.get(i).ok_or("missing --batch-size")?.parse().map_err(|_| "bad batch-size")?;
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).ok_or("missing --threads")?.parse().map_err(|_| "bad threads")?;
            }
            "--central-residue" | "-c" => {
                i += 1;
                let s = args.get(i).ok_or("missing --central-residue")?;
                for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
                    if !tok.is_empty() {
                        central_residues.push(tok.parse().map_err(|_| format!("bad resid {tok}"))?);
                    }
                }
            }
            "--radius" | "-r" => {
                i += 1;
                radius = args.get(i).ok_or("missing --radius")?.parse().map_err(|_| "bad radius")?;
            }
            "--dump-boxes-dir" => {
                i += 1;
                dump_boxes_dir = Some(PathBuf::from(args.get(i).ok_or("missing --dump-boxes-dir")?));
            }
            "-i" | "--input" => {
                i += 1;
                input = Some(PathBuf::from(args.get(i).ok_or("missing -i value")?));
            }
            other if !other.starts_with('-') && input.is_none() => {
                input = Some(PathBuf::from(other));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    Ok(CliArgs {
        input: input.ok_or("missing input PDB/mmCIF file or directory")?,
        out_dir: out_dir.ok_or("missing -o/--out-dir")?,
        weights_dir,
        device,
        mode,
        water,
        no_cube,
        pthreshold,
        threshold,
        water_threshold,
        batch_size,
        threads: threads.max(1),
        central_residues,
        radius,
        dump_boxes_dir,
    })
}

fn loc_weights_struct(pack: &WeightPack) -> Result<Am3dLocationWeights, String> {
    Ok(Am3dLocationWeights {
        conv1_w: pack.get("conv1.weight")?.as_ptr(),
        conv1_b: pack.get("conv1.bias")?.as_ptr(),
        conv2_w: pack.get("conv2.weight")?.as_ptr(),
        conv2_b: pack.get("conv2.bias")?.as_ptr(),
        conv3_w: pack.get("conv3.weight")?.as_ptr(),
        conv3_b: pack.get("conv3.bias")?.as_ptr(),
        conv4_w: pack.get("conv4.weight")?.as_ptr(),
        conv4_b: pack.get("conv4.bias")?.as_ptr(),
        conv5_w: pack.get("conv5.weight")?.as_ptr(),
        conv5_b: pack.get("conv5.bias")?.as_ptr(),
        conv6_w: pack.get("conv6.weight")?.as_ptr(),
        conv6_b: pack.get("conv6.bias")?.as_ptr(),
        conv7_w: pack.get("conv7.weight")?.as_ptr(),
        conv7_b: pack.get("conv7.bias")?.as_ptr(),
    })
}

fn id_weights_struct(pack: &WeightPack) -> Result<Am3dIdentityWeights, String> {
    Ok(Am3dIdentityWeights {
        conv1_w: pack.get("ConvID1.weight")?.as_ptr(),
        conv1_b: pack.get("ConvID1.bias")?.as_ptr(),
        conv2_w: pack.get("ConvID2.weight")?.as_ptr(),
        conv2_b: pack.get("ConvID2.bias")?.as_ptr(),
        conv4_w: pack.get("ConvID4.weight")?.as_ptr(),
        conv4_b: pack.get("ConvID4.bias")?.as_ptr(),
        conv5_w: pack.get("ConvID5.weight")?.as_ptr(),
        conv5_b: pack.get("ConvID5.bias")?.as_ptr(),
        conv6_w: pack.get("ConvID6.weight")?.as_ptr(),
        conv6_b: pack.get("ConvID6.bias")?.as_ptr(),
        fc1_id_w: pack.get("fc1_identity.weight")?.as_ptr(),
        fc1_id_b: pack.get("fc1_identity.bias")?.as_ptr(),
        fc2_id_w: pack.get("fc2_identity.weight")?.as_ptr(),
        fc2_id_b: pack.get("fc2_identity.bias")?.as_ptr(),
        fc3_id_w: pack.get("fc3_identity.weight")?.as_ptr(),
        fc3_id_b: pack.get("fc3_identity.bias")?.as_ptr(),
        fc1_geo_w: pack.get("fc1_geometry.weight")?.as_ptr(),
        fc1_geo_b: pack.get("fc1_geometry.bias")?.as_ptr(),
        fc2_geo_w: pack.get("fc2_geometry.weight")?.as_ptr(),
        fc2_geo_b: pack.get("fc2_geometry.bias")?.as_ptr(),
        fc3_geo_w: pack.get("fc3_geometry.weight")?.as_ptr(),
        fc3_geo_b: pack.get("fc3_geometry.bias")?.as_ptr(),
    })
}

struct LocRunner {
    cuda: Option<*const CudaLib>,
    ctx: *mut c_void,
}

impl LocRunner {
    fn new(w: &Am3dLocationWeights, cuda: Option<&CudaLib>, threads: usize) -> Result<Self, String> {
        if let Some(cu) = cuda {
            let ctx = unsafe { (cu.loc_create)(w) };
            if ctx.is_null() {
                return Err("CUDA LocationModel initialization failed".to_string());
            }
            Ok(Self {
                cuda: Some(cu as *const CudaLib),
                ctx,
            })
        } else {
            let ctx = unsafe { am3d_cpu_loc_create(w, threads as i32) };
            if ctx.is_null() {
                return Err("CPU LocationModel initialization failed".to_string());
            }
            Ok(Self { cuda: None, ctx })
        }
    }

    fn forward(&self, input_boxes: &[f32], n_boxes: usize, batch_size: usize, threads: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; n_boxes * BOX_VOXELS];
        if n_boxes == 0 {
            return Ok(out);
        }
        if let Some(cu_ptr) = self.cuda {
            let cu = unsafe { &*cu_ptr };
            let rc = unsafe {
                (cu.loc_forward)(
                    self.ctx,
                    input_boxes.as_ptr(),
                    out.as_mut_ptr(),
                    n_boxes as i32,
                    batch_size as i32,
                )
            };
            if rc != 0 {
                return Err(format!("CUDA LocationModel forward failed (rc={rc})"));
            }
            return Ok(out);
        }

        // CPU: parallelize across boxes with std::thread::scope
        let nt = threads.max(1).min(n_boxes);
        let ctx_addr = self.ctx as usize;
        let chunk_boxes = (n_boxes + nt - 1) / nt;
        thread::scope(|s| {
            for (t, out_chunk) in out.chunks_mut(chunk_boxes * BOX_VOXELS).enumerate() {
                let start = t * chunk_boxes;
                let count = out_chunk.len() / BOX_VOXELS;
                s.spawn(move || {
                    let ctx_ptr = ctx_addr as *const c_void;
                    for j in 0..count {
                        let in_sl = &input_boxes[(start + j) * BOX_FLOATS..(start + j + 1) * BOX_FLOATS];
                        let out_sl = &mut out_chunk[j * BOX_VOXELS..(j + 1) * BOX_VOXELS];
                        unsafe {
                            am3d_cpu_loc_forward_box(ctx_ptr, in_sl.as_ptr(), out_sl.as_mut_ptr());
                        }
                    }
                });
            }
        });
        Ok(out)
    }

    fn peak_vram_bytes(&self) -> usize {
        if let Some(cu_ptr) = self.cuda {
            let cu = unsafe { &*cu_ptr };
            unsafe { (cu.peak_vram)(self.ctx) }
        } else {
            0
        }
    }
}

impl Drop for LocRunner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            if let Some(cu_ptr) = self.cuda {
                let cu = unsafe { &*cu_ptr };
                unsafe { (cu.loc_destroy)(self.ctx) };
            } else {
                unsafe { am3d_cpu_loc_destroy(self.ctx) };
            }
        }
    }
}

fn collect_inputs(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(path).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    let e = ext.to_ascii_lowercase();
                    if e == "pdb" || e == "cif" || e == "mmcif" {
                        files.push(p);
                    }
                }
            }
        }
        files.sort();
        return Ok(files);
    }
    Err(format!("input path not found: {}", path.display()))
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    let mut f = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    f.write_all(bytes).map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out_dir).map_err(|e| e.to_string())?;
    if let Some(ref d) = args.dump_boxes_dir {
        fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }

    let t_total = Instant::now();
    let cuda_lib: Option<CudaLib> = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Auto => try_load_cuda(),
        DeviceMode::Cuda => Some(
            try_load_cuda().ok_or("CUDA requested (--device cuda) but no compatible GPU/lib found")?,
        ),
    };

    if let Some(ref cu) = cuda_lib {
        eprintln!(
            "[allmetal3d-fast] backend=CUDA ({}, {:.2} GiB VRAM, lib={})",
            cu.dev_name,
            cu.total_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cu.so_path
        );
    } else {
        eprintln!("[allmetal3d-fast] backend=CPU (threads={})", args.threads);
    }

    let t_load = Instant::now();
    let loc_pack = WeightPack::load(&args.weights_dir.join("allmetal3d_location.am3d"))?;
    let id_pack = WeightPack::load(&args.weights_dir.join("allmetal3d_identity.am3d"))?;
    let water_pack = if args.water {
        Some(WeightPack::load(&args.weights_dir.join("allmetal3d_water.am3d"))?)
    } else {
        None
    };

    let loc_w = loc_weights_struct(&loc_pack)?;
    let id_w = id_weights_struct(&id_pack)?;
    let loc_runner = LocRunner::new(&loc_w, cuda_lib.as_ref(), args.threads)?;
    let water_runner = if let Some(ref wp) = water_pack {
        let ww = loc_weights_struct(wp)?;
        Some(LocRunner::new(&ww, cuda_lib.as_ref(), args.threads)?)
    } else {
        None
    };
    eprintln!(
        "[allmetal3d-fast] models initialized (+64^3 conv5 FFT precompute) in {:.3}s",
        t_load.elapsed().as_secs_f64()
    );

    let files = collect_inputs(&args.input)?;
    let mut total_boxes = 0usize;
    let mut total_vox_s = 0.0f64;
    let mut total_infer_s = 0.0f64;
    let mut summary_rows: Vec<String> = Vec::new();
    summary_rows.push(
        "structure\tsite_idx\tx\ty\tz\tlocation_prob\tidentity\tidentity_prob\tgeometry\tgeometry_prob\tclose_residues"
            .to_string(),
    );

    for pdb_path in &files {
        let stem = pdb_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("structure")
            .split('.')
            .next()
            .unwrap_or("structure");

        let prot = load_structure(pdb_path)?;
        let centers = match args.mode {
            SampleMode::Fast => {
                let ca = prot.ca_coords();
                find_non_neighbor_coordinates(&ca, 8.0)
            }
            SampleMode::All => prot.ca_coords(),
            SampleMode::Site => prot.ca_coords_within_residues(&args.central_residues, args.radius),
        };
        let n_boxes = centers.len();
        total_boxes += n_boxes;

        let t_vox = Instant::now();
        let voxels = voxelize_boxes_parallel(&prot, &centers, args.threads);
        let vox_s = t_vox.elapsed().as_secs_f64();
        total_vox_s += vox_s;

        let t_inf = Instant::now();
        let loc_out = loc_runner.forward(&voxels, n_boxes, args.batch_size, args.threads)?;
        let inf_s = t_inf.elapsed().as_secs_f64();
        total_infer_s += inf_s;

        if let Some(ref d) = args.dump_boxes_dir {
            write_f32_bin(&d.join(format!("{stem}_in.f32")), &voxels)?;
            write_f32_bin(&d.join(format!("{stem}_out.f32")), &loc_out)?;
            let mut cf = File::create(d.join(format!("{stem}_centers.tsv"))).map_err(|e| e.to_string())?;
            for c in &centers {
                writeln!(cf, "{:.6}\t{:.6}\t{:.6}", c[0], c[1], c[2]).map_err(|e| e.to_string())?;
            }
        }

        let grid = aggregate_probability_grid(&centers, &loc_out);
        if !args.no_cube {
            write_cubefile(&grid, &args.out_dir.join(format!("{stem}_out.cube")))?;
        }
        let sites = find_unique_sites(&grid, args.pthreshold, args.threshold);

        if !sites.is_empty() {
            let site_centers: Vec<[f32; 3]> = sites.iter().map(|s| s.coord).collect();
            let site_probs: Vec<f32> = sites.iter().map(|s| s.max_prob).collect();
            let id_voxels = voxelize_boxes_parallel(&prot, &site_centers, args.threads);
            let mut id_out = vec![0.0f32; sites.len() * 6];
            let mut geo_out = vec![0.0f32; sites.len() * 7];

            if let Some(ref cu) = cuda_lib {
                let rc = unsafe {
                    (cu.id_forward)(
                        &id_w,
                        id_voxels.as_ptr(),
                        site_probs.as_ptr(),
                        id_out.as_mut_ptr(),
                        geo_out.as_mut_ptr(),
                        sites.len() as i32,
                    )
                };
                if rc != 0 {
                    return Err(format!("CUDA IdentityModel failed (rc={rc})"));
                }
            } else {
                for s in 0..sites.len() {
                    unsafe {
                        am3d_cpu_id_forward_site(
                            &id_w,
                            id_voxels[s * BOX_FLOATS..(s + 1) * BOX_FLOATS].as_ptr(),
                            site_probs[s],
                            id_out[s * 6..(s + 1) * 6].as_mut_ptr(),
                            geo_out[s * 7..(s + 1) * 7].as_mut_ptr(),
                        );
                    }
                }
            }

            let mut id_labels = Vec::with_capacity(sites.len());
            for (s, site) in sites.iter().enumerate() {
                let id_sl = &id_out[s * 6..(s + 1) * 6];
                let geo_sl = &geo_out[s * 7..(s + 1) * 7];
                let (id_i, &id_p) = id_sl
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap();
                let (geo_i, &geo_p) = geo_sl
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap();
                id_labels.push(METAL_CLASSES[id_i]);
                let cr = close_residues(&prot, site.coord, 3.5);
                let cr_str: Vec<String> = cr
                    .iter()
                    .map(|(ch, ri, rn)| format!("{ch}:{rn}{ri}"))
                    .collect();
                summary_rows.push(format!(
                    "{stem}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.4}\t{}\t{:.4}\t{}\t{:.4}\t{}",
                    s + 1,
                    site.coord[0],
                    site.coord[1],
                    site.coord[2],
                    site.max_prob,
                    METAL_CLASSES[id_i],
                    id_p,
                    GEOM_CLASSES[geo_i],
                    geo_p,
                    cr_str.join(",")
                ));
            }
            write_metal_pdb(&sites, &id_labels, &args.out_dir.join(format!("{stem}_metals.pdb")))?;

            if let Some(ref d) = args.dump_boxes_dir {
                write_f32_bin(&d.join(format!("{stem}_id_out.f32")), &id_out)?;
                write_f32_bin(&d.join(format!("{stem}_geo_out.f32")), &geo_out)?;
            }
        }

        if let Some(ref wr) = water_runner {
            let w_out = wr.forward(&voxels, n_boxes, args.batch_size, args.threads)?;
            let w_grid = aggregate_probability_grid(&centers, &w_out);
            if !args.no_cube {
                write_cubefile(&w_grid, &args.out_dir.join(format!("{stem}_water.cube")))?;
            }
            let w_sites = find_unique_sites(&w_grid, args.pthreshold, args.water_threshold);
            if !w_sites.is_empty() {
                write_water_pdb(&w_sites, &args.out_dir.join(format!("{stem}_water.pdb")))?;
            }
        }

        eprintln!(
            "[allmetal3d-fast] {stem}: atoms={} boxes={} sites={} vox={:.3}s infer={:.3}s ({:.1} boxes/s)",
            prot.atoms.len(),
            n_boxes,
            sites.len(),
            vox_s,
            inf_s,
            if inf_s > 0.0 { n_boxes as f64 / inf_s } else { 0.0 }
        );
    }

    let tsv_path = args.out_dir.join("predictions.tsv");
    fs::write(&tsv_path, summary_rows.join("\n") + "\n").map_err(|e| e.to_string())?;

    let wall_s = t_total.elapsed().as_secs_f64();
    let peak_vram_gib = loc_runner.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[allmetal3d-fast] DONE structures={} total_boxes={} vox={:.3}s infer={:.3}s wall={:.3}s ({:.2} boxes/s) peak_vram={:.2} GiB",
        files.len(),
        total_boxes,
        total_vox_s,
        total_infer_s,
        wall_s,
        if total_infer_s > 0.0 { total_boxes as f64 / total_infer_s } else { 0.0 },
        peak_vram_gib
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

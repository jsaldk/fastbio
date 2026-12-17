//! `alphasurf-fast`: Pure Rust + C + CUDA high-throughput AlphaSurf protein surface encoder.
//!
//! Exact drop-in parity with `alphasurf 0.1.0` (`alphasurf_cleanroom_seed2.pt`):
//! - Native PDB / `.pdb.gz` / mmCIF / `.cif.gz` parser
//! - Exact Shewchuk-predicate + SoS 3D regular (weighted Delaunay) triangulation
//! - Alpha=0 complex filtration, 17 vertex features, cotangent Laplace-Beltrami operator
//! - AMD + simplicial LDL^T + analytic component deflation + Thick-Restart Block Lanczos
//! - Multi-ISA CPU (AMX-BF16 / AVX-512 BF16 / dlopen OpenBLAS / AVX-512F / AVX2) &
//!   Dual CUDA 13 + CUDA 12 GPU engine (`sm_75..sm_120`, loaded via `dlopen`)
//! - Continuous (vertex/residue/2048-d pooled, FP32/BF16/FP16) & discrete (`code64`/`k512`) outputs

pub mod ccd_aa;
pub mod cpu_engine;
pub mod cuda_engine;
pub mod output;
pub mod pdb;
pub mod quantize;
pub mod rt;
pub mod surface;
pub mod weights;

use crate::cpu_engine::{
    compute_spectral_basis_cpu, pool_protein_embeddings, pool_residue_embeddings, CpuEngine,
    CpuPrecision,
};
use crate::cuda_engine::{
    prepare_cuda_spectral, CudaEngine, CudaPrepItem, ASURF_CUDA_PREC_BF16, ASURF_CUDA_PREC_FP16,
    ASURF_CUDA_PREC_FP32, ASURF_CUDA_PREC_TF32,
};
use crate::output::EncodedStructure;
use crate::pdb::{load_structure, Atoms, LoadOptions, DEFAULT_PROBE_RADIUS};
use crate::quantize::quantize_residues;
use crate::surface::{build_surface, PreparedSurface};
use crate::weights::{AlphaSurfWeights, Codebook};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::ffi::{c_char, c_int, CStr};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    Auto,
    Fp16,
    Bf16,
    Tf32,
    Fp32,
}

pub struct EncodeConfig {
    pub need_vertex: bool,
    pub need_residue: bool,
    pub need_codes: bool,
    pub min_plddt: Option<f32>,
    pub batch_size: usize,
    pub gpu_spectral: bool,
    pub load_opts: LoadOptions,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            need_vertex: false,
            need_residue: true,
            need_codes: false,
            min_plddt: None,
            batch_size: 64,
            gpu_spectral: false,
            load_opts: LoadOptions::default(),
        }
    }
}

pub enum ActiveBackend {
    Cuda(Mutex<CudaEngine>),
    Cpu(CpuEngine),
}

pub struct AlphaSurfEngine {
    pub weights: AlphaSurfWeights,
    pub backend: ActiveBackend,
    pub backend_label: String,
    pub is_cuda: bool,
}

impl AlphaSurfEngine {
    pub fn new(
        weights_path: Option<&Path>,
        device: DeviceMode,
        precision: PrecisionMode,
        device_id: i32,
    ) -> Result<Self> {
        let wpath = AlphaSurfWeights::resolve_default_path(weights_path)?;
        let weights = AlphaSurfWeights::load(&wpath)?;

        let cuda_prec = match precision {
            PrecisionMode::Auto | PrecisionMode::Fp16 => ASURF_CUDA_PREC_FP16,
            PrecisionMode::Bf16 => ASURF_CUDA_PREC_BF16,
            PrecisionMode::Tf32 => ASURF_CUDA_PREC_TF32,
            PrecisionMode::Fp32 => ASURF_CUDA_PREC_FP32,
        };

        let cpu_prec = match precision {
            PrecisionMode::Bf16 => CpuPrecision::Bf16,
            _ => CpuPrecision::Fp32,
        };

        // Check CUDA_VISIBLE_DEVICES="" explicitly so CPU fallback is immediate
        let cuda_hidden = std::env::var("CUDA_VISIBLE_DEVICES")
            .map(|v| v.trim().is_empty() || v.trim() == "-1")
            .unwrap_or(false);

        match device {
            DeviceMode::Cuda => {
                if cuda_hidden {
                    bail!("CUDA explicitly requested but CUDA_VISIBLE_DEVICES hides all GPUs");
                }
                let ce = CudaEngine::new(device_id, cuda_prec, &weights)?;
                let label = format!(
                    "CUDA {} (sm_{}, {})",
                    ce.device_name,
                    ce.sm_version,
                    ce.precision_name()
                );
                Ok(Self {
                    weights,
                    backend: ActiveBackend::Cuda(Mutex::new(ce)),
                    backend_label: label,
                    is_cuda: true,
                })
            }
            DeviceMode::Auto => {
                if !cuda_hidden {
                    if let Ok(ce) = CudaEngine::new(device_id, cuda_prec, &weights) {
                        let label = format!(
                            "CUDA {} (sm_{}, {})",
                            ce.device_name,
                            ce.sm_version,
                            ce.precision_name()
                        );
                        return Ok(Self {
                            weights,
                            backend: ActiveBackend::Cuda(Mutex::new(ce)),
                            backend_label: label,
                            is_cuda: true,
                        });
                    }
                }
                let cpu = CpuEngine::new(weights.clone(), cpu_prec);
                let label = cpu.backend_name().to_string();
                Ok(Self {
                    weights,
                    backend: ActiveBackend::Cpu(cpu),
                    backend_label: label,
                    is_cuda: false,
                })
            }
            DeviceMode::Cpu => {
                let cpu = CpuEngine::new(weights.clone(), cpu_prec);
                let label = cpu.backend_name().to_string();
                Ok(Self {
                    weights,
                    backend: ActiveBackend::Cpu(cpu),
                    backend_label: label,
                    is_cuda: false,
                })
            }
        }
    }

    pub fn prepare_file(&self, path: &Path, opts: LoadOptions) -> Result<(Atoms, PreparedSurface)> {
        let atoms = load_structure(path, opts)?;
        let surf = build_surface(&atoms, 0.0, DEFAULT_PROBE_RADIUS)?;
        Ok((atoms, surf))
    }

    /// Encode a slice of structure file paths (parallel across CPU threads + batched on GPU).
    /// Returns `(encoded_results, failures)` where each failure is `(path, error_message)`.
    pub fn encode_paths(
        &self,
        paths: &[PathBuf],
        codebook: Option<&Codebook>,
        cfg: &EncodeConfig,
    ) -> Result<(Vec<EncodedStructure>, Vec<(PathBuf, String)>)> {
        let dim = self.weights.output_dim;
        let max_modes = self.weights.eigenvectors;

        match &self.backend {
            ActiveBackend::Cpu(cpu) => {
                let prof = std::env::var("ALPHASURF_PROFILE").is_ok();
                // LPT scheduling: process largest structure files first to minimize Rayon tail latency,
                // while preserving exact input order in the returned Vec!
                let mut sched: Vec<(usize, u64)> = paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                        (i, sz)
                    })
                    .collect();
                sched.sort_unstable_by(|a, b| b.1.cmp(&a.1));

                let mut indexed_outcomes: Vec<(usize, Result<EncodedStructure, (PathBuf, String)>)> =
                    sched
                        .par_iter()
                        .map(|&(orig_idx, _)| {
                            let p = &paths[orig_idx];
                            let t0 = std::time::Instant::now();
                            let res = (|| -> Result<EncodedStructure, (PathBuf, String)> {
                                let atoms = load_structure(p, cfg.load_opts)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                let t1 = std::time::Instant::now();
                                let surf = build_surface(&atoms, 0.0, DEFAULT_PROBE_RADIUS)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                let t2 = std::time::Instant::now();
                                let basis = compute_spectral_basis_cpu(&surf, max_modes)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                let t3 = std::time::Instant::now();
                                let vemb = cpu
                                    .encode_surface(&surf, &basis)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                let t4 = std::time::Instant::now();
                                if prof {
                                    eprintln!(
                                        "[PROF] {:28} atoms={:5} v={:5} parse={:5.2}ms surf={:6.2}ms spec={:7.2}ms enc={:6.2}ms tot={:7.2}ms",
                                        atoms.name,
                                        atoms.n_atoms(),
                                        surf.n_vertices,
                                        (t1 - t0).as_secs_f64() * 1e3,
                                        (t2 - t1).as_secs_f64() * 1e3,
                                        (t3 - t2).as_secs_f64() * 1e3,
                                        (t4 - t3).as_secs_f64() * 1e3,
                                        (t4 - t0).as_secs_f64() * 1e3,
                                    );
                                }
                                let pooled = pool_protein_embeddings(&vemb, dim);
                                let (res_emb, res_area, res_npts) = pool_residue_embeddings(
                                    &vemb,
                                    &surf.vertex_area,
                                    &surf.vertex_residue,
                                    atoms.n_residues(),
                                    dim,
                                );
                                let codes = if cfg.need_codes {
                                    codebook.map(|cb| {
                                        quantize_residues(
                                            &res_emb,
                                            &res_npts,
                                            &atoms.residue_plddt,
                                            cb,
                                            cfg.min_plddt,
                                            true,
                                        )
                                    })
                                } else {
                                    None
                                };
                                let n_atoms = atoms.n_atoms();
                                let n_residues = atoms.n_residues();
                                Ok(EncodedStructure {
                                    id: atoms.name,
                                    n_atoms,
                                    n_residues,
                                    n_surface_points: surf.n_vertices,
                                    n_faces: surf.n_faces,
                                    sequence: atoms.sequence,
                                    vertex_embeddings: if cfg.need_vertex { Some(vemb) } else { None },
                                    residue_embeddings: if cfg.need_residue { Some(res_emb) } else { None },
                                    residue_surface_area: res_area,
                                    residue_n_points: res_npts,
                                    pooled_embedding: pooled,
                                    codes,
                                })
                            })();
                            (orig_idx, res)
                        })
                        .collect();

                indexed_outcomes.sort_unstable_by_key(|x| x.0);
                let mut ok = Vec::with_capacity(paths.len());
                let mut errs = Vec::new();
                for (_, o) in indexed_outcomes {
                    match o {
                        Ok(r) => ok.push(r),
                        Err(e) => errs.push(e),
                    }
                }
                Ok((ok, errs))
            }
            ActiveBackend::Cuda(cuda_mtx) => {
                // LPT scheduling (largest files first) + asynchronous streaming producer-consumer
                // pipeline: Rayon threads continuously parse, triangulate, build surface + spectral
                // basis without barrier stalls, streaming ready structures to the GPU consumer which
                // opportunistically batches and executes them on cuBLASLt Tensor Cores!
                let mut sched: Vec<(usize, u64)> = paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let sz = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                        (i, sz)
                    })
                    .collect();
                sched.sort_unstable_by(|a, b| b.1.cmp(&a.1));

                let bs = cfg.batch_size.max(1);
                let need_v_d2h = cfg.need_vertex || cfg.need_residue || cfg.need_codes;
                let gpu_sp = cfg.gpu_spectral;
                let load_opts = cfg.load_opts;

                type ReadyItem = (usize, Result<(Atoms, PreparedSurface, CudaPrepItem), (PathBuf, String)>);
                type GpuDoneBatch = (
                    Vec<usize>,
                    Vec<Atoms>,
                    Vec<PreparedSurface>,
                    Vec<Option<Vec<f32>>>,
                    Vec<Vec<f32>>,
                );
                let (tx1, rx1) = std::sync::mpsc::sync_channel::<ReadyItem>(bs.max(64));
                let (tx2, rx2) = std::sync::mpsc::sync_channel::<GpuDoneBatch>(4);

                // Dedicated small post-processing pool (completely separate from the global Rayon
                // producer pool -> mathematically deadlock-free while removing single-threaded
                // residue-pooling/quantization stalls from the GPU consumer thread!).
                let post_threads = rayon::current_num_threads().clamp(1, 6);
                let post_pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(post_threads)
                    .build()
                    .ok();

                let consumer_result: Result<(Vec<(usize, EncodedStructure)>, Vec<(usize, (PathBuf, String))>)> =
                    std::thread::scope(|scope| {
                        // Stage 3: Post-processing consumer (area-weighted residue pooling + quantization)
                        let post_handle = scope.spawn(move || -> Vec<(usize, EncodedStructure)> {
                            let mut ok_idx: Vec<(usize, EncodedStructure)> = Vec::with_capacity(paths.len());
                            while let Ok((p_idx, p_atoms, p_surfs, v_embs, pooled_embs)) = rx2.recv() {
                                let process_one = |i: usize| -> (usize, EncodedStructure) {
                                    let orig_idx = p_idx[i];
                                    let atoms = &p_atoms[i];
                                    let surf = &p_surfs[i];
                                    let pooled = pooled_embs[i].clone();
                                    let v_opt = &v_embs[i];
                                    let (res_emb_opt, res_area, res_npts, codes) =
                                        if let Some(ref vemb) = v_opt {
                                            let (re, ra, rn) = pool_residue_embeddings(
                                                vemb,
                                                &surf.vertex_area,
                                                &surf.vertex_residue,
                                                atoms.n_residues(),
                                                dim,
                                            );
                                            let c = if cfg.need_codes {
                                                codebook.map(|cb| {
                                                    quantize_residues(
                                                        &re,
                                                        &rn,
                                                        &atoms.residue_plddt,
                                                        cb,
                                                        cfg.min_plddt,
                                                        true,
                                                    )
                                                })
                                            } else {
                                                None
                                            };
                                            (
                                                if cfg.need_residue { Some(re) } else { None },
                                                ra,
                                                rn,
                                                c,
                                            )
                                        } else {
                                            (None, Vec::new(), Vec::new(), None)
                                        };
                                    (
                                        orig_idx,
                                        EncodedStructure {
                                            id: atoms.name.clone(),
                                            n_atoms: atoms.n_atoms(),
                                            n_residues: atoms.n_residues(),
                                            n_surface_points: surf.n_vertices,
                                            n_faces: surf.n_faces,
                                            sequence: atoms.sequence.clone(),
                                            vertex_embeddings: if cfg.need_vertex {
                                                v_opt.clone()
                                            } else {
                                                None
                                            },
                                            residue_embeddings: res_emb_opt,
                                            residue_surface_area: res_area,
                                            residue_n_points: res_npts,
                                            pooled_embedding: pooled,
                                            codes,
                                        },
                                    )
                                };
                                let n = p_atoms.len();
                                if let Some(ref pool) = post_pool {
                                    if n > 1 {
                                        let batch_done: Vec<(usize, EncodedStructure)> = pool
                                            .install(|| (0..n).into_par_iter().map(process_one).collect());
                                        ok_idx.extend(batch_done);
                                        continue;
                                    }
                                }
                                for i in 0..n {
                                    ok_idx.push(process_one(i));
                                }
                            }
                            ok_idx
                        });

                        // Stage 2: GPU consumer (zero-sleep opportunistic try_recv batching on cuBLASLt)
                        let gpu_handle = scope.spawn(move || -> Result<Vec<(usize, (PathBuf, String))>> {
                            let mut err_idx: Vec<(usize, (PathBuf, String))> = Vec::new();
                            let mut guard = cuda_mtx.lock().unwrap();

                            let mut pending_idx: Vec<usize> = Vec::with_capacity(bs);
                            let mut pending_atoms: Vec<Atoms> = Vec::with_capacity(bs);
                            let mut pending_surfs: Vec<PreparedSurface> = Vec::with_capacity(bs);
                            let mut pending_preps: Vec<CudaPrepItem> = Vec::with_capacity(bs);

                            let flush_gpu = |guard: &mut CudaEngine,
                                             p_idx: &mut Vec<usize>,
                                             p_atoms: &mut Vec<Atoms>,
                                             p_surfs: &mut Vec<PreparedSurface>,
                                             p_preps: &mut Vec<CudaPrepItem>|
                             -> Result<()> {
                                if p_surfs.is_empty() {
                                    return Ok(());
                                }
                                let surf_refs: Vec<&PreparedSurface> = p_surfs.iter().collect();
                                let (v_embs, pooled_embs) =
                                    guard.encode_prepared_batch(&surf_refs, p_preps, need_v_d2h)?;
                                let b_idx = std::mem::take(p_idx);
                                let b_atoms = std::mem::take(p_atoms);
                                let b_surfs = std::mem::take(p_surfs);
                                p_preps.clear();
                                let _ = tx2.send((b_idx, b_atoms, b_surfs, v_embs, pooled_embs));
                                Ok(())
                            };

                            while let Ok((orig_idx, item)) = rx1.recv() {
                                match item {
                                    Ok((a, s, prep)) => {
                                        pending_idx.push(orig_idx);
                                        pending_atoms.push(a);
                                        pending_surfs.push(s);
                                        pending_preps.push(prep);
                                    }
                                    Err(e) => err_idx.push((orig_idx, e)),
                                }
                                while pending_surfs.len() < bs {
                                    match rx1.try_recv() {
                                        Ok((oi, Ok((a, s, prep)))) => {
                                            pending_idx.push(oi);
                                            pending_atoms.push(a);
                                            pending_surfs.push(s);
                                            pending_preps.push(prep);
                                        }
                                        Ok((oi, Err(e))) => err_idx.push((oi, e)),
                                        Err(_) => break,
                                    }
                                }
                                if (!gpu_sp && !pending_surfs.is_empty()) || pending_surfs.len() >= bs {
                                    flush_gpu(
                                        &mut guard,
                                        &mut pending_idx,
                                        &mut pending_atoms,
                                        &mut pending_surfs,
                                        &mut pending_preps,
                                    )?;
                                }
                            }
                            flush_gpu(
                                &mut guard,
                                &mut pending_idx,
                                &mut pending_atoms,
                                &mut pending_surfs,
                                &mut pending_preps,
                            )?;
                            drop(tx2);
                            Ok(err_idx)
                        });

                        // Stage 1: Rayon parallel CPU prep streaming into rx1
                        sched.par_iter().for_each_with(tx1, |sender, &(orig_idx, _)| {
                            let p = &paths[orig_idx];
                            let res = (|| -> Result<(Atoms, PreparedSurface, CudaPrepItem), (PathBuf, String)> {
                                let atoms = load_structure(p, load_opts)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                let surf = build_surface(&atoms, 0.0, DEFAULT_PROBE_RADIUS)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                let prep = prepare_cuda_spectral(&surf, max_modes, gpu_sp)
                                    .map_err(|e| (p.clone(), format!("{e:#}")))?;
                                Ok((atoms, surf, prep))
                            })();
                            let _ = sender.send((orig_idx, res));
                        });

                        let err_idx = gpu_handle.join().expect("GPU consumer thread panicked")?;
                        let ok_idx = post_handle.join().expect("Post-processing thread panicked");
                        Ok((ok_idx, err_idx))
                    });

                let (mut ok_idx, mut err_idx) = consumer_result?;
                ok_idx.sort_unstable_by_key(|x| x.0);
                err_idx.sort_unstable_by_key(|x| x.0);
                let ok: Vec<EncodedStructure> = ok_idx.into_iter().map(|(_, v)| v).collect();
                let errs: Vec<(PathBuf, String)> = err_idx.into_iter().map(|(_, e)| e).collect();
                Ok((ok, errs))
            }
        }
    }
}

// ============================================================================
// C ABI Exports (`libalphasurf_fast.so` + `include/alphasurf_fast.h`)
// ============================================================================

pub struct AsurfHandle {
    engine: AlphaSurfEngine,
    codebook: Option<Codebook>,
}

#[no_mangle]
pub unsafe extern "C" fn alphasurf_fast_create(
    weights_path: *const c_char,
    codebook_path: *const c_char,
    device: c_int,    // 0=auto, 1=cuda, 2=cpu
    precision: c_int, // 0=auto, 1=fp16, 2=bf16, 3=tf32, 4=fp32
    device_id: c_int,
) -> *mut AsurfHandle {
    let wp = if weights_path.is_null() {
        None
    } else {
        CStr::from_ptr(weights_path).to_str().ok().map(PathBuf::from)
    };
    let dev = match device {
        1 => DeviceMode::Cuda,
        2 => DeviceMode::Cpu,
        _ => DeviceMode::Auto,
    };
    let prec = match precision {
        1 => PrecisionMode::Fp16,
        2 => PrecisionMode::Bf16,
        3 => PrecisionMode::Tf32,
        4 => PrecisionMode::Fp32,
        _ => PrecisionMode::Auto,
    };
    let engine = match AlphaSurfEngine::new(wp.as_deref(), dev, prec, device_id) {
        Ok(e) => e,
        Err(_) => return std::ptr::null_mut(),
    };
    let codebook = if !codebook_path.is_null() {
        CStr::from_ptr(codebook_path)
            .to_str()
            .ok()
            .and_then(|s| Codebook::load(Path::new(s)).ok())
    } else {
        None
    };
    Box::into_raw(Box::new(AsurfHandle { engine, codebook }))
}

#[no_mangle]
pub unsafe extern "C" fn alphasurf_fast_destroy(handle: *mut AsurfHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Encode a single structure file into pooled 2048-d f32 vector (and optional n_surface_points).
/// Returns 0 on success, negative on error.
#[no_mangle]
pub unsafe extern "C" fn alphasurf_fast_encode_file_pooled(
    handle: *const AsurfHandle,
    pdb_path: *const c_char,
    out_pooled_2048: *mut f32,
    out_n_points: *mut i32,
) -> c_int {
    if handle.is_null() || pdb_path.is_null() || out_pooled_2048.is_null() {
        return -1;
    }
    let h = &*handle;
    let path_str = match CStr::from_ptr(pdb_path).to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let cfg = EncodeConfig {
        need_vertex: false,
        need_residue: false,
        need_codes: false,
        ..Default::default()
    };
    match h
        .engine
        .encode_paths(&[PathBuf::from(path_str)], h.codebook.as_ref(), &cfg)
    {
        Ok((res, _)) if res.len() == 1 => {
            let r = &res[0];
            std::ptr::copy_nonoverlapping(r.pooled_embedding.as_ptr(), out_pooled_2048, 2048);
            if !out_n_points.is_null() {
                *out_n_points = r.n_surface_points as i32;
            }
            0
        }
        _ => -3,
    }
}

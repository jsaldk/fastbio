use crate::matcher::{
    evaluate_raw_hit, finalize_molecule_matches, search_one_template_cached, EvaluatedMatch,
    IgnoreChain, MolSpecCache, PreparedLibrary, RawHit, SearchScratch,
};
use crate::pdb::Molecule;
use crate::template::{ModelEnsemble, Template};
use anyhow::{anyhow, bail, Result};
use libloading::{Library, Symbol};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

const ENZYMM_MAX_TPL_RES: usize = 8;
const ENZYMM_MAX_TPL_ATOMS: usize = 24;
const CHUNK_I0_DIM24: u32 = 16;
const CHUNK_I0_DIM58: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuGeomTpl {
    dim: u8,
    eff_size: u8,
    pad0: u16,
    upper_pair_base: u32,
    res_spec_id: [u16; ENZYMM_MAX_TPL_RES],
    res_chain: [u16; ENZYMM_MAX_TPL_RES],
    lo2_intra: [[f32; 3]; ENZYMM_MAX_TPL_RES],
    hi2_intra: [[f32; 3]; ENZYMM_MAX_TPL_RES],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuScoreTpl {
    dim: u8,
    pad: [u8; 7],
    rmsd_threshold: f64,
    distance_cutoff: f64,
    max_dynamic_distance: f64,
    coords: [[f64; 3]; ENZYMM_MAX_TPL_ATOMS],
    dist_weight: [f64; ENZYMM_MAX_TPL_ATOMS],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuTripHot {
    x0: f32,
    y0: f32,
    z0: f32,
    res_seq: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuTripCold {
    x1: f32,
    y1: f32,
    z1: f32,
    x2: f32,
    y2: f32,
    z2: f32,
    d01: f32,
    d02: f32,
    d12: f32,
    a0: u32,
    a1: u32,
    a2: u32,
    chain_id: u16,
    pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuAtomCoord {
    x: f64,
    y: f64,
    z: f64,
    orig_idx: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuWorkItem {
    mol_idx: u32,
    tpl_idx: u32,
    i0_beg: u32,
    i0_end: u32,
    ro: [u8; ENZYMM_MAX_TPL_RES],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuHitOut {
    mol_idx: u32,
    tpl_idx: u32,
    rmsd: f64,
    atom_orig_idx: [u32; ENZYMM_MAX_TPL_ATOMS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuOverflowPair {
    mol_idx: u32,
    tpl_idx: u32,
}

type FnCreate = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    *const GpuGeomTpl,
    *const GpuScoreTpl,
    c_int,
    *const f32,
    *const f32,
    *const f32,
    *mut c_char,
    usize,
) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnVramBytes = unsafe extern "C" fn(*const c_void) -> usize;
type FnSearchBatch = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const u32,
    c_int,
    *const GpuTripHot,
    *const GpuTripCold,
    c_int,
    *const GpuAtomCoord,
    c_int,
    *const GpuWorkItem,
    c_int,
    *const GpuWorkItem,
    c_int,
    c_int,
    c_int,
    *mut GpuHitOut,
    *mut c_int,
    *mut c_int,
    c_int,
    *mut GpuOverflowPair,
    *mut c_int,
) -> c_int;

pub struct CudaEngine {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_search: FnSearchBatch,
    pub device_id: i32,
    pub device_name: String,
    pub vram_bytes: usize,
    pub n_templates: usize,
    pub n_specs: usize,
}

unsafe impl Send for CudaEngine {}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn cuda_lib_candidates() -> Vec<PathBuf> {
    let mut raw: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("ENZYMM_CUDA_LIB") {
        if !p.is_empty() {
            raw.push(PathBuf::from(p));
        }
    }
    let lib_names = ["libenzymm_cuda.so", "libenzymm_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in lib_names {
                raw.push(dir.join(name));
            }
            if let Some(parent) = dir.parent() {
                for name in lib_names {
                    raw.push(parent.join(name));
                    raw.push(parent.join("bin").join(name));
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let share = PathBuf::from(home).join(".local/share/fastbio/enzymm-fast/lib");
        for name in lib_names {
            raw.push(share.join(name));
        }
    }
    if let Some(built) = option_env!("ENZYMM_CUDA_SO_PATH") {
        let bp = PathBuf::from(built);
        raw.push(bp.clone());
        if let Some(dir) = bp.parent() {
            raw.push(dir.join("libenzymm_cuda_cu12.so"));
        }
    }
    for name in lib_names {
        raw.push(PathBuf::from(name));
    }
    let mut seen = FxHashSet::default();
    raw.into_iter().filter(|p| seen.insert(p.clone())).collect()
}

impl CudaEngine {
    pub fn new(prepared_lib: &PreparedLibrary, device_id: i32) -> Result<Self> {
        if let Ok(cvd) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let trimmed = cvd.trim();
            if trimmed.is_empty() || trimmed == "-1" || trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("nodevfiles") {
                bail!("CUDA disabled via CUDA_VISIBLE_DEVICES={cvd:?}");
            }
        }

        let geom_tpls: Vec<GpuGeomTpl> = prepared_lib
            .templates
            .iter()
            .map(|pt| GpuGeomTpl {
                dim: pt.dim as u8,
                eff_size: pt.eff_size as u8,
                pad0: 0,
                upper_pair_base: pt.upper_pair_base,
                res_spec_id: pt.res_spec_id,
                res_chain: pt.res_chain,
                lo2_intra: pt.lo2_intra_f32,
                hi2_intra: pt.hi2_intra_f32,
            })
            .collect();

        let score_tpls: Vec<GpuScoreTpl> = prepared_lib
            .templates
            .iter()
            .map(|pt| GpuScoreTpl {
                dim: pt.dim as u8,
                pad: [0; 7],
                rmsd_threshold: pt.params.rmsd,
                distance_cutoff: pt.params.distance,
                max_dynamic_distance: pt.params.max_dynamic_distance,
                coords: pt.coords,
                dist_weight: pt.dist_weight,
            })
            .collect();

        let n_up = prepared_lib.lo2_upper.len();
        let lo2_ptr = prepared_lib.lo2_upper.as_ptr() as *const f32;
        let hi2_ptr = prepared_lib.hi2_upper.as_ptr() as *const f32;
        let dm_ptr = prepared_lib.dmax00_upper.as_ptr();

        let candidates = cuda_lib_candidates();
        let mut last_err = String::from("no candidate CUDA libraries found");

        for path in &candidates {
            let lib = match unsafe { Library::new(path) } {
                Ok(l) => l,
                Err(e) => {
                    last_err = format!("dlopen({}): {e}", path.display());
                    continue;
                }
            };
            unsafe {
                let fn_create: Symbol<FnCreate> = match lib.get(b"enzymm_cuda_create\0") {
                    Ok(s) => s,
                    Err(e) => {
                        last_err = format!("sym enzymm_cuda_create({}): {e}", path.display());
                        continue;
                    }
                };
                let fn_destroy: FnDestroy = match lib.get::<FnDestroy>(b"enzymm_cuda_destroy\0") {
                    Ok(s) => *s,
                    Err(e) => {
                        last_err = format!("sym enzymm_cuda_destroy({}): {e}", path.display());
                        continue;
                    }
                };
                let fn_name: Symbol<FnDeviceName> = match lib.get(b"enzymm_cuda_device_name\0") {
                    Ok(s) => s,
                    Err(e) => {
                        last_err = format!("sym enzymm_cuda_device_name({}): {e}", path.display());
                        continue;
                    }
                };
                let fn_vram: Symbol<FnVramBytes> = match lib.get(b"enzymm_cuda_vram_bytes\0") {
                    Ok(s) => s,
                    Err(e) => {
                        last_err = format!("sym enzymm_cuda_vram_bytes({}): {e}", path.display());
                        continue;
                    }
                };
                let fn_search: FnSearchBatch = match lib.get::<FnSearchBatch>(b"enzymm_cuda_search_batch\0") {
                    Ok(s) => *s,
                    Err(e) => {
                        last_err = format!("sym enzymm_cuda_search_batch({}): {e}", path.display());
                        continue;
                    }
                };

                let mut err_buf = [0u8; 512];
                let handle = fn_create(
                    device_id,
                    geom_tpls.len() as c_int,
                    prepared_lib.specs.len() as c_int,
                    geom_tpls.as_ptr(),
                    score_tpls.as_ptr(),
                    n_up as c_int,
                    lo2_ptr,
                    hi2_ptr,
                    dm_ptr,
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                );
                if handle.is_null() {
                    let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned();
                    last_err = format!("enzymm_cuda_create({}): {msg}", path.display());
                    continue;
                }
                let device_name = CStr::from_ptr(fn_name(handle))
                    .to_string_lossy()
                    .into_owned();
                let vram_bytes = fn_vram(handle);

                return Ok(Self {
                    _lib: lib,
                    handle,
                    fn_destroy,
                    fn_search,
                    device_id,
                    device_name,
                    vram_bytes,
                    n_templates: geom_tpls.len(),
                    n_specs: prepared_lib.specs.len(),
                });
            }
        }
        Err(anyhow!(
            "could not initialize CUDA backend via libenzymm_cuda.so / libenzymm_cuda_cu12.so (last error: {last_err})"
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_batch(
        &mut self,
        molecules: &[Molecule],
        templates: &[Template],
        prepared_lib: &PreparedLibrary,
        ensemble: &ModelEnsemble,
        ignore_chain: IgnoreChain,
        filter_matches: bool,
        skip_smaller_hits: bool,
    ) -> Result<(Vec<Vec<EvaluatedMatch>>, usize)> {
        if molecules.is_empty() || prepared_lib.templates.is_empty() {
            return Ok((vec![Vec::new(); molecules.len()], 0));
        }

        if ignore_chain == IgnoreChain::Atoms {
            let res = crate::matcher::run_cpu_search(
                molecules,
                templates,
                prepared_lib,
                ensemble,
                ignore_chain,
                filter_matches,
                skip_smaller_hits,
            );
            return Ok((res, molecules.len() * prepared_lib.templates.len()));
        }

        let ignore_mode = match ignore_chain {
            IgnoreChain::Residues => 0i32,
            IgnoreChain::None => 1i32,
            IgnoreChain::Atoms => 2i32,
        };

        let do_prof = std::env::var("ENZYMM_PROFILE").is_ok();
        let t0 = std::time::Instant::now();

        let caches: Vec<MolSpecCache> = molecules
            .par_iter()
            .map(|mol| MolSpecCache::build(mol, &prepared_lib.specs))
            .collect();
        let dt_cache = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = std::time::Instant::now();
        let n_mols = molecules.len();
        let n_specs = prepared_lib.specs.len();

        // Compute prefix offsets per molecule so packing runs 100% in parallel with Rayon!
        let mut atom_bases: Vec<u32> = Vec::with_capacity(n_mols + 1);
        let mut trip_bases: Vec<u32> = Vec::with_capacity(n_mols + 1);
        let mut cur_a = 0u32;
        let mut cur_t = 0u32;
        for (mol, cache) in molecules.iter().zip(caches.iter()) {
            atom_bases.push(cur_a);
            trip_bases.push(cur_t);
            cur_a += mol.atoms.len() as u32;
            for s in &cache.by_spec {
                cur_t += s.len() as u32;
            }
        }
        atom_bases.push(cur_a);
        trip_bases.push(cur_t);
        let total_atoms = cur_a as usize;
        let total_trips = cur_t as usize;

        if total_trips == 0 {
            return Ok((vec![Vec::new(); n_mols], 0));
        }

        // Parallel per-molecule packing + worklist generation
        struct MolPack {
            spec_offs: Vec<u32>,
            atoms: Vec<GpuAtomCoord>,
            hot: Vec<GpuTripHot>,
            cold: Vec<GpuTripCold>,
            w24: Vec<GpuWorkItem>,
            w58: Vec<GpuWorkItem>,
        }

        let packed: Vec<MolPack> = (0..n_mols)
            .into_par_iter()
            .map(|mi| {
                let mol = &molecules[mi];
                let cache = &caches[mi];
                let a_base = atom_bases[mi];
                let mut t_cur = trip_bases[mi];
                let my_trips = (trip_bases[mi + 1] - trip_bases[mi]) as usize;

                let mut atoms = Vec::with_capacity(mol.atoms.len());
                for (orig_i, a) in mol.atoms.iter().enumerate() {
                    atoms.push(GpuAtomCoord {
                        x: a.x,
                        y: a.y,
                        z: a.z,
                        orig_idx: orig_i as u32,
                        pad: 0,
                    });
                }

                let mut spec_offs = Vec::with_capacity(n_specs);
                let mut hot = Vec::with_capacity(my_trips);
                let mut cold = Vec::with_capacity(my_trips);
                for s in &cache.by_spec {
                    spec_offs.push(t_cur);
                    for k in 0..s.len() {
                        hot.push(GpuTripHot {
                            x0: s.x0[k],
                            y0: s.y0[k],
                            z0: s.z0[k],
                            res_seq: s.res_seq[k],
                        });
                        cold.push(GpuTripCold {
                            x1: s.x1[k],
                            y1: s.y1[k],
                            z1: s.z1[k],
                            x2: s.x2[k],
                            y2: s.y2[k],
                            z2: s.z2[k],
                            d01: s.d01[k],
                            d02: s.d02[k],
                            d12: s.d12[k],
                            a0: a_base + s.a0[k],
                            a1: a_base + s.a1[k],
                            a2: a_base + s.a2[k],
                            chain_id: s.chain_id[k],
                            pad: 0,
                        });
                    }
                    t_cur += s.len() as u32;
                }

                let mut w24 = Vec::with_capacity(4096);
                let mut w58 = Vec::with_capacity(2048);
                for (pi, pt) in prepared_lib.templates.iter().enumerate() {
                    let dim = pt.dim;
                    let mut counts = [0u32; 8];
                    let mut ro = [0u8; 8];
                    let mut min_pos = 0usize;
                    let mut empty = false;
                    for r in 0..dim {
                        let c = cache.by_spec[pt.res_spec_id[r] as usize].len() as u32;
                        if c == 0 {
                            empty = true;
                            break;
                        }
                        counts[r] = c;
                        ro[r] = r as u8;
                        if c < counts[min_pos] {
                            min_pos = r;
                        }
                    }
                    if empty {
                        continue;
                    }
                    ro.swap(0, min_pos);
                    let r0 = ro[0] as usize;
                    let mut scores = [0.0f32; 8];
                    for &rd_u8 in ro.iter().take(dim).skip(1) {
                        let rd = rd_u8 as usize;
                        let (_, _, dmax) = prepared_lib.inter_bounds(pt, r0, rd);
                        scores[rd] = (counts[rd] as f32) * dmax;
                    }
                    for i in 2..dim {
                        let kr = ro[i];
                        let ks = scores[kr as usize];
                        let mut j = i;
                        while j > 1 && scores[ro[j - 1] as usize] > ks {
                            ro[j] = ro[j - 1];
                            j -= 1;
                        }
                        ro[j] = kr;
                    }
                    let n0 = counts[ro[0] as usize];
                    let mut beg = 0u32;
                    let (chunk, target) = if dim <= 4 {
                        (CHUNK_I0_DIM24, &mut w24)
                    } else {
                        (CHUNK_I0_DIM58, &mut w58)
                    };
                    while beg < n0 {
                        let end = (beg + chunk).min(n0);
                        target.push(GpuWorkItem {
                            mol_idx: mi as u32,
                            tpl_idx: pi as u32,
                            i0_beg: beg,
                            i0_end: end,
                            ro,
                        });
                        beg = end;
                    }
                }

                MolPack {
                    spec_offs,
                    atoms,
                    hot,
                    cold,
                    w24,
                    w58,
                }
            })
            .collect();

        let total_w24: usize = packed.iter().map(|p| p.w24.len()).sum();
        let total_w58: usize = packed.iter().map(|p| p.w58.len()).sum();

        let mut spec_off = Vec::with_capacity(n_mols * n_specs + 1);
        let mut gpu_atoms = Vec::with_capacity(total_atoms);
        let mut gpu_hot = Vec::with_capacity(total_trips);
        let mut gpu_cold = Vec::with_capacity(total_trips);
        let mut work_dim24 = Vec::with_capacity(total_w24);
        let mut work_dim58 = Vec::with_capacity(total_w58);

        for p in packed {
            spec_off.extend_from_slice(&p.spec_offs);
            gpu_atoms.extend_from_slice(&p.atoms);
            gpu_hot.extend_from_slice(&p.hot);
            gpu_cold.extend_from_slice(&p.cold);
            work_dim24.extend_from_slice(&p.w24);
            work_dim58.extend_from_slice(&p.w58);
        }
        spec_off.push(total_trips as u32);
        let dt_pack_work = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = std::time::Instant::now();
        let mut max_cands_cap = (n_mols * 4096).max(65536);
        let mut max_hits_cap = (n_mols * 1024).max(16384);
        let mut max_ov_cap = (n_mols * 64).max(4096);
        let mut hits_buf: Vec<GpuHitOut>;
        let mut ov_buf: Vec<GpuOverflowPair>;
        let mut n_hits: c_int = 0;
        let mut n_cands: c_int = 0;
        let mut n_ov: c_int = 0;
        let mut gpu_retries = 0usize;

        loop {
            hits_buf = vec![
                GpuHitOut {
                    mol_idx: 0,
                    tpl_idx: 0,
                    rmsd: 0.0,
                    atom_orig_idx: [0; ENZYMM_MAX_TPL_ATOMS],
                };
                max_hits_cap
            ];
            ov_buf = vec![
                GpuOverflowPair {
                    mol_idx: 0,
                    tpl_idx: 0,
                };
                max_ov_cap
            ];
            let rc = unsafe {
                (self.fn_search)(
                    self.handle,
                    n_mols as c_int,
                    spec_off.as_ptr(),
                    gpu_hot.len() as c_int,
                    gpu_hot.as_ptr(),
                    gpu_cold.as_ptr(),
                    gpu_atoms.len() as c_int,
                    gpu_atoms.as_ptr(),
                    work_dim24.len() as c_int,
                    work_dim24.as_ptr(),
                    work_dim58.len() as c_int,
                    work_dim58.as_ptr(),
                    ignore_mode,
                    max_cands_cap as c_int,
                    max_hits_cap as c_int,
                    hits_buf.as_mut_ptr(),
                    &mut n_hits,
                    &mut n_cands,
                    max_ov_cap as c_int,
                    ov_buf.as_mut_ptr(),
                    &mut n_ov,
                )
            };
            if rc != 0 {
                bail!("enzymm_cuda_search_batch failed with cudaError={rc}");
            }
            if (n_cands as usize) <= max_cands_cap
                && (n_hits as usize) <= max_hits_cap
                && (n_ov as usize) <= max_ov_cap
            {
                break;
            }
            gpu_retries += 1;
            if (n_cands as usize) > max_cands_cap {
                max_cands_cap = (n_cands as usize) + 8192;
            }
            if (n_hits as usize) > max_hits_cap {
                max_hits_cap = (n_hits as usize) + 2048;
            }
            if (n_ov as usize) > max_ov_cap {
                max_ov_cap = (n_ov as usize) + 1024;
            }
        }
        let dt_gpu = t2.elapsed().as_secs_f64() * 1e3;
        let t3 = std::time::Instant::now();

        let mut best_map: FxHashMap<(usize, usize), GpuHitOut> = FxHashMap::default();
        for &h in &hits_buf[..(n_hits as usize)] {
            let key = (h.mol_idx as usize, h.tpl_idx as usize);
            match best_map.get_mut(&key) {
                Some(cur) => {
                    if h.rmsd < cur.rmsd {
                        *cur = h;
                    }
                }
                None => {
                    best_map.insert(key, h);
                }
            }
        }

        let mut ov_pairs: Vec<(usize, usize)> = ov_buf[..(n_ov as usize)]
            .iter()
            .map(|p| (p.mol_idx as usize, p.tpl_idx as usize))
            .collect();
        ov_pairs.sort_unstable();
        ov_pairs.dedup();
        let total_overflows = ov_pairs.len();

        let mut per_mol_raw: Vec<Vec<(usize, RawHit)>> = vec![Vec::new(); n_mols];
        let ov_set: FxHashSet<(usize, usize)> = ov_pairs.iter().copied().collect();
        for ((mi, pi), h) in best_map {
            if ov_set.contains(&(mi, pi)) {
                continue;
            }
            let pt = &prepared_lib.templates[pi];
            let m_atoms = pt.dim * 3;
            per_mol_raw[mi].push((
                pi,
                RawHit {
                    tpl_idx: pt.tpl_idx,
                    rmsd: h.rmsd,
                    atom_indices: h.atom_orig_idx[..m_atoms].to_vec(),
                },
            ));
        }

        if !ov_pairs.is_empty() {
            let ov_hits: Vec<(usize, usize, RawHit)> = ov_pairs
                .par_chunks(8)
                .flat_map_iter(|chunk| {
                    let mut sc = SearchScratch::default();
                    let mut local = Vec::new();
                    for &(mi, pi) in chunk {
                        if let Some(rh) = search_one_template_cached(
                            &molecules[mi],
                            &caches[mi],
                            prepared_lib,
                            &prepared_lib.templates[pi],
                            ignore_chain,
                            &mut sc,
                        ) {
                            local.push((mi, pi, rh));
                        }
                    }
                    local
                })
                .collect();
            for (mi, pi, rh) in ov_hits {
                per_mol_raw[mi].push((pi, rh));
            }
        }

        let results: Vec<Vec<EvaluatedMatch>> = per_mol_raw
            .into_par_iter()
            .enumerate()
            .map(|(mi, raw_list)| {
                let mol = &molecules[mi];
                if skip_smaller_hits {
                    let mut by_size: std::collections::BTreeMap<usize, Vec<EvaluatedMatch>> =
                        std::collections::BTreeMap::new();
                    for (pi, rh) in raw_list {
                        let pt = &prepared_lib.templates[pi];
                        let ev = evaluate_raw_hit(
                            mol,
                            &templates[pt.tpl_idx],
                            &rh,
                            pt.params.distance,
                            ensemble,
                        );
                        by_size.entry(pt.eff_size).or_default().push(ev);
                    }
                    for (_sz, list) in by_size.into_iter().rev() {
                        let fin = finalize_molecule_matches(templates, list, filter_matches);
                        if !fin.is_empty() {
                            return fin;
                        }
                    }
                    Vec::new()
                } else {
                    let evals: Vec<EvaluatedMatch> = raw_list
                        .into_iter()
                        .map(|(pi, rh)| {
                            let pt = &prepared_lib.templates[pi];
                            evaluate_raw_hit(
                                mol,
                                &templates[pt.tpl_idx],
                                &rh,
                                pt.params.distance,
                                ensemble,
                            )
                        })
                        .collect();
                    finalize_molecule_matches(templates, evals, filter_matches)
                }
            })
            .collect();

        if do_prof {
            let dt_post = t3.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[GPU_PROF] mols={} trips={} w24={} w58={} cands={} hits={} ov={} retries={} | cache={:.1}ms pack+work={:.1}ms gpu={:.1}ms post+ov={:.1}ms",
                n_mols,
                gpu_hot.len(),
                work_dim24.len(),
                work_dim58.len(),
                n_cands,
                n_hits,
                total_overflows,
                gpu_retries,
                dt_cache,
                dt_pack_work,
                dt_gpu,
                dt_post
            );
        }

        Ok((results, total_overflows))
    }
}

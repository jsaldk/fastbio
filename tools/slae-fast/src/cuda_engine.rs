use crate::graph::CsrGraph;
use crate::pdb::ParsedStructure;
use crate::weights::SlaeWeights;
use anyhow::{anyhow, bail, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

pub const SLAE_PREC_BF16: i32 = 0;
pub const SLAE_PREC_FP32: i32 = 1;
pub const SLAE_PREC_TF32: i32 = 2;
pub const SLAE_PREC_FP8: i32 = 3;
pub const SLAE_PREC_FP16: i32 = 4;

#[repr(C)]
struct SlaeCudaWeightsDesc {
    r_max: f32,
    poly_p: f32,
    bessel_prefactor: f32,
    per_layer_cutoffs: [f32; 3],
    res_old: [f32; 2],
    res_new: [f32; 2],
    bessel_weights: [f32; 8],
    rb_mean: [f32; 8],
    rb_inv_std: [f32; 8],
    w3j1_diag: [f32; 3],
    tensors: [*const f32; 21],
}

type FnCreate = unsafe extern "C" fn(
    c_int,
    c_int,
    *const SlaeCudaWeightsDesc,
    *mut c_char,
    usize,
) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnMaxInt = unsafe extern "C" fn(*const c_void) -> c_int;
type FnVramBytes = unsafe extern "C" fn(*const c_void) -> usize;
type FnSubmitTile = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const u8,
    *const u32,
    *const u32,
    *const u32,
    *const f32,
    c_int,
) -> c_int;
type FnFinishTile = unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut f32) -> c_int;
type FnTestGemm = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    *mut f32,
) -> c_int;

pub struct CudaEngine {
    _lib: Library,
    handle: *mut c_void,
    fn_destroy: FnDestroy,
    fn_submit: FnSubmitTile,
    fn_finish: FnFinishTile,
    scratch_out: Vec<f32>,
    tile_scratch: TileScratch,
    fallback_safe: Option<Box<CudaEngine>>,
    pub device_id: i32,
    pub device_name: String,
    pub precision: i32,
    pub max_tile_edges: usize,
    pub max_tile_atoms: usize,
    pub vram_bytes: usize,
}

unsafe impl Send for CudaEngine {}

fn find_cuda_lib() -> Result<Library> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("SLAE_CUDA_LIB") {
        candidates.push(PathBuf::from(p));
    }
    let lib_names = ["libslae_cuda.so", "libslae_cuda_cu12.so"];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in lib_names {
                candidates.push(dir.join(name));
            }
            if let Some(parent) = dir.parent() {
                for name in lib_names {
                    candidates.push(parent.join(name));
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let share = PathBuf::from(home).join(".local/share/fastbio/slae-fast/lib");
        for name in lib_names {
            candidates.push(share.join(name));
        }
    }
    if let Some(built) = option_env!("SLAE_CUDA_SO_PATH") {
        let bp = PathBuf::from(built);
        candidates.push(bp.clone());
        if let Some(dir) = bp.parent() {
            candidates.push(dir.join("libslae_cuda_cu12.so"));
        }
    }
    for name in lib_names {
        candidates.push(PathBuf::from(name));
    }

    let mut last_err = String::new();
    for path in &candidates {
        match unsafe { Library::new(path) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last_err = format!("{}: {e}", path.display()),
        }
    }
    Err(anyhow!("could not load libslae_cuda.so / libslae_cuda_cu12.so (last error: {last_err})"))
}

impl CudaEngine {
    pub fn new(weights: &SlaeWeights, device_id: i32, precision: i32) -> Result<Self> {
        let lib = find_cuda_lib()?;
        unsafe {
            let fn_create: Symbol<FnCreate> = lib.get(b"slae_cuda_create\0")?;
            let fn_destroy: FnDestroy = *lib.get::<FnDestroy>(b"slae_cuda_destroy\0")?;
            let fn_name: Symbol<FnDeviceName> = lib.get(b"slae_cuda_device_name\0")?;
            let fn_prec: Symbol<FnMaxInt> = lib.get(b"slae_cuda_resolved_precision\0")?;
            let fn_max_e: Symbol<FnMaxInt> = lib.get(b"slae_cuda_max_tile_edges\0")?;
            let fn_max_a: Symbol<FnMaxInt> = lib.get(b"slae_cuda_max_tile_atoms\0")?;
            let fn_vram: Symbol<FnVramBytes> = lib.get(b"slae_cuda_vram_bytes\0")?;
            let fn_submit: FnSubmitTile = *lib.get::<FnSubmitTile>(b"slae_cuda_submit_tile\0")?;
            let fn_finish: FnFinishTile = *lib.get::<FnFinishTile>(b"slae_cuda_finish_tile\0")?;

            let mut tensors = [std::ptr::null::<f32>(); 21];
            for i in 0..21 {
                tensors[i] = weights.tensor(i).as_ptr();
            }
            let desc = SlaeCudaWeightsDesc {
                r_max: weights.r_max,
                poly_p: weights.poly_p,
                bessel_prefactor: weights.bessel_prefactor,
                per_layer_cutoffs: weights.per_layer_cutoffs,
                res_old: weights.res_old,
                res_new: weights.res_new,
                bessel_weights: weights.bessel_weights,
                rb_mean: weights.rb_mean,
                rb_inv_std: weights.rb_inv_std,
                w3j1_diag: weights.w3j1_diag,
                tensors,
            };

            let mut err_buf = [0u8; 512];
            let handle = fn_create(
                device_id,
                precision,
                &desc,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            );
            if handle.is_null() {
                let msg = CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned();
                bail!("slae_cuda_create failed: {msg}");
            }
            let device_name = CStr::from_ptr(fn_name(handle))
                .to_string_lossy()
                .into_owned();
            let resolved_prec = fn_prec(handle) as i32;
            let max_tile_edges = fn_max_e(handle) as usize;
            let max_tile_atoms = fn_max_a(handle) as usize;
            let vram_bytes = fn_vram(handle);

            Ok(Self {
                _lib: lib,
                handle,
                fn_destroy,
                fn_submit,
                fn_finish,
                scratch_out: vec![0.0f32; max_tile_atoms * 128],
                tile_scratch: TileScratch::new(max_tile_atoms, max_tile_edges),
                fallback_safe: None,
                device_id,
                device_name,
                precision: resolved_prec,
                max_tile_edges,
                max_tile_atoms,
                vram_bytes,
            })
        }
    }

    /// Packed tile payload ready to submit to CUDA.
    /// In FP16 mode, any tile that overflows to Inf/NaN (e.g. clashing outlier atoms)
    /// is automatically retried in TF32/FP32 for zero-loss output.
    pub fn pack_and_encode_batch(
        &mut self,
        weights: &SlaeWeights,
        items: &[(&ParsedStructure, &CsrGraph)],
    ) -> Result<Vec<Vec<f32>>> {
        let mut atom_outputs: Vec<Vec<f32>> = items
            .iter()
            .map(|(st, _)| vec![0.0f32; st.pos.len() * 128])
            .collect();

        // Plan tile segments cheaply upfront; build each tile lazily right before submit
        // so tile 0 launches immediately and tile t+1 packs while tile t runs on GPU.
        let max_pos = self.max_tile_atoms * 2;
        let tile_plans = plan_tile_segments(items, self.max_tile_atoms, self.max_tile_edges, max_pos)?;
        let mut overflow_tiles: Vec<usize> = Vec::new();

        // Double-buffered pipelined submission across slots 0 and 1
        let mut in_flight: Option<(usize, usize, usize)> = None; // (plan_idx, slot, n_atoms)
        for (ti, segs) in tile_plans.iter().enumerate() {
            let slot = ti & 1;
            self.tile_scratch.build(items, segs);
            let n_atoms = self.tile_scratch.n_atoms;
            let n_edges = self.tile_scratch.n_edges;
            let rc = unsafe {
                (self.fn_submit)(
                    self.handle,
                    slot as c_int,
                    n_atoms as c_int,
                    n_edges as c_int,
                    self.tile_scratch.pos_xyz.as_ptr(),
                    self.tile_scratch.atom_type.as_ptr(),
                    self.tile_scratch.row_ptr.as_ptr(),
                    self.tile_scratch.col_idx.as_ptr(),
                    self.tile_scratch.edge_center.as_ptr(),
                    self.tile_scratch.node_norm.as_ptr(),
                    self.tile_scratch.atom_type.len() as c_int,
                )
            };
            if rc != 0 {
                bail!("slae_cuda_submit_tile failed with rc={rc}");
            }

            // Finish previous tile while current tile is running on GPU
            if let Some((prev_ti, prev_slot, prev_atoms)) = in_flight.take() {
                if self.finish_and_scatter(&tile_plans[prev_ti], prev_slot, prev_atoms, &mut atom_outputs)? {
                    overflow_tiles.push(prev_ti);
                }
            }
            in_flight = Some((ti, slot, n_atoms));
        }
        if let Some((last_ti, last_slot, last_atoms)) = in_flight {
            if self.finish_and_scatter(&tile_plans[last_ti], last_slot, last_atoms, &mut atom_outputs)? {
                overflow_tiles.push(last_ti);
            }
        }

        // Automatic overflow recovery for FP16: re-run only affected tiles in TF32 (or FP32 on sm<80)
        if !overflow_tiles.is_empty() {
            eprintln!(
                "WARN slae-fast: FP16 overflow detected in {} tile(s); retrying affected tile(s) in TF32/FP32",
                overflow_tiles.len()
            );
            if self.fallback_safe.is_none() {
                self.fallback_safe = Some(Box::new(CudaEngine::new(
                    weights,
                    self.device_id,
                    SLAE_PREC_TF32,
                )?));
            }
            let fb = self.fallback_safe.as_mut().unwrap();
            for ti in overflow_tiles {
                let segs = &tile_plans[ti];
                fb.tile_scratch.build(items, segs);
                let n_atoms = fb.tile_scratch.n_atoms;
                let n_edges = fb.tile_scratch.n_edges;
                let rc = unsafe {
                    (fb.fn_submit)(
                        fb.handle,
                        0,
                        n_atoms as c_int,
                        n_edges as c_int,
                        fb.tile_scratch.pos_xyz.as_ptr(),
                        fb.tile_scratch.atom_type.as_ptr(),
                        fb.tile_scratch.row_ptr.as_ptr(),
                        fb.tile_scratch.col_idx.as_ptr(),
                        fb.tile_scratch.edge_center.as_ptr(),
                        fb.tile_scratch.node_norm.as_ptr(),
                        fb.tile_scratch.atom_type.len() as c_int,
                    )
                };
                if rc != 0 {
                    bail!("fallback slae_cuda_submit_tile failed with rc={rc}");
                }
                let _ = fb.finish_and_scatter(segs, 0, n_atoms, &mut atom_outputs)?;
            }
        }

        Ok(atom_outputs)
    }

    /// Returns Ok(true) if FP16 non-finite overflow was detected in this tile.
    fn finish_and_scatter(
        &mut self,
        segments: &[TileSegment],
        slot: usize,
        n_atoms: usize,
        atom_outputs: &mut [Vec<f32>],
    ) -> Result<bool> {
        let needed = n_atoms * 128;
        if self.scratch_out.len() < needed {
            self.scratch_out.resize(needed, 0.0);
        }
        let rc = unsafe {
            (self.fn_finish)(self.handle, slot as c_int, n_atoms as c_int, self.scratch_out.as_mut_ptr())
        };
        if rc != 0 {
            bail!("slae_cuda_finish_tile failed with rc={rc}");
        }
        if self.precision == SLAE_PREC_FP16 && self.scratch_out[..needed].iter().any(|v| !v.is_finite()) {
            return Ok(true);
        }
        let mut off = 0usize;
        for seg in segments {
            let count = seg.a1 - seg.a0;
            let dst = &mut atom_outputs[seg.item_idx][seg.a0 * 128..seg.a1 * 128];
            dst.copy_from_slice(&self.scratch_out[off * 128..(off + count) * 128]);
            off += count;
        }
        Ok(false)
    }

    pub fn test_gemm(device_id: i32, precision: i32, m: i32, n: i32, k: i32, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        let lib = find_cuda_lib()?;
        let mut c = vec![0.0f32; (m as usize) * (n as usize)];
        unsafe {
            let fn_test: Symbol<FnTestGemm> = lib.get(b"slae_cuda_test_gemm\0")?;
            let rc = fn_test(device_id, precision, m, n, k, a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
            if rc != 0 {
                bail!("slae_cuda_test_gemm failed with rc={rc}");
            }
        }
        Ok(c)
    }
}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

struct TileSegment {
    item_idx: usize,
    a0: usize,
    a1: usize,
}

struct TileScratch {
    n_atoms: usize,
    n_edges: usize,
    pos_xyz: Vec<f32>,
    atom_type: Vec<u8>,
    row_ptr: Vec<u32>,
    col_idx: Vec<u32>,
    edge_center: Vec<u32>,
    node_norm: Vec<f32>,
    seg_center_base: Vec<usize>,
    ext_stamp: Vec<u32>,
    ext_idx: Vec<u32>,
    cur_stamp: u32,
}

impl TileScratch {
    fn new(max_atoms: usize, max_edges: usize) -> Self {
        Self {
            n_atoms: 0,
            n_edges: 0,
            pos_xyz: Vec::with_capacity(max_atoms * 6),
            atom_type: Vec::with_capacity(max_atoms * 2),
            row_ptr: Vec::with_capacity(max_atoms + 1),
            col_idx: Vec::with_capacity(max_edges),
            edge_center: Vec::with_capacity(max_edges),
            node_norm: Vec::with_capacity(max_atoms),
            seg_center_base: Vec::with_capacity(32),
            ext_stamp: Vec::new(),
            ext_idx: Vec::new(),
            cur_stamp: 0,
        }
    }

    fn build(&mut self, items: &[(&ParsedStructure, &CsrGraph)], segments: &[TileSegment]) {
        self.pos_xyz.clear();
        self.atom_type.clear();
        self.row_ptr.clear();
        self.col_idx.clear();
        self.edge_center.clear();
        self.node_norm.clear();
        self.seg_center_base.clear();
        self.row_ptr.push(0);

        for seg in segments {
            let (st, g) = items[seg.item_idx];
            let base = self.atom_type.len();
            self.seg_center_base.push(base);
            for a in seg.a0..seg.a1 {
                let p = st.pos[a];
                self.pos_xyz.push(p[0]);
                self.pos_xyz.push(p[1]);
                self.pos_xyz.push(p[2]);
                self.atom_type.push(st.atom_type[a]);
                self.node_norm.push(g.node_norm[a]);
            }
        }
        self.n_atoms = self.atom_type.len();

        for (si, seg) in segments.iter().enumerate() {
            let (st, g) = items[seg.item_idx];
            let base = self.seg_center_base[si];
            let whole_protein = seg.a0 == 0 && seg.a1 == st.pos.len();
            if !whole_protein {
                if self.ext_stamp.len() < st.pos.len() {
                    self.ext_stamp.resize(st.pos.len(), 0);
                    self.ext_idx.resize(st.pos.len(), 0);
                }
                self.cur_stamp = self.cur_stamp.wrapping_add(1);
                if self.cur_stamp == 0 {
                    self.ext_stamp.fill(0);
                    self.cur_stamp = 1;
                }
            }
            let stamp = self.cur_stamp;

            for a in seg.a0..seg.a1 {
                let local_c = (base + (a - seg.a0)) as u32;
                let re0 = g.row_ptr[a] as usize;
                let re1 = g.row_ptr[a + 1] as usize;
                if whole_protein {
                    for &gn in &g.col_idx[re0..re1] {
                        self.col_idx.push(base as u32 + gn);
                        self.edge_center.push(local_c);
                    }
                } else {
                    for &gn_u32 in &g.col_idx[re0..re1] {
                        let gn = gn_u32 as usize;
                        let local_n = if gn >= seg.a0 && gn < seg.a1 {
                            (base + (gn - seg.a0)) as u32
                        } else if self.ext_stamp[gn] == stamp {
                            self.ext_idx[gn]
                        } else {
                            let idx = self.atom_type.len() as u32;
                            let p = st.pos[gn];
                            self.pos_xyz.push(p[0]);
                            self.pos_xyz.push(p[1]);
                            self.pos_xyz.push(p[2]);
                            self.atom_type.push(st.atom_type[gn]);
                            self.ext_stamp[gn] = stamp;
                            self.ext_idx[gn] = idx;
                            idx
                        };
                        self.col_idx.push(local_n);
                        self.edge_center.push(local_c);
                    }
                }
                self.row_ptr.push(self.col_idx.len() as u32);
            }
        }
        self.n_edges = self.col_idx.len();
    }
}

/// Plan multiple proteins (and split across tile boundaries greedily) into GPU tile segments
/// so every non-final tile is ~99% full (`n_edges <= max_edges`, `n_atoms <= max_atoms`,
/// `n_pos_total <= max_pos`). Splitting a protein across tiles is mathematically identical
/// because every center atom is strictly local.
fn plan_tile_segments(
    items: &[(&ParsedStructure, &CsrGraph)],
    max_atoms: usize,
    max_edges: usize,
    max_pos: usize,
) -> Result<Vec<Vec<TileSegment>>> {
    let mut plans: Vec<Vec<TileSegment>> = Vec::new();
    let mut cur_segments: Vec<TileSegment> = Vec::new();
    let mut cur_atoms = 0usize;
    let mut cur_edges = 0usize;
    let mut cur_pos_est = 0usize;

    let flush = |segments: &mut Vec<TileSegment>,
                 plans: &mut Vec<Vec<TileSegment>>,
                 cur_atoms: &mut usize,
                 cur_edges: &mut usize,
                 cur_pos_est: &mut usize| {
        if segments.is_empty() {
            return;
        }
        plans.push(std::mem::take(segments));
        *cur_atoms = 0;
        *cur_edges = 0;
        *cur_pos_est = 0;
    };

    for (item_idx, (st, g)) in items.iter().enumerate() {
        let n_atoms = st.pos.len();
        let mut a0 = 0usize;
        while a0 < n_atoms {
            let rem_atoms = max_atoms.saturating_sub(cur_atoms);
            let rem_edges = max_edges.saturating_sub(cur_edges);
            let rem_pos = max_pos.saturating_sub(cur_pos_est);
            let whole_fits = a0 == 0
                && n_atoms <= rem_atoms
                && g.col_idx.len() <= rem_edges
                && n_atoms <= rem_pos;

            if whole_fits {
                cur_segments.push(TileSegment {
                    item_idx,
                    a0: 0,
                    a1: n_atoms,
                });
                cur_atoms += n_atoms;
                cur_edges += g.col_idx.len();
                cur_pos_est += n_atoms;
                break;
            }

            let max_a_here = rem_atoms.min(rem_pos / 2);
            let mut a1 = a0;
            let mut e_acc = 0usize;
            while a1 < n_atoms && (a1 - a0) < max_a_here {
                let deg = (g.row_ptr[a1 + 1] - g.row_ptr[a1]) as usize;
                if deg > max_edges {
                    bail!("single atom has {deg} edges > max_edges {max_edges}");
                }
                if e_acc + deg > rem_edges {
                    break;
                }
                e_acc += deg;
                a1 += 1;
            }

            if a1 > a0 {
                cur_segments.push(TileSegment { item_idx, a0, a1 });
                cur_atoms += a1 - a0;
                cur_edges += e_acc;
                cur_pos_est += (a1 - a0) * 2;
                a0 = a1;
                if a0 < n_atoms || cur_edges >= max_edges.saturating_sub(1024) || cur_atoms >= max_atoms.saturating_sub(32) {
                    flush(&mut cur_segments, &mut plans, &mut cur_atoms, &mut cur_edges, &mut cur_pos_est);
                }
            } else {
                if cur_segments.is_empty() {
                    bail!("cannot fit atom {a0} of structure {item_idx} into empty tile");
                }
                flush(&mut cur_segments, &mut plans, &mut cur_atoms, &mut cur_edges, &mut cur_pos_est);
            }
        }
    }

    flush(&mut cur_segments, &mut plans, &mut cur_atoms, &mut cur_edges, &mut cur_pos_est);
    Ok(plans)
}

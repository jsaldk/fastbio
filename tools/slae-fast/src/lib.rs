pub mod cpu_engine;
pub mod cuda_engine;
pub mod graph;
pub mod output;
pub mod pdb;
pub mod quantize;
pub mod weights;

use crate::cpu_engine::{pool_embeddings, CpuBackend, CpuEncoder, CpuPrecision};
use crate::cuda_engine::{
    CudaEngine, SLAE_PREC_BF16, SLAE_PREC_FP16, SLAE_PREC_FP32, SLAE_PREC_FP8, SLAE_PREC_TF32,
};
use crate::graph::{build_radius_graph, csr_from_edge_list, CsrGraph, DEFAULT_MAX_NUM_NEIGHBORS};
use crate::output::{f32_to_bf16_bits, f32_to_f16_bits, EncodedProtein};
use crate::pdb::{parse_structure_file, ParsedStructure};
use crate::quantize::quantize_residues;
use crate::weights::{Codebook, SlaeWeights};
use anyhow::Result;
use rayon::prelude::*;
use std::ffi::{c_char, c_float, c_int, CStr};
use std::path::Path;

pub const SLAE_OUT_FP32: c_int = 0;
pub const SLAE_OUT_BF16: c_int = 1;
pub const SLAE_OUT_FP16: c_int = 2;

pub const SLAE_MODE_CONTINUOUS: c_int = 0;
pub const SLAE_MODE_DISCRETE: c_int = 1;
pub const SLAE_MODE_BOTH: c_int = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Auto,
    Bf16,
    Fp32,
    Tf32,
    Fp8,
}

pub struct EncodeOptions {
    pub radius: f32,
    pub want_atoms: bool,
    pub want_residues: bool,
    pub want_protein: bool,
    pub atom_level_graph_pool: bool,
    pub min_plddt: Option<f32>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            radius: 6.0,
            want_atoms: false,
            want_residues: true,
            want_protein: true,
            atom_level_graph_pool: false,
            min_plddt: None,
        }
    }
}

pub fn finalize_encoded_protein(
    st: ParsedStructure,
    avg_neighbors: f32,
    atom_emb: Vec<f32>,
    codebook: Option<&Codebook>,
    opts: &EncodeOptions,
) -> EncodedProtein {
    let need_res = opts.want_residues || opts.want_protein || codebook.is_some();
    let (res_emb, prot_emb) = if need_res {
        pool_embeddings(&atom_emb, &st.res_atom_ptr, opts.atom_level_graph_pool)
    } else {
        (Vec::new(), [0.0f32; 128])
    };
    let codes = codebook.map(|cb| quantize_residues(&res_emb, &st.plddt, cb, opts.min_plddt));
    EncodedProtein {
        id: st.id,
        n_residues: st.n_residues,
        n_atoms: st.pos.len(),
        avg_neighbors,
        sequence: st.sequence,
        plddt: st.plddt,
        atom_embeddings: if opts.want_atoms { Some(atom_emb) } else { None },
        residue_embeddings: if opts.want_residues { Some(res_emb) } else { None },
        protein_embedding: if opts.want_protein { Some(prot_emb) } else { None },
        codes,
    }
}

fn pool_atoms_by_residue_index(
    atom_emb: &[f32],
    residue_index: &[u32],
    n_residues: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_residues * 128];
    let mut counts = vec![0u32; n_residues];
    for (a, &r_u32) in residue_index.iter().enumerate() {
        let r = r_u32 as usize;
        if r < n_residues {
            counts[r] += 1;
            let src = &atom_emb[a * 128..(a + 1) * 128];
            let dst = &mut out[r * 128..(r + 1) * 128];
            for d in 0..128 {
                dst[d] += src[d];
            }
        }
    }
    for r in 0..n_residues {
        if counts[r] > 1 {
            let inv = 1.0f32 / (counts[r] as f32);
            let dst = &mut out[r * 128..(r + 1) * 128];
            for d in 0..128 {
                dst[d] *= inv;
            }
        }
    }
    out
}

// --------------------------------------------------------------------------
// C ABI exports (matching include/slae_fast.h)
// --------------------------------------------------------------------------
pub struct SlaeFastHandle {
    weights: Box<SlaeWeights>,
    codebook: Option<Codebook>,
    cuda: Option<CudaEngine>,
    cpu_backend: CpuBackend,
    cpu_precision: CpuPrecision,
    backend_name_c: std::ffi::CString,
}

#[repr(C)]
pub struct SlaeFastResult {
    pub n_residues: usize,
    pub n_atoms: usize,
    pub avg_neighbors: f32,
    pub residue_embeddings: *mut f32, // [n_residues * 128]
    pub protein_embedding: [f32; 128],
    pub codes: *mut i16,              // [n_residues] or NULL if no codebook
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_set_num_threads(n_threads: c_int) {
    if n_threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads as usize)
            .build_global();
    }
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_backend_name(handle: *const SlaeFastHandle) -> *const c_char {
    if handle.is_null() {
        return std::ptr::null();
    }
    (&*handle).backend_name_c.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_create(
    weights_path: *const c_char,
    codebook_path: *const c_char,
    use_cuda: c_int,
    device_id: c_int,
    precision: c_int,
) -> *mut SlaeFastHandle {
    if weights_path.is_null() {
        return std::ptr::null_mut();
    }
    let wpath = match CStr::from_ptr(weights_path).to_str() {
        Ok(s) => Path::new(s),
        Err(_) => return std::ptr::null_mut(),
    };
    let weights = match SlaeWeights::load(wpath) {
        Ok(w) => Box::new(w),
        Err(_) => return std::ptr::null_mut(),
    };
    let codebook = if !codebook_path.is_null() {
        CStr::from_ptr(codebook_path)
            .to_str()
            .ok()
            .and_then(|s| if s.is_empty() { None } else { Codebook::load(Path::new(s)).ok() })
    } else {
        None
    };

    let cuda_prec = match precision {
        -1 | 4 => SLAE_PREC_FP16,
        0 => SLAE_PREC_BF16,
        1 => SLAE_PREC_FP32,
        2 => SLAE_PREC_TF32,
        3 => SLAE_PREC_FP8,
        _ => SLAE_PREC_FP16,
    };
    // use_cuda: 0=cpu only, 1=strict cuda, 2=auto (try cuda, fall back to cpu)
    let cuda = match use_cuda {
        0 => None,
        1 => match CudaEngine::new(&weights, device_id, cuda_prec) {
            Ok(c) => Some(c),
            Err(_) => return std::ptr::null_mut(),
        },
        _ => CudaEngine::new(&weights, device_id, cuda_prec).ok(),
    };
    let cpu_precision = if precision == 1 || precision == 4 {
        CpuPrecision::Fp32
    } else {
        CpuPrecision::Auto
    };
    let backend_str = if let Some(ref c) = cuda {
        let p_name = match c.precision {
            SLAE_PREC_FP32 => "fp32",
            SLAE_PREC_TF32 => "tf32",
            SLAE_PREC_FP8 => "fp8",
            SLAE_PREC_FP16 => "fp16",
            _ => "bf16",
        };
        format!("cuda:{}:{p_name}", c.device_name)
    } else {
        let cpu = CpuEncoder::new(&weights, CpuBackend::Auto, cpu_precision);
        cpu.mode_name().to_string()
    };
    let backend_name_c = std::ffi::CString::new(backend_str).unwrap_or_default();

    Box::into_raw(Box::new(SlaeFastHandle {
        weights,
        codebook,
        cuda,
        cpu_backend: CpuBackend::Auto,
        cpu_precision,
        backend_name_c,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_destroy(handle: *mut SlaeFastHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_encode_pdb(
    handle: *mut SlaeFastHandle,
    pdb_path: *const c_char,
    radius: c_float,
    min_plddt: c_float, // <= 0 disables pLDDT masking
    out: *mut SlaeFastResult,
) -> c_int {
    if handle.is_null() || pdb_path.is_null() || out.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let pstr = match CStr::from_ptr(pdb_path).to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let st = match parse_structure_file(Path::new(pstr), None) {
        Ok(s) => s,
        Err(_) => return -3,
    };
    let g = match build_radius_graph(&st.pos, radius, DEFAULT_MAX_NUM_NEIGHBORS) {
        Ok(g) => g,
        Err(_) => return -4,
    };
    let atom_emb = if let Some(cuda) = h.cuda.as_mut() {
        match cuda.pack_and_encode_batch(&h.weights, &[(&st, &g)]) {
            Ok(mut v) => v.pop().unwrap_or_default(),
            Err(_) => return -5,
        }
    } else {
        let cpu = CpuEncoder::new(&h.weights, h.cpu_backend, h.cpu_precision);
        cpu.encode_atoms(&st, &g)
    };
    let opts = EncodeOptions {
        radius,
        want_atoms: false,
        want_residues: true,
        want_protein: true,
        atom_level_graph_pool: false,
        min_plddt: if min_plddt > 0.0 { Some(min_plddt) } else { None },
    };
    let enc = finalize_encoded_protein(st, g.avg_neighbors, atom_emb, h.codebook.as_ref(), &opts);
    let res_vec = enc.residue_embeddings.unwrap_or_default().into_boxed_slice();
    let res_ptr = Box::into_raw(res_vec) as *mut f32;
    let codes_ptr = match enc.codes {
        Some(c) => Box::into_raw(c.into_boxed_slice()) as *mut i16,
        None => std::ptr::null_mut(),
    };
    *out = SlaeFastResult {
        n_residues: enc.n_residues,
        n_atoms: enc.n_atoms,
        avg_neighbors: enc.avg_neighbors,
        residue_embeddings: res_ptr,
        protein_embedding: enc.protein_embedding.unwrap_or([0.0; 128]),
        codes: codes_ptr,
    };
    0
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_free_result(res: *mut SlaeFastResult) {
    if res.is_null() {
        return;
    }
    let r = &mut *res;
    if !r.residue_embeddings.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(r.residue_embeddings, r.n_residues * 128);
        drop(Box::from_raw(slice));
        r.residue_embeddings = std::ptr::null_mut();
    }
    if !r.codes.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(r.codes, r.n_residues);
        drop(Box::from_raw(slice));
        r.codes = std::ptr::null_mut();
    }
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_codebook_k(handle: *const SlaeFastHandle) -> c_int {
    if handle.is_null() {
        return 0;
    }
    let h = &*handle;
    h.codebook.as_ref().map(|c| c.k as c_int).unwrap_or(0)
}

#[repr(C)]
pub struct SlaeFastResultEx {
    pub n_residues: usize,
    pub n_atoms: usize,
    pub avg_neighbors: f32,
    pub out_dtype: c_int,
    pub output_mode: c_int,
    pub residue_embeddings_f32: *mut f32, // non-null when mode!=DISCRETE && out_dtype==FP32
    pub residue_embeddings_u16: *mut u16, // non-null when mode!=DISCRETE && out_dtype==BF16/FP16
    pub protein_embedding_f32: [f32; 128],
    pub protein_embedding_u16: [u16; 128],
    pub codes: *mut i16,                  // non-null when mode!=CONTINUOUS
    pub sequence: *mut c_char,            // NUL-terminated AA sequence
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_encode_pdb_ex(
    handle: *mut SlaeFastHandle,
    pdb_path: *const c_char,
    radius: c_float,
    min_plddt: c_float,
    output_mode: c_int,
    out_dtype: c_int,
    out: *mut SlaeFastResultEx,
) -> c_int {
    if handle.is_null() || pdb_path.is_null() || out.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let want_cont = output_mode != SLAE_MODE_DISCRETE;
    let want_disc = output_mode != SLAE_MODE_CONTINUOUS;
    if want_disc && h.codebook.is_none() {
        return -6;
    }
    let pstr = match CStr::from_ptr(pdb_path).to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let st = match parse_structure_file(Path::new(pstr), None) {
        Ok(s) => s,
        Err(_) => return -3,
    };
    let g = match build_radius_graph(&st.pos, radius, DEFAULT_MAX_NUM_NEIGHBORS) {
        Ok(g) => g,
        Err(_) => return -4,
    };
    let atom_emb = if let Some(cuda) = h.cuda.as_mut() {
        match cuda.pack_and_encode_batch(&h.weights, &[(&st, &g)]) {
            Ok(mut v) => v.pop().unwrap_or_default(),
            Err(_) => return -5,
        }
    } else {
        let cpu = CpuEncoder::new(&h.weights, h.cpu_backend, h.cpu_precision);
        cpu.encode_atoms(&st, &g)
    };
    let opts = EncodeOptions {
        radius,
        want_atoms: false,
        want_residues: want_cont,
        want_protein: want_cont,
        atom_level_graph_pool: false,
        min_plddt: if min_plddt.is_finite() && min_plddt > 0.0 {
            Some(min_plddt)
        } else {
            None
        },
    };
    let cb_opt = if want_disc { h.codebook.as_ref() } else { None };
    let enc = finalize_encoded_protein(st, g.avg_neighbors, atom_emb, cb_opt, &opts);

    let mut res_f32_ptr = std::ptr::null_mut();
    let mut res_u16_ptr = std::ptr::null_mut();
    let mut prot_f32 = [0.0f32; 128];
    let mut prot_u16 = [0u16; 128];

    if want_cont {
        let res_vec = enc.residue_embeddings.unwrap_or_default();
        prot_f32 = enc.protein_embedding.unwrap_or([0.0; 128]);
        match out_dtype {
            SLAE_OUT_BF16 => {
                let u16_vec: Vec<u16> = res_vec.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                res_u16_ptr = Box::into_raw(u16_vec.into_boxed_slice()) as *mut u16;
                for d in 0..128 {
                    prot_u16[d] = f32_to_bf16_bits(prot_f32[d]);
                }
            }
            SLAE_OUT_FP16 => {
                let u16_vec: Vec<u16> = res_vec.iter().map(|&v| f32_to_f16_bits(v)).collect();
                res_u16_ptr = Box::into_raw(u16_vec.into_boxed_slice()) as *mut u16;
                for d in 0..128 {
                    prot_u16[d] = f32_to_f16_bits(prot_f32[d]);
                }
            }
            _ => {
                res_f32_ptr = Box::into_raw(res_vec.into_boxed_slice()) as *mut f32;
            }
        }
    }

    let codes_ptr = match enc.codes {
        Some(c) if want_disc => Box::into_raw(c.into_boxed_slice()) as *mut i16,
        _ => std::ptr::null_mut(),
    };
    let seq_cstr = std::ffi::CString::new(enc.sequence).unwrap_or_default();

    *out = SlaeFastResultEx {
        n_residues: enc.n_residues,
        n_atoms: enc.n_atoms,
        avg_neighbors: enc.avg_neighbors,
        out_dtype,
        output_mode,
        residue_embeddings_f32: res_f32_ptr,
        residue_embeddings_u16: res_u16_ptr,
        protein_embedding_f32: prot_f32,
        protein_embedding_u16: prot_u16,
        codes: codes_ptr,
        sequence: seq_cstr.into_raw(),
    };
    0
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_free_result_ex(res: *mut SlaeFastResultEx) {
    if res.is_null() {
        return;
    }
    let r = &mut *res;
    if !r.residue_embeddings_f32.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(r.residue_embeddings_f32, r.n_residues * 128);
        drop(Box::from_raw(slice));
        r.residue_embeddings_f32 = std::ptr::null_mut();
    }
    if !r.residue_embeddings_u16.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(r.residue_embeddings_u16, r.n_residues * 128);
        drop(Box::from_raw(slice));
        r.residue_embeddings_u16 = std::ptr::null_mut();
    }
    if !r.codes.is_null() {
        let slice = std::ptr::slice_from_raw_parts_mut(r.codes, r.n_residues);
        drop(Box::from_raw(slice));
        r.codes = std::ptr::null_mut();
    }
    if !r.sequence.is_null() {
        drop(std::ffi::CString::from_raw(r.sequence));
        r.sequence = std::ptr::null_mut();
    }
}

#[no_mangle]
pub unsafe extern "C" fn slae_fast_encode_arrays(
    handle: *mut SlaeFastHandle,
    n_graphs: c_int,
    graph_n_atoms: *const c_int,
    graph_n_residues: *const c_int,
    pos_xyz: *const c_float,
    atom_type: *const u8,
    residue_index: *const u32,
    edge_src: *const u32,
    edge_dst: *const u32,
    graph_n_edges: *const c_int,
    radius: c_float,
    plddt: *const c_float,
    min_plddt: c_float,
    output_mode: c_int,
    out_dtype: c_int,
    residue_out_f32: *mut c_float,
    residue_out_u16: *mut u16,
    codes_out: *mut i16,
) -> c_int {
    if handle.is_null()
        || n_graphs <= 0
        || graph_n_atoms.is_null()
        || graph_n_residues.is_null()
        || pos_xyz.is_null()
        || atom_type.is_null()
        || residue_index.is_null()
    {
        return -1;
    }
    let h = &mut *handle;
    let want_cont = output_mode != SLAE_MODE_DISCRETE;
    let want_disc = output_mode != SLAE_MODE_CONTINUOUS;
    if want_disc && (h.codebook.is_none() || codes_out.is_null()) {
        return -6;
    }
    if want_cont {
        if out_dtype == SLAE_OUT_FP32 && residue_out_f32.is_null() {
            return -7;
        }
        if (out_dtype == SLAE_OUT_BF16 || out_dtype == SLAE_OUT_FP16) && residue_out_u16.is_null() {
            return -7;
        }
    }

    let ng = n_graphs as usize;
    let g_atoms = std::slice::from_raw_parts(graph_n_atoms, ng);
    let g_res = std::slice::from_raw_parts(graph_n_residues, ng);
    let total_atoms: usize = g_atoms.iter().map(|&x| x.max(0) as usize).sum();
    let total_res: usize = g_res.iter().map(|&x| x.max(0) as usize).sum();

    let pos_slice = std::slice::from_raw_parts(pos_xyz, total_atoms * 3);
    let at_slice = std::slice::from_raw_parts(atom_type, total_atoms);
    let ri_slice = std::slice::from_raw_parts(residue_index, total_atoms);
    let plddt_slice: Option<&[f32]> = if !plddt.is_null() {
        Some(std::slice::from_raw_parts(plddt, total_res))
    } else {
        None
    };

    let has_edges = !edge_src.is_null() && !edge_dst.is_null() && !graph_n_edges.is_null();
    let g_edges_opt = if has_edges {
        Some(std::slice::from_raw_parts(graph_n_edges, ng))
    } else {
        None
    };
    let total_edges: usize = g_edges_opt
        .map(|s| s.iter().map(|&x| x.max(0) as usize).sum())
        .unwrap_or(0);
    let esrc_all = if has_edges {
        std::slice::from_raw_parts(edge_src, total_edges)
    } else {
        &[]
    };
    let edst_all = if has_edges {
        std::slice::from_raw_parts(edge_dst, total_edges)
    } else {
        &[]
    };

    let mut structs: Vec<ParsedStructure> = Vec::with_capacity(ng);
    let mut graphs: Vec<CsrGraph> = Vec::with_capacity(ng);
    let mut local_res_idx: Vec<Vec<u32>> = Vec::with_capacity(ng);

    let mut a_off = 0usize;
    let mut r_off = 0usize;
    let mut e_off = 0usize;
    for gi in 0..ng {
        let na = g_atoms[gi] as usize;
        let nr = g_res[gi] as usize;
        let mut pos = Vec::with_capacity(na);
        for a in 0..na {
            let base = (a_off + a) * 3;
            pos.push([pos_slice[base], pos_slice[base + 1], pos_slice[base + 2]]);
        }
        let at = at_slice[a_off..a_off + na].to_vec();
        // Support either local (0..nr) or global (r_off..r_off+nr) residue_index
        let mut lri = Vec::with_capacity(na);
        for &r in &ri_slice[a_off..a_off + na] {
            let rv = r as usize;
            let lr = if rv >= r_off && rv < r_off + nr {
                (rv - r_off) as u32
            } else {
                r
            };
            lri.push(lr);
        }
        let g = if let Some(ge) = g_edges_opt {
            let ne = ge[gi] as usize;
            // Edges may be global (offset by a_off) or local (0..na); normalize to local
            let mut lsrc = Vec::with_capacity(ne);
            let mut ldst = Vec::with_capacity(ne);
            for (&s, &d) in esrc_all[e_off..e_off + ne].iter().zip(&edst_all[e_off..e_off + ne]) {
                let ls = if (s as usize) >= a_off && (s as usize) < a_off + na {
                    (s as usize - a_off) as u32
                } else {
                    s
                };
                let ld = if (d as usize) >= a_off && (d as usize) < a_off + na {
                    (d as usize - a_off) as u32
                } else {
                    d
                };
                lsrc.push(ls);
                ldst.push(ld);
            }
            e_off += ne;
            match csr_from_edge_list(na, &lsrc, &ldst) {
                Ok(g) => g,
                Err(_) => return -4,
            }
        } else {
            match build_radius_graph(&pos, radius, DEFAULT_MAX_NUM_NEIGHBORS) {
                Ok(g) => g,
                Err(_) => return -4,
            }
        };

        let plddt_g = match plddt_slice {
            Some(s) => s[r_off..r_off + nr].to_vec(),
            None => vec![f32::NAN; nr],
        };
        structs.push(ParsedStructure {
            id: format!("g{gi}"),
            pos,
            atom_type: at,
            residue_index: lri.clone(),
            res_atom_ptr: Vec::new(),
            plddt: plddt_g,
            sequence: String::new(),
            n_residues: nr,
        });
        graphs.push(g);
        local_res_idx.push(lri);
        a_off += na;
        r_off += nr;
    }

    let atom_embs: Vec<Vec<f32>> = if let Some(cuda) = h.cuda.as_mut() {
        let refs: Vec<(&ParsedStructure, &CsrGraph)> = structs.iter().zip(graphs.iter()).collect();
        match cuda.pack_and_encode_batch(&h.weights, &refs) {
            Ok(v) => v,
            Err(_) => return -5,
        }
    } else {
        let cpu = CpuEncoder::new(&h.weights, h.cpu_backend, h.cpu_precision);
        structs
            .par_iter()
            .zip(graphs.par_iter())
            .map(|(st, g)| cpu.encode_atoms(st, g))
            .collect()
    };

    let min_p = if min_plddt.is_finite() && min_plddt > 0.0 {
        Some(min_plddt)
    } else {
        None
    };

    let mut r_cursor = 0usize;
    for gi in 0..ng {
        let nr = g_res[gi] as usize;
        let res_emb = pool_atoms_by_residue_index(&atom_embs[gi], &local_res_idx[gi], nr);
        if want_cont {
            match out_dtype {
                SLAE_OUT_BF16 => {
                    let dst = std::slice::from_raw_parts_mut(residue_out_u16.add(r_cursor * 128), nr * 128);
                    for (o, &v) in dst.iter_mut().zip(res_emb.iter()) {
                        *o = f32_to_bf16_bits(v);
                    }
                }
                SLAE_OUT_FP16 => {
                    let dst = std::slice::from_raw_parts_mut(residue_out_u16.add(r_cursor * 128), nr * 128);
                    for (o, &v) in dst.iter_mut().zip(res_emb.iter()) {
                        *o = f32_to_f16_bits(v);
                    }
                }
                _ => {
                    let dst = std::slice::from_raw_parts_mut(residue_out_f32.add(r_cursor * 128), nr * 128);
                    dst.copy_from_slice(&res_emb);
                }
            }
        }
        if want_disc {
            let cb = h.codebook.as_ref().unwrap();
            let codes = quantize_residues(&res_emb, &structs[gi].plddt, cb, min_p);
            let dst = std::slice::from_raw_parts_mut(codes_out.add(r_cursor), nr);
            dst.copy_from_slice(&codes);
        }
        r_cursor += nr;
    }

    0
}

pub fn collect_input_files(
    inputs: &[std::path::PathBuf],
    list_file: Option<&Path>,
    stage_dir: Option<&Path>,
) -> Result<Vec<(String, std::path::PathBuf)>> {
    let mut out = Vec::new();
    if let Some(sd) = stage_dir {
        let panel = sd.join("panel.jsonl");
        let structures = sd.join("structures");
        let text = std::fs::read_to_string(&panel)?;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line)?;
            if let Some(sid) = v.get("structure_id").and_then(|x| x.as_str()) {
                let lower = sid.to_ascii_lowercase();
                out.push((lower.clone(), structures.join(format!("{lower}.pdb"))));
            }
        }
    }
    if let Some(lf) = list_file {
        let text = std::fs::read_to_string(lf)?;
        for line in text.lines() {
            let t = line.trim();
            if !t.is_empty() && !t.starts_with('#') {
                let p = std::path::PathBuf::from(t);
                let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_string();
                out.push((id, p));
            }
        }
    }
    for inp in inputs {
        if inp.is_dir() {
            let mut entries: Vec<_> = std::fs::read_dir(inp)?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    if !p.is_file() {
                        return false;
                    }
                    let lower = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    lower.ends_with(".pdb")
                        || lower.ends_with(".pdb.gz")
                        || lower.ends_with(".cif")
                        || lower.ends_with(".cif.gz")
                        || lower.ends_with(".mmcif")
                        || lower.ends_with(".mmcif.gz")
                        || lower.ends_with(".ent")
                })
                .collect();
            entries.sort();
            for p in entries {
                let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_string();
                out.push((id, p));
            }
        } else {
            let id = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_string();
            out.push((id, inp.clone()));
        }
    }
    Ok(out)
}

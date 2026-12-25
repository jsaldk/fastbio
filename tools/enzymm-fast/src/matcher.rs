use crate::kabsch::{
    jess_log_evalue, kabsch_rmsd_only, kabsch_superpose, vec3_angle, Superposition,
};
use crate::pdb::{chain_id_to_string, decode_res_name, Atom, IndexedResidue, Molecule};
use crate::template::{ranked_argsort, ModelEnsemble, Template};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

pub const ENZYMM_CPU_AVX2: u32 = 1 << 0;
pub const ENZYMM_CPU_AVX512F: u32 = 1 << 1;

extern "C" {
    pub fn enzymm_cpu_init() -> u32;

    fn enzymm_filter_triplets_soa(
        ax: *const f32,
        ay: *const f32,
        az: *const f32,
        a_res_seq: i32,
        a_chain: u16,
        chain_mode: i32,
        n: i32,
        bx0: *const f32,
        by0: *const f32,
        bz0: *const f32,
        bx1: *const f32,
        by1: *const f32,
        bz1: *const f32,
        bx2: *const f32,
        by2: *const f32,
        bz2: *const f32,
        b_res_seq: *const i32,
        b_chain: *const u16,
        lo2_9: *const f32,
        hi2_9: *const f32,
        out_idx: *mut u32,
    ) -> i32;

    fn enzymm_filter_triplets_indexed(
        ax: *const f32,
        ay: *const f32,
        az: *const f32,
        a_res_seq: i32,
        a_chain: u16,
        chain_mode: i32,
        n_in: i32,
        in_idx: *const u32,
        bx0: *const f32,
        by0: *const f32,
        bz0: *const f32,
        bx1: *const f32,
        by1: *const f32,
        bz1: *const f32,
        bx2: *const f32,
        by2: *const f32,
        bz2: *const f32,
        b_res_seq: *const i32,
        b_chain: *const u16,
        lo2_9: *const f32,
        hi2_9: *const f32,
        out_idx: *mut u32,
    ) -> i32;
}

pub fn cpu_caps() -> u32 {
    unsafe { enzymm_cpu_init() }
}

pub fn cpu_isa_name() -> &'static str {
    let caps = cpu_caps();
    if caps & ENZYMM_CPU_AVX512F != 0 {
        "AVX-512F+FMA"
    } else if caps & ENZYMM_CPU_AVX2 != 0 {
        "AVX2+FMA"
    } else {
        "Scalar"
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IgnoreChain {
    /// EnzyMM default: atoms within same residue share chain; inter-residue checks resSeq != only.
    Residues = 0,
    /// Strict template chain equivalence across all residues.
    None = 1,
    /// Atoms may cross chains even within a residue.
    Atoms = 2,
}

#[derive(Debug, Clone, Copy)]
pub struct JessParams {
    pub rmsd: f64,
    pub distance: f64,
    pub max_dynamic_distance: f64,
}

pub fn default_jess_params(effective_size: usize) -> JessParams {
    let eff = effective_size.clamp(3, 8);
    match eff {
        3 => JessParams {
            rmsd: 2.0,
            distance: 0.9,
            max_dynamic_distance: 0.9,
        },
        4 => JessParams {
            rmsd: 2.0,
            distance: 1.7,
            max_dynamic_distance: 1.7,
        },
        _ => JessParams {
            rmsd: 2.0,
            distance: 2.0,
            max_dynamic_distance: 2.0,
        },
    }
}

/// Canonical deduplicated residue-triplet specification partitioned by `(distance_cutoff, max_dynamic_distance)`
/// so tight `dim=3` templates (`0.9A`) never scan loose `dim=5..8` (`2.0A`) triplets!
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ResidueSpecKey {
    dist_milli: i32,
    max_dyn_milli: i32,
    res_aa_mask: u32,
    res_has_special: u8,
    special_res: Vec<[u8; 3]>,
    atom_mode: [i16; 3],
    atom_name: [[u8; 4]; 3],
    atom_res_names: [Vec<[u8; 3]>; 3],
}

#[derive(Debug, Clone)]
pub struct ResidueSpec {
    pub res_aa_mask: u32,
    pub res_has_special: u8,
    pub special_res: Vec<[u8; 3]>,
    pub atom_mode: [i16; 3],
    pub atom_name: [[u8; 4]; 3],
    pub atom_res_names: [Vec<[u8; 3]>; 3],
    /// Union of exact FP64 intra-residue squared distance envelopes across all templates using this spec.
    pub union_lo2: [f64; 3],
    pub union_hi2: [f64; 3],
}

/// Compact L3/L2-resident representation of one Template (~1.2 KB instead of 14 KB!).
/// Inter-residue `f32` bounds live in flat contiguous arrays on `PreparedLibrary` indexed by `dir_pair_base`.
#[derive(Debug, Clone)]
pub struct PreparedTemplate {
    pub tpl_idx: usize,
    pub dim: usize,
    pub eff_size: usize,
    pub params: JessParams,
    pub res_spec_id: [u16; 8],
    pub res_chain: [u16; 8],
    /// Offset into `PreparedLibrary::lo2_dir` / `hi2_dir` / `dmax00_dir` of length `dim * dim`.
    pub dir_pair_base: u32,
    /// Offset into `PreparedLibrary::lo2_upper` / `hi2_upper` / `dmax00_upper` of length `dim*(dim-1)/2` (for GPU).
    pub upper_pair_base: u32,
    /// Offset into `PreparedLibrary::lo2_exact` / `hi2_exact` of length `(3*dim)*(3*dim-1)/2`.
    pub exact_pair_base: u32,
    /// Compact template atom coordinates (exact FP64, only `3*dim` valid).
    pub coords: [[f64; 3]; 24],
    pub dist_weight: [f64; 24],
    /// Widened f32 intra-residue bounds `(0,1), (0,2), (1,2)`.
    pub lo2_intra_f32: [[f32; 3]; 8],
    pub hi2_intra_f32: [[f32; 3]; 8],
}

pub struct PreparedLibrary {
    pub specs: Vec<ResidueSpec>,
    pub templates: Vec<PreparedTemplate>,
    /// Directed `[r1 * dim + r2]` widened f32 3x3 inter-residue bounds for fast O(1) CPU SIMD indexing.
    pub lo2_dir: Vec<[f32; 9]>,
    pub hi2_dir: Vec<[f32; 9]>,
    pub dmax00_dir: Vec<f32>,
    /// Upper-triangle `(r1 < r2)` widened f32 bounds for ultra-compact L2-resident GPU kernel.
    pub lo2_upper: Vec<[f32; 9]>,
    pub hi2_upper: Vec<[f32; 9]>,
    pub dmax00_upper: Vec<f32>,
    /// Precomputed exact FP64 upper-triangle squared-distance bounds for all `m*(m-1)/2` atom pairs.
    pub lo2_exact: Vec<f64>,
    pub hi2_exact: Vec<f64>,
}

/// Exact PyJess `TessAtom_match` atom name rule.
#[inline]
pub fn atom_name_matches(mode: i16, tname: &[u8; 4], aname: &[u8; 4]) -> bool {
    let eff = if mode >= 100 { mode - 100 } else { mode };
    match eff {
        -1 | 0 => aname == tname,
        1 => aname[1] != b'C' && aname[1] != b'H' && aname != b"_N__" && aname != b"_O__",
        2 => aname[1] != b'C' && aname[1] != b'H',
        3 => aname[1] == tname[1],
        4 => aname == b"_N__" || aname == b"_O__",
        5 => aname == b"_N__" || aname == b"_CA_" || aname == b"_O__",
        6 => aname[1] != b'H' && aname != b"_N__" && aname != b"_CA_" && aname != b"_O__",
        7 => aname[1] != b'H',
        8 => aname[1] != b'H' && aname[2] == tname[2],
        _ => false,
    }
}

#[inline]
pub fn atom_matches_full(mode: i16, tname: &[u8; 4], tres_names: &[[u8; 3]], atom: &Atom) -> bool {
    if mode < 100 && !tres_names.iter().any(|rn| rn == &atom.res_name) {
        return false;
    }
    atom_name_matches(mode, tname, &atom.name)
}

#[inline]
fn res_matches_spec(spec: &ResidueSpec, res: &IndexedResidue) -> bool {
    if res.heterogeneous {
        return true;
    }
    if spec.res_has_special == 2 {
        return true;
    }
    if res.aa_id < 20 {
        return ((spec.res_aa_mask >> res.aa_id) & 1) != 0;
    }
    if spec.res_has_special == 1 {
        return spec.special_res.iter().any(|sr| sr == &res.res_name);
    }
    false
}

struct BuiltTplTemp {
    pt: PreparedTemplate,
    keys: Vec<ResidueSpecKey>,
    intra_lo_d: [[f64; 3]; 8],
    intra_hi_d: [[f64; 3]; 8],
    lo2_dir: Vec<[f32; 9]>,
    hi2_dir: Vec<[f32; 9]>,
    dmax00_dir: Vec<f32>,
    lo2_upper: Vec<[f32; 9]>,
    hi2_upper: Vec<[f32; 9]>,
    dmax00_upper: Vec<f32>,
    lo2_exact: Vec<f64>,
    hi2_exact: Vec<f64>,
}

impl PreparedLibrary {
    /// Build compact L3/L2-resident deduplicated library in parallel (~8 ms total!).
    pub fn build(
        templates: &[Template],
        fixed_params: Option<JessParams>,
        match_small_templates: bool,
    ) -> Self {
        let mut active_indices: Vec<usize> = templates
            .iter()
            .enumerate()
            .filter(|(_, t)| match_small_templates || t.effective_size >= 3)
            .map(|(i, _)| i)
            .collect();

        // Sort active indices descending by effective_size upfront (avoids moving PreparedTemplates later!)
        active_indices.sort_by(|&a, &b| {
            templates[b]
                .effective_size
                .cmp(&templates[a].effective_size)
                .then_with(|| a.cmp(&b))
        });

        let eps_f32 = 0.01f64;
        let built: Vec<BuiltTplTemp> = active_indices
            .par_iter()
            .map(|&tpl_idx| {
                let tpl = &templates[tpl_idx];
                let params = fixed_params.unwrap_or_else(|| default_jess_params(tpl.effective_size));
                let dim = tpl.residues.len();
                let mut res_chain = [0u16; 8];
                let mut coords = [[0.0f64; 3]; 24];
                let mut dist_weight = [0.0f64; 24];
                let mut keys = Vec::with_capacity(dim);

                for r in 0..dim {
                    let (mask, has_sp, mut sp) = tpl.residue_match_spec(r);
                    sp.sort_unstable();
                    res_chain[r] = tpl.residues[r].chain_id();
                    let mut am = [0i16; 3];
                    let mut an = [[b'_'; 4]; 3];
                    let mut arn: [Vec<[u8; 3]>; 3] = Default::default();
                    for k in 0..3 {
                        let a = &tpl.residues[r].atoms[k];
                        am[k] = a.match_mode;
                        an[k] = a.atom_name;
                        let mut rns = a.res_names.clone();
                        rns.sort_unstable();
                        rns.dedup();
                        arn[k] = rns;
                        coords[3 * r + k] = [a.x, a.y, a.z];
                        dist_weight[3 * r + k] = a.dist_weight;
                    }
                    let has_wildcard = am.iter().any(|&m| m != 0 && m != -1);
                    keys.push(ResidueSpecKey {
                        dist_milli: if has_wildcard {
                            (params.distance * 1000.0).round() as i32
                        } else {
                            0
                        },
                        max_dyn_milli: if has_wildcard {
                            (params.max_dynamic_distance * 1000.0).round() as i32
                        } else {
                            0
                        },
                        res_aa_mask: mask,
                        res_has_special: has_sp,
                        special_res: sp,
                        atom_mode: am,
                        atom_name: an,
                        atom_res_names: arn,
                    });
                }

                let mut intra_lo_d = [[0.0f64; 3]; 8];
                let mut intra_hi_d = [[0.0f64; 3]; 8];
                let mut lo2_intra_f32 = [[0.0f32; 3]; 8];
                let mut hi2_intra_f32 = [[0.0f32; 3]; 8];
                for r in 0..dim {
                    let pairs = [(3 * r, 3 * r + 1), (3 * r, 3 * r + 2), (3 * r + 1, 3 * r + 2)];
                    for (pi, &(i, j)) in pairs.iter().enumerate() {
                        let dx = coords[i][0] - coords[j][0];
                        let dy = coords[i][1] - coords[j][1];
                        let dz = coords[i][2] - coords[j][2];
                        let d = (dx * dx + dy * dy + dz * dz).sqrt();
                        let tol = (params.distance + dist_weight[i] + dist_weight[j])
                            .min(params.max_dynamic_distance);
                        let d_lo = (d - tol).max(0.0);
                        let d_hi = d + tol;
                        intra_lo_d[r][pi] = d_lo * d_lo;
                        intra_hi_d[r][pi] = d_hi * d_hi;
                        let wl = (d_lo - eps_f32).max(0.0);
                        let wh = d_hi + eps_f32;
                        lo2_intra_f32[r][pi] = (wl * wl) as f32;
                        hi2_intra_f32[r][pi] = (wh * wh) as f32;
                    }
                }

                let n_dir = dim * dim;
                let n_up = dim * (dim - 1) / 2;
                let mut lo2_dir = vec![[0.0f32; 9]; n_dir];
                let mut hi2_dir = vec![[0.0f32; 9]; n_dir];
                let mut dmax00_dir = vec![0.0f32; n_dir];
                let mut lo2_upper = Vec::with_capacity(n_up);
                let mut hi2_upper = Vec::with_capacity(n_up);
                let mut dmax00_upper = Vec::with_capacity(n_up);

                for r1 in 0..dim {
                    for r2 in (r1 + 1)..dim {
                        let mut l_fwd = [0.0f32; 9];
                        let mut h_fwd = [0.0f32; 9];
                        let mut l_rev = [0.0f32; 9];
                        let mut h_rev = [0.0f32; 9];
                        let mut dm00 = 0.0f32;
                        for p in 0..3 {
                            let i = 3 * r1 + p;
                            for q in 0..3 {
                                let j = 3 * r2 + q;
                                let dx = coords[i][0] - coords[j][0];
                                let dy = coords[i][1] - coords[j][1];
                                let dz = coords[i][2] - coords[j][2];
                                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                                let tol = (params.distance + dist_weight[i] + dist_weight[j])
                                    .min(params.max_dynamic_distance);
                                let wl = ((d - tol).max(0.0) - eps_f32).max(0.0);
                                let wh = d + tol + eps_f32;
                                let l2 = (wl * wl) as f32;
                                let h2 = (wh * wh) as f32;
                                l_fwd[3 * p + q] = l2;
                                h_fwd[3 * p + q] = h2;
                                l_rev[3 * q + p] = l2;
                                h_rev[3 * q + p] = h2;
                                if p == 0 && q == 0 {
                                    dm00 = wh as f32;
                                }
                            }
                        }
                        lo2_dir[r1 * dim + r2] = l_fwd;
                        hi2_dir[r1 * dim + r2] = h_fwd;
                        dmax00_dir[r1 * dim + r2] = dm00;
                        lo2_dir[r2 * dim + r1] = l_rev;
                        hi2_dir[r2 * dim + r1] = h_rev;
                        dmax00_dir[r2 * dim + r1] = dm00;
                        lo2_upper.push(l_fwd);
                        hi2_upper.push(h_fwd);
                        dmax00_upper.push(dm00);
                    }
                }

                let m_atoms = dim * 3;
                let n_exact = m_atoms * (m_atoms - 1) / 2;
                let mut lo2_exact = Vec::with_capacity(n_exact);
                let mut hi2_exact = Vec::with_capacity(n_exact);
                let dc = params.distance;
                let mdd = params.max_dynamic_distance;
                for i in 0..m_atoms {
                    let ti = coords[i];
                    let wi = dist_weight[i];
                    for j in (i + 1)..m_atoms {
                        let tj = coords[j];
                        let dtx = ti[0] - tj[0];
                        let dty = ti[1] - tj[1];
                        let dtz = ti[2] - tj[2];
                        let dt = (dtx * dtx + dty * dty + dtz * dtz).sqrt();
                        let tol = (dc + wi + dist_weight[j]).min(mdd);
                        let dlo = (dt - tol).max(0.0);
                        let dhi = dt + tol;
                        lo2_exact.push(dlo * dlo);
                        hi2_exact.push(dhi * dhi);
                    }
                }

                BuiltTplTemp {
                    pt: PreparedTemplate {
                        tpl_idx,
                        dim,
                        eff_size: tpl.effective_size,
                        params,
                        res_spec_id: [0u16; 8],
                        res_chain,
                        dir_pair_base: 0,
                        upper_pair_base: 0,
                        exact_pair_base: 0,
                        coords,
                        dist_weight,
                        lo2_intra_f32,
                        hi2_intra_f32,
                    },
                    keys,
                    intra_lo_d,
                    intra_hi_d,
                    lo2_dir,
                    hi2_dir,
                    dmax00_dir,
                    lo2_upper,
                    hi2_upper,
                    dmax00_upper,
                    lo2_exact,
                    hi2_exact,
                }
            })
            .collect();

        let total_dir: usize = built.iter().map(|b| b.lo2_dir.len()).sum();
        let total_up: usize = built.iter().map(|b| b.lo2_upper.len()).sum();
        let total_ex: usize = built.iter().map(|b| b.lo2_exact.len()).sum();
        let mut lo2_dir = Vec::with_capacity(total_dir);
        let mut hi2_dir = Vec::with_capacity(total_dir);
        let mut dmax00_dir = Vec::with_capacity(total_dir);
        let mut lo2_upper = Vec::with_capacity(total_up);
        let mut hi2_upper = Vec::with_capacity(total_up);
        let mut dmax00_upper = Vec::with_capacity(total_up);
        let mut lo2_exact = Vec::with_capacity(total_ex);
        let mut hi2_exact = Vec::with_capacity(total_ex);

        let mut spec_map: FxHashMap<ResidueSpecKey, u16> = FxHashMap::default();
        let mut specs: Vec<ResidueSpec> = Vec::with_capacity(256);
        let mut prepared_tpls: Vec<PreparedTemplate> = Vec::with_capacity(built.len());

        for mut item in built {
            item.pt.dir_pair_base = lo2_dir.len() as u32;
            item.pt.upper_pair_base = lo2_upper.len() as u32;
            item.pt.exact_pair_base = lo2_exact.len() as u32;
            lo2_dir.extend_from_slice(&item.lo2_dir);
            hi2_dir.extend_from_slice(&item.hi2_dir);
            dmax00_dir.extend_from_slice(&item.dmax00_dir);
            lo2_upper.extend_from_slice(&item.lo2_upper);
            hi2_upper.extend_from_slice(&item.hi2_upper);
            dmax00_upper.extend_from_slice(&item.dmax00_upper);
            lo2_exact.extend_from_slice(&item.lo2_exact);
            hi2_exact.extend_from_slice(&item.hi2_exact);

            for (r, key) in item.keys.into_iter().enumerate() {
                let lo = item.intra_lo_d[r];
                let hi = item.intra_hi_d[r];
                let sid = if let Some(&existing) = spec_map.get(&key) {
                    let sp = &mut specs[existing as usize];
                    for k in 0..3 {
                        if lo[k] < sp.union_lo2[k] {
                            sp.union_lo2[k] = lo[k];
                        }
                        if hi[k] > sp.union_hi2[k] {
                            sp.union_hi2[k] = hi[k];
                        }
                    }
                    existing
                } else {
                    let id = specs.len() as u16;
                    specs.push(ResidueSpec {
                        res_aa_mask: key.res_aa_mask,
                        res_has_special: key.res_has_special,
                        special_res: key.special_res.clone(),
                        atom_mode: key.atom_mode,
                        atom_name: key.atom_name,
                        atom_res_names: key.atom_res_names.clone(),
                        union_lo2: lo,
                        union_hi2: hi,
                    });
                    spec_map.insert(key, id);
                    id
                };
                item.pt.res_spec_id[r] = sid;
            }
            prepared_tpls.push(item.pt);
        }

        Self {
            specs,
            templates: prepared_tpls,
            lo2_dir,
            hi2_dir,
            dmax00_dir,
            lo2_upper,
            hi2_upper,
            dmax00_upper,
            lo2_exact,
            hi2_exact,
        }
    }

    #[inline]
    pub fn inter_bounds(&self, pt: &PreparedTemplate, r1: usize, r2: usize) -> (&[f32; 9], &[f32; 9], f32) {
        let idx = pt.dir_pair_base as usize + r1 * pt.dim + r2;
        (&self.lo2_dir[idx], &self.hi2_dir[idx], self.dmax00_dir[idx])
    }
}

/// Pre-extracted, `x0`-sorted SoA triplets for ONE `(molecule, spec_id)`.
#[derive(Default)]
pub struct SpecTripletSoA {
    pub x0: Vec<f32>,
    pub y0: Vec<f32>,
    pub z0: Vec<f32>,
    pub x1: Vec<f32>,
    pub y1: Vec<f32>,
    pub z1: Vec<f32>,
    pub x2: Vec<f32>,
    pub y2: Vec<f32>,
    pub z2: Vec<f32>,
    pub d01: Vec<f32>,
    pub d02: Vec<f32>,
    pub d12: Vec<f32>,
    pub a0: Vec<u32>,
    pub a1: Vec<u32>,
    pub a2: Vec<u32>,
    pub res_seq: Vec<i32>,
    pub chain_id: Vec<u16>,
}

impl SpecTripletSoA {
    #[inline]
    pub fn len(&self) -> usize {
        self.a0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.a0.is_empty()
    }

    #[inline]
    pub fn passes_intra(&self, idx: usize, lo: &[f32; 3], hi: &[f32; 3]) -> bool {
        let v0 = self.d01[idx];
        if v0 < lo[0] || v0 > hi[0] {
            return false;
        }
        let v1 = self.d02[idx];
        if v1 < lo[1] || v1 > hi[1] {
            return false;
        }
        let v2 = self.d12[idx];
        v2 >= lo[2] && v2 <= hi[2]
    }
}

pub struct MolSpecCache {
    pub by_spec: Vec<SpecTripletSoA>,
}

#[inline]
fn dist2_f64(a: &Atom, b: &Atom) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
}

struct TmpTriplet {
    x0: f32,
    y0: f32,
    z0: f32,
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
    res_seq: i32,
    chain_id: u16,
}

impl MolSpecCache {
    pub fn build(mol: &Molecule, specs: &[ResidueSpec]) -> Self {
        let mut by_spec = Vec::with_capacity(specs.len());
        let mut c0: Vec<u32> = Vec::with_capacity(32);
        let mut c1: Vec<u32> = Vec::with_capacity(32);
        let mut c2: Vec<u32> = Vec::with_capacity(32);
        let mut tmp: Vec<TmpTriplet> = Vec::with_capacity(256);

        for spec in specs {
            tmp.clear();
            let active_mask = spec.res_aa_mask & mol.aa_present_mask;
            if active_mask == 0 && mol.heterogeneous_indices.is_empty() {
                by_spec.push(SpecTripletSoA::default());
                continue;
            }

            let m0 = spec.atom_mode[0];
            let m1 = spec.atom_mode[1];
            let m2 = spec.atom_mode[2];
            let tn0 = &spec.atom_name[0];
            let tn1 = &spec.atom_name[1];
            let tn2 = &spec.atom_name[2];
            let rn0 = &spec.atom_res_names[0];
            let rn1 = &spec.atom_res_names[1];
            let rn2 = &spec.atom_res_names[2];
            let lo01 = spec.union_lo2[0];
            let hi01 = spec.union_hi2[0];
            let lo02 = spec.union_lo2[1];
            let hi02 = spec.union_hi2[1];
            let lo12 = spec.union_lo2[2];
            let hi12 = spec.union_hi2[2];

            let mut process_res = |res: &IndexedResidue| {
                if res.atom_indices.len() < 3 || !res_matches_spec(spec, res) {
                    return;
                }
                c0.clear();
                c1.clear();
                c2.clear();
                if res.heterogeneous {
                    for &ai in &res.atom_indices {
                        let a = &mol.atoms[ai as usize];
                        if atom_matches_full(m0, tn0, rn0, a) {
                            c0.push(ai);
                        }
                        if atom_matches_full(m1, tn1, rn1, a) {
                            c1.push(ai);
                        }
                        if atom_matches_full(m2, tn2, rn2, a) {
                            c2.push(ai);
                        }
                    }
                } else {
                    for &ai in &res.atom_indices {
                        let an = &mol.atoms[ai as usize].name;
                        if atom_name_matches(m0, tn0, an) {
                            c0.push(ai);
                        }
                        if atom_name_matches(m1, tn1, an) {
                            c1.push(ai);
                        }
                        if atom_name_matches(m2, tn2, an) {
                            c2.push(ai);
                        }
                    }
                }
                if c0.is_empty() || c1.is_empty() || c2.is_empty() {
                    return;
                }
                for &i0 in &c0 {
                    let a0 = &mol.atoms[i0 as usize];
                    for &i1 in &c1 {
                        if i1 == i0 {
                            continue;
                        }
                        let a1 = &mol.atoms[i1 as usize];
                        let d01 = dist2_f64(a0, a1);
                        if d01 < lo01 || d01 > hi01 {
                            continue;
                        }
                        for &i2 in &c2 {
                            if i2 == i0 || i2 == i1 {
                                continue;
                            }
                            let a2 = &mol.atoms[i2 as usize];
                            let d02 = dist2_f64(a0, a2);
                            if d02 < lo02 || d02 > hi02 {
                                continue;
                            }
                            let d12 = dist2_f64(a1, a2);
                            if d12 < lo12 || d12 > hi12 {
                                continue;
                            }
                            tmp.push(TmpTriplet {
                                x0: a0.x as f32,
                                y0: a0.y as f32,
                                z0: a0.z as f32,
                                x1: a1.x as f32,
                                y1: a1.y as f32,
                                z1: a1.z as f32,
                                x2: a2.x as f32,
                                y2: a2.y as f32,
                                z2: a2.z as f32,
                                d01: d01 as f32,
                                d02: d02 as f32,
                                d12: d12 as f32,
                                a0: i0,
                                a1: i1,
                                a2: i2,
                                res_seq: res.res_seq,
                                chain_id: res.chain_id,
                            });
                        }
                    }
                }
            };

            let mut m = active_mask;
            while m != 0 {
                let aa = m.trailing_zeros() as usize;
                m &= m - 1;
                let beg = mol.aa_res_off[aa];
                let end = mol.aa_res_off[aa + 1];
                for res in &mol.residues[beg..end] {
                    process_res(res);
                }
            }
            if ((active_mask >> 20) & 1) == 0 && !mol.heterogeneous_indices.is_empty() {
                for &hi in &mol.heterogeneous_indices {
                    process_res(&mol.residues[hi]);
                }
            }

            if tmp.is_empty() {
                by_spec.push(SpecTripletSoA::default());
                continue;
            }

            tmp.sort_unstable_by(|a, b| a.x0.total_cmp(&b.x0));

            let n = tmp.len();
            let mut soa = SpecTripletSoA {
                x0: Vec::with_capacity(n),
                y0: Vec::with_capacity(n),
                z0: Vec::with_capacity(n),
                x1: Vec::with_capacity(n),
                y1: Vec::with_capacity(n),
                z1: Vec::with_capacity(n),
                x2: Vec::with_capacity(n),
                y2: Vec::with_capacity(n),
                z2: Vec::with_capacity(n),
                d01: Vec::with_capacity(n),
                d02: Vec::with_capacity(n),
                d12: Vec::with_capacity(n),
                a0: Vec::with_capacity(n),
                a1: Vec::with_capacity(n),
                a2: Vec::with_capacity(n),
                res_seq: Vec::with_capacity(n),
                chain_id: Vec::with_capacity(n),
            };
            for t in &tmp {
                soa.x0.push(t.x0);
                soa.y0.push(t.y0);
                soa.z0.push(t.z0);
                soa.x1.push(t.x1);
                soa.y1.push(t.y1);
                soa.z1.push(t.z1);
                soa.x2.push(t.x2);
                soa.y2.push(t.y2);
                soa.z2.push(t.z2);
                soa.d01.push(t.d01);
                soa.d02.push(t.d02);
                soa.d12.push(t.d12);
                soa.a0.push(t.a0);
                soa.a1.push(t.a1);
                soa.a2.push(t.a2);
                soa.res_seq.push(t.res_seq);
                soa.chain_id.push(t.chain_id);
            }
            by_spec.push(soa);
        }

        Self { by_spec }
    }
}

#[derive(Default)]
pub struct SearchScratch {
    depth_cands: [[Vec<u32>; 8]; 8],
}

#[derive(Debug, Clone)]
pub struct RawHit {
    pub tpl_idx: usize,
    pub rmsd: f64,
    pub atom_indices: Vec<u32>,
}

#[inline]
fn chain_mode_for_pair(
    ptpl: &PreparedTemplate,
    r_a: usize,
    r_b: usize,
    ignore_chain: IgnoreChain,
) -> i32 {
    match ignore_chain {
        IgnoreChain::Residues | IgnoreChain::Atoms => 0,
        IgnoreChain::None => {
            if ptpl.res_chain[r_a] == ptpl.res_chain[r_b] {
                1
            } else {
                2
            }
        }
    }
}

#[inline]
fn verify_complete_and_score(
    mol: &Molecule,
    lib: &PreparedLibrary,
    ptpl: &PreparedTemplate,
    placed_atoms: &[u32; 24],
    best_rmsd: &mut f64,
    best_atoms: &mut [u32; 24],
) {
    let m = ptpl.dim * 3;
    let base = ptpl.exact_pair_base as usize;
    let lo2 = &lib.lo2_exact[base..];
    let hi2 = &lib.hi2_exact[base..];

    // Exact FP64 pairwise squared-distance verification using precomputed bounds (zero sqrt).
    let mut pidx = 0usize;
    for i in 0..m {
        let ai = &mol.atoms[placed_atoms[i] as usize];
        for &aj_idx in placed_atoms.iter().take(m).skip(i + 1) {
            let aj = &mol.atoms[aj_idx as usize];
            let dq2 = dist2_f64(ai, aj);
            if dq2 < lo2[pidx] || dq2 > hi2[pidx] {
                return;
            }
            pidx += 1;
        }
    }

    let mut q_coords = [[0.0f64; 3]; 24];
    for i in 0..m {
        let a = &mol.atoms[placed_atoms[i] as usize];
        q_coords[i] = [a.x, a.y, a.z];
    }
    let rmsd = kabsch_rmsd_only(&q_coords[..m], &ptpl.coords[..m]);
    if rmsd <= ptpl.params.rmsd && rmsd < *best_rmsd {
        *best_rmsd = rmsd;
        best_atoms[..m].copy_from_slice(&placed_atoms[..m]);
    }
}

/// Core exact CPU SIMD + `x0`-spatial-window search for ONE `(molecule, template)` pair.
pub fn search_one_template_cached(
    mol: &Molecule,
    cache: &MolSpecCache,
    lib: &PreparedLibrary,
    ptpl: &PreparedTemplate,
    ignore_chain: IgnoreChain,
    scratch: &mut SearchScratch,
) -> Option<RawHit> {
    let dim = ptpl.dim;

    let mut counts = [0usize; 8];
    let mut order = [0usize; 8];
    let mut min_pos = 0usize;
    for r in 0..dim {
        let n = cache.by_spec[ptpl.res_spec_id[r] as usize].len();
        if n == 0 {
            return None;
        }
        counts[r] = n;
        order[r] = r;
        if n < counts[min_pos] {
            min_pos = r;
        }
    }
    order.swap(0, min_pos);
    let r0 = order[0];
    // Order remaining residues by expected x0-window / shell cost relative to r0
    let mut scores = [0.0f32; 8];
    for &rd in order.iter().take(dim).skip(1) {
        let (_, _, dmax) = lib.inter_bounds(ptpl, r0, rd);
        scores[rd] = (counts[rd] as f32) * dmax;
    }
    for i in 2..dim {
        let key = order[i];
        let ks = scores[key];
        let mut j = i;
        while j > 1 && scores[order[j - 1]] > ks {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = key;
    }

    let mut best_rmsd = f64::INFINITY;
    let mut best_atoms = [0u32; 24];
    let mut placed_atoms = [0u32; 24];

    let s0 = &cache.by_spec[ptpl.res_spec_id[r0] as usize];
    let n0 = s0.len();
    let lo_i0 = &ptpl.lo2_intra_f32[r0];
    let hi_i0 = &ptpl.hi2_intra_f32[r0];

    // Monotonic two-pointer sliding windows along sorted x0 for each remaining residue
    let mut cur_beg = [0usize; 8];
    let mut cur_end = [0usize; 8];

    for i0 in 0..n0 {
        if !s0.passes_intra(i0, lo_i0, hi_i0) {
            continue;
        }
        let ax0 = s0.x0[i0];
        let ax = [ax0, s0.x1[i0], s0.x2[i0]];
        let ay = [s0.y0[i0], s0.y1[i0], s0.y2[i0]];
        let az = [s0.z0[i0], s0.z1[i0], s0.z2[i0]];
        let a_res = s0.res_seq[i0];
        let a_ch = s0.chain_id[i0];

        placed_atoms[3 * r0] = s0.a0[i0];
        placed_atoms[3 * r0 + 1] = s0.a1[i0];
        placed_atoms[3 * r0 + 2] = s0.a2[i0];

        let mut any_empty = false;
        for d in 1..dim {
            let rd = order[d];
            let sb = &cache.by_spec[ptpl.res_spec_id[rd] as usize];
            let (lo_9, hi_9, dmax) = lib.inter_bounds(ptpl, r0, rd);
            let x_lo = ax0 - dmax;
            let x_hi = ax0 + dmax;

            let x0_slice = &sb.x0;
            let sb_len = x0_slice.len();
            let mut win_beg = cur_beg[d];
            while win_beg < sb_len && x0_slice[win_beg] < x_lo {
                win_beg += 1;
            }
            cur_beg[d] = win_beg;
            if win_beg >= sb_len {
                any_empty = true;
                break;
            }
            let mut win_end = cur_end[d].max(win_beg);
            while win_end < sb_len && x0_slice[win_end] <= x_hi {
                win_end += 1;
            }
            cur_end[d] = win_end;
            let win_len = win_end - win_beg;
            if win_len == 0 {
                any_empty = true;
                break;
            }

            let out_buf = &mut scratch.depth_cands[0][d];
            out_buf.clear();
            out_buf.reserve(win_len);
            let cm = chain_mode_for_pair(ptpl, r0, rd, ignore_chain);
            let kept = unsafe {
                let k = enzymm_filter_triplets_soa(
                    ax.as_ptr(),
                    ay.as_ptr(),
                    az.as_ptr(),
                    a_res,
                    a_ch,
                    cm,
                    win_len as i32,
                    sb.x0.as_ptr().add(win_beg),
                    sb.y0.as_ptr().add(win_beg),
                    sb.z0.as_ptr().add(win_beg),
                    sb.x1.as_ptr().add(win_beg),
                    sb.y1.as_ptr().add(win_beg),
                    sb.z1.as_ptr().add(win_beg),
                    sb.x2.as_ptr().add(win_beg),
                    sb.y2.as_ptr().add(win_beg),
                    sb.z2.as_ptr().add(win_beg),
                    sb.res_seq.as_ptr().add(win_beg),
                    sb.chain_id.as_ptr().add(win_beg),
                    lo_9.as_ptr(),
                    hi_9.as_ptr(),
                    out_buf.as_mut_ptr(),
                ) as usize;
                out_buf.set_len(k);
                k
            };

            let lo_id = &ptpl.lo2_intra_f32[rd];
            let hi_id = &ptpl.hi2_intra_f32[rd];
            let mut wpos = 0usize;
            for k in 0..kept {
                let real_idx = (win_beg as u32) + out_buf[k];
                if sb.passes_intra(real_idx as usize, lo_id, hi_id) {
                    out_buf[wpos] = real_idx;
                    wpos += 1;
                }
            }
            out_buf.truncate(wpos);
            if wpos == 0 {
                any_empty = true;
                break;
            }
        }
        if any_empty {
            continue;
        }

        if dim == 2 {
            let r1 = order[1];
            let s1 = &cache.by_spec[ptpl.res_spec_id[r1] as usize];
            for &i1_u32 in &scratch.depth_cands[0][1] {
                let i1 = i1_u32 as usize;
                placed_atoms[3 * r1] = s1.a0[i1];
                placed_atoms[3 * r1 + 1] = s1.a1[i1];
                placed_atoms[3 * r1 + 2] = s1.a2[i1];
                verify_complete_and_score(mol, lib, ptpl, &placed_atoms, &mut best_rmsd, &mut best_atoms);
            }
            continue;
        }

        dfs_forward_check_cached(
            mol,
            cache,
            lib,
            ptpl,
            ignore_chain,
            &order[..dim],
            1,
            &mut placed_atoms,
            &mut best_rmsd,
            &mut best_atoms,
            scratch,
        );
    }

    if best_rmsd <= ptpl.params.rmsd {
        Some(RawHit {
            tpl_idx: ptpl.tpl_idx,
            rmsd: best_rmsd,
            atom_indices: best_atoms[..dim * 3].to_vec(),
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_forward_check_cached(
    mol: &Molecule,
    cache: &MolSpecCache,
    lib: &PreparedLibrary,
    ptpl: &PreparedTemplate,
    ignore_chain: IgnoreChain,
    order: &[usize],
    depth: usize,
    placed_atoms: &mut [u32; 24],
    best_rmsd: &mut f64,
    best_atoms: &mut [u32; 24],
    scratch: &mut SearchScratch,
) {
    let dim = order.len();
    let rd = order[depth];
    let sd = &cache.by_spec[ptpl.res_spec_id[rd] as usize];
    let n_cand = scratch.depth_cands[depth - 1][depth].len();

    if depth == dim - 1 {
        for k in 0..n_cand {
            let idx = scratch.depth_cands[depth - 1][depth][k] as usize;
            placed_atoms[3 * rd] = sd.a0[idx];
            placed_atoms[3 * rd + 1] = sd.a1[idx];
            placed_atoms[3 * rd + 2] = sd.a2[idx];
            verify_complete_and_score(mol, lib, ptpl, placed_atoms, best_rmsd, best_atoms);
        }
        return;
    }

    for k in 0..n_cand {
        let idx = scratch.depth_cands[depth - 1][depth][k] as usize;
        let ax = [sd.x0[idx], sd.x1[idx], sd.x2[idx]];
        let ay = [sd.y0[idx], sd.y1[idx], sd.y2[idx]];
        let az = [sd.z0[idx], sd.z1[idx], sd.z2[idx]];
        let a_res = sd.res_seq[idx];
        let a_ch = sd.chain_id[idx];

        placed_atoms[3 * rd] = sd.a0[idx];
        placed_atoms[3 * rd + 1] = sd.a1[idx];
        placed_atoms[3 * rd + 2] = sd.a2[idx];

        let mut any_empty = false;
        for next_d in (depth + 1)..dim {
            let rn = order[next_d];
            let n_in = scratch.depth_cands[depth - 1][next_d].len();
            let cm = chain_mode_for_pair(ptpl, rd, rn, ignore_chain);
            let (lo_9, hi_9, _) = lib.inter_bounds(ptpl, rd, rn);
            let (prev_slice, curr_slice) = scratch.depth_cands.split_at_mut(depth);
            let in_buf = &prev_slice[depth - 1][next_d];
            let out_buf = &mut curr_slice[0][next_d];
            out_buf.clear();
            out_buf.reserve(n_in);
            let sb = &cache.by_spec[ptpl.res_spec_id[rn] as usize];
            let kept = unsafe {
                let k = enzymm_filter_triplets_indexed(
                    ax.as_ptr(),
                    ay.as_ptr(),
                    az.as_ptr(),
                    a_res,
                    a_ch,
                    cm,
                    n_in as i32,
                    in_buf.as_ptr(),
                    sb.x0.as_ptr(),
                    sb.y0.as_ptr(),
                    sb.z0.as_ptr(),
                    sb.x1.as_ptr(),
                    sb.y1.as_ptr(),
                    sb.z1.as_ptr(),
                    sb.x2.as_ptr(),
                    sb.y2.as_ptr(),
                    sb.z2.as_ptr(),
                    sb.res_seq.as_ptr(),
                    sb.chain_id.as_ptr(),
                    lo_9.as_ptr(),
                    hi_9.as_ptr(),
                    out_buf.as_mut_ptr(),
                ) as usize;
                out_buf.set_len(k);
                k
            };
            if kept == 0 {
                any_empty = true;
                break;
            }
        }
        if any_empty {
            continue;
        }

        dfs_forward_check_cached(
            mol,
            cache,
            lib,
            ptpl,
            ignore_chain,
            order,
            depth + 1,
            placed_atoms,
            best_rmsd,
            best_atoms,
            scratch,
        );
    }
}

#[derive(Debug, Clone)]
pub struct EvaluatedMatch {
    pub tpl_idx: usize,
    pub pairwise_distance: f64,
    pub match_index: usize,
    pub superposition: Superposition,
    pub atom_indices: Vec<u32>,
    pub log_evalue: f64,
    pub orientation: f64,
    pub query_multimeric: bool,
    pub preserved_order: bool,
    pub complete: bool,
    pub predicted_correct: Option<bool>,
    pub matched_residues: Vec<(String, String, i32)>,
}

pub fn evaluate_raw_hit(
    mol: &Molecule,
    tpl: &Template,
    raw: &RawHit,
    pairwise_distance: f64,
    ensemble: &ModelEnsemble,
) -> EvaluatedMatch {
    let m = raw.atom_indices.len();
    let mut q_coords = Vec::with_capacity(m);
    let mut t_coords = Vec::with_capacity(m);
    for (k, &ai) in raw.atom_indices.iter().enumerate() {
        let a = &mol.atoms[ai as usize];
        q_coords.push([a.x, a.y, a.z]);
        let r = k / 3;
        let p = k % 3;
        let ta = &tpl.residues[r].atoms[p];
        t_coords.push([ta.x, ta.y, ta.z]);
    }
    let sup = kabsch_superpose(&q_coords, &t_coords);
    let log_evalue = jess_log_evalue(sup.rmsd, mol.atoms.len(), tpl.dimension);

    let mut angle_sum = 0.0f64;
    let mut matched_residues = Vec::with_capacity(tpl.residues.len());
    let first_chain = mol.atoms[raw.atom_indices[0] as usize].chain_id;
    let mut query_multimeric = false;
    let mut res_seqs = Vec::with_capacity(tpl.residues.len());

    for (r_idx, tr) in tpl.residues.iter().enumerate() {
        let mut tq = [[0.0f64; 3]; 3];
        for (p, tq_p) in tq.iter_mut().enumerate() {
            let a = &mol.atoms[raw.atom_indices[3 * r_idx + p] as usize];
            if a.chain_id != first_chain {
                query_multimeric = true;
            }
            *tq_p = sup.transform_query_to_tpl([a.x, a.y, a.z]);
        }
        let a0 = &mol.atoms[raw.atom_indices[3 * r_idx] as usize];
        matched_residues.push((
            decode_res_name(&a0.res_name),
            chain_id_to_string(a0.chain_id),
            a0.res_seq,
        ));
        res_seqs.push(a0.res_seq);

        let (i1, i2) = tr.orientation_indices;
        let q_vec = if i2 == 9 {
            let mid = i1 as usize;
            let mut s1 = None;
            let mut s2 = None;
            for p in 0..3 {
                if p != mid {
                    if s1.is_none() {
                        s1 = Some(p);
                    } else {
                        s2 = Some(p);
                    }
                }
            }
            let p1 = s1.unwrap();
            let p2 = s2.unwrap();
            [
                0.5 * (tq[p1][0] + tq[p2][0]) - tq[mid][0],
                0.5 * (tq[p1][1] + tq[p2][1]) - tq[mid][1],
                0.5 * (tq[p1][2] + tq[p2][2]) - tq[mid][2],
            ]
        } else {
            let p1 = i1 as usize;
            let p2 = i2 as usize;
            [
                tq[p2][0] - tq[p1][0],
                tq[p2][1] - tq[p1][1],
                tq[p2][2] - tq[p1][2],
            ]
        };
        angle_sum += vec3_angle(tr.orientation_vec, q_vec);
    }

    let orientation = angle_sum / (tpl.residues.len() as f64);
    let preserved_order = if tpl.multimeric || query_multimeric {
        false
    } else {
        ranked_argsort(&res_seqs) == tpl.relative_order
    };
    let predicted_correct =
        ensemble.predict(tpl.effective_size, pairwise_distance, sup.rmsd, orientation);

    EvaluatedMatch {
        tpl_idx: raw.tpl_idx,
        pairwise_distance,
        match_index: 0,
        superposition: sup,
        atom_indices: raw.atom_indices.clone(),
        log_evalue,
        orientation,
        query_multimeric,
        preserved_order,
        complete: false,
        predicted_correct,
        matched_residues,
    }
}

pub fn finalize_molecule_matches(
    templates: &[Template],
    mut matches: Vec<EvaluatedMatch>,
    filter_matches: bool,
) -> Vec<EvaluatedMatch> {
    let mut groups: FxHashMap<(i32, i32, usize, usize), Vec<usize>> = FxHashMap::default();
    for (idx, m) in matches.iter_mut().enumerate() {
        let tpl = &templates[m.tpl_idx];
        if let (Some(mcsa), Some(cl)) = (tpl.mcsa_id, tpl.cluster) {
            groups
                .entry((mcsa, cl.id, tpl.dimension, tpl.effective_size))
                .or_default()
                .push(idx);
        } else {
            m.complete = true;
        }
    }

    for (_key, indices) in groups {
        let cluster_size = templates[matches[indices[0]].tpl_idx]
            .cluster
            .unwrap()
            .size;
        let mut found_members: Vec<i32> = indices
            .iter()
            .map(|&i| templates[matches[i].tpl_idx].cluster.unwrap().member)
            .collect();
        found_members.sort_unstable();
        let expected: Vec<i32> = (1..=cluster_size).collect();
        if found_members == expected {
            for &i in &indices {
                matches[i].complete = true;
            }
        }
    }

    if filter_matches {
        matches.retain(|m| m.predicted_correct.unwrap_or(true));
    }

    matches.sort_by(|a, b| {
        let ta = &templates[a.tpl_idx];
        let tb = &templates[b.tpl_idx];
        tb.effective_size
            .cmp(&ta.effective_size)
            .then_with(|| a.tpl_idx.cmp(&b.tpl_idx))
    });

    for (i, m) in matches.iter_mut().enumerate() {
        m.match_index = i + 1;
    }

    matches
}

pub fn run_cpu_search(
    molecules: &[Molecule],
    templates: &[Template],
    lib: &PreparedLibrary,
    ensemble: &ModelEnsemble,
    ignore_chain: IgnoreChain,
    filter_matches: bool,
    skip_smaller_hits: bool,
) -> Vec<Vec<EvaluatedMatch>> {
    if molecules.is_empty() || lib.templates.is_empty() {
        return vec![Vec::new(); molecules.len()];
    }

    let n_threads = rayon::current_num_threads();

    let caches: Vec<MolSpecCache> = molecules
        .par_iter()
        .map(|mol| MolSpecCache::build(mol, &lib.specs))
        .collect();

    if skip_smaller_hits {
        let mut size_groups: Vec<(usize, &[PreparedTemplate])> = Vec::new();
        let mut start = 0;
        while start < lib.templates.len() {
            let sz = lib.templates[start].eff_size;
            let mut end = start + 1;
            while end < lib.templates.len() && lib.templates[end].eff_size == sz {
                end += 1;
            }
            size_groups.push((sz, &lib.templates[start..end]));
            start = end;
        }

        return molecules
            .par_iter()
            .zip(caches.par_iter())
            .map(|(mol, cache)| {
                let mut all_matches: Vec<EvaluatedMatch> = Vec::new();
                for (_sz, group) in &size_groups {
                    let raw_hits: Vec<(RawHit, f64)> = if molecules.len() < n_threads {
                        group
                            .par_chunks(32)
                            .flat_map_iter(|chunk| {
                                let mut sc = SearchScratch::default();
                                chunk
                                    .iter()
                                    .filter_map(|pt| {
                                        search_one_template_cached(
                                            mol,
                                            cache,
                                            lib,
                                            pt,
                                            ignore_chain,
                                            &mut sc,
                                        )
                                        .map(|rh| (rh, pt.params.distance))
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect()
                    } else {
                        let mut sc = SearchScratch::default();
                        group
                            .iter()
                            .filter_map(|pt| {
                                search_one_template_cached(
                                    mol,
                                    cache,
                                    lib,
                                    pt,
                                    ignore_chain,
                                    &mut sc,
                                )
                                .map(|rh| (rh, pt.params.distance))
                            })
                            .collect()
                    };
                    let evaluated: Vec<EvaluatedMatch> = raw_hits
                        .iter()
                        .map(|(rh, dist)| {
                            evaluate_raw_hit(mol, &templates[rh.tpl_idx], rh, *dist, ensemble)
                        })
                        .collect();
                    let finalized = finalize_molecule_matches(templates, evaluated, filter_matches);
                    if !finalized.is_empty() {
                        all_matches.extend(finalized);
                        break;
                    }
                }
                for (i, m) in all_matches.iter_mut().enumerate() {
                    m.match_index = i + 1;
                }
                all_matches
            })
            .collect();
    }

    // Always parallelize across (molecule, template_chunk) sorted by largest molecules first!
    // Prevents any single huge multimer (e.g. 50k-atom 1BXR) from straggling on 1 core at 32t/64t.
    let chunk_size = 64usize;
    let n_chunks = lib.templates.len().div_ceil(chunk_size);
    let mut mol_order: Vec<usize> = (0..molecules.len()).collect();
    mol_order.sort_unstable_by(|&a, &b| molecules[b].atoms.len().cmp(&molecules[a].atoms.len()));

    let tasks: Vec<(usize, usize)> = mol_order
        .into_iter()
        .flat_map(|mi| (0..n_chunks).map(move |ci| (mi, ci)))
        .collect();

    let partial: Vec<(usize, Vec<EvaluatedMatch>)> = tasks
        .par_iter()
        .map(|&(mi, ci)| {
            let mol = &molecules[mi];
            let cache = &caches[mi];
            let beg = ci * chunk_size;
            let end = (beg + chunk_size).min(lib.templates.len());
            let mut scratch = SearchScratch::default();
            let mut local = Vec::new();
            for pt in &lib.templates[beg..end] {
                if let Some(rh) =
                    search_one_template_cached(mol, cache, lib, pt, ignore_chain, &mut scratch)
                {
                    local.push(evaluate_raw_hit(
                        mol,
                        &templates[pt.tpl_idx],
                        &rh,
                        pt.params.distance,
                        ensemble,
                    ));
                }
            }
            (mi, local)
        })
        .collect();

    let mut per_mol: Vec<Vec<EvaluatedMatch>> = vec![Vec::new(); molecules.len()];
    for (mi, mut hits) in partial {
        per_mol[mi].append(&mut hits);
    }
    per_mol
        .into_par_iter()
        .map(|evals| finalize_molecule_matches(templates, evals, filter_matches))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn enzymm_filter_triplets_soa_scalar(
            ax: *const f32,
            ay: *const f32,
            az: *const f32,
            a_res_seq: i32,
            a_chain: u16,
            chain_mode: i32,
            n: i32,
            bx0: *const f32,
            by0: *const f32,
            bz0: *const f32,
            bx1: *const f32,
            by1: *const f32,
            bz1: *const f32,
            bx2: *const f32,
            by2: *const f32,
            bz2: *const f32,
            b_res_seq: *const i32,
            b_chain: *const u16,
            lo2_9: *const f32,
            hi2_9: *const f32,
            out_idx: *mut u32,
        ) -> i32;

        fn enzymm_filter_triplets_soa_avx2(
            ax: *const f32,
            ay: *const f32,
            az: *const f32,
            a_res_seq: i32,
            a_chain: u16,
            chain_mode: i32,
            n: i32,
            bx0: *const f32,
            by0: *const f32,
            bz0: *const f32,
            bx1: *const f32,
            by1: *const f32,
            bz1: *const f32,
            bx2: *const f32,
            by2: *const f32,
            bz2: *const f32,
            b_res_seq: *const i32,
            b_chain: *const u16,
            lo2_9: *const f32,
            hi2_9: *const f32,
            out_idx: *mut u32,
        ) -> i32;

        fn enzymm_filter_triplets_soa_avx512f(
            ax: *const f32,
            ay: *const f32,
            az: *const f32,
            a_res_seq: i32,
            a_chain: u16,
            chain_mode: i32,
            n: i32,
            bx0: *const f32,
            by0: *const f32,
            bz0: *const f32,
            bx1: *const f32,
            by1: *const f32,
            bz1: *const f32,
            bx2: *const f32,
            by2: *const f32,
            bz2: *const f32,
            b_res_seq: *const i32,
            b_chain: *const u16,
            lo2_9: *const f32,
            hi2_9: *const f32,
            out_idx: *mut u32,
        ) -> i32;
    }

    #[test]
    fn test_triplet_filter_isa_parity() {
        let caps = cpu_caps();
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = |lo: f32, hi: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            lo + (hi - lo) * u
        };

        let ax = [0.5f32, 1.8, -0.7];
        let ay = [-0.2f32, 0.9, 1.4];
        let az = [0.1f32, -0.4, 2.0];
        let lo2_9 = [1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let hi2_9 = [36.0f32, 36.0, 36.0, 36.0, 36.0, 36.0, 36.0, 36.0, 36.0];

        let max_n = 65usize;
        let mut bx0 = vec![0.0f32; max_n];
        let mut by0 = vec![0.0f32; max_n];
        let mut bz0 = vec![0.0f32; max_n];
        let mut bx1 = vec![0.0f32; max_n];
        let mut by1 = vec![0.0f32; max_n];
        let mut bz1 = vec![0.0f32; max_n];
        let mut bx2 = vec![0.0f32; max_n];
        let mut by2 = vec![0.0f32; max_n];
        let mut bz2 = vec![0.0f32; max_n];
        let mut b_res = vec![0i32; max_n];
        let mut b_ch = vec![0u16; max_n];

        for i in 0..max_n {
            bx0[i] = next_f32(-5.0, 5.0);
            by0[i] = next_f32(-5.0, 5.0);
            bz0[i] = next_f32(-5.0, 5.0);
            bx1[i] = next_f32(-5.0, 5.0);
            by1[i] = next_f32(-5.0, 5.0);
            bz1[i] = next_f32(-5.0, 5.0);
            bx2[i] = next_f32(-5.0, 5.0);
            by2[i] = next_f32(-5.0, 5.0);
            bz2[i] = next_f32(-5.0, 5.0);
            b_res[i] = (i % 7) as i32;
            b_ch[i] = (i % 2) as u16;
        }

        let mut out_s = vec![0u32; max_n];
        let mut out_a2 = vec![0u32; max_n];
        let mut out_a5 = vec![0u32; max_n];

        for chain_mode in 0..3 {
            for n in 0..=max_n {
                let ns = unsafe {
                    enzymm_filter_triplets_soa_scalar(
                        ax.as_ptr(), ay.as_ptr(), az.as_ptr(),
                        3, 1, chain_mode, n as i32,
                        bx0.as_ptr(), by0.as_ptr(), bz0.as_ptr(),
                        bx1.as_ptr(), by1.as_ptr(), bz1.as_ptr(),
                        bx2.as_ptr(), by2.as_ptr(), bz2.as_ptr(),
                        b_res.as_ptr(), b_ch.as_ptr(),
                        lo2_9.as_ptr(), hi2_9.as_ptr(),
                        out_s.as_mut_ptr(),
                    ) as usize
                };
                if caps & ENZYMM_CPU_AVX2 != 0 {
                    let na2 = unsafe {
                        enzymm_filter_triplets_soa_avx2(
                            ax.as_ptr(), ay.as_ptr(), az.as_ptr(),
                            3, 1, chain_mode, n as i32,
                            bx0.as_ptr(), by0.as_ptr(), bz0.as_ptr(),
                            bx1.as_ptr(), by1.as_ptr(), bz1.as_ptr(),
                            bx2.as_ptr(), by2.as_ptr(), bz2.as_ptr(),
                            b_res.as_ptr(), b_ch.as_ptr(),
                            lo2_9.as_ptr(), hi2_9.as_ptr(),
                            out_a2.as_mut_ptr(),
                        ) as usize
                    };
                    assert_eq!(&out_s[..ns], &out_a2[..na2], "avx2 mismatch cm={chain_mode} n={n}");
                }
                if caps & ENZYMM_CPU_AVX512F != 0 {
                    let na5 = unsafe {
                        enzymm_filter_triplets_soa_avx512f(
                            ax.as_ptr(), ay.as_ptr(), az.as_ptr(),
                            3, 1, chain_mode, n as i32,
                            bx0.as_ptr(), by0.as_ptr(), bz0.as_ptr(),
                            bx1.as_ptr(), by1.as_ptr(), bz1.as_ptr(),
                            bx2.as_ptr(), by2.as_ptr(), bz2.as_ptr(),
                            b_res.as_ptr(), b_ch.as_ptr(),
                            lo2_9.as_ptr(), hi2_9.as_ptr(),
                            out_a5.as_mut_ptr(),
                        ) as usize
                    };
                    assert_eq!(&out_s[..ns], &out_a5[..na5], "avx512 mismatch cm={chain_mode} n={n}");
                }
            }
        }
    }
}

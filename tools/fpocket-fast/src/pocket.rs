//! Pocket assembly, descriptors, scoring and sorting (fpocket 4.0 semantics).

use crate::alpha::{fddist, fdist, Vert, APOLAR};
use crate::cfmt::Fix;
use crate::grid::CellGrid;
use crate::params::Params;
use crate::pdb::Structure;
use crate::tables::*;

#[derive(Clone, Debug, Default)]
pub struct Desc {
    pub hydrophobicity_score: f32,
    pub volume_score: f32,
    pub volume: f32,
    pub prop_polar_atm: f32,
    pub mean_asph_ray: f32,
    pub masph_sacc: f32,
    pub apolar_asphere_prop: f32,
    pub mean_loc_hyd_dens: f32,
    pub as_density: f32,
    pub as_max_dst: f32,
    pub flex: f32,
    pub nas_norm: f32,
    pub prop_asapol_norm: f32,
    pub mean_loc_hyd_dens_norm: f32,
    pub as_density_norm: f32,
    pub polarity_score_norm: f32,
    pub as_max_dst_norm: f32,
    pub as_max_r: f32,
    pub nb_asph: i32,
    pub polarity_score: i32,
    pub charge_score: i32,
    pub surf_apol_vdw14: f32,
    pub surf_pol_vdw14: f32,
    pub surf_vdw14: f32,
    pub surf_apol_vdw22: f32,
    pub surf_pol_vdw22: f32,
    pub surf_vdw22: f32,
    pub n_abpa: i32,
    pub drug_score: f32,
    pub convex_hull_volume: f32,
    pub inter_chain: i32,
    pub num_res_chain1: i32,
    pub num_res_chain2: i32,
    pub character_chain1: i32,
    pub character_chain2: i32,
    pub name_chain1: u8,
    pub name_chain2: u8,
    pub lig_tag: Fix<8>,
    pub aa_compo: [i32; 20],
}

#[derive(Clone, Debug, Default)]
pub struct Pocket {
    pub verts: Vec<u32>,
    pub n_apol: i32,
    pub n_pol: i32,
    pub bary: [f32; 3],
    pub desc: Desc,
    pub score: f32,
    /// position in the pre-sort pocket list (drives ASA side-effect order)
    pub orig_index: usize,
}

/// Connected components of the alpha sphere centres at distance <= D
/// (identical to clusterlib single linkage + fpocket `cuttree_distance`).
pub fn cluster(verts: &[Vert], p: &Params) -> Vec<Vec<u32>> {
    let n = verts.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let px = parent[x as usize];
            parent[x as usize] = parent[px as usize];
            x = px;
        }
        x
    }
    let explicit = p.xlig_resnumber != -1;
    if explicit {
        // no clustering: pockets are grouped by the initial resid (all equal)
        let mut groups: Vec<(i32, Vec<u32>)> = Vec::new();
        for (i, v) in verts.iter().enumerate() {
            if let Some(g) = groups.iter_mut().find(|g| g.0 == v.resid) {
                g.1.push(i as u32);
            } else {
                groups.push((v.resid, vec![i as u32]));
            }
        }
        return groups.into_iter().map(|g| g.1).collect();
    }
    let dmax = p.clust_max_dist as f64;
    let pts: Vec<[f32; 3]> = verts.iter().map(|v| [v.x, v.y, v.z]).collect();
    let ids: Vec<u32> = (0..n as u32).collect();
    let cell = if dmax > 0.0 { dmax } else { 1.0 };
    let g = CellGrid::new(&pts, &ids, cell);
    // clusterlib cityblock() returns the weighted mean |d| ((|dx|+|dy|+|dz|)/3),
    // so a pair can be up to 3*D apart along one axis and still link.
    let cityblock = p.distance_measure == b'b';
    let reach = if cityblock { 3.0 * dmax } else { dmax };
    for i in 0..n {
        let pi = [pts[i][0] as f64, pts[i][1] as f64, pts[i][2] as f64];
        g.for_each_near(pi, reach, |j| {
            if (j as usize) <= i {
                return;
            }
            let pj = pts[j as usize];
            let dx = pi[0] - pj[0] as f64;
            let dy = pi[1] - pj[1] as f64;
            let dz = pi[2] - pj[2] as f64;
            let d = if cityblock {
                (dx.abs() + dy.abs() + dz.abs()) / 3.0
            } else {
                (dx * dx + dy * dy + dz * dz).sqrt()
            };
            if d <= dmax {
                let a = find(&mut parent, i as u32);
                let b = find(&mut parent, j);
                if a != b {
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    parent[hi as usize] = lo;
                }
            }
        });
    }
    let mut label = vec![u32::MAX; n];
    let mut groups: Vec<Vec<u32>> = Vec::new();
    for i in 0..n {
        let r = find(&mut parent, i as u32) as usize;
        if label[r] == u32::MAX {
            label[r] = groups.len() as u32;
            groups.push(Vec::new());
        }
        groups[label[r] as usize].push(i as u32);
    }
    groups
}

pub fn make_pockets(verts: &[Vert], groups: Vec<Vec<u32>>) -> Vec<Pocket> {
    groups
        .into_iter()
        .enumerate()
        .map(|(k, vs)| {
            let n_apol = vs
                .iter()
                .filter(|&&i| verts[i as usize].kind == APOLAR)
                .count() as i32;
            let n_pol = vs.len() as i32 - n_apol;
            let mut p = Pocket {
                verts: vs,
                n_apol,
                n_pol,
                orig_index: k,
                ..Default::default()
            };
            p.bary = bary(&p, verts);
            p
        })
        .collect()
}

pub fn bary(p: &Pocket, verts: &[Vert]) -> [f32; 3] {
    let mut s = [0f32; 3];
    for &i in &p.verts {
        let v = &verts[i as usize];
        s[0] += v.x;
        s[1] += v.y;
        s[2] += v.z;
    }
    let n = p.verts.len() as f32;
    [s[0] / n, s[1] / n, s[2] / n]
}

/// Atoms contacted by the pocket's alpha spheres, unique by PDB serial id
/// (fpocket `get_pocket_contacted_atms`), in first-contact order.
pub fn contacted_atoms(p: &Pocket, verts: &[Vert], pdb: &Structure) -> Vec<u32> {
    let mut seen_ids: Vec<i32> = Vec::new();
    let mut set = std::collections::HashSet::new();
    let mut out = Vec::new();
    for &vi in &p.verts {
        for &a in &verts[vi as usize].neigh {
            let id = pdb.atoms[a as usize].id;
            if set.insert(id) {
                seen_ids.push(id);
                out.push(a);
            }
        }
    }
    out
}

/// Per-chain (first, last) residue number over a structure: fpocket's
/// `countResidues` (strncmp(chain, 2) match) answered in O(1).
pub struct ChainSpans {
    spans: std::collections::HashMap<[u8; 2], (i32, i32)>,
}

fn chain_key(c: &Fix<16>) -> [u8; 2] {
    let b0 = c.b[0];
    [b0, if b0 == 0 { 0 } else { c.b[1] }]
}

impl ChainSpans {
    pub fn new(all: &Structure) -> Self {
        let mut spans = std::collections::HashMap::new();
        for a in &all.atoms {
            let e = spans
                .entry(chain_key(&a.chain))
                .or_insert((a.res_id, a.res_id));
            e.1 = a.res_id;
        }
        ChainSpans { spans }
    }
    fn count(&self, chain: &Fix<16>) -> i32 {
        match self.spans.get(&chain_key(chain)) {
            Some(&(f, l)) => l - f,
            None => 0,
        }
    }
}

fn residue_class(res: &Fix<8>) -> Option<i32> {
    let r = res.as_bytes();
    if in_std_res(r) {
        Some(0)
    } else if in_nucl_acid(r) {
        Some(1)
    } else if in_kept_res(r) {
        Some(2)
    } else {
        None
    }
}

/// fpocket `set_atom_based_descriptors`; atoms are indices into `pdb` (the
/// receptor), counting residues over `wlig`.
fn atom_based_descriptors(cat: &[u32], pdb: &Structure, wlig: &ChainSpans, d: &mut Desc) {
    let natoms = cat.len();
    if natoms > 1 {
        let first = &pdb.atoms[cat[0] as usize];
        d.inter_chain = 0;
        if let Some(c) = residue_class(&first.res_name) {
            d.character_chain1 = c;
        }
        d.name_chain1 = first.chain.b[0];
        let mut cur_chain_name = first.chain.b[0];
        d.num_res_chain1 = wlig.count(&first.chain);
        let mut cur_char = 0;
        let mut res_ids: Vec<i32> = Vec::new();
        let mut nb_polar = 0;
        let mut last: &crate::pdb::Atom = first;
        for (i, &atom_idx) in cat.iter().enumerate() {
            let a = &pdb.atoms[atom_idx as usize];
            last = a;
            if i != 0 {
                if a.chain.as_bytes() != first.chain.as_bytes() && d.inter_chain < 1 {
                    d.inter_chain = 1;
                    if d.num_res_chain2 == 0 {
                        d.num_res_chain2 = wlig.count(&a.chain);
                        cur_chain_name = a.chain.b[0];
                    }
                }
                if let Some(c) = residue_class(&a.res_name) {
                    cur_char = c;
                }
                if cur_char != d.character_chain1 {
                    d.character_chain2 = cur_char;
                }
            }
            if !res_ids.contains(&a.res_id) {
                set_aa_desc(d, &a.res_name);
                res_ids.push(a.res_id);
            }
            d.flex += a.bfactor;
            if (a.electroneg as f64) > 2.7 {
                nb_polar += 1;
            }
        }
        if d.num_res_chain2 == 0 {
            d.num_res_chain2 = wlig.count(&last.chain);
        }
        d.name_chain2 = cur_chain_name;
        let nres = res_ids.len() as f32;
        d.hydrophobicity_score /= nres;
        d.volume_score /= nres;
        d.flex /= natoms as f32;
        d.prop_polar_atm = ((nb_polar as f32 / natoms as f32) as f64 * 100.0) as f32;
    } else {
        d.hydrophobicity_score = 0.0;
        d.volume_score = 0.0;
        d.flex = 0.0;
        d.prop_polar_atm = 0.0;
    }
}

fn set_aa_desc(d: &mut Desc, res: &Fix<8>) {
    if let Some(i) = aa_index(&res.b) {
        let (vol, hyd, charge, pol) = AA[i];
        d.aa_compo[i] += 1;
        d.hydrophobicity_score += hyd;
        d.polarity_score += pol;
        d.volume_score += vol;
        d.charge_score += charge;
    }
}

/// Vertex based part of fpocket `set_descriptors` (without ASA/volume).
fn vertex_descriptors(p: &Pocket, verts: &[Vert], d: &mut Desc) {
    let tv: Vec<&Vert> = p.verts.iter().map(|&i| &verts[i as usize]).collect();
    let nvert = tv.len();
    let mut masph_sacc = 0f32;
    let mut mean_r = 0f32;
    let mut as_density = 0f32;
    let mut as_max_dst = -1.0f32;
    let mut n_apol = 0i32;
    let mut as_max_r = -1.0f32;
    d.mean_loc_hyd_dens = 0.0;
    for i in 0..nvert {
        let vc = tv[i];
        if vc.ray > as_max_r {
            as_max_r = vc.ray;
        }
        let (vx, vy, vz, vr) = (vc.x, vc.y, vc.z, vc.ray);
        if vc.kind == APOLAR {
            let mut napol_neigh = 0i32;
            for j in 0..nvert {
                let o = tv[j];
                if j != i
                    && o.kind == APOLAR
                    && (fdist(vx, vy, vz, o.x, o.y, o.z) - (o.ray + vr)) as f64 <= 0.0
                {
                    napol_neigh += 1;
                }
                if j > i {
                    let dt = fdist(vc.x, vc.y, vc.z, o.x, o.y, o.z);
                    if dt > as_max_dst {
                        as_max_dst = dt;
                    }
                    as_density += dt;
                }
            }
            d.mean_loc_hyd_dens += napol_neigh as f32;
            n_apol += 1;
        } else {
            for j in (i + 1)..nvert {
                let o = tv[j];
                let dt = fdist(vc.x, vc.y, vc.z, o.x, o.y, o.z);
                if dt > as_max_dst {
                    as_max_dst = dt;
                }
                as_density += dt;
            }
        }
        mean_r += vc.ray;
        let dd = fdist(vc.x, vc.y, vc.z, vc.bary[0], vc.bary[1], vc.bary[2]);
        masph_sacc += dd / vc.ray;
    }
    if n_apol > 0 {
        d.mean_loc_hyd_dens /= n_apol as f32;
    } else {
        d.mean_loc_hyd_dens = 0.0;
    }
    d.as_max_dst = as_max_dst;
    d.apolar_asphere_prop = n_apol as f32 / nvert as f32;
    d.masph_sacc = masph_sacc / nvert as f32;
    d.mean_asph_ray = mean_r / nvert as f32;
    d.nb_asph = nvert as i32;
    let nn = (nvert as i32)
        .wrapping_mul(nvert as i32)
        .wrapping_sub(nvert as i32);
    d.as_density = (as_density as f64 / (nn as f64 * 0.5)) as f32;
    d.as_max_r = as_max_r;
    if nvert == 0 {
        d.apolar_asphere_prop = 0.0;
        d.masph_sacc = 0.0;
        d.mean_asph_ray = 0.0;
        d.as_density = 0.0;
    }
}

fn lig_tag(p: &Pocket, wlig: &Structure) -> Fix<8> {
    for &h in &wlig.hetatm {
        let a = &wlig.atoms[h];
        if (fdist(p.bary[0], p.bary[1], p.bary[2], a.x, a.y, a.z) as f64) < 4.0
            && !in_kept_res(a.res_name.as_bytes())
        {
            let mut t: Fix<8> = Fix::default();
            t.strncpy(&a.res_name.b, 7);
            t.b[7] = 0;
            return t;
        }
    }
    Fix::from_bytes(b"NULL")
}

/// Cheap descriptors for every pocket (everything except ASA, volume, hull).
pub fn base_descriptors(
    p: &mut Pocket,
    verts: &[Vert],
    pdb: &Structure,
    wlig: &Structure,
    spans: &ChainSpans,
) {
    let mut d = Desc::default();
    let cat = contacted_atoms(p, verts, pdb);
    d.lig_tag = lig_tag(p, wlig);
    atom_based_descriptors(&cat, pdb, spans, &mut d);
    vertex_descriptors(p, verts, &mut d);
    p.desc = d;
}

// ---------------------------------------------------------------- ASA ------

pub struct SpherePts {
    pub pts: Vec<[f32; 3]>,
    pub x64: Vec<f64>,
    pub y64: Vec<f64>,
    pub z64: Vec<f64>,
}

pub fn sphere_points(nop: usize) -> SpherePts {
    let inc: f32 = (std::f64::consts::PI * (3.0 - 5.0f64.sqrt())) as f32;
    let off: f32 = (2.0 / nop as f32 as f64) as f32;
    let mut pts = Vec::with_capacity(nop);
    let mut x64 = Vec::with_capacity(nop);
    let mut y64 = Vec::with_capacity(nop);
    let mut z64 = Vec::with_capacity(nop);
    for k in 0..nop {
        let y: f32 = (((k as f32) * off) as f64 - 1.0 + (off as f64 / 2.0)) as f32;
        let r: f32 = (1.0 - (y * y) as f64).sqrt() as f32;
        let phi: f32 = (k as f32) * inc;
        let px = ((phi as f64).cos() * r as f64) as f32;
        let pz = ((phi as f64).sin() * r as f64) as f32;
        pts.push([px, y, pz]);
        x64.push(px as f64);
        y64.push(y as f64);
        z64.push(pz as f64);
    }
    SpherePts { pts, x64, y64, z64 }
}

pub struct AsaUpdate {
    pub atom: u32,
    pub prob: f32,
    pub abpa: Option<(f32, f32)>, // (a0, dA)
}

pub struct AsaResult {
    pub surf: [f32; 6], // apol14, pol14, vdw14, apol22, pol22, vdw22
    pub n_abpa: i32,
    pub updates: Vec<AsaUpdate>,
}

pub struct AsaCtx<'a> {
    pub pdb: &'a Structure,
    pub wlig: &'a Structure,
    pub wlig_grid: CellGrid,
    pub wlig_pts: Vec<[f32; 3]>,
    pub sph: SpherePts,
    pub max_rad: f64,
}

impl<'a> AsaCtx<'a> {
    pub fn new(pdb: &'a Structure, wlig: &'a Structure) -> Self {
        let wlig_pts: Vec<[f32; 3]> = wlig.atoms.iter().map(|a| [a.x, a.y, a.z]).collect();
        let ids: Vec<u32> = (0..wlig.atoms.len() as u32)
            .filter(|&i| !wlig.atoms[i as usize].starts_with_h())
            .collect();
        let g = CellGrid::new(&wlig_pts, &ids, 4.0);
        let max_rad = ids
            .iter()
            .map(|&i| wlig.atoms[i as usize].radius as f64)
            .fold(0.0f64, f64::max);
        AsaCtx {
            pdb,
            wlig,
            wlig_grid: g,
            wlig_pts,
            sph: sphere_points(100),
            max_rad,
        }
    }
}

extern "C" {
    fn fpf_asa_atom_cpu(
        n_sph: i32,
        sph_x: *const f64,
        sph_y: *const f64,
        sph_z: *const f64,
        ax: f64,
        ay: f64,
        az: f64,
        rr: f64,
        n_uv: i32,
        uv_x: *const f32,
        uv_y: *const f32,
        uv_z: *const f32,
        uv_r2: *const f32,
        n_nb: i32,
        nx: *const f32,
        ny: *const f32,
        nz: *const f32,
        nlim: *const f64,
        napol_flag: *const u8,
        track_pol: i32,
        napol_out: *mut i32,
        npol_out: *mut i32,
        nnb_out: *mut i32,
    );
}

/// fpocket `set_ASA` for one pocket. Returns surfaces and the per-atom side
/// effects (applied later in fpocket's pocket order).
pub fn pocket_asa(ctx: &AsaCtx, p: &Pocket, verts: &[Vert]) -> AsaResult {
    let wl = ctx.wlig;
    let tv: Vec<&Vert> = p.verts.iter().map(|&i| &verts[i as usize]).collect();
    // surrounding atoms (indices into wlig), ascending
    let mut sa: Vec<u32> = Vec::new();
    for v in &tv {
        let lim = ((v.ray as f64) + 1.0) * ((v.ray as f64) + 1.0);
        ctx.wlig_grid.for_each_near(
            [v.x as f64, v.y as f64, v.z as f64],
            v.ray as f64 + 1.0 + 1e-3,
            |i| {
                let a = ctx.wlig_pts[i as usize];
                if (fddist(a[0], a[1], a[2], v.x, v.y, v.z) as f64) < lim {
                    sa.push(i);
                }
            },
        );
    }
    sa.sort_unstable();
    sa.dedup();
    // unique contacted atoms in vertex order, with the vertices touching each
    let mut ua: Vec<u32> = Vec::new();
    let mut ua_verts: Vec<Vec<u32>> = Vec::new();
    {
        let mut pos = std::collections::HashMap::new();
        for (k, v) in tv.iter().enumerate() {
            for &a in &v.neigh {
                let e = pos.entry(a).or_insert_with(|| {
                    ua.push(a);
                    ua_verts.push(Vec::new());
                    ua.len() - 1
                });
                let lst = &mut ua_verts[*e];
                if lst.last() != Some(&(k as u32)) {
                    lst.push(k as u32);
                }
            }
        }
    }
    // local grid over surrounding atoms
    let sa_grid = CellGrid::new(&ctx.wlig_pts, &sa, (ctx.max_rad + 2.2).max(1.0));
    let tv_data: Vec<[f32; 4]> = tv.iter().map(|v| [v.x, v.y, v.z, v.ray * v.ray]).collect();
    // Pre-gathered neighbors per atom at max probe (2.2): (atom_idx, dsq_center, x, y, z, rad, is_apol)
    let mut nbs_all: Vec<(u32, f64, f32, f32, f32, f64, bool)> = Vec::with_capacity(96);
    let mut nbs_p0: Vec<(u32, f64, f32, f32, f32, f64, u8)> = Vec::with_capacity(64);
    let mut nbs_p1: Vec<(f64, f32, f32, f32, f64)> = Vec::with_capacity(96);
    let mut uv_x: Vec<f32> = Vec::with_capacity(16);
    let mut uv_y: Vec<f32> = Vec::with_capacity(16);
    let mut uv_z: Vec<f32> = Vec::with_capacity(16);
    let mut uv_r2: Vec<f32> = Vec::with_capacity(16);
    let mut nb_x: Vec<f32> = Vec::with_capacity(96);
    let mut nb_y: Vec<f32> = Vec::with_capacity(96);
    let mut nb_z: Vec<f32> = Vec::with_capacity(96);
    let mut nb_lim: Vec<f64> = Vec::with_capacity(96);
    let mut nb_apol: Vec<u8> = Vec::with_capacity(96);
    let mut res = AsaResult {
        surf: [0.0; 6],
        n_abpa: 0,
        updates: Vec::with_capacity(ua.len()),
    };
    let mut abpatmp: Vec<f32> = vec![0.0; ua.len()];
    let atom_reach22 = ctx.max_rad + 2.2 + 1e-3;
    let n_sph = ctx.sph.x64.len() as i32;
    let sph_x_ptr = ctx.sph.x64.as_ptr();
    let sph_y_ptr = ctx.sph.y64.as_ptr();
    let sph_z_ptr = ctx.sph.z64.as_ptr();
    for (i, &atom_idx) in ua.iter().enumerate() {
        let cura = &ctx.pdb.atoms[atom_idx as usize];
        let rr14 = cura.radius as f64 + 1.4;
        let rr22 = cura.radius as f64 + 2.2;
        let ax = cura.x as f64;
        let ay = cura.y as f64;
        let az = cura.z as f64;
        // Gather surrounding atoms ONCE at probe=2.2 (strict superset of probe=1.4).
        nbs_all.clear();
        let qrad = rr22 + atom_reach22;
        sa_grid.for_each_near([ax, ay, az], qrad, |j| {
            let a = &wl.atoms[j as usize];
            let dsq = fddist(cura.x, cura.y, cura.z, a.x, a.y, a.z) as f64;
            let rad = a.radius as f64;
            let max_d22 = rr22 + rad + 2.2 + 1e-3;
            if dsq <= max_d22 * max_d22 {
                nbs_all.push((j, dsq, a.x, a.y, a.z, rad, (a.electroneg as f64) < 2.8));
            }
        });
        let uvs = &ua_verts[i];
        uv_x.clear();
        uv_y.clear();
        uv_z.clear();
        uv_r2.clear();
        for &vk in uvs {
            let v = tv_data[vk as usize];
            uv_x.push(v[0]);
            uv_y.push(v[1]);
            uv_z.push(v[2]);
            uv_r2.push(v[3]);
        }

        // Pass 0 (probe = 1.4): fused SIMD sphere-point generation + in_pocket + burial.
        let (mut napol_i, mut npol_i, mut nnb0) = (0i32, 0i32, 0i32);
        if !uv_x.is_empty() {
            nbs_p0.clear();
            let mut any_apol = false;
            let mut any_pol = false;
            for &(j, dsq, nx, ny, nz, rad, is_apol) in &nbs_all {
                let max_d14 = rr14 + rad + 1.4 + 1e-3;
                if dsq <= max_d14 * max_d14 {
                    let rp = rad + 1.4;
                    nbs_p0.push((j, dsq, nx, ny, nz, rp * rp, u8::from(is_apol)));
                    if is_apol {
                        any_apol = true;
                    } else {
                        any_pol = true;
                    }
                }
            }
            if any_apol && any_pol {
                nbs_p0.sort_unstable_by_key(|x| x.0);
            } else {
                nbs_p0.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            }
            nb_x.clear();
            nb_y.clear();
            nb_z.clear();
            nb_lim.clear();
            nb_apol.clear();
            for &(_, _, nx, ny, nz, lim, ap) in &nbs_p0 {
                nb_x.push(nx);
                nb_y.push(ny);
                nb_z.push(nz);
                nb_lim.push(lim);
                nb_apol.push(ap);
            }
            unsafe {
                fpf_asa_atom_cpu(
                    n_sph,
                    sph_x_ptr,
                    sph_y_ptr,
                    sph_z_ptr,
                    ax,
                    ay,
                    az,
                    rr14,
                    uv_x.len() as i32,
                    uv_x.as_ptr(),
                    uv_y.as_ptr(),
                    uv_z.as_ptr(),
                    uv_r2.as_ptr(),
                    nb_x.len() as i32,
                    nb_x.as_ptr(),
                    nb_y.as_ptr(),
                    nb_z.as_ptr(),
                    nb_lim.as_ptr(),
                    nb_apol.as_ptr(),
                    1,
                    &mut napol_i,
                    &mut npol_i,
                    &mut nnb0,
                );
            }
        }
        let napol_s = napol_i as f32;
        let npol_s = npol_i as f32;
        let area0: f32 =
            ((4.0 * std::f64::consts::PI * rr14 * rr14 / (100.0f32 as f64)) * nnb0 as f64) as f32;
        abpatmp[i] = area0;
        if (cura.electroneg as f64) < 2.8 {
            res.surf[0] += area0;
        } else {
            res.surf[1] += area0;
        }
        res.surf[2] += area0;
        res.updates.push(AsaUpdate {
            atom: atom_idx,
            prob: napol_s / (napol_s + npol_s),
            abpa: None,
        });

        // Pass 1 (probe = 2.2): only buried-vs-accessible boolean matters, sort closest-first!
        let mut nnb1 = 0i32;
        if !uv_x.is_empty() {
            nbs_p1.clear();
            for &(_, dsq, nx, ny, nz, rad, _) in &nbs_all {
                let rp = rad + 2.2;
                nbs_p1.push((dsq, nx, ny, nz, rp * rp));
            }
            nbs_p1.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            nb_x.clear();
            nb_y.clear();
            nb_z.clear();
            nb_lim.clear();
            for &(_, nx, ny, nz, lim) in &nbs_p1 {
                nb_x.push(nx);
                nb_y.push(ny);
                nb_z.push(nz);
                nb_lim.push(lim);
            }
            let (mut d_a, mut d_p) = (0i32, 0i32);
            unsafe {
                fpf_asa_atom_cpu(
                    n_sph,
                    sph_x_ptr,
                    sph_y_ptr,
                    sph_z_ptr,
                    ax,
                    ay,
                    az,
                    rr22,
                    uv_x.len() as i32,
                    uv_x.as_ptr(),
                    uv_y.as_ptr(),
                    uv_z.as_ptr(),
                    uv_r2.as_ptr(),
                    nb_x.len() as i32,
                    nb_x.as_ptr(),
                    nb_y.as_ptr(),
                    nb_z.as_ptr(),
                    nb_lim.as_ptr(),
                    std::ptr::null(),
                    0,
                    &mut d_a,
                    &mut d_p,
                    &mut nnb1,
                );
            }
        }
        let area1: f32 =
            ((4.0 * std::f64::consts::PI * rr22 * rr22 / (100.0f32 as f64)) * nnb1 as f64) as f32;
        if (cura.electroneg as f64) < 2.8 {
            res.surf[3] += area1;
        } else {
            if area1 < abpatmp[i] && (abpatmp[i] as f64) <= 10.0 && (area1 as f64) >= 0.0 {
                res.n_abpa += 1;
                res.updates[i].abpa = Some((abpatmp[i], area1 - abpatmp[i]));
            }
            res.surf[4] += area1;
        }
        res.surf[5] += area1;
    }
    res
}

pub fn apply_asa_updates(pdb: &mut Structure, r: &AsaResult) {
    for u in &r.updates {
        let a = &mut pdb.atoms[u.atom as usize];
        a.abpa_prob = u.prob;
        if let Some((a0, da)) = u.abpa {
            a.abpa = 1;
            a.a0 = a0;
            a.d_a = da;
        }
    }
}

// ------------------------------------------------------- normalisation -----

pub fn normalize(pockets: &mut [Pocket]) {
    if pockets.is_empty() {
        return;
    }
    let (mut flex_m_, mut flex_mm) = (0f32, 1f32);
    let (mut apol_m_, mut apol_mm) = (0f32, 1f32);
    let (mut dens_m_, mut dens_mm) = (0f32, 100f32);
    let (mut mlhd_m_, mut mlhd_mm) = (0f32, 1000f32);
    let (mut dst_m_, mut dst_mm) = (0f32, 1000f32);
    let (mut nas_m_, mut nas_mm) = (0i32, 1000i32);
    let (mut pol_m_, mut pol_mm) = (-1i32, 10000i32);
    for (k, p) in pockets.iter().enumerate() {
        let d = &p.desc;
        if k == 0 {
            dst_m_ = d.as_max_dst;
            dst_mm = d.as_max_dst;
            dens_m_ = d.as_density;
            dens_mm = d.as_density;
            pol_m_ = d.polarity_score;
            pol_mm = d.polarity_score;
            flex_m_ = d.flex;
            flex_mm = d.flex;
            apol_m_ = d.apolar_asphere_prop;
            apol_mm = d.apolar_asphere_prop;
            mlhd_m_ = d.mean_loc_hyd_dens;
            mlhd_mm = d.mean_loc_hyd_dens;
            nas_m_ = d.nb_asph;
            nas_mm = d.nb_asph;
        } else {
            if d.as_max_dst > dst_m_ {
                dst_m_ = d.as_max_dst
            } else if d.as_max_dst < dst_mm {
                dst_mm = d.as_max_dst
            }
            if d.as_density > dens_m_ {
                dens_m_ = d.as_density
            } else if d.as_density < dens_mm {
                dens_mm = d.as_density
            }
            if d.polarity_score > pol_m_ {
                pol_m_ = d.polarity_score
            } else if d.polarity_score < pol_mm {
                pol_mm = d.polarity_score
            }
            if d.mean_loc_hyd_dens > mlhd_m_ {
                mlhd_m_ = d.mean_loc_hyd_dens
            } else if d.mean_loc_hyd_dens < mlhd_mm {
                mlhd_mm = d.mean_loc_hyd_dens
            }
            if d.flex > flex_m_ {
                flex_m_ = d.flex
            } else if d.flex < flex_mm {
                flex_mm = d.flex
            }
            if d.nb_asph > nas_m_ {
                nas_m_ = d.nb_asph
            } else if d.nb_asph < nas_mm {
                nas_mm = d.nb_asph
            }
            if d.apolar_asphere_prop > apol_m_ {
                apol_m_ = d.apolar_asphere_prop
            } else if d.apolar_asphere_prop < apol_mm {
                apol_mm = d.apolar_asphere_prop
            }
        }
    }
    if pockets.len() > 1 {
        for p in pockets.iter_mut() {
            let d = &mut p.desc;
            if (dst_m_ - dst_mm) as f64 != 0.0 {
                d.as_max_dst_norm = (d.as_max_dst - dst_mm) / (dst_m_ - dst_mm);
            }
            if (dens_m_ - dens_mm) as f64 != 0.0 {
                d.as_density_norm = (d.as_density - dens_mm) / (dens_m_ - dens_mm);
            }
            if pol_m_ - pol_mm != 0 {
                d.polarity_score_norm =
                    (d.polarity_score - pol_mm) as f32 / (pol_m_ - pol_mm) as f32;
            }
            if (mlhd_m_ - mlhd_mm) as f64 != 0.0 {
                d.mean_loc_hyd_dens_norm = (d.mean_loc_hyd_dens - mlhd_mm) / (mlhd_m_ - mlhd_mm);
            }
            if (flex_m_ - flex_mm) as f64 != 0.0 {
                d.flex = (d.flex - flex_mm) / (flex_m_ - flex_mm);
            }
            if nas_m_ - nas_mm != 0 {
                d.nas_norm = (d.nb_asph - nas_mm) as f32 / (nas_m_ - nas_mm) as f32;
            }
            if (apol_m_ - apol_mm) as f64 != 0.0 {
                d.prop_asapol_norm = (d.apolar_asphere_prop - apol_mm) / (apol_m_ - apol_mm);
            }
        }
    } else {
        let d = &mut pockets[0].desc;
        d.polarity_score_norm = 0.0;
        d.as_density_norm = 0.0;
        d.as_max_dst_norm = 0.0;
        d.mean_loc_hyd_dens_norm = ((d.mean_loc_hyd_dens as f64 - 8.23) / (24.20 - 8.23)) as f32;
        d.flex = 0.0;
        d.nas_norm = 0.0;
        d.prop_asapol_norm = 0.0;
    }
}

pub fn score_pocket(d: &Desc) -> f32 {
    (-0.03783394
        + 0.48461469 * d.nas_norm as f64
        + 0.09093926 * d.as_density as f64
        + 0.0004155899 * d.convex_hull_volume as f64
        - 0.003995233 * d.surf_pol_vdw14 as f64
        - 0.004072336 * d.surf_apol_vdw14 as f64) as f32
}

pub fn drug_score(d: &Desc) -> f32 {
    let b0: f32 = -9.5698768;
    let b1: f32 = 7.479844;
    let b2: f32 = 0.3696134;
    let b3: f32 = -0.04671833;
    let lin: f32 = b0 + b1 * d.mean_loc_hyd_dens_norm + b2 * d.as_max_dst + b3 * d.surf_pol_vdw22;
    (1.0 / (1.0 + (-(lin) as f64).exp())) as f32
}

/// dropSmallNpolarPockets predicate
pub fn is_dropped(p: &Pocket, par: &Params) -> bool {
    let n = p.verts.len() as u64;
    let minp = par.min_pock_nb_asph as i64 as u64; // (size_t) cast
    let pasph = (p.n_apol as f32 / n as f32) as f64;
    let t = if par.refine_min_apolar_asphere_prop != 0.0 || p.desc.as_density < par.min_as_density {
        1.0
    } else {
        0.0
    };
    n < minp || pasph < t
}

/// fpocket's in-place quicksort on the pocket list (first element pivot).
pub fn sort_pockets_by_score(v: &mut Vec<Pocket>) {
    fn cmp(a: &Pocket, b: &Pocket) -> i32 {
        if a.score < b.score {
            1
        } else {
            -1
        }
    }
    fn rec(v: &mut Vec<Pocket>, start: isize, end: isize) {
        if start < end {
            let piv_idx = start as usize;
            let mut c = start as usize;
            for i in (start as usize + 1)..=(end as usize) {
                if cmp(&v[i], &v[piv_idx]) == -1 {
                    c += 1;
                    if c != i {
                        v.swap(c, i);
                    }
                }
            }
            if c != start as usize {
                v.swap(c, start as usize);
            }
            rec(v, start, c as isize - 1);
            rec(v, c as isize + 1, end);
        }
    }
    let n = v.len() as isize;
    rec(v, 0, n - 1);
}

/// Batch version of `surrounding_atoms`: builds the structure `CellGrid` ONCE
/// across all pockets instead of once per pocket.
pub fn surrounding_atoms_batch(s: &Structure, pockets: &[Pocket], verts: &[Vert]) -> Vec<Vec<u32>> {
    if pockets.is_empty() {
        return Vec::new();
    }
    let pts: Vec<[f32; 3]> = s.atoms.iter().map(|a| [a.x, a.y, a.z]).collect();
    let ids: Vec<u32> = (0..s.atoms.len() as u32)
        .filter(|&i| !s.atoms[i as usize].starts_with_h())
        .collect();
    let g = CellGrid::new(&pts, &ids, 8.0);
    pockets
        .iter()
        .map(|pk| {
            let mut sa: Vec<u32> = Vec::new();
            for &vi in &pk.verts {
                let v = &verts[vi as usize];
                let lim = ((v.ray as f64) + 1.0) * ((v.ray as f64) + 1.0);
                g.for_each_near(
                    [v.x as f64, v.y as f64, v.z as f64],
                    v.ray as f64 + 1.0 + 1e-3,
                    |i| {
                        let a = pts[i as usize];
                        if (fddist(a[0], a[1], a[2], v.x, v.y, v.z) as f64) < lim {
                            sa.push(i);
                        }
                    },
                );
            }
            sa.sort_unstable();
            sa.dedup();
            sa
        })
        .collect()
}

/// fpocket `get_surrounding_atoms_idx`: indices of non-H atoms of `s` within
/// (ray + 1.0) of any vertex, ascending.
pub fn surrounding_atoms(s: &Structure, tv: &[&Vert]) -> Vec<u32> {
    let pts: Vec<[f32; 3]> = s.atoms.iter().map(|a| [a.x, a.y, a.z]).collect();
    let ids: Vec<u32> = (0..s.atoms.len() as u32)
        .filter(|&i| !s.atoms[i as usize].starts_with_h())
        .collect();
    let g = CellGrid::new(&pts, &ids, 8.0);
    let mut sa: Vec<u32> = Vec::new();
    for v in tv {
        let lim = ((v.ray as f64) + 1.0) * ((v.ray as f64) + 1.0);
        g.for_each_near(
            [v.x as f64, v.y as f64, v.z as f64],
            v.ray as f64 + 1.0 + 1e-3,
            |i| {
                let a = pts[i as usize];
                if (fddist(a[0], a[1], a[2], v.x, v.y, v.z) as f64) < lim {
                    sa.push(i);
                }
            },
        );
    }
    sa.sort_unstable();
    sa.dedup();
    sa
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32, y: f32, z: f32) -> Vert {
        Vert { x, y, z, ..Default::default() }
    }

    #[test]
    fn cityblock_is_clusterlib_mean_abs_difference() {
        // clusterlib cityblock() = (|dx|+|dy|+|dz|)/3: a pair 6.9 A apart on one
        // axis links at -D 2.4 (2.3 <= 2.4) under -e b but not under -e e.
        let v = [at(0.0, 0.0, 0.0), at(6.9, 0.0, 0.0), at(0.0, 7.3, 0.0)];
        let mut p = Params { clust_max_dist: 2.4, ..Default::default() };
        p.distance_measure = b'b';
        let mut g = cluster(&v, &p);
        g.sort();
        assert_eq!(g, vec![vec![0, 1], vec![2]]);
        p.distance_measure = b'e';
        assert_eq!(cluster(&v, &p).len(), 3);
    }

    #[test]
    fn asa_atom_simd_matches_scalar_exact() {
        let sph = sphere_points(100);
        let (ax, ay, az) = (12.345f64, -4.567f64, 8.901f64);
        let uv_x = [14.1f32, 10.2, 12.8];
        let uv_y = [-3.9f32, -5.1, -2.4];
        let uv_z = [9.5f32, 8.2, 10.1];
        let uv_r2 = [16.0f32, 12.25, 14.44];
        let nb_x = [15.5f32, 9.8, 12.0, 13.7, 11.1];
        let nb_y = [-4.0f32, -4.2, -7.2, -2.1, -5.8];
        let nb_z = [8.5f32, 9.1, 9.0, 10.3, 6.9];
        let nb_lim = [9.61f64, 10.24, 9.0, 11.56, 8.41];
        let nb_apol = [1u8, 0, 1, 0, 1];

        let run_case = |rr: f64, n_uv: i32, n_nb: i32, track_pol: i32| -> (i32, i32, i32) {
            let (mut a, mut p, mut n) = (-1, -1, -1);
            unsafe {
                fpf_asa_atom_cpu(
                    sph.x64.len() as i32,
                    sph.x64.as_ptr(),
                    sph.y64.as_ptr(),
                    sph.z64.as_ptr(),
                    ax,
                    ay,
                    az,
                    rr,
                    n_uv,
                    uv_x.as_ptr(),
                    uv_y.as_ptr(),
                    uv_z.as_ptr(),
                    uv_r2.as_ptr(),
                    n_nb,
                    nb_x.as_ptr(),
                    nb_y.as_ptr(),
                    nb_z.as_ptr(),
                    nb_lim.as_ptr(),
                    if track_pol != 0 { nb_apol.as_ptr() } else { std::ptr::null() },
                    track_pol,
                    &mut a,
                    &mut p,
                    &mut n,
                );
            }
            (a, p, n)
        };

        let cases = [
            (3.1, 3, 5, 1),
            (3.9, 3, 5, 0),
            (3.1, 0, 5, 1),
            (3.1, 3, 0, 1),
        ];
        crate::volume::cpu_force(1);
        let ref_out: Vec<_> = cases.iter().map(|&(r, u, n, t)| run_case(r, u, n, t)).collect();
        assert!(ref_out[0].0 + ref_out[0].1 + ref_out[0].2 > 0);
        assert_eq!(ref_out[2], (0, 0, 0));
        crate::volume::cpu_force(0);
        let simd_out: Vec<_> = cases.iter().map(|&(r, u, n, t)| run_case(r, u, n, t)).collect();
        assert_eq!(simd_out, ref_out);
    }
}

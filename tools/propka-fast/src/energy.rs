use crate::group::{Atom, Conformation, Group};
use crate::math::{angle_distance_factors, squared_distance, Vec3};
use crate::params::Parameters;
use crate::spatial::SpatialGrid;

const MIN_DISTANCE: f64 = 2.75;
const MIN_DISTANCE_4TH: f64 = MIN_DISTANCE * MIN_DISTANCE * MIN_DISTANCE * MIN_DISTANCE;
const DIELECTRIC1: f64 = 160.0;
const DIELECTRIC2: f64 = 30.0;
const PKA_SCALING1: f64 = 244.12;
const BACKBONE_DIST1: f64 = 6.0;
const BACKBONE_DIST2: f64 = 3.0;
const FANGLE_MIN: f64 = 0.001;
const PKA_SCALING2: f64 = 0.8;
const COMBINED_NUM_BURIED_MAX: f64 = 900.0;
const SEPARATE_NUM_BURIED_MAX: f64 = 400.0;

#[inline]
pub fn make_res_key(chain_id: u8, res_num: i32) -> u64 {
    ((chain_id as u64) << 32) | ((res_num as u32) as u64)
}

/// SoA heavy-atom cache for auto-vectorized radial volume desolvation.
pub struct HeavyAtomSoA {
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    vdw: Vec<f64>,
    res_keys: Vec<u64>,
    cell_spans: Vec<(Vec3, Vec3, usize, usize)>,
}

impl HeavyAtomSoA {
    pub fn build(atoms: &[Atom], params: &Parameters) -> Self {
        let mut raw: Vec<(f64, f64, f64, f64, u64)> = Vec::with_capacity(atoms.len());
        let v_c = params.vdw_volume.get("C").copied().unwrap_or(1.40);
        let v_c4 = params.vdw_volume.get("C4").copied().unwrap_or(2.64);
        let v_n = params.vdw_volume.get("N").copied().unwrap_or(1.06);
        let v_o = params.vdw_volume.get("O").copied().unwrap_or(1.00);
        let v_s = params.vdw_volume.get("S").copied().unwrap_or(1.66);

        for a in atoms {
            if a.element == "H" {
                continue;
            }
            let rkey = make_res_key(a.chain_id, a.res_num);
            let v = match a.element.as_str() {
                "C" => {
                    if a.name == "CA" || a.name == "C" {
                        v_c
                    } else {
                        v_c4
                    }
                }
                "N" => v_n,
                "O" => v_o,
                "S" => v_s,
                other => params.vdw_for(other, a.name.as_str()),
            };
            raw.push((a.pos.x, a.pos.y, a.pos.z, v, rkey));
        }

        let n = raw.len();
        if n <= 2048 {
            let mut xs = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            let mut zs = Vec::with_capacity(n);
            let mut vdw = Vec::with_capacity(n);
            let mut res_keys = Vec::with_capacity(n);
            for (x, y, z, v, rk) in raw {
                xs.push(x);
                ys.push(y);
                zs.push(z);
                vdw.push(v);
                res_keys.push(rk);
            }
            return Self {
                xs,
                ys,
                zs,
                vdw,
                res_keys,
                cell_spans: Vec::new(),
            };
        }

        const CELL: f64 = 10.0;
        const INV_CELL: f64 = 1.0 / CELL;
        let mut keyed: Vec<((i32, i32, i32), usize)> = raw
            .iter()
            .enumerate()
            .map(|(i, &(x, y, z, _, _))| {
                (
                    (
                        (x * INV_CELL).floor() as i32,
                        (y * INV_CELL).floor() as i32,
                        (z * INV_CELL).floor() as i32,
                    ),
                    i,
                )
            })
            .collect();
        keyed.sort_unstable_by_key(|k| k.0);

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);
        let mut vdw = Vec::with_capacity(n);
        let mut res_keys = Vec::with_capacity(n);
        let mut cell_spans = Vec::new();

        let mut idx = 0;
        while idx < n {
            let ck = keyed[idx].0;
            let start = xs.len();
            let mut min_p = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut max_p = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            while idx < n && keyed[idx].0 == ck {
                let (x, y, z, v, rk) = raw[keyed[idx].1];
                if x < min_p.x { min_p.x = x; }
                if y < min_p.y { min_p.y = y; }
                if z < min_p.z { min_p.z = z; }
                if x > max_p.x { max_p.x = x; }
                if y > max_p.y { max_p.y = y; }
                if z > max_p.z { max_p.z = z; }
                xs.push(x);
                ys.push(y);
                zs.push(z);
                vdw.push(v);
                res_keys.push(rk);
                idx += 1;
            }
            let end = xs.len();
            cell_spans.push((min_p, max_p, start, end));
        }

        Self {
            xs,
            ys,
            zs,
            vdw,
            res_keys,
            cell_spans,
        }
    }

    #[inline]
    fn scan_range(
        &self,
        start: usize,
        end: usize,
        gx: f64,
        gy: f64,
        gz: f64,
        group_rkey: u64,
        desolv_sq: f64,
        buried_sq: f64,
        volume: &mut f64,
        num_buried: &mut u32,
    ) {
        let xs = &self.xs[start..end];
        let ys = &self.ys[start..end];
        let zs = &self.zs[start..end];
        let vdw = &self.vdw[start..end];
        let rkeys = &self.res_keys[start..end];
        let mut vol = *volume;
        let mut cnt = *num_buried;

        // Branchless inner loop for clean AVX2/SSE2 auto-vectorization.
        for i in 0..xs.len() {
            let dx = xs[i] - gx;
            let dy = ys[i] - gy;
            let dz = zs[i] - gz;
            let sq = dx * dx + dy * dy + dz * dz;
            let diff_res = rkeys[i] != group_rkey;
            let in_desolv = (sq < desolv_sq) & diff_res;
            let in_buried = (sq < buried_sq) & diff_res;
            let sq2 = sq * sq;
            let denom = if sq2 > MIN_DISTANCE_4TH { sq2 } else { MIN_DISTANCE_4TH };
            vol += if in_desolv { vdw[i] / denom } else { 0.0 };
            cnt += in_buried as u32;
        }
        *volume = vol;
        *num_buried = cnt;
    }

    pub fn compute_desolvation(&self, group: &mut Group, params: &Parameters) {
        let gx = group.center.x;
        let gy = group.center.y;
        let gz = group.center.z;
        let group_rkey = make_res_key(group.chain_id, group.res_num);
        let desolv_sq = params.desolv_cutoff * params.desolv_cutoff;
        let buried_sq = params.buried_cutoff * params.buried_cutoff;

        let mut volume = 0.0;
        let mut num_buried = 0u32;

        if self.cell_spans.is_empty() {
            self.scan_range(
                0,
                self.xs.len(),
                gx,
                gy,
                gz,
                group_rkey,
                desolv_sq,
                buried_sq,
                &mut volume,
                &mut num_buried,
            );
        } else {
            let max_sq = desolv_sq.max(buried_sq);
            for &(min_p, max_p, start, end) in &self.cell_spans {
                let dx = if gx < min_p.x {
                    min_p.x - gx
                } else if gx > max_p.x {
                    gx - max_p.x
                } else {
                    0.0
                };
                let dy = if gy < min_p.y {
                    min_p.y - gy
                } else if gy > max_p.y {
                    gy - max_p.y
                } else {
                    0.0
                };
                let dz = if gz < min_p.z {
                    min_p.z - gz
                } else if gz > max_p.z {
                    gz - max_p.z
                } else {
                    0.0
                };
                if dx * dx + dy * dy + dz * dz >= max_sq {
                    continue;
                }
                self.scan_range(
                    start,
                    end,
                    gx,
                    gy,
                    gz,
                    group_rkey,
                    desolv_sq,
                    buried_sq,
                    &mut volume,
                    &mut num_buried,
                );
            }
        }

        group.num_volume = num_buried as f64;
        group.buried = calculate_weight(params, group.num_volume);
        let scale_factor =
            1.0 - (1.0 - params.desolv_surface_scaling) * (1.0 - group.buried);
        let vol_after = (volume - params.desolv_allowance).max(0.0);
        group.energy_volume =
            group.charge * params.desolv_prefactor * vol_after * scale_factor;
    }
}

#[inline]
pub fn calculate_weight(params: &Parameters, num_volume: f64) -> f64 {
    let w = (num_volume - params.n_min as f64) / ((params.n_max - params.n_min) as f64);
    w.clamp(0.0, 1.0)
}

#[inline]
pub fn calculate_pair_weight(params: &Parameters, num_volume1: f64, num_volume2: f64) -> f64 {
    let num_vol = num_volume1 + num_volume2;
    let num_min = (2 * params.n_min) as f64;
    let num_max = (2 * params.n_max) as f64;
    ((num_vol - num_min) / (num_max - num_min)).clamp(0.0, 1.0)
}

#[inline]
pub fn hydrogen_bond_energy(dist: f64, dpka_max: f64, cutoffs: [f64; 2], f_angle: f64) -> f64 {
    let value = if dist < cutoffs[0] {
        1.0
    } else if dist > cutoffs[1] {
        0.0
    } else {
        1.0 - (dist - cutoffs[0]) / (cutoffs[1] - cutoffs[0])
    };
    (dpka_max * value * f_angle).abs()
}

#[inline]
pub fn get_smallest_distance(
    atoms: &[Atom],
    list1: &[usize],
    list2: &[usize],
) -> Option<(usize, f64, usize)> {
    let mut best_sq = 1e6_f64;
    let mut best_pair: Option<(usize, usize)> = None;
    for &a1 in list1 {
        let p1 = atoms[a1].pos;
        for &a2 in list2 {
            let sq = squared_distance(p1, atoms[a2].pos);
            if sq < best_sq {
                best_sq = sq;
                best_pair = Some((a1, a2));
            }
        }
    }
    best_pair.map(|(a1, a2)| (a1, best_sq.sqrt(), a2))
}

#[inline]
pub fn check_buried(n1: f64, n2: f64) -> bool {
    !((n1 + n2 <= COMBINED_NUM_BURIED_MAX)
        && (n1 <= SEPARATE_NUM_BURIED_MAX || n2 <= SEPARATE_NUM_BURIED_MAX))
}

pub fn hydrogen_bond_interaction(
    conf: &Conformation,
    g1_idx: usize,
    g2_idx: usize,
    params: &Parameters,
) -> Option<f64> {
    let g1 = &conf.groups[g1_idx];
    let g2 = &conf.groups[g2_idx];
    let atoms1 = g1.get_interaction_atoms(g2, params);
    let atoms2 = g2.get_interaction_atoms(g1, params);
    let (closest1, mut dist, closest2) = get_smallest_distance(&conf.atoms, atoms1, atoms2)?;

    let dpka_max = params.sidechain_interaction;
    let cutoff = params.sidechain_cutoff(
        conf.atoms[closest1].group_type_id,
        conf.atoms[closest2].group_type_id,
    );
    if dist >= cutoff[1] {
        return None;
    }
    if conf.is_atom_within_bond_distance(g1.atom_id, g2.atom_id, params.min_bond_distance_for_hbonds)
    {
        return None;
    }

    let mut f_angle = 1.0;
    if params.is_angular(g2.type_id) {
        if conf.atoms[closest2].element == "H" && !conf.atoms[closest2].bonded.is_empty() {
            let heavy = conf.atoms[closest2].bonded[0];
            let (d, fa, _) = angle_distance_factors(
                conf.atoms[closest1].pos,
                conf.atoms[closest2].pos,
                conf.atoms[heavy].pos,
            );
            dist = d;
            f_angle = fa;
        } else {
            f_angle = 0.0;
        }
    } else if params.is_angular(g1.type_id) {
        if conf.atoms[closest1].element == "H" && !conf.atoms[closest1].bonded.is_empty() {
            let heavy = conf.atoms[closest1].bonded[0];
            let (d, fa, _) = angle_distance_factors(
                conf.atoms[closest2].pos,
                conf.atoms[closest1].pos,
                conf.atoms[heavy].pos,
            );
            dist = d;
            f_angle = fa;
        } else {
            f_angle = 0.0;
        }
    }

    if let Some(exc_val) = check_exceptions(conf, g1, g2, params) {
        return Some(exc_val);
    }

    Some(hydrogen_bond_energy(dist, dpka_max, cutoff, f_angle))
}

fn check_exceptions(
    conf: &Conformation,
    g1: &Group,
    g2: &Group,
    params: &Parameters,
) -> Option<f64> {
    match (g1.group_type.as_str(), g2.group_type.as_str()) {
        ("COO", "ARG") => Some(coo_arg_exception(conf, g1, g2, params)),
        ("ARG", "COO") => Some(coo_arg_exception(conf, g2, g1, params)),
        ("COO", "COO") => Some(coo_coo_exception(conf, g1, g2, params)),
        ("CYS", "CYS") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.cys_cys_exception)
            } else {
                None
            }
        }
        ("COO", "HIS") | ("HIS", "COO") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.coo_his_exception)
            } else {
                None
            }
        }
        ("OCO", "HIS") | ("HIS", "OCO") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.oco_his_exception)
            } else {
                None
            }
        }
        ("CYS", "HIS") | ("HIS", "CYS") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.cys_his_exception)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn coo_arg_exception(
    conf: &Conformation,
    g_coo: &Group,
    g_arg: &Group,
    params: &Parameters,
) -> f64 {
    let mut atoms_coo = g_coo.get_interaction_atoms(g_arg, params).to_vec();
    let mut atoms_arg = g_arg.get_interaction_atoms(g_coo, params).to_vec();
    let mut value_tot = 0.0;
    let arg_is_angular = params.is_angular(g_arg.type_id);

    for _ in 0..2 {
        let Some((c_coo, mut dist, c_arg)) =
            get_smallest_distance(&conf.atoms, &atoms_coo, &atoms_arg)
        else {
            continue;
        };
        let dpka_max = params.sidechain_interaction;
        let cutoff = params.sidechain_cutoff(
            conf.atoms[c_coo].group_type_id,
            conf.atoms[c_arg].group_type_id,
        );
        let mut f_angle = 1.0;
        if arg_is_angular && !conf.atoms[c_arg].bonded.is_empty() {
            let atom3 = conf.atoms[c_arg].bonded[0];
            let (d, fa, _) = angle_distance_factors(
                conf.atoms[c_coo].pos,
                conf.atoms[c_arg].pos,
                conf.atoms[atom3].pos,
            );
            dist = d;
            f_angle = fa;
        }
        value_tot += hydrogen_bond_energy(dist, dpka_max, cutoff, f_angle);
        if let Some(pos) = atoms_coo.iter().position(|&a| a == c_coo) {
            atoms_coo.remove(pos);
        }
        if let Some(pos) = atoms_arg.iter().position(|&a| a == c_arg) {
            atoms_arg.remove(pos);
        }
    }
    value_tot
}

fn coo_coo_exception(
    conf: &Conformation,
    g1: &Group,
    g2: &Group,
    params: &Parameters,
) -> f64 {
    let a1 = g1.get_interaction_atoms(g2, params);
    let a2 = g2.get_interaction_atoms(g1, params);
    let Some((c1, dist, c2)) = get_smallest_distance(&conf.atoms, a1, a2) else {
        return 0.0;
    };
    let cutoff = params.sidechain_cutoff(
        conf.atoms[c1].group_type_id,
        conf.atoms[c2].group_type_id,
    );
    let val = hydrogen_bond_energy(dist, params.sidechain_interaction, cutoff, 1.0);
    let weight = calculate_pair_weight(params, g1.num_volume, g2.num_volume);
    val * (1.0 + weight)
}

#[inline]
pub fn coulomb_energy(dist: f64, weight: f64, params: &Parameters) -> f64 {
    let diel = DIELECTRIC1 - (DIELECTRIC1 - DIELECTRIC2) * weight;
    let d = dist.max(params.coulomb_cutoff1);
    let scale = ((d - params.coulomb_cutoff2)
        / (params.coulomb_cutoff1 - params.coulomb_cutoff2))
        .clamp(0.0, 1.0);
    (PKA_SCALING1 / (diel * d) * scale).abs()
}

#[inline]
pub fn electrostatic_interaction(
    g1: &Group,
    g2: &Group,
    dist: f64,
    params: &Parameters,
) -> Option<f64> {
    if !(g1.titratable && g2.titratable) {
        return None;
    }
    if dist > params.coulomb_cutoff2 {
        return None;
    }
    if g1.num_volume + g2.num_volume < params.n_min as f64 {
        return None;
    }
    let weight = calculate_pair_weight(params, g1.num_volume, g2.num_volume);
    Some(coulomb_energy(dist, weight, params))
}

pub fn backbone_reorganization(conf: &mut Conformation, params: &Parameters) {
    let mut bbc_o_pos: Vec<Vec3> = Vec::new();
    let mut bbc_c_pos: Vec<Vec3> = Vec::new();
    for g in &conf.groups {
        if g.group_type == "BBC" && !g.interaction_atoms_for_acids.is_empty() {
            let o_idx = g.interaction_atoms_for_acids[0];
            bbc_o_pos.push(conf.atoms[o_idx].pos);
            bbc_c_pos.push(conf.atoms[g.atom_id].pos);
        }
    }
    if bbc_o_pos.is_empty() {
        return;
    }
    let grid = SpatialGrid::build(&bbc_o_pos, BACKBONE_DIST1);
    let mut candidates: Vec<u32> = Vec::with_capacity(64);

    for g in &mut conf.groups {
        if g.cysteine_bridge || !params.backbone_reorg_list.contains(g.residue_type.as_str()) {
            continue;
        }
        let weight = g.buried;
        let center = g.center;
        grid.query_cube(center, 1, &mut candidates);
        let mut dpka = 0.0;
        for &ci in &candidates {
            let i = ci as usize;
            let (dist, f_angle, _) = angle_distance_factors(center, bbc_o_pos[i], bbc_c_pos[i]);
            if dist < BACKBONE_DIST1 && f_angle > FANGLE_MIN {
                let value = 1.0 - (dist - BACKBONE_DIST2) / (BACKBONE_DIST1 - BACKBONE_DIST2);
                dpka += PKA_SCALING2 * value.min(1.0);
            }
        }
        g.energy_local = dpka * weight;
    }
}

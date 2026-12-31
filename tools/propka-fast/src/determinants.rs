use std::collections::{HashMap, HashSet};

use crate::energy::{
    backbone_reorganization, calculate_pair_weight, coulomb_energy, electrostatic_interaction,
    hydrogen_bond_energy, hydrogen_bond_interaction, HeavyAtomSoA,
};
use crate::group::{Conformation, Determinant, TinyStr};
use crate::math::{angle_distance_factors, distance, squared_distance, Vec3};
use crate::params::{InteractionKind, Parameters};
use crate::spatial::{FlatGrid, SpatialGrid};

const FANGLE_MIN: f64 = 0.001;
const UNK_MIN_VALUE: f64 = 0.005;

pub fn calculate_conformation_pka(conf: &mut Conformation, params: &Parameters) {
    // 1. Radial volume desolvation for titratable groups and ions.
    let soa = HeavyAtomSoA::build(&conf.atoms, params);
    for g in &mut conf.groups {
        if g.titratable || params.ions.contains_key(g.residue_type.as_str()) {
            soa.compute_desolvation(g, params);
        }
    }

    // 2. Backbone H-bond determinants (spatial accelerated, exact order preserved).
    set_backbone_determinants(conf, params);

    // 3. Ion Coulomb determinants.
    set_ion_determinants(conf, params);

    // 4. Backbone reorganization (local desolvation) term.
    backbone_reorganization(conf, params);

    // 5. Sidechain & Coulomb determinants (non-iterative + iterative).
    set_sidechain_and_coulomb_determinants(conf, params);

    // 6. Total pKa values.
    for g in &mut conf.groups {
        g.calculate_total_pka();
    }

    // 7. Covalent coupling penalization.
    let penalised = apply_covalent_coupling_effects(conf, params);
    if params.remove_penalised_group && !penalised.is_empty() {
        for g in &mut conf.groups {
            if g.titratable {
                g.remove_determinants(&penalised);
            }
        }
        for g in &mut conf.groups {
            g.calculate_total_pka();
        }
    }
}

fn set_backbone_determinants(conf: &mut Conformation, params: &Parameters) {
    let bb_ids: Vec<usize> = conf
        .groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            if g.group_type.as_str().contains("BB") {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    if bb_ids.is_empty() {
        return;
    }

    let max_bb_cut = params
        .backbone_nh_hb
        .values()
        .chain(params.backbone_co_hb.values())
        .map(|v| v[2])
        .fold(4.0_f64, f64::max);

    let mut max_bb_rad = 0.0_f64;
    let mut bb_centers: Vec<Vec3> = Vec::with_capacity(bb_ids.len());
    let mut bb_rads: Vec<f64> = Vec::with_capacity(bb_ids.len());
    let mut bb_kind: Vec<u8> = Vec::with_capacity(bb_ids.len()); // 1=BBC, 2=BBN, 0=other
    for &gi in &bb_ids {
        let g = &conf.groups[gi];
        let mut rad = 0.0_f64;
        for &ai in g
            .interaction_atoms_for_acids
            .iter()
            .chain(g.interaction_atoms_for_bases.iter())
        {
            let r = distance(g.center, conf.atoms[ai].pos);
            if r > rad {
                rad = r;
            }
        }
        if rad > max_bb_rad {
            max_bb_rad = rad;
        }
        bb_centers.push(g.center);
        bb_rads.push(rad);
        bb_kind.push(if g.group_type == "BBC" {
            1
        } else if g.group_type == "BBN" {
            2
        } else {
            0
        });
    }

    let titratable_ids: Vec<usize> = conf
        .groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| if g.titratable { Some(i) } else { None })
        .collect();
    if titratable_ids.is_empty() {
        return;
    }

    let mut max_t_rad = 0.0_f64;
    let mut t_rads: Vec<f64> = Vec::with_capacity(titratable_ids.len());
    for &ti in &titratable_ids {
        let g = &conf.groups[ti];
        let mut r_max = 0.0_f64;
        for &ai in &g.interaction_atoms_for_acids {
            let r = distance(g.center, conf.atoms[ai].pos);
            if r > r_max {
                r_max = r;
            }
        }
        if r_max > max_t_rad {
            max_t_rad = r_max;
        }
        t_rads.push(r_max);
    }

    // Sizing the cell to cover max search radius keeps every query at radius_cells = 1 (27 cells vs 125).
    let cell_size = (max_bb_cut + max_bb_rad + max_t_rad + 0.1).max(6.0);
    let flat_grid = FlatGrid::try_build(&bb_centers, cell_size);
    let hash_grid = if flat_grid.is_none() {
        Some(SpatialGrid::build(&bb_centers, cell_size))
    } else {
        None
    };
    let mut candidates: Vec<u32> = Vec::with_capacity(64);

    for (t_pos, &ti) in titratable_ids.iter().enumerate() {
        let t_atoms = &conf.groups[ti].interaction_atoms_for_acids;
        if t_atoms.is_empty() {
            continue;
        }
        let t_center = conf.groups[ti].center;
        let t_rad = t_rads[t_pos];
        let search_r = max_bb_cut + max_bb_rad + t_rad + 0.1;
        let radius_cells = (search_r / cell_size).ceil() as i32;
        if let Some(fg) = &flat_grid {
            fg.query_cube(t_center, radius_cells, &mut candidates);
        } else if let Some(hg) = &hash_grid {
            hg.query_cube(t_center, radius_cells, &mut candidates);
        }
        candidates.sort_unstable();

        let mut new_dets: Vec<Determinant> = Vec::new();
        let t_group = &conf.groups[ti];
        let t_angular = params.is_angular(t_group.type_id);
        let t_is_base = params.base_list.contains(t_group.residue_type.as_str());

        for &local_bi in &candidates {
            let lbi = local_bi as usize;
            let kind = bb_kind[lbi];
            if kind == 0 {
                continue;
            }
            let max_pair_r = max_bb_cut + bb_rads[lbi] + t_rad + 1e-6;
            if squared_distance(t_center, bb_centers[lbi]) >= max_pair_r * max_pair_r {
                continue;
            }
            let bi = bb_ids[lbi];
            let b_group = &conf.groups[bi];
            let b_atoms = if t_is_base {
                &b_group.interaction_atoms_for_bases
            } else {
                &b_group.interaction_atoms_for_acids
            };
            if b_atoms.is_empty() {
                continue;
            }
            let mut best_sq = 1e6_f64;
            let mut best_pair: Option<(usize, usize)> = None;
            for &a1 in b_atoms {
                let p1 = conf.atoms[a1].pos;
                for &a2 in t_atoms {
                    let sq = squared_distance(p1, conf.atoms[a2].pos);
                    if sq < best_sq {
                        best_sq = sq;
                        best_pair = Some((a1, a2));
                    }
                }
            }
            let Some((b_atom, t_atom)) = best_pair else {
                continue;
            };
            let b_tid = conf.atoms[b_atom].group_type_id;
            if b_tid != b_group.type_id {
                continue;
            }
            let t_tid = conf.atoms[t_atom].group_type_id;
            let hb_params = if kind == 1 {
                params.backbone_co_dense.get(t_tid as usize).copied().flatten()
            } else {
                params.backbone_nh_dense.get(t_tid as usize).copied().flatten()
            };
            let Some([dpka_max, c1, c2]) = hb_params else {
                continue;
            };
            if best_sq >= c2 * c2 {
                continue;
            }
            let dist = best_sq.sqrt();
            if dist >= c2 {
                continue;
            }

            let mut f_angle = 1.0;
            if kind == 1 {
                if t_angular {
                    if conf.atoms[t_atom].element == "H" && !conf.atoms[t_atom].bonded.is_empty() {
                        let heavy = conf.atoms[t_atom].bonded[0];
                        let (_, fa, _) = angle_distance_factors(
                            conf.atoms[heavy].pos,
                            conf.atoms[t_atom].pos,
                            conf.atoms[b_atom].pos,
                        );
                        f_angle = fa;
                    } else {
                        f_angle = 0.0;
                    }
                }
            } else if conf.atoms[b_atom].element == "H" && !conf.atoms[b_atom].bonded.is_empty() {
                let bb_n = conf.atoms[b_atom].bonded[0];
                let (_, fa, _) = angle_distance_factors(
                    conf.atoms[t_atom].pos,
                    conf.atoms[b_atom].pos,
                    conf.atoms[bb_n].pos,
                );
                f_angle = fa;
            } else {
                f_angle = 0.0;
            }

            if f_angle > FANGLE_MIN {
                let val = t_group.charge * hydrogen_bond_energy(dist, dpka_max, [c1, c2], f_angle);
                new_dets.push(b_group.make_determinant(val));
            }
        }
        conf.groups[ti].det_backbone.extend(new_dets);
    }
}

fn set_ion_determinants(conf: &mut Conformation, params: &Parameters) {
    let ion_ids: Vec<usize> = conf
        .groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            if params.ions.contains_key(g.residue_type.as_str()) {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    if ion_ids.is_empty() {
        return;
    }
    let cut2_sq = params.coulomb_cutoff2 * params.coulomb_cutoff2;
    let titratable_ids: Vec<usize> = conf
        .groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| if g.titratable { Some(i) } else { None })
        .collect();

    for ti in titratable_ids {
        let mut added = Vec::new();
        let tg = &conf.groups[ti];
        for &ii in &ion_ids {
            let ig = &conf.groups[ii];
            let sq = squared_distance(tg.center, ig.center);
            if sq < cut2_sq {
                let w = calculate_pair_weight(params, tg.num_volume, ig.num_volume);
                let val = -ig.charge * coulomb_energy(sq.sqrt(), w, params);
                added.push(ig.make_determinant(val));
            }
        }
        conf.groups[ti].det_coulomb.extend(added);
    }
}

struct IterInteraction {
    g1: usize,
    g2: usize,
    hbond: f64,
    coulomb: f64,
    annihilation: [f64; 2],
}

fn set_sidechain_and_coulomb_determinants(conf: &mut Conformation, params: &Parameters) {
    let sc_ids: Vec<usize> = conf
        .groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            if !g.group_type.as_str().contains("BB") && !g.cysteine_bridge {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    if sc_ids.is_empty() {
        return;
    }

    let sc_centers: Vec<Vec3> = sc_ids.iter().map(|&i| conf.groups[i].center).collect();
    let cut2 = params.coulomb_cutoff2;
    let cut2_sq = cut2 * cut2;
    let flat_grid = FlatGrid::try_build(&sc_centers, cut2.max(1.0));
    let hash_grid = if flat_grid.is_none() {
        Some(SpatialGrid::build(&sc_centers, cut2.max(1.0)))
    } else {
        None
    };
    let mut candidates: Vec<u32> = Vec::with_capacity(64);
    let mut iter_interactions: Vec<IterInteraction> = Vec::new();

    for local_i in 0..sc_ids.len() {
        let gi = sc_ids[local_i];
        let p1 = conf.groups[gi].center;

        let stop_local_j = if conf.groups[gi].covalently_coupled.is_empty() {
            local_i
        } else {
            let mut min_j = local_i;
            for &cg in &conf.groups[gi].covalently_coupled {
                if let Some(pos) = sc_ids[..local_i].iter().position(|&id| id == cg) {
                    if pos < min_j {
                        min_j = pos;
                    }
                }
            }
            min_j
        };

        if let Some(fg) = &flat_grid {
            fg.query_cube(p1, 1, &mut candidates);
        } else if let Some(hg) = &hash_grid {
            hg.query_cube(p1, 1, &mut candidates);
        }
        candidates.retain(|&lj| (lj as usize) < stop_local_j);
        candidates.sort_unstable();

        for &local_j in &candidates {
            let gj = sc_ids[local_j as usize];
            let sq = squared_distance(p1, conf.groups[gj].center);
            if sq >= cut2_sq {
                continue;
            }
            let dist = sq.sqrt();
            if dist >= cut2 {
                continue;
            }
            let kind = params.interaction_kind(conf.groups[gi].type_id, conf.groups[gj].type_id);
            match kind {
                InteractionKind::Iterative => {
                    let hb = hydrogen_bond_interaction(conf, gi, gj, params);
                    let qq = electrostatic_interaction(&conf.groups[gi], &conf.groups[gj], dist, params);
                    let hb_v = hb.unwrap_or(0.0);
                    let qq_v = qq.unwrap_or(0.0);
                    if hb_v != 0.0 || qq_v != 0.0 {
                        iter_interactions.push(IterInteraction {
                            g1: gi,
                            g2: gj,
                            hbond: hb_v,
                            coulomb: qq_v,
                            annihilation: [0.0, 0.0],
                        });
                    }
                }
                InteractionKind::NonIterative => {
                    if let Some(hb) = hydrogen_bond_interaction(conf, gi, gj, params) {
                        if hb != 0.0 {
                            let q1 = conf.groups[gi].charge;
                            let q2 = conf.groups[gj].charge;
                            let (v1, v2) = if q1 == q2 {
                                if conf.groups[gi].model_pka < conf.groups[gj].model_pka {
                                    (-hb, hb)
                                } else {
                                    (hb, -hb)
                                }
                            } else {
                                (hb * q1, hb * q2)
                            };
                            let d1 = conf.groups[gj].make_determinant(v1);
                            let d2 = conf.groups[gi].make_determinant(v2);
                            conf.groups[gi].det_sidechain.push(d1);
                            conf.groups[gj].det_sidechain.push(d2);
                        }
                    }
                    if let Some(qq) =
                        electrostatic_interaction(&conf.groups[gi], &conf.groups[gj], dist, params)
                    {
                        if qq != 0.0 {
                            let q1 = conf.groups[gi].charge;
                            let q2 = conf.groups[gj].charge;
                            if q1 < 0.0 && q2 < 0.0 {
                                if conf.groups[gi].model_pka > conf.groups[gj].model_pka {
                                    let d = conf.groups[gj].make_determinant(qq);
                                    conf.groups[gi].det_coulomb.push(d);
                                } else {
                                    let d = conf.groups[gi].make_determinant(qq);
                                    conf.groups[gj].det_coulomb.push(d);
                                }
                            } else if q1 > 0.0 && q2 > 0.0 {
                                if conf.groups[gi].model_pka < conf.groups[gj].model_pka {
                                    let d = conf.groups[gj].make_determinant(-qq);
                                    conf.groups[gi].det_coulomb.push(d);
                                } else {
                                    let d = conf.groups[gi].make_determinant(-qq);
                                    conf.groups[gj].det_coulomb.push(d);
                                }
                            } else {
                                let d1 = conf.groups[gj].make_determinant(q1 * qq);
                                let d2 = conf.groups[gi].make_determinant(q2 * qq);
                                conf.groups[gi].det_coulomb.push(d1);
                                conf.groups[gj].det_coulomb.push(d2);
                            }
                        }
                    }
                }
                InteractionKind::None => {}
            }
        }
    }

    run_iterative_solver(conf, &mut iter_interactions, params);
}

struct IterGroup {
    group_id: usize,
    q: f64,
    excluded_sc: bool,
    pka_noniter: f64,
    pka_old: f64,
    pka_new: f64,
    det_sc: Vec<(usize, f64)>,
    det_qq: Vec<(usize, f64)>,
}

fn run_iterative_solver(
    conf: &mut Conformation,
    interactions: &mut [IterInteraction],
    params: &Parameters,
) {
    if interactions.is_empty() {
        return;
    }

    let mut group_to_iter: HashMap<usize, usize> = HashMap::new();
    let mut iters: Vec<IterGroup> = Vec::new();

    for inter in interactions.iter() {
        for &gid in &[inter.g1, inter.g2] {
            if let std::collections::hash_map::Entry::Vacant(e) = group_to_iter.entry(gid) {
                let g = &conf.groups[gid];
                let mut noniter = g.model_pka + g.energy_volume + g.energy_local;
                for d in &g.det_sidechain {
                    noniter += d.value;
                }
                for d in &g.det_backbone {
                    noniter += d.value;
                }
                for d in &g.det_coulomb {
                    noniter += d.value;
                }
                let id = iters.len();
                e.insert(id);
                iters.push(IterGroup {
                    group_id: gid,
                    q: g.charge,
                    excluded_sc: params
                        .exclude_sidechain_interactions
                        .contains(g.residue_type.as_str()),
                    pka_noniter: noniter,
                    pka_old: noniter,
                    pka_new: noniter,
                    det_sc: Vec::new(),
                    det_qq: Vec::new(),
                });
            }
        }
    }

    let mut pair_indices: Vec<(usize, usize)> = Vec::with_capacity(interactions.len());
    for inter in interactions.iter() {
        pair_indices.push((group_to_iter[&inter.g1], group_to_iter[&inter.g2]));
    }

    let mut converged = false;
    let mut iteration = 0;
    while !converged {
        iteration += 1;
        for it in &mut iters {
            it.det_sc.clear();
            it.det_qq.clear();
            it.pka_new = it.pka_noniter;
        }

        for (k, inter) in interactions.iter_mut().enumerate() {
            let (i1, i2) = pair_indices[k];
            let q1 = iters[i1].q;
            let q2 = iters[i2].q;
            let hb = inter.hbond;
            let qq = inter.coulomb;

            if q1 < 0.0 && q2 < 0.0 {
                let diff = qq + 2.0 * hb;
                let comp1 = iters[i1].pka_old + inter.annihilation[0] + diff;
                let comp2 = iters[i2].pka_old + inter.annihilation[1] + diff;
                inter.annihilation = [0.0, 0.0];
                if comp1 > comp2 {
                    iters[i1].det_sc.push((i2, hb));
                    iters[i2].det_sc.push((i1, -hb));
                    iters[i1].det_qq.push((i2, qq));
                    inter.annihilation[0] = -diff;
                } else {
                    iters[i2].det_sc.push((i1, hb));
                    iters[i1].det_sc.push((i2, -hb));
                    iters[i2].det_qq.push((i1, qq));
                    inter.annihilation[1] = -diff;
                }
            } else if q1 > 0.0 && q2 > 0.0 {
                let diff = -(qq + 2.0 * hb);
                let comp1 = iters[i1].pka_old + inter.annihilation[0] + diff;
                let comp2 = iters[i2].pka_old + inter.annihilation[1] + diff;
                inter.annihilation = [0.0, 0.0];
                if comp1 < comp2 {
                    iters[i1].det_sc.push((i2, -hb));
                    iters[i2].det_sc.push((i1, hb));
                    iters[i1].det_qq.push((i2, -qq));
                    inter.annihilation[0] = -diff;
                } else {
                    iters[i2].det_sc.push((i1, -hb));
                    iters[i1].det_sc.push((i2, hb));
                    iters[i2].det_qq.push((i1, -qq));
                    inter.annihilation[1] = -diff;
                }
            } else {
                let mut comp1 = iters[i1].pka_old + inter.annihilation[0] + q1 * qq;
                let mut comp2 = iters[i2].pka_old + inter.annihilation[1] + q2 * qq;
                if !iters[i1].excluded_sc {
                    comp1 += q1 * hb;
                }
                if !iters[i2].excluded_sc {
                    comp2 += q2 * hb;
                }
                let add_term = (q1 == -1.0 && comp1 < comp2) || (q1 == 1.0 && comp1 > comp2);
                inter.annihilation = [0.0, 0.0];
                if add_term {
                    if qq > UNK_MIN_VALUE {
                        inter.annihilation[0] += -q1 * qq;
                        iters[i1].det_qq.push((i2, q1 * qq));
                        inter.annihilation[1] += -q2 * qq;
                        iters[i2].det_qq.push((i1, q2 * qq));
                    }
                    if hb > UNK_MIN_VALUE {
                        if !iters[i1].excluded_sc {
                            inter.annihilation[0] += -q1 * hb;
                            iters[i1].det_sc.push((i2, q1 * hb));
                        }
                        if !iters[i2].excluded_sc {
                            inter.annihilation[1] += -q2 * hb;
                            iters[i2].det_sc.push((i1, q2 * hb));
                        }
                    }
                }
            }
        }

        converged = true;
        for it in &mut iters {
            for &(_, v) in &it.det_sc {
                it.pka_new += v;
            }
            for &(_, v) in &it.det_qq {
                it.pka_new += v;
            }
            if it.pka_new != it.pka_old {
                converged = false;
            }
            it.pka_old = it.pka_new;
        }
        if iteration == 10 {
            break;
        }
    }

    for it in &iters {
        let gid = it.group_id;
        for &(other_it, v) in &it.det_sc {
            if !(-UNK_MIN_VALUE..=UNK_MIN_VALUE).contains(&v) {
                let d = conf.groups[iters[other_it].group_id].make_determinant(v);
                conf.groups[gid].det_sidechain.push(d);
            }
        }
        for &(other_it, v) in &it.det_qq {
            if !(-UNK_MIN_VALUE..=UNK_MIN_VALUE).contains(&v) {
                let d = conf.groups[iters[other_it].group_id].make_determinant(v);
                conf.groups[gid].det_coulomb.push(d);
            }
        }
    }
}

fn apply_covalent_coupling_effects(
    conf: &mut Conformation,
    params: &Parameters,
) -> HashSet<TinyStr<16>> {
    let mut penalised = HashSet::new();
    let systems = conf.get_coupled_systems(true);
    for sys in systems {
        if sys.is_empty() {
            continue;
        }
        if params.shared_determinants {
            for kind in 0..3 {
                let mut max_dets: Vec<Determinant> = Vec::new();
                for &gid in &sys {
                    let list = match kind {
                        0 => &conf.groups[gid].det_sidechain,
                        1 => &conf.groups[gid].det_backbone,
                        _ => &conf.groups[gid].det_coulomb,
                    };
                    for d in list {
                        if let Some(ex) = max_dets.iter_mut().find(|x| x.same_group(d)) {
                            if d.value.abs() > ex.value.abs() {
                                ex.value = d.value;
                            }
                        } else {
                            max_dets.push(d.clone());
                        }
                    }
                }
                for d in &max_dets {
                    for &gid in &sys {
                        conf.groups[gid].set_determinant(d.clone(), kind);
                    }
                }
            }
        }

        let first_gid = *sys
            .iter()
            .max_by(|&&a, &&b| conf.groups[a].pka_value.total_cmp(&conf.groups[b].pka_value))
            .unwrap();
        if conf.groups[first_gid].charge < 0.0 {
            let min_gid = *sys
                .iter()
                .min_by(|&&a, &&b| conf.groups[a].pka_value.total_cmp(&conf.groups[b].pka_value))
                .unwrap();
            let min_label = conf.groups[min_gid].label;
            conf.groups[first_gid].coupled_titrating_label = Some(min_label);
            penalised.insert(conf.groups[first_gid].label);
        } else {
            let first_label = conf.groups[first_gid].label;
            for &gid in &sys {
                if gid == first_gid {
                    continue;
                }
                conf.groups[gid].coupled_titrating_label = Some(first_label);
                penalised.insert(conf.groups[gid].label);
            }
        }
    }
    penalised
}

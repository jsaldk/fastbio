use std::collections::HashMap;

use crate::group::{Conformation, Determinant, TinyStr};
use crate::params::Parameters;

#[inline]
fn get_interaction(conf: &Conformation, g1: usize, g2: usize) -> f64 {
    let target = &conf.groups[g2];
    let mut sum = 0.0;
    for d in &conf.groups[g1].det_sidechain {
        if d.matches_group(target) {
            sum += d.value;
        }
    }
    for d in &conf.groups[g1].det_coulomb {
        if d.matches_group(target) {
            sum += d.value;
        }
    }
    sum
}

fn transfer_determinants(
    d1: &mut Vec<Determinant>,
    d2: &mut Vec<Determinant>,
    label1: TinyStr<16>,
    label2: TinyStr<16>,
) {
    let mut from1to2 = Vec::new();
    let mut from2to1 = Vec::new();

    let mut i = 0;
    while i < d1.len() {
        if d1[i].label == label2 {
            let mut det = d1.remove(i);
            det.label = label1;
            from1to2.push(det);
        } else {
            i += 1;
        }
    }
    let mut j = 0;
    while j < d2.len() {
        if d2[j].label == label1 {
            let mut det = d2.remove(j);
            det.label = label2;
            from2to1.push(det);
        } else {
            j += 1;
        }
    }
    d2.extend(from1to2);
    d1.extend(from2to1);
}

pub fn swap_interactions(conf: &mut Conformation, g1: usize, g2: usize) {
    if g1 == g2 {
        return;
    }
    let label1 = conf.groups[g1].label;
    let label2 = conf.groups[g2].label;

    let (lo, hi, l_lo, l_hi) = if g1 < g2 {
        (g1, g2, label1, label2)
    } else {
        (g2, g1, label2, label1)
    };
    let (left, right) = conf.groups.split_at_mut(hi);
    let grp_lo = &mut left[lo];
    let grp_hi = &mut right[0];

    transfer_determinants(&mut grp_lo.det_coulomb, &mut grp_hi.det_coulomb, l_lo, l_hi);
    transfer_determinants(&mut grp_lo.det_sidechain, &mut grp_hi.det_sidechain, l_lo, l_hi);
    grp_lo.calculate_total_pka();
    grp_hi.calculate_total_pka();
}

fn is_coupled_pair(conf: &mut Conformation, g1: usize, g2: usize, params: &Parameters) -> bool {
    let ie = get_interaction(conf, g1, g2).max(get_interaction(conf, g2, g1));
    if ie <= params.min_interaction_energy {
        return false;
    }
    let ipka1 = match conf.groups[g1].intrinsic_pka {
        Some(v) => v,
        None => conf.groups[g1].calculate_intrinsic_pka(),
    };
    let ipka2 = match conf.groups[g2].intrinsic_pka {
        Some(v) => v,
        None => conf.groups[g2].calculate_intrinsic_pka(),
    };

    let default_pka1 = conf.groups[g1].pka_value;
    let default_pka2 = conf.groups[g2].pka_value;
    if default_pka1.max(default_pka2) < params.min_pka
        || default_pka1.min(default_pka2) > params.max_pka
    {
        return false;
    }

    let use_ph = if params.ph_mode == "variable" {
        default_pka1.min(default_pka2)
    } else {
        params.ph_mode.parse::<f64>().unwrap_or(7.0)
    };

    let e_def = conf.groups[g1].calculate_folding_energy(use_ph, &params.reference)
        + conf.groups[g2].calculate_folding_energy(use_ph, &params.reference);

    swap_interactions(conf, g1, g2);
    let swapped_pka1 = conf.groups[g1].pka_value;
    let swapped_pka2 = conf.groups[g2].pka_value;
    let e_swap = conf.groups[g1].calculate_folding_energy(use_ph, &params.reference)
        + conf.groups[g2].calculate_folding_energy(use_ph, &params.reference);

    swap_interactions(conf, g1, g2);

    let df = (e_def - e_swap).abs();
    if df > params.max_free_energy_diff {
        return false;
    }
    let shift1 = (swapped_pka1 - default_pka1).abs();
    let shift2 = (swapped_pka2 - default_pka2).abs();
    if shift1.max(shift2) < params.min_swap_pka_shift {
        return false;
    }
    let dipka = (ipka1 - ipka2).abs();
    if dipka > params.max_intrinsic_pka_diff {
        return false;
    }

    let f_e = 1.0 - (df / params.max_free_energy_diff).powi(2);
    let f_p = 1.0 - (dipka / params.max_intrinsic_pka_diff).powi(2);
    let ie_abs = ie.abs();
    let f_i = if ie_abs >= params.min_interaction_energy {
        (ie_abs - params.min_interaction_energy) / (1.0 + ie_abs - params.min_interaction_energy)
    } else {
        0.0
    };
    (f_e * f_p * f_i) > 0.0
}

pub fn identify_non_covalently_coupled_groups(
    conf: &mut Conformation,
    params: &Parameters,
    display_coupled: bool,
) {
    if !conf.non_covalently_coupled_groups {
        // Index titratable groups by (label, res_num_if_het) so we only inspect
        // pairs that actually share a sidechain or Coulombic determinant.
        let mut label_to_gids: HashMap<TinyStr<16>, Vec<usize>> = HashMap::new();
        for (gid, g) in conf.groups.iter().enumerate() {
            if g.titratable {
                label_to_gids.entry(g.label).or_default().push(gid);
            }
        }

        let mut candidate_pairs: Vec<(usize, usize)> = Vec::new();
        for (gid, g) in conf.groups.iter().enumerate() {
            if !g.titratable {
                continue;
            }
            for d in g.det_sidechain.iter().chain(g.det_coulomb.iter()) {
                if let Some(targets) = label_to_gids.get(&d.label) {
                    for &t_gid in targets {
                        if t_gid != gid && d.matches_group(&conf.groups[t_gid]) {
                            let pair = if gid > t_gid { (gid, t_gid) } else { (t_gid, gid) };
                            candidate_pairs.push(pair);
                        }
                    }
                }
            }
        }
        candidate_pairs.sort_unstable();
        candidate_pairs.dedup();

        for (g1, g2) in candidate_pairs {
            if conf.groups[g2].non_covalently_coupled.contains(&g1) {
                continue;
            }
            if is_coupled_pair(conf, g1, g2, params) {
                if !conf.groups[g1].non_covalently_coupled.contains(&g2) {
                    conf.groups[g1].non_covalently_coupled.push(g2);
                }
                if !conf.groups[g2].non_covalently_coupled.contains(&g1) {
                    conf.groups[g2].non_covalently_coupled.push(g1);
                }
            }
        }
    }

    if conf
        .groups
        .iter()
        .any(|g| g.titratable && !g.non_covalently_coupled.is_empty())
    {
        conf.non_covalently_coupled_groups = true;
    }

    if display_coupled {
        let systems = conf.get_coupled_systems(false);
        for sys in systems {
            let mut interactions: Vec<(usize, usize)> = Vec::new();
            for a in 0..sys.len() {
                for b in (a + 1)..sys.len() {
                    interactions.push((sys[a], sys[b]));
                }
            }
            let combos = generate_combinations(&interactions);
            for combo in combos {
                for (a, b) in combo {
                    swap_interactions(conf, a, b);
                }
            }
        }
    }
}

fn generate_combinations<T: Copy>(items: &[T]) -> Vec<Vec<T>> {
    let mut res: Vec<Vec<T>> = vec![Vec::new()];
    for &item in items {
        let mut next = Vec::with_capacity(res.len() * 2);
        for c in &res {
            let mut with = c.clone();
            with.push(item);
            next.push(with);
            next.push(c.clone());
        }
        res = next;
    }
    res.retain(|c| !c.is_empty());
    res
}

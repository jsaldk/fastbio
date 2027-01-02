use std::collections::HashMap;

use crate::group::{AtomKey, Conformation, Group, TinyStr};

const UNK_PKA_SCALING: f64 = -1.36;

pub fn average_of_conformations(conformations: &[Conformation]) -> Conformation {
    let n_conf = conformations.len() as f64;
    let mut avr = Conformation::new("average".to_string());
    if conformations.is_empty() {
        return avr;
    }
    let base = &conformations[0];

    // Fast O(1) lookup per conformation when there are multiple conformations.
    let lookup_maps: Vec<HashMap<(AtomKey, TinyStr<4>), usize>> = if conformations.len() > 1 {
        conformations[1..]
            .iter()
            .map(|c| {
                c.groups
                    .iter()
                    .enumerate()
                    .map(|(i, g)| ((g.atom_key, g.group_type), i))
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };

    for group in &base.groups {
        if !group.use_in_calculations() {
            continue;
        }
        let mut ag = group.clone_for_average();
        // Add base conformation directly.
        ag.pka_value += group.pka_value;
        ag.num_volume += group.num_volume;
        ag.energy_volume += group.energy_volume;
        ag.num_local += group.num_local;
        ag.energy_local += group.energy_local;
        ag.buried += group.buried;
        for d in &group.det_sidechain {
            ag.add_determinant(d.clone(), 0);
        }
        for d in &group.det_backbone {
            ag.add_determinant(d.clone(), 1);
        }
        for d in &group.det_coulomb {
            ag.add_determinant(d.clone(), 2);
        }

        let key = (group.atom_key, group.group_type);
        for (ci, conf) in conformations[1..].iter().enumerate() {
            if let Some(&gi) = lookup_maps[ci].get(&key) {
                let found = &conf.groups[gi];
                ag.pka_value += found.pka_value;
                ag.num_volume += found.num_volume;
                ag.energy_volume += found.energy_volume;
                ag.num_local += found.num_local;
                ag.energy_local += found.energy_local;
                ag.buried += found.buried;
                for d in &found.det_sidechain {
                    ag.add_determinant(d.clone(), 0);
                }
                for d in &found.det_backbone {
                    ag.add_determinant(d.clone(), 1);
                }
                for d in &found.det_coulomb {
                    ag.add_determinant(d.clone(), 2);
                }
            }
        }

        if conformations.len() > 1 {
            ag.pka_value /= n_conf;
            ag.num_volume /= n_conf;
            ag.energy_volume /= n_conf;
            ag.num_local /= n_conf;
            ag.energy_local /= n_conf;
            ag.buried /= n_conf;
            for d in &mut ag.det_sidechain {
                d.value /= n_conf;
            }
            for d in &mut ag.det_backbone {
                d.value /= n_conf;
            }
            for d in &mut ag.det_coulomb {
                d.value /= n_conf;
            }
        }
        avr.groups.push(ag);
    }

    avr.non_covalently_coupled_groups = conformations
        .iter()
        .any(|c| c.non_covalently_coupled_groups);
    avr.chains = base.chains.clone();
    avr
}

pub fn make_grid(min: f64, max: f64, step: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut x = min;
    while x <= max {
        out.push(x);
        x += step;
    }
    out
}

pub fn calculate_charge(groups: &[Group], ph: f64) -> (f64, f64) {
    let mut unfolded = 0.0;
    let mut folded = 0.0;
    for g in groups {
        if g.titratable {
            unfolded += g.calculate_charge(ph, true);
            folded += g.calculate_charge(ph, false);
        }
    }
    (unfolded, folded)
}

pub struct FoldingProfile {
    pub profile: Vec<(f64, f64)>,
    pub opt: (Option<f64>, f64),
    pub range_80pct: (Option<f64>, Option<f64>),
    pub stability_range: (Option<f64>, Option<f64>),
}

/// Precomputed per-group constants so folding energy over 141 pH points uses
/// 2*G + 141 `powf` calls instead of 282*G `powf` calls.
pub fn get_folding_profile(
    conf: &Conformation,
    reference: &str,
    grid: [f64; 3],
) -> FoldingProfile {
    let mut ddg_neutral_sum = 0.0;
    let mut k_pro: Vec<f64> = Vec::with_capacity(conf.groups.len());
    let mut k_mod: Vec<f64> = Vec::with_capacity(conf.groups.len());

    let is_neutral = reference == "neutral";
    for g in &conf.groups {
        if !g.titratable {
            continue;
        }
        if is_neutral && g.charge > 0.0 {
            let mut pka_prime = g.pka_value;
            for d in &g.det_coulomb {
                if d.value > 0.0 {
                    pka_prime -= d.value;
                }
            }
            ddg_neutral_sum += UNK_PKA_SCALING * (pka_prime - g.model_pka);
        }
        k_pro.push(10.0_f64.powf(-g.pka_value));
        k_mod.push(10.0_f64.powf(-g.model_pka));
    }

    let phs = make_grid(grid[0], grid[1], grid[2]);
    let mut profile = Vec::with_capacity(phs.len());
    let inv_ln10 = std::f64::consts::LOG10_E;
    let n_k = k_pro.len();
    for ph in phs {
        let p10 = 10.0_f64.powf(ph);
        let mut ddg_low = 0.0;
        let mut prod = 1.0_f64;
        for i in 0..n_k {
            let ratio = (1.0 + p10 * k_pro[i]) / (1.0 + p10 * k_mod[i]);
            prod *= ratio;
            if prod > 1e100 || prod < 1e-100 {
                ddg_low += prod.ln();
                prod = 1.0;
            }
        }
        if prod != 1.0 {
            ddg_low += prod.ln();
        }
        let ddg = ddg_neutral_sum + UNK_PKA_SCALING * inv_ln10 * ddg_low;
        profile.push((ph, ddg));
    }

    let mut opt: (Option<f64>, f64) = (None, 1e6);
    for &(ph, ddg) in &profile {
        if ddg < opt.1 {
            opt = (Some(ph), ddg);
        }
    }
    let mut range_80pct = (None, None);
    let mut min80 = f64::INFINITY;
    let mut max80 = f64::NEG_INFINITY;
    let mut any80 = false;
    for &(ph, ddg) in &profile {
        if ddg < 0.8 * opt.1 {
            any80 = true;
            if ph < min80 { min80 = ph; }
            if ph > max80 { max80 = ph; }
        }
    }
    if any80 {
        range_80pct = (Some(min80), Some(max80));
    }
    let mut stability_range = (None, None);
    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;
    let mut any_s = false;
    for &(ph, ddg) in &profile {
        if ddg < 0.0 {
            any_s = true;
            if ph < min_s { min_s = ph; }
            if ph > max_s { max_s = ph; }
        }
    }
    if any_s {
        stability_range = (Some(min_s), Some(max_s));
    }
    FoldingProfile {
        profile,
        opt,
        range_80pct,
        stability_range,
    }
}

/// Compute both charge profile and pI from one shared `10^(q * pKa)` precomputation.
pub fn get_charge_profile_and_pi(
    conf: &Conformation,
    grid: [f64; 3],
) -> (Vec<(f64, f64, f64)>, (f64, f64)) {
    const PRECISION: f64 = 1e-4;
    let mut q_vals: Vec<f64> = Vec::with_capacity(conf.groups.len());
    let mut k_mod: Vec<f64> = Vec::with_capacity(conf.groups.len());
    let mut k_pro: Vec<f64> = Vec::with_capacity(conf.groups.len());
    let mut is_pos: Vec<bool> = Vec::with_capacity(conf.groups.len());
    let mut all_unit_q = true;

    for g in &conf.groups {
        if !g.titratable {
            continue;
        }
        if g.charge.abs() != 1.0 {
            all_unit_q = false;
        }
        q_vals.push(g.charge);
        k_mod.push(10.0_f64.powf(g.charge * g.model_pka));
        k_pro.push(10.0_f64.powf(g.charge * g.pka_value));
        is_pos.push(g.charge > 0.0);
    }

    let phs = make_grid(grid[0], grid[1], grid[2]);
    let mut out = Vec::with_capacity(phs.len());
    for ph in phs {
        let p_pos = 10.0_f64.powf(-ph);
        let p_neg = 10.0_f64.powf(ph);
        let mut unfolded = 0.0;
        let mut folded = 0.0;
        if all_unit_q {
            for i in 0..q_vals.len() {
                let q = q_vals[i];
                let f = if is_pos[i] { p_pos } else { p_neg };
                let rm = k_mod[i] * f;
                let rp = k_pro[i] * f;
                unfolded += q * (rm / (1.0 + rm));
                folded += q * (rp / (1.0 + rp));
            }
        } else {
            for i in 0..q_vals.len() {
                let q = q_vals[i];
                let f = if is_pos[i] { p_pos } else { p_neg };
                let f_eff = if q.abs() == 1.0 { f } else { 10.0_f64.powf(-q * ph) };
                let rm = k_mod[i] * f_eff;
                let rp = k_pro[i] * f_eff;
                unfolded += q * (rm / (1.0 + rm));
                folded += q * (rp / (1.0 + rp));
            }
        }
        out.push((ph, unfolded, folded));
    }

    let bisect = |ks: &[f64]| -> f64 {
        let mut min_v = 0.0_f64;
        let mut max_v = 14.0_f64;
        let mut ph = 7.0_f64;
        while max_v - min_v > PRECISION {
            let p_pos = 10.0_f64.powf(-ph);
            let p_neg = 10.0_f64.powf(ph);
            let mut q_sum = 0.0;
            if all_unit_q {
                for i in 0..q_vals.len() {
                    let q = q_vals[i];
                    let f = if is_pos[i] { p_pos } else { p_neg };
                    let r = ks[i] * f;
                    q_sum += q * (r / (1.0 + r));
                }
            } else {
                for i in 0..q_vals.len() {
                    let q = q_vals[i];
                    let f = if is_pos[i] { p_pos } else { p_neg };
                    let f_eff = if q.abs() == 1.0 {
                        f
                    } else {
                        10.0_f64.powf(-q * ph)
                    };
                    let r = ks[i] * f_eff;
                    q_sum += q * (r / (1.0 + r));
                }
            }
            if q_sum > 0.0 {
                min_v = ph;
            } else {
                max_v = ph;
            }
            ph = (min_v + max_v) * 0.5;
        }
        ph
    };
    let pi = (bisect(&k_pro), bisect(&k_mod));
    (out, pi)
}

/// Precomputed `10^(q * pKa)` charge profile: eliminates 99.5% of `powf` calls.
pub fn get_charge_profile(conf: &Conformation, grid: [f64; 3]) -> Vec<(f64, f64, f64)> {
    get_charge_profile_and_pi(conf, grid).0
}

pub fn get_pi(conf: &Conformation) -> (f64, f64) {
    const PRECISION: f64 = 1e-4;
    let n = conf.groups.len();
    let mut q_vals: Vec<f64> = Vec::with_capacity(n);
    let mut k_mod: Vec<f64> = Vec::with_capacity(n);
    let mut k_pro: Vec<f64> = Vec::with_capacity(n);
    let mut is_pos: Vec<bool> = Vec::with_capacity(n);

    for g in &conf.groups {
        if !g.titratable {
            continue;
        }
        q_vals.push(g.charge);
        k_mod.push(10.0_f64.powf(g.charge * g.model_pka));
        k_pro.push(10.0_f64.powf(g.charge * g.pka_value));
        is_pos.push(g.charge > 0.0);
    }

    let bisect = |ks: &[f64]| -> f64 {
        let mut min_v = 0.0_f64;
        let mut max_v = 14.0_f64;
        let mut ph = 7.0_f64;
        while max_v - min_v > PRECISION {
            let p_pos = 10.0_f64.powf(-ph);
            let p_neg = 10.0_f64.powf(ph);
            let mut q_sum = 0.0;
            for i in 0..q_vals.len() {
                let q = q_vals[i];
                let f = if is_pos[i] { p_pos } else { p_neg };
                let f_eff = if q.abs() == 1.0 {
                    f
                } else {
                    10.0_f64.powf(-q * ph)
                };
                let r = ks[i] * f_eff;
                q_sum += q * (r / (1.0 + r));
            }
            if q_sum > 0.0 {
                min_v = ph;
            } else {
                max_v = ph;
            }
            ph = (min_v + max_v) * 0.5;
        }
        ph
    };
    (bisect(&k_pro), bisect(&k_mod))
}

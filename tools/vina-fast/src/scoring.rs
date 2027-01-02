use crate::atom::XsType;

/// Exact Trott & Olson (2010) AutoDock Vina empirical scoring weights.
/// Reference: J. Comput. Chem. 31(2), 455–461 (2010), Table 2.
pub const W_GAUSS1: f64 = -0.035579;
pub const W_GAUSS2: f64 = -0.005156;
pub const W_REPULSION: f64 = 0.840245;
pub const W_HYDROPHOBIC: f64 = -0.035069;
pub const W_HYDROGEN: f64 = -0.587439;
pub const W_ROT: f64 = 0.05846;

/// Interaction cutoff radius in Angstroms.
pub const VINA_CUTOFF: f64 = 8.0;
pub const VINA_CUTOFF_SQ: f64 = VINA_CUTOFF * VINA_CUTOFF;

/// Precomputed pair-type interaction flags.
#[derive(Debug, Clone, Copy, Default)]
pub struct PairTerms {
    pub gauss1: f64,
    pub gauss2: f64,
    pub repulsion: f64,
    pub hydrophobic: f64,
    pub hydrogen: f64,
}

impl PairTerms {
    #[inline]
    pub fn weighted_energy(&self) -> f64 {
        W_GAUSS1 * self.gauss1
            + W_GAUSS2 * self.gauss2
            + W_REPULSION * self.repulsion
            + W_HYDROPHOBIC * self.hydrophobic
            + W_HYDROGEN * self.hydrogen
    }

    #[inline]
    pub fn add_assign(&mut self, other: &PairTerms) {
        self.gauss1 += other.gauss1;
        self.gauss2 += other.gauss2;
        self.repulsion += other.repulsion;
        self.hydrophobic += other.hydrophobic;
        self.hydrogen += other.hydrogen;
    }
}

/// Complete scoring breakdown for a receptor-ligand pose.
#[derive(Debug, Clone, Copy, Default)]
pub struct ScoreBreakdown {
    pub inter: f64,
    pub intra: f64,
    pub total_raw: f64,
    pub affinity: f64,
    pub num_rot: usize,
    pub terms: PairTerms,
}

#[inline]
pub fn is_hbond_pair(a: XsType, b: XsType) -> bool {
    (a.is_hbond_donor() && b.is_hbond_acceptor()) || (a.is_hbond_acceptor() && b.is_hbond_donor())
}

#[inline]
pub fn is_hydrophobic_pair(a: XsType, b: XsType) -> bool {
    a.is_hydrophobic() && b.is_hydrophobic()
}

/// Compute raw unweighted Vina interaction terms for a surface distance `d = r - R_i - R_j`.
#[inline]
pub fn vina_terms(d: f64, hydrophobic: bool, hbond: bool) -> PairTerms {
    let g1_arg = d * 2.0; // d / 0.5
    let gauss1 = (-g1_arg * g1_arg).exp();

    let g2_arg = (d - 3.0) * 0.5; // (d - 3.0) / 2.0
    let gauss2 = (-g2_arg * g2_arg).exp();

    let repulsion = if d < 0.0 { d * d } else { 0.0 };

    let hyd = if hydrophobic {
        if d < 0.5 {
            1.0
        } else if d < 1.5 {
            1.5 - d
        } else {
            0.0
        }
    } else {
        0.0
    };

    let hb = if hbond {
        if d < -0.7 {
            1.0
        } else if d < 0.0 {
            -d / 0.7
        } else {
            0.0
        }
    } else {
        0.0
    };

    PairTerms {
        gauss1,
        gauss2,
        repulsion,
        hydrophobic: hyd,
        hydrogen: hb,
    }
}

/// Compute weighted Vina pair energy and derivative `dE/dd` for surface distance `d`.
#[inline]
pub fn vina_pair_energy_and_deriv(d: f64, hydrophobic: bool, hbond: bool) -> (f64, f64) {
    // gauss1(d) = exp(-(d / 0.5)^2) = exp(-4 d^2)
    // d/dd gauss1(d) = -8 d gauss1(d)
    let g1_arg = d * 2.0;
    let g1 = (-g1_arg * g1_arg).exp();
    let dg1 = -8.0 * d * g1;

    // gauss2(d) = exp(-((d - 3.0) / 2.0)^2)
    // d/dd gauss2(d) = -0.5 * (d - 3.0) * gauss2(d)
    let g2_dm3 = d - 3.0;
    let g2_arg = g2_dm3 * 0.5;
    let g2 = (-g2_arg * g2_arg).exp();
    let dg2 = -0.5 * g2_dm3 * g2;

    // repulsion(d) = d^2 for d < 0 else 0
    // d/dd repulsion(d) = 2 d for d < 0 else 0
    let (rep, drep) = if d < 0.0 { (d * d, 2.0 * d) } else { (0.0, 0.0) };

    // hydrophobic(d): 1 for d < 0.5; 1.5 - d for 0.5 <= d < 1.5; 0 else
    let (hyd, dhyd) = if hydrophobic {
        if d < 0.5 {
            (1.0, 0.0)
        } else if d < 1.5 {
            (1.5 - d, -1.0)
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    // hydrogen(d): 1 for d < -0.7; -d / 0.7 for -0.7 <= d < 0; 0 else
    let (hb, dhb) = if hbond {
        if d < -0.7 {
            (1.0, 0.0)
        } else if d < 0.0 {
            (-d / 0.7, -1.0 / 0.7)
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    let e = W_GAUSS1 * g1
        + W_GAUSS2 * g2
        + W_REPULSION * rep
        + W_HYDROPHOBIC * hyd
        + W_HYDROGEN * hb;
    let de = W_GAUSS1 * dg1
        + W_GAUSS2 * dg2
        + W_REPULSION * drep
        + W_HYDROPHOBIC * dhyd
        + W_HYDROGEN * dhb;
    (e, de)
}

/// Apply the Trott & Olson (2010) rotatable-bond penalty: `E / (1 + w_rot * n_rot)`.
#[inline]
pub fn apply_rot_penalty(energy: f64, num_rot: usize) -> f64 {
    energy / (1.0 + W_ROT * num_rot as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_reference_terms_and_weights() {
        // Test at d = 0.0, hydrophobic + hbond
        let t0 = vina_terms(0.0, true, true);
        assert!((t0.gauss1 - 1.0).abs() < 1e-12);
        let expected_g2 = (-2.25_f64).exp(); // (-3/2)^2 = 2.25
        assert!((t0.gauss2 - expected_g2).abs() < 1e-12);
        assert_eq!(t0.repulsion, 0.0);
        assert_eq!(t0.hydrophobic, 1.0);
        assert_eq!(t0.hydrogen, 0.0);

        // Test at d = -0.35 (midpoint of hbond ramp), hbond only
        let tm = vina_terms(-0.35, false, true);
        assert!((tm.repulsion - 0.1225).abs() < 1e-12);
        assert!((tm.hydrogen - 0.5).abs() < 1e-12);

        // Test at d = 1.0 (midpoint of hydrophobic ramp)
        let t1 = vina_terms(1.0, true, false);
        assert!((t1.hydrophobic - 0.5).abs() < 1e-12);
        assert_eq!(t1.hydrogen, 0.0);

        // Test rot penalty
        assert!((apply_rot_penalty(-10.0, 0) - (-10.0)).abs() < 1e-12);
        let expected_rot = -10.0 / (1.0 + 0.05846 * 5.0);
        assert!((apply_rot_penalty(-10.0, 5) - expected_rot).abs() < 1e-12);
    }

    #[test]
    fn finite_difference_gradient_matches_analytical() {
        let eps = 1e-6;
        for &d in &[-1.2, -0.5, -0.2, 0.1, 0.8, 1.2, 2.5, 4.0] {
            let (e0, de) = vina_pair_energy_and_deriv(d, true, true);
            let (ep, _) = vina_pair_energy_and_deriv(d + eps, true, true);
            let (em, _) = vina_pair_energy_and_deriv(d - eps, true, true);
            let fd = (ep - em) / (2.0 * eps);
            assert!(
                (de - fd).abs() < 1e-6,
                "mismatch at d={d}: analytical={de} fd={fd} (e0={e0})"
            );
        }
    }
}

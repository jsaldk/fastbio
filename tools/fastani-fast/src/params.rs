// Pure-Rust MashMap / FastANI statistical parameter computation (zero GSL).

const MIN_IDENTITY_TARGET: f64 = 0.80;
const P_VALUE_MAX: f64 = 1e-3;
const REFERENCE_GENOME_SIZE_ASSUMED: f64 = 5_000_000.0;

/// Lanczos approximation to ln(Gamma(z)) for z > 0.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn ln_choose(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }
    ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
}

/// Binomial upper-tail probability P(X >= x) for X ~ Binomial(n, p).
pub fn binom_sf(x: usize, n: usize, p: f64) -> f64 {
    if x == 0 {
        return 1.0;
    }
    if x > n || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let ln_p = p.ln();
    let ln_q = (1.0 - p).ln();
    let mut sum = 0.0;
    let mut prev_term = 0.0;
    for i in x..=n {
        let log_term = ln_choose(n, i) + (i as f64) * ln_p + ((n - i) as f64) * ln_q;
        let term = log_term.exp();
        sum += term;
        if i > x && term < prev_term && term <= sum * 1e-15 {
            break;
        }
        prev_term = term;
    }
    sum.clamp(0.0, 1.0)
}

/// Random k-mer Jaccard probability between two random sequences of length `frag_len`.
pub fn random_jaccard(k: u32, frag_len: u32) -> f64 {
    let space = 4.0_f64.powi(k as i32);
    let px = -((-1.0 / space).ln_1p() * (frag_len as f64)).exp_m1();
    let px = px.clamp(0.0, 1.0);
    px / (2.0 - px)
}

/// Compute MashMap / FastANI winnowing window size `w` from `(k, frag_len)`.
/// Matches FastANI v1.33 defaults (e.g., k=16, fragLen=3000 -> w=24).
pub fn compute_window_size(k: u32, frag_len: u32) -> u32 {
    let j_min = 1.0 / (2.0 * ((k as f64) * (1.0 - MIN_IDENTITY_TARGET)).exp() - 1.0);
    let r = random_jaccard(k, frag_len);
    let p_target = P_VALUE_MAX / REFERENCE_GENOME_SIZE_ASSUMED;

    let mut chosen_s: u32 = 125;
    let mut s: u32 = 5;
    while s <= frag_len {
        let x = ((s as f64) * j_min + 0.5).floor() as usize;
        if x >= 1 && binom_sf(x, s as usize, r) <= p_target {
            chosen_s = s;
            break;
        }
        s += 5;
    }
    (frag_len / chosen_s).max(1)
}

/// Compute minimum shared minimizer hits for L1/L2 acceptance of a query fragment
/// with sketch size `sketch_size`.
pub fn compute_min_hits(sketch_size: usize, k: u32, frag_len: u32) -> usize {
    if sketch_size < 2 {
        return usize::MAX;
    }
    let j_target = 1.0 / (2.0 * ((k as f64) * (1.0 - MIN_IDENTITY_TARGET)).exp() - 1.0);
    // MashMap / FastANI lower-bound threshold: J_hat >= 0.4 * J_target(80%)
    let min_from_id = (0.4 * (sketch_size as f64) * j_target).ceil() as usize;

    let r = random_jaccard(k, frag_len);
    const P_FRAG_MAX: f64 = 1e-6;
    let mut min_from_pval = 2usize;
    while min_from_pval < sketch_size && binom_sf(min_from_pval, sketch_size, r) > P_FRAG_MAX {
        min_from_pval += 1;
    }
    min_from_id.max(min_from_pval).max(2)
}

/// Exact Mash / FastANI Jaccard-to-ANI conversion:
/// ANI = 100 * (1 + (1 / k) * ln(2 * J / (1 + J))).
#[inline]
pub fn jaccard_to_ani(j: f64, k: u32) -> f64 {
    if j <= 0.0 {
        return 0.0;
    }
    if j >= 1.0 {
        return 100.0;
    }
    let ani = 100.0 * (1.0 + (1.0 / (k as f64)) * ((2.0 * j) / (1.0 + j)).ln());
    ani.clamp(0.0, 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_size_matches_fastani_defaults() {
        assert_eq!(compute_window_size(16, 3000), 24);
        assert_eq!(compute_window_size(16, 5000), 40);
        assert_eq!(compute_window_size(15, 3000), 30);
        assert_eq!(compute_window_size(14, 3000), 37);
        assert_eq!(compute_window_size(12, 3000), 40);
    }

    #[test]
    fn min_hits_k16_fl3000() {
        assert_eq!(compute_min_hits(240, 16, 3000), 2);
    }

    #[test]
    fn jaccard_ani_bounds() {
        assert!((jaccard_to_ani(1.0, 16) - 100.0).abs() < 1e-12);
        assert!((jaccard_to_ani(0.0, 16) - 0.0).abs() < 1e-12);
        // J = 1 / (2 * e^(16*0.05) - 1) => ANI = 95.0
        let j95 = 1.0 / (2.0 * (16.0 * 0.05_f64).exp() - 1.0);
        assert!((jaccard_to_ani(j95, 16) - 95.0).abs() < 1e-9);
    }
}

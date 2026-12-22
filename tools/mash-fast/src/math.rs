//! Exact Mash v2.1 distance, p-value, containment identity, and error bounds math.

/// Compute Mash mutation distance from Jaccard index `j = common / denom`.
/// Exact Mash v2.1 formula:
///   common == 0       -> 1.0
///   common == denom   -> 0.0
///   otherwise         -> (-ln(2*j / (1 + j)) / k).min(1.0)
#[inline]
pub fn mash_distance(common: u32, denom: u32, k: u32) -> f64 {
    if denom == 0 || common == 0 {
        return 1.0;
    }
    if common == denom {
        return 0.0;
    }
    let j = (common as f64) / (denom as f64);
    let d = -(2.0 * j / (1.0 + j)).ln() / (k as f64);
    if d > 1.0 {
        1.0
    } else if d < 0.0 {
        0.0
    } else {
        d
    }
}

/// Compute Mash screen identity from containment `c = shared / total`.
/// Exact Mash v2.1 formula: `c^(1/k)`.
#[inline]
pub fn mash_screen_identity(shared: u32, total: u32, k: u32) -> f64 {
    if total == 0 || shared == 0 {
        return 0.0;
    }
    if shared == total {
        return 1.0;
    }
    let c = (shared as f64) / (total as f64);
    c.powf(1.0 / (k as f64))
}

/// Natural log of Gamma(x) via Lanczos approximation (accurate to ~1e-15).
#[inline]
pub fn lgamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if x < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - lgamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Exact binomial upper tail P(X >= x) for X ~ Binomial(n, r).
/// Uses direct log-space summation from `x` upward (or `1 - lower` when `x < n*r`),
/// matching GSL `gsl_cdf_binomial_Q(x - 1, r, n)` used by Mash v2.1 to ~1e-13.
pub fn binomial_upper_tail(x: u32, n: u32, r: f64) -> f64 {
    if x == 0 {
        return 1.0;
    }
    if x > n || r <= 0.0 {
        return 0.0;
    }
    if r >= 1.0 {
        return 1.0;
    }

    let nf = n as f64;
    let mean = nf * r;
    let log_r = r.ln();
    let log_1mr = (-r).ln_1p();
    let lgamma_n1 = lgamma(nf + 1.0);

    // If x <= mean, compute 1 - P(X <= x - 1) to stay in the lower tail
    if (x as f64) <= mean {
        let mut cdf = 0.0f64;
        // Start from i = x - 1 down to 0
        let start = x - 1;
        let log_p = lgamma_n1
            - lgamma((start + 1) as f64)
            - lgamma((n - start + 1) as f64)
            + (start as f64) * log_r
            + ((n - start) as f64) * log_1mr;
        if log_p > -745.0 {
            let mut term = log_p.exp();
            cdf += term;
            let ratio_const = (1.0 - r) / r;
            for i in (1..=start).rev() {
                term *= (i as f64) / ((n - i + 1) as f64) * ratio_const;
                cdf += term;
                if term < cdf * 1e-16 {
                    break;
                }
            }
        }
        return (1.0 - cdf).clamp(0.0, 1.0);
    }

    // Upper tail: sum from i = x up to n using log-recurrence
    let log_p0 = lgamma_n1
        - lgamma((x + 1) as f64)
        - lgamma((n - x + 1) as f64)
        + (x as f64) * log_r
        + ((n - x) as f64) * log_1mr;

    if log_p0 < -745.0 {
        return 0.0;
    }
    let mut term = log_p0.exp();
    let mut total = term;
    let ratio_const = r / (1.0 - r);
    for i in x..n {
        term *= ((n - i) as f64) / ((i + 1) as f64) * ratio_const;
        total += term;
        if term < total * 1e-16 {
            break;
        }
    }
    total.min(1.0)
}

/// Exact Mash v2.1 pairwise distance p-value.
#[inline]
pub fn p_value_dist(
    common: u32,
    length_ref: u64,
    length_qry: u64,
    kmer_space: f64,
    sketch_size: u32,
) -> f64 {
    if common == 0 {
        return 1.0;
    }
    if length_ref == 0 || length_qry == 0 {
        return 1.0;
    }
    let p_x = 1.0 / (1.0 + kmer_space / (length_ref as f64));
    let p_y = 1.0 / (1.0 + kmer_space / (length_qry as f64));
    let r = p_x * p_y / (p_x + p_y - p_x * p_y);
    binomial_upper_tail(common, sketch_size, r)
}

/// Exact Mash v2.1 screen containment p-value.
#[inline]
pub fn p_value_screen(
    shared: u32,
    pool_distinct_kmers: u64,
    kmer_space: f64,
    query_hashes: u32,
) -> f64 {
    if shared == 0 || pool_distinct_kmers == 0 || query_hashes == 0 {
        return 1.0;
    }
    let r = 1.0 / (1.0 + kmer_space / (pool_distinct_kmers as f64));
    binomial_upper_tail(shared, query_hashes, r)
}

/// Format a floating-point number identically to C++ `std::ostream` default (`%.6g`).
pub fn fmt_cpp_g6(val: f64) -> String {
    if val == 0.0 {
        return "0".to_string();
    }
    if val.is_infinite() {
        return if val.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    if val.is_nan() {
        return "nan".to_string();
    }
    let abs = val.abs();
    let exp = abs.log10().floor() as i32;
    // Match printf("%.6g"): scientific if exp < -4 or exp >= 6
    if exp < -4 || exp >= 6 {
        let s = format!("{:.5e}", val);
        // s is like "2.62501e-42" or "1.00000e-05"
        let (mant, exp_part) = s.split_once('e').unwrap();
        let mant_trimmed = if mant.contains('.') {
            mant.trim_end_matches('0').trim_end_matches('.')
        } else {
            mant
        };
        let exp_num: i32 = exp_part.parse().unwrap();
        if exp_num < 0 {
            format!("{}e-{:02}", mant_trimmed, -exp_num)
        } else {
            format!("{}e+{:02}", mant_trimmed, exp_num)
        }
    } else {
        let dec = (5 - exp).max(0) as usize;
        let s = format!("{:.*}", dec, val);
        if s.contains('.') {
            let t = s.trim_end_matches('0').trim_end_matches('.');
            if t == "-0" {
                "0".to_string()
            } else {
                t.to_string()
            }
        } else {
            s
        }
    }
}

/// Normal inverse CDF (Acklam's rational approximation, accurate to <1.15e-9) for `mash bounds`.
pub fn norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Mash v2.1 `bounds` command: print error bound tables for Mash distance and Screen distance.
pub fn run_bounds(k: u32, p: f64) {
    let q = (1.0 - p) / 2.0;
    let z = -norm_inv(q);
    let sketches = [100u64, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000];
    let dists = [0.05f64, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4];

    println!("\nParameters (run with -h for details):");
    println!("   k:   {}", k);
    println!("   p:   {}", fmt_cpp_g6(p));

    // Mash distance table
    println!("\n\tMash distance");
    print!("Sketch");
    for &d in &dists {
        print!("\t{}", fmt_cpp_g6(d));
    }
    println!();
    for &s in &sketches {
        print!("{}", s);
        for &d in &dists {
            let j = 1.0 / (2.0 * (d * k as f64).exp() - 1.0);
            let err = z * (j * (1.0 - j) / s as f64).sqrt();
            let j_lo = j - err;
            let bound = if j_lo <= 0.0 {
                f64::INFINITY
            } else {
                -(2.0 * j_lo / (1.0 + j_lo)).ln() / (k as f64) - d
            };
            print!("\t{}", fmt_cpp_g6(bound));
        }
        println!();
    }

    // Screen distance table
    println!("\n\tScreen distance");
    print!("Sketch");
    for &d in &dists {
        print!("\t{}", fmt_cpp_g6(d));
    }
    println!();
    for &s in &sketches {
        print!("{}", s);
        for &d in &dists {
            let c = (-d * k as f64).exp();
            let err = z * (c * (1.0 - c) / s as f64).sqrt();
            let c_lo = c - err;
            let bound = if c_lo <= 0.0 {
                f64::INFINITY
            } else {
                -c_lo.ln() / (k as f64) - d
            };
            print!("\t{}", fmt_cpp_g6(bound));
        }
        println!();
    }
}

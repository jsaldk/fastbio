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
    d.clamp(0.0, 1.0)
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

/// Exact binomial upper tail P(X >= x) using precomputed `lgamma(n+1)`, `lgamma(x+1)`, and `lgamma(n-x+1)`.
#[inline]
pub fn binomial_upper_tail_fast(
    x: u32,
    n: u32,
    r: f64,
    lgamma_n1: f64,
    lgamma_x1: f64,
    lgamma_nx1: f64,
) -> f64 {
    let nf = n as f64;
    let mean = nf * r;
    let log_r = r.ln();
    let log_1mr = (-r).ln_1p();

    if (x as f64) <= mean {
        let mut cdf = 0.0f64;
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

    let log_p0 = lgamma_n1 - lgamma_x1 - lgamma_nx1 + (x as f64) * log_r + ((n - x) as f64) * log_1mr;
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

/// Exact binomial upper tail P(X >= x) for X ~ Binomial(n, r), accepting precomputed `lgamma(n + 1)`.
#[inline]
pub fn binomial_upper_tail_cached(x: u32, n: u32, r: f64, lgamma_n1: f64) -> f64 {
    if x == 0 {
        return 1.0;
    }
    if x > n || r <= 0.0 {
        return 0.0;
    }
    if r >= 1.0 {
        return 1.0;
    }
    let lg_x1 = lgamma((x + 1) as f64);
    let lg_nx1 = lgamma((n - x + 1) as f64);
    binomial_upper_tail_fast(x, n, r, lgamma_n1, lg_x1, lg_nx1)
}

/// Exact binomial upper tail P(X >= x) for X ~ Binomial(n, r).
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
    binomial_upper_tail_cached(x, n, r, lgamma((n as f64) + 1.0))
}

/// Exact Mash v2.1 pairwise distance p-value using precomputed `p_x`, `p_y`, and `lgamma(denom + 1)`.
#[inline]
pub fn p_value_dist_fast(common: u32, p_x: f64, p_y: f64, sketch_size: u32, lgamma_n1: f64) -> f64 {
    if common == 0 || p_x == 0.0 || p_y == 0.0 {
        return 1.0;
    }
    let r = p_x * p_y / (p_x + p_y - p_x * p_y);
    binomial_upper_tail_cached(common, sketch_size, r, lgamma_n1)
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

/// Append a base-10 `u32` directly into `out` without `core::fmt` overhead.
#[inline]
pub fn push_u32(mut v: u32, out: &mut Vec<u8>) {
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    let mut buf = [0u8; 10];
    let mut i = 10;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&buf[i..]);
}

/// Append a `f64` formatted identically to C++ `std::ostream` default (`%.6g`) into `out`
/// with zero heap allocation.
#[inline]
pub fn fmt_cpp_g6_buf(val: f64, out: &mut Vec<u8>) {
    use std::io::Write;
    if val == 0.0 {
        out.push(b'0');
        return;
    }
    if val.is_infinite() {
        out.extend_from_slice(if val.is_sign_positive() { b"inf" } else { b"-inf" });
        return;
    }
    if val.is_nan() {
        out.extend_from_slice(b"nan");
        return;
    }
    let mut stack = [0u8; 64];
    let mut cur = std::io::Cursor::new(&mut stack[..]);
    let abs = val.abs();
    let exp = abs.log10().floor() as i32;
    if !(-4..6).contains(&exp) {
        let _ = write!(cur, "{:.5e}", val);
        let len = cur.position() as usize;
        let s = &stack[..len];
        if let Some(epos) = s.iter().position(|&b| b == b'e') {
            let mut mant = &s[..epos];
            if mant.contains(&b'.') {
                while mant.last() == Some(&b'0') {
                    mant = &mant[..mant.len() - 1];
                }
                if mant.last() == Some(&b'.') {
                    mant = &mant[..mant.len() - 1];
                }
            }
            out.extend_from_slice(mant);
            out.push(b'e');
            let exp_slice = &s[epos + 1..];
            let neg = exp_slice.first() == Some(&b'-');
            let digits = if neg || exp_slice.first() == Some(&b'+') {
                &exp_slice[1..]
            } else {
                exp_slice
            };
            let mut exp_num = 0i32;
            for &b in digits {
                exp_num = exp_num * 10 + (b - b'0') as i32;
            }
            out.push(if neg { b'-' } else { b'+' });
            if exp_num < 10 {
                out.push(b'0');
                out.push(b'0' + exp_num as u8);
            } else {
                push_u32(exp_num as u32, out);
            }
        }
    } else {
        let dec = (5 - exp).max(0) as usize;
        let _ = write!(cur, "{:.*}", dec, val);
        let len = cur.position() as usize;
        let mut s = &stack[..len];
        if s.contains(&b'.') {
            while s.last() == Some(&b'0') {
                s = &s[..s.len() - 1];
            }
            if s.last() == Some(&b'.') {
                s = &s[..s.len() - 1];
            }
            if s == b"-0" {
                out.push(b'0');
                return;
            }
        }
        out.extend_from_slice(s);
    }
}

/// Format a floating-point number identically to C++ `std::ostream` default (`%.6g`).
pub fn fmt_cpp_g6(val: f64) -> String {
    let mut out = Vec::with_capacity(24);
    fmt_cpp_g6_buf(val, &mut out);
    // Safety: fmt_cpp_g6_buf only pushes ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Normal inverse CDF (Acklam's rational approximation, accurate to <1.15e-9) for `mash bounds`.
pub fn norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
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

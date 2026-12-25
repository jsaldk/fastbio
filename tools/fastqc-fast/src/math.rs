use std::fmt;

/// Exact reimplementation of FastQC v0.11.2 `BaseGroup`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseGroup {
    pub lower: usize, // 1-based inclusive
    pub upper: usize, // 1-based inclusive
}

impl fmt::Display for BaseGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.lower == self.upper {
            write!(f, "{}", self.lower)
        } else {
            write!(f, "{}-{}", self.lower, self.upper)
        }
    }
}

pub fn make_base_groups(max_length: usize, nogroup: bool, expgroup: bool) -> Vec<BaseGroup> {
    if max_length == 0 {
        return Vec::new();
    }
    if nogroup {
        return make_ungrouped(max_length);
    }
    if expgroup {
        return make_exponential(max_length);
    }
    make_linear(max_length)
}

pub fn make_ungrouped(max_length: usize) -> Vec<BaseGroup> {
    (1..=max_length)
        .map(|i| BaseGroup { lower: i, upper: i })
        .collect()
}

pub fn make_exponential(max_length: usize) -> Vec<BaseGroup> {
    let mut out = Vec::new();
    let mut start = 1usize;
    let mut interval = 1usize;
    while start <= max_length {
        let end = (start + interval - 1).min(max_length);
        out.push(BaseGroup {
            lower: start,
            upper: end,
        });
        start += interval;
        if start == 10 && max_length > 75 {
            interval = 5;
        }
        if start == 50 && max_length > 200 {
            interval = 10;
        }
        if start == 100 && max_length > 300 {
            interval = 50;
        }
        if start == 500 && max_length > 1000 {
            interval = 100;
        }
        if start == 1000 && max_length > 2000 {
            interval = 500;
        }
    }
    out
}

fn get_linear_interval(length: usize) -> usize {
    let base_values = [2usize, 5, 10];
    let mut multiplier = 1usize;
    while multiplier < 10_000_000 {
        for &b in &base_values {
            let interval = b * multiplier;
            let mut how_many = 9 + (length - 9) / interval;
            if !(length - 9).is_multiple_of(interval) {
                how_many += 1;
            }
            if how_many < 75 {
                return interval;
            }
        }
        multiplier *= 10;
    }
    (length / 70).max(1)
}

pub fn make_linear(max_length: usize) -> Vec<BaseGroup> {
    if max_length <= 75 {
        return make_ungrouped(max_length);
    }
    let interval = get_linear_interval(max_length);
    let mut out = Vec::new();
    let mut start = 1usize;
    while start <= max_length {
        let mut end = start + interval - 1;
        if start < 10 {
            end = start;
        }
        if start == 10 && interval > 10 {
            end = interval - 1;
        }
        if end > max_length {
            end = max_length;
        }
        out.push(BaseGroup {
            lower: start,
            upper: end,
        });
        if start < 10 {
            start += 1;
        } else if start == 10 && interval > 10 {
            start = interval;
        } else {
            start += interval;
        }
    }
    out
}

/// Exact FastQC v0.11.2 Phred encoding detection.
#[derive(Clone, Copy, Debug)]
pub struct PhredEncoding {
    pub name: &'static str,
    pub offset: i32,
}

pub fn detect_phred_encoding(min_char: u8) -> PhredEncoding {
    if min_char < 64 {
        PhredEncoding {
            name: "Sanger / Illumina 1.9",
            offset: 33,
        }
    } else if min_char == 65 {
        PhredEncoding {
            name: "Illumina 1.3",
            offset: 64,
        }
    } else {
        PhredEncoding {
            name: "Illumina 1.5",
            offset: 64,
        }
    }
}

/// Exact FastQC v0.11.2 GCModel for a given (truncated) read length.
pub struct GcModel {
    pub models: Vec<Vec<(usize, f64)>>,
}

impl GcModel {
    pub fn new(read_length: usize) -> Self {
        let mut counts = [0u32; 101];
        let rl = read_length as f64;
        for gc in 0..=read_length {
            let low = ((gc as f64) - 0.5).clamp(0.0, rl);
            let high = ((gc as f64) + 0.5).clamp(0.0, rl);
            let low_pct = ((low * 100.0 / rl) + 0.5).floor() as usize;
            let high_pct = ((high * 100.0 / rl) + 0.5).floor() as usize;
            for c in counts.iter_mut().take(high_pct.min(100) + 1).skip(low_pct) {
                *c += 1;
            }
        }
        let mut models = Vec::with_capacity(read_length + 1);
        for gc in 0..=read_length {
            let low = ((gc as f64) - 0.5).clamp(0.0, rl);
            let high = ((gc as f64) + 0.5).clamp(0.0, rl);
            let low_pct = ((low * 100.0 / rl) + 0.5).floor() as usize;
            let high_pct = ((high * 100.0 / rl) + 0.5).floor() as usize;
            let mut entries = Vec::with_capacity(high_pct.saturating_sub(low_pct) + 1);
            for (p, &c) in counts
                .iter()
                .enumerate()
                .take(high_pct.min(100) + 1)
                .skip(low_pct)
            {
                entries.push((p, 1.0 / (c as f64)));
            }
            models.push(entries);
        }
        Self { models }
    }
}

#[inline(always)]
pub fn gc_truncated_len(len: usize) -> usize {
    if len > 1000 {
        (len / 1000) * 1000
    } else if len > 100 {
        (len / 100) * 100
    } else {
        len
    }
}

/// Exact FastQC `NormalDistribution.getZScoreForValue` (normal PDF).
pub fn normal_pdf(mean: f64, stdev: f64, x: f64) -> f64 {
    if stdev <= 0.0 || !stdev.is_finite() {
        return 0.0;
    }
    let lhs = 1.0 / (2.0 * std::f64::consts::PI * stdev * stdev).sqrt();
    let rhs = std::f64::consts::E.powf(-((x - mean).powi(2)) / (2.0 * stdev * stdev));
    lhs * rhs
}

/// Exact FastQC v0.11.2 `DuplicationLevel.getCorrectedCount`.
/// Computes the exact product in O(min(count_at_limit, dup_level)) using the
/// exact algebraic identity:
///   prod_{i=0..L-1} (N - i - d)/(N - i) == prod_{j=0..d-1} (N - L - j)/(N - j)
pub fn duplication_corrected_count(
    count_at_limit: u64,
    total_count: u64,
    dup_level: u64,
    count_of_seqs: u64,
) -> f64 {
    if count_at_limit == total_count {
        return count_of_seqs as f64;
    }
    if total_count.saturating_sub(count_of_seqs) < count_at_limit {
        return count_of_seqs as f64;
    }
    let mut p_not_seeing = 1.0f64;
    let n = total_count as f64;
    if dup_level <= count_at_limit {
        let nl = (total_count - count_at_limit) as f64;
        for j in 0..dup_level {
            let jf = j as f64;
            p_not_seeing *= (nl - jf) / (n - jf);
            if p_not_seeing == 0.0 {
                break;
            }
        }
    } else {
        let d = dup_level as f64;
        for i in 0..count_at_limit {
            let i_f = i as f64;
            p_not_seeing *= (n - i_f - d) / (n - i_f);
            if p_not_seeing == 0.0 {
                break;
            }
        }
    }
    let p_seeing = 1.0 - p_not_seeing;
    if p_seeing <= 0.0 {
        count_of_seqs as f64
    } else {
        (count_of_seqs as f64) / p_seeing
    }
}

/// Lanczos approximation of ln(Gamma(z)) accurate to ~15 decimal digits.
fn lgamma(z: f64) -> f64 {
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

/// Continued fraction for regularized incomplete beta function (Lentz's method).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 300;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function I_x(a, b).
fn reg_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = log_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Exact match to Apache Commons Math `1.0 - BinomialDistribution(n, p).cumulativeProbability(k)`.
/// Equals P(X > k) = P(X >= k + 1) = I_p(k + 1, n - k).
pub fn binomial_survival(n: i64, p: f64, k: i64) -> f64 {
    if k < 0 {
        return 1.0;
    }
    if k >= n || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    reg_incomplete_beta((k + 1) as f64, (n - k) as f64, p).clamp(0.0, 1.0)
}

/// Format f64 similarly to Java's `Double.toString(v)` (e.g. `0.0`, `34.0`, `2.4E-5`).
pub fn fmt_java_f64(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }
    if v == 0.0 {
        return "0.0".to_string();
    }
    let abs = v.abs();
    if !(1e-3..1e7).contains(&abs) {
        let s = format!("{:E}", v);
        // Ensure mantissa has decimal point (e.g. 5E-5 -> 5.0E-5)
        if let Some(ep) = s.find('E') {
            let (mant, exp) = s.split_at(ep);
            if !mant.contains('.') {
                return format!("{}.0{}", mant, exp);
            }
        }
        s
    } else {
        let s = format!("{}", v);
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            format!("{}.0", s)
        } else {
            s
        }
    }
}

/// Format f32 similarly to Java's `Float.toString(v)`.
pub fn fmt_java_f32(v: f32) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }
    if v == 0.0 {
        return "0.0".to_string();
    }
    let abs = v.abs();
    if !(1e-3..1e7).contains(&abs) {
        let s = format!("{:E}", v);
        if let Some(ep) = s.find('E') {
            let (mant, exp) = s.split_at(ep);
            if !mant.contains('.') {
                return format!("{}.0{}", mant, exp);
            }
        }
        s
    } else {
        let s = format!("{}", v);
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            format!("{}.0", s)
        } else {
            s
        }
    }
}

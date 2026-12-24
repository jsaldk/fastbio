//! Statistical helpers, IUPAC codes, strand filter, and Java-compatible formatters.

use crate::simd;

/// Map a pair of DNA bases (ASCII uppercase) to their IUPAC ambiguity code.
#[inline]
pub fn iupac_code(b1: u8, b2: u8) -> u8 {
    let a = b1.to_ascii_uppercase();
    let b = b2.to_ascii_uppercase();
    if a == b {
        return a;
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    match (lo, hi) {
        (b'A', b'C') => b'M',
        (b'A', b'G') => b'R',
        (b'A', b'T') => b'W',
        (b'C', b'G') => b'S',
        (b'C', b'T') => b'Y',
        (b'G', b'T') => b'K',
        _ => b'N',
    }
}

/// Convert ref base byte to 0=A, 1=C, 2=G, 3=T, 4=other.
#[inline]
pub fn base_to_code(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}

#[inline]
pub fn code_to_base(c: u8) -> u8 {
    match c {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

/// Write allele frequency fraction (0.0..=1.0) matching Java `DecimalFormat("0.##%")`
/// using IEEE round-half-to-even directly into `out` without allocating.
#[inline]
pub fn write_pct(out: &mut String, frac: f64) {
    use std::fmt::Write as _;
    let hundredths = (frac * 10000.0).round_ties_even() as i64;
    let whole = hundredths / 100;
    let rem = (hundredths % 100).abs();
    if rem == 0 {
        let _ = write!(out, "{whole}%");
    } else if rem % 10 == 0 {
        let _ = write!(out, "{whole}.{}%", rem / 10);
    } else {
        let _ = write!(out, "{whole}.{rem:02}%");
    }
}

/// Format allele frequency fraction (0.0..=1.0) matching Java `DecimalFormat("0.##%")`
/// using IEEE round-half-to-even (e.g., 0.28125 -> "28.12%", 0.5 -> "50%", 0.33333 -> "33.33%").
pub fn format_pct(frac: f64) -> String {
    let mut s = String::with_capacity(8);
    write_pct(&mut s, frac);
    s
}

/// Write p-value matching Java `DecimalFormat("0.####E0")` (round-half-to-even)
/// directly into `out` without allocating.
#[inline]
pub fn write_sci(out: &mut String, p: f64) {
    use std::fmt::Write as _;
    if !p.is_finite() || p <= 0.0 {
        out.push_str("0E0");
        return;
    }
    let mut exp = p.log10().floor() as i32;
    let mut mant = p / 10.0f64.powi(exp);
    let mut scaled = (mant * 10000.0).round_ties_even() as i64;
    if scaled >= 100000 {
        scaled = 10000;
        exp += 1;
    } else if scaled < 10000 && scaled > 0 {
        mant *= 10.0;
        exp -= 1;
        scaled = (mant * 10000.0).round_ties_even() as i64;
    }
    let whole = scaled / 10000;
    let mut frac = scaled % 10000;
    if frac == 0 {
        let _ = write!(out, "{whole}E{exp}");
    } else {
        let mut digits = [b'0'; 4];
        for i in (0..4).rev() {
            digits[i] = b'0' + (frac % 10) as u8;
            frac /= 10;
        }
        let mut len = 4;
        while len > 1 && digits[len - 1] == b'0' {
            len -= 1;
        }
        let frac_str = std::str::from_utf8(&digits[..len]).unwrap();
        let _ = write!(out, "{whole}.{frac_str}E{exp}");
    }
}

/// Format p-value matching Java `Double.toString` used by `pileup2*` and `somatic` tabular output.
pub fn format_java_double(x: f64) -> String {
    if x == 0.0 {
        return "0.0".to_string();
    }
    if x == 1.0 {
        return "1.0".to_string();
    }
    let ax = x.abs();
    if (1e-3..1e7).contains(&ax) {
        let mut s = format!("{x}");
        if !s.contains('.') {
            s.push_str(".0");
        }
        s
    } else {
        // Scientific notation with uppercase E and unpadded exponent
        let s = format!("{x:E}");
        s
    }
}

/// Phred-scaled quality score `-10 * log10(p)` truncated to integer, capped at 255.
#[inline]
pub fn phred_from_pval(p: f64) -> u32 {
    if p <= 0.0 {
        return 255;
    }
    if p >= 1.0 {
        return 0;
    }
    let q = (-10.0 * p.log10()) as i64;
    if q < 0 {
        0
    } else if q > 255 {
        255
    } else {
        q as u32
    }
}

/// Compute VarScan VCF WT (0/0) GQ from reference and alt read depths `(rd, ad)`:
/// Fisher's exact test of observed `(rd, ad)` against a hypothetical 50/50 het `(tot/2, ceil(tot/2))`.
#[inline]
pub fn wt_gq(rd: u32, ad: u32) -> u32 {
    let tot = rd + ad;
    if tot < 2 {
        return 0;
    }
    let var_half = tot.div_ceil(2);
    let ref_half = tot - var_half;
    let p = simd::fisher_right_tail(rd, ad, ref_half, var_half);
    phred_from_pval(p)
}

#[derive(Clone, Debug)]
pub struct StrandFilterResult {
    pub passed: bool,
    pub strand_pval: f64,
    pub biased_frac: Option<f64>,
}

/// VarScan `mpileup2*` strand filter check (exact v2.3.7 parity):
/// - Triggers when variant forward strand fraction `var_frac` is `< 0.10` or `> 0.90`.
/// - If `r1_tot == 0`: tests `(r2_tot/2, r2_tot - r2_tot/2, r2+, r2-)`, fails if `p < 0.01`.
/// - If `r1_tot > 0`: computes `strand_pval` on `(r1+, r1-, r2+, r2-)`; fails iff
///   `ref_frac` is balanced (`0.10..=0.90`) AND `strand_pval < 0.01`.
pub fn evaluate_mpileup_strand_filter(
    r1_plus: u32,
    r1_minus: u32,
    r2_plus: u32,
    r2_minus: u32,
    enabled: bool,
) -> StrandFilterResult {
    let r2_tot = r2_plus + r2_minus;
    if !enabled || r2_tot == 0 {
        return StrandFilterResult {
            passed: true,
            strand_pval: 1.0,
            biased_frac: None,
        };
    }
    let frac_plus = (r2_plus as f64) / (r2_tot as f64);
    if !(0.10..=0.90).contains(&frac_plus) {
        let r1_tot = r1_plus + r1_minus;
        if r1_tot == 0 {
            let h1 = r2_tot / 2;
            let h2 = r2_tot - h1;
            let p_l = simd::fisher_left_tail(h1, h2, r2_plus, r2_minus);
            let p_r = simd::fisher_right_tail(h1, h2, r2_plus, r2_minus);
            let sp = p_l.min(p_r);
            if sp < 0.01 {
                return StrandFilterResult {
                    passed: false,
                    strand_pval: sp,
                    biased_frac: None,
                };
            }
            return StrandFilterResult {
                passed: true,
                strand_pval: sp,
                biased_frac: Some(frac_plus),
            };
        }
        let ref_frac = (r1_plus as f64) / (r1_tot as f64);
        let p_right = simd::fisher_right_tail(r1_plus, r1_minus, r2_plus, r2_minus);
        let p_left = simd::fisher_left_tail(r1_plus, r1_minus, r2_plus, r2_minus);
        let min_p = p_left.min(p_right);
        if (0.10..=0.90).contains(&ref_frac) && min_p < 0.01 {
            return StrandFilterResult {
                passed: false,
                strand_pval: min_p,
                biased_frac: None,
            };
        }
        let report_p = if r2_minus == 0 { p_left } else { p_right };
        return StrandFilterResult {
            passed: true,
            strand_pval: report_p,
            biased_frac: Some(frac_plus),
        };
    }
    StrandFilterResult {
        passed: true,
        strand_pval: 1.0,
        biased_frac: None,
    }
}

/// VarScan `somatic` strand filter check (exact v2.3.7 parity):
/// Rejects when tumor variant reads are >90% on one strand while tumor ref reads are not.
#[inline]
pub fn passes_somatic_strand_filter(
    r1_plus: u32,
    r1_minus: u32,
    r2_plus: u32,
    r2_minus: u32,
) -> bool {
    let r1_tot = r1_plus + r1_minus;
    let r2_tot = r2_plus + r2_minus;
    if r1_tot == 0 || r2_tot == 0 {
        return true;
    }
    let var_frac = (r2_plus as f64) / (r2_tot as f64);
    let ref_frac = (r1_plus as f64) / (r1_tot as f64);
    if var_frac > 0.90 && ref_frac <= 0.90 {
        return false;
    }
    if var_frac < 0.10 && ref_frac >= 0.10 {
        return false;
    }
    true
}

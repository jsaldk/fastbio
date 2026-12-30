//! Bit-exact replicas of HHalign's numeric helpers (util-C.h) and the Gonnet-derived
//! substitution matrices (hhmatrices-C.h).

use crate::gonnet::GONNET;
use std::sync::OnceLock;

pub const NAA: usize = 20;
pub const ANY: u8 = 20;
pub const GAP: u8 = 21;
pub const ENDGAP: u8 = 22;

/// Log2(float) from util-C.h: C++ `log(float)` resolves to logf, result widened to double.
#[inline]
#[allow(clippy::approx_constant)]
pub fn log2_hh(x: f32) -> f32 {
    if x <= 0.0 {
        -100000.0
    } else {
        (1.442695041f64 * (x.ln() as f64)) as f32
    }
}

pub struct Lg2Tab {
    lg2: [f32; 1025],
    diff: [f32; 1025],
}

pub fn lg2tab() -> &'static Lg2Tab {
    static T: OnceLock<Lg2Tab> = OnceLock::new();
    T.get_or_init(|| {
        let mut lg2 = [0f32; 1025];
        let mut diff = [0f32; 1025];
        let mut prev = 0.0f32;
        for i in 1..=1024usize {
            let lf = ((1024 + i) as f32).ln();
            #[allow(clippy::approx_constant)]
            let v = ((lf as f64) * 1.442695041f64 - 10.0f32 as f64) as f32;
            lg2[i] = v;
            diff[i - 1] = (((lg2[i] - prev) as f64) * 1.2352E-4f64) as f32;
            prev = lg2[i];
        }
        Lg2Tab { lg2, diff }
    })
}

#[inline(always)]
pub fn fast_log2_with(t: &Lg2Tab, x: f32) -> f32 {
    if x <= 0.0 {
        return -100000.0;
    }
    let bits = x.to_bits() as i32;
    let a = ((bits & 0x7F800000) >> 23) - 0x7f;
    let b = ((bits & 0x007FE000) >> 13) as usize;
    let c = bits & 0x00001FFF;
    (a as f32 + t.lg2[b]) + t.diff[b] * (c as f32)
}

#[inline]
pub fn fast_log2(x: f32) -> f32 {
    fast_log2_with(lg2tab(), x)
}

#[inline]
pub fn fpow2(x: f32) -> f32 {
    if x >= 128.0 {
        return f32::MAX;
    }
    if x <= -128.0 {
        return f32::MIN_POSITIVE;
    }
    let tx = (x - 0.5f32) + ((3i32 << 22) as f32);
    let lx = (tx.to_bits() as i32).wrapping_sub(0x4b400000);
    let dx = x - (lx as f32);
    let r = 1.0f32
        + dx * (0.6960656421638072f32
            + dx * (0.224494337302845f32 + dx * (0.07944023841053369f32)));
    f32::from_bits((r.to_bits() as i32).wrapping_add(lx.wrapping_shl(23)) as u32)
}

/// NormalizeTo1 over the first `len` entries; returns the sum.
#[inline]
pub fn normalize_to1(a: &mut [f32], len: usize, def: Option<&[f32]>) -> f32 {
    let mut sum = 0.0f32;
    for k in 0..len {
        sum += a[k];
    }
    if sum != 0.0 {
        let fac = (1.0f64 / sum as f64) as f32;
        for k in 0..len {
            a[k] *= fac;
        }
    } else if let Some(d) = def {
        a[..len].copy_from_slice(&d[..len]);
    }
    sum
}

pub struct SubMat {
    pub pb: [f32; 20],
    pub r: [[f32; 20]; 20],
    pub s: [[f32; 20]; 20],
}

pub fn submat() -> &'static SubMat {
    static M: OnceLock<SubMat> = OnceLock::new();
    M.get_or_init(|| {
        let mut p = [[0f32; 21]; 21];
        for a in 0..20 {
            for b in 0..20 {
                p[a][b] = 0.000001f32 * GONNET[a * 20 + b];
            }
        }
        for a in 0..20 {
            p[a][20] = 1.0;
            p[20][a] = 1.0;
        }
        let mut sumab = 0.0f32;
        for a in 0..20 {
            for b in 0..20 {
                sumab += p[a][b];
            }
        }
        for a in 0..20 {
            for b in 0..20 {
                p[a][b] /= sumab;
            }
        }
        let mut pb = [0f32; 20];
        for a in 0..20 {
            let mut s = 0.0f32;
            for b in 0..20 {
                s += p[a][b];
            }
            pb[a] = s;
        }
        let mut r = [[0f32; 20]; 20];
        let mut s = [[0f32; 20]; 20];
        for a in 0..20 {
            for b in 0..20 {
                r[a][b] = p[a][b] / pb[b];
            }
        }
        for a in 0..20 {
            for b in 0..20 {
                s[a][b] = log2_hh(r[a][b] / pb[a]);
            }
        }
        SubMat { pb, r, s }
    })
}

/// aa2i for proteins (sanitised alphabet: 20 aa, X, gaps).
#[inline]
pub fn aa2i(c: u8) -> u8 {
    let c = c.to_ascii_uppercase();
    match c {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        b'X' | b'J' | b'O' => ANY,
        b'U' => 4,
        b'B' => 3,
        b'Z' => 6,
        b'-' | b'.' | b'_' => GAP,
        _ => 255,
    }
}

#[inline]
pub fn match_chr(c: u8) -> u8 {
    if c.is_ascii_lowercase() {
        c - b'a' + b'A'
    } else if c == b'.' {
        b'-'
    } else {
        c
    }
}

#[inline]
pub fn insert_chr(c: u8) -> u8 {
    if c.is_ascii_uppercase() {
        c + b'a' - b'A'
    } else if c.is_ascii_digit() || c == b'-' {
        b'.'
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fpow2_basic() {
        assert_eq!(fpow2(0.0), 1.0);
        // cubic approximation (ties-to-even puts x = 1 on the dx = 1 end of the polynomial)
        assert!((fpow2(1.0) - 2.0).abs() < 1e-4);
        assert!((fpow2(3.25) - 9.513657).abs() < 1e-3);
        assert_eq!(fpow2(-200.0), f32::MIN_POSITIVE);
    }
    #[test]
    fn fast_log2_basic() {
        assert_eq!(fast_log2(1.0), 0.0);
        assert!((fast_log2(8.0) - 3.0).abs() < 1e-5);
        assert_eq!(fast_log2(0.0), -100000.0);
    }
}

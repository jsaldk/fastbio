//! tantan low-complexity masking (Frith 2010), as built into MMseqs2 18-8cc5c.
//!
//! Reproduces the arithmetic of the upstream AVX2+FMA binary exactly: 4-lane partial sums
//! reduced as (s0+s2)+(s1+s3), and the fused multiply-adds GCC emits for the transitions.

use crate::matrix::{SubMatrix, ALPH, X};

/// `ProbabilityMatrix`: `probMatrix[i][j] / (pBack[i] * pBack[j])` with
/// `probMatrix[i][j] = exp(lambda * raw[i][j]) * pBack[i] * pBack[j]` (upstream rounding order).
pub fn likelihood_ratios(m: &SubMatrix, text: &str) -> [[f64; ALPH]; ALPH] {
    let mut raw = [[0f64; ALPH]; ALPH];
    let mut header = false;
    let mut rows = 0;
    for line in text.lines() {
        if line.starts_with('#') {
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() <= 1 {
            continue;
        }
        if !header {
            header = true;
            continue;
        }
        let aa = m.aa2num[w[0].as_bytes()[0] as usize] as usize;
        for j in 0..ALPH {
            raw[aa][j] = w[j + 1].parse().expect("matrix value");
        }
        rows += 1;
    }
    assert_eq!(rows, ALPH, "incomplete matrix {}", m.name);
    let mut lr = [[0f64; ALPH]; ALPH];
    for i in 0..ALPH {
        for j in 0..ALPH {
            let prob = (m.lambda * raw[i][j]).exp() * m.p_back[i] * m.p_back[j];
            lr[i][j] = prob / (m.p_back[i] * m.p_back[j]);
        }
    }
    lr
}

const MAX_OFFSET: usize = 50;
const REPEAT_PROB: f64 = 0.005;
const REPEAT_END_PROB: f64 = 0.05;
const DECAY: f64 = 0.9;
const SCALE_STEP: usize = 16;

struct Consts {
    b2b: f64,
    f2b: f64,
    f2f0: f64,
    b2f: [f64; MAX_OFFSET],
}

fn first_repeat_offset_prob(mult: f64, max: i32) -> f64 {
    if mult < 1.0 || mult > 1.0 {
        (1.0 - mult) / (1.0 - mult.powf(max as f64))
    } else {
        1.0 / max as f64
    }
}

fn consts() -> Consts {
    let b2f_first = REPEAT_PROB * first_repeat_offset_prob(DECAY, MAX_OFFSET as i32);
    let mut b2f = [0f64; MAX_OFFSET];
    let mut p = b2f_first;
    for v in b2f.iter_mut() {
        *v = p;
        p *= DECAY;
    }
    Consts { b2b: 1.0 - REPEAT_PROB, f2b: REPEAT_END_PROB, f2f0: 1.0 - REPEAT_END_PROB, b2f }
}

/// Repeat probabilities per position (`tantan::getProbabilities`).
#[inline(always)]
fn probabilities_impl(seq: &[u8], lr: &[[f64; ALPH]; ALPH], out: &mut Vec<f32>) {
    let c = consts();
    let n = seq.len();
    out.clear();
    out.resize(n, 0.0);
    let mut scale = vec![0f64; n / SCALE_STEP];
    let mut fp = [0f64; MAX_OFFSET];
    let mut bg = 1.0f64;
    for pos in 0..n {
        let row = &lr[seq[pos] as usize];
        let max_off = pos.min(MAX_OFFSET);
        let mut s = [0f64; 4];
        let mut i = 0;
        while i + 4 <= max_off {
            for l in 0..4 {
                let f = fp[i + l];
                s[l] += f;
                fp[i + l] = bg.mul_add(c.b2f[i + l], f * c.f2f0) * row[seq[pos - (i + l) - 1] as usize];
            }
            i += 4;
        }
        let mut from_fg = (s[0] + s[2]) + (s[1] + s[3]);
        while i < max_off {
            let f = fp[i];
            from_fg += f;
            fp[i] = bg.mul_add(c.b2f[i], f * c.f2f0) * row[seq[pos - i - 1] as usize];
            i += 1;
        }
        bg = bg.mul_add(c.b2b, from_fg * c.f2b);
        if pos % SCALE_STEP == SCALE_STEP - 1 {
            let sc = 1.0 / bg;
            scale[pos / SCALE_STEP] = sc;
            bg *= sc;
            for v in fp.iter_mut() {
                *v *= sc;
            }
        }
        out[pos] = bg as f32;
    }
    let mut ff = 0.0f64;
    for v in fp.iter() {
        ff += *v;
    }
    let z = ff.mul_add(c.f2b, bg * c.b2b);

    bg = c.b2b;
    fp = [c.f2b; MAX_OFFSET];
    for pos in (0..n).rev() {
        let non_repeat = ((out[pos] as f64) * bg) / z;
        out[pos] = 1.0f32 - non_repeat as f32;
        if pos % SCALE_STEP == SCALE_STEP - 1 {
            let sc = scale[pos / SCALE_STEP];
            bg *= sc;
            for v in fp.iter_mut() {
                *v *= sc;
            }
        }
        let row = &lr[seq[pos] as usize];
        let to_bg = c.f2b * bg;
        let max_off = pos.min(MAX_OFFSET);
        let mut s = [0f64; 4];
        let mut i = 0;
        while i + 4 <= max_off {
            for l in 0..4 {
                let f = row[seq[pos - (i + l) - 1] as usize] * fp[i + l];
                s[l] = f.mul_add(c.b2f[i + l], s[l]);
                fp[i + l] = f.mul_add(c.f2f0, to_bg);
            }
            i += 4;
        }
        let mut to_fg = (s[0] + s[2]) + (s[1] + s[3]);
        while i < max_off {
            let f = row[seq[pos - i - 1] as usize] * fp[i];
            to_fg = f.mul_add(c.b2f[i], to_fg);
            fp[i] = f.mul_add(c.f2f0, to_bg);
            i += 1;
        }
        bg = bg.mul_add(c.b2b, to_fg);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn probabilities_fma(seq: &[u8], lr: &[[f64; ALPH]; ALPH], out: &mut Vec<f32>) {
    probabilities_impl(seq, lr, out)
}

extern "C" {
    fn mmsf_tantan_probs_avx2(
        seq: *const u8,
        n: i32,
        lr: *const f64,
        b2f: *const f64,
        b2b: f64,
        f2b: f64,
        f2f0: f64,
        scale: *mut f64,
        out: *mut f32,
    );
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

pub fn probabilities_ws(seq: &[u8], lr: &[[f64; ALPH]; ALPH], out: &mut Vec<f32>, scale: &mut Vec<f64>) {
    let n = seq.len();
    out.resize(n, 0.0);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && n <= i32::MAX as usize {
            let need_scale = n / SCALE_STEP + 1;
            if scale.len() < need_scale {
                scale.resize(need_scale, 0.0);
            }
            let c = consts();
            unsafe {
                mmsf_tantan_probs_avx2(
                    seq.as_ptr(),
                    n as i32,
                    lr.as_ptr() as *const f64,
                    c.b2f.as_ptr(),
                    c.b2b,
                    c.f2b,
                    c.f2f0,
                    scale.as_mut_ptr(),
                    out.as_mut_ptr(),
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: FMA support checked at runtime.
            return unsafe { probabilities_fma(seq, lr, out) };
        }
    }
    let _ = scale;
    probabilities_impl(seq, lr, out)
}

pub fn probabilities(seq: &[u8], lr: &[[f64; ALPH]; ALPH], out: &mut Vec<f32>) {
    let mut scale = Vec::new();
    probabilities_ws(seq, lr, out, &mut scale);
}

/// Mask (set to X) every letter with repeat probability >= `min_prob`; returns masked count.
pub fn mask(seq: &mut [u8], lr: &[[f64; ALPH]; ALPH], min_prob: f64, buf: &mut Vec<f32>) -> usize {
    let mut scale = Vec::new();
    mask_ws(seq, lr, min_prob, buf, &mut scale)
}

pub fn mask_ws(seq: &mut [u8], lr: &[[f64; ALPH]; ALPH], min_prob: f64, buf: &mut Vec<f32>, scale: &mut Vec<f64>) -> usize {
    if seq.is_empty() {
        return 0;
    }
    probabilities_ws(seq, lr, buf, scale);
    let mut masked = 0;
    for (c, &p) in seq.iter_mut().zip(buf.iter()) {
        if p as f64 >= min_prob {
            *c = X;
            masked += 1;
        }
    }
    masked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::VTML80_OUT;

    #[test]
    fn masks_low_complexity_only() {
        let sm = SubMatrix::vtml80(8.0, -0.2);
        let lr = likelihood_ratios(&sm, VTML80_OUT);
        let enc = |s: &[u8]| s.iter().map(|&c| crate::matrix::NUM2AA.iter().position(|&a| a == c).unwrap() as u8).collect::<Vec<u8>>();
        let mut buf = Vec::new();
        let mut rep = enc(b"MKTAYIAKQRQISFVKSHFSRQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPEELKVLGDNWTHKR");
        let n = mask(&mut rep, &lr, 0.9, &mut buf);
        assert!(n >= 20, "poly-A run must be masked, got {n}");
        let mut plain = enc(b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV");
        assert_eq!(mask(&mut plain, &lr, 0.9, &mut buf), 0);
    }
}

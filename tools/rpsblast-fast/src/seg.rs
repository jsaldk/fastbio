//! Wootton-Federhen (1993) SEG low-complexity filter for protein queries.

use crate::alphabet::AA_SIZE;

#[derive(Clone, Copy, Debug)]
pub struct SegConfig {
    pub enabled: bool,
    pub window: usize,
    pub locut: f64,
    pub hicut: f64,
}

impl Default for SegConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            window: 12,
            locut: 2.2,
            hicut: 2.5,
        }
    }
}

pub fn parse_seg_arg(s: &str) -> Result<SegConfig, String> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("no") || t.eq_ignore_ascii_case("false") || t == "0" {
        return Ok(SegConfig {
            enabled: false,
            ..Default::default()
        });
    }
    if t.eq_ignore_ascii_case("yes") || t.eq_ignore_ascii_case("true") {
        return Ok(SegConfig {
            enabled: true,
            ..Default::default()
        });
    }
    let parts: Vec<&str> = t.split_whitespace().collect();
    if parts.len() == 3 {
        let window = parts[0]
            .parse::<usize>()
            .map_err(|_| format!("invalid -seg window: {}", parts[0]))?;
        let locut = parts[1]
            .parse::<f64>()
            .map_err(|_| format!("invalid -seg locut: {}", parts[1]))?;
        let hicut = parts[2]
            .parse::<f64>()
            .map_err(|_| format!("invalid -seg hicut: {}", parts[2]))?;
        if window == 0 || locut < 0.0 || hicut < locut {
            return Err(format!("invalid -seg parameters: {s}"));
        }
        return Ok(SegConfig {
            enabled: true,
            window,
            locut,
            hicut,
        });
    }
    Err(format!("invalid -seg option: {s}"))
}

/// Compute boolean mask (true = low complexity) over an NCBIstdaa sequence.
pub fn seg_mask(seq: &[u8], cfg: SegConfig) -> Vec<bool> {
    let n = seq.len();
    let mut masked = vec![false; n];
    if !cfg.enabled || n < cfg.window {
        return masked;
    }

    let w = cfg.window;
    let w_f = w as f64;
    let inv_ln2 = 1.0 / std::f64::consts::LN_2;

    let mut ent = vec![f64::INFINITY; n - w + 1];
    let mut counts = [0u32; AA_SIZE];
    for &aa in &seq[..w] {
        counts[(aa as usize).min(AA_SIZE - 1)] += 1;
    }
    let calc_ent = |cnt: &[u32; AA_SIZE]| -> f64 {
        let mut h = 0.0;
        for &c in cnt.iter() {
            if c > 0 {
                let p = (c as f64) / w_f;
                h -= p * p.ln() * inv_ln2;
            }
        }
        h
    };
    ent[0] = calc_ent(&counts);
    for i in 1..=n - w {
        counts[(seq[i - 1] as usize).min(AA_SIZE - 1)] -= 1;
        counts[(seq[i + w - 1] as usize).min(AA_SIZE - 1)] += 1;
        ent[i] = calc_ent(&counts);
    }

    let mut i = 0usize;
    while i <= n - w {
        if ent[i] <= cfg.locut {
            let mut l = i;
            while l > 0 && ent[l - 1] <= cfg.hicut {
                l -= 1;
            }
            let mut r = i;
            while r + 1 <= n - w && ent[r + 1] <= cfg.hicut {
                r += 1;
            }
            for m in &mut masked[l..r + w] {
                *m = true;
            }
            i = r + 1;
        } else {
            i += 1;
        }
    }

    masked
}

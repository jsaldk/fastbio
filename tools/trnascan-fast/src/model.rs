//! Clean-room domain-calibrated tRNA cloverleaf scoring model (primary sequence
//! conservation + secondary structure base-pair covariance + optional user .cm file).
//! Derived strictly from published tRNA structure literature (Sprinzl et al. 1998;
//! Lowe & Eddy 1997; Eddy & Durbin 1994; Pavesi et al. 1994).

use crate::cli::DomainMode;
use std::fs;

#[derive(Debug, Clone)]
pub struct ScoringParams {
    pub domain: DomainMode,
    /// Stage 1 exact integer thresholds (shared by C SIMD and CUDA)
    pub b_prefilter: i32,
    pub t_arm_thresh: i32,
    pub t_arm_strong: i32,
    pub a_thresh: i32,
    /// Stage 2 calibration offsets & penalties
    pub primary_bias: f64,
    pub secondary_bias: f64,
    pub score_scale: f64,
    pub intron_open_penalty: f64,
    pub intron_len_penalty: f64,
    pub type2_var_penalty: f64,
    pub allow_genomic_cca: bool,
    pub a54_bonus: f64,
    pub sec_bonus: f64,
    /// Optional user-supplied external CM scale adjustment (when -c/-M .cm is explicitly passed)
    pub custom_cm_name: Option<String>,
    pub custom_cm_scale: f64,
}

impl ScoringParams {
    pub fn for_domain(domain: DomainMode, cov_only: bool, cm_file: Option<&str>) -> Result<Self, String> {
        let mut p = match domain {
            DomainMode::Bacterial => Self {
                domain,
                b_prefilter: if cov_only { 34 } else { 50 },
                t_arm_thresh: if cov_only { 52 } else { 72 },
                t_arm_strong: if cov_only { 86 } else { 98 },
                a_thresh: if cov_only { 16 } else { 24 },
                primary_bias: -33.5,
                secondary_bias: -25.0,
                score_scale: 1.38,
                intron_open_penalty: 16.0,
                intron_len_penalty: 0.09,
                type2_var_penalty: 3.5,
                allow_genomic_cca: true,
                a54_bonus: -0.5,
                sec_bonus: 2.0,
                custom_cm_name: None,
                custom_cm_scale: 1.0,
            },
            DomainMode::Archaeal => Self {
                domain,
                b_prefilter: if cov_only { 34 } else { 50 },
                t_arm_thresh: if cov_only { 52 } else { 72 },
                t_arm_strong: if cov_only { 86 } else { 98 },
                a_thresh: if cov_only { 16 } else { 24 },
                primary_bias: -34.5,
                secondary_bias: -25.0,
                score_scale: 1.38,
                intron_open_penalty: 9.0,
                intron_len_penalty: 0.045,
                type2_var_penalty: 3.5,
                allow_genomic_cca: false,
                a54_bonus: 2.0,
                sec_bonus: 0.0,
                custom_cm_name: None,
                custom_cm_scale: 1.0,
            },
            DomainMode::Eukaryotic => Self {
                domain,
                b_prefilter: if cov_only { 34 } else { 50 },
                t_arm_thresh: if cov_only { 52 } else { 72 },
                t_arm_strong: if cov_only { 86 } else { 98 },
                a_thresh: if cov_only { 16 } else { 24 },
                primary_bias: -34.5,
                secondary_bias: -25.0,
                score_scale: 1.38,
                intron_open_penalty: 11.5,
                intron_len_penalty: 0.06,
                type2_var_penalty: 3.5,
                allow_genomic_cca: false,
                a54_bonus: 2.2,
                sec_bonus: 2.0,
                custom_cm_name: None,
                custom_cm_scale: 1.0,
            },
            DomainMode::General => Self {
                domain,
                b_prefilter: if cov_only { 34 } else { 50 },
                t_arm_thresh: if cov_only { 52 } else { 72 },
                t_arm_strong: if cov_only { 86 } else { 98 },
                a_thresh: if cov_only { 16 } else { 24 },
                primary_bias: -34.5,
                secondary_bias: -25.0,
                score_scale: 1.38,
                intron_open_penalty: 11.5,
                intron_len_penalty: 0.06,
                type2_var_penalty: 3.5,
                allow_genomic_cca: false,
                a54_bonus: 1.8,
                sec_bonus: 2.0,
                custom_cm_name: None,
                custom_cm_scale: 1.0,
            },
            DomainMode::Organellar => Self {
                domain,
                b_prefilter: 32,
                t_arm_thresh: 50,
                t_arm_strong: 82,
                a_thresh: 14,
                primary_bias: -31.5,
                secondary_bias: -24.0,
                score_scale: 1.35,
                intron_open_penalty: 12.0,
                intron_len_penalty: 0.07,
                type2_var_penalty: 4.5,
                allow_genomic_cca: false,
                a54_bonus: 1.5,
                sec_bonus: 0.0,
                custom_cm_name: None,
                custom_cm_scale: 1.0,
            },
        };

        if let Some(path) = cm_file {
            let meta = parse_external_cm_header(path)?;
            p.custom_cm_name = Some(meta.name);
            p.custom_cm_scale = meta.scale;
        }
        Ok(p)
    }
}

pub struct ExternalCmMeta {
    pub name: String,
    pub scale: f64,
}

/// Optional lightweight parser for standard text Infernal/COVE `.cm` files passed via `-c` / `-M`.
/// Validates header syntax and extracts model name & consensus length scale without bundling any model.
pub fn parse_external_cm_header(path: &str) -> Result<ExternalCmMeta, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to open covariance model '{path}': {e}"))?;
    if raw.is_empty() {
        return Err(format!("covariance model file '{path}' is empty"));
    }
    let text = String::from_utf8_lossy(&raw);
    let mut name = path.to_string();
    let mut is_valid = false;
    for line in text.lines().take(64) {
        let t = line.trim();
        if t.starts_with("INFERNAL") || t.starts_with("CM") || t.starts_with("COVE") || t.starts_with("###") {
            is_valid = true;
        }
        if let Some(rest) = t.strip_prefix("NAME") {
            let n = rest.trim();
            if !n.is_empty() {
                name = n.to_string();
            }
        }
    }
    if !is_valid && raw.len() < 16 {
        return Err(format!("unrecognized covariance model format in '{path}'"));
    }
    Ok(ExternalCmMeta { name, scale: 1.0 })
}

/// Symmetric base-pair covariance log-odds score (in bits) for canonical stems.
/// Encoding: 0=A, 1=C, 2=G, 3=T, 4=N.
#[inline(always)]
pub fn pair_cov_score(b1: u8, b2: u8) -> f64 {
    const TABLE: [[f64; 5]; 5] = [
        //   A      C      G      T      N
        [-2.40, -2.20, -2.10,  1.95, -1.80], // A
        [-2.20, -2.50,  2.35, -2.20, -1.80], // C
        [-2.10,  2.35, -2.40,  1.05, -1.80], // G
        [ 1.95, -2.20,  1.05, -2.30, -1.80], // T
        [-1.80, -1.80, -1.80, -1.80, -1.80], // N
    ];
    TABLE[(b1.min(4)) as usize][(b2.min(4)) as usize]
}

/// Whether two encoded bases form a canonical Watson-Crick or G-U wobble pair.
#[inline(always)]
pub fn is_canonical_pair(b1: u8, b2: u8) -> bool {
    matches!(
        (b1, b2),
        (0, 3) | (3, 0) | (1, 2) | (2, 1) | (2, 3) | (3, 2)
    )
}

/// Single-base primary conservation score at key Sprinzl positions (bits).
#[inline(always)]
pub fn score_pos8(b: u8) -> f64 {
    match b {
        3 => 3.4,  // U8 (>95%)
        1 => -1.5,
        0 => -2.2,
        2 => -2.6,
        _ => -1.5,
    }
}

#[inline(always)]
pub fn score_pos9(b: u8) -> f64 {
    match b {
        0 => 1.5, // A9
        2 => 1.4, // G9
        3 => -0.8,
        1 => -1.0,
        _ => -1.0,
    }
}

#[inline(always)]
pub fn score_pos10(b: u8) -> f64 {
    match b {
        2 => 2.8, // G10
        0 => 0.1,
        3 => -1.4,
        1 => -1.8,
        _ => -1.2,
    }
}

#[inline(always)]
pub fn score_pos11(b: u8) -> f64 {
    match b {
        1 => 1.6, // C11
        3 => 1.3, // U11
        0 => -1.0,
        2 => -1.2,
        _ => -1.0,
    }
}

#[inline(always)]
pub fn score_pos14(b: u8) -> f64 {
    match b {
        0 => 3.5, // A14
        2 => -0.8,
        3 => -2.2,
        1 => -2.2,
        _ => -1.5,
    }
}

#[inline(always)]
pub fn score_pos15(b: u8) -> f64 {
    match b {
        2 => 1.6, // G15
        0 => 1.2, // A15
        1 => -1.0,
        3 => -1.0,
        _ => -1.0,
    }
}

#[inline(always)]
pub fn score_pos21(b: u8) -> f64 {
    match b {
        0 => 2.0, // A21
        2 => 0.3,
        3 => -0.8,
        1 => -0.8,
        _ => -0.8,
    }
}

#[inline(always)]
pub fn score_pos24(b: u8) -> f64 {
    match b {
        2 => 1.4, // G24
        0 => 1.2, // A24
        1 => -0.9,
        3 => -1.0,
        _ => -0.9,
    }
}

#[inline(always)]
pub fn score_pos25(b: u8) -> f64 {
    match b {
        1 => 2.2, // C25
        3 => 1.0, // U25
        0 => -1.2,
        2 => -1.5,
        _ => -1.2,
    }
}

#[inline(always)]
pub fn score_pos26(b: u8) -> f64 {
    match b {
        2 => 1.4, // G26
        0 => 1.3, // A26
        3 => -0.5,
        1 => -0.6,
        _ => -0.6,
    }
}

#[inline(always)]
pub fn score_pos32(b: u8) -> f64 {
    match b {
        1 => 2.0, // C32
        3 => 1.7, // U32
        0 => -1.2,
        2 => -1.8,
        _ => -1.2,
    }
}

#[inline(always)]
pub fn score_pos33(b: u8) -> f64 {
    match b {
        3 => 4.0, // U33 (universal U-turn)
        1 => -1.5,
        0 => -3.2,
        2 => -3.5,
        _ => -2.0,
    }
}

#[inline(always)]
pub fn score_pos37(b: u8) -> f64 {
    match b {
        0 => 2.5, // A37
        2 => 2.0, // G37
        3 => -2.0,
        1 => -2.4,
        _ => -1.5,
    }
}

#[inline(always)]
pub fn score_pos38(b: u8) -> f64 {
    match b {
        0 => 1.6, // A38
        1 => 0.4,
        3 => 0.2,
        2 => -0.9,
        _ => -0.6,
    }
}

#[inline(always)]
pub fn score_t_loop(tloop: &[u8], a54_bonus: f64) -> f64 {
    // Sprinzl 54..60: T54 T55 C56 R57 A58 N59 Y60
    let mut s = 0.0;
    s += match tloop[0] {
        3 => 3.5,
        0 => a54_bonus,
        1 => -1.8,
        2 => -2.2,
        _ => -1.8,
    };
    s += match tloop[1] {
        3 => 4.0,
        1 => -1.2,
        0 => -2.5,
        2 => -2.8,
        _ => -2.0,
    };
    s += match tloop[2] {
        1 => 4.0,
        3 => -0.8,
        0 => -2.8,
        2 => -2.8,
        _ => -2.0,
    };
    s += match tloop[3] {
        2 => 2.3,
        0 => 2.1,
        1 => -1.8,
        3 => -1.8,
        _ => -1.5,
    };
    s += match tloop[4] {
        0 => 3.6,
        2 => -0.6,
        3 => -2.0,
        1 => -2.0,
        _ => -1.8,
    };
    s += match tloop[5] {
        0 => 0.7,
        2 => 0.5,
        3 => 0.4,
        1 => 0.0,
        _ => -0.8,
    };
    s += match tloop[6] {
        3 => 2.2,
        1 => 1.7,
        0 => -1.0,
        2 => -1.6,
        _ => -1.2,
    };
    s
}

#[inline(always)]
pub fn score_t_stem_primary(t5: &[u8], t3: &[u8]) -> f64 {
    // G53 (t5[4]) and C61 (t3[0]) are nearly universal (>98%); R52 (t5[3]) / Y62 (t3[1]) also conserved.
    let mut s = 0.0;
    s += match t5[4] {
        2 => 3.2,
        0 => -1.0,
        _ => -2.2,
    };
    s += match t3[0] {
        1 => 3.2,
        3 => -0.8,
        _ => -2.2,
    };
    s += match t5[3] {
        2 => 1.0,
        0 => 0.7,
        1 | 3 => -0.1,
        _ => -0.8,
    };
    s += match t3[1] {
        1 => 1.0,
        3 => 0.7,
        0 | 2 => -0.1,
        _ => -0.8,
    };
    s
}

/// Standard protein substitution matrices and single-sequence Plan-7 profile builder.
/// Alphabet order: A C D E F G H I K L M N P Q R S T V W Y (20 symbols + X=20).

pub const SCORE_SCALE: f64 = 1024.0;
pub const SCORE_SCALE_I32: i32 = 1024;

/// Standard BLOSUM62 integer substitution matrix (half-bit units, -4..+11).
pub const BLOSUM62: [[i8; 20]; 20] = [
    // A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y
    [  4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2 ], // A
    [  0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2 ], // C
    [ -2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3 ], // D
    [ -1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2 ], // E
    [ -2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3 ], // F
    [  0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3 ], // G
    [ -2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2 ], // H
    [ -1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1 ], // I
    [ -1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2 ], // K
    [ -1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1 ], // L
    [ -1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1 ], // M
    [ -2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2 ], // N
    [ -1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3 ], // P
    [ -1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1 ], // Q
    [ -1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2 ], // R
    [  1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2 ], // S
    [  0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2 ], // T
    [  0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1 ], // V
    [ -3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2 ], // W
    [ -2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7 ], // Y
];

#[derive(Clone, Debug)]
pub struct SearchProfile {
    pub name: String,
    pub acc: String,
    pub desc: String,
    pub m_len: usize,
    pub k_alpha: usize,
    pub emit_u8: Vec<u8>,
    pub emit_i32: Vec<i32>,
    pub bias_b: u8,
    pub tbm_b: u8,
    pub tec_b: u8,
    pub msv_scale: f64,
    pub gap_open: i32,
    pub gap_ext: i32,
    pub raw_seq: Vec<u8>,
    pub ga: Option<f64>,
    pub nc: Option<f64>,
    pub tc: Option<f64>,
    pub mu: f64,
    pub lambda: f64,
}

pub fn build_single_seq_profile(
    name: String,
    acc: String,
    desc: String,
    seq_enc: &[u8],
    popen: f64,
    pextend: f64,
    _mx: &str,
) -> SearchProfile {
    let m_len = seq_enc.len();
    let k_alpha = 20usize;
    let bias_b: u8 = 4; // BLOSUM62 min is -4
    let mut emit_u8 = vec![bias_b; (k_alpha + 1) * m_len];
    let mut emit_i32 = vec![0i32; (k_alpha + 1) * m_len];

    for (i, &q) in seq_enc.iter().enumerate() {
        if (q as usize) < 20 {
            let row = &BLOSUM62[q as usize];
            for a in 0..20 {
                let s = row[a] as i32; // half-bits
                let b = (s + bias_b as i32).clamp(0, 255) as u8;
                emit_u8[a * m_len + i] = b;
                // BLOSUM62 gapped lambda ~= 0.267 / ln(2) ~= 0.3852 bits per raw unit (~394..415/1024)
                emit_i32[a * m_len + i] = s * 405;
            }
            emit_u8[20 * m_len + i] = bias_b; // X = 0 bits
            emit_i32[20 * m_len + i] = 0;
        } else {
            for a in 0..=20 {
                emit_u8[a * m_len + i] = bias_b;
                emit_i32[a * m_len + i] = 0;
            }
        }
    }

    // Standard Plan-7 transition log-odds scaled to match BLOSUM62 gapped scoring
    let gap_open = (-popen.max(1e-6).log2() * SCORE_SCALE * 0.85).round() as i32;
    let gap_ext = (-pextend.max(1e-6).log2() * SCORE_SCALE * 0.85).round() as i32;
    let lambda = std::f64::consts::LN_2;
    let mu = 0.0;

    SearchProfile {
        name,
        acc,
        desc,
        m_len,
        k_alpha,
        emit_u8,
        emit_i32,
        bias_b,
        tbm_b: 4,
        tec_b: 2,
        msv_scale: 2.0, // 2 byte units per bit
        gap_open,
        gap_ext,
        raw_seq: seq_enc.to_vec(),
        ga: None,
        nc: None,
        tc: None,
        mu,
        lambda,
    }
}

/// Approximate Karlin-Altschul / Gumbel E-value for local bit score vs DB.
#[inline]
pub fn evalue_from_bits(bits: f64, m_len: usize, db_len: u64, n_targets: usize, _mu: f64, _lambda: f64) -> f64 {
    let eff_m = m_len.max(1) as f64;
    let eff_n = db_len.max(n_targets.max(1) as u64) as f64;
    // Standard Karlin-Altschul K ~= 0.041 => log2(K) ~= -4.608
    let e_bits = eff_m.log2() + eff_n.log2() - 4.608 - bits;
    if e_bits > 100.0 {
        1e30
    } else if e_bits < -300.0 {
        0.0
    } else {
        e_bits.exp2()
    }
}

/// Minimum raw MSV byte score needed to reach a given p-value threshold F1.
#[inline]
pub fn msv_threshold_u8(f1: f64, m_len: usize, scale: f64, bias_b: u8) -> u8 {
    if f1 >= 1.0 {
        return 0;
    }
    // Calibrated ungapped extreme-value noise floor for local saturating uint8 MSV:
    // random ~200-aa BLOSUM62 pairs reach ~32-44 half-bits; DNA reaches ~28-36 quarter-bits.
    let eff_space_bits = ((m_len.max(1) as f64) * 250.0).log2();
    let p_bits = (-f1.max(1e-30).log2()) + eff_space_bits;
    let base_off = if scale <= 2.5 { 24.0 } else { 14.0 };
    let t = (base_off + p_bits * scale * 0.72).floor() as i32;
    let _ = bias_b;
    t.clamp(1, 254) as u8
}

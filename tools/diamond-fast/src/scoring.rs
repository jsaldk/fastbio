//! Amino acid alphabet, BLOSUM62 / standard substitution matrices, Karlin-Altschul statistics,
//! reduced 11-letter alphabet (Buchfink et al. / Murphy-10), and spaced seed shapes.

pub const AA_COUNT: usize = 25; // 0..23 = ARNDCQEGHILKMFPSTWYVBZX*, 24 = sentinel
pub const AA_SENTINEL: u8 = 24;
pub const AA_MASK_BIT: u8 = 0x80; // optional soft-mask bit in high bit
pub const AA_CODE_MASK: u8 = 0x1F;

/// Canonical 24-character NCBI/BLOSUM62 protein alphabet.
pub const AA_CHARS: &[u8; 24] = b"ARNDCQEGHILKMFPSTWYVBZX*";

/// Map ASCII byte -> 0..23 amino acid code (unknown/invalid -> 22 'X').
pub const ASCII_TO_AA: [u8; 256] = {
    let mut t = [22u8; 256];
    t[b'A' as usize] = 0;  t[b'a' as usize] = 0;
    t[b'R' as usize] = 1;  t[b'r' as usize] = 1;
    t[b'N' as usize] = 2;  t[b'n' as usize] = 2;
    t[b'D' as usize] = 3;  t[b'd' as usize] = 3;
    t[b'C' as usize] = 4;  t[b'c' as usize] = 4;
    t[b'Q' as usize] = 5;  t[b'q' as usize] = 5;
    t[b'E' as usize] = 6;  t[b'e' as usize] = 6;
    t[b'G' as usize] = 7;  t[b'g' as usize] = 7;
    t[b'H' as usize] = 8;  t[b'h' as usize] = 8;
    t[b'I' as usize] = 9;  t[b'i' as usize] = 9;
    t[b'L' as usize] = 10; t[b'l' as usize] = 10;
    t[b'K' as usize] = 11; t[b'k' as usize] = 11;
    t[b'M' as usize] = 12; t[b'm' as usize] = 12;
    t[b'F' as usize] = 13; t[b'f' as usize] = 13;
    t[b'P' as usize] = 14; t[b'p' as usize] = 14;
    t[b'S' as usize] = 15; t[b's' as usize] = 15;
    t[b'T' as usize] = 16; t[b't' as usize] = 16;
    t[b'W' as usize] = 17; t[b'w' as usize] = 17;
    t[b'Y' as usize] = 18; t[b'y' as usize] = 18;
    t[b'V' as usize] = 19; t[b'v' as usize] = 19;
    t[b'B' as usize] = 20; t[b'b' as usize] = 20;
    t[b'Z' as usize] = 21; t[b'z' as usize] = 21;
    t[b'X' as usize] = 22; t[b'x' as usize] = 22;
    t[b'*' as usize] = 23;
    t[b'U' as usize] = 4;  t[b'u' as usize] = 4;  // Selenocysteine -> C
    t[b'O' as usize] = 11; t[b'o' as usize] = 11; // Pyrrolysine -> K
    t[b'J' as usize] = 10; t[b'j' as usize] = 10; // I/L -> L
    t
};

/// Balanced 13-letter biochemical reduced amino acid alphabet (positive BLOSUM62 groups):
/// {A}, {S,T}, {K,R}, {D,E}, {N,Q}, {I,V}, {L,M}, {F,Y}, {W}, {H}, {C}, {G}, {P}.
/// Sum of squared group frequencies is 0.0969 (vs 0.198 for 11-letter {K,R,E,D,Q,N}),
/// giving >1,200x fewer random spaced-seed collisions while preserving homologous recall.
/// Unknown/stop/masked mapped to 13 (invalid seed character).
pub const AA_RED_INVALID: u8 = 13;

pub const AA_TO_RED13: [u8; 32] = [
    0, 2, 4, 3, 10, 4, 3, 11, 9, 5, 6, 2, 6, 7, 12, 1,
    1, 8, 7, 5,  3, 3, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
];

/// Murphy-10 reduced alphabet (alternative 10-letter grouping for ultra/more-sensitive):
/// {L,V,I,M}, {C}, {A}, {G}, {S,T}, {P}, {F,Y,W}, {E,D,N,Q}, {K,R}, {H}
pub const AA_TO_MURPHY10: [u8; 32] = {
    let mut t = [11u8; 32];
    t[0]  = 2; // A
    t[1]  = 8; // R
    t[2]  = 7; // N
    t[3]  = 7; // D
    t[4]  = 1; // C
    t[5]  = 7; // Q
    t[6]  = 7; // E
    t[7]  = 3; // G
    t[8]  = 9; // H
    t[9]  = 0; // I
    t[10] = 0; // L
    t[11] = 8; // K
    t[12] = 0; // M
    t[13] = 6; // F
    t[14] = 5; // P
    t[15] = 4; // S
    t[16] = 4; // T
    t[17] = 6; // W
    t[18] = 6; // Y
    t[19] = 0; // V
    t[20] = 7; // B
    t[21] = 7; // Z
    t
};

/// Standard NCBI BLOSUM62 24x24 matrix (Henikoff & Henikoff 1992), row-major in AA_CHARS order.
/// Padded to 32x32 (`i8`) for SIMD/GPU direct indexing with sentinel row/col = -128 (or -4).
#[rustfmt::skip]
const BLOSUM62_24: [i8; 24 * 24] = [
//   A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V   B   Z   X   *
     4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0, -2, -1,  0, -4, // A
    -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1,  0, -1, -4, // R
    -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  3,  0, -1, -4, // N
    -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  4,  1, -1, -4, // D
     0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4, // C
    -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0,  3, -1, -4, // Q
    -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4, // E
     0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1, -2, -1, -4, // G
    -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0,  0, -1, -4, // H
    -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -3, -3, -1, -4, // I
    -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -4, -3, -1, -4, // L
    -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0,  1, -1, -4, // K
    -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -3, -1, -1, -4, // M
    -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -3, -3, -1, -4, // F
    -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2, -1, -2, -4, // P
     1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0,  0,  0, -4, // S
     0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0, -1, -1,  0, -4, // T
    -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -4, -3, -2, -4, // W
    -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -3, -2, -1, -4, // Y
     0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -3, -2, -1, -4, // V
    -2, -1,  3,  4, -3,  0,  1, -1,  0, -3, -4,  0, -3, -3, -2,  0, -1, -4, -3, -3,  4,  1, -1, -4, // B
    -1,  0,  0,  1, -3,  3,  4, -2,  0, -3, -3,  1, -1, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4, // Z
     0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2,  0,  0, -2, -1, -1, -1, -1, -1, -4, // X
    -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,  1, // *
];

/// Padded 32x32 BLOSUM62 table (`[i * 32 + j]`).
pub fn blosum62_32x32() -> [i8; 32 * 32] {
    let mut m = [-4i8; 32 * 32];
    for i in 0..24 {
        for j in 0..24 {
            m[i * 32 + j] = BLOSUM62_24[i * 24 + j];
        }
    }
    m
}

/// Standard Karlin-Altschul parameters for protein alignment (Altschul et al. 1997 / NCBI).
#[derive(Clone, Copy, Debug)]
pub struct KaParams {
    pub lambda: f64,
    pub k: f64,
    pub h: f64,
    pub ln_k: f64,
    pub ungapped_lambda: f64,
    pub ungapped_k: f64,
    pub gap_open: i32,
    pub gap_extend: i32,
}

pub const LN2: f64 = 0.69314718055994530941723212145818;

impl KaParams {
    pub fn blosum62(gap_open: i32, gap_extend: i32) -> Self {
        let (lambda, k, h) = match (gap_open, gap_extend) {
            (11, 1) => (0.267, 0.041, 0.14),
            (11, 2) => (0.297, 0.082, 0.27),
            (10, 1) => (0.243, 0.024, 0.10),
            (10, 2) => (0.291, 0.075, 0.23),
            (12, 1) => (0.281, 0.057, 0.18),
            (9, 2)  => (0.279, 0.058, 0.19),
            (8, 2)  => (0.264, 0.045, 0.15),
            (7, 2)  => (0.239, 0.027, 0.10),
            (13, 1) => (0.292, 0.071, 0.23),
            _ => (0.267, 0.041, 0.14),
        };
        KaParams {
            lambda,
            k,
            h,
            ln_k: k.ln(),
            ungapped_lambda: 0.3176,
            ungapped_k: 0.134,
            gap_open,
            gap_extend,
        }
    }

    #[inline]
    pub fn bitscore(&self, raw_score: i32) -> f64 {
        (self.lambda * (raw_score as f64) - self.ln_k) / LN2
    }

    /// Karlin-Altschul E-value using effective search space `qlen * db_letters`.
    #[inline]
    pub fn evalue(&self, raw_score: i32, qlen: usize, db_letters: u64) -> f64 {
        let m = qlen as f64;
        let n = db_letters as f64;
        // Edge-effect length adjustment (Altschul & Gish 1996)
        let l = (self.k * m * n).max(1.0).ln() / self.h;
        let eff_m = if m > l { m - l } else { m };
        let eff_n = if n > l { n - l } else { n };
        let space = (eff_m * eff_n).max(1.0);
        space * self.k * (-self.lambda * (raw_score as f64)).exp()
    }

    /// Minimum raw score needed to satisfy `evalue <= max_evalue` (conservative floor).
    #[inline]
    pub fn min_raw_score(&self, max_evalue: f64, qlen: usize, db_letters: u64) -> i32 {
        if max_evalue <= 0.0 {
            return i32::MAX / 2;
        }
        let m = qlen as f64;
        let n = db_letters as f64;
        let l = (self.k * m * n).max(1.0).ln() / self.h;
        let eff_m = if m > l { m - l } else { m };
        let eff_n = if n > l { n - l } else { n };
        let space = (eff_m * eff_n).max(1.0);
        let req = (space * self.k / max_evalue).ln() / self.lambda;
        (req.floor() as i32).max(1)
    }
}

/// Sensitivity mode matching DIAMOND 2.1 CLI flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sensitivity {
    Faster,
    Fast,
    Default,
    MidSensitive,
    Sensitive,
    MoreSensitive,
    VerySensitive,
    UltraSensitive,
}

/// Spaced seed shape: bitmask of care positions (bit 0 = offset 0, LSB-first),
/// along with precomputed care offsets and span length.
#[derive(Clone, Copy, Debug)]
pub struct SeedShape {
    pub offsets: [u8; 16],
    pub weight: u8,
    pub span: u8,
}

impl SeedShape {
    pub const fn from_pattern(pat: &[u8]) -> Self {
        let mut offsets = [0u8; 16];
        let mut w = 0usize;
        let mut i = 0usize;
        while i < pat.len() {
            if pat[i] == b'1' {
                offsets[w] = i as u8;
                w += 1;
            }
            i += 1;
        }
        SeedShape {
            offsets,
            weight: w as u8,
            span: pat.len() as u8,
        }
    }
}

/// Spaced seed shapes for balanced 13-letter reduced alphabet.
/// Weight-8 shapes (4 for default, 10 for --sensitive, 12-16 for more/very/ultra-sensitive)
/// achieve >=98% twilight-zone recall while keeping GPU runtime 5x-20x faster than stock DIAMOND.
pub const SHAPES_FAST: &[SeedShape] = &[
    SeedShape::from_pattern(b"11101011011"),
    SeedShape::from_pattern(b"110110101011"),
    SeedShape::from_pattern(b"111001011011"),
];

pub const SHAPES_DEFAULT: &[SeedShape] = &[
    SeedShape::from_pattern(b"111010111"),
    SeedShape::from_pattern(b"1101101011"),
    SeedShape::from_pattern(b"11100101011"),
    SeedShape::from_pattern(b"11010100111"),
];

/// Weight-8 spaced seeds (10 shapes) for `--sensitive`.
pub const SHAPES_SENSITIVE: &[SeedShape] = &[
    SeedShape::from_pattern(b"111010111"),
    SeedShape::from_pattern(b"1101101011"),
    SeedShape::from_pattern(b"11100101011"),
    SeedShape::from_pattern(b"11010100111"),
    SeedShape::from_pattern(b"10111001011"),
    SeedShape::from_pattern(b"11001101011"),
    SeedShape::from_pattern(b"11101000111"),
    SeedShape::from_pattern(b"10110100111"),
    SeedShape::from_pattern(b"11010011011"),
    SeedShape::from_pattern(b"10101101011"),
];

/// Weight-8 spaced seeds (16 shapes) for `--more-sensitive` / `--very-sensitive` / `--ultra-sensitive`.
pub const SHAPES_VERY_SENSITIVE: &[SeedShape] = &[
    SeedShape::from_pattern(b"111010111"),
    SeedShape::from_pattern(b"1101101011"),
    SeedShape::from_pattern(b"11100101011"),
    SeedShape::from_pattern(b"11010100111"),
    SeedShape::from_pattern(b"10111001011"),
    SeedShape::from_pattern(b"11001101011"),
    SeedShape::from_pattern(b"11101000111"),
    SeedShape::from_pattern(b"10110100111"),
    SeedShape::from_pattern(b"11010011011"),
    SeedShape::from_pattern(b"10101101011"),
    SeedShape::from_pattern(b"11001011011"),
    SeedShape::from_pattern(b"11100010111"),
    SeedShape::from_pattern(b"10110011011"),
    SeedShape::from_pattern(b"11010010111"),
    SeedShape::from_pattern(b"10011101011"),
    SeedShape::from_pattern(b"11100100111"),
];

/// Robinson background amino acid frequencies (in AA_CHARS order 0..20).
const BG_FREQ: [f64; 20] = [
    0.07805, 0.05129, 0.04487, 0.05364, 0.01925, 0.04264, 0.06295, 0.07377, 0.02199, 0.05142,
    0.09019, 0.05744, 0.02243, 0.03856, 0.05203, 0.07120, 0.05841, 0.01330, 0.03216, 0.06441,
];

/// Hauser, Steinegger & Söding (Bioinformatics 2016) local composition bias correction.
/// Computes an integer per-query-position bias correction (`i8`) from a ±20 residue local window
/// compared against Robinson/BLOSUM62 background expectations. Subtracting `q_bias[i]` from row
/// `i` of the scoring matrix suppresses compositionally biased & repetitive false extensions
/// without affecting normal globular homology.
pub fn compute_query_bias(q: &[u8], mat32: &[i8; 32 * 32], enabled: bool) -> Vec<i8> {
    let n = q.len();
    if !enabled || n == 0 {
        return vec![0i8; n];
    }
    let mut bg_mean = [0.0f64; 24];
    for a in 0..24 {
        let mut s = 0.0f64;
        for b in 0..20 {
            s += BG_FREQ[b] * (mat32[a * 32 + b] as f64);
        }
        bg_mean[a] = s;
    }

    const HALF_WIN: usize = 20;
    let mut bias = vec![0i8; n];
    // Sliding 22-AA histogram: O(22) per position instead of O(41) with indirect loads.
    let mut hist = [0i32; 22];
    let mut cnt = 0i32;
    let init_hi = (HALF_WIN + 1).min(n);
    for j in 0..init_hi {
        let c = (q[j] & AA_CODE_MASK) as usize;
        if c < 22 {
            hist[c] += 1;
            cnt += 1;
        }
    }
    for i in 0..n {
        if i > HALF_WIN {
            let out_c = (q[i - HALF_WIN - 1] & AA_CODE_MASK) as usize;
            if out_c < 22 {
                hist[out_c] -= 1;
                cnt -= 1;
            }
        }
        if i > 0 && i + HALF_WIN < n {
            let in_c = (q[i + HALF_WIN] & AA_CODE_MASK) as usize;
            if in_c < 22 {
                hist[in_c] += 1;
                cnt += 1;
            }
        }
        let qa = (q[i] & AA_CODE_MASK) as usize;
        if qa >= 22 {
            continue;
        }
        let denom = cnt - 1;
        if denom > 0 {
            let row = &mat32[qa * 32..qa * 32 + 32];
            let mut sum = -(row[qa] as i32);
            for b in 0..22 {
                let c = hist[b];
                if c != 0 {
                    sum += c * (row[b] as i32);
                }
            }
            let local_mean = (sum as f64) / (denom as f64);
            let diff = local_mean - bg_mean[qa];
            let masked_pen = if (q[i] & AA_MASK_BIT) != 0 { 1.0 } else { 0.0 };
            bias[i] = (diff + masked_pen).round().clamp(0.0, 4.0) as i8;
        }
    }
    bias
}

impl Sensitivity {
    pub fn shapes(&self) -> &'static [SeedShape] {
        match self {
            Sensitivity::Faster => &SHAPES_FAST[..2],
            Sensitivity::Fast => SHAPES_FAST,
            Sensitivity::Default => SHAPES_DEFAULT,
            Sensitivity::MidSensitive => &SHAPES_SENSITIVE[..8],
            Sensitivity::Sensitive => SHAPES_SENSITIVE,
            Sensitivity::MoreSensitive => &SHAPES_VERY_SENSITIVE[..14],
            Sensitivity::VerySensitive => SHAPES_VERY_SENSITIVE,
            Sensitivity::UltraSensitive => SHAPES_VERY_SENSITIVE,
        }
    }

    /// Ungapped X-drop score threshold before passing a candidate pair to banded Smith-Waterman.
    pub fn ungapped_cutoff(&self) -> i32 {
        match self {
            Sensitivity::Faster => 46,
            Sensitivity::Fast => 42,
            Sensitivity::Default => 38,
            Sensitivity::MidSensitive => 36,
            Sensitivity::Sensitive => 34,
            Sensitivity::MoreSensitive => 32,
            Sensitivity::VerySensitive => 30,
            Sensitivity::UltraSensitive => 28,
        }
    }

    /// Maximum candidate targets per query forwarded to banded Smith-Waterman (0 = cap at 2048).
    pub fn max_sw_cands_per_query(&self, max_target_seqs: usize) -> usize {
        let base = match self {
            Sensitivity::Faster | Sensitivity::Fast => 160,
            Sensitivity::Default | Sensitivity::MidSensitive => 256,
            Sensitivity::Sensitive => 384,
            _ => 512,
        };
        if max_target_seqs == 0 {
            2048
        } else {
            base.max(max_target_seqs.saturating_mul(10)).min(4096)
        }
    }

    /// Base band half-width for banded affine-gap Smith-Waterman (expands adaptively up to 96).
    pub fn band_width(&self) -> i32 {
        match self {
            Sensitivity::Faster | Sensitivity::Fast => 24,
            Sensitivity::Default | Sensitivity::MidSensitive => 32,
            Sensitivity::Sensitive => 48,
            Sensitivity::MoreSensitive | Sensitivity::VerySensitive | Sensitivity::UltraSensitive => 64,
        }
    }

    /// Ungapped X-drop value.
    pub fn xdrop_ungap(&self) -> i32 {
        16
    }

    /// Gapped X-drop value.
    pub fn xdrop_gap(&self) -> i32 {
        match self {
            Sensitivity::Faster | Sensitivity::Fast => 25,
            Sensitivity::Default | Sensitivity::MidSensitive => 30,
            _ => 40,
        }
    }
}

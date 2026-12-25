//! Standard protein substitution matrices and Karlin-Altschul statistical parameters.

use crate::alphabet::{ascii_to_ncbistdaa, AA_SIZE};

#[derive(Clone, Copy, Debug)]
pub struct KarlinParams {
    pub lambda_ungap: f64,
    pub k_ungap: f64,
    pub h_ungap: f64,
    pub lambda_gap: f64,
    pub k_gap: f64,
    pub h_gap: f64,
    pub alpha_gap: f64,
    pub beta_gap: f64,
    pub a_gap: f64,
    pub sigma_gap: f64,
    pub default_gap_open: i32,
    pub default_gap_extend: i32,
}

/// Return standard BLAST+ Karlin-Altschul ungapped & gapped parameters for (matrix, gap_open, gap_extend).
/// Values match published Altschul et al. (1997, 2001) / NCBI BLAST+ parameter tables.
pub fn matrix_karlin_params(matrix_name: &str, gap_open: i32, gap_extend: i32) -> KarlinParams {
    let m = matrix_name.to_ascii_uppercase();
    match m.as_str() {
        "BLOSUM62" => {
            let (lg, kg, hg, a, alpha, sigma) = match (gap_open, gap_extend) {
                (11, 1) => (0.267, 0.0410, 0.140, 1.90, 42.6, 43.6),
                (10, 1) => (0.243, 0.0290, 0.100, 2.50, 72.0, 74.0),
                (12, 1) => (0.281, 0.0570, 0.180, 1.50, 27.0, 28.0),
                (9, 2) => (0.279, 0.0580, 0.190, 1.50, 25.0, 26.0),
                (10, 2) => (0.291, 0.0750, 0.230, 1.30, 18.0, 19.0),
                (11, 2) => (0.297, 0.0820, 0.270, 1.10, 14.0, 15.0),
                (13, 1) => (0.292, 0.0710, 0.230, 1.20, 18.0, 19.0),
                _ => (0.267, 0.0410, 0.140, 1.90, 42.6, 43.6),
            };
            KarlinParams {
                lambda_ungap: 0.3176,
                k_ungap: 0.134,
                h_ungap: 0.4012,
                lambda_gap: lg,
                k_gap: kg,
                h_gap: hg,
                alpha_gap: alpha,
                beta_gap: -30.0,
                a_gap: a,
                sigma_gap: sigma,
                default_gap_open: 11,
                default_gap_extend: 1,
            }
        }
        "BLOSUM45" => KarlinParams {
            lambda_ungap: 0.2291,
            k_ungap: 0.0924,
            h_ungap: 0.2514,
            lambda_gap: 0.195,
            k_gap: 0.032,
            h_gap: 0.10,
            alpha_gap: 37.0,
            beta_gap: -35.0,
            a_gap: 1.95,
            sigma_gap: 38.0,
            default_gap_open: 14,
            default_gap_extend: 2,
        },
        "BLOSUM50" => KarlinParams {
            lambda_ungap: 0.2318,
            k_ungap: 0.112,
            h_ungap: 0.336,
            lambda_gap: 0.208,
            k_gap: 0.041,
            h_gap: 0.14,
            alpha_gap: 33.0,
            beta_gap: -30.0,
            a_gap: 1.50,
            sigma_gap: 34.0,
            default_gap_open: 13,
            default_gap_extend: 2,
        },
        "BLOSUM80" => KarlinParams {
            lambda_ungap: 0.3430,
            k_ungap: 0.177,
            h_ungap: 0.657,
            lambda_gap: 0.299,
            k_gap: 0.074,
            h_gap: 0.38,
            alpha_gap: 11.0,
            beta_gap: -15.0,
            a_gap: 0.79,
            sigma_gap: 12.0,
            default_gap_open: 10,
            default_gap_extend: 1,
        },
        "BLOSUM90" => KarlinParams {
            lambda_ungap: 0.3345,
            k_ungap: 0.191,
            h_ungap: 0.785,
            lambda_gap: 0.302,
            k_gap: 0.088,
            h_gap: 0.49,
            alpha_gap: 8.5,
            beta_gap: -12.0,
            a_gap: 0.62,
            sigma_gap: 9.0,
            default_gap_open: 10,
            default_gap_extend: 1,
        },
        "PAM30" => KarlinParams {
            lambda_ungap: 0.3400,
            k_ungap: 0.283,
            h_ungap: 1.754,
            lambda_gap: 0.294,
            k_gap: 0.11,
            h_gap: 0.87,
            alpha_gap: 4.5,
            beta_gap: -8.0,
            a_gap: 0.34,
            sigma_gap: 5.0,
            default_gap_open: 9,
            default_gap_extend: 1,
        },
        "PAM70" => KarlinParams {
            lambda_ungap: 0.3345,
            k_ungap: 0.229,
            h_ungap: 1.027,
            lambda_gap: 0.291,
            k_gap: 0.075,
            h_gap: 0.46,
            alpha_gap: 9.0,
            beta_gap: -14.0,
            a_gap: 0.63,
            sigma_gap: 10.0,
            default_gap_open: 10,
            default_gap_extend: 1,
        },
        "PAM250" => KarlinParams {
            lambda_ungap: 0.2252,
            k_ungap: 0.0868,
            h_ungap: 0.2223,
            lambda_gap: 0.171,
            k_gap: 0.020,
            h_gap: 0.06,
            alpha_gap: 65.0,
            beta_gap: -40.0,
            a_gap: 2.85,
            sigma_gap: 66.0,
            default_gap_open: 14,
            default_gap_extend: 2,
        },
        _ => KarlinParams {
            lambda_ungap: 0.3176,
            k_ungap: 0.134,
            h_ungap: 0.4012,
            lambda_gap: 0.267,
            k_gap: 0.0410,
            h_gap: 0.140,
            alpha_gap: 42.6,
            beta_gap: -30.0,
            a_gap: 1.90,
            sigma_gap: 43.6,
            default_gap_open: 11,
            default_gap_extend: 1,
        },
    }
}

/// Standard BLOSUM62 28x28 matrix indexed by NCBIstdaa (used for fallback scores & makeprofiledb).
pub fn blosum62_table() -> [[i32; AA_SIZE]; AA_SIZE] {
    const ORDER: &[u8] = b"ARNDCQEGHILKMFPSTWYVBZX*";
    #[rustfmt::skip]
    const ROWS: [[i32; 24]; 24] = [
        [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-4], // A
        [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-4], // R
        [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-4], // N
        [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-4], // D
        [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4], // C
        [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-4], // Q
        [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4], // E
        [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-4], // G
        [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-4], // H
        [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-4], // I
        [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-4], // L
        [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-4], // K
        [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-4], // M
        [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-4], // F
        [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-4], // P
        [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-4], // S
        [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-4], // T
        [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-4], // W
        [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-4], // Y
        [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-4], // V
        [-2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-4], // B
        [-1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4], // Z
        [ 0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-4], // X
        [-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1], // *
    ];
    let mut t = [[-1i32; AA_SIZE]; AA_SIZE];
    for (i, row) in t.iter_mut().enumerate().take(AA_SIZE) {
        row[0] = -32768;
        if i == 0 {
            row.fill(-32768);
        }
    }
    for (ri, &rc) in ORDER.iter().enumerate() {
        let a = ascii_to_ncbistdaa(rc) as usize;
        for (ci, &cc) in ORDER.iter().enumerate() {
            let b = ascii_to_ncbistdaa(cc) as usize;
            t[a][b] = ROWS[ri][ci];
        }
    }
    // U (selenocysteine) ~ C, O (pyrrolysine) ~ K, J (I/L) ~ avg(I,L)
    let c_idx = ascii_to_ncbistdaa(b'C') as usize;
    let k_idx = ascii_to_ncbistdaa(b'K') as usize;
    let i_idx = ascii_to_ncbistdaa(b'I') as usize;
    let l_idx = ascii_to_ncbistdaa(b'L') as usize;
    let u_idx = ascii_to_ncbistdaa(b'U') as usize;
    let o_idx = ascii_to_ncbistdaa(b'O') as usize;
    let j_idx = ascii_to_ncbistdaa(b'J') as usize;
    #[allow(clippy::needless_range_loop)]
    for x in 1..AA_SIZE {
        t[u_idx][x] = t[c_idx][x];
        t[x][u_idx] = t[x][c_idx];
        t[o_idx][x] = t[k_idx][x];
        t[x][o_idx] = t[x][k_idx];
        t[j_idx][x] = (t[i_idx][x] + t[l_idx][x]) / 2;
        t[x][j_idx] = t[j_idx][x];
    }
    t[u_idx][u_idx] = t[c_idx][c_idx];
    t[o_idx][o_idx] = t[k_idx][k_idx];
    t[j_idx][j_idx] = 3;
    t
}

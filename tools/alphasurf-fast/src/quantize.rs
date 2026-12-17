//! Discrete per-residue surface codebook quantization:
//! - `alphasurf_code64` (directory with `center.npy` + `centroids.npy`):
//!   `x = fp16->fp32(v) - center; x /= ||x||; code = argmin_c ||x - c||^2` (int8, -1 for buried/masked)
//! - `alphasurf_k512` (single `.npy` without center):
//!   `code = argmin_c ||v - c||^2` (int16, -1 for buried/masked)

use crate::cpu_engine::alphasurf_cpu_sgemm_nt;
use crate::weights::Codebook;

pub fn quantize_residues(
    residue_embeddings: &[f32], // [n_res, dim] (NaN rows for buried residues)
    residue_n_points: &[i32],
    plddt: &[f32],
    codebook: &Codebook,
    min_plddt: Option<f32>,
    round_fp16: bool,
) -> Vec<i16> {
    let dim = codebook.dim;
    let n_res = residue_embeddings.len() / dim;
    let k = codebook.k;
    let centroids = &codebook.centroids;
    let cnorm2 = &codebook.centroid_norm_sq;

    let mut codes = vec![-1i16; n_res];
    if n_res == 0 || k == 0 {
        return codes;
    }

    let mut valid_rows: Vec<usize> = Vec::with_capacity(n_res);
    let mut x_buf: Vec<f32> = Vec::with_capacity(n_res * dim);
    let mut x = vec![0.0f32; dim];

    for r in 0..n_res {
        if residue_n_points.get(r).copied().unwrap_or(0) <= 0 {
            continue;
        }
        if let Some(thresh) = min_plddt {
            let p = plddt.get(r).copied().unwrap_or(f32::NAN);
            if !(p >= thresh) {
                continue;
            }
        }
        let v = &residue_embeddings[r * dim..(r + 1) * dim];
        let mut all_finite = true;
        for &val in v {
            if !val.is_finite() {
                all_finite = false;
                break;
            }
        }
        if !all_finite {
            continue;
        }

        if let Some(center) = &codebook.center {
            let mut n2 = 0.0f64;
            for i in 0..dim {
                let vi = if round_fp16 {
                    half::f16::from_f32(v[i]).to_f32()
                } else {
                    v[i]
                };
                let d = vi - center[i];
                x[i] = d;
                n2 += (d as f64) * (d as f64);
            }
            let norm = n2.sqrt();
            if !(norm > 0.0) {
                continue;
            }
            let inv = (1.0 / norm.max(1e-12)) as f32;
            for i in 0..dim {
                x[i] *= inv;
            }
        } else {
            for i in 0..dim {
                x[i] = if round_fp16 {
                    half::f16::from_f32(v[i]).to_f32()
                } else {
                    v[i]
                };
            }
        }

        valid_rows.push(r);
        x_buf.extend_from_slice(&x);
    }

    let n_valid = valid_rows.len();
    if n_valid == 0 {
        return codes;
    }

    let mut dots = vec![0.0f32; n_valid * k];
    unsafe {
        alphasurf_cpu_sgemm_nt(
            n_valid as i32,
            k as i32,
            dim as i32,
            x_buf.as_ptr(),
            dim as i32,
            centroids.as_ptr(),
            dim as i32,
            dots.as_mut_ptr(),
            k as i32,
        );
    }
    for (vi, &r) in valid_rows.iter().enumerate() {
        let drow = &dots[vi * k..(vi + 1) * k];
        let mut best_k = 0usize;
        let mut best_dist = f32::INFINITY;
        for c in 0..k {
            let d = cnorm2[c] - 2.0 * drow[c];
            if d < best_dist {
                best_dist = d;
                best_k = c;
            }
        }
        codes[r] = best_k as i16;
    }

    codes
}

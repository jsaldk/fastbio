use crate::cpu_engine::slae_cpu_sgemm_nt;
use crate::weights::Codebook;

/// Assign discrete codebook class per residue.
/// Matches standard SLAE code64 quantization (`preprocess` + `nearest` + `classes`)
/// when `codebook.center` is Some, and raw squared-L2 (`slae_k512_v1.npy`) when `center` is None.
/// Returns `-1` for non-finite vectors, zero-norm centered vectors, or when `min_plddt` is set
/// and `plddt[r]` is NaN or `< min_plddt`.
pub fn quantize_residues(
    residue_embeddings: &[f32], // [n_res, 128]
    plddt: &[f32],
    codebook: &Codebook,
    min_plddt: Option<f32>,
) -> Vec<i16> {
    let dim = codebook.dim;
    debug_assert_eq!(dim, 128);
    let n_res = residue_embeddings.len() / dim;
    let k = codebook.k;
    let centroids = &codebook.centroids;
    let cnorm2 = &codebook.centroid_norm_sq;

    let mut codes = vec![-1i16; n_res];
    if n_res == 0 || k == 0 {
        return codes;
    }

    // Collect valid preprocessed rows into contiguous [n_valid, 128] buffer
    let mut valid_rows: Vec<usize> = Vec::with_capacity(n_res);
    let mut x_buf: Vec<f32> = Vec::with_capacity(n_res * 128);
    let mut x = [0.0f32; 128];

    for r in 0..n_res {
        if let Some(thresh) = min_plddt {
            let p = plddt.get(r).copied().unwrap_or(f32::NAN);
            if !(p >= thresh) {
                continue;
            }
        }
        let v = &residue_embeddings[r * 128..(r + 1) * 128];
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
            let mut n2 = 0.0f32;
            for i in 0..128 {
                let d = v[i] - center[i];
                x[i] = d;
                n2 += d * d;
            }
            let norm = n2.sqrt();
            if !(norm > 0.0) {
                continue;
            }
            let inv = 1.0 / norm.max(1e-12);
            for i in 0..128 {
                x[i] *= inv;
            }
        } else {
            x.copy_from_slice(v);
        }

        valid_rows.push(r);
        x_buf.extend_from_slice(&x);
    }

    let n_valid = valid_rows.len();
    if n_valid == 0 {
        return codes;
    }

    if n_valid >= 16 {
        // Batched OpenBLAS SGEMM: dots[n_valid, K] = x_buf[n_valid, 128] @ centroids[K, 128]^T
        let mut dots = vec![0.0f32; n_valid * k];
        unsafe {
            slae_cpu_sgemm_nt(
                n_valid as i32,
                k as i32,
                128,
                x_buf.as_ptr(),
                128,
                centroids.as_ptr(),
                128,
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
    } else {
        for (vi, &r) in valid_rows.iter().enumerate() {
            let xr = &x_buf[vi * 128..(vi + 1) * 128];
            let mut best_k = 0usize;
            let mut best_dist = f32::INFINITY;
            for c in 0..k {
                let crow = &centroids[c * 128..(c + 1) * 128];
                let mut dot = 0.0f32;
                for i in 0..128 {
                    dot += xr[i] * crow[i];
                }
                let d = cnorm2[c] - 2.0 * dot;
                if d < best_dist {
                    best_dist = d;
                    best_k = c;
                }
            }
            codes[r] = best_k as i16;
        }
    }

    codes
}

use crate::grm::{tri_idx, GrmData};
use crate::linalg::{pval_chi2_1df, syev_desc_par, SpinBarrier};
use crate::plink::{bed_row_dosage_stats, decode_a1_dosage, read_pheno, PlinkData};
use crate::simd::{dot_f64_8lane, gemm_nt_f64};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};

pub struct MlmaResult {
    pub n_common: usize,
    pub n_snps: usize,
    pub vg: f64,
    pub ve: f64,
    pub h2: f64,
    pub logl_reml: f64,
}

/// Exact eigen-rotated 1D REML variance component estimation for y = mu*1 + g + e,
/// g ~ N(0, V_g * A), e ~ N(0, V_e * I), where `evals` are eigenvalues of A.
fn fit_reml_1d(evals: &[f64], y_t: &[f64], one_t: &[f64]) -> (f64, f64, f64) {
    let n = evals.len();
    let df = (n - 1) as f64;

    // Negative 2*logL_REML (up to additive constant) as a function of log_delta = ln(V_e / V_g)
    let eval_obj = |log_delta: f64| -> (f64, f64, f64) {
        let delta = log_delta.exp();
        let mut s_11 = 0.0f64;
        let mut s_1y = 0.0f64;
        let mut logdet_v = 0.0f64;
        for i in 0..n {
            let v_i = (evals[i] + delta).max(1e-12);
            let w_i = 1.0 / v_i;
            s_11 += w_i * one_t[i] * one_t[i];
            s_1y += w_i * one_t[i] * y_t[i];
            logdet_v += v_i.ln();
        }
        let mu = s_1y / s_11;
        let mut s_yy = 0.0f64;
        for i in 0..n {
            let v_i = (evals[i] + delta).max(1e-12);
            let r_i = y_t[i] - mu * one_t[i];
            s_yy += (r_i * r_i) / v_i;
        }
        let vg = (s_yy / df).max(1e-18);
        let ve = delta * vg;
        let neg2logl = df * vg.ln() + logdet_v + s_11.ln() + df;
        (neg2logl, vg, ve)
    };

    // Coarse grid search over log(delta) in [-12, 12]
    let grid_n = 96usize;
    let lo_all = -12.0f64;
    let hi_all = 12.0f64;
    let mut best_ld = 0.0f64;
    let mut best_obj = f64::INFINITY;
    let mut best_vg = 0.0f64;
    let mut best_ve = 0.0f64;

    for g in 0..=grid_n {
        let ld = lo_all + (hi_all - lo_all) * (g as f64 / grid_n as f64);
        let (obj, vg, ve) = eval_obj(ld);
        if obj < best_obj {
            best_obj = obj;
            best_ld = ld;
            best_vg = vg;
            best_ve = ve;
        }
    }

    // Golden-section refinement around best grid point
    let step = (hi_all - lo_all) / grid_n as f64;
    let mut a = (best_ld - step).max(lo_all);
    let mut b = (best_ld + step).min(hi_all);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = eval_obj(c).0;
    let mut fd = eval_obj(d).0;
    for _ in 0..60 {
        if (b - a).abs() < 1e-9 {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = eval_obj(c).0;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = eval_obj(d).0;
        }
    }
    let final_ld = 0.5 * (a + b);
    let (obj_f, vg_f, ve_f) = eval_obj(final_ld);
    if obj_f <= best_obj {
        best_obj = obj_f;
        best_vg = vg_f;
        best_ve = ve_f;
    }

    // Check pure-error boundary (V_g = 0, ordinary variance)
    let mut sum_y = 0.0f64;
    for i in 0..n {
        sum_y += one_t[i] * y_t[i];
    }
    let mu0 = sum_y / (n as f64);
    let mut ss0 = 0.0f64;
    for i in 0..n {
        let r = y_t[i] - mu0 * one_t[i];
        ss0 += r * r;
    }
    let ve0 = (ss0 / df).max(1e-18);
    let obj0 = df * ve0.ln() + (n as f64).ln() + df;
    if obj0 < best_obj {
        return (0.0, ve0, -0.5 * obj0);
    }

    (best_vg, best_ve, -0.5 * best_obj)
}

/// Run exact mixed linear model association (MLMA) using eigen-rotated REML + blocked GLS scan.
pub fn run_mlma(
    plink: &PlinkData,
    grm: &GrmData,
    pheno_path: &str,
    mpheno: usize,
    maf_min: f64,
    autosome_only: bool,
    out_prefix: &str,
    n_threads: usize,
    simd_level: i32,
) -> Result<MlmaResult, String> {
    let pheno_map = read_pheno(pheno_path, mpheno)?;
    if pheno_map.is_empty() {
        return Err(format!("no valid phenotype values found in [{}]", pheno_path));
    }

    // Build index maps for PLINK and GRM
    let mut grm_idx: HashMap<(&str, &str), usize> = HashMap::with_capacity(grm.n);
    for (i, (fid, iid)) in grm.ids.iter().enumerate() {
        grm_idx.insert((fid.as_str(), iid.as_str()), i);
    }

    let mut common_plink = Vec::new();
    let mut common_grm = Vec::new();
    let mut y = Vec::new();

    for (pi, fam) in plink.fam.iter().enumerate() {
        let key = (fam.fid.as_str(), fam.iid.as_str());
        if let (Some(&gi), Some(&pv)) = (
            grm_idx.get(&key),
            pheno_map.get(&(fam.fid.clone(), fam.iid.clone())),
        ) {
            common_plink.push(pi);
            common_grm.push(gi);
            y.push(pv);
        }
    }

    let n = common_plink.len();
    if n < 3 {
        return Err(format!(
            "fewer than 3 common individuals between bfile, GRM, and phenotype (found {})",
            n
        ));
    }

    // Extract dense symmetric sub-GRM for matched individuals
    let mut a_sub = vec![0.0f64; n * n];
    for i in 0..n {
        let gi = common_grm[i];
        for j in 0..=i {
            let gj = common_grm[j];
            let (hi, lo) = if gi >= gj { (gi, gj) } else { (gj, gi) };
            let v = grm.grm[tri_idx(hi, lo)];
            a_sub[i * n + j] = v;
            a_sub[j * n + i] = v;
        }
    }

    // Eigendecomposition of sub-GRM: A = Q diag(d) Q^T
    let (evals, q_col) = syev_desc_par(&a_sub, n, n_threads, simd_level);

    // Compute Q^T y and Q^T 1
    let mut y_t = vec![0.0f64; n];
    let mut one_t = vec![0.0f64; n];
    for c in 0..n {
        let qcol = &q_col[c * n..(c + 1) * n];
        let mut sy = 0.0f64;
        let mut s1 = 0.0f64;
        for i in 0..n {
            sy += qcol[i] * y[i];
            s1 += qcol[i];
        }
        y_t[c] = sy;
        one_t[c] = s1;
    }

    // Exact 1D REML variance components
    let (vg, ve, logl_reml) = fit_reml_1d(&evals, &y_t, &one_t);
    let total_v = vg + ve;
    let h2 = if total_v > 0.0 { vg / total_v } else { 0.0 };

    // Precompute whitened basis: U = diag(1 / sqrt(vg*d_i + ve)) * Q^T
    // Store U row-major with rows padded to multiple of 8 for exact 8-lane dot products.
    let n_pad = (n + 7) & !7;
    let mut u_rows = vec![0.0f64; n * n_pad];
    let mut y_tilde = vec![0.0f64; n_pad];
    let mut one_tilde = vec![0.0f64; n_pad];

    for c in 0..n {
        let inv_sd = 1.0 / (vg * evals[c] + ve).max(1e-12).sqrt();
        y_tilde[c] = y_t[c] * inv_sd;
        one_tilde[c] = one_t[c] * inv_sd;
        let qcol = &q_col[c * n..(c + 1) * n];
        let dst = &mut u_rows[c * n_pad..c * n_pad + n];
        for i in 0..n {
            dst[i] = qcol[i] * inv_sd;
        }
    }

    // Project out intercept from y_tilde: r_y = y_tilde - (one_tilde . y_tilde / ||one_tilde||^2) * one_tilde
    let o_dot_o = dot_f64_8lane(&one_tilde, &one_tilde, simd_level);
    let o_dot_y = dot_f64_8lane(&one_tilde, &y_tilde, simd_level);
    let mu_hat = o_dot_y / o_dot_o;
    let mut r_y = vec![0.0f64; n_pad];
    for c in 0..n {
        r_y[c] = y_tilde[c] - mu_hat * one_tilde[c];
    }

    // Precompute exact GLS projection vector in original sample space:
    // Notice x_tilde^T r_y = (U x)^T r_y = x^T (U^T r_y) = x^T p_y!
    // So we compute b, se, p using blocked GEMM `U * X_block^T` for xVx = ||r_x||^2 and `r_x . r_y` (exact GLS!).
    let mlma_path = format!("{}.mlma", out_prefix);
    let f = File::create(&mlma_path).map_err(|e| format!("cannot create [{}]: {}", mlma_path, e))?;
    let mut writer = BufWriter::with_capacity(1 << 20, f);
    writeln!(writer, "Chr\tSNP\tbp\tA1\tA2\tFreq\tb\tse\tp")
        .map_err(|e| format!("write error [{}]: {}", mlma_path, e))?;

    let bps = plink.bed_bytes_per_snp;
    let common_is_identity = common_plink.len() == plink.fam.len()
        && common_plink.iter().enumerate().all(|(i, &pi)| pi == i);

    // Parallel SNP pre-screening (exact same filtering and order as sequential scan).
    let m_total = plink.bim.len();
    let screen_threads = n_threads.max(1).min(m_total.max(1));
    let selected_snps: Vec<(usize, f64, f64)> = if screen_threads <= 1 || m_total < 2048 {
        screen_mlma_snps_range(
            plink,
            &common_plink,
            common_is_identity,
            autosome_only,
            maf_min,
            0,
            m_total,
        )
    } else {
        let chunk = (m_total + screen_threads - 1) / screen_threads;
        let cp_ref = &common_plink;
        let mut parts: Vec<Vec<(usize, f64, f64)>> = Vec::with_capacity(screen_threads);
        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(screen_threads);
            for t in 0..screen_threads {
                let m0 = t * chunk;
                if m0 >= m_total {
                    break;
                }
                let m1 = (m0 + chunk).min(m_total);
                handles.push(sc.spawn(move || {
                    screen_mlma_snps_range(
                        plink,
                        cp_ref,
                        common_is_identity,
                        autosome_only,
                        maf_min,
                        m0,
                        m1,
                    )
                }));
            }
            for h in handles {
                parts.push(h.join().unwrap());
            }
        });
        let total_sel: usize = parts.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total_sel);
        for mut p in parts {
            out.append(&mut p);
        }
        out
    };

    const BS: usize = 256; // SNPs per block
    const MACRO_BATCH: usize = 16384; // Bounded output stats buffer (~384 KiB)
    let mut x_block = vec![0.0f64; BS * n_pad];
    let mut xt_block = vec![0.0f64; n * BS];
    let mut stats_batch: Vec<(f64, f64, f64)> = Vec::new();
    let mut n_snps_written = 0usize;

    let threads = n_threads.max(1).min(n);

    let mut macro_start = 0usize;
    while macro_start < selected_snps.len() {
        let macro_end = (macro_start + MACRO_BATCH).min(selected_snps.len());
        let batch_slice = &selected_snps[macro_start..macro_end];
        let batch_len = batch_slice.len();
        stats_batch.resize(batch_len, (0.0, 0.0, 0.0));

        if threads <= 1 || n < 64 {
            let mut o_dot_x_buf = [0.0f64; BS];
            let mut x_dot_x_buf = [0.0f64; BS];
            let mut x_dot_ry_buf = [0.0f64; BS];
            let mut blk = 0usize;
            while blk < batch_len {
                let b_cnt = (batch_len - blk).min(BS);
                for slot in 0..b_cnt {
                    let (m, mean_2p, _) = batch_slice[blk + slot];
                    let row = &plink.bed_data[m * bps..(m + 1) * bps];
                    let dst = &mut x_block[slot * n_pad..(slot + 1) * n_pad];
                    decode_mlma_snp(row, &common_plink, common_is_identity, n, mean_2p, dst);
                    dst[n..n_pad].fill(0.0);
                }

                gemm_nt_f64(
                    &u_rows,
                    n_pad,
                    &x_block[..b_cnt * n_pad],
                    n_pad,
                    n,
                    b_cnt,
                    n_pad,
                    &mut xt_block[..n * b_cnt],
                    b_cnt,
                    simd_level,
                );

                o_dot_x_buf[..b_cnt].fill(0.0);
                x_dot_x_buf[..b_cnt].fill(0.0);
                x_dot_ry_buf[..b_cnt].fill(0.0);
                for c in 0..n {
                    let row = &xt_block[c * b_cnt..(c + 1) * b_cnt];
                    let oc = one_tilde[c];
                    let ryc = r_y[c];
                    for s in 0..b_cnt {
                        let xc = row[s];
                        o_dot_x_buf[s] += oc * xc;
                        x_dot_x_buf[s] += xc * xc;
                        x_dot_ry_buf[s] += xc * ryc;
                    }
                }
                for s in 0..b_cnt {
                    stats_batch[blk + s] = (o_dot_x_buf[s], x_dot_x_buf[s], x_dot_ry_buf[s]);
                }
                blk += b_cnt;
            }
        } else {
            // Single persistent worker pool across all BS=256 blocks in this macro-batch:
            // parallel BED decode -> barrier -> parallel GEMM -> barrier -> parallel exact-order c=0..n reduction.
            let n_workers = threads;
            let barrier = SpinBarrier::new(n_workers);
            let u_ref = &u_rows;
            let one_ref = &one_tilde;
            let ry_ref = &r_y;
            let bed_ref = &plink.bed_data;
            let cp_ref = &common_plink;
            let xb_ptr = x_block.as_mut_ptr() as usize;
            let xt_ptr = xt_block.as_mut_ptr() as usize;
            let st_ptr = stats_batch.as_mut_ptr() as usize;

            let row_chunk = (n + n_workers - 1) / n_workers;

            std::thread::scope(|sc| {
                for tid in 0..n_workers {
                    let b_ref = &barrier;
                    let r0 = (tid * row_chunk).min(n);
                    let r1 = (r0 + row_chunk).min(n);
                    sc.spawn(move || {
                        let mut local_gen = 0usize;
                        let mut o_local = [0.0f64; BS];
                        let mut x_local = [0.0f64; BS];
                        let mut r_local = [0.0f64; BS];

                        let mut blk = 0usize;
                        while blk < batch_len {
                            let b_cnt = (batch_len - blk).min(BS);
                            let s0 = tid * b_cnt / n_workers;
                            let s1 = (tid + 1) * b_cnt / n_workers;

                            // 1. Parallel BED decode for SNPs s0..s1
                            for slot in s0..s1 {
                                let (m, mean_2p, _) = batch_slice[blk + slot];
                                let row = &bed_ref[m * bps..(m + 1) * bps];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (xb_ptr as *mut f64).add(slot * n_pad),
                                        n_pad,
                                    )
                                };
                                decode_mlma_snp(row, cp_ref, common_is_identity, n, mean_2p, dst);
                                dst[n..n_pad].fill(0.0);
                            }
                            b_ref.wait(&mut local_gen);

                            // 2. Parallel GEMM for rows r0..r1
                            if r0 < r1 {
                                let rows = r1 - r0;
                                let xb_ro = unsafe {
                                    std::slice::from_raw_parts(
                                        xb_ptr as *const f64,
                                        b_cnt * n_pad,
                                    )
                                };
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (xt_ptr as *mut f64).add(r0 * b_cnt),
                                        rows * b_cnt,
                                    )
                                };
                                gemm_nt_f64(
                                    &u_ref[r0 * n_pad..r1 * n_pad],
                                    n_pad,
                                    xb_ro,
                                    n_pad,
                                    rows,
                                    b_cnt,
                                    n_pad,
                                    dst,
                                    b_cnt,
                                    simd_level,
                                );
                            }
                            b_ref.wait(&mut local_gen);

                            // 3. Parallel exact-order (c = 0..n) reduction for SNPs s0..s1
                            let scnt = s1 - s0;
                            if scnt > 0 {
                                o_local[..scnt].fill(0.0);
                                x_local[..scnt].fill(0.0);
                                r_local[..scnt].fill(0.0);
                                let xt_ro = unsafe {
                                    std::slice::from_raw_parts(xt_ptr as *const f64, n * b_cnt)
                                };
                                for c in 0..n {
                                    let row = &xt_ro[c * b_cnt + s0..c * b_cnt + s1];
                                    let oc = one_ref[c];
                                    let ryc = ry_ref[c];
                                    for k in 0..scnt {
                                        let xc = row[k];
                                        o_local[k] += oc * xc;
                                        x_local[k] += xc * xc;
                                        r_local[k] += xc * ryc;
                                    }
                                }
                                for k in 0..scnt {
                                    unsafe {
                                        *((st_ptr as *mut (f64, f64, f64)).add(blk + s0 + k)) =
                                            (o_local[k], x_local[k], r_local[k]);
                                    }
                                }
                            }
                            b_ref.wait(&mut local_gen);

                            blk += b_cnt;
                        }
                    });
                }
            });
        }

        // Write exact GLS association stats for this macro-batch
        for (idx, &(snp_idx, _, freq)) in batch_slice.iter().enumerate() {
            let (o_dot_x, x_dot_x, x_dot_ry) = stats_batch[idx];
            let xvx = x_dot_x - (o_dot_x * o_dot_x) / o_dot_o;
            let bim = &plink.bim[snp_idx];
            if xvx <= 1e-18 || !xvx.is_finite() {
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{}\t{}\t{:.6}\tNA\tNA\tNA",
                    bim.chr, bim.snp, bim.bp, bim.a1, bim.a2, freq
                )
                .map_err(|e| format!("write error [{}]: {}", mlma_path, e))?;
            } else {
                let b = x_dot_ry / xvx;
                let se = 1.0 / xvx.sqrt();
                let chi2 = (b * b) * xvx;
                let p = pval_chi2_1df(chi2);
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.7}\t{:.7}\t{:.6e}",
                    bim.chr, bim.snp, bim.bp, bim.a1, bim.a2, freq, b, se, p
                )
                .map_err(|e| format!("write error [{}]: {}", mlma_path, e))?;
            }
            n_snps_written += 1;
        }

        macro_start = macro_end;
    }

    Ok(MlmaResult {
        n_common: n,
        n_snps: n_snps_written,
        vg,
        ve,
        h2,
        logl_reml,
    })
}

fn screen_mlma_snps_range(
    plink: &PlinkData,
    common_plink: &[usize],
    common_is_identity: bool,
    autosome_only: bool,
    maf_min: f64,
    m0: usize,
    m1: usize,
) -> Vec<(usize, f64, f64)> {
    let bps = plink.bed_bytes_per_snp;
    let n = common_plink.len();
    let mut out = Vec::with_capacity(m1 - m0);
    for m in m0..m1 {
        let bim = &plink.bim[m];
        if autosome_only && !bim.is_autosome {
            continue;
        }
        let row = &plink.bed_data[m * bps..(m + 1) * bps];
        let (sum, cnt) = if common_is_identity {
            bed_row_dosage_stats(row, n)
        } else {
            let mut s = 0u64;
            let mut c = 0u64;
            for &pi in common_plink {
                let code = (row[pi >> 2] >> ((pi & 3) * 2)) & 0x03;
                if code != 1 {
                    s += decode_a1_dosage(code) as u64;
                    c += 1;
                }
            }
            (s, c)
        };
        if cnt == 0 {
            continue;
        }
        let mean_2p = (sum as f64) / (cnt as f64);
        let freq = 0.5 * mean_2p;
        let maf = freq.min(1.0 - freq);
        if maf < maf_min || freq <= 0.0 || freq >= 1.0 {
            continue;
        }
        out.push((m, mean_2p, freq));
    }
    out
}

#[inline]
fn decode_mlma_snp(
    row: &[u8],
    common_plink: &[usize],
    common_is_identity: bool,
    n: usize,
    mean_2p: f64,
    dst: &mut [f64],
) {
    let lut = [2.0 - mean_2p, 0.0, 1.0 - mean_2p, 0.0 - mean_2p];
    if common_is_identity {
        let full_bytes = n >> 2;
        for b_idx in 0..full_bytes {
            let byte = row[b_idx];
            let base = b_idx << 2;
            dst[base] = lut[(byte & 3) as usize];
            dst[base + 1] = lut[((byte >> 2) & 3) as usize];
            dst[base + 2] = lut[((byte >> 4) & 3) as usize];
            dst[base + 3] = lut[((byte >> 6) & 3) as usize];
        }
        let rem = n & 3;
        if rem != 0 {
            let byte = row[full_bytes];
            let base = full_bytes << 2;
            for k in 0..rem {
                dst[base + k] = lut[((byte >> (k * 2)) & 3) as usize];
            }
        }
    } else {
        for (li, &pi) in common_plink.iter().enumerate() {
            let code = (row[pi >> 2] >> ((pi & 3) * 2)) & 0x03;
            dst[li] = lut[code as usize];
        }
    }
}

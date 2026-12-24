// Statistical engine for cuffdiff-fast:
// - Library normalization (geometric / quartile / classic-fpkm)
// - Overdispersion curve fitting (pooled / per-condition / blind / poisson)
// - Two-sided Wald / negative-binomial DE test + erfc p-value
// - Benjamini-Hochberg FDR q-value
// - Jensen-Shannon isoform switching test

use crate::cxb::SampleAbundance;
use crate::gtf::Reference;
use crate::quant::{cuffdiff_simd_js_distance, cuffdiff_simd_mean_var};

#[derive(Clone, Debug)]
pub struct DiffRow {
    pub test_id: String,
    pub gene_id: String,
    pub gene_name: String,
    pub locus: String,
    pub sample_1: String,
    pub sample_2: String,
    pub status: &'static str,
    pub value_1: f64,
    pub value_2: f64,
    pub log2_fc: f64,
    pub test_stat: f64,
    pub p_value: f64,
    pub q_value: f64,
    pub significant: bool,
}

#[derive(Clone, Debug)]
pub struct SplicingRow {
    pub test_id: String,
    pub gene_id: String,
    pub gene_name: String,
    pub locus: String,
    pub sample_1: String,
    pub sample_2: String,
    pub status: &'static str,
    pub value_1: f64,
    pub value_2: f64,
    pub js_dist: f64,
    pub test_stat: f64,
    pub p_value: f64,
    pub q_value: f64,
    pub significant: bool,
}

#[derive(Clone, Debug)]
pub struct CondFeatureStats {
    pub fpkm: f64,
    pub conf_lo: f64,
    pub conf_hi: f64,
    pub count: f64,
    pub count_var: f64,
    pub count_uncert_var: f64,
    pub count_disp_var: f64,
    pub status: &'static str,
}

pub struct NormalizedDataset {
    pub size_factors: Vec<f64>,   // per flat sample
    pub total_frags: Vec<f64>,    // per flat sample (compatible or total)
    pub tx_fpkm: Vec<Vec<f64>>,   // [sample][tx]
    pub gene_fpkm: Vec<Vec<f64>>, // [sample][gene]
    pub tx_norm: Vec<Vec<f64>>,   // [sample][tx] internal_scaled_frags
    pub gene_norm: Vec<Vec<f64>>, // [sample][gene] internal_scaled_frags
}

fn median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[m]
    } else {
        0.5 * (vals[m - 1] + vals[m])
    }
}

fn quantile(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = q * (vals.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

pub fn normalize_samples(
    reference: &Reference,
    samples: &[SampleAbundance],
    method: &str,
    use_total_hits: bool,
) -> NormalizedDataset {
    let n_s = samples.len();
    let n_tx = reference.transcripts.len();
    let n_g = reference.genes.len();

    let raw_totals: Vec<f64> = samples
        .iter()
        .map(|s| {
            let v = if use_total_hits {
                s.total_mapped_fragments
            } else {
                s.compatible_fragments
            };
            v.max(1.0)
        })
        .collect();

    let mut size_factors = vec![1.0; n_s];

    match method {
        "geometric" => {
            // DESeq median-of-ratios across samples using gene counts.
            let mut log_geom = vec![0.0; n_g];
            let mut valid = vec![false; n_g];
            for g in 0..n_g {
                let mut ok = true;
                let mut s = 0.0;
                for si in 0..n_s {
                    let c = samples[si].gene_counts[g];
                    if c <= 0.0 {
                        ok = false;
                        break;
                    }
                    s += c.ln();
                }
                if ok {
                    valid[g] = true;
                    log_geom[g] = s / n_s as f64;
                }
            }
            for si in 0..n_s {
                let mut ratios = Vec::new();
                for g in 0..n_g {
                    if valid[g] {
                        ratios.push((samples[si].gene_counts[g].ln() - log_geom[g]).exp());
                    }
                }
                if !ratios.is_empty() {
                    let m = median(&mut ratios);
                    if m > 0.0 && m.is_finite() {
                        size_factors[si] = m;
                    }
                }
            }
            // Rescale so geometric mean of size factors is 1.0 (preserves count scale).
            let gm = (size_factors.iter().map(|x| x.max(1e-9).ln()).sum::<f64>() / n_s.max(1) as f64).exp();
            if gm > 0.0 && gm.is_finite() {
                for sf in &mut size_factors {
                    *sf /= gm;
                }
            }
        }
        "quartile" => {
            let mut q75 = vec![1.0; n_s];
            for si in 0..n_s {
                let mut nz: Vec<f64> = samples[si]
                    .gene_counts
                    .iter()
                    .copied()
                    .filter(|&c| c > 0.0)
                    .collect();
                if !nz.is_empty() {
                    q75[si] = quantile(&mut nz, 0.75).max(1e-9);
                }
            }
            let mean_q = q75.iter().sum::<f64>() / n_s.max(1) as f64;
            for si in 0..n_s {
                size_factors[si] = (q75[si] / mean_q).max(1e-9);
            }
        }
        _ => {
            // classic-fpkm
            let mean_tot = raw_totals.iter().sum::<f64>() / n_s.max(1) as f64;
            for si in 0..n_s {
                size_factors[si] = (raw_totals[si] / mean_tot).max(1e-9);
            }
        }
    }

    let mut tx_norm = vec![vec![0.0; n_tx]; n_s];
    let mut gene_norm = vec![vec![0.0; n_g]; n_s];
    let mut tx_fpkm = vec![vec![0.0; n_tx]; n_s];
    let mut gene_fpkm = vec![vec![0.0; n_g]; n_s];

    let mean_total = raw_totals.iter().sum::<f64>() / n_s.max(1) as f64;

    for si in 0..n_s {
        let sf = size_factors[si];
        let denom_n = if method == "classic-fpkm" {
            raw_totals[si]
        } else {
            mean_total
        };
        for t in 0..n_tx {
            let c = samples[si].tx_counts[t];
            let norm_c = c / sf;
            tx_norm[si][t] = norm_c;
            let eff = samples[si].tx_eff_len[t].max(1.0);
            tx_fpkm[si][t] = 1e9 * norm_c / (eff * denom_n);
        }
        for (gi, g) in reference.genes.iter().enumerate() {
            let mut gn = 0.0;
            let mut gf = 0.0;
            for &ti in &g.tx_indices {
                gn += tx_norm[si][ti];
                gf += tx_fpkm[si][ti];
            }
            gene_norm[si][gi] = gn;
            gene_fpkm[si][gi] = gf;
        }
    }

    NormalizedDataset {
        size_factors,
        total_frags: raw_totals,
        tx_fpkm,
        gene_fpkm,
        tx_norm,
        gene_norm,
    }
}

/// Fitted empirical overdispersion model: Var(mu) = max(mu, mu + alpha(mu) * mu^2).
#[derive(Clone, Debug)]
pub struct DispersionModel {
    pub pooled_alpha: f64,
    pub log_mu: Vec<f64>,
    pub log_alpha: Vec<f64>,
}

impl DispersionModel {
    pub fn poisson() -> Self {
        Self {
            pooled_alpha: 0.0,
            log_mu: Vec::new(),
            log_alpha: Vec::new(),
        }
    }

    pub fn fit_from_pairs(pairs: &[(f64, f64)]) -> Self {
        let mut alphas = Vec::new();
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for &(mu, var) in pairs {
            if mu < 2.0 {
                continue;
            }
            let a = ((var - mu) / (mu * mu)).max(1e-4).min(10.0);
            alphas.push(a);
            pts.push((mu.ln(), a.ln()));
        }
        if pts.is_empty() {
            return Self::poisson();
        }
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let pooled_alpha = median(&mut alphas);

        // Build smooth binned dispersion curve (up to 16 quantile bins).
        let n_bins = (pts.len() / 20).clamp(1, 16);
        let bin_sz = (pts.len() + n_bins - 1) / n_bins;
        let mut log_mu = Vec::with_capacity(n_bins);
        let mut log_alpha = Vec::with_capacity(n_bins);
        for chunk in pts.chunks(bin_sz) {
            let mut xs: Vec<f64> = chunk.iter().map(|p| p.0).collect();
            let mut ys: Vec<f64> = chunk.iter().map(|p| p.1).collect();
            log_mu.push(median(&mut xs));
            log_alpha.push(median(&mut ys));
        }

        // Enforce gentle non-increasing dispersion with mean (typical NB RNA-seq trend).
        for i in 1..log_alpha.len() {
            if log_alpha[i] > log_alpha[i - 1] {
                log_alpha[i] = 0.5 * (log_alpha[i] + log_alpha[i - 1]);
            }
        }

        Self {
            pooled_alpha,
            log_mu,
            log_alpha,
        }
    }

    pub fn eval_variance(&self, mu: f64) -> f64 {
        if mu <= 0.0 {
            return 0.0;
        }
        if self.log_mu.is_empty() {
            return mu;
        }
        let lm = mu.ln();
        let la = if lm <= self.log_mu[0] {
            self.log_alpha[0]
        } else if lm >= *self.log_mu.last().unwrap() {
            *self.log_alpha.last().unwrap()
        } else {
            let mut val = self.log_alpha[0];
            for w in 0..self.log_mu.len() - 1 {
                if lm >= self.log_mu[w] && lm <= self.log_mu[w + 1] {
                    let span = (self.log_mu[w + 1] - self.log_mu[w]).max(1e-9);
                    let t = (lm - self.log_mu[w]) / span;
                    val = self.log_alpha[w] * (1.0 - t) + self.log_alpha[w + 1] * t;
                    break;
                }
            }
            val
        };
        let alpha = la.exp().max(0.0);
        (mu + alpha * mu * mu).max(mu)
    }
}

/// High-accuracy complementary error function (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
pub fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    if x >= 0.0 {
        (1.0 - y).clamp(0.0, 2.0)
    } else {
        (1.0 + y).clamp(0.0, 2.0)
    }
}

pub fn two_sided_normal_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    erfc_approx(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

pub fn benjamini_hochberg(pvals: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let m = pvals.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<(usize, f64)> = pvals.to_vec();
    order.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut q = vec![1.0; m];
    let mut run_min = 1.0_f64;
    for i in (0..m).rev() {
        let rank = (i + 1) as f64;
        let val = (order[i].1 * m as f64 / rank).min(1.0);
        if val < run_min {
            run_min = val;
        }
        q[i] = run_min;
    }
    order
        .into_iter()
        .zip(q.into_iter())
        .map(|((orig, _), qv)| (orig, qv))
        .collect()
}

pub fn compute_dispersion_models(
    n_conds: usize,
    cond_samples: &[Vec<usize>],
    norm_counts: &[Vec<f64>],
    n_features: usize,
    method: &str,
) -> Vec<DispersionModel> {
    if method == "poisson" {
        return (0..n_conds).map(|_| DispersionModel::poisson()).collect();
    }

    if method == "blind" {
        let mut pairs = Vec::with_capacity(n_features);
        let mut buf = Vec::with_capacity(norm_counts.len());
        for f in 0..n_features {
            buf.clear();
            for s in 0..norm_counts.len() {
                buf.push(norm_counts[s][f]);
            }
            let (mut mu, mut var) = (0.0, 0.0);
            unsafe { cuffdiff_simd_mean_var(buf.len() as u32, buf.as_ptr(), &mut mu, &mut var) };
            pairs.push((mu, var));
        }
        let m = DispersionModel::fit_from_pairs(&pairs);
        return (0..n_conds).map(|_| m.clone()).collect();
    }

    let mut per_cond_pairs: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_conds];
    let mut pooled_pairs = Vec::new();
    let mut buf = Vec::new();

    for c in 0..n_conds {
        let reps = &cond_samples[c];
        if reps.len() < 2 {
            continue;
        }
        for f in 0..n_features {
            buf.clear();
            for &si in reps {
                buf.push(norm_counts[si][f]);
            }
            let (mut mu, mut var) = (0.0, 0.0);
            unsafe { cuffdiff_simd_mean_var(buf.len() as u32, buf.as_ptr(), &mut mu, &mut var) };
            per_cond_pairs[c].push((mu, var));
            pooled_pairs.push((mu, var));
        }
    }

    let pooled = DispersionModel::fit_from_pairs(&pooled_pairs);
    if method == "per-condition" {
        (0..n_conds)
            .map(|c| {
                if per_cond_pairs[c].len() >= 10 {
                    DispersionModel::fit_from_pairs(&per_cond_pairs[c])
                } else {
                    pooled.clone()
                }
            })
            .collect()
    } else {
        (0..n_conds).map(|_| pooled.clone()).collect()
    }
}

pub fn summarize_condition_features(
    n_features: usize,
    cond_samples: &[Vec<usize>],
    norm_counts: &[Vec<f64>],
    fpkms: &[Vec<f64>],
    boot_vars: &[&[f64]],
    size_factors: &[f64],
    disp_models: &[DispersionModel],
    min_align_count: f64,
) -> Vec<Vec<CondFeatureStats>> {
    let n_conds = cond_samples.len();
    let mut out = vec![Vec::with_capacity(n_features); n_conds];
    let mut buf_c = Vec::new();
    let mut buf_f = Vec::new();

    for c in 0..n_conds {
        let reps = &cond_samples[c];
        let n_r = reps.len().max(1) as f64;
        for f in 0..n_features {
            buf_c.clear();
            buf_f.clear();
            let mut uvar_sum = 0.0;
            for &si in reps {
                buf_c.push(norm_counts[si][f]);
                buf_f.push(fpkms[si][f]);
                let sf = size_factors[si].max(1e-9);
                uvar_sum += boot_vars[si][f] / (sf * sf);
            }
            let (mut mu_c, mut _sample_var_c) = (0.0, 0.0);
            let (mut mu_f, mut var_f) = (0.0, 0.0);
            unsafe {
                cuffdiff_simd_mean_var(buf_c.len() as u32, buf_c.as_ptr(), &mut mu_c, &mut _sample_var_c);
                cuffdiff_simd_mean_var(buf_f.len() as u32, buf_f.as_ptr(), &mut mu_f, &mut var_f);
            }
            let disp_var = disp_models[c].eval_variance(mu_c);
            let uncert_var = uvar_sum / n_r;
            let total_var = disp_var + uncert_var;
            let se_f = (var_f / n_r).sqrt();
            let status = if mu_c * n_r < min_align_count && mu_f <= 0.0 {
                "LOWDATA"
            } else {
                "OK"
            };
            out[c].push(CondFeatureStats {
                fpkm: mu_f,
                conf_lo: (mu_f - 2.0 * se_f).max(0.0),
                conf_hi: mu_f + 2.0 * se_f,
                count: mu_c,
                count_var: total_var,
                count_uncert_var: uncert_var,
                count_disp_var: disp_var,
                status,
            });
        }
    }
    out
}

pub fn run_de_tests(
    labels: &[String],
    cond_samples: &[Vec<usize>],
    stats: &[Vec<CondFeatureStats>],
    meta: &[(String, String, String, String)], // (test_id, gene_id, gene_name, locus)
    time_series: bool,
    min_align_count: f64,
    fdr: f64,
) -> Vec<DiffRow> {
    let n_conds = labels.len();
    let pairs: Vec<(usize, usize)> = if time_series {
        (0..n_conds.saturating_sub(1)).map(|i| (i, i + 1)).collect()
    } else {
        let mut p = Vec::new();
        for i in 0..n_conds {
            for j in (i + 1)..n_conds {
                p.push((i, j));
            }
        }
        p
    };

    let mut rows = Vec::with_capacity(pairs.len() * meta.len());
    let mut testable: Vec<(usize, f64)> = Vec::new();

    for &(c1, c2) in &pairs {
        let r1 = cond_samples[c1].len().max(1) as f64;
        let r2 = cond_samples[c2].len().max(1) as f64;
        for (fi, (test_id, gene_id, gene_name, locus)) in meta.iter().enumerate() {
            let s1 = &stats[c1][fi];
            let s2 = &stats[c2][fi];
            let raw_sum = s1.count * r1 + s2.count * r2;
            let status = if raw_sum < min_align_count {
                "NOTEST"
            } else if s1.fpkm <= 0.0 && s2.fpkm <= 0.0 {
                "NOTEST"
            } else {
                "OK"
            };

            let log2_fc = if s1.fpkm <= 0.0 && s2.fpkm <= 0.0 {
                0.0
            } else if s1.fpkm <= 0.0 {
                f64::INFINITY
            } else if s2.fpkm <= 0.0 {
                f64::NEG_INFINITY
            } else {
                (s2.fpkm / s1.fpkm).log2()
            };

            let (test_stat, p_val) = if status == "OK" {
                let mu1 = s1.count.max(0.5);
                let mu2 = s2.count.max(0.5);
                let v1 = (s1.count_var.max(mu1)) / r1;
                let v2 = (s2.count_var.max(mu2)) / r2;
                let se_log = (v1 / (mu1 * mu1) + v2 / (mu2 * mu2)).sqrt();
                let z = if se_log > 0.0 && se_log.is_finite() {
                    (mu2 / mu1).ln() / se_log
                } else {
                    0.0
                };
                (z, two_sided_normal_p(z))
            } else {
                (0.0, 1.0)
            };

            let row_idx = rows.len();
            if status == "OK" {
                testable.push((row_idx, p_val));
            }
            rows.push(DiffRow {
                test_id: test_id.clone(),
                gene_id: gene_id.clone(),
                gene_name: gene_name.clone(),
                locus: locus.clone(),
                sample_1: labels[c1].clone(),
                sample_2: labels[c2].clone(),
                status,
                value_1: s1.fpkm,
                value_2: s2.fpkm,
                log2_fc,
                test_stat,
                p_value: p_val,
                q_value: 1.0,
                significant: false,
            });
        }
    }

    for (ri, qv) in benjamini_hochberg(&testable) {
        rows[ri].q_value = qv;
        rows[ri].significant = rows[ri].status == "OK" && qv < fdr;
    }

    rows
}

pub fn run_splicing_tests(
    reference: &Reference,
    labels: &[String],
    cond_samples: &[Vec<usize>],
    tx_stats: &[Vec<CondFeatureStats>],
    time_series: bool,
    min_align_count: f64,
    fdr: f64,
) -> Vec<SplicingRow> {
    let n_conds = labels.len();
    let pairs: Vec<(usize, usize)> = if time_series {
        (0..n_conds.saturating_sub(1)).map(|i| (i, i + 1)).collect()
    } else {
        let mut p = Vec::new();
        for i in 0..n_conds {
            for j in (i + 1)..n_conds {
                p.push((i, j));
            }
        }
        p
    };

    let mut rows = Vec::new();
    let mut testable = Vec::new();

    for &(c1, c2) in &pairs {
        let r1 = cond_samples[c1].len().max(1) as f64;
        let r2 = cond_samples[c2].len().max(1) as f64;
        for g in &reference.genes {
            if g.tx_indices.len() < 2 {
                continue;
            }
            let mut p = Vec::with_capacity(g.tx_indices.len());
            let mut q = Vec::with_capacity(g.tx_indices.len());
            let mut s1_tot = 0.0;
            let mut s2_tot = 0.0;
            let mut cnt1_tot = 0.0;
            let mut cnt2_tot = 0.0;
            for &ti in &g.tx_indices {
                p.push(tx_stats[c1][ti].fpkm);
                q.push(tx_stats[c2][ti].fpkm);
                s1_tot += tx_stats[c1][ti].fpkm;
                s2_tot += tx_stats[c2][ti].fpkm;
                cnt1_tot += tx_stats[c1][ti].count * r1;
                cnt2_tot += tx_stats[c2][ti].count * r2;
            }
            let status = if cnt1_tot + cnt2_tot >= min_align_count && s1_tot > 0.0 && s2_tot > 0.0 {
                "OK"
            } else {
                "NOTEST"
            };
            let js = if status == "OK" {
                unsafe { cuffdiff_simd_js_distance(p.len() as u32, p.as_ptr(), q.as_ptr()) }
            } else {
                0.0
            };
            let (z, pval) = if status == "OK" {
                // Effective sample size scaled conservatively by inverse overdispersion.
                let n_eff = ((cnt1_tot * cnt2_tot) / (cnt1_tot + cnt2_tot).max(1.0)).min(200.0);
                let stat = js * (2.0 * n_eff).sqrt();
                (stat, two_sided_normal_p(stat))
            } else {
                (0.0, 1.0)
            };
            let ri = rows.len();
            if status == "OK" {
                testable.push((ri, pval));
            }
            rows.push(SplicingRow {
                test_id: g.gene_id.clone(),
                gene_id: g.gene_id.clone(),
                gene_name: g.gene_name.clone(),
                locus: g.locus_str(),
                sample_1: labels[c1].clone(),
                sample_2: labels[c2].clone(),
                status,
                value_1: s1_tot,
                value_2: s2_tot,
                js_dist: js,
                test_stat: z,
                p_value: pval,
                q_value: 1.0,
                significant: false,
            });
        }
    }

    for (ri, qv) in benjamini_hochberg(&testable) {
        rows[ri].q_value = qv;
        rows[ri].significant = rows[ri].status == "OK" && qv < fdr;
    }

    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{cuffdiff_simd_em_locus, select_simd};

    #[test]
    fn test_erfc_and_normal_p() {
        assert!((two_sided_normal_p(0.0) - 1.0).abs() < 1e-6);
        assert!((two_sided_normal_p(1.959964) - 0.05).abs() < 1e-4);
        assert!(two_sided_normal_p(5.0) < 1e-6);
    }

    #[test]
    fn test_benjamini_hochberg() {
        let pvals = vec![(0, 0.001), (1, 0.02), (2, 0.5), (3, 0.01)];
        let q = benjamini_hochberg(&pvals);
        let mut map = vec![0.0; 4];
        for (i, qv) in q {
            map[i] = qv;
        }
        assert!((map[0] - 0.004).abs() < 1e-9);
        assert!((map[3] - 0.02).abs() < 1e-9);
        assert!((map[1] - 0.0266666667).abs() < 1e-6);
        assert!((map[2] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_dispersion_model_floor() {
        let dm = DispersionModel::fit_from_pairs(&[(10.0, 25.0), (100.0, 2500.0), (1000.0, 150000.0)]);
        assert!(dm.eval_variance(10.0) >= 10.0);
        assert!(dm.eval_variance(100.0) > 100.0);
        assert_eq!(DispersionModel::poisson().eval_variance(42.0), 42.0);
    }

    #[test]
    fn test_simd_em_and_js_parity() {
        let eff_len = [1000.0, 2000.0, 1500.0];
        let ec_counts = [120.0, 80.0, 200.0];
        let ec_offsets = [0u32, 1, 2, 5];
        let ec_tx_idx = [0u32, 1, 0, 1, 2];

        let mut a_s = [0.0; 3];
        let mut c_s = [0.0; 3];
        let mut sc = [0.0; 6];
        select_simd("scalar").unwrap();
        unsafe {
            cuffdiff_simd_em_locus(
                3, 3, eff_len.as_ptr(), ec_counts.as_ptr(), ec_offsets.as_ptr(),
                ec_tx_idx.as_ptr(), 5000, 1e-7, a_s.as_mut_ptr(), c_s.as_mut_ptr(), sc.as_mut_ptr(),
            );
        }
        let p = [0.7, 0.2, 0.1];
        let q = [0.2, 0.5, 0.3];
        let js_s = unsafe { cuffdiff_simd_js_distance(3, p.as_ptr(), q.as_ptr()) };

        let mut a_a = [0.0; 3];
        let mut c_a = [0.0; 3];
        select_simd("auto").unwrap();
        unsafe {
            cuffdiff_simd_em_locus(
                3, 3, eff_len.as_ptr(), ec_counts.as_ptr(), ec_offsets.as_ptr(),
                ec_tx_idx.as_ptr(), 5000, 1e-7, a_a.as_mut_ptr(), c_a.as_mut_ptr(), sc.as_mut_ptr(),
            );
        }
        let js_a = unsafe { cuffdiff_simd_js_distance(3, p.as_ptr(), q.as_ptr()) };

        for i in 0..3 {
            assert!((a_s[i] - a_a[i]).abs() < 1e-12);
            assert!((c_s[i] - c_a[i]).abs() < 1e-12);
        }
        assert!((js_s - js_a).abs() < 1e-12);
        assert!(js_s > 0.3 && js_s < 0.7);
    }
}


use crate::index::KallistoIndex;
use crate::kmer::hash64;
use crate::pseudo::{PseudoResult, MAX_FRAG_LEN};
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::thread;

const MIN_ROUNDS: usize = 50;
const MAX_ROUNDS: usize = 10_000;
const ALPHA_CHANGE_LIMIT: f64 = 1e-2;
const COMP_ALPHA_CHANGE: f64 = 1e-4;
const ALPHA_LIMIT: f64 = 1e-7;

pub struct EmResult {
    pub eff_lens: Vec<f64>,
    pub est_counts: Vec<f64>,
    pub tpm: Vec<f64>,
    pub mean_fl: f64,
    pub rounds: usize,
}

pub fn compute_fld_pmf(
    single: bool,
    frag_len: Option<f64>,
    sd: Option<f64>,
    empirical_fld: &[u64],
) -> (Vec<f64>, f64) {
    let mut pmf = vec![0.0f64; MAX_FRAG_LEN];
    if single {
        let mean = frag_len.unwrap_or(200.0);
        let sigma = sd.unwrap_or(20.0).max(1e-6);
        let inv_2var = 0.5 / (sigma * sigma);
        let mut sum = 0.0f64;
        for (l, p) in pmf.iter_mut().enumerate().take(MAX_FRAG_LEN).skip(1) {
            let d = (l as f64) - mean;
            let w = (-d * d * inv_2var).exp();
            *p = w;
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let mut mean_out = 0.0;
            for (l, p) in pmf.iter_mut().enumerate().take(MAX_FRAG_LEN).skip(1) {
                *p *= inv;
                mean_out += (l as f64) * *p;
            }
            return (pmf, mean_out);
        }
        return (pmf, mean);
    }

    let total: u64 = empirical_fld.iter().sum();
    if total > 0 {
        let inv = 1.0 / (total as f64);
        let mut mean_out = 0.0;
        for l in 1..MAX_FRAG_LEN.min(empirical_fld.len()) {
            let p = (empirical_fld[l] as f64) * inv;
            pmf[l] = p;
            mean_out += (l as f64) * p;
        }
        (pmf, mean_out)
    } else if let (Some(mean), Some(sigma)) = (frag_len, sd) {
        compute_fld_pmf(true, Some(mean), Some(sigma), empirical_fld)
    } else {
        (pmf, 0.0)
    }
}

pub fn compute_eff_lens(target_lens: &[u32], pmf: &[f64]) -> Vec<f64> {
    let mut cum_p = vec![0.0f64; MAX_FRAG_LEN];
    let mut cum_lp = vec![0.0f64; MAX_FRAG_LEN];
    for l in 1..MAX_FRAG_LEN {
        cum_p[l] = cum_p[l - 1] + pmf[l];
        cum_lp[l] = cum_lp[l - 1] + (l as f64) * pmf[l];
    }

    let mut eff = Vec::with_capacity(target_lens.len());
    for &len in target_lens {
        let l_idx = (len as usize).min(MAX_FRAG_LEN - 1);
        let denom = cum_p[l_idx];
        let eff_len = if denom > 0.0 {
            let mean_l = cum_lp[l_idx] / denom;
            ((len as f64) - mean_l + 1.0).max(1.0)
        } else {
            (len as f64) + 1.0
        };
        eff.push(eff_len);
    }
    eff
}

fn apply_bias_correction(
    index: &KallistoIndex,
    base_eff_lens: &[f64],
    initial_counts: &[f64],
    obs_hex: &[u64; 4096],
) -> Vec<f64> {
    let obs_total: u64 = obs_hex.iter().sum();
    if obs_total == 0 {
        return base_eff_lens.to_vec();
    }

    let mut bg_hex = [1.0f64; 4096];
    let num_targets = index.num_targets();
    let target_lens = index.target_lens();
    let target_offs = index.target_seq_offsets();

    for t in 0..num_targets {
        let rho = if base_eff_lens[t] > 0.0 {
            initial_counts[t] / base_eff_lens[t]
        } else {
            0.0
        };
        if rho <= 1e-9 {
            continue;
        }
        let len = target_lens[t] as usize;
        if len < 6 {
            continue;
        }
        let off = target_offs[t];
        let n_pos = len - 5;
        for p in 0..n_pos {
            let hex = index.get_target_kmer_fwd(off + p as u64, 6) as usize;
            bg_hex[hex & 4095] += rho;
        }
    }

    let fg_sum: f64 = obs_hex.iter().map(|&c| (c as f64) + 1.0).sum();
    let bg_sum: f64 = bg_hex.iter().sum();
    let mut weights = [1.0f64; 4096];
    for i in 0..4096 {
        let p_fg = ((obs_hex[i] as f64) + 1.0) / fg_sum;
        let p_bg = bg_hex[i] / bg_sum;
        weights[i] = (p_fg / p_bg).clamp(0.05, 20.0);
    }

    let mut bias_eff = Vec::with_capacity(num_targets);
    for t in 0..num_targets {
        let len = target_lens[t] as usize;
        let base = base_eff_lens[t];
        if len < 6 || base <= 1.0 {
            bias_eff.push(base);
            continue;
        }
        let off = target_offs[t];
        let n_pos = len - 5;
        let mut wsum = 0.0f64;
        for p in 0..n_pos {
            let hex = index.get_target_kmer_fwd(off + p as u64, 6) as usize;
            wsum += weights[hex & 4095];
        }
        let mean_w = wsum / (n_pos as f64);
        bias_eff.push((base * mean_w).max(1.0));
    }
    bias_eff
}

/// Connected-component decomposed EM:
/// Multi-transcript ECs split cleanly into independent gene-level connected components,
/// so each tiny component (typically 2-8 isoforms) runs in L1 cache and stops as soon as
/// it converges, avoiding wasted rounds on already-converged genes!
struct CompDesc {
    tx_start: usize,
    tx_len: usize,
    ec_start: usize,
    ec_len: usize,
}

struct CompactEm {
    num_targets: usize,
    uniq_counts: Vec<f64>,
    /// Global transcript IDs ordered by connected component (`0..M`)
    comp_txs: Vec<u32>,
    /// Multi-ECs ordered by connected component; `ec_orig_idx[i]` maps to index in `multi_counts`
    ec_orig_idx: Vec<usize>,
    /// CSR over component-local transcript indices (`0..comp.tx_len`)
    ec_offsets: Vec<usize>,
    ec_local_txs: Vec<u32>,
    multi_counts: Vec<f64>,
    comps: Vec<CompDesc>,
}

impl CompactEm {
    fn from_pseudo(index: &KallistoIndex, pseudo: &PseudoResult) -> Self {
        let num_targets = index.num_targets();
        let mut uniq_counts = vec![0.0f64; num_targets];
        let mut raw_ec_offsets = Vec::new();
        let mut raw_ec_txs = Vec::new();
        let mut multi_counts = Vec::new();
        raw_ec_offsets.push(0);

        for (ec_id, &cnt) in pseudo.static_ec_counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let sl = index.ec_slice(ec_id as u32);
            if sl.len() == 1 {
                uniq_counts[sl[0] as usize] += cnt as f64;
            } else if !sl.is_empty() {
                raw_ec_txs.extend_from_slice(sl);
                raw_ec_offsets.push(raw_ec_txs.len());
                multi_counts.push(cnt as f64);
            }
        }
        for (txs, cnt) in &pseudo.dynamic_ecs {
            if *cnt == 0 {
                continue;
            }
            if txs.len() == 1 {
                uniq_counts[txs[0] as usize] += *cnt as f64;
            } else if !txs.is_empty() {
                raw_ec_txs.extend_from_slice(txs);
                raw_ec_offsets.push(raw_ec_txs.len());
                multi_counts.push(*cnt as f64);
            }
        }

        let n_multi = multi_counts.len();
        if n_multi == 0 {
            return Self {
                num_targets,
                uniq_counts,
                comp_txs: Vec::new(),
                ec_orig_idx: Vec::new(),
                ec_offsets: vec![0],
                ec_local_txs: Vec::new(),
                multi_counts,
                comps: Vec::new(),
            };
        }

        // Map global tx -> dense active tx ID `0..M`
        let mut g2a = vec![u32::MAX; num_targets];
        let mut active_txs: Vec<u32> = Vec::new();
        for &g in &raw_ec_txs {
            if g2a[g as usize] == u32::MAX {
                g2a[g as usize] = active_txs.len() as u32;
                active_txs.push(g);
            }
        }
        let m = active_txs.len();

        // Build adjacency list: active_tx -> multi-ECs containing it
        let mut tx_ec_deg = vec![0usize; m];
        for &g in &raw_ec_txs {
            tx_ec_deg[g2a[g as usize] as usize] += 1;
        }
        let mut tx_ec_off = vec![0usize; m + 1];
        for i in 0..m {
            tx_ec_off[i + 1] = tx_ec_off[i] + tx_ec_deg[i];
        }
        let mut tx_ec_adj = vec![0u32; tx_ec_off[m]];
        let mut cursor = tx_ec_off[..m].to_vec();
        for e in 0..n_multi {
            for &g in &raw_ec_txs[raw_ec_offsets[e]..raw_ec_offsets[e + 1]] {
                let a = g2a[g as usize] as usize;
                tx_ec_adj[cursor[a]] = e as u32;
                cursor[a] += 1;
            }
        }

        // BFS connected components
        let mut visited_tx = vec![false; m];
        let mut visited_ec = vec![false; n_multi];
        let mut a2local = vec![0u32; m];
        let mut queue_tx: Vec<usize> = Vec::new();
        let mut comp_txs: Vec<u32> = Vec::with_capacity(m);
        let mut ec_orig_idx: Vec<usize> = Vec::with_capacity(n_multi);
        let mut ec_offsets: Vec<usize> = Vec::with_capacity(n_multi + 1);
        ec_offsets.push(0);
        let mut ec_local_txs: Vec<u32> = Vec::with_capacity(raw_ec_txs.len());
        let mut comps: Vec<CompDesc> = Vec::new();

        for start_a in 0..m {
            if visited_tx[start_a] {
                continue;
            }
            let tx_start = comp_txs.len();
            let ec_start = ec_orig_idx.len();

            visited_tx[start_a] = true;
            queue_tx.clear();
            queue_tx.push(start_a);
            let mut q_head = 0usize;

            while q_head < queue_tx.len() {
                let a = queue_tx[q_head];
                q_head += 1;
                let local_id = (comp_txs.len() - tx_start) as u32;
                a2local[a] = local_id;
                comp_txs.push(active_txs[a]);

                for &ec_u32 in &tx_ec_adj[tx_ec_off[a]..tx_ec_off[a + 1]] {
                    let e = ec_u32 as usize;
                    if !visited_ec[e] {
                        visited_ec[e] = true;
                        ec_orig_idx.push(e);
                        for &g in &raw_ec_txs[raw_ec_offsets[e]..raw_ec_offsets[e + 1]] {
                            let nb = g2a[g as usize] as usize;
                            if !visited_tx[nb] {
                                visited_tx[nb] = true;
                                queue_tx.push(nb);
                            }
                        }
                    }
                }
            }

            let tx_len = comp_txs.len() - tx_start;
            let ec_len = ec_orig_idx.len() - ec_start;
            for &e in &ec_orig_idx[ec_start..ec_start + ec_len] {
                for &g in &raw_ec_txs[raw_ec_offsets[e]..raw_ec_offsets[e + 1]] {
                    let a = g2a[g as usize] as usize;
                    ec_local_txs.push(a2local[a]);
                }
                ec_offsets.push(ec_local_txs.len());
            }

            comps.push(CompDesc {
                tx_start,
                tx_len,
                ec_start,
                ec_len,
            });
        }

        Self {
            num_targets,
            uniq_counts,
            comp_txs,
            ec_orig_idx,
            ec_offsets,
            ec_local_txs,
            multi_counts,
            comps,
        }
    }

    fn run_em(
        &self,
        inv_eff_global: &[f64],
        uniq_global: &[f64],
        multi_counts: &[f64],
        out_counts: &mut Vec<f64>,
    ) -> usize {
        let n_targets = self.num_targets;
        out_counts.clear();
        out_counts.extend_from_slice(uniq_global);

        if self.comps.is_empty() {
            for a in out_counts.iter_mut() {
                if *a < ALPHA_LIMIT {
                    *a = 0.0;
                }
            }
            return MIN_ROUNDS;
        }

        let init_a = 1.0f64 / (n_targets.max(1) as f64);
        let mut inv_eff_c: Vec<f64> = Vec::with_capacity(32);
        let mut uniq_c: Vec<f64> = Vec::with_capacity(32);
        let mut alpha: Vec<f64> = Vec::with_capacity(32);
        let mut p_c: Vec<f64> = Vec::with_capacity(32);
        let mut next_alpha: Vec<f64> = Vec::with_capacity(32);
        let mut ec_cnt_c: Vec<f64> = Vec::with_capacity(32);
        let mut max_rounds = MIN_ROUNDS;

        // Solve each connected component independently in L1 cache!
        for comp in &self.comps {
            let m = comp.tx_len;
            inv_eff_c.clear();
            uniq_c.clear();
            alpha.clear();
            p_c.clear();
            next_alpha.resize(m, 0.0);

            for i in 0..m {
                let gi = self.comp_txs[comp.tx_start + i] as usize;
                let ie = inv_eff_global[gi];
                inv_eff_c.push(ie);
                uniq_c.push(uniq_global[gi]);
                alpha.push(init_a);
                p_c.push(init_a * ie);
            }

            ec_cnt_c.clear();
            let mut has_any_ec = false;
            for j in 0..comp.ec_len {
                let c = multi_counts[self.ec_orig_idx[comp.ec_start + j]];
                ec_cnt_c.push(c);
                if c > 0.0 {
                    has_any_ec = true;
                }
            }
            if !has_any_ec {
                continue;
            }

            let mut rounds = 0usize;
            for r in 0..MAX_ROUNDS {
                next_alpha.copy_from_slice(&uniq_c);

                for j in 0..comp.ec_len {
                    let cnt = unsafe { *ec_cnt_c.get_unchecked(j) };
                    if cnt == 0.0 {
                        continue;
                    }
                    let e_global = comp.ec_start + j;
                    let s = unsafe { *self.ec_offsets.get_unchecked(e_global) };
                    let end = unsafe { *self.ec_offsets.get_unchecked(e_global + 1) };
                    let slice = unsafe { self.ec_local_txs.get_unchecked(s..end) };

                    if slice.len() == 2 {
                        let i0 = unsafe { *slice.get_unchecked(0) } as usize;
                        let i1 = unsafe { *slice.get_unchecked(1) } as usize;
                        let p0 = unsafe { *p_c.get_unchecked(i0) };
                        let p1 = unsafe { *p_c.get_unchecked(i1) };
                        let denom = p0 + p1;
                        if denom > 0.0 {
                            let scale = cnt / denom;
                            unsafe {
                                *next_alpha.get_unchecked_mut(i0) += p0 * scale;
                                *next_alpha.get_unchecked_mut(i1) += p1 * scale;
                            }
                        }
                    } else {
                        let mut denom = 0.0f64;
                        for &ti in slice {
                            denom += unsafe { *p_c.get_unchecked(ti as usize) };
                        }
                        if denom > 0.0 {
                            let scale = cnt / denom;
                            for &ti in slice {
                                let idx = ti as usize;
                                unsafe {
                                    *next_alpha.get_unchecked_mut(idx) +=
                                        *p_c.get_unchecked(idx) * scale;
                                }
                            }
                        }
                    }
                }

                rounds = r + 1;
                let mut converged = rounds >= MIN_ROUNDS;
                if converged {
                    for i in 0..m {
                        let na = unsafe { *next_alpha.get_unchecked(i) };
                        if na > ALPHA_CHANGE_LIMIT {
                            let old = unsafe { *alpha.get_unchecked(i) };
                            if (na - old).abs() / na > COMP_ALPHA_CHANGE {
                                converged = false;
                                break;
                            }
                        }
                    }
                }

                std::mem::swap(&mut alpha, &mut next_alpha);
                if converged {
                    break;
                }
                for i in 0..m {
                    unsafe {
                        *p_c.get_unchecked_mut(i) =
                            *alpha.get_unchecked(i) * *inv_eff_c.get_unchecked(i);
                    }
                }
            }
            if rounds > max_rounds {
                max_rounds = rounds;
            }

            for (i, &gi_u32) in self.comp_txs[comp.tx_start..comp.tx_start + m]
                .iter()
                .enumerate()
            {
                out_counts[gi_u32 as usize] = alpha[i];
            }
        }

        for a in out_counts.iter_mut() {
            if *a < ALPHA_LIMIT {
                *a = 0.0;
            }
        }
        max_rounds
    }
}

pub fn counts_to_tpm(counts: &[f64], eff_lens: &[f64]) -> Vec<f64> {
    let mut rho = Vec::with_capacity(counts.len());
    let mut sum = 0.0f64;
    for (&c, &el) in counts.iter().zip(eff_lens.iter()) {
        let r = if el > 0.0 { c / el } else { 0.0 };
        rho.push(r);
        sum += r;
    }
    if sum > 0.0 {
        let scale = 1e6 / sum;
        for r in &mut rho {
            *r *= scale;
        }
    } else {
        rho.fill(0.0);
    }
    rho
}

/* =========================== Fast Exact Multinomial Sampler =========================== */

struct Rng64(u64);

impl Rng64 {
    fn from_seed(seed: u64, stream: u64) -> Self {
        let s = hash64(seed ^ stream.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        Self(if s == 0 { 0x9e37_79b9_7f4a_7c15 } else { s })
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-16, 1.0 - 1e-16)
    }
}

#[inline]
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = C[0];
    for (i, &coeff) in C.iter().enumerate().skip(1) {
        sum += coeff / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

fn sample_binomial(rng: &mut Rng64, n: u64, p: f64) -> u64 {
    if n == 0 || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    let flip = p > 0.5;
    let pp = if flip { 1.0 - p } else { p };
    let q = 1.0 - pp;
    let np = (n as f64) * pp;

    let res = if np < 10.0 {
        let r = pp / q;
        let g = ((n + 1) as f64) * r;
        let mut f = q.powf(n as f64);
        let mut u = rng.next_f64();
        let mut x = 0u64;
        while u > f && x < n {
            u -= f;
            x += 1;
            f *= g / (x as f64) - r;
            if f <= 0.0 {
                break;
            }
        }
        x
    } else {
        let fm = np + pp;
        let m = fm.floor() as i64;
        let p1 = (2.195 * (np * q).sqrt() - 4.6 * q).floor() + 0.5;
        let xm = (m as f64) + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + m as f64);
        let a1 = (fm - xl) / (fm - xl * pp);
        let lambda_l = a1 * (1.0 + 0.5 * a1);
        let a2 = (xr - fm) / (xr * q);
        let lambda_r = a2 * (1.0 + 0.5 * a2);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / lambda_l;
        let p4 = p3 + c / lambda_r;

        let n_i64 = n as i64;
        let log_n_fact = ln_gamma((n + 1) as f64);
        let log_p = pp.ln();
        let log_q = q.ln();
        let mf = m as f64;
        let log_prob_m = log_n_fact
            - ln_gamma(mf + 1.0)
            - ln_gamma((n_i64 - m) as f64 + 1.0)
            + mf * log_p
            + ((n_i64 - m) as f64) * log_q;

        loop {
            let u = rng.next_f64() * p4;
            let mut v = rng.next_f64();
            let y: i64;
            if u <= p1 {
                y = (xm - p1 * v + u).floor() as i64;
                break y.clamp(0, n_i64) as u64;
            } else if u <= p2 {
                let x = xl + (u - p1) / c;
                v = v * c + 1.0 - (m as f64 - x).abs() / p1;
                if v > 1.0 || v <= 0.0 {
                    continue;
                }
                y = x.floor() as i64;
            } else if u <= p3 {
                y = (xl + v.ln() / lambda_l).floor() as i64;
                if y < 0 {
                    continue;
                }
                v *= (u - p2) * lambda_l;
            } else {
                y = (xr - v.ln() / lambda_r).floor() as i64;
                if y > n_i64 {
                    continue;
                }
                v *= (u - p3) * lambda_r;
            }

            let k = (y - m).abs() as f64;
            if k <= 20.0 || k >= 0.5 * np * q - 1.0 {
                let yf = y as f64;
                let log_prob_y = log_n_fact
                    - ln_gamma(yf + 1.0)
                    - ln_gamma((n_i64 - y) as f64 + 1.0)
                    + yf * log_p
                    + ((n_i64 - y) as f64) * log_q;
                if v.ln() <= log_prob_y - log_prob_m {
                    break y as u64;
                }
            } else {
                let rho = (k / (np * q)) * ((k * (k / 3.0 + 0.625) + 1.0 / 6.0) / (np * q) + 0.5);
                let t = -k * k / (2.0 * np * q);
                let lv = v.ln();
                if lv < t - rho {
                    break y as u64;
                }
                if lv > t + rho {
                    continue;
                }
                let yf = y as f64;
                let log_prob_y = log_n_fact
                    - ln_gamma(yf + 1.0)
                    - ln_gamma((n_i64 - y) as f64 + 1.0)
                    + yf * log_p
                    + ((n_i64 - y) as f64) * log_q;
                if lv <= log_prob_y - log_prob_m {
                    break y as u64;
                }
            }
        }
    };

    if flip { n - res } else { res }
}

#[allow(clippy::too_many_arguments)]
pub fn run_quantification_and_write_bootstraps(
    index: &KallistoIndex,
    pseudo: &PseudoResult,
    single: bool,
    frag_len: Option<f64>,
    sd: Option<f64>,
    do_bias: bool,
    n_bootstraps: usize,
    seed: u64,
    threads: usize,
    out_dir: &Path,
) -> io::Result<EmResult> {
    let (pmf, mean_fl) = compute_fld_pmf(single, frag_len, sd, &pseudo.fld);
    let mut eff_lens = compute_eff_lens(index.target_lens(), &pmf);
    let compact = CompactEm::from_pseudo(index, pseudo);
    let num_targets = compact.num_targets;

    let mut inv_eff: Vec<f64> = eff_lens
        .iter()
        .map(|&l| if l > 0.0 { 1.0 / l } else { 0.0 })
        .collect();

    let mut est_counts = Vec::with_capacity(num_targets);
    let mut rounds = compact.run_em(
        &inv_eff,
        &compact.uniq_counts,
        &compact.multi_counts,
        &mut est_counts,
    );

    if do_bias && pseudo.n_pseudoaligned > 0 {
        eprintln!("[quant] learning parameters for sequence specific bias");
        eff_lens = apply_bias_correction(index, &eff_lens, &est_counts, &pseudo.obs_bias_hex);
        inv_eff = eff_lens
            .iter()
            .map(|&l| if l > 0.0 { 1.0 / l } else { 0.0 })
            .collect();
        rounds = compact.run_em(
            &inv_eff,
            &compact.uniq_counts,
            &compact.multi_counts,
            &mut est_counts,
        );
    }

    let tpm = counts_to_tpm(&est_counts, &eff_lens);

    if n_bootstraps > 0 {
        std::fs::create_dir_all(out_dir)?;
        let row_prefixes = crate::output::build_abundance_prefixes(index, &eff_lens);
        let mut active_slots: Vec<(bool, usize, f64)> = Vec::new();
        for (t, &c) in compact.uniq_counts.iter().enumerate() {
            if c > 0.0 {
                active_slots.push((true, t, c));
            }
        }
        for (e, &c) in compact.multi_counts.iter().enumerate() {
            if c > 0.0 {
                active_slots.push((false, e, c));
            }
        }
        let total_reads: u64 = pseudo.n_pseudoaligned;
        let total_f = total_reads as f64;
        let n_workers = threads.max(1).min(n_bootstraps);
        let chunk_sz = n_bootstraps.div_ceil(n_workers);

        let eff_ref = &eff_lens;
        let inv_ref = &inv_eff;
        let compact_ref = &compact;
        let slots_ref = &active_slots;
        let prefix_ref = &row_prefixes;
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);

        thread::scope(|scope| {
            for w in 0..n_workers {
                let start_b = w * chunk_sz;
                let end_b = (start_b + chunk_sz).min(n_bootstraps);
                if start_b >= end_b {
                    continue;
                }
                let err_ref = &first_err;
                scope.spawn(move || {
                    let mut bs_uniq = vec![0.0f64; num_targets];
                    let mut bs_multi = vec![0.0f64; compact_ref.multi_counts.len()];
                    let mut bc = Vec::with_capacity(num_targets);
                    let mut tsv_buf = Vec::with_capacity(num_targets * 48);

                    for b_idx in start_b..end_b {
                        let mut rng = Rng64::from_seed(seed, b_idx as u64);
                        bs_uniq.fill(0.0);
                        bs_multi.fill(0.0);

                        let mut rem_n = total_reads;
                        let mut rem_p = 1.0f64;
                        let n_sl = slots_ref.len();
                        for (si, &(is_uniq, idx, cnt)) in slots_ref.iter().enumerate() {
                            if rem_n == 0 {
                                break;
                            }
                            let draw = if si + 1 == n_sl {
                                rem_n
                            } else {
                                let p_i = cnt / total_f;
                                let cond_p = (p_i / rem_p).clamp(0.0, 1.0);
                                let d = sample_binomial(&mut rng, rem_n, cond_p);
                                rem_p = (rem_p - p_i).max(1e-16);
                                d
                            };
                            rem_n -= draw;
                            if is_uniq {
                                bs_uniq[idx] = draw as f64;
                            } else {
                                bs_multi[idx] = draw as f64;
                            }
                        }

                        compact_ref.run_em(inv_ref, &bs_uniq, &bs_multi, &mut bc);
                        let btpm = counts_to_tpm(&bc, eff_ref);

                        let bs_path = out_dir.join(format!("bs_abundance_{}.tsv", b_idx));
                        if let Err(e) = crate::output::write_abundance_tsv_prefixed_buf(
                            &bs_path,
                            prefix_ref,
                            &bc,
                            &btpm,
                            &mut tsv_buf,
                        ) {
                            let mut g = err_ref.lock().unwrap_or_else(|x| x.into_inner());
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
            return Err(e);
        }
    }

    Ok(EmResult {
        eff_lens,
        est_counts,
        tpm,
        mean_fl,
        rounds,
    })
}

/// Profile HMM construction: consensus column assignment, Henikoff PB
/// weighting (SIMD / optional CUDA), effective sequence number entropy
/// targeting, Laplace / Dirichlet-scaled priors, and E-value stats calibration.
use crate::alphabet::Alphabet;
use crate::ffi::{self, Device};
use crate::hmm::{crc32_seqs, HmmProfile, T_DD, T_DM, T_II, T_IM, T_MD, T_MI, T_MM};
use crate::msa::Msa;
use crate::pool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightMode {
    Pb,
    None,
    Given,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffnMode {
    Entropy,
    None,
    Set(u64), // f64 bits for Eq
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorMode {
    Default,
    Laplace,
    None,
}

#[derive(Clone, Debug)]
pub struct BuildOpts {
    pub name: Option<String>,
    pub alphabet: Option<Alphabet>,
    pub hand: bool,
    pub symfrac: f64,
    pub weight_mode: WeightMode,
    pub effn_mode: EffnMode,
    pub ere: Option<f64>,
    pub esigma: f64,
    pub prior_mode: PriorMode,
    pub cpu: usize,
    pub simd: i32,
    pub device: Device,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self {
            name: None,
            alphabet: None,
            hand: false,
            symfrac: 0.5,
            weight_mode: WeightMode::Pb,
            effn_mode: EffnMode::Entropy,
            ere: None,
            esigma: 45.0,
            prior_mode: PriorMode::Default,
            cpu: 2,
            simd: ffi::SIMD_AUTO,
            device: Device::Cpu,
        }
    }
}

pub fn build_profile(msa: &Msa, opts: &BuildOpts) -> Result<HmmProfile, String> {
    let nseq = msa.nseq();
    let alen = msa.alen();
    if nseq == 0 || alen == 0 {
        return Err("cannot build HMM from empty MSA".to_string());
    }

    let seq_refs: Vec<&[u8]> = msa.seqs.iter().map(|s| s.as_slice()).collect();
    let alph = opts.alphabet.unwrap_or_else(|| Alphabet::guess(&seq_refs));
    let k_alpha = alph.k();
    let bg = alph.bg();

    // Determine match (consensus) columns
    let mut is_match = vec![false; alen];
    if opts.hand {
        let rf = msa
            .rf
            .as_ref()
            .ok_or_else(|| "--hand requires #=GC RF annotation in MSA".to_string())?;
        if rf.len() < alen {
            return Err("#=GC RF length shorter than alignment length".to_string());
        }
        for c in 0..alen {
            is_match[c] = !Alphabet::is_gap(rf[c]);
        }
    } else {
        for c in 0..alen {
            let mut nres = 0usize;
            for i in 0..nseq {
                if !Alphabet::is_gap(msa.seqs[i][c]) {
                    nres += 1;
                }
            }
            if (nres as f64) / (nseq as f64) >= opts.symfrac {
                is_match[c] = true;
            }
        }
    }

    let match_cols: Vec<usize> = (0..alen).filter(|&c| is_match[c]).collect();
    let m_len = match_cols.len();
    if m_len == 0 {
        return Err("no consensus match columns met --symfrac threshold".to_string());
    }

    // Build column-major encoded matrix for match columns (M * nseq bytes)
    let mut cols_cm = vec![0u8; m_len * nseq];
    for (mk, &c) in match_cols.iter().enumerate() {
        let dst = &mut cols_cm[mk * nseq..(mk + 1) * nseq];
        for i in 0..nseq {
            dst[i] = alph.encode(msa.seqs[i][c]);
        }
    }

    // Per-column counts (using C11 helper)
    let mut col_counts = vec![0u32; m_len * (k_alpha + 1)];
    for mk in 0..m_len {
        let col = &cols_cm[mk * nseq..(mk + 1) * nseq];
        let cnt = &mut col_counts[mk * (k_alpha + 1)..(mk + 1) * (k_alpha + 1)];
        ffi::col_count(col, cnt, k_alpha, opts.simd);
    }

    // Sequence weighting
    let mut weights_f64 = vec![1.0f64; nseq];
    match opts.weight_mode {
        WeightMode::None => {}
        WeightMode::Given => {
            if let Some(ws) = &msa.weights {
                for i in 0..nseq {
                    weights_f64[i] = ws[i].max(0.0);
                }
            }
        }
        WeightMode::Pb => {
            let mut score_luts = vec![0.0f32; m_len * (k_alpha + 1)];
            for mk in 0..m_len {
                let cnt = &col_counts[mk * (k_alpha + 1)..(mk + 1) * (k_alpha + 1)];
                let mut distinct = 0u32;
                for a in 0..k_alpha {
                    if cnt[a] > 0 {
                        distinct += 1;
                    }
                }
                let lut = &mut score_luts[mk * (k_alpha + 1)..(mk + 1) * (k_alpha + 1)];
                if distinct > 0 {
                    let df = distinct as f64;
                    for a in 0..k_alpha {
                        if cnt[a] > 0 {
                            lut[a] = (1.0 / (df * cnt[a] as f64)) as f32;
                        }
                    }
                }
            }

            let mut w_f32 = vec![0.0f32; nseq];
            if opts.device == Device::Gpu {
                let cuda = ffi::load_cuda()?;
                cuda.henikoff_weights(&cols_cm, &score_luts, &mut w_f32, m_len, nseq, k_alpha)?;
            } else {
                // Deterministic column-order accumulation: chunk sequences across threads
                // so every sequence receives column additions in exact order mk = 0..m_len.
                let workers = opts.cpu.max(1).min(nseq.div_ceil(64).max(1));
                if workers <= 1 || nseq < 128 {
                    for mk in 0..m_len {
                        let col = &cols_cm[mk * nseq..(mk + 1) * nseq];
                        let lut = &score_luts[mk * (k_alpha + 1)..(mk + 1) * (k_alpha + 1)];
                        ffi::henikoff_col_accum(col, lut, &mut w_f32, k_alpha, opts.simd);
                    }
                } else {
                    let chunk = nseq.div_ceil(workers);
                    let w_ptr = w_f32.as_mut_ptr() as usize;
                    pool::parallel_for_range(workers, workers, |tid| {
                        let start = tid * chunk;
                        let end = (start + chunk).min(nseq);
                        if start >= end {
                            return;
                        }
                        let len = end - start;
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(start), len)
                        };
                        for mk in 0..m_len {
                            let col = &cols_cm[mk * nseq + start..mk * nseq + end];
                            let lut = &score_luts[mk * (k_alpha + 1)..(mk + 1) * (k_alpha + 1)];
                            ffi::henikoff_col_accum(col, lut, slice, k_alpha, opts.simd);
                        }
                    });
                }
            }

            let sum: f64 = w_f32.iter().map(|&v| v as f64).sum();
            if sum > 0.0 {
                let scale = (nseq as f64) / sum;
                for i in 0..nseq {
                    weights_f64[i] = (w_f32[i] as f64) * scale;
                }
            }
        }
    }

    // Collect weighted match emission counts
    let mut mc = vec![0.0f64; m_len * k_alpha];
    for mk in 0..m_len {
        let col = &cols_cm[mk * nseq..(mk + 1) * nseq];
        let dst = &mut mc[mk * k_alpha..(mk + 1) * k_alpha];
        for i in 0..nseq {
            let a = col[i] as usize;
            if a < k_alpha {
                dst[a] += weights_f64[i];
            }
        }
    }

    // Collect weighted transition counts and insert emission counts
    let mut tc = vec![0.0f64; (m_len + 1) * 7];
    let mut ic = vec![0.0f64; (m_len + 1) * k_alpha];
    let mut col_to_node = vec![0usize; alen];
    for (mk, &c) in match_cols.iter().enumerate() {
        col_to_node[c] = mk + 1;
    }

    for i in 0..nseq {
        let w = weights_f64[i];
        let seq = &msa.seqs[i];
        // State: 0 = B/M, 1 = I, 2 = D
        let mut prev_state = 0usize;
        let mut prev_node = 0usize;

        for c in 0..alen {
            let is_res = !Alphabet::is_gap(seq[c]);
            let node = col_to_node[c];
            if node > 0 {
                // Match column `node`
                if is_res {
                    // Transition prev_state -> M(node)
                    let t_idx = match prev_state {
                        0 => T_MM,
                        1 => T_IM,
                        _ => T_DM,
                    };
                    tc[prev_node * 7 + t_idx] += w;
                    prev_state = 0;
                    prev_node = node;
                } else {
                    // Transition prev_state -> D(node)
                    let t_idx = match prev_state {
                        0 => T_MD,
                        1 => T_IM, // rare I->D mapped to I->M
                        _ => T_DD,
                    };
                    tc[prev_node * 7 + t_idx] += w;
                    prev_state = 2;
                    prev_node = node;
                }
            } else if is_res {
                // Insert column belonging to `prev_node`
                let a = alph.encode(seq[c]) as usize;
                if a < k_alpha {
                    ic[prev_node * k_alpha + a] += w;
                }
                if prev_state == 0 {
                    tc[prev_node * 7 + T_MI] += w;
                    prev_state = 1;
                } else if prev_state == 1 {
                    tc[prev_node * 7 + T_II] += w;
                } else {
                    // rare D->I mapped to D->M
                    tc[prev_node * 7 + T_DM] += w;
                    prev_state = 1;
                }
            }
        }
        // End transition from final node
        if prev_state == 0 {
            tc[m_len * 7 + T_MM] += w;
        } else if prev_state == 1 {
            tc[m_len * 7 + T_IM] += w;
        } else {
            tc[m_len * 7 + T_DM] += w;
        }
    }

    // Prior strength (alpha_prior) for emissions
    let alpha_prior: f64 = match opts.prior_mode {
        PriorMode::None => 0.0,
        PriorMode::Laplace => k_alpha as f64,
        PriorMode::Default => {
            if alph == Alphabet::Amino {
                12.0
            } else {
                4.0
            }
        }
    };

    // Determine effective sequence number (effn)
    let effn = match opts.effn_mode {
        EffnMode::None => nseq as f64,
        EffnMode::Set(bits) => f64::from_bits(bits).max(0.0),
        EffnMode::Entropy => {
            if opts.prior_mode == PriorMode::None {
                nseq as f64
            } else {
                let target_ere = opts.ere.unwrap_or_else(|| {
                    if alph == Alphabet::Amino {
                        0.59
                    } else {
                        0.45
                    }
                });
                let total_w = nseq as f64;
                let max_re = avg_rel_entropy(&mc, m_len, k_alpha, bg, 1.0, alpha_prior);
                if max_re <= target_ere {
                    total_w
                } else {
                    let mut lo = 0.0f64;
                    let mut hi = total_w;
                    for _ in 0..24 {
                        let mid = 0.5 * (lo + hi);
                        let scale = mid / total_w;
                        let re = avg_rel_entropy(&mc, m_len, k_alpha, bg, scale, alpha_prior);
                        if re < target_ere {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    0.5 * (lo + hi)
                }
            }
        }
    };

    let eff_scale = if nseq > 0 { effn / (nseq as f64) } else { 1.0 };

    // Estimate match & insert emissions (negative natural log probs)
    let mut mat = vec![0.0f64; (m_len + 1) * k_alpha];
    let mut ins = vec![0.0f64; (m_len + 1) * k_alpha];
    let mut compo_prob = vec![0.0f64; k_alpha];
    let mut cons = vec![b'-'; m_len + 1];
    let chars = alph.chars();

    for mk in 0..m_len {
        let k = mk + 1;
        let base = k * k_alpha;
        let mc_row = &mc[mk * k_alpha..(mk + 1) * k_alpha];
        let mut sum = 0.0f64;
        for a in 0..k_alpha {
            let prior_a = match opts.prior_mode {
                PriorMode::None => 0.0,
                PriorMode::Laplace => 1.0,
                PriorMode::Default => alpha_prior * bg[a],
            };
            let v = mc_row[a] * eff_scale + prior_a;
            sum += v;
        }
        if sum <= 0.0 {
            sum = 1.0;
        }
        let mut best_a = 0usize;
        let mut best_p = -1.0f64;
        for a in 0..k_alpha {
            let prior_a = match opts.prior_mode {
                PriorMode::None => 0.0,
                PriorMode::Laplace => 1.0,
                PriorMode::Default => alpha_prior * bg[a],
            };
            let p = ((mc_row[a] * eff_scale + prior_a) / sum).max(1e-7);
            mat[base + a] = -p.ln();
            compo_prob[a] += p;
            if p > best_p {
                best_p = p;
                best_a = a;
            }
        }
        cons[k] = chars[best_a];
    }

    // Insert emissions (use background + observed weighted counts)
    for k in 0..=m_len {
        let base = k * k_alpha;
        let ic_row = &ic[base..base + k_alpha];
        let mut sum = 0.0f64;
        for a in 0..k_alpha {
            let prior_a = match opts.prior_mode {
                PriorMode::None => 1e-3 * bg[a],
                PriorMode::Laplace => 1.0,
                PriorMode::Default => 10.0 * bg[a],
            };
            sum += ic_row[a] * eff_scale + prior_a;
        }
        for a in 0..k_alpha {
            let prior_a = match opts.prior_mode {
                PriorMode::None => 1e-3 * bg[a],
                PriorMode::Laplace => 1.0,
                PriorMode::Default => 10.0 * bg[a],
            };
            let p = ((ic_row[a] * eff_scale + prior_a) / sum).max(1e-7);
            ins[base + a] = -p.ln();
        }
    }

    // COMPO = mean match emission probability across all nodes
    let mut compo = vec![0.0f64; k_alpha];
    for a in 0..k_alpha {
        let p = (compo_prob[a] / (m_len as f64)).max(1e-7);
        compo[a] = -p.ln();
    }

    // Transition priors (matching HMMER3 Plan 7 structure)
    let (pmm, pmi, pmd, pim, pii, pdm, pdd) = match opts.prior_mode {
        PriorMode::None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        PriorMode::Laplace => (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        PriorMode::Default => (0.98, 0.01, 0.01, 0.54, 0.46, 0.61, 0.39),
    };
    let tprior_m = if opts.prior_mode == PriorMode::Default { 10.0 } else { 1.0 };
    let tprior_id = if opts.prior_mode == PriorMode::Default { 5.0 } else { 1.0 };

    let mut trans = vec![f64::INFINITY; (m_len + 1) * 7];
    for k in 0..=m_len {
        let tb = k * 7;
        let mm = tc[tb + T_MM] * eff_scale + tprior_m * pmm;
        let mi = tc[tb + T_MI] * eff_scale + tprior_m * pmi;
        let md = if k < m_len {
            tc[tb + T_MD] * eff_scale + tprior_m * pmd
        } else {
            0.0
        };
        let sm = (mm + mi + md).max(1e-9);
        trans[tb + T_MM] = -(mm / sm).max(1e-7).ln();
        trans[tb + T_MI] = -(mi / sm).max(1e-7).ln();
        trans[tb + T_MD] = if k < m_len {
            -(md / sm).max(1e-7).ln()
        } else {
            f64::INFINITY
        };

        let im = tc[tb + T_IM] * eff_scale + tprior_id * pim;
        let ii = tc[tb + T_II] * eff_scale + tprior_id * pii;
        let si = (im + ii).max(1e-9);
        trans[tb + T_IM] = -(im / si).max(1e-7).ln();
        trans[tb + T_II] = -(ii / si).max(1e-7).ln();

        if k == 0 || k == m_len {
            trans[tb + T_DM] = 0.0;
            trans[tb + T_DD] = f64::INFINITY;
        } else {
            let dm = tc[tb + T_DM] * eff_scale + tprior_id * pdm;
            let dd = tc[tb + T_DD] * eff_scale + tprior_id * pdd;
            let sd = (dm + dd).max(1e-9);
            trans[tb + T_DM] = -(dm / sd).max(1e-7).ln();
            trans[tb + T_DD] = -(dd / sd).max(1e-7).ln();
        }
    }

    // Map indices (1-based original MSA column)
    let mut map_idx = vec![0usize; m_len + 1];
    for (mk, &c) in match_cols.iter().enumerate() {
        map_idx[mk + 1] = c + 1;
    }

    // Calibrated E-value statistics (analytic HMMER3-scale Gumbel/Exp-tail parameters)
    let m_f = (m_len as f64).max(1.0);
    let ln_m = m_f.ln();
    let lambda = if alph == Alphabet::Amino {
        0.718
    } else {
        0.693
    };
    let msv_mu = -0.78 * ln_m - 3.96;
    let vit_mu = -0.82 * ln_m - 4.07;
    let fwd_tau = -0.58 * ln_m - 2.66;

    let name = opts.name.clone().unwrap_or_else(|| msa.name.clone());
    let cksum = crc32_seqs(&msa.seqs);

    Ok(HmmProfile {
        name,
        length: m_len,
        alphabet: alph,
        has_rf: opts.hand,
        has_mm: false,
        has_cons: true,
        has_cs: false,
        has_map: true,
        nseq,
        effn,
        cksum,
        msv_mu,
        msv_lambda: lambda,
        vit_mu,
        vit_lambda: lambda,
        fwd_tau,
        fwd_lambda: lambda,
        compo,
        mat,
        ins,
        trans,
        map_idx,
        cons,
    })
}

fn avg_rel_entropy(
    mc: &[f64],
    m_len: usize,
    k_alpha: usize,
    bg: &[f64],
    scale: f64,
    alpha_prior: f64,
) -> f64 {
    let mut total_re = 0.0f64;
    let ln2 = std::f64::consts::LN_2;
    for mk in 0..m_len {
        let row = &mc[mk * k_alpha..(mk + 1) * k_alpha];
        let mut sum = 0.0f64;
        for a in 0..k_alpha {
            sum += row[a] * scale + alpha_prior * bg[a];
        }
        if sum <= 0.0 {
            continue;
        }
        let mut re = 0.0f64;
        for a in 0..k_alpha {
            let p = (row[a] * scale + alpha_prior * bg[a]) / sum;
            if p > 0.0 && bg[a] > 0.0 {
                re += p * (p / bg[a]).ln() / ln2;
            }
        }
        total_re += re;
    }
    total_re / (m_len as f64)
}

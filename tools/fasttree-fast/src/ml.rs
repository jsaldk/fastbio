//! Maximum-likelihood core: posterior profiles, pair/quartet likelihoods,
//! branch-length optimisation, CAT rates, Gamma rescaling, GTR fitting.
//! (FastTree.c 4760-5711 ChooseNNI..MLQuartetNNI, 5712-6252 TreeLength..RecomputeProfiles)
//! OWNER: agent E
use crate::mathx::{onedimenmin, p_gamma};
use crate::opts::{counters, opts};
use crate::types::*;
use crate::vecops::*;
use std::io::Write;
use std::sync::Arc;

/// C macro GET_FREQ(P,I,IVECTOR): offset of the frequency vector of position `i`
/// (advancing `ivec`), or None (== NULL) for a simple position.
#[inline(always)]
fn get_freq(weights: &[f64], codes: &[u8], i: usize, ivec: &mut usize, n_codes: usize) -> Option<usize> {
    if weights[i] > 0.0 && codes[i] == NOCODE {
        let off = n_codes * *ivec;
        *ivec += 1;
        Some(off)
    } else {
        None
    }
}

/// C printf "%.<prec>g" (no '#' flag)
fn fmt_g(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let p = if prec == 0 { 1 } else { prec };
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    fn strip(s: &str) -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    }
    let e_repr = format!("{:.*e}", p - 1, x);
    let (mant, exp) = e_repr.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if exp < -4 || exp >= p as i32 {
        format!("{}e{}{:02}", strip(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - exp) as usize, x))
    }
}

pub fn choose_nni(profiles: [&Profile; 4], dmat: Option<&DistanceMatrix>, n_pos: i32, n_constraints: i32,
                  criteria: &mut [f64; 3]) -> Nni {
    let o = opts();
    let mut d = [0.0f64; 6];
    crate::profile::corrected_pair_distances(&profiles, dmat, n_pos, &mut d);
    let mut penalty = [0.0f64; 3]; /* indexed as nni_t */
    crate::profile::quartet_constraint_penalties(profiles, n_constraints, &mut penalty);
    criteria[Nni::ABvsCD as usize] = d[Q_AB] + d[Q_CD] + penalty[Nni::ABvsCD as usize];
    criteria[Nni::ACvsBD as usize] = d[Q_AC] + d[Q_BD] + penalty[Nni::ACvsBD as usize];
    criteria[Nni::ADvsBC as usize] = d[Q_AD] + d[Q_BC] + penalty[Nni::ADvsBC as usize];

    let (ab, ac, ad) = (Nni::ABvsCD as usize, Nni::ACvsBD as usize, Nni::ADvsBC as usize);
    let mut choice = Nni::ABvsCD;
    if criteria[ac] < criteria[ab] && criteria[ac] <= criteria[ad] {
        choice = Nni::ACvsBD;
    } else if criteria[ad] < criteria[ab] && criteria[ad] <= criteria[ac] {
        choice = Nni::ADvsBC;
    }
    if o.verbose > 1 && penalty[choice as usize] > penalty[ab] + 1e-6 {
        eprint!("Worsen constraint: from {:.3} to {:.3} distance {:.3} to {:.3}: ",
                penalty[ab], penalty[choice as usize],
                criteria[ab], if choice == Nni::ACvsBD { criteria[ac] } else { criteria[ad] });
        for i_c in 0..n_constraints {
            let mut ppart = [0.0f64; 3];
            if crate::profile::quartet_constraint_penalties_piece(profiles, i_c, &mut ppart) {
                let old_penalty = ppart[ab];
                let new_penalty = ppart[choice as usize];
                let c = i_c as usize;
                if new_penalty > old_penalty + 1e-6 {
                    eprint!(" {} ({}/{} {}/{} {}/{} {}/{})", i_c,
                            profiles[0].n_on[c], profiles[0].n_off[c],
                            profiles[1].n_on[c], profiles[1].n_off[c],
                            profiles[2].n_on[c], profiles[2].n_off[c],
                            profiles[3].n_on[c], profiles[3].n_off[c]);
                }
            }
        }
        eprint!("\n");
    }
    if o.verbose > 3 {
        eprint!("NNI scores ABvsCD {:.5} ACvsBD {:.5} ADvsBC {:.5} choice {}\n",
                criteria[ab], criteria[ac], criteria[ad],
                if choice == Nni::ABvsCD { "AB|CD" } else if choice == Nni::ACvsBD { "AC|BD" } else { "AD|BC" });
    }
    choice
}

pub fn posterior_profile(p1: &Profile, p2: &Profile, len1: f64, len2: f64, transmat: Option<&TransMat>,
                         rates: &Rates, n_pos: i32, n_constraints: i32) -> ProfileRef {
    let o = opts();
    let n_codes = o.n_codes;
    let mut len1 = len1;
    let mut len2 = len2;
    if len1 < ML_MIN_BRANCH_LENGTH {
        len1 = ML_MIN_BRANCH_LENGTH;
    }
    if len2 < ML_MIN_BRANCH_LENGTH {
        len2 = ML_MIN_BRANCH_LENGTH;
    }

    let np = n_pos as usize;
    /* NewProfile + init: all positions NOCODE with weight 1 */
    let mut out_codes: Vec<u8> = vec![NOCODE; np];
    let mut out_weights: Vec<f64> = vec![1.0; np];
    let mut out_vectors: Vec<f64> = vec![0.0; n_codes * np];
    let mut i_freq_out: usize = 0;
    let mut i_freq1: usize = 0;
    let mut i_freq2: usize = 0;

    let nr = rates.n_rate_categories as usize;
    if crate::accel::fast_paths() && nr <= N_DEFAULT_RATE_CATS as usize {
        let mut ee1 = [0.0f64; MAXCODES * N_DEFAULT_RATE_CATS as usize];
        let mut ee2 = [0.0f64; MAXCODES * N_DEFAULT_RATE_CATS as usize];
        match transmat {
            Some(tm) if n_codes == 20 && o.exact_ml => {
                fill_exp_eigen_cached(len1, tm, rates, 20, &mut ee1[..20 * nr]);
                fill_exp_eigen_cached(len2, tm, rates, 20, &mut ee2[..20 * nr]);
                return crate::fastml::posterior_profile_aa(p1, p2, len1, len2, tm, rates, n_pos, n_constraints,
                                                           &ee1[..20 * nr], &ee2[..20 * nr]);
            }
            Some(tm) if n_codes == 4 => {
                fill_exp_eigen_cached(len1, tm, rates, 4, &mut ee1[..4 * nr]);
                fill_exp_eigen_cached(len2, tm, rates, 4, &mut ee2[..4 * nr]);
                return crate::fastml::posterior_profile_nt_mat(p1, p2, len1, len2, tm, rates, n_pos, n_constraints,
                                                               &ee1[..4 * nr], &ee2[..4 * nr]);
            }
            None => {
                assert!(n_codes == 4);
                let mut ps1 = [0.0f64; N_DEFAULT_RATE_CATS as usize];
                let mut pd1 = [0.0f64; N_DEFAULT_RATE_CATS as usize];
                let mut ps2 = [0.0f64; N_DEFAULT_RATE_CATS as usize];
                let mut pd2 = [0.0f64; N_DEFAULT_RATE_CATS as usize];
                fill_p_same_diff(len1, rates, &mut ps1[..nr], &mut pd1[..nr]);
                fill_p_same_diff(len2, rates, &mut ps2[..nr], &mut pd2[..nr]);
                return crate::fastml::posterior_profile_jc(p1, p2, rates, n_pos, n_constraints,
                                                           &ps1[..nr], &pd1[..nr], &ps2[..nr], &pd2[..nr]);
            }
            _ => {}
        }
    }
    let (expeigen_rates1, expeigen_rates2) = match transmat {
        Some(tm) => (exp_eigen_rates(len1, tm, rates), exp_eigen_rates(len2, tm, rates)),
        None => (Vec::new(), Vec::new()),
    };
    if crate::accel::fast_paths() {
        match transmat {
            Some(tm) if n_codes == 20 && o.exact_ml => {
                return crate::fastml::posterior_profile_aa(p1, p2, len1, len2, tm, rates, n_pos, n_constraints,
                                                           &expeigen_rates1, &expeigen_rates2);
            }
            Some(tm) if n_codes == 4 => {
                return crate::fastml::posterior_profile_nt_mat(p1, p2, len1, len2, tm, rates, n_pos, n_constraints,
                                                               &expeigen_rates1, &expeigen_rates2);
            }
            None => {
                assert!(n_codes == 4);
                let p_same1 = p_same_vector(len1, rates);
                let p_diff1 = p_diff_vector(&p_same1, rates);
                let p_same2 = p_same_vector(len2, rates);
                let p_diff2 = p_diff_vector(&p_same2, rates);
                return crate::fastml::posterior_profile_jc(p1, p2, rates, n_pos, n_constraints,
                                                           &p_same1, &p_diff1, &p_same2, &p_diff2);
            }
            _ => {}
        }
    }

    match transmat {
        None => {
            /* Jukes-Cantor */
            assert!(n_codes == 4);
            let p_same1 = p_same_vector(len1, rates);
            let p_diff1 = p_diff_vector(&p_same1, rates);
            let p_same2 = p_same_vector(len2, rates);
            let p_diff2 = p_diff_vector(&p_same2, rates);

            let mut mix1 = [0.0f64; 4];
            let mut mix2 = [0.0f64; 4];

            for i in 0..np {
                let i_rate = rates.ratecat[i] as usize;
                let w1 = p1.weights[i];
                let w2 = p2.weights[i];
                let code1 = p1.codes[i];
                let code2 = p2.codes[i];
                let off1 = get_freq(&p1.weights, &p1.codes, i, &mut i_freq1, n_codes);
                let off2 = get_freq(&p2.weights, &p2.codes, i, &mut i_freq2, n_codes);

                /* First try to store a simple profile */
                if off1.is_none() && off2.is_none() {
                    if code1 == NOCODE && code2 == NOCODE {
                        out_codes[i] = NOCODE;
                        out_weights[i] = 0.0;
                        continue;
                    } else if code1 == NOCODE {
                        /* Posterior(parent | character & gap, len1, len2) = Posterior(parent | character, len1)
                           = (pSame - pDiff) * character + (1-(pSame-pDiff)) * gap */
                        out_codes[i] = code2;
                        out_weights[i] = w2 * (p_same2[i_rate] - p_diff2[i_rate]);
                        continue;
                    } else if code2 == NOCODE {
                        out_codes[i] = code1;
                        out_weights[i] = w1 * (p_same1[i_rate] - p_diff1[i_rate]);
                        continue;
                    } else if code1 == code2 {
                        out_codes[i] = code1;
                        let f12code = (w1 * p_same1[i_rate] + (1.0 - w1) * 0.25)
                            * (w2 * p_same2[i_rate] + (1.0 - w2) * 0.25);
                        let f12other = (w1 * p_diff1[i_rate] + (1.0 - w1) * 0.25)
                            * (w2 * p_diff2[i_rate] + (1.0 - w2) * 0.25);
                        /* posterior probability of code1/code2 after scaling */
                        let pcode = f12code / (f12code + 3.0 * f12other);
                        /* f = w * (code ? 1 : 0) + (1-w) * 0.25, so w = (f-1/4)*4/3 */
                        out_weights[i] = (pcode - 0.25) * 4.0 / 3.0;
                        /* This can be zero because of numerical problems, I think */
                        if out_weights[i] < 1e-6 {
                            if o.verbose > 1 {
                                eprint!("Replaced weight {:.6} with {:.6} from w1 {:.6} w2 {:.6} PSame {:.6} {:.6} f12code {:.6} f12other {:.6}\n",
                                        out_weights[i], 1e-6, w1, w2,
                                        p_same1[i_rate], p_same2[i_rate], f12code, f12other);
                            }
                            out_weights[i] = 1e-6;
                        }
                        continue;
                    }
                }
                /* if we did not compute a simple profile, then do the full computation and
                   store the full vector */
                let f1: &[f64] = match off1 {
                    Some(off) => &p1.vectors[off..off + 4],
                    None => {
                        for j in 0..4 {
                            mix1[j] = (1.0 - w1) * 0.25;
                        }
                        if code1 != NOCODE {
                            mix1[code1 as usize] += w1;
                        }
                        &mix1
                    }
                };
                let f2: &[f64] = match off2 {
                    Some(off) => &p2.vectors[off..off + 4],
                    None => {
                        for j in 0..4 {
                            mix2[j] = (1.0 - w2) * 0.25;
                        }
                        if code2 != NOCODE {
                            mix2[code2 as usize] += w2;
                        }
                        &mix2
                    }
                };
                out_codes[i] = NOCODE;
                out_weights[i] = 1.0;
                let off_out = get_freq(&out_weights, &out_codes, i, &mut i_freq_out, n_codes).unwrap();
                let f = &mut out_vectors[off_out..off_out + 4];
                let mut lk_ab = 0.0f64;
                for j in 0..4 {
                    f[j] = (f1[j] * p_same1[i_rate] + (1.0 - f1[j]) * p_diff1[i_rate])
                        * (f2[j] * p_same2[i_rate] + (1.0 - f2[j]) * p_diff2[i_rate]);
                    lk_ab += f[j];
                }
                let lk_ab_inv = 1.0 / lk_ab;
                for j in 0..4 {
                    f[j] *= lk_ab_inv;
                }
            }
        }
        Some(tm) if n_codes == 4 => {
            /* matrix model on nucleotides */
            let f_gap = &tm.code_freq[NOCODE as usize];
            let mut f1mix = [0.0f64; 4];
            let mut f2mix = [0.0f64; 4];

            for i in 0..np {
                if p1.codes[i] == NOCODE && p2.codes[i] == NOCODE && p1.weights[i] == 0.0 && p2.weights[i] == 0.0 {
                    /* aligning gap with gap -- just output a gap */
                    out_weights[i] = 0.0;
                    continue;
                }
                let i_rate = rates.ratecat[i] as usize;
                let expeigen1 = &expeigen_rates1[i_rate * 4..i_rate * 4 + 4];
                let expeigen2 = &expeigen_rates2[i_rate * 4..i_rate * 4 + 4];
                let off1 = get_freq(&p1.weights, &p1.codes, i, &mut i_freq1, n_codes);
                let off2 = get_freq(&p2.weights, &p2.codes, i, &mut i_freq2, n_codes);
                let off_out = get_freq(&out_weights, &out_codes, i, &mut i_freq_out, n_codes);
                assert!(off_out.is_some());
                let off_out = off_out.unwrap();

                let f1: &[f64] = match off1 {
                    Some(off) => &p1.vectors[off..off + 4],
                    None => {
                        /* codeFreq includes an entry for NOCODE */
                        let fc = &tm.code_freq[p1.codes[i] as usize];
                        let w = p1.weights[i];
                        if w > 0.0 && w < 1.0 {
                            for j in 0..4 {
                                f1mix[j] = w * fc[j] + (1.0 - w) * f_gap[j];
                            }
                            &f1mix
                        } else {
                            &fc[..]
                        }
                    }
                };
                let f2: &[f64] = match off2 {
                    Some(off) => &p2.vectors[off..off + 4],
                    None => {
                        let fc = &tm.code_freq[p2.codes[i] as usize];
                        let w = p2.weights[i];
                        if w > 0.0 && w < 1.0 {
                            for j in 0..4 {
                                f2mix[j] = w * fc[j] + (1.0 - w) * f_gap[j];
                            }
                            &f2mix
                        } else {
                            &fc[..]
                        }
                    }
                };
                let mut f_mult1 = [0.0f64; 4]; /* rotated1 * expeigen1 */
                let mut f_mult2 = [0.0f64; 4]; /* rotated2 * expeigen2 */
                for j in 0..4 {
                    f_mult1[j] = f1[j] * expeigen1[j];
                    f_mult2[j] = f2[j] * expeigen2[j];
                }
                let mut f_post = [0.0f64; 4]; /* in unrotated space */
                for j in 0..4 {
                    let mut out1 = 0.0f64;
                    let mut out2 = 0.0f64;
                    for k in 0..4 {
                        out1 += f_mult1[k] * tm.code_freq[j][k];
                        out2 += f_mult2[k] * tm.code_freq[j][k];
                    }
                    f_post[j] = out1 * out2 * tm.statinv[j];
                }
                let mut f_post_tot = 0.0f64;
                for j in 0..4 {
                    f_post_tot += f_post[j];
                }
                assert!(f_post_tot > F_POST_TOTAL_TOLERANCE);
                let f_post_inv = 1.0 / f_post_tot;
                for j in 0..4 {
                    f_post[j] *= f_post_inv;
                }
                /* and finally, divide by stat again & rotate to give the new frequencies */
                matrixt_by_vector4(&tm.eigeninv_t[..], &f_post, &mut out_vectors[off_out..off_out + 4]);
            }
        }
        Some(tm) if n_codes == 20 => {
            /* matrix model on amino acids */
            let f_gap = &tm.code_freq[NOCODE as usize];
            let mut f1mix = [0.0f64; 20];
            let mut f2mix = [0.0f64; 20];
            let exact_ml = o.exact_ml;
            let approx_ml_minf = o.approx_ml_minf;
            let approx_ml_minratio = o.approx_ml_minratio;
            let mut n_rough: i64 = 0;
            let mut n_exact: i64 = 0;

            for i in 0..np {
                if p1.codes[i] == NOCODE && p2.codes[i] == NOCODE && p1.weights[i] == 0.0 && p2.weights[i] == 0.0 {
                    /* aligning gap with gap -- just output a gap */
                    out_weights[i] = 0.0;
                    continue;
                }
                let i_rate = rates.ratecat[i] as usize;
                let expeigen1 = &expeigen_rates1[i_rate * 20..i_rate * 20 + 20];
                let expeigen2 = &expeigen_rates2[i_rate * 20..i_rate * 20 + 20];
                let off1 = get_freq(&p1.weights, &p1.codes, i, &mut i_freq1, n_codes);
                let off2 = get_freq(&p2.weights, &p2.codes, i, &mut i_freq2, n_codes);
                let off_out = get_freq(&out_weights, &out_codes, i, &mut i_freq_out, n_codes);
                assert!(off_out.is_some());
                let off_out = off_out.unwrap();

                let f1: &[f64] = match off1 {
                    Some(off) => &p1.vectors[off..off + 20],
                    None => {
                        /* codeFreq includes an entry for NOCODE */
                        let fc = &tm.code_freq[p1.codes[i] as usize];
                        let w = p1.weights[i];
                        if w > 0.0 && w < 1.0 {
                            for j in 0..20 {
                                f1mix[j] = w * fc[j] + (1.0 - w) * f_gap[j];
                            }
                            &f1mix
                        } else {
                            &fc[..]
                        }
                    }
                };
                let f2: &[f64] = match off2 {
                    Some(off) => &p2.vectors[off..off + 20],
                    None => {
                        let fc = &tm.code_freq[p2.codes[i] as usize];
                        let w = p2.weights[i];
                        if w > 0.0 && w < 1.0 {
                            for j in 0..20 {
                                f2mix[j] = w * fc[j] + (1.0 - w) * f_gap[j];
                            }
                            &f2mix
                        } else {
                            &fc[..]
                        }
                    }
                };
                let mut f_mult1 = [0.0f64; 20]; /* rotated1 * expeigen1 */
                let mut f_mult2 = [0.0f64; 20]; /* rotated2 * expeigen2 */
                vector_multiply(f1, expeigen1, 20, &mut f_mult1);
                vector_multiply(f2, expeigen2, 20, &mut f_mult2);
                let mut f_post = [0.0f64; 20]; /* in unrotated space */
                for j in 0..20 {
                    let value = vector_dot_product_rot(&f_mult1, &f_mult2, &tm.code_freq[j], 20) * tm.statinv[j];
                    /* Added this logic try to avoid rare numerical problems */
                    f_post[j] = if value >= 0.0 { value } else { 0.0 };
                }
                let f_post_tot = vector_sum(&f_post, 20);
                assert!(f_post_tot > F_POST_TOTAL_TOLERANCE);
                let f_post_inv = 1.0 / f_post_tot;
                vector_multiply_by(&mut f_post, f_post_inv, 20);
                let mut ch: i32 = -1; /* the dominant character, if any */
                if !exact_ml {
                    for j in 0..20 {
                        if f_post[j] >= approx_ml_minf {
                            ch = j as i32;
                            break;
                        }
                    }
                }

                /* now, see if we can use the approximation
                   fPost ~= (1 or 0) * w + nearP * (1-w)
                   to avoid rotating */
                let mut w = 0.0f64;
                if ch >= 0 {
                    let c = ch as usize;
                    w = (f_post[c] - tm.near_p[c][c]) / (1.0 - tm.near_p[c][c]);
                    for j in 0..20 {
                        if j != c {
                            let f_rough = (1.0 - w) * tm.near_p[c][j];
                            if f_rough < f_post[j] * approx_ml_minratio {
                                ch = -1; /* give up on the approximation */
                                break;
                            }
                        }
                    }
                }
                let f_out = &mut out_vectors[off_out..off_out + 20];
                if ch >= 0 {
                    n_rough += 1;
                    let c = ch as usize;
                    let w_inv_stat = w * tm.statinv[c];
                    for j in 0..20 {
                        f_out[j] = w_inv_stat * tm.code_freq[c][j] + (1.0 - w) * tm.near_freq[c][j];
                    }
                } else {
                    /* and finally, divide by stat again & rotate to give the new frequencies */
                    n_exact += 1;
                    for j in 0..20 {
                        f_out[j] = vector_multiply_sum(&f_post, &tm.eigeninv[j], 20);
                    }
                }
            } /* end loop over position i */
            if n_rough > 0 {
                counters::add(&counters::N_AA_POSTERIOR_ROUGH, n_rough);
            }
            if n_exact > 0 {
                counters::add(&counters::N_AA_POSTERIOR_EXACT, n_exact);
            }
        }
        Some(_) => panic!("illegal nCodes"),
    }

    /* Reallocate out->vectors to be the right size */
    let n_vectors = i_freq_out;
    out_vectors.truncate(n_codes * n_vectors);
    out_vectors.shrink_to_fit();
    counters::add(&counters::N_PROFILE_FREQ_ALLOC, n_vectors as i64);
    counters::add(&counters::N_PROFILE_FREQ_AVOID, (np - n_vectors) as i64);

    /* compute total constraints */
    let nc = n_constraints.max(0) as usize;
    let mut n_on: Vec<i32> = Vec::new();
    let mut n_off: Vec<i32> = Vec::new();
    if nc > 0 {
        n_on = vec![0; nc];
        n_off = vec![0; nc];
        for i in 0..nc {
            n_on[i] = p1.n_on[i] + p2.n_on[i];
            n_off[i] = p1.n_off[i] + p2.n_off[i];
        }
    }
    counters::inc(&counters::N_POSTERIOR_COMPUTE);
    let mut p = Profile {
        weights: out_weights,
        codes: out_codes,
        vectors: out_vectors,
        n_vectors: n_vectors as i32,
        code_dist: Vec::new(),
        n_on,
        n_off,
        active_mask: MaskBits::empty(),
        vec_mask: MaskBits::empty(),
        codes_all_nocode: false,
        id: next_profile_id(),
        avg_src: None,
        post_src: None,
    };
    p.rebuild_masks();
    Arc::new(p)
}

#[inline(always)]
fn fill_p_same_diff(length: f64, rates: &Rates, p_same: &mut [f64], p_diff: &mut [f64]) {
    let n = rates.n_rate_categories as usize;
    for i_rate in 0..n {
        let ps = 0.25 + 0.75 * ((-4.0 / 3.0) * (length * rates.rates[i_rate]).abs()).exp();
        p_same[i_rate] = ps;
        p_diff[i_rate] = (1.0 - ps) / 3.0;
    }
}

/// Model+rates provenance signature for posterior profile memoization.
#[inline]
pub(crate) fn post_sig(tm: &TransMat, rates: &Rates) -> u64 {
    let (addr, h) = ExpEigenCache::tm_sig(tm);
    h ^ (addr as u64).rotate_left(17) ^ rates.gen.wrapping_mul(0x9e3779b97f4a7c15)
}

/* Exact-bit TLS cache of exp(rel_len * eigenval) tables:
 * - Slot 0 is pinned to ML_MIN_BRANCH_LENGTH (high hit rate on star tests and 0-length branches).
 * - Slots 1..16 form a ring buffer for active quartet/branch-opt lengths.
 * - Each slot tracks a computed_mask over rate categories so partial evaluations (PreparedPair)
 *   only evaluate exp() for active rate categories while sharing results with full calls. */
const EXP_CACHE_SLOTS: usize = 16;

struct ExpSlot {
    len_bits: u64,
    mask: u32,
    data: [f64; MAXCODES * N_DEFAULT_RATE_CATS as usize],
}

struct ExpEigenCache {
    tm_addr: usize,
    tm_hash: u64,
    n_codes: usize,
    nr: usize,
    rates_bits: [u64; N_DEFAULT_RATE_CATS as usize],
    min_row: [f64; MAXCODES],
    next_evict: usize,
    slots: Box<[ExpSlot; EXP_CACHE_SLOTS]>,
}

impl ExpEigenCache {
    fn new() -> Self {
        let v: Vec<ExpSlot> = (0..EXP_CACHE_SLOTS)
            .map(|_| ExpSlot { len_bits: u64::MAX, mask: 0, data: [0.0; MAXCODES * N_DEFAULT_RATE_CATS as usize] })
            .collect();
        let slots: Box<[ExpSlot; EXP_CACHE_SLOTS]> = v.into_boxed_slice().try_into().ok().unwrap();
        ExpEigenCache {
            tm_addr: 0,
            tm_hash: 0,
            n_codes: 0,
            nr: 0,
            rates_bits: [0; N_DEFAULT_RATE_CATS as usize],
            min_row: [0.0; MAXCODES],
            next_evict: 1,
            slots,
        }
    }

    #[inline(always)]
    fn tm_sig(t: &TransMat) -> (usize, u64) {
        let mut h: u64 = 0xcbf29ce484222325;
        for v in [t.eigenval[0], t.eigenval[1], t.eigenval[2], t.eigenval[3], t.eigenval[13], t.eigenval[19]] {
            h = (h ^ v.to_bits()).wrapping_mul(0x100000001b3);
        }
        (t as *const TransMat as usize, h)
    }

    #[inline]
    fn ensure_ctx(&mut self, tm: &TransMat, rates: &Rates, n_codes: usize) {
        let nr = rates.n_rate_categories as usize;
        let (addr, h) = Self::tm_sig(tm);
        if self.tm_addr == addr && self.tm_hash == h && self.n_codes == n_codes && self.nr == nr {
            let mut same = true;
            for r in 0..nr {
                if self.rates_bits[r] != rates.rates[r].to_bits() {
                    same = false;
                    break;
                }
            }
            if same {
                return;
            }
        }
        self.tm_addr = addr;
        self.tm_hash = h;
        self.n_codes = n_codes;
        self.nr = nr;
        for r in 0..nr {
            self.rates_bits[r] = rates.rates[r].to_bits();
        }
        for j in 0..n_codes {
            self.min_row[j] = (ML_MIN_REL_BRANCH_LENGTH * tm.eigenval[j]).exp();
        }
        for s in self.slots.iter_mut() {
            s.len_bits = u64::MAX;
            s.mask = 0;
        }
        self.slots[0].len_bits = ML_MIN_BRANCH_LENGTH.to_bits();
        self.next_evict = 1;
    }

    #[inline]
    fn get_or_fill(&mut self, length: f64, tm: &TransMat, rates: &Rates, n_codes: usize, needed_mask: u32) -> &[f64] {
        self.ensure_ctx(tm, rates, n_codes);
        let bits = length.to_bits();
        let idx = if bits == self.slots[0].len_bits {
            0
        } else {
            let mut found = None;
            for k in 1..EXP_CACHE_SLOTS {
                if self.slots[k].len_bits == bits {
                    found = Some(k);
                    break;
                }
            }
            match found {
                Some(k) => k,
                None => {
                    let k = self.next_evict;
                    self.next_evict = if k + 1 < EXP_CACHE_SLOTS { k + 1 } else { 1 };
                    self.slots[k].len_bits = bits;
                    self.slots[k].mask = 0;
                    k
                }
            }
        };
        let slot = &mut self.slots[idx];
        let mut missing = needed_mask & !slot.mask;
        if missing != 0 {
            let min_row = &self.min_row[..n_codes];
            while missing != 0 {
                let r = missing.trailing_zeros() as usize;
                missing &= missing - 1;
                let rel_len = length * rates.rates[r];
                let row = &mut slot.data[r * n_codes..r * n_codes + n_codes];
                if rel_len < ML_MIN_REL_BRANCH_LENGTH {
                    row.copy_from_slice(min_row);
                } else {
                    for j in 0..n_codes {
                        row[j] = (rel_len * tm.eigenval[j]).exp();
                    }
                }
            }
            slot.mask |= needed_mask;
        }
        &slot.data[..n_codes * self.nr]
    }
}

thread_local! {
    static EXP_CACHE: std::cell::RefCell<ExpEigenCache> = std::cell::RefCell::new(ExpEigenCache::new());
}

#[inline]
fn fill_exp_eigen_cached(length: f64, tm: &TransMat, rates: &Rates, n_codes: usize, out: &mut [f64]) {
    let nr = rates.n_rate_categories as usize;
    let full_mask = if nr >= 32 { !0u32 } else { (1u32 << nr) - 1 };
    EXP_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        let src = cache.get_or_fill(length, tm, rates, n_codes, full_mask);
        out.copy_from_slice(src);
    });
}

#[inline]
fn eval_prepared_cached(prep: &mut crate::fastml::PreparedPair, length: f64, tm: &TransMat, rates: &Rates,
                        n_codes: usize) -> f64 {
    let needed = prep.used_rates_mask();
    EXP_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        let ee = cache.get_or_fill(length, tm, rates, n_codes, needed);
        prep.eval(ee)
    })
}

pub fn p_same_vector(length: f64, rates: &Rates) -> Vec<f64> {
    let n = rates.n_rate_categories as usize;
    let mut p_same = vec![0.0f64; n];
    for i_rate in 0..n {
        p_same[i_rate] = 0.25 + 0.75 * ((-4.0 / 3.0) * (length * rates.rates[i_rate]).abs()).exp();
    }
    p_same
}

pub fn p_diff_vector(p_same: &[f64], rates: &Rates) -> Vec<f64> {
    let n = rates.n_rate_categories as usize;
    let mut p_diff = vec![0.0f64; n];
    for i_rate in 0..n {
        p_diff[i_rate] = (1.0 - p_same[i_rate]) / 3.0;
    }
    p_diff
}

pub fn exp_eigen_rates(length: f64, transmat: &TransMat, rates: &Rates) -> Vec<f64> {
    let n_codes = opts().n_codes;
    let n = rates.n_rate_categories as usize;
    let mut expeigen = vec![0.0f64; n_codes * n];
    for i_rate in 0..n {
        for j in 0..n_codes {
            let mut rel_len = length * rates.rates[i_rate];
            /* very short branch lengths lead to numerical problems so prevent them */
            if rel_len < ML_MIN_REL_BRANCH_LENGTH {
                rel_len = ML_MIN_REL_BRANCH_LENGTH;
            }
            expeigen[i_rate * n_codes + j] = (rel_len * transmat.eigenval[j]).exp();
        }
    }
    expeigen
}

/// Diagnostic dump of PairLogLk (protein) before the assert fires.
fn pair_log_lk_numerical_problem(lk_ab: f64, length: f64, i: usize, n_codes: usize, i_rate: usize, rates: &Rates,
                                 w_a: f64, w_b: f64, code_a: u8, code_b: u8, f_a: &[f64], f_b: &[f64],
                                 tm: &TransMat, expeigen: &[f64]) {
    let mut s = String::new();
    s.push_str("# FastTree.c::PairLogLk -- numerical problem!\n");
    s.push_str("# This block is intended for loading into R\n");
    s.push_str(&format!("lkAB = {}\n", fmt_g(lk_ab, 8)));
    s.push_str(&format!("Branch_length= {}\nalignment_position={}\nnCodes={}\nrate_category={}\nrate={}\n",
                        fmt_g(length, 8), i, n_codes, i_rate, fmt_g(rates.rates[i_rate], 8)));
    s.push_str(&format!("wA={}\nwB={}\n", fmt_g(w_a, 8), fmt_g(w_b, 8)));
    s.push_str(&format!("codeA = {}\ncodeB = {}\n", code_a, code_b));
    let vec_line = |name: &str, v: &dyn Fn(usize) -> f64| -> String {
        let mut l = format!("{} = c(", name);
        for j in 0..n_codes {
            l.push_str(&format!("{} {}", if j == 0 { "" } else { "," }, fmt_g(v(j), 8)));
        }
        l.push_str(")\n");
        l
    };
    s.push_str(&vec_line("fA", &|j| f_a[j]));
    s.push_str(&vec_line("fB", &|j| f_b[j]));
    s.push_str(&vec_line("stat", &|j| tm.stat[j]));
    s.push_str(&vec_line("eigenval", &|j| tm.eigenval[j]));
    s.push_str(&vec_line("expeigen", &|j| expeigen[j]));
    let mat_line = |name: &str, m: &dyn Fn(usize, usize) -> f64| -> String {
        let mut l = format!("{} = c(", name);
        for j in 0..n_codes {
            for k in 0..n_codes {
                l.push_str(&format!("{} {}", if j == 0 && k == 0 { "" } else { "," }, fmt_g(m(j, k), 8)));
            }
        }
        l.push_str(")\n");
        l
    };
    s.push_str(&mat_line("codeFreq", &|j, k| tm.code_freq[j][k]));
    s.push_str(&mat_line("eigeninv", &|j, k| tm.eigeninv[j][k]));
    s.push_str("# Transform into matrices and compute un-rotated vectors for profiles A and B\n");
    s.push_str("codeFreq = matrix(codeFreq,nrow=20);\n");
    s.push_str("eigeninv = matrix(eigeninv,nrow=20);\n");
    s.push_str("unrotA = stat * (eigeninv %*% fA)\n");
    s.push_str("unrotB = stat * (eigeninv %*% fB)\n");
    s.push_str("# End of R block\n");
    eprint!("{}", s);
}

pub fn pair_log_lk(p_a: &Profile, p_b: &Profile, length: f64, n_pos: i32, transmat: Option<&TransMat>,
                   rates: &Rates, site_likelihoods: Option<&mut [f64]>) -> f64 {
    let n_codes = opts().n_codes;
    let mut site_likelihoods = site_likelihoods;
    let mut lk = 1.0f64;
    let mut loglk = 0.0f64; /* stores underflow of lk during the loop over positions */
    assert!(rates.n_rate_categories > 0);
    let np = n_pos as usize;
    let nr = rates.n_rate_categories as usize;
    if crate::accel::fast_paths() {
        return match transmat {
            Some(tm) => {
                if nr <= N_DEFAULT_RATE_CATS as usize {
                    let mut ee = [0.0f64; MAXCODES * N_DEFAULT_RATE_CATS as usize];
                    let slice = &mut ee[..n_codes * nr];
                    fill_exp_eigen_cached(length, tm, rates, n_codes, slice);
                    crate::fastml::pair_log_lk_mat(p_a, p_b, n_pos, tm, rates, slice, site_likelihoods)
                } else {
                    let expeigen_rates = exp_eigen_rates(length, tm, rates);
                    crate::fastml::pair_log_lk_mat(p_a, p_b, n_pos, tm, rates, &expeigen_rates, site_likelihoods)
                }
            }
            None => {
                assert!(n_codes == 4);
                if nr <= N_DEFAULT_RATE_CATS as usize {
                    let mut ps = [0.0f64; N_DEFAULT_RATE_CATS as usize];
                    let mut pd = [0.0f64; N_DEFAULT_RATE_CATS as usize];
                    fill_p_same_diff(length, rates, &mut ps[..nr], &mut pd[..nr]);
                    crate::fastml::pair_log_lk_jc(p_a, p_b, n_pos, rates, &ps[..nr], &pd[..nr], site_likelihoods)
                } else {
                    let p_same = p_same_vector(length, rates);
                    let p_diff = p_diff_vector(&p_same, rates);
                    crate::fastml::pair_log_lk_jc(p_a, p_b, n_pos, rates, &p_same, &p_diff, site_likelihoods)
                }
            }
        };
    }
    let expeigen_rates = match transmat {
        Some(tm) => exp_eigen_rates(length, tm, rates),
        None => Vec::new(),
    };

    match transmat {
        None => {
            /* Jukes-Cantor */
            assert!(n_codes == 4);
            let p_same = p_same_vector(length, rates);
            let p_diff = p_diff_vector(&p_same, rates);

            let mut i_freq_a: usize = 0;
            let mut i_freq_b: usize = 0;
            for i in 0..np {
                let i_rate = rates.ratecat[i] as usize;
                let w_a = p_a.weights[i];
                let w_b = p_b.weights[i];
                let code_a = p_a.codes[i];
                let code_b = p_b.codes[i];
                let off_a = get_freq(&p_a.weights, &p_a.codes, i, &mut i_freq_a, n_codes);
                let off_b = get_freq(&p_b.weights, &p_b.codes, i, &mut i_freq_b, n_codes);
                let mut lk_ab = 0.0f64;

                match (off_a, off_b) {
                    (None, None) => {
                        if code_a == NOCODE {
                            /* A is all gaps; gap to anything gives 0.25 */
                            lk_ab = 0.25;
                        } else if code_b == NOCODE {
                            /* B is all gaps */
                            lk_ab = 0.25;
                        } else if code_a == code_b {
                            /* A and B match */
                            lk_ab = p_same[i_rate] * w_a * w_b + 0.25 * (1.0 - w_a * w_b);
                        } else {
                            /* codeA != codeB */
                            lk_ab = p_diff[i_rate] * w_a * w_b + 0.25 * (1.0 - w_a * w_b);
                        }
                    }
                    (None, Some(ob)) => {
                        /* Compare codeA to profile of B */
                        let f_b = &p_b.vectors[ob..ob + 4];
                        if code_a == NOCODE {
                            lk_ab = 0.25;
                        } else {
                            lk_ab = w_a * (p_diff[i_rate] + f_b[code_a as usize] * (p_same[i_rate] - p_diff[i_rate]))
                                + (1.0 - w_a) * 0.25;
                        }
                    }
                    (Some(oa), None) => {
                        /* Compare codeB to profile of A */
                        let f_a = &p_a.vectors[oa..oa + 4];
                        if code_b == NOCODE {
                            lk_ab = 0.25;
                        } else {
                            lk_ab = w_b * (p_diff[i_rate] + f_a[code_b as usize] * (p_same[i_rate] - p_diff[i_rate]))
                                + (1.0 - w_b) * 0.25;
                        }
                    }
                    (Some(oa), Some(ob)) => {
                        /* both are full profiles */
                        let f_a = &p_a.vectors[oa..oa + 4];
                        let f_b = &p_b.vectors[ob..ob + 4];
                        for j in 0..4 {
                            lk_ab += f_b[j] * (f_a[j] * p_same[i_rate] + (1.0 - f_a[j]) * p_diff[i_rate]); /* P(A|B) */
                        }
                    }
                }
                assert!(lk_ab > 0.0);
                lk *= lk_ab;
                while lk < LK_UNDERFLOW {
                    lk *= LK_UNDERFLOW_INV;
                    loglk -= LOG_LK_UNDERFLOW;
                }
                if let Some(s) = site_likelihoods.as_deref_mut() {
                    s[i] *= lk_ab;
                }
            }
        }
        Some(tm) if n_codes == 4 => {
            /* matrix model on nucleotides */
            let mut i_freq_a: usize = 0;
            let mut i_freq_b: usize = 0;
            let mut f_amix = [0.0f64; 4];
            let mut f_bmix = [0.0f64; 4];
            let f_gap = &tm.code_freq[NOCODE as usize];

            for i in 0..np {
                let i_rate = rates.ratecat[i] as usize;
                let expeigen = &expeigen_rates[i_rate * 4..i_rate * 4 + 4];
                let w_a = p_a.weights[i];
                let w_b = p_b.weights[i];
                if w_a == 0.0 && w_b == 0.0 && p_a.codes[i] == NOCODE && p_b.codes[i] == NOCODE {
                    /* Likelihood of A vs B is 1, so nothing changes */
                    continue;
                }
                let off_a = get_freq(&p_a.weights, &p_a.codes, i, &mut i_freq_a, n_codes);
                let off_b = get_freq(&p_b.weights, &p_b.codes, i, &mut i_freq_b, n_codes);
                let mut f_a: &[f64] = match off_a {
                    Some(o) => &p_a.vectors[o..o + 4],
                    None => &tm.code_freq[p_a.codes[i] as usize][..],
                };
                if w_a > 0.0 && w_a < 1.0 {
                    for j in 0..4 {
                        f_amix[j] = w_a * f_a[j] + (1.0 - w_a) * f_gap[j];
                    }
                    f_a = &f_amix;
                }
                let mut f_b: &[f64] = match off_b {
                    Some(o) => &p_b.vectors[o..o + 4],
                    None => &tm.code_freq[p_b.codes[i] as usize][..],
                };
                if w_b > 0.0 && w_b < 1.0 {
                    for j in 0..4 {
                        f_bmix[j] = w_b * f_b[j] + (1.0 - w_b) * f_gap[j];
                    }
                    f_b = &f_bmix;
                }
                /* SSE3 instructions do not speed this step up */
                let mut lk_ab = 0.0f64;
                for j in 0..4 {
                    lk_ab += expeigen[j] * f_a[j] * f_b[j];
                }
                assert!(lk_ab > 0.0);
                if let Some(s) = site_likelihoods.as_deref_mut() {
                    s[i] *= lk_ab;
                }
                lk *= lk_ab;
                while lk < LK_UNDERFLOW {
                    lk *= LK_UNDERFLOW_INV;
                    loglk -= LOG_LK_UNDERFLOW;
                }
                while lk > LK_UNDERFLOW_INV {
                    lk *= LK_UNDERFLOW;
                    loglk += LOG_LK_UNDERFLOW;
                }
            }
        }
        Some(tm) if n_codes == 20 => {
            /* matrix model on amino acids */
            let mut i_freq_a: usize = 0;
            let mut i_freq_b: usize = 0;
            let mut f_amix = [0.0f64; 20];
            let mut f_bmix = [0.0f64; 20];
            let f_gap = &tm.code_freq[NOCODE as usize];

            for i in 0..np {
                let i_rate = rates.ratecat[i] as usize;
                let expeigen = &expeigen_rates[i_rate * 20..i_rate * 20 + 20];
                let w_a = p_a.weights[i];
                let w_b = p_b.weights[i];
                if w_a == 0.0 && w_b == 0.0 && p_a.codes[i] == NOCODE && p_b.codes[i] == NOCODE {
                    /* Likelihood of A vs B is 1, so nothing changes */
                    continue;
                }
                let off_a = get_freq(&p_a.weights, &p_a.codes, i, &mut i_freq_a, n_codes);
                let off_b = get_freq(&p_b.weights, &p_b.codes, i, &mut i_freq_b, n_codes);
                let mut f_a: &[f64] = match off_a {
                    Some(o) => &p_a.vectors[o..o + 20],
                    None => &tm.code_freq[p_a.codes[i] as usize][..],
                };
                if w_a > 0.0 && w_a < 1.0 {
                    for j in 0..20 {
                        f_amix[j] = w_a * f_a[j] + (1.0 - w_a) * f_gap[j];
                    }
                    f_a = &f_amix;
                }
                let mut f_b: &[f64] = match off_b {
                    Some(o) => &p_b.vectors[o..o + 20],
                    None => &tm.code_freq[p_b.codes[i] as usize][..],
                };
                if w_b > 0.0 && w_b < 1.0 {
                    for j in 0..20 {
                        f_bmix[j] = w_b * f_b[j] + (1.0 - w_b) * f_gap[j];
                    }
                    f_b = &f_bmix;
                }
                let lk_ab = vector_multiply3_sum(expeigen, f_a, f_b, 20);
                if !(lk_ab > 0.0) {
                    /* a numerical problem that needs to be addressed elsewhere, so report all the details */
                    pair_log_lk_numerical_problem(lk_ab, length, i, n_codes, i_rate, rates, w_a, w_b,
                                                  p_a.codes[i], p_b.codes[i], f_a, f_b, tm, expeigen);
                }
                assert!(lk_ab > 0.0);
                if let Some(s) = site_likelihoods.as_deref_mut() {
                    s[i] *= lk_ab;
                }
                lk *= lk_ab;
                while lk < LK_UNDERFLOW {
                    lk *= LK_UNDERFLOW_INV;
                    loglk -= LOG_LK_UNDERFLOW;
                }
                while lk > LK_UNDERFLOW_INV {
                    lk *= LK_UNDERFLOW;
                    loglk += LOG_LK_UNDERFLOW;
                }
            }
        }
        Some(_) => panic!("illegal nCodes"),
    }
    loglk += lk.ln();
    counters::inc(&counters::N_LK_COMPUTE);
    loglk
}

pub fn ml_quartet_log_lk(p_a: &Profile, p_b: &Profile, p_c: &Profile, p_d: &Profile, n_pos: i32,
                         transmat: Option<&TransMat>, rates: &Rates, branch_lengths: &[f64; 5],
                         site_likelihoods: Option<&mut [f64]>) -> f64 {
    let p_ab = posterior_profile(p_a, p_b, branch_lengths[0], branch_lengths[1], transmat, rates, n_pos, 0);
    let p_cd = posterior_profile(p_c, p_d, branch_lengths[2], branch_lengths[3], transmat, rates, n_pos, 0);
    let mut site_likelihoods = site_likelihoods;
    if let Some(s) = site_likelihoods.as_deref_mut() {
        for i in 0..n_pos as usize {
            s[i] = 1.0;
        }
    }
    /* Roughly, P(A,B,C,D) = P(A) P(B|A) P(D|C) P(AB | CD) */
    pair_log_lk(p_a, p_b, branch_lengths[0] + branch_lengths[1], n_pos, transmat, rates,
                site_likelihoods.as_deref_mut())
        + pair_log_lk(p_c, p_d, branch_lengths[2] + branch_lengths[3], n_pos, transmat, rates,
                      site_likelihoods.as_deref_mut())
        + pair_log_lk(&p_ab, &p_cd, branch_lengths[4], n_pos, transmat, rates, site_likelihoods.as_deref_mut())
}

/// PairNegLogLk with the quartet_opt_t fields passed explicitly
#[inline]
fn pair_neg_log_lk(x: f64, pair1: &Profile, pair2: &Profile, n_pos: i32, transmat: Option<&TransMat>,
                   rates: &Rates, n_eval: &mut i32) -> f64 {
    *n_eval += 1;
    let loglk = pair_log_lk(pair1, pair2, x, n_pos, transmat, rates, None);
    assert!(loglk < 1e100);
    if opts().verbose > 5 {
        eprint!("PairLogLk({:.4}) =  {:.4}\n", x, loglk);
    }
    -loglk
}

/// onedimenmin over the length between pair1 and pair2 (xmin MLMinBranchLength, xmax 6.0)
#[inline]
fn optimize_pair_length(pair1: &Profile, pair2: &Profile, xguess: f64, n_pos: i32, transmat: Option<&TransMat>,
                        rates: &Rates, n_eval: &mut i32, negloglk: &mut f64) -> f64 {
    let (len, _) = optimize_pair_length_opt_star(pair1, pair2, xguess, n_pos, transmat, rates, n_eval, negloglk, false);
    len
}

/// Same as `optimize_pair_length`, optionally evaluating `pair_log_lk` at
/// `ML_MIN_BRANCH_LENGTH` on the same pre-transposed PreparedPair slab.
fn optimize_pair_length_opt_star(pair1: &Profile, pair2: &Profile, xguess: f64, n_pos: i32, transmat: Option<&TransMat>,
                                 rates: &Rates, n_eval: &mut i32, negloglk: &mut f64, want_star: bool) -> (f64, f64) {
    let mut f2x = 0.0f64;
    if crate::accel::fast_paths() {
        if let Some(tm) = transmat {
            if let Some(mut prep) = crate::fastml::try_prepare_pair_mat(pair1, pair2, n_pos, tm, rates) {
                let n_codes = opts().n_codes;
                let verbose = opts().verbose;
                let best = {
                    let mut f = |x: f64| {
                        *n_eval += 1;
                        let loglk = eval_prepared_cached(&mut prep, x, tm, rates, n_codes);
                        assert!(loglk < 1e100);
                        if verbose > 5 {
                            eprint!("PairLogLk({:.4}) =  {:.4}\n", x, loglk);
                        }
                        -loglk
                    };
                    onedimenmin(ML_MIN_BRANCH_LENGTH, xguess, 6.0, &mut f, ML_FTOL_BRANCH_LENGTH,
                                ML_MIN_BRANCH_LENGTH_TOLERANCE, negloglk, &mut f2x)
                };
                let loglk_star = if want_star {
                    *n_eval += 1;
                    let loglk = eval_prepared_cached(&mut prep, ML_MIN_BRANCH_LENGTH, tm, rates, n_codes);
                    assert!(loglk < 1e100);
                    if verbose > 5 {
                        eprint!("PairLogLk({:.4}) =  {:.4}\n", ML_MIN_BRANCH_LENGTH, loglk);
                    }
                    loglk
                } else {
                    0.0
                };
                prep.release();
                return (best, loglk_star);
            }
        }
    }
    let best = {
        let mut f = |x: f64| pair_neg_log_lk(x, pair1, pair2, n_pos, transmat, rates, &mut *n_eval);
        onedimenmin(ML_MIN_BRANCH_LENGTH, xguess, 6.0, &mut f, ML_FTOL_BRANCH_LENGTH,
                    ML_MIN_BRANCH_LENGTH_TOLERANCE, negloglk, &mut f2x)
    };
    let loglk_star = if want_star {
        -pair_neg_log_lk(ML_MIN_BRANCH_LENGTH, pair1, pair2, n_pos, transmat, rates, n_eval)
    } else {
        0.0
    };
    (best, loglk_star)
}

pub fn ml_quartet_optimize(p_a: &Profile, p_b: &Profile, p_c: &Profile, p_d: &Profile, n_pos: i32,
                           transmat: Option<&TransMat>, rates: &Rates, branch_lengths: &mut [f64; 5],
                           p_star_test: Option<&mut bool>, site_likelihoods: Option<&mut [f64]>) -> f64 {
    ml_quartet_optimize_inner(p_a, p_b, p_c, p_d, n_pos, transmat, rates, branch_lengths, p_star_test, site_likelihoods,
                              None)
}

fn ml_quartet_optimize_inner(p_a: &Profile, p_b: &Profile, p_c: &Profile, p_d: &Profile, n_pos: i32,
                             transmat: Option<&TransMat>, rates: &Rates, branch_lengths: &mut [f64; 5],
                             p_star_test: Option<&mut bool>, site_likelihoods: Option<&mut [f64]>,
                             cancel: Option<&std::sync::atomic::AtomicBool>) -> f64 {
    let o = opts();
    let cancelled = || cancel.map_or(false, |c| c.load(std::sync::atomic::Ordering::Relaxed));
    let mut start_length = [0.0f64; 5];
    for j in 0..5 {
        start_length[j] = branch_lengths[j];
        if branch_lengths[j] < ML_MIN_BRANCH_LENGTH {
            branch_lengths[j] = ML_MIN_BRANCH_LENGTH;
        }
    }
    let mut n_eval: i32 = 0;
    let mut negloglk = 0.0f64;
    let mut site_likelihoods = site_likelihoods;
    let mut p_star_test = p_star_test;

    if let Some(st) = p_star_test.as_deref_mut() {
        *st = false;
    }

    if cancelled() {
        return 0.0;
    }

    /* First optimize internal branch, then branch to A, B, C, D, in turn
       May use star test to quit after internal branch */
    let p_ab = posterior_profile(p_a, p_b, branch_lengths[LEN_A], branch_lengths[LEN_B], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    let p_cd = posterior_profile(p_c, p_d, branch_lengths[LEN_C], branch_lengths[LEN_D], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    let want_star = p_star_test.is_some();
    let (len_i, loglk_star) = optimize_pair_length_opt_star(&p_ab, &p_cd, branch_lengths[LEN_I], n_pos, transmat, rates,
                                                            &mut n_eval, &mut negloglk, want_star);
    branch_lengths[LEN_I] = len_i;

    if let Some(st) = p_star_test.as_deref_mut() {
        assert!(site_likelihoods.is_none());
        if loglk_star < -negloglk - o.close_log_lk_limit {
            *st = true;
            let off = pair_log_lk(p_a, p_b, branch_lengths[LEN_A] + branch_lengths[LEN_B], n_pos, transmat, rates, None)
                + pair_log_lk(p_c, p_d, branch_lengths[LEN_C] + branch_lengths[LEN_D], n_pos, transmat, rates, None);
            return -negloglk + off;
        }
    }
    if cancelled() {
        return 0.0;
    }
    drop(p_ab);
    let p_bcd = posterior_profile(p_b, &p_cd, branch_lengths[LEN_B], branch_lengths[LEN_I], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    branch_lengths[LEN_A] = optimize_pair_length(p_a, &p_bcd, branch_lengths[LEN_A], n_pos, transmat, rates,
                                                 &mut n_eval, &mut negloglk);
    if cancelled() {
        return 0.0;
    }
    drop(p_bcd);
    let p_acd = posterior_profile(p_a, &p_cd, branch_lengths[LEN_A], branch_lengths[LEN_I], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    branch_lengths[LEN_B] = optimize_pair_length(p_b, &p_acd, branch_lengths[LEN_B], n_pos, transmat, rates,
                                                 &mut n_eval, &mut negloglk);
    if cancelled() {
        return 0.0;
    }
    drop(p_acd);
    drop(p_cd);
    let p_ab = posterior_profile(p_a, p_b, branch_lengths[LEN_A], branch_lengths[LEN_B], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    let p_abd = posterior_profile(&p_ab, p_d, branch_lengths[LEN_I], branch_lengths[LEN_D], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    branch_lengths[LEN_C] = optimize_pair_length(p_c, &p_abd, branch_lengths[LEN_C], n_pos, transmat, rates,
                                                 &mut n_eval, &mut negloglk);
    if cancelled() {
        return 0.0;
    }
    drop(p_abd);
    let p_abc = posterior_profile(&p_ab, p_c, branch_lengths[LEN_I], branch_lengths[LEN_C], transmat, rates, n_pos, 0);
    if cancelled() {
        return 0.0;
    }
    branch_lengths[LEN_D] = optimize_pair_length(p_d, &p_abc, branch_lengths[LEN_D], n_pos, transmat, rates,
                                                 &mut n_eval, &mut negloglk);
    if cancelled() {
        return 0.0;
    }

    /* Compute the total quartet likelihood
       PairLogLk(ABC,D) + PairLogLk(AB,C) + PairLogLk(A,B) */
    let loglk_abc_vs_d = -negloglk;
    if let Some(s) = site_likelihoods.as_deref_mut() {
        for j in 0..n_pos as usize {
            s[j] = 1.0;
        }
        pair_log_lk(&p_abc, p_d, branch_lengths[LEN_D], n_pos, transmat, rates, Some(s));
    }
    let quartetloglk = loglk_abc_vs_d
        + pair_log_lk(&p_ab, p_c, branch_lengths[LEN_I] + branch_lengths[LEN_C], n_pos, transmat, rates,
                      site_likelihoods.as_deref_mut())
        + pair_log_lk(p_a, p_b, branch_lengths[LEN_A] + branch_lengths[LEN_B], n_pos, transmat, rates,
                      site_likelihoods.as_deref_mut());

    drop(p_abc);
    drop(p_ab);

    if o.verbose > 3 {
        let loglk_start = ml_quartet_log_lk(p_a, p_b, p_c, p_d, n_pos, transmat, rates, &start_length, None);
        eprint!("Optimize loglk from {:.5} to {:.5} eval {} lengths from\n   {:.5} {:.5} {:.5} {:.5} {:.5} to\n   {:.5} {:.5} {:.5} {:.5} {:.5}\n",
                loglk_start, quartetloglk, n_eval,
                start_length[0], start_length[1], start_length[2], start_length[3], start_length[4],
                branch_lengths[0], branch_lengths[1], branch_lengths[2], branch_lengths[3], branch_lengths[4]);
    }
    quartetloglk
}

pub fn ml_quartet_nni(profiles: [&Profile; 4], transmat: Option<&TransMat>, rates: &Rates, n_pos: i32,
                      n_constraints: i32, criteria: &mut [f64; 3], length: &mut [f64; 5], b_fast: bool) -> Nni {
    let o = opts();
    let len = length;
    let (ab, ac, ad) = (Nni::ABvsCD as usize, Nni::ACvsBD as usize, Nni::ADvsBC as usize);
    let mut len_ab_vs_cd: [f64; 5] = [len[LEN_A], len[LEN_B], len[LEN_C], len[LEN_D], len[LEN_I]];
    let mut len_ac_vs_bd: [f64; 5] = [len[LEN_A], len[LEN_C], len[LEN_B], len[LEN_D], len[LEN_I]]; /* Swap B & C */
    let mut len_ad_vs_bc: [f64; 5] = [len[LEN_A], len[LEN_D], len[LEN_C], len[LEN_B], len[LEN_I]]; /* Swap B & D */
    let mut b_consider_ac = true;
    let mut b_consider_ad = true;
    let mut b_fast = b_fast;
    let n_rounds = if o.ml_accuracy < 2 { 2 } else { o.ml_accuracy };
    let mut penalty = [0.0f64; 3];
    crate::profile::quartet_constraint_penalties(profiles, n_constraints, &mut penalty);
    if penalty[ab] > penalty[ac] || penalty[ab] > penalty[ad] {
        b_fast = false;
    }

    let mut i_round = 0;
    while i_round < n_rounds {
        if crate::accel::fast_paths() && crate::pool::avail_threads() > 1 {
            /* The three topologies of a round are independent: optimise them
               concurrently. AC/AD are speculative when the star test may end
               the round; cancel them immediately on star hit and commit their
               operation counters only if used. */
            use std::sync::atomic::{AtomicBool, Ordering};
            type QRes = Option<(f64, [f64; 5], bool, counters::Deltas)>;
            let mut slots: [QRes; 3] = [None, None, None];
            let sp = crate::pool::SyncMut::new(slots.as_mut_ptr());
            let cancel = AtomicBool::new(false);
            let inputs = [(1usize, 2usize, 3usize, len_ab_vs_cd), (2, 1, 3, len_ac_vs_bd), (3, 2, 1, len_ad_vs_bc)];
            let mut tasks = [0usize; 3];
            let mut n_tasks = 0usize;
            tasks[n_tasks] = 0;
            n_tasks += 1;
            if b_consider_ac {
                tasks[n_tasks] = 1;
                n_tasks += 1;
            }
            if b_consider_ad {
                tasks[n_tasks] = 2;
                n_tasks += 1;
            }
            crate::pool::par_chunks(n_tasks, &|k| {
                let t = tasks[k];
                let (b, c, d, mut lens) = inputs[t];
                let mut star = false;
                let star_arg = if t == 0 && b_fast { Some(&mut star) } else { None };
                let cancel_arg = if t != 0 && b_fast { Some(&cancel) } else { None };
                let (v, deltas) = counters::capture(|| {
                    ml_quartet_optimize_inner(profiles[0], profiles[b], profiles[c], profiles[d], n_pos, transmat,
                                              rates, &mut lens, star_arg, None, cancel_arg)
                });
                if t == 0 && star {
                    cancel.store(true, Ordering::Relaxed);
                }
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { *sp.at(t) = Some((v, lens, star, deltas)) };
            });
            let (v, lens, star, deltas) = slots[0].take().unwrap();
            counters::commit(deltas);
            len_ab_vs_cd = lens;
            criteria[ab] = v - penalty[ab];
            if star {
                counters::inc(&counters::N_STAR_TESTS);
                criteria[ac] = -1e20;
                criteria[ad] = -1e20;
                len[LEN_I] = len_ab_vs_cd[LEN_I];
                return Nni::ABvsCD;
            }
            if let Some((v, lens, _, deltas)) = slots[1].take() {
                counters::commit(deltas);
                len_ac_vs_bd = lens;
                criteria[ac] = v - penalty[ac];
            }
            if let Some((v, lens, _, deltas)) = slots[2].take() {
                counters::commit(deltas);
                len_ad_vs_bc = lens;
                criteria[ad] = v - penalty[ad];
            }
        } else {
            let mut b_star_test = false;
            criteria[ab] = ml_quartet_optimize(profiles[0], profiles[1], profiles[2], profiles[3], n_pos, transmat, rates,
                                               &mut len_ab_vs_cd, if b_fast { Some(&mut b_star_test) } else { None }, None)
                - penalty[ab]; /* subtract penalty b/c we are trying to maximize log lk */

            if b_star_test {
                counters::inc(&counters::N_STAR_TESTS);
                criteria[ac] = -1e20;
                criteria[ad] = -1e20;
                len[LEN_I] = len_ab_vs_cd[LEN_I];
                return Nni::ABvsCD;
            }
            if b_consider_ac {
                criteria[ac] = ml_quartet_optimize(profiles[0], profiles[2], profiles[1], profiles[3], n_pos, transmat,
                                                   rates, &mut len_ac_vs_bd, None, None)
                    - penalty[ac];
            }
            if b_consider_ad {
                criteria[ad] = ml_quartet_optimize(profiles[0], profiles[3], profiles[2], profiles[1], n_pos, transmat,
                                                   rates, &mut len_ad_vs_bc, None, None)
                    - penalty[ad];
            }
        }
        if o.ml_accuracy < 2 {
            /* If clearly worse then ABvsCD, or have short internal branch length and worse, then give up */
            if criteria[ac] < criteria[ab] - o.close_log_lk_limit
                || (len_ac_vs_bd[LEN_I] <= 2.0 * ML_MIN_BRANCH_LENGTH && criteria[ac] < criteria[ab])
            {
                b_consider_ac = false;
            }
            if criteria[ad] < criteria[ab] - o.close_log_lk_limit
                || (len_ad_vs_bc[LEN_I] <= 2.0 * ML_MIN_BRANCH_LENGTH && criteria[ad] < criteria[ab])
            {
                b_consider_ad = false;
            }
            if !b_consider_ac && !b_consider_ad {
                break;
            }
            /* If clearly better than either alternative, then give up
               (Comparison is probably biased in favor of ABvsCD anyway) */
            if criteria[ac] > criteria[ab] + o.close_log_lk_limit && criteria[ac] > criteria[ad] + o.close_log_lk_limit {
                break;
            }
            if criteria[ad] > criteria[ab] + o.close_log_lk_limit && criteria[ad] > criteria[ac] + o.close_log_lk_limit {
                break;
            }
        }
        i_round += 1;
    } /* end loop over rounds */

    if o.verbose > 2 {
        eprint!("Optimized quartet for {} rounds: ABvsCD {:.5} ACvsBD {:.5} ADvsBC {:.5}\n",
                i_round, criteria[ab], criteria[ac], criteria[ad]);
    }
    if criteria[ac] > criteria[ab] && criteria[ac] > criteria[ad] {
        for i in 0..5 {
            len[i] = len_ac_vs_bd[i];
        }
        Nni::ACvsBD
    } else if criteria[ad] > criteria[ab] && criteria[ad] > criteria[ac] {
        for i in 0..5 {
            len[i] = len_ad_vs_bc[i];
        }
        Nni::ADvsBC
    } else {
        for i in 0..5 {
            len[i] = len_ab_vs_cd[i];
        }
        Nni::ABvsCD
    }
}

pub fn ml_pair_optimize(p_a: &Profile, p_b: &Profile, n_pos: i32, transmat: Option<&TransMat>, rates: &Rates,
                        branch_length: &mut f64) -> f64 {
    let mut n_eval: i32 = 0;
    let mut negloglk = 0.0f64;
    *branch_length = optimize_pair_length(p_a, p_b, *branch_length, n_pos, transmat, rates, &mut n_eval,
                                          &mut negloglk);
    -negloglk /* the log likelihood */
}

pub fn tree_length(nj: &mut Nj, recompute_profiles: bool) -> f64 {
    if recompute_profiles {
        let mut traversal2 = crate::tree::init_traversal(nj);
        let mut j = nj.root;
        loop {
            j = crate::tree::traverse_postorder(j, nj, &mut traversal2, None);
            if j < 0 {
                break;
            }
            /* nothing to do for leaves or root */
            if j >= nj.n_seq && j != nj.root {
                crate::profile::set_profile(nj, j, -1.0);
            }
        }
    }
    crate::nni::update_branch_lengths(nj);
    let mut total_len = 0.0f64;
    for i_node in 0..nj.maxnode as usize {
        total_len += nj.branchlength[i_node];
    }
    total_len
}

/// The postorder loop of TreeLogLk with the per-node pair likelihoods computed in
/// parallel batches. Each node's site likelihoods come back as a vector (a pair_log_lk
/// into a buffer of ones, so every entry is exactly that node's factor, or 1.0 where
/// upstream skips the position), and are then multiplied into the running product,
/// rescaled and summed in postorder exactly like the serial loop.
fn tree_log_lk_par(nj: &Nj, mut site_likelihood: Option<&mut [f64]>, mut site_loglk: Option<&mut [f64]>) -> f64 {
    let np = nj.n_pos as usize;
    let transmat = nj.transmat.as_deref();
    let order = postorder_internal(nj);
    let want_sites = site_likelihood.is_some();
    let batch = (crate::pool::n_threads() * 4).max(8);
    let mut loglk = 0.0f64;
    let mut lk_vals = vec![0.0f64; batch];
    let mut site_slab = if want_sites { vec![1.0f64; batch * np] } else { Vec::new() };
    for chunk in order.chunks(batch) {
        let lp = crate::pool::SyncMut::new(lk_vals.as_mut_ptr());
        let sp = crate::pool::SyncMut::new(site_slab.as_mut_ptr());
        crate::pool::par_blocks(chunk.len(), &|k| {
            let node = chunk[k];
            assert!(nj.child[node as usize].n_child >= 2);
            let children = nj.child[node as usize].child;
            let (c0, c1) = (children[0] as usize, children[1] as usize);
            let site_opt = if want_sites {
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                let s = unsafe { std::slice::from_raw_parts_mut(sp.at(k * np), np) };
                s.fill(1.0);
                Some(s)
            } else {
                None
            };
            let l = pair_log_lk(nj.prof(children[0]), nj.prof(children[1]), nj.branchlength[c0] + nj.branchlength[c1],
                                nj.n_pos, transmat, &nj.rates, site_opt);
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { *lp.at(k) = l };
        });
        for (k, &node) in chunk.iter().enumerate() {
            loglk += lk_vals[k];
            if let (Some(sl), Some(slk)) = (site_likelihood.as_deref_mut(), site_loglk.as_deref_mut()) {
                let factors = &site_slab[k * np..(k + 1) * np];
                for i in 0..np {
                    sl[i] *= factors[i];
                }
                /* prevent underflows */
                for i in 0..np {
                    while sl[i] < LK_UNDERFLOW {
                        sl[i] *= LK_UNDERFLOW_INV;
                        slk[i] -= LOG_LK_UNDERFLOW;
                    }
                }
            }
            if nj.child[node as usize].n_child == 3 {
                assert!(node == nj.root);
                let children = nj.child[node as usize].child;
                let (c0, c1, c2) = (children[0] as usize, children[1] as usize, children[2] as usize);
                let p_ab = posterior_profile(nj.prof(children[0]), nj.prof(children[1]), nj.branchlength[c0],
                                             nj.branchlength[c1], transmat, &nj.rates, nj.n_pos, 0);
                loglk += pair_log_lk(&p_ab, nj.prof(children[2]), nj.branchlength[c2], nj.n_pos, transmat, &nj.rates,
                                     site_likelihood.as_deref_mut());
            }
        }
    }
    loglk
}

pub fn tree_log_lk(nj: &Nj, site_loglk: Option<&mut [f64]>) -> f64 {
    let o = opts();
    if nj.n_seq < 2 {
        return 0.0;
    }
    let np = nj.n_pos as usize;
    let mut site_loglk = site_loglk;
    let mut loglk = 0.0f64;
    let mut site_likelihood: Option<Vec<f64>> = None;
    if let Some(sl) = site_loglk.as_deref_mut() {
        site_likelihood = Some(vec![1.0f64; np]);
        for i in 0..np {
            sl[i] = 0.0;
        }
    }
    let transmat = nj.transmat.as_deref();
    if parallel_tree_ops(nj) {
        loglk = tree_log_lk_par(nj, site_likelihood.as_deref_mut(), site_loglk.as_deref_mut());
    } else {
    let mut traversal = crate::tree::init_traversal(nj);
    let mut node = nj.root;
    loop {
        node = crate::tree::traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        let n_child = nj.child[node as usize].n_child;
        if n_child == 0 {
            continue;
        }
        assert!(n_child >= 2);
        let children = nj.child[node as usize].child;
        let (c0, c1) = (children[0] as usize, children[1] as usize);
        let loglkchild = pair_log_lk(nj.prof(children[0]), nj.prof(children[1]),
                                     nj.branchlength[c0] + nj.branchlength[c1],
                                     nj.n_pos, transmat, &nj.rates, site_likelihood.as_deref_mut());
        loglk += loglkchild;
        if let (Some(sl), Some(slk)) = (site_likelihood.as_deref_mut(), site_loglk.as_deref_mut()) {
            /* prevent underflows */
            for i in 0..np {
                while sl[i] < LK_UNDERFLOW {
                    sl[i] *= LK_UNDERFLOW_INV;
                    slk[i] -= LOG_LK_UNDERFLOW;
                }
            }
        }
        if o.verbose > 2 {
            eprint!("At {}: LogLk({}:{:.4},{}:{:.4}) = {:.3}\n",
                    node, children[0], nj.branchlength[c0], children[1], nj.branchlength[c1], loglkchild);
        }
        if nj.child[node as usize].n_child == 3 {
            assert!(node == nj.root);
            /* Infer the common parent of the 1st two to define the third... */
            let p_ab = posterior_profile(nj.prof(children[0]), nj.prof(children[1]),
                                         nj.branchlength[c0], nj.branchlength[c1],
                                         transmat, &nj.rates, nj.n_pos, 0);
            let c2 = children[2] as usize;
            let loglkup = pair_log_lk(&p_ab, nj.prof(children[2]), nj.branchlength[c2],
                                      nj.n_pos, transmat, &nj.rates, site_likelihood.as_deref_mut());
            loglk += loglkup;
            if o.verbose > 2 {
                eprint!("At root {}: LogLk(({}/{}),{}:{:.3}) = {:.3}\n",
                        node, children[0], children[1], children[2], nj.branchlength[c2], loglkup);
            }
        }
    }
    drop(traversal);
    }
    if let (Some(sl), Some(slk)) = (site_likelihood.as_deref(), site_loglk.as_deref_mut()) {
        for i in 0..np {
            slk[i] += sl[i].ln();
        }
    }

    /* For Jukes-Cantor we pay log(4) at each position (if ungapped); each gapped position
       in any sequence reduces the payment by log(4). For JTT or GTR no correction is needed. */
    if o.n_codes == 4 && nj.transmat.is_none() {
        let mut n_gaps: i32 = 0;
        let log_n_codes = (o.n_codes as f64).ln();
        /* integer counts: summed leaf by leaf (cache friendly), same values as per column */
        let mut gaps_at = vec![0i32; np];
        for node in 0..nj.n_seq {
            for (g, &c) in gaps_at.iter_mut().zip(&nj.prof(node).codes[..np]) {
                *g += (c == NOCODE) as i32;
            }
        }
        for i in 0..np {
            let n_gaps_this_pos = gaps_at[i];
            n_gaps += n_gaps_this_pos;
            if let Some(slk) = site_loglk.as_deref_mut() {
                slk[i] += n_gaps_this_pos as f64 * log_n_codes;
                if o.n_codes == 4 && nj.transmat.is_none() {
                    slk[i] -= log_n_codes;
                }
            }
        }
        loglk -= nj.n_pos as f64 * log_n_codes;
        loglk += n_gaps as f64 * log_n_codes; /* do not pay for gaps -- only Jukes-Cantor */
    }
    loglk
}

pub fn set_ml_gtr(nj: &mut Nj, freq_in: Option<&[f64; 4]>, fp_log: Option<&mut dyn Write>) {
    let o = opts();
    assert!(o.n_codes == 4);
    let mut freq = [0.0f64; 4];
    let mut rates = [0.0f64; 6];
    match freq_in {
        Some(f) => {
            for i in 0..4 {
                freq[i] = f[i];
            }
        }
        None => {
            let mut n: [i32; 4] = [1, 1, 1, 1]; /* pseudocounts */
            for i in 0..nj.n_seq {
                let codes = &nj.prof(i).codes;
                for i_pos in 0..nj.n_pos as usize {
                    if codes[i_pos] < 4 {
                        n[codes[i_pos] as usize] += 1;
                    }
                }
            }
            let sum = n[0] + n[1] + n[2] + n[3];
            for i in 0..4 {
                freq[i] = n[i] as f64 / sum as f64;
            }
        }
    }
    for i in 0..6 {
        rates[i] = 1.0;
    }
    let n_rounds = if o.ml_accuracy < 2 { 2 } else { o.ml_accuracy };
    for i in 0..n_rounds {
        for i_rate in 0..6usize {
            crate::io::progress_report("Optimizing GTR model, step %d of %d", (i * 6 + i_rate as i32 + 1) as i64, 12, 0, 0);
            let mut negloglk = 0.0f64;
            let mut f2x = 0.0f64;
            let xguess = rates[i_rate];
            let r = {
                let cur = rates;
                let mut f = |x: f64| gtr_neg_log_lk(x, &mut *nj, &freq, &cur, i_rate);
                onedimenmin(0.05, xguess, 20.0, &mut f, 0.001, 0.0001, &mut negloglk, &mut f2x)
            };
            rates[i_rate] = r;
        }
    }
    /* normalize gtr so last rate is 1 -- specifying that rate separately is useful for optimization only */
    for i in 0..5 {
        rates[i] /= rates[5];
    }
    rates[5] = 1.0;
    if o.verbose != 0 {
        eprint!("GTR Frequencies: {:.4} {:.4} {:.4} {:.4}\n", freq[0], freq[1], freq[2], freq[3]);
        eprint!("GTR rates(ac ag at cg ct gt) {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}\n",
                rates[0], rates[1], rates[2], rates[3], rates[4], rates[5]);
    }
    if let Some(fp) = fp_log {
        let _ = write!(fp, "GTRFreq\t{:.4}\t{:.4}\t{:.4}\t{:.4}\n", freq[0], freq[1], freq[2], freq[3]);
        let _ = write!(fp, "GTRRates\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\n",
                       rates[0], rates[1], rates[2], rates[3], rates[4], rates[5]);
    }
    nj.transmat = Some(crate::transmat::create_gtr(&rates, &freq));
    recompute_ml_profiles(nj);
    optimize_all_branch_lengths(nj);
}

/// GTRNegLogLk: -loglk of the tree with rate `i_rate` set to x (profiles are left
/// recomputed under the trial model; the caller recomputes them).
fn gtr_neg_log_lk(x: f64, nj: &mut Nj, freq: &[f64; 4], gtr_rates: &[f64; 6], i_rate: usize) -> f64 {
    assert!(opts().n_codes == 4);
    assert!(i_rate < 6);
    assert!(x > 0.0);
    let mut rates = [0.0f64; 6];
    for i in 0..6 {
        rates[i] = gtr_rates[i];
    }
    rates[i_rate] = x;

    let old = nj.transmat.take();
    nj.transmat = Some(crate::transmat::create_gtr(&rates, freq));
    recompute_ml_profiles(nj);
    let loglk = tree_log_lk(nj, None);
    nj.transmat = old;
    /* Do not recompute profiles -- assume the caller will do that */
    if opts().verbose > 2 {
        eprint!("GTR LogLk({:.5} {:.5} {:.5} {:.5} {:.5} {:.5}) = {:.6}\n",
                rates[0], rates[1], rates[2], rates[3], rates[4], rates[5], loglk);
    }
    -loglk
}

pub fn ml_site_rates(n_rate_categories: i32) -> Vec<f64> {
    /* Even spacing from 1/nRate to nRate */
    let log_n_cat = (n_rate_categories as f64).ln();
    let log_min_rate = -log_n_cat;
    let log_max_rate = log_n_cat;
    let logd = (log_max_rate - log_min_rate) / ((n_rate_categories - 1) as f64);

    let mut rates = vec![0.0f64; n_rate_categories as usize];
    for i in 0..n_rate_categories as usize {
        rates[i] = (log_min_rate + logd * (i as f64)).exp();
    }
    rates
}

/// The loop of MLSiteLikelihoodsByRate: nj.rates.rates is overwritten with each trial rate
/// and the ML profiles are left computed for the last one.
fn site_likelihoods_by_rate_loop(nj: &mut Nj, rates: &[f64], n_rate_categories: i32, site_loglk: &mut [f64]) {
    let o = opts();
    let np = nj.n_pos as usize;
    for i_rate in 0..n_rate_categories as usize {
        for i in 0..nj.rates.n_rate_categories as usize {
            nj.rates.rates[i] = rates[i_rate];
        }
        nj.rates.gen = next_profile_id();
        recompute_ml_profiles(nj);
        let loglk = tree_log_lk(nj, Some(&mut site_loglk[np * i_rate..np * (i_rate + 1)]));
        crate::io::progress_report("Site likelihoods with rate category %d of %d", (i_rate + 1) as i64,
                                   n_rate_categories as i64, 0, 0);
        if o.verbose > 2 {
            let mut s = format!("Rate {:.3} Loglk {:.3} SiteLogLk", rates[i_rate], loglk);
            for i_pos in 0..np {
                s.push_str(&format!("\t{:.3}", site_loglk[np * i_rate + i_pos]));
            }
            s.push('\n');
            eprint!("{}", s);
        }
    }
}

/// MLSiteLikelihoodsByRate with the upstream in-place semantics (restores the
/// original rates and recomputes the ML profiles at the end).
pub fn ml_site_likelihoods_by_rate_mut(nj: &mut Nj, rates: &[f64], n_rate_categories: i32) -> Vec<f64> {
    let mut site_loglk = vec![0.0f64; nj.n_pos as usize * n_rate_categories as usize];
    /* save the original rates */
    assert!(nj.rates.n_rate_categories > 0);
    let old_rates = std::mem::replace(&mut nj.rates.rates, vec![0.0f64; nj.rates.n_rate_categories as usize]);
    site_likelihoods_by_rate_loop(nj, rates, n_rate_categories, &mut site_loglk);
    /* restore original rates and profiles */
    nj.rates.rates = old_rates;
    nj.rates.gen = next_profile_id();
    recompute_ml_profiles(nj);
    site_loglk
}

/// site_loglk[nPos*iRate + j]
///
/// Upstream mutates NJ temporarily and ends with RecomputeMLProfiles(NJ) under the
/// original rates. With `&Nj` this works on a clone (profiles shared via Arc until
/// recomputed); the caller's `nj` is untouched, which equals the upstream end state
/// whenever its ML profiles were already current.
pub fn ml_site_likelihoods_by_rate(nj: &Nj, rates: &[f64], n_rate_categories: i32) -> Vec<f64> {
    let mut work = nj.clone();
    let mut site_loglk = vec![0.0f64; nj.n_pos as usize * n_rate_categories as usize];
    assert!(work.rates.n_rate_categories > 0);
    work.rates.rates = vec![0.0f64; work.rates.n_rate_categories as usize];
    site_likelihoods_by_rate_loop(&mut work, rates, n_rate_categories, &mut site_loglk);
    /* restore original rates and profiles (on the copy: keeps the upstream work and op counters) */
    work.rates.rates = nj.rates.rates.clone();
    work.rates.gen = next_profile_id();
    recompute_ml_profiles(&mut work);
    site_loglk
}

pub fn set_ml_rates(nj: &mut Nj, n_rate_categories: i32) {
    let o = opts();
    assert!(n_rate_categories > 0);
    let n_pos = nj.n_pos;
    crate::nj::alloc_rate_categories(&mut nj.rates, 1, n_pos); /* set to 1 category of rate 1 */
    if n_rate_categories == 1 {
        recompute_ml_profiles(nj);
        return;
    }
    let mut rates = ml_site_rates(n_rate_categories);
    let site_loglk = ml_site_likelihoods_by_rate_mut(nj, &rates, n_rate_categories);

    /* Select best rate for each site, correcting for the prior
       For a prior, use a gamma distribution with shape parameter 3, scale 1/3, so
       log Prior(rate) = C + 2 * log(rate) - 3 * rate */
    let np = nj.n_pos as usize;
    let mut sum_rates = 0.0f64;
    for i_pos in 0..np {
        let mut i_best: i32 = -1;
        let mut d_best = -1e20f64;
        for i_rate in 0..n_rate_categories as usize {
            let site_loglk_with_prior = site_loglk[np * i_rate + i_pos] + 2.0 * rates[i_rate].ln() - 3.0 * rates[i_rate];
            if site_loglk_with_prior > d_best {
                i_best = i_rate as i32;
                d_best = site_loglk_with_prior;
            }
        }
        if o.verbose > 2 {
            eprint!("Selected rate category {} rate {:.3} for position {}\n",
                    i_best, rates[i_best as usize], i_pos + 1);
        }
        nj.rates.ratecat[i_pos] = i_best as u32;
        sum_rates += rates[i_best as usize];
    }
    drop(site_loglk);

    /* Force the rates to average to 1 */
    let avg_rate = sum_rates / nj.n_pos as f64;
    for i_rate in 0..n_rate_categories as usize {
        rates[i_rate] /= avg_rate;
    }

    /* Save the rates */
    nj.rates.rates = rates;
    nj.rates.n_rate_categories = n_rate_categories;
    nj.rates.gen = next_profile_id();

    /* Update profiles based on rates */
    recompute_ml_profiles(nj);

    if o.verbose != 0 {
        eprint!("Switched to using {} rate categories (CAT approximation)\n", n_rate_categories);
        eprint!("Rate categories were divided by {:.3} so that average rate = 1.0\n", avg_rate);
        eprint!("CAT-based log-likelihoods may not be comparable across runs\n");
        if !o.gamma_log_lk {
            eprint!("Use -gamma for approximate but comparable Gamma(20) log-likelihoods\n");
        }
    }
}

pub fn gamma_log_lk(s: &SiteRateLk, gamma_loglk_sites: Option<&mut [f64]>) -> f64 {
    let n_cats = s.n_rate_cats as usize;
    let mut d_rate = vec![0.0f64; n_cats];
    for i_rate in 0..n_cats {
        /* The probability density for each rate is approximated by the total
           density between the midpoints */
        let p_min = if i_rate == 0 {
            0.0
        } else {
            p_gamma(s.mult * (s.rates[i_rate - 1] + s.rates[i_rate]) / 2.0, s.alpha)
        };
        let p_max = if i_rate == n_cats - 1 {
            1.0
        } else {
            p_gamma(s.mult * (s.rates[i_rate] + s.rates[i_rate + 1]) / 2.0, s.alpha)
        };
        d_rate[i_rate] = p_max - p_min;
    }

    let mut gamma_loglk_sites = gamma_loglk_sites;
    let np = s.n_pos as usize;
    let mut loglk = 0.0f64;
    for i_pos in 0..np {
        /* Prevent underflow on large trees by comparing to maximum loglk */
        let mut maxloglk = -1e20f64;
        for i_rate in 0..n_cats {
            let site_loglk = s.site_loglk[np * i_rate + i_pos];
            if site_loglk > maxloglk {
                maxloglk = site_loglk;
            }
        }
        let mut rellk = 0.0f64; /* likelihood scaled by exp(maxloglk) */
        for i_rate in 0..n_cats {
            let lk = (s.site_loglk[np * i_rate + i_pos] - maxloglk).exp();
            rellk += lk * d_rate[i_rate];
        }
        let loglk_site = maxloglk + rellk.ln();
        loglk += loglk_site;
        if let Some(g) = gamma_loglk_sites.as_deref_mut() {
            g[i_pos] = loglk_site;
        }
    }
    loglk
}

pub fn rescale_gamma_log_lk(n_pos: i32, n_rate_cats: i32, rates: &[f64], site_loglk: &[f64],
                            fp_log: Option<&mut dyn Write>) -> f64 {
    let o = opts();
    let mut s = SiteRateLk { mult: 1.0, alpha: 1.0, n_pos, n_rate_cats, rates, site_loglk };
    let mut fx;
    let mut f2x = 0.0f64;
    fx = -gamma_log_lk(&s, None);
    if o.verbose > 2 {
        eprint!("Optimizing alpha, starting at loglk {:.3}\n", -fx);
    }
    for i in 0..10 {
        crate::io::progress_report("Optimizing alpha round %d", (i + 1) as i64, 0, 0, 0);
        let start = fx;
        let guess = s.alpha;
        let alpha = {
            let mut f = |alpha: f64| {
                /* OptAlpha */
                s.alpha = alpha;
                -gamma_log_lk(&s, None)
            };
            onedimenmin(0.01, guess, 10.0, &mut f, 0.001, 0.001, &mut fx, &mut f2x)
        };
        s.alpha = alpha;
        if o.verbose > 2 {
            eprint!("Optimize alpha round {} to {:.3} lk {:.3}\n", i + 1, s.alpha, -fx);
        }
        let guess = s.mult;
        let mult = {
            let mut f = |mult: f64| {
                /* OptMult */
                s.mult = mult;
                -gamma_log_lk(&s, None)
            };
            onedimenmin(0.01, guess, 10.0, &mut f, 0.001, 0.001, &mut fx, &mut f2x)
        };
        s.mult = mult;
        if o.verbose > 2 {
            eprint!("Optimize mult round {} to {:.3} lk {:.3}\n", i + 1, s.mult, -fx);
        }
        if fx > start - 0.001 {
            if o.verbose > 2 {
                eprint!("Optimizing alpha & mult converged\n");
            }
            break;
        }
    }

    let np = n_pos as usize;
    let mut gamma_loglk_sites = vec![0.0f64; np];
    let gamma_loglk = gamma_log_lk(&s, Some(&mut gamma_loglk_sites));
    if o.verbose > 0 {
        eprint!("Gamma({}) LogLk = {:.3} alpha = {:.3} rescaling lengths by {:.3}\n",
                n_rate_cats, gamma_loglk, s.alpha, 1.0 / s.mult);
    }
    if let Some(fp) = fp_log {
        let mut out = String::new();
        out.push_str(&format!("Gamma{}LogLk\t{:.3}\tApproximate\tAlpha\t{:.3}\tRescale\t{:.3}\n",
                              n_rate_cats, gamma_loglk, s.alpha, 1.0 / s.mult));
        out.push_str(&format!("Gamma{}\tSite\tLogLk", n_rate_cats));
        for i_rate in 0..n_rate_cats as usize {
            out.push_str(&format!("\tr={:.3}", rates[i_rate] / s.mult));
        }
        out.push('\n');
        for i_pos in 0..np {
            out.push_str(&format!("Gamma{}\t{}\t{:.3}", n_rate_cats, i_pos, gamma_loglk_sites[i_pos]));
            for i_rate in 0..n_rate_cats as usize {
                out.push_str(&format!("\t{:.3}", site_loglk[np * i_rate + i_pos]));
            }
            out.push('\n');
        }
        let _ = fp.write_all(out.as_bytes());
    }
    1.0 / s.mult
}

pub fn optimize_all_branch_lengths(nj: &mut Nj) {
    let o = opts();
    if nj.n_seq < 2 {
        return;
    }
    if nj.n_seq == 2 {
        let parent = nj.root as usize;
        assert!(nj.child[parent].n_child == 2);
        let nodes = [nj.child[parent].child[0], nj.child[parent].child[1]];
        let mut length = 1.0f64;
        let _ = ml_pair_optimize(nj.prof(nodes[0]), nj.prof(nodes[1]), nj.n_pos, nj.transmat.as_deref(),
                                 &nj.rates, &mut length);
        nj.branchlength[nodes[0] as usize] = length / 2.0;
        nj.branchlength[nodes[1] as usize] = length / 2.0;
        return;
    }

    let mut traversal = crate::tree::init_traversal(nj);
    let mut up_profiles = crate::tree::up_profiles(nj);
    let mut node = nj.root;
    let mut i_done: i32 = 0;
    loop {
        node = crate::tree::traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        let n_child = nj.child[node as usize].n_child;
        if n_child > 0 {
            if (i_done % 100) == 0 {
                crate::io::progress_report("ML Lengths %d of %d splits", (i_done + 1) as i64,
                                           (nj.maxnode - nj.n_seq) as i64, 0, 0);
            }
            i_done += 1;

            /* optimize the branch lengths between self, parent, and children,
               with two iterations */
            assert!(n_child == 2 || n_child == 3);
            let ch = nj.child[node as usize].child;
            let nodes: [i32; 3] = [ch[0], ch[1], if n_child == 3 { ch[2] } else { node }];
            {
                let profiles: [ProfileRef; 3] = [
                    nj.profiles[nodes[0] as usize].clone().expect("missing profile"),
                    nj.profiles[nodes[1] as usize].clone().expect("missing profile"),
                    if n_child == 3 {
                        nj.profiles[nodes[2] as usize].clone().expect("missing profile")
                    } else {
                        crate::tree::get_up_profile(&mut up_profiles, nj, node, true)
                    },
                ];
                for _iter in 0..2 {
                    for i in 0..3usize {
                        let p_a = &*profiles[i];
                        let b1 = (i + 1) % 3;
                        let b2 = (i + 2) % 3;
                        let p_b = posterior_profile(&profiles[b1], &profiles[b2],
                                                    nj.branchlength[nodes[b1] as usize],
                                                    nj.branchlength[nodes[b2] as usize],
                                                    nj.transmat.as_deref(), &nj.rates, nj.n_pos, 0);
                        let mut len = nj.branchlength[nodes[i] as usize];
                        if len < ML_MIN_BRANCH_LENGTH {
                            len = ML_MIN_BRANCH_LENGTH;
                        }
                        let _ = ml_pair_optimize(p_a, &p_b, nj.n_pos, nj.transmat.as_deref(), &nj.rates, &mut len);
                        nj.branchlength[nodes[i] as usize] = len;
                        drop(p_b);
                        if o.verbose > 3 {
                            eprint!("Optimize length for {} to {:.3}\n", nodes[i], nj.branchlength[nodes[i] as usize]);
                        }
                    }
                }
            }
            if node != nj.root {
                crate::nni::recompute_profile(nj, &mut up_profiles, node, true);
                crate::tree::delete_up_profile(&mut up_profiles, nj, node);
            }
        }
    }
}

/// Internal nodes in postorder (children before parents), as visited by traverse_postorder.
fn postorder_internal(nj: &Nj) -> Vec<i32> {
    let mut out = Vec::with_capacity(nj.maxnode as usize);
    let mut traversal = crate::tree::init_traversal(nj);
    let mut node = nj.root;
    loop {
        node = crate::tree::traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        if nj.child[node as usize].n_child > 0 {
            out.push(node);
        }
    }
    out
}

fn parallel_tree_ops(nj: &Nj) -> bool {
    crate::accel::fast_paths() && crate::pool::n_threads() > 1 && opts().verbose <= 2 && nj.maxnode >= 64
}

/// Every new profile depends only on its children, so the nodes of one height
/// (distance from the leaves) are computed together; each profile is the same
/// deterministic function of its inputs as in the postorder loop.
fn recompute_by_height(nj: &mut Nj, make: &(dyn Fn(&Nj, i32) -> ProfileRef + Sync)) {
    let order = postorder_internal(nj);
    let mut height = vec![0u32; nj.maxnode as usize];
    let mut levels: Vec<Vec<i32>> = Vec::new();
    for &node in &order {
        let c = &nj.child[node as usize];
        if c.n_child != 2 {
            continue;
        }
        let h = 1 + height[c.child[0] as usize].max(height[c.child[1] as usize]);
        height[node as usize] = h;
        if levels.len() < h as usize {
            levels.resize(h as usize, Vec::new());
        }
        levels[h as usize - 1].push(node);
    }
    for level in &levels {
        for &node in level {
            nj.profiles[node as usize] = None;
        }
        let mut slots: Vec<Option<ProfileRef>> = vec![None; level.len()];
        {
            let nj_ref: &Nj = nj;
            let sp = crate::pool::SyncMut::new(slots.as_mut_ptr());
            crate::pool::par_blocks(level.len(), &|k| {
                let p = make(nj_ref, level[k]);
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { *sp.at(k) = Some(p) };
            });
        }
        for (k, &node) in level.iter().enumerate() {
            nj.profiles[node as usize] = Some(slots[k].take().expect("profile computed"));
        }
    }
}

pub fn recompute_ml_profiles(nj: &mut Nj) {
    if parallel_tree_ops(nj) {
        recompute_by_height(nj, &|nj, node| {
            let children = nj.child[node as usize].child;
            posterior_profile(nj.prof(children[0]), nj.prof(children[1]),
                              nj.branchlength[children[0] as usize], nj.branchlength[children[1] as usize],
                              nj.transmat.as_deref(), &nj.rates, nj.n_pos, nj.n_constraints)
        });
        return;
    }
    let mut traversal = crate::tree::init_traversal(nj);
    let mut node = nj.root;
    loop {
        node = crate::tree::traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        if nj.child[node as usize].n_child == 2 {
            nj.profiles[node as usize] = None;
            let children = nj.child[node as usize].child;
            let p = posterior_profile(nj.prof(children[0]), nj.prof(children[1]),
                                      nj.branchlength[children[0] as usize], nj.branchlength[children[1] as usize],
                                      nj.transmat.as_deref(), &nj.rates, nj.n_pos, nj.n_constraints);
            nj.profiles[node as usize] = Some(p);
        }
    }
}

pub fn recompute_profiles(nj: &mut Nj, dmat: Option<&DistanceMatrix>) {
    if parallel_tree_ops(nj) {
        recompute_by_height(nj, &|nj, node| {
            let child = nj.child[node as usize].child;
            crate::profile::average_profile(nj.prof(child[0]), nj.prof(child[1]), nj.n_pos, nj.n_constraints, dmat, -1.0)
        });
        return;
    }
    let mut traversal = crate::tree::init_traversal(nj);
    let mut node = nj.root;
    loop {
        node = crate::tree::traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        if nj.child[node as usize].n_child == 2 {
            let child = nj.child[node as usize].child;
            nj.profiles[node as usize] = None;
            let p = crate::profile::average_profile(nj.prof(child[0]), nj.prof(child[1]), nj.n_pos,
                                                    nj.n_constraints, dmat, -1.0);
            nj.profiles[node as usize] = Some(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Same generator / hash as the instrumented C harness
    /// (/var/tmp/fasttree-fast/scratch-e/harness.c, gcc -O2 -DUSE_DOUBLE), whose output was
    /// JC a29f2bbfccacb0a0 3910 / NT ee709c7b19d6c3a3 8092 / AA exact d44fecec4fee2cbe 21638 /
    /// AA approx 2ae8fbd548322edd 35204 (rough 1169 exact 1181 cumulative).
    struct Harness {
        lcg: u64,
        h: u64,
        nvals: i64,
    }
    impl Harness {
        fn rnd(&mut self) -> f64 {
            self.lcg = self.lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.lcg >> 11) as f64 / 9007199254740992.0
        }
        fn hv(&mut self, x: f64) {
            let b = x.to_bits();
            for k in 0..8 {
                self.h ^= (b >> (8 * k)) & 0xff;
                self.h = self.h.wrapping_mul(1099511628211);
            }
            self.nvals += 1;
        }
        fn hprof(&mut self, p: &Profile, n_pos: usize, n_codes: usize) {
            for i in 0..n_pos {
                self.hv(p.weights[i]);
                self.hv(p.codes[i] as f64);
            }
            self.hv(p.n_vectors as f64);
            for i in 0..n_codes * p.n_vectors as usize {
                self.hv(p.vectors[i]);
            }
        }
        fn mkprof(&mut self, n_pos: usize, n_codes: usize) -> Profile {
            let mut p = Profile::default();
            p.weights = vec![0.0; n_pos];
            p.codes = vec![0; n_pos];
            let mut v = vec![0.0f64; n_codes * n_pos];
            let mut nv = 0usize;
            for i in 0..n_pos {
                let r = self.rnd();
                if r < 0.15 {
                    p.codes[i] = NOCODE;
                    p.weights[i] = 0.0;
                } else if r < 0.55 {
                    p.codes[i] = (self.rnd() * n_codes as f64) as i32 as u8;
                    p.weights[i] = if self.rnd() < 0.5 { 1.0 } else { 0.2 + 0.7 * self.rnd() };
                } else {
                    p.codes[i] = NOCODE;
                    p.weights[i] = 1.0;
                    let mut tot = 0.0;
                    for j in 0..n_codes {
                        v[nv * n_codes + j] = 0.01 + self.rnd();
                        tot += v[nv * n_codes + j];
                    }
                    for j in 0..n_codes {
                        v[nv * n_codes + j] /= tot;
                    }
                    nv += 1;
                }
            }
            v.truncate(nv * n_codes);
            p.n_vectors = nv as i32;
            p.vectors = v;
            p.rebuild_masks();
            p
        }
        fn mktm(&mut self) -> TransMat {
            let mut t = TransMat::default();
            for i in 0..=NOCODE as usize {
                for j in 0..MAXCODES {
                    t.code_freq[i][j] = 0.05 + self.rnd();
                }
            }
            for j in 0..MAXCODES {
                t.stat[j] = 0.01 + self.rnd();
                t.statinv[j] = 1.0 / t.stat[j];
                t.eigenval[j] = -2.0 * self.rnd();
            }
            t.statinv[3] = 5000.0;
            for i in 0..MAXCODES {
                for j in 0..MAXCODES {
                    t.eigeninv[i][j] = self.rnd() - 0.3;
                    t.near_freq[i][j] = self.rnd();
                    t.near_p[i][j] = 0.3 + 0.2 * self.rnd();
                }
            }
            for i in 0..MAXCODES {
                t.near_p[i][i] = 0.5;
                for j in 0..MAXCODES {
                    t.eigeninv_t[i][j] = t.eigeninv[j][i];
                }
            }
            t
        }
        fn run(&mut self, n_pos: usize, n_codes: usize, tm: Option<&TransMat>) {
            let mut rates = Rates { n_rate_categories: 3, rates: vec![0.3, 1.0, 2.7], ratecat: vec![0; n_pos], gen: 0 };
            for i in 0..n_pos {
                rates.ratecat[i] = (self.rnd() * 3.0) as u32;
            }
            let a = self.mkprof(n_pos, n_codes);
            let b = self.mkprof(n_pos, n_codes);
            let c = self.mkprof(n_pos, n_codes);
            let l1 = 0.01 + self.rnd();
            let l2 = self.rnd() * 1e-9;
            let l3 = 0.05 + 2.0 * self.rnd();
            let np = n_pos as i32;
            let ab = posterior_profile(&a, &b, l1, l2, tm, &rates, np, 0);
            self.hprof(&ab, n_pos, n_codes);
            let abc = posterior_profile(&ab, &c, l3, l1, tm, &rates, np, 0);
            self.hprof(&abc, n_pos, n_codes);
            let mut site = vec![1.0f64; n_pos];
            let x = pair_log_lk(&a, &b, l1 + l2, np, tm, &rates, Some(&mut site));
            self.hv(x);
            let x = pair_log_lk(&abc, &a, l3, np, tm, &rates, Some(&mut site));
            self.hv(x);
            let x = pair_log_lk(&ab, &c, 0.0, np, tm, &rates, None);
            self.hv(x);
            for i in 0..n_pos {
                self.hv(site[i]);
            }
            let bl = [l1, l2, l3, 0.1, 0.2];
            let x = ml_quartet_log_lk(&a, &b, &c, &abc, np, tm, &rates, &bl, Some(&mut site));
            self.hv(x);
            for i in 0..n_pos {
                self.hv(site[i]);
            }
        }
        fn run2(&mut self, n_pos: usize, n_codes: usize, tm: Option<&TransMat>) {
            let mut rates = Rates { n_rate_categories: 3, rates: vec![0.3, 1.0, 2.7], ratecat: vec![0; n_pos], gen: 0 };
            for i in 0..n_pos {
                rates.ratecat[i] = (self.rnd() * 3.0) as u32;
            }
            let p: Vec<Profile> = (0..4).map(|_| self.mkprof(n_pos, n_codes)).collect();
            let np = n_pos as i32;
            let mut site = vec![0.0f64; n_pos];
            let mut bl = [0.0f64; 5];
            for k in 0..5 {
                bl[k] = self.rnd() * 0.5;
            }
            let x = ml_quartet_optimize(&p[0], &p[1], &p[2], &p[3], np, tm, &rates, &mut bl, None, Some(&mut site));
            self.hv(x);
            for k in 0..5 {
                self.hv(bl[k]);
            }
            for i in 0..n_pos {
                self.hv(site[i]);
            }
            let mut star = true;
            for k in 0..5 {
                bl[k] = self.rnd() * 0.5;
            }
            let x = ml_quartet_optimize(&p[0], &p[1], &p[2], &p[3], np, tm, &rates, &mut bl, Some(&mut star), None);
            self.hv(x);
            self.hv(if star { 1.0 } else { 0.0 });
            for k in 0..5 {
                self.hv(bl[k]);
            }
            let mut len = 0.3;
            let x = ml_pair_optimize(&p[0], &p[2], np, tm, &rates, &mut len);
            self.hv(x);
            self.hv(len);
            for fast in 0..2 {
                let mut crit = [0.0f64; 3];
                let mut l5 = [0.0f64; 5];
                for k in 0..5 {
                    l5[k] = self.rnd() * 0.5;
                }
                let ch = ml_quartet_nni([&p[0], &p[1], &p[2], &p[3]], tm, &rates, np, 0, &mut crit, &mut l5, fast == 1);
                self.hv(ch as i32 as f64);
                for k in 0..3 {
                    self.hv(crit[k]);
                }
                for k in 0..5 {
                    self.hv(l5[k]);
                }
            }
            let n_cat = 20;
            let r = ml_site_rates(n_cat);
            for k in 0..n_cat as usize {
                self.hv(r[k]);
            }
            let mut sl = vec![0.0f64; n_pos * n_cat as usize];
            for k in 0..sl.len() {
                sl[k] = -1.0 - 8.0 * self.rnd();
            }
            let x = rescale_gamma_log_lk(np, n_cat, &r, &sl, None);
            self.hv(x);
        }
    }

    #[test]
    fn posterior_and_pair_lk_match_c_harness() {
        let _g = crate::opts::test_guard();
        use crate::opts::{set_opts, Opts, CODES_STRING_NT};
        let mut hn = Harness { lcg: 12345, h: 1469598103934665603, nvals: 0 };
        set_opts(Opts { n_codes: 4, exact_ml: true, codes_string: CODES_STRING_NT, ..Default::default() });
        hn.run(300, 4, None);
        assert_eq!((hn.h, hn.nvals), (0xa29f2bbfccacb0a0, 3910), "JC");
        let tm = hn.mktm();
        hn.run(300, 4, Some(&tm));
        assert_eq!((hn.h, hn.nvals), (0xee709c7b19d6c3a3, 8092), "NT");
        set_opts(Opts { n_codes: 20, exact_ml: true, ..Default::default() });
        let tm = hn.mktm();
        hn.run(300, 20, Some(&tm));
        assert_eq!((hn.h, hn.nvals), (0xd44fecec4fee2cbe, 21638), "AA exact");
        set_opts(Opts { n_codes: 20, exact_ml: false, ..Default::default() });
        let r0 = counters::get(&counters::N_AA_POSTERIOR_ROUGH);
        hn.run(300, 20, Some(&tm));
        assert_eq!((hn.h, hn.nvals), (0x2ae8fbd548322edd, 35204), "AA approx");
        assert_eq!(counters::get(&counters::N_AA_POSTERIOR_ROUGH) - r0, 1169);
        /* optimizers (onedimenmin) and Gamma rescaling; C: OPT JC 851c9466c8327f14 35378,
           OPT AA 81d8c47318d5af9e 35552 with 1 star test */
        let s0 = counters::get(&counters::N_STAR_TESTS);
        set_opts(Opts { n_codes: 4, exact_ml: true, codes_string: CODES_STRING_NT, verbose: 0, ..Default::default() });
        hn.run2(120, 4, None);
        assert_eq!((hn.h, hn.nvals), (0x851c9466c8327f14, 35378), "OPT JC");
        set_opts(Opts { n_codes: 20, exact_ml: true, verbose: 0, ..Default::default() });
        hn.run2(120, 20, Some(&tm));
        assert_eq!((hn.h, hn.nvals), (0x81d8c47318d5af9e, 35552), "OPT AA");
        assert_eq!(counters::get(&counters::N_STAR_TESTS) - s0, 1);
        set_opts(Opts::default());
    }

    #[test]
    fn fmt_g_matches_c() {
        let _g = crate::opts::test_guard();
        assert_eq!(fmt_g(0.0, 8), "0");
        assert_eq!(fmt_g(1.0, 8), "1");
        assert_eq!(fmt_g(0.1, 8), "0.1");
        assert_eq!(fmt_g(123456789.0, 8), "1.2345679e+08");
        assert_eq!(fmt_g(1.5e-5, 8), "1.5e-05");
        assert_eq!(fmt_g(-0.000123, 8), "-0.000123");
        assert_eq!(fmt_g(12345678.0, 8), "12345678");
    }

    #[test]
    fn site_rates_and_jc_vectors() {
        let _g = crate::opts::test_guard();
        let r = ml_site_rates(20);
        assert_eq!(r.len(), 20);
        assert!((r[0] - 0.05).abs() < 1e-12 && (r[19] - 20.0).abs() < 1e-9);
        let rates = Rates { n_rate_categories: 1, rates: vec![1.0], ratecat: vec![0], gen: 0 };
        let ps = p_same_vector(0.1, &rates);
        let pd = p_diff_vector(&ps, &rates);
        assert_eq!(ps[0], 0.25 + 0.75 * ((-4.0 / 3.0) * 0.1f64).exp());
        assert_eq!(pd[0], (1.0 - ps[0]) / 3.0);
    }
}

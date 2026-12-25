use crate::hmm::{null1_nats, Profile, LN_2, SCALE_W};
use crate::output::Hit;
use crate::simd::{env_fb_oea_run, fb_seg_run, fwd_unihit_run, viterbi_scalar_run, EnvBuf, SimdIsa};

#[cfg(target_arch = "x86_64")]
use crate::simd::viterbi_avx2_run;

/// Exact 1-step u8 SSV verification along a single diagonal `d` in `seq_pad`.
/// Returns Some((span_start_0based, span_end_0based)) covering the full model along diagonal `d`
/// if the diagonal reaches `profile.ssv_thr_u8`.
#[inline]
pub fn verify_ssv_diag(
    profile: &Profile,
    seq_pad: &[u8],
    d: usize,
    strand_len: usize,
) -> Option<(usize, usize)> {
    let m = profile.m_len;
    let bias = profile.bias_b as i32;
    let thr = profile.ssv_thr_u8 as i32;
    let sbv = &profile.ssv_sbv;
    let sp = &seq_pad[d..d + m];

    let mut dp: i32 = 0;
    let mut best: i32 = 0;
    let mut cur_start: usize = 0;
    let mut hit_min_k: usize = usize::MAX;
    let mut hit_max_k: usize = 0;

    for k in 0..m {
        let sym = sp[k] as usize;
        if sym >= 5 {
            dp = 0;
            cur_start = k + 1;
            continue;
        }
        let cost = sbv[sym * m + k] as i32;
        dp += bias;
        if dp > 255 {
            dp = 255;
        }
        dp -= cost;
        if dp <= 0 {
            dp = 0;
            cur_start = k + 1;
        } else {
            if dp > best {
                best = dp;
            }
            if dp >= thr {
                if cur_start < hit_min_k {
                    hit_min_k = cur_start;
                }
                if k > hit_max_k {
                    hit_max_k = k;
                }
            }
        }
    }

    if best >= thr && hit_min_k <= hit_max_k {
        // seq[0] sits at seq_pad[m - 1]; seq_pad[d + k] maps to strand pos d + k - (m - 1)
        let s0 = (d + hit_min_k).saturating_sub(m - 1);
        let e0 = (d + hit_max_k + 1).saturating_sub(m - 1).min(strand_len);
        Some((s0, e0.max(s0 + 1).min(strand_len)))
    } else {
        None
    }
}

#[inline]
fn wordify_special(p: f64) -> i16 {
    if p <= 0.0 {
        return -32768;
    }
    let v = (p.ln() * SCALE_W).round();
    v.clamp(-32768.0, 32767.0) as i16
}

/// Exact nhmmer null1 score for a sequence of length `len` under window length `w`.
#[inline]
pub fn null1_nhmmer(len: usize, w: usize) -> f64 {
    let l_f = len as f64;
    let w_f = w as f64;
    let p1 = w_f / (w_f + 2.0);
    l_f * p1.ln() + (1.0 - p1).ln()
}

/// Run HMMER3 16-bit local Viterbi filter on `seq_win` (encoded 0..=4).
pub fn passes_viterbi_filter(
    profile: &Profile,
    isa: SimdIsa,
    seq_win: &[u8],
    scratch: &mut Vec<i16>,
) -> bool {
    let len = seq_win.len();
    if len == 0 {
        return false;
    }
    let l_cfg = len.max(profile.window_len) as f64;
    let t_nn = l_cfg / (l_cfg + 3.0);
    let t_nb = 3.0 / (l_cfg + 3.0);
    let t_ec = 0.5;
    let t_ej = 0.5;

    let x_nb = wordify_special(t_nb);
    let x_nn = wordify_special(t_nn);
    let x_ec = wordify_special(t_ec);
    let x_ej = wordify_special(t_ej);
    let x_jj = x_nn;
    let x_jb = x_nb;
    let x_cc = x_nn;
    let x_ct = x_nb;

    let raw = {
        #[cfg(target_arch = "x86_64")]
        {
            if isa == SimdIsa::Avx2 || isa == SimdIsa::Avx512 {
                let need = 3 * profile.vit_q_len * 16;
                if scratch.len() < need {
                    scratch.resize(need, -32768);
                }
                viterbi_avx2_run(
                    seq_win,
                    profile.vit_q_len,
                    &profile.vit_rw_msc,
                    &profile.vit_rw_isc,
                    &profile.vit_tw,
                    x_nb,
                    x_nn,
                    x_ec,
                    x_ej,
                    x_jj,
                    x_jb,
                    x_cc,
                    x_ct,
                    profile.vit_base_w,
                    &mut scratch[..need],
                )
            } else {
                let need = 3 * profile.m_len;
                if scratch.len() < need {
                    scratch.resize(need, -32768);
                }
                viterbi_scalar_run(
                    seq_win,
                    profile.m_len,
                    &profile.vit_msc,
                    &profile.vit_isc,
                    &profile.vit_tmm,
                    &profile.vit_tim,
                    &profile.vit_tdm,
                    &profile.vit_tbm,
                    &profile.vit_tmi,
                    &profile.vit_tii,
                    &profile.vit_tmd,
                    &profile.vit_tdd,
                    x_nb,
                    x_nn,
                    x_ec,
                    x_ej,
                    x_jj,
                    x_jb,
                    x_cc,
                    x_ct,
                    profile.vit_base_w,
                    &mut scratch[..need],
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = isa;
            let need = 3 * profile.m_len;
            if scratch.len() < need {
                scratch.resize(need, -32768);
            }
            viterbi_scalar_run(
                seq_win,
                profile.m_len,
                &profile.vit_msc,
                &profile.vit_isc,
                &profile.vit_tmm,
                &profile.vit_tim,
                &profile.vit_tdm,
                &profile.vit_tbm,
                &profile.vit_tmi,
                &profile.vit_tii,
                &profile.vit_tmd,
                &profile.vit_tdd,
                x_nb,
                x_nn,
                x_ec,
                x_ej,
                x_jj,
                x_jb,
                x_cc,
                x_ct,
                profile.vit_base_w,
                &mut scratch[..need],
            )
        }
    };

    if raw == i32::MAX {
        return true;
    }
    let exact_loop = (len as f64) * t_nn.ln();
    let quant_loop = (len as f64) * (x_nn as f64) / SCALE_W;
    let sc_nats = ((raw - profile.vit_base_w as i32) as f64) / SCALE_W + (exact_loop - quant_loop);
    let vit_bits = (sc_nats - null1_nats(len.max(profile.window_len))) / LN_2;
    vit_bits >= profile.vit_thr_bits
}

struct SpecialTrans {
    t_nn: f32,
    t_nb: f32,
    t_ec: f32,
    t_ej: f32,
    t_jj: f32,
    t_jb: f32,
    t_cc: f32,
    t_ct: f32,
}

impl SpecialTrans {
    fn new(len: usize, unihit: bool) -> Self {
        let l = len as f64;
        if unihit {
            let loop_p = (l / (l + 2.0)) as f32;
            let exit_p = (2.0 / (l + 2.0)) as f32;
            Self {
                t_nn: loop_p,
                t_nb: exit_p,
                t_ec: 1.0,
                t_ej: 0.0,
                t_jj: 0.0,
                t_jb: 0.0,
                t_cc: loop_p,
                t_ct: exit_p,
            }
        } else {
            let loop_p = (l / (l + 3.0)) as f32;
            let exit_p = (3.0 / (l + 3.0)) as f32;
            Self {
                t_nn: loop_p,
                t_nb: exit_p,
                t_ec: 0.5,
                t_ej: 0.5,
                t_jj: loop_p,
                t_jb: exit_p,
                t_cc: loop_p,
                t_ct: exit_p,
            }
        }
    }
}

fn run_segmentation_fb(
    profile: &Profile,
    isa: SimdIsa,
    seq: &[u8],
    scratch: &mut WorkerScratch,
) -> f64 {
    let len = seq.len();
    let st = SpecialTrans::new(len.max(profile.window_len), false);
    if scratch.pp_b.len() < len + 1 {
        scratch.pp_b.resize(len + 1, 0.0);
        scratch.pp_e.resize(len + 1, 0.0);
        scratch.pp_model.resize(len + 1, 0.0);
        scratch.pp_j.resize(len + 1, 0.0);
    }

    fb_seg_run(
        isa,
        seq,
        profile.m_len,
        &profile.msc_prob,
        &profile.isc_prob,
        &profile.t_mm_p,
        &profile.t_im_p,
        &profile.t_dm_p,
        &profile.t_bm_p,
        &profile.t_mi_p,
        &profile.t_ii_p,
        &profile.t_md_p,
        &profile.t_dd_p,
        st.t_nn,
        st.t_nb,
        st.t_ec,
        st.t_ej,
        st.t_jj,
        st.t_jb,
        st.t_cc,
        st.t_ct,
        &mut scratch.pp_b[..len + 1],
        &mut scratch.pp_e[..len + 1],
        &mut scratch.pp_model[..len + 1],
        &mut scratch.pp_j[..len + 1],
    )
}

/// Returns `(env_start, env_end, core_start, core_end)` 0-based half-open intervals.
fn segment_envelopes(
    pp_b: &[f32],
    pp_e: &[f32],
    pp_model: &[f32],
    pp_j: &[f32],
    m_len: usize,
) -> Vec<(usize, usize, usize, usize)> {
    let len = pp_model.len() - 1;
    let rt1 = 0.25_f32;
    let rt2 = 0.10_f32;

    let mut raw_regions: Vec<(usize, usize)> = Vec::new();
    let mut i = 1usize;
    while i <= len {
        if pp_model[i] >= rt1 {
            let mut peak = pp_model[i];
            let mut r_start = i;
            let mut r_end = i;
            while r_end < len && pp_model[r_end + 1] >= rt2 {
                r_end += 1;
                if pp_model[r_end] > peak {
                    peak = pp_model[r_end];
                }
            }
            while r_start > 1 && pp_model[r_start - 1] >= rt2 {
                r_start -= 1;
            }
            if peak >= rt1 {
                raw_regions.push((r_start, r_end));
            }
            i = r_end + 1;
        } else {
            i += 1;
        }
    }

    let mut envelopes: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (r_start, r_end) in raw_regions {
        let b_lo = r_start.saturating_sub(1);
        let b_hi = r_end.min(len);
        let exp_dom: f32 = pp_b[b_lo..b_hi].iter().sum();

        if exp_dom <= 1.5 {
            let mut e_s = r_start;
            while e_s > 1 && pp_model[e_s - 1] >= 0.01 && r_start - e_s < 64 {
                e_s -= 1;
            }
            let mut e_e = r_end;
            while e_e < len && pp_model[e_e + 1] >= 0.01 && e_e - r_end < 64 {
                e_e += 1;
            }
            let pad = 8usize;
            let s0 = e_s.saturating_sub(1 + pad);
            let e0 = (e_e + pad).min(len);
            if e0 > s0 {
                envelopes.push((s0, e0, r_start - 1, r_end));
            }
        } else {
            let mut splits = vec![r_start];
            let mut cum_b = 0.0_f32;
            let mut next_target = 1.0_f32;
            for pos in r_start..r_end {
                cum_b += pp_b[pos];
                if cum_b >= next_target {
                    let lo = pos.saturating_sub(12).max(*splits.last().unwrap() + 10);
                    let hi = (pos + 12).min(r_end.saturating_sub(10));
                    if lo < hi {
                        let mut best_p = pos;
                        let mut best_score = -1e9_f32;
                        for p in lo..=hi {
                            let sc = pp_b[p] + pp_e[p] + pp_j[p] - pp_model[p];
                            if sc > best_score {
                                best_score = sc;
                                best_p = p;
                            }
                        }
                        if best_p > *splits.last().unwrap() + 8 {
                            splits.push(best_p + 1);
                            next_target = cum_b + 0.85;
                        }
                    }
                }
            }
            splits.push(r_end + 1);
            for win in splits.windows(2) {
                let s = win[0];
                let e = win[1].saturating_sub(1);
                if e >= s {
                    let s0 = s.saturating_sub(1 + 6);
                    let e0 = (e + 6).min(len);
                    envelopes.push((s0, e0, s - 1, e));
                }
            }
        }
    }

    let max_env = (m_len * 2 + 1000).max(5000);
    let mut out = Vec::with_capacity(envelopes.len());
    for (s, e, cs, ce) in envelopes {
        if e - s <= max_env {
            out.push((s, e, cs, ce));
        } else {
            let step = max_env / 2;
            let mut p = s;
            while p < e {
                let pe = (p + max_env).min(e);
                out.push((p, pe, p, pe));
                if pe == e {
                    break;
                }
                p += step;
            }
        }
    }
    out
}

#[derive(Default)]
pub struct WorkerScratch {
    pub vit: Vec<i16>,
    pub env_buf: EnvBuf,
    pub msc_biased: Vec<f32>,
    pub pp_b: Vec<f32>,
    pub pp_e: Vec<f32>,
    pub pp_model: Vec<f32>,
    pub pp_j: Vec<f32>,
    pub debug_enabled: bool,
    pub vit_calls: usize,
    pub vit_pass: usize,
    pub ns_vit: u64,
    pub ns_fwd_pre: u64,
    pub ns_fb_seg: u64,
    pub ns_env_fb: u64,
    pub ns_fwd_bias: u64,
    pub env_calls: usize,
}

pub struct ScoredDomain {
    pub ali_start: usize,
    pub ali_end: usize,
    pub hmm_from: usize,
    pub hmm_to: usize,
    pub env_start: usize,
    pub env_end: usize,
    pub score_bits: f64,
    pub bias_bits: f64,
}

/// Exact isolated unihit Forward + Backward + nhmmer local-composition DNA bias + C11 OEA.
pub fn rescore_and_align_envelope(
    profile: &Profile,
    isa: SimdIsa,
    seq_env: &[u8],
    scratch: &mut WorkerScratch,
) -> Option<ScoredDomain> {
    let m = profile.m_len;
    let len = seq_env.len();
    if len == 0 || m == 0 {
        return None;
    }

    let w = profile.window_len.max(len);
    let st = SpecialTrans::new(w, true);
    let dbg = scratch.debug_enabled;
    let t_env0 = if dbg {
        scratch.env_calls += 1;
        Some(std::time::Instant::now())
    } else {
        None
    };

    // 1. Fused compact ragged-band Forward + Backward + OEA on unbiased profile
    let (fwd_unbiased, ali_start, ali_end, hmm_from, hmm_to, env_start, env_end) = env_fb_oea_run(
        isa,
        seq_env,
        m,
        &profile.msc_prob,
        &profile.isc_prob,
        &profile.t_mm_p,
        &profile.t_im_p,
        &profile.t_dm_p,
        &profile.t_bm_p,
        &profile.t_mi_p,
        &profile.t_ii_p,
        &profile.t_md_p,
        &profile.t_dd_p,
        st.t_nn,
        st.t_nb,
        st.t_ec,
        st.t_cc,
        st.t_ct,
        &mut scratch.env_buf,
    )?;
    if let Some(t0) = t_env0 {
        scratch.ns_env_fb += t0.elapsed().as_nanos() as u64;
    }

    // 2. Estimate target local base composition on the exact aligned region [ali_start..=ali_end]
    let core_slice = &seq_env[ali_start..=(ali_end.min(len - 1))];
    let mut counts = [4.0_f64; 4];
    for &b in core_slice {
        if b < 4 {
            counts[b as usize] += 1.0;
        }
    }
    let tot = counts[0] + counts[1] + counts[2] + counts[3];
    let mut scale_a = [1.0_f32; 5];
    for a in 0..4 {
        let f_emp = counts[a] / tot;
        let f_loc = (0.93 * f_emp + 0.07 * 0.25).clamp(0.05, 0.90);
        scale_a[a] = (0.25 / f_loc) as f32;
    }

    // Build bias-adjusted match emission odds in reusable scratch buffer
    let need_m5 = 5 * m;
    if scratch.msc_biased.len() < need_m5 {
        scratch.msc_biased.resize(need_m5, 1.0_f32);
    }
    let msc_biased = &mut scratch.msc_biased[..need_m5];
    for a in 0..4 {
        let sa = scale_a[a];
        let src = &profile.msc_prob[a * m..(a + 1) * m];
        let dst = &mut msc_biased[a * m..(a + 1) * m];
        for k in 0..m {
            dst[k] = src[k] * sa;
        }
    }
    msc_biased[4 * m..5 * m].fill(1.0_f32);

    // 3. Low-memory Forward on bias-adjusted profile (~1-2 ms)
    let t_b0 = if dbg { Some(std::time::Instant::now()) } else { None };
    let fwd_biased = fwd_unihit_run(
        isa,
        seq_env,
        m,
        msc_biased,
        &profile.isc_prob,
        &profile.t_mm_p,
        &profile.t_im_p,
        &profile.t_dm_p,
        &profile.t_bm_p,
        &profile.t_mi_p,
        &profile.t_ii_p,
        &profile.t_md_p,
        &profile.t_dd_p,
        st.t_nn,
        st.t_nb,
        st.t_ec,
        st.t_cc,
        st.t_ct,
    );
    if let Some(t0) = t_b0 {
        scratch.ns_fwd_bias += t0.elapsed().as_nanos() as u64;
    }
    if fwd_biased < -1e20 || !fwd_biased.is_finite() {
        return None;
    }

    let raw_bits = (fwd_unbiased - null1_nhmmer(len, w)) / LN_2;
    let bias_bits = ((fwd_unbiased - fwd_biased) / LN_2).max(0.0);
    let score_bits = raw_bits - bias_bits;

    Some(ScoredDomain {
        ali_start,
        ali_end,
        hmm_from,
        hmm_to,
        env_start,
        env_end,
        score_bits,
        bias_bits,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_candidate_window(
    profile: &Profile,
    isa: SimdIsa,
    contig_idx: usize,
    seqid: &str,
    contig_len: usize,
    strand_seq: &[u8],
    is_rev: bool,
    win_start: usize,
    win_end: usize,
    z_space: f64,
    evalue_cutoff: f64,
    scratch: &mut WorkerScratch,
    out_hits: &mut Vec<Hit>,
) {
    let win_len = win_end - win_start;
    if win_len == 0 {
        return;
    }

    let max_sub = 16384usize.max(profile.window_len * 2);
    let overlap = profile.window_len.max(profile.m_len + 512);
    let mut sub_windows: Vec<(usize, usize)> = Vec::new();
    if win_len <= max_sub {
        sub_windows.push((win_start, win_end));
    } else {
        let step = max_sub - overlap;
        let mut s = win_start;
        while s < win_end {
            let e = (s + max_sub).min(win_end);
            sub_windows.push((s, e));
            if e == win_end {
                break;
            }
            s += step;
        }
    }

    let mut local_hits: Vec<Hit> = Vec::new();
    let dbg = scratch.debug_enabled;

    for (sw_s, sw_e) in sub_windows {
        let sub_seq = &strand_seq[sw_s..sw_e];

        // Stage 2: 16-bit Striped Viterbi filter (F2)
        let tv0 = if dbg {
            scratch.vit_calls += 1;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let v_ok = passes_viterbi_filter(profile, isa, sub_seq, &mut scratch.vit);
        if let Some(t0) = tv0 {
            scratch.ns_vit += t0.elapsed().as_nanos() as u64;
        }
        if !v_ok {
            continue;
        }
        if dbg {
            scratch.vit_pass += 1;
        }

        // Fast single-gene path for long models (M >= 500) when the window physically holds at most one
        // full copy (len <= m + 700): skip redundant multihit fb_seg and score directly in unihit!
        // For longer windows or short models (e.g. tandem 5S repeats), run full multihit segmentation.
        if profile.m_len >= 500 && sub_seq.len() <= profile.m_len + 700 {
            let w = profile.window_len.max(sub_seq.len());
            let st_uni = SpecialTrans::new(w, true);
            let tf0 = if dbg { Some(std::time::Instant::now()) } else { None };
            let fwd_raw = fwd_unihit_run(
                isa,
                sub_seq,
                profile.m_len,
                &profile.msc_prob,
                &profile.isc_prob,
                &profile.t_mm_p,
                &profile.t_im_p,
                &profile.t_dm_p,
                &profile.t_bm_p,
                &profile.t_mi_p,
                &profile.t_ii_p,
                &profile.t_md_p,
                &profile.t_dd_p,
                st_uni.t_nn,
                st_uni.t_nb,
                st_uni.t_ec,
                st_uni.t_cc,
                st_uni.t_ct,
            );
            if let Some(t0) = tf0 {
                scratch.ns_fwd_pre += t0.elapsed().as_nanos() as u64;
            }
            let fwd_bits = (fwd_raw - null1_nhmmer(sub_seq.len(), w)) / LN_2;
            if fwd_bits < profile.fwd_thr_bits - 2.0 {
                continue;
            }
            if let Some(mut dom) = rescore_and_align_envelope(profile, isa, sub_seq, scratch) {
                let mut base_off = sw_s;
                let need_l = dom.score_bits >= profile.fwd_thr_bits
                    && dom.ali_start < 16
                    && dom.hmm_from > 20
                    && sw_s > 0;
                let need_r = dom.score_bits >= profile.fwd_thr_bits
                    && (sub_seq.len() - 1 - dom.ali_end) < 16
                    && dom.hmm_to + 20 < profile.m_len
                    && sw_e < strand_seq.len();
                if need_l || need_r {
                    let exp_s = if need_l {
                        sw_s.saturating_sub(dom.hmm_from + 192)
                    } else {
                        sw_s
                    };
                    let exp_e = if need_r {
                        (sw_e + (profile.m_len - dom.hmm_to) + 192).min(strand_seq.len())
                    } else {
                        sw_e
                    };
                    if let Some(dom2) =
                        rescore_and_align_envelope(profile, isa, &strand_seq[exp_s..exp_e], scratch)
                    {
                        dom = dom2;
                        base_off = exp_s;
                    }
                }
                let p_val = (-profile.hmm.lambda_fwd * (dom.score_bits - profile.hmm.tau_fwd)).exp();
                let evalue = z_space * p_val;
                if evalue <= evalue_cutoff {
                    let s_from0 = base_off + dom.ali_start;
                    let s_to0 = base_off + dom.ali_end;
                    let e_from0 = base_off + dom.env_start;
                    let e_to0 = base_off + dom.env_end;
                    let (begin, end, env_from, env_to, strand) = if !is_rev {
                        (s_from0 + 1, s_to0 + 1, e_from0 + 1, e_to0 + 1, '+')
                    } else {
                        (
                            contig_len - s_to0,
                            contig_len - s_from0,
                            contig_len - e_to0,
                            contig_len - e_from0,
                            '-',
                        )
                    };
                    local_hits.push(Hit {
                        model_idx: profile.hmm.index,
                        gene: profile.hmm.name.clone(),
                        contig_idx,
                        seqid: seqid.to_string(),
                        begin,
                        end,
                        strand,
                        score_bits: dom.score_bits,
                        bias_bits: dom.bias_bits,
                        evalue,
                        hmm_from: dom.hmm_from,
                        hmm_to: dom.hmm_to,
                        env_from,
                        env_to,
                    });
                }
            }
            continue;
        }

        // Stage 3: Multihit AVX2 Scaled Forward/Backward (F3 + envelope segmentation)
        let ts0 = if dbg { Some(std::time::Instant::now()) } else { None };
        let seg_fwd_nats = run_segmentation_fb(profile, isa, sub_seq, scratch);
        if let Some(t0) = ts0 {
            scratch.ns_fb_seg += t0.elapsed().as_nanos() as u64;
        }
        let seg_fwd_bits = (seg_fwd_nats - null1_nhmmer(sub_seq.len(), profile.window_len)) / LN_2;
        if seg_fwd_bits < profile.fwd_thr_bits - 2.0 {
            continue;
        }

        let sl = sub_seq.len() + 1;
        let envelopes = segment_envelopes(
            &scratch.pp_b[..sl],
            &scratch.pp_e[..sl],
            &scratch.pp_model[..sl],
            &scratch.pp_j[..sl],
            profile.m_len,
        );
        for (es, ee, _cs, _ce) in envelopes {
            let abs_s = sw_s + es;
            let abs_e = sw_s + ee;
            let env_seq = &strand_seq[abs_s..abs_e];
            if let Some(dom) = rescore_and_align_envelope(profile, isa, env_seq, scratch) {
                let p_val = (-profile.hmm.lambda_fwd * (dom.score_bits - profile.hmm.tau_fwd)).exp();
                let evalue = z_space * p_val;
                if evalue <= evalue_cutoff {
                    let s_from0 = abs_s + dom.ali_start;
                    let s_to0 = abs_s + dom.ali_end;
                    let e_from0 = abs_s + dom.env_start;
                    let e_to0 = abs_s + dom.env_end;

                    let (begin, end, env_from, env_to, strand) = if !is_rev {
                        (s_from0 + 1, s_to0 + 1, e_from0 + 1, e_to0 + 1, '+')
                    } else {
                        (
                            contig_len - s_to0,
                            contig_len - s_from0,
                            contig_len - e_to0,
                            contig_len - e_from0,
                            '-',
                        )
                    };

                    local_hits.push(Hit {
                        model_idx: profile.hmm.index,
                        gene: profile.hmm.name.clone(),
                        contig_idx,
                        seqid: seqid.to_string(),
                        begin,
                        end,
                        strand,
                        score_bits: dom.score_bits,
                        bias_bits: dom.bias_bits,
                        evalue,
                        hmm_from: dom.hmm_from,
                        hmm_to: dom.hmm_to,
                        env_from,
                        env_to,
                    });
                }
            }
        }
    }

    local_hits.sort_by(|a, b| {
        b.score_bits
            .partial_cmp(&a.score_bits)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.begin.cmp(&b.begin))
    });
    for h in local_hits {
        let dup = out_hits.iter().any(|existing| {
            existing.model_idx == h.model_idx
                && existing.contig_idx == h.contig_idx
                && existing.strand == h.strand
                && {
                    let ov_s = existing.begin.max(h.begin);
                    let ov_e = existing.end.min(h.end);
                    if ov_e >= ov_s {
                        let ov = ov_e - ov_s + 1;
                        let min_l = (existing.end - existing.begin + 1).min(h.end - h.begin + 1);
                        ov * 2 >= min_l
                    } else {
                        false
                    }
                }
        });
        if !dup {
            out_hits.push(h);
        }
    }
}

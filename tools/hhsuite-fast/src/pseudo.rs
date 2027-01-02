#![allow(clippy::needless_range_loop)]
//! Transition / amino-acid pseudocounts, background frequencies and the null model
//! (port of the `HMM` methods in hhhmm.cpp and of `PrepareQueryHMM` / `PrepareTemplateHMM`
//! in hhfunc.cpp), plus the hhblits prefilter query profile (`q_tmp` in `HHblits::run`).
//!
//! Every float expression keeps the C promotion rules of upstream (verified against the
//! disassembly of hhhmm.cpp.o): mixed float/double expressions are evaluated in `f64` and
//! rounded to `f32` on assignment; `powf`, `sqrtf` and `pow(2.0f, x)` stay single precision.
//!
//! Background frequencies `pb`: upstream uses the global `pb`, which starts as the
//! substitution-matrix background but is OVERWRITTEN by `HMM::Read` with the rounded NULL
//! line of every `.hhm` file read (hhhmm.cpp:541; `f[0] = f[L+1] = pb` afterwards). So an
//! hhm query, and every template read from a `_hhm` database, is prepared with its own NULL
//! background, and the value persists for later users. Callers pass the current `pb`.
//!
//! Upstream `trans_lin` is a tri-state char (0 log, 1 linear, 2 log + pseudocounts); here it
//! is `Hmm::trans_lin` (== 1) plus `Hmm::has_trans_pseudocounts` (== 2).

use crate::crf::CrfEngine;
use crate::hmm::Hmm;
use crate::matrices::SubstMatrices;
use crate::params::{Parameters, PcParams, D2D, D2M, I2I, I2M, M2D, M2I, M2M, NAA};
use crate::util::{fast_log2_with, fpow2, log2_tables_at, normalize_to_1, Log2Site};
use std::hint::black_box;

/// Query/template file format as used by `PrepareQueryHMM` / `PrepareTemplateHMM`:
/// HH-suite (hhm or alignment) vs HMMER (pseudocounts already included).
pub const FORMAT_HHM: i32 = 0;
pub const FORMAT_HMMER: i32 = 1;

/// port of `HMM::AddTransitionPseudocounts` (gap parameters taken from `par`).
pub fn add_transition_pseudocounts(h: &mut Hmm, par: &Parameters) {
    let (gapd, gape, gapf, gapg, gaph, gapi, gapb) =
        (par.gapd, par.gape, par.gapf, par.gapg, par.gaph, par.gapi, par.gapb);
    if gapb <= 0.0 {
        return;
    }
    if h.trans_lin {
        panic!(
            "adding transition pseudocounts to linear representation of {} not allowed",
            h.name
        );
    }
    if h.has_trans_pseudocounts {
        panic!("adding transition pseudocounts twice in {} not allowed", h.name);
    }
    h.has_trans_pseudocounts = true;

    let pm2i = (gapd as f64 * 0.0286) as f32;
    let pm2d = pm2i;
    let pm2m: f32 = 1.0 - pm2d - pm2i;
    let pi2i = ((1.0 * gape as f64) / ((gape - 1.0) as f64 + 1.0 / 0.75)) as f32;
    let pi2m: f32 = 1.0 - pi2i;
    let pd2d = pi2i;
    let pd2m: f32 = 1.0 - pd2d;
    let l = h.l;
    let l2 = log2_tables_at(Log2Site::Hhm);
    for i in 0..=l {
        let tr = &mut h.tr[i];
        let nm = h.neff_m[i];
        let mut p0 = (nm - 1.0) * fpow2(tr[M2M]) + gapb * pm2m;
        let mut p1 = (nm - 1.0) * fpow2(tr[M2D]) + gapb * pm2d;
        let mut p2 = (nm - 1.0) * fpow2(tr[M2I]) + gapb * pm2i;
        if i == 0 || i == l {
            p1 = 0.0;
            p2 = 0.0;
        }
        let mut sum = p0 + p1 + p2 + f32::MIN_POSITIVE;
        tr[M2M] = fast_log2_with(l2, p0 / sum);
        tr[M2D] = fast_log2_with(l2, p1 / sum) * gapf;
        tr[M2I] = fast_log2_with(l2, p2 / sum) * gapg;

        let ni = h.neff_i[i];
        p0 = ni * fpow2(tr[I2M]) + gapb * pi2m;
        p1 = ni * fpow2(tr[I2I]) + gapb * pi2i;
        sum = p0 + p1 + f32::MIN_POSITIVE;
        tr[I2M] = fast_log2_with(l2, p0 / sum);
        tr[I2I] = fast_log2_with(l2, p1 / sum) * gapi;

        let nd = h.neff_d[i];
        p0 = nd * fpow2(tr[D2M]) + gapb * pd2m;
        p1 = nd * fpow2(tr[D2D]) + gapb * pd2d;
        if i == l {
            p1 = 0.0;
        }
        sum = p0 + p1 + f32::MIN_POSITIVE;
        tr[D2M] = fast_log2_with(l2, p0 / sum);
        tr[D2D] = fast_log2_with(l2, p1 / sum) * gaph;
    }
}

/// port of `HMM::PreparePseudocounts`: g[i][a] = sum_b R[a][b] f[i][b] (`ScalarProd20`,
/// exact left-to-right summation in `b` vectorized across output `a = 0..20` with no FMA).
pub fn prepare_pseudocounts(h: &mut Hmm, r: &[[f32; NAA]; NAA]) {
    let mut rt = [[0f32; 24]; NAA];
    for a in 0..NAA {
        for b in 0..NAA {
            rt[b][a] = r[a][b];
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                prepare_pseudocounts_avx2(h, &rt);
            }
            return;
        }
    }
    for i in 0..=h.l + 1 {
        let f = h.f[i];
        let g = &mut h.g[i];
        let mut s = [0f32; NAA];
        let f0 = f[0];
        for a in 0..NAA {
            s[a] = f0 * rt[0][a];
        }
        for b in 1..NAA {
            let fb = f[b];
            if fb == 0.0 {
                continue;
            }
            let rtb = &rt[b];
            for a in 0..NAA {
                s[a] += fb * rtb[a];
            }
        }
        *g = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prepare_pseudocounts_avx2(h: &mut Hmm, rt: &[[f32; 24]; NAA]) {
    use std::arch::x86_64::*;
    for i in 0..=h.l + 1 {
        let f = &h.f[i];
        let f0 = _mm256_set1_ps(f[0]);
        let r0 = rt[0].as_ptr();
        let mut s0 = _mm256_mul_ps(f0, _mm256_loadu_ps(r0));
        let mut s1 = _mm256_mul_ps(f0, _mm256_loadu_ps(r0.add(8)));
        let mut s2 = _mm_mul_ps(_mm_set1_ps(f[0]), _mm_loadu_ps(r0.add(16)));
        for b in 1..NAA {
            let fv = f[b];
            if fv == 0.0 {
                continue;
            }
            let fb = _mm256_set1_ps(fv);
            let rb = rt[b].as_ptr();
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(fb, _mm256_loadu_ps(rb)));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(fb, _mm256_loadu_ps(rb.add(8))));
            s2 = _mm_add_ps(s2, _mm_mul_ps(_mm_set1_ps(fv), _mm_loadu_ps(rb.add(16))));
        }
        let dst = h.g[i].as_mut_ptr();
        _mm256_storeu_ps(dst, s0);
        _mm256_storeu_ps(dst.add(8), s1);
        _mm_storeu_ps(dst.add(16), s2);
    }
}

/// port of `HMM::AddAminoAcidPseudocounts` (pcm 0..=3); p[i][a] = (1-tau) f[i][a] + tau g[i][a].
pub fn add_amino_acid_pseudocounts(h: &mut Hmm, pcm: i32, pca: f32, pcb: f32, pcc: f32) {
    let pcm = if h.has_pseudocounts { 0 } else { pcm };
    let mix = |p: &mut [f32; NAA], f: &[f32; NAA], g: &[f32; NAA], tau: f32| {
        let omt = 1.0 - tau as f64;
        for a in 0..NAA {
            p[a] = (omt * f[a] as f64 + (tau * g[a]) as f64) as f32;
        }
    };
    let l = h.l;
    match pcm {
        0 => {
            for i in 1..=l {
                h.p[i] = h.f[i];
            }
        }
        1 => {
            for i in 1..=l {
                mix(&mut h.p[i], &h.f[i], &h.g[i], pca);
            }
        }
        2 => {
            for i in 1..=l {
                let x = if pcc == 1.0 {
                    (h.neff_m[i] / pcb) as f64
                } else {
                    (h.neff_m[i] / pcb).powf(pcc) as f64
                };
                let tau = (pca as f64 / (1.0 + x)).min(1.0) as f32;
                mix(&mut h.p[i], &h.f[i], &h.g[i], tau);
            }
        }
        3 => {
            for i in 1..=l {
                let x = h.neff_m[i] / pcb;
                let pca3 = (0.793 + 0.048 * (pcb as f64 - 10.0)) as f32;
                let tau = (pca3 * (1.0 - x + pcc * x * (1.0 - x))) as f64;
                let tau = tau.max(0.0) as f32;
                mix(&mut h.p[i], &h.f[i], &h.g[i], tau);
            }
        }
        _ => panic!("invalid amino-acid pseudocount mode {pcm} (expected 0..3)"),
    }
    if pcm != 0 {
        h.has_pseudocounts = true;
    }
}

/// port of `HMM::AddContextSpecificPseudocounts` + `HMM::fillCountProfile`.
pub fn add_context_specific_pseudocounts(h: &mut Hmm, engine: &CrfEngine, pc: &PcParams) {
    let l = h.l;
    if h.has_pseudocounts {
        for i in 1..=l {
            h.p[i] = h.f[i];
        }
        return;
    }
    let mut counts = vec![[0f64; NAA]; l];
    let mut neff = vec![0f64; l];
    for i in 0..l {
        let nm = h.neff_m[i + 1];
        neff[i] = nm as f64;
        for a in 0..NAA {
            counts[i][a] = (h.f[i + 1][a] * nm) as f64;
        }
    }
    let mut scores = Vec::new();
    let prof = engine.add_to(&counts, &neff, pc, &mut scores);
    for i in 1..=l {
        for a in 0..NAA {
            h.p[i][a] = prof[i - 1][a] as f32;
        }
    }
}

/// port of `HMM::CalculateAminoAcidBackground`: pav and p[0], p[L+1].
pub fn calculate_amino_acid_background(h: &mut Hmm, pb: &[f32; NAA]) {
    for a in 0..NAA {
        h.pav[a] = pb[a] * 100.0f32 / h.neff_hmm;
    }
    for i in 1..=h.l {
        for a in 0..NAA {
            h.pav[a] += h.p[i][a];
        }
    }
    normalize_to_1(&mut h.pav, None);
    let pav = h.pav;
    h.p[0] = pav;
    h.p[h.l + 1] = pav;
}

/// port of `HMM::NeutralizeTags`: set His-tag (+-8 columns), C-myc and FLAG columns of the
/// first sequence (`seq[nfirst]`, residues from index 1) to the background distribution.
pub fn neutralize_tags(h: &mut Hmm, pb: &[f32; NAA]) {
    assert!(
        h.nfirst >= 0 && (h.nfirst as usize) < h.seq.len(),
        "NeutralizeTags: HMM {} has no first sequence (nfirst={})",
        h.name,
        h.nfirst
    );
    let qseq = h.seq[h.nfirst as usize].clone();
    let qseq = match qseq.iter().position(|&c| c == 0) {
        Some(n) => &qseq[..n],
        None => &qseq[..],
    };
    let l = h.l as i64;
    let set = |h: &mut Hmm, i: i64| {
        let i = usize::try_from(i).expect("NeutralizeTags: negative column");
        h.p[i] = *pb;
        h.f[i] = *pb;
    };
    if let Some(pt) = find(qseq, b"HHHHH") {
        let i0 = pt as i64 + 1;
        let mut i = (i0 - 8).max(1);
        while i < i0 {
            set(h, i);
            i += 1;
        }
        let mut k = pt;
        while k < qseq.len() && qseq[k] == b'H' {
            set(h, i);
            i += 1;
            k += 1;
        }
        let i1 = i;
        while i < (i1 + 8).min(l + 1) {
            set(h, i);
            i += 1;
        }
    }
    if let Some(pt) = find(qseq, b"EQKLISEEDL") {
        for i in pt as i64 + 1..=pt as i64 + 10 {
            set(h, i);
        }
    }
    if let Some(pt) = find(qseq, b"DYKDDDDK") {
        for i in pt as i64 + 1..=pt as i64 + 8 {
            set(h, i);
        }
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// port of `HMM::DivideBySqrtOfLocalBackgroundFreqs` (window 2*d+1).
pub fn divide_by_sqrt_of_local_background_freqs(h: &mut Hmm, d: i32, pb: &[f32; NAA]) {
    if h.divided_by_local_bg_freqs {
        return; // upstream warns "Already divided probs by local aa frequencies!"
    }
    h.divided_by_local_bg_freqs = true;
    let pc: f32 = 10.0;
    let l = h.l;
    let du = usize::try_from(d).expect("negative half window size");
    let mut fac = (1.0 / (2.0 * d as f32 as f64 + 1.0 + pc as f64)) as f32;
    let mut pnul = vec![[0f32; NAA]; l + 1];
    for a in 0..NAA {
        pnul[0][a] = pc * pb[a];
    }
    if l <= 2 * du + 1 {
        for i in 1..=l {
            for a in 0..NAA {
                pnul[0][a] += h.p[i][a];
            }
        }
        for i in 1..=l {
            pnul[i] = pnul[0];
        }
        fac = (1.0 / (l as f32 as f64 + pc as f64)) as f32;
    } else {
        for i in 1..=2 * du + 1 {
            for a in 0..NAA {
                pnul[0][a] += h.p[i][a];
            }
        }
        for i in 1..=du + 1 {
            pnul[i] = pnul[0];
        }
        for i in du + 2..=l - du {
            for a in 0..NAA {
                pnul[i][a] = pnul[i - 1][a] + h.p[i + du][a] - h.p[i - 1 - du][a];
            }
        }
        for i in l - du + 1..=l {
            pnul[i] = pnul[l - du];
        }
    }
    for i in 1..=l {
        for a in 0..NAA {
            h.p[i][a] /= (fac * pnul[i][a]).sqrt();
        }
    }
}

/// port of `HMM::IncludeNullModelInHMM`: divide template emissions by the null model.
/// Column-score mode 10 rescales the shared query on every template call and is not
/// supported; mode 11 and modes 0..3, 5 are; any other value behaves as 0 like upstream.
pub fn include_null_model_in_hmm(q: &Hmm, t: &mut Hmm, columnscore: i32, half_window: i32, pb: &[f32; NAA]) {
    let rows = t.l + 2;
    let divide = |t: &mut Hmm, pnul: &[f32; NAA]| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    divide_p_avx2(&mut t.p[..rows], pnul);
                }
                return;
            }
        }
        for j in 0..rows {
            for a in 0..NAA {
                t.p[j][a] /= pnul[a];
            }
        }
    };
    match columnscore {
        1 => {
            let mut pnul = [0f32; NAA];
            for a in 0..NAA {
                pnul[a] = (0.5 * (q.pav[a] + t.pav[a]) as f64) as f32;
            }
            divide(t, &pnul);
        }
        2 => {
            let pav = t.pav;
            divide(t, &pav);
        }
        3 => divide(t, &q.pav),
        5 => {
            assert!(
                q.divided_by_local_bg_freqs,
                "No local amino acid bias correction on query HMM!"
            );
            if !t.divided_by_local_bg_freqs {
                divide_by_sqrt_of_local_background_freqs(t, half_window, pb);
            }
        }
        10 => panic!("column score mode 10 (separated column scoring) is not supported"),
        11 => {}
        _ => divide(t, pb),
    }
}

/// port of `HMM::Log2LinTransitionProbs`: tr = 2^(beta*tr) (powf), rows 0..=L.
pub fn log2_lin_transition_probs(h: &mut Hmm, beta: f32) {
    if h.trans_lin {
        return;
    }
    h.trans_lin = true;
    for i in 0..=h.l {
        for v in h.tr[i].iter_mut() {
            *v = black_box(2.0f32).powf(beta * *v);
        }
    }
}

/// port of `PrepareQueryHMM` (hhfunc.cpp). `engine` is required unless `par.nocontxt`.
/// `pb` is the current background (see the module docs: upstream's global `pb`).
pub fn prepare_query_hmm(
    par: &Parameters,
    input_format: i32,
    q: &mut Hmm,
    engine: Option<&CrfEngine>,
    m: &SubstMatrices,
    pb: &[f32; NAA],
) {
    match input_format {
        FORMAT_HHM => {
            add_transition_pseudocounts(q, par);
            if par.nocontxt {
                prepare_pseudocounts(q, &m.r);
                add_amino_acid_pseudocounts(
                    q,
                    par.pc_hhm_nocontext_mode,
                    par.pc_hhm_nocontext_a,
                    par.pc_hhm_nocontext_b,
                    par.pc_hhm_nocontext_c,
                );
            } else {
                let engine = engine.expect("context-specific pseudocounts requested but no CRF engine given");
                add_context_specific_pseudocounts(q, engine, &par.pc_hhm_context_engine);
            }
        }
        FORMAT_HMMER => add_amino_acid_pseudocounts(
            q,
            0,
            par.pc_hhm_nocontext_a,
            par.pc_hhm_nocontext_b,
            par.pc_hhm_nocontext_c,
        ),
        _ => panic!("PrepareQueryHMM: unknown input format {input_format}"),
    }
    calculate_amino_acid_background(q, pb);
    if par.columnscore == 5 && !q.divided_by_local_bg_freqs {
        divide_by_sqrt_of_local_background_freqs(q, par.half_window_size_local_aa_bg_freqs, pb);
    }
}

/// port of `PrepareTemplateHMM` (hhfunc.cpp): pseudocounts, background, optional linear
/// transitions and the null model for one database template. Allocation-free except for
/// column-score mode 5. `pb` is the current background (see the module docs).
pub fn prepare_template_hmm(
    par: &Parameters,
    q: &Hmm,
    t: &mut Hmm,
    format: i32,
    linear_transitions: bool,
    m: &SubstMatrices,
    pb: &[f32; NAA],
) {
    match format {
        FORMAT_HHM => {
            add_transition_pseudocounts(t, par);
            prepare_pseudocounts(t, &m.r);
            add_amino_acid_pseudocounts(
                t,
                par.pc_hhm_nocontext_mode,
                par.pc_hhm_nocontext_a,
                par.pc_hhm_nocontext_b,
                par.pc_hhm_nocontext_c,
            );
        }
        FORMAT_HMMER => add_amino_acid_pseudocounts(
            t,
            0,
            par.pc_hhm_nocontext_a,
            par.pc_hhm_nocontext_b,
            par.pc_hhm_nocontext_c,
        ),
        _ => panic!("PrepareTemplateHMM: unknown format {format}"),
    }
    calculate_amino_acid_background(t, pb);
    if linear_transitions {
        log2_lin_transition_probs(t, 1.0);
    }
    include_null_model_in_hmm(q, t, par.columnscore, par.half_window_size_local_aa_bg_freqs, pb);
}

/// The hhblits prefilter query profile (`q_tmp` in `HHblits::run`): a copy of the query
/// after NeutralizeTags and before PrepareQueryHMM, with prefilter pseudocounts
/// (CRF with the prefilter admix, or substitution-matrix pseudocounts with `-nocontxt`)
/// and amino-acid background. `pb` is the current background (see the module docs).
pub fn prefilter_profile(
    par: &Parameters,
    q_after_tags: &Hmm,
    engine: Option<&CrfEngine>,
    m: &SubstMatrices,
    pb: &[f32; NAA],
) -> Hmm {
    let mut q = q_after_tags.clone();
    if par.nocontxt {
        prepare_pseudocounts(&mut q, &m.r);
        add_amino_acid_pseudocounts(
            &mut q,
            par.pc_prefilter_nocontext_mode,
            par.pc_prefilter_nocontext_a,
            par.pc_prefilter_nocontext_b,
            par.pc_prefilter_nocontext_c,
        );
    } else {
        let engine = engine.expect("context-specific prefilter pseudocounts requested but no CRF engine given");
        add_context_specific_pseudocounts(&mut q, engine, &par.pc_prefilter_context_engine);
    }
    calculate_amino_acid_background(&mut q, pb);
    q
}

/// Fused `prepare_query_hmm` + `prefilter_profile` when both use the same `CrfEngine`
/// (`hhblits` rounds): runs the expensive `CrfEngine::add_to_profile` ONCE and applies the
/// two admix formulas separately, yielding bit-identical `q` and prefilter profile `q_tmp`.
pub fn prepare_query_and_prefilter_hmm(
    par: &Parameters,
    q: &mut Hmm,
    q_after_tags: &Hmm,
    engine_hhm: Option<&CrfEngine>,
    engine_prefilter: Option<&CrfEngine>,
    m: &SubstMatrices,
    pb: &[f32; NAA],
) -> Hmm {
    if !par.nocontxt && !q.has_pseudocounts {
        if let (Some(eh), Some(ep)) = (engine_hhm, engine_prefilter) {
            if std::ptr::eq(eh, ep) {
                let l = q.l;
                let mut counts = vec![[0f64; NAA]; l];
                let mut neff = vec![0f64; l];
                for i in 0..l {
                    let nm = q.neff_m[i + 1];
                    neff[i] = nm as f64;
                    for a in 0..NAA {
                        counts[i][a] = (q.f[i + 1][a] * nm) as f64;
                    }
                }
                let mut raw_pc = vec![[0f64; NAA]; l];
                let mut scores = Vec::new();
                eh.add_to_profile(&counts, &mut raw_pc, &mut scores);

                add_transition_pseudocounts(q, par);
                let prof_hhm = eh.finish_admix(&counts, &neff, raw_pc.clone(), &par.pc_hhm_context_engine);
                for i in 1..=l {
                    for a in 0..NAA {
                        q.p[i][a] = prof_hhm[i - 1][a] as f32;
                    }
                }
                calculate_amino_acid_background(q, pb);
                if par.columnscore == 5 && !q.divided_by_local_bg_freqs {
                    divide_by_sqrt_of_local_background_freqs(q, par.half_window_size_local_aa_bg_freqs, pb);
                }

                let mut qp = q_after_tags.clone();
                let prof_pf = ep.finish_admix(&counts, &neff, raw_pc, &par.pc_prefilter_context_engine);
                for i in 1..=l {
                    for a in 0..NAA {
                        qp.p[i][a] = prof_pf[i - 1][a] as f32;
                    }
                }
                calculate_amino_acid_background(&mut qp, pb);
                return qp;
            }
        }
    }
    prepare_query_hmm(par, FORMAT_HHM, q, engine_hhm, m, pb);
    prefilter_profile(par, q_after_tags, engine_prefilter, m, pb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn divide_p_avx2(rows: &mut [[f32; NAA]], pnul: &[f32; NAA]) {
    use std::arch::x86_64::*;
    let p0 = _mm256_loadu_ps(pnul.as_ptr());
    let p1 = _mm256_loadu_ps(pnul.as_ptr().add(8));
    let p2 = _mm_loadu_ps(pnul.as_ptr().add(16));
    for row in rows.iter_mut() {
        let ptr = row.as_mut_ptr();
        _mm256_storeu_ps(ptr, _mm256_div_ps(_mm256_loadu_ps(ptr), p0));
        _mm256_storeu_ps(ptr.add(8), _mm256_div_ps(_mm256_loadu_ps(ptr.add(8)), p1));
        _mm_storeu_ps(ptr.add(16), _mm_div_ps(_mm_loadu_ps(ptr.add(16)), p2));
    }
}

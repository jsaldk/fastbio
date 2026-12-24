//! Deterministic HMMER3 E-value calibration (STATS LOCAL MSV / VITERBI / FORWARD)
//! for both Protein (Amino) and Nucleotide (DNA / RNA) HMMs.
//!
//! Uses published Eddy (2008, PLoS Comput Biol 4(5):e1000069) calibration:
//!   - lambda = ln(2) + 1.44 / total_relative_entropy_bits
//!   - MMU: fixed-lambda Gumbel MLE over EmN i.i.d. random sequences of length EmL
//!   - VMU: fixed-lambda Gumbel MLE over EvN i.i.d. random sequences of length EvL
//!   - FTAU: fixed-lambda exponential tail fit over EfN random sequences of length EfL
//!
//! Supports deterministic multi-threaded scoring (`calibrate_hmm_threads`) whose outputs are
//! bit-for-bit identical for 1 thread and N threads!

use crate::alphabet::{MAX_K, SENTINEL};
use crate::bg::Bg;
use crate::easel::{Randomness, CONST_LOG2};
use crate::fwdback::{forward, forward_parser_pair, FbProfile, Omx};
use crate::hmm::{Hmm, FLAMBDA, FTAU, MLAMBDA, MMU, VLAMBDA, VMU};
use crate::msv::{isa_width, MsvProfile};
use crate::profile::{Mode, Profile};
use crate::simd::{hmmer_fp_init, Isa};
use crate::vit::{vit_batch, Target, VitProfile, VitWorkspace};

#[derive(Clone, Copy, Debug)]
pub struct CalibConfig {
    pub em_l: usize,
    pub em_n: usize,
    pub ev_l: usize,
    pub ev_n: usize,
    pub ef_l: usize,
    pub ef_n: usize,
    pub ef_t: f64,
    pub seed: u32,
}

impl Default for CalibConfig {
    fn default() -> Self {
        CalibConfig {
            em_l: 200,
            em_n: 200,
            ev_l: 200,
            ev_n: 200,
            ef_l: 100,
            ef_n: 200,
            ef_t: 0.04,
            seed: 42,
        }
    }
}

pub fn mean_match_relative_entropy_bits(hmm: &Hmm, bg: &Bg) -> f64 {
    let k_alph = hmm.alph.k();
    let mut tot = 0.0f64;
    for k in 1..=hmm.m {
        for x in 0..k_alph {
            let p = hmm.mat[k][x] as f64;
            if p > 0.0 {
                tot += p * (p / bg.f[x] as f64).log2();
            }
        }
    }
    if hmm.m > 0 { tot / hmm.m as f64 } else { 0.0 }
}

pub fn estimate_lambda(hmm: &Hmm, bg: &Bg) -> f64 {
    let tot_re_bits = mean_match_relative_entropy_bits(hmm, bg) * hmm.m as f64;
    if tot_re_bits > 0.5 {
        CONST_LOG2 + 1.44 / tot_re_bits
    } else {
        CONST_LOG2
    }
}

fn gen_random_seqs(rng: &mut Randomness, k_alph: usize, f: &[f32; MAX_K], n: usize, len: usize) -> (Vec<u8>, Vec<usize>) {
    let mut cdf = [0.0f64; MAX_K];
    let mut s = 0.0f64;
    for x in 0..k_alph {
        s += f[x] as f64;
        cdf[x] = s;
    }
    for x in 0..k_alph {
        cdf[x] /= s;
    }
    cdf[k_alph - 1] = 1.0;

    let mut dsq = Vec::with_capacity(n * (len + 1) + 1);
    let mut off = Vec::with_capacity(n);
    dsq.push(SENTINEL);
    for _ in 0..n {
        off.push(dsq.len() - 1);
        for _ in 0..len {
            let r = rng.random();
            let mut x = 0usize;
            while x + 1 < k_alph && r >= cdf[x] {
                x += 1;
            }
            dsq.push(x as u8);
        }
        dsq.push(SENTINEL);
    }
    (dsq, off)
}

fn gumbel_fit_fixed_lambda(scores: &[f64], lambda: f64) -> f64 {
    assert!(!scores.is_empty());
    let mut max_arg = f64::NEG_INFINITY;
    for &x in scores {
        let a = -lambda * x;
        if a > max_arg { max_arg = a; }
    }
    let mut sum = 0.0f64;
    for &x in scores {
        sum += (-lambda * x - max_arg).exp();
    }
    let log_mean = max_arg + (sum / scores.len() as f64).ln();
    -log_mean / lambda
}

fn gumbel_mle_2p(xs: &[f64]) -> (f64, f64) {
    assert!(!xs.is_empty());
    let n = xs.len() as f64;
    let mean: f64 = xs.iter().sum::<f64>() / n;
    let eval = |lam: f64| -> f64 {
        let mut mx = f64::NEG_INFINITY;
        for &x in xs {
            let a = -lam * x;
            if a > mx { mx = a; }
        }
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        for &x in xs {
            let e = (-lam * x - mx).exp();
            s0 += e;
            s1 += x * e;
        }
        1.0 / lam - mean + s1 / s0
    };
    let mut lo = 1e-4f64;
    let mut hi = 50.0f64;
    while eval(lo) <= 0.0 && lo > 1e-9 { lo *= 0.1; }
    while eval(hi) >= 0.0 && hi < 1e6 { hi *= 2.0; }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if eval(mid) > 0.0 { lo = mid; } else { hi = mid; }
    }
    let lam = 0.5 * (lo + hi);
    let mut mx = f64::NEG_INFINITY;
    for &x in xs {
        let a = -lam * x;
        if a > mx { mx = a; }
    }
    let s0: f64 = xs.iter().map(|&x| (-lam * x - mx).exp()).sum();
    let mu = -(mx + (s0 / n).ln()) / lam;
    (mu, lam)
}

fn exp_tail_fit_fixed_lambda(scores: &[f64], tail_mass: f64, lambda: f64) -> f64 {
    let (mu_g, lam_g) = gumbel_mle_2p(scores);
    let xc = mu_g - (-((1.0 - tail_mass).ln())).ln() / lam_g;
    xc + tail_mass.ln() / lambda
}

pub fn calibrate_hmm(hmm: &mut Hmm, bg: &Bg, isa: Isa, cfg: &CalibConfig) {
    calibrate_hmm_threads(hmm, bg, isa, cfg, 1);
}

/// Calibrate `hmm.evparam` deterministically, optionally parallelizing random-sequence scoring
/// across `nthreads` workers (bit-exact with `nthreads = 1`).
pub fn calibrate_hmm_threads(hmm: &mut Hmm, bg: &Bg, isa: Isa, cfg: &CalibConfig, nthreads: usize) {
    let k_alph = hmm.alph.k();
    let lam = estimate_lambda(hmm, bg);
    let seed = if cfg.seed == 0 { 42 } else { cfg.seed };
    let mut rng = Randomness::new_fast(seed);

    let (em_l, ev_l, ef_l) = (cfg.em_l, cfg.ev_l, cfg.ef_l);

    let mode = Mode::MultiLocal;
    let mut bg_l = bg.clone();
    let gm = Profile::config_mode(hmm, &bg_l, em_l, mode);
    let mut msv = MsvProfile::new(&gm);
    msv.build_tables(isa_width(isa));

    // Pre-generate all 3 random sequence sets deterministically on main thread
    let (mdsq, moff) = gen_random_seqs(&mut rng, k_alph, &bg_l.f, cfg.em_n, em_l);
    let (vdsq, voff) = gen_random_seqs(&mut rng, k_alph, &bg_l.f, cfg.ev_n, ev_l);
    let (fdsq, foff) = gen_random_seqs(&mut rng, k_alph, &bg_l.f, cfg.ef_n, ef_l);

    let nt = nthreads.max(1).min(16);

    // 1. MSV Gumbel mu
    bg_l.set_length(em_l);
    let null_m = bg_l.null_one(em_l);
    let mut mscores = vec![0.0f64; cfg.em_n];
    if nt == 1 || cfg.em_n < 32 {
        for (idx, &o) in moff.iter().enumerate() {
            let sc = msv.score(isa, &mdsq[o..o + em_l + 2], em_l);
            mscores[idx] = (sc - null_m) as f64 / CONST_LOG2;
        }
    } else {
        let chunk = cfg.em_n.div_ceil(nt);
        std::thread::scope(|s| {
            for (ci, out_slice) in mscores.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let moff_r = &moff[start..start + out_slice.len()];
                let mdsq_r = &mdsq;
                let msv_r = &msv;
                s.spawn(move || {
                    hmmer_fp_init();
                    for (j, &o) in moff_r.iter().enumerate() {
                        let sc = msv_r.score(isa, &mdsq_r[o..o + em_l + 2], em_l);
                        out_slice[j] = (sc - null_m) as f64 / CONST_LOG2;
                    }
                });
            }
        });
    }
    let mmu = gumbel_fit_fixed_lambda(&mscores, lam);

    // 2. Viterbi Gumbel mu
    let vit = VitProfile::new(&gm);
    bg_l.set_length(ev_l);
    let null_v = bg_l.null_one(ev_l);
    let mut vraw = vec![0.0f32; cfg.ev_n];
    if nt == 1 || cfg.ev_n < 32 {
        let vtargets: Vec<Target> = voff.iter().map(|&o| Target { dsq: &vdsq[o..o + ev_l + 2], l: ev_l }).collect();
        let mut vws = VitWorkspace::default();
        vit_batch(&vit, isa, &vtargets, &mut vraw, &mut vws);
    } else {
        let chunk = cfg.ev_n.div_ceil(nt);
        std::thread::scope(|s| {
            for (ci, out_slice) in vraw.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let voff_r = &voff[start..start + out_slice.len()];
                let vdsq_r = &vdsq;
                let vit_r = &vit;
                s.spawn(move || {
                    hmmer_fp_init();
                    let targets: Vec<Target> = voff_r.iter().map(|&o| Target { dsq: &vdsq_r[o..o + ev_l + 2], l: ev_l }).collect();
                    let mut vws = VitWorkspace::default();
                    vit_batch(vit_r, isa, &targets, out_slice, &mut vws);
                });
            }
        });
    }
    let vscores: Vec<f64> = vraw.iter().map(|&sc| (sc - null_v) as f64 / CONST_LOG2).collect();
    let vmu = gumbel_fit_fixed_lambda(&vscores, lam);

    // 3. Forward exponential tail tau (2-way batched SIMD Forward!)
    let mut om = FbProfile::new(&gm);
    om.reconfig_length(ef_l);
    bg_l.set_length(ef_l);
    let null_f = bg_l.null_one(ef_l);
    let mut fscores = vec![0.0f64; cfg.ef_n];
    if nt == 1 || cfg.ef_n < 16 {
        let mut oxf0 = Omx::default();
        let mut oxf1 = Omx::default();
        let mut dpf2 = Vec::new();
        let mut om_l = om.clone();
        let mut i = 0;
        while i + 1 < cfg.ef_n {
            let (s0, s1) = forward_parser_pair(
                &fdsq[foff[i]..foff[i] + ef_l + 2], ef_l,
                &fdsq[foff[i + 1]..foff[i + 1] + ef_l + 2], ef_l,
                &mut om_l, &mut oxf0, &mut oxf1, &mut dpf2,
            );
            fscores[i] = (s0 - null_f) as f64 / CONST_LOG2;
            fscores[i + 1] = (s1 - null_f) as f64 / CONST_LOG2;
            i += 2;
        }
        if i < cfg.ef_n {
            om_l.reconfig_length(ef_l);
            let sc = forward(false, &fdsq[foff[i]..foff[i] + ef_l + 2], ef_l, &om_l, &mut oxf0);
            fscores[i] = (sc - null_f) as f64 / CONST_LOG2;
        }
    } else {
        let chunk = cfg.ef_n.div_ceil(nt);
        std::thread::scope(|s| {
            for (ci, out_slice) in fscores.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let foff_r = &foff[start..start + out_slice.len()];
                let fdsq_r = &fdsq;
                let om_r = &om;
                s.spawn(move || {
                    hmmer_fp_init();
                    let mut oxf0 = Omx::default();
                    let mut oxf1 = Omx::default();
                    let mut dpf2 = Vec::new();
                    let mut om_l = om_r.clone();
                    let mut j = 0;
                    while j + 1 < foff_r.len() {
                        let (s0, s1) = forward_parser_pair(
                            &fdsq_r[foff_r[j]..foff_r[j] + ef_l + 2], ef_l,
                            &fdsq_r[foff_r[j + 1]..foff_r[j + 1] + ef_l + 2], ef_l,
                            &mut om_l, &mut oxf0, &mut oxf1, &mut dpf2,
                        );
                        out_slice[j] = (s0 - null_f) as f64 / CONST_LOG2;
                        out_slice[j + 1] = (s1 - null_f) as f64 / CONST_LOG2;
                        j += 2;
                    }
                    if j < foff_r.len() {
                        om_l.reconfig_length(ef_l);
                        let sc = forward(false, &fdsq_r[foff_r[j]..foff_r[j] + ef_l + 2], ef_l, &om_l, &mut oxf0);
                        out_slice[j] = (sc - null_f) as f64 / CONST_LOG2;
                    }
                });
            }
        });
    }
    let ftau = exp_tail_fit_fixed_lambda(&fscores, cfg.ef_t, lam);

    hmm.evparam[MMU] = mmu as f32;
    hmm.evparam[MLAMBDA] = lam as f32;
    hmm.evparam[VMU] = vmu as f32;
    hmm.evparam[VLAMBDA] = lam as f32;
    hmm.evparam[FTAU] = ftau as f32;
    hmm.evparam[FLAMBDA] = lam as f32;
    hmm.has_stats = true;
}

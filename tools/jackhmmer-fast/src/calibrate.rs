//! Deterministic HMMER3 E-value calibration (STATS LOCAL MSV / VITERBI / FORWARD).
//!
//! Uses published Eddy (2008, PLoS Comput Biol 4(5):e1000069) calibration:
//!   - lambda = ln(2) + 1.44 / total_relative_entropy_bits (shared across MSV, Viterbi, Forward)
//!   - MMU: fixed-lambda Gumbel MLE over EmN i.i.d. random sequences of length EmL
//!   - VMU: fixed-lambda Gumbel MLE over EvN i.i.d. random sequences of length EvL
//!   - FTAU: fixed-lambda exponential tail fit over top Eft fraction of EfN random sequences of length EfL

use crate::alphabet::{K, SENTINEL};
use crate::bg::Bg;
use crate::easel::{Randomness, CONST_LOG2};
use crate::fwdback::{forward, FbProfile, Omx};
use crate::hmm::{Hmm, FLAMBDA, FTAU, MLAMBDA, MMU, VLAMBDA, VMU};
use crate::msv::{isa_width, MsvProfile};
use crate::profile::Profile;
use crate::simd::Isa;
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

/// Mean match-state relative entropy in bits against `bg.f`.
pub fn mean_match_relative_entropy_bits(hmm: &Hmm, bg: &Bg) -> f64 {
    let mut tot = 0.0f64;
    for k in 1..=hmm.m {
        for x in 0..K {
            let p = hmm.mat[k][x] as f64;
            if p > 0.0 {
                tot += p * (p / bg.f[x] as f64).log2();
            }
        }
    }
    if hmm.m > 0 { tot / hmm.m as f64 } else { 0.0 }
}

/// Eddy (2008) finite-model-length lambda estimate: ln(2) + 1.44 / (M * H_bits).
pub fn estimate_lambda(hmm: &Hmm, bg: &Bg) -> f64 {
    let tot_re_bits = mean_match_relative_entropy_bits(hmm, bg) * hmm.m as f64;
    if tot_re_bits > 0.5 {
        CONST_LOG2 + 1.44 / tot_re_bits
    } else {
        CONST_LOG2
    }
}

/// Generate `n` i.i.d. random digital sequences of length `len` from `bg.f`.
/// Returns contiguous buffer with sentinels `S r1..rL S ...` and offsets.
fn gen_random_seqs(rng: &mut Randomness, f: &[f32; K], n: usize, len: usize) -> (Vec<u8>, Vec<usize>) {
    let mut cdf = [0.0f64; K];
    let mut s = 0.0f64;
    for x in 0..K {
        s += f[x] as f64;
        cdf[x] = s;
    }
    for x in 0..K {
        cdf[x] /= s;
    }
    cdf[K - 1] = 1.0;

    let mut dsq = Vec::with_capacity(n * (len + 1) + 1);
    let mut off = Vec::with_capacity(n);
    dsq.push(SENTINEL);
    for _ in 0..n {
        off.push(dsq.len() - 1);
        for _ in 0..len {
            let r = rng.random();
            let mut x = 0usize;
            while x + 1 < K && r >= cdf[x] {
                x += 1;
            }
            dsq.push(x as u8);
        }
        dsq.push(SENTINEL);
    }
    (dsq, off)
}

/// Closed-form Gumbel MLE for location `mu` with known slope `lambda`:
///   mu = -(1/lambda) * ln( (1/N) * sum_i exp(-lambda * x_i) )
fn gumbel_fit_fixed_lambda(scores: &[f64], lambda: f64) -> f64 {
    assert!(!scores.is_empty());
    let mut max_arg = f64::NEG_INFINITY;
    for &x in scores {
        let a = -lambda * x;
        if a > max_arg {
            max_arg = a;
        }
    }
    let mut sum = 0.0f64;
    for &x in scores {
        sum += (-lambda * x - max_arg).exp();
    }
    let log_mean = max_arg + (sum / scores.len() as f64).ln();
    -log_mean / lambda
}

/// 2-parameter Gumbel MLE (mu_g, lam_g) for complete sample `xs`:
///   1/lam - mean(x) + (sum x_i exp(-lam x_i)) / (sum exp(-lam x_i)) = 0
///   mu = -(1/lam) * ln((1/N) * sum exp(-lam x_i))
fn gumbel_mle_2p(xs: &[f64]) -> (f64, f64) {
    assert!(!xs.is_empty());
    let n = xs.len() as f64;
    let mean: f64 = xs.iter().sum::<f64>() / n;
    let eval = |lam: f64| -> f64 {
        let mut mx = f64::NEG_INFINITY;
        for &x in xs {
            let a = -lam * x;
            if a > mx {
                mx = a;
            }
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
    while eval(lo) <= 0.0 && lo > 1e-9 {
        lo *= 0.1;
    }
    while eval(hi) >= 0.0 && hi < 1e6 {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if eval(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lam = 0.5 * (lo + hi);
    let mut mx = f64::NEG_INFINITY;
    for &x in xs {
        let a = -lam * x;
        if a > mx {
            mx = a;
        }
    }
    let s0: f64 = xs.iter().map(|&x| (-lam * x - mx).exp()).sum();
    let mu = -(mx + (s0 / n).ln()) / lam;
    (mu, lam)
}

/// Eddy (2008) Forward exponential tail tau fit:
/// Fit 2-parameter Gumbel (mu_g, lam_g) to all EfN Forward bitscores, compute the (1 - tail_mass)
/// quantile x_c = mu_g - ln(-ln(1 - tail_mass)) / lam_g, and anchor the exponential tail of
/// slope `lambda` at (x_c, tail_mass): tau = x_c + ln(tail_mass) / lambda.
fn exp_tail_fit_fixed_lambda(scores: &mut [f64], tail_mass: f64, lambda: f64) -> f64 {
    let (mu_g, lam_g) = gumbel_mle_2p(scores);
    let xc = mu_g - (-((1.0 - tail_mass).ln())).ln() / lam_g;
    xc + tail_mass.ln() / lambda
}

/// Calibrate `hmm.evparam` (MMU, MLAMBDA, VMU, VLAMBDA, FTAU, FLAMBDA) deterministically.
pub fn calibrate_hmm(hmm: &mut Hmm, bg: &Bg, isa: Isa, cfg: &CalibConfig) {
    let lam = estimate_lambda(hmm, bg);
    let seed = if cfg.seed == 0 { 42 } else { cfg.seed };
    let mut rng = Randomness::new_fast(seed);

    let mut bg_l = bg.clone();
    let gm = Profile::config(hmm, &bg_l, cfg.em_l);
    let mut msv = MsvProfile::new(&gm);
    msv.build_tables(isa_width(isa));

    // 1. MSV Gumbel mu
    bg_l.set_length(cfg.em_l);
    let null_m = bg_l.null_one(cfg.em_l);
    let (mdsq, moff) = gen_random_seqs(&mut rng, &bg_l.f, cfg.em_n, cfg.em_l);
    let mut mscores = Vec::with_capacity(cfg.em_n);
    for &o in &moff {
        let sc = msv.score(isa, &mdsq[o..o + cfg.em_l + 2], cfg.em_l);
        mscores.push((sc - null_m) as f64 / CONST_LOG2);
    }
    let mmu = gumbel_fit_fixed_lambda(&mscores, lam);

    // 2. Viterbi Gumbel mu
    let vit = VitProfile::new(&gm);
    bg_l.set_length(cfg.ev_l);
    let null_v = bg_l.null_one(cfg.ev_l);
    let (vdsq, voff) = gen_random_seqs(&mut rng, &bg_l.f, cfg.ev_n, cfg.ev_l);
    let vtargets: Vec<Target> = voff
        .iter()
        .map(|&o| Target { dsq: &vdsq[o..o + cfg.ev_l + 2], l: cfg.ev_l })
        .collect();
    let mut vraw = vec![0.0f32; cfg.ev_n];
    let mut vws = VitWorkspace::default();
    vit_batch(&vit, isa, &vtargets, &mut vraw, &mut vws);
    let vscores: Vec<f64> = vraw.iter().map(|&sc| (sc - null_v) as f64 / CONST_LOG2).collect();
    let vmu = gumbel_fit_fixed_lambda(&vscores, lam);

    // 3. Forward exponential tail tau
    let mut om = FbProfile::new(&gm);
    om.reconfig_length(cfg.ef_l);
    bg_l.set_length(cfg.ef_l);
    let null_f = bg_l.null_one(cfg.ef_l);
    let (fdsq, foff) = gen_random_seqs(&mut rng, &bg_l.f, cfg.ef_n, cfg.ef_l);
    let mut oxf = Omx::default();
    let mut fscores = Vec::with_capacity(cfg.ef_n);
    for &o in &foff {
        let sc = forward(false, &fdsq[o..o + cfg.ef_l + 2], cfg.ef_l, &om, &mut oxf);
        fscores.push((sc - null_f) as f64 / CONST_LOG2);
    }
    let ftau = exp_tail_fit_fixed_lambda(&mut fscores, cfg.ef_t, lam);

    hmm.evparam[MMU] = mmu as f32;
    hmm.evparam[MLAMBDA] = lam as f32;
    hmm.evparam[VMU] = vmu as f32;
    hmm.evparam[VLAMBDA] = lam as f32;
    hmm.evparam[FTAU] = ftau as f32;
    hmm.evparam[FLAMBDA] = lam as f32;
    hmm.has_stats = true;
}

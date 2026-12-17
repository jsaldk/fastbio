//! Exact Nocedal-Okazaki L-BFGS + More-Thuente safeguarded line search matching
//! upstream `PLMC/src/lib/lbfgs.c` and `src/inference.c`.
//!
//! Operates through `LbfgsBackend` so the exact same optimizer drives both
//! multithreaded SIMD CPU and GPU-resident CUDA (with zero PCIe vector copies).

use crate::msa::pair_idx;
use anyhow::Result;
use std::time::Instant;

pub const SLOT_X: usize = 0;
pub const SLOT_XP: usize = 1;
pub const SLOT_G: usize = 2;
pub const SLOT_GP: usize = 3;
pub const SLOT_D: usize = 4;
pub const SLOT_S0: usize = 5;  // 5..11
pub const SLOT_Y0: usize = 11; // 11..17
pub const NUM_SLOTS: usize = 17;

pub const LBFGS_M: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbfgsStatus {
    Convergence,
    AlreadyMinimized,
    MaxIterations,
    MaxLineSearch,
    RoundingError,
    MinimumStep,
    MaximumStep,
    WidthTooSmall,
    IncreaseGradient,
    InvalidParameters,
    OutOfInterval,
    IncorrectTminmax,
    LogicError,
}

impl LbfgsStatus {
    pub fn as_plmc_str(self) -> &'static str {
        match self {
            LbfgsStatus::Convergence => "Minimization success",
            LbfgsStatus::AlreadyMinimized => "No detected error",
            LbfgsStatus::MaxIterations => "MAXIMUMITERATION",
            LbfgsStatus::MaxLineSearch => "MAXIMUMLINESEARCH",
            LbfgsStatus::RoundingError => "ROUNDING_ERROR",
            LbfgsStatus::MinimumStep => "MINIMUMSTEP",
            LbfgsStatus::MaximumStep => "MAXILBFGSERR_MUMSTEP",
            LbfgsStatus::WidthTooSmall => "WIDTHTOOSMALL",
            LbfgsStatus::IncreaseGradient => "INCREASEGRADIENT",
            LbfgsStatus::InvalidParameters => "INVALIDPARAMETERS",
            LbfgsStatus::OutOfInterval => "OUTOFINTERVAL",
            LbfgsStatus::IncorrectTminmax => "INCORRECT_TMINMAX",
            LbfgsStatus::LogicError => "LOGICERROR",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LbfgsParams {
    pub m: usize,
    pub epsilon: f64,
    pub max_iterations: usize, // 0 = unbounded
    pub max_linesearch: usize,
    pub min_step: f64,
    pub max_step: f64,
    pub ftol: f64,
    pub gtol: f64,
    pub xtol: f64,
    pub quiet: bool,
}

impl Default for LbfgsParams {
    fn default() -> Self {
        Self {
            m: LBFGS_M,
            epsilon: 1e-3, // PLMC overrides liblbfgs default 1e-5 to 1e-3
            max_iterations: 0,
            max_linesearch: 40,
            min_step: 1e-20,
            max_step: 1e20,
            ftol: 1e-4,
            gtol: 0.9,
            xtol: 1e-16,
            quiet: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LbfgsSummary {
    pub status: LbfgsStatus,
    pub iterations: usize,
    pub evaluations: usize,
    pub fx: f64,
    pub neg_log_lk: f64,
    pub h_norm: f64,
    pub e_norm: f64,
    pub cond: f64,
}

/// Backend trait implemented by both `CpuBackend` and `CudaBackend`.
pub trait LbfgsBackend {
    fn eval_obj_grad(&mut self, x_slot: usize, g_slot: usize) -> Result<(f64, f64)>;
    fn vec_copy(&mut self, dst: usize, src: usize) -> Result<()>;
    fn vec_ncopy(&mut self, dst: usize, src: usize) -> Result<()>;
    fn vec_scale(&mut self, slot: usize, alpha: f64) -> Result<()>;
    fn vec_axpy(&mut self, y: usize, x: usize, alpha: f64) -> Result<()>;
    fn vec_copy_axpy(&mut self, dst: usize, xp: usize, d: usize, step: f64) -> Result<()>;
    fn vec_dot(&mut self, a: usize, b: usize) -> Result<f64>;
    fn vec_diff_dots(
        &mut self,
        s: usize,
        x: usize,
        xp: usize,
        y: usize,
        g: usize,
        gp: usize,
    ) -> Result<(f64, f64)>;
    fn h_e_norms(&mut self, x: usize, g: usize) -> Result<(f64, f64, f64, f64)>;
}

#[inline]
fn fsigndiff(x: f64, y: f64) -> bool {
    x * (y / y.abs()) < 0.0
}

#[inline]
fn cubic_minimizer(u: f64, fu: f64, du: f64, v: f64, fv: f64, dv: f64) -> f64 {
    let d = v - u;
    let theta = (fu - fv) * 3.0 / d + du + dv;
    let p = theta.abs();
    let q = du.abs();
    let r = dv.abs();
    let s = p.max(q).max(r);
    let a = theta / s;
    let mut gamma = s * (a * a - (du / s) * (dv / s)).sqrt();
    if v < u {
        gamma = -gamma;
    }
    let p2 = gamma - du + theta;
    let q2 = gamma - du + gamma + dv;
    let r2 = p2 / q2;
    u + r2 * d
}

#[inline]
fn cubic_minimizer2(
    u: f64,
    fu: f64,
    du: f64,
    v: f64,
    fv: f64,
    dv: f64,
    xmin: f64,
    xmax: f64,
) -> f64 {
    let d = v - u;
    let theta = (fu - fv) * 3.0 / d + du + dv;
    let p = theta.abs();
    let q = du.abs();
    let r = dv.abs();
    let s = p.max(q).max(r);
    let a = theta / s;
    let mut gamma = s * (a * a - (du / s) * (dv / s)).max(0.0).sqrt();
    if u < v {
        gamma = -gamma;
    }
    let p2 = gamma - dv + theta;
    let q2 = gamma - dv + gamma + du;
    let r2 = p2 / q2;
    if r2 < 0.0 && gamma != 0.0 {
        v - r2 * d
    } else if a < 0.0 {
        xmax
    } else {
        xmin
    }
}

#[inline]
fn quad_minimizer(u: f64, fu: f64, du: f64, v: f64, fv: f64) -> f64 {
    let a = v - u;
    u + du / ((fu - fv) / a + du) / 2.0 * a
}

#[inline]
fn quad_minimizer2(u: f64, du: f64, v: f64, dv: f64) -> f64 {
    let a = u - v;
    v + dv / (dv - du) * a
}

#[allow(clippy::too_many_arguments)]
fn update_trial_interval(
    x: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    y: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    t: &mut f64,
    ft: f64,
    dt: f64,
    tmin: f64,
    tmax: f64,
    brackt: &mut bool,
) -> Option<LbfgsStatus> {
    let dsign = fsigndiff(dt, *dx);

    if *brackt {
        if *t <= x.min(*y) || x.max(*y) <= *t {
            return Some(LbfgsStatus::OutOfInterval);
        }
        if 0.0 <= *dx * (*t - *x) {
            return Some(LbfgsStatus::IncreaseGradient);
        }
        if tmax < tmin {
            return Some(LbfgsStatus::IncorrectTminmax);
        }
    }

    let bound: bool;
    let mut newt: f64;

    if *fx < ft {
        *brackt = true;
        bound = true;
        let mc = cubic_minimizer(*x, *fx, *dx, *t, ft, dt);
        let mq = quad_minimizer(*x, *fx, *dx, *t, ft);
        if (mc - *x).abs() < (mq - *x).abs() {
            newt = mc;
        } else {
            newt = mc + 0.5 * (mq - mc);
        }
    } else if dsign {
        *brackt = true;
        bound = false;
        let mc = cubic_minimizer(*x, *fx, *dx, *t, ft, dt);
        let mq = quad_minimizer2(*x, *dx, *t, dt);
        if (mc - *t).abs() > (mq - *t).abs() {
            newt = mc;
        } else {
            newt = mq;
        }
    } else if dt.abs() < dx.abs() {
        bound = true;
        let mc = cubic_minimizer2(*x, *fx, *dx, *t, ft, dt, tmin, tmax);
        let mq = quad_minimizer2(*x, *dx, *t, dt);
        if *brackt {
            if (*t - mc).abs() < (*t - mq).abs() {
                newt = mc;
            } else {
                newt = mq;
            }
        } else if (*t - mc).abs() > (*t - mq).abs() {
            newt = mc;
        } else {
            newt = mq;
        }
    } else {
        bound = false;
        if *brackt {
            newt = cubic_minimizer(*t, ft, dt, *y, *fy, *dy);
        } else if *x < *t {
            newt = tmax;
        } else {
            newt = tmin;
        }
    }

    if *fx < ft {
        *y = *t;
        *fy = ft;
        *dy = dt;
    } else {
        if dsign {
            *y = *x;
            *fy = *fx;
            *dy = *dx;
        }
        *x = *t;
        *fx = ft;
        *dx = dt;
    }

    if tmax < newt {
        newt = tmax;
    }
    if newt < tmin {
        newt = tmin;
    }

    if *brackt && bound {
        let mq = *x + 0.66 * (*y - *x);
        if *x < *y {
            if mq < newt {
                newt = mq;
            }
        } else if newt < mq {
            newt = mq;
        }
    }

    *t = newt;
    None
}

enum LineSearchResult {
    Ok(usize),
    Err(LbfgsStatus),
}

fn line_search_morethuente<B: LbfgsBackend>(
    backend: &mut B,
    f: &mut f64,
    neg_log_lk: &mut f64,
    stp: &mut f64,
    param: &LbfgsParams,
    eval_counter: &mut usize,
) -> Result<LineSearchResult> {
    if *stp <= 0.0 {
        return Ok(LineSearchResult::Err(LbfgsStatus::InvalidParameters));
    }

    let dginit = backend.vec_dot(SLOT_G, SLOT_D)?;
    if dginit > 0.0 {
        return Ok(LineSearchResult::Err(LbfgsStatus::IncreaseGradient));
    }

    let mut count = 0usize;
    let mut brackt = false;
    let mut stage1 = true;
    let mut uinfo: Option<LbfgsStatus> = None;

    let finit = *f;
    let dgtest = param.ftol * dginit;
    let mut width = param.max_step - param.min_step;
    let mut prev_width = 2.0 * width;

    let mut stx: f64 = 0.0;
    let mut sty: f64 = 0.0;
    let mut fx = finit;
    let mut fy = finit;
    let mut dgx = dginit;
    let mut dgy = dginit;

    loop {
        let (stmin, stmax) = if brackt {
            (stx.min(sty), stx.max(sty))
        } else {
            (stx, *stp + 4.0 * (*stp - stx))
        };

        if *stp < param.min_step {
            *stp = param.min_step;
        }
        if param.max_step < *stp {
            *stp = param.max_step;
        }

        if (brackt
            && ((*stp <= stmin || stmax <= *stp)
                || param.max_linesearch <= count + 1
                || uinfo.is_some()))
            || (brackt && (stmax - stmin <= param.xtol * stmax))
        {
            *stp = stx;
        }

        backend.vec_copy_axpy(SLOT_X, SLOT_XP, SLOT_D, *stp)?;
        let (f_new, nll_new) = backend.eval_obj_grad(SLOT_X, SLOT_G)?;
        *f = f_new;
        *neg_log_lk = nll_new;
        *eval_counter += 1;

        let dg = backend.vec_dot(SLOT_G, SLOT_D)?;
        let ftest1 = finit + *stp * dgtest;
        count += 1;

        if brackt && ((*stp <= stmin || stmax <= *stp) || uinfo.is_some()) {
            return Ok(LineSearchResult::Err(LbfgsStatus::RoundingError));
        }
        if *stp == param.max_step && *f <= ftest1 && dg <= dgtest {
            return Ok(LineSearchResult::Err(LbfgsStatus::MaximumStep));
        }
        if *stp == param.min_step && (ftest1 < *f || dgtest <= dg) {
            return Ok(LineSearchResult::Err(LbfgsStatus::MinimumStep));
        }
        if brackt && (stmax - stmin) <= param.xtol * stmax {
            return Ok(LineSearchResult::Err(LbfgsStatus::WidthTooSmall));
        }
        if param.max_linesearch <= count {
            return Ok(LineSearchResult::Err(LbfgsStatus::MaxLineSearch));
        }
        if *f <= ftest1 && dg.abs() <= param.gtol * (-dginit) {
            return Ok(LineSearchResult::Ok(count));
        }

        if stage1 && *f <= ftest1 && param.ftol.min(param.gtol) * dginit <= dg {
            stage1 = false;
        }

        if stage1 && ftest1 < *f && *f <= fx {
            let fm = *f - *stp * dgtest;
            let mut fxm = fx - stx * dgtest;
            let mut fym = fy - sty * dgtest;
            let dgm = dg - dgtest;
            let mut dgxm = dgx - dgtest;
            let mut dgym = dgy - dgtest;

            uinfo = update_trial_interval(
                &mut stx,
                &mut fxm,
                &mut dgxm,
                &mut sty,
                &mut fym,
                &mut dgym,
                stp,
                fm,
                dgm,
                stmin,
                stmax,
                &mut brackt,
            );

            fx = fxm + stx * dgtest;
            fy = fym + sty * dgtest;
            dgx = dgxm + dgtest;
            dgy = dgym + dgtest;
        } else {
            uinfo = update_trial_interval(
                &mut stx,
                &mut fx,
                &mut dgx,
                &mut sty,
                &mut fy,
                &mut dgy,
                stp,
                *f,
                dg,
                stmin,
                stmax,
                &mut brackt,
            );
        }

        if brackt {
            if 0.66 * prev_width <= (sty - stx).abs() {
                *stp = stx + 0.5 * (sty - stx);
            }
            prev_width = width;
            width = (sty - stx).abs();
        }
    }
}

/// Run L-BFGS optimization starting from `SLOT_X` already populated on `backend`.
pub fn run_lbfgs<B: LbfgsBackend>(
    backend: &mut B,
    param: &LbfgsParams,
    timer_start: Instant,
) -> Result<LbfgsSummary> {
    let m = param.m;
    let mut lm_alpha = vec![0.0f64; m];
    let mut lm_ys = vec![0.0f64; m];
    let mut evals = 0usize;

    let (mut fx, mut neg_log_lk) = backend.eval_obj_grad(SLOT_X, SLOT_G)?;
    evals += 1;

    backend.vec_ncopy(SLOT_D, SLOT_G)?;

    let (mut h_norm, mut e_norm, mut xnorm, mut gnorm) = backend.h_e_norms(SLOT_X, SLOT_G)?;
    let xnorm_clamped = xnorm.max(1.0);
    if gnorm / xnorm_clamped <= param.epsilon {
        return Ok(LbfgsSummary {
            status: LbfgsStatus::AlreadyMinimized,
            iterations: 0,
            evaluations: evals,
            fx,
            neg_log_lk,
            h_norm,
            e_norm,
            cond: gnorm / xnorm_clamped,
        });
    }

    let mut step = 1.0 / gnorm;
    let mut k = 1usize;
    let mut end = 0usize;

    let status = loop {
        backend.vec_copy(SLOT_XP, SLOT_X)?;
        backend.vec_copy(SLOT_GP, SLOT_G)?;

        match line_search_morethuente(backend, &mut fx, &mut neg_log_lk, &mut step, param, &mut evals)? {
            LineSearchResult::Ok(_ls) => {}
            LineSearchResult::Err(err_status) => {
                backend.vec_copy(SLOT_X, SLOT_XP)?;
                backend.vec_copy(SLOT_G, SLOT_GP)?;
                break err_status;
            }
        }

        let norms = backend.h_e_norms(SLOT_X, SLOT_G)?;
        h_norm = norms.0;
        e_norm = norms.1;
        xnorm = norms.2;
        gnorm = norms.3;

        if !param.quiet {
            if k == 1 {
                eprintln!("iter\ttime\tcond\tfx\t-loglk\t||h||\t||e||");
            }
            let elapsed = timer_start.elapsed().as_secs_f64();
            let cond_disp = if xnorm > 0.0 { gnorm / xnorm } else { gnorm };
            eprintln!(
                "{}\t{:.1}\t{:.2}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
                k, elapsed, cond_disp, fx, neg_log_lk, h_norm, e_norm
            );
        }

        let xnorm_c = xnorm.max(1.0);
        if gnorm / xnorm_c <= param.epsilon {
            break LbfgsStatus::Convergence;
        }
        if param.max_iterations != 0 && param.max_iterations < k + 1 {
            break LbfgsStatus::MaxIterations;
        }

        let (ys, yy) = backend.vec_diff_dots(
            SLOT_S0 + end,
            SLOT_X,
            SLOT_XP,
            SLOT_Y0 + end,
            SLOT_G,
            SLOT_GP,
        )?;
        lm_ys[end] = ys;

        let bound = m.min(k);
        k += 1;
        end = (end + 1) % m;

        backend.vec_ncopy(SLOT_D, SLOT_G)?;

        let mut j = end;
        for _ in 0..bound {
            j = (j + m - 1) % m;
            let dot_sd = backend.vec_dot(SLOT_S0 + j, SLOT_D)?;
            let alpha = dot_sd / lm_ys[j];
            lm_alpha[j] = alpha;
            backend.vec_axpy(SLOT_D, SLOT_Y0 + j, -alpha)?;
        }

        backend.vec_scale(SLOT_D, ys / yy)?;

        for _ in 0..bound {
            let dot_yd = backend.vec_dot(SLOT_Y0 + j, SLOT_D)?;
            let beta = dot_yd / lm_ys[j];
            backend.vec_axpy(SLOT_D, SLOT_S0 + j, lm_alpha[j] - beta)?;
            j = (j + 1) % m;
        }

        step = 1.0;
    };

    if !param.quiet {
        eprintln!("Gradient optimization: {}", status.as_plmc_str());
    }

    let cond = if xnorm > 0.0 { gnorm / xnorm } else { gnorm };
    Ok(LbfgsSummary {
        status,
        iterations: k,
        evaluations: evals,
        fx,
        neg_log_lk,
        h_norm,
        e_norm,
        cond,
    })
}

/// Exact PLMC `ZeroAPCPriors` (`-ee` / `--estimatele`) hyperparameter update.
pub fn compute_zero_apc_priors(
    n_sites: usize,
    n_codes: usize,
    x: &[f64],
    lambda_e: &mut [f64],
    quiet: bool,
) {
    const LAMBDA_J_MIN: f64 = 1e-2;
    const LAMBDA_J_MAX: f64 = 1e4;

    let l = n_sites;
    let q = n_codes;
    let qq = (q * q) as f64;
    let n_pairs = l * (l - 1) / 2;

    for p in 0..n_pairs {
        let base = l * q + p * q * q;
        let mean: f64 = x[base..base + q * q].iter().sum::<f64>() / qq;
        let ssq: f64 = x[base..base + q * q]
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum();
        lambda_e[p] = ssq / qq;
    }

    let n_pairs_f = n_pairs as f64;
    let denom_pos = (l - 1) as f64;
    let mut v_avg = 0.0f64;
    let mut v_pos_avg = vec![0.0f64; l];
    for i in 0..(l - 1) {
        for j in (i + 1)..l {
            let v = lambda_e[pair_idx(i, j, l)];
            v_pos_avg[i] += v / denom_pos;
            v_pos_avg[j] += v / denom_pos;
            v_avg += v / n_pairs_f;
        }
    }

    for i in 0..(l - 1) {
        for j in (i + 1)..l {
            let p = pair_idx(i, j, l);
            lambda_e[p] -= v_pos_avg[i] * v_pos_avg[j] / v_avg;
        }
    }

    let mut pcount = 0.0f64;
    let mut psum = 0.0f64;
    let mut inbounds = 0.0f64;
    let mut min_l = LAMBDA_J_MAX;
    let mut max_l = LAMBDA_J_MIN;

    for lam in lambda_e.iter_mut() {
        if *lam > 0.0 {
            *lam = 1.0 / (2.0 * *lam);
            psum += *lam;
            pcount += 1.0;
        } else {
            *lam = LAMBDA_J_MAX + 1.0;
        }
        if *lam >= LAMBDA_J_MIN && *lam <= LAMBDA_J_MAX {
            inbounds += 1.0 / n_pairs_f;
        }
        if *lam < 0.0 || !lam.is_finite() {
            *lam = LAMBDA_J_MAX;
        }
        if *lam < LAMBDA_J_MIN {
            *lam = LAMBDA_J_MIN;
        }
        if *lam > LAMBDA_J_MAX {
            *lam = LAMBDA_J_MAX;
        }
        if *lam > max_l {
            max_l = *lam;
        }
        if *lam < min_l {
            min_l = *lam;
        }
    }

    if !quiet {
        eprintln!(
            "Raw coupling hyperparameter statistics:\n\tMean positive lambda: {:.6}\n\tPercent of ij's positive: {:.6}\n\tPercent in bounds ({:.6} < L < {:.6}): {:.6}",
            psum / pcount,
            pcount / n_pairs_f,
            min_l,
            max_l,
            inbounds
        );
    }
}

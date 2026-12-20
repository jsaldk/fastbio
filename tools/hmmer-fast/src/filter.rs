//! Filter stages of p7_Pipeline() (MSV/SSV -> bias -> Viterbi), batched per model x chunk.

use crate::bg::Bg;
use crate::easel::gumbel_surv;
use crate::model::ModelCtx;
use crate::pipeline::PliConfig;
use crate::simd::Isa;
use crate::types::PipelineStats;
use crate::vit::{vit_batch, Target, VitWorkspace};

pub const MAX_TARGET_LEN: usize = 100_000;

#[derive(Clone, Copy, Debug)]
pub struct Survivor {
    /// index into the caller's target list
    pub t: usize,
    pub nullsc: f32,
    pub filtersc: f32,
}

#[derive(Default)]
pub struct FilterWorkspace {
    pub vit: VitWorkspace,
    /// per target of the last call: 0 = failed MSV, 1 = passed MSV, 2 = passed bias, 3 = passed Viterbi
    pub level: Vec<u8>,
    vt: Vec<Target<'static>>,
    vidx: Vec<(usize, f32, f32)>,
    vout: Vec<f32>,
}

#[inline]
pub fn bits(sc: f32, null: f32) -> f32 {
    // C: seq_score (float) = (sc - null) / eslCONST_LOG2 (double)
    ((sc - null) as f64 / std::f64::consts::LN_2) as f32
}

/// Run MSV, bias and Viterbi filters for one model over `targets` (dsq 1-indexed, len L).
/// `bg` must have `set_filter(M, compo)` applied for this model. Survivors (passed the
/// Viterbi stage) are appended to `out`. Updates nseqs/nres/n_past_* counters.
pub fn run_filters<'a>(
    ctx: &ModelCtx,
    bg: &mut Bg,
    cfg: &PliConfig,
    isa: Isa,
    targets: &[Target<'a>],
    gpu_xe: Option<&[crate::msv::Xe]>,
    stats: &mut PipelineStats,
    ws: &mut FilterWorkspace,
    out: &mut Vec<Survivor>,
) {
    let mmu = ctx.gm.evparam[crate::hmm::MMU] as f64;
    let mlambda = ctx.gm.evparam[crate::hmm::MLAMBDA] as f64;
    let vmu = ctx.gm.evparam[crate::hmm::VMU] as f64;
    let vlambda = ctx.gm.evparam[crate::hmm::VLAMBDA] as f64;
    ws.vidx.clear();
    // SAFETY: the 'static lifetime never escapes this call; vt is cleared before return.
    let vt: &mut Vec<Target<'a>> = unsafe { std::mem::transmute(&mut ws.vt) };
    vt.clear();
    ws.level.clear();
    ws.level.resize(targets.len(), 0);
    let t_loop = crate::prof::start();
    let mut bias_ns = 0u64;
    for (t, tg) in targets.iter().enumerate() {
        let l = tg.l;
        stats.nseqs += 1;
        stats.nres += l as u64;
        if l == 0 {
            continue;
        }
        if l > MAX_TARGET_LEN {
            panic!("Target sequence length > 100K, over comparison pipeline limit.\n(Did you mean to use nhmmer/nhmmscan?)");
        }
        bg.set_length(l);
        let nullsc = bg.null_one(l);
        let usc = match gpu_xe {
            Some(xe) => ctx.msv.score_from_xe(isa, xe[t], tg.dsq, l),
            None => ctx.msv.score(isa, tg.dsq, l),
        };
        let mut p = gumbel_surv(bits(usc, nullsc) as f64, mmu, mlambda);
        if p > cfg.f1 {
            continue;
        }
        stats.n_past_msv += 1;
        ws.level[t] = 1;
        let filtersc = if cfg.do_biasfilter {
            let tb = crate::prof::start();
            let fs = bg.filter_score(tg.dsq, l);
            if let Some(tb) = tb {
                bias_ns += tb.elapsed().as_nanos() as u64;
            }
            p = gumbel_surv(bits(usc, fs) as f64, mmu, mlambda);
            if p > cfg.f1 {
                continue;
            }
            fs
        } else {
            nullsc
        };
        stats.n_past_bias += 1;
        ws.level[t] = 2;
        if p > cfg.f2 {
            vt.push(*tg);
            ws.vidx.push((t, nullsc, filtersc));
        } else {
            stats.n_past_vit += 1;
            ws.level[t] = 3;
            out.push(Survivor { t, nullsc, filtersc });
        }
    }
    if let Some(t) = t_loop {
        let tot = t.elapsed().as_nanos() as u64;
        crate::prof::add_ns(crate::prof::SSV, tot.saturating_sub(bias_ns), targets.len() as u64);
        crate::prof::add_ns(crate::prof::BIAS, bias_ns, 0);
    }
    if !vt.is_empty() {
        let tv = crate::prof::start();
        ws.vout.clear();
        ws.vout.resize(vt.len(), 0.0);
        vit_batch(&ctx.vit, isa, vt, &mut ws.vout, &mut ws.vit);
        crate::prof::add(crate::prof::VIT, tv, vt.len() as u64);
        for (j, &(t, nullsc, filtersc)) in ws.vidx.iter().enumerate() {
            let p = gumbel_surv(bits(ws.vout[j], filtersc) as f64, vmu, vlambda);
            if p > cfg.f2 {
                continue;
            }
            stats.n_past_vit += 1;
            ws.level[t] = 3;
            out.push(Survivor { t, nullsc, filtersc });
        }
    }
    vt.clear();
    // keep survivors in input order (HMMER processes targets sequentially)
    out.sort_by_key(|s| s.t);
}

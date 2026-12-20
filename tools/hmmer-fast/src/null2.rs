//! Ad hoc "null2" biased-composition model (port of impl_sse/null2.c).

use crate::alphabet::{DEGEN, K, KP};
use crate::fwdback::{fmul, FbProfile, Omx, F4, NXCELLS, SI, SM, XC_, XJ_, XN_};
use crate::trace::{Trace, T_C, T_J, T_N};

/// esl_abc_FAvgScVec(): degenerate codes get the unweighted mean of their residues' values.
fn favg_sc_vec(sc: &mut [f32; KP]) {
    for x in (K + 1)..=(KP - 3) {
        let mut result = 0.0f32;
        for i in 0..K {
            if DEGEN.degen[x][i] {
                result += sc[i];
            }
        }
        result /= DEGEN.ndegen[x] as f32;
        sc[x] = result;
    }
}

/// Shared tail: normalise row-0 counts by Ld, then null2[x] = sum_k f(k) e_k(x) + f(NCJ).
///
/// `by_trace`: the I slots are all zero and most M slots are zero (one domain's states), so only
/// the q with a nonzero M lane are summed: the skipped terms are +0.0 products and +0.0 I values,
/// and adding +0.0 to a non-negative running sum (never -0.0) leaves it bit-identical.
fn null2_from_row0(om: &FbProfile, w: &mut Omx, ld: usize, null2: &mut [f32; KP], by_trace: bool) {
    let qn = om.q;
    let norm = (1.0f64 / (ld as f32) as f64) as f32;
    let sv = F4::splat(norm);
    for q in 0..qn {
        w.dpf[q * 3 + SM] = w.dpf[q * 3 + SM].mul(sv);
        w.dpf[q * 3 + SI] = w.dpf[q * 3 + SI].mul(sv);
    }
    w.xmx[XN_] = fmul(w.xmx[XN_], norm);
    w.xmx[XC_] = fmul(w.xmx[XC_], norm);
    w.xmx[XJ_] = fmul(w.xmx[XJ_], norm);
    let xfactor = (w.xmx[XN_] + w.xmx[XC_]) + w.xmx[XJ_];
    // Four residues at a time: each residue's sum is the same sequence of operations as one
    // at a time; interleaving independent chains only hides the add latency.
    const _: () = assert!(K % 4 == 0);
    if by_trace {
        let mut sv = [F4::ZERO; K];
        for q in 0..qn {
            let m = w.dpf[q * 3 + SM];
            if m.0 == [0.0; 4] {
                continue;
            }
            for (x, acc) in sv.iter_mut().enumerate() {
                *acc = acc.add(m.mul(om.rfv[x * qn + q]));
            }
        }
        for (x, acc) in sv.iter().enumerate() {
            null2[x] = acc.hsum() + xfactor;
        }
        favg_sc_vec(null2);
        null2[K] = 1.0;
        null2[KP - 2] = 1.0;
        null2[KP - 1] = 1.0;
        return;
    }
    for x0 in (0..K).step_by(4) {
        let mut sv = [F4::ZERO; 4];
        for q in 0..qn {
            let m = w.dpf[q * 3 + SM];
            let i = w.dpf[q * 3 + SI];
            for (u, acc) in sv.iter_mut().enumerate() {
                *acc = acc.add(m.mul(om.rfv[(x0 + u) * qn + q]));
                *acc = acc.add(i);
            }
        }
        for (u, acc) in sv.iter().enumerate() {
            null2[x0 + u] = acc.hsum() + xfactor;
        }
    }
    favg_sc_vec(null2);
    null2[K] = 1.0;
    null2[KP - 2] = 1.0;
    null2[KP - 1] = 1.0;
}

/// p7_Null2_ByExpectation(): `pp` is a full posterior-decoding matrix; its row 0 is clobbered.
pub fn null2_by_expectation(om: &FbProfile, pp: &mut Omx, null2: &mut [f32; KP]) {
    let qn = om.q;
    let ld = pp.l;
    let stride = 3 * qn;
    {
        let (row0, rest) = pp.dpf.split_at_mut(stride);
        row0.copy_from_slice(&rest[..stride]);
    }
    pp.xmx[XN_] = pp.xmx[NXCELLS + XN_];
    pp.xmx[XC_] = pp.xmx[NXCELLS + XC_];
    pp.xmx[XJ_] = pp.xmx[NXCELLS + XJ_];
    for i in 2..=ld {
        let r = i * stride;
        for q in 0..qn {
            pp.dpf[q * 3 + SM] = pp.dpf[r + q * 3 + SM].add(pp.dpf[q * 3 + SM]);
            pp.dpf[q * 3 + SI] = pp.dpf[r + q * 3 + SI].add(pp.dpf[q * 3 + SI]);
        }
        pp.xmx[XN_] += pp.xmx[i * NXCELLS + XN_];
        pp.xmx[XC_] += pp.xmx[i * NXCELLS + XC_];
        pp.xmx[XJ_] += pp.xmx[i * NXCELLS + XJ_];
    }
    null2_from_row0(om, pp, ld, null2, false);
}

/// p7_Null2_ByTrace(): state usage counted from trace elements zstart..=zend; uses row 0 of `wrk`.
pub fn null2_by_trace(om: &FbProfile, tr: &Trace, zstart: usize, zend: usize, wrk: &mut Omx, null2: &mut [f32; KP]) {
    let qn = om.q;
    wrk.grow_to(om.m, 1, 0);
    for q in 0..qn {
        wrk.dpf[q * 3 + SM] = F4::ZERO;
        wrk.dpf[q * 3 + SI] = F4::ZERO;
    }
    wrk.xmx[XN_] = 0.0;
    wrk.xmx[XC_] = 0.0;
    wrk.xmx[XJ_] = 0.0;
    let mut ld = 0usize;
    for z in zstart..=zend {
        if tr.i[z] == 0 {
            continue;
        }
        ld += 1;
        if tr.k[z] > 0 {
            // C quirk preserved: I-state usage is also counted in the M slot.
            let k = tr.k[z] as usize;
            let q = 3 * ((k - 1) % qn) + SM;
            let r = (k - 1) / qn;
            wrk.dpf[q].0[r] += 1.0;
        } else {
            match tr.st[z] {
                T_N => wrk.xmx[XN_] += 1.0,
                T_C => wrk.xmx[XC_] += 1.0,
                T_J => wrk.xmx[XJ_] += 1.0,
                _ => {}
            }
        }
    }
    null2_from_row0(om, wrk, ld, null2, true);
}

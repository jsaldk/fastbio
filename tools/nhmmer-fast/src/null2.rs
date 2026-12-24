//! Ad hoc "null2" biased-composition model supporting Amino (K=20) and DNA/RNA (K=4).
#![allow(unexpected_cfgs)]

use crate::alphabet::{MAX_K, MAX_KP};
use crate::fwdback::{fmul, FbProfile, Omx, F4, NXCELLS, SI, SM, XC_, XJ_, XN_};
use crate::simd::{detect, Isa};
use crate::trace::{Trace, T_C, T_J, T_N};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_trace_avx2_k20(rfv_t: &[F4], m_slots: &mut [F4], bits: &mut [u64], norm: f32, null2: &mut [f32; MAX_KP]) {
    use std::arch::x86_64::*;
    let normv = _mm_set1_ps(norm);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();
    let mut a8 = _mm256_setzero_ps();
    let mut a9 = _mm256_setzero_ps();
    let rptr = rfv_t.as_ptr() as *const f32;
    for (wi, w) in bits.iter_mut().enumerate() {
        let mut word = *w;
        if word == 0 { continue; }
        *w = 0;
        let qbase = wi << 6;
        while word != 0 {
            let b = word.trailing_zeros() as usize;
            word &= word - 1;
            let q = qbase + b;
            let mv = _mm_mul_ps(_mm_load_ps(m_slots.get_unchecked(q).0.as_ptr()), normv);
            *m_slots.get_unchecked_mut(q) = F4::ZERO;
            let m2 = _mm256_set_m128(mv, mv);
            let rp = rptr.add(q * (MAX_K * 4));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(m2, _mm256_loadu_ps(rp)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(24))));
            a4 = _mm256_add_ps(a4, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(32))));
            a5 = _mm256_add_ps(a5, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(40))));
            a6 = _mm256_add_ps(a6, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(48))));
            a7 = _mm256_add_ps(a7, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(56))));
            a8 = _mm256_add_ps(a8, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(64))));
            a9 = _mm256_add_ps(a9, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(72))));
        }
    }
    let accs = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    let mut tmp = [0.0f32; 8];
    for (u, v) in accs.iter().enumerate() {
        _mm256_storeu_ps(tmp.as_mut_ptr(), *v);
        null2[2 * u] = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        null2[2 * u + 1] = (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    }
}

fn accum_trace_scalar(rfv_t: &[F4], k_alph: usize, m_slots: &mut [F4], bits: &mut [u64], norm: f32, null2: &mut [f32; MAX_KP]) {
    let normv = F4::splat(norm);
    let mut sv = [F4::ZERO; MAX_K];
    for (wi, w) in bits.iter_mut().enumerate() {
        let mut word = *w;
        if word == 0 { continue; }
        *w = 0;
        let qbase = wi << 6;
        while word != 0 {
            let b = word.trailing_zeros() as usize;
            word &= word - 1;
            let q = qbase + b;
            let m = m_slots[q].mul(normv);
            m_slots[q] = F4::ZERO;
            let row = &rfv_t[q * MAX_K..q * MAX_K + k_alph];
            for x in 0..k_alph {
                sv[x] = sv[x].add(m.mul(row[x]));
            }
        }
    }
    for x in 0..k_alph {
        null2[x] = sv[x].hsum();
    }
}

pub fn null2_by_domain_counts(
    om: &FbProfile,
    pairs: &[(u16, u16)],
    ld: usize,
    has_degen: bool,
    m_slots: &mut [F4],
    bits: &mut [u64],
    null2: &mut [f32; MAX_KP],
) {
    let alph = om.alph;
    let k_alph = alph.k();
    let kp = alph.kp();
    let qn = om.q;
    debug_assert!(m_slots.len() >= qn && bits.len() >= qn.div_ceil(64));
    for &(k, cnt) in pairs {
        let idx = k as usize - 1;
        let q = idx % qn;
        let r = idx / qn;
        unsafe {
            m_slots.get_unchecked_mut(q).0[r] += cnt as f32;
            *bits.get_unchecked_mut(q >> 6) |= 1u64 << (q & 63);
        }
    }
    let norm = (1.0f64 / (ld as f32) as f64) as f32;
    let rfv_t = &om.post().rfv_t;
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if k_alph == 20 && detect() >= Isa::Avx2 {
        unsafe { accum_trace_avx2_k20(rfv_t, m_slots, bits, norm, null2) };
    } else {
        accum_trace_scalar(rfv_t, k_alph, m_slots, bits, norm, null2);
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    accum_trace_scalar(rfv_t, k_alph, m_slots, bits, norm, null2);

    if has_degen {
        alph.favg_sc_vec(&mut null2[..kp]);
        null2[k_alph] = 1.0;
        null2[kp - 2] = 1.0;
        null2[kp - 1] = 1.0;
    }
}

fn null2_from_row0(om: &FbProfile, w: &mut Omx, ld: usize, null2: &mut [f32; MAX_KP], by_trace: bool) {
    let alph = om.alph;
    let k_alph = alph.k();
    let kp = alph.kp();
    let qn = om.q;
    let norm = (1.0f64 / (ld as f32) as f64) as f32;
    let sv_n = F4::splat(norm);
    for q in 0..qn {
        w.dpf[q * 3 + SM] = w.dpf[q * 3 + SM].mul(sv_n);
        w.dpf[q * 3 + SI] = w.dpf[q * 3 + SI].mul(sv_n);
    }
    w.xmx[XN_] = fmul(w.xmx[XN_], norm);
    w.xmx[XC_] = fmul(w.xmx[XC_], norm);
    w.xmx[XJ_] = fmul(w.xmx[XJ_], norm);
    let xfactor = (w.xmx[XN_] + w.xmx[XC_]) + w.xmx[XJ_];
    let rfv_t = &om.post().rfv_t;
    let mut sv = [F4::ZERO; MAX_K];
    if by_trace {
        for q in 0..qn {
            let m = w.dpf[q * 3 + SM];
            if m.0 == [0.0; 4] { continue; }
            let row = &rfv_t[q * MAX_K..q * MAX_K + k_alph];
            for x in 0..k_alph {
                sv[x] = sv[x].add(m.mul(row[x]));
            }
        }
    } else {
        for q in 0..qn {
            let m = w.dpf[q * 3 + SM];
            let i = w.dpf[q * 3 + SI];
            let row = &rfv_t[q * MAX_K..q * MAX_K + k_alph];
            for x in 0..k_alph {
                sv[x] = sv[x].add(m.mul(row[x]));
                sv[x] = sv[x].add(i);
            }
        }
    }
    for x in 0..k_alph {
        null2[x] = sv[x].hsum() + xfactor;
    }
    alph.favg_sc_vec(&mut null2[..kp]);
    null2[k_alph] = 1.0;
    null2[kp - 2] = 1.0;
    null2[kp - 1] = 1.0;
}

pub fn null2_by_expectation(om: &FbProfile, pp: &mut Omx, null2: &mut [f32; MAX_KP]) {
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
            unsafe {
                let s0 = q * 3;
                let sr = r + s0;
                *pp.dpf.get_unchecked_mut(s0 + SM) = pp.dpf.get_unchecked(sr + SM).add(*pp.dpf.get_unchecked(s0 + SM));
                *pp.dpf.get_unchecked_mut(s0 + SI) = pp.dpf.get_unchecked(sr + SI).add(*pp.dpf.get_unchecked(s0 + SI));
            }
        }
        pp.xmx[XN_] += pp.xmx[i * NXCELLS + XN_];
        pp.xmx[XC_] += pp.xmx[i * NXCELLS + XC_];
        pp.xmx[XJ_] += pp.xmx[i * NXCELLS + XJ_];
    }
    null2_from_row0(om, pp, ld, null2, false);
}

pub fn null2_by_trace(om: &FbProfile, tr: &Trace, zstart: usize, zend: usize, wrk: &mut Omx, null2: &mut [f32; MAX_KP]) {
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
        if tr.i[z] == 0 { continue; }
        ld += 1;
        if tr.k[z] > 0 {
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

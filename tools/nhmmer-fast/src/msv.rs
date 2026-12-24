//! SSV/MSV filter (diagonal-lane circular table AVX-512/AVX2/portable) supporting Amino & DNA/RNA,
//! PLUS exact single-pass sub-window SSV scanner (`ssv_scan_subwindows`) for `nhmmer` multi-Mbp genomes.

use crate::alphabet::{Alphabet, MAX_KP};
use crate::profile::Profile;
use crate::simd::{Isa, VU8, P16};

pub const BASE_B: u8 = 190;

#[inline]
pub fn scale_b() -> f32 {
    (3.0f64 / std::f64::consts::LN_2) as f32
}

#[inline]
fn biased_byteify(scale: f32, bias: u8, sc: f32) -> u8 {
    let sc = -1.0f32 * (scale * sc).round();
    if sc > (255 - bias as i32) as f32 {
        255
    } else {
        ((sc as i32 as u8 as i32) + bias as i32) as u8
    }
}

#[inline]
pub fn unbiased_byteify(scale: f32, sc: f32) -> u8 {
    let sc = -1.0f32 * (scale * sc).round();
    if sc > 255.0 {
        255
    } else {
        sc as i32 as u8
    }
}

#[inline]
pub fn tjb_b(l: usize) -> u8 {
    unbiased_byteify(scale_b(), (3.0f32 / (l as f32 + 3.0f32)).ln())
}

#[derive(Clone, Debug)]
pub struct MsvProfile {
    pub alph: Alphabet,
    pub m: usize,
    pub bias_b: u8,
    pub tbm_b: u8,
    pub tec_b: u8,
    pub scale_b: f32,
    pub rb: Vec<[u8; MAX_KP]>,
    pub mmu: f32,
    pub mlambda: f32,
    tables: Vec<CircTables>,
}

#[derive(Clone, Debug)]
pub struct CircTables {
    pub w: usize,
    pub nb: usize,
    pub p: usize,
    pub stride: usize,
    pub sb: Vec<u8>,
    pub rb: Vec<u8>,
}

impl MsvProfile {
    pub fn new(gm: &Profile) -> Self {
        let alph = gm.alph;
        let k_alph = alph.k();
        let kp = alph.kp();
        let m = gm.m;
        let scale = scale_b();
        let mut max = 0.0f32;
        for x in 0..k_alph {
            for k in 0..=m {
                let a = gm.msc[k][x];
                let b = gm.isc[k][x];
                if a > max { max = a; }
                if b > max { max = b; }
            }
        }
        let bias_b = unbiased_byteify(scale, (-1.0f64 * max as f64) as f32);
        let mut rb = vec![[255u8; MAX_KP]; m + 1];
        for k in 1..=m {
            for x in 0..kp {
                rb[k][x] = biased_byteify(scale, bias_b, gm.msc[k][x]);
            }
        }
        let tbm_b = unbiased_byteify(scale, (2.0f32 / (m as f32 * (m as f32 + 1.0))).ln());
        let tec_b = unbiased_byteify(scale, 0.5f32.ln());
        MsvProfile {
            alph,
            m,
            bias_b,
            tbm_b,
            tec_b,
            scale_b: scale,
            rb,
            mmu: gm.evparam[crate::hmm::MMU],
            mlambda: gm.evparam[crate::hmm::MLAMBDA],
            tables: Vec::new(),
        }
    }

    #[inline]
    pub fn sbv_of(&self, rb: u8) -> u8 {
        self.sbv(rb)
    }

    #[inline]
    fn sbv(&self, rb: u8) -> u8 {
        (((127u16 + self.bias_b as u16).min(255) as u8).saturating_sub(rb)) ^ 127
    }

    pub fn build_tables(&mut self, w: usize) {
        if self.tables.iter().any(|t| t.w == w) {
            return;
        }
        let kp = self.alph.kp();
        let m = self.m;
        let nb = (m + 1 + w - 1) / w;
        let p = nb * w;
        let stride = 2 * p + w;
        let mut sb = vec![127u8; MAX_KP * stride];
        let mut rbt = vec![255u8; MAX_KP * stride];
        for x in 0..kp {
            for u in 0..stride {
                let t = (p - 1 + p - (u % p)) % p;
                let (s, r) = if t >= 1 && t <= m {
                    let r = self.rb[t][x];
                    (self.sbv(r), r)
                } else {
                    (127u8, 255u8)
                };
                sb[x * stride + u] = s;
                rbt[x * stride + u] = r;
            }
        }
        self.tables.push(CircTables { w, nb, p, stride, sb, rb: rbt });
    }

    pub fn tables(&self, w: usize) -> &CircTables {
        self.tables.iter().find(|t| t.w == w).expect("circular tables not built for this width")
    }

    pub fn score(&self, isa: Isa, dsq: &[u8], l: usize) -> f32 {
        let tjb = tjb_b(l);
        if self.ssv_applicable(tjb) {
            let xe = Xe::Value(ssv_xe(self, isa, dsq, l));
            self.score_from_xe(isa, xe, dsq, l)
        } else {
            msv_full(self, isa, dsq, l, tjb)
        }
    }

    #[inline]
    pub fn ssv_applicable(&self, tjb: u8) -> bool {
        (tjb as i32 + self.tbm_b as i32 + self.tec_b as i32 + self.bias_b as i32) < 127
    }

    /// Convert a signed SSV maximum (`-128..127`) into an approximate SSV score in nats
    /// (for window length `w_len`) without needing full MSV fallback.
    #[inline]
    pub fn ssv_nats_from_u8(&self, xe_u8: u8, w_len: usize) -> f32 {
        let tjb = tjb_b(w_len);
        let bias = self.bias_b as i32;
        let base = BASE_B as i32;
        let xbn = base - tjb as i32 - self.tbm_b as i32;
        let xe = xe_u8 as i32;
        if xe >= 255 - bias {
            return f32::INFINITY;
        }
        let xe2 = ((xe + xbn) as u16).wrapping_sub(128) as i32;
        if xe2 >= 255 - bias {
            return f32::INFINITY;
        }
        let xj = (xe2 as u16).wrapping_sub(self.tec_b as u16) as i32;
        let mut sc = (xj - tjb as i32) as f32 - base as f32;
        sc /= self.scale_b;
        (sc as f64 - 3.0) as f32
    }

    /// Minimum unsigned `xe` byte value (in `128..=255`) needed to reach `bitscore >= thresh_bits`
    /// for window length `w_len`. Any sub-window with `xe_u8 >= min_xe` passes SSV!
    #[inline]
    pub fn ssv_min_xe_u8(&self, thresh_bits: f64, w_len: usize) -> u8 {
        for v in 128u16..=255u16 {
            let sc = self.ssv_nats_from_u8(v as u8, w_len);
            if sc.is_infinite() || (sc as f64 / std::f64::consts::LN_2) >= thresh_bits {
                return v as u8;
            }
        }
        255
    }

    #[inline]
    pub fn xe_from_signed(&self, s: i16) -> Xe {
        if (s as i32) >= -1 - self.bias_b as i32 {
            Xe::Overflow
        } else {
            Xe::Value((s as i32 + 256) as u8)
        }
    }

    /// Convert GPU signed `int16` SSV max (`-128..127`) to unsigned `u8` (`128..255`, clamped).
    #[inline]
    pub fn u8_from_signed(s: i16) -> u8 {
        if s >= -1 {
            255
        } else if s <= -128 {
            128
        } else {
            (s as i32 + 256) as u8
        }
    }

    pub fn score_from_xe(&self, isa: Isa, xe: Xe, dsq: &[u8], l: usize) -> f32 {
        let tjb = tjb_b(l);
        if !self.ssv_applicable(tjb) {
            return msv_full(self, isa, dsq, l, tjb);
        }
        let bias = self.bias_b as i32;
        let base = BASE_B as i32;
        let xbn = base - tjb as i32 - self.tbm_b as i32;
        let xe = match xe {
            Xe::Overflow => 255,
            Xe::Value(v) => v as i32,
        };
        if xe >= 255 - bias {
            if xbn >= 128 {
                return f32::INFINITY;
            }
            return msv_full(self, isa, dsq, l, tjb);
        }
        let xe2 = ((xe + xbn) as u16).wrapping_sub(128) as i32;
        if xe2 >= 255 - bias {
            return f32::INFINITY;
        }
        let xj = (xe2 as u16).wrapping_sub(self.tec_b as u16) as i32;
        if xj > base {
            return msv_full(self, isa, dsq, l, tjb);
        }
        let mut sc = (xj - tjb as i32) as f32 - base as f32;
        sc /= self.scale_b;
        (sc as f64 - 3.0) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Xe {
    Value(u8),
    Overflow,
}

// ------------------------------------------------------------------ single-sequence SSV kernels

#[inline(always)]
unsafe fn ssv_kernel<V: VU8, const NB: usize>(t: &CircTables, dsq: &[u8], l: usize, b0: usize) -> u8 {
    let w = V::W;
    let p = t.p;
    let begin = V::splat(128);
    let mut v = [begin; NB];
    let mut xe0 = begin;
    let mut xe1 = begin;
    let base = t.sb.as_ptr().add(b0 * w);
    let stride = t.stride;
    let mut p0 = p - 1;
    let d = dsq.as_ptr();
    let mut i = 1usize;
    while i <= l {
        if p0 >= 4 && i + 3 <= l {
            let r0 = base.add(*d.add(i) as usize * stride + (p0 - 1));
            let r1 = base.add(*d.add(i + 1) as usize * stride + (p0 - 2));
            let r2 = base.add(*d.add(i + 2) as usize * stride + (p0 - 3));
            let r3 = base.add(*d.add(i + 3) as usize * stride + (p0 - 4));
            p0 -= 4;
            i += 4;
            let mut b = 0;
            while b + 1 < NB {
                let off0 = b * w;
                let off1 = (b + 1) * w;
                let mut va = V::subs_i8(v[b], V::loadu(r0.add(off0)));
                let mut vb = V::subs_i8(v[b + 1], V::loadu(r0.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r1.add(off0)));
                vb = V::subs_i8(vb, V::loadu(r1.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r2.add(off0)));
                vb = V::subs_i8(vb, V::loadu(r2.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r3.add(off0)));
                vb = V::subs_i8(vb, V::loadu(r3.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                v[b] = va;
                v[b + 1] = vb;
                b += 2;
            }
            if b < NB {
                let off0 = b * w;
                let mut va = V::subs_i8(v[b], V::loadu(r0.add(off0)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r1.add(off0)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r2.add(off0)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r3.add(off0)));
                xe0 = V::max_u8(xe0, va);
                v[b] = va;
            }
        } else {
            p0 = if p0 == 0 { p - 1 } else { p0 - 1 };
            let row = base.add(*d.add(i) as usize * stride + p0);
            i += 1;
            let mut b = 0;
            while b + 1 < NB {
                v[b] = V::subs_i8(v[b], V::loadu(row.add(b * w)));
                v[b + 1] = V::subs_i8(v[b + 1], V::loadu(row.add((b + 1) * w)));
                xe0 = V::max_u8(xe0, v[b]);
                xe1 = V::max_u8(xe1, v[b + 1]);
                b += 2;
            }
            if b < NB {
                v[b] = V::subs_i8(v[b], V::loadu(row.add(b * w)));
                xe0 = V::max_u8(xe0, v[b]);
            }
        }
    }
    V::hmax_u8(V::max_u8(xe0, xe1))
}

// ------------------------------------------------------------------ sub-window SSV scanner (nhmmer)

/// Scan `seg[0..seg_len]` continuously and merge `max_xe` into `out[u]` for each sub-window
/// `u = 0..n_sub` covering `[u * sub_step .. min((u+1)*sub_step, seg_len)]`.
/// Note: `seg` is 0-indexed raw digital residues (no leading sentinel needed!).
#[inline(always)]
unsafe fn ssv_subwin_kernel<V: VU8, const NB: usize>(
    t: &CircTables,
    seg: &[u8],
    sub_step: usize,
    b0: usize,
    out: &mut [u8],
) {
    let w = V::W;
    let p = t.p;
    let begin = V::splat(128);
    let mut v = [begin; NB];
    let base = t.sb.as_ptr().add(b0 * w);
    let stride = t.stride;
    let mut p0 = p - 1;
    let d = seg.as_ptr();
    let len = seg.len();
    let n_sub = out.len();

    for u in 0..n_sub {
        let mut i = u * sub_step;
        let end = (i + sub_step).min(len);
        let mut xe0 = begin;
        let mut xe1 = begin;
        while i < end {
            if p0 >= 4 && i + 4 <= end {
                let r0 = base.add(*d.add(i) as usize * stride + (p0 - 1));
                let r1 = base.add(*d.add(i + 1) as usize * stride + (p0 - 2));
                let r2 = base.add(*d.add(i + 2) as usize * stride + (p0 - 3));
                let r3 = base.add(*d.add(i + 3) as usize * stride + (p0 - 4));
                p0 -= 4;
                i += 4;
                let mut b = 0;
                while b + 1 < NB {
                    let off0 = b * w;
                    let off1 = (b + 1) * w;
                    let mut va = V::subs_i8(v[b], V::loadu(r0.add(off0)));
                    let mut vb = V::subs_i8(v[b + 1], V::loadu(r0.add(off1)));
                    xe0 = V::max_i8(xe0, va);
                    xe1 = V::max_i8(xe1, vb);
                    va = V::subs_i8(va, V::loadu(r1.add(off0)));
                    vb = V::subs_i8(vb, V::loadu(r1.add(off1)));
                    xe0 = V::max_i8(xe0, va);
                    xe1 = V::max_i8(xe1, vb);
                    va = V::subs_i8(va, V::loadu(r2.add(off0)));
                    vb = V::subs_i8(vb, V::loadu(r2.add(off1)));
                    xe0 = V::max_i8(xe0, va);
                    xe1 = V::max_i8(xe1, vb);
                    va = V::subs_i8(va, V::loadu(r3.add(off0)));
                    vb = V::subs_i8(vb, V::loadu(r3.add(off1)));
                    xe0 = V::max_i8(xe0, va);
                    xe1 = V::max_i8(xe1, vb);
                    v[b] = va;
                    v[b + 1] = vb;
                    b += 2;
                }
                if b < NB {
                    let off0 = b * w;
                    let mut va = V::subs_i8(v[b], V::loadu(r0.add(off0)));
                    xe0 = V::max_i8(xe0, va);
                    va = V::subs_i8(va, V::loadu(r1.add(off0)));
                    xe0 = V::max_i8(xe0, va);
                    va = V::subs_i8(va, V::loadu(r2.add(off0)));
                    xe0 = V::max_i8(xe0, va);
                    va = V::subs_i8(va, V::loadu(r3.add(off0)));
                    xe0 = V::max_i8(xe0, va);
                    v[b] = va;
                }
            } else {
                p0 = if p0 == 0 { p - 1 } else { p0 - 1 };
                let row = base.add(*d.add(i) as usize * stride + p0);
                i += 1;
                let mut b = 0;
                while b + 1 < NB {
                    v[b] = V::subs_i8(v[b], V::loadu(row.add(b * w)));
                    v[b + 1] = V::subs_i8(v[b + 1], V::loadu(row.add((b + 1) * w)));
                    xe0 = V::max_i8(xe0, v[b]);
                    xe1 = V::max_i8(xe1, v[b + 1]);
                    b += 2;
                }
                if b < NB {
                    v[b] = V::subs_i8(v[b], V::loadu(row.add(b * w)));
                    xe0 = V::max_i8(xe0, v[b]);
                }
            }
        }
        let mxe_i8 = V::hmax_i8(V::max_i8(xe0, xe1));
        let mxe = if mxe_i8 >= -1 { 255u8 } else { mxe_i8 as u8 };
        if mxe > out[u] {
            out[u] = mxe;
        }
    }
}

macro_rules! dispatch_nb {
    ($V:ty, $max_nb:expr, $t:expr, $dsq:expr, $l:expr) => {{
        let t = $t;
        let mut best = 0u8;
        let mut b0 = 0;
        while b0 < t.nb {
            let n = (t.nb - b0).min($max_nb);
            let r = match n {
                1 => ssv_kernel::<$V, 1>(t, $dsq, $l, b0),
                2 => ssv_kernel::<$V, 2>(t, $dsq, $l, b0),
                3 => ssv_kernel::<$V, 3>(t, $dsq, $l, b0),
                4 => ssv_kernel::<$V, 4>(t, $dsq, $l, b0),
                5 => ssv_kernel::<$V, 5>(t, $dsq, $l, b0),
                6 => ssv_kernel::<$V, 6>(t, $dsq, $l, b0),
                7 => ssv_kernel::<$V, 7>(t, $dsq, $l, b0),
                8 => ssv_kernel::<$V, 8>(t, $dsq, $l, b0),
                9 => ssv_kernel::<$V, 9>(t, $dsq, $l, b0),
                10 => ssv_kernel::<$V, 10>(t, $dsq, $l, b0),
                11 => ssv_kernel::<$V, 11>(t, $dsq, $l, b0),
                12 => ssv_kernel::<$V, 12>(t, $dsq, $l, b0),
                13 => ssv_kernel::<$V, 13>(t, $dsq, $l, b0),
                14 => ssv_kernel::<$V, 14>(t, $dsq, $l, b0),
                15 => ssv_kernel::<$V, 15>(t, $dsq, $l, b0),
                _ => ssv_kernel::<$V, 16>(t, $dsq, $l, b0),
            };
            best = best.max(r);
            b0 += n;
        }
        best
    }};
}

macro_rules! dispatch_subwin_nb {
    ($V:ty, $max_nb:expr, $t:expr, $seg:expr, $sub_step:expr, $out:expr) => {{
        let t = $t;
        for v in $out.iter_mut() { *v = 128; }
        let mut b0 = 0;
        while b0 < t.nb {
            let n = (t.nb - b0).min($max_nb);
            match n {
                1 => ssv_subwin_kernel::<$V, 1>(t, $seg, $sub_step, b0, $out),
                2 => ssv_subwin_kernel::<$V, 2>(t, $seg, $sub_step, b0, $out),
                3 => ssv_subwin_kernel::<$V, 3>(t, $seg, $sub_step, b0, $out),
                4 => ssv_subwin_kernel::<$V, 4>(t, $seg, $sub_step, b0, $out),
                5 => ssv_subwin_kernel::<$V, 5>(t, $seg, $sub_step, b0, $out),
                6 => ssv_subwin_kernel::<$V, 6>(t, $seg, $sub_step, b0, $out),
                7 => ssv_subwin_kernel::<$V, 7>(t, $seg, $sub_step, b0, $out),
                8 => ssv_subwin_kernel::<$V, 8>(t, $seg, $sub_step, b0, $out),
                9 => ssv_subwin_kernel::<$V, 9>(t, $seg, $sub_step, b0, $out),
                10 => ssv_subwin_kernel::<$V, 10>(t, $seg, $sub_step, b0, $out),
                11 => ssv_subwin_kernel::<$V, 11>(t, $seg, $sub_step, b0, $out),
                12 => ssv_subwin_kernel::<$V, 12>(t, $seg, $sub_step, b0, $out),
                13 => ssv_subwin_kernel::<$V, 13>(t, $seg, $sub_step, b0, $out),
                14 => ssv_subwin_kernel::<$V, 14>(t, $seg, $sub_step, b0, $out),
                15 => ssv_subwin_kernel::<$V, 15>(t, $seg, $sub_step, b0, $out),
                _ => ssv_subwin_kernel::<$V, 16>(t, $seg, $sub_step, b0, $out),
            }
            b0 += n;
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn ssv_avx512(t: &CircTables, dsq: &[u8], l: usize) -> u8 {
    dispatch_nb!(crate::simd::x86::A5, 16, t, dsq, l)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ssv_avx2(t: &CircTables, dsq: &[u8], l: usize) -> u8 {
    dispatch_nb!(crate::simd::x86::A2, 12, t, dsq, l)
}

unsafe fn ssv_portable(t: &CircTables, dsq: &[u8], l: usize) -> u8 {
    dispatch_nb!(P16, 12, t, dsq, l)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn ssv_subwin_avx512(t: &CircTables, seg: &[u8], sub_step: usize, out: &mut [u8]) {
    dispatch_subwin_nb!(crate::simd::x86::A5, 16, t, seg, sub_step, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ssv_subwin_avx2(t: &CircTables, seg: &[u8], sub_step: usize, out: &mut [u8]) {
    dispatch_subwin_nb!(crate::simd::x86::A2, 12, t, seg, sub_step, out)
}

unsafe fn ssv_subwin_portable(t: &CircTables, seg: &[u8], sub_step: usize, out: &mut [u8]) {
    dispatch_subwin_nb!(P16, 12, t, seg, sub_step, out)
}

pub fn isa_width(isa: Isa) -> usize {
    match isa {
        Isa::Avx512 => 64,
        Isa::Avx2 => 32,
        Isa::Portable => 16,
    }
}

pub fn ssv_xe(om: &MsvProfile, isa: Isa, dsq: &[u8], l: usize) -> u8 {
    let t = om.tables(isa_width(isa));
    debug_assert!(dsq.len() >= l + 2);
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => ssv_avx512(t, dsq, l),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => ssv_avx2(t, dsq, l),
            _ => ssv_portable(t, dsq, l),
        }
    }
}

/// Scan raw 0-indexed segment `seg` continuously and fill `out[u]` with exact unsigned `max_xe`
/// (`128..=255`) for sub-window `u` (`[u * sub_step .. min((u+1)*sub_step, seg.len())]`).
/// Bit-identical across portable, AVX2, AVX-512, and CUDA GPU kernels!
pub fn ssv_scan_subwindows(om: &MsvProfile, isa: Isa, seg: &[u8], sub_step: usize, out: &mut [u8]) {
    if seg.is_empty() || out.is_empty() {
        return;
    }
    let t = om.tables(isa_width(isa));
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => ssv_subwin_avx512(t, seg, sub_step, out),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => ssv_subwin_avx2(t, seg, sub_step, out),
            _ => ssv_subwin_portable(t, seg, sub_step, out),
        }
    }
}

#[inline(always)]
unsafe fn msv_full_kernel<V: VU8>(om: &MsvProfile, t: &CircTables, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    let w = V::W;
    let p = t.p;
    let nb = t.nb;
    let bias = om.bias_b;
    let base = BASE_B;
    let tjbm = (tjb as i32 + om.tbm_b as i32) as u8;
    let biasv = V::splat(bias);
    let zero = V::splat(0);
    let mut v: Vec<V> = vec![zero; nb];
    let mut xj: u8 = 0;
    let mut xb: u8 = base.saturating_sub(tjbm);
    let tb = t.rb.as_ptr();
    let mut p0 = p - 1;
    for i in 1..=l {
        p0 = if p0 == 0 { p - 1 } else { p0 - 1 };
        let row = tb.add(dsq[i] as usize * t.stride);
        let xbv = V::splat(xb);
        let mut xev = zero;
        let row = row.add(p0);
        for b in 0..nb {
            let mut sv = V::max_u8(v[b], xbv);
            sv = V::adds_u8(sv, biasv);
            sv = V::subs_u8(sv, V::loadu(row.add(b * w)));
            xev = V::max_u8(xev, sv);
            v[b] = sv;
        }
        let xe = V::hmax_u8(xev);
        if xe.saturating_add(bias) == 255 {
            return f32::INFINITY;
        }
        let xe2 = xe.saturating_sub(om.tec_b);
        xj = xj.max(xe2);
        xb = base.max(xj).saturating_sub(tjbm);
    }
    let mut sc = (xj as i32 - tjb as i32) as f32 - base as f32;
    sc /= om.scale_b;
    (sc as f64 - 3.0) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn msv_full_avx512(om: &MsvProfile, t: &CircTables, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    msv_full_kernel::<crate::simd::x86::A5>(om, t, dsq, l, tjb)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn msv_full_avx2(om: &MsvProfile, t: &CircTables, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    msv_full_kernel::<crate::simd::x86::A2>(om, t, dsq, l, tjb)
}

fn msv_full(om: &MsvProfile, isa: Isa, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    let t = om.tables(isa_width(isa));
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => msv_full_avx512(om, t, dsq, l, tjb),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => msv_full_avx2(om, t, dsq, l, tjb),
            _ => msv_full_kernel::<P16>(om, t, dsq, l, tjb),
        }
    }
}

/// Scalar exact reference of sub-window SSV (signed int8 saturating max, clamped at >= -1 -> 255).
pub fn ssv_subwin_reference(om: &MsvProfile, seg: &[u8], sub_step: usize) -> Vec<u8> {
    let m = om.m;
    let n_sub = seg.len().div_ceil(sub_step);
    let mut out = vec![128u8; n_sub];
    let mut dp = vec![-128i8; m + 2];
    for (idx, &x) in seg.iter().enumerate() {
        let u = idx / sub_step;
        let mut row_max = -128i8;
        for k in (1..=m).rev() {
            let prev = if k == 1 { -128i8 } else { dp[k - 1] };
            let s = om.sbv(om.rb[k][x as usize]) as i8;
            let v = prev.saturating_sub(s);
            dp[k] = v;
            if v > row_max { row_max = v; }
        }
        let uval = if row_max >= -1 { 255u8 } else { row_max as u8 };
        if uval > out[u] { out[u] = uval; }
    }
    out
}

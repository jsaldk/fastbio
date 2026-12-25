//! Runtime-dispatched C SIMD kernels (csrc/simd_kernels.c).

use std::ffi::c_void;

use crate::kernels::{IntParams, NeedleBorders, Query, WaterBorders};

extern "C" {
    fn eaf_needle_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        col0: *const i32, row0: *const i32, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32, work: *mut c_void,
    ) -> i32;
    fn eaf_needle_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        col0: *const i32, row0: *const i32, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32, work: *mut c_void,
    ) -> i32;
    fn eaf_water_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        row_h: *const i32, col_h: *const i32, maxa0: *const i32, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
        work: *mut c_void,
    ) -> i32;
    fn eaf_water_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        row_h: *const i32, col_h: *const i32, maxa0: *const i32, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
        work: *mut c_void,
    ) -> i32;
    fn eaf_needle16_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        col0: *const i16, row0: *const i16, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32, work: *mut c_void,
    ) -> i32;
    fn eaf_needle16_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        col0: *const i16, row0: *const i16, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32, work: *mut c_void,
    ) -> i32;
    fn eaf_water16_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        row_h: *const i16, col_h: *const i16, maxa0: *const i16, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
        work: *mut c_void,
    ) -> i32;
    fn eaf_water16_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        row_h: *const i16, col_h: *const i16, maxa0: *const i16, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
        work: *mut c_void,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Avx512,
    Avx2,
    Scalar,
}

impl Isa {
    pub fn lanes(&self) -> usize {
        match self {
            Isa::Avx512 => 16,
            Isa::Avx2 => 8,
            Isa::Scalar => 4,
        }
    }
    pub fn lanes16(&self) -> Option<usize> {
        match self {
            Isa::Avx512 => Some(32),
            Isa::Avx2 => Some(16),
            Isa::Scalar => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Isa::Avx512 => "avx512",
            Isa::Avx2 => "avx2",
            Isa::Scalar => "scalar",
        }
    }
    pub fn detect() -> Isa {
        let forced = std::env::var("EAF_SIMD").unwrap_or_default();
        let best = Isa::best_available();
        match forced.as_str() {
            "scalar" => Isa::Scalar,
            "avx2" if best != Isa::Scalar => Isa::Avx2,
            _ => best,
        }
    }
    fn best_available() -> Isa {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                return Isa::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return Isa::Avx2;
            }
        }
        Isa::Scalar
    }
}

/// Ensures `work` can hold `need_bytes` aligned to 64 bytes and returns the aligned pointer.
#[inline]
fn aligned_work_ptr(work: &mut Vec<u8>, need_bytes: usize) -> *mut c_void {
    let total = need_bytes + 64;
    if work.len() < total {
        work.resize(total, 0);
    }
    let addr = work.as_mut_ptr() as usize;
    let aligned = (addr + 63) & !63;
    aligned as *mut c_void
}

/// Narrows values the caller has proven to fit in i16 into a reusable buffer.
#[inline]
fn narrow_into(src: &[i32], dst: &mut Vec<i16>) {
    dst.clear();
    dst.reserve(src.len());
    for &x in src {
        debug_assert!(x >= i16::MIN as i32 && x <= i16::MAX as i32);
        dst.push(x as i16);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn needle_inner_into(
    isa: Isa, q: &Query, prof: &[i32], lenb: &[i32], maxlenb: usize, nb: &NeedleBorders,
    p: &IntParams, trace: &mut [u8], fin: &mut Vec<i32>, work: &mut Vec<u8>,
) {
    let lanes = isa.lanes();
    let f = match isa {
        Isa::Avx512 => eaf_needle_avx512,
        Isa::Avx2 => eaf_needle_avx2,
        Isa::Scalar => {
            let v = crate::kernels::needle_inner_scalar(q, prof, lenb, lanes, maxlenb, nb, p, trace);
            fin.clear();
            for row in v {
                fin.extend_from_slice(&row);
            }
            return;
        }
    };
    fin.resize(lanes * 3, 0);
    let need = 3 * maxlenb * lanes * std::mem::size_of::<i32>();
    let wptr = aligned_work_ptr(work, need);
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            nb.col0.as_ptr(), nb.row0.as_ptr(), p.go, p.ge, p.ego, p.ege, p.thr,
            trace.as_mut_ptr(), fin.as_mut_ptr(), wptr,
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD needle kernel");
}

#[allow(clippy::too_many_arguments)]
pub fn water_inner_into(
    isa: Isa, q: &Query, prof: &[i32], lenb: &[i32], maxlenb: usize, wb: &mut WaterBorders,
    p: &IntParams, trace: &mut [u8], ret: &mut Vec<i32>, work: &mut Vec<u8>,
) {
    let lanes = isa.lanes();
    let f = match isa {
        Isa::Avx512 => eaf_water_avx512,
        Isa::Avx2 => eaf_water_avx2,
        Isa::Scalar => {
            let v = crate::kernels::water_inner_scalar(q, prof, lenb, lanes, maxlenb, wb, p, trace);
            ret.clear();
            ret.extend_from_slice(&v);
            return;
        }
    };
    ret.resize(lanes, 0);
    let need = 2 * maxlenb * lanes * std::mem::size_of::<i32>();
    let wptr = aligned_work_ptr(work, need);
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            wb.row_h.as_ptr(), wb.col_h.as_ptr(), wb.maxa0.as_ptr(), p.go, p.ge,
            trace.as_mut_ptr(), ret.as_mut_ptr(), wb.best.as_mut_ptr(), wb.best_y.as_mut_ptr(),
            wb.best_x.as_mut_ptr(), wptr,
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD water kernel");
}

#[allow(clippy::too_many_arguments)]
pub fn needle_inner16_into(
    isa: Isa, q: &Query, prof: &[i16], lenb: &[i32], maxlenb: usize, nb: &NeedleBorders,
    p: &IntParams, trace: &mut [u8], fin: &mut Vec<i32>,
    col0_16: &mut Vec<i16>, row0_16: &mut Vec<i16>, work: &mut Vec<u8>,
) {
    let lanes = isa.lanes16().expect("16-bit kernel on scalar ISA");
    let f = match isa {
        Isa::Avx512 => eaf_needle16_avx512,
        _ => eaf_needle16_avx2,
    };
    narrow_into(&nb.col0, col0_16);
    narrow_into(&nb.row0, row0_16);
    fin.resize(lanes * 3, 0);
    let need = 3 * maxlenb * lanes * std::mem::size_of::<i16>() + 64;
    let wptr = aligned_work_ptr(work, need);
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            col0_16.as_ptr(), row0_16.as_ptr(), p.go, p.ge, p.ego, p.ege, p.thr,
            trace.as_mut_ptr(), fin.as_mut_ptr(), wptr,
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD needle16 kernel");
}

#[allow(clippy::too_many_arguments)]
pub fn water_inner16_into(
    isa: Isa, q: &Query, prof: &[i16], lenb: &[i32], maxlenb: usize, wb: &mut WaterBorders,
    p: &IntParams, trace: &mut [u8], ret: &mut Vec<i32>,
    row_h16: &mut Vec<i16>, col_h16: &mut Vec<i16>, maxa0_16: &mut Vec<i16>, work: &mut Vec<u8>,
) {
    let lanes = isa.lanes16().expect("16-bit kernel on scalar ISA");
    let f = match isa {
        Isa::Avx512 => eaf_water16_avx512,
        _ => eaf_water16_avx2,
    };
    narrow_into(&wb.row_h, row_h16);
    narrow_into(&wb.col_h, col_h16);
    narrow_into(&wb.maxa0, maxa0_16);
    ret.resize(lanes, 0);
    let need = 2 * maxlenb * lanes * std::mem::size_of::<i16>() + 64;
    let wptr = aligned_work_ptr(work, need);
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            row_h16.as_ptr(), col_h16.as_ptr(), maxa0_16.as_ptr(), p.go, p.ge,
            trace.as_mut_ptr(), ret.as_mut_ptr(), wb.best.as_mut_ptr(), wb.best_y.as_mut_ptr(),
            wb.best_x.as_mut_ptr(), wptr,
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD water16 kernel");
}

#[allow(clippy::too_many_arguments)]
pub fn needle_inner(
    isa: Isa, q: &Query, prof: &[i32], lenb: &[i32], maxlenb: usize, nb: &NeedleBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<[i32; 3]> {
    let mut fin = Vec::new();
    let mut work = Vec::new();
    needle_inner_into(isa, q, prof, lenb, maxlenb, nb, p, trace, &mut fin, &mut work);
    let lanes = isa.lanes();
    (0..lanes).map(|l| [fin[l * 3], fin[l * 3 + 1], fin[l * 3 + 2]]).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn water_inner(
    isa: Isa, q: &Query, prof: &[i32], lenb: &[i32], maxlenb: usize, wb: &mut WaterBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<i32> {
    let mut ret = Vec::new();
    let mut work = Vec::new();
    water_inner_into(isa, q, prof, lenb, maxlenb, wb, p, trace, &mut ret, &mut work);
    ret
}

#[allow(clippy::too_many_arguments)]
pub fn needle_inner16(
    isa: Isa, q: &Query, prof: &[i16], lenb: &[i32], maxlenb: usize, nb: &NeedleBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<[i32; 3]> {
    let mut fin = Vec::new();
    let (mut c16, mut r16, mut work) = (Vec::new(), Vec::new(), Vec::new());
    needle_inner16_into(isa, q, prof, lenb, maxlenb, nb, p, trace, &mut fin, &mut c16, &mut r16, &mut work);
    let lanes = isa.lanes16().unwrap();
    (0..lanes).map(|l| [fin[l * 3], fin[l * 3 + 1], fin[l * 3 + 2]]).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn water_inner16(
    isa: Isa, q: &Query, prof: &[i16], lenb: &[i32], maxlenb: usize, wb: &mut WaterBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<i32> {
    let mut ret = Vec::new();
    let (mut rh, mut ch, mut ma, mut work) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    water_inner16_into(isa, q, prof, lenb, maxlenb, wb, p, trace, &mut ret, &mut rh, &mut ch, &mut ma, &mut work);
    ret
}

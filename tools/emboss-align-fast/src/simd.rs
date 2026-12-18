//! Runtime-dispatched C SIMD kernels (csrc/simd_kernels.c).

use crate::kernels::{IntParams, NeedleBorders, Query, WaterBorders};

extern "C" {
    fn eaf_needle_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        col0: *const i32, row0: *const i32, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32,
    ) -> i32;
    fn eaf_needle_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        col0: *const i32, row0: *const i32, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32,
    ) -> i32;
    fn eaf_water_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        row_h: *const i32, col_h: *const i32, maxa0: *const i32, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
    ) -> i32;
    fn eaf_water_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i32, lenb: *const i32,
        row_h: *const i32, col_h: *const i32, maxa0: *const i32, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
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

pub fn needle_inner(
    isa: Isa, q: &Query, prof: &[i32], lenb: &[i32], maxlenb: usize, nb: &NeedleBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<[i32; 3]> {
    let lanes = isa.lanes();
    let f = match isa {
        Isa::Avx512 => eaf_needle_avx512,
        Isa::Avx2 => eaf_needle_avx2,
        Isa::Scalar => {
            return crate::kernels::needle_inner_scalar(q, prof, lenb, lanes, maxlenb, nb, p, trace);
        }
    };
    let mut fin = vec![0i32; lanes * 3];
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            nb.col0.as_ptr(), nb.row0.as_ptr(), p.go, p.ge, p.ego, p.ege, p.thr,
            trace.as_mut_ptr(), fin.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD needle kernel");
    (0..lanes).map(|l| [fin[l * 3], fin[l * 3 + 1], fin[l * 3 + 2]]).collect()
}

pub fn water_inner(
    isa: Isa, q: &Query, prof: &[i32], lenb: &[i32], maxlenb: usize, wb: &mut WaterBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<i32> {
    let lanes = isa.lanes();
    let f = match isa {
        Isa::Avx512 => eaf_water_avx512,
        Isa::Avx2 => eaf_water_avx2,
        Isa::Scalar => {
            return crate::kernels::water_inner_scalar(q, prof, lenb, lanes, maxlenb, wb, p, trace);
        }
    };
    let mut ret = vec![0i32; lanes];
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            wb.row_h.as_ptr(), wb.col_h.as_ptr(), wb.maxa0.as_ptr(), p.go, p.ge,
            trace.as_mut_ptr(), ret.as_mut_ptr(), wb.best.as_mut_ptr(), wb.best_y.as_mut_ptr(), wb.best_x.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD water kernel");
    ret
}

// ------------------------------------------------------------ 16-bit lanes

extern "C" {
    fn eaf_needle16_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        col0: *const i16, row0: *const i16, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32,
    ) -> i32;
    fn eaf_needle16_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        col0: *const i16, row0: *const i16, go: i32, ge: i32, ego: i32, ege: i32, thr: i32,
        trace: *mut u8, fin: *mut i32,
    ) -> i32;
    fn eaf_water16_avx512(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        row_h: *const i16, col_h: *const i16, maxa0: *const i16, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
    ) -> i32;
    fn eaf_water16_avx2(
        lena: i32, maxlenb: i32, arow: *const u8, prof: *const i16, lenb: *const i32,
        row_h: *const i16, col_h: *const i16, maxa0: *const i16, go: i32, ge: i32,
        trace: *mut u8, ret: *mut i32, best: *mut i32, best_y: *mut i32, best_x: *mut i32,
    ) -> i32;
}

impl Isa {
    /// Lanes of the 16-bit kernels, None when the ISA has none.
    pub fn lanes16(&self) -> Option<usize> {
        match self {
            Isa::Avx512 => Some(32),
            Isa::Avx2 => Some(16),
            Isa::Scalar => None,
        }
    }
}

/// Narrows values the caller has proven to fit (see engine::i16_ok).
fn narrow(v: &[i32]) -> Vec<i16> {
    v.iter()
        .map(|&x| {
            debug_assert!(x >= i16::MIN as i32 && x <= i16::MAX as i32);
            x as i16
        })
        .collect()
}

pub fn needle_inner16(
    isa: Isa, q: &Query, prof: &[i16], lenb: &[i32], maxlenb: usize, nb: &NeedleBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<[i32; 3]> {
    let lanes = isa.lanes16().expect("16-bit kernel on scalar ISA");
    let f = match isa {
        Isa::Avx512 => eaf_needle16_avx512,
        _ => eaf_needle16_avx2,
    };
    let (col0, row0) = (narrow(&nb.col0), narrow(&nb.row0));
    let mut fin = vec![0i32; lanes * 3];
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            col0.as_ptr(), row0.as_ptr(), p.go, p.ge, p.ego, p.ege, p.thr,
            trace.as_mut_ptr(), fin.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD needle16 kernel");
    (0..lanes).map(|l| [fin[l * 3], fin[l * 3 + 1], fin[l * 3 + 2]]).collect()
}

pub fn water_inner16(
    isa: Isa, q: &Query, prof: &[i16], lenb: &[i32], maxlenb: usize, wb: &mut WaterBorders, p: &IntParams, trace: &mut [u8],
) -> Vec<i32> {
    let lanes = isa.lanes16().expect("16-bit kernel on scalar ISA");
    let f = match isa {
        Isa::Avx512 => eaf_water16_avx512,
        _ => eaf_water16_avx2,
    };
    let (row_h, col_h, maxa0) = (narrow(&wb.row_h), narrow(&wb.col_h), narrow(&wb.maxa0));
    let mut ret = vec![0i32; lanes];
    let rc = unsafe {
        f(
            q.codes.len() as i32, maxlenb as i32, q.arow.as_ptr(), prof.as_ptr(), lenb.as_ptr(),
            row_h.as_ptr(), col_h.as_ptr(), maxa0.as_ptr(), p.go, p.ge,
            trace.as_mut_ptr(), ret.as_mut_ptr(), wb.best.as_mut_ptr(), wb.best_y.as_mut_ptr(), wb.best_x.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "out of memory in SIMD water16 kernel");
    ret
}

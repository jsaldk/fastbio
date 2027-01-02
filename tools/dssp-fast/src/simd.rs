//! Runtime-dispatched C SIMD kernels (AVX-512F -> AVX2 -> scalar; never
//! compiled with -march=native).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Scalar,
    Avx2,
    Avx512,
}

extern "C" {
    fn dssp_cpu_level() -> i32;
}

impl Kernel {
    /// every level this CPU can run, lowest first
    pub fn available() -> Vec<Kernel> {
        let hw = unsafe { dssp_cpu_level() };
        [Kernel::Scalar, Kernel::Avx2, Kernel::Avx512].into_iter().take(hw.clamp(0, 2) as usize + 1).collect()
    }

    pub fn detect() -> Kernel {
        let forced = std::env::var("DSSP_FAST_SIMD").unwrap_or_default();
        let hw = match unsafe { dssp_cpu_level() } {
            2 => Kernel::Avx512,
            1 => Kernel::Avx2,
            _ => Kernel::Scalar,
        };
        let want = match forced.as_str() {
            "scalar" => Kernel::Scalar,
            "avx2" => Kernel::Avx2,
            "avx512" => Kernel::Avx512,
            _ => hw,
        };
        // never pick a level the CPU lacks
        let rank = |k: Kernel| match k {
            Kernel::Scalar => 0,
            Kernel::Avx2 => 1,
            Kernel::Avx512 => 2,
        };
        if rank(want) <= rank(hw) {
            want
        } else {
            hw
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Scalar => "scalar",
            Kernel::Avx2 => "avx2",
            Kernel::Avx512 => "avx512f",
        }
    }
}

extern "C" {
    fn dssp_gather_scalar(ax: f64, ay: f64, az: f64, ra1: f64, xs: *const f64, ys: *const f64, zs: *const f64, rb1: *const f64, rrb: *const f64, s: i32, e: i32, ox: *mut f64, oy: *mut f64, oz: *mut f64, orr: *mut f64, od: *mut f64, n: i32) -> i32;
    fn dssp_gather_f32_avx2(ax: f64, ay: f64, az: f64, ra1: f64, axf: f32, ayf: f32, azf: f32, xsf: *const f32, ysf: *const f32, zsf: *const f32, rb1f: *const f32, rrbf: *const f32, xs: *const f64, ys: *const f64, zs: *const f64, rb1: *const f64, s: i32, e: i32, cap: i32, oxf: *mut f32, oyf: *mut f32, ozf: *mut f32, orrf: *mut f32, odf: *mut f32, oidx: *mut u32) -> i32;
    fn dssp_gather_f32_avx512(ax: f64, ay: f64, az: f64, ra1: f64, axf: f32, ayf: f32, azf: f32, xsf: *const f32, ysf: *const f32, zsf: *const f32, rb1f: *const f32, rrbf: *const f32, xs: *const f64, ys: *const f64, zs: *const f64, rb1: *const f64, s: i32, e: i32, cap: i32, oxf: *mut f32, oyf: *mut f32, ozf: *mut f32, orrf: *mut f32, odf: *mut f32, oidx: *mut u32) -> i32;
}

/// append candidates from sorted atoms [s, e) to the scratch arrays (capacity reserved by caller)
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gather(k: Kernel, a: [f64; 3], ra1: f64, af: [f32; 3], p: &crate::surface::Prepared, s: usize, e: usize, sc: &mut crate::surface::Scratch, n: usize) -> usize {
    unsafe {
        match k {
            Kernel::Scalar => dssp_gather_scalar(
                a[0], a[1], a[2], ra1,
                p.xs.as_ptr(), p.ys.as_ptr(), p.zs.as_ptr(), p.r1.as_ptr(), p.rr.as_ptr(),
                s as i32, e as i32,
                sc.cx.as_mut_ptr(), sc.cy.as_mut_ptr(), sc.cz.as_mut_ptr(), sc.crr.as_mut_ptr(), sc.cd.as_mut_ptr(),
                n as i32,
            ) as usize,
            Kernel::Avx2 => dssp_gather_f32_avx2(
                a[0], a[1], a[2], ra1,
                af[0], af[1], af[2],
                p.xs_f.as_ptr(), p.ys_f.as_ptr(), p.zs_f.as_ptr(), p.r1_f.as_ptr(), p.rr_f.as_ptr(),
                p.xs.as_ptr(), p.ys.as_ptr(), p.zs.as_ptr(), p.r1.as_ptr(),
                s as i32, e as i32, sc.cxf.len() as i32,
                sc.cxf.as_mut_ptr(), sc.cyf.as_mut_ptr(), sc.czf.as_mut_ptr(), sc.crrf.as_mut_ptr(), sc.cdf.as_mut_ptr(), sc.cidx.as_mut_ptr(),
            ) as usize,
            Kernel::Avx512 => dssp_gather_f32_avx512(
                a[0], a[1], a[2], ra1,
                af[0], af[1], af[2],
                p.xs_f.as_ptr(), p.ys_f.as_ptr(), p.zs_f.as_ptr(), p.r1_f.as_ptr(), p.rr_f.as_ptr(),
                p.xs.as_ptr(), p.ys.as_ptr(), p.zs.as_ptr(), p.r1.as_ptr(),
                s as i32, e as i32, sc.cxf.len() as i32,
                sc.cxf.as_mut_ptr(), sc.cyf.as_mut_ptr(), sc.czf.as_mut_ptr(), sc.crrf.as_mut_ptr(), sc.cdf.as_mut_ptr(), sc.cidx.as_mut_ptr(),
            ) as usize,
        }
    }
}


#[repr(C)]
struct DotsC {
    x: *const f64,
    y: *const f64,
    z: *const f64,
    live: *const u8,
    nblk: i32,
    ux: *const f32,
    uy: *const f32,
    uz: *const f32,
    r: f64,
    cosb: f64,
    sinb: f64,
    xf: *const f32,
    yf: *const f32,
    zf: *const f32,
}

extern "C" {
    fn dssp_count_free3_scalar(d: *const DotsC, cx: *const f64, cy: *const f64, cz: *const f64, rr: *const f64, cd: *const f64, nc: i32) -> i32;
    fn dssp_count_free3_f32_avx2(d: *const DotsC, ax: f64, ay: f64, az: f64, nb_x: *const f64, nb_y: *const f64, nb_z: *const f64, nb_rr: *const f64, cxf: *const f32, cyf: *const f32, czf: *const f32, rrf: *const f32, cdf: *const f32, cidx: *const u32, nc: i32) -> i32;
    fn dssp_count_free3_f32_avx512(d: *const DotsC, ax: f64, ay: f64, az: f64, nb_x: *const f64, nb_y: *const f64, nb_z: *const f64, nb_rr: *const f64, cxf: *const f32, cyf: *const f32, czf: *const f32, rrf: *const f32, cdf: *const f32, cidx: *const u32, nc: i32) -> i32;
}

#[inline]
pub fn count_free3(k: Kernel, d: &crate::surface::Dots, class: usize, a: [f64; 3], nb: &crate::surface::Prepared, sc: &crate::surface::Scratch, n: usize) -> u32 {
    let (dx, dy, dz) = d.table(class);
    let (fx, fy, fz) = d.table_f32(class);
    let dc = DotsC {
        x: dx.as_ptr(),
        y: dy.as_ptr(),
        z: dz.as_ptr(),
        live: d.live.as_ptr(),
        nblk: crate::surface::NBLK as i32,
        ux: d.ux.as_ptr(),
        uy: d.uy.as_ptr(),
        uz: d.uz.as_ptr(),
        r: d.radius[class],
        cosb: d.cosb,
        sinb: d.sinb,
        xf: fx.as_ptr(),
        yf: fy.as_ptr(),
        zf: fz.as_ptr(),
    };
    unsafe {
        match k {
            Kernel::Scalar => dssp_count_free3_scalar(&dc, sc.cx.as_ptr(), sc.cy.as_ptr(), sc.cz.as_ptr(), sc.crr.as_ptr(), sc.cd.as_ptr(), n as i32) as u32,
            Kernel::Avx2 => dssp_count_free3_f32_avx2(
                &dc, a[0], a[1], a[2],
                nb.xs.as_ptr(), nb.ys.as_ptr(), nb.zs.as_ptr(), nb.rr.as_ptr(),
                sc.cxf.as_ptr(), sc.cyf.as_ptr(), sc.czf.as_ptr(), sc.crrf.as_ptr(), sc.cdf.as_ptr(), sc.cidx.as_ptr(), n as i32,
            ) as u32,
            Kernel::Avx512 => dssp_count_free3_f32_avx512(
                &dc, a[0], a[1], a[2],
                nb.xs.as_ptr(), nb.ys.as_ptr(), nb.zs.as_ptr(), nb.rr.as_ptr(),
                sc.cxf.as_ptr(), sc.cyf.as_ptr(), sc.czf.as_ptr(), sc.crrf.as_ptr(), sc.cdf.as_ptr(), sc.cidx.as_ptr(), n as i32,
            ) as u32,
        }
    }
}

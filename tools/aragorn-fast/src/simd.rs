use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

extern "C" {
    fn af_simd_level() -> c_int;
    fn af_simd_name() -> *const c_char;
    fn af_revcomp(src: *const u8, dst: *mut u8, n: usize);
    fn af_find_tstems(
        seq: *const u8,
        lseq: usize,
        loffset: usize,
        roffset: usize,
        is_tmrna: c_int,
        thresh1: u8,
        thresh2: f64,
        out_pos: *mut u32,
        out_stem: *mut i32,
        out_loop: *mut i32,
        out_energy: *mut f64,
        max_out: usize,
    ) -> usize;
    fn af_find_astem5(
        seq: *const u8,
        start: usize,
        end_incl: usize,
        astem3: *const u8,
        n3: c_int,
        scan_thresh: u8,
        energy_thresh: f64,
        out_pos: *mut u32,
        out_energy: *mut f64,
        max_out: usize,
    ) -> usize;
    fn af_find_cstem5_scored(
        seq: *const u8,
        start: usize,
        end_excl: usize,
        cpos: *const u8,
        sc_c: usize,
        min_energy: f64,
        out_pos: *mut u32,
        out_stem: *mut i32,
        out_loop: *mut i32,
        out_energy: *mut f64,
        max_out: usize,
    ) -> usize;
    fn af_find_resume_candidates(
        seq: *const u8,
        start: usize,
        end_excl: usize,
        thresh: u8,
        out_pos: *mut u32,
        out_c: *mut u8,
        max_out: usize,
    ) -> usize;
    fn af_eval_tmrna_cstem(
        seq: *const u8,
        sa: usize,
        tpos: usize,
        min_c_energy: f64,
        out_energy: *mut f64,
        out_var: *mut i32,
        out_dloop: *mut i32,
    ) -> c_int;
}

pub fn simd_level() -> i32 {
    unsafe { af_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe {
        CStr::from_ptr(af_simd_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline]
pub fn revcomp(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe {
        af_revcomp(src.as_ptr(), dst.as_mut_ptr(), src.len());
    }
}

#[inline]
pub fn find_tstems(
    seq: &[u8],
    lseq: usize,
    loffset: usize,
    roffset: usize,
    is_tmrna: bool,
    thresh1: u8,
    thresh2: f64,
    out_pos: &mut [u32],
    out_stem: &mut [i32],
    out_loop: &mut [i32],
    out_energy: &mut [f64],
) -> usize {
    let max_out = out_pos
        .len()
        .min(out_stem.len())
        .min(out_loop.len())
        .min(out_energy.len());
    unsafe {
        af_find_tstems(
            seq.as_ptr(),
            lseq,
            loffset,
            roffset,
            if is_tmrna { 1 } else { 0 },
            thresh1,
            thresh2,
            out_pos.as_mut_ptr(),
            out_stem.as_mut_ptr(),
            out_loop.as_mut_ptr(),
            out_energy.as_mut_ptr(),
            max_out,
        )
    }
}

#[inline]
pub fn find_astem5(
    seq: &[u8],
    start: usize,
    end_incl: usize,
    astem3: &[u8],
    scan_thresh: u8,
    energy_thresh: f64,
    out_pos: &mut [u32],
    out_energy: &mut [f64],
) -> usize {
    if end_incl < start {
        return 0;
    }
    let n3 = astem3.len();
    debug_assert!(end_incl + n3 + 64 <= seq.len());
    let max_out = out_pos.len().min(out_energy.len());
    unsafe {
        af_find_astem5(
            seq.as_ptr(),
            start,
            end_incl,
            astem3.as_ptr(),
            n3 as c_int,
            scan_thresh,
            energy_thresh,
            out_pos.as_mut_ptr(),
            out_energy.as_mut_ptr(),
            max_out,
        )
    }
}

#[inline]
pub fn find_cstem5_scored(
    seq: &[u8],
    start: usize,
    end_excl: usize,
    cpos: &[u8; 5],
    sc_c: usize,
    min_energy: f64,
    out_pos: &mut [u32],
    out_stem: &mut [i32],
    out_loop: &mut [i32],
    out_energy: &mut [f64],
) -> usize {
    if end_excl < start + 5 {
        return 0;
    }
    let max_out = out_pos
        .len()
        .min(out_stem.len())
        .min(out_loop.len())
        .min(out_energy.len());
    unsafe {
        af_find_cstem5_scored(
            seq.as_ptr(),
            start,
            end_excl,
            cpos.as_ptr(),
            sc_c,
            min_energy,
            out_pos.as_mut_ptr(),
            out_stem.as_mut_ptr(),
            out_loop.as_mut_ptr(),
            out_energy.as_mut_ptr(),
            max_out,
        )
    }
}

#[inline]
pub fn find_resume_candidates(
    seq: &[u8],
    start: usize,
    end_excl: usize,
    thresh: u8,
    out_pos: &mut [u32],
    out_c: &mut [u8],
) -> usize {
    if end_excl <= start + 7 {
        return 0;
    }
    debug_assert!(end_excl + 64 <= seq.len());
    let max_out = out_pos.len().min(out_c.len());
    unsafe {
        af_find_resume_candidates(
            seq.as_ptr(),
            start,
            end_excl,
            thresh,
            out_pos.as_mut_ptr(),
            out_c.as_mut_ptr(),
            max_out,
        )
    }
}

#[inline]
pub fn eval_tmrna_cstem(
    seq: &[u8],
    sa: usize,
    tpos: usize,
    min_c_energy: f64,
) -> Option<(f64, i32, i32)> {
    let mut energy = 0.0f64;
    let mut var = 3i32;
    let mut dloop = 13i32;
    let ok = unsafe {
        af_eval_tmrna_cstem(
            seq.as_ptr(),
            sa,
            tpos,
            min_c_energy,
            &mut energy,
            &mut var,
            &mut dloop,
        )
    };
    if ok != 0 {
        Some((energy, var, dloop))
    } else {
        None
    }
}

//! Safe Rust FFI wrappers to C11 AVX-512 / AVX2 / scalar kernels.

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mm2ChainParams {
    pub max_dist_x: i32,
    pub max_dist_y: i32,
    pub bw: i32,
    pub max_iter: i32,
    pub avg_span_num: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mm2AlignParams {
    pub match_a: i32,
    pub mismatch_b: i32,
    pub ambig: i32,
    pub o1: i32,
    pub e1: i32,
    pub o2: i32,
    pub e2: i32,
    pub zdrop: i32,
    pub end_bonus: i32,
    pub band: i32,
    pub mode: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mm2AlignResult {
    pub score: i32,
    pub max_q: i32,
    pub max_t: i32,
    pub n_cigar: i32,
    pub zdropped: i32,
}

extern "C" {
    fn mm2_cpu_isa_level() -> i32;
    fn mm2_set_force_isa(level: i32);

    fn mm2_chain_dp_scalar(
        rid_rev: *const u64,
        x: *const i32,
        y: *const i32,
        w: *const i32,
        n: i32,
        p: *const Mm2ChainParams,
        out_f: *mut i32,
        out_p: *mut i32,
    );
    fn mm2_chain_dp_avx2(
        rid_rev: *const u64,
        x: *const i32,
        y: *const i32,
        w: *const i32,
        n: i32,
        p: *const Mm2ChainParams,
        out_f: *mut i32,
        out_p: *mut i32,
    );
    fn mm2_chain_dp_avx512(
        rid_rev: *const u64,
        x: *const i32,
        y: *const i32,
        w: *const i32,
        n: i32,
        p: *const Mm2ChainParams,
        out_f: *mut i32,
        out_p: *mut i32,
    );
    fn mm2_chain_dp(
        rid_rev: *const u64,
        x: *const i32,
        y: *const i32,
        w: *const i32,
        n: i32,
        p: *const Mm2ChainParams,
        out_f: *mut i32,
        out_p: *mut i32,
    );

    fn mm2_ksw2_extd2_scalar(
        q: *const u8,
        qlen: i32,
        t: *const u8,
        tlen: i32,
        p: *const Mm2AlignParams,
        dp_buf: *mut i32,
        t_rev: *mut u8,
        tb_buf: *mut u8,
        cigar_out: *mut u32,
        res: *mut Mm2AlignResult,
    );
    fn mm2_ksw2_extd2_avx2(
        q: *const u8,
        qlen: i32,
        t: *const u8,
        tlen: i32,
        p: *const Mm2AlignParams,
        dp_buf: *mut i32,
        t_rev: *mut u8,
        tb_buf: *mut u8,
        cigar_out: *mut u32,
        res: *mut Mm2AlignResult,
    );
    fn mm2_ksw2_extd2_avx512(
        q: *const u8,
        qlen: i32,
        t: *const u8,
        tlen: i32,
        p: *const Mm2AlignParams,
        dp_buf: *mut i32,
        t_rev: *mut u8,
        tb_buf: *mut u8,
        cigar_out: *mut u32,
        res: *mut Mm2AlignResult,
    );
    fn mm2_ksw2_extd2(
        q: *const u8,
        qlen: i32,
        t: *const u8,
        tlen: i32,
        p: *const Mm2AlignParams,
        dp_buf: *mut i32,
        t_rev: *mut u8,
        tb_buf: *mut u8,
        cigar_out: *mut u32,
        res: *mut Mm2AlignResult,
    );
}

pub fn cpu_isa_level() -> i32 {
    unsafe { mm2_cpu_isa_level() }
}

pub fn cpu_isa_name() -> &'static str {
    match cpu_isa_level() {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

pub fn set_force_isa(level: i32) {
    unsafe { mm2_set_force_isa(level) }
}

pub fn chain_dp_dispatched(
    rid_rev: &[u64],
    x: &[i32],
    y: &[i32],
    w: &[i32],
    params: &Mm2ChainParams,
    out_f: &mut [i32],
    out_p: &mut [i32],
) {
    let n = rid_rev.len();
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(y.len(), n);
    debug_assert_eq!(w.len(), n);
    debug_assert_eq!(out_f.len(), n);
    debug_assert_eq!(out_p.len(), n);
    if n == 0 {
        return;
    }
    unsafe {
        mm2_chain_dp(
            rid_rev.as_ptr(),
            x.as_ptr(),
            y.as_ptr(),
            w.as_ptr(),
            n as i32,
            params as *const Mm2ChainParams,
            out_f.as_mut_ptr(),
            out_p.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn chain_dp_with_isa(
    isa: i32,
    rid_rev: &[u64],
    x: &[i32],
    y: &[i32],
    w: &[i32],
    params: &Mm2ChainParams,
    out_f: &mut [i32],
    out_p: &mut [i32],
) {
    let n = rid_rev.len();
    if n == 0 {
        return;
    }
    unsafe {
        match isa {
            2 => mm2_chain_dp_avx512(
                rid_rev.as_ptr(),
                x.as_ptr(),
                y.as_ptr(),
                w.as_ptr(),
                n as i32,
                params,
                out_f.as_mut_ptr(),
                out_p.as_mut_ptr(),
            ),
            1 => mm2_chain_dp_avx2(
                rid_rev.as_ptr(),
                x.as_ptr(),
                y.as_ptr(),
                w.as_ptr(),
                n as i32,
                params,
                out_f.as_mut_ptr(),
                out_p.as_mut_ptr(),
            ),
            _ => mm2_chain_dp_scalar(
                rid_rev.as_ptr(),
                x.as_ptr(),
                y.as_ptr(),
                w.as_ptr(),
                n as i32,
                params,
                out_f.as_mut_ptr(),
                out_p.as_mut_ptr(),
            ),
        }
    }
}

/// Reusable per-thread scratch workspace for zero-allocation KSW2 banded DP.
#[derive(Default)]
pub struct AlignScratch {
    pub dp_buf: Vec<i32>,
    pub t_rev: Vec<u8>,
    pub tb_buf: Vec<u8>,
    pub cigar: Vec<u32>,
}

#[inline]
pub fn compute_band_stride(qlen: usize, tlen: usize, band: i32, mode: i32) -> (i32, i32, usize) {
    let ql = qlen as i32;
    let tl = tlen as i32;
    let (mut k_min, mut k_max) = if mode == 0 {
        let diff = tl - ql;
        (diff.min(0) - band, diff.max(0) + band)
    } else {
        (-band, band)
    };
    if k_min < -ql {
        k_min = -ql;
    }
    if k_max > tl {
        k_max = tl;
    }
    let diag_stride = (((k_max - k_min) >> 1) + 2) as usize;
    (k_min, k_max, diag_stride)
}

impl AlignScratch {
    pub fn ensure(&mut self, qlen: usize, tlen: usize, band: i32, mode: i32) {
        let need_dp = 16 * (qlen + 8);
        if self.dp_buf.len() < need_dp {
            self.dp_buf.resize(need_dp, 0);
        }
        let need_trev = tlen + 32;
        if self.t_rev.len() < need_trev {
            self.t_rev.resize(need_trev, 0);
        }
        let (_, _, diag_stride) = compute_band_stride(qlen, tlen, band, mode);
        let need_tb = (qlen + tlen + 2) * diag_stride + 32;
        if self.tb_buf.len() < need_tb {
            self.tb_buf.resize(need_tb, 0);
        }
        let need_cigar = qlen + tlen + 4;
        if self.cigar.len() < need_cigar {
            self.cigar.resize(need_cigar, 0);
        }
    }

    pub fn align(
        &mut self,
        q: &[u8],
        t: &[u8],
        params: &Mm2AlignParams,
    ) -> (Mm2AlignResult, &[u32]) {
        self.ensure(q.len(), t.len(), params.band, params.mode);
        let mut res = Mm2AlignResult::default();
        unsafe {
            mm2_ksw2_extd2(
                q.as_ptr(),
                q.len() as i32,
                t.as_ptr(),
                t.len() as i32,
                params,
                self.dp_buf.as_mut_ptr(),
                self.t_rev.as_mut_ptr(),
                self.tb_buf.as_mut_ptr(),
                self.cigar.as_mut_ptr(),
                &mut res,
            );
        }
        let n_cigar = res.n_cigar.max(0) as usize;
        (res, &self.cigar[..n_cigar])
    }

    pub fn align_with_isa(
        &mut self,
        isa: i32,
        q: &[u8],
        t: &[u8],
        params: &Mm2AlignParams,
    ) -> (Mm2AlignResult, &[u32]) {
        self.ensure(q.len(), t.len(), params.band, params.mode);
        let mut res = Mm2AlignResult::default();
        unsafe {
            match isa {
                2 => mm2_ksw2_extd2_avx512(
                    q.as_ptr(),
                    q.len() as i32,
                    t.as_ptr(),
                    t.len() as i32,
                    params,
                    self.dp_buf.as_mut_ptr(),
                    self.t_rev.as_mut_ptr(),
                    self.tb_buf.as_mut_ptr(),
                    self.cigar.as_mut_ptr(),
                    &mut res,
                ),
                1 => mm2_ksw2_extd2_avx2(
                    q.as_ptr(),
                    q.len() as i32,
                    t.as_ptr(),
                    t.len() as i32,
                    params,
                    self.dp_buf.as_mut_ptr(),
                    self.t_rev.as_mut_ptr(),
                    self.tb_buf.as_mut_ptr(),
                    self.cigar.as_mut_ptr(),
                    &mut res,
                ),
                _ => mm2_ksw2_extd2_scalar(
                    q.as_ptr(),
                    q.len() as i32,
                    t.as_ptr(),
                    t.len() as i32,
                    params,
                    self.dp_buf.as_mut_ptr(),
                    self.t_rev.as_mut_ptr(),
                    self.tb_buf.as_mut_ptr(),
                    self.cigar.as_mut_ptr(),
                    &mut res,
                ),
            }
        }
        let n_cigar = res.n_cigar.max(0) as usize;
        (res, &self.cigar[..n_cigar])
    }
}

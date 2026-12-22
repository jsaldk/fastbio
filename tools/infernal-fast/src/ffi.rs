//! FFI bindings to the C SIMD kernels (`csrc/`) and modular backend abstraction.

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SsvHitRaw {
    pub start: i32,
    pub end: i32,
    pub max_u8: u8,
}

#[repr(C)]
pub struct P7F32ProfRaw {
    pub m_states: i32,
    pub q_vecs: i32,
    pub width: i32,
    pub glocal: i32,
    pub x_nn: f32,
    pub x_nb: f32,
    pub x_ec: f32,
    pub x_ej: f32,
    pub x_cc: f32,
    pub x_ct: f32,
    pub x_jj: f32,
    pub x_jb: f32,
    pub tp_mm: *const f32,
    pub tp_im: *const f32,
    pub tp_dm: *const f32,
    pub tp_bm: *const f32,
    pub tp_mi: *const f32,
    pub tp_ii: *const f32,
    pub tp_md: *const f32,
    pub tp_dd: *const f32,
    pub tp_me: *const f32,
    pub em: *const f32,
    pub ei: *const f32,
    pub bp_mm: *const f32,
    pub bp_im: *const f32,
    pub bp_dm: *const f32,
    pub bp_md: *const f32,
    pub bp_dd: *const f32,
    pub valid_mask: *const f32,
}

#[repr(C)]
pub struct P7I16ProfRaw {
    pub m_states: i32,
    pub q_vecs: i32,
    pub width: i32,
    pub scale_nats: f32,
    pub l_nn: f32,
    pub l_nb: f32,
    pub l_ec: f32,
    pub l_ej: f32,
    pub l_cc: f32,
    pub l_ct: f32,
    pub l_jj: f32,
    pub l_jb: f32,
    pub tp_mm: *const i16,
    pub tp_im: *const i16,
    pub tp_dm: *const i16,
    pub tp_bm: *const i16,
    pub tp_mi: *const i16,
    pub tp_ii: *const i16,
    pub tp_md: *const i16,
    pub tp_dd: *const i16,
    pub em: *const i16,
    pub ei: *const i16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RowBandRaw {
    pub off: u32,
    pub dlo: u16,
    pub dhi: u16,
}

#[repr(C)]
pub struct CmBandsRaw {
    pub jmin: *const i32,
    pub jmax: *const i32,
    pub state_row_base: *const u32,
    pub rows: *const RowBandRaw,
}

#[repr(C)]
pub struct CmDpModelRaw {
    pub m: i32,
    pub sttype: *const u8,
    pub cfirst: *const i32,
    pub cnum: *const i32,
    pub tsc: *const f32,
    pub esc_singlet: *const f32,
    pub esc_pair_r: *const f32,
    pub endsc: *const f32,
    pub begin_v: *const i32,
    pub begin_sc: *const f32,
    pub n_begin: i32,
    pub el_selfsc: f32,
    pub root_scale: f32,
}

pub const ISA_SCALAR: i32 = 0;
pub const ISA_AVX2: i32 = 1;
pub const ISA_AVX512: i32 = 2;

extern "C" {
    pub fn ifast_detect_isa() -> i32;
    pub fn ifast_isa_name(isa: i32) -> *const std::os::raw::c_char;

    pub fn ifast_ssv_scan(
        isa: i32,
        seq: *const u8,
        seq_len: usize,
        rbv: *const u8,
        m_states: i32,
        q_vecs: i32,
        bias_b: u8,
        thresh_u8: u8,
        win_pad_left: i32,
        win_pad_right: i32,
        out_hits: *mut SsvHitRaw,
        max_hits: usize,
    ) -> usize;

    pub fn ifast_p7_forward(
        isa: i32,
        prof: *const P7F32ProfRaw,
        seq: *const u8,
        seq_len: usize,
        out_m_rows: *mut f32,
        out_i_rows: *mut f32,
        out_d_rows: *mut f32,
        out_scales: *mut f32,
        out_x_rows: *mut f32,
    ) -> f32;

    pub fn ifast_p7_backward_posterior(
        isa: i32,
        prof: *const P7F32ProfRaw,
        seq: *const u8,
        seq_len: usize,
        fwd_m_rows: *const f32,
        fwd_i_rows: *const f32,
        fwd_d_rows: *const f32,
        fwd_scales: *const f32,
        fwd_x_rows: *const f32,
        out_post_m: *mut f32,
        out_post_i: *mut f32,
        out_post_b: *mut f32,
        out_post_e: *mut f32,
        out_compo_counts: *mut f32,
    );

    pub fn ifast_p7_viterbi(
        isa: i32,
        prof: *const P7F32ProfRaw,
        seq: *const u8,
        seq_len: usize,
    ) -> f32;

    pub fn ifast_p7_viterbi_i16(
        isa: i32,
        prof: *const P7I16ProfRaw,
        seq: *const u8,
        seq_len: usize,
    ) -> f32;

    pub fn ifast_cm_dp(
        isa: i32,
        cm: *const CmDpModelRaw,
        bands: *const CmBandsRaw,
        seq: *const u8,
        env_len: i32,
        glocal: i32,
        is_inside: i32,
        alpha: *mut f32,
        out_best_i: *mut i32,
        out_best_j: *mut i32,
    ) -> f32;

    pub fn ifast_cm_cyk_relax(isa: i32, dst: *mut f32, src: *const f32, add_val: f32, n: usize);
    pub fn ifast_cm_inside_relax(isa: i32, dst: *mut f32, src: *const f32, add_val: f32, n: usize);
    pub fn ifast_cm_add_emit_vec(isa: i32, dst: *mut f32, emit_vec: *const f32, n: usize);
}

/// Active compute backend descriptor (clean seam for future CUDA backend).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    Cpu(i32),
}

impl ComputeDevice {
    pub fn detect_cpu() -> Self {
        let isa = unsafe { ifast_detect_isa() };
        Self::Cpu(isa)
    }

    pub fn isa(self) -> i32 {
        match self {
            Self::Cpu(isa) => isa,
        }
    }

    pub fn ssv_width(self) -> usize {
        match self.isa() {
            ISA_AVX512 => 64,
            ISA_AVX2 => 32,
            _ => 1,
        }
    }

    pub fn i16_width(self) -> usize {
        match self.isa() {
            ISA_AVX512 => 32,
            ISA_AVX2 => 16,
            _ => 1,
        }
    }

    pub fn f32_width(self) -> usize {
        match self.isa() {
            ISA_AVX512 => 16,
            ISA_AVX2 => 8,
            _ => 1,
        }
    }

    pub fn description(self) -> String {
        let ptr = unsafe { ifast_isa_name(self.isa()) };
        if ptr.is_null() {
            "Unknown".to_string()
        } else {
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }
}

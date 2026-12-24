//! Safe Rust FFI wrappers around C11 AVX-512 / AVX2 / scalar SIMD kernels.

pub const SIMD_SCALAR: i32 = 0;
pub const SIMD_AVX2: i32 = 1;
pub const SIMD_AVX512: i32 = 2;

pub const Q_BLOCK_MAX: usize = 4096;
pub const CPU_SUPER_MAX: usize = 61440;
pub const CPU_DIAG_SIZE: usize = 65536;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawHsp {
    pub q_start: u32,
    pub q_end: u32,
    pub s_frame_idx: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub score: i32,
}

extern "C" {
    fn tblastx_simd_detect() -> i32;
    fn tblastx_simd_set_override(level: i32);
    fn tblastx_simd_active() -> i32;
    fn tblastx_simd_name(level: i32) -> *const std::os::raw::c_char;

    fn tblastx_translate_frame(
        nt: *const u8,
        nt_len: usize,
        frame: i32,
        codon_table64: *const u8,
        rc_scratch: *mut u8,
        out_aa: *mut u8,
    ) -> usize;

    fn tblastx_encode_words(
        s_seq: *const u8,
        s_len: usize,
        word_size: u32,
        out_words: *mut u16,
    ) -> usize;

    fn tblastx_scan_superblock(
        q_concat: *const u8,
        q_concat_len: u32,
        q_base: u32,
        offsets: *const u32,
        entries: *const u16,
        bitset: *const u32,
        s_seq: *const u8,
        s_len: u32,
        s_words: *const u16,
        n_words: u32,
        s_frame_idx: u32,
        word_size: u32,
        window_size: i32,
        xdrop_raw: i32,
        min_score: i32,
        mat26x26: *const i8,
        diag_buf: *mut u32,
        io_diag_base: *mut u32,
        out_hsps: *mut RawHsp,
        max_hsps: u32,
    ) -> u32;
}

pub fn detect_level() -> i32 {
    unsafe { tblastx_simd_detect() }
}

pub fn set_override(level: Option<i32>) {
    unsafe { tblastx_simd_set_override(level.unwrap_or(-1)) };
}

pub fn active_level() -> i32 {
    unsafe { tblastx_simd_active() }
}

pub fn level_name(level: i32) -> &'static str {
    unsafe {
        let p = tblastx_simd_name(level);
        std::ffi::CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

pub fn translate_frame(
    nt: &[u8],
    frame: i8,
    codon_table64: &[u8; 64],
    rc_scratch: &mut Vec<u8>,
    out_aa: &mut Vec<u8>,
) {
    let phase = (frame.unsigned_abs() - 1) as usize;
    if nt.len() < phase + 3 {
        out_aa.clear();
        return;
    }
    let n_codons = (nt.len() - phase) / 3;
    if frame < 0 && rc_scratch.len() < nt.len() {
        rc_scratch.resize(nt.len(), 0);
    }
    out_aa.resize(n_codons, 0);
    let wrote = unsafe {
        tblastx_translate_frame(
            nt.as_ptr(),
            nt.len(),
            frame as i32,
            codon_table64.as_ptr(),
            if frame < 0 { rc_scratch.as_mut_ptr() } else { std::ptr::null_mut() },
            out_aa.as_mut_ptr(),
        )
    };
    out_aa.truncate(wrote);
}

pub fn encode_words(s_seq: &[u8], word_size: u32, out_words: &mut Vec<u16>) -> usize {
    if s_seq.len() < word_size as usize {
        out_words.clear();
        return 0;
    }
    let n = s_seq.len() - word_size as usize + 1;
    out_words.resize(n, 0xFFFF);
    unsafe { tblastx_encode_words(s_seq.as_ptr(), s_seq.len(), word_size, out_words.as_mut_ptr()) }
}

#[allow(clippy::too_many_arguments)]
pub fn scan_superblock(
    q_concat: &[u8],
    q_base: u32,
    offsets: &[u32],
    entries: &[u16],
    bitset: &[u32],
    s_seq: &[u8],
    s_words: &[u16],
    s_frame_idx: u32,
    word_size: u32,
    window_size: i32,
    xdrop_raw: i32,
    min_score: i32,
    mat26x26: &[i8; 26 * 26],
    diag_buf: &mut [u32],
    diag_base: &mut u32,
    scratch_hsps: &mut Vec<RawHsp>,
    out_hsps: &mut Vec<RawHsp>,
) {
    debug_assert!(diag_buf.len() >= CPU_DIAG_SIZE);
    if scratch_hsps.len() < 256 {
        scratch_hsps.resize(
            256,
            RawHsp {
                q_start: 0,
                q_end: 0,
                s_frame_idx: 0,
                s_start: 0,
                s_end: 0,
                score: 0,
            },
        );
    }
    let mut cur_base = *diag_base;
    loop {
        let cap = scratch_hsps.len();
        let total = unsafe {
            tblastx_scan_superblock(
                q_concat.as_ptr(),
                q_concat.len() as u32,
                q_base,
                offsets.as_ptr(),
                entries.as_ptr(),
                bitset.as_ptr(),
                s_seq.as_ptr(),
                s_seq.len() as u32,
                s_words.as_ptr(),
                s_words.len() as u32,
                s_frame_idx,
                word_size,
                window_size,
                xdrop_raw,
                min_score,
                mat26x26.as_ptr(),
                diag_buf.as_mut_ptr(),
                &mut cur_base,
                scratch_hsps.as_mut_ptr(),
                cap as u32,
            )
        } as usize;
        if total <= cap {
            *diag_base = cur_base;
            out_hsps.extend_from_slice(&scratch_hsps[..total]);
            return;
        }
        // Overflow: force clean diag reset on retry so exact same state runs with bigger buffer
        cur_base = 0;
        let new_cap = total.next_power_of_two().max(cap * 2);
        scratch_hsps.resize(
            new_cap,
            RawHsp {
                q_start: 0,
                q_end: 0,
                s_frame_idx: 0,
                s_start: 0,
                s_end: 0,
                score: 0,
            },
        );
    }
}

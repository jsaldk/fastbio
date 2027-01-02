extern "C" {
    fn cw_simd_level() -> i32;
    fn cw_simd_lanes() -> i32;

    fn cw_pw_forward_scalar_i32(
        seq1: *const u8,
        n: i32,
        seq2: *const u8,
        m: i32,
        mat_i32: *const i32,
        gap_open: i32,
        gap_extend: i32,
        hh_buf: *mut i32,
        dd_buf: *mut i32,
        out_max_score: *mut i32,
        out_se1: *mut i32,
        out_se2: *mut i32,
    );

    fn cw_pw_forward_batch_i16(
        seq1: *const u8,
        n: i32,
        seq2_packed: *const u8,
        m_lens: *const i32,
        max_m: i32,
        mat_i16: *const i16,
        gap_open: *const i32,
        gap_extend: i32,
        hh_buf: *mut i32,
        dd_buf: *mut i32,
        out_max_score: *mut i32,
        out_se1: *mut i32,
        out_se2: *mut i32,
    );

    fn cw_pw_reverse_batch_i16(
        seq1: *const u8,
        se1: *const i32,
        max_se1: i32,
        seq2_rev_packed: *const u8,
        se2: *const i32,
        max_se2: i32,
        mat_i16: *const i16,
        gap_open: *const i32,
        gap_extend: i32,
        max_score: *const i32,
        hh_buf: *mut i32,
        dd_buf: *mut i32,
        out_sb1: *mut i32,
        out_sb2: *mut i32,
    );

    fn cw_pw_diff_mid_batch_i32(
        seq1_fwd_packed: *const u8,
        seq1_rev_packed: *const u8,
        seq2_fwd_packed: *const u8,
        seq2_rev_packed: *const u8,
        midi_vec: *const i32,
        rev_rows_vec: *const i32,
        n_vec: *const i32,
        max_midi: i32,
        max_rev_rows: i32,
        max_n: i32,
        tb_vec: *const i32,
        te_vec: *const i32,
        go_vec: *const i32,
        ge: i32,
        mat_i32: *const i32,
        hh_buf: *mut i32,
        dd_buf: *mut i32,
        rr_buf: *mut i32,
        ss_buf: *mut i32,
        out_midj: *mut i32,
        out_type: *mut i32,
    );

    fn cw_prf_score_matrix_i16(
        p1: *const i16,
        m: i32,
        p2: *const i16,
        n: i32,
        out: *mut i32,
    );

    fn cw_nj_scan_block_f64(
        row: *const f64,
        rsum: *const f64,
        len: i32,
        fnseqs2: f64,
        two_sumd: f64,
        djq: f64,
        out_min: *mut f64,
        out_idx: *mut i32,
    );
}

pub fn simd_level_name() -> &'static str {
    match unsafe { cw_simd_level() } {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

pub fn simd_lanes() -> usize {
    (unsafe { cw_simd_lanes() }).max(1) as usize
}

#[allow(clippy::too_many_arguments)]
pub fn pw_forward_scalar_i32(
    seq1: &[u8],
    n: usize,
    seq2: &[u8],
    m: usize,
    mat_i32: &[i32; 1024],
    gap_open: i32,
    gap_extend: i32,
    hh_buf: &mut [i32],
    dd_buf: &mut [i32],
) -> (i32, usize, usize) {
    debug_assert!(seq1.len() > n && seq2.len() > m);
    debug_assert!(hh_buf.len() > m && dd_buf.len() > m);
    let mut max_score = 0i32;
    let mut se1 = 0i32;
    let mut se2 = 0i32;
    unsafe {
        cw_pw_forward_scalar_i32(
            seq1.as_ptr(),
            n as i32,
            seq2.as_ptr(),
            m as i32,
            mat_i32.as_ptr(),
            gap_open,
            gap_extend,
            hh_buf.as_mut_ptr(),
            dd_buf.as_mut_ptr(),
            &mut max_score,
            &mut se1,
            &mut se2,
        );
    }
    (max_score, se1 as usize, se2 as usize)
}

#[allow(clippy::too_many_arguments)]
pub fn pw_forward_batch_i16(
    seq1: &[u8],
    n: usize,
    seq2_packed: &[u8],
    m_lens: &[i32],
    max_m: usize,
    mat_i16: &[i16; 1024],
    gap_open: &[i32],
    gap_extend: i32,
    hh_buf: &mut [i32],
    dd_buf: &mut [i32],
    out_max_score: &mut [i32],
    out_se1: &mut [i32],
    out_se2: &mut [i32],
) {
    let lanes = simd_lanes();
    debug_assert!(seq1.len() > n);
    debug_assert!(seq2_packed.len() >= (max_m + 1) * lanes);
    debug_assert!(hh_buf.len() >= (max_m + 1) * lanes && dd_buf.len() >= (max_m + 1) * lanes);
    unsafe {
        cw_pw_forward_batch_i16(
            seq1.as_ptr(),
            n as i32,
            seq2_packed.as_ptr(),
            m_lens.as_ptr(),
            max_m as i32,
            mat_i16.as_ptr(),
            gap_open.as_ptr(),
            gap_extend,
            hh_buf.as_mut_ptr(),
            dd_buf.as_mut_ptr(),
            out_max_score.as_mut_ptr(),
            out_se1.as_mut_ptr(),
            out_se2.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pw_reverse_batch_i16(
    seq1: &[u8],
    se1: &[i32],
    max_se1: usize,
    seq2_rev_packed: &[u8],
    se2: &[i32],
    max_se2: usize,
    mat_i16: &[i16; 1024],
    gap_open: &[i32],
    gap_extend: i32,
    max_score: &[i32],
    hh_buf: &mut [i32],
    dd_buf: &mut [i32],
    out_sb1: &mut [i32],
    out_sb2: &mut [i32],
) {
    let lanes = simd_lanes();
    debug_assert!(seq1.len() > max_se1);
    debug_assert!(seq2_rev_packed.len() >= max_se2 * lanes);
    debug_assert!(hh_buf.len() >= max_se2 * lanes && dd_buf.len() >= max_se2 * lanes);
    unsafe {
        cw_pw_reverse_batch_i16(
            seq1.as_ptr(),
            se1.as_ptr(),
            max_se1 as i32,
            seq2_rev_packed.as_ptr(),
            se2.as_ptr(),
            max_se2 as i32,
            mat_i16.as_ptr(),
            gap_open.as_ptr(),
            gap_extend,
            max_score.as_ptr(),
            hh_buf.as_mut_ptr(),
            dd_buf.as_mut_ptr(),
            out_sb1.as_mut_ptr(),
            out_sb2.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pw_diff_mid_batch_i32(
    seq1_fwd_packed: &[u8],
    seq1_rev_packed: &[u8],
    seq2_fwd_packed: &[u8],
    seq2_rev_packed: &[u8],
    midi_vec: &[i32],
    rev_rows_vec: &[i32],
    n_vec: &[i32],
    max_midi: usize,
    max_rev_rows: usize,
    max_n: usize,
    tb_vec: &[i32],
    te_vec: &[i32],
    go_vec: &[i32],
    ge: i32,
    mat_i32: &[i32; 1024],
    hh_buf: &mut [i32],
    dd_buf: &mut [i32],
    rr_buf: &mut [i32],
    ss_buf: &mut [i32],
    out_midj: &mut [i32],
    out_type: &mut [i32],
) {
    let lanes = simd_lanes();
    debug_assert!(seq1_fwd_packed.len() >= (max_midi + 1) * lanes);
    debug_assert!(seq1_rev_packed.len() >= max_rev_rows * lanes);
    debug_assert!(seq2_fwd_packed.len() >= (max_n + 1) * lanes);
    debug_assert!(seq2_rev_packed.len() >= max_n * lanes);
    debug_assert!(hh_buf.len() >= (max_n + 1) * lanes);
    debug_assert!(dd_buf.len() >= (max_n + 1) * lanes);
    debug_assert!(rr_buf.len() >= (max_n + 1) * lanes);
    debug_assert!(ss_buf.len() >= (max_n + 1) * lanes);
    unsafe {
        cw_pw_diff_mid_batch_i32(
            seq1_fwd_packed.as_ptr(),
            seq1_rev_packed.as_ptr(),
            seq2_fwd_packed.as_ptr(),
            seq2_rev_packed.as_ptr(),
            midi_vec.as_ptr(),
            rev_rows_vec.as_ptr(),
            n_vec.as_ptr(),
            max_midi as i32,
            max_rev_rows as i32,
            max_n as i32,
            tb_vec.as_ptr(),
            te_vec.as_ptr(),
            go_vec.as_ptr(),
            ge,
            mat_i32.as_ptr(),
            hh_buf.as_mut_ptr(),
            dd_buf.as_mut_ptr(),
            rr_buf.as_mut_ptr(),
            ss_buf.as_mut_ptr(),
            out_midj.as_mut_ptr(),
            out_type.as_mut_ptr(),
        );
    }
}

pub fn prf_score_matrix_i16(p1: &[i16], m: usize, p2: &[i16], n: usize, out: &mut [i32]) {
    debug_assert!(p1.len() >= m * 32 && p2.len() >= n * 32 && out.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    unsafe {
        cw_prf_score_matrix_i16(p1.as_ptr(), m as i32, p2.as_ptr(), n as i32, out.as_mut_ptr());
    }
}

#[inline]
pub fn nj_scan_block_f64(
    row: &[f64],
    rsum: &[f64],
    fnseqs2: f64,
    two_sumd: f64,
    djq: f64,
) -> (f64, i32) {
    let len = row.len().min(rsum.len());
    if len == 0 {
        return (f64::INFINITY, -1);
    }
    let mut out_min = f64::INFINITY;
    let mut out_idx = -1i32;
    unsafe {
        cw_nj_scan_block_f64(
            row.as_ptr(),
            rsum.as_ptr(),
            len as i32,
            fnseqs2,
            two_sumd,
            djq,
            &mut out_min,
            &mut out_idx,
        );
    }
    (out_min, out_idx)
}

use crate::params::DistanceMeasure;
use crate::sequence::Sequence;

extern "C" {
    pub fn famsa_cpu_detect_isa() -> i32;
    pub fn famsa_cpu_filter_prim_u8(
        q_hist32: *const u8,
        q_len: u32,
        part_hists32: *const u8,
        part_lens: *const u32,
        part_ptrs: *const *const u8,
        part_d: *const f64,
        n_part: u32,
        pow075_lut: *const f64,
        out_idx: *mut u32,
        out_ptrs: *mut *const u8,
        out_lens: *mut u32,
        out_pass_len: *mut u64,
    ) -> u32;
    pub fn famsa_cpu_build_bitmasks_u64(
        query_seq: *const u8,
        query_len: u32,
        out_u: *mut u64,
        w: u32,
    );
    pub fn famsa_cpu_build_pair_masks_u128(
        u: *const u64,
        w: u32,
        out_pair_u: *mut u64,
    );
    pub fn famsa_cpu_lcs_one_vs_many(
        u: *const u64,
        w: u32,
        target_seqs: *const *const u8,
        target_lens: *const u32,
        n_targets: u32,
        out_lcs: *mut u32,
    );
    pub fn famsa_cpu_lcs_one_vs_many_pm(
        u: *const u64,
        pair_u: *const u64,
        w: u32,
        target_seqs: *const *const u8,
        target_lens: *const u32,
        n_targets: u32,
        out_lcs: *mut u32,
    );
    pub fn famsa_cpu_lcs_scalar(
        u: *const u64,
        w: u32,
        target_seqs: *const *const u8,
        target_lens: *const u32,
        n_targets: u32,
        out_lcs: *mut u32,
    );
    pub fn famsa_cpu_dp_dot_row(
        s2_soa: *const i64,
        stride_j: u32,
        col1_syms: *const u32,
        col1_cnts: *const i64,
        col1_size: u32,
        j_start: u32,
        j_end: u32,
        out_t: *mut i64,
    );
    pub fn famsa_cpu_merge_seqprof_h_run(
        counters32: *mut i32,
        scores32: *mut i64,
        j_lo: u32,
        j_hi: u32,
        gap_slot: u32,
        gc: i64,
    );
    pub fn famsa_cpu_merge_col_d(
        dst_c32: *mut i32,
        src_c32: *const i32,
        dst_s32: *mut i64,
        src_s32: *const i64,
    );
    pub fn famsa_cpu_add_gc_24(dst_s32: *mut i64, gc: i64);
    pub fn famsa_cpu_dp_row_seqseq(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        score_row: *const i64,
        seq2_syms: *const u8,
        h_go: i64,
        h_ge: i64,
        v_go: i64,
        v_ge: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqseq_scalar(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        score_row: *const i64,
        seq2_syms: *const u8,
        h_go: i64,
        h_ge: i64,
        v_go: i64,
        v_ge: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqseq_avx2(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        score_row: *const i64,
        seq2_syms: *const u8,
        h_go: i64,
        h_ge: i64,
        v_go: i64,
        v_ge: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqseq_avx512(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        score_row: *const i64,
        seq2_syms: *const u8,
        h_go: i64,
        h_ge: i64,
        v_go: i64,
        v_ge: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqprof(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        h_start: *const i64,
        h_cont: *const i64,
        v_start: *const i64,
        v_cont: *const i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqprof_scalar(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        h_start: *const i64,
        h_cont: *const i64,
        v_start: *const i64,
        v_cont: *const i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqprof_avx2(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        h_start: *const i64,
        h_cont: *const i64,
        v_start: *const i64,
        v_cont: *const i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_seqprof_avx512(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        h_start: *const i64,
        h_cont: *const i64,
        v_start: *const i64,
        v_cont: *const i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_profprof(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        p2_n_sym: *const i64,
        v_gap_start: *const i64,
        v_gap_cont: *const i64,
        col1_n_non_gaps: i64,
        row_delta_t: i64,
        row_h_start: i64,
        row_h_cont: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_profprof_scalar(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        p2_n_sym: *const i64,
        v_gap_start: *const i64,
        v_gap_cont: *const i64,
        col1_n_non_gaps: i64,
        row_delta_t: i64,
        row_h_start: i64,
        row_h_cont: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_profprof_avx2(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        p2_n_sym: *const i64,
        v_gap_start: *const i64,
        v_gap_cont: *const i64,
        col1_n_non_gaps: i64,
        row_delta_t: i64,
        row_h_start: i64,
        row_h_cont: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
    pub fn famsa_cpu_dp_row_profprof_avx512(
        prev_d: *const i64,
        prev_h: *const i64,
        prev_v: *const i64,
        curr_d: *mut i64,
        curr_h: *mut i64,
        curr_v: *mut i64,
        t_row: *const i64,
        gaps_p2_change: *const i64,
        p2_n_sym: *const i64,
        v_gap_start: *const i64,
        v_gap_cont: *const i64,
        col1_n_non_gaps: i64,
        row_delta_t: i64,
        row_h_start: i64,
        row_h_cont: i64,
        j_start: u32,
        j_end: u32,
        dp_row: *mut u8,
    );
}

pub fn cpu_isa_name() -> &'static str {
    match unsafe { famsa_cpu_detect_isa() } {
        2 => "AVX512+VPOPCNTDQ",
        1 => "AVX2",
        _ => "SCALAR",
    }
}

/// Exact FAMSA 2.5.2 distance transform (f64).
#[inline]
pub fn calc_dist_f64(lcs: u32, len1: u32, len2: u32, measure: DistanceMeasure) -> f64 {
    if lcs == 0 {
        return f64::from_bits(f64::MAX.to_bits() - 1); // nextafter(DBL_MAX, 0.0)
    }
    let indel = (len1 + len2 - 2 * lcs) as f64;
    match measure {
        DistanceMeasure::Indel075DivLcs => indel.powf(0.75) / (lcs as f64),
        DistanceMeasure::IndelDivLcs => indel / (lcs as f64),
    }
}

/// Exact pairwise identity (f32).
#[inline]
pub fn calc_pid_f32(lcs: u32, len1: u32, len2: u32) -> f32 {
    let min_l = len1.min(len2);
    if min_l == 0 {
        0.0
    } else {
        (lcs as f32) / (min_l as f32)
    }
}

/// Exact lower bound on distance given only sequence lengths.
#[inline]
pub fn min_possible_dist_f64(len1: u32, len2: u32, measure: DistanceMeasure) -> f64 {
    let min_l = len1.min(len2);
    let max_l = len1.max(len2);
    if min_l == 0 {
        return f64::from_bits(f64::MAX.to_bits() - 1);
    }
    let diff = (max_l - min_l) as f64;
    match measure {
        DistanceMeasure::Indel075DivLcs => diff.powf(0.75) / (min_l as f64),
        DistanceMeasure::IndelDivLcs => diff / (min_l as f64),
    }
}

/// Compute LCS between one query sequence and a slice of target sequences using CPU SIMD.
pub fn cpu_lcs_one_vs_targets(
    query: &[u8],
    targets: &[&[u8]],
    u_buf: &mut Vec<u64>,
    ptrs_buf: &mut Vec<*const u8>,
    lens_buf: &mut Vec<u32>,
    out_lcs: &mut Vec<u32>,
) {
    let q_len = query.len() as u32;
    let w = q_len.div_ceil(64).max(1);
    u_buf.resize(25 * w as usize, 0);
    unsafe {
        famsa_cpu_build_bitmasks_u64(query.as_ptr(), q_len, u_buf.as_mut_ptr(), w);
    }
    let n = targets.len();
    ptrs_buf.clear();
    ptrs_buf.reserve(n);
    lens_buf.clear();
    lens_buf.reserve(n);
    for t in targets {
        ptrs_buf.push(t.as_ptr());
        lens_buf.push(t.len() as u32);
    }
    out_lcs.resize(n, 0);
    if n > 0 {
        unsafe {
            famsa_cpu_lcs_one_vs_many(
                u_buf.as_ptr(),
                w,
                ptrs_buf.as_ptr(),
                lens_buf.as_ptr(),
                n as u32,
                out_lcs.as_mut_ptr(),
            );
        }
    }
}

/// Pack a slice of sequences into flat contiguous buffers for GPU upload.
pub fn pack_seqs_flat(seqs: &[&Sequence]) -> (Vec<u8>, Vec<u64>, Vec<u32>) {
    let total: usize = seqs.iter().map(|s| s.data.len()).sum();
    let mut flat = Vec::with_capacity(total.max(1));
    let mut offsets = Vec::with_capacity(seqs.len());
    let mut lens = Vec::with_capacity(seqs.len());
    for s in seqs {
        offsets.push(flat.len() as u64);
        lens.push(s.data.len() as u32);
        flat.extend_from_slice(&s.data);
    }
    (flat, offsets, lens)
}

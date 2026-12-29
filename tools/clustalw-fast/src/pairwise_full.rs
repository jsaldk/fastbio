use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::matrices::get_pairwise_matrix;
use crate::params::{UserParams, GAP_POS1, GAP_POS2, NUMRES};
use crate::simd::{
    pw_diff_mid_batch_i32, pw_forward_batch_i16, pw_forward_scalar_i32, pw_reverse_batch_i16,
    simd_lanes,
};

/// Subproblems smaller than this threshold finish directly in tight scalar `diff_count`
/// without packing overhead (~<1% of total cells).
const SIMD_DIFF_MIN_M: usize = 8;
const SIMD_DIFF_MIN_N: usize = 8;

#[derive(Clone, Copy)]
struct DiffSubprob {
    lane_id: usize, // index into current batch's active pairs (0..n_active)
    sj: usize,
    a: usize,
    b: usize,
    m: usize,
    n: usize,
    tb: i32,
    te: i32,
    go: i32,
}

struct ScalarDiffScratch {
    hh: Vec<i32>,
    dd: Vec<i32>,
    rr: Vec<i32>,
    ss: Vec<i32>,
}

impl ScalarDiffScratch {
    fn new(max_len: usize) -> Self {
        let cap = max_len + 4;
        Self {
            hh: vec![0; cap],
            dd: vec![0; cap],
            rr: vec![0; cap],
            ss: vec![0; cap],
        }
    }

    #[inline]
    fn tbgap(k: i32, tb: i32, ge: i32) -> i32 {
        if k <= 0 { 0 } else { tb + ge * k }
    }

    #[inline]
    fn tegap(k: i32, te: i32, ge: i32) -> i32 {
        if k <= 0 { 0 } else { te + ge * k }
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_pass(
        &mut self,
        seq1: &[u8],
        seq2: &[u8],
        mat: &[i32; 1024],
        go: i32,
        ge: i32,
        max_score: i32,
        se1: usize,
        se2: usize,
    ) -> (usize, usize) {
        let mut cost = 0i32;
        let mut sb1 = 1usize;
        let mut sb2 = 1usize;
        let go_ge = go + ge;

        for j in (1..=se2).rev() {
            self.hh[j] = -1;
            self.dd[j] = -1;
        }

        for i in (1..=se1).rev() {
            let row = (seq1[i] as usize) << 5;
            let mut hh = -1i32;
            let mut f = -1i32;
            let mut p = if i == se1 { 0 } else { -1 };

            for j in (1..=se2).rev() {
                f -= ge;
                let t = hh - go_ge;
                if f < t { f = t; }

                self.dd[j] -= ge;
                let t = self.hh[j] - go_ge;
                if self.dd[j] < t { self.dd[j] = t; }

                hh = p + mat[row + (seq2[j] as usize)];
                if hh < f { hh = f; }
                if hh < self.dd[j] { hh = self.dd[j]; }

                p = self.hh[j];
                self.hh[j] = hh;

                if hh > cost {
                    cost = hh;
                    sb1 = i;
                    sb2 = j;
                    if cost >= max_score { break; }
                }
            }
            if cost >= max_score { break; }
        }
        (sb1, sb2)
    }

    /// Exact ClustalW 2.1 Myers-Miller `diff` accumulating exact match count directly
    /// (zero `displ` buffer needed; mathematically identical to `diff` + `tracePath`).
    #[allow(clippy::too_many_arguments)]
    fn diff_count(
        &mut self,
        seq1: &[u8],
        seq2: &[u8],
        mat: &[i32; 1024],
        go: i32,
        ge: i32,
        a: usize,
        b: usize,
        m: usize,
        n: usize,
        tb: i32,
        te: i32,
    ) -> i32 {
        if n == 0 || m == 0 {
            return 0;
        }
        if m == 1 {
            let mut midh = -(tb + ge) - Self::tegap(n as i32, te, ge);
            let hh = -(te + ge) - Self::tbgap(n as i32, tb, ge);
            if hh > midh {
                midh = hh;
            }
            let mut midj = 0usize;
            let r1 = seq1[a + 1];
            let row = (r1 as usize) << 5;
            for j in 1..=n {
                let sc = mat[row + (seq2[b + j] as usize)];
                let v =
                    sc - Self::tegap((n - j) as i32, te, ge) - Self::tbgap((j - 1) as i32, tb, ge);
                if v > midh {
                    midh = v;
                    midj = j;
                }
            }
            if midj > 0 {
                let r2 = seq2[b + midj];
                if r1 != GAP_POS1 && r2 != GAP_POS2 && r1 == r2 {
                    return 1;
                }
            }
            return 0;
        }

        let midi = m / 2;
        let go_ge = go + ge;

        self.hh[0] = 0;
        let mut t = -tb;
        for j in 1..=n {
            t -= ge;
            self.hh[j] = t;
            self.dd[j] = t - go;
        }

        t = -tb;
        for i in 1..=midi {
            let row = (seq1[a + i] as usize) << 5;
            let mut s = self.hh[0];
            t -= ge;
            let mut hh = t;
            self.hh[0] = hh;
            let mut f = t - go;
            for j in 1..=n {
                let t1 = hh - go_ge;
                f -= ge;
                if t1 > f { f = t1; }
                let t2 = self.hh[j] - go_ge;
                let mut e = self.dd[j] - ge;
                if t2 > e { e = t2; }
                hh = s + mat[row + (seq2[b + j] as usize)];
                if f > hh { hh = f; }
                if e > hh { hh = e; }
                s = self.hh[j];
                self.hh[j] = hh;
                self.dd[j] = e;
            }
        }
        self.dd[0] = self.hh[0];

        self.rr[n] = 0;
        t = -te;
        for j in (0..n).rev() {
            t -= ge;
            self.rr[j] = t;
            self.ss[j] = t - go;
        }

        t = -te;
        for i in (midi..m).rev() {
            let row = (seq1[a + i + 1] as usize) << 5;
            let mut s = self.rr[n];
            t -= ge;
            let mut hh = t;
            self.rr[n] = hh;
            let mut f = t - go;
            for j in (0..n).rev() {
                let t1 = hh - go_ge;
                f -= ge;
                if t1 > f { f = t1; }
                let t2 = self.rr[j] - go_ge;
                let mut e = self.ss[j] - ge;
                if t2 > e { e = t2; }
                hh = s + mat[row + (seq2[b + j + 1] as usize)];
                if f > hh { hh = f; }
                if e > hh { hh = e; }
                s = self.rr[j];
                self.rr[j] = hh;
                self.ss[j] = e;
            }
        }
        self.ss[n] = self.rr[n];

        let mut midh = self.hh[0] + self.rr[0];
        let mut midj = 0usize;
        let mut kind = 1u8;
        for j in 0..=n {
            let hh = self.hh[j] + self.rr[j];
            if hh >= midh
                && (hh > midh || (self.hh[j] != self.dd[j] && self.rr[j] == self.ss[j]))
            {
                midh = hh;
                midj = j;
            }
        }
        for j in (0..=n).rev() {
            let hh = self.dd[j] + self.ss[j] + go;
            if hh > midh {
                midh = hh;
                midj = j;
                kind = 2;
            }
        }

        if kind == 1 {
            self.diff_count(seq1, seq2, mat, go, ge, a, b, midi, midj, tb, go)
                + self.diff_count(seq1, seq2, mat, go, ge, a + midi, b + midj, m - midi, n - midj, go, te)
        } else {
            self.diff_count(seq1, seq2, mat, go, ge, a, b, midi - 1, midj, tb, 0)
                + self.diff_count(seq1, seq2, mat, go, ge, a + midi + 1, b + midj, m - midi - 1, n - midj, 0, te)
        }
    }
}

#[inline]
fn calc_gap_open(
    dna_flag: bool,
    pw_gap_open: f32,
    int_scale: i32,
    gap_open_scale: f32,
    mat_avg_score: i32,
    n: usize,
    m: usize,
) -> i32 {
    if dna_flag {
        (2.0 * pw_gap_open * (int_scale as f32) * gap_open_scale) as i32
    } else {
        let min_nm = n.min(m) as f64;
        if mat_avg_score <= 0 {
            2 * (((pw_gap_open as f64) + min_nm.ln()) * (int_scale as f64)) as i32
        } else {
            (2.0 * (mat_avg_score as f64)
                * ((pw_gap_open as f64) + min_nm.ln())
                * (gap_open_scale as f64)) as i32
        }
    }
}

#[inline]
fn count_to_dist(count: i32, len1: usize, len2: usize) -> f64 {
    let mut mm_score = 100.0f32 * (count as f32);
    if len1 == 0 || len2 == 0 {
        mm_score = 0.0;
    } else {
        mm_score /= len1.min(len2) as f32;
    }
    ((100.0f32 - mm_score) / 100.0f32) as f64
}

pub fn full_pairwise_align(aln: &AlignmentData, params: &UserParams) -> Result<SymMatrix, String> {
    let num_seqs = aln.num_seqs();
    let mut dist_mat = SymMatrix::new(num_seqs);
    if num_seqs <= 1 {
        return Ok(dist_mat);
    }

    let (matrix_2d, scale, mat_avg_score) = get_pairwise_matrix(params)?;
    let mut mat_i32 = [0i32; NUMRES * NUMRES];
    let mut mat_i16 = [0i16; NUMRES * NUMRES];
    let mut fits_i16 = true;
    for r in 0..NUMRES {
        for c in 0..NUMRES {
            let v = matrix_2d[r][c];
            mat_i32[r * NUMRES + c] = v;
            if v < i16::MIN as i32 || v > i16::MAX as i32 {
                fits_i16 = false;
            } else {
                mat_i16[r * NUMRES + c] = v as i16;
            }
        }
    }

    let gap_extend = if params.dna_flag {
        (params.pw_gap_ext * (scale.int_scale as f32) * scale.gap_ext_scale) as i32
    } else {
        (params.pw_gap_ext * (scale.int_scale as f32)) as i32
    };

    let mut seq_n: Vec<usize> = Vec::with_capacity(num_seqs);
    let mut seq_real_len: Vec<usize> = Vec::with_capacity(num_seqs);
    let mut max_seq_len = 0usize;
    for s in &aln.seqs {
        let n = s.encoded.len().saturating_sub(1);
        max_seq_len = max_seq_len.max(n);
        let mut real_len = 0usize;
        for &res in &s.encoded[1..=n] {
            if res != GAP_POS1 && res != GAP_POS2 {
                real_len += 1;
            }
        }
        seq_n.push(n);
        seq_real_len.push(real_len);
    }

    let lanes = if fits_i16 { simd_lanes() } else { 1 };
    let mut sorted_by_len: Vec<usize> = (0..num_seqs).collect();
    if lanes > 1 {
        sorted_by_len.sort_unstable_by_key(|&sj| (seq_n[sj], sj));
    }

    // Order rows by descending LPT work (seq_n[si] * remaining targets) in O(N) memory.
    let mut row_order: Vec<usize> = (0..num_seqs.saturating_sub(1)).collect();
    row_order.sort_unstable_by(|&a, &b| {
        let wa = (seq_n[a] as u64) * ((num_seqs - 1 - a) as u64);
        let wb = (seq_n[b] as u64) * ((num_seqs - 1 - b) as u64);
        wb.cmp(&wa).then_with(|| a.cmp(&b))
    });

    let mut batch_prefix: Vec<usize> = Vec::with_capacity(row_order.len() + 1);
    batch_prefix.push(0);
    let mut total_batches = 0usize;
    for &si in &row_order {
        let rem = num_seqs - 1 - si;
        total_batches += rem.div_ceil(lanes);
        batch_prefix.push(total_batches);
    }

    let num_threads = params.threads.max(1).min(total_batches.max(1));
    let batch_stride = if total_batches < 512 {
        1
    } else {
        (total_batches / (num_threads * 64)).clamp(1, 16)
    };
    let next_batch = AtomicUsize::new(0);
    let writer = dist_mat.writer();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let sorted_ref = &sorted_by_len;
            let row_order_ref = &row_order;
            let prefix_ref = &batch_prefix;
            let next_ref = &next_batch;
            let seq_n_ref = &seq_n;
            let seq_real_ref = &seq_real_len;
            let mat_i32_ref = &mat_i32;
            let mat_i16_ref = &mat_i16;
            let writer_ref = &writer;
            handles.push(scope.spawn(move || {
                let mut hh_buf: Vec<i32> = Vec::new();
                let mut dd_buf: Vec<i32> = Vec::new();
                let mut rr_buf: Vec<i32> = Vec::new();
                let mut ss_buf: Vec<i32> = Vec::new();
                let mut s1_fwd: Vec<u8> = Vec::new();
                let mut s1_rev: Vec<u8> = Vec::new();
                let mut s2_fwd: Vec<u8> = Vec::new();
                let mut s2_rev: Vec<u8> = Vec::new();
                let mut scalar_scratch = ScalarDiffScratch::new(max_seq_len);

                let mut m_lens = vec![0i32; lanes];
                let mut go_vec = vec![0i32; lanes];
                let mut out_max = vec![0i32; lanes];
                let mut out_se1 = vec![0i32; lanes];
                let mut out_se2 = vec![0i32; lanes];
                let mut out_sb1 = vec![0i32; lanes];
                let mut out_sb2 = vec![0i32; lanes];

                // Batched Myers-Miller diff buffers
                let mut midi_vec = vec![0i32; lanes];
                let mut revr_vec = vec![0i32; lanes];
                let mut n_vec = vec![0i32; lanes];
                let mut tb_vec = vec![0i32; lanes];
                let mut te_vec = vec![0i32; lanes];
                let mut d_go_vec = vec![0i32; lanes];
                let mut out_midj = vec![0i32; lanes];
                let mut out_type = vec![0i32; lanes];
                let mut queue: Vec<DiffSubprob> = Vec::with_capacity(256);
                let mut next_queue: Vec<DiffSubprob> = Vec::with_capacity(256);

                let mut cached_row: Option<usize> = None;
                let mut cached_targets: Vec<usize> = Vec::with_capacity(num_seqs);

                loop {
                    let b_start = next_ref.fetch_add(batch_stride, Ordering::Relaxed);
                    if b_start >= total_batches {
                        break;
                    }
                    let b_end = (b_start + batch_stride).min(total_batches);

                    for b_idx in b_start..b_end {
                        let r = prefix_ref.partition_point(|&p| p <= b_idx) - 1;
                        let si = row_order_ref[r];
                        let local_b = b_idx - prefix_ref[r];
                        if cached_row != Some(si) {
                            cached_targets.clear();
                            for &sj in sorted_ref {
                                if sj > si {
                                    cached_targets.push(sj);
                                }
                            }
                            cached_row = Some(si);
                        }
                        let t_start = local_b * lanes;
                        let t_end = (t_start + lanes).min(cached_targets.len());
                        let targets = &cached_targets[t_start..t_end];

                        let n = seq_n_ref[si];
                        let len1 = seq_real_ref[si];
                        let seq1 = &aln.seqs[si].encoded;

                        if n == 0 {
                            for &sj in targets {
                                unsafe {
                                    writer_ref.set_disjoint(si + 1, sj + 1, 1.0);
                                }
                            }
                            continue;
                        }

                        let mut active: [usize; 16] = [0; 16];
                        let mut n_active = 0usize;
                        let mut max_m = 0usize;
                        for &sj in targets {
                            let m = seq_n_ref[sj];
                            if m == 0 {
                                unsafe {
                                    writer_ref.set_disjoint(si + 1, sj + 1, 1.0);
                                }
                            } else {
                                active[n_active] = sj;
                                n_active += 1;
                                max_m = max_m.max(m);
                            }
                        }
                        if n_active == 0 {
                            continue;
                        }

                    if fits_i16 && lanes > 1 {
                        // --- PASS 1: 8-way AVX2 / 16-way AVX-512 Forward Smith-Waterman ---
                        let pack_len = (max_m + 1) * lanes;
                        if s2_fwd.len() < pack_len {
                            s2_fwd.resize(pack_len, GAP_POS1);
                        }
                        for k in 0..lanes {
                            let sj = if k < n_active { active[k] } else { active[0] };
                            let m = seq_n_ref[sj];
                            m_lens[k] = m as i32;
                            go_vec[k] = calc_gap_open(
                                params.dna_flag,
                                params.pw_gap_open,
                                scale.int_scale,
                                scale.gap_open_scale,
                                mat_avg_score,
                                n,
                                m,
                            );
                            let s2 = &aln.seqs[sj].encoded;
                            s2_fwd[k] = 0;
                            for j in 1..=m {
                                s2_fwd[j * lanes + k] = s2[j];
                            }
                            for j in (m + 1)..=max_m {
                                s2_fwd[j * lanes + k] = GAP_POS1;
                            }
                        }
                        if hh_buf.len() < pack_len {
                            hh_buf.resize(pack_len, 0);
                            dd_buf.resize(pack_len, 0);
                        }

                        pw_forward_batch_i16(
                            seq1,
                            n,
                            &s2_fwd,
                            &m_lens,
                            max_m,
                            mat_i16_ref,
                            &go_vec,
                            gap_extend,
                            &mut hh_buf,
                            &mut dd_buf,
                            &mut out_max,
                            &mut out_se1,
                            &mut out_se2,
                        );

                        // --- PASS 2: 8-way AVX2 / 16-way AVX-512 Exact Reverse Pass ---
                        let mut max_se1 = 0usize;
                        let mut max_se2 = 0usize;
                        for k in 0..lanes {
                            max_se1 = max_se1.max(out_se1[k] as usize);
                            max_se2 = max_se2.max(out_se2[k] as usize);
                        }
                        if max_se1 == 0 || max_se2 == 0 {
                            for &sj in active.iter().take(n_active) {
                                unsafe {
                                    writer_ref.set_disjoint(
                                        si + 1,
                                        sj + 1,
                                        count_to_dist(0, len1, seq_real_ref[sj]),
                                    );
                                }
                            }
                            continue;
                        }

                        let rev_pack_len = max_se2 * lanes;
                        if s2_rev.len() < rev_pack_len {
                            s2_rev.resize(rev_pack_len, GAP_POS1);
                        }
                        for k in 0..lanes {
                            let sj = if k < n_active { active[k] } else { active[0] };
                            let s2 = &aln.seqs[sj].encoded;
                            let s2_end = out_se2[k] as usize;
                            for rj in 0..s2_end {
                                s2_rev[rj * lanes + k] = s2[s2_end - rj];
                            }
                            for rj in s2_end..max_se2 {
                                s2_rev[rj * lanes + k] = GAP_POS1;
                            }
                        }
                        if hh_buf.len() < rev_pack_len {
                            hh_buf.resize(rev_pack_len, 0);
                            dd_buf.resize(rev_pack_len, 0);
                        }

                        pw_reverse_batch_i16(
                            seq1,
                            &out_se1,
                            max_se1,
                            &s2_rev,
                            &out_se2,
                            max_se2,
                            mat_i16_ref,
                            &go_vec,
                            gap_extend,
                            &out_max,
                            &mut hh_buf,
                            &mut dd_buf,
                            &mut out_sb1,
                            &mut out_sb2,
                        );

                        // --- PASS 3: 8-way AVX2 / 16-way AVX-512 Exact Myers-Miller `diff` ---
                        let mut counts = [0i32; 16];
                        queue.clear();
                        for k in 0..n_active {
                            let se1 = out_se1[k] as usize;
                            let se2 = out_se2[k] as usize;
                            let sb1 = out_sb1[k] as usize;
                            let sb2 = out_sb2[k] as usize;
                            if se1 >= sb1 && se2 >= sb2 && se1 > 0 && se2 > 0 {
                                let sp = DiffSubprob {
                                    lane_id: k,
                                    sj: active[k],
                                    a: sb1 - 1,
                                    b: sb2 - 1,
                                    m: se1 - sb1 + 1,
                                    n: se2 - sb2 + 1,
                                    tb: 0,
                                    te: 0,
                                    go: go_vec[k],
                                };
                                if sp.m >= SIMD_DIFF_MIN_M && sp.n >= SIMD_DIFF_MIN_N {
                                    queue.push(sp);
                                } else {
                                    counts[k] += scalar_scratch.diff_count(
                                        seq1,
                                        &aln.seqs[sp.sj].encoded,
                                        mat_i32_ref,
                                        sp.go,
                                        gap_extend,
                                        sp.a,
                                        sp.b,
                                        sp.m,
                                        sp.n,
                                        sp.tb,
                                        sp.te,
                                    );
                                }
                            }
                        }

                        // Breadth-first SIMD wave expansion: every wave halves M and doubles count,
                        // keeping all 8/16 SIMD lanes full with nearly equal-sized subproblems!
                        while !queue.is_empty() {
                            if queue.len() > lanes {
                                queue.sort_unstable_by_key(|sp| (sp.m, sp.n));
                            }
                            next_queue.clear();

                            for chunk in queue.chunks(lanes) {
                                let c_len = chunk.len();
                                if c_len <= 2 {
                                    for sp in chunk {
                                        counts[sp.lane_id] += scalar_scratch.diff_count(
                                            seq1,
                                            &aln.seqs[sp.sj].encoded,
                                            mat_i32_ref,
                                            sp.go,
                                            gap_extend,
                                            sp.a,
                                            sp.b,
                                            sp.m,
                                            sp.n,
                                            sp.tb,
                                            sp.te,
                                        );
                                    }
                                    continue;
                                }

                                let mut max_midi = 0usize;
                                let mut max_revr = 0usize;
                                let mut max_n = 0usize;
                                for k in 0..lanes {
                                    let sp = if k < c_len { &chunk[k] } else { &chunk[0] };
                                    let midi = sp.m / 2;
                                    let revr = sp.m - midi;
                                    midi_vec[k] = midi as i32;
                                    revr_vec[k] = revr as i32;
                                    n_vec[k] = sp.n as i32;
                                    tb_vec[k] = sp.tb;
                                    te_vec[k] = sp.te;
                                    d_go_vec[k] = sp.go;
                                    max_midi = max_midi.max(midi);
                                    max_revr = max_revr.max(revr);
                                    max_n = max_n.max(sp.n);
                                }

                                let s1f_need = (max_midi + 1) * lanes;
                                let s1r_need = max_revr * lanes;
                                let s2f_need = (max_n + 1) * lanes;
                                let s2r_need = max_n * lanes;
                                if s1_fwd.len() < s1f_need { s1_fwd.resize(s1f_need, GAP_POS1); }
                                if s1_rev.len() < s1r_need { s1_rev.resize(s1r_need, GAP_POS1); }
                                if s2_fwd.len() < s2f_need { s2_fwd.resize(s2f_need, GAP_POS1); }
                                if s2_rev.len() < s2r_need { s2_rev.resize(s2r_need, GAP_POS1); }
                                if hh_buf.len() < s2f_need {
                                    hh_buf.resize(s2f_need, 0);
                                    dd_buf.resize(s2f_need, 0);
                                }
                                if rr_buf.len() < s2f_need {
                                    rr_buf.resize(s2f_need, 0);
                                    ss_buf.resize(s2f_need, 0);
                                }

                                for k in 0..lanes {
                                    let sp = if k < c_len { &chunk[k] } else { &chunk[0] };
                                    let midi = sp.m / 2;
                                    let revr = sp.m - midi;
                                    let s2 = &aln.seqs[sp.sj].encoded;

                                    for i in 1..=midi {
                                        s1_fwd[i * lanes + k] = seq1[sp.a + i];
                                    }
                                    for i in (midi + 1)..=max_midi {
                                        s1_fwd[i * lanes + k] = GAP_POS1;
                                    }
                                    for ri in 0..revr {
                                        s1_rev[ri * lanes + k] = seq1[sp.a + sp.m - ri];
                                    }
                                    for ri in revr..max_revr {
                                        s1_rev[ri * lanes + k] = GAP_POS1;
                                    }
                                    for j in 1..=sp.n {
                                        s2_fwd[j * lanes + k] = s2[sp.b + j];
                                    }
                                    for j in (sp.n + 1)..=max_n {
                                        s2_fwd[j * lanes + k] = GAP_POS1;
                                    }
                                    for rj in 0..sp.n {
                                        s2_rev[rj * lanes + k] = s2[sp.b + sp.n - rj];
                                    }
                                    for rj in sp.n..max_n {
                                        s2_rev[rj * lanes + k] = GAP_POS1;
                                    }
                                }

                                pw_diff_mid_batch_i32(
                                    &s1_fwd,
                                    &s1_rev,
                                    &s2_fwd,
                                    &s2_rev,
                                    &midi_vec,
                                    &revr_vec,
                                    &n_vec,
                                    max_midi,
                                    max_revr,
                                    max_n,
                                    &tb_vec,
                                    &te_vec,
                                    &d_go_vec,
                                    gap_extend,
                                    mat_i32_ref,
                                    &mut hh_buf,
                                    &mut dd_buf,
                                    &mut rr_buf,
                                    &mut ss_buf,
                                    &mut out_midj,
                                    &mut out_type,
                                );

                                for k in 0..c_len {
                                    let sp = &chunk[k];
                                    let midi = sp.m / 2;
                                    let midj = out_midj[k] as usize;
                                    let kind = out_type[k];

                                    let (c1, c2) = if kind == 1 {
                                        (
                                            DiffSubprob {
                                                lane_id: sp.lane_id,
                                                sj: sp.sj,
                                                a: sp.a,
                                                b: sp.b,
                                                m: midi,
                                                n: midj,
                                                tb: sp.tb,
                                                te: sp.go,
                                                go: sp.go,
                                            },
                                            DiffSubprob {
                                                lane_id: sp.lane_id,
                                                sj: sp.sj,
                                                a: sp.a + midi,
                                                b: sp.b + midj,
                                                m: sp.m - midi,
                                                n: sp.n - midj,
                                                tb: sp.go,
                                                te: sp.te,
                                                go: sp.go,
                                            },
                                        )
                                    } else {
                                        (
                                            DiffSubprob {
                                                lane_id: sp.lane_id,
                                                sj: sp.sj,
                                                a: sp.a,
                                                b: sp.b,
                                                m: midi - 1,
                                                n: midj,
                                                tb: sp.tb,
                                                te: 0,
                                                go: sp.go,
                                            },
                                            DiffSubprob {
                                                lane_id: sp.lane_id,
                                                sj: sp.sj,
                                                a: sp.a + midi + 1,
                                                b: sp.b + midj,
                                                m: sp.m - midi - 1,
                                                n: sp.n - midj,
                                                tb: 0,
                                                te: sp.te,
                                                go: sp.go,
                                            },
                                        )
                                    };

                                    for child in [c1, c2] {
                                        if child.m >= SIMD_DIFF_MIN_M && child.n >= SIMD_DIFF_MIN_N {
                                            next_queue.push(child);
                                        } else if child.m > 0 && child.n > 0 {
                                            counts[child.lane_id] += scalar_scratch.diff_count(
                                                seq1,
                                                &aln.seqs[child.sj].encoded,
                                                mat_i32_ref,
                                                child.go,
                                                gap_extend,
                                                child.a,
                                                child.b,
                                                child.m,
                                                child.n,
                                                child.tb,
                                                child.te,
                                            );
                                        }
                                    }
                                }
                            }
                            std::mem::swap(&mut queue, &mut next_queue);
                        }

                        for k in 0..n_active {
                            let sj = active[k];
                            unsafe {
                                writer_ref.set_disjoint(
                                    si + 1,
                                    sj + 1,
                                    count_to_dist(counts[k], len1, seq_real_ref[sj]),
                                );
                            }
                        }
                    } else {
                        for &sj in active.iter().take(n_active) {
                            let m = seq_n_ref[sj];
                            let seq2 = &aln.seqs[sj].encoded;
                            let go = calc_gap_open(
                                params.dna_flag,
                                params.pw_gap_open,
                                scale.int_scale,
                                scale.gap_open_scale,
                                mat_avg_score,
                                n,
                                m,
                            );
                            if hh_buf.len() <= m {
                                hh_buf.resize(m + 1, 0);
                                dd_buf.resize(m + 1, 0);
                            }
                            let (max_sc, se1, se2) = pw_forward_scalar_i32(
                                seq1,
                                n,
                                seq2,
                                m,
                                mat_i32_ref,
                                go,
                                gap_extend,
                                &mut hh_buf,
                                &mut dd_buf,
                            );
                            let count = if se1 == 0 || se2 == 0 {
                                0
                            } else {
                                let (sb1, sb2) = scalar_scratch.reverse_pass(
                                    seq1, seq2, mat_i32_ref, go, gap_extend, max_sc, se1, se2,
                                );
                                if se1 >= sb1 && se2 >= sb2 {
                                    scalar_scratch.diff_count(
                                        seq1,
                                        seq2,
                                        mat_i32_ref,
                                        go,
                                        gap_extend,
                                        sb1 - 1,
                                        sb2 - 1,
                                        se1 - sb1 + 1,
                                        se2 - sb2 + 1,
                                        0,
                                        0,
                                    )
                                } else {
                                    0
                                }
                            };
                            unsafe {
                                writer_ref.set_disjoint(
                                    si + 1,
                                    sj + 1,
                                    count_to_dist(count, len1, seq_real_ref[sj]),
                                );
                            }
                        }
                    }
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker panicked");
        }
    });

    Ok(dist_mat)
}

//! Fast exact affine-gap Needleman-Wunsch global aligner with terminal vs internal gap penalties,
//! fast exact/ungapped shortcuts, adaptive banded DP with full-DP fallback, CIGAR generation,
//! and exact VSEARCH `iddef 0..4` identity definitions.

use crate::cli::Options;
use crate::simd::count_mismatches_bounded;

/// A single CIGAR operation in VSEARCH convention:
/// - `M`: match/mismatch column (query base aligned to target base)
/// - `D`: deletion in target / extra base in query (query-only base)
/// - `I`: insertion in target / extra base in target (target-only base)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CigarOp {
    M(u32),
    D(u32),
    I(u32),
}

#[derive(Debug, Clone)]
pub struct AlignResult {
    pub score: i32,
    pub qlen: usize,
    pub tlen: usize,
    pub matches: usize,
    pub mismatches: usize,
    pub internal_gaps: usize,
    pub internal_indels: usize,
    pub terminal_gaps: usize,
    pub terminal_indels: usize,
    pub left_term_q: usize,
    pub right_term_q: usize,
    pub left_term_t: usize,
    pub right_term_t: usize,
    pub cigar: Vec<CigarOp>,
}

impl AlignResult {
    #[inline]
    pub fn internal_cols(&self) -> usize {
        self.matches + self.mismatches + self.internal_gaps
    }

    #[inline]
    pub fn total_cols(&self) -> usize {
        self.matches + self.mismatches + self.internal_gaps + self.terminal_gaps
    }

    /// Exact VSEARCH identity definitions `iddef` 0..4 (returns percentage in 0.0..=100.0).
    #[inline]
    pub fn identity_pct(&self, iddef: u8) -> f64 {
        match iddef {
            // 0: CD-HIT (matches / min(qlen, tlen))
            0 => {
                let denom = self.qlen.min(self.tlen);
                if denom == 0 {
                    0.0
                } else {
                    100.0 * (self.matches as f64) / (denom as f64)
                }
            }
            // 1: All columns including terminal gaps
            1 => {
                let denom = self.total_cols();
                if denom == 0 {
                    0.0
                } else {
                    100.0 * (self.matches as f64) / (denom as f64)
                }
            }
            // 2: Internal columns (default VSEARCH/USEARCH)
            2 => {
                let denom = self.internal_cols();
                if denom == 0 {
                    0.0
                } else {
                    100.0 * (self.matches as f64) / (denom as f64)
                }
            }
            // 3: MBL (1 - (mismatches + all_gap_opens) / max(qlen, tlen))
            3 => {
                let denom = self.qlen.max(self.tlen);
                if denom == 0 {
                    0.0
                } else {
                    let diffs = self.mismatches + self.internal_indels + self.terminal_indels;
                    let num = denom.saturating_sub(diffs);
                    100.0 * (num as f64) / (denom as f64)
                }
            }
            // 4: BLAST
            _ => {
                let denom = self.total_cols();
                if denom == 0 {
                    0.0
                } else {
                    100.0 * (self.matches as f64) / (denom as f64)
                }
            }
        }
    }

    #[inline]
    pub fn mid_pct(&self) -> f64 {
        let denom = self.matches + self.mismatches;
        if denom == 0 {
            0.0
        } else {
            100.0 * (self.matches as f64) / (denom as f64)
        }
    }

    #[inline]
    pub fn qcov_pct(&self) -> f64 {
        if self.qlen == 0 {
            0.0
        } else {
            100.0 * ((self.matches + self.mismatches) as f64) / (self.qlen as f64)
        }
    }

    #[inline]
    pub fn tcov_pct(&self) -> f64 {
        if self.tlen == 0 {
            0.0
        } else {
            100.0 * ((self.matches + self.mismatches) as f64) / (self.tlen as f64)
        }
    }

    /// Format VSEARCH compressed alignment string (`caln`).
    /// If `uc_mode` is true and alignment is exact full-length match without gaps, returns `"="`.
    pub fn format_cigar(&self, uc_mode: bool) -> String {
        if uc_mode
            && self.mismatches == 0
            && self.internal_gaps == 0
            && self.terminal_gaps == 0
            && self.qlen == self.tlen
        {
            return "=".to_string();
        }
        let mut s = String::with_capacity(self.cigar.len() * 4);
        let mut ibuf = itoa::Buffer::new();
        for &op in &self.cigar {
            let (n, ch) = match op {
                CigarOp::M(n) => (n, 'M'),
                CigarOp::D(n) => (n, 'D'),
                CigarOp::I(n) => (n, 'I'),
            };
            if n > 1 {
                s.push_str(ibuf.format(n));
            }
            s.push(ch);
        }
        s
    }
}

#[derive(Clone, Copy)]
pub struct AlignParams {
    pub match_score: i32,
    pub mismatch_score: i32,
    pub gapopen_int: i32,
    pub gapext_int: i32,
    pub gapopen_left: i32,
    pub gapext_left: i32,
    pub gapopen_right: i32,
    pub gapext_right: i32,
}

impl AlignParams {
    pub fn from_options(opts: &Options) -> Self {
        Self {
            match_score: opts.match_score,
            mismatch_score: opts.mismatch_score,
            gapopen_int: opts.gapopen.internal,
            gapext_int: opts.gapext.internal,
            gapopen_left: opts.gapopen.external_left,
            gapext_left: opts.gapext.external_left,
            gapopen_right: opts.gapopen.external_right,
            gapext_right: opts.gapext.external_right,
        }
    }
}

/// Reusable per-thread DP workspace to eliminate heap allocations during search/clustering.
pub struct AlignWorkspace {
    h_prev: Vec<i32>,
    h_curr: Vec<i32>,
    e_row: Vec<i32>,
    /// Traceback matrix packed: 1 byte per cell (bits 0..2: H dir, bit 2: E ext, bit 3: F ext)
    tb: Vec<u8>,
    ops_rev: Vec<u8>,
}

const NEG_INF: i32 = -1_000_000_000;

impl AlignWorkspace {
    pub fn new() -> Self {
        Self {
            h_prev: Vec::with_capacity(1024),
            h_curr: Vec::with_capacity(1024),
            e_row: Vec::with_capacity(1024),
            tb: Vec::with_capacity(1024 * 64),
            ops_rev: Vec::with_capacity(1024),
        }
    }

    /// Align normalized uppercase query `q` vs normalized uppercase target `t`.
    /// Uses fast exact/ungapped shortcut, then adaptive banded NW, falling back to full NW if needed.
    pub fn align_global(
        &mut self,
        q: &[u8],
        t: &[u8],
        params: &AlignParams,
        min_id: f64,
    ) -> AlignResult {
        let m = q.len();
        let n = t.len();

        // Fast path 1: exact match (0 DP!)
        if m == n && q == t {
            return AlignResult {
                score: (m as i32) * params.match_score,
                qlen: m,
                tlen: n,
                matches: m,
                mismatches: 0,
                internal_gaps: 0,
                internal_indels: 0,
                terminal_gaps: 0,
                terminal_indels: 0,
                left_term_q: 0,
                right_term_q: 0,
                left_term_t: 0,
                right_term_t: 0,
                cigar: vec![CigarOp::M(m as u32)],
            };
        }

        // Fast path 1b: exact prefix match (super common in trimmed amplicons, 0 DP!)
        if m < n && t.starts_with(q) {
            let gap = n - m;
            return AlignResult {
                score: (m as i32) * params.match_score
                    - (params.gapopen_right + (gap as i32 - 1) * params.gapext_right),
                qlen: m,
                tlen: n,
                matches: m,
                mismatches: 0,
                internal_gaps: 0,
                internal_indels: 0,
                terminal_gaps: gap,
                terminal_indels: 1,
                left_term_q: 0,
                right_term_q: 0,
                left_term_t: 0,
                right_term_t: gap,
                cigar: vec![CigarOp::M(m as u32), CigarOp::I(gap as u32)],
            };
        }
        if n < m && q.starts_with(t) {
            let gap = m - n;
            return AlignResult {
                score: (n as i32) * params.match_score
                    - (params.gapopen_right + (gap as i32 - 1) * params.gapext_right),
                qlen: m,
                tlen: n,
                matches: n,
                mismatches: 0,
                internal_gaps: 0,
                internal_indels: 0,
                terminal_gaps: gap,
                terminal_indels: 1,
                left_term_q: 0,
                right_term_q: gap,
                left_term_t: 0,
                right_term_t: 0,
                cigar: vec![CigarOp::M(n as u32), CigarOp::D(gap as u32)],
            };
        }

        // Fast path 2: equal-length ungapped optimality certificate!
        // Any alignment with at least 1 internal indel pair (1 D + 1 I to return to main diagonal)
        // pays at least 2*gapopen_int penalty (VSEARCH gap penalty of len k is gapopen + (k-1)*gapext).
        if m == n && m >= 8 {
            let gap_cost_2 = 2 * params.gapopen_int;
            let gain_per_mm = (params.match_score - params.mismatch_score).max(1);
            let max_cert_diffs = ((gap_cost_2 - 1) / gain_per_mm).max(0) as usize;
            if max_cert_diffs > 0
                && q[0] == t[0]
                && q[1] == t[1]
                && q[m - 1] == t[n - 1]
                && q[m - 2] == t[n - 2]
            {
                let diffs = count_mismatches_bounded(q, t, max_cert_diffs);
                if diffs <= max_cert_diffs {
                    let matches = m - diffs;
                    return AlignResult {
                        score: (matches as i32) * params.match_score
                            + (diffs as i32) * params.mismatch_score,
                        qlen: m,
                        tlen: n,
                        matches,
                        mismatches: diffs,
                        internal_gaps: 0,
                        internal_indels: 0,
                        terminal_gaps: 0,
                        terminal_indels: 0,
                        left_term_q: 0,
                        right_term_q: 0,
                        left_term_t: 0,
                        right_term_t: 0,
                        cigar: vec![CigarOp::M(m as u32)],
                    };
                }
            }
        }

        // Fast path 2b: unequal-length prefix ungapped optimality certificate!
        // When `q` is a slightly mutated prefix of `t` (common in trimmed amplicons) with interior mismatches only,
        // no internal indel pair can beat the ungapped prefix alignment if d * (match - mismatch) < 2*gapopen_int.
        if m != n && m.min(n) >= 8 {
            let min_l = m.min(n);
            let gap_cost_2 = 2 * params.gapopen_int;
            let gain_per_mm = (params.match_score - params.mismatch_score).max(1);
            let max_cert_diffs = ((gap_cost_2 - 1) / gain_per_mm).max(0) as usize;
            if max_cert_diffs > 0
                && q[0] == t[0]
                && q[1] == t[1]
                && q[min_l - 1] == t[min_l - 1]
                && q[min_l - 2] == t[min_l - 2]
            {
                let diffs = count_mismatches_bounded(&q[..min_l], &t[..min_l], max_cert_diffs);
                if diffs <= max_cert_diffs {
                    let matches = min_l - diffs;
                    let gap = m.abs_diff(n);
                    let score = (matches as i32) * params.match_score
                        + (diffs as i32) * params.mismatch_score
                        - (params.gapopen_right + (gap as i32 - 1) * params.gapext_right);
                    return if m < n {
                        AlignResult {
                            score,
                            qlen: m,
                            tlen: n,
                            matches,
                            mismatches: diffs,
                            internal_gaps: 0,
                            internal_indels: 0,
                            terminal_gaps: gap,
                            terminal_indels: 1,
                            left_term_q: 0,
                            right_term_q: 0,
                            left_term_t: 0,
                            right_term_t: gap,
                            cigar: vec![CigarOp::M(min_l as u32), CigarOp::I(gap as u32)],
                        }
                    } else {
                        AlignResult {
                            score,
                            qlen: m,
                            tlen: n,
                            matches,
                            mismatches: diffs,
                            internal_gaps: 0,
                            internal_indels: 0,
                            terminal_gaps: gap,
                            terminal_indels: 1,
                            left_term_q: 0,
                            right_term_q: gap,
                            left_term_t: 0,
                            right_term_t: 0,
                            cigar: vec![CigarOp::M(min_l as u32), CigarOp::D(gap as u32)],
                        }
                    };
                }
            }
        }

        // Fast path 3: two-tier adaptive banded affine-gap NW for long/similar sequences
        let len_diff = m.abs_diff(n);
        if m > 48 && n > 48 && len_diff < m.min(n) / 2 {
            let max_edits =
                (((1.0 - min_id.clamp(0.5, 0.999)) * (m.max(n) as f64)).ceil() as usize)
                    .clamp(4, 64);
            let tight_band = (len_diff + max_edits).clamp(6, 24).min(m.max(n));
            if tight_band * 2 + 1 < n {
                if let Some(res) = self.align_banded(q, t, params, tight_band) {
                    return res;
                }
            }
            let wide_band = (len_diff + max_edits.max(12) + 8).min(m.max(n));
            if wide_band > tight_band && wide_band * 2 + 1 < n {
                if let Some(res) = self.align_banded(q, t, params, wide_band) {
                    return res;
                }
            }
        }

        // Exact full affine-gap Needleman-Wunsch fallback
        self.align_full(q, t, params)
    }

    /// Banded affine-gap global NW. Returns `None` if traceback touches the band boundary
    /// (guaranteeing exactness by falling back to full NW).
    fn align_banded(
        &mut self,
        q: &[u8],
        t: &[u8],
        p: &AlignParams,
        band: usize,
    ) -> Option<AlignResult> {
        let m = q.len();
        let n = t.len();
        // Band covers diagonals j - i in [-band .. +band] shifted so both (0,0) and (m,n) are inside!
        let min_d = -(band as isize);
        let max_d = band as isize;
        let final_d = n as isize - m as isize;
        if final_d < min_d + 2 || final_d > max_d - 2 {
            return None;
        }
        let width = (max_d - min_d + 1) as usize;
        let rows = m + 1;

        self.h_prev.clear();
        self.h_prev.resize(width + 1, NEG_INF);
        self.h_curr.clear();
        self.h_curr.resize(width + 1, NEG_INF);
        self.e_row.clear();
        self.e_row.resize(width + 1, NEG_INF);

        let tb_size = rows * width;
        if self.tb.len() < tb_size {
            self.tb.resize(tb_size, 0);
        }

        let match_s = p.match_score;
        let mism_s = p.mismatch_score;
        let go_i = p.gapopen_int;
        let ge_i = p.gapext_int;
        let go_l = p.gapopen_left;
        let ge_l = p.gapext_left;
        let go_r = p.gapopen_right;
        let ge_r = p.gapext_right;

        // Row 0: i = 0, j in [0..=band] (terminal gaps in target -> I)
        let k0 = (-min_d) as usize;
        self.h_prev[k0] = 0;
        self.e_row[k0] = NEG_INF;
        let j0_hi = n.min(band);
        for j in 1..=j0_hi {
            let k = (j as isize - min_d) as usize;
            self.h_prev[k] = -(go_l + ((j - 1) as i32) * ge_l);
            self.e_row[k] = NEG_INF;
            self.tb[k] = 2; // I (from left)
        }

        let tb_ptr = self.tb.as_mut_ptr();
        let t_ptr = t.as_ptr();
        for i in 1..=m {
            let qi = q[i - 1];
            let j_lo = ((i as isize + min_d).max(0)) as usize;
            let j_hi = ((i as isize + max_d).min(n as isize)) as usize;
            let row_off = i * width;

            let gap_open_h = if i == m { go_r } else { go_i };
            let gap_ext_h = if i == m { ge_r } else { ge_i };

            let mut f_val = NEG_INF;
            let k_base = -((i as isize) + min_d);
            let h_prev_ptr = self.h_prev.as_ptr();
            let h_curr_ptr = self.h_curr.as_mut_ptr();
            let e_ptr = self.e_row.as_mut_ptr();

            let inner_lo = if j_lo == 0 {
                // Column 0: terminal gap in query -> D (from above)
                let k = k_base as usize;
                let val = -(go_l + ((i - 1) as i32) * ge_l);
                unsafe {
                    *h_curr_ptr.add(k) = val;
                    *e_ptr.add(k) = val;
                    *tb_ptr.add(row_off + k) = 1; // D
                }
                1
            } else {
                j_lo
            };

            let inner_hi = if j_hi == n { n } else { j_hi + 1 };

            // First cell of inner range (no horizontal F from left if inner_lo == j_lo)
            let mut j = inner_lo;
            if j < inner_hi {
                let k = (j as isize + k_base) as usize;
                unsafe {
                    let prev_h_k = *h_prev_ptr.add(k);
                    let prev_h_k1 = *h_prev_ptr.add(k + 1);
                    let prev_e_k1 = *e_ptr.add(k + 1);

                    let open_v = prev_h_k1 - go_i;
                    let ext_v = prev_e_k1 - ge_i;
                    let e_ext = ext_v >= open_v;
                    let e_val = if e_ext { ext_v } else { open_v };
                    *e_ptr.add(k) = e_val;

                    let mut tb_byte = if e_ext { 4u8 } else { 0u8 };

                    if j > j_lo {
                        let open_h = *h_curr_ptr.add(k - 1) - gap_open_h;
                        let ext_h = f_val - gap_ext_h;
                        if ext_h >= open_h {
                            tb_byte |= 8;
                            f_val = ext_h;
                        } else {
                            f_val = open_h;
                        }
                    }

                    let sub = if qi == *t_ptr.add(j - 1) { match_s } else { mism_s };
                    let mut best = prev_h_k + sub;
                    let mut dir = 0u8;
                    if e_val > best {
                        best = e_val;
                        dir = 1;
                    }
                    if f_val > best {
                        best = f_val;
                        dir = 2;
                    }
                    *h_curr_ptr.add(k) = best;
                    *tb_ptr.add(row_off + k) = tb_byte | dir;
                }
                j += 1;
            }

            // Branchless interior loop: j > j_lo, j > 0, j < n, k + 1 < width (sentinel at width)
            let mut k = (j as isize + k_base) as usize;
            let mut prev_h = if j > 0 {
                unsafe { *h_curr_ptr.add(k - 1) }
            } else {
                NEG_INF
            };
            while j < inner_hi {
                unsafe {
                    let prev_h_k = *h_prev_ptr.add(k);
                    let prev_h_k1 = *h_prev_ptr.add(k + 1);
                    let prev_e_k1 = *e_ptr.add(k + 1);

                    let open_v = prev_h_k1 - go_i;
                    let ext_v = prev_e_k1 - ge_i;
                    let e_ext = ext_v >= open_v;
                    let e_val = if e_ext { ext_v } else { open_v };
                    *e_ptr.add(k) = e_val;

                    let open_h = prev_h - gap_open_h;
                    let ext_h = f_val - gap_ext_h;
                    let f_ext = ext_h >= open_h;
                    f_val = if f_ext { ext_h } else { open_h };

                    let sub = if qi == *t_ptr.add(j - 1) { match_s } else { mism_s };
                    let mut best = prev_h_k + sub;
                    let mut dir = 0u8;
                    if e_val > best {
                        best = e_val;
                        dir = 1;
                    }
                    if f_val > best {
                        best = f_val;
                        dir = 2;
                    }
                    *h_curr_ptr.add(k) = best;
                    prev_h = best;
                    *tb_ptr.add(row_off + k) = ((e_ext as u8) << 2) | ((f_ext as u8) << 3) | dir;
                }
                j += 1;
                k += 1;
            }

            // Right boundary cell j == n (uses go_r / ge_r for vertical gap E)
            if j_hi == n {
                let k = (n as isize + k_base) as usize;
                unsafe {
                    let prev_h_k = *h_prev_ptr.add(k);
                    let prev_h_k1 = *h_prev_ptr.add(k + 1);
                    let prev_e_k1 = *e_ptr.add(k + 1);

                    let open_v = prev_h_k1 - go_r;
                    let ext_v = prev_e_k1 - ge_r;
                    let e_ext = ext_v >= open_v;
                    let e_val = if e_ext { ext_v } else { open_v };
                    *e_ptr.add(k) = e_val;

                    let mut tb_byte = if e_ext { 4u8 } else { 0u8 };
                    if n > j_lo {
                        let open_h = prev_h - gap_open_h;
                        let ext_h = f_val - gap_ext_h;
                        if ext_h >= open_h {
                            tb_byte |= 8;
                            f_val = ext_h;
                        } else {
                            f_val = open_h;
                        }
                    }

                    let sub = if qi == *t_ptr.add(n - 1) { match_s } else { mism_s };
                    let mut best = prev_h_k + sub;
                    let mut dir = 0u8;
                    if e_val > best {
                        best = e_val;
                        dir = 1;
                    }
                    if f_val > best {
                        best = f_val;
                        dir = 2;
                    }
                    *h_curr_ptr.add(k) = best;
                    *tb_ptr.add(row_off + k) = tb_byte | dir;
                }
                if k + 1 < width {
                    self.h_curr[k + 1] = NEG_INF;
                    self.e_row[k + 1] = NEG_INF;
                }
            }

            std::mem::swap(&mut self.h_prev, &mut self.h_curr);
        }

        let end_k = (n as isize - m as isize - min_d) as usize;
        let final_score = self.h_prev[end_k];

        // Traceback! Reject (return None) if we touch the band edge `k == 0` or `k == width - 1`
        let mut i = m;
        let mut j = n;
        let mut state = 0u8; // 0=H, 1=E(D), 2=F(I)
        self.ops_rev.clear();
        self.ops_rev.reserve(m + n);
        let ops_rev = &mut self.ops_rev;

        while i > 0 || j > 0 {
            let d = j as isize - i as isize;
            if d <= min_d || d >= max_d {
                // Touched band edge (only allow if at boundary of grid itself)
                if !(i == 0 || j == 0 || i == m || j == n) {
                    return None;
                }
            }
            let k = (d - min_d) as usize;
            let cell = self.tb[i * width + k];

            if state == 0 {
                let dir = cell & 3;
                if dir == 0 && i > 0 && j > 0 {
                    ops_rev.push(0); // M
                    i -= 1;
                    j -= 1;
                } else if dir == 1 && i > 0 {
                    ops_rev.push(1); // D
                    if (cell & 4) != 0 {
                        state = 1;
                    }
                    i -= 1;
                } else if j > 0 {
                    ops_rev.push(2); // I
                    if (cell & 8) != 0 {
                        state = 2;
                    }
                    j -= 1;
                } else {
                    return None;
                }
            } else if state == 1 {
                ops_rev.push(1); // D
                if (cell & 4) == 0 {
                    state = 0;
                }
                i -= 1;
            } else {
                ops_rev.push(2); // I
                if (cell & 8) == 0 {
                    state = 0;
                }
                j -= 1;
            }
        }

        Some(build_align_result(q, t, final_score, ops_rev))
    }

    /// Exact full affine-gap Needleman-Wunsch with terminal vs internal gap penalties.
    fn align_full(&mut self, q: &[u8], t: &[u8], p: &AlignParams) -> AlignResult {
        let m = q.len();
        let n = t.len();
        let cols = n + 1;

        self.h_prev.clear();
        self.h_prev.resize(cols, NEG_INF);
        self.h_curr.clear();
        self.h_curr.resize(cols, NEG_INF);
        self.e_row.clear();
        self.e_row.resize(cols, NEG_INF);

        let tb_size = (m + 1) * cols;
        if self.tb.len() < tb_size {
            self.tb.resize(tb_size, 0);
        }

        let match_s = p.match_score;
        let mism_s = p.mismatch_score;
        let go_i = p.gapopen_int;
        let ge_i = p.gapext_int;
        let go_l = p.gapopen_left;
        let ge_l = p.gapext_left;
        let go_r = p.gapopen_right;
        let ge_r = p.gapext_right;

        // Row 0
        self.h_prev[0] = 0;
        for j in 1..=n {
            self.h_prev[j] = -(go_l + ((j - 1) as i32) * ge_l);
            self.tb[j] = 2; // I
        }

        for i in 1..=m {
            let qi = q[i - 1];
            let row_off = i * cols;
            let val0 = -(go_l + ((i - 1) as i32) * ge_l);
            self.h_curr[0] = val0;
            self.e_row[0] = val0;
            self.tb[row_off] = 1; // D

            let mut f_val = NEG_INF;
            let gap_open_h = if i == m { go_r } else { go_i };
            let gap_ext_h = if i == m { ge_r } else { ge_i };

            // Inner loop cleanly auto-vectorizable/pipelined
            for j in 1..=n {
                let mut tb_byte = 0u8;

                // Vertical gap E (from i-1, j)
                let gap_open_v = if j == n { go_r } else { go_i };
                let gap_ext_v = if j == n { ge_r } else { ge_i };
                let e_open = self.h_prev[j] - gap_open_v;
                let e_ext = self.e_row[j] - gap_ext_v;
                let e_val = if e_ext >= e_open {
                    tb_byte |= 4;
                    e_ext
                } else {
                    e_open
                };
                self.e_row[j] = e_val;

                // Horizontal gap F (from i, j-1)
                let f_open = self.h_curr[j - 1] - gap_open_h;
                let f_ext = f_val - gap_ext_h;
                f_val = if f_ext >= f_open {
                    tb_byte |= 8;
                    f_ext
                } else {
                    f_open
                };

                // Diagonal M
                let sub = if qi == t[j - 1] { match_s } else { mism_s };
                let diag = self.h_prev[j - 1] + sub;

                let mut best = diag;
                let mut dir = 0u8;
                if e_val > best {
                    best = e_val;
                    dir = 1;
                }
                if f_val > best {
                    best = f_val;
                    dir = 2;
                }

                self.h_curr[j] = best;
                self.tb[row_off + j] = tb_byte | dir;
            }

            std::mem::swap(&mut self.h_prev, &mut self.h_curr);
        }

        let final_score = self.h_prev[n];

        let mut i = m;
        let mut j = n;
        let mut state = 0u8;
        self.ops_rev.clear();
        self.ops_rev.reserve(m + n);
        let ops_rev = &mut self.ops_rev;

        while i > 0 || j > 0 {
            let cell = self.tb[i * cols + j];
            if state == 0 {
                let dir = cell & 3;
                if dir == 0 && i > 0 && j > 0 {
                    ops_rev.push(0);
                    i -= 1;
                    j -= 1;
                } else if dir == 1 && i > 0 {
                    ops_rev.push(1);
                    if (cell & 4) != 0 {
                        state = 1;
                    }
                    i -= 1;
                } else {
                    ops_rev.push(2);
                    if (cell & 8) != 0 {
                        state = 2;
                    }
                    j -= 1;
                }
            } else if state == 1 {
                ops_rev.push(1);
                if (cell & 4) == 0 {
                    state = 0;
                }
                i -= 1;
            } else {
                ops_rev.push(2);
                if (cell & 8) == 0 {
                    state = 0;
                }
                j -= 1;
            }
        }

        build_align_result(q, t, final_score, ops_rev)
    }
}

fn build_align_result(q: &[u8], t: &[u8], score: i32, ops_rev: &[u8]) -> AlignResult {
    let mut cigar: Vec<CigarOp> = Vec::with_capacity(16);
    for &op in ops_rev.iter().rev() {
        match (cigar.last_mut(), op) {
            (Some(CigarOp::M(n)), 0) => *n += 1,
            (Some(CigarOp::D(n)), 1) => *n += 1,
            (Some(CigarOp::I(n)), 2) => *n += 1,
            (_, 0) => cigar.push(CigarOp::M(1)),
            (_, 1) => cigar.push(CigarOp::D(1)),
            (_, _) => cigar.push(CigarOp::I(1)),
        }
    }

    // Identify first and last M op to separate terminal vs internal gaps
    let first_m = cigar.iter().position(|c| matches!(c, CigarOp::M(_)));
    let last_m = cigar.iter().rposition(|c| matches!(c, CigarOp::M(_)));

    let mut matches = 0usize;
    let mut mismatches = 0usize;
    let mut internal_gaps = 0usize;
    let mut internal_indels = 0usize;
    let mut terminal_gaps = 0usize;
    let mut terminal_indels = 0usize;
    let mut left_term_q = 0usize;
    let mut right_term_q = 0usize;
    let mut left_term_t = 0usize;
    let mut right_term_t = 0usize;

    let mut qi = 0usize;
    let mut ti = 0usize;

    for (idx, &op) in cigar.iter().enumerate() {
        let is_left_term = first_m.is_none_or(|fm| idx < fm);
        let is_right_term = last_m.is_some_and(|lm| idx > lm);
        let is_term = is_left_term || is_right_term;

        match op {
            CigarOp::M(len) => {
                let l = len as usize;
                for k in 0..l {
                    if q[qi + k] == t[ti + k] {
                        matches += 1;
                    } else {
                        mismatches += 1;
                    }
                }
                qi += l;
                ti += l;
            }
            CigarOp::D(len) => {
                let l = len as usize;
                if is_term {
                    terminal_gaps += l;
                    terminal_indels += 1;
                    if is_left_term {
                        left_term_q += l;
                    } else {
                        right_term_q += l;
                    }
                } else {
                    internal_gaps += l;
                    internal_indels += 1;
                }
                qi += l;
            }
            CigarOp::I(len) => {
                let l = len as usize;
                if is_term {
                    terminal_gaps += l;
                    terminal_indels += 1;
                    if is_left_term {
                        left_term_t += l;
                    } else {
                        right_term_t += l;
                    }
                } else {
                    internal_gaps += l;
                    internal_indels += 1;
                }
                ti += l;
            }
        }
    }

    AlignResult {
        score,
        qlen: q.len(),
        tlen: t.len(),
        matches,
        mismatches,
        internal_gaps,
        internal_indels,
        terminal_gaps,
        terminal_indels,
        left_term_q,
        right_term_q,
        left_term_t,
        right_term_t,
        cigar,
    }
}

/// Check whether an `AlignResult` passes all user acceptance filters (`--id`, `--maxid`, `--mid`, etc.).
pub fn passes_align_filters(
    aln: &AlignResult,
    q_seq: &[u8],
    t_seq: &[u8],
    opts: &Options,
) -> bool {
    let id_frac = aln.identity_pct(opts.iddef) / 100.0;
    if let Some(min_id) = opts.id {
        if id_frac + 1e-12 < min_id {
            return false;
        }
    }
    if let Some(max_id) = opts.maxid {
        if id_frac - 1e-12 > max_id {
            return false;
        }
    }
    if let Some(mid) = opts.mid {
        if aln.mid_pct() + 1e-9 < mid {
            return false;
        }
    }
    if opts.mincols > 0 && aln.internal_cols() < opts.mincols {
        return false;
    }
    if let Some(maxdiffs) = opts.maxdiffs {
        if aln.mismatches + aln.internal_gaps > maxdiffs {
            return false;
        }
    }
    if let Some(maxgaps) = opts.maxgaps {
        if aln.internal_gaps > maxgaps {
            return false;
        }
    }
    if let Some(maxsubs) = opts.maxsubs {
        if aln.mismatches > maxsubs {
            return false;
        }
    }
    if let Some(qcov) = opts.query_cov {
        if (aln.qcov_pct() / 100.0) + 1e-12 < qcov {
            return false;
        }
    }
    if let Some(tcov) = opts.target_cov {
        if (aln.tcov_pct() / 100.0) + 1e-12 < tcov {
            return false;
        }
    }
    if opts.leftjust && (aln.left_term_q > 0 || aln.left_term_t > 0) {
        return false;
    }
    if opts.rightjust && (aln.right_term_q > 0 || aln.right_term_t > 0) {
        return false;
    }
    if opts.idprefix > 0 {
        let p = opts.idprefix;
        if q_seq.len() < p || t_seq.len() < p || q_seq[..p] != t_seq[..p] {
            return false;
        }
    }
    if opts.idsuffix > 0 {
        let s = opts.idsuffix;
        if q_seq.len() < s
            || t_seq.len() < s
            || q_seq[q_seq.len() - s..] != t_seq[t_seq.len() - s..]
        {
            return false;
        }
    }
    true
}

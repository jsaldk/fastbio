//! Exact Gotoh (1982) affine-gap local alignment traceback (full and banded).
//! Gap of length k >= 1 has penalty `gap_first + (k - 1) * gap_ext`.

use crate::matrix::ScoringMatrix;

#[derive(Clone, Debug)]
pub struct Alignment {
    pub score: i32,
    pub q_start: usize, // 1-based inclusive
    pub q_end: usize,   // 1-based inclusive
    pub t_start: usize, // 1-based inclusive
    pub t_end: usize,   // 1-based inclusive
    pub aln_len: usize,
    pub n_ident: usize,
    pub n_sim: usize,
    pub n_mismatch: usize,
    pub n_gaps_q: usize,
    pub n_gaps_t: usize,
    pub n_gap_opens: usize,
    pub q_aln: Vec<u8>,   // ASCII aligned query with '-'
    pub mid_aln: Vec<u8>, // ':', '.', ' '
    pub t_aln: Vec<u8>,   // ASCII aligned target with '-'
}

impl Alignment {
    pub fn pct_ident(&self) -> f64 {
        if self.aln_len == 0 {
            0.0
        } else {
            100.0 * (self.n_ident as f64) / (self.aln_len as f64)
        }
    }

    pub fn pct_gid(&self) -> f64 {
        let ungapped = self.aln_len.saturating_sub(self.n_gaps_q + self.n_gaps_t);
        if ungapped == 0 {
            0.0
        } else {
            100.0 * (self.n_ident as f64) / (ungapped as f64)
        }
    }
}

const NEG_INF: i32 = -1_000_000_000;

// Packed traceback byte per cell:
// bits 0..1: H origin (0=STOP/0, 1=DIAG, 2=E(gap in q / left), 3=F(gap in t / up))
// bit  2:    E came from E-extend (1) vs H-open (0)
// bit  3:    F came from F-extend (1) vs H-open (0)
const TB_STOP: u8 = 0;
const TB_DIAG: u8 = 1;
const TB_E: u8 = 2;
const TB_F: u8 = 3;
const TB_E_EXT: u8 = 1 << 2;
const TB_F_EXT: u8 = 1 << 3;

/// Exact full Smith-Waterman Gotoh traceback.
/// Uses bounded window extraction for very large sequences to keep RAM modest.
pub fn traceback_sw(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
) -> Alignment {
    let m = q.len();
    let n = t.len();
    if m == 0 || n == 0 {
        return empty_alignment();
    }

    // If m * n > 2M cells, first find the exact end coordinate (end_i, end_j)
    // in O(m) RAM, then run reverse SW from (end_i, end_j) in O(m) RAM to find exact
    // start coordinate (start_i, start_j), and finally traceback on the small sub-box!
    if m.saturating_mul(n) > 2_000_000 {
        let (best_sc, end_i, end_j) = find_end_coord(q, t, mat, gap_first, gap_ext);
        if best_sc <= 0 {
            return empty_alignment();
        }
        let (start_i, start_j) = find_start_coord(q, t, mat, gap_first, gap_ext, end_i, end_j, best_sc);
        let sub_q = &q[start_i..=end_i];
        let sub_t = &t[start_j..=end_j];
        let mut aln = traceback_sw_direct(sub_q, sub_t, mat, gap_first, gap_ext);
        aln.q_start += start_i;
        aln.q_end += start_i;
        aln.t_start += start_j;
        aln.t_end += start_j;
        return aln;
    }

    traceback_sw_direct(q, t, mat, gap_first, gap_ext)
}

fn find_end_coord(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
) -> (i32, usize, usize) {
    let m = q.len();
    let n = t.len();
    let alpha = mat.alpha_size;
    let scores = &mat.scores;
    let mut h_col = vec![0i32; m];
    let mut e_col = vec![NEG_INF; m];
    let mut best = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    for j in 0..n {
        let row = &scores[(t[j] as usize) * alpha..(t[j] as usize + 1) * alpha];
        let mut h_diag = 0i32;
        let mut f_cur = NEG_INF;
        let mut h_up = 0i32;
        for i in 0..m {
            let old_h = h_col[i];
            let e_cur = e_col[i];
            f_cur = (h_up - gap_first).max(f_cur - gap_ext);
            let h_sub = h_diag + row[q[i] as usize] as i32;
            let h_cur = 0.max(h_sub).max(e_cur).max(f_cur);
            if h_cur > best {
                best = h_cur;
                best_i = i;
                best_j = j;
            }
            h_col[i] = h_cur;
            e_col[i] = (h_cur - gap_first).max(e_cur - gap_ext);
            h_diag = old_h;
            h_up = h_cur;
        }
    }
    (best, best_i, best_j)
}

#[allow(clippy::too_many_arguments)]
fn find_start_coord(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
    end_i: usize,
    end_j: usize,
    target_score: i32,
) -> (usize, usize) {
    let m = end_i + 1;
    let n = end_j + 1;
    let alpha = mat.alpha_size;
    let scores = &mat.scores;
    let mut h_col = vec![0i32; m];
    let mut e_col = vec![NEG_INF; m];

    let mut best = 0i32;
    let mut start_i = end_i;
    let mut start_j = end_j;

    for rj in 0..n {
        let j = end_j - rj;
        let row = &scores[(t[j] as usize) * alpha..(t[j] as usize + 1) * alpha];
        let mut h_diag = 0i32;
        let mut f_cur = NEG_INF;
        let mut h_up = 0i32;
        for ri in 0..m {
            let i = end_i - ri;
            let old_h = h_col[ri];
            let e_cur = e_col[ri];
            f_cur = (h_up - gap_first).max(f_cur - gap_ext);
            let h_sub = h_diag + row[q[i] as usize] as i32;
            let h_cur = 0.max(h_sub).max(e_cur).max(f_cur);
            if h_cur > best {
                best = h_cur;
                start_i = i;
                start_j = j;
            }
            if h_cur == target_score {
                return (i, j);
            }
            h_col[ri] = h_cur;
            e_col[ri] = (h_cur - gap_first).max(e_cur - gap_ext);
            h_diag = old_h;
            h_up = h_cur;
        }
    }
    (start_i, start_j)
}

fn traceback_sw_direct(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
) -> Alignment {
    let m = q.len();
    let n = t.len();
    let alpha = mat.alpha_size;
    let scores = &mat.scores;

    let mut tb = vec![0u8; m * n];
    let mut h_col = vec![0i32; m];
    let mut e_col = vec![NEG_INF; m];

    let mut best = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    for j in 0..n {
        let row = &scores[(t[j] as usize) * alpha..(t[j] as usize + 1) * alpha];
        let mut h_diag = 0i32;
        let mut f_cur = NEG_INF;
        let mut h_up = 0i32;
        let col_off = j * m;

        for i in 0..m {
            let old_h = h_col[i];
            let e_cur = e_col[i];

            let f_open = h_up - gap_first;
            let f_ext = f_cur - gap_ext;
            let (f_val, f_flag) = if f_ext > f_open {
                (f_ext, TB_F_EXT)
            } else {
                (f_open, 0u8)
            };
            f_cur = f_val;

            let h_sub = h_diag + row[q[i] as usize] as i32;
            let mut h_cur = 0i32;
            let mut dir = TB_STOP;
            if h_sub > h_cur {
                h_cur = h_sub;
                dir = TB_DIAG;
            }
            if e_cur > h_cur {
                h_cur = e_cur;
                dir = TB_E;
            }
            if f_cur > h_cur {
                h_cur = f_cur;
                dir = TB_F;
            }

            if h_cur > best {
                best = h_cur;
                best_i = i;
                best_j = j;
            }

            let e_open = h_cur - gap_first;
            let e_ext = e_cur - gap_ext;
            let (e_next, e_flag) = if e_ext > e_open {
                (e_ext, TB_E_EXT)
            } else {
                (e_open, 0u8)
            };

            // Note: e_flag stored at (i, j) describes how E(i, j+1) was computed!
            tb[col_off + i] = dir | f_flag | e_flag;
            h_col[i] = h_cur;
            e_col[i] = e_next;

            h_diag = old_h;
            h_up = h_cur;
        }
    }

    if best <= 0 {
        return empty_alignment();
    }

    reconstruct_alignment(q, t, mat, &tb, m, best, best_i, best_j)
}

/// Exact banded Gotoh traceback around diagonal `d_center` with half-width `band_half`.
pub fn traceback_banded_sw(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    gap_first: i32,
    gap_ext: i32,
    d_center: i32,
    band_half: i32,
) -> Alignment {
    let m = q.len();
    let n = t.len();
    if m == 0 || n == 0 {
        return empty_alignment();
    }
    let bh = band_half.max(0);
    let width = (2 * bh + 1) as usize;
    let d_low = d_center - bh;
    let d_high = d_center + bh;

    let j_start = d_low.max(0) as usize;
    let j_end_i32 = ((m as i32 - 1) + d_high).min(n as i32 - 1);
    if (j_start as i32) > j_end_i32 {
        return empty_alignment();
    }
    let j_end = j_end_i32 as usize;
    let n_cols = j_end - j_start + 1;

    let alpha = mat.alpha_size;
    let scores = &mat.scores;

    // Store traceback packed by (col - j_start, slot = (j - i) - d_low)
    let mut tb = vec![0u8; n_cols * width];
    let mut h_buf = vec![0i32; width + 1];
    let mut e_buf = vec![NEG_INF; width + 1];

    let mut best = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    for j in j_start..=j_end {
        let row = &scores[(t[j] as usize) * alpha..(t[j] as usize + 1) * alpha];
        let i_lo = (j as i32 - d_high).max(0) as usize;
        let i_hi = (j as i32 - d_low).min(m as i32 - 1) as usize;
        if i_lo > i_hi {
            continue;
        }
        let col_off = (j - j_start) * width;
        let mut h_up = 0i32;
        let mut f_cur = NEG_INF;

        for i in i_lo..=i_hi {
            let s = (j as i32 - i as i32 - d_low) as usize;
            let h_diag = if i > 0 && j > j_start { h_buf[s] } else { 0 };
            let e_cur = if s > 0 && j > j_start {
                e_buf[s - 1]
            } else {
                NEG_INF
            };

            let f_open = h_up - gap_first;
            let f_ext = f_cur - gap_ext;
            let (f_val, f_flag) = if f_ext > f_open {
                (f_ext, TB_F_EXT)
            } else {
                (f_open, 0u8)
            };
            f_cur = f_val;

            let h_sub = h_diag + row[q[i] as usize] as i32;
            let mut h_cur = 0i32;
            let mut dir = TB_STOP;
            if h_sub > h_cur {
                h_cur = h_sub;
                dir = TB_DIAG;
            }
            if e_cur > h_cur {
                h_cur = e_cur;
                dir = TB_E;
            }
            if f_cur > h_cur {
                h_cur = f_cur;
                dir = TB_F;
            }

            if h_cur > best {
                best = h_cur;
                best_i = i;
                best_j = j;
            }

            let e_open = h_cur - gap_first;
            let e_ext = e_cur - gap_ext;
            let (e_next, e_flag) = if e_ext > e_open {
                (e_ext, TB_E_EXT)
            } else {
                (e_open, 0u8)
            };

            tb[col_off + s] = dir | f_flag | e_flag;
            h_buf[s] = h_cur;
            e_buf[s] = e_next;
            h_up = h_cur;
        }
    }

    if best <= 0 {
        return empty_alignment();
    }

    // Backtrack in banded table
    let alpha_chars = mat.alpha_chars();
    let mut q_rev = Vec::new();
    let mut m_rev = Vec::new();
    let mut t_rev = Vec::new();

    let mut i = best_i as i32;
    let mut j = best_j as i32;
    let mut state = 0u8; // 0=H, 1=E, 2=F
    let mut q_start = best_i;
    let mut t_start = best_j;
    let mut n_ident = 0usize;
    let mut n_sim = 0usize;
    let mut n_mismatch = 0usize;
    let mut n_gaps_q = 0usize;
    let mut n_gaps_t = 0usize;
    let mut n_gap_opens = 0usize;

    while i >= 0 && j >= j_start as i32 {
        let s = j - i - d_low;
        if s < 0 || s as usize >= width {
            break;
        }
        let cell = tb[(j as usize - j_start) * width + s as usize];
        match state {
            0 => {
                match cell & 3 {
                    TB_STOP => break,
                    TB_DIAG => {
                        let qa = q[i as usize];
                        let tb_sym = t[j as usize];
                        let qc = alpha_chars[qa as usize];
                        let tc = alpha_chars[tb_sym as usize];
                        q_rev.push(qc);
                        t_rev.push(tc);
                        if qa == tb_sym {
                            m_rev.push(b':');
                            n_ident += 1;
                            n_sim += 1;
                        } else if mat.score(qa, tb_sym) > 0 {
                            m_rev.push(b'.');
                            n_sim += 1;
                            n_mismatch += 1;
                        } else {
                            m_rev.push(b' ');
                            n_mismatch += 1;
                        }
                        q_start = i as usize;
                        t_start = j as usize;
                        i -= 1;
                        j -= 1;
                    }
                    TB_E => {
                        state = 1;
                        n_gap_opens += 1;
                    }
                    TB_F => {
                        state = 2;
                        n_gap_opens += 1;
                    }
                    _ => break,
                }
            }
            1 => {
                // Gap in query: consume t[j]
                let tc = alpha_chars[t[j as usize] as usize];
                q_rev.push(b'-');
                m_rev.push(b' ');
                t_rev.push(tc);
                t_start = j as usize;
                n_gaps_q += 1;
                let prev_j = j - 1;
                if prev_j < j_start as i32 {
                    break;
                }
                let prev_s = prev_j - i - d_low;
                if prev_s < 0 || prev_s as usize >= width {
                    state = 0;
                } else {
                    let prev_cell = tb[(prev_j as usize - j_start) * width + prev_s as usize];
                    if (prev_cell & TB_E_EXT) == 0 {
                        state = 0;
                    }
                }
                j = prev_j;
            }
            _ => {
                // Gap in target: consume q[i]
                let qc = alpha_chars[q[i as usize] as usize];
                q_rev.push(qc);
                m_rev.push(b' ');
                t_rev.push(b'-');
                q_start = i as usize;
                n_gaps_t += 1;
                if (cell & TB_F_EXT) == 0 {
                    state = 0;
                }
                i -= 1;
            }
        }
    }

    q_rev.reverse();
    m_rev.reverse();
    t_rev.reverse();

    Alignment {
        score: best,
        q_start: q_start + 1,
        q_end: best_i + 1,
        t_start: t_start + 1,
        t_end: best_j + 1,
        aln_len: q_rev.len(),
        n_ident,
        n_sim,
        n_mismatch,
        n_gaps_q,
        n_gaps_t,
        n_gap_opens,
        q_aln: q_rev,
        mid_aln: m_rev,
        t_aln: t_rev,
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_alignment(
    q: &[u8],
    t: &[u8],
    mat: &ScoringMatrix,
    tb: &[u8],
    m: usize,
    best: i32,
    best_i: usize,
    best_j: usize,
) -> Alignment {
    let alpha_chars = mat.alpha_chars();
    let mut q_rev = Vec::new();
    let mut m_rev = Vec::new();
    let mut t_rev = Vec::new();

    let mut i = best_i as i32;
    let mut j = best_j as i32;
    let mut state = 0u8; // 0=H, 1=E, 2=F
    let mut q_start = best_i;
    let mut t_start = best_j;
    let mut n_ident = 0usize;
    let mut n_sim = 0usize;
    let mut n_mismatch = 0usize;
    let mut n_gaps_q = 0usize;
    let mut n_gaps_t = 0usize;
    let mut n_gap_opens = 0usize;

    while i >= 0 && j >= 0 {
        let cell = tb[(j as usize) * m + (i as usize)];
        match state {
            0 => match cell & 3 {
                TB_STOP => break,
                TB_DIAG => {
                    let qa = q[i as usize];
                    let tb_sym = t[j as usize];
                    let qc = alpha_chars[qa as usize];
                    let tc = alpha_chars[tb_sym as usize];
                    q_rev.push(qc);
                    t_rev.push(tc);
                    if qa == tb_sym {
                        m_rev.push(b':');
                        n_ident += 1;
                        n_sim += 1;
                    } else if mat.score(qa, tb_sym) > 0 {
                        m_rev.push(b'.');
                        n_sim += 1;
                        n_mismatch += 1;
                    } else {
                        m_rev.push(b' ');
                        n_mismatch += 1;
                    }
                    q_start = i as usize;
                    t_start = j as usize;
                    i -= 1;
                    j -= 1;
                }
                TB_E => {
                    state = 1;
                    n_gap_opens += 1;
                }
                TB_F => {
                    state = 2;
                    n_gap_opens += 1;
                }
                _ => break,
            },
            1 => {
                // E(i, j): gap in query consuming t[j]
                let tc = alpha_chars[t[j as usize] as usize];
                q_rev.push(b'-');
                m_rev.push(b' ');
                t_rev.push(tc);
                t_start = j as usize;
                n_gaps_q += 1;
                if j == 0 {
                    break;
                }
                let prev_cell = tb[((j - 1) as usize) * m + (i as usize)];
                if (prev_cell & TB_E_EXT) == 0 {
                    state = 0;
                }
                j -= 1;
            }
            _ => {
                // F(i, j): gap in target consuming q[i]
                let qc = alpha_chars[q[i as usize] as usize];
                q_rev.push(qc);
                m_rev.push(b' ');
                t_rev.push(b'-');
                q_start = i as usize;
                n_gaps_t += 1;
                if (cell & TB_F_EXT) == 0 {
                    state = 0;
                }
                i -= 1;
            }
        }
    }

    q_rev.reverse();
    m_rev.reverse();
    t_rev.reverse();

    Alignment {
        score: best,
        q_start: q_start + 1,
        q_end: best_i + 1,
        t_start: t_start + 1,
        t_end: best_j + 1,
        aln_len: q_rev.len(),
        n_ident,
        n_sim,
        n_mismatch,
        n_gaps_q,
        n_gaps_t,
        n_gap_opens,
        q_aln: q_rev,
        mid_aln: m_rev,
        t_aln: t_rev,
    }
}

fn empty_alignment() -> Alignment {
    Alignment {
        score: 0,
        q_start: 0,
        q_end: 0,
        t_start: 0,
        t_end: 0,
        aln_len: 0,
        n_ident: 0,
        n_sim: 0,
        n_mismatch: 0,
        n_gaps_q: 0,
        n_gaps_t: 0,
        n_gap_opens: 0,
        q_aln: Vec::new(),
        mid_aln: Vec::new(),
        t_aln: Vec::new(),
    }
}

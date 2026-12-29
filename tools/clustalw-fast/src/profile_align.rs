#![allow(clippy::too_many_arguments, clippy::type_complexity, clippy::needless_range_loop)]

use std::sync::OnceLock;

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::matrices::get_profile_align_matrix;
use crate::params::{
    aa_code, IterationMode, OutputOrder, UserParams, GAP_POS1, GAP_POS2, INT_SCALE_FACTOR, MAX_AA,
    NUMRES,
};
use crate::simd::prf_score_matrix_i16;
use crate::tree_nj::{AlignmentSteps, StepChild};

const PASCARELLA_RES: &[u8] = b"ACDEFGHKILMNPQRSTVYW";
const PASCARELLA_PROB: [i32; 20] = [
    87, 87, 104, 69, 80, 139, 100, 104, 68, 79, 71, 137, 126, 93, 128, 124, 111, 75, 100, 77,
];

struct ProfileData {
    /// Flat `prf_len + 2` rows of 32 residue entries (index 0 unused; cols 1..=prf_len)
    cols: Vec<[i32; NUMRES]>,
    gap_col: Vec<i32>,
    len_col: Vec<i32>,
}

impl ProfileData {
    fn new() -> Self {
        Self {
            cols: Vec::new(),
            gap_col: Vec::new(),
            len_col: Vec::new(),
        }
    }

    fn reset(&mut self, prf_len: usize) {
        let need = prf_len + 2;
        self.cols.clear();
        self.cols.resize(need, [0i32; NUMRES]);
        self.gap_col.clear();
        self.gap_col.resize(need, 0);
        self.len_col.clear();
        self.len_col.resize(need, 0);
    }
}

struct GapCoeffScratch {
    gaps: Vec<i32>,
    v_weight: Vec<i32>,
    res_weight: Vec<i32>,
    hyd_weight: Vec<i32>,
    hyd: Vec<u8>,
    gap_pos: Vec<i32>,
}

impl GapCoeffScratch {
    fn new() -> Self {
        Self {
            gaps: Vec::new(),
            v_weight: Vec::new(),
            res_weight: Vec::new(),
            hyd_weight: Vec::new(),
            hyd: Vec::new(),
            gap_pos: Vec::new(),
        }
    }
}

struct ProfileScratch {
    p1: ProfileData,
    p2: ProfileData,
    gap_sc: GapCoeffScratch,
    score_mat: Vec<i32>,
    p1_i16: Vec<i16>,
    p2_i16: Vec<i16>,
    hh: Vec<i32>,
    dd: Vec<i32>,
    rr: Vec<i32>,
    ss: Vec<i32>,
    gs: Vec<i32>,
    displ: Vec<i32>,
    path1: Vec<u8>,
    path2: Vec<u8>,
}

impl ProfileScratch {
    fn new() -> Self {
        Self {
            p1: ProfileData::new(),
            p2: ProfileData::new(),
            gap_sc: GapCoeffScratch::new(),
            score_mat: Vec::new(),
            p1_i16: Vec::new(),
            p2_i16: Vec::new(),
            hh: Vec::new(),
            dd: Vec::new(),
            rr: Vec::new(),
            ss: Vec::new(),
            gs: Vec::new(),
            displ: Vec::new(),
            path1: Vec::new(),
            path2: Vec::new(),
        }
    }
}

fn pascarella_lut() -> &'static [i32; 32] {
    static LUT: OnceLock<[i32; 32]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0i32; 32];
        for (idx, &ch) in PASCARELLA_RES.iter().enumerate() {
            for r in 0..=MAX_AA {
                if aa_code(r as u8) == ch {
                    lut[r] = 180 - PASCARELLA_PROB[idx];
                }
            }
        }
        lut
    })
}

fn percent_id_profile(s1: &[u8], s2: &[u8], prf_len: usize) -> f32 {
    let mut count = 0i32;
    let mut total = 0i32;
    for i in 0..prf_len {
        let a = s1[i];
        let b = s2[i];
        if (a as usize) < MAX_AA {
            total += 1;
            if a == b {
                count += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        100.0 * (count as f32) / (total as f32)
    }
}

#[allow(clippy::too_many_arguments)]
fn calc_gap_coeff(
    profile: &mut ProfileData,
    seq_array: &[Vec<u8>],
    first_seq: usize,
    last_seq: usize,
    prf_len: usize,
    params: &UserParams,
    gap_coef: i32,
    len_coef: i32,
    sc: &mut GapCoeffScratch,
) {
    let num_seq = last_seq - first_seq;
    let pcid = if num_seq == 2 {
        percent_id_profile(&seq_array[first_seq], &seq_array[first_seq + 1], prf_len) as i32
    } else {
        0
    };

    let (n_var_pen, n_hyd_pen, n_pref_pen, gdist) = if !params.no_var_penalties && pcid > 60 {
        (false, true, true, params.gap_dist)
    } else {
        (
            true,
            params.no_hyd_penalties,
            params.no_pref_penalties,
            params.gap_dist,
        )
    };

    let need = prf_len + 2;
    sc.gaps.clear();
    sc.gaps.resize(need, 0);
    let gaps = &mut sc.gaps;
    for seq in &seq_array[first_seq..last_seq] {
        let mut is = 0usize;
        let mut ie = prf_len;
        if !params.use_end_gaps && !params.end_gap_penalties {
            while is < prf_len && (seq[is] as usize) > MAX_AA {
                is += 1;
            }
            while ie > 0 && (seq[ie - 1] as usize) > MAX_AA {
                ie -= 1;
            }
        }
        for j in is..ie {
            if (seq[j] as usize) > MAX_AA {
                gaps[j] += 1;
            }
        }
    }

    let dna_flag = params.dna_flag;

    // Variable gap penalties (only if !dna_flag && !n_var_pen)
    if !dna_flag && !n_var_pen {
        sc.v_weight.clear();
        sc.v_weight.resize(need, 100);
        let vwindow = 5isize;
        let vll = 50i32;
        for i in 0..prf_len {
            let mut w = 0i32;
            let mut t = 0i32;
            let start = (i as isize - vwindow).max(0) as usize;
            let end = ((i as isize + vwindow) as usize).min(prf_len);
            for j in start..end {
                let ix1 = seq_array[first_seq][j];
                let ix2 = seq_array[first_seq + 1][j];
                if (ix1 as usize) > MAX_AA || (ix2 as usize) > MAX_AA {
                    continue;
                }
                if aa_code(ix1) == aa_code(ix2) {
                    w += 1;
                }
                t += 1;
            }
            w += t;
            let mut val = if t > 0 { (w * 100) / (2 * t) } else { 100 };
            if val < vll {
                val = vll;
            }
            sc.v_weight[i] = val;
        }
    }

    // Residue-specific penalties (Pascarella)
    if !dna_flag && !n_pref_pen {
        sc.res_weight.clear();
        sc.res_weight.resize(need, 0);
        let pas_lut = pascarella_lut();
        for i in 0..prf_len {
            let mut acc = 0i32;
            for seq in &seq_array[first_seq..last_seq] {
                let ix = seq[i] as usize;
                if ix <= MAX_AA {
                    acc += pas_lut[ix];
                }
            }
            sc.res_weight[i] = acc / (num_seq as i32);
        }
    }

    // Hydrophilic stretch penalties
    if !dna_flag && !n_hyd_pen {
        sc.hyd_weight.clear();
        sc.hyd_weight.resize(need, 0);
        let mut is_hyd = [false; 32];
        for b in params.hyd_residues.bytes() {
            for r in 0..=MAX_AA {
                if aa_code(r as u8) == b {
                    is_hyd[r] = true;
                }
            }
        }
        sc.hyd.clear();
        sc.hyd.resize(need, 0);
        for seq in &seq_array[first_seq..last_seq] {
            for i in 0..prf_len {
                let r = seq[i] as usize;
                sc.hyd[i] = if r <= MAX_AA && is_hyd[r] { 1 } else { 0 };
            }
            let mut i = 0usize;
            while i < prf_len {
                if sc.hyd[i] == 0 {
                    i += 1;
                } else {
                    let s = i;
                    while i < prf_len && sc.hyd[i] != 0 {
                        i += 1;
                    }
                    let e = i;
                    if e - s > 3 {
                        for j in s..e {
                            sc.hyd_weight[j] += 100;
                        }
                    }
                }
            }
        }
        let scale = num_seq as f32;
        for w in sc.hyd_weight.iter_mut().take(prf_len) {
            *w = ((*w as f32) / scale) as i32;
        }
    }

    // Mark residues close to an existing gap
    sc.gap_pos.clear();
    sc.gap_pos.resize(need, 0);
    let gap_pos = &mut sc.gap_pos;
    if dna_flag || gdist <= 0 {
        gap_pos[..prf_len].copy_from_slice(&gaps[..prf_len]);
    } else {
        let mut i = 0isize;
        let plen = prf_len as isize;
        let gd = gdist as isize;
        while i < plen {
            if gaps[i as usize] <= 0 {
                gap_pos[i as usize] = gaps[i as usize];
                i += 1;
            } else {
                for j in (-gd + 1)..0 {
                    let pos = i + j;
                    if pos >= 0 && pos < plen {
                        let g = gaps[pos as usize];
                        if g == 0 || g < j as i32 {
                            gap_pos[pos as usize] = j as i32;
                        }
                    }
                }
                while i < plen && gaps[i as usize] > 0 {
                    gap_pos[i as usize] = gaps[i as usize];
                    i += 1;
                }
                let mut j = 0isize;
                while j < gd {
                    let pos = i + j;
                    if pos < plen && gaps[pos as usize] > 0 {
                        break;
                    }
                    if pos >= 0 && pos < plen {
                        let g = gaps[pos as usize];
                        if g == 0 || g < -(j as i32) {
                            gap_pos[pos as usize] = -(j as i32) - 1;
                        }
                    }
                    j += 1;
                }
                i += j;
            }
        }
    }

    let v_weight = &sc.v_weight;
    let res_weight = &sc.res_weight;
    let hyd_weight = &sc.hyd_weight;
    for j in 0..prf_len {
        if gap_pos[j] <= 0 {
            if !dna_flag {
                let mut gw = 1.0f32;
                let mut h = false;
                if !n_var_pen {
                    gw *= (v_weight[j] as f32) / 100.0;
                }
                if !n_hyd_pen && hyd_weight[j] > 0 {
                    gw *= 0.5;
                    h = true;
                }
                if !n_pref_pen && !h {
                    gw *= (res_weight[j] as f32) / 100.0;
                }
                gw *= gap_coef as f32;
                profile.gap_col[j + 1] = gw as i32;
                profile.len_col[j + 1] = len_coef;
            } else {
                profile.gap_col[j + 1] = gap_coef;
                profile.len_col[j + 1] = len_coef;
            }

            if gap_pos[j] < 0 {
                let factor = 2.0 + 2.0 * ((gdist + gap_pos[j]) as f64) / (gdist as f64);
                profile.gap_col[j + 1] = ((profile.gap_col[j + 1] as f64) * factor) as i32;
            }
        } else {
            let scale = ((num_seq as i32 - gaps[j]) as f32) / (num_seq as f32);
            profile.gap_col[j + 1] = (scale * (gap_coef as f32)) as i32;
            profile.len_col[j + 1] = (0.5 * (len_coef as f64)) as i32;
        }

        if profile.gap_col[j + 1] <= 0 {
            profile.gap_col[j + 1] = 1;
        }
        if profile.len_col[j + 1] <= 0 {
            profile.len_col[j + 1] = 1;
        }
    }

    if params.end_gap_penalties {
        profile.gap_col[0] = gap_coef;
        profile.len_col[0] = len_coef;
    } else {
        profile.gap_col[0] = 0;
        profile.len_col[0] = 0;
        profile.gap_col[prf_len] = 0;
        profile.len_col[prf_len] = 0;
    }
}

fn calc_profile_with_sub(
    profile: &mut ProfileData,
    seq_array: &[Vec<u8>],
    gaps: &[i32],
    matrix: &[[i32; NUMRES]; NUMRES],
    aln_weight: &[i32],
    first_seq: usize,
    last_seq: usize,
    prf_len: usize,
) {
    let num_seq = (last_seq - first_seq) as i32;
    let mut sum2 = 0i32;
    for &w in &aln_weight[first_seq..last_seq] {
        sum2 += w;
    }
    let gp1 = GAP_POS1 as usize;
    let gp2 = GAP_POS2 as usize;

    let mut col_w = [0i32; NUMRES];
    for pos in 0..prf_len {
        if gaps[pos] == num_seq {
            for res in 0..=MAX_AA {
                profile.cols[pos + 1][res] = matrix[res][gp1];
            }
            profile.cols[pos + 1][gp1] = matrix[gp1][gp1];
            profile.cols[pos + 1][gp2] = matrix[gp2][gp1];
        } else {
            col_w.fill(0);
            for seq in first_seq..last_seq {
                let r = seq_array[seq][pos] as usize;
                if r <= MAX_AA || r == gp1 || r == gp2 {
                    col_w[r] += aln_weight[seq];
                }
            }
            let scale = ((num_seq - gaps[pos]) as f32) / (num_seq as f32);
            let sum2_f = sum2 as f32;
            let mut acc = [0i32; NUMRES];
            for aa in 0..=MAX_AA {
                let w = col_w[aa];
                if w != 0 {
                    let mrow = &matrix[aa];
                    for res in 0..=MAX_AA {
                        acc[res] += w * mrow[res];
                    }
                    acc[gp1] += w * mrow[gp1];
                    acc[gp2] += w * mrow[gp2];
                }
            }
            for &gidx in &[gp1, gp2] {
                let w = col_w[gidx];
                if w != 0 {
                    let mrow = &matrix[gidx];
                    for res in 0..=MAX_AA {
                        acc[res] += w * mrow[res];
                    }
                    acc[gp1] += w * mrow[gp1];
                    acc[gp2] += w * mrow[gp2];
                }
            }
            let out_col = &mut profile.cols[pos + 1];
            for res in 0..=MAX_AA {
                out_col[res] = (((acc[res] as f32) / sum2_f) * scale) as i32;
            }
            out_col[gp1] = (((acc[gp1] as f32) / sum2_f) * scale) as i32;
            out_col[gp2] = (((acc[gp2] as f32) / sum2_f) * scale) as i32;
        }
    }
}

fn calc_standard_profile(
    profile: &mut ProfileData,
    seq_array: &[Vec<u8>],
    aln_weight: &[i32],
    first_seq: usize,
    last_seq: usize,
    prf_len: usize,
) {
    let gp1 = GAP_POS1 as usize;
    let gp2 = GAP_POS2 as usize;
    let mut sum2 = 0i32;
    for &w in &aln_weight[first_seq..last_seq] {
        sum2 += w;
    }
    let mut col_w = [0i32; NUMRES];
    for r in 0..prf_len {
        if sum2 == 0 {
            profile.cols[r + 1].fill(0);
        } else {
            col_w.fill(0);
            for seq in first_seq..last_seq {
                let v = seq_array[seq][r] as usize;
                if v <= MAX_AA || v == gp1 || v == gp2 {
                    col_w[v] += aln_weight[seq];
                }
            }
            for d in 0..=MAX_AA {
                profile.cols[r + 1][d] = (10.0 * (col_w[d] as f32) / (sum2 as f32)) as i32;
            }
            profile.cols[r + 1][gp1] = (10.0 * (col_w[gp1] as f32) / (sum2 as f32)) as i32;
            profile.cols[r + 1][gp2] = (10.0 * (col_w[gp2] as f32) / (sum2 as f32)) as i32;
        }
    }
}

struct ProgAlignCtx<'a> {
    p1_gap: &'a [i32],
    p1_len: &'a [i32],
    p2_gap: &'a [i32],
    p2_len: &'a [i32],
    prf_len1: usize,
    prf_len2: usize,
    end_gap_penalties: bool,
    score_mat: &'a [i32], // (prf_len1) x (prf_len2), 0-indexed: score(i1, j1) = score_mat[(i1-1)*prf_len2 + (j1-1)]
    hh: &'a mut [i32],
    dd: &'a mut [i32],
    rr: &'a mut [i32],
    ss: &'a mut [i32],
    gs: &'a mut [i32],
    displ: &'a mut [i32],
    print_ptr: usize,
    last_print: i32,
}

impl<'a> ProgAlignCtx<'a> {
    #[inline]
    fn prf_score(&self, n: usize, m: usize) -> i32 {
        self.score_mat[(n - 1) * self.prf_len2 + (m - 1)]
    }

    #[inline]
    fn open_penalty1(&self, i: usize, j: usize) -> i32 {
        if !self.end_gap_penalties && (i == 0 || i == self.prf_len1) {
            return 0;
        }
        self.p2_gap[j] + self.p1_gap[i]
    }

    #[inline]
    fn ext_penalty1(&self, i: usize, j: usize) -> i32 {
        if !self.end_gap_penalties && (i == 0 || i == self.prf_len1) {
            return 0;
        }
        self.p2_len[j]
    }

    fn gap_penalty1(&self, i: usize, j: usize, k: usize) -> i32 {
        if k == 0 {
            return 0;
        }
        if !self.end_gap_penalties && (i == 0 || i == self.prf_len1) {
            return 0;
        }
        let g = self.p2_gap[j] + self.p1_gap[i];
        let mut h = 0i32;
        let lim = k.min(self.prf_len2.saturating_sub(j));
        for ix in 0..lim {
            h += self.p2_len[ix + j];
        }
        g + h
    }

    #[inline]
    fn open_penalty2(&self, i: usize, j: usize) -> i32 {
        if !self.end_gap_penalties && (j == 0 || j == self.prf_len2) {
            return 0;
        }
        self.p1_gap[i] + self.p2_gap[j]
    }

    #[inline]
    fn ext_penalty2(&self, i: usize, j: usize) -> i32 {
        if !self.end_gap_penalties && (j == 0 || j == self.prf_len2) {
            return 0;
        }
        self.p1_len[i]
    }

    fn gap_penalty2(&self, i: usize, j: usize, k: usize) -> i32 {
        if k == 0 {
            return 0;
        }
        if !self.end_gap_penalties && (j == 0 || j == self.prf_len2) {
            return 0;
        }
        let g = self.p1_gap[i] + self.p2_gap[j];
        let mut h = 0i32;
        let lim = k.min(self.prf_len1.saturating_sub(i));
        for ix in 0..lim {
            h += self.p1_len[ix + i];
        }
        g + h
    }

    #[inline]
    fn prog_del(&mut self, k: i32) {
        if self.last_print < 0 {
            self.displ[self.print_ptr - 1] -= k;
            self.last_print = self.displ[self.print_ptr - 1];
        } else {
            self.last_print = -k;
            self.displ[self.print_ptr] = -k;
            self.print_ptr += 1;
        }
    }

    #[inline]
    fn prog_add(&mut self, k: i32) {
        if self.last_print < 0 {
            self.displ[self.print_ptr - 1] = k;
            self.displ[self.print_ptr] = self.last_print;
            self.print_ptr += 1;
        } else {
            self.last_print = k;
            self.displ[self.print_ptr] = k;
            self.print_ptr += 1;
        }
    }

    #[inline]
    fn prog_align(&mut self) {
        self.last_print = 0;
        self.displ[self.print_ptr] = 0;
        self.print_ptr += 1;
    }

    fn prog_diff(&mut self, a: usize, b: usize, m: usize, n: usize, go1: i32, go2: i32) -> i32 {
        if n == 0 {
            if m > 0 {
                self.prog_del(m as i32);
            }
            return -self.gap_penalty1(a, b, m);
        }

        if m <= 1 {
            if m == 0 {
                self.prog_add(n as i32);
                return -self.gap_penalty2(a, b, n);
            }
            let mut midh = if go1 == 0 {
                -self.gap_penalty1(a + 1, b + 1, n)
            } else {
                -self.gap_penalty2(a + 1, b, 1) - self.gap_penalty1(a + 1, b + 1, n)
            };
            let mut midj = 0usize;
            for j in 1..=n {
                let hh = -self.gap_penalty1(a, b + 1, j - 1)
                    + self.prf_score(a + 1, b + j)
                    - self.gap_penalty1(a + 1, b + j + 1, n - j);
                if hh > midh {
                    midh = hh;
                    midj = j;
                }
            }
            if midj == 0 {
                self.prog_add(n as i32);
                self.prog_del(1);
            } else {
                if midj > 1 {
                    self.prog_add((midj - 1) as i32);
                }
                self.prog_align();
                if midj < n {
                    self.prog_add((n - midj) as i32);
                }
            }
            return midh;
        }

        let midi = m / 2;

        // Forward half
        self.hh[0] = 0;
        let mut t = -self.open_penalty1(a, b + 1);
        let mut tl = -self.ext_penalty1(a, b + 1);
        for j in 1..=n {
            t += tl;
            self.hh[j] = t;
            self.dd[j] = t - self.open_penalty2(a + 1, b + j);
        }

        t = if go1 == 0 {
            0
        } else {
            -self.open_penalty2(a + 1, b)
        };
        tl = -self.ext_penalty2(a + 1, b);

        let end_gap = self.end_gap_penalties;
        let plen1 = self.prf_len1;
        let plen2 = self.prf_len2;

        let peel_last = !end_gap && (b + n == plen2);
        let j_hot = if peel_last { n - 1 } else { n };

        for i in 1..=midi {
            let ai = a + i;
            let s_row = (ai - 1) * plen2;
            let p1g_ai = self.p1_gap[ai];
            let p1l_ai = self.p1_len[ai];
            let p1g_l = p1g_ai + p1l_ai;
            let no_gap1 = !end_gap && (ai == 0 || ai == plen1);

            let mut s = self.hh[0];
            t += tl;
            let mut hh = t;
            self.hh[0] = hh;
            let mut f = t - self.open_penalty1(ai, b + 1);

            let sm = &self.score_mat[s_row + b..s_row + b + j_hot];
            let p2g = &self.p2_gap[b + 1..b + 1 + j_hot];
            let p2l = &self.p2_len[b + 1..b + 1 + j_hot];
            let hh_s = &mut self.hh[1..=j_hot];
            let dd_s = &mut self.dd[1..=j_hot];

            if !no_gap1 {
                for k in 0..j_hot {
                    let g = p2g[k] + p1g_ai;
                    let h1 = p2l[k];
                    let t1 = hh - g - h1;
                    f = (f - h1).max(t1);

                    let hj = hh_s[k];
                    let t2 = hj - (p2g[k] + p1g_l);
                    let e = (dd_s[k] - p1l_ai).max(t2);

                    hh = (s + sm[k]).max(f).max(e);
                    s = hj;
                    hh_s[k] = hh;
                    dd_s[k] = e;
                }
            } else {
                for k in 0..j_hot {
                    if hh > f {
                        f = hh;
                    }
                    let hj = hh_s[k];
                    let t2 = hj - (p2g[k] + p1g_l);
                    let e = (dd_s[k] - p1l_ai).max(t2);

                    hh = (s + sm[k]).max(f).max(e);
                    s = hj;
                    hh_s[k] = hh;
                    dd_s[k] = e;
                }
            }

            if peel_last {
                let j = n;
                let bj = b + j;
                let (g1, h1) = if no_gap1 {
                    (0, 0)
                } else {
                    (self.p2_gap[bj] + p1g_ai, self.p2_len[bj])
                };
                let t1 = hh - g1 - h1;
                f = (f - h1).max(t1);

                let hj = self.hh[j];
                let e = self.dd[j].max(hj);
                hh = (s + self.score_mat[s_row + (bj - 1)]).max(f).max(e);
                self.hh[j] = hh;
                self.dd[j] = e;
            }
        }
        self.dd[0] = self.hh[0];

        // Reverse half
        self.rr[n] = 0;
        tl = 0;
        for j in (0..n).rev() {
            let g = -self.open_penalty1(a + m, b + j + 1);
            tl -= self.ext_penalty1(a + m, b + j + 1);
            self.rr[j] = g + tl;
            let op2 = self.open_penalty2(a + m, b + j);
            self.ss[j] = self.rr[j] - op2;
            self.gs[j] = op2;
        }

        let peel_first = !end_gap && b == 0;
        let j_lo = if peel_first { 1 } else { 0 };
        tl = 0;
        for i in (midi..m).rev() {
            let ai = a + i;
            let ai1 = ai + 1;
            let s_row = (ai1 - 1) * plen2;
            let no_gap1 = !end_gap && (ai == 0 || ai == plen1);
            let p1g_ai = self.p1_gap[ai];
            let p1g_ai1 = self.p1_gap[ai1];
            let p1l_ai1 = self.p1_len[ai1];
            let is_last = i == m - 1;
            let p1g_ai2 = if is_last { 0 } else { self.p1_gap[ai + 2] };
            let e_delta = p1g_ai2 - p1g_ai1 - p1l_ai1;

            let mut s = self.rr[n];
            let g0 = if go2 == 0 {
                0
            } else {
                -self.open_penalty2(ai1, b + n)
            };
            tl -= self.ext_penalty2(ai1, b + n);
            let mut hh = g0 + tl;
            self.rr[n] = hh;
            let mut prev_t = self.open_penalty1(ai, b + n);
            let mut f = self.rr[n] - prev_t;

            if !no_gap1 && !is_last {
                let p2g1 = &self.p2_gap[b + 1..b + 1 + n];
                let p2g0 = &self.p2_gap[b..b + n];
                let p2l1 = &self.p2_len[b + 1..b + 1 + n];
                let sm = &self.score_mat[s_row + b..s_row + b + n];
                for j in (j_lo..n).rev() {
                    let g1 = p2g1[j] + p1g_ai;
                    let h1 = p2l1[j];
                    let t1 = hh - g1 - h1;
                    f = (f - h1 - g1 + prev_t).max(t1);
                    prev_t = g1;

                    let g2 = p1g_ai1 + p2g0[j];
                    self.gs[j] = g2;
                    let rj = self.rr[j];
                    let t2 = rj - g2 - p1l_ai1;
                    let e = (self.ss[j] + e_delta).max(t2);

                    hh = (s + sm[j]).max(f).max(e);
                    s = rj;
                    self.rr[j] = hh;
                    self.ss[j] = e;
                }
            } else if !no_gap1 && is_last {
                let p2g1 = &self.p2_gap[b + 1..b + 1 + n];
                let p2g0 = &self.p2_gap[b..b + n];
                let p2l1 = &self.p2_len[b + 1..b + 1 + n];
                let sm = &self.score_mat[s_row + b..s_row + b + n];
                for j in (j_lo..n).rev() {
                    let g1 = p2g1[j] + p1g_ai;
                    let h1 = p2l1[j];
                    let t1 = hh - g1 - h1;
                    f = (f - h1 - g1 + prev_t).max(t1);
                    prev_t = g1;

                    let g2 = p1g_ai1 + p2g0[j];
                    let rj = self.rr[j];
                    let t2 = rj - g2 - p1l_ai1;
                    let e = (self.ss[j] - p1l_ai1).max(t2);

                    hh = (s + sm[j]).max(f).max(e);
                    s = rj;
                    self.rr[j] = hh;
                    self.ss[j] = e;
                }
            } else {
                for j in (j_lo..n).rev() {
                    let bj = b + j;
                    let bj1 = bj + 1;
                    let t1 = hh;
                    f = (f + prev_t).max(t1);
                    prev_t = 0;

                    let g2 = p1g_ai1 + self.p2_gap[bj];
                    let rj = self.rr[j];
                    let t2 = rj - g2 - p1l_ai1;
                    let e = if is_last {
                        self.ss[j] - p1l_ai1
                    } else {
                        self.gs[j] = g2;
                        self.ss[j] + e_delta
                    }
                    .max(t2);

                    hh = (s + self.score_mat[s_row + (bj1 - 1)]).max(f).max(e);
                    s = rj;
                    self.rr[j] = hh;
                    self.ss[j] = e;
                }
            }

            if peel_first {
                let bj1 = b + 1;
                let (g1, h1) = if no_gap1 {
                    (0, 0)
                } else {
                    (self.p2_gap[bj1] + p1g_ai, self.p2_len[bj1])
                };
                let t1 = hh - g1 - h1;
                f = (f - h1 - g1 + prev_t).max(t1);

                let rj = self.rr[0];
                let e = self.ss[0].max(rj);
                hh = (s + self.score_mat[s_row + (bj1 - 1)]).max(f).max(e);
                self.rr[0] = hh;
                self.ss[0] = e;
            }
        }
        self.ss[n] = self.rr[n];
        self.gs[n] = self.open_penalty2(a + midi + 1, b + n);

        // Find optimal midpoint
        let mut midh = self.hh[0] + self.rr[0];
        let mut midj = 0usize;
        let mut kind = 1u8;
        for j in 0..=n {
            let hh = self.hh[j] + self.rr[j];
            if hh >= midh && (hh > midh || (self.hh[j] != self.dd[j] && self.rr[j] == self.ss[j])) {
                midh = hh;
                midj = j;
            }
        }
        for j in (0..=n).rev() {
            let hh = self.dd[j] + self.ss[j] + self.gs[j];
            if hh > midh {
                midh = hh;
                midj = j;
                kind = 2;
            }
        }

        if kind == 1 {
            self.prog_diff(a, b, midi, midj, go1, 1);
            self.prog_diff(a + midi, b + midj, m - midi, n - midj, 1, go2);
        } else {
            self.prog_diff(a, b, midi - 1, midj, go1, 0);
            self.prog_del(2);
            self.prog_diff(a + midi + 1, b + midj, m - midi - 1, n - midj, 0, go2);
        }

        midh
    }
}

/// Aligns two profile groups of sequences (`group1_seqs` and `group2_seqs`, 1-indexed sequence IDs)
/// using exact ClustalW 2.1 MyersMillerProfileAlign rules.
/// Returns `(score, updated_group1_seqs, updated_group2_seqs)` where each returned `Vec<u8>` is
/// 1-indexed (`[0, r1, r2, ...]`).
pub fn align_two_profiles(
    seqs1: &[(usize, Vec<u8>, i32)], // (seq_id_1idx, encoded_1idx, weight)
    seqs2: &[(usize, Vec<u8>, i32)],
    dist_mat: &SymMatrix,
    params: &UserParams,
) -> Result<(i32, Vec<(usize, Vec<u8>)>, Vec<(usize, Vec<u8>)>), String> {
    let mut scratch = ProfileScratch::new();
    align_two_profiles_with_scratch(seqs1, seqs2, dist_mat, params, &mut scratch)
}

fn align_two_profiles_with_scratch(
    seqs1: &[(usize, Vec<u8>, i32)], // (seq_id_1idx, encoded_1idx, weight)
    seqs2: &[(usize, Vec<u8>, i32)],
    dist_mat: &SymMatrix,
    params: &UserParams,
    sc: &mut ProfileScratch,
) -> Result<(i32, Vec<(usize, Vec<u8>)>, Vec<(usize, Vec<u8>)>), String> {
    if seqs1.is_empty() || seqs2.is_empty() {
        return Ok((0, Vec::new(), Vec::new()));
    }

    // ClustalW 2.1 swaps profiles if nseqs2 > nseqs1!
    let swapped = seqs2.len() > seqs1.len();
    let (g1, g2) = if swapped { (seqs2, seqs1) } else { (seqs1, seqs2) };

    let nseqs1 = g1.len();
    let nseqs2 = g2.len();

    // Mean pairwise similarity between group 1 and group 2
    let mut pcid = 0.0f64;
    let mut count = 0usize;
    for (id1, _, _) in g1 {
        for (id2, _, _) in g2 {
            count += 1;
            pcid += dist_mat.get(*id1, *id2);
        }
    }
    pcid /= count as f32 as f64;

    let prf_len1 = g1.iter().map(|(_, s, _)| s.len().saturating_sub(1)).max().unwrap_or(0);
    let prf_len2 = g2.iter().map(|(_, s, _)| s.len().saturating_sub(1)).max().unwrap_or(0);

    let mut seq_array: Vec<Vec<u8>> = Vec::with_capacity(nseqs1 + nseqs2);
    let mut aln_weight: Vec<i32> = Vec::with_capacity(nseqs1 + nseqs2);

    for (_, enc, w) in g1 {
        let len = enc.len().saturating_sub(1);
        let mut row = Vec::with_capacity(prf_len1 + 2);
        row.extend_from_slice(&enc[1..=len]);
        row.resize(prf_len1, GAP_POS1);
        seq_array.push(row);
        aln_weight.push(*w);
    }
    for (_, enc, w) in g2 {
        let len = enc.len().saturating_sub(1);
        let mut row = Vec::with_capacity(prf_len2 + 2);
        row.extend_from_slice(&enc[1..=len]);
        row.resize(prf_len2, GAP_POS1);
        seq_array.push(row);
        aln_weight.push(*w);
    }

    // Real lengths (removing gaps)
    let mut sum_len1 = 0i32;
    for row in &seq_array[0..nseqs1] {
        let mut is = 0i32;
        for &c in &row[..prf_len1] {
            if c != GAP_POS1 && c != GAP_POS2 {
                is += 1;
            }
        }
        sum_len1 += is;
    }
    let len1 = ((sum_len1 as f32) / (nseqs1 as f32)) as i32;

    let mut sum_len2 = 0i32;
    for row in &seq_array[nseqs1..nseqs1 + nseqs2] {
        let mut is = 0i32;
        for &c in &row[..prf_len2] {
            if c != GAP_POS1 && c != GAP_POS2 {
                is += 1;
            }
        }
        sum_len2 += is;
    }
    let len2 = ((sum_len2 as f32) / (nseqs2 as f32)) as i32;

    let min_len = len1.min(len2);
    let (matrix, scale_vals, mat_avg_score) = get_profile_align_matrix(params, pcid, min_len)?;

    let (gapcoef, lencoef) = if params.dna_flag {
        (
            (100.0f64 * (params.gap_open as f64) * (scale_vals.scale as f64)) as i32,
            (100.0f64 * (params.gap_ext as f64) * (scale_vals.scale as f64)) as i32,
        )
    } else {
        let (logmin, logdiff) = if len1 == 0 || len2 == 0 {
            (1.0f64, 1.0f64)
        } else {
            let lm = 1.0 / (min_len as f64).log10();
            let mut ld = if len2 < len1 {
                1.0 + 0.5 * (((len2 as f32) / (len1 as f32)) as f64).log10()
            } else if len1 < len2 {
                1.0 + 0.5 * (((len1 as f32) / (len2 as f32)) as f64).log10()
            } else {
                1.0
            };
            if ld < 0.9 {
                ld = 0.9;
            }
            (lm, ld)
        };

        if params.neg_matrix {
            (
                (100.0f64 * (params.gap_open as f64)) as i32,
                (100.0f64 * (params.gap_ext as f64)) as i32,
            )
        } else if mat_avg_score <= 0 {
            (
                (100.0f64 * ((params.gap_open as f64) + logmin)) as i32,
                (100.0f64 * (params.gap_ext as f64)) as i32,
            )
        } else {
            let inner = ((params.gap_open as f64) / (logdiff * logmin)) as f32;
            (
                (scale_vals.scale * (mat_avg_score as f32) * inner) as i32,
                (100.0f64 * (params.gap_ext as f64)) as i32,
            )
        }
    };

    sc.p1.reset(prf_len1);
    calc_gap_coeff(
        &mut sc.p1,
        &seq_array,
        0,
        nseqs1,
        prf_len1,
        params,
        gapcoef,
        lencoef,
        &mut sc.gap_sc,
    );
    calc_profile_with_sub(
        &mut sc.p1,
        &seq_array,
        &sc.gap_sc.gaps,
        &matrix,
        &aln_weight,
        0,
        nseqs1,
        prf_len1,
    );

    sc.p2.reset(prf_len2);
    calc_gap_coeff(
        &mut sc.p2,
        &seq_array,
        nseqs1,
        nseqs1 + nseqs2,
        prf_len2,
        params,
        gapcoef,
        lencoef,
        &mut sc.gap_sc,
    );
    calc_standard_profile(
        &mut sc.p2,
        &seq_array,
        &aln_weight,
        nseqs1,
        nseqs1 + nseqs2,
        prf_len2,
    );

    // Precompute exact prfScore matrix S[i][j] = dot(p1[i+1], p2[j+1]) / 10 using C11 SIMD!
    let sm_need = prf_len1 * prf_len2;
    if sc.score_mat.len() < sm_need {
        sc.score_mat.resize(sm_need, 0);
    }
    let score_mat = &mut sc.score_mat[..sm_need];
    let mut fits_i16 = true;
    for r in 1..=prf_len1 {
        for &v in &sc.p1.cols[r] {
            if v < i16::MIN as i32 || v > i16::MAX as i32 {
                fits_i16 = false;
                break;
            }
        }
        if !fits_i16 {
            break;
        }
    }

    if fits_i16 {
        let p1_need = prf_len1 * NUMRES;
        let p2_need = prf_len2 * NUMRES;
        sc.p1_i16.clear();
        sc.p1_i16.resize(p1_need, 0);
        sc.p2_i16.clear();
        sc.p2_i16.resize(p2_need, 0);
        for i in 0..prf_len1 {
            let dst = &mut sc.p1_i16[i * NUMRES..(i + 1) * NUMRES];
            let src = &sc.p1.cols[i + 1];
            for k in 0..=MAX_AA {
                dst[k] = src[k] as i16;
            }
            dst[GAP_POS1 as usize] = src[GAP_POS1 as usize] as i16;
            dst[GAP_POS2 as usize] = src[GAP_POS2 as usize] as i16;
        }
        for j in 0..prf_len2 {
            let dst = &mut sc.p2_i16[j * NUMRES..(j + 1) * NUMRES];
            let src = &sc.p2.cols[j + 1];
            for k in 0..=MAX_AA {
                dst[k] = src[k] as i16;
            }
            dst[GAP_POS1 as usize] = src[GAP_POS1 as usize] as i16;
            dst[GAP_POS2 as usize] = src[GAP_POS2 as usize] as i16;
        }
        prf_score_matrix_i16(&sc.p1_i16, prf_len1, &sc.p2_i16, prf_len2, score_mat);
    } else {
        let gp1 = GAP_POS1 as usize;
        let gp2 = GAP_POS2 as usize;
        for i in 0..prf_len1 {
            let a = &sc.p1.cols[i + 1];
            for j in 0..prf_len2 {
                let b = &sc.p2.cols[j + 1];
                let mut acc = 0i32;
                for k in 0..=MAX_AA {
                    acc += a[k] * b[k];
                }
                acc += a[gp1] * b[gp1] + a[gp2] * b[gp2];
                score_mat[i * prf_len2 + j] = acc / 10;
            }
        }
    }

    let max_aln = prf_len1 + prf_len2 + 4;
    if sc.hh.len() < max_aln {
        sc.hh.resize(max_aln, 0);
        sc.dd.resize(max_aln, 0);
        sc.rr.resize(max_aln, 0);
        sc.ss.resize(max_aln, 0);
        sc.gs.resize(max_aln, 0);
        sc.displ.resize(max_aln, 0);
    }
    let mut ctx = ProgAlignCtx {
        p1_gap: &sc.p1.gap_col,
        p1_len: &sc.p1.len_col,
        p2_gap: &sc.p2.gap_col,
        p2_len: &sc.p2.len_col,
        prf_len1,
        prf_len2,
        end_gap_penalties: params.end_gap_penalties,
        score_mat,
        hh: &mut sc.hh[..max_aln],
        dd: &mut sc.dd[..max_aln],
        rr: &mut sc.rr[..max_aln],
        ss: &mut sc.ss[..max_aln],
        gs: &mut sc.gs[..max_aln],
        displ: &mut sc.displ[..max_aln],
        print_ptr: 1,
        last_print: 0,
    };

    let raw_score = ctx.prog_diff(
        0,
        0,
        prf_len1,
        prf_len2,
        sc.p1.gap_col[0],
        sc.p1.gap_col[prf_len1],
    );

    // Reconstruct alignment paths (progTracepath)
    let to_do = ctx.print_ptr - 1;
    sc.path1.clear();
    sc.path2.clear();
    for i in 1..=to_do {
        let d = sc.displ[i];
        if d == 0 {
            sc.path1.push(2u8);
            sc.path2.push(2u8);
        } else if d > 0 {
            sc.path1.resize(sc.path1.len() + d as usize, 1u8);
            sc.path2.resize(sc.path2.len() + d as usize, 2u8);
        } else {
            let cnt = (-d) as usize;
            sc.path1.resize(sc.path1.len() + cnt, 2u8);
            sc.path2.resize(sc.path2.len() + cnt, 1u8);
        }
    }
    let path1 = &sc.path1;
    let path2 = &sc.path2;
    let aln_len = path1.len();

    // Apply gaps to group 1 and group 2 sequences (addGGaps)
    let mut out1 = Vec::with_capacity(nseqs1);
    for (idx, (seq_id, _, _)) in g1.iter().enumerate() {
        let src = &seq_array[idx];
        let mut dst = Vec::with_capacity(aln_len + 1);
        dst.push(0);
        let mut ix = 0usize;
        for &p in path1 {
            if p == 2 {
                dst.push(if ix < src.len() { src[ix] } else { GAP_POS1 });
                ix += 1;
            } else {
                dst.push(GAP_POS1);
            }
        }
        out1.push((*seq_id, dst));
    }

    let mut out2 = Vec::with_capacity(nseqs2);
    for (idx, (seq_id, _, _)) in g2.iter().enumerate() {
        let src = &seq_array[nseqs1 + idx];
        let mut dst = Vec::with_capacity(aln_len + 1);
        dst.push(0);
        let mut ix = 0usize;
        for &p in path2 {
            if p == 2 {
                dst.push(if ix < src.len() { src[ix] } else { GAP_POS1 });
                ix += 1;
            } else {
                dst.push(GAP_POS1);
            }
        }
        out2.push((*seq_id, dst));
    }

    if swapped {
        Ok((raw_score / 100, out2, out1))
    } else {
        Ok((raw_score / 100, out1, out2))
    }
}

fn merge_sorted_ids(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Exact ClustalW 2.1 progressive multiple sequence alignment (MSA::multiSeqAlign),
/// executing independent guide-tree subtrees in parallel when `threads > 1` for
/// 100% bit-identical output with multi-core speedup.
pub fn multi_seq_align(
    aln: &mut AlignmentData,
    dist_mat: &SymMatrix,
    seq_weight: &mut [i32],
    steps: &AlignmentSteps,
    params: &UserParams,
) -> Result<(), String> {
    let nseqs = aln.num_seqs();
    if nseqs <= 1 {
        return Ok(());
    }
    aln.seq_weights = seq_weight.to_vec();

    // For each sequence, find max similarity to any other sequence
    let mut maxid = vec![-1i32; nseqs + 1];
    for i in 1..=nseqs {
        let mut best = -1i32;
        for j in 1..=nseqs {
            if j != i && (best as f64) < dist_mat.get(i, j) {
                best = dist_mat.get(i, j) as i32;
            }
        }
        maxid[i] = best;
    }

    // Pass 1: determine exact active DAG, aligned flags, and deterministic newOutputIndex
    // in O(N) time and O(N) memory using compact tree steps.
    let mut new_output_index = vec![0usize; nseqs];
    let mut aligned = vec![false; nseqs + 1];
    let mut ix = 0usize;

    #[derive(Clone, Copy)]
    enum ActiveChild {
        Leaf(usize),
        Step(usize),
        Multi(usize),
    }

    struct ActiveStep {
        left: ActiveChild,
        right: ActiveChild,
        deps: [Option<usize>; 2],
        has_parent: bool,
    }

    let mut active_steps: Vec<ActiveStep> = Vec::with_capacity(steps.steps.len());
    let mut step_node: Vec<Option<ActiveChild>> = vec![None; steps.steps.len()];
    let mut direct_leaves: Vec<usize> = Vec::with_capacity(4);

    for (k, step) in steps.steps.iter().enumerate() {
        // Only direct leaf children can be newly marked aligned at step k (Node children
        // were already processed at earlier post-order indices < k). Collect and sort them
        // in ascending ID order to match ClustalW's `for i in 1..=nseqs` loop exactly.
        direct_leaves.clear();
        for child in [step.left, step.right] {
            match child {
                StepChild::Leaf(id) => direct_leaves.push(id),
                StepChild::Multi(mi) => direct_leaves.extend_from_slice(&steps.multi_leaves[mi]),
                StepChild::Empty | StepChild::Node(_) => {}
            }
        }
        if direct_leaves.len() > 1 {
            direct_leaves.sort_unstable();
        }
        for &id in &direct_leaves {
            if maxid[id] > params.divergence_cutoff && !aligned[id] {
                if params.output_order == OutputOrder::Input {
                    ix += 1;
                    new_output_index[id - 1] = id;
                } else {
                    new_output_index[ix] = id;
                    ix += 1;
                }
                aligned[id] = true;
            }
        }

        let resolve = |child: StepChild,
                       step_node: &[Option<ActiveChild>],
                       aligned: &[bool]|
         -> Option<ActiveChild> {
            match child {
                StepChild::Empty => None,
                StepChild::Leaf(id) => {
                    if aligned[id] {
                        Some(ActiveChild::Leaf(id))
                    } else {
                        None
                    }
                }
                StepChild::Node(c) => step_node[c],
                StepChild::Multi(mi) => {
                    if steps.multi_leaves[mi].iter().any(|&id| aligned[id]) {
                        Some(ActiveChild::Multi(mi))
                    } else {
                        None
                    }
                }
            }
        };

        let left_node = resolve(step.left, &step_node, &aligned);
        let right_node = resolve(step.right, &step_node, &aligned);

        match (left_node, right_node) {
            (Some(l), Some(r)) => {
                let mut deps = [None; 2];
                let mut n_deps = 0usize;
                if let ActiveChild::Step(s) = l {
                    deps[n_deps] = Some(s);
                    n_deps += 1;
                    active_steps[s].has_parent = true;
                }
                if let ActiveChild::Step(s) = r {
                    if n_deps == 0 || deps[0] != Some(s) {
                        deps[n_deps] = Some(s);
                    }
                    active_steps[s].has_parent = true;
                }
                let idx = active_steps.len();
                active_steps.push(ActiveStep {
                    left: l,
                    right: r,
                    deps,
                    has_parent: false,
                });
                step_node[k] = Some(ActiveChild::Step(idx));
            }
            (Some(only), None) | (None, Some(only)) => {
                step_node[k] = Some(only);
            }
            (None, None) => {
                step_node[k] = None;
            }
        }
    }

    // Active frontier leaf lists: each completed step's sorted leaf list is consumed once
    // by its parent and dropped immediately, bounding total frontier memory to <= N usizes.
    let mut frontier: Vec<Option<Vec<usize>>> = vec![None; active_steps.len()];
    let take_group = |child: ActiveChild,
                      frontier: &mut [Option<Vec<usize>>],
                      aligned: &[bool]|
     -> Vec<usize> {
        match child {
            ActiveChild::Leaf(id) => vec![id],
            ActiveChild::Step(s) => frontier[s].take().expect("frontier child already consumed"),
            ActiveChild::Multi(mi) => steps.multi_leaves[mi]
                .iter()
                .copied()
                .filter(|&id| aligned[id])
                .collect(),
        }
    };

    // Execute Pass 1 DAG!
    // When threads == 1 or iteration == TREE, run sequentially; otherwise run independent
    // ready tree nodes concurrently in level-by-level waves (deadlock-free, zero channels!).
    let run_parallel = params.threads > 1
        && active_steps.len() > 1
        && params.iteration != IterationMode::Tree;

    let mut seq_scratch = ProfileScratch::new();

    if !run_parallel {
        for (idx, st) in active_steps.iter().enumerate() {
            let g1 = take_group(st.left, &mut frontier, &aligned);
            let g2 = take_group(st.right, &mut frontier, &aligned);
            let s1: Vec<(usize, Vec<u8>, i32)> = g1
                .iter()
                .map(|&id| (id, aln.seqs[id - 1].encoded.clone(), seq_weight[id - 1]))
                .collect();
            let s2: Vec<(usize, Vec<u8>, i32)> = g2
                .iter()
                .map(|&id| (id, aln.seqs[id - 1].encoded.clone(), seq_weight[id - 1]))
                .collect();
            let (_sc, mut out1, mut out2) =
                align_two_profiles_with_scratch(&s1, &s2, dist_mat, params, &mut seq_scratch)?;
            if params.iteration == IterationMode::Tree {
                crate::iteration::iterate_tree_node(&mut out1, &mut out2, params)?;
            }
            for (id, enc) in out1.into_iter().chain(out2.into_iter()) {
                aln.seqs[id - 1].encoded = enc;
            }
            if st.has_parent {
                frontier[idx] = Some(merge_sorted_ids(&g1, &g2));
            }
        }
    } else {
        // Compute topological depth (wave) for each step
        let m = active_steps.len();
        let mut depth = vec![0usize; m];
        let mut max_depth = 0usize;
        for (idx, st) in active_steps.iter().enumerate() {
            let d = st
                .deps
                .iter()
                .flatten()
                .map(|&p| depth[p] + 1)
                .max()
                .unwrap_or(0);
            depth[idx] = d;
            max_depth = max_depth.max(d);
        }
        let mut waves: Vec<Vec<usize>> = vec![Vec::new(); max_depth + 1];
        for (idx, &d) in depth.iter().enumerate() {
            waves[d].push(idx);
        }

        // Execute each wave in parallel! Every step in a wave operates on strictly disjoint sequences.
        for wave in waves {
            if wave.len() == 1 {
                let idx = wave[0];
                let st = &active_steps[idx];
                let g1 = take_group(st.left, &mut frontier, &aligned);
                let g2 = take_group(st.right, &mut frontier, &aligned);
                let s1: Vec<(usize, Vec<u8>, i32)> = g1
                    .iter()
                    .map(|&id| (id, aln.seqs[id - 1].encoded.clone(), seq_weight[id - 1]))
                    .collect();
                let s2: Vec<(usize, Vec<u8>, i32)> = g2
                    .iter()
                    .map(|&id| (id, aln.seqs[id - 1].encoded.clone(), seq_weight[id - 1]))
                    .collect();
                let (_sc, out1, out2) =
                    align_two_profiles_with_scratch(&s1, &s2, dist_mat, params, &mut seq_scratch)?;
                for (id, enc) in out1.into_iter().chain(out2.into_iter()) {
                    aln.seqs[id - 1].encoded = enc;
                }
                if st.has_parent {
                    frontier[idx] = Some(merge_sorted_ids(&g1, &g2));
                }
            } else {
                let mut jobs: Vec<(Vec<(usize, Vec<u8>, i32)>, Vec<(usize, Vec<u8>, i32)>)> =
                    Vec::with_capacity(wave.len());
                for &idx in &wave {
                    let st = &active_steps[idx];
                    let g1 = take_group(st.left, &mut frontier, &aligned);
                    let g2 = take_group(st.right, &mut frontier, &aligned);
                    let s1 = g1
                        .iter()
                        .map(|&id| (id, aln.seqs[id - 1].encoded.clone(), seq_weight[id - 1]))
                        .collect();
                    let s2 = g2
                        .iter()
                        .map(|&id| (id, aln.seqs[id - 1].encoded.clone(), seq_weight[id - 1]))
                        .collect();
                    if st.has_parent {
                        frontier[idx] = Some(merge_sorted_ids(&g1, &g2));
                    }
                    jobs.push((s1, s2));
                }

                let n_jobs = jobs.len();
                let n_workers = params.threads.min(n_jobs);
                let next_job = std::sync::atomic::AtomicUsize::new(0);

                let per_worker: Vec<Result<Vec<(usize, Vec<u8>)>, String>> =
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(n_workers);
                        for _ in 0..n_workers {
                            let jobs_r = &jobs;
                            let next_r = &next_job;
                            handles.push(scope.spawn(move || {
                                let mut sc = ProfileScratch::new();
                                let mut merged = Vec::new();
                                loop {
                                    let j = next_r.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if j >= jobs_r.len() {
                                        break;
                                    }
                                    let (ref s1, ref s2) = jobs_r[j];
                                    let (_, o1, o2) =
                                        align_two_profiles_with_scratch(s1, s2, dist_mat, params, &mut sc)?;
                                    merged.extend(o1);
                                    merged.extend(o2);
                                }
                                Ok(merged)
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("worker panicked"))
                            .collect()
                    });

                for res in per_worker {
                    for (id, enc) in res? {
                        aln.seqs[id - 1].encoded = enc;
                    }
                }
            }
        }
    }

    // Pass 2: align remaining delayed (divergent) sequences
    let tree_weight: Vec<i32> = seq_weight[..nseqs].to_vec();

    if ix == 0 {
        let mut max_v = -1i32;
        let mut iseq = 1usize;
        for i in 1..=nseqs {
            for j in (i + 1)..=nseqs {
                if (max_v as f64) < dist_mat.get(i, j) {
                    max_v = dist_mat.get(i, j) as i32;
                    iseq = i;
                }
            }
        }
        aligned[iseq] = true;
        if params.output_order == OutputOrder::Input {
            ix += 1;
            new_output_index[iseq - 1] = iseq;
        } else {
            new_output_index[ix] = iseq;
            ix += 1;
        }
    }

    while ix < nseqs {
        for i in 1..=nseqs {
            if !aligned[i] {
                maxid[i] = -1;
                for j in 1..=nseqs {
                    if aligned[j] && (maxid[i] as f64) < dist_mat.get(i, j) {
                        maxid[i] = dist_mat.get(i, j) as i32;
                    }
                }
            }
        }

        let mut max_v = -1i32;
        let mut iseq = 0usize;
        for i in 1..=nseqs {
            if !aligned[i] && maxid[i] > max_v {
                max_v = maxid[i];
                iseq = i;
            }
        }

        if !params.no_weights {
            for j in 0..nseqs {
                if aligned[j + 1] {
                    seq_weight[j] = ((tree_weight[j] as f64) * dist_mat.get(j + 1, iseq)) as i32;
                }
            }
            let mut sum = 0i32;
            for j in 0..nseqs {
                if aligned[j + 1] {
                    sum += seq_weight[j];
                }
            }
            if sum == 0 {
                for w in seq_weight.iter_mut().take(nseqs) {
                    *w = 1;
                }
                sum = nseqs as i32;
            }
            for j in 0..nseqs {
                if aligned[j + 1] {
                    seq_weight[j] = (seq_weight[j] * INT_SCALE_FACTOR) / sum;
                    if seq_weight[j] < 1 {
                        seq_weight[j] = 1;
                    }
                }
            }
        }

        let mut g1 = Vec::new();
        for j in 1..=nseqs {
            if aligned[j] {
                g1.push((j, aln.seqs[j - 1].encoded.clone(), seq_weight[j - 1]));
            }
        }
        let g2 = vec![(iseq, aln.seqs[iseq - 1].encoded.clone(), seq_weight[iseq - 1])];
        aligned[iseq] = true;
        aln.seq_weights = seq_weight.to_vec();

        let (_sc, mut out1, mut out2) =
            align_two_profiles_with_scratch(&g1, &g2, dist_mat, params, &mut seq_scratch)?;
        if params.iteration == IterationMode::Tree {
            crate::iteration::iterate_tree_node(&mut out1, &mut out2, params)?;
        }
        for (id, enc) in out1.into_iter().chain(out2.into_iter()) {
            aln.seqs[id - 1].encoded = enc;
        }

        if params.output_order == OutputOrder::Input {
            ix += 1;
            new_output_index[iseq - 1] = iseq;
        } else {
            new_output_index[ix] = iseq;
            ix += 1;
        }
    }

    aln.output_index = new_output_index;
    aln.calculate_max_lengths();
    Ok(())
}

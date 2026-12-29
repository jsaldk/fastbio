//! Exact ports of CD-HIT's diagonal pre-test (`diag_test_aapn[_est]`) and banded alignment
//! (`local_band_align`). Integer arithmetic and tie-breaking are kept identical so that
//! identities, coverages and therefore clusters match the reference bit for bit.

use crate::options::MAX_SEQ;

pub const DP_BACK_NONE: u8 = 0;
pub const DP_BACK_LEFT_TOP: u8 = 1;
pub const DP_BACK_LEFT: u8 = 2;
pub const DP_BACK_TOP: u8 = 3;

#[derive(Clone)]
pub struct Scoring {
    pub matrix: [[i32; 23]; 23],
    pub gap: i32,
    pub ext_gap: i32,
    pub raw_mat: [[i32; 32]; 23],
    pub raw_mat8: [[i8; 32]; 23],
    pub raw_gap: i32,
    pub raw_ext: i32,
    pub raw_max_abs: i32,
    pub can_rescale: i32,
}

const BLOSUM62: [i32; 276] = [
    4, //
    -1, 5, //
    -2, 0, 6, //
    -2, -2, 1, 6, //
    0, -3, -3, -3, 9, //
    -1, 1, 0, 0, -3, 5, //
    -1, 0, 0, 2, -4, 2, 5, //
    0, -2, 0, -1, -3, -2, -2, 6, //
    -2, 0, 1, -1, -3, 0, 0, -2, 8, //
    -1, -3, -3, -3, -1, -3, -3, -4, -3, 4, //
    -1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, //
    -1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, //
    -1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, //
    -2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, //
    -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, //
    1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, //
    0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, //
    -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, //
    -2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, //
    0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4, //
    -2, -1, 3, 4, -3, 0, 1, -1, 0, -3, -4, 0, -3, -3, -2, 0, -1, -4, -3, -3, 4, //
    -1, 0, 0, 1, -3, 3, 4, -2, 0, -3, -3, 1, -1, -3, -1, 0, -1, -3, -2, -2, 1, 4, //
    0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, 0, 0, -2, -1, -1, -1, -1, -1,
];

const BLOSUM62_NA: [i32; 28] = [
    2, //
    -2, 2, //
    -2, -2, 2, //
    -2, -2, -2, 2, //
    -2, -2, -2, 1, 2, //
    -2, -2, -2, -2, -2, 1, //
    0, 0, 0, 0, 0, 0, 1,
];

impl Scoring {
    fn from_lower(tri: &[i32], n: usize, gap: i32, ext: i32) -> Scoring {
        let mut m = [[0i32; 23]; 23];
        let mut k = 0;
        for (i, row) in m.iter_mut().enumerate().take(n) {
            for item in row.iter_mut().take(i + 1) {
                let v = (MAX_SEQ as i32) * tri[k];
                *item = v;
                k += 1;
            }
        }
        for i in 0..n {
            let (top, bot) = m.split_at_mut(i);
            for (j, upper) in top.iter_mut().enumerate() {
                upper[i] = bot[0][j];
            }
        }
        let mut s = Scoring {
            matrix: m,
            gap: MAX_SEQ as i32 * gap,
            ext_gap: MAX_SEQ as i32 * ext,
            raw_mat: [[0; 32]; 23],
            raw_mat8: [[0; 32]; 23],
            raw_gap: 0,
            raw_ext: 0,
            raw_max_abs: 0,
            can_rescale: 0,
        };
        s.refresh_raw();
        s
    }
    fn refresh_raw(&mut self) {
        let scale = MAX_SEQ as i32;
        if self.gap % scale != 0 || self.ext_gap % scale != 0 {
            self.can_rescale = 0;
            return;
        }
        let gr = self.gap / scale;
        let er = self.ext_gap / scale;
        let mut ma = gr.abs().max(er.abs());
        for i in 0..23 {
            for j in 0..23 {
                let v = self.matrix[i][j];
                if v % scale != 0 {
                    self.can_rescale = 0;
                    return;
                }
                let r = v / scale;
                self.raw_mat[i][j] = r;
                self.raw_mat8[i][j] = r.clamp(-128, 127) as i8;
                ma = ma.max(r.abs());
            }
        }
        self.raw_gap = gr;
        self.raw_ext = er;
        self.raw_max_abs = ma;
        self.can_rescale = 1;
    }
    pub fn protein() -> Scoring {
        Scoring::from_lower(&BLOSUM62, 23, -11, -1)
    }
    pub fn nucleotide(gap: Option<i32>, ext: Option<i32>, mat: Option<i32>, mis: Option<i32>) -> Scoring {
        let mut s = Scoring::from_lower(&BLOSUM62_NA, 7, -6, -1);
        // option order in CD-HIT is command-line order; match/mismatch interplay only matters
        // for the diagonal, which set_mismatch never touches (j < i).
        if let Some(v) = mis {
            for i in 0..23 {
                for j in 0..i {
                    s.matrix[i][j] = MAX_SEQ as i32 * v;
                    s.matrix[j][i] = MAX_SEQ as i32 * v;
                }
            }
            s.matrix[3][4] = MAX_SEQ as i32;
            s.matrix[4][3] = MAX_SEQ as i32;
        }
        if let Some(v) = mat {
            for i in 0..5 {
                s.matrix[i][i] = MAX_SEQ as i32 * v;
            }
        }
        if let Some(g) = gap {
            s.gap = MAX_SEQ as i32 * g;
        }
        if let Some(g) = ext {
            s.ext_gap = MAX_SEQ as i32 * g;
        }
        s.refresh_raw();
        s
    }
}

/// Per-thread scratch for one query.
pub struct QueryAap {
    pub taap: Vec<u32>,
    pub aap_begin: Vec<u32>,
    /// Packed (begin as u64) | ((count as u64) << 32) for single-lookup access.
    pub aap_span: Vec<u64>,
    pub aap_list: Vec<u32>,
}

impl QueryAap {
    pub fn new(est: bool) -> QueryAap {
        let m = if est { 256 } else { 441 };
        QueryAap { taap: vec![0; m], aap_begin: vec![0; m], aap_span: vec![0; m], aap_list: Vec::new() }
    }
    /// ComputeAAP (protein dipeptides) / ComputeAAP2 (nucleotide 4-mers without N).
    pub fn compute(&mut self, s: &[u8], est: bool) {
        self.taap.iter_mut().for_each(|x| *x = 0);
        if self.aap_list.len() < s.len() {
            self.aap_list.resize(s.len(), 0);
        }
        if !est {
            let len1 = s.len().saturating_sub(1);
            for j in 0..len1 {
                self.taap[s[j] as usize * 21 + s[j + 1] as usize] += 1;
            }
            let mut mm = 0;
            for k in 0..441 {
                let cnt = self.taap[k];
                self.aap_begin[k] = mm;
                self.aap_span[k] = (mm as u64) | ((cnt as u64) << 32);
                mm += cnt;
                self.taap[k] = 0;
            }
            for j in 0..len1 {
                let c = s[j] as usize * 21 + s[j + 1] as usize;
                self.aap_list[(self.aap_begin[c] + self.taap[c]) as usize] = j as u32;
                self.taap[c] += 1;
            }
        } else {
            let len1 = s.len().saturating_sub(3);
            for j in 0..len1 {
                if s[j] >= 4 || s[j + 1] >= 4 || s[j + 2] >= 4 || s[j + 3] >= 4 {
                    continue;
                }
                let c = s[j] as usize * 64 + s[j + 1] as usize * 16 + s[j + 2] as usize * 4 + s[j + 3] as usize;
                self.taap[c] += 1;
            }
            let mut mm = 0;
            for k in 0..256 {
                let cnt = self.taap[k];
                self.aap_begin[k] = mm;
                self.aap_span[k] = (mm as u64) | ((cnt as u64) << 32);
                mm += cnt;
                self.taap[k] = 0;
            }
            for j in 0..len1 {
                if s[j] >= 4 || s[j + 1] >= 4 || s[j + 2] >= 4 || s[j + 3] >= 4 {
                    continue;
                }
                let c = s[j] as usize * 64 + s[j + 1] as usize * 16 + s[j + 2] as usize * 4 + s[j + 3] as usize;
                self.aap_list[(self.aap_begin[c] + self.taap[c]) as usize] = j as u32;
                self.taap[c] += 1;
            }
        }
    }
}

pub struct DiagOut {
    pub best_sum: i32,
    pub band_left: i32,
    pub band_center: i32,
    pub band_right: i32,
}

pub struct Scratch {
    pub diag: Vec<i32>,
    pub diag2: Vec<i32>,
    /// packed accumulator: low 32 bits diag, high 32 bits diag2 (one RMW per hit)
    pub dpk: Vec<u64>,
    /// compact 16+16 packed accumulator when window sum cannot overflow u16
    pub dpk32: Vec<u32>,
    pub score: Vec<i64>,
    pub back: Vec<u8>,
    pub seqbuf: Vec<u8>,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch { diag: Vec::new(), diag2: Vec::new(), dpk: Vec::new(), dpk32: Vec::new(), score: Vec::new(), back: Vec::new(), seqbuf: Vec::new() }
    }

    pub fn shrink_oversized(&mut self, max_score_cap: usize) {
        if self.score.capacity() > max_score_cap {
            self.score = Vec::new();
            self.back = Vec::new();
            self.dpk = Vec::new();
            self.dpk32 = Vec::new();
            self.diag = Vec::new();
            self.diag2 = Vec::new();
            self.seqbuf = Vec::new();
        }
    }
}

#[repr(C)]
struct CAlnP {
    global_identity: i32,
    is_est: i32,
    unmatch_len: i32,
    short_unmatch_per: f64,
    long_unmatch_per: f64,
}

extern "C" {
    fn cdf_band_align(
        level: i32,
        s1: *const u8,
        len1: i32,
        s2: *const u8,
        len2: i32,
        mat: *const i32,
        raw_mat: *const i32,
        raw_mat8: *const i8,
        raw_gap: i32,
        raw_ext: i32,
        raw_max_abs: i32,
        can_rescale: i32,
        gap: i64,
        ext: i64,
        band_left: i32,
        band_center: i32,
        band_right: i32,
        p: *const CAlnP,
        score: *mut i64,
        back: *mut u8,
        cap: usize,
        need: *mut usize,
        s1r: *mut u8,
        out: *mut i32,
    ) -> i32;
}

/// local_band_align via the C kernel (anti-diagonal SIMD; `level` 2 = AVX-512, 1 = AVX2,
/// 0 = scalar C). Same result as [`band_align`].
#[allow(clippy::too_many_arguments)]
pub fn band_align_c(
    level: i32,
    s1: &[u8],
    s2: &[u8],
    mat: &Scoring,
    p: &AlnParams,
    band_left: i32,
    band_center: i32,
    band_right: i32,
    sc: &mut Scratch,
) -> Option<AlnOut> {
    let cp = CAlnP {
        global_identity: p.global_identity as i32,
        is_est: p.is_est as i32,
        unmatch_len: p.unmatch_len,
        short_unmatch_per: p.short_unmatch_per,
        long_unmatch_per: p.long_unmatch_per,
    };
    let need_seq = s1.len() + s2.len() + 64;
    if sc.seqbuf.len() < need_seq {
        sc.seqbuf.resize(need_seq, 0);
    }
    let mut out = [0i32; 7];
    loop {
        let mut need = 0usize;
        let r = unsafe {
            cdf_band_align(
                level,
                s1.as_ptr(),
                s1.len() as i32,
                s2.as_ptr(),
                s2.len() as i32,
                mat.matrix.as_ptr() as *const i32,
                mat.raw_mat.as_ptr() as *const i32,
                mat.raw_mat8.as_ptr() as *const i8,
                mat.raw_gap,
                mat.raw_ext,
                mat.raw_max_abs,
                mat.can_rescale,
                mat.gap as i64,
                mat.ext_gap as i64,
                band_left,
                band_center,
                band_right,
                &cp,
                sc.score.as_mut_ptr(),
                sc.back.as_mut_ptr(),
                sc.score.len().min(sc.back.len()),
                &mut need,
                sc.seqbuf.as_mut_ptr(),
                out.as_mut_ptr(),
            )
        };
        match r {
            1 => return Some(AlnOut { iden_no: out[0], alnln: out[1], info: [out[2], out[3], out[4], out[5], out[6]] }),
            0 => return None,
            _ => {
                sc.score.resize(need, 0);
                sc.back.resize(need, 0);
            }
        }
    }
}

/// diag_test_aapn / diag_test_aapn_est. `rep` is iseq2 (len2), query AAP describes iseq1 (len1).
#[allow(clippy::too_many_arguments)]
pub fn diag_test(
    est: bool,
    rep: &[u8],
    len1: i32,
    q: &QueryAap,
    sc: &mut Scratch,
    band_width: i32,
    required_aa1: i32,
    cluster_thd: f64,
    min_aas: i32,
) -> DiagOut {
    let len2 = rep.len() as i32;
    let nall = (len1 + len2 - 1) as usize;
    let max_cpx = if est { 4u64 } else { 2u64 };
    if (band_width.max(0) as u64) * max_cpx * (len1.min(len2).max(0) as u64) < u16::MAX as u64 {
        return diag_test_u32(est, rep, len1, q, sc, band_width, required_aa1, cluster_thd, min_aas);
    }
    if sc.diag.len() < nall + 1 {
        sc.diag.resize(nall + 1, 0);
        sc.diag2.resize(nall + 1, 0);
    }
    if sc.dpk.len() < nall + 1 {
        sc.dpk.resize(nall + 1, 0);
    }
    // index nall can be read by the band scan when band_b == 0 (upstream reads a stale
    // slot there; a fresh buffer holds 0, which is what we use)
    let dpk = &mut sc.dpk[..nall + 1];
    dpk.fill(0);
    if !est {
        let len22 = (len2 - 1).max(0) as usize;
        if len22 > 0 {
            let mut i1 = (len1 - 1) as usize;
            let mut r0 = rep[0] as usize;
            for i in 0..len22 {
                let r1 = unsafe { *rep.get_unchecked(i + 1) } as usize;
                let c22 = r0 * 21 + r1;
                let j = unsafe { *q.taap.get_unchecked(c22) } as usize;
                if j != 0 {
                    let inc = 1u64 | ((1 + (r0 != r1) as u64) << 32);
                    let m = unsafe { *q.aap_begin.get_unchecked(c22) } as usize;
                    for &p in unsafe { q.aap_list.get_unchecked(m..m + j) } {
                        unsafe { *dpk.get_unchecked_mut(i1 - p as usize) += inc };
                    }
                }
                r0 = r1;
                i1 += 1;
            }
        }
    } else {
        let len22 = (len2 - 3).max(0) as usize;
        let mut i1 = (len1 - 1) as usize;
        for i in 0..len22 {
            let (c0, c1, c2, c3) = (rep[i], rep[i + 1], rep[i + 2], rep[i + 3]);
            if c0 < 4 && c1 < 4 && c2 < 4 && c3 < 4 {
                let c22 = c0 as usize * 64 + c1 as usize * 16 + c2 as usize * 4 + c3 as usize;
                let j = q.taap[c22] as usize;
                if j != 0 {
                    let cpx = 1 + (c0 != c1) as u64 + (c1 != c2) as u64 + (c2 != c3) as u64;
                    let inc = 1u64 | (cpx << 32);
                    let m = q.aap_begin[c22] as usize;
                    for &p in &q.aap_list[m..m + j] {
                        unsafe { *dpk.get_unchecked_mut(i1 - p as usize) += inc };
                    }
                }
            }
            i1 += 1;
        }
    }
    let dpk = &sc.dpk[..];
    // packed (diag | diag2 << 32): window sums of non-negative counts stay exact in u64
    let lo = |v: u64| v as u32 as i32;
    let hi = |v: u64| (v >> 32) as u32 as i32;
    let nall = nall as i32;
    let band_b = if required_aa1 > 0 { required_aa1 - 1 } else { 0 };
    let band_e = nall - band_b;
    let band_m = if band_b + band_width - 1 < band_e { band_b + band_width - 1 } else { band_e };
    let mut best = 0u64;
    let mut max_diag2 = 0i32;
    let mut imax_diag = 0i32;
    let mut i = band_b;
    while i <= band_m {
        let v = dpk[i as usize];
        best = best.wrapping_add(v);
        if hi(v) > max_diag2 {
            max_diag2 = hi(v);
            imax_diag = i;
        }
        i += 1;
    }
    let mut best_score = lo(best);
    let mut best_score2 = hi(best);
    let mut from = band_b;
    let mut end = band_m;
    let mut score = best;
    let mut k = from as usize;
    let mut j = (band_m + 1) as usize;
    let be = band_e.max(0) as usize;
    while j < be {
        let vj = dpk[j];
        score = score.wrapping_add(vj).wrapping_sub(dpk[k]);
        let score2 = hi(score);
        if score2 > best_score2 {
            from = k as i32 + 1;
            end = j as i32;
            best_score = lo(score);
            best_score2 = score2;
            if hi(vj) > max_diag2 {
                max_diag2 = hi(vj);
                imax_diag = j as i32;
            }
        }
        j += 1;
        k += 1;
    }
    let diag = |x: i32| lo(dpk[x as usize]);
    let mut mlen = imax_diag;
    if imax_diag > len1 {
        mlen = nall - imax_diag;
    }
    let emax = ((1.0 - cluster_thd) * mlen as f64) as i32 + 1;
    let mut j = from;
    while j < imax_diag {
        if (imax_diag - j) > emax || diag(j) < 1 {
            best_score -= diag(j);
            from += 1;
        } else {
            break;
        }
        j += 1;
    }
    let mut j = end;
    while j > imax_diag {
        if (j - imax_diag) > emax || diag(j) < 1 {
            best_score -= diag(j);
            end -= 1;
        } else {
            break;
        }
        j -= 1;
    }
    DiagOut { best_sum: best_score, band_left: from - len1 + 1, band_right: end - len1 + 1, band_center: imax_diag - len1 + 1 }
}

/// Compact u32-packed (diag: u16 | diag2: u16 << 16) variant of [`diag_test`].
/// Caller guarantees window sums cannot overflow u16.
#[allow(clippy::too_many_arguments)]
fn diag_test_u32(
    est: bool,
    rep: &[u8],
    len1: i32,
    q: &QueryAap,
    sc: &mut Scratch,
    band_width: i32,
    required_aa1: i32,
    cluster_thd: f64,
    min_aas: i32,
) -> DiagOut {
    let len2 = rep.len() as i32;
    let nall = (len1 + len2 - 1) as usize;
    if sc.dpk32.len() < nall + 1 {
        sc.dpk32.resize(nall + 1, 0);
    }
    let dpk = &mut sc.dpk32[..nall + 1];
    dpk.fill(0);
    let mut total_hits: u32 = 0;
    if !est {
        let len22 = (len2 - 1).max(0) as usize;
        if len22 > 0 {
            let dp = dpk.as_mut_ptr();
            let aap_sp = q.aap_span.as_ptr();
            let aap_ls = q.aap_list.as_ptr();
            let mut i1 = (len1 - 1) as usize;
            let mut r0 = unsafe { *rep.get_unchecked(0) } as usize;
            for i in 0..len22 {
                let r1 = unsafe { *rep.get_unchecked(i + 1) } as usize;
                let sp = unsafe { *aap_sp.add(r0 * 21 + r1) };
                let j = (sp >> 32) as usize;
                if j != 0 {
                    total_hits += j as u32;
                    let inc = 1u32 | ((1 + (r0 != r1) as u32) << 16);
                    let m = sp as u32 as usize;
                    let mut pp = unsafe { aap_ls.add(m) };
                    let dp_i1 = unsafe { dp.add(i1) };
                    unsafe {
                        let p0 = *pp as usize;
                        *dp_i1.sub(p0) += inc;
                        let mut rem = j - 1;
                        while rem != 0 {
                            pp = pp.add(1);
                            let pk = *pp as usize;
                            *dp_i1.sub(pk) += inc;
                            rem -= 1;
                        }
                    }
                }
                r0 = r1;
                i1 += 1;
            }
        }
    } else {
        let len22 = (len2 - 3).max(0) as usize;
        let dp = dpk.as_mut_ptr();
        let aap_sp = q.aap_span.as_ptr();
        let aap_ls = q.aap_list.as_ptr();
        let mut i1 = (len1 - 1) as usize;
        for i in 0..len22 {
            let (c0, c1, c2, c3) = unsafe {
                (
                    *rep.get_unchecked(i),
                    *rep.get_unchecked(i + 1),
                    *rep.get_unchecked(i + 2),
                    *rep.get_unchecked(i + 3),
                )
            };
            if (c0 | c1 | c2 | c3) < 4 {
                let c22 = ((c0 as usize) << 6) | ((c1 as usize) << 4) | ((c2 as usize) << 2) | (c3 as usize);
                let sp = unsafe { *aap_sp.add(c22) };
                let j = (sp >> 32) as usize;
                if j != 0 {
                    total_hits += j as u32;
                    let cpx = 1 + (c0 != c1) as u32 + (c1 != c2) as u32 + (c2 != c3) as u32;
                    let inc = 1u32 | (cpx << 16);
                    let m = sp as u32 as usize;
                    let mut pp = unsafe { aap_ls.add(m) };
                    let dp_i1 = unsafe { dp.add(i1) };
                    unsafe {
                        let p0 = *pp as usize;
                        *dp_i1.sub(p0) += inc;
                        let mut rem = j - 1;
                        while rem != 0 {
                            pp = pp.add(1);
                            let pk = *pp as usize;
                            *dp_i1.sub(pk) += inc;
                            rem -= 1;
                        }
                    }
                }
            }
            i1 += 1;
        }
    }
    if min_aas > 0 && total_hits < min_aas as u32 {
        return DiagOut { best_sum: 0, band_left: 0, band_right: 0, band_center: 0 };
    }
    let dp = sc.dpk32.as_ptr();
    let lo = |v: u32| (v & 0xffff) as i32;
    let hi = |v: u32| (v >> 16) as i32;
    let nall = nall as i32;
    let band_b = if required_aa1 > 0 { required_aa1 - 1 } else { 0 };
    let band_e = nall - band_b;
    let band_m = if band_b + band_width - 1 < band_e { band_b + band_width - 1 } else { band_e };
    let mut best = 0u32;
    let mut max_diag2 = 0i32;
    let mut imax_diag = 0i32;
    let mut i = band_b;
    while i <= band_m {
        let v = unsafe { *dp.add(i as usize) };
        best = best.wrapping_add(v);
        if hi(v) > max_diag2 {
            max_diag2 = hi(v);
            imax_diag = i;
        }
        i += 1;
    }
    let mut best_score = lo(best);
    let mut best_score2 = hi(best);
    let mut from = band_b;
    let mut end = band_m;
    let mut score = best;
    let mut k = from as usize;
    let mut j = (band_m + 1) as usize;
    let be = band_e.max(0) as usize;
    while j < be {
        let vj = unsafe { *dp.add(j) };
        let vk = unsafe { *dp.add(k) };
        score = score.wrapping_add(vj).wrapping_sub(vk);
        let score2 = hi(score);
        if score2 > best_score2 {
            from = k as i32 + 1;
            end = j as i32;
            best_score = lo(score);
            best_score2 = score2;
            if hi(vj) > max_diag2 {
                max_diag2 = hi(vj);
                imax_diag = j as i32;
            }
        }
        j += 1;
        k += 1;
    }
    let diag = |x: i32| lo(unsafe { *dp.add(x as usize) });
    let mut mlen = imax_diag;
    if imax_diag > len1 {
        mlen = nall - imax_diag;
    }
    let emax = ((1.0 - cluster_thd) * mlen as f64) as i32 + 1;
    let mut j = from;
    while j < imax_diag {
        if (imax_diag - j) > emax || diag(j) < 1 {
            best_score -= diag(j);
            from += 1;
        } else {
            break;
        }
        j += 1;
    }
    let mut j = end;
    while j > imax_diag {
        if (j - imax_diag) > emax || diag(j) < 1 {
            best_score -= diag(j);
            end -= 1;
        } else {
            break;
        }
        j -= 1;
    }
    DiagOut { best_sum: best_score, band_left: from - len1 + 1, band_right: end - len1 + 1, band_center: imax_diag - len1 + 1 }
}

pub struct AlnOut {
    pub iden_no: i32,
    pub alnln: i32,
    pub info: [i32; 5],
}

pub struct AlnParams {
    pub global_identity: bool,
    pub is_est: bool,
    pub unmatch_len: i32,
    pub short_unmatch_per: f64,
    pub long_unmatch_per: f64,
}

/// local_band_align. Returns None for FAILED_FUNC.
#[allow(clippy::too_many_arguments)]
pub fn band_align(
    s1: &[u8],
    s2: &[u8],
    mat: &Scoring,
    p: &AlnParams,
    band_left: i32,
    band_center: i32,
    band_right: i32,
    sc: &mut Scratch,
) -> Option<AlnOut> {
    let len1 = s1.len() as i32;
    let len2 = s2.len() as i32;
    if band_right >= len2 || band_left <= -len1 || band_left > band_right {
        return None;
    }
    let band_width = band_right - band_left + 1;
    let bw1 = (band_width + 1) as usize;
    let rows = (len1 + 1) as usize;
    if sc.score.len() < rows * bw1 {
        sc.score.resize(rows * bw1, 0);
        sc.back.resize(rows * bw1, 0);
    }
    let score = &mut sc.score[..rows * bw1];
    let back = &mut sc.back[..rows * bw1];
    let at = |i: i32, j1: i32| -> usize { i as usize * bw1 + j1 as usize };
    let ext_gap = mat.ext_gap as i64;

    if band_left < 0 {
        let tband = if band_right < 0 { band_right } else { 0 };
        let mut k = band_left;
        while k <= tband {
            let i = -k;
            let j1 = k - band_left;
            // Upstream computes 32-bit int * int before widening to int64_t.
            score[at(i, j1)] = mat.ext_gap.wrapping_mul(i) as i64;
            back[at(i, j1)] = DP_BACK_TOP;
            k += 1;
        }
        back[at(-tband, tband - band_left)] = DP_BACK_NONE;
    }
    if band_right >= 0 {
        let tband = if band_left > 0 { band_left } else { 0 };
        for j in tband..=band_right {
            let j1 = j - band_left;
            score[at(0, j1)] = mat.ext_gap.wrapping_mul(j) as i64;
            back[at(0, j1)] = DP_BACK_LEFT;
        }
        back[at(0, tband - band_left)] = DP_BACK_NONE;
    }

    let gap_open = [mat.gap as i64, mat.ext_gap as i64];
    let max_diag = band_center - band_left;
    const EXTRA: [i32; 4] = [4, 3, 2, 1];
    for i in 1..=len1 {
        let mut j0 = 1 - band_left - i;
        let mut jend = len2 - band_left - i;
        if j0 < 0 {
            j0 = 0;
        }
        if jend >= band_width {
            jend = band_width;
        }
        let ci = s1[(i - 1) as usize] as usize;
        let row = &mat.matrix[ci];
        let base = i as usize * bw1;
        let prev = base - bw1;
        let mut j1 = j0;
        while j1 <= jend {
            let j = j1 + i + band_left;
            let cj = s2[(j - 1) as usize] as usize;
            let mut sij = row[cj];
            let extra = EXTRA[((j1 - max_diag).abs() & 3) as usize];
            if sij > 0 {
                sij += extra;
            }
            let mut bk = DP_BACK_LEFT_TOP;
            let mut best = score[prev + j1 as usize] + sij as i64;
            let gap0 = gap_open[((i == len1) | (j == len2)) as usize];
            if j1 > 0 {
                let gap = if back[base + j1 as usize - 1] == DP_BACK_LEFT { ext_gap } else { gap0 };
                let s = score[base + j1 as usize - 1] + gap;
                if s > best {
                    bk = DP_BACK_LEFT;
                    best = s;
                }
            }
            if j1 + 1 < band_width {
                let gap = if back[prev + j1 as usize + 1] == DP_BACK_TOP { ext_gap } else { gap0 };
                let s = score[prev + j1 as usize + 1] + gap;
                if s > best {
                    bk = DP_BACK_TOP;
                    best = s;
                }
            }
            score[base + j1 as usize] = best;
            back[base + j1 as usize] = bk;
            j1 += 1;
        }
    }
    traceback(s1, s2, p, band_left, band_right, score, back, bw1)
}

#[allow(clippy::too_many_arguments)]
pub fn traceback(
    s1: &[u8],
    s2: &[u8],
    p: &AlnParams,
    band_left: i32,
    band_right: i32,
    score: &[i64],
    back: &[u8],
    bw1: usize,
) -> Option<AlnOut> {
    let len1 = s1.len() as i32;
    let len2 = s2.len() as i32;
    let at = |i: i32, j1: i32| -> usize { i as usize * bw1 + j1 as usize };
    let (mut i, mut j);
    if len2 - band_left < len1 {
        i = len2 - band_left;
        j = len2;
    } else if len1 + band_right < len2 {
        i = len1;
        j = len1 + band_right;
    } else {
        i = len1;
        j = len2;
    }
    let mut j1 = j - i - band_left;
    let best_score1 = score[at(i, j1)];
    let mut bk = back[at(i, j1)];
    let (mut count, mut count2, mut count3) = (0i32, 0i32, 0i32);
    let (mut begin1, mut begin2, mut end1, mut end2) = (0i32, 0i32, 0i32, 0i32);
    let (mut gbegin1, mut gbegin2, mut gend1, mut gend2) = (0i32, 0i32, 0i32, 0i32);
    let mut smin = best_score1;
    let mut smax = best_score1 - 1;
    let (mut posmin, mut posmax, mut pos) = (0i32, 0i32, 0i32);
    let mut masked = 0i32;
    let global = p.global_identity;
    while bk != DP_BACK_NONE {
        match bk {
            DP_BACK_TOP => {
                let sc = score[at(i, j1)];
                if sc < smin {
                    count2 = 0;
                    smin = sc;
                    posmin = pos - 1;
                    begin1 = i;
                    begin2 = j;
                }
                i -= 1;
                j1 += 1;
            }
            DP_BACK_LEFT => {
                let sc = score[at(i, j1)];
                if sc < smin {
                    count2 = 0;
                    smin = sc;
                    posmin = pos - 1;
                    begin1 = i;
                    begin2 = j;
                }
                j1 -= 1;
                j -= 1;
            }
            DP_BACK_LEFT_TOP => {
                if global {
                    if i == 1 || j == 1 {
                        gbegin1 = i - 1;
                        gbegin2 = j - 1;
                    } else if i == len1 || j == len2 {
                        gend1 = i - 1;
                        gend2 = j - 1;
                    }
                }
                let sc = score[at(i, j1)];
                i -= 1;
                j -= 1;
                let a = s1[i as usize];
                let b = s2[j as usize];
                let m = (a == b) as i32;
                if sc > smax {
                    count = 0;
                    smax = sc;
                    posmax = pos;
                    end1 = i;
                    end2 = j;
                }
                if p.is_est && (a > 4 || b > 4) {
                    masked += 1;
                } else {
                    count += m;
                    count2 += m;
                    count3 += m;
                }
                if sc < smin {
                    let mm = (m == 0) as i32;
                    count2 = 0;
                    smin = sc;
                    posmin = pos - mm;
                    begin1 = i + mm;
                    begin2 = j + mm;
                }
            }
            _ => {}
        }
        pos += 1;
        bk = back[at(i, j1)];
    }
    let iden_no = if global { count3 } else { count - count2 };
    let alnln = posmin - posmax + 1 - masked;
    let umtail1 = len1 - 1 - end1;
    let umtail2 = len2 - 1 - end2;
    let umhead = if begin1 < begin2 { begin1 } else { begin2 };
    let umtail = if umtail1 < umtail2 { umtail1 } else { umtail2 };
    let umlen = umhead + umtail;
    if umlen > p.unmatch_len {
        return None;
    }
    if umlen as f64 > len1 as f64 * p.short_unmatch_per {
        return None;
    }
    if umlen as f64 > len2 as f64 * p.long_unmatch_per {
        return None;
    }
    let info = if global { [gbegin1, gend1, gbegin2, gend2, masked] } else { [begin1, end1, begin2, end2, masked] };
    Some(AlnOut { iden_no, alnln, info })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn mutate(r: &mut Rng, s: &[u8], alpha: u64, rate: u64) -> Vec<u8> {
        let mut o = Vec::new();
        for &c in s {
            match r.below(100) {
                x if x < rate => o.push(r.below(alpha) as u8),
                x if x < rate + rate / 2 => {}
                x if x < 2 * rate => {
                    o.push(c);
                    o.push(r.below(alpha) as u8);
                }
                _ => o.push(c),
            }
        }
        if o.is_empty() {
            o.push(0);
        }
        o
    }

    /// The C anti-diagonal kernels (scalar, AVX2, AVX-512) match the Rust reference exactly.
    #[test]
    fn c_band_kernels_match_reference() {
        let mut r = Rng(0x9e3779b97f4a7c15);
        let levels: Vec<i32> = (0..=crate::simd::c_level()).collect();
        let mut some = 0usize;
        for case in 0..4000 {
            let est = case % 3 == 0;
            let alpha = if est { 5 } else { 21 };
            let mat = if est { Scoring::nucleotide(None, None, None, None) } else { Scoring::protein() };
            let n1 = 1 + r.below(if case % 50 == 0 { 900 } else { 120 }) as usize;
            let a: Vec<u8> = (0..n1).map(|_| r.below(alpha) as u8).collect();
            let rate = r.below(40);
            let b = mutate(&mut r, &a, alpha, rate);
            let (s1, s2) = if r.below(2) == 0 { (a, b) } else { (b, a) };
            let len1 = s1.len() as i32;
            let len2 = s2.len() as i32;
            let bl = -(r.below(len1.min(40) as u64) as i32) + r.below(3) as i32 - 1;
            let br = (bl + r.below(60) as i32).min(len2 - 1 + (r.below(20) == 0) as i32);
            let bc = bl + r.below((br - bl + 1).max(1) as u64) as i32;
            let p = AlnParams {
                global_identity: r.below(2) == 0,
                is_est: est,
                unmatch_len: if r.below(2) == 0 { 99999999 } else { r.below(50) as i32 },
                short_unmatch_per: 1.0,
                long_unmatch_per: 1.0,
            };
            let _ = len2;
            let mut sc = Scratch::new();
            let want = band_align(&s1, &s2, &mat, &p, bl, bc, br, &mut sc).map(|o| (o.iden_no, o.alnln, o.info));
            some += want.is_some() as usize;
            for &lv in &levels {
                let mut sc2 = Scratch::new();
                let got = band_align_c(lv, &s1, &s2, &mat, &p, bl, bc, br, &mut sc2).map(|o| (o.iden_no, o.alnln, o.info));
                assert_eq!(want, got, "case {} level {} len {} {} band {} {} {}", case, lv, len1, len2, bl, bc, br);
            }
        }
        assert!(some > 2000, "only {} aligned cases", some);
    }

    /// Upstream local_band_align multiplies 32-bit `mat.ext_gap * j` (and `* i`) before
    /// storing into `int64_t score_mat`, wrapping mod 2^32 for |band| >= 3277 with default
    /// `ext_gap = -655360`. Both Rust and C kernels must reproduce that wrap on both edges.
    #[test]
    fn band_edge_init_matches_upstream_32bit_wrap() {
        let mut r = Rng(0x123456789abcdef1);
        let long: Vec<u8> = (0..4000).map(|_| r.below(20) as u8).collect();
        let mut short = long[3273..3343].to_vec();
        for pos in [12, 24, 36, 48, 60] {
            short[pos] = (short[pos] + 1) % 20;
        }
        let mat = Scoring::protein();
        let p = AlnParams {
            global_identity: true,
            is_est: false,
            unmatch_len: 99999999,
            short_unmatch_per: 1.0,
            long_unmatch_per: 1.0,
        };
        let levels: Vec<i32> = (0..=crate::simd::c_level()).collect();

        // Top-edge overflow (band_right >= 3277): true match is 65/70, wrapped drops to 61/70.
        let mut sc = Scratch::new();
        let want_pos = band_align(&short, &long, &mat, &p, 3272, 3273, 3292, &mut sc).unwrap();
        assert_eq!(want_pos.iden_no, 61);
        assert_eq!(want_pos.info, [0, 69, 0, 3342, 0]);
        for &lv in &levels {
            let mut sc2 = Scratch::new();
            let got = band_align_c(lv, &short, &long, &mat, &p, 3272, 3273, 3292, &mut sc2).unwrap();
            assert_eq!((got.iden_no, got.alnln, got.info), (want_pos.iden_no, want_pos.alnln, want_pos.info));
        }

        // Left-edge overflow (band_left <= -3277): mirror with long as query and short as rep.
        let mut sc = Scratch::new();
        let want_neg = band_align(&long, &short, &mat, &p, -3292, -3273, -3272, &mut sc).unwrap();
        assert!(want_neg.iden_no < 65, "expected 32-bit left-edge wrap, got {}", want_neg.iden_no);
        for &lv in &levels {
            let mut sc2 = Scratch::new();
            let got = band_align_c(lv, &long, &short, &mat, &p, -3292, -3273, -3272, &mut sc2).unwrap();
            assert_eq!((got.iden_no, got.alnln, got.info), (want_neg.iden_no, want_neg.alnln, want_neg.info));
        }
    }
}

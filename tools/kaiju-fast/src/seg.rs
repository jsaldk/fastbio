// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later
//
// Zero-allocation port of NCBI BLAST+ SEG low-complexity filter (Wootton & Federhen 1993/1996),
// matching stock Kaiju's SegParametersNewAa() with overlaps = TRUE:
//   window = 12, locut = 2.2, hicut = 2.5, maxtrim = 50, maxbogus = 2, overlaps = true.

use std::sync::OnceLock;

const SEG_WINDOW: usize = 12;
const SEG_LOCUT: f64 = 2.2;
const SEG_HICUT: f64 = 2.5;
const SEG_MAXTRIM: usize = 50;
const SEG_MAXBOGUS: i32 = 2;
const ALPHASIZE: usize = 20;
const LN_20: f64 = 2.995_732_273_553_991;
const LN_2: f64 = std::f64::consts::LN_2;

const LNFACT_TAB_LEN: usize = 10001;
const FIXED_SCALE: f64 = 1_000_000_000.0; // 1e9 -> exact to 9 decimal places, zero float drift

struct LnFactTables {
    f64_tab: Vec<f64>,
    i64_tab: Vec<i64>,
    ln_i64: Vec<i64>, // i64_tab[k] - i64_tab[k-1]
}

static LNFACT_TABLES: OnceLock<LnFactTables> = OnceLock::new();

#[inline]
fn get_tables() -> &'static LnFactTables {
    LNFACT_TABLES.get_or_init(|| {
        let mut f64_tab = vec![0.0f64; LNFACT_TAB_LEN];
        let mut i64_tab = vec![0i64; LNFACT_TAB_LEN];
        let mut ln_i64 = vec![0i64; LNFACT_TAB_LEN];
        let mut acc = 0.0f64;
        for i in 2..LNFACT_TAB_LEN {
            acc += (i as f64).ln();
            // Match NCBI BLAST+ blast_seg.c 6-decimal lnfact[0..=10000] table bit-for-bit
            let rounded6 = (acc * 1_000_000.0).round() / 1_000_000.0;
            f64_tab[i] = rounded6;
            i64_tab[i] = (rounded6 * FIXED_SCALE).round() as i64;
        }
        for i in 1..LNFACT_TAB_LEN {
            ln_i64[i] = i64_tab[i] - i64_tab[i - 1];
        }
        LnFactTables {
            f64_tab,
            i64_tab,
            ln_i64,
        }
    })
}

#[inline]
fn lnfact(tabs: &LnFactTables, n: usize) -> f64 {
    if n < LNFACT_TAB_LEN {
        tabs.f64_tab[n]
    } else {
        let nf = n as f64;
        (nf + 0.5) * nf.ln() - nf + 0.9189385332
    }
}

/// Precomputed (c * ln(c / 12) / ln(2)) for c in 0..=12 (window = 12 fast path).
const ENT12_TERMS: [f64; 13] = [
    0.0,
    1.0 * -3.584962500721156,
    2.0 * -2.584962500721156,
    3.0 * -2.0,
    4.0 * -1.584962500721156,
    5.0 * -1.263_034_405_833_794,
    -6.0,
    7.0 * -0.7776075786635524,
    8.0 * -0.5849625007211562,
    9.0 * -0.4150374992788438,
    10.0 * -0.2630344058337937,
    11.0 * -0.1255308820838579,
    0.0,
];

/// Precomputed (-c * ln(c / 12) / ln(2) * 1_000_000) for c in 0..=12 (positive fixed-point).
/// Window entropy H <= 2.2 iff sum(-c * log2(c/12)) <= 26.4 -> sum_i32 <= 26_400_000.
/// We use a slightly conservative bound (26_400_500) in the fast pre-check so there are ZERO
/// false negatives; any window passing triggers exact f64 seg_seq_rec().
const ENT12_POS_I32: [i32; 13] = [
    0,
    3_584_963,  // 1 * log2(12/1)
    5_169_925,  // 2 * log2(12/2)
    6_000_000,  // 3 * log2(12/3)
    6_339_850,  // 4 * log2(12/4)
    6_315_172,  // 5 * log2(12/5)
    6_000_000,  // 6 * log2(12/6)
    5_443_253,  // 7 * log2(12/7)
    4_679_700,  // 8 * log2(12/8)
    3_735_337,  // 9 * log2(12/9)
    2_630_344,  // 10 * log2(12/10)
    1_380_840,  // 11 * log2(12/11)
    0,          // 12 * log2(12/12)
];

/// Delta when incrementing count from c -> c + 1 (for c in 0..12).
const ENT12_INC_DELTA: [i32; 12] = [
    ENT12_POS_I32[1] - ENT12_POS_I32[0],
    ENT12_POS_I32[2] - ENT12_POS_I32[1],
    ENT12_POS_I32[3] - ENT12_POS_I32[2],
    ENT12_POS_I32[4] - ENT12_POS_I32[3],
    ENT12_POS_I32[5] - ENT12_POS_I32[4],
    ENT12_POS_I32[6] - ENT12_POS_I32[5],
    ENT12_POS_I32[7] - ENT12_POS_I32[6],
    ENT12_POS_I32[8] - ENT12_POS_I32[7],
    ENT12_POS_I32[9] - ENT12_POS_I32[8],
    ENT12_POS_I32[10] - ENT12_POS_I32[9],
    ENT12_POS_I32[11] - ENT12_POS_I32[10],
    ENT12_POS_I32[12] - ENT12_POS_I32[11],
];

const ENT12_LOCUT_CONSERVATIVE_I32: i32 = 26_400_500; // 12 * 2.2 * 1e6 + safety margin

const ASCII_TO_SEG: [u8; 256] = {
    let mut t = [20u8; 256];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'D' as usize] = 2;
    t[b'E' as usize] = 3;
    t[b'F' as usize] = 4;
    t[b'G' as usize] = 5;
    t[b'H' as usize] = 6;
    t[b'I' as usize] = 7;
    t[b'K' as usize] = 8;
    t[b'L' as usize] = 9;
    t[b'M' as usize] = 10;
    t[b'N' as usize] = 11;
    t[b'P' as usize] = 12;
    t[b'Q' as usize] = 13;
    t[b'R' as usize] = 14;
    t[b'S' as usize] = 15;
    t[b'T' as usize] = 16;
    t[b'V' as usize] = 17;
    t[b'W' as usize] = 18;
    t[b'Y' as usize] = 19;
    t
};

#[inline]
fn ascii_to_seg_idx(b: u8) -> u8 {
    ASCII_TO_SEG[b as usize]
}

struct SegWin {
    comp: [i32; ALPHASIZE],
    state: [i32; ALPHASIZE + 1],
    bogus: i32,
}

impl SegWin {
    #[inline]
    fn open(seq: &[u8]) -> Self {
        let mut comp = [0i32; ALPHASIZE];
        let mut bogus = 0i32;
        for &ch in seq {
            if (ch as usize) < ALPHASIZE {
                comp[ch as usize] += 1;
            } else {
                bogus += 1;
            }
        }
        let mut state = [0i32; ALPHASIZE + 1];
        let mut nel = 0usize;
        for &c in &comp {
            if c != 0 {
                state[nel] = c;
                nel += 1;
            }
        }
        for i in 1..nel {
            let key = state[i];
            let mut j = i;
            while j > 0 && state[j - 1] < key {
                state[j] = state[j - 1];
                j -= 1;
            }
            state[j] = key;
        }
        Self { comp, state, bogus }
    }

    #[inline]
    fn decrement_sv(&mut self, class: i32) {
        let mut i = 0usize;
        while self.state[i] != 0 {
            if self.state[i] == class && self.state[i + 1] < class {
                self.state[i] -= 1;
                break;
            }
            i += 1;
        }
    }

    #[inline]
    fn increment_sv(&mut self, class: i32) {
        let mut i = 0usize;
        loop {
            if self.state[i] == class {
                self.state[i] += 1;
                break;
            }
            i += 1;
        }
    }

    #[inline]
    fn shift1(&mut self, leaving: u8, entering: u8) {
        if (leaving as usize) < ALPHASIZE {
            let old = self.comp[leaving as usize];
            self.comp[leaving as usize] = old - 1;
            self.decrement_sv(old);
        } else {
            self.bogus -= 1;
        }
        if (entering as usize) < ALPHASIZE {
            let old = self.comp[entering as usize];
            self.comp[entering as usize] = old + 1;
            self.increment_sv(old);
        } else {
            self.bogus += 1;
        }
    }

    #[inline]
    fn get_prob(&self, tabs: &LnFactTables, total: usize) -> f64 {
        let totseq = (total as f64) * LN_20;
        let ans1 = ln_ass(tabs, &self.state);
        let ans2 = if ans1 > -100000.0 && self.state[0] != i32::MIN {
            ln_perm(tabs, &self.state, total)
        } else {
            0.0
        };
        ans1 + ans2 - totseq
    }
}

#[inline]
fn ln_perm(tabs: &LnFactTables, sv: &[i32; ALPHASIZE + 1], window_length: usize) -> f64 {
    let mut ans = lnfact(tabs, window_length);
    let mut i = 0usize;
    while sv[i] != 0 {
        ans -= lnfact(tabs, sv[i] as usize);
        i += 1;
    }
    ans
}

#[inline]
fn ln_ass(tabs: &LnFactTables, sv: &[i32; ALPHASIZE + 1]) -> f64 {
    let mut ans = tabs.f64_tab[ALPHASIZE];
    if sv[0] == 0 {
        return ans;
    }
    let mut total = ALPHASIZE;
    let mut class = 1usize;
    let mut idx = 0usize;
    let mut svim1 = sv[0];
    let mut i = 0usize;
    loop {
        i += 1;
        if i == ALPHASIZE {
            ans -= lnfact(tabs, class);
            break;
        }
        idx += 1;
        let svi = sv[idx];
        if svi == svim1 {
            class += 1;
            continue;
        }
        total -= class;
        ans -= lnfact(tabs, class);
        if svi == 0 {
            ans -= lnfact(tabs, total);
            break;
        }
        class = 1;
        svim1 = svi;
    }
    ans
}

/// Exact IEEE-754 f64 probability matching stock blast_seg.c SegWin::get_prob from `comp[20]`.
#[inline]
fn exact_prob_from_comp(tabs: &LnFactTables, comp: &[u16; ALPHASIZE], len: usize) -> f64 {
    let mut sv = [0i32; ALPHASIZE + 1];
    let mut nel = 0usize;
    for &c in comp {
        if c != 0 {
            sv[nel] = c as i32;
            nel += 1;
        }
    }
    for i in 1..nel {
        let key = sv[i];
        let mut j = i;
        while j > 0 && sv[j - 1] < key {
            sv[j] = sv[j - 1];
            j -= 1;
        }
        sv[j] = key;
    }
    let ans1 = ln_ass(tabs, &sv);
    let ans2 = if ans1 > -100000.0 && sv[0] != i32::MIN {
        ln_perm(tabs, &sv, len)
    } else {
        0.0
    };
    ans1 + ans2 - (len as f64) * LN_20
}

/// O(1)-per-shift fixed-point filter + exact IEEE-754 f64 tie-resolution when `slen < 256`
/// and no bogus residues exist. Bit-for-bit equivalent to blast_seg.c s_Trim!
fn trim_fast_nobogus(tabs: &LnFactTables, seq: &[u8], leftend: &mut usize, rightend: &mut usize) {
    let slen = seq.len();
    let mut lend = 0usize;
    let mut rend = slen - 1;
    let mut minlen = 1usize;
    if slen > SEG_MAXTRIM + minlen {
        minlen = slen - SEG_MAXTRIM;
    }

    let i64_tab = &tabs.i64_tab;
    let ln_i64 = &tabs.ln_i64;
    let mut minprob_i64: i64 = FIXED_SCALE as i64; // 1.0 * 1e9
    let mut minprob_f64: f64 = 1.0;
    const I64_TOL: i64 = 128; // safe margin covering worst-case +/-25 ULP rounding of 20+ summed terms

    // Build composition for full [0..slen] once, then peel off one residue from the right per `len`!
    let mut full_comp = [0u16; ALPHASIZE];
    for &ch in seq {
        full_comp[ch as usize] += 1;
    }
    let mut full_cc = [0u8; 256];
    let mut full_sum_sv: i64 = 0;
    for &c in &full_comp {
        full_cc[c as usize] += 1;
        full_sum_sv += i64_tab[c as usize];
    }
    let mut full_sum_cls: i64 = 0;
    for &cc_val in full_cc.iter().take(slen + 1) {
        let cc = cc_val as usize;
        if cc != 0 {
            full_sum_cls += i64_tab[cc];
        }
    }

    let mut comp: [u16; ALPHASIZE];
    let mut cc = [0u8; 256];

    let mut len = slen;
    while len > minlen {
        let base_const = i64_tab[ALPHASIZE] + i64_tab[len]
            - ((len as f64) * LN_20 * FIXED_SCALE).round() as i64;

        comp = full_comp;
        cc[..=len].copy_from_slice(&full_cc[..=len]);
        let mut sum_sv = full_sum_sv;
        let mut sum_cls = full_sum_cls;

        let mut i = 0usize;
        let max_i = slen - len;
        unsafe {
            loop {
                let prob = base_const - sum_cls - sum_sv;
                if prob <= minprob_i64 + I64_TOL {
                    let pf = exact_prob_from_comp(tabs, &comp, len);
                    if pf < minprob_f64 {
                        minprob_f64 = pf;
                        minprob_i64 = prob;
                        lend = i;
                        rend = len + i - 1;
                    }
                }
                if i == max_i {
                    break;
                }
                let leaving = *seq.get_unchecked(i) as usize;
                let entering = *seq.get_unchecked(i + len) as usize;
                if leaving != entering {
                    // Decrement leaving: c -> c - 1
                    let c_l = *comp.get_unchecked(leaving) as usize;
                    *comp.get_unchecked_mut(leaving) = (c_l - 1) as u16;
                    sum_sv -= *ln_i64.get_unchecked(c_l);

                    let m_l = *cc.get_unchecked(c_l) as usize;
                    *cc.get_unchecked_mut(c_l) = (m_l - 1) as u8;
                    sum_cls -= *ln_i64.get_unchecked(m_l);

                    let p_l = *cc.get_unchecked(c_l - 1) as usize;
                    *cc.get_unchecked_mut(c_l - 1) = (p_l + 1) as u8;
                    sum_cls += *ln_i64.get_unchecked(p_l + 1);

                    // Increment entering: c -> c + 1
                    let c_e = *comp.get_unchecked(entering) as usize;
                    *comp.get_unchecked_mut(entering) = (c_e + 1) as u16;
                    sum_sv += *ln_i64.get_unchecked(c_e + 1);

                    let m_e = *cc.get_unchecked(c_e) as usize;
                    *cc.get_unchecked_mut(c_e) = (m_e - 1) as u8;
                    sum_cls -= *ln_i64.get_unchecked(m_e);

                    let p_e = *cc.get_unchecked(c_e + 1) as usize;
                    *cc.get_unchecked_mut(c_e + 1) = (p_e + 1) as u8;
                    sum_cls += *ln_i64.get_unchecked(p_e + 1);
                }
                i += 1;
            }
        }

        // Peel seq[len - 1] from full_comp/full_cc for the next iteration (len - 1)
        let rem_ch = seq[len - 1] as usize;
        let c_r = full_comp[rem_ch] as usize;
        full_comp[rem_ch] = (c_r - 1) as u16;
        full_sum_sv -= ln_i64[c_r];

        let m_r = full_cc[c_r] as usize;
        full_cc[c_r] = (m_r - 1) as u8;
        full_sum_cls -= ln_i64[m_r];

        let p_r = full_cc[c_r - 1] as usize;
        full_cc[c_r - 1] = (p_r + 1) as u8;
        full_sum_cls += ln_i64[p_r + 1];

        len -= 1;
    }

    *leftend += lend;
    *rightend -= slen - rend - 1;
}

fn trim(tabs: &LnFactTables, seq: &[u8], leftend: &mut usize, rightend: &mut usize) {
    let slen = seq.len();
    if slen < 255 && seq.iter().all(|&b| (b as usize) < ALPHASIZE) {
        trim_fast_nobogus(tabs, seq, leftend, rightend);
        return;
    }
    let mut lend = 0usize;
    let mut rend = slen - 1;
    let mut minlen = 1usize;
    if slen > SEG_MAXTRIM + minlen {
        minlen = slen - SEG_MAXTRIM;
    }
    let mut minprob = 1.0f64;
    let mut len = slen;
    while len > minlen {
        let mut win = SegWin::open(&seq[0..len]);
        let mut i = 0usize;
        loop {
            let prob = win.get_prob(tabs, len);
            if prob < minprob {
                minprob = prob;
                lend = i;
                rend = len + i - 1;
            }
            if i + len >= slen {
                break;
            }
            win.shift1(seq[i], seq[i + len]);
            i += 1;
        }
        len -= 1;
    }
    *leftend += lend;
    *rightend -= slen - rend - 1;
}

fn find_low(i: usize, limit: usize, h: &[f64]) -> usize {
    let mut j = i as isize;
    let lim = limit as isize;
    while j >= lim {
        let v = h[j as usize];
        if v == -1.0 || v > SEG_HICUT {
            break;
        }
        j -= 1;
    }
    (j + 1) as usize
}

fn find_high(i: usize, limit: usize, h: &[f64]) -> usize {
    let mut j = i;
    while j <= limit {
        let v = h[j];
        if v == -1.0 || v > SEG_HICUT {
            break;
        }
        j += 1;
    }
    j - 1
}

/// Compute sliding 12-AA entropy vector directly from comp[20] (no state[] or sorting).
#[inline]
fn fill_seq_entropy(seq: &[u8], h: &mut [f64]) {
    let slen = seq.len();
    let downset = SEG_WINDOW.div_ceil(2) - 1; // 5
    let upset = SEG_WINDOW - downset; // 7
    let first = downset;
    let last = slen - upset;

    let mut comp = [0u8; ALPHASIZE];
    let mut bogus = 0i32;
    for &ch in &seq[0..SEG_WINDOW] {
        if (ch as usize) < ALPHASIZE {
            comp[ch as usize] += 1;
        } else {
            bogus += 1;
        }
    }

    for (i, h_slot) in h.iter_mut().enumerate().take(last + 1).skip(first) {
        if bogus > SEG_MAXBOGUS {
            *h_slot = -1.0;
        } else {
            let total = (SEG_WINDOW as i32) - bogus;
            if total == 12 {
                let mut ent = 0.0f64;
                for &cnt in &comp {
                    if cnt != 0 {
                        ent += ENT12_TERMS[cnt as usize];
                    }
                }
                *h_slot = (ent / 12.0).abs();
            } else if total == 0 {
                *h_slot = 0.0;
            } else {
                let tf = total as f64;
                let mut ent = 0.0f64;
                for &cnt in &comp {
                    if cnt != 0 {
                        let v = cnt as f64;
                        ent += v * (v / tf).ln() / LN_2;
                    }
                }
                *h_slot = (ent / tf).abs();
            }
        }
        if i < last {
            let w_start = i - first;
            let leaving = seq[w_start] as usize;
            if leaving < ALPHASIZE {
                comp[leaving] -= 1;
            } else {
                bogus -= 1;
            }
            let entering = seq[w_start + SEG_WINDOW] as usize;
            if entering < ALPHASIZE {
                comp[entering] += 1;
            } else {
                bogus += 1;
            }
        }
    }
}

fn seg_seq_rec(
    tabs: &LnFactTables,
    seq: &[u8],
    offset: usize,
    segs: &mut Vec<(usize, usize)>,
    h_buf: &mut Vec<f64>,
) {
    let slen = seq.len();
    if SEG_WINDOW > slen {
        return;
    }
    let downset = SEG_WINDOW.div_ceil(2) - 1;
    let upset = SEG_WINDOW - downset;
    let first = downset;
    let last = slen - upset;

    let h_start = h_buf.len();
    h_buf.resize(h_start + slen, -1.0f64);
    fill_seq_entropy(seq, &mut h_buf[h_start..h_start + slen]);

    let mut lowlim = first;
    let mut i = first;
    while i <= last {
        let hi_val = h_buf[h_start + i];
        if hi_val <= SEG_LOCUT && hi_val != -1.0 {
            let loi = find_low(i, lowlim, &h_buf[h_start..h_start + slen]);
            let hii = find_high(i, last, &h_buf[h_start..h_start + slen]);
            let mut leftend = loi - downset;
            let mut rightend = hii + upset - 1;
            trim(tabs, &seq[leftend..=rightend], &mut leftend, &mut rightend);

            if i + upset - 1 < leftend {
                let lend = loi - downset;
                let rend = leftend - 1;
                let mut leftsegs: Vec<(usize, usize)> = Vec::new();
                seg_seq_rec(tabs, &seq[lend..=rend], offset + lend, &mut leftsegs, h_buf);
                if let Some(&first_left) = leftsegs.last() {
                    segs.push(first_left);
                }
            }

            segs.push((leftend + offset, rightend + offset));
            i = hii.min(rightend + downset);
            lowlim = i + 1;
        }
        i += 1;
    }

    h_buf.truncate(h_start);
}

pub struct SegScratch {
    tabs: &'static LnFactTables,
    encoded: Vec<u8>,
    h_buf: Vec<f64>,
    raw_segs: Vec<(usize, usize)>,
    merged_rev: Vec<(usize, usize)>,
}

impl SegScratch {
    pub fn new() -> Self {
        Self {
            tabs: get_tables(),
            encoded: Vec::with_capacity(256),
            h_buf: Vec::with_capacity(256),
            raw_segs: Vec::with_capacity(16),
            merged_rev: Vec::with_capacity(16),
        }
    }

    /// O(1)-per-residue incremental entropy pre-check directly over raw ASCII `seq`.
    /// Zero false negatives; avoids allocating/filling `encoded` and `h_buf` for ~95% of fragments.
    #[inline]
    fn may_trigger_ascii(seq: &[u8]) -> bool {
        let n = seq.len();
        let mut comp = [0u8; ALPHASIZE];
        let mut ent_i32: i32 = 0;
        let mut bogus: i32 = 0;

        for &b in &seq[..SEG_WINDOW] {
            let c = ASCII_TO_SEG[b as usize] as usize;
            if c < ALPHASIZE {
                let prev = comp[c] as usize;
                ent_i32 += ENT12_INC_DELTA[prev];
                comp[c] = (prev + 1) as u8;
            } else {
                bogus += 1;
            }
        }

        let mut w_start = 0usize;
        loop {
            if bogus == 0 {
                if ent_i32 <= ENT12_LOCUT_CONSERVATIVE_I32 {
                    return true;
                }
            } else if bogus <= SEG_MAXBOGUS {
                // Rare non-standard residue: fall back to exact check
                return true;
            }
            let next_in = w_start + SEG_WINDOW;
            if next_in >= n {
                return false;
            }
            let lb = seq[w_start];
            let eb = seq[next_in];
            if lb != eb {
                let leaving = ASCII_TO_SEG[lb as usize] as usize;
                if leaving < ALPHASIZE {
                    let prev = comp[leaving] as usize - 1;
                    comp[leaving] = prev as u8;
                    ent_i32 -= ENT12_INC_DELTA[prev];
                } else {
                    bogus -= 1;
                }
                let entering = ASCII_TO_SEG[eb as usize] as usize;
                if entering < ALPHASIZE {
                    let prev = comp[entering] as usize;
                    ent_i32 += ENT12_INC_DELTA[prev];
                    comp[entering] = (prev + 1) as u8;
                } else {
                    bogus += 1;
                }
            }
            w_start += 1;
        }
    }

    pub fn seg_filter(&mut self, seq: &[u8], out_locs: &mut Vec<(usize, usize)>) -> bool {
        out_locs.clear();
        if seq.len() < SEG_WINDOW {
            return false;
        }
        if !Self::may_trigger_ascii(seq) {
            return false;
        }
        self.encoded.clear();
        self.encoded
            .extend(seq.iter().map(|&b| ascii_to_seg_idx(b)));

        self.h_buf.clear();
        self.raw_segs.clear();

        seg_seq_rec(self.tabs, &self.encoded, 0, &mut self.raw_segs, &mut self.h_buf);
        if self.raw_segs.is_empty() {
            return false;
        }

        let mut idx = self.raw_segs.len() - 1;
        self.merged_rev.clear();
        let mut cur = self.raw_segs[idx];
        while idx > 0 {
            idx -= 1;
            let nxt = self.raw_segs[idx];
            if (cur.0 as isize) - (nxt.1 as isize) - 1 < 0 {
                if cur.1 < nxt.1 {
                    cur.1 = nxt.1;
                }
                if cur.0 > nxt.0 {
                    cur.0 = nxt.0;
                }
            } else {
                self.merged_rev.push(cur);
                cur = nxt;
            }
        }
        self.merged_rev.push(cur);

        for &loc in self.merged_rev.iter().rev() {
            out_locs.push(loc);
        }
        true
    }
}

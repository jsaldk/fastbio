use crate::kmer::{base_to_num0, is_defined_base};
use crate::simd::{self, BbdukOverlapParams};

const IS_DEFINED_LUT: [bool; 256] = {
    let mut t = [false; 256];
    t[b'A' as usize] = true;
    t[b'C' as usize] = true;
    t[b'G' as usize] = true;
    t[b'T' as usize] = true;
    t[b'U' as usize] = true;
    t[b'a' as usize] = true;
    t[b'c' as usize] = true;
    t[b'g' as usize] = true;
    t[b't' as usize] = true;
    t[b'u' as usize] = true;
    t
};

pub struct QualityTables {
    pub prob_error: [f32; 128],
    pub sum_095: Vec<f32>,
}

impl QualityTables {
    pub fn new() -> Self {
        let mut prob_error = [0.0f32; 128];
        for (i, slot) in prob_error.iter_mut().enumerate() {
            *slot = 10.0f64.powf(-0.1 * (i as f64)) as f32;
        }
        prob_error[0] = 0.75f32;
        prob_error[1] = 0.7f32;

        let mut sum_095 = vec![0.0f32; 2048];
        let mut acc = 0.0f32;
        for slot in sum_095.iter_mut().skip(1) {
            acc += 0.95f32;
            *slot = acc;
        }

        Self {
            prob_error,
            sum_095,
        }
    }
}

#[inline]
pub fn phred_to_prob_error(q: f64) -> f64 {
    if q <= 0.0 {
        0.75
    } else if q <= 1.0 {
        0.75 - q * 0.05
    } else {
        0.7f64.min(10.0f64.powf(-0.1 * q))
    }
}

#[inline]
pub fn prob_error_to_phred_double(prob: f64) -> f64 {
    if prob >= 1.0 {
        0.0
    } else if prob <= 0.000001 {
        60.0
    } else {
        -10.0 * prob.log10()
    }
}

pub fn compute_fast_min_q(prob_error: &[f32; 128], avg_error_rate: f32) -> u8 {
    for (q, &pe) in prob_error.iter().enumerate().skip(1) {
        if pe < avg_error_rate {
            return q as u8;
        }
    }
    0
}

/// Zero-allocation mutable view over a read's id, bases, and optional qualities inside a chunk buffer.
pub struct ReadView<'a> {
    pub id: &'a [u8],
    pub bases: &'a mut [u8],
    pub quals: Option<&'a mut [u8]>,
    pub start: usize,
    pub end: usize,
    pub discarded: bool,
}

impl<'a> ReadView<'a> {
    #[inline(always)]
    pub fn new(id: &'a [u8], bases: &'a mut [u8], quals: Option<&'a mut [u8]>) -> Self {
        let end = bases.len();
        Self {
            id,
            bases,
            quals,
            start: 0,
            end,
            discarded: false,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline(always)]
    pub fn bases(&self) -> &[u8] {
        &self.bases[self.start..self.end]
    }

    #[inline(always)]
    pub fn bases_mut(&mut self) -> &mut [u8] {
        &mut self.bases[self.start..self.end]
    }

    #[inline(always)]
    pub fn quals(&self) -> Option<&[u8]> {
        self.quals.as_deref().map(|q| &q[self.start..self.end])
    }

    #[inline]
    pub fn trim_by_amount(&mut self, mut left: usize, mut right: usize, min_result: usize) -> usize {
        let len = self.len();
        if len < 1 {
            return 0;
        }
        let min_res = min_result.min(len);
        if left + right + min_res > len {
            right = (len - min_res).max(1);
            left = 0;
        }
        let total = left + right;
        if total > 0 {
            self.start += left;
            self.end -= right;
        }
        total
    }

    #[inline]
    pub fn trim_to_position(&mut self, left_loc: isize, right_loc: isize, min_result: usize) -> usize {
        let len = self.len() as isize;
        let l = left_loc.max(0) as usize;
        let r = (len - right_loc - 1).max(0) as usize;
        self.trim_by_amount(l, r, min_result)
    }

    pub fn expected_errors(&self, count_undefined: bool, max_bases: usize, tables: &QualityTables) -> f32 {
        let Some(quals) = self.quals() else {
            return 0.0;
        };
        let bases = self.bases();
        let limit = if max_bases == 0 {
            quals.len()
        } else {
            max_bases.min(quals.len())
        };
        let mut sum = 0.0f32;
        if count_undefined {
            for i in 0..limit {
                let d = IS_DEFINED_LUT[bases[i] as usize];
                let q = if d { quals[i] } else { 0 };
                sum += tables.prob_error[(q as usize) & 127];
            }
        } else {
            for i in 0..limit {
                if IS_DEFINED_LUT[bases[i] as usize] {
                    sum += tables.prob_error[(quals[i] as usize) & 127];
                }
            }
        }
        sum
    }

    pub fn avg_quality(&self, count_undefined: bool, max_bases: usize, tables: &QualityTables) -> f64 {
        let Some(quals) = self.quals() else {
            return 40.0;
        };
        if quals.is_empty() {
            return 0.0;
        }
        let e = self.expected_errors(count_undefined, max_bases, tables);
        let div = if max_bases == 0 {
            quals.len()
        } else {
            max_bases.min(quals.len())
        };
        let p = e / (div as f32);
        prob_error_to_phred_double(p as f64)
    }

    pub fn gc(&self) -> f32 {
        let bases = self.bases();
        if bases.is_empty() {
            return -1.0;
        }
        let mut gc = 0usize;
        let mut at = 0usize;
        for &b in bases {
            match b {
                b'G' | b'C' | b'g' | b'c' => gc += 1,
                b'A' | b'T' | b'U' | b'a' | b't' | b'u' => at += 1,
                _ => {}
            }
        }
        let denom = gc + at;
        if denom == 0 {
            0.0
        } else {
            (gc as f32) / (denom as f32)
        }
    }

    pub fn has_min_consecutive_bases(&self, min_cb: usize) -> bool {
        let mut run = 0usize;
        for &b in self.bases() {
            if is_defined_base(b) {
                run += 1;
                if run >= min_cb {
                    return true;
                }
            } else {
                run = 0;
            }
        }
        false
    }

    pub fn count_left(&self, target: u8) -> usize {
        self.bases().iter().take_while(|&&b| b == target).count()
    }

    pub fn count_right(&self, target: u8) -> usize {
        self.bases().iter().rev().take_while(|&&b| b == target).count()
    }
}

pub fn test_right_window(bases: &[u8], quals: Option<&[u8]>, trimq: u8, window: usize) -> usize {
    if bases.is_empty() {
        return 0;
    }
    let Some(q) = quals else {
        return 0;
    };
    if q.len() < window {
        return 0;
    }
    let thresh = ((window as i32) * (trimq as i32)).max(1);
    let mut sum: i32 = 0;
    for i in 0..q.len() {
        let j = (i as isize) - (window as isize);
        sum += q[i] as i32;
        if j >= -1 {
            if j >= 0 {
                sum -= q[j as usize] as i32;
            }
            if sum < thresh {
                return (q.len() as isize - j - 1) as usize;
            }
        }
    }
    0
}

pub fn test_left_n(bases: &[u8]) -> usize {
    let mut good = 0usize;
    let mut last_bad: isize = -1;
    for (i, &b) in bases.iter().enumerate() {
        if good >= 2 {
            break;
        }
        if b != b'N' {
            good += 1;
        } else {
            good = 0;
            last_bad = i as isize;
        }
    }
    (last_bad + 1) as usize
}

pub fn test_right_n(bases: &[u8]) -> usize {
    let mut good = 0usize;
    let mut last_bad = bases.len();
    for i in (0..bases.len()).rev() {
        if good >= 2 {
            break;
        }
        if bases[i] != b'N' {
            good += 1;
        } else {
            good = 0;
            last_bad = i;
        }
    }
    bases.len() - last_bad
}

pub fn trim_poly_a(r: &mut ReadView<'_>, min_poly: usize) -> usize {
    if r.len() < min_poly {
        return 0;
    }
    let mut left = r.count_left(b'A').max(r.count_left(b'T'));
    let mut right = r.count_right(b'A').max(r.count_right(b'T'));
    if left < min_poly {
        left = 0;
    }
    if right < min_poly {
        right = 0;
    }
    if left > 0 || right > 0 {
        r.trim_by_amount(left, right, 1)
    } else {
        0
    }
}

pub fn trim_poly_char(r: &mut ReadView<'_>, min_left: usize, min_right: usize, c: u8) -> usize {
    let mut left = if min_left > 0 { r.count_left(c) } else { 0 };
    let mut right = if min_right > 0 { r.count_right(c) } else { 0 };
    if left < min_left {
        left = 0;
    }
    if right < min_right {
        right = 0;
    }
    if left > 0 || right > 0 {
        r.trim_by_amount(left, right, 1)
    } else {
        0
    }
}

pub struct OverlapParams {
    pub c_params: BbdukOverlapParams,
    pub mee_filter: f32,
}

impl OverlapParams {
    pub fn new(strict: bool, min_overlap0: usize, min_overlap: usize, min_insert0: usize, min_insert: usize) -> Self {
        if strict {
            Self {
                c_params: BbdukOverlapParams {
                    min_overlap0: min_overlap0 as u32,
                    min_overlap: min_overlap as u32,
                    min_insert0: min_insert0 as u32,
                    min_insert: min_insert as u32,
                    max_ratio: 0.05f32,
                    min_second_ratio: 0.12f32,
                    margin: 9.0f32,
                    offset: 0.5f32,
                },
                mee_filter: 15.0f32,
            }
        } else {
            Self {
                c_params: BbdukOverlapParams {
                    min_overlap0: min_overlap0 as u32,
                    min_overlap: min_overlap as u32,
                    min_insert0: min_insert0 as u32,
                    min_insert: min_insert as u32,
                    max_ratio: 0.10f32,
                    min_second_ratio: 0.12f32,
                    margin: 5.0f32,
                    offset: 0.4f32,
                },
                mee_filter: 999_999_999.0f32,
            }
        }
    }
}

#[inline]
pub fn mate_by_overlap_ratio(
    a: &[u8],
    b_rc: &[u8],
    params: &OverlapParams,
    tables: &QualityTables,
) -> Option<usize> {
    simd::mate_by_overlap_ratio(a, b_rc, &params.c_params, &tables.sum_095)
}

pub struct EntropyTracker {
    k: usize,
    window_bases: usize,
    mask: usize,
    entropy_table: Vec<f64>,
    entropy_mult: f64,
    cutoff: f32,
    counts: Vec<u16>,
    ring: Vec<u8>,
}

impl EntropyTracker {
    pub fn new(k: usize, window_bases: usize, cutoff: f32) -> Self {
        let k = k.clamp(1, 10);
        let window_bases = window_bases.max(k + 1);
        let window_kmers = window_bases - k + 1;
        let kmer_space = 1usize << (2 * k);
        let mask = kmer_space - 1;
        let mut entropy_table = vec![0.0f64; window_kmers + 2];
        let mult = 1.0f64 / (window_kmers as f64);
        for (i, slot) in entropy_table.iter_mut().enumerate().skip(1) {
            let pk = (i as f64) * mult;
            *slot = pk * pk.ln();
        }
        let entropy_mult = -1.0f64 / (window_kmers as f64).ln();
        Self {
            k,
            window_bases,
            mask,
            entropy_table,
            entropy_mult,
            cutoff,
            counts: vec![0u16; kmer_space],
            ring: vec![0u8; window_bases],
        }
    }

    pub fn passes(&mut self, bases: &[u8]) -> bool {
        self.average_entropy(bases) >= self.cutoff
    }

    pub fn average_entropy(&mut self, bases: &[u8]) -> f32 {
        if bases.is_empty() {
            return 0.0;
        }
        self.counts.fill(0);
        let mut kmer = 0usize;
        let mut kmer2 = 0usize;
        let mut len = 0usize;
        let mut pos = 0usize;
        let mut pos2: isize = -(self.window_bases as isize) + (self.k as isize) - 1;
        let mut current_esum = 0.0f64;

        let mut sum = 0.0f64;
        let mut divisor = 0usize;

        let lim = bases.len().min(self.window_bases);
        for (idx, &b) in bases.iter().enumerate() {
            let old_base = self.ring[pos];
            len += 1;
            self.ring[pos] = b;
            let n = base_to_num0(b) as usize;
            kmer = ((kmer << 2) | n) & self.mask;
            if len >= self.k {
                let old_c = self.counts[kmer] as usize;
                let new_c = old_c + 1;
                self.counts[kmer] = new_c as u16;
                current_esum += self.entropy_table[new_c] - self.entropy_table[old_c];
            }
            if pos2 >= 0 {
                let b2 = if self.k > 1 {
                    self.ring[pos2 as usize]
                } else {
                    old_base
                };
                let n2 = base_to_num0(b2) as usize;
                kmer2 = ((kmer2 << 2) | n2) & self.mask;
                if len > self.window_bases {
                    let old_c = self.counts[kmer2] as usize;
                    let new_c = old_c - 1;
                    self.counts[kmer2] = new_c as u16;
                    current_esum += self.entropy_table[new_c] - self.entropy_table[old_c];
                }
            }
            pos += 1;
            pos2 += 1;
            if pos >= self.window_bases {
                pos = 0;
            }
            if pos2 >= (self.window_bases as isize) {
                pos2 = 0;
            }

            if idx + 1 >= lim {
                let e = (current_esum * self.entropy_mult) as f32;
                sum += if e > 0.0 { e as f64 } else { 0.0 };
                divisor += 1;
            }
        }
        (sum / (divisor.max(1) as f64)) as f32
    }
}

//! Clustal W style k-tuple ("fast pairwise") distances, as used by Clustal Omega 1.2.4
//! (`ktuple_pair.c`). Ported operation-for-operation so that distances, tie handling in the
//! diagonal quicksort and the partial-alignment cut-off are identical.

pub const END_MARK: i8 = -3;
pub static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SCAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const GAP_POS2: i8 = 31;
const AMINO_ACID_CODES: &[u8] = b"ABCDEFGHIKLMNPQRSTUVWXYZ-";
const NUCLEIC_ACID_CODES: &[u8] = b"ACGTUN-";

#[derive(Clone, Copy, Debug)]
pub struct KtupleParam {
    pub ktup: i32,
    pub wind_gap: i32,
    pub signif: i32,
    pub window: i32,
    pub max_res_code: i32,
}

pub const PROTEIN_PARAM: KtupleParam = KtupleParam {
    ktup: 1,
    wind_gap: 3,
    signif: 5,
    window: 5,
    max_res_code: 23,
};
pub const DNA_PARAM: KtupleParam = KtupleParam {
    ktup: 2,
    wind_gap: 5,
    signif: 4,
    window: 4,
    max_res_code: 5,
};

#[inline]
pub fn is_gap(c: u8) -> bool {
    c == b' ' || c == b'.' || c == b'_' || c == b'-' || c == b'~'
}

/// Encoded sequence plus its k-tuple linked lists (make_ptrs output), all 1-based.
pub struct KSeq {
    pub len: i32,
    pub code: Vec<i8>,  // [0]=unused, [1..=len], [len+1]=END_MARK
    pub tptr: Vec<i32>, // previous occurrence of the same k-tuple
    pub pl: Vec<i32>,   // last occurrence of k-tuple code (1-based code)
    /// CSR of positions by k-tuple code (ascending positions); used for fast diagonal counts.
    pub occ_start: Vec<u32>,
    pub occ_pos: Vec<u32>,
}

fn res_index(t: &[u8], c: u8) -> i8 {
    match t.iter().position(|&x| x == c) {
        Some(i) => i as i8,
        None => -1,
    }
}

impl KSeq {
    pub fn new(seq: &[u8], dna: bool, p: &KtupleParam) -> KSeq {
        let l = seq.len();
        let codes = if dna {
            NUCLEIC_ACID_CODES
        } else {
            AMINO_ACID_CODES
        };
        // padded so 16-byte SIMD loads starting at any position 1..=l stay in bounds
        let mut code = vec![END_MARK; l + 2 + 16];
        code[0] = 0;
        for i in 0..l {
            let res = seq[i].to_ascii_uppercase();
            code[i + 1] = if is_gap(res) {
                GAP_POS2
            } else {
                res_index(codes, res)
            };
        }
        let limit = (p.max_res_code + 1).pow(p.ktup as u32) as usize;
        let mut a = [0i32; 10];
        for i in 1..=p.ktup as usize {
            a[i] = (p.max_res_code + 1).pow((i - 1) as u32);
        }
        let mut pl = vec![0i32; limit + 1];
        let mut tptr = vec![0i32; l + 1];
        let ktup = p.ktup as usize;
        let mut kcodes = vec![0i32; l + 1];
        if l + 1 >= ktup {
            for i in 1..=(l + 1 - ktup) {
                let mut c = 0i32;
                let mut flag = false;
                for j in 1..=ktup {
                    let r = code[i + j - 1] as i32;
                    if r < 0 || r > p.max_res_code {
                        flag = true;
                        break;
                    }
                    c += r * a[j];
                }
                if flag {
                    continue;
                }
                c += 1;
                kcodes[i] = c;
                if pl[c as usize] != 0 {
                    tptr[i] = pl[c as usize];
                }
                pl[c as usize] = i as i32;
            }
        }
        // CSR by code
        let mut cnt = vec![0u32; limit + 2];
        for i in 1..=l {
            if kcodes[i] > 0 {
                cnt[kcodes[i] as usize + 1] += 1;
            }
        }
        for c in 1..cnt.len() {
            cnt[c] += cnt[c - 1];
        }
        let occ_start = cnt.clone();
        let mut fill = cnt;
        let mut occ_pos = vec![0u32; occ_start[limit + 1] as usize];
        for i in 1..=l {
            let c = kcodes[i];
            if c > 0 {
                occ_pos[fill[c as usize] as usize] = i as u32;
                fill[c as usize] += 1;
            }
        }
        KSeq {
            len: l as i32,
            code,
            tptr,
            pl,
            occ_start,
            occ_pos,
        }
    }
}

/// Per-thread scratch for pair_align.
pub struct KWork {
    fen: Vec<i64>,
    ranges: Vec<(i32, i32)>,
    pend: Vec<(i32, i64)>,
    displ: Vec<i32>,
    diag_index: Vec<i32>,
    slopes: Vec<u8>,
    accum: [Vec<i32>; 5],
}

impl KWork {
    pub fn new() -> KWork {
        KWork {
            fen: Vec::new(),
            ranges: Vec::new(),
            pend: Vec::new(),
            displ: Vec::new(),
            diag_index: Vec::new(),
            slopes: Vec::new(),
            accum: Default::default(),
        }
    }
    fn ensure(&mut self, tl1: usize, max_aln_length: usize) {
        if self.displ.len() < tl1 + 1 {
            self.displ.resize(tl1 + 1, 0);
            self.diag_index.resize(tl1 + 1, 0);
            self.slopes.resize(tl1 + 1, 0);
        }
        let need = 2 * max_aln_length + 1;
        for a in self.accum.iter_mut() {
            if a.len() < need {
                a.resize(need, 0);
            }
        }
    }
}

fn des_quick_sort(array1: &mut [i32], array2: &mut [i32], array_size: i32) {
    let mut lst = [0i32; 50];
    let mut ust = [0i32; 50];
    lst[1] = 1;
    ust[1] = array_size - 1;
    let mut p: usize = 1;
    while p > 0 {
        if lst[p] >= ust[p] {
            p -= 1;
        } else {
            let mut i = lst[p] - 1;
            let mut j = ust[p];
            let pivlin = array1[j as usize];
            while i < j {
                i += 1;
                while array1[i as usize] < pivlin {
                    i += 1;
                }
                j -= 1;
                while j > i {
                    if array1[j as usize] <= pivlin {
                        break;
                    }
                    j -= 1;
                }
                if i < j {
                    array1.swap(i as usize, j as usize);
                    array2.swap(i as usize, j as usize);
                }
            }
            j = ust[p];
            array1.swap(i as usize, j as usize);
            array2.swap(i as usize, j as usize);
            if i - lst[p] < ust[p] - i {
                lst[p + 1] = lst[p];
                ust[p + 1] = i - 1;
                lst[p] = i + 1;
            } else {
                lst[p + 1] = i + 1;
                ust[p + 1] = ust[p];
                ust[p] = i - 1;
            }
            p += 1;
        }
    }
}

/// des_quick_sort restricted to the sub-ranges that can still move elements into positions
/// [t0, t1]: partitions only permute within their range, so dropping ranges disjoint from the
/// target leaves positions t0..=t1 exactly as the full sort would.
fn des_quick_select(array1: &mut [i32], array2: &mut [i32], array_size: i32, t0: i32, t1: i32) {
    let mut lst = [0i32; 64];
    let mut ust = [0i32; 64];
    lst[1] = 1;
    ust[1] = array_size - 1;
    let mut p: usize = 1;
    let keep = |a: i32, b: i32| a < b && a <= t1 && b >= t0;
    while p > 0 {
        if !keep(lst[p], ust[p]) {
            p -= 1;
        } else {
            let mut i = lst[p] - 1;
            let mut j = ust[p];
            let pivlin = array1[j as usize];
            while i < j {
                i += 1;
                while array1[i as usize] < pivlin {
                    i += 1;
                }
                j -= 1;
                while j > i {
                    if array1[j as usize] <= pivlin {
                        break;
                    }
                    j -= 1;
                }
                if i < j {
                    array1.swap(i as usize, j as usize);
                    array2.swap(i as usize, j as usize);
                }
            }
            j = ust[p];
            array1.swap(i as usize, j as usize);
            array2.swap(i as usize, j as usize);
            if i - lst[p] < ust[p] - i {
                lst[p + 1] = lst[p];
                ust[p + 1] = i - 1;
                lst[p] = i + 1;
            } else {
                lst[p + 1] = i + 1;
                ust[p + 1] = ust[p];
                ust[p] = i - 1;
            }
            p += 1;
        }
    }
}

#[inline]
fn frag_rel_pos(a1: i32, b1: i32, a2: i32, b2: i32, ktup: i32) -> bool {
    if a1 - b1 == a2 - b2 {
        a2 < a1
    } else {
        a2 + ktup - 1 < a1 && b2 + ktup - 1 < b1
    }
}

/// Diagonal counting + significant-diagonal selection. Returns the significant diagonals as
/// disjoint ascending inclusive ranges (the reference's `slopes[] == 1` set); leaves displ zeroed.
fn slope_ranges(
    s1: &KSeq,
    s2: &KSeq,
    p: &KtupleParam,
    tl1: usize,
    displ: &mut [i32],
    diag_index: &mut [i32],
    out: &mut Vec<(i32, i32)>,
) {
    let l2 = s2.len;
    for i in 1..=tl1 {
        displ[i] = 0;
        diag_index[i] = i as i32;
    }
    let tk1 = crate::pacc::now();
    let nc = s1.occ_start.len() - 1;
    for c in 1..nc {
        let (a0, a1) = (s1.occ_start[c] as usize, s1.occ_start[c + 1] as usize);
        if a0 == a1 {
            continue;
        }
        let (b0, b1) = (s2.occ_start[c] as usize, s2.occ_start[c + 1] as usize);
        if b0 == b1 {
            continue;
        }
        for &vn1 in &s1.occ_pos[a0..a1] {
            let base = vn1 as i32 + l2;
            for &vn2 in &s2.occ_pos[b0..b1] {
                displ[(base - vn2 as i32) as usize] += 1;
            }
        }
    }
    crate::pacc::add(&crate::pacc::K1, tk1);
    let tk2 = crate::pacc::now();
    let mut j = tl1 as i32 - p.signif + 1;
    if j < 1 {
        j = 1;
    }
    // only positions j..=tl1 are read; position tl1 is never touched by the sort
    des_quick_select(displ, diag_index, tl1 as i32, j, tl1 as i32 - 1);
    let mut wins: [(i32, i32); 16] = [(0, 0); 16];
    let mut nw = 0;
    let mut overflow: Option<Vec<(i32, i32)>> = None;
    let mut i = tl1 as i32;
    while i >= j {
        if displ[i as usize] > 0 {
            let pos = diag_index[i as usize];
            let l = if 1 > pos - p.window {
                1
            } else {
                pos - p.window
            };
            let m = if (tl1 as i32) < pos + p.window {
                tl1 as i32
            } else {
                pos + p.window
            };
            if let Some(ref mut v) = overflow {
                v.push((l, m));
            } else if nw < wins.len() {
                wins[nw] = (l, m);
                nw += 1;
            } else {
                let mut v = Vec::with_capacity(nw + 8);
                v.extend_from_slice(&wins[..nw]);
                v.push((l, m));
                overflow = Some(v);
            }
        }
        i -= 1;
    }
    let slice: &mut [(i32, i32)] = match overflow {
        Some(ref mut v) => v.as_mut_slice(),
        None => &mut wins[..nw],
    };
    slice.sort_unstable();
    out.clear();
    for &(l, m) in slice.iter() {
        match out.last_mut() {
            Some(last) if l <= last.1 + 1 => {
                if m > last.1 {
                    last.1 = m;
                }
            }
            _ => out.push((l, m)),
        }
    }
    displ[1..=tl1].fill(0);
    crate::pacc::add(&crate::pacc::K2, tk2);
}

/// Bitmask of positions t in 0..16 with code[start + t] == r.
#[inline(always)]
fn match_bits(code: &[i8], start: usize, r: i8) -> u32 {
    let w = &code[start..start + 16];
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let v = _mm_loadu_si128(w.as_ptr() as *const __m128i);
        _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8(r))) as u32
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut b = 0u32;
        for t in 0..16 {
            if w[t] == r {
                b |= 1 << t;
            }
        }
        b
    }
}

/// k-tuple distance (100 - score%)/100 for seq1 (row) vs seq2 (column); same result as
/// `ktuple_dist_ref`. For ktup == 1 the reference walks a score-sorted fragment list to find the
/// first fragment f with i_f < i and j_f < j (ties: newest first). That is a prefix-max query on
/// j over fragments from earlier rows, answered here with a Fenwick tree of packed (score, id).
pub fn ktuple_dist(
    s1: &KSeq,
    s2: &KSeq,
    p: &KtupleParam,
    max_aln_length: usize,
    w: &mut KWork,
) -> f64 {
    if p.ktup != 1 {
        return ktuple_dist_ref(s1, s2, p, max_aln_length, w);
    }
    let l1 = s1.len;
    let l2 = s2.len;
    let tl1 = (l1 + l2 - 1) as usize;
    w.ensure(tl1.max(1), max_aln_length);
    if w.fen.len() < l2 as usize + 1 {
        w.fen.resize(l2 as usize + 1, 0);
    }
    let KWork {
        fen,
        pend,
        ranges,
        displ,
        diag_index,
        accum,
        ..
    } = w;
    slope_ranges(s1, s2, p, tl1, displ, diag_index, ranges);
    let ranges = &ranges[..];
    if crate::profile_enabled() {
        PAIRS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ROWS.fetch_add(l1 as u64, std::sync::atomic::Ordering::Relaxed);
        SCAN.fetch_add(
            l1 as u64 * ranges.iter().map(|r| (r.1 - r.0 + 1) as u64).sum::<u64>(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    let tk3 = crate::pacc::now();
    let fen = &mut fen[..l2 as usize + 1];
    fen.fill(0);
    pend.clear();
    let [acc_fs, acc_i, acc_j, _, _] = accum;
    let wind_gap = p.wind_gap;
    let lim_frag = 2 * max_aln_length as i32;
    let mut curr_frag: i32 = 0;
    let mut max_fs: i32 = 0;
    'outer: for i in 1..=l1 {
        // fragments created in row i-1 become visible (row strictly smaller than i)
        for &(j, key) in pend.iter() {
            let mut x = j as usize;
            while x <= l2 as usize {
                if fen[x] < key {
                    fen[x] = key;
                }
                x += x & x.wrapping_neg();
            }
        }
        pend.clear();
        let r = s1.code[i as usize] as i32;
        if r < 0 || r > p.max_res_code {
            continue;
        }
        let r8 = r as i8;
        // significant diagonals in ascending order <=> vn2 descending (reference tptr order)
        for &(dlo, dhi) in ranges {
            let vhi = (i + l2 - dlo).min(l2);
            let vlo = (i + l2 - dhi).max(1);
            let mut top = vhi;
            while top >= vlo {
                let cs = (top - 15).max(vlo);
                // bit t of `bits` <=> s2.code[cs + t] == r, for cs + t <= top
                let mut bits =
                    match_bits(&s2.code, cs as usize, r8) & (((1u32 << (top - cs + 1)) - 1) as u32);
                while bits != 0 {
                    let t = 31 - bits.leading_zeros();
                    bits &= !(1u32 << t);
                    let vn2 = cs + t as i32;
                    let osptr = (i - vn2 + l2) as usize;
                    // prefix max over columns < vn2
                    let mut best: i64 = 0;
                    let mut x = (vn2 - 1) as usize;
                    while x > 0 {
                        if fen[x] > best {
                            best = fen[x];
                        }
                        x &= x - 1;
                    }
                    let fs = if best == 0 {
                        1
                    } else {
                        let nx = (best & 0xffff_ffff) as usize;
                        let (fsn, tv1, tv2) = (acc_fs[nx], acc_i[nx], acc_j[nx]);
                        if i - vn2 == tv1 - tv2 {
                            // same diagonal, ktup == 1: i > tv1 always holds
                            fsn + 1
                        } else {
                            let d = displ[osptr];
                            let subt1 = if d == 0 {
                                1
                            } else {
                                let du = d as usize;
                                if i > acc_i[du] {
                                    acc_fs[du] + 1
                                } else {
                                    acc_fs[du] + (i - acc_i[du])
                                }
                            };
                            let subt2 = fsn - wind_gap + 1;
                            if subt2 > subt1 {
                                subt2
                            } else {
                                subt1
                            }
                        }
                    };
                    curr_frag += 1;
                    if curr_frag >= lim_frag {
                        break 'outer;
                    }
                    displ[osptr] = curr_frag;
                    let cf = curr_frag as usize;
                    acc_fs[cf] = fs;
                    acc_i[cf] = i;
                    acc_j[cf] = vn2;
                    if fs > max_fs {
                        max_fs = fs;
                    }
                    pend.push((vn2, ((fs as i64) << 32) | cf as i64));
                }
                top = cs - 1;
            }
        }
    }
    let calc_score = if max_fs == 0 {
        0.0
    } else {
        let dsr = if l1 < l2 { l1 } else { l2 };
        (max_fs as f64 / dsr as f64) * 100.0
    };
    crate::pacc::add(&crate::pacc::K3, tk3);
    (100.0 - calc_score) / 100.0
}

/// Reference port of pair_align (linked-list fragment chaining); kept as the test oracle.
pub fn ktuple_dist_ref(
    s1: &KSeq,
    s2: &KSeq,
    p: &KtupleParam,
    max_aln_length: usize,
    w: &mut KWork,
) -> f64 {
    let l1 = s1.len;
    let l2 = s2.len;
    let tl1 = (l1 + l2 - 1) as usize;
    w.ensure(tl1.max(1), max_aln_length);
    let KWork {
        displ,
        diag_index,
        slopes,
        accum,
        ..
    } = w;
    for i in 1..=tl1 {
        displ[i] = 0;
        slopes[i] = 0;
        diag_index[i] = i as i32;
    }
    let ktup = p.ktup;
    // increment diagonal score for each k-tuple match
    let nc = s1.occ_start.len() - 1;
    for c in 1..nc {
        let (a0, a1) = (s1.occ_start[c] as usize, s1.occ_start[c + 1] as usize);
        if a0 == a1 {
            continue;
        }
        let (b0, b1) = (s2.occ_start[c] as usize, s2.occ_start[c + 1] as usize);
        if b0 == b1 {
            continue;
        }
        for &vn1 in &s1.occ_pos[a0..a1] {
            let base = vn1 as i32 + l2;
            for &vn2 in &s2.occ_pos[b0..b1] {
                displ[(base - vn2 as i32) as usize] += 1;
            }
        }
    }
    des_quick_sort(displ, diag_index, tl1 as i32);
    let mut j = tl1 as i32 - p.signif + 1;
    if j < 1 {
        j = 1;
    }
    let mut i = tl1 as i32;
    while i >= j {
        if displ[i as usize] > 0 {
            let pos = diag_index[i as usize];
            let mut l = if 1 > pos - p.window {
                1
            } else {
                pos - p.window
            };
            let m = if (tl1 as i32) < pos + p.window {
                tl1 as i32
            } else {
                pos + p.window
            };
            while l <= m {
                slopes[l as usize] = 1;
                l += 1;
            }
        }
        i -= 1;
    }
    for i in 1..=tl1 {
        displ[i] = 0;
    }
    let mut curr_frag: i32 = 0;
    let mut maxsf: i32 = 0;
    let mut pot = [0i32; 8];
    for i in 1..=ktup as usize {
        pot[i] = (p.max_res_code + 1).pow((i - 1) as u32);
    }
    let lim_frag = 2 * max_aln_length as i32;
    'outer: for i in 1..=(l1 - ktup + 1) {
        let mut encrypt = 0i32;
        let mut flag = false;
        for jj in 1..=ktup {
            let r = s1.code[(i + jj - 1) as usize] as i32;
            if r < 0 || r > p.max_res_code {
                flag = true;
                break;
            }
            encrypt += r * pot[jj as usize];
        }
        if flag {
            continue;
        }
        encrypt += 1;
        let mut vn2 = s2.pl[encrypt as usize];
        loop {
            if vn2 == 0 {
                break;
            }
            let osptr = (i - vn2 + l2) as usize;
            if slopes[osptr] != 1 {
                vn2 = s2.tptr[vn2 as usize];
                continue;
            }
            let mut flen: i32 = 0;
            let mut fs: i32 = ktup;
            let mut next: i32 = maxsf;
            loop {
                if next == 0 {
                    curr_frag += 1;
                    if curr_frag >= lim_frag {
                        break 'outer;
                    }
                    displ[osptr] = curr_frag;
                    // put_frag
                    let cf = curr_frag as usize;
                    accum[0][cf] = fs;
                    accum[1][cf] = i;
                    accum[2][cf] = vn2;
                    accum[3][cf] = flen;
                    if maxsf == 0 {
                        maxsf = 1;
                        accum[4][cf] = 0;
                    } else if fs >= accum[0][maxsf as usize] {
                        accum[4][cf] = maxsf;
                        maxsf = curr_frag;
                    } else {
                        next = maxsf;
                        let mut end;
                        loop {
                            end = next;
                            next = accum[4][next as usize];
                            if fs >= accum[0][next as usize] {
                                break;
                            }
                        }
                        accum[4][cf] = next;
                        accum[4][end as usize] = curr_frag;
                    }
                } else {
                    let nx = next as usize;
                    let tv1 = accum[1][nx];
                    let tv2 = accum[2][nx];
                    if frag_rel_pos(i, vn2, tv1, tv2, ktup) {
                        if i - vn2 == accum[1][nx] - accum[2][nx] {
                            if i > accum[1][nx] + (ktup - 1) {
                                fs = accum[0][nx] + ktup;
                            } else {
                                let rmndr = i - accum[1][nx];
                                fs = accum[0][nx] + rmndr;
                            }
                            flen = next;
                            next = 0;
                            continue;
                        } else {
                            let subt1;
                            let d = displ[osptr];
                            if d == 0 {
                                subt1 = ktup;
                            } else {
                                let du = d as usize;
                                if i > accum[1][du] + (ktup - 1) {
                                    subt1 = accum[0][du] + ktup;
                                } else {
                                    let rmndr = i - accum[1][du];
                                    subt1 = accum[0][du] + rmndr;
                                }
                            }
                            let subt2 = accum[0][nx] - p.wind_gap + ktup;
                            if subt2 > subt1 {
                                flen = next;
                                fs = subt2;
                            } else {
                                flen = displ[osptr];
                                fs = subt1;
                            }
                            next = 0;
                            continue;
                        }
                    } else {
                        next = accum[4][nx];
                        continue;
                    }
                }
                break;
            }
            vn2 = s2.tptr[vn2 as usize];
        }
    }
    let calc_score = if maxsf == 0 {
        0.0
    } else {
        let c = accum[0][maxsf as usize] as f64;
        let dsr = if l1 < l2 { l1 } else { l2 };
        (c / dsr as f64) * 100.0
    };
    (100.0 - calc_score) / 100.0
}

/// max_aln_length as computed by KTuplePairDist for a set of sequence lengths.
pub fn max_aln_length(max_seq_len: usize, p: &KtupleParam) -> usize {
    let m = max_seq_len * 2;
    let lim = ((p.max_res_code + 1) as f64).powf(p.ktup as f64) + 1.0;
    if (m as f64) > lim {
        m
    } else {
        lim as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    fn random_seq(st: &mut u64, len: usize, alpha: &[u8]) -> Vec<u8> {
        (0..len)
            .map(|_| alpha[(lcg(st) as usize) % alpha.len()])
            .collect()
    }

    fn mutate(st: &mut u64, s: &[u8], rate: u64) -> Vec<u8> {
        let alpha = b"ACDEFGHIKLMNPQRSTVWY";
        let mut out = Vec::new();
        for &c in s {
            let r = lcg(st) % 100;
            if r < rate {
                out.push(alpha[(lcg(st) as usize) % 20]);
            } else if r < rate + rate / 2 {
                continue;
            } else {
                out.push(c);
                if r > 98 {
                    out.push(alpha[(lcg(st) as usize) % 20]);
                }
            }
        }
        if out.is_empty() {
            out.push(b'A');
        }
        out
    }

    #[test]
    fn fenwick_matches_reference() {
        let mut st = 12345u64;
        let p = PROTEIN_PARAM;
        let mut w1 = KWork::new();
        let mut w2 = KWork::new();
        let alphas: [&[u8]; 3] = [
            b"ACDEFGHIKLMNPQRSTVWY",
            b"AAAAAGGGLLS",
            b"ACDEFGHIKLMNPQRSTVWYXBZ",
        ];
        for case in 0..600 {
            let alpha = alphas[case % 3];
            let la = 1 + (lcg(&mut st) as usize % 400);
            let a = random_seq(&mut st, la, alpha);
            let rate = 1 + lcg(&mut st) % 60;
            let lb = 1 + lcg(&mut st) as usize % 400;
            let b = if case % 2 == 0 {
                mutate(&mut st, &a, rate)
            } else {
                random_seq(&mut st, lb, alpha)
            };
            let ka = KSeq::new(&a, false, &p);
            let kb = KSeq::new(&b, false, &p);
            // small max_aln_length occasionally to exercise the fragment-limit abort
            let mal = if case % 5 == 0 {
                30 + lcg(&mut st) as usize % 60
            } else {
                max_aln_length(la.max(b.len()), &p)
            };
            let x = ktuple_dist(&ka, &kb, &p, mal, &mut w1);
            let y = ktuple_dist_ref(&ka, &kb, &p, mal, &mut w2);
            assert_eq!(x.to_bits(), y.to_bits(), "case {case}: {x} vs {y}");
        }
    }
}

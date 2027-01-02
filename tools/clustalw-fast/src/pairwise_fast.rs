use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::params::{UserParams, MAX_AA};

const AA2DNA: [i32; 36] = [
    0, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 3, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
];

struct KtupIndex {
    codes: Vec<u32>, // 1..=n_ktups (0 = invalid)
    head: Vec<u32>,  // len = limit + 2; slice for code c is pos[head[c]..head[c+1]]
    pos: Vec<i32>,   // positions in strictly descending order (matches upstream pl/tptr)
    len: usize,
    limit: usize,
}

fn build_ktup_index(seq: &[u8], dna_flag: bool, ktup: usize) -> KtupIndex {
    let len = seq.len().saturating_sub(1);
    let base: usize = if dna_flag { 4 } else { MAX_AA + 1 };
    let mut pot = [0usize; 10];
    let mut p = 1usize;
    for slot in pot.iter_mut().skip(1).take(ktup) {
        *slot = p;
        p *= base;
    }
    let limit = p;
    let n_ktups = if len >= ktup { len - ktup + 1 } else { 0 };
    let mut codes = vec![0u32; n_ktups + 1];
    let mut counts = vec![0u32; limit + 1];

    if n_ktups > 0 {
        for i in 1..=n_ktups {
            let mut code = 0usize;
            let mut invalid = false;
            if dna_flag {
                for j in 1..=ktup {
                    let r = AA2DNA[seq[i + j - 1] as usize];
                    if !(0..=3).contains(&r) {
                        invalid = true;
                        break;
                    }
                    code += (r as usize) * pot[j];
                }
            } else {
                for j in 1..=ktup {
                    let r = seq[i + j - 1] as usize;
                    if r > MAX_AA {
                        invalid = true;
                        break;
                    }
                    code += r * pot[j];
                }
            }
            if !invalid {
                let c = code + 1;
                codes[i] = c as u32;
                counts[c] += 1;
            }
        }
    }

    let mut head = vec![0u32; limit + 2];
    let mut acc = 0u32;
    for c in 1..=limit {
        head[c] = acc;
        acc += counts[c];
    }
    head[limit + 1] = acc;

    let mut pos = vec![0i32; acc as usize];
    let mut write = head[..=limit].to_vec();
    for i in (1..=n_ktups).rev() {
        let c = codes[i] as usize;
        if c != 0 {
            let w = write[c] as usize;
            pos[w] = i as i32;
            write[c] = (w + 1) as u32;
        }
    }

    KtupIndex {
        codes,
        head,
        pos,
        len,
        limit,
    }
}

fn des_quick_select(array1: &mut [i32], array2: &mut [i32], array_size: usize, keep_from: usize) {
    if array_size <= 2 {
        return;
    }
    let mut lst = [0usize; 50];
    let mut ust = [0usize; 50];
    lst[1] = 1;
    ust[1] = array_size - 1;
    let mut p = 1usize;

    while p > 0 {
        let lo = lst[p];
        let hi = ust[p];
        if lo >= hi || hi < keep_from {
            p -= 1;
        } else {
            let mut i = lo - 1;
            let mut j = hi;
            let pivlin = array1[j];
            while i < j {
                loop {
                    i += 1;
                    if array1[i] >= pivlin {
                        break;
                    }
                }
                while j > i {
                    j -= 1;
                    if array1[j] <= pivlin {
                        break;
                    }
                }
                if i < j {
                    array1.swap(i, j);
                    array2.swap(i, j);
                }
            }
            array1.swap(i, hi);
            array2.swap(i, hi);

            let left_lo = lo;
            let left_hi = i.saturating_sub(1);
            let right_lo = i + 1;
            let right_hi = hi;

            let need_left = left_lo < left_hi && left_hi >= keep_from;
            let need_right = right_lo < right_hi && right_hi >= keep_from;

            match (need_left, need_right) {
                (true, true) => {
                    if i - lo < hi - i {
                        lst[p + 1] = left_lo;
                        ust[p + 1] = left_hi;
                        lst[p] = right_lo;
                        ust[p] = right_hi;
                    } else {
                        lst[p + 1] = right_lo;
                        ust[p + 1] = right_hi;
                        lst[p] = left_lo;
                        ust[p] = left_hi;
                    }
                    p += 1;
                }
                (true, false) => {
                    lst[p] = left_lo;
                    ust[p] = left_hi;
                }
                (false, true) => {
                    lst[p] = right_lo;
                    ust[p] = right_hi;
                }
                (false, false) => {
                    p -= 1;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Frag {
    fs: i32,
    v1: i32,
    v2: i32,
    next: i32,
}

struct FastScratch {
    frags: Vec<Frag>,
    displ: Vec<i32>,
    slopes: Vec<u8>,
    diag_index: Vec<i32>,
    bucket_head: Vec<i32>,
    nonempty: Vec<u64>,
    top_buf: Vec<(i32, usize)>,
}

impl FastScratch {
    fn new(max_aln_len: usize) -> Self {
        let num = 2 * max_aln_len + 2;
        let max_fs = max_aln_len + 16;
        let n_words = (max_fs + 64) / 64;
        Self {
            frags: vec![Frag::default(); num],
            displ: vec![0; num],
            slopes: vec![0; num],
            diag_index: vec![0; num],
            bucket_head: vec![0; max_fs + 1],
            nonempty: vec![0u64; n_words],
            top_buf: Vec::with_capacity(16),
        }
    }

    #[inline]
    fn clear_buckets(&mut self, max_fs_val: usize) {
        if max_fs_val == 0 {
            return;
        }
        let max_w = max_fs_val >> 6;
        for w in 0..=max_w {
            let mut bits = self.nonempty[w];
            if bits == 0 {
                continue;
            }
            self.nonempty[w] = 0;
            let base = w << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                self.bucket_head[base + tz] = 0;
                bits &= bits - 1;
            }
        }
    }

    #[inline]
    fn put_frag_bucket(
        &mut self,
        curr_frag: usize,
        max_fs_val: &mut usize,
        fs: i32,
        v1: i32,
        v2: i32,
    ) {
        let fsu = fs as usize;
        let prev_head = self.bucket_head[fsu];
        self.frags[curr_frag] = Frag {
            fs,
            v1,
            v2,
            next: prev_head,
        };
        self.bucket_head[fsu] = curr_frag as i32;
        self.nonempty[fsu >> 6] |= 1u64 << (fsu & 63);
        if fsu > *max_fs_val {
            *max_fs_val = fsu;
        }
    }

    #[inline]
    fn put_frag_list(&mut self, curr_frag: usize, max_so_far: &mut usize, fs: i32, v1: i32, v2: i32) {
        self.frags[curr_frag] = Frag {
            fs,
            v1,
            v2,
            next: 0,
        };

        if *max_so_far == 0 {
            *max_so_far = 1;
            return;
        }
        if fs >= self.frags[*max_so_far].fs {
            self.frags[curr_frag].next = *max_so_far as i32;
            *max_so_far = curr_frag;
            return;
        }
        let mut next = *max_so_far;
        let mut end;
        loop {
            end = next;
            next = self.frags[next].next as usize;
            if fs >= self.frags[next].fs {
                break;
            }
        }
        self.frags[curr_frag].next = next as i32;
        self.frags[end].next = curr_frag as i32;
    }

    #[inline]
    fn mark_slopes_exact(&mut self, tl1: usize, window: usize, signif: usize) {
        let j_start = if tl1 >= signif { tl1 - signif + 1 } else { 1 };
        // Preserve upstream des_quick_sort(ust[1] = tl1 - 1): diag tl1 is never sorted
        // and always sits at index tl1 >= j_start.
        if self.displ[tl1] > 0 {
            let lo = if tl1 > window { tl1 - window } else { 1 };
            self.slopes[lo..=tl1].fill(1);
        }
        let n_sort = tl1.saturating_sub(1);
        if n_sort == 0 || j_start > n_sort {
            return;
        }
        let k = n_sort - j_start + 1; // number of top elements needed from 1..=n_sort
        if k >= n_sort {
            for d in 1..=n_sort {
                if self.displ[d] > 0 {
                    let lo = if d > window { d - window } else { 1 };
                    let hi = (d + window).min(tl1);
                    self.slopes[lo..=hi].fill(1);
                }
            }
            return;
        }

        // Fast linear top-(k+1) scan: if strictly separated at the k-th boundary
        // (or top[k-1] == 0), winning diagonals are mathematically unique.
        let need = k + 1;
        if need <= 32 {
            self.top_buf.clear();
            self.top_buf.resize(need, (0i32, 0usize));
            let top = &mut self.top_buf;
            let mut min_val = 0i32;
            for d in 1..=n_sort {
                let v = self.displ[d];
                if v > min_val {
                    let mut pos = need - 1;
                    while pos > 0 && v > top[pos - 1].0 {
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top[pos] = (v, d);
                    min_val = top[need - 1].0;
                }
            }
            if top[k - 1].0 > top[k].0 || top[k - 1].0 == 0 {
                for idx in 0..k {
                    let (v, pos) = top[idx];
                    if v > 0 {
                        let lo = if pos > window { pos - window } else { 1 };
                        let hi = (pos + window).min(tl1);
                        self.slopes[lo..=hi].fill(1);
                    }
                }
                return;
            }
        }

        // Genuine tie at the k-th boundary: run exact QuickSelect matching des_quick_sort.
        for i in 1..=tl1 {
            self.diag_index[i] = i as i32;
        }
        des_quick_select(&mut self.displ, &mut self.diag_index, tl1, j_start);
        for i in (j_start..=n_sort).rev() {
            if self.displ[i] > 0 {
                let pos = self.diag_index[i] as usize;
                let lo = if pos > window { pos - window } else { 1 };
                let hi = (pos + window).min(tl1);
                self.slopes[lo..=hi].fill(1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_align(
        &mut self,
        idx1: &KtupIndex,
        idx2: &KtupIndex,
        ktup: usize,
        window: usize,
        window_gap: i32,
        signif: usize,
        max_aln_len: usize,
    ) -> i32 {
        let l1 = idx1.len;
        let l2 = idx2.len;
        if l1 == 0 || l2 == 0 {
            return 0;
        }
        let limit = idx1.limit;
        let tl1 = l1 + l2 - 1;
        let kt = ktup as i32;
        let l2_i32 = l2 as i32;

        self.slopes[1..=tl1].fill(0);
        self.displ[1..=tl1].fill(0);

        let displ = &mut self.displ;
        for code in 1..=limit {
            let s1 = idx1.head[code] as usize;
            let e1 = idx1.head[code + 1] as usize;
            let s2 = idx2.head[code] as usize;
            let e2 = idx2.head[code + 1] as usize;
            if s1 == e1 || s2 == e2 {
                continue;
            }
            let p1_slice = &idx1.pos[s1..e1];
            let p2_slice = &idx2.pos[s2..e2];
            for &vn1 in p1_slice {
                let base_off = vn1 + l2_i32;
                for &vn2 in p2_slice {
                    displ[(base_off - vn2) as usize] += 1;
                }
            }
        }

        self.mark_slopes_exact(tl1, window, signif);

        self.displ[1..=tl1].fill(0);

        let mut curr_frag = 0usize;
        let frag_cap = 2 * max_aln_len;
        self.frags[0].fs = 0;

        let n_ktups = idx1.codes.len().saturating_sub(1);

        // Exact O(1) fs-bucketed LIFO + early-stop fast path when window_gap >= kt.
        // Proof: for fixed i, osptr strictly increases, so any prior fragment on osptr
        // has df.v1 < i and subt1 = df.fs + min(kt, i - df.v1) > df.fs; by induction
        // fs <= i + kt - 1 <= l1, and any fragment with fs <= subt1 + window_gap - kt
        // yields subt2 <= subt1, so scanning strictly above subt1 + window_gap - kt is
        // guaranteed off-diagonal and 100% bit-exact.
        if window_gap >= kt && l1 < self.bucket_head.len() {
            let mut max_fs_val = 0usize;
            let wg_minus_kt = window_gap - kt;
            let mut early_ret: Option<i32> = None;

            'outer: for i in 1..=n_ktups {
                let encrypt = idx1.codes[i] as usize;
                if encrypt == 0 {
                    continue;
                }
                let s2 = idx2.head[encrypt] as usize;
                let e2 = idx2.head[encrypt + 1] as usize;
                if s2 == e2 {
                    continue;
                }
                let i_i32 = i as i32;
                let i_need = i_i32 - kt + 1;
                let base_off = i_i32 + l2_i32;
                for &vn2 in &idx2.pos[s2..e2] {
                    let osptr = (base_off - vn2) as usize;
                    if self.slopes[osptr] != 1 {
                        continue;
                    }
                    let d_idx = self.displ[osptr] as usize;
                    let subt1 = if d_idx == 0 {
                        kt
                    } else {
                        let df = self.frags[d_idx];
                        if i_i32 > df.v1 + kt - 1 {
                            df.fs + kt
                        } else {
                            df.fs + (i_i32 - df.v1)
                        }
                    };
                    let mut fs = subt1;
                    let min_useful = (subt1 + wg_minus_kt + 1) as usize;
                    if max_fs_val >= min_useful {
                        let vn2_need = vn2 - kt + 1;
                        let min_w = min_useful >> 6;
                        let max_w = max_fs_val >> 6;
                        let mut w = max_w;
                        'search: loop {
                            let mut bits = self.nonempty[w];
                            if w == min_w {
                                let lo_bit = min_useful & 63;
                                bits &= !0u64 << lo_bit;
                            }
                            while bits != 0 {
                                let hi_bit = 63 - bits.leading_zeros() as usize;
                                let b_fs = (w << 6) | hi_bit;
                                let mut cur = self.bucket_head[b_fs] as usize;
                                while cur != 0 {
                                    let fg = self.frags[cur];
                                    if fg.v1 < i_need && fg.v2 < vn2_need {
                                        fs = (b_fs as i32) - wg_minus_kt;
                                        break 'search;
                                    }
                                    cur = fg.next as usize;
                                }
                                bits &= !(1u64 << hi_bit);
                            }
                            if w == min_w {
                                break;
                            }
                            w -= 1;
                        }
                    }

                    curr_frag += 1;
                    if curr_frag >= frag_cap {
                        early_ret = Some(max_fs_val as i32);
                        break 'outer;
                    }
                    self.displ[osptr] = curr_frag as i32;
                    self.put_frag_bucket(curr_frag, &mut max_fs_val, fs, i_i32, vn2);
                }
            }

            let res = early_ret.unwrap_or(max_fs_val as i32);
            self.clear_buckets(max_fs_val);
            return res;
        }

        // General fallback (only when window_gap < kt)
        let mut max_so_far = 0usize;
        for i in 1..=n_ktups {
            let encrypt = idx1.codes[i] as usize;
            if encrypt == 0 {
                continue;
            }
            let s2 = idx2.head[encrypt] as usize;
            let e2 = idx2.head[encrypt + 1] as usize;
            if s2 == e2 {
                continue;
            }
            let i_i32 = i as i32;
            let base_off = i_i32 + l2_i32;
            for &vn2 in &idx2.pos[s2..e2] {
                let osptr = (base_off - vn2) as usize;
                if self.slopes[osptr] != 1 {
                    continue;
                }
                let diag = i_i32 - vn2;
                let mut fs = kt;
                let mut next = max_so_far;
                loop {
                    if next == 0 {
                        curr_frag += 1;
                        if curr_frag >= frag_cap {
                            return if max_so_far == 0 {
                                0
                            } else {
                                self.frags[max_so_far].fs
                            };
                        }
                        self.displ[osptr] = curr_frag as i32;
                        self.put_frag_list(curr_frag, &mut max_so_far, fs, i_i32, vn2);
                        break;
                    }
                    let fg = self.frags[next];
                    let tv1 = fg.v1;
                    let tv2 = fg.v2;
                    let same_diag = diag == tv1 - tv2;
                    let rel = if same_diag {
                        tv1 < i_i32
                    } else {
                        tv1 + kt - 1 < i_i32 && tv2 + kt - 1 < vn2
                    };
                    if rel {
                        if same_diag {
                            fs = if i_i32 > tv1 + kt - 1 {
                                fg.fs + kt
                            } else {
                                fg.fs + (i_i32 - tv1)
                            };
                            next = 0;
                        } else {
                            let d_idx = self.displ[osptr] as usize;
                            let subt1 = if d_idx == 0 {
                                kt
                            } else {
                                let df = self.frags[d_idx];
                                if i_i32 > df.v1 + kt - 1 {
                                    df.fs + kt
                                } else {
                                    df.fs + (i_i32 - df.v1)
                                }
                            };
                            let subt2 = fg.fs - window_gap + kt;
                            fs = subt2.max(subt1);
                            next = 0;
                        }
                    } else {
                        next = fg.next as usize;
                    }
                }
            }
        }

        if max_so_far == 0 {
            0
        } else {
            self.frags[max_so_far].fs
        }
    }
}

pub fn fast_pairwise_align(aln: &AlignmentData, params: &UserParams) -> SymMatrix {
    let num_seqs = aln.num_seqs();
    let mut dist_mat = SymMatrix::new(num_seqs);
    if num_seqs <= 1 {
        return dist_mat;
    }

    let dna_flag = params.dna_flag;
    let ktup = params.ktup.max(1) as usize;
    let window = params.window.max(0) as usize;
    let window_gap = params.window_gap;
    let signif = params.signif.max(1) as usize;
    let percent = params.percent;
    let max_aln_len = aln.max_aln_len;

    // Precompute k-tuple CSR index ONCE per sequence
    let indices: Vec<KtupIndex> = aln
        .seqs
        .iter()
        .map(|s| build_ktup_index(&s.encoded, dna_flag, ktup))
        .collect();

    let next_i = AtomicUsize::new(0);
    let num_threads = params.threads.max(1).min(num_seqs.max(1));
    let writer = dist_mat.writer();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let next_ref = &next_i;
            let idx_ref = &indices;
            let writer_ref = &writer;
            handles.push(scope.spawn(move || {
                let mut scratch = FastScratch::new(max_aln_len);
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= num_seqs {
                        break;
                    }
                    let idx_i = &idx_ref[i];
                    for (j, idx_j) in idx_ref.iter().enumerate().skip(i + 1) {
                        let raw = scratch.pair_align(
                            idx_i,
                            idx_j,
                            ktup,
                            window,
                            window_gap,
                            signif,
                            max_aln_len,
                        );
                        let calc_score = if raw == 0 {
                            0.0f64
                        } else {
                            let mut s = raw as f64;
                            if percent {
                                let dsr = idx_i.len.min(idx_j.len);
                                if dsr > 0 {
                                    s = (s / (dsr as f64)) * 100.0;
                                }
                            }
                            s
                        };
                        let dist = (100.0 - calc_score) / 100.0;
                        // SAFETY: each worker claims a unique row `i` and iterates `j > i`,
                        // so every unordered pair `{i + 1, j + 1}` is written once.
                        unsafe {
                            writer_ref.set_disjoint(i + 1, j + 1, dist);
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker panicked");
        }
    });

    dist_mat
}

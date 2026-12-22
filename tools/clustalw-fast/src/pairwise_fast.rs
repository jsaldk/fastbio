use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::params::{UserParams, MAX_AA};

const AA2DNA: [i32; 36] = [
    0, -1, 1, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 3, 3, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
];

struct KtupIndex {
    tptr: Vec<i32>, // 1..=len
    pl: Vec<i32>,   // 1..=limit
    len: usize,
}

fn build_ktup_index(seq: &[u8], dna_flag: bool, ktup: usize) -> KtupIndex {
    let len = seq.len().saturating_sub(1);
    let base: usize = if dna_flag { 4 } else { MAX_AA + 1 };
    let mut pot = [0usize; 10];
    let mut p = 1usize;
    for k in 1..=ktup {
        pot[k] = p;
        p *= base;
    }
    let limit = p;
    let mut pl = vec![0i32; limit + 1];
    let mut tptr = vec![0i32; len + 1];

    if len >= ktup {
        for i in 1..=(len - ktup + 1) {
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
            if invalid {
                continue;
            }
            code += 1;
            if pl[code] != 0 {
                tptr[i] = pl[code];
            }
            pl[code] = i as i32;
        }
    }

    KtupIndex { tptr, pl, len }
}

fn des_quick_sort(array1: &mut [i32], array2: &mut [i32], array_size: usize) {
    if array_size <= 2 {
        return;
    }
    let mut lst = [0usize; 50];
    let mut ust = [0usize; 50];
    lst[1] = 1;
    ust[1] = array_size - 1;
    let mut p = 1usize;

    while p > 0 {
        if lst[p] >= ust[p] {
            p -= 1;
        } else {
            let mut i = lst[p] - 1;
            let mut j = ust[p];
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
            let uj = ust[p];
            array1.swap(i, uj);
            array2.swap(i, uj);

            if i - lst[p] < ust[p] - i {
                lst[p + 1] = lst[p];
                ust[p + 1] = i.saturating_sub(1);
                lst[p] = i + 1;
            } else {
                lst[p + 1] = i + 1;
                ust[p + 1] = ust[p];
                ust[p] = i.saturating_sub(1);
            }
            p += 1;
        }
    }
}

struct FastScratch {
    accum0: Vec<i32>,
    accum1: Vec<i32>,
    accum2: Vec<i32>,
    accum3: Vec<i32>,
    accum4: Vec<i32>,
    displ: Vec<i32>,
    slopes: Vec<i32>,
    diag_index: Vec<i32>,
}

impl FastScratch {
    fn new(max_aln_len: usize) -> Self {
        let num = 2 * max_aln_len + 2;
        Self {
            accum0: vec![0; num],
            accum1: vec![0; num],
            accum2: vec![0; num],
            accum3: vec![0; num],
            accum4: vec![0; num],
            displ: vec![0; num],
            slopes: vec![0; num],
            diag_index: vec![0; num],
        }
    }

    #[inline]
    fn put_frag(&mut self, curr_frag: usize, max_so_far: &mut usize, fs: i32, v1: i32, v2: i32, flen: i32) {
        self.accum0[curr_frag] = fs;
        self.accum1[curr_frag] = v1;
        self.accum2[curr_frag] = v2;
        self.accum3[curr_frag] = flen;

        if *max_so_far == 0 {
            *max_so_far = 1;
            self.accum4[curr_frag] = 0;
            return;
        }
        if fs >= self.accum0[*max_so_far] {
            self.accum4[curr_frag] = *max_so_far as i32;
            *max_so_far = curr_frag;
            return;
        }
        let mut next = *max_so_far;
        let mut end;
        loop {
            end = next;
            next = self.accum4[next] as usize;
            if fs >= self.accum0[next] {
                break;
            }
        }
        self.accum4[curr_frag] = next as i32;
        self.accum4[end] = curr_frag as i32;
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_align(
        &mut self,
        seq1: &[u8],
        idx1: &KtupIndex,
        idx2: &KtupIndex,
        dna_flag: bool,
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
        let base: usize = if dna_flag { 4 } else { MAX_AA + 1 };
        let mut pot = [0usize; 10];
        let mut p = 1usize;
        for k in 1..=ktup {
            pot[k] = p;
            p *= base;
        }
        let limit = p;
        let tl1 = l1 + l2 - 1;

        for i in 1..=tl1 {
            self.slopes[i] = 0;
            self.displ[i] = 0;
            self.diag_index[i] = i as i32;
        }

        for code in 1..=limit {
            let mut vn1 = idx1.pl[code];
            while vn1 != 0 {
                let mut vn2 = idx2.pl[code];
                while vn2 != 0 {
                    let osptr = (vn1 - vn2 + l2 as i32) as usize;
                    self.displ[osptr] += 1;
                    vn2 = idx2.tptr[vn2 as usize];
                }
                vn1 = idx1.tptr[vn1 as usize];
            }
        }

        des_quick_sort(&mut self.displ, &mut self.diag_index, tl1);

        let j_start = if tl1 >= signif { tl1 - signif + 1 } else { 1 };
        for i in (j_start..=tl1).rev() {
            if self.displ[i] > 0 {
                let pos = self.diag_index[i] as usize;
                let lo = if pos > window { pos - window } else { 1 };
                let hi = (pos + window).min(tl1);
                for l in lo..=hi {
                    self.slopes[l] = 1;
                }
            }
        }

        for i in 1..=tl1 {
            self.displ[i] = 0;
        }

        let mut curr_frag = 0usize;
        let mut max_so_far = 0usize;
        let frag_cap = 2 * max_aln_len;
        self.accum0[0] = 0;

        if l1 >= ktup {
            for i in 1..=(l1 - ktup + 1) {
                let mut encrypt = 0usize;
                let mut invalid = false;
                if dna_flag {
                    for j in 1..=ktup {
                        let r = AA2DNA[seq1[i + j - 1] as usize];
                        if !(0..=3).contains(&r) {
                            invalid = true;
                            break;
                        }
                        encrypt += (r as usize) * pot[j];
                    }
                } else {
                    for j in 1..=ktup {
                        let r = seq1[i + j - 1] as usize;
                        if r > MAX_AA {
                            invalid = true;
                            break;
                        }
                        encrypt += r * pot[j];
                    }
                }
                if invalid {
                    continue;
                }
                encrypt += 1;
                let mut vn2 = idx2.pl[encrypt];
                while vn2 != 0 {
                    let osptr = (i as i32 - vn2 + l2 as i32) as usize;
                    if self.slopes[osptr] != 1 {
                        vn2 = idx2.tptr[vn2 as usize];
                        continue;
                    }
                    let mut flen = 0i32;
                    let mut fs = ktup as i32;
                    let mut next = max_so_far;
                    loop {
                        if next == 0 {
                            curr_frag += 1;
                            if curr_frag >= frag_cap {
                                return if max_so_far == 0 {
                                    0
                                } else {
                                    self.accum0[max_so_far]
                                };
                            }
                            self.displ[osptr] = curr_frag as i32;
                            self.put_frag(curr_frag, &mut max_so_far, fs, i as i32, vn2, flen);
                            break;
                        } else {
                            let tv1 = self.accum1[next];
                            let tv2 = self.accum2[next];
                            let rel = if (i as i32) - vn2 == tv1 - tv2 {
                                tv1 < i as i32
                            } else {
                                tv1 + (ktup as i32) - 1 < i as i32 && tv2 + (ktup as i32) - 1 < vn2
                            };
                            if rel {
                                if (i as i32) - vn2 == tv1 - tv2 {
                                    if (i as i32) > tv1 + (ktup as i32) - 1 {
                                        fs = self.accum0[next] + ktup as i32;
                                    } else {
                                        fs = self.accum0[next] + (i as i32 - tv1);
                                    }
                                    flen = next as i32;
                                    next = 0;
                                    continue;
                                } else {
                                    let d_idx = self.displ[osptr] as usize;
                                    let subt1 = if d_idx == 0 {
                                        ktup as i32
                                    } else if (i as i32) > self.accum1[d_idx] + (ktup as i32) - 1 {
                                        self.accum0[d_idx] + ktup as i32
                                    } else {
                                        self.accum0[d_idx] + (i as i32 - self.accum1[d_idx])
                                    };
                                    let subt2 = self.accum0[next] - window_gap + ktup as i32;
                                    if subt2 > subt1 {
                                        flen = next as i32;
                                        fs = subt2;
                                    } else {
                                        flen = d_idx as i32;
                                        fs = subt1;
                                    }
                                    next = 0;
                                    continue;
                                }
                            } else {
                                next = self.accum4[next] as usize;
                                continue;
                            }
                        }
                    }
                    vn2 = idx2.tptr[vn2 as usize];
                }
            }
        }

        if max_so_far == 0 {
            0
        } else {
            self.accum0[max_so_far]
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

    // Precompute k-tuple index ONCE per sequence (upstream recomputed O(N^2) times!)
    let indices: Vec<KtupIndex> = aln
        .seqs
        .iter()
        .map(|s| build_ktup_index(&s.encoded, dna_flag, ktup))
        .collect();

    let next_i = AtomicUsize::new(0);
    let num_threads = params.threads.max(1).min(num_seqs.max(1));

    let per_thread: Vec<Vec<(usize, usize, f64)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let next_ref = &next_i;
            let idx_ref = &indices;
            handles.push(scope.spawn(move || {
                let mut scratch = FastScratch::new(max_aln_len);
                let mut out = Vec::new();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= num_seqs {
                        break;
                    }
                    let seq_i = &aln.seqs[i].encoded;
                    let idx_i = &idx_ref[i];
                    for j in (i + 1)..num_seqs {
                        let idx_j = &idx_ref[j];
                        let raw = scratch.pair_align(
                            seq_i,
                            idx_i,
                            idx_j,
                            dna_flag,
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
                        out.push((i + 1, j + 1, dist));
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });

    for chunk in per_thread {
        for (i, j, d) in chunk {
            dist_mat.set(i, j, d);
        }
    }

    dist_mat
}

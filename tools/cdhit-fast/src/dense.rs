//! Dense word-count filter for small word spaces (protein -n 2, nucleotide -n 4..6).
//! Produces exactly the candidate list of `Worker::count` (CD-HIT's CountWords) without
//! posting lists: shared-word count = sum_w min(q[w], r[w]) over byte vectors.

use crate::words::WordSlice;

extern "C" {
    fn cdf_dense_scan(level: i32, q: *const u8, tab: *const u8, stride: usize, n: usize, thr: u32, cls: *const u8, out: *mut u32) -> usize;
}

/// Largest word space handled densely.
pub const MAX_NAAN: usize = 4096;

pub struct DenseTable {
    pub stride: usize,
    rows: Vec<u8>,
    n: usize,
    /// exact counts of sequences that have a word count above 255: (local id, dense u32 row)
    big: Vec<(u32, Vec<u32>)>,
}

/// Query side of a dense scan.
#[derive(Default)]
pub struct DenseQuery {
    row: Vec<u8>,
    exact: Vec<u32>,
    big: bool,
    /// (j0, word) of the distinct valid words in query order
    words: Vec<(u32, u32)>,
    ids: Vec<u32>,
}

impl DenseTable {
    pub fn new(naan: usize) -> DenseTable {
        DenseTable { stride: (naan + 63) & !63, rows: Vec::new(), n: 0, big: Vec::new() }
    }

    /// Row bytes of local ids [a, b).
    pub fn rows(&self, a: usize, b: usize) -> &[u8] {
        &self.rows[a * self.stride..b * self.stride]
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.n = 0;
        self.big.clear();
    }

    /// Append one sequence as the next local id.
    pub fn push(&mut self, wl: WordSlice<'_>) {
        let base = self.rows.len();
        self.rows.resize(base + self.stride, 0);
        let row = &mut self.rows[base..];
        let mut big = false;
        for (&c, &n) in wl.codes.iter().zip(wl.counts.iter()) {
            if n != 0 && c >= 0 {
                row[c as usize] = n.min(255) as u8;
                big |= n > 255;
            }
        }
        if big {
            let mut ex = vec![0u32; self.stride];
            for (&c, &n) in wl.codes.iter().zip(wl.counts.iter()) {
                if n != 0 && c >= 0 {
                    ex[c as usize] = n;
                }
            }
            self.big.push((self.n as u32, ex));
        }
        self.n += 1;
    }

    /// Keep rows with remap[l] != u32::MAX (monotone renumbering).
    #[allow(dead_code)]
    pub fn remap(&mut self, remap: &[u32]) {
        let st = self.stride;
        let mut w = 0usize;
        for (l, &r) in remap.iter().enumerate().take(self.n) {
            if r != u32::MAX {
                if w != l {
                    self.rows.copy_within(l * st..(l + 1) * st, w * st);
                }
                w += 1;
            }
        }
        self.rows.truncate(w * st);
        self.n = w;
        self.big.retain(|(l, _)| remap[*l as usize] != u32::MAX);
        for (l, _) in self.big.iter_mut() {
            *l = remap[*l as usize];
        }
    }

    /// Candidates (local id, first query word index) in CD-HIT order (by j0, then id).
    /// `codes`/`counts` describe the query words (codes may be reverse-complement words);
    /// `min` is the required shared word count, ids >= `limit` and rows with cls == 0 are skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn cands(&self, level: i32, dq: &mut DenseQuery, codes: &[i32], counts: &[u32], min: i32, limit: u32, cls: Option<&[u8]>, out: &mut Vec<(u32, u32)>) {
        out.clear();
        let st = self.stride;
        dq.row.clear();
        dq.row.resize(st, 0);
        dq.words.clear();
        dq.big = false;
        for (j, (&c, &n)) in codes.iter().zip(counts.iter()).enumerate() {
            if n != 0 && c >= 0 {
                dq.row[c as usize] = n.min(255) as u8;
                dq.big |= n > 255;
                dq.words.push((j as u32, c as u32));
            }
        }
        let n = (limit as usize).min(self.n);
        if n == 0 || dq.words.is_empty() {
            return;
        }
        let thr = min.max(1) as u32;
        let kmax = codes.len() as i64 + 1 - min as i64;
        dq.ids.resize(n, 0);
        let cls_ptr = cls.map_or(std::ptr::null(), |c| c.as_ptr());
        let k = unsafe { cdf_dense_scan(level, dq.row.as_ptr(), self.rows.as_ptr(), st, n, thr, cls_ptr, dq.ids.as_mut_ptr()) };
        dq.ids.truncate(k);
        if dq.big && !self.big.is_empty() {
            dq.exact.clear();
            dq.exact.resize(st, 0);
            for (j, (&c, &n)) in codes.iter().zip(counts.iter()).enumerate() {
                let _ = j;
                if n != 0 && c >= 0 {
                    dq.exact[c as usize] = n;
                }
            }
            let mut extra = Vec::new();
            for (l, ex) in &self.big {
                if (*l as usize) < n && cls.is_none_or(|c| c[*l as usize] != 0) {
                    let s: u64 = dq.exact.iter().zip(ex.iter()).map(|(&a, &b)| a.min(b) as u64).sum();
                    if s >= thr as u64 {
                        extra.push(*l);
                    }
                }
            }
            if !extra.is_empty() {
                dq.ids.extend(extra);
                dq.ids.sort_unstable();
                dq.ids.dedup();
            }
        }
        for &r in &dq.ids {
            let row = &self.rows[r as usize * st..(r as usize + 1) * st];
            let j0 = dq.words.iter().find(|&&(_, w)| row[w as usize] != 0).map(|&(j, _)| j).unwrap();
            if (j0 as i64) <= kmax {
                out.push((r, j0));
            }
        }
        out.sort_unstable_by_key(|&(r, j0)| (j0, r));
    }
}

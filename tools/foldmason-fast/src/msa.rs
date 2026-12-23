//! Core Multiple Structure Alignment engine for foldmason-fast.
//!
//! Pipeline:
//! 1. Parallel all-vs-all 3Di+AA Smith-Waterman Gotoh similarity matrix (AVX-512/AVX2 SIMD).
//! 2. Deterministic UPGMA guide tree (or user-provided Newick tree via `--guide-tree`).
//! 3. Progressive 3Di+AA profile-profile Gotoh global alignment with Henikoff sequence
//!    weighting and position-specific gap-open scaling.
//! 4. Optional iterative refinement (`--refine-iters`) maximizing average C-alpha MSA LDDT.

use crate::ffi::{profile_score_row, sw_batch_scores};
use crate::fsdb::StructDb;
use crate::matrix::{SubMatrix, ALPH, NUM2AA};
use crate::util::par_map;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const GAP: u8 = 255;
const PAD: usize = 24;
const NEG_INF: f32 = -1.0e30;

#[derive(Clone, Debug)]
pub struct MsaOpts {
    pub gap_open: f32,
    pub gap_extend: f32,
    pub sw_gap_open: i32,
    pub sw_gap_extend: i32,
    pub bitfactor_aa: f64,
    pub bitfactor_3di: f64,
    pub score_bias: f32,
    pub score_bias_pssm: f32,
    pub comp_bias_corr: bool,
    pub wg: bool,
    pub refine_iters: usize,
    pub refine_seed: u64,
    pub guide_tree: Option<String>,
    pub threads: usize,
    pub fast: bool,
    pub verbosity: i32,
}

impl Default for MsaOpts {
    fn default() -> Self {
        Self {
            gap_open: 25.0,
            gap_extend: 2.0,
            sw_gap_open: 9,
            sw_gap_extend: 8,
            bitfactor_aa: 1.1,
            bitfactor_3di: 2.1,
            score_bias: 4.6,
            score_bias_pssm: -0.6,
            comp_bias_corr: true,
            wg: true,
            refine_iters: 0,
            refine_seed: 0,
            guide_tree: None,
            threads: 1,
            fast: false,
            verbosity: 3,
        }
    }
}

#[derive(Clone, Debug)]
pub enum GuideTree {
    Leaf(usize),
    Node(Box<GuideTree>, Box<GuideTree>),
}

impl GuideTree {
    pub fn to_newick(&self, names: &[String]) -> String {
        let mut out = String::new();
        self.fmt_newick(names, &mut out);
        out.push(';');
        out
    }

    fn fmt_newick(&self, names: &[String], out: &mut String) {
        match self {
            GuideTree::Leaf(idx) => out.push_str(&names[*idx]),
            GuideTree::Node(l, r) => {
                out.push('(');
                l.fmt_newick(names, out);
                out.push(',');
                r.fmt_newick(names, out);
                out.push(')');
            }
        }
    }
}

pub struct MsaResult {
    pub seq_ids: Vec<usize>,
    pub aa_rows: Vec<Vec<u8>>,
    pub s3di_rows: Vec<Vec<u8>>,
    pub newick: String,
    pub aln_len: usize,
    pub avg_lddt: Option<f64>,
}

struct Profile {
    seq_ids: Vec<usize>,
    aa_rows: Vec<Vec<u8>>,
    s3di_rows: Vec<Vec<u8>>,
    len: usize,
    aa_freq: Vec<[f32; PAD]>,
    s3di_freq: Vec<[f32; PAD]>,
    aa_pssm: Vec<[f32; PAD]>,
    s3di_pssm: Vec<[f32; PAD]>,
    occ: Vec<f32>,
}

struct SubF32 {
    aa: [[f32; ALPH]; ALPH],
    s3di: [[f32; ALPH]; ALPH],
}

impl SubF32 {
    fn from_opts(opts: &MsaOpts) -> Self {
        let m_aa = SubMatrix::blosum62(opts.bitfactor_aa);
        let m_3di = SubMatrix::mat3di(opts.bitfactor_3di);
        let mut aa = [[0f32; ALPH]; ALPH];
        let mut s3di = [[0f32; ALPH]; ALPH];
        for i in 0..ALPH {
            for j in 0..ALPH {
                aa[i][j] = m_aa.sub[i][j] as f32;
                s3di[i][j] = m_3di.sub[i][j] as f32;
            }
        }
        Self { aa, s3di }
    }
}

fn henikoff_weights(aa_rows: &[Vec<u8>], len: usize) -> Vec<f32> {
    let k = aa_rows.len();
    if k <= 1 {
        return vec![1.0; k];
    }
    let mut w = vec![0.0f64; k];
    let mut counts = [0u32; ALPH];
    let mut present_cols = 0u32;
    for c in 0..len {
        counts.fill(0);
        let mut r = 0u32;
        for row in aa_rows {
            let v = row[c];
            if v != GAP && (v as usize) < ALPH {
                let idx = v as usize;
                if counts[idx] == 0 {
                    r += 1;
                }
                counts[idx] += 1;
            }
        }
        if r <= 1 {
            continue;
        }
        present_cols += 1;
        let inv_r = 1.0 / r as f64;
        for (i, row) in aa_rows.iter().enumerate() {
            let v = row[c];
            if v != GAP && (v as usize) < ALPH {
                w[i] += inv_r / counts[v as usize] as f64;
            }
        }
    }
    if present_cols == 0 {
        return vec![1.0 / k as f32; k];
    }
    let sum: f64 = w.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / k as f32; k];
    }
    w.into_iter().map(|x| (x / sum) as f32).collect()
}

fn build_profile(
    seq_ids: Vec<usize>,
    aa_rows: Vec<Vec<u8>>,
    s3di_rows: Vec<Vec<u8>>,
    sub: &SubF32,
    use_wg: bool,
) -> Profile {
    let k = aa_rows.len();
    let len = if k == 0 { 0 } else { aa_rows[0].len() };
    let weights = if use_wg {
        henikoff_weights(&aa_rows, len)
    } else {
        vec![1.0 / k.max(1) as f32; k]
    };

    let mut aa_freq = vec![[0f32; PAD]; len];
    let mut s3di_freq = vec![[0f32; PAD]; len];
    let mut aa_pssm = vec![[0f32; PAD]; len];
    let mut s3di_pssm = vec![[0f32; PAD]; len];
    let mut occ = vec![0f32; len];

    for c in 0..len {
        let mut w_non_gap = 0f32;
        for i in 0..k {
            let va = aa_rows[i][c];
            if va != GAP && (va as usize) < ALPH {
                let wi = weights[i];
                aa_freq[c][va as usize] += wi;
                let v3 = s3di_rows[i][c];
                if v3 != GAP && (v3 as usize) < ALPH {
                    s3di_freq[c][v3 as usize] += wi;
                } else {
                    s3di_freq[c][ALPH - 1] += wi;
                }
                w_non_gap += wi;
            }
        }
        occ[c] = w_non_gap;
        if w_non_gap > 0.0 {
            for b in 0..ALPH {
                let mut sa = 0f32;
                let mut s3 = 0f32;
                for a in 0..ALPH {
                    let fa = aa_freq[c][a];
                    let f3 = s3di_freq[c][a];
                    if fa != 0.0 {
                        sa += fa * sub.aa[a][b];
                    }
                    if f3 != 0.0 {
                        s3 += f3 * sub.s3di[a][b];
                    }
                }
                aa_pssm[c][b] = sa;
                s3di_pssm[c][b] = s3;
            }
        }
    }

    Profile {
        seq_ids,
        aa_rows,
        s3di_rows,
        len,
        aa_freq,
        s3di_freq,
        aa_pssm,
        s3di_pssm,
        occ,
    }
}

fn single_profile(db: &StructDb, idx: usize, sub: &SubF32) -> Profile {
    let aa = db.aa(idx).to_vec();
    let s3di = db.ss(idx).to_vec();
    build_profile(vec![idx], vec![aa], vec![s3di], sub, false)
}

/// Align two profiles globally with affine gap penalties (Gotoh 3-state DP)
/// and position-specific gap-open scaling so gapped columns absorb insertions cleanly.
fn align_profiles(a: &Profile, b: &Profile, opts: &MsaOpts, sub: &SubF32) -> Profile {
    let m = a.len;
    let n = b.len;
    if m == 0 {
        return build_profile(
            [a.seq_ids.clone(), b.seq_ids.clone()].concat(),
            [vec![vec![GAP; n]; a.seq_ids.len()], b.aa_rows.clone()].concat(),
            [vec![vec![GAP; n]; a.seq_ids.len()], b.s3di_rows.clone()].concat(),
            sub,
            opts.wg,
        );
    }
    if n == 0 {
        return build_profile(
            [a.seq_ids.clone(), b.seq_ids.clone()].concat(),
            [a.aa_rows.clone(), vec![vec![GAP; m]; b.seq_ids.len()]].concat(),
            [a.s3di_rows.clone(), vec![vec![GAP; m]; b.seq_ids.len()]].concat(),
            sub,
            opts.wg,
        );
    }

    let ge = opts.gap_extend;
    let go = opts.gap_open;
    let net_bias = opts.score_bias + opts.score_bias_pssm;
    let open_a: Vec<f32> = (0..m).map(|i| go * (0.5 + 0.5 * a.occ[i])).collect();
    let open_b: Vec<f32> = (0..n).map(|j| go * (0.5 + 0.5 * b.occ[j])).collect();

    let cols = n + 1;
    // Packed 1-byte traceback per cell:
    //   bits 0..2: M state predecessor  (0=M, 1=Ix, 2=Iy)
    //   bits 2..4: Ix state predecessor (0=M, 1=Ix)  -- gap in B (advance i)
    //   bits 4..6: Iy state predecessor (0=M, 2=Iy)  -- gap in A (advance j)
    let mut tb = vec![0u8; (m + 1) * cols];

    let mut m_prev = vec![NEG_INF; cols];
    let mut ix_prev = vec![NEG_INF; cols];
    let mut iy_prev = vec![NEG_INF; cols];
    let mut m_curr = vec![NEG_INF; cols];
    let mut ix_curr = vec![NEG_INF; cols];
    let mut iy_curr = vec![NEG_INF; cols];

    // End-gap-free (semi-global) initialization keeps N/C-terminal overhangs unpenalized.
    m_prev[0] = 0.0;
    for j in 1..=n {
        iy_prev[j] = if j == 1 { -ge * 0.1 } else { iy_prev[j - 1] - ge * 0.1 };
        tb[j] = 2u8 << 4;
    }

    let mut row_scores = vec![0f32; n];
    let term_ge = ge * 0.1;

    for i in 1..=m {
        profile_score_row(
            &a.s3di_freq[i - 1],
            &a.aa_freq[i - 1],
            &b.s3di_pssm,
            &b.aa_pssm,
            0.0,
            &mut row_scores,
        );
        let occ_ai = a.occ[i - 1];

        let go_a = open_a[i - 1];
        let row_tb = &mut tb[i * cols..(i + 1) * cols];

        m_curr[0] = NEG_INF;
        iy_curr[0] = NEG_INF;
        ix_curr[0] = if i == 1 { -term_ge } else { ix_prev[0] - term_ge };
        row_tb[0] = 1u8 << 2;

        for j in 1..=n {
            let go_b = open_b[j - 1];
            let s = row_scores[j - 1] + net_bias * occ_ai * b.occ[j - 1];

            // M(i, j): match column i-1 of A with column j-1 of B.
            let pm = m_prev[j - 1];
            let pix = ix_prev[j - 1];
            let piy = iy_prev[j - 1];
            let (best_p, m_from) = if pm >= pix && pm >= piy {
                (pm, 0u8)
            } else if pix >= piy {
                (pix, 1u8)
            } else {
                (piy, 2u8)
            };
            m_curr[j] = best_p + s;

            // Ix(i, j): gap in B (advance i), terminal gap if j == n.
            let ext_x = if j == n { term_ge } else { ge };
            let op_x = if j == n { term_ge } else { go_b };
            let ix_from_m = m_prev[j] - op_x;
            let ix_from_ix = ix_prev[j] - ext_x;
            let (ix_val, ix_from) = if ix_from_m >= ix_from_ix {
                (ix_from_m, 0u8)
            } else {
                (ix_from_ix, 1u8)
            };
            ix_curr[j] = ix_val;

            // Iy(i, j): gap in A (advance j), terminal gap if i == m.
            let ext_y = if i == m { term_ge } else { ge };
            let op_y = if i == m { term_ge } else { go_a };
            let iy_from_m = m_curr[j - 1] - op_y;
            let iy_from_iy = iy_curr[j - 1] - ext_y;
            let (iy_val, iy_from) = if iy_from_m >= iy_from_iy {
                (iy_from_m, 0u8)
            } else {
                (iy_from_iy, 2u8)
            };
            iy_curr[j] = iy_val;

            row_tb[j] = m_from | (ix_from << 2) | (iy_from << 4);
        }

        std::mem::swap(&mut m_prev, &mut m_curr);
        std::mem::swap(&mut ix_prev, &mut ix_curr);
        std::mem::swap(&mut iy_prev, &mut iy_curr);
    }

    let mut i = m;
    let mut j = n;
    let mut state: u8 = if m_prev[n] >= ix_prev[n] && m_prev[n] >= iy_prev[n] {
        0
    } else if ix_prev[n] >= iy_prev[n] {
        1
    } else {
        2
    };

    // Each op encodes: 0 = match (i-1, j-1), 1 = gap in B (i-1, -), 2 = gap in A (-, j-1).
    let mut ops: Vec<u8> = Vec::with_capacity(m + n);
    while i > 0 || j > 0 {
        let code = tb[i * cols + j];
        match state {
            0 => {
                ops.push(0);
                let prev = code & 0x3;
                i -= 1;
                j -= 1;
                state = prev;
            }
            1 => {
                ops.push(1);
                let prev = (code >> 2) & 0x3;
                i -= 1;
                state = prev;
            }
            _ => {
                ops.push(2);
                let prev = (code >> 4) & 0x3;
                j -= 1;
                state = prev;
            }
        }
    }
    ops.reverse();

    let new_len = ops.len();
    let na = a.seq_ids.len();
    let nb = b.seq_ids.len();
    let mut seq_ids = Vec::with_capacity(na + nb);
    seq_ids.extend_from_slice(&a.seq_ids);
    seq_ids.extend_from_slice(&b.seq_ids);

    let mut aa_rows = vec![vec![GAP; new_len]; na + nb];
    let mut s3di_rows = vec![vec![GAP; new_len]; na + nb];

    let mut ai = 0usize;
    let mut bj = 0usize;
    for (col, &op) in ops.iter().enumerate() {
        if op == 0 || op == 1 {
            for r in 0..na {
                aa_rows[r][col] = a.aa_rows[r][ai];
                s3di_rows[r][col] = a.s3di_rows[r][ai];
            }
            ai += 1;
        }
        if op == 0 || op == 2 {
            for r in 0..nb {
                aa_rows[na + r][col] = b.aa_rows[r][bj];
                s3di_rows[na + r][col] = b.s3di_rows[r][bj];
            }
            bj += 1;
        }
    }

    build_profile(seq_ids, aa_rows, s3di_rows, sub, opts.wg)
}

fn pairwise_distance_matrix(db: &StructDb, opts: &MsaOpts) -> Vec<f64> {
    let n = db.n();
    let sub_aa_m = SubMatrix::blosum62(opts.bitfactor_aa);
    let sub_3di_m = SubMatrix::mat3di(opts.bitfactor_3di);
    let sub_aa = sub_aa_m.flat_i16();
    let sub_3di = sub_3di_m.flat_i16();

    let all_ptrs_aa: Vec<*const u8> = (0..n).map(|i| db.aa(i).as_ptr()).collect();
    let all_ptrs_3di: Vec<*const u8> = (0..n).map(|i| db.ss(i).as_ptr()).collect();
    let all_lens: Vec<i32> = (0..n).map(|i| db.aa(i).len() as i32).collect();

    // Compute upper-triangular rows (i, i..n) in parallel; collect deterministically by row index.
    let ptrs_aa_addr: Vec<usize> = all_ptrs_aa.iter().map(|&p| p as usize).collect();
    let ptrs_3di_addr: Vec<usize> = all_ptrs_3di.iter().map(|&p| p as usize).collect();

    let rows: Vec<Vec<i32>> = par_map(n, opts.threads, 1, |_tid, i| {
        let q_aa = db.aa(i);
        let q_3di = db.ss(i);
        let q_bias: Option<Vec<i16>> = if opts.comp_bias_corr {
            let mut b3 = Vec::new();
            let mut ba = Vec::new();
            sub_3di_m.local_bias_correction(q_3di, &mut b3, 1.0);
            sub_aa_m.local_bias_correction(q_aa, &mut ba, 1.0);
            Some(
                b3.iter()
                    .zip(ba.iter())
                    .map(|(&x, &y)| (x + y).round() as i16)
                    .collect(),
            )
        } else {
            None
        };
        let t_cnt = n - i;
        let t_aa: Vec<*const u8> = ptrs_aa_addr[i..n].iter().map(|&a| a as *const u8).collect();
        let t_3di: Vec<*const u8> = ptrs_3di_addr[i..n].iter().map(|&a| a as *const u8).collect();
        let t_lens = &all_lens[i..n];
        let mut scores = vec![0i32; t_cnt];
        sw_batch_scores(
            q_aa,
            q_3di,
            q_bias.as_deref(),
            &t_aa,
            &t_3di,
            t_lens,
            &sub_aa,
            &sub_3di,
            opts.sw_gap_open,
            opts.sw_gap_extend,
            &mut scores,
        );
        scores
    });

    let mut self_scores = vec![1.0f64; n];
    for i in 0..n {
        self_scores[i] = (rows[i][0].max(1)) as f64;
    }

    let mut dist = vec![0.0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let raw = rows[i][j - i].max(0) as f64;
            let denom = self_scores[i].min(self_scores[j]).max(1.0);
            let sim = (raw / denom).clamp(0.0, 1.0);
            let d = 1.0 - sim;
            dist[i * n + j] = d;
            dist[j * n + i] = d;
        }
    }
    dist
}

fn build_upgma_tree(n: usize, dist_in: &[f64]) -> GuideTree {
    if n == 1 {
        return GuideTree::Leaf(0);
    }
    let mut dist = dist_in.to_vec();
    let mut active = vec![true; n];
    let mut sizes = vec![1usize; n];
    let mut nodes: Vec<Option<GuideTree>> = (0..n).map(|i| Some(GuideTree::Leaf(i))).collect();

    for _step in 0..(n - 1) {
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best_d = f64::INFINITY;
        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in (i + 1)..n {
                if !active[j] {
                    continue;
                }
                let d = dist[i * n + j];
                if d < best_d {
                    best_d = d;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        let li = nodes[best_i].take().unwrap();
        let lj = nodes[best_j].take().unwrap();
        let si = sizes[best_i] as f64;
        let sj = sizes[best_j] as f64;
        let ssum = si + sj;
        for k in 0..n {
            if !active[k] || k == best_i || k == best_j {
                continue;
            }
            let dk = (si * dist[best_i * n + k] + sj * dist[best_j * n + k]) / ssum;
            dist[best_i * n + k] = dk;
            dist[k * n + best_i] = dk;
        }
        nodes[best_i] = Some(GuideTree::Node(Box::new(li), Box::new(lj)));
        sizes[best_i] += sizes[best_j];
        active[best_j] = false;
    }

    for node in nodes.into_iter().flatten() {
        return node;
    }
    GuideTree::Leaf(0)
}

fn parse_newick(s: &str, names: &[String]) -> Result<GuideTree, String> {
    let name_to_idx: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, nm)| (nm.as_str(), i))
        .collect();
    let bytes = s.trim().as_bytes();
    let mut pos = 0usize;

    fn parse_node(
        bytes: &[u8],
        pos: &mut usize,
        name_to_idx: &HashMap<&str, usize>,
    ) -> Result<GuideTree, String> {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos >= bytes.len() {
            return Err("unexpected end of Newick tree".to_string());
        }
        if bytes[*pos] == b'(' {
            *pos += 1;
            let mut children = Vec::new();
            loop {
                children.push(parse_node(bytes, pos, name_to_idx)?);
                while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if *pos < bytes.len() && bytes[*pos] == b',' {
                    *pos += 1;
                    continue;
                }
                if *pos < bytes.len() && bytes[*pos] == b')' {
                    *pos += 1;
                    break;
                }
                return Err(format!("expected ',' or ')' in Newick at byte {}", *pos));
            }
            // Skip optional internal label and branch length.
            while *pos < bytes.len() && !matches!(bytes[*pos], b',' | b')' | b';') {
                *pos += 1;
            }
            if children.is_empty() {
                return Err("empty internal node in Newick tree".to_string());
            }
            let mut iter = children.into_iter();
            let mut acc = iter.next().unwrap();
            for c in iter {
                acc = GuideTree::Node(Box::new(acc), Box::new(c));
            }
            Ok(acc)
        } else {
            let start = *pos;
            while *pos < bytes.len() && !matches!(bytes[*pos], b':' | b',' | b')' | b';') {
                *pos += 1;
            }
            let raw = std::str::from_utf8(&bytes[start..*pos])
                .map_err(|_| "invalid UTF-8 in Newick leaf label".to_string())?
                .trim();
            // Skip optional branch length.
            if *pos < bytes.len() && bytes[*pos] == b':' {
                while *pos < bytes.len() && !matches!(bytes[*pos], b',' | b')' | b';') {
                    *pos += 1;
                }
            }
            let &idx = name_to_idx
                .get(raw)
                .ok_or_else(|| format!("Newick leaf '{}' not found in input structures", raw))?;
            Ok(GuideTree::Leaf(idx))
        }
    }

    parse_node(bytes, &mut pos, &name_to_idx)
}

fn progressive_align(tree: &GuideTree, db: &StructDb, opts: &MsaOpts, sub: &SubF32) -> Profile {
    match tree {
        GuideTree::Leaf(idx) => single_profile(db, *idx, sub),
        GuideTree::Node(left, right) => {
            let pa = progressive_align(left, db, opts, sub);
            let pb = progressive_align(right, db, opts, sub);
            align_profiles(&pa, &pb, opts, sub)
        }
    }
}

/// Fast average pairwise C-alpha LDDT (thresholds 0.5, 1.0, 2.0, 4.0 Å; radius 15 Å)
/// across all aligned columns.
pub fn compute_msa_lddt(db: &StructDb, seq_ids: &[usize], aa_rows: &[Vec<u8>]) -> f64 {
    let k = seq_ids.len();
    if k < 2 || aa_rows.is_empty() {
        return 0.0;
    }
    let aln_len = aa_rows[0].len();
    if aln_len == 0 {
        return 0.0;
    }
    // Map (row, col) -> residue index in that structure's C-alpha array.
    let mut col_res: Vec<Vec<i32>> = vec![vec![-1; aln_len]; k];
    for r in 0..k {
        let mut idx = 0i32;
        for c in 0..aln_len {
            if aa_rows[r][c] != GAP {
                col_res[r][c] = idx;
                idx += 1;
            }
        }
    }

    const R_CUT2: f32 = 15.0 * 15.0;
    let mut col_sum = 0.0f64;
    let mut cols_used = 0usize;

    // Sample pairs uniformly if k is very large for fast refinement scoring.
    let max_pairs = 4096usize;
    let total_pairs = k * (k - 1) / 2;
    let stride = if total_pairs > max_pairs {
        (total_pairs + max_pairs - 1) / max_pairs
    } else {
        1
    };

    for c in 0..aln_len {
        let mut occupied: Vec<(usize, usize)> = Vec::with_capacity(k);
        for r in 0..k {
            let ri = col_res[r][c];
            if ri >= 0 {
                occupied.push((r, ri as usize));
            }
        }
        if occupied.len() < 2 {
            continue;
        }
        cols_used += 1;
        let mut preserved = 0u64;
        let mut total = 0u64;
        let mut pair_idx = 0usize;
        for a in 0..occupied.len() {
            let (ra, ia) = occupied[a];
            let ca_a = db.ca_coords(seq_ids[ra]);
            if ia >= ca_a.len() {
                continue;
            }
            let pa = ca_a[ia];
            for b in (a + 1)..occupied.len() {
                pair_idx += 1;
                if stride > 1 && (pair_idx % stride) != 0 {
                    continue;
                }
                let (rb, ib) = occupied[b];
                let ca_b = db.ca_coords(seq_ids[rb]);
                if ib >= ca_b.len() {
                    continue;
                }
                let pb = ca_b[ib];
                for c2 in 0..aln_len {
                    if c2 == c {
                        continue;
                    }
                    let ia2 = col_res[ra][c2];
                    let ib2 = col_res[rb][c2];
                    if ia2 < 0 || ib2 < 0 {
                        continue;
                    }
                    let (ia2u, ib2u) = (ia2 as usize, ib2 as usize);
                    if ia2u >= ca_a.len() || ib2u >= ca_b.len() {
                        continue;
                    }
                    let qa = ca_a[ia2u];
                    let dx_a = pa[0] - qa[0];
                    let dy_a = pa[1] - qa[1];
                    let dz_a = pa[2] - qa[2];
                    let d2_a = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a;
                    if d2_a >= R_CUT2 {
                        continue;
                    }
                    let qb = ca_b[ib2u];
                    let dx_b = pb[0] - qb[0];
                    let dy_b = pb[1] - qb[1];
                    let dz_b = pb[2] - qb[2];
                    let d_a = d2_a.sqrt();
                    let d_b = (dx_b * dx_b + dy_b * dy_b + dz_b * dz_b).sqrt();
                    let diff = (d_a - d_b).abs();
                    total += 4;
                    if diff < 0.5 {
                        preserved += 4;
                    } else if diff < 1.0 {
                        preserved += 3;
                    } else if diff < 2.0 {
                        preserved += 2;
                    } else if diff < 4.0 {
                        preserved += 1;
                    }
                }
            }
        }
        if total > 0 {
            col_sum += preserved as f64 / total as f64;
        }
    }
    if cols_used == 0 {
        0.0
    } else {
        col_sum / cols_used as f64
    }
}

fn strip_all_gap_cols(aa_rows: &mut [Vec<u8>], s3di_rows: &mut [Vec<u8>]) {
    if aa_rows.is_empty() {
        return;
    }
    let len = aa_rows[0].len();
    let mut keep = vec![false; len];
    let mut kept = 0usize;
    for c in 0..len {
        if aa_rows.iter().any(|r| r[c] != GAP) {
            keep[c] = true;
            kept += 1;
        }
    }
    if kept == len {
        return;
    }
    for row in aa_rows.iter_mut() {
        let mut nr = Vec::with_capacity(kept);
        for (c, &v) in row.iter().enumerate() {
            if keep[c] {
                nr.push(v);
            }
        }
        *row = nr;
    }
    for row in s3di_rows.iter_mut() {
        let mut nr = Vec::with_capacity(kept);
        for (c, &v) in row.iter().enumerate() {
            if keep[c] {
                nr.push(v);
            }
        }
        *row = nr;
    }
}

fn refine_profile(db: &StructDb, mut prof: Profile, opts: &MsaOpts, sub: &SubF32) -> (Profile, f64) {
    let k = prof.seq_ids.len();
    let mut best_lddt = compute_msa_lddt(db, &prof.seq_ids, &prof.aa_rows);
    if k < 3 || opts.refine_iters == 0 {
        return (prof, best_lddt);
    }
    let mut rng = if opts.refine_seed == 0 {
        0x9e37_79b9_7f4a_7c15u64
    } else {
        opts.refine_seed
    };
    let mut next_rand = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for _iter in 0..opts.refine_iters {
        let mut mask = vec![false; k];
        let mut na = 0usize;
        for m in &mut mask {
            if next_rand() & 1 == 0 {
                *m = true;
                na += 1;
            }
        }
        if na == 0 || na == k {
            mask[0] = true;
            mask[k - 1] = false;
        }
        let mut a_ids = Vec::new();
        let mut a_aa = Vec::new();
        let mut a_3di = Vec::new();
        let mut b_ids = Vec::new();
        let mut b_aa = Vec::new();
        let mut b_3di = Vec::new();
        for r in 0..k {
            if mask[r] {
                a_ids.push(prof.seq_ids[r]);
                a_aa.push(prof.aa_rows[r].clone());
                a_3di.push(prof.s3di_rows[r].clone());
            } else {
                b_ids.push(prof.seq_ids[r]);
                b_aa.push(prof.aa_rows[r].clone());
                b_3di.push(prof.s3di_rows[r].clone());
            }
        }
        strip_all_gap_cols(&mut a_aa, &mut a_3di);
        strip_all_gap_cols(&mut b_aa, &mut b_3di);
        let pa = build_profile(a_ids, a_aa, a_3di, sub, opts.wg);
        let pb = build_profile(b_ids, b_aa, b_3di, sub, opts.wg);
        let cand = align_profiles(&pa, &pb, opts, sub);
        let lddt = compute_msa_lddt(db, &cand.seq_ids, &cand.aa_rows);
        if lddt > best_lddt + 1e-6 {
            best_lddt = lddt;
            prof = cand;
        }
    }
    (prof, best_lddt)
}

pub fn run_structuremsa(db: &StructDb, opts: &MsaOpts) -> Result<MsaResult, String> {
    let n = db.n();
    if n == 0 {
        return Err("no valid protein structures provided".to_string());
    }
    let names: Vec<String> = (0..n).map(|i| db.names[i].clone()).collect();
    let sub = SubF32::from_opts(opts);

    if n == 1 {
        let p = single_profile(db, 0, &sub);
        let nw = GuideTree::Leaf(0).to_newick(&names);
        return Ok(MsaResult {
            aln_len: p.len,
            seq_ids: p.seq_ids,
            aa_rows: p.aa_rows,
            s3di_rows: p.s3di_rows,
            newick: nw,
            avg_lddt: None,
        });
    }

    let tree = if let Some(ref gt_path) = opts.guide_tree {
        let text = std::fs::read_to_string(gt_path)
            .map_err(|e| format!("failed to read guide tree '{}': {}", gt_path, e))?;
        parse_newick(&text, &names)?
    } else {
        if opts.verbosity >= 3 {
            eprintln!("Performing initial all vs all alignments");
        }
        let dist = pairwise_distance_matrix(db, opts);
        if opts.verbosity >= 3 {
            eprintln!("Generating guide tree");
        }
        build_upgma_tree(n, &dist)
    };

    let newick = tree.to_newick(&names);
    if opts.verbosity >= 3 {
        eprintln!("Begin progressive alignment");
    }
    let prof = progressive_align(&tree, db, opts, &sub);
    let (prof, avg_lddt) = if opts.refine_iters > 0 {
        let (p, score) = refine_profile(db, prof, opts, &sub);
        (p, Some(score))
    } else {
        (prof, None)
    };

    let aln_len = if prof.aa_rows.is_empty() {
        0
    } else {
        prof.aa_rows[0].len()
    };

    Ok(MsaResult {
        seq_ids: prof.seq_ids,
        aa_rows: prof.aa_rows,
        s3di_rows: prof.s3di_rows,
        newick,
        aln_len,
        avg_lddt,
    })
}

fn write_fasta(path: &Path, db: &StructDb, seq_ids: &[usize], rows: &[Vec<u8>]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {}", parent.display(), e))?;
        }
    }
    let f = File::create(path)
        .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    let mut line = Vec::with_capacity(rows.first().map_or(0, |r| r.len()) + 2);
    for (&id, row) in seq_ids.iter().zip(rows.iter()) {
        w.write_all(b">")
            .and_then(|_| w.write_all(db.names[id].as_bytes()))
            .and_then(|_| w.write_all(b"\n"))
            .map_err(|e| format!("write failed '{}': {}", path.display(), e))?;
        line.clear();
        for &v in row {
            if v == GAP {
                line.push(b'-');
            } else if (v as usize) < ALPH {
                line.push(NUM2AA[v as usize]);
            } else {
                line.push(b'X');
            }
        }
        line.push(b'\n');
        w.write_all(&line)
            .map_err(|e| format!("write failed '{}': {}", path.display(), e))?;
    }
    w.flush()
        .map_err(|e| format!("flush failed '{}': {}", path.display(), e))
}

pub fn write_msa_outputs(out_prefix: &str, db: &StructDb, res: &MsaResult) -> Result<(), String> {
    let aa_path = format!("{}_aa.fa", out_prefix);
    let s3di_path = format!("{}_3di.fa", out_prefix);
    let nw_path = format!("{}.nw", out_prefix);

    write_fasta(Path::new(&aa_path), db, &res.seq_ids, &res.aa_rows)?;
    write_fasta(Path::new(&s3di_path), db, &res.seq_ids, &res.s3di_rows)?;
    let mut nw_file = File::create(&nw_path)
        .map_err(|e| format!("failed to create '{}': {}", nw_path, e))?;
    nw_file
        .write_all(res.newick.as_bytes())
        .and_then(|_| nw_file.write_all(b"\n"))
        .map_err(|e| format!("write failed '{}': {}", nw_path, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newick_round_trip() {
        let names = vec!["a".to_string(), "b".to_string(), "c".to_string(), "d".to_string()];
        let dist = [
            0.0, 0.1, 0.8, 0.9, //
            0.1, 0.0, 0.85, 0.92, //
            0.8, 0.85, 0.0, 0.2, //
            0.9, 0.92, 0.2, 0.0, //
        ];
        let tree = build_upgma_tree(4, &dist);
        let nw = tree.to_newick(&names);
        assert_eq!(nw, "((a,b),(c,d));");
        let parsed = parse_newick(&nw, &names).expect("parse newick");
        assert_eq!(parsed.to_newick(&names), nw);
    }
}

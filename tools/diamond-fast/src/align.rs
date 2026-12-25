//! Exact banded affine-gap Smith-Waterman traceback, alignment statistics, filtering,
//! and DIAMOND-compatible tabular (`--outfmt 6`) formatting.

use std::fmt::Write as _;

use crate::scoring::{KaParams, AA_CHARS, AA_CODE_MASK};

/// Pre-merged ungapped candidate hit emitted by CPU SIMD or CUDA GPU Stage 1.
/// Carries `(best_score, best_diag)` plus `(d_lo, d_hi)` over strong hits (`score >= strong_cutoff`)
/// so per-target associative merging in L1/SMEM is 100% order-independent (CPU == GPU bit-exact).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UngappedHit {
    pub qid: u32,   // local query index within batch
    pub tid: u32,   // target index
    pub diag: i32,  // canonical best diagonal (q_anchor - t_anchor)
    pub d_lo: i32,  // min diagonal among strong hits (or diag if none)
    pub d_hi: i32,  // max diagonal among strong hits (or diag if none)
    pub score: i32, // max ungapped X-drop score
}

/// Deduplicated candidate pair for Stage 2 banded Smith-Waterman.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwTask {
    pub qid: u32,        // local query index within batch
    pub tid: u32,        // target index
    pub center_diag: i32, // q - t
    pub band_half: i32,  // half-width W (band covers [center_diag - W, center_diag + W])
}

/// Score-only Stage 2 result (computed identically on CPU SIMD and CUDA GPU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwScoreResult {
    pub score: i32,
    pub q_end: i32, // 0-based inclusive end in query
    pub t_end: i32, // 0-based inclusive end in target
    pub pad: i32,
}

/// Complete traced alignment ready for filtering and output formatting.
#[derive(Clone, Debug)]
pub struct Alignment {
    pub qid: usize,
    pub tid: usize,
    pub raw_score: i32,
    pub bitscore: f64,
    pub evalue: f64,
    pub pident: f64,
    pub aln_len: u32,
    pub nident: u32,
    pub mismatch: u32,
    pub gapopen: u32,
    pub gaps: u32,
    pub positive: u32,
    pub qstart: u32, // 1-based inclusive
    pub qend: u32,   // 1-based inclusive
    pub sstart: u32, // 1-based inclusive
    pub send: u32,   // 1-based inclusive
    pub qlen: u32,
    pub slen: u32,
    pub cigar: String,
    pub qseq: String,
    pub sseq: String,
}

/// Supported `--outfmt 6` columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutCol {
    Qseqid,
    Sseqid,
    Pident,
    Length,
    Mismatch,
    Gapopen,
    Qstart,
    Qend,
    Sstart,
    Send,
    Evalue,
    Bitscore,
    Qlen,
    Slen,
    Qcovhsp,
    Scovhsp,
    Cigar,
    Qtitle,
    Stitle,
    Nident,
    Positive,
    Ppos,
    Gaps,
    Score,
    Qseq,
    Sseq,
}

pub const DEFAULT_OUTFMT6_COLS: &[OutCol] = &[
    OutCol::Qseqid,
    OutCol::Sseqid,
    OutCol::Pident,
    OutCol::Length,
    OutCol::Mismatch,
    OutCol::Gapopen,
    OutCol::Qstart,
    OutCol::Qend,
    OutCol::Sstart,
    OutCol::Send,
    OutCol::Evalue,
    OutCol::Bitscore,
];

impl OutCol {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "qseqid" => Ok(OutCol::Qseqid),
            "sseqid" => Ok(OutCol::Sseqid),
            "pident" => Ok(OutCol::Pident),
            "length" => Ok(OutCol::Length),
            "mismatch" => Ok(OutCol::Mismatch),
            "gapopen" => Ok(OutCol::Gapopen),
            "qstart" => Ok(OutCol::Qstart),
            "qend" => Ok(OutCol::Qend),
            "sstart" => Ok(OutCol::Sstart),
            "send" => Ok(OutCol::Send),
            "evalue" => Ok(OutCol::Evalue),
            "bitscore" => Ok(OutCol::Bitscore),
            "qlen" => Ok(OutCol::Qlen),
            "slen" => Ok(OutCol::Slen),
            "qcovhsp" => Ok(OutCol::Qcovhsp),
            "scovhsp" => Ok(OutCol::Scovhsp),
            "cigar" => Ok(OutCol::Cigar),
            "qtitle" => Ok(OutCol::Qtitle),
            "stitle" => Ok(OutCol::Stitle),
            "nident" => Ok(OutCol::Nident),
            "positive" => Ok(OutCol::Positive),
            "ppos" => Ok(OutCol::Ppos),
            "gaps" => Ok(OutCol::Gaps),
            "score" => Ok(OutCol::Score),
            "qseq" => Ok(OutCol::Qseq),
            "sseq" => Ok(OutCol::Sseq),
            _ => Err(format!("unsupported --outfmt 6 column: {name}")),
        }
    }
}

/// Deterministically deduplicate raw ungapped hits (from CPU or GPU in any order) into
/// canonical `SwTask`s sorted by `(qid, tid)`, retaining at most `max_per_query` top
/// target candidates per query ranked by `(-best_ungapped_score, tid)`.
pub fn deduplicate_hits(hits: &mut [UngappedHit], base_band: i32) -> Vec<SwTask> {
    deduplicate_hits_capped(hits, base_band, usize::MAX)
}

pub fn deduplicate_hits_capped(
    hits: &mut [UngappedHit],
    base_band: i32,
    max_per_query: usize,
) -> Vec<SwTask> {
    deduplicate_hits_capped_threads(hits, base_band, max_per_query, 1)
}

#[inline]
fn dedup_query_bucket(
    bucket: &mut [UngappedHit],
    base_band: i32,
    max_per_query: usize,
    out: &mut Vec<SwTask>,
) {
    if bucket.is_empty() {
        return;
    }
    bucket.sort_unstable_by(|a, b| {
        a.tid
            .cmp(&b.tid)
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.diag.cmp(&b.diag))
    });

    let mut q_cands: Vec<(i32, SwTask)> = Vec::new();
    let mut i = 0usize;
    let qid = bucket[0].qid;
    while i < bucket.len() {
        let tid = bucket[i].tid;
        let best_score = bucket[i].score;
        let best_diag = bucket[i].diag;
        let mut d_lo = bucket[i].d_lo;
        let mut d_hi = bucket[i].d_hi;
        let mut j = i + 1;
        while j < bucket.len() && bucket[j].tid == tid {
            if bucket[j].d_lo < d_lo {
                d_lo = bucket[j].d_lo;
            }
            if bucket[j].d_hi > d_hi {
                d_hi = bucket[j].d_hi;
            }
            j += 1;
        }
        // Clamp extreme repeat-induced diagonal spreads safely around best_diag
        if d_lo > d_hi || d_hi.saturating_sub(d_lo) > 440 {
            d_lo = best_diag;
            d_hi = best_diag;
        }
        let center_diag = d_lo + (d_hi - d_lo) / 2;
        let half_span = (d_hi - d_lo + 1) / 2 + 24;
        let band_half = half_span.clamp(base_band, 256);
        q_cands.push((
            best_score,
            SwTask {
                qid,
                tid,
                center_diag,
                band_half,
            },
        ));
        i = j;
    }
    if q_cands.len() > max_per_query {
        q_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.tid.cmp(&b.1.tid)));
        q_cands.truncate(max_per_query);
        q_cands.sort_unstable_by(|a, b| a.1.tid.cmp(&b.1.tid));
    }
    for (_, tk) in q_cands {
        out.push(tk);
    }
}

pub fn deduplicate_hits_capped_threads(
    hits: &mut [UngappedHit],
    base_band: i32,
    max_per_query: usize,
    threads: usize,
) -> Vec<SwTask> {
    if hits.is_empty() {
        return Vec::new();
    }
    if hits.len() < 16384 || threads <= 1 {
        hits.sort_unstable_by(|a, b| {
            a.qid
                .cmp(&b.qid)
                .then_with(|| a.tid.cmp(&b.tid))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.diag.cmp(&b.diag))
        });
        let mut tasks = Vec::with_capacity(hits.len().min(65536));
        let mut i = 0usize;
        while i < hits.len() {
            let qid = hits[i].qid;
            let mut j = i + 1;
            while j < hits.len() && hits[j].qid == qid {
                j += 1;
            }
            dedup_query_bucket(&mut hits[i..j], base_band, max_per_query, &mut tasks);
            i = j;
        }
        return tasks;
    }

    // Two-pass O(N) counting bucket scatter by `qid` followed by parallel per-query dedup.
    let mut max_qid = 0u32;
    for h in hits.iter() {
        if h.qid > max_qid {
            max_qid = h.qid;
        }
    }
    let nq = (max_qid as usize) + 1;
    let mut counts = vec![0usize; nq];
    for h in hits.iter() {
        counts[h.qid as usize] += 1;
    }
    let mut offsets = vec![0usize; nq + 1];
    for q in 0..nq {
        offsets[q + 1] = offsets[q] + counts[q];
    }
    let mut cursor = offsets[..nq].to_vec();
    let mut scattered = vec![UngappedHit::default(); hits.len()];
    for &h in hits.iter() {
        let dst = cursor[h.qid as usize];
        cursor[h.qid as usize] += 1;
        scattered[dst] = h;
    }

    let nw = threads.min(nq.max(1));
    let chunk = nq.div_ceil(nw);
    let base_ptr = scattered.as_mut_ptr() as usize;
    let parts: Vec<Vec<SwTask>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..nw)
            .map(|t| {
                let lo_q = t * chunk;
                let hi_q = (lo_q + chunk).min(nq);
                let offsets = &offsets;
                sc.spawn(move || {
                    let mut local = Vec::new();
                    for q in lo_q..hi_q {
                        let a = offsets[q];
                        let b = offsets[q + 1];
                        if a < b {
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr as *mut UngappedHit).add(a),
                                    b - a,
                                )
                            };
                            dedup_query_bucket(slice, base_band, max_per_query, &mut local);
                        }
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut tasks = Vec::with_capacity(total);
    for p in parts {
        tasks.extend_from_slice(&p);
    }
    tasks
}

/// Exact banded affine-gap Smith-Waterman traceback matching the exact Stage 2 banded DP
/// recurrence (`gap_open` penalty for opening + `gap_extend` per residue: gap of length `k`
/// costs `gap_open + k * gap_extend`, matching BLAST/DIAMOND convention).
///
/// `max_q_end`: if `Some(qe)`, stops forward DP at row `qe` (exact max row known from Stage 2).
/// `tb_scratch`: reusable caller scratch buffer to avoid per-hit heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn banded_sw_traceback(
    q: &[u8],
    q_bias: &[i8],
    t: &[u8],
    center_diag: i32,
    band_half: i32,
    max_q_end: Option<i32>,
    tb_scratch: &mut Vec<u8>,
    mat32: &[i8; 32 * 32],
    ka: &KaParams,
    db_letters: u64,
    qid: usize,
    tid: usize,
    need_cigar: bool,
    need_seqs: bool,
) -> Option<Alignment> {
    let qlen = q.len() as i32;
    let tlen = t.len() as i32;
    if qlen == 0 || tlen == 0 {
        return None;
    }
    let bh = band_half.min(256);
    let bw = (2 * bh + 1) as usize;
    let g_open_ext = ka.gap_open + ka.gap_extend;
    let g_ext = ka.gap_extend;
    const NEG_INF: i32 = -1_000_000_000;

    let i_start = (center_diag - bh).max(0);
    let mut i_end = ((tlen - 1) + center_diag + bh).min(qlen - 1);
    if let Some(qe) = max_q_end {
        if qe >= i_start && qe < i_end {
            i_end = qe;
        }
    }
    if i_start > i_end {
        return None;
    }
    let nrows = (i_end - i_start + 1) as usize;
    let need_tb = nrows * bw;
    if tb_scratch.len() < need_tb {
        tb_scratch.resize(need_tb, 0u8);
    }
    let tb = &mut tb_scratch[..need_tb];

    let mut h_buf0 = [0i32; 520];
    let mut h_buf1 = [0i32; 520];
    let mut f_buf0 = [NEG_INF; 520];
    let mut f_buf1 = [NEG_INF; 520];
    let mut h_prev = &mut h_buf0[..bw];
    let mut h_curr = &mut h_buf1[..bw];
    let mut f_prev = &mut f_buf0[..bw];
    let mut f_curr = &mut f_buf1[..bw];

    let mut best_score = 0i32;
    let mut best_i = -1i32;
    let mut best_j = -1i32;

    for i in i_start..=i_end {
        let j_min = i - center_diag - bh;
        let j_lo = j_min.max(0);
        let j_hi = (i - center_diag + bh).min(tlen - 1);
        let qa = (q[i as usize] & AA_CODE_MASK) as usize;
        let qb = q_bias[i as usize] as i32;
        let row_mat = &mat32[qa * 32..qa * 32 + 32];
        let row_idx = (i - i_start) as usize;
        let tb_row = &mut tb[row_idx * bw..(row_idx + 1) * bw];

        let mut e_val = NEG_INF;
        let b_lo = (j_lo - j_min) as usize;
        let b_hi = (j_hi - j_min) as usize;
        for b in 0..b_lo {
            h_curr[b] = 0;
            f_curr[b] = NEG_INF;
        }
        for b in (b_hi + 1)..bw {
            h_curr[b] = 0;
            f_curr[b] = NEG_INF;
        }

        for j in j_lo..=j_hi {
            let b = (j - j_min) as usize;
            let diag_h = if i > 0 && j > 0 { h_prev[b] } else { 0 };
            let m_score = diag_h + (row_mat[(t[j as usize] & AA_CODE_MASK) as usize] as i32 - qb);

            let (f_val, f_ext_bit) = if i > 0 && b + 1 < bw {
                let open = h_prev[b + 1] - g_open_ext;
                let ext = f_prev[b + 1] - g_ext;
                if ext >= open {
                    (ext, 8u8)
                } else {
                    (open, 0u8)
                }
            } else {
                (NEG_INF, 0u8)
            };
            f_curr[b] = f_val;

            let (new_e, e_ext_bit) = if j > j_lo {
                let open = h_curr[b - 1] - g_open_ext;
                let ext = e_val - g_ext;
                if ext >= open {
                    (ext, 4u8)
                } else {
                    (open, 0u8)
                }
            } else {
                (NEG_INF, 0u8)
            };
            e_val = new_e;

            let mut h = 0i32;
            let mut src = 0u8;
            if m_score > h {
                h = m_score;
                src = 1;
            }
            if e_val > h {
                h = e_val;
                src = 2;
            }
            if f_val > h {
                h = f_val;
                src = 3;
            }
            h_curr[b] = h;
            tb_row[b] = src | e_ext_bit | f_ext_bit;

            if h > best_score {
                best_score = h;
                best_i = i;
                best_j = j;
            }
        }
        std::mem::swap(&mut h_prev, &mut h_curr);
        std::mem::swap(&mut f_prev, &mut f_curr);
    }

    if best_score <= 0 || best_i < 0 || best_j < 0 {
        return None;
    }

    // Traceback from (best_i, best_j) until state == 0.
    let mut ops: Vec<u8> = Vec::with_capacity(((best_i + best_j) as usize).min(4096));
    let mut ci = best_i;
    let mut cj = best_j;
    let mut state = 0u8; // 0 = H, 1 = E (D), 2 = F (I)
    let mut q_start_0 = best_i;
    let mut t_start_0 = best_j;

    while ci >= i_start && cj >= 0 {
        let j_min = ci - center_diag - bh;
        let b = cj - j_min;
        if b < 0 || (b as usize) >= bw {
            break;
        }
        let code = tb[((ci - i_start) as usize) * bw + (b as usize)];
        match state {
            0 => {
                let src = code & 3;
                if src == 0 {
                    break;
                }
                q_start_0 = ci;
                t_start_0 = cj;
                match src {
                    1 => {
                        ops.push(b'M');
                        ci -= 1;
                        cj -= 1;
                    }
                    2 => {
                        ops.push(b'D');
                        state = if (code & 4) != 0 { 1 } else { 0 };
                        cj -= 1;
                    }
                    _ => {
                        ops.push(b'I');
                        state = if (code & 8) != 0 { 2 } else { 0 };
                        ci -= 1;
                    }
                }
            }
            1 => {
                // Continuing E (D: consumes target)
                q_start_0 = ci;
                t_start_0 = cj;
                ops.push(b'D');
                state = if (code & 4) != 0 { 1 } else { 0 };
                cj -= 1;
            }
            _ => {
                // Continuing F (I: consumes query)
                q_start_0 = ci;
                t_start_0 = cj;
                ops.push(b'I');
                state = if (code & 8) != 0 { 2 } else { 0 };
                ci -= 1;
            }
        }
    }

    if ops.is_empty() {
        return None;
    }
    ops.reverse();

    // Compute exact alignment stats, CIGAR, and optional gapped sequences.
    let mut nident = 0u32;
    let mut mismatch = 0u32;
    let mut gapopen = 0u32;
    let mut gaps = 0u32;
    let mut positive = 0u32;
    let mut qi = q_start_0 as usize;
    let mut tj = t_start_0 as usize;
    let mut prev_op = 0u8;

    let mut qseq = if need_seqs {
        String::with_capacity(ops.len())
    } else {
        String::new()
    };
    let mut sseq = if need_seqs {
        String::with_capacity(ops.len())
    } else {
        String::new()
    };

    for &op in &ops {
        match op {
            b'M' => {
                let qa = (q[qi] & AA_CODE_MASK) as usize;
                let ta = (t[tj] & AA_CODE_MASK) as usize;
                if qa == ta && qa < 22 {
                    nident += 1;
                    positive += 1;
                } else {
                    mismatch += 1;
                    if mat32[qa * 32 + ta] > 0 {
                        positive += 1;
                    }
                }
                if need_seqs {
                    qseq.push(AA_CHARS[qa.min(23)] as char);
                    sseq.push(AA_CHARS[ta.min(23)] as char);
                }
                qi += 1;
                tj += 1;
            }
            b'D' => {
                if prev_op != b'D' {
                    gapopen += 1;
                }
                gaps += 1;
                if need_seqs {
                    let ta = (t[tj] & AA_CODE_MASK) as usize;
                    qseq.push('-');
                    sseq.push(AA_CHARS[ta.min(23)] as char);
                }
                tj += 1;
            }
            _ => {
                if prev_op != b'I' {
                    gapopen += 1;
                }
                gaps += 1;
                if need_seqs {
                    let qa = (q[qi] & AA_CODE_MASK) as usize;
                    qseq.push(AA_CHARS[qa.min(23)] as char);
                    sseq.push('-');
                }
                qi += 1;
            }
        }
        prev_op = op;
    }

    let aln_len = ops.len() as u32;
    let pident = (nident as f64) * 100.0 / (aln_len as f64);

    let cigar = if need_cigar {
        let mut s = String::with_capacity(32);
        let mut idx = 0;
        while idx < ops.len() {
            let op = ops[idx];
            let mut cnt = 1usize;
            while idx + cnt < ops.len() && ops[idx + cnt] == op {
                cnt += 1;
            }
            let _ = write!(s, "{cnt}{}", op as char);
            idx += cnt;
        }
        s
    } else {
        String::new()
    };

    let bitscore = ka.bitscore(best_score);
    let evalue = ka.evalue(best_score, q.len(), db_letters);

    Some(Alignment {
        qid,
        tid,
        raw_score: best_score,
        bitscore,
        evalue,
        pident,
        aln_len,
        nident,
        mismatch,
        gapopen,
        gaps,
        positive,
        qstart: (q_start_0 + 1) as u32,
        qend: (best_i + 1) as u32,
        sstart: (t_start_0 + 1) as u32,
        send: (best_j + 1) as u32,
        qlen: q.len() as u32,
        slen: t.len() as u32,
        cigar,
        qseq,
        sseq,
    })
}

/// Format an E-value matching DIAMOND 2.1.24 tabular output (`3.98e-08`, `1.02e-04`, `0.0`).
pub fn fmt_evalue(e: f64, buf: &mut String) {
    if e < 1e-308 || e == 0.0 {
        buf.push_str("0.0");
        return;
    }
    let exp = e.log10().floor() as i32;
    let mant = e / 10f64.powi(exp);
    // Guard rounding 9.995 -> 10.00
    let (mant, exp) = if mant >= 9.995 {
        (1.0, exp + 1)
    } else {
        (mant, exp)
    };
    if exp < 0 {
        let _ = write!(buf, "{mant:.2}e-{:02}", -exp);
    } else {
        let _ = write!(buf, "{mant:.2}e+{:02}", exp);
    }
}

/// Format a bitscore matching DIAMOND 2.1.24 (`62.4` if `< 100`, `767` if `>= 100`).
pub fn fmt_bitscore(b: f64, buf: &mut String) {
    if b >= 99.95 {
        let _ = write!(buf, "{b:.0}");
    } else {
        let _ = write!(buf, "{b:.1}");
    }
}

/// Format one alignment row into `out` according to `cols`.
pub fn format_row(
    aln: &Alignment,
    cols: &[OutCol],
    qseqid: &str,
    sseqid: &str,
    qtitle: &str,
    stitle: &str,
    out: &mut String,
) {
    for (ci, &col) in cols.iter().enumerate() {
        if ci > 0 {
            out.push('\t');
        }
        match col {
            OutCol::Qseqid => out.push_str(qseqid),
            OutCol::Sseqid => out.push_str(sseqid),
            OutCol::Pident => {
                let _ = write!(out, "{:.1}", aln.pident);
            }
            OutCol::Length => {
                let _ = write!(out, "{}", aln.aln_len);
            }
            OutCol::Mismatch => {
                let _ = write!(out, "{}", aln.mismatch);
            }
            OutCol::Gapopen => {
                let _ = write!(out, "{}", aln.gapopen);
            }
            OutCol::Qstart => {
                let _ = write!(out, "{}", aln.qstart);
            }
            OutCol::Qend => {
                let _ = write!(out, "{}", aln.qend);
            }
            OutCol::Sstart => {
                let _ = write!(out, "{}", aln.sstart);
            }
            OutCol::Send => {
                let _ = write!(out, "{}", aln.send);
            }
            OutCol::Evalue => fmt_evalue(aln.evalue, out),
            OutCol::Bitscore => fmt_bitscore(aln.bitscore, out),
            OutCol::Qlen => {
                let _ = write!(out, "{}", aln.qlen);
            }
            OutCol::Slen => {
                let _ = write!(out, "{}", aln.slen);
            }
            OutCol::Qcovhsp => {
                let cov = (aln.qend - aln.qstart + 1) as f64 * 100.0 / (aln.qlen.max(1) as f64);
                let _ = write!(out, "{cov:.1}");
            }
            OutCol::Scovhsp => {
                let cov = (aln.send - aln.sstart + 1) as f64 * 100.0 / (aln.slen.max(1) as f64);
                let _ = write!(out, "{cov:.1}");
            }
            OutCol::Cigar => out.push_str(&aln.cigar),
            OutCol::Qtitle => out.push_str(qtitle),
            OutCol::Stitle => out.push_str(stitle),
            OutCol::Nident => {
                let _ = write!(out, "{}", aln.nident);
            }
            OutCol::Positive => {
                let _ = write!(out, "{}", aln.positive);
            }
            OutCol::Ppos => {
                let ppos = (aln.positive as f64) * 100.0 / (aln.aln_len.max(1) as f64);
                let _ = write!(out, "{ppos:.1}");
            }
            OutCol::Gaps => {
                let _ = write!(out, "{}", aln.gaps);
            }
            OutCol::Score => {
                let _ = write!(out, "{}", aln.raw_score);
            }
            OutCol::Qseq => out.push_str(&aln.qseq),
            OutCol::Sseq => out.push_str(&aln.sseq),
        }
    }
    out.push('\n');
}

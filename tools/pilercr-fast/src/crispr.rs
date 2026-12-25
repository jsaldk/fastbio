//! Clean-room PILER-CR array extraction:
//! pile clustering -> hit graph chains -> boundary refinement -> terminal repeat rescue
//! -> multiple-alignment consensus -> CRISPR specificity & complexity filtering.

use crate::align::{
    build_msa_ascii, find_local_self_hits_with_scratch, pairwise_identity_packed_with_scratch,
    semi_global_find_packed_with_scratch, AlignScratch,
};
use crate::cli::Config;
use crate::fasta::{decode_base, decode_slice};

#[derive(Clone, Debug)]
pub struct RepeatCopy {
    /// 0-based start coordinate on contig
    pub pos: usize,
    /// Ungapped nucleotide length on contig
    pub seq_len: usize,
    /// Aligned row against array consensus (ASCII: A/C/G/T/N/-)
    pub aligned: Vec<u8>,
    /// Identity percentage against consensus (0.0..=100.0)
    pub pct_id: f64,
    /// Spacer length to next repeat (None for last repeat)
    pub spacer_len: Option<usize>,
    /// Left 10 bp flank (may be shorter near contig start)
    pub left_flank: String,
    /// Spacer sequence (or right 10 bp flank for last repeat)
    pub spacer_or_right_flank: String,
}

#[derive(Clone, Debug)]
pub struct CrisprArray {
    pub contig_idx: usize,
    /// 0-based start on contig (first repeat pos)
    pub start: usize,
    /// 0-based exclusive end on contig (last repeat end)
    pub end: usize,
    /// Aligned consensus (may contain '-' if majority is gap in an insertion column)
    pub consensus_aligned: Vec<u8>,
    /// Ungapped consensus (ASCII A/C/G/T/N)
    pub consensus_ungapped: Vec<u8>,
    /// Rounded average repeat length (aligned width / avg ungapped)
    pub avg_repeat_len: usize,
    /// Rounded average spacer length
    pub avg_spacer_len: usize,
    /// Repeat copies in ascending coordinate order
    pub copies: Vec<RepeatCopy>,
    /// Quality score for overlap resolution
    pub score: f64,
}

#[derive(Clone, Copy, Debug)]
struct Image {
    lo: usize,
    hi: usize,
    hit_idx: usize,
    is_b: bool,
}

#[derive(Clone, Debug)]
struct Pile {
    lo: usize,
    hi: usize,
    /// Representative repeat coordinates (median of constituent images)
    rep_lo: usize,
    rep_hi: usize,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Choose provably lossless exact seed run length & verification parameters for Stage 1 & 2.
pub fn scan_params(cfg: &Config) -> (u32, u32, u32, u32, u32) {
    let min_hit = cfg.min_hit_length.min(cfg.min_repeat).max(4);
    let d_min = (cfg.min_repeat + cfg.min_spacer).saturating_sub(2).max(8) as u32;
    let d_max = (cfg.max_repeat + cfg.max_spacer + 2) as u32;

    // Pigeonhole exact run length guarantee across all lengths >= min_hit at min_id:
    // At min_hit >= 16, min_id >= 0.92: <= 1 diff in 16bp -> exact run >= 8.
    let seed_k: u32 = if min_hit >= 16 && cfg.min_id >= 0.92 {
        8
    } else if min_hit >= 16 && cfg.min_id >= 0.88 {
        6
    } else if (min_hit >= 16 && cfg.min_id >= 0.85) || (min_hit >= 12 && cfg.min_id >= 0.88) {
        5
    } else {
        4
    };

    let verify_len = min_hit.min(16) as u32;
    // Exact pigeonhole bound on a 16-bp subwindow:
    // At min_id=0.94, any alignment >= 16bp has a 16-bp window with <= 1 edit (>= 15 matches).
    let mut verify_min = (verify_len as f64 * cfg.min_id).floor() as u32;
    if verify_min >= verify_len && cfg.min_id < 0.999 {
        verify_min = verify_len - 1;
    }
    if verify_min < seed_k {
        verify_min = seed_k;
    }
    if verify_min > verify_len {
        verify_min = verify_len;
    }
    (d_min, d_max, seed_k, verify_len, verify_min)
}

/// Detect all CRISPR arrays inside a candidate region `[region_start, region_end)` of `contig`.
pub fn detect_arrays_in_region(
    contig: &[u8],
    contig_idx: usize,
    region_start: usize,
    region_end: usize,
    cfg: &Config,
) -> Vec<CrisprArray> {
    let mut scratch = AlignScratch::new();
    detect_arrays_in_region_with_scratch(contig, contig_idx, region_start, region_end, cfg, &mut scratch)
}

pub fn detect_arrays_in_region_with_scratch(
    contig: &[u8],
    contig_idx: usize,
    region_start: usize,
    region_end: usize,
    cfg: &Config,
    scratch: &mut AlignScratch,
) -> Vec<CrisprArray> {
    let region = &contig[region_start..region_end];
    let (d_min, d_max, seed_k, _, _) = scan_params(cfg);
    let min_hit_len = cfg.min_hit_length.min(cfg.min_repeat).max(4);

    let hits = find_local_self_hits_with_scratch(
        region,
        d_min as usize,
        d_max as usize,
        seed_k as usize,
        min_hit_len,
        cfg.max_repeat,
        cfg.min_id,
        scratch,
    );
    if hits.is_empty() {
        return Vec::new();
    }

    // Step 1: Convert hits to images and cluster overlapping images into Piles
    let mut images: Vec<Image> = Vec::with_capacity(hits.len() * 2);
    for (hi_idx, h) in hits.iter().enumerate() {
        images.push(Image {
            lo: h.a_lo,
            hi: h.a_hi,
            hit_idx: hi_idx,
            is_b: false,
        });
        images.push(Image {
            lo: h.b_lo,
            hi: h.b_hi,
            hit_idx: hi_idx,
            is_b: true,
        });
    }
    images.sort_by(|x, y| x.lo.cmp(&y.lo).then(x.hi.cmp(&y.hi)));

    let mut piles: Vec<Pile> = Vec::new();
    let mut hit_pile_a = vec![usize::MAX; hits.len()];
    let mut hit_pile_b = vec![usize::MAX; hits.len()];

    let mut cur_lo = images[0].lo;
    let mut cur_hi = images[0].hi;
    let mut cur_los: Vec<usize> = vec![images[0].lo];
    let mut cur_his: Vec<usize> = vec![images[0].hi];
    let mut cur_refs: Vec<(usize, bool)> = vec![(images[0].hit_idx, images[0].is_b)];

    let flush_pile = |piles: &mut Vec<Pile>,
                      hit_pile_a: &mut [usize],
                      hit_pile_b: &mut [usize],
                      lo: usize,
                      hi: usize,
                      los: &mut Vec<usize>,
                      his: &mut Vec<usize>,
                      refs: &mut Vec<(usize, bool)>| {
        los.sort_unstable();
        his.sort_unstable();
        let rep_lo = los[los.len() / 2];
        let rep_hi = his[his.len() / 2];
        let pid = piles.len();
        piles.push(Pile {
            lo,
            hi,
            rep_lo,
            rep_hi,
        });
        for &(hidx, is_b) in refs.iter() {
            if is_b {
                hit_pile_b[hidx] = pid;
            } else {
                hit_pile_a[hidx] = pid;
            }
        }
        los.clear();
        his.clear();
        refs.clear();
    };

    for img in images.iter().skip(1) {
        let ovl = cur_hi.saturating_sub(img.lo);
        let min_len = (cur_hi - cur_lo).min(img.hi - img.lo);
        // Merge if substantial overlap (>= 4 bp or >= 25% of shorter image)
        if ovl > 0 && (ovl >= 4 || ovl * 4 >= min_len) {
            if img.hi > cur_hi {
                cur_hi = img.hi;
            }
            cur_los.push(img.lo);
            cur_his.push(img.hi);
            cur_refs.push((img.hit_idx, img.is_b));
        } else {
            flush_pile(
                &mut piles,
                &mut hit_pile_a,
                &mut hit_pile_b,
                cur_lo,
                cur_hi,
                &mut cur_los,
                &mut cur_his,
                &mut cur_refs,
            );
            cur_lo = img.lo;
            cur_hi = img.hi;
            cur_los.push(img.lo);
            cur_his.push(img.hi);
            cur_refs.push((img.hit_idx, img.is_b));
        }
    }
    flush_pile(
        &mut piles,
        &mut hit_pile_a,
        &mut hit_pile_b,
        cur_lo,
        cur_hi,
        &mut cur_los,
        &mut cur_his,
        &mut cur_refs,
    );

    // Filter out giant coalesced piles (homopolymers / simple tandem repeats)
    let max_pile_span = cfg.max_repeat + 28;
    let valid_pile: Vec<bool> = piles
        .iter()
        .map(|p| {
            let span = p.hi - p.lo;
            let rlen = p.rep_hi.saturating_sub(p.rep_lo);
            span <= max_pile_span && rlen >= min_hit_len && rlen <= cfg.max_repeat + 12
        })
        .collect();

    // Step 2: Build adjacency graph between valid piles via hits
    let n_piles = piles.len();
    let mut uf = UnionFind::new(n_piles);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_piles];
    let sp_lo_margin = cfg.min_spacer.saturating_sub(5);
    let sp_hi_margin = cfg.max_spacer + 10;

    for (hidx, _h) in hits.iter().enumerate() {
        let pa = hit_pile_a[hidx];
        let pb = hit_pile_b[hidx];
        if pa == usize::MAX || pb == usize::MAX || pa == pb {
            continue;
        }
        if !valid_pile[pa] || !valid_pile[pb] {
            continue;
        }
        let (u, v) = if pa < pb { (pa, pb) } else { (pb, pa) };
        if piles[v].rep_lo <= piles[u].rep_hi {
            continue;
        }
        let sp = piles[v].rep_lo - piles[u].rep_hi;
        if sp >= sp_lo_margin && sp <= sp_hi_margin {
            uf.union(u, v);
            adj[u].push(v);
        }
    }

    // Group piles by connected component
    let mut comp_map: Vec<Vec<usize>> = vec![Vec::new(); n_piles];
    for (p, &is_valid) in valid_pile.iter().enumerate().take(n_piles) {
        if is_valid {
            let root = uf.find(p);
            comp_map[root].push(p);
        }
    }

    // Step 3: Extract chains from each component, refine, rescue flanking copies, and filter
    let mut candidates: Vec<CrisprArray> = Vec::new();
    for mut members in comp_map {
        if members.len() < cfg.min_array {
            continue;
        }
        members.sort_by_key(|&p| piles[p].rep_lo);

        // Extract maximal non-overlapping chains with valid spacer distance
        let chains = extract_chains(&members, &piles, &adj, sp_lo_margin, sp_hi_margin);
        for chain in chains {
            if chain.len() < cfg.min_array {
                continue;
            }
            // Convert region coordinates to contig coordinates
            let init_intervals: Vec<(usize, usize)> = chain
                .iter()
                .map(|&pid| (region_start + piles[pid].rep_lo, region_start + piles[pid].rep_hi))
                .collect();

            if let Some(arr) =
                refine_and_validate_array(contig, contig_idx, init_intervals, cfg, scratch)
            {
                candidates.push(arr);
            }
        }
    }

    resolve_overlaps(candidates)
}

fn extract_chains(
    members: &[usize],
    piles: &[Pile],
    adj: &[Vec<usize>],
    sp_lo: usize,
    sp_hi: usize,
) -> Vec<Vec<usize>> {
    // Split members into contiguous chains separated by spacer > sp_hi
    let mut chains: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();

    for &pid in members {
        if cur.is_empty() {
            cur.push(pid);
            continue;
        }
        let prev = *cur.last().unwrap();
        if piles[pid].rep_lo <= piles[prev].rep_hi {
            // Overlapping piles in same component: keep the one with more outgoing edges or longer span
            let prev_deg = adj[prev].len();
            let cur_deg = adj[pid].len();
            if cur_deg > prev_deg {
                *cur.last_mut().unwrap() = pid;
            }
            continue;
        }
        let gap = piles[pid].rep_lo - piles[prev].rep_hi;
        if gap < sp_lo {
            // Too close; skip the weaker one
            if adj[pid].len() > adj[prev].len() {
                *cur.last_mut().unwrap() = pid;
            }
        } else if gap <= sp_hi {
            cur.push(pid);
        } else {
            if cur.len() >= 2 {
                chains.push(cur);
            }
            cur = vec![pid];
        }
    }
    if cur.len() >= 2 {
        chains.push(cur);
    }
    chains
}

/// Refine boundaries, rescue flanking terminal repeats, build MSA & consensus,
/// and apply all PILER-CR acceptance & anti-tandem-repeat filters.
fn refine_and_validate_array(
    contig: &[u8],
    contig_idx: usize,
    mut intervals: Vec<(usize, usize)>,
    cfg: &Config,
    scratch: &mut AlignScratch,
) -> Option<CrisprArray> {
    if intervals.len() < 2 {
        return None;
    }

    // 1. Align copies to central copy to synchronize endpoints
    synchronize_endpoints(contig, &mut intervals, cfg, scratch);

    // 1b. Trim degraded/truncated terminal copies before boundary refinement
    //     so a short/diverged edge copy cannot chop conserved columns off the core array.
    while intervals.len() > cfg.min_array {
        let raw_seqs: Vec<Vec<u8>> = intervals
            .iter()
            .map(|&(lo, hi)| contig[lo..hi].iter().map(|&b| decode_base(b)).collect())
            .collect();
        let (rows, cons) = build_msa_ascii(&raw_seqs);
        if cons.is_empty() {
            break;
        }
        let w = cons.len();
        let id_first = rows[0]
            .iter()
            .zip(&cons)
            .filter(|&(a, b)| a == b)
            .count() as f64
            * 100.0
            / w as f64;
        let last = rows.len() - 1;
        let id_last = rows[last]
            .iter()
            .zip(&cons)
            .filter(|&(a, b)| a == b)
            .count() as f64
            * 100.0
            / w as f64;
        let rl_first = intervals[0].1 - intervals[0].0;
        let rl_last = intervals[last].1 - intervals[last].0;
        let rmax = intervals.iter().map(|&(a, b)| b - a).max().unwrap_or(1);
        if id_first < 86.0 || (rl_first as f64 / rmax as f64) < cfg.min_repeat_ratio - 1e-9 {
            intervals.remove(0);
        } else if id_last < 86.0 || (rl_last as f64 / rmax as f64) < cfg.min_repeat_ratio - 1e-9 {
            intervals.pop();
        } else {
            break;
        }
    }

    // 2. Extend conserved flanking columns left & right
    extend_boundaries(contig, &mut intervals, cfg);

    // 3. Trim poorly conserved outer columns
    trim_outer_columns(contig, &mut intervals, cfg);

    // 4. Rescue flanking terminal repeats left & right (e.g. slightly diverged edge copies)
    let before_n = intervals.len();
    rescue_flanking_repeats(contig, &mut intervals, cfg, scratch);

    if intervals.len() != before_n {
        // Re-refine boundaries with the full rescued copy set
        extend_boundaries(contig, &mut intervals, cfg);
        trim_outer_columns(contig, &mut intervals, cfg);
    }

    if intervals.len() < cfg.min_array {
        return None;
    }

    // 5. Build final MSA and iteratively trim bad terminal copies (e.g. spacer ratio outlier)
    loop {
        if intervals.len() < cfg.min_array {
            return None;
        }
        let raw_seqs: Vec<Vec<u8>> = intervals
            .iter()
            .map(|&(lo, hi)| contig[lo..hi].iter().map(|&b| decode_base(b)).collect())
            .collect();
        let (aligned_rows, cons_aligned) = build_msa_ascii(&raw_seqs);
        if cons_aligned.is_empty() {
            return None;
        }

        // Check per-copy identity to consensus
        let aln_w = cons_aligned.len();
        let pct_ids: Vec<f64> = aligned_rows
            .iter()
            .map(|row| {
                let mut m = 0usize;
                for k in 0..aln_w {
                    if row[k] == cons_aligned[k] {
                        m += 1;
                    }
                }
                100.0 * (m as f64) / (aln_w as f64)
            })
            .collect();

        // Check if first or last copy is severely diverged or has an out-of-range spacer/repeat length
        let mut trimmed = false;
        let rl_first = intervals[0].1 - intervals[0].0;
        let rl_last = intervals[intervals.len() - 1].1 - intervals[intervals.len() - 1].0;
        let rmin = intervals.iter().map(|&(a, b)| b - a).min().unwrap_or(0);
        let rmax = intervals.iter().map(|&(a, b)| b - a).max().unwrap_or(1);
        let rep_ratio_bad = rmax > 0 && (rmin as f64 / rmax as f64) < cfg.min_repeat_ratio - 1e-9;

        if intervals.len() > cfg.min_array {
            let sp_first = intervals[1].0.saturating_sub(intervals[0].1);
            if pct_ids[0] < 84.0
                || sp_first < cfg.min_spacer
                || sp_first > cfg.max_spacer
                || (rep_ratio_bad && (rl_first == rmin || rl_first == rmax))
            {
                intervals.remove(0);
                trimmed = true;
            }
        }
        if !trimmed && intervals.len() > cfg.min_array {
            let last = intervals.len() - 1;
            let sp_last = intervals[last].0.saturating_sub(intervals[last - 1].1);
            if pct_ids[last] < 84.0
                || sp_last < cfg.min_spacer
                || sp_last > cfg.max_spacer
                || (rep_ratio_bad && (rl_last == rmin || rl_last == rmax))
            {
                intervals.pop();
                trimmed = true;
            }
        }
        if !trimmed && intervals.len() > cfg.min_array {
            // Check if trimming first or last rescues spacer ratio
            let spacers: Vec<usize> = intervals
                .windows(2)
                .map(|w| w[1].0.saturating_sub(w[0].1))
                .collect();
            let smin = *spacers.iter().min().unwrap_or(&0);
            let smax = *spacers.iter().max().unwrap_or(&1);
            if smax > 0 && (smin as f64 / smax as f64) < cfg.min_spacer_ratio {
                let first_sp = spacers[0];
                let last_sp = *spacers.last().unwrap();
                if first_sp == smin || first_sp == smax {
                    intervals.remove(0);
                    trimmed = true;
                } else if last_sp == smin || last_sp == smax {
                    intervals.pop();
                    trimmed = true;
                }
            }
        }
        if !trimmed {
            return finalize_and_filter(
                contig,
                contig_idx,
                &intervals,
                aligned_rows,
                cons_aligned,
                pct_ids,
                cfg,
                scratch,
            );
        }
    }
}

fn synchronize_endpoints(
    contig: &[u8],
    intervals: &mut [(usize, usize)],
    cfg: &Config,
    scratch: &mut AlignScratch,
) {
    if intervals.len() < 2 {
        return;
    }
    // Use median-length interval near center as anchor
    let mut lengths: Vec<usize> = intervals.iter().map(|&(lo, hi)| hi - lo).collect();
    lengths.sort_unstable();
    let med_len = lengths[lengths.len() / 2];
    let anchor_idx = intervals
        .iter()
        .enumerate()
        .min_by_key(|&(_, &(lo, hi))| (hi - lo).abs_diff(med_len))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let (a_lo, a_hi) = intervals[anchor_idx];
    let anchor_seq = &contig[a_lo..a_hi];
    let clen = contig.len();

    for (idx, iv) in intervals.iter_mut().enumerate() {
        if idx == anchor_idx {
            continue;
        }
        let (lo, hi) = *iv;
        if hi - lo == med_len {
            continue;
        }
        let diff_pad = med_len.saturating_sub(hi - lo) + 10;
        let pad = diff_pad.min(cfg.max_repeat);
        let w_lo = lo.saturating_sub(pad);
        let w_hi = (hi + pad).min(clen);
        if let Some((s, e, matches, aln_len)) =
            semi_global_find_packed_with_scratch(anchor_seq, &contig[w_lo..w_hi], scratch)
        {
            if aln_len > 0 && (matches as f64 / aln_len as f64) >= 0.78 {
                let nlo = w_lo + s;
                let nhi = w_lo + e;
                if nhi > nlo && nhi - nlo <= cfg.max_repeat + 6 {
                    *iv = (nlo, nhi);
                }
            }
        }
    }
    // Guarantee non-overlapping ascending order
    for i in 1..intervals.len() {
        if intervals[i].0 < intervals[i - 1].1 {
            let mid = (intervals[i - 1].1 + intervals[i].0) / 2;
            intervals[i - 1].1 = mid;
            intervals[i].0 = mid;
        }
    }
}

fn column_conservation(bases: &[u8]) -> (usize, usize) {
    let mut cnt = [0usize; 4];
    let mut valid = 0usize;
    for &b in bases {
        if b < 4 {
            cnt[b as usize] += 1;
            valid += 1;
        }
    }
    let maj = *cnt.iter().max().unwrap_or(&0);
    (maj, valid)
}

fn is_conserved_col(maj: usize, n: usize) -> bool {
    if n <= 1 {
        return false;
    }
    if n <= 3 {
        maj == n
    } else if n <= 5 {
        maj >= n - 1
    } else {
        maj * 100 >= n * 85
    }
}

fn extend_boundaries(contig: &[u8], intervals: &mut [(usize, usize)], cfg: &Config) {
    let n = intervals.len();
    let clen = contig.len();

    // Extend left only when column is strongly conserved
    loop {
        let max_rlen = intervals.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0);
        if max_rlen >= cfg.max_repeat {
            break;
        }
        let mut can_step = intervals[0].0 > 0;
        if can_step {
            for i in 1..n {
                if intervals[i].0 <= intervals[i - 1].1 + cfg.min_spacer {
                    can_step = false;
                    break;
                }
            }
        }
        if !can_step {
            break;
        }

        let col1: Vec<u8> = intervals.iter().map(|&(lo, _)| contig[lo - 1]).collect();
        let (maj1, _) = column_conservation(&col1);
        if is_conserved_col(maj1, n) {
            for iv in intervals.iter_mut() {
                iv.0 -= 1;
            }
            continue;
        }
        break;
    }

    // Extend right only when column is strongly conserved
    loop {
        let max_rlen = intervals.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0);
        if max_rlen >= cfg.max_repeat {
            break;
        }
        let mut can_step = intervals[n - 1].1 < clen;
        if can_step {
            for i in 0..n - 1 {
                if intervals[i].1 + cfg.min_spacer >= intervals[i + 1].0 {
                    can_step = false;
                    break;
                }
            }
        }
        if !can_step {
            break;
        }

        let col1: Vec<u8> = intervals.iter().map(|&(_, hi)| contig[hi]).collect();
        let (maj1, _) = column_conservation(&col1);
        if is_conserved_col(maj1, n) {
            for iv in intervals.iter_mut() {
                iv.1 += 1;
            }
            continue;
        }
        break;
    }
}

fn trim_outer_columns(contig: &[u8], intervals: &mut [(usize, usize)], cfg: &Config) {
    let n = intervals.len();
    if n < 2 {
        return;
    }

    // MSA-based outer column trimming (handles variable-length / over-extended copies cleanly)
    for _ in 0..32 {
        let min_rlen = intervals.iter().map(|&(lo, hi)| hi - lo).min().unwrap_or(0);
        if min_rlen <= cfg.min_repeat {
            break;
        }
        let raw_seqs: Vec<Vec<u8>> = intervals
            .iter()
            .map(|&(lo, hi)| contig[lo..hi].iter().map(|&b| decode_base(b)).collect())
            .collect();
        let (rows, _) = build_msa_ascii(&raw_seqs);
        if rows.is_empty() || rows[0].len() <= cfg.min_repeat {
            break;
        }
        let w = rows[0].len();
        let mut changed = false;

        // Check leftmost MSA column
        {
            let mut cnt = [0usize; 4];
            let mut gaps = 0usize;
            for r in &rows {
                match r[0] {
                    b'A' => cnt[0] += 1,
                    b'C' => cnt[1] += 1,
                    b'G' => cnt[2] += 1,
                    b'T' => cnt[3] += 1,
                    _ => gaps += 1,
                }
            }
            let maj = *cnt.iter().max().unwrap_or(&0);
            let weak = if n <= 3 {
                maj < 2 || gaps >= 1
            } else {
                maj * 100 < n * 80 || gaps * 100 >= n * 35
            };
            if weak {
                let mut ok = true;
                for (i, r) in rows.iter().enumerate() {
                    if r[0] != b'-' && intervals[i].1 - intervals[i].0 <= cfg.min_repeat {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for (i, r) in rows.iter().enumerate() {
                        if r[0] != b'-' {
                            intervals[i].0 += 1;
                        }
                    }
                    changed = true;
                }
            }
        }

        // Check rightmost MSA column
        if !changed {
            let mut cnt = [0usize; 4];
            let mut gaps = 0usize;
            for r in &rows {
                match r[w - 1] {
                    b'A' => cnt[0] += 1,
                    b'C' => cnt[1] += 1,
                    b'G' => cnt[2] += 1,
                    b'T' => cnt[3] += 1,
                    _ => gaps += 1,
                }
            }
            let maj = *cnt.iter().max().unwrap_or(&0);
            let weak = if n <= 3 {
                maj < 2 || gaps >= 1
            } else {
                maj * 100 < n * 80 || gaps * 100 >= n * 35
            };
            if weak {
                let mut ok = true;
                for (i, r) in rows.iter().enumerate() {
                    if r[w - 1] != b'-' && intervals[i].1 - intervals[i].0 <= cfg.min_repeat {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for (i, r) in rows.iter().enumerate() {
                        if r[w - 1] != b'-' {
                            intervals[i].1 -= 1;
                        }
                    }
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }
}

fn compute_ungapped_consensus_packed(contig: &[u8], intervals: &[(usize, usize)]) -> Vec<u8> {
    let raw_seqs: Vec<Vec<u8>> = intervals
        .iter()
        .map(|&(lo, hi)| contig[lo..hi].iter().map(|&b| decode_base(b)).collect())
        .collect();
    let (_, cons) = build_msa_ascii(&raw_seqs);
    cons.into_iter()
        .filter(|&c| c != b'-')
        .map(|c| match c {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            x => 0x80 | x,
        })
        .collect()
}

fn rescue_flanking_repeats(
    contig: &[u8],
    intervals: &mut Vec<(usize, usize)>,
    cfg: &Config,
    scratch: &mut AlignScratch,
) {
    let clen = contig.len();
    let rescue_min_id = (cfg.min_cons - 0.02).clamp(0.84, 0.88);

    // Rescue left iteratively (capped at 16 steps for safety)
    for _ in 0..16 {
        let cons = compute_ungapped_consensus_packed(contig, intervals);
        let rlen = cons.len();
        if rlen < cfg.min_repeat || rlen > cfg.max_repeat + 4 {
            break;
        }
        let (first_lo, _) = intervals[0];
        let min_dist = rlen + cfg.min_spacer;
        if first_lo < min_dist.saturating_sub(2) {
            break;
        }
        let max_sp_allowed = existing_spacer_bounds(intervals, cfg).1;
        let w_hi = first_lo.saturating_sub(cfg.min_spacer.saturating_sub(2));
        let w_lo = first_lo.saturating_sub(rlen + max_sp_allowed + 6);
        if w_hi <= w_lo + cfg.min_repeat.saturating_sub(2) {
            break;
        }
        if let Some((s, e, matches, aln_len)) =
            semi_global_find_packed_with_scratch(&cons, &contig[w_lo..w_hi], scratch)
        {
            let id = matches as f64 / aln_len.max(1) as f64;
            let cand_lo = w_lo + s;
            let cand_hi = w_lo + e;
            let cand_len = cand_hi - cand_lo;
            let sp = first_lo.saturating_sub(cand_hi);
            let (cur_sp_min, cur_sp_max) = existing_spacer_bounds(intervals, cfg);
            let new_sp_min = cur_sp_min.min(sp);
            let new_sp_max = cur_sp_max.max(sp);
            let sp_ratio_ok =
                new_sp_max > 0 && (new_sp_min as f64 / new_sp_max as f64) >= cfg.min_spacer_ratio - 1e-9;
            if id >= rescue_min_id
                && cand_len >= cfg.min_repeat.saturating_sub(2)
                && cand_len <= cfg.max_repeat + 2
                && sp >= cfg.min_spacer
                && sp <= cfg.max_spacer
                && sp_ratio_ok
            {
                intervals.insert(0, (cand_lo, cand_hi));
                continue;
            }
        }
        break;
    }

    // Rescue right iteratively
    for _ in 0..16 {
        let cons = compute_ungapped_consensus_packed(contig, intervals);
        let rlen = cons.len();
        if rlen < cfg.min_repeat || rlen > cfg.max_repeat + 4 {
            break;
        }
        let (_, last_hi) = *intervals.last().unwrap();
        if last_hi + cfg.min_spacer + cfg.min_repeat.saturating_sub(2) > clen {
            break;
        }
        let max_sp_allowed = existing_spacer_bounds(intervals, cfg).1;
        let w_lo = (last_hi + cfg.min_spacer.saturating_sub(2)).min(clen);
        let w_hi = (last_hi + max_sp_allowed + rlen + 6).min(clen);
        if w_hi <= w_lo + cfg.min_repeat.saturating_sub(2) {
            break;
        }
        if let Some((s, e, matches, aln_len)) =
            semi_global_find_packed_with_scratch(&cons, &contig[w_lo..w_hi], scratch)
        {
            let id = matches as f64 / aln_len.max(1) as f64;
            let cand_lo = w_lo + s;
            let cand_hi = w_lo + e;
            let cand_len = cand_hi - cand_lo;
            let sp = cand_lo.saturating_sub(last_hi);
            let (cur_sp_min, cur_sp_max) = existing_spacer_bounds(intervals, cfg);
            let new_sp_min = cur_sp_min.min(sp);
            let new_sp_max = cur_sp_max.max(sp);
            let sp_ratio_ok =
                new_sp_max > 0 && (new_sp_min as f64 / new_sp_max as f64) >= cfg.min_spacer_ratio - 1e-9;
            if id >= rescue_min_id
                && cand_len >= cfg.min_repeat.saturating_sub(2)
                && cand_len <= cfg.max_repeat + 2
                && sp >= cfg.min_spacer
                && sp <= cfg.max_spacer
                && sp_ratio_ok
            {
                intervals.push((cand_lo, cand_hi));
                continue;
            }
        }
        break;
    }
}

fn existing_spacer_bounds(intervals: &[(usize, usize)], cfg: &Config) -> (usize, usize) {
    let mut smin = usize::MAX;
    let mut smax = 0usize;
    for w in intervals.windows(2) {
        let sp = w[1].0.saturating_sub(w[0].1);
        if sp < smin {
            smin = sp;
        }
        if sp > smax {
            smax = sp;
        }
    }
    if smin == usize::MAX {
        (cfg.min_spacer, cfg.max_spacer)
    } else {
        (smin, smax.min(cfg.max_spacer))
    }
}

fn is_low_complexity(cons: &[u8]) -> bool {
    let len = cons.len();
    if len < 8 {
        return true;
    }
    // Check Shannon entropy over A/C/G/T
    let mut cnt = [0usize; 4];
    let mut valid = 0usize;
    for &c in cons {
        match c {
            b'A' => {
                cnt[0] += 1;
                valid += 1;
            }
            b'C' => {
                cnt[1] += 1;
                valid += 1;
            }
            b'G' => {
                cnt[2] += 1;
                valid += 1;
            }
            b'T' => {
                cnt[3] += 1;
                valid += 1;
            }
            _ => {}
        }
    }
    if valid < len * 3 / 4 {
        return true;
    }
    let mut ent = 0.0f64;
    for &c in &cnt {
        if c > 0 {
            let p = c as f64 / valid as f64;
            ent -= p * p.log2();
        }
    }
    if ent < 1.15 {
        return true;
    }
    // Reject extreme single-base (>=60%) or pure AT/GC (>=90%) low-complexity microsatellites
    let max_single = *cnt.iter().max().unwrap_or(&0);
    let at_cnt = cnt[0] + cnt[3];
    let cg_cnt = cnt[1] + cnt[2];
    if max_single * 100 >= valid * 60 || at_cnt * 100 >= valid * 90 || cg_cnt * 100 >= valid * 90 {
        return true;
    }

    // Reject short-period tandem repeats (period 1..=6, e.g. ATATAT, CAGCAG)
    for period in 1..=6usize {
        if len <= period + 4 {
            continue;
        }
        let mut eq = 0usize;
        let cmp_len = len - period;
        for i in 0..cmp_len {
            if cons[i] == cons[i + period] {
                eq += 1;
            }
        }
        if eq * 100 >= cmp_len * 78 {
            return true;
        }
    }
    false
}

fn spacers_are_conserved_tandem(
    contig: &[u8],
    intervals: &[(usize, usize)],
    cons_ungapped: &[u8],
    scratch: &mut AlignScratch,
) -> bool {
    let n_sp = intervals.len().saturating_sub(1);
    if n_sp < 2 {
        return false;
    }
    let mut pairs = 0usize;
    let mut sum_id = 0.0f64;
    let mut high_pairs = 0usize;

    let step = (n_sp / 16).max(1);
    let mut i = 0usize;
    while i + 1 < n_sp {
        let s1 = &contig[intervals[i].1..intervals[i + 1].0];
        let s2 = &contig[intervals[i + 1].1..intervals[i + 2].0];
        let id = pairwise_identity_packed_with_scratch(s1, s2, scratch);
        sum_id += id;
        if id >= 0.62 {
            high_pairs += 1;
        }
        pairs += 1;
        i += step;
    }
    // Also check spacer-vs-repeat similarity (catches periodic tandem repeats split as R-S-R-S)
    let cons_packed: Vec<u8> = cons_ungapped
        .iter()
        .map(|&c| match c {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            x => 0x80 | x,
        })
        .collect();
    let mut sp_rep_sum = 0.0f64;
    let mut sp_rep_cnt = 0usize;
    let mut k = 0usize;
    while k < n_sp {
        let s = &contig[intervals[k].1..intervals[k + 1].0];
        sp_rep_sum += pairwise_identity_packed_with_scratch(s, &cons_packed, scratch);
        sp_rep_cnt += 1;
        k += step;
    }
    if sp_rep_cnt > 0 && (sp_rep_sum / sp_rep_cnt as f64) >= 0.62 {
        return true;
    }

    if pairs == 0 {
        return false;
    }
    let avg_id = sum_id / pairs as f64;
    if pairs == 1 {
        avg_id >= 0.56
    } else {
        avg_id >= 0.55 || (high_pairs * 2 >= pairs && avg_id >= 0.51)
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_and_filter(
    contig: &[u8],
    contig_idx: usize,
    intervals: &[(usize, usize)],
    aligned_rows: Vec<Vec<u8>>,
    cons_aligned: Vec<u8>,
    pct_ids: Vec<f64>,
    cfg: &Config,
    scratch: &mut AlignScratch,
) -> Option<CrisprArray> {
    let n = intervals.len();
    if n < cfg.min_array {
        return None;
    }

    let cons_ungapped: Vec<u8> = cons_aligned.iter().copied().filter(|&c| c != b'-').collect();
    if cons_ungapped.len() < cfg.min_repeat || cons_ungapped.len() > cfg.max_repeat {
        return None;
    }
    if is_low_complexity(&cons_ungapped) {
        return None;
    }

    // Repeat length & ratio checks
    let mut min_rlen = usize::MAX;
    let mut max_rlen = 0usize;
    let mut sum_rlen = 0usize;
    for &(lo, hi) in intervals {
        let l = hi - lo;
        min_rlen = min_rlen.min(l);
        max_rlen = max_rlen.max(l);
        sum_rlen += l;
    }
    let avg_rlen = ((sum_rlen as f64) / (n as f64)).round() as usize;
    if avg_rlen < cfg.min_repeat || avg_rlen > cfg.max_repeat {
        return None;
    }
    if max_rlen == 0 || (min_rlen as f64 / max_rlen as f64) < cfg.min_repeat_ratio - 1e-9 {
        return None;
    }

    // Spacer length & ratio checks
    let mut min_sp = usize::MAX;
    let mut max_sp = 0usize;
    let mut sum_sp = 0usize;
    for w in intervals.windows(2) {
        if w[1].0 <= w[0].1 {
            return None;
        }
        let sp = w[1].0 - w[0].1;
        if sp < cfg.min_spacer || sp > cfg.max_spacer {
            return None;
        }
        min_sp = min_sp.min(sp);
        max_sp = max_sp.max(sp);
        sum_sp += sp;
    }
    let n_sp = n - 1;
    let avg_sp = ((sum_sp as f64) / (n_sp as f64)).round() as usize;
    if avg_sp < cfg.min_spacer || avg_sp > cfg.max_spacer {
        return None;
    }
    if max_sp == 0 || (min_sp as f64 / max_sp as f64) < cfg.min_spacer_ratio - 1e-9 {
        return None;
    }

    // Conservation check: at least min_array copies with identity >= min_cons
    let cons_thresh = cfg.min_cons * 100.0 - 1e-6;
    let passing = pct_ids.iter().filter(|&&p| p >= cons_thresh).count();
    if passing < cfg.min_array {
        return None;
    }

    // Anti-tandem-repeat check: spacers must not be conserved repeats
    if spacers_are_conserved_tandem(contig, intervals, &cons_ungapped, scratch) {
        return None;
    }

    // Build RepeatCopy records
    let clen = contig.len();
    let mut copies = Vec::with_capacity(n);
    for i in 0..n {
        let (lo, hi) = intervals[i];
        let lf_lo = lo.saturating_sub(10);
        let left_flank = decode_slice(&contig[lf_lo..lo]);
        let (spacer_len, spacer_or_right_flank) = if i + 1 < n {
            let next_lo = intervals[i + 1].0;
            (Some(next_lo - hi), decode_slice(&contig[hi..next_lo]))
        } else {
            let rf_hi = (hi + 10).min(clen);
            (None, decode_slice(&contig[hi..rf_hi]))
        };
        copies.push(RepeatCopy {
            pos: lo,
            seq_len: hi - lo,
            aligned: aligned_rows[i].clone(),
            pct_id: pct_ids[i],
            spacer_len,
            left_flank,
            spacer_or_right_flank,
        });
    }

    let mean_id = pct_ids.iter().sum::<f64>() / (n as f64);
    let score = (n as f64) * (avg_rlen as f64) * (mean_id / 100.0);

    Some(CrisprArray {
        contig_idx,
        start: intervals[0].0,
        end: intervals[n - 1].1,
        consensus_aligned: cons_aligned,
        consensus_ungapped: cons_ungapped,
        avg_repeat_len: avg_rlen,
        avg_spacer_len: avg_sp,
        copies,
        score,
    })
}

pub fn resolve_overlaps(mut arrays: Vec<CrisprArray>) -> Vec<CrisprArray> {
    if arrays.len() <= 1 {
        return arrays;
    }
    // Sort by quality descending (deterministic tie-break by contig_idx, start, end)
    arrays.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.contig_idx.cmp(&b.contig_idx))
            .then(a.start.cmp(&b.start))
            .then(a.end.cmp(&b.end))
    });

    let mut kept: Vec<CrisprArray> = Vec::with_capacity(arrays.len());
    for cand in arrays {
        let overlaps = kept.iter().any(|k| {
            k.contig_idx == cand.contig_idx && cand.start < k.end && k.start < cand.end
        });
        if !overlaps {
            kept.push(cand);
        }
    }
    kept.sort_by(|a, b| {
        a.contig_idx
            .cmp(&b.contig_idx)
            .then(a.start.cmp(&b.start))
            .then(a.end.cmp(&b.end))
    });
    kept
}

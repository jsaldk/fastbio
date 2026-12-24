use crate::ffi::count_mismatches;
use crate::index::GenomeIndex;
use crate::seq::{base_to_2bit, revcomp, SeqRecord};
use crate::splice::refine_exon_junction;
use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmapFormat {
    Default,
    Sam,
    Gff3Gene,
    Psl,
}

#[derive(Clone, Debug)]
pub struct GmapConfig {
    pub nthreads: usize,
    pub npaths: usize,
    pub format: GmapFormat,
    pub nosplicing: bool,
    pub min_intron: usize,
    pub max_intron_middle: usize,
    pub max_intron_ends: usize,
    pub max_occ: usize,
    pub no_sam_headers: bool,
}

impl Default for GmapConfig {
    fn default() -> Self {
        Self {
            nthreads: 1,
            npaths: 5,
            format: GmapFormat::Default,
            nosplicing: false,
            min_intron: 9,
            max_intron_middle: 500_000,
            max_intron_ends: 10_000,
            max_occ: 500,
            no_sam_headers: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExonBlock {
    pub q_start: usize, // 0-based on aligned orientation seq
    pub q_end: usize,   // exclusive
    pub g_start: usize, // 0-based chrom-local
    pub g_end: usize,   // exclusive
    pub matches: u32,
    pub mismatches: u32,
}

#[derive(Clone, Debug)]
pub struct GmapAlignment {
    pub chrom_idx: usize,
    pub is_rev: bool,
    pub exons: Vec<ExonBlock>,
    pub total_matches: u32,
    pub total_mismatches: u32,
    pub score: i32,
    pub xs_strand: char,
    pub mapq: u8,
}

impl GmapAlignment {
    pub fn g_start(&self) -> usize {
        self.exons.first().map(|e| e.g_start).unwrap_or(0)
    }
    pub fn g_end(&self) -> usize {
        self.exons.last().map(|e| e.g_end).unwrap_or(0)
    }
    pub fn cigar(&self, q_len: usize) -> String {
        let mut s = String::new();
        let lead = self.exons.first().map(|e| e.q_start).unwrap_or(0);
        if lead > 0 {
            s.push_str(&format!("{lead}S"));
        }
        for (i, ex) in self.exons.iter().enumerate() {
            if i > 0 {
                let prev = &self.exons[i - 1];
                let qgap = ex.q_start.saturating_sub(prev.q_end);
                let ggap = ex.g_start.saturating_sub(prev.g_end);
                if qgap > 0 {
                    s.push_str(&format!("{qgap}I"));
                }
                if ggap > 0 {
                    s.push_str(&format!("{ggap}N"));
                }
            }
            let elen = ex.q_end - ex.q_start;
            if elen > 0 {
                s.push_str(&format!("{elen}M"));
            }
        }
        let trail = q_len.saturating_sub(self.exons.last().map(|e| e.q_end).unwrap_or(q_len));
        if trail > 0 {
            s.push_str(&format!("{trail}S"));
        }
        s
    }
}

#[derive(Clone, Copy)]
struct Anchor {
    q_pos: u32,
    g_pos: u32, // global genome offset
    len: u32,
    chrom_idx: u32,
}

fn collect_diag_segments(
    idx: &GenomeIndex,
    q: &[u8],
    step: usize,
    max_occ: usize,
) -> Vec<Anchor> {
    let k = idx.k;
    if q.len() < k {
        return Vec::new();
    }
    // Collect raw (chrom, diag, q_pos, g_pos)
    let mut raw: Vec<(u32, i64, u32, u32)> = Vec::new();
    let mut cur: u32 = 0;
    let mut valid: usize = 0;
    for (i, &b) in q.iter().enumerate() {
        if let Some(code) = base_to_2bit(b) {
            cur = ((cur << 2) | code) & idx.kmer_mask;
            valid += 1;
            if valid >= k {
                let qp = i + 1 - k;
                if qp % step == 0 || qp == q.len() - k {
                    let hits = idx.lookup(cur);
                    if !hits.is_empty() && hits.len() <= max_occ {
                        for &gp in hits {
                            if let Some(ci) = idx.locate_chrom(gp) {
                                let diag = gp as i64 - qp as i64;
                                raw.push((ci as u32, diag, qp as u32, gp));
                            }
                        }
                    }
                }
            }
        } else {
            cur = 0;
            valid = 0;
        }
    }

    if raw.is_empty() {
        return Vec::new();
    }

    raw.sort_unstable_by_key(|&(ci, diag, qp, _)| (ci, diag, qp));

    // Merge collinear seeds on the same diagonal into segments
    let mut segs: Vec<Anchor> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let (ci, diag, qp0, gp0) = raw[i];
        let mut q_end = qp0 + k as u32;
        let mut j = i + 1;
        while j < raw.len() && raw[j].0 == ci && raw[j].1 == diag {
            let nq = raw[j].2;
            if nq <= q_end + 12 {
                if nq + k as u32 > q_end {
                    q_end = nq + k as u32;
                }
                j += 1;
            } else {
                break;
            }
        }
        segs.push(Anchor {
            q_pos: qp0,
            g_pos: gp0,
            len: q_end - qp0,
            chrom_idx: ci,
        });
        i = j;
    }

    // If a single diagonal has too many noisy segments, keep the longest ones
    if segs.len() > 256 {
        segs.sort_unstable_by(|a, b| b.len.cmp(&a.len));
        segs.truncate(256);
    }

    segs.sort_unstable_by_key(|a| (a.chrom_idx, a.q_pos, a.g_pos));
    segs
}

fn chain_anchors(
    idx: &GenomeIndex,
    q: &[u8],
    is_rev: bool,
    cfg: &GmapConfig,
) -> Vec<GmapAlignment> {
    let step = if q.len() <= 200 { 1 } else if q.len() <= 1500 { 3 } else { 5 };
    let anchors = collect_diag_segments(idx, q, step, cfg.max_occ);
    if anchors.is_empty() {
        return Vec::new();
    }

    let n = anchors.len();
    let mut dp = vec![0i32; n];
    let mut prev = vec![usize::MAX; n];
    let max_intron = cfg.max_intron_middle.max(cfg.max_intron_ends) as i64;

    for i in 0..n {
        let a = anchors[i];
        dp[i] = a.len as i32;
        for j in (0..i).rev() {
            let b = anchors[j];
            if b.chrom_idx != a.chrom_idx {
                break;
            }
            if b.q_pos >= a.q_pos {
                continue;
            }
            // Allow small overlap between adjacent exon anchors
            let b_qend = b.q_pos + b.len;
            let b_gend = b.g_pos + b.len;
            let overlap = b_qend.saturating_sub(a.q_pos);
            if overlap > 20 {
                continue;
            }
            if a.g_pos as i64 + overlap as i64 <= b_gend as i64 {
                continue;
            }
            let intron_gap = (a.g_pos as i64 + overlap as i64) - b_gend as i64;
            if cfg.nosplicing && intron_gap > 20 {
                continue;
            }
            if intron_gap > max_intron {
                continue;
            }
            let q_gap = a.q_pos.saturating_sub(b_qend);
            if q_gap > 100 {
                continue;
            }
            let gap_pen = if intron_gap >= cfg.min_intron as i64 {
                // Intron penalty is mild compared to exon gain
                4 + (intron_gap.max(1) as f64).log2() as i32
            } else {
                (intron_gap as i32) * 2
            };
            let cand = dp[j] + (a.len.saturating_sub(overlap) as i32) - gap_pen - (q_gap as i32) * 2;
            if cand > dp[i] {
                dp[i] = cand;
                prev[i] = j;
            }
        }
    }

    // Extract top disjoint chains
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| dp[b].cmp(&dp[a]));
    let mut used = vec![false; n];
    let mut alns = Vec::new();

    for end_idx in order {
        if dp[end_idx] < (idx.k as i32) {
            break;
        }
        if used[end_idx] {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = end_idx;
        let mut clash = false;
        while cur != usize::MAX {
            if used[cur] {
                clash = true;
                break;
            }
            chain.push(cur);
            cur = prev[cur];
        }
        if clash || chain.is_empty() {
            continue;
        }
        for &idx_a in &chain {
            used[idx_a] = true;
        }
        chain.reverse();

        if let Some(aln) = build_alignment_from_chain(idx, q, is_rev, &anchors, &chain, cfg) {
            alns.push(aln);
            if alns.len() >= cfg.npaths.max(2) {
                break;
            }
        }
    }

    alns
}

fn build_alignment_from_chain(
    idx: &GenomeIndex,
    q: &[u8],
    is_rev: bool,
    anchors: &[Anchor],
    chain: &[usize],
    cfg: &GmapConfig,
) -> Option<GmapAlignment> {
    let chrom_idx = anchors[chain[0]].chrom_idx as usize;
    let chrom = &idx.chroms[chrom_idx];
    let c_off = chrom.offset as usize;
    let c_end = c_off + chrom.len as usize;

    // Build initial diagonal list
    let mut blocks: Vec<(usize, usize, usize)> = Vec::with_capacity(chain.len());
    for &ci in chain {
        let a = anchors[ci];
        let diag = a.g_pos as usize - a.q_pos as usize;
        let qs = a.q_pos as usize;
        let qe = (a.q_pos + a.len) as usize;
        if let Some(last) = blocks.last_mut() {
            if last.2 == diag && qs <= last.1 + 12 {
                last.1 = last.1.max(qe);
                continue;
            }
        }
        blocks.push((qs, qe, diag));
    }

    // Refine junctions between adjacent exon blocks
    let mut refined: Vec<ExonBlock> = Vec::with_capacity(blocks.len());
    let mut plus_votes = 0i32;
    let mut minus_votes = 0i32;

    for i in 0..blocks.len() {
        let (mut qs, mut qe, diag) = blocks[i];
        if i == 0 {
            // Extend left up to 2 mismatches budget
            let mut mm_run = 0;
            while qs > 0 && diag + qs > c_off {
                let nq = qs - 1;
                let ng = diag + nq;
                if q[nq] == idx.genome[ng] && q[nq] != b'N' {
                    qs = nq;
                    mm_run = 0;
                } else {
                    mm_run += 1;
                    if mm_run > 2 {
                        break;
                    }
                    // only accept mismatch if next base matches
                    if nq > 0 && diag + nq > c_off && q[nq - 1] == idx.genome[diag + nq - 1] {
                        qs = nq;
                    } else {
                        break;
                    }
                }
            }
        }
        if i + 1 == blocks.len() {
            let mut mm_run = 0;
            while qe < q.len() && diag + qe < c_end {
                let ng = diag + qe;
                if q[qe] == idx.genome[ng] && q[qe] != b'N' {
                    qe += 1;
                    mm_run = 0;
                } else {
                    mm_run += 1;
                    if mm_run > 2 {
                        break;
                    }
                    if qe + 1 < q.len() && diag + qe + 1 < c_end && q[qe + 1] == idx.genome[diag + qe + 1] {
                        qe += 1;
                    } else {
                        break;
                    }
                }
            }
        }

        let prev_opt = refined.last_mut();
        if let Some(prev) = prev_opt {
            let d_left = prev.g_start + c_off - prev.q_start;
            let d_right = diag;
            if d_right > d_left && d_right - d_left >= cfg.min_intron {
                let win_lo = prev.q_end.min(qs).saturating_sub(12).max(prev.q_start + 1);
                let win_hi = prev.q_end.max(qs).saturating_add(12).min(qe.saturating_sub(1)).min(q.len());
                if let Some(sp) = refine_exon_junction(&idx.genome, q, d_left, d_right, win_lo, win_hi) {
                    prev.q_end = sp.split;
                    prev.g_end = (d_left + sp.split) - c_off;
                    qs = sp.split;
                    if sp.xs_strand == '+' {
                        plus_votes += 1;
                    } else if sp.xs_strand == '-' {
                        minus_votes += 1;
                    }
                } else {
                    // clamp non-overlapping
                    if qs < prev.q_end {
                        qs = prev.q_end;
                    }
                }
            } else if qs < prev.q_end {
                qs = prev.q_end;
            }
        }

        if qe <= qs || diag + qs < c_off || diag + qe > c_end {
            continue;
        }
        refined.push(ExonBlock {
            q_start: qs,
            q_end: qe,
            g_start: (diag + qs) - c_off,
            g_end: (diag + qe) - c_off,
            matches: 0,
            mismatches: 0,
        });
    }

    if refined.is_empty() {
        return None;
    }

    let mut total_matches = 0u32;
    let mut total_mismatches = 0u32;
    for ex in &mut refined {
        let qs = ex.q_start;
        let qe = ex.q_end;
        let gs = c_off + ex.g_start;
        let ge = c_off + ex.g_end;
        let mm = count_mismatches(&q[qs..qe], &idx.genome[gs..ge]);
        let elen = (qe - qs) as u32;
        ex.mismatches = mm;
        ex.matches = elen.saturating_sub(mm);
        total_matches += ex.matches;
        total_mismatches += ex.mismatches;
    }

    let min_req = (q.len() as u32 / 3).max(idx.k as u32);
    if total_matches < min_req {
        return None;
    }

    let xs_strand = if refined.len() > 1 {
        if plus_votes > minus_votes {
            '+'
        } else if minus_votes > plus_votes {
            '-'
        } else if is_rev {
            '-'
        } else {
            '+'
        }
    } else {
        '.'
    };

    let splice_bonus = (plus_votes.max(minus_votes)) * 10;
    let score = (total_matches as i32) * 2 - (total_mismatches as i32) * 4 + splice_bonus;

    Some(GmapAlignment {
        chrom_idx,
        is_rev,
        exons: refined,
        total_matches,
        total_mismatches,
        score,
        xs_strand,
        mapq: 60,
    })
}

pub fn align_cdna(idx: &GenomeIndex, rec: &SeqRecord, cfg: &GmapConfig) -> Vec<GmapAlignment> {
    let mut all = chain_anchors(idx, &rec.seq, false, cfg);
    let rc = revcomp(&rec.seq);
    all.extend(chain_anchors(idx, &rc, true, cfg));

    all.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.chrom_idx.cmp(&b.chrom_idx))
            .then_with(|| a.g_start().cmp(&b.g_start()))
            .then_with(|| a.is_rev.cmp(&b.is_rev))
    });

    if all.len() > 1 && all[0].score == all[1].score {
        all[0].mapq = 3;
    } else if all.len() > 1 {
        let diff = (all[0].score - all[1].score).max(0) as u32;
        all[0].mapq = diff.min(60) as u8;
    }
    all.truncate(cfg.npaths);
    all
}

pub fn write_sam_header<W: Write>(w: &mut W, idx: &GenomeIndex, prog: &str) -> std::io::Result<()> {
    writeln!(w, "@HD\tVN:1.6\tSO:unsorted")?;
    for c in &idx.chroms {
        writeln!(w, "@SQ\tSN:{}\tLN:{}", c.name, c.len)?;
    }
    writeln!(w, "@PG\tID:{prog}\tPN:{prog}\tVN:0.1.0")?;
    Ok(())
}

pub fn format_gmap_record(
    out: &mut String,
    idx: &GenomeIndex,
    rec: &SeqRecord,
    alns: &[GmapAlignment],
    cfg: &GmapConfig,
) {
    use std::fmt::Write as _;
    let q_len = rec.seq.len();

    match cfg.format {
        GmapFormat::Sam => {
            if alns.is_empty() {
                let seq_s = std::str::from_utf8(&rec.seq).unwrap_or("*");
                let _ = writeln!(out, "{}\t4\t*\t0\t0\t*\t*\t0\t0\t{}\t*", rec.name, seq_s);
                return;
            }
            for (rank, a) in alns.iter().enumerate() {
                let mut flag = 0u16;
                if a.is_rev {
                    flag |= 16;
                }
                if rank > 0 {
                    flag |= 256; // secondary
                }
                let chrom = &idx.chroms[a.chrom_idx].name;
                let pos1 = a.g_start() + 1;
                let cigar = a.cigar(q_len);
                let seq_vec;
                let seq_ref: &[u8] = if a.is_rev {
                    seq_vec = revcomp(&rec.seq);
                    &seq_vec
                } else {
                    &rec.seq
                };
                let seq_s = std::str::from_utf8(seq_ref).unwrap_or("*");
                let xs_tag = if a.exons.len() > 1 && (a.xs_strand == '+' || a.xs_strand == '-') {
                    format!("\tXS:A:{}", a.xs_strand)
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}\t{}\t*\t0\t0\t{}\t*\tNM:i:{}\tAS:i:{}{}",
                    rec.name, flag, chrom, pos1, a.mapq, cigar, seq_s, a.total_mismatches, a.score, xs_tag
                );
            }
        }
        GmapFormat::Gff3Gene => {
            for (rank, a) in alns.iter().enumerate() {
                let path = rank + 1;
                let chrom = &idx.chroms[a.chrom_idx].name;
                let strand = if a.xs_strand == '+' || a.xs_strand == '-' {
                    a.xs_strand
                } else if a.is_rev {
                    '-'
                } else {
                    '+'
                };
                let gs1 = a.g_start() + 1;
                let ge1 = a.g_end();
                let id = format!("{}.path{}", rec.name, path);
                let _ = writeln!(
                    out,
                    "{chrom}\tgmap-fast\tgene\t{gs1}\t{ge1}\t.\t{strand}\t.\tID={id};Name={}",
                    rec.name
                );
                let _ = writeln!(
                    out,
                    "{chrom}\tgmap-fast\tmRNA\t{gs1}\t{ge1}\t.\t{strand}\t.\tID={id}.mrna1;Parent={id};Name={}",
                    rec.name
                );
                for (ei, ex) in a.exons.iter().enumerate() {
                    let es1 = ex.g_start + 1;
                    let ee1 = ex.g_end;
                    let elen = (ex.q_end - ex.q_start).max(1);
                    let pct = (ex.matches as f64 * 100.0) / elen as f64;
                    let _ = writeln!(
                        out,
                        "{chrom}\tgmap-fast\texon\t{es1}\t{ee1}\t{pct:.1}\t{strand}\t.\tID={id}.exon{};Parent={id}.mrna1",
                        ei + 1
                    );
                }
            }
        }
        GmapFormat::Psl => {
            for a in alns {
                let chrom = &idx.chroms[a.chrom_idx];
                let strand = if a.is_rev { "-" } else { "+" };
                let qs = a.exons.first().map(|e| e.q_start).unwrap_or(0);
                let qe = a.exons.last().map(|e| e.q_end).unwrap_or(0);
                let ts = a.g_start();
                let te = a.g_end();
                let num_gaps = a.exons.len().saturating_sub(1);
                let t_gap_bases: usize = a
                    .exons
                    .windows(2)
                    .map(|w| w[1].g_start.saturating_sub(w[0].g_end))
                    .sum();
                let block_sizes: String = a
                    .exons
                    .iter()
                    .map(|e| (e.q_end - e.q_start).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
                    + ",";
                let q_starts: String = a
                    .exons
                    .iter()
                    .map(|e| e.q_start.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
                    + ",";
                let t_starts: String = a
                    .exons
                    .iter()
                    .map(|e| e.g_start.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
                    + ",";
                let _ = writeln!(
                    out,
                    "{}\t{}\t0\t0\t0\t0\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    a.total_matches,
                    a.total_mismatches,
                    num_gaps,
                    t_gap_bases,
                    strand,
                    rec.name,
                    q_len,
                    qs,
                    qe,
                    chrom.name,
                    chrom.len,
                    ts,
                    te,
                    a.exons.len(),
                    block_sizes,
                    q_starts,
                    t_starts
                );
            }
        }
        GmapFormat::Default => {
            let _ = writeln!(out, ">{}", rec.name);
            let _ = writeln!(out, "Paths ({}):", alns.len());
            for (rank, a) in alns.iter().enumerate() {
                let chrom = &idx.chroms[a.chrom_idx].name;
                let dir = if a.is_rev { "-" } else { "+" };
                let qs = a.exons.first().map(|e| e.q_start + 1).unwrap_or(0);
                let qe = a.exons.last().map(|e| e.q_end).unwrap_or(0);
                let _ = writeln!(
                    out,
                    "  Path {}: query {}..{} ({} bp) => genome {}{}:{}..{} ({} exons, score={}, mismatches={})",
                    rank + 1,
                    qs,
                    qe,
                    q_len,
                    dir,
                    chrom,
                    a.g_start() + 1,
                    a.g_end(),
                    a.exons.len(),
                    a.score,
                    a.total_mismatches
                );
            }
            let _ = writeln!(out);
        }
    }
}

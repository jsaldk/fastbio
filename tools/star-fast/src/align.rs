//! Clean-room STAR spliced RNA-seq alignment engine:
//! MMP seed clustering, collinear/indel/splice stitching, annotated & canonical
//! junction boundary optimization, short-overhang SJ rescue, local/end-to-end
//! SIMD extension, paired-end concordant stitching, and STAR scoring/filtering.

use crate::cli::{AlignEndsType, Config, FilterIntronMotifs, SamStrandField};
use crate::cuda::CudaSeed;
use crate::index::GenomeIndex;
use crate::seq::decode_base;
use crate::simd;

/// CIGAR operation matching SAM/BAM encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CigarOp {
    M(u32), // alignment match (match or mismatch)
    I(u32), // insertion to reference
    D(u32), // deletion from reference
    N(u32), // skipped region (intron)
    S(u32), // soft clipping
}

impl CigarOp {
    pub fn to_bam_word(self) -> u32 {
        match self {
            CigarOp::M(n) => n << 4,
            CigarOp::I(n) => (n << 4) | 1,
            CigarOp::D(n) => (n << 4) | 2,
            CigarOp::N(n) => (n << 4) | 3,
            CigarOp::S(n) => (n << 4) | 4,
        }
    }
}

/// Splice junction observed in an alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignSj {
    pub chr_idx: u32,
    pub start: u32, // 0-based chr coordinate (first base of intron)
    pub end: u32,   // 0-based chr coordinate (exclusive)
    pub motif: u8,  // 0=noncan, 1=GT/AG, 2=CT/AC, 3=GC/AG, 4=CT/GC, 5=AT/AC, 6=GT/AT
    pub strand: u8, // 0=unknown, 1='+', 2='-'
    pub annotated: bool,
    pub overhang: u32, // min(left_exon_len, right_exon_len)
}

/// Single-mate alignment candidate (in genomic forward coordinates).
#[derive(Clone, Debug)]
pub struct MateAlign {
    pub chr_idx: u32,
    pub pos: u32,       // 0-based start on chromosome
    pub ref_end: u32,   // 0-based exclusive end on chromosome
    pub is_rev: bool,   // true if aligned to '-' strand (RC of input read)
    pub raw_score: i32, // score BEFORE genomic length log2 penalty
    pub score: i32,     // full SE score INCLUDING genomic length log2 penalty
    pub matches: u32,
    pub mismatches: u32,
    pub del_count: u32,
    pub del_bases: u32,
    pub ins_count: u32,
    pub ins_bases: u32,
    pub mapped_len: u32, // aligned read bases (M + I)
    pub cigar: Vec<CigarOp>,
    pub sjs: Vec<AlignSj>,
    /// Genomic exon blocks `(start0, end0)` on `chr_idx` for GeneCounts & overlap checks.
    pub blocks: Vec<(u32, u32)>,
}

/// Full read (SE or PE) alignment hit.
#[derive(Clone, Debug)]
pub struct AlignmentHit {
    pub mate1: MateAlign,
    pub mate2: Option<MateAlign>,
    pub score: i32,      // combined pair score (or SE score)
    pub total_nm: u32,   // total mismatches across pair (STAR nM tag)
    pub xs_strand: u8,   // 0=none, 1='+', 2='-'
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmappedReason {
    TooManyLoci,
    TooManyMismatches,
    TooShort,
    Other,
}

#[derive(Clone, Debug)]
pub struct ReadResult {
    pub hits: Vec<AlignmentHit>,
    pub unmapped: Option<UnmappedReason>,
}

/// Canonical splice motif from genomic intron dinucleotides `(donor0, donor1, acc0, acc1)`.
/// Encoded bases: 0=A, 1=C, 2=G, 3=T.
#[inline]
pub fn classify_motif(d0: u8, d1: u8, a0: u8, a1: u8) -> (u8, u8) {
    match (d0, d1, a0, a1) {
        (2, 3, 0, 2) => (1, 1), // GT/AG (+)
        (1, 3, 0, 1) => (2, 2), // CT/AC (-)
        (2, 1, 0, 2) => (3, 1), // GC/AG (+)
        (1, 3, 2, 1) => (4, 2), // CT/GC (-)
        (0, 3, 0, 1) => (5, 1), // AT/AC (+)
        (2, 3, 0, 3) => (6, 2), // GT/AT (-)
        _ => (0, 0),            // non-canonical
    }
}

#[inline]
pub fn motif_category(motif: u8) -> usize {
    match motif {
        1 | 2 => 1, // GT/AG, CT/AC
        3 | 4 => 2, // GC/AG, CT/GC
        5 | 6 => 3, // AT/AC, GT/AT
        _ => 0,     // non-canonical
    }
}

#[inline]
pub fn motif_penalty(cfg: &Config, motif: u8, annotated: bool) -> i32 {
    if annotated {
        return cfg.score_gap + cfg.sjdb_score;
    }
    let mpen = match motif {
        1 | 2 => 0,
        3 | 4 => cfg.score_gap_gcag,
        5 | 6 => cfg.score_gap_atac,
        _ => cfg.score_gap_noncan,
    };
    cfg.score_gap + mpen
}

#[inline]
pub fn genomic_len_penalty(cfg: &Config, span: u32) -> i32 {
    if span <= 1 || cfg.score_genomic_length_log2scale == 0.0 {
        return 0;
    }
    (cfg.score_genomic_length_log2scale * (span as f64).log2()).round() as i32
}

#[inline]
pub fn star_mapq(nh: usize) -> u8 {
    match nh {
        0 => 0,
        1 => 255,
        2 => 3,
        3 | 4 => 1,
        _ => 0,
    }
}

#[inline]
pub(crate) fn push_u32(s: &mut String, mut v: u32) {
    let mut tmp = [0u8; 10];
    let mut i = 10usize;
    if v == 0 {
        s.push('0');
        return;
    }
    while v > 0 {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    // SAFETY: tmp[i..10] contains only ASCII digits.
    s.push_str(unsafe { std::str::from_utf8_unchecked(&tmp[i..10]) });
}

#[inline]
pub(crate) fn push_i32(s: &mut String, v: i32) {
    if v < 0 {
        s.push('-');
        push_u32(s, v.unsigned_abs());
    } else {
        push_u32(s, v as u32);
    }
}

#[inline]
fn ungapped_score_fast(q: &[u8], r: &[u8]) -> (i32, u32, u32, u32) {
    let n = q.len().min(r.len());
    if n >= 32 {
        return simd::ungapped_score(q, r);
    }
    let mut matches = 0u32;
    let mut mismatches = 0u32;
    let mut n_count = 0u32;
    for i in 0..n {
        let qb = q[i];
        let rb = r[i];
        if qb >= 4 || rb >= 4 {
            n_count += 1;
        } else if qb == rb {
            matches += 1;
        } else {
            mismatches += 1;
        }
    }
    (matches as i32 - mismatches as i32, matches, mismatches, n_count)
}

/// Write exact SAM `MD:Z:` string directly into `md` without allocating an intermediate String.
pub fn write_md_tag_into(idx: &GenomeIndex, mate: &MateAlign, q_oriented: &[u8], md: &mut String) {
    let chr_off = idx.chroms[mate.chr_idx as usize].offset as usize;
    let mut q_pos = 0usize;
    let mut g_pos = mate.pos as usize;
    let mut match_run = 0u32;

    for &op in &mate.cigar {
        match op {
            CigarOp::S(n) => {
                q_pos += n as usize;
            }
            CigarOp::I(n) => {
                q_pos += n as usize;
            }
            CigarOp::N(n) => {
                g_pos += n as usize;
            }
            CigarOp::D(n) => {
                push_u32(md, match_run);
                md.push('^');
                match_run = 0;
                for k in 0..n as usize {
                    let rb = idx.genome[chr_off + g_pos + k];
                    md.push(decode_base(rb) as char);
                }
                g_pos += n as usize;
            }
            CigarOp::M(n) => {
                for k in 0..n as usize {
                    let qb = q_oriented[q_pos + k];
                    let rb = idx.genome[chr_off + g_pos + k];
                    if qb < 4 && rb < 4 && qb == rb {
                        match_run += 1;
                    } else {
                        push_u32(md, match_run);
                        match_run = 0;
                        md.push(decode_base(rb) as char);
                    }
                }
                q_pos += n as usize;
                g_pos += n as usize;
            }
        }
    }
    push_u32(md, match_run);
}

/// Compute exact SAM `MD:Z:` string from aligned blocks, reference genome, and read bases.
pub fn compute_md_tag(idx: &GenomeIndex, mate: &MateAlign, q_oriented: &[u8]) -> String {
    let mut md = String::with_capacity(32);
    write_md_tag_into(idx, mate, q_oriented, &mut md);
    md
}

/// Write CIGAR operations directly into `s` without allocating an intermediate String.
#[inline]
pub fn write_cigar_into(s: &mut String, cigar: &[CigarOp]) {
    for &op in cigar {
        let (n, ch) = match op {
            CigarOp::M(n) => (n, 'M'),
            CigarOp::I(n) => (n, 'I'),
            CigarOp::D(n) => (n, 'D'),
            CigarOp::N(n) => (n, 'N'),
            CigarOp::S(n) => (n, 'S'),
        };
        push_u32(s, n);
        s.push(ch);
    }
}

/// Format CIGAR operations into standard SAM CIGAR string.
pub fn format_cigar(cigar: &[CigarOp]) -> String {
    let mut s = String::with_capacity(cigar.len() * 4);
    write_cigar_into(&mut s, cigar);
    s
}

#[derive(Clone, Copy, Debug)]
struct Anchor {
    chr_idx: u32,
    strand: u8, // 0=fwd, 1=rc
    q_start: u32,
    q_end: u32,
    g_start: u32, // 0-based chr coord
    g_end: u32,
}

#[derive(Clone, Copy, Debug)]
enum Bridge {
    Collinear {
        score: i32,
    },
    Deletion {
        split_q: u32, // read coordinate where deletion occurs
        del_len: u32,
        score: i32,
    },
    Insertion {
        split_q: u32, // read coordinate where insertion starts
        ins_len: u32,
        score: i32,
    },
    Splice {
        split_q: u32, // read coordinate where intron starts (after left exon)
        donor: u32,   // 0-based chr intron start
        acceptor: u32, // 0-based chr intron end (exclusive)
        motif: u8,
        strand: u8,
        annotated: bool,
        score: i32,
    },
}

fn push_cigar(cigar: &mut Vec<CigarOp>, op: CigarOp) {
    match (cigar.last_mut(), op) {
        (Some(CigarOp::M(a)), CigarOp::M(b)) => *a += b,
        (Some(CigarOp::I(a)), CigarOp::I(b)) => *a += b,
        (Some(CigarOp::D(a)), CigarOp::D(b)) => *a += b,
        (Some(CigarOp::N(a)), CigarOp::N(b)) => *a += b,
        (Some(CigarOp::S(a)), CigarOp::S(b)) => *a += b,
        (_, CigarOp::M(0) | CigarOp::I(0) | CigarOp::D(0) | CigarOp::N(0) | CigarOp::S(0)) => {}
        _ => cigar.push(op),
    }
}

/// Evaluate optimal transition between two anchors `a` and `b` on the same `(chr_idx, strand)`.
fn evaluate_bridge(
    idx: &GenomeIndex,
    cfg: &Config,
    q: &[u8],
    a: Anchor,
    b: Anchor,
    max_intron: u32,
) -> Option<Bridge> {
    if b.q_start <= a.q_start || b.q_end <= a.q_end {
        return None;
    }
    if b.g_start <= a.g_start || b.g_end <= a.g_end {
        return None;
    }
    let chr = &idx.chroms[a.chr_idx as usize];
    let chr_seq = &idx.genome[chr.offset as usize..(chr.offset + chr.len) as usize];

    let diag_a = a.g_start as i64 - a.q_start as i64;
    let diag_b = b.g_start as i64 - b.q_start as i64;
    let diag_diff = diag_b - diag_a;

    // Case 1: Same diagonal (collinear, separated by SNPs or overlapping)
    if diag_diff == 0 {
        if b.q_start <= a.q_end {
            // Overlapping on same diagonal
            let extra_q = b.q_end - a.q_end;
            return Some(Bridge::Collinear {
                score: extra_q as i32,
            });
        }
        let (gap_sc, _, _, _) = ungapped_score_fast(
            &q[a.q_end as usize..b.q_start as usize],
            &chr_seq[a.g_end as usize..b.g_start as usize],
        );
        let b_len = b.q_end - b.q_start;
        return Some(Bridge::Collinear {
            score: gap_sc + b_len as i32,
        });
    }

    // Case 2: Small deletion (0 < diag_diff < align_intron_min)
    if diag_diff > 0 && (diag_diff as u32) < cfg.align_intron_min {
        let del_len = diag_diff as u32;
        let lo_q = a.q_end.min(b.q_start).max(a.q_start + 1);
        let hi_q = a.q_end.max(b.q_start).min(b.q_end - 1);
        if lo_q > hi_q {
            return None;
        }
        // Score across [lo_q..hi_q] choosing split_q where left uses diag_a and right uses diag_b
        let mut best_sc = i32::MIN;
        let mut best_s = lo_q;
        for s in lo_q..=hi_q {
            let mut sc = 0i32;
            if s > a.q_end {
                let (s1, _, _, _) = ungapped_score_fast(
                    &q[a.q_end as usize..s as usize],
                    &chr_seq[(a.q_end as i64 + diag_a) as usize..(s as i64 + diag_a) as usize],
                );
                sc += s1;
            } else {
                let ov = a.q_end - s;
                sc -= ov as i32;
            }
            if b.q_start > s {
                let (s2, _, _, _) = ungapped_score_fast(
                    &q[s as usize..b.q_start as usize],
                    &chr_seq[(s as i64 + diag_b) as usize..(b.q_start as i64 + diag_b) as usize],
                );
                sc += s2;
                sc += (b.q_end - b.q_start) as i32;
            } else {
                let b_rem = b.q_end - s;
                sc += b_rem as i32;
            }
            if sc > best_sc {
                best_sc = sc;
                best_s = s;
            }
        }
        let pen = cfg.score_del_open + (del_len as i32) * cfg.score_del_base;
        return Some(Bridge::Deletion {
            split_q: best_s,
            del_len,
            score: best_sc + pen,
        });
    }

    // Case 3: Small insertion (-(align_intron_min) < diag_diff < 0)
    if diag_diff < 0 && ((-diag_diff) as u32) < cfg.align_intron_min {
        let ins_len = (-diag_diff) as u32;
        if b.q_end <= a.q_start + ins_len + 1 {
            return None;
        }
        let lo_q = a.q_end.min(b.q_start.saturating_sub(ins_len)).max(a.q_start + 1);
        let hi_q = a
            .q_end
            .max(b.q_start.saturating_sub(ins_len))
            .min(b.q_end.saturating_sub(ins_len + 1));
        if lo_q > hi_q {
            return None;
        }
        let mut best_sc = i32::MIN;
        let mut best_s = lo_q;
        for s in lo_q..=hi_q {
            let right_q = s + ins_len;
            let mut sc = 0i32;
            if s > a.q_end {
                let (s1, _, _, _) = ungapped_score_fast(
                    &q[a.q_end as usize..s as usize],
                    &chr_seq[(a.q_end as i64 + diag_a) as usize..(s as i64 + diag_a) as usize],
                );
                sc += s1;
            } else {
                sc -= (a.q_end - s) as i32;
            }
            if b.q_start > right_q {
                let (s2, _, _, _) = ungapped_score_fast(
                    &q[right_q as usize..b.q_start as usize],
                    &chr_seq
                        [(right_q as i64 + diag_b) as usize..(b.q_start as i64 + diag_b) as usize],
                );
                sc += s2;
                sc += (b.q_end - b.q_start) as i32;
            } else {
                let b_rem = b.q_end - right_q;
                sc += b_rem as i32;
            }
            if sc > best_sc {
                best_sc = sc;
                best_s = s;
            }
        }
        let pen = cfg.score_ins_open + (ins_len as i32) * cfg.score_ins_base;
        return Some(Bridge::Insertion {
            split_q: best_s,
            ins_len,
            score: best_sc + pen,
        });
    }

    // Case 4: Splice junction (align_intron_min <= diag_diff <= max_intron)
    if diag_diff >= cfg.align_intron_min as i64 && diag_diff <= max_intron as i64 {
        let intron_len = diag_diff as u32;
        let margin = 12u32;
        let lo_q = a
            .q_end
            .min(b.q_start)
            .saturating_sub(margin)
            .max(a.q_start + 1);
        let hi_q = (a.q_end.max(b.q_start) + margin).min(b.q_end.saturating_sub(1));
        if lo_q > hi_q {
            return None;
        }

        let mut best: Option<Bridge> = None;
        let mut best_total_sc = i32::MIN;

        for s in lo_q..=hi_q {
            let donor = (s as i64 + diag_a) as u32;
            let acceptor = donor + intron_len;
            if acceptor + 1 >= chr.len || donor + 2 > acceptor {
                continue;
            }
            let d0 = chr_seq[donor as usize];
            let d1 = chr_seq[donor as usize + 1];
            let a0 = chr_seq[acceptor as usize - 2];
            let a1 = chr_seq[acceptor as usize - 1];
            let (motif, mut sj_strand) = classify_motif(d0, d1, a0, a1);

            let (annotated, ann_strand, in_sjdb) =
                match idx.sj_map.get(&(a.chr_idx, donor, acceptor)) {
                    Some(&(st, is_ann)) => (is_ann, st, true),
                    None => (false, 0, false),
                };
            if sj_strand == 0 && ann_strand != 0 {
                sj_strand = ann_strand;
            }

            // Check motif filter early
            if !annotated
                && motif == 0
                && (cfg.out_filter_intron_motifs != FilterIntronMotifs::None
                    || cfg.out_sam_strand_field == SamStrandField::IntronMotif)
            {
                continue;
            }
            if annotated
                && motif == 0
                && (cfg.out_filter_intron_motifs == FilterIntronMotifs::RemoveNoncanonical
                    || cfg.out_sam_strand_field == SamStrandField::IntronMotif)
            {
                continue;
            }

            // Compute match/mismatch delta across split_q
            let mut mm = 0u32;
            let mut base_sc = 0i32;
            if s > a.q_end {
                let g0 = (a.q_end as i64 + diag_a) as usize;
                let g1 = (s as i64 + diag_a) as usize;
                if g1 > chr_seq.len() {
                    continue;
                }
                let (s1, _, mm1, _) =
                    ungapped_score_fast(&q[a.q_end as usize..s as usize], &chr_seq[g0..g1]);
                base_sc += s1;
                mm += mm1;
            } else {
                base_sc -= (a.q_end - s) as i32;
            }

            if b.q_start > s {
                let g0 = (s as i64 + diag_b) as usize;
                let g1 = (b.q_start as i64 + diag_b) as usize;
                if g1 > chr_seq.len() {
                    continue;
                }
                let (s2, _, mm2, _) =
                    ungapped_score_fast(&q[s as usize..b.q_start as usize], &chr_seq[g0..g1]);
                base_sc += s2;
                mm += mm2;
                base_sc += (b.q_end - b.q_start) as i32;
            } else {
                let b_rem = b.q_end - s;
                base_sc += b_rem as i32;
            }

            // Check alignSJstitchMismatchNmax for unannotated junctions
            let cat = motif_category(motif);
            let max_stitch_mm = cfg.align_sj_stitch_mismatch_nmax[cat];
            if !in_sjdb && max_stitch_mm >= 0 && (mm as i32) > max_stitch_mm {
                continue;
            }

            let sj_pen = motif_penalty(cfg, motif, annotated);
            let total_sc = base_sc + sj_pen;
            if total_sc > best_total_sc {
                best_total_sc = total_sc;
                best = Some(Bridge::Splice {
                    split_q: s,
                    donor,
                    acceptor,
                    motif,
                    strand: sj_strand,
                    annotated,
                    score: total_sc,
                });
            }
        }
        return best;
    }

    None
}

/// Build a full `MateAlign` from a sequence of chained anchors + bridges,
/// performing 5'/3' short-overhang SJ rescue and local/end-to-end SIMD extension.
fn finalize_chain(
    idx: &GenomeIndex,
    cfg: &Config,
    q: &[u8],
    anchors: &[Anchor],
    bridges: &[Bridge],
    extend_5p: bool,
    extend_3p: bool,
) -> Option<MateAlign> {
    if anchors.is_empty() {
        return None;
    }
    let chr_idx = anchors[0].chr_idx;
    let is_rev = anchors[0].strand == 1;
    let chr = &idx.chroms[chr_idx as usize];
    let chr_seq = &idx.genome[chr.offset as usize..(chr.offset + chr.len) as usize];
    let qlen = q.len() as u32;

    // Represent chain as exon segments `(q_start, q_end, g_start, g_end)` plus junctions/indels
    #[derive(Clone, Copy)]
    enum Link {
        Del(u32),
        Ins(u32),
        Sj {
            donor: u32,
            acceptor: u32,
            motif: u8,
            strand: u8,
            annotated: bool,
        },
    }

    let mut segs: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(anchors.len() + 2);
    let mut links: Vec<Link> = Vec::with_capacity(bridges.len() + 2);

    let mut cur_qs = anchors[0].q_start;
    let mut cur_qe = anchors[0].q_end;
    let mut cur_gs = anchors[0].g_start;
    let mut cur_ge = anchors[0].g_end;

    for (bi, &br) in bridges.iter().enumerate() {
        let next = anchors[bi + 1];
        match br {
            Bridge::Collinear { .. } => {
                cur_qe = next.q_end;
                cur_ge = next.g_end;
            }
            Bridge::Deletion {
                split_q, del_len, ..
            } => {
                let diag_a = cur_gs as i64 - cur_qs as i64;
                let diag_b = next.g_start as i64 - next.q_start as i64;
                let ge1 = (split_q as i64 + diag_a) as u32;
                segs.push((cur_qs, split_q, cur_gs, ge1));
                links.push(Link::Del(del_len));
                cur_qs = split_q;
                cur_qe = next.q_end;
                cur_gs = (split_q as i64 + diag_b) as u32;
                cur_ge = next.g_end;
            }
            Bridge::Insertion {
                split_q, ins_len, ..
            } => {
                let diag_a = cur_gs as i64 - cur_qs as i64;
                let diag_b = next.g_start as i64 - next.q_start as i64;
                let ge1 = (split_q as i64 + diag_a) as u32;
                segs.push((cur_qs, split_q, cur_gs, ge1));
                links.push(Link::Ins(ins_len));
                cur_qs = split_q + ins_len;
                cur_qe = next.q_end;
                cur_gs = (cur_qs as i64 + diag_b) as u32;
                cur_ge = next.g_end;
            }
            Bridge::Splice {
                split_q,
                donor,
                acceptor,
                motif,
                strand,
                annotated,
                ..
            } => {
                segs.push((cur_qs, split_q, cur_gs, donor));
                links.push(Link::Sj {
                    donor,
                    acceptor,
                    motif,
                    strand,
                    annotated,
                });
                cur_qs = split_q;
                cur_qe = next.q_end;
                cur_gs = acceptor;
                cur_ge = next.g_end;
            }
        }
    }
    segs.push((cur_qs, cur_qe, cur_gs, cur_ge));

    // --- 5' (left) extension + short-overhang SJDB rescue ---
    {
        let (qs, qe, gs, ge) = segs[0];
        let max_left = qs.min(gs);
        if max_left > 0 {
            let (ungap_sc, ext_len, _, _) = if extend_5p {
                let (sc, m, mm, _) = simd::ungapped_score(
                    &q[(qs - max_left) as usize..qs as usize],
                    &chr_seq[(gs - max_left) as usize..gs as usize],
                );
                (sc, max_left, m, mm)
            } else {
                simd::best_local_ext(
                    &q[(qs - max_left) as usize..qs as usize],
                    &chr_seq[(gs - max_left) as usize..gs as usize],
                    false,
                )
            };

            // Check if jumping across an annotated/2-pass SJ at the 5' end beats ungapped!
            let mut best_sj_5p: Option<(i32, u32, u32, u32, u8, u8, bool)> = None;
            let acc_list = &idx.sj_by_acceptor[chr_idx as usize];
            if !acc_list.is_empty() && qs >= cfg.align_sjdb_overhang_min {
                let search_lo = gs.saturating_sub(qs + 4);
                let search_hi = (gs + 16).min(ge.saturating_sub(1));
                let p0 = acc_list.partition_point(|e| e.end < search_lo);
                for e in &acc_list[p0..] {
                    if e.end > search_hi {
                        break;
                    }
                    // Shift split point in read to align at e.end
                    let shift = e.end as i64 - gs as i64;
                    let split_q = qs as i64 + shift;
                    if split_q < cfg.align_sjdb_overhang_min as i64 || split_q >= qe as i64 {
                        continue;
                    }
                    let sq = split_q as u32;
                    if e.start < sq {
                        continue;
                    }
                    let donor_ext_max = sq.min(e.start);
                    let (ext_sc, ext_l, _, _) = simd::best_local_ext(
                        &q[(sq - donor_ext_max) as usize..sq as usize],
                        &chr_seq[(e.start - donor_ext_max) as usize..e.start as usize],
                        false,
                    );
                    if ext_l < cfg.align_sjdb_overhang_min {
                        continue;
                    }
                    // Adjust score for moving boundary between gs and e.end
                    let adj = if shift < 0 {
                        let (s0, _, _, _) = simd::ungapped_score(
                            &q[sq as usize..qs as usize],
                            &chr_seq[e.end as usize..gs as usize],
                        );
                        s0
                    } else if shift > 0 {
                        let (s0, _, _, _) = simd::ungapped_score(
                            &q[qs as usize..sq as usize],
                            &chr_seq[gs as usize..e.end as usize],
                        );
                        -s0
                    } else {
                        0
                    };
                    let d0 = chr_seq[e.start as usize];
                    let d1 = chr_seq[e.start as usize + 1];
                    let a0 = chr_seq[e.end as usize - 2];
                    let a1 = chr_seq[e.end as usize - 1];
                    let (motif, mut st) = classify_motif(d0, d1, a0, a1);
                    if st == 0 {
                        st = e.strand;
                    }
                    let cand_sc = ext_sc + adj + motif_penalty(cfg, motif, e.annotated);
                    if cand_sc > ungap_sc
                        && best_sj_5p.is_none_or(|b| cand_sc > b.0)
                    {
                        best_sj_5p = Some((cand_sc, sq, ext_l, e.start, motif, st, e.annotated));
                        let _ = e.end;
                    }
                }
            }

            if let Some((_sc, sq, ext_l, donor, motif, st, annotated)) = best_sj_5p {
                // Find the matching acceptor again from shift
                let acceptor = (gs as i64 + (sq as i64 - qs as i64)) as u32;
                segs[0] = (sq, qe, acceptor, ge);
                segs.insert(0, (sq - ext_l, sq, donor - ext_l, donor));
                links.insert(
                    0,
                    Link::Sj {
                        donor,
                        acceptor,
                        motif,
                        strand: st,
                        annotated,
                    },
                );
            } else if ext_len > 0 {
                segs[0] = (qs - ext_len, qe, gs - ext_len, ge);
            }
        }
    }

    // --- 3' (right) extension + short-overhang SJDB rescue ---
    {
        let last = segs.len() - 1;
        let (qs, qe, gs, ge) = segs[last];
        let rem_q = qlen - qe;
        let rem_g = chr.len - ge;
        let max_right = rem_q.min(rem_g);
        if max_right > 0 {
            let (ungap_sc, ext_len, _, _) = if extend_3p {
                let (sc, m, mm, _) = simd::ungapped_score(
                    &q[qe as usize..(qe + max_right) as usize],
                    &chr_seq[ge as usize..(ge + max_right) as usize],
                );
                (sc, max_right, m, mm)
            } else {
                simd::best_local_ext(
                    &q[qe as usize..(qe + max_right) as usize],
                    &chr_seq[ge as usize..(ge + max_right) as usize],
                    true,
                )
            };

            type Sj3pCand = (i32, u32, u32, u32, u32, u8, u8, bool);
            let mut best_sj_3p: Option<Sj3pCand> = None;
            let don_list = &idx.sj_by_donor[chr_idx as usize];
            if !don_list.is_empty() && rem_q >= cfg.align_sjdb_overhang_min {
                let search_lo = ge.saturating_sub(16).max(gs + 1);
                let search_hi = (ge + rem_q + 4).min(chr.len);
                let p0 = don_list.partition_point(|e| e.start < search_lo);
                for e in &don_list[p0..] {
                    if e.start > search_hi {
                        break;
                    }
                    let shift = e.start as i64 - ge as i64;
                    let split_q = qe as i64 + shift;
                    if split_q <= qs as i64 || (qlen as i64 - split_q) < cfg.align_sjdb_overhang_min as i64 {
                        continue;
                    }
                    let sq = split_q as u32;
                    let acc_rem_q = qlen - sq;
                    let acc_rem_g = chr.len.saturating_sub(e.end);
                    let max_r = acc_rem_q.min(acc_rem_g);
                    if max_r < cfg.align_sjdb_overhang_min {
                        continue;
                    }
                    let (ext_sc, ext_l, _, _) = simd::best_local_ext(
                        &q[sq as usize..(sq + max_r) as usize],
                        &chr_seq[e.end as usize..(e.end + max_r) as usize],
                        true,
                    );
                    if ext_l < cfg.align_sjdb_overhang_min {
                        continue;
                    }
                    let adj = if shift > 0 {
                        let (s0, _, _, _) = simd::ungapped_score(
                            &q[qe as usize..sq as usize],
                            &chr_seq[ge as usize..e.start as usize],
                        );
                        s0
                    } else if shift < 0 {
                        let (s0, _, _, _) = simd::ungapped_score(
                            &q[sq as usize..qe as usize],
                            &chr_seq[e.start as usize..ge as usize],
                        );
                        -s0
                    } else {
                        0
                    };
                    let d0 = chr_seq[e.start as usize];
                    let d1 = chr_seq[e.start as usize + 1];
                    let a0 = chr_seq[e.end as usize - 2];
                    let a1 = chr_seq[e.end as usize - 1];
                    let (motif, mut st) = classify_motif(d0, d1, a0, a1);
                    if st == 0 {
                        st = e.strand;
                    }
                    let cand_sc = ext_sc + adj + motif_penalty(cfg, motif, e.annotated);
                    if cand_sc > ungap_sc
                        && best_sj_3p.is_none_or(|b| cand_sc > b.0)
                    {
                        best_sj_3p =
                            Some((cand_sc, sq, ext_l, e.start, e.end, motif, st, e.annotated));
                    }
                }
            }

            if let Some((_sc, sq, ext_l, donor, acceptor, motif, st, annotated)) = best_sj_3p {
                segs[last] = (qs, sq, gs, donor);
                segs.push((sq, sq + ext_l, acceptor, acceptor + ext_l));
                links.push(Link::Sj {
                    donor,
                    acceptor,
                    motif,
                    strand: st,
                    annotated,
                });
            } else if ext_len > 0 {
                segs[last] = (qs, qe + ext_len, gs, ge + ext_len);
            }
        }
    }

    // Build exact CIGAR, exact match/mismatch/indel counts, SJs, blocks, and score
    let mut cigar = Vec::with_capacity(segs.len() * 2 + 2);
    if segs[0].0 > 0 {
        push_cigar(&mut cigar, CigarOp::S(segs[0].0));
    }

    let mut total_matches = 0u32;
    let mut total_mismatches = 0u32;
    let mut raw_score = 0i32;
    let mut del_count = 0u32;
    let mut del_bases = 0u32;
    let mut ins_count = 0u32;
    let mut ins_bases = 0u32;
    let mut mapped_len = 0u32;
    let mut sjs = Vec::new();
    let mut blocks = Vec::with_capacity(segs.len());

    // Track per-exon lengths around each splice junction for overhang filtering
    let mut exon_lens: Vec<u32> = Vec::with_capacity(segs.len());
    for &(qs, qe, gs, ge) in &segs {
        if qe <= qs || ge <= gs || qe - qs != ge - gs {
            return None;
        }
        let len = qe - qs;
        exon_lens.push(len);
        let (sc, m, mm, _) =
            simd::ungapped_score(&q[qs as usize..qe as usize], &chr_seq[gs as usize..ge as usize]);
        raw_score += sc;
        total_matches += m;
        total_mismatches += mm;
        mapped_len += len;
        blocks.push((gs, ge));
    }

    for i in 0..segs.len() {
        let len = segs[i].1 - segs[i].0;
        push_cigar(&mut cigar, CigarOp::M(len));
        if i < links.len() {
            match links[i] {
                Link::Del(d) => {
                    push_cigar(&mut cigar, CigarOp::D(d));
                    del_count += 1;
                    del_bases += d;
                    raw_score += cfg.score_del_open + (d as i32) * cfg.score_del_base;
                }
                Link::Ins(ins) => {
                    push_cigar(&mut cigar, CigarOp::I(ins));
                    ins_count += 1;
                    ins_bases += ins;
                    mapped_len += ins;
                    raw_score += cfg.score_ins_open + (ins as i32) * cfg.score_ins_base;
                }
                Link::Sj {
                    donor,
                    acceptor,
                    motif,
                    strand,
                    annotated,
                } => {
                    // Compute overhang as full aligned bases on left and right of this SJ
                    let left_ov: u32 = exon_lens[..=i].iter().sum();
                    let right_ov: u32 = exon_lens[i + 1..].iter().sum();
                    let min_ov = left_ov.min(right_ov);
                    let req_ov = if annotated {
                        cfg.align_sjdb_overhang_min
                    } else {
                        cfg.align_sj_overhang_min
                    };
                    if min_ov < req_ov {
                        return None;
                    }
                    push_cigar(&mut cigar, CigarOp::N(acceptor - donor));
                    raw_score += motif_penalty(cfg, motif, annotated);
                    sjs.push(AlignSj {
                        chr_idx,
                        start: donor,
                        end: acceptor,
                        motif,
                        strand,
                        annotated,
                        overhang: min_ov,
                    });
                }
            }
        }
    }

    let last_qe = segs[segs.len() - 1].1;
    if last_qe < qlen {
        push_cigar(&mut cigar, CigarOp::S(qlen - last_qe));
    }

    // Check splice junction strand consistency within mate
    if cfg.out_filter_intron_strands_remove_inconsistent && sjs.len() > 1 {
        let mut s0 = 0u8;
        for sj in &sjs {
            if sj.strand != 0 {
                if s0 == 0 {
                    s0 = sj.strand;
                } else if s0 != sj.strand {
                    return None;
                }
            }
        }
    }

    // Check alignSplicedMateMapLmin if spliced
    if !sjs.is_empty() {
        let min_spl = cfg
            .align_spliced_mate_map_lmin
            .max((cfg.align_spliced_mate_map_lmin_over_lmate * qlen as f64) as u32);
        if mapped_len < min_spl {
            return None;
        }
    }

    let pos = segs[0].2;
    let ref_end = segs[segs.len() - 1].3;
    let span = ref_end.saturating_sub(pos);
    let score = raw_score + genomic_len_penalty(cfg, span);

    // Merge adjacent contiguous exon blocks (across small indels) for gene overlap checks
    let mut merged_blocks: Vec<(u32, u32)> = Vec::with_capacity(blocks.len());
    for (bs, be) in blocks {
        if let Some(last) = merged_blocks.last_mut() {
            if bs <= last.1 + cfg.align_intron_min {
                if be > last.1 {
                    last.1 = be;
                }
                continue;
            }
        }
        merged_blocks.push((bs, be));
    }

    Some(MateAlign {
        chr_idx,
        pos,
        ref_end,
        is_rev,
        raw_score,
        score,
        matches: total_matches,
        mismatches: total_mismatches,
        del_count,
        del_bases,
        ins_count,
        ins_bases,
        mapped_len,
        cigar,
        sjs,
        blocks: merged_blocks,
    })
}

/// Try fast banded SW indel rescue on a single anchor whose ungapped extension stops early
/// (e.g. a 2-bp deletion or insertion near read center where only one side met seed length).
fn try_single_anchor_indel_rescue(
    idx: &GenomeIndex,
    cfg: &Config,
    q: &[u8],
    anc: Anchor,
    extend_5p: bool,
    extend_3p: bool,
) -> Option<MateAlign> {
    let chr = &idx.chroms[anc.chr_idx as usize];
    let chr_seq = &idx.genome[chr.offset as usize..(chr.offset + chr.len) as usize];
    let qlen = q.len() as u32;

    // Only needed when an unaligned tail >= 10 bp exists
    let left_rem = anc.q_start;
    let right_rem = qlen - anc.q_end;
    if left_rem < 10 && right_rem < 10 {
        return None;
    }

    let mut best: Option<MateAlign> = None;
    let max_indel = (cfg.align_intron_min - 1).min(16) as i32;

    // Try single deletion or insertion right at the 3' edge of `anc`
    if right_rem >= 10 {
        let diag_a = anc.g_start as i64 - anc.q_start as i64;
        for shift in 1..=max_indel {
            // Try deletion of length `shift`
            let g2 = anc.g_end + shift as u32;
            if g2 + right_rem <= chr.len {
                let (sc, ext_l, _, _) = simd::best_local_ext(
                    &q[anc.q_end as usize..qlen as usize],
                    &chr_seq[g2 as usize..(g2 + right_rem) as usize],
                    true,
                );
                if ext_l >= 8 && sc + cfg.score_del_open + shift * cfg.score_del_base > 0 {
                    let b = Anchor {
                        chr_idx: anc.chr_idx,
                        strand: anc.strand,
                        q_start: anc.q_end,
                        q_end: anc.q_end + ext_l,
                        g_start: g2,
                        g_end: g2 + ext_l,
                    };
                    if let Some(br) = evaluate_bridge(idx, cfg, q, anc, b, 0) {
                        if let Some(ma) =
                            finalize_chain(idx, cfg, q, &[anc, b], &[br], extend_5p, extend_3p)
                        {
                            if best.as_ref().is_none_or(|x| ma.score > x.score) {
                                best = Some(ma);
                            }
                        }
                    }
                }
            }
            // Try insertion of length `shift`
            if anc.q_end + (shift as u32) + 8 <= qlen {
                let q2 = anc.q_end + shift as u32;
                let rq = qlen - q2;
                if anc.g_end + rq <= chr.len {
                    let (sc, ext_l, _, _) = simd::best_local_ext(
                        &q[q2 as usize..qlen as usize],
                        &chr_seq[anc.g_end as usize..(anc.g_end + rq) as usize],
                        true,
                    );
                    if ext_l >= 8 && sc + cfg.score_ins_open + shift * cfg.score_ins_base > 0 {
                        let b = Anchor {
                            chr_idx: anc.chr_idx,
                            strand: anc.strand,
                            q_start: q2,
                            q_end: q2 + ext_l,
                            g_start: anc.g_end,
                            g_end: anc.g_end + ext_l,
                        };
                        if let Some(br) = evaluate_bridge(idx, cfg, q, anc, b, 0) {
                            if let Some(ma) =
                                finalize_chain(idx, cfg, q, &[anc, b], &[br], extend_5p, extend_3p)
                            {
                                if best.as_ref().is_none_or(|x| ma.score > x.score) {
                                    best = Some(ma);
                                }
                            }
                        }
                    }
                }
            }
            let _ = diag_a;
        }
    }

    // Try single deletion or insertion right at the 5' edge of `anc`
    if left_rem >= 10 {
        for shift in 1..=max_indel {
            // Deletion before anc
            if anc.g_start >= left_rem + shift as u32 {
                let g2_end = anc.g_start - shift as u32;
                let (sc, ext_l, _, _) = simd::best_local_ext(
                    &q[0..anc.q_start as usize],
                    &chr_seq[(g2_end - left_rem) as usize..g2_end as usize],
                    false,
                );
                if ext_l >= 8 && sc + cfg.score_del_open + shift * cfg.score_del_base > 0 {
                    let a = Anchor {
                        chr_idx: anc.chr_idx,
                        strand: anc.strand,
                        q_start: anc.q_start - ext_l,
                        q_end: anc.q_start,
                        g_start: g2_end - ext_l,
                        g_end: g2_end,
                    };
                    if let Some(br) = evaluate_bridge(idx, cfg, q, a, anc, 0) {
                        if let Some(ma) =
                            finalize_chain(idx, cfg, q, &[a, anc], &[br], extend_5p, extend_3p)
                        {
                            if best.as_ref().is_none_or(|x| ma.score > x.score) {
                                best = Some(ma);
                            }
                        }
                    }
                }
            }
            // Insertion before anc
            if anc.q_start >= (shift as u32) + 8 && anc.g_start >= anc.q_start - shift as u32 {
                let q1_end = anc.q_start - shift as u32;
                let (sc, ext_l, _, _) = simd::best_local_ext(
                    &q[0..q1_end as usize],
                    &chr_seq[(anc.g_start - q1_end) as usize..anc.g_start as usize],
                    false,
                );
                if ext_l >= 8 && sc + cfg.score_ins_open + shift * cfg.score_ins_base > 0 {
                    let a = Anchor {
                        chr_idx: anc.chr_idx,
                        strand: anc.strand,
                        q_start: q1_end - ext_l,
                        q_end: q1_end,
                        g_start: anc.g_start - ext_l,
                        g_end: anc.g_start,
                    };
                    if let Some(br) = evaluate_bridge(idx, cfg, q, a, anc, 0) {
                        if let Some(ma) =
                            finalize_chain(idx, cfg, q, &[a, anc], &[br], extend_5p, extend_3p)
                        {
                            if best.as_ref().is_none_or(|x| ma.score > x.score) {
                                best = Some(ma);
                            }
                        }
                    }
                }
            }
        }
    }

    best
}

/// Reusable per-worker scratch buffers to eliminate per-read heap allocations.
#[derive(Default)]
pub struct AlignScratch {
    anchors: Vec<Anchor>,
    win_ranges: Vec<(usize, usize, u32)>,
    win: Vec<Anchor>,
    dp_score: Vec<i32>,
    dp_prev: Vec<Option<(usize, Bridge)>>,
    order: Vec<usize>,
    used_in_win: Vec<bool>,
    chain_idx: Vec<usize>,
    chain_br: Vec<Bridge>,
    chain_ancs: Vec<Anchor>,
    cands1: Vec<MateAlign>,
    cands2: Vec<MateAlign>,
}

impl AlignScratch {
    pub fn new() -> Self {
        Self {
            anchors: Vec::with_capacity(64),
            win_ranges: Vec::with_capacity(16),
            win: Vec::with_capacity(32),
            dp_score: Vec::with_capacity(32),
            dp_prev: Vec::with_capacity(32),
            order: Vec::with_capacity(32),
            used_in_win: Vec::with_capacity(32),
            chain_idx: Vec::with_capacity(16),
            chain_br: Vec::with_capacity(16),
            chain_ancs: Vec::with_capacity(16),
            cands1: Vec::with_capacity(8),
            cands2: Vec::with_capacity(8),
        }
    }
}

/// Align a single mate from its precomputed MMP seeds, returning candidate alignments
/// sorted deterministically by descending score, then `(chr_idx, pos, is_rev)`.
pub fn align_mate_from_seeds(
    idx: &GenomeIndex,
    cfg: &Config,
    q_fwd: &[u8],
    q_rc: &[u8],
    seeds: &[CudaSeed],
    extend_5p: bool,
    extend_3p: bool,
) -> Vec<MateAlign> {
    let mut scratch = AlignScratch::new();
    let mut out = Vec::new();
    align_mate_from_seeds_into(idx, cfg, q_fwd, q_rc, seeds, extend_5p, extend_3p, &mut scratch, &mut out);
    out
}

#[allow(clippy::too_many_arguments)]
fn align_mate_from_seeds_into(
    idx: &GenomeIndex,
    cfg: &Config,
    q_fwd: &[u8],
    q_rc: &[u8],
    seeds: &[CudaSeed],
    extend_5p: bool,
    extend_3p: bool,
    scratch: &mut AlignScratch,
    out: &mut Vec<MateAlign>,
) {
    out.clear();
    let qlen = q_fwd.len() as u32;
    if qlen == 0 || seeds.is_empty() {
        return;
    }

    let max_intron = if cfg.align_intron_max > 0 {
        cfg.align_intron_max
    } else {
        589_824 // STAR default: 2^16 * 9
    };

    // Fast path: if all seeds are exact full-length matches with <= multimap_nmax+2 loci,
    // build exact alignments immediately in O(count) with zero windowing or DP!
    if seeds.iter().all(|s| {
        s.q_pos == 0
            && s.mmp_len as u32 == qlen
            && (s.sa_hi - s.sa_lo) as usize <= cfg.out_filter_multimap_nmax + 2
    }) {
        let span_pen = genomic_len_penalty(cfg, qlen);
        let score = qlen as i32 + span_pen;
        for &s in seeds {
            for si in s.sa_lo..s.sa_hi {
                let gpos = idx.sa[si as usize];
                if let Some((chr_idx, pos)) = idx.global_to_chr(gpos) {
                    if pos + qlen <= idx.chroms[chr_idx as usize].len {
                        out.push(MateAlign {
                            chr_idx,
                            pos,
                            ref_end: pos + qlen,
                            is_rev: s.strand == 1,
                            raw_score: qlen as i32,
                            score,
                            matches: qlen,
                            mismatches: 0,
                            del_count: 0,
                            del_bases: 0,
                            ins_count: 0,
                            ins_bases: 0,
                            mapped_len: qlen,
                            cigar: vec![CigarOp::M(qlen)],
                            sjs: Vec::new(),
                            blocks: vec![(pos, pos + qlen)],
                        });
                    }
                }
            }
        }
        out.sort_unstable_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.chr_idx.cmp(&b.chr_idx))
                .then_with(|| a.pos.cmp(&b.pos))
                .then_with(|| a.is_rev.cmp(&b.is_rev))
        });
        return;
    }

    // Two-tier seed expansion:
    // Tier 0 skips short noise seeds on a strand that has NO strong anchor (>=22 bp)
    // whenever the opposite strand DOES have a strong anchor (>=22 bp).
    // If Tier 0 yields no passing candidate, Tier 1 runs the full exhaustive expansion!
    let mut max_seed_by_strand = [0u16; 2];
    for s in seeds {
        let st = (s.strand & 1) as usize;
        if s.mmp_len > max_seed_by_strand[st] {
            max_seed_by_strand[st] = s.mmp_len;
        }
    }
    let has_strong_strand = max_seed_by_strand[0] >= 22 || max_seed_by_strand[1] >= 22;
    let both_strong = max_seed_by_strand[0] >= 22 && max_seed_by_strand[1] >= 22;
    let can_prune_weak_strand = has_strong_strand && !both_strong;
    let strong_strand = if max_seed_by_strand[0] >= max_seed_by_strand[1] {
        0u8
    } else {
        1u8
    };

    align_mate_tier(
        idx,
        cfg,
        q_fwd,
        q_rc,
        seeds,
        max_intron,
        extend_5p,
        extend_3p,
        if can_prune_weak_strand {
            Some(strong_strand)
        } else {
            None
        },
        scratch,
        out,
    );
    if !can_prune_weak_strand {
        return;
    }
    let min_ok_score = (cfg.out_filter_score_min_over_lread * qlen as f64) as i32;
    if out.first().is_some_and(|c| c.score >= min_ok_score) {
        return;
    }
    align_mate_tier(
        idx,
        cfg,
        q_fwd,
        q_rc,
        seeds,
        max_intron,
        extend_5p,
        extend_3p,
        None,
        scratch,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn align_mate_tier(
    idx: &GenomeIndex,
    cfg: &Config,
    q_fwd: &[u8],
    q_rc: &[u8],
    seeds: &[CudaSeed],
    max_intron: u32,
    extend_5p: bool,
    extend_3p: bool,
    only_strand: Option<u8>,
    scratch: &mut AlignScratch,
    candidates: &mut Vec<MateAlign>,
) {
    candidates.clear();
    let qlen = q_fwd.len() as u32;

    // Expand seeds into genomic anchors (cap per-seed expansion to avoid repeat blowup)
    let expand_cap = (cfg.out_filter_multimap_nmax.max(16) * 4).min(200);
    scratch.anchors.clear();

    for s in seeds {
        if let Some(st) = only_strand {
            if s.strand != st {
                continue;
            }
        }
        let cnt = (s.sa_hi - s.sa_lo) as usize;
        if cnt == 0 || cnt > cfg.seed_multimap_nmax as usize {
            continue;
        }
        let take = cnt.min(expand_cap);
        for k in 0..take {
            let gpos = idx.sa[(s.sa_lo as usize) + k];
            if let Some((chr_idx, pos)) = idx.global_to_chr(gpos) {
                let mlen = s.mmp_len as u32;
                if pos + mlen <= idx.chroms[chr_idx as usize].len {
                    scratch.anchors.push(Anchor {
                        chr_idx,
                        strand: s.strand,
                        q_start: s.q_pos as u32,
                        q_end: s.q_pos as u32 + mlen,
                        g_start: pos,
                        g_end: pos + mlen,
                    });
                }
            }
        }
    }
    if scratch.anchors.is_empty() {
        return;
    }

    // Sort anchors by (chr_idx, strand, g_start, q_start) and cluster into genomic windows
    scratch.anchors.sort_unstable_by_key(|a| (a.chr_idx, a.strand, a.g_start, a.q_start));
    scratch.anchors.dedup_by(|a, b| {
        a.chr_idx == b.chr_idx
            && a.strand == b.strand
            && a.q_start == b.q_start
            && a.q_end == b.q_end
            && a.g_start == b.g_start
    });

    // Partition into windows and sort windows by total anchor base coverage descending
    // so the best true genomic window is always evaluated FIRST!
    scratch.win_ranges.clear();
    let anchors = &scratch.anchors;
    let mut win_start = 0usize;
    while win_start < anchors.len() {
        let chr_idx = anchors[win_start].chr_idx;
        let strand = anchors[win_start].strand;
        let mut win_end = win_start + 1;
        let mut last_g = anchors[win_start].g_end;
        let mut cov = anchors[win_start].q_end - anchors[win_start].q_start;
        while win_end < anchors.len()
            && anchors[win_end].chr_idx == chr_idx
            && anchors[win_end].strand == strand
            && anchors[win_end].g_start <= last_g.saturating_add(max_intron)
        {
            if anchors[win_end].g_end > last_g {
                last_g = anchors[win_end].g_end;
            }
            cov += anchors[win_end].q_end - anchors[win_end].q_start;
            win_end += 1;
        }
        scratch.win_ranges.push((win_start, win_end, cov));
        win_start = win_end;
    }
    scratch.win_ranges.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut best_score_so_far = i32::MIN;
    let min_good_score = (cfg.out_filter_score_min_over_lread * qlen as f64) as i32;

    for ri in 0..scratch.win_ranges.len() {
        let (ws, we, cov) = scratch.win_ranges[ri];
        let anchors = &scratch.anchors;
        // Fast skip of weak single-anchor noise windows once we already have a strong alignment
        if we - ws == 1 && cov < 22 && best_score_so_far >= min_good_score {
            let a0 = anchors[ws];
            let chr = &idx.chroms[a0.chr_idx as usize];
            let chr_seq = &idx.genome[chr.offset as usize..(chr.offset + chr.len) as usize];
            let q = if a0.strand == 0 { q_fwd } else { q_rc };
            let g0 = a0.g_start as i64 - a0.q_start as i64;
            if g0 >= 0 && (g0 as u32) + qlen <= chr.len {
                let (sc, _, _, _) =
                    simd::ungapped_score(q, &chr_seq[g0 as usize..(g0 as usize + qlen as usize)]);
                if sc + 16 < best_score_so_far {
                    continue;
                }
            }
        }

        let strand = anchors[ws].strand;
        let q = if strand == 0 { q_fwd } else { q_rc };

        // Fast collinear unspliced path when all anchors in the window lie on 1 diagonal!
        if !extend_5p && !extend_3p {
            let a0 = anchors[ws];
            let diag0 = a0.g_start as i64 - a0.q_start as i64;
            let all_same_diag = anchors[ws..we]
                .iter()
                .all(|a| a.g_start as i64 - a.q_start as i64 == diag0);
            if all_same_diag && diag0 >= 0 {
                let g0 = diag0 as u32;
                let chr = &idx.chroms[a0.chr_idx as usize];
                if g0 + qlen <= chr.len {
                    let chr_seq = &idx.genome[chr.offset as usize..(chr.offset + chr.len) as usize];
                    let (raw_sc, m, mm, _) =
                        simd::ungapped_score(q, &chr_seq[g0 as usize..(g0 + qlen) as usize]);
                    // Only take collinear fast-path when BOTH 5' and 3' ends match cleanly
                    // (no trailing mismatches that could soft-clip or cross an annotated SJ!)
                    let end_chk = 8usize.min(qlen as usize);
                    let r_full = &chr_seq[g0 as usize..(g0 + qlen) as usize];
                    let ends_exact = q[..end_chk] == r_full[..end_chk]
                        && q[qlen as usize - end_chk..] == r_full[qlen as usize - end_chk..];
                    if ends_exact && mm <= 3 && mm <= cfg.out_filter_mismatch_nmax && raw_sc >= (qlen as i32) - 8 {
                        let sc = raw_sc + genomic_len_penalty(cfg, qlen);
                        if sc > best_score_so_far {
                            best_score_so_far = sc;
                        }
                        candidates.push(MateAlign {
                            chr_idx: a0.chr_idx,
                            pos: g0,
                            ref_end: g0 + qlen,
                            is_rev: strand == 1,
                            raw_score: raw_sc,
                            score: sc,
                            matches: m,
                            mismatches: mm,
                            del_count: 0,
                            del_bases: 0,
                            ins_count: 0,
                            ins_bases: 0,
                            mapped_len: qlen,
                            cigar: vec![CigarOp::M(qlen)],
                            sjs: Vec::new(),
                            blocks: vec![(g0, g0 + qlen)],
                        });
                        continue;
                    }
                }
            }
        }

        scratch.win.clear();
        scratch.win.extend_from_slice(&anchors[ws..we]);

        // Sort window anchors by (q_start, g_start) for DAG chaining
        scratch.win.sort_unstable_by_key(|a| (a.q_start, a.g_start));
        if scratch.win.len() > cfg.seed_per_window_nmax {
            scratch.win.sort_unstable_by(|a, b| {
                (b.q_end - b.q_start)
                    .cmp(&(a.q_end - a.q_start))
                    .then_with(|| a.q_start.cmp(&b.q_start))
                    .then_with(|| a.g_start.cmp(&b.g_start))
            });
            scratch.win.truncate(cfg.seed_per_window_nmax);
            scratch.win.sort_unstable_by_key(|a| (a.q_start, a.g_start));
        }

        let win = &scratch.win;
        let nw = win.len();

        // DP chaining across window anchors
        scratch.dp_score.clear();
        scratch.dp_score.resize(nw, 0);
        scratch.dp_prev.clear();
        scratch.dp_prev.resize(nw, None);

        for i in 0..nw {
            scratch.dp_score[i] = (win[i].q_end - win[i].q_start) as i32;
            for j in 0..i {
                if let Some(br) = evaluate_bridge(idx, cfg, q, win[j], win[i], max_intron) {
                    let add = match br {
                        Bridge::Collinear { score }
                        | Bridge::Deletion { score, .. }
                        | Bridge::Insertion { score, .. }
                        | Bridge::Splice { score, .. } => score,
                    };
                    let cand_sc = scratch.dp_score[j] + add;
                    if cand_sc > scratch.dp_score[i] {
                        scratch.dp_score[i] = cand_sc;
                        scratch.dp_prev[i] = Some((j, br));
                    }
                }
            }
        }

        scratch.order.clear();
        scratch.order.extend(0..nw);
        let dp_sc = &scratch.dp_score;
        scratch.order.sort_unstable_by(|&a, &b| dp_sc[b].cmp(&dp_sc[a]).then_with(|| a.cmp(&b)));

        scratch.used_in_win.clear();
        scratch.used_in_win.resize(nw, false);
        let mut tried = 0usize;
        for oi in 0..nw {
            let end_i = scratch.order[oi];
            if scratch.used_in_win[end_i] {
                continue;
            }
            scratch.chain_idx.clear();
            scratch.chain_br.clear();
            let mut cur = end_i;
            loop {
                scratch.chain_idx.push(cur);
                scratch.used_in_win[cur] = true;
                if let Some((prev, br)) = scratch.dp_prev[cur] {
                    scratch.chain_br.push(br);
                    cur = prev;
                } else {
                    break;
                }
            }
            scratch.chain_idx.reverse();
            scratch.chain_br.reverse();
            scratch.chain_ancs.clear();
            for &k in &scratch.chain_idx {
                scratch.chain_ancs.push(win[k]);
            }

            if let Some(ma) =
                finalize_chain(idx, cfg, q, &scratch.chain_ancs, &scratch.chain_br, extend_5p, extend_3p)
            {
                let mut best_ma = ma;
                // Only attempt single-anchor indel rescue on real anchors (>=25 bp), never noise hits!
                if scratch.chain_ancs.len() == 1
                    && best_ma.mapped_len >= 25
                    && best_ma.mapped_len + 8 <= qlen
                {
                    if let Some(rescued) = try_single_anchor_indel_rescue(
                        idx,
                        cfg,
                        q,
                        scratch.chain_ancs[0],
                        extend_5p,
                        extend_3p,
                    ) {
                        if rescued.score > best_ma.score {
                            best_ma = rescued;
                        }
                    }
                }
                if best_ma.score > best_score_so_far {
                    best_score_so_far = best_ma.score;
                }
                candidates.push(best_ma);
                tried += 1;
                if tried >= 3 {
                    break;
                }
            }
        }
    }

    // Sort deterministically & deduplicate identical alignments (same chr, pos, strand, cigar)
    candidates.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.chr_idx.cmp(&b.chr_idx))
            .then_with(|| a.pos.cmp(&b.pos))
            .then_with(|| a.is_rev.cmp(&b.is_rev))
    });
    candidates.dedup_by(|a, b| {
        a.chr_idx == b.chr_idx && a.pos == b.pos && a.is_rev == b.is_rev && a.cigar == b.cigar
    });
}

#[allow(clippy::too_many_arguments)]
fn passes_filters(
    cfg: &Config,
    score: i32,
    matches: u32,
    mismatches: u32,
    mapped_len: u32,
    lread: u32,
    sjs1: &[AlignSj],
    sjs2: &[AlignSj],
) -> Result<(), UnmappedReason> {
    if mismatches > cfg.out_filter_mismatch_nmax {
        return Err(UnmappedReason::TooManyMismatches);
    }
    if mapped_len == 0 {
        return Err(UnmappedReason::TooShort);
    }
    if (mismatches as f64) / (mapped_len as f64) > cfg.out_filter_mismatch_nover_lmax + 1e-9 {
        return Err(UnmappedReason::TooManyMismatches);
    }
    if (mismatches as f64) / (lread as f64) > cfg.out_filter_mismatch_nover_read_lmax + 1e-9 {
        return Err(UnmappedReason::TooManyMismatches);
    }
    let min_score = cfg
        .out_filter_score_min
        .max((cfg.out_filter_score_min_over_lread * lread as f64) as i32);
    if score < min_score {
        return Err(UnmappedReason::TooShort);
    }
    let min_match = cfg
        .out_filter_match_nmin
        .max((cfg.out_filter_match_nmin_over_lread * lread as f64) as u32);
    if matches < min_match {
        return Err(UnmappedReason::TooShort);
    }
    if cfg.out_sam_strand_field == SamStrandField::IntronMotif {
        for sj in sjs1.iter().chain(sjs2.iter()) {
            if sj.motif == 0 {
                return Err(UnmappedReason::Other);
            }
        }
    }
    Ok(())
}

/// Align a single-end read using precomputed seeds (CPU or GPU).
pub fn align_se_from_seeds(
    idx: &GenomeIndex,
    cfg: &Config,
    q_fwd: &[u8],
    q_rc: &[u8],
    seeds: &[CudaSeed],
) -> ReadResult {
    let mut scratch = AlignScratch::new();
    align_se_from_seeds_with_scratch(idx, cfg, q_fwd, q_rc, seeds, &mut scratch)
}

/// Align a single-end read using precomputed seeds and reusable per-worker scratch buffers.
pub fn align_se_from_seeds_with_scratch(
    idx: &GenomeIndex,
    cfg: &Config,
    q_fwd: &[u8],
    q_rc: &[u8],
    seeds: &[CudaSeed],
    scratch: &mut AlignScratch,
) -> ReadResult {
    let qlen = q_fwd.len() as u32;
    let ext5 = matches!(
        cfg.align_ends_type,
        AlignEndsType::EndToEnd | AlignEndsType::Extend5pOfRead1 | AlignEndsType::Extend5pOfReads12
    );
    let ext3 = matches!(cfg.align_ends_type, AlignEndsType::EndToEnd);

    let mut cands = std::mem::take(&mut scratch.cands1);
    align_mate_from_seeds_into(idx, cfg, q_fwd, q_rc, seeds, ext5, ext3, scratch, &mut cands);
    if cands.is_empty() {
        scratch.cands1 = cands;
        return ReadResult {
            hits: Vec::new(),
            unmapped: Some(UnmappedReason::TooShort),
        };
    }

    let mut passing: Vec<AlignmentHit> = Vec::new();
    let mut best_fail: Option<UnmappedReason> = None;
    let mut best_score = i32::MIN;

    for m in cands.drain(..) {
        if !passing.is_empty() && m.score < best_score - cfg.out_filter_multimap_score_range {
            break;
        }
        match passes_filters(
            cfg,
            m.score,
            m.matches,
            m.mismatches,
            m.mapped_len,
            qlen,
            &m.sjs,
            &[],
        ) {
            Ok(()) => {
                if m.score > best_score {
                    best_score = m.score;
                }
                let xs = m
                    .sjs
                    .iter()
                    .find_map(|s| if s.strand != 0 { Some(s.strand) } else { None })
                    .unwrap_or(0);
                let nm = m.mismatches;
                let sc = m.score;
                passing.push(AlignmentHit {
                    mate1: m,
                    mate2: None,
                    score: sc,
                    total_nm: nm,
                    xs_strand: xs,
                });
            }
            Err(r) => {
                if best_fail.is_none() {
                    best_fail = Some(r);
                }
            }
        }
    }
    scratch.cands1 = cands;

    if passing.is_empty() {
        return ReadResult {
            hits: Vec::new(),
            unmapped: Some(best_fail.unwrap_or(UnmappedReason::TooShort)),
        };
    }

    // Keep only within `outFilterMultimapScoreRange` of top passing score
    let top_sc = passing[0].score;
    passing.retain(|h| h.score >= top_sc - cfg.out_filter_multimap_score_range);

    if passing.len() > cfg.out_filter_multimap_nmax {
        return ReadResult {
            hits: Vec::new(),
            unmapped: Some(UnmappedReason::TooManyLoci),
        };
    }

    ReadResult {
        hits: passing,
        unmapped: None,
    }
}

/// Align a paired-end read pair `(R1, R2)` using precomputed seeds for both mates.
#[allow(clippy::too_many_arguments)]
pub fn align_pe_from_seeds(
    idx: &GenomeIndex,
    cfg: &Config,
    q1_fwd: &[u8],
    q1_rc: &[u8],
    seeds1: &[CudaSeed],
    q2_fwd: &[u8],
    q2_rc: &[u8],
    seeds2: &[CudaSeed],
) -> ReadResult {
    let mut scratch = AlignScratch::new();
    align_pe_from_seeds_with_scratch(idx, cfg, q1_fwd, q1_rc, seeds1, q2_fwd, q2_rc, seeds2, &mut scratch)
}

/// Align a paired-end read pair `(R1, R2)` using reusable per-worker scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn align_pe_from_seeds_with_scratch(
    idx: &GenomeIndex,
    cfg: &Config,
    q1_fwd: &[u8],
    q1_rc: &[u8],
    seeds1: &[CudaSeed],
    q2_fwd: &[u8],
    q2_rc: &[u8],
    seeds2: &[CudaSeed],
    scratch: &mut AlignScratch,
) -> ReadResult {
    let l1 = q1_fwd.len() as u32;
    let l2 = q2_fwd.len() as u32;
    let lread = l1 + l2;
    let ext5_1 = matches!(
        cfg.align_ends_type,
        AlignEndsType::EndToEnd | AlignEndsType::Extend5pOfRead1 | AlignEndsType::Extend5pOfReads12
    );
    let ext5_2 = matches!(
        cfg.align_ends_type,
        AlignEndsType::EndToEnd | AlignEndsType::Extend5pOfReads12
    );
    let ext3 = matches!(cfg.align_ends_type, AlignEndsType::EndToEnd);

    let mut c1 = std::mem::take(&mut scratch.cands1);
    let mut c2 = std::mem::take(&mut scratch.cands2);
    align_mate_from_seeds_into(idx, cfg, q1_fwd, q1_rc, seeds1, ext5_1, ext3, scratch, &mut c1);
    align_mate_from_seeds_into(idx, cfg, q2_fwd, q2_rc, seeds2, ext5_2, ext3, scratch, &mut c2);

    if c1.is_empty() || c2.is_empty() {
        scratch.cands1 = c1;
        scratch.cands2 = c2;
        return ReadResult {
            hits: Vec::new(),
            unmapped: Some(UnmappedReason::TooShort),
        };
    }

    let max_mates_gap = if cfg.align_mates_gap_max > 0 {
        cfg.align_mates_gap_max
    } else if cfg.align_intron_max > 0 {
        cfg.align_intron_max
    } else {
        589_824
    };

    let mut pairs: Vec<AlignmentHit> = Vec::new();
    let mut best_fail: Option<UnmappedReason> = None;

    for m1 in c1.iter().take(64) {
        for m2 in c2.iter().take(64) {
            if m1.chr_idx != m2.chr_idx || m1.is_rev == m2.is_rev {
                continue;
            }
            // FR orientation: '+' mate starts <= '-' mate start (+ protrude) and '-' mate ends >= '+' mate end (- protrude)
            let (fwd_m, rev_m) = if !m1.is_rev { (m1, m2) } else { (m2, m1) };
            if fwd_m.pos > rev_m.pos.saturating_add(cfg.align_ends_protrude_max) {
                continue;
            }
            if rev_m.ref_end.saturating_add(cfg.align_ends_protrude_max) < fwd_m.ref_end {
                continue;
            }
            let pair_start = m1.pos.min(m2.pos);
            let pair_end = m1.ref_end.max(m2.ref_end);
            let span = pair_end.saturating_sub(pair_start);
            if span > max_mates_gap + lread {
                continue;
            }

            // Check combined splice strand consistency across both mates
            let mut xs = 0u8;
            let mut strand_conflict = false;
            for sj in m1.sjs.iter().chain(m2.sjs.iter()) {
                if sj.strand != 0 {
                    if xs == 0 {
                        xs = sj.strand;
                    } else if xs != sj.strand {
                        strand_conflict = true;
                        break;
                    }
                }
            }
            if strand_conflict && cfg.out_filter_intron_strands_remove_inconsistent {
                continue;
            }

            let pair_score = m1.raw_score + m2.raw_score + genomic_len_penalty(cfg, span);
            let total_matches = m1.matches + m2.matches;
            let total_mm = m1.mismatches + m2.mismatches;
            let total_mapped = m1.mapped_len + m2.mapped_len;

            match passes_filters(
                cfg,
                pair_score,
                total_matches,
                total_mm,
                total_mapped,
                lread,
                &m1.sjs,
                &m2.sjs,
            ) {
                Ok(()) => {
                    pairs.push(AlignmentHit {
                        mate1: m1.clone(),
                        mate2: Some(m2.clone()),
                        score: pair_score,
                        total_nm: total_mm,
                        xs_strand: xs,
                    });
                }
                Err(r) => {
                    if best_fail.is_none() {
                        best_fail = Some(r);
                    }
                }
            }
        }
    }
    scratch.cands1 = c1;
    scratch.cands2 = c2;

    if pairs.is_empty() {
        return ReadResult {
            hits: Vec::new(),
            unmapped: Some(best_fail.unwrap_or(UnmappedReason::TooShort)),
        };
    }

    pairs.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.mate1.chr_idx.cmp(&b.mate1.chr_idx))
            .then_with(|| a.mate1.pos.cmp(&b.mate1.pos))
            .then_with(|| {
                a.mate2
                    .as_ref()
                    .map(|m| m.pos)
                    .cmp(&b.mate2.as_ref().map(|m| m.pos))
            })
    });
    pairs.dedup_by(|a, b| {
        a.mate1.chr_idx == b.mate1.chr_idx
            && a.mate1.pos == b.mate1.pos
            && a.mate1.is_rev == b.mate1.is_rev
            && a.mate1.cigar == b.mate1.cigar
            && a.mate2.as_ref().map(|m| (m.pos, m.is_rev, &m.cigar))
                == b.mate2.as_ref().map(|m| (m.pos, m.is_rev, &m.cigar))
    });

    let top_sc = pairs[0].score;
    pairs.retain(|h| h.score >= top_sc - cfg.out_filter_multimap_score_range);

    if pairs.len() > cfg.out_filter_multimap_nmax {
        return ReadResult {
            hits: Vec::new(),
            unmapped: Some(UnmappedReason::TooManyLoci),
        };
    }

    ReadResult {
        hits: pairs,
        unmapped: None,
    }
}

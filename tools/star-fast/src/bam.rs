//! Native SAM and BGZF BAM (Unsorted & SortedByCoordinate) writers with zero external crates.

use std::fmt::Write as FmtWrite;
use std::io::{self, Write};

use crate::align::{
    compute_md_tag, push_i32, push_u32, star_mapq, write_cigar_into, write_md_tag_into,
    AlignmentHit, CigarOp, MateAlign,
};
use crate::cli::{Config, SamSort};
use crate::gzip::BgzfWriter;
use crate::index::GenomeIndex;
use crate::seq::{revcomp_ascii, ReadRecord};

/// Structured SAM/BAM record used for both streaming output and coordinate sorting.
#[derive(Clone, Debug)]
pub struct AlignRecord {
    pub read_order: u64,
    pub qname: String,
    pub flag: u16,
    pub chr_idx: i32, // -1 if unmapped
    pub pos0: i32,    // 0-based (-1 if unmapped)
    pub mapq: u8,
    pub cigar: Vec<CigarOp>,
    pub rnext_idx: i32, // -1 if '*'
    pub pnext0: i32,    // 0-based (-1 if 0)
    pub tlen: i32,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>, // empty -> '*' in SAM, 0xff in BAM
    pub nh: i32,
    pub hi: i32,
    pub as_score: i32,
    pub nm_mm: i32,      // STAR nM (mismatches only)
    pub nm_edit: i32,    // SAM NM (mismatches + indels)
    pub md: Option<String>,
    pub jm: Vec<i8>,
    pub ji: Vec<i32>,
    pub xs: Option<u8>,  // b'+' or b'-'
}

pub fn build_sam_header(idx: &GenomeIndex, cfg: &Config) -> String {
    let mut hdr = String::with_capacity(idx.chroms.len() * 32 + 256);
    match cfg.out_sam_sort {
        SamSort::Unsorted => hdr.push_str("@HD\tVN:1.4\n"),
        SamSort::SortedByCoordinate => hdr.push_str("@HD\tVN:1.4\tSO:coordinate\n"),
    }
    for c in &idx.chroms {
        let _ = writeln!(hdr, "@SQ\tSN:{}\tLN:{}", c.name, c.len);
    }
    let _ = writeln!(
        hdr,
        "@PG\tID:STAR\tPN:STAR\tVN:2.7.1a\tCL:{}",
        cfg.raw_cmdline
    );
    hdr
}

fn orient_seq_qual(rec: &ReadRecord, is_rev: bool, no_qs: bool) -> (Vec<u8>, Vec<u8>) {
    let seq = if is_rev {
        revcomp_ascii(&rec.seq_ascii)
    } else {
        rec.seq_ascii.clone()
    };
    let qual = if no_qs || rec.qual.is_empty() {
        Vec::new()
    } else if is_rev {
        let mut q = rec.qual.clone();
        q.reverse();
        q
    } else {
        rec.qual.clone()
    };
    (seq, qual)
}

fn mate_jm_ji(m: &MateAlign) -> (Vec<i8>, Vec<i32>) {
    if m.sjs.is_empty() {
        return (vec![-1], vec![-1]);
    }
    let mut jm = Vec::with_capacity(m.sjs.len());
    let mut ji = Vec::with_capacity(m.sjs.len() * 2);
    for sj in &m.sjs {
        let code = sj.motif as i8 + if sj.annotated { 20 } else { 0 };
        jm.push(code);
        ji.push((sj.start + 1) as i32);
        ji.push(sj.end as i32);
    }
    (jm, ji)
}

pub fn build_records_for_se(
    idx: &GenomeIndex,
    cfg: &Config,
    read_order: u64,
    rec: &ReadRecord,
    q_rc: &[u8],
    hits: &[AlignmentHit],
    out: &mut Vec<AlignRecord>,
) {
    let need_md = cfg.out_sam_attributes.iter().any(|a| a == "MD");
    if hits.is_empty() {
        if cfg.out_sam_unmapped_within {
            out.push(AlignRecord {
                read_order,
                qname: rec.name.clone(),
                flag: 4,
                chr_idx: -1,
                pos0: -1,
                mapq: 0,
                cigar: Vec::new(),
                rnext_idx: -1,
                pnext0: -1,
                tlen: 0,
                seq: rec.seq_ascii.clone(),
                qual: if cfg.out_sam_mode_no_qs {
                    Vec::new()
                } else {
                    rec.qual.clone()
                },
                nh: 0,
                hi: 0,
                as_score: 0,
                nm_mm: 0,
                nm_edit: 0,
                md: None,
                jm: Vec::new(),
                ji: Vec::new(),
                xs: None,
            });
        }
        return;
    }

    let nh = hits.len();
    let mapq = star_mapq(nh);
    for (hi_idx, h) in hits.iter().enumerate() {
        let m = &h.mate1;
        let mut flag = 0u16;
        if m.is_rev {
            flag |= 16;
        }
        if hi_idx > 0 {
            flag |= 256;
        }
        let (seq, qual) = orient_seq_qual(rec, m.is_rev, cfg.out_sam_mode_no_qs);
        let q_oriented = if m.is_rev { q_rc } else { &rec.seq_enc };
        let md = if need_md {
            Some(compute_md_tag(idx, m, q_oriented))
        } else {
            None
        };
        let (jm, ji) = mate_jm_ji(m);
        let xs = match h.xs_strand {
            1 => Some(b'+'),
            2 => Some(b'-'),
            _ => None,
        };
        out.push(AlignRecord {
            read_order,
            qname: rec.name.clone(),
            flag,
            chr_idx: m.chr_idx as i32,
            pos0: m.pos as i32,
            mapq,
            cigar: m.cigar.clone(),
            rnext_idx: -1,
            pnext0: -1,
            tlen: 0,
            seq,
            qual,
            nh: nh as i32,
            hi: cfg.out_sam_attr_ih_start + hi_idx as i32,
            as_score: h.score,
            nm_mm: h.total_nm as i32,
            nm_edit: (m.mismatches + m.del_bases + m.ins_bases) as i32,
            md,
            jm,
            ji,
            xs,
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_records_for_pe(
    idx: &GenomeIndex,
    cfg: &Config,
    read_order: u64,
    rec1: &ReadRecord,
    q1_rc: &[u8],
    rec2: &ReadRecord,
    q2_rc: &[u8],
    hits: &[AlignmentHit],
    out: &mut Vec<AlignRecord>,
) {
    let need_md = cfg.out_sam_attributes.iter().any(|a| a == "MD");
    if hits.is_empty() {
        if cfg.out_sam_unmapped_within {
            for (mate_i, r) in [(0u16, rec1), (1u16, rec2)] {
                let flag = 1 | 4 | 8 | if mate_i == 0 { 64 } else { 128 };
                out.push(AlignRecord {
                    read_order,
                    qname: r.name.clone(),
                    flag,
                    chr_idx: -1,
                    pos0: -1,
                    mapq: 0,
                    cigar: Vec::new(),
                    rnext_idx: -1,
                    pnext0: -1,
                    tlen: 0,
                    seq: r.seq_ascii.clone(),
                    qual: if cfg.out_sam_mode_no_qs {
                        Vec::new()
                    } else {
                        r.qual.clone()
                    },
                    nh: 0,
                    hi: 0,
                    as_score: 0,
                    nm_mm: 0,
                    nm_edit: 0,
                    md: None,
                    jm: Vec::new(),
                    ji: Vec::new(),
                    xs: None,
                });
            }
        }
        return;
    }

    let nh = hits.len();
    let mapq = star_mapq(nh);

    for (hi_idx, h) in hits.iter().enumerate() {
        let m1 = &h.mate1;
        let m2 = h.mate2.as_ref().unwrap();
        let sec_bit = if hi_idx > 0 { 256u16 } else { 0u16 };
        let hi = cfg.out_sam_attr_ih_start + hi_idx as i32;
        let xs = match h.xs_strand {
            1 => Some(b'+'),
            2 => Some(b'-'),
            _ => None,
        };

        let left_pos = m1.pos.min(m2.pos);
        let right_end = m1.ref_end.max(m2.ref_end);
        let span = (right_end - left_pos) as i32;
        let tlen1 = if m1.pos <= m2.pos { span } else { -span };
        let tlen2 = -tlen1;

        let flag1 = 1 | 2 | 64 | sec_bit | (if m1.is_rev { 16 } else { 0 }) | (if m2.is_rev { 32 } else { 0 });
        let flag2 = 1 | 2 | 128 | sec_bit | (if m2.is_rev { 16 } else { 0 }) | (if m1.is_rev { 32 } else { 0 });

        let (seq1, qual1) = orient_seq_qual(rec1, m1.is_rev, cfg.out_sam_mode_no_qs);
        let (seq2, qual2) = orient_seq_qual(rec2, m2.is_rev, cfg.out_sam_mode_no_qs);
        let md1 = if need_md {
            let qo = if m1.is_rev { q1_rc } else { &rec1.seq_enc };
            Some(compute_md_tag(idx, m1, qo))
        } else {
            None
        };
        let md2 = if need_md {
            let qo = if m2.is_rev { q2_rc } else { &rec2.seq_enc };
            Some(compute_md_tag(idx, m2, qo))
        } else {
            None
        };
        let (jm1, ji1) = mate_jm_ji(m1);
        let (jm2, ji2) = mate_jm_ji(m2);

        let r1 = AlignRecord {
            read_order,
            qname: rec1.name.clone(),
            flag: flag1,
            chr_idx: m1.chr_idx as i32,
            pos0: m1.pos as i32,
            mapq,
            cigar: m1.cigar.clone(),
            rnext_idx: m2.chr_idx as i32,
            pnext0: m2.pos as i32,
            tlen: tlen1,
            seq: seq1,
            qual: qual1,
            nh: nh as i32,
            hi,
            as_score: h.score,
            nm_mm: h.total_nm as i32,
            nm_edit: (m1.mismatches + m1.del_bases + m1.ins_bases) as i32,
            md: md1,
            jm: jm1,
            ji: ji1,
            xs,
        };
        let r2 = AlignRecord {
            read_order,
            qname: rec2.name.clone(),
            flag: flag2,
            chr_idx: m2.chr_idx as i32,
            pos0: m2.pos as i32,
            mapq,
            cigar: m2.cigar.clone(),
            rnext_idx: m1.chr_idx as i32,
            pnext0: m1.pos as i32,
            tlen: tlen2,
            seq: seq2,
            qual: qual2,
            nh: nh as i32,
            hi,
            as_score: h.score,
            nm_mm: h.total_nm as i32,
            nm_edit: (m2.mismatches + m2.del_bases + m2.ins_bases) as i32,
            md: md2,
            jm: jm2,
            ji: ji2,
            xs,
        };

        // Match STAR's PE output ordering: emit leftmost mate first when on same chr
        if m1.pos <= m2.pos {
            out.push(r1);
            out.push(r2);
        } else {
            out.push(r2);
            out.push(r1);
        }
    }
}

/// Append reverse-complemented ASCII sequence directly into `dst`.
#[inline]
fn push_revcomp_ascii(dst: &mut String, seq: &[u8]) {
    dst.reserve(seq.len());
    for &b in seq.iter().rev() {
        dst.push(match b {
            b'A' | b'a' => 'T',
            b'C' | b'c' => 'G',
            b'G' | b'g' => 'C',
            b'T' | b't' | b'U' | b'u' => 'A',
            _ => 'N',
        });
    }
}

/// Append reversed quality string directly into `dst`.
#[inline]
fn push_rev_qual(dst: &mut String, qual: &[u8]) {
    dst.reserve(qual.len());
    for &b in qual.iter().rev() {
        dst.push(b as char);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_mate_attrs_direct(
    idx: &GenomeIndex,
    cfg: &Config,
    m: &MateAlign,
    q_oriented: &[u8],
    nh: i32,
    hi: i32,
    as_score: i32,
    nm_mm: i32,
    xs: Option<u8>,
    buf: &mut String,
) {
    let mut emitted_xs = false;
    for attr in &cfg.out_sam_attributes {
        match attr.as_str() {
            "NH" => {
                buf.push_str("\tNH:i:");
                push_i32(buf, nh);
            }
            "HI" => {
                buf.push_str("\tHI:i:");
                push_i32(buf, hi);
            }
            "AS" => {
                buf.push_str("\tAS:i:");
                push_i32(buf, as_score);
            }
            "nM" => {
                buf.push_str("\tnM:i:");
                push_i32(buf, nm_mm);
            }
            "NM" => {
                buf.push_str("\tNM:i:");
                push_u32(buf, m.mismatches + m.del_bases + m.ins_bases);
            }
            "MD" => {
                buf.push_str("\tMD:Z:");
                write_md_tag_into(idx, m, q_oriented, buf);
            }
            "jM" => {
                buf.push_str("\tjM:B:c");
                if m.sjs.is_empty() {
                    buf.push_str(",-1");
                } else {
                    for sj in &m.sjs {
                        buf.push(',');
                        let code = sj.motif as i32 + if sj.annotated { 20 } else { 0 };
                        push_i32(buf, code);
                    }
                }
            }
            "jI" => {
                buf.push_str("\tjI:B:i");
                if m.sjs.is_empty() {
                    buf.push_str(",-1");
                } else {
                    for sj in &m.sjs {
                        buf.push(',');
                        push_u32(buf, sj.start + 1);
                        buf.push(',');
                        push_u32(buf, sj.end);
                    }
                }
            }
            "XS" => {
                if let Some(xs_ch) = xs {
                    buf.push_str("\tXS:A:");
                    buf.push(xs_ch as char);
                    emitted_xs = true;
                }
            }
            _ => {}
        }
    }
    if !emitted_xs && cfg.out_sam_strand_field == crate::cli::SamStrandField::IntronMotif {
        if let Some(xs_ch) = xs {
            buf.push_str("\tXS:A:");
            buf.push(xs_ch as char);
        }
    }
}

/// Format SE alignment(s) directly to SAM text with zero `AlignRecord` heap allocations.
pub fn format_sam_se_direct(
    idx: &GenomeIndex,
    cfg: &Config,
    rec: &ReadRecord,
    q_rc: &[u8],
    hits: &[AlignmentHit],
    buf: &mut String,
) {
    if hits.is_empty() {
        if cfg.out_sam_unmapped_within {
            buf.push_str(&rec.name);
            buf.push_str("\t4\t*\t0\t0\t*\t*\t0\t0\t");
            buf.push_str(unsafe { std::str::from_utf8_unchecked(&rec.seq_ascii) });
            buf.push('\t');
            if cfg.out_sam_mode_no_qs || rec.qual.is_empty() {
                buf.push('*');
            } else {
                buf.push_str(unsafe { std::str::from_utf8_unchecked(&rec.qual) });
            }
            buf.push_str("\tNH:i:0\tHI:i:0\tAS:i:0\tnM:i:0\n");
        }
        return;
    }

    let nh = hits.len();
    let mapq = star_mapq(nh) as u32;
    for (hi_idx, h) in hits.iter().enumerate() {
        let m = &h.mate1;
        let mut flag = 0u32;
        if m.is_rev {
            flag |= 16;
        }
        if hi_idx > 0 {
            flag |= 256;
        }
        buf.push_str(&rec.name);
        buf.push('\t');
        push_u32(buf, flag);
        buf.push('\t');
        buf.push_str(&idx.chroms[m.chr_idx as usize].name);
        buf.push('\t');
        push_u32(buf, m.pos + 1);
        buf.push('\t');
        push_u32(buf, mapq);
        buf.push('\t');
        write_cigar_into(buf, &m.cigar);
        buf.push_str("\t*\t0\t0\t");
        if m.is_rev {
            push_revcomp_ascii(buf, &rec.seq_ascii);
        } else {
            buf.push_str(unsafe { std::str::from_utf8_unchecked(&rec.seq_ascii) });
        }
        buf.push('\t');
        if cfg.out_sam_mode_no_qs || rec.qual.is_empty() {
            buf.push('*');
        } else if m.is_rev {
            push_rev_qual(buf, &rec.qual);
        } else {
            buf.push_str(unsafe { std::str::from_utf8_unchecked(&rec.qual) });
        }
        let q_oriented = if m.is_rev { q_rc } else { &rec.seq_enc };
        let xs = match h.xs_strand {
            1 => Some(b'+'),
            2 => Some(b'-'),
            _ => None,
        };
        write_mate_attrs_direct(
            idx,
            cfg,
            m,
            q_oriented,
            nh as i32,
            cfg.out_sam_attr_ih_start + hi_idx as i32,
            h.score,
            h.total_nm as i32,
            xs,
            buf,
        );
        buf.push('\n');
    }
}

#[allow(clippy::too_many_arguments)]
fn write_one_pe_mate_direct(
    idx: &GenomeIndex,
    cfg: &Config,
    rec: &ReadRecord,
    q_rc: &[u8],
    m: &MateAlign,
    mate: &MateAlign,
    flag: u32,
    mapq: u32,
    tlen: i32,
    nh: i32,
    hi: i32,
    as_score: i32,
    nm_mm: i32,
    xs: Option<u8>,
    buf: &mut String,
) {
    buf.push_str(&rec.name);
    buf.push('\t');
    push_u32(buf, flag);
    buf.push('\t');
    buf.push_str(&idx.chroms[m.chr_idx as usize].name);
    buf.push('\t');
    push_u32(buf, m.pos + 1);
    buf.push('\t');
    push_u32(buf, mapq);
    buf.push('\t');
    write_cigar_into(buf, &m.cigar);
    buf.push('\t');
    if mate.chr_idx == m.chr_idx {
        buf.push('=');
    } else {
        buf.push_str(&idx.chroms[mate.chr_idx as usize].name);
    }
    buf.push('\t');
    push_u32(buf, mate.pos + 1);
    buf.push('\t');
    push_i32(buf, tlen);
    buf.push('\t');
    if m.is_rev {
        push_revcomp_ascii(buf, &rec.seq_ascii);
    } else {
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&rec.seq_ascii) });
    }
    buf.push('\t');
    if cfg.out_sam_mode_no_qs || rec.qual.is_empty() {
        buf.push('*');
    } else if m.is_rev {
        push_rev_qual(buf, &rec.qual);
    } else {
        buf.push_str(unsafe { std::str::from_utf8_unchecked(&rec.qual) });
    }
    let q_oriented = if m.is_rev { q_rc } else { &rec.seq_enc };
    write_mate_attrs_direct(idx, cfg, m, q_oriented, nh, hi, as_score, nm_mm, xs, buf);
    buf.push('\n');
}

/// Format PE alignment(s) directly to SAM text with zero `AlignRecord` heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn format_sam_pe_direct(
    idx: &GenomeIndex,
    cfg: &Config,
    rec1: &ReadRecord,
    q1_rc: &[u8],
    rec2: &ReadRecord,
    q2_rc: &[u8],
    hits: &[AlignmentHit],
    buf: &mut String,
) {
    if hits.is_empty() {
        if cfg.out_sam_unmapped_within {
            for (mate_i, r) in [(0u32, rec1), (1u32, rec2)] {
                let flag = 1 | 4 | 8 | if mate_i == 0 { 64 } else { 128 };
                buf.push_str(&r.name);
                buf.push('\t');
                push_u32(buf, flag);
                buf.push_str("\t*\t0\t0\t*\t*\t0\t0\t");
                buf.push_str(unsafe { std::str::from_utf8_unchecked(&r.seq_ascii) });
                buf.push('\t');
                if cfg.out_sam_mode_no_qs || r.qual.is_empty() {
                    buf.push('*');
                } else {
                    buf.push_str(unsafe { std::str::from_utf8_unchecked(&r.qual) });
                }
                buf.push_str("\tNH:i:0\tHI:i:0\tAS:i:0\tnM:i:0\n");
            }
        }
        return;
    }

    let nh = hits.len();
    let mapq = star_mapq(nh) as u32;
    for (hi_idx, h) in hits.iter().enumerate() {
        let m1 = &h.mate1;
        let m2 = h.mate2.as_ref().unwrap();
        let sec_bit = if hi_idx > 0 { 256u32 } else { 0u32 };
        let hi = cfg.out_sam_attr_ih_start + hi_idx as i32;
        let xs = match h.xs_strand {
            1 => Some(b'+'),
            2 => Some(b'-'),
            _ => None,
        };
        let left_pos = m1.pos.min(m2.pos);
        let right_end = m1.ref_end.max(m2.ref_end);
        let span = (right_end - left_pos) as i32;
        let tlen1 = if m1.pos <= m2.pos { span } else { -span };
        let tlen2 = -tlen1;

        let flag1 = 1 | 2 | 64 | sec_bit | (if m1.is_rev { 16 } else { 0 }) | (if m2.is_rev { 32 } else { 0 });
        let flag2 = 1 | 2 | 128 | sec_bit | (if m2.is_rev { 16 } else { 0 }) | (if m1.is_rev { 32 } else { 0 });

        if m1.pos <= m2.pos {
            write_one_pe_mate_direct(idx, cfg, rec1, q1_rc, m1, m2, flag1, mapq, tlen1, nh as i32, hi, h.score, h.total_nm as i32, xs, buf);
            write_one_pe_mate_direct(idx, cfg, rec2, q2_rc, m2, m1, flag2, mapq, tlen2, nh as i32, hi, h.score, h.total_nm as i32, xs, buf);
        } else {
            write_one_pe_mate_direct(idx, cfg, rec2, q2_rc, m2, m1, flag2, mapq, tlen2, nh as i32, hi, h.score, h.total_nm as i32, xs, buf);
            write_one_pe_mate_direct(idx, cfg, rec1, q1_rc, m1, m2, flag1, mapq, tlen1, nh as i32, hi, h.score, h.total_nm as i32, xs, buf);
        }
    }
}

/// Format a single `AlignRecord` as a SAM line (including trailing '\n') into `buf`.
pub fn format_sam_record(idx: &GenomeIndex, cfg: &Config, rec: &AlignRecord, buf: &mut String) {
    let rname = if rec.chr_idx >= 0 {
        idx.chroms[rec.chr_idx as usize].name.as_str()
    } else {
        "*"
    };
    let pos1 = if rec.pos0 >= 0 { rec.pos0 + 1 } else { 0 };
    let rnext = if rec.rnext_idx < 0 {
        "*"
    } else if rec.rnext_idx == rec.chr_idx {
        "="
    } else {
        idx.chroms[rec.rnext_idx as usize].name.as_str()
    };
    let pnext1 = if rec.pnext0 >= 0 { rec.pnext0 + 1 } else { 0 };
    let seq_s = std::str::from_utf8(&rec.seq).unwrap_or("*");
    let qual_s = if rec.qual.is_empty() {
        "*"
    } else {
        std::str::from_utf8(&rec.qual).unwrap_or("*")
    };

    let _ = write!(
        buf,
        "{}\t{}\t{}\t{}\t{}\t",
        rec.qname, rec.flag, rname, pos1, rec.mapq
    );
    if rec.cigar.is_empty() {
        buf.push('*');
    } else {
        write_cigar_into(buf, &rec.cigar);
    }
    let _ = write!(
        buf,
        "\t{}\t{}\t{}\t{}\t{}",
        rnext, pnext1, rec.tlen, seq_s, qual_s
    );

    if (rec.flag & 4) == 0 {
        let mut emitted_xs = false;
        for attr in &cfg.out_sam_attributes {
            match attr.as_str() {
                "NH" => {
                    let _ = write!(buf, "\tNH:i:{}", rec.nh);
                }
                "HI" => {
                    let _ = write!(buf, "\tHI:i:{}", rec.hi);
                }
                "AS" => {
                    let _ = write!(buf, "\tAS:i:{}", rec.as_score);
                }
                "nM" => {
                    let _ = write!(buf, "\tnM:i:{}", rec.nm_mm);
                }
                "NM" => {
                    let _ = write!(buf, "\tNM:i:{}", rec.nm_edit);
                }
                "MD" => {
                    if let Some(md) = &rec.md {
                        let _ = write!(buf, "\tMD:Z:{md}");
                    }
                }
                "jM" => {
                    buf.push_str("\tjM:B:c");
                    for &v in &rec.jm {
                        let _ = write!(buf, ",{v}");
                    }
                }
                "jI" => {
                    buf.push_str("\tjI:B:i");
                    for &v in &rec.ji {
                        let _ = write!(buf, ",{v}");
                    }
                }
                "XS" => {
                    if let Some(xs) = rec.xs {
                        let _ = write!(buf, "\tXS:A:{}", xs as char);
                        emitted_xs = true;
                    }
                }
                _ => {}
            }
        }
        if !emitted_xs
            && cfg.out_sam_strand_field == crate::cli::SamStrandField::IntronMotif
        {
            if let Some(xs) = rec.xs {
                let _ = write!(buf, "\tXS:A:{}", xs as char);
            }
        }
    } else {
        let _ = write!(buf, "\tNH:i:0\tHI:i:0\tAS:i:0\tnM:i:0");
    }
    buf.push('\n');
}

/// Write BAM header into a `BgzfWriter`.
pub fn write_bam_header<W: Write>(
    bgzf: &mut BgzfWriter<W>,
    idx: &GenomeIndex,
    cfg: &Config,
) -> io::Result<()> {
    let hdr_text = build_sam_header(idx, cfg);
    bgzf.write_all_raw(b"BAM\x01")?;
    bgzf.write_all_raw(&(hdr_text.len() as u32).to_le_bytes())?;
    bgzf.write_all_raw(hdr_text.as_bytes())?;
    bgzf.write_all_raw(&(idx.chroms.len() as u32).to_le_bytes())?;
    for c in &idx.chroms {
        let l_name = (c.name.len() + 1) as u32;
        bgzf.write_all_raw(&l_name.to_le_bytes())?;
        bgzf.write_all_raw(c.name.as_bytes())?;
        bgzf.write_all_raw(&[0u8])?;
        bgzf.write_all_raw(&c.len.to_le_bytes())?;
    }
    Ok(())
}

#[inline]
fn bam_seq_nibble(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 1,
        b'C' | b'c' => 2,
        b'G' | b'g' => 4,
        b'T' | b't' => 8,
        _ => 15,
    }
}

/// Compute standard BAM BAI bin for 0-based `[beg, end)`.
fn reg2bin(beg: i32, end: i32) -> u16 {
    if beg < 0 {
        return 4680;
    }
    let end = (end - 1).max(beg);
    if (beg >> 14) == (end >> 14) {
        (((1 << 15) - 1) / 7 + (beg >> 14)) as u16
    } else if (beg >> 17) == (end >> 17) {
        (((1 << 12) - 1) / 7 + (beg >> 17)) as u16
    } else if (beg >> 20) == (end >> 20) {
        (((1 << 9) - 1) / 7 + (beg >> 20)) as u16
    } else if (beg >> 23) == (end >> 23) {
        (((1 << 6) - 1) / 7 + (beg >> 23)) as u16
    } else if (beg >> 26) == (end >> 26) {
        (1 + (beg >> 26)) as u16
    } else {
        0
    }
}

fn push_bam_aux_i32(aux: &mut Vec<u8>, tag: [u8; 2], val: i32) {
    aux.extend_from_slice(&tag);
    aux.push(b'i');
    aux.extend_from_slice(&val.to_le_bytes());
}

/// Write a single `AlignRecord` in binary BAM format into `bgzf`.
pub fn write_bam_record<W: Write>(
    bgzf: &mut BgzfWriter<W>,
    cfg: &Config,
    rec: &AlignRecord,
    scratch: &mut Vec<u8>,
) -> io::Result<()> {
    scratch.clear();
    let ref_len: i32 = rec
        .cigar
        .iter()
        .map(|op| match *op {
            CigarOp::M(n) | CigarOp::D(n) | CigarOp::N(n) => n as i32,
            _ => 0,
        })
        .sum();
    let bin = if rec.pos0 >= 0 {
        reg2bin(rec.pos0, rec.pos0 + ref_len.max(1))
    } else {
        4680
    };
    let l_read_name = (rec.qname.len() + 1) as u32;
    let bin_mq_nl = ((bin as u32) << 16) | ((rec.mapq as u32) << 8) | (l_read_name & 0xff);
    let flag_nc = ((rec.flag as u32) << 16) | (rec.cigar.len() as u32 & 0xffff);
    let l_seq = rec.seq.len() as i32;

    scratch.extend_from_slice(&rec.chr_idx.to_le_bytes());
    scratch.extend_from_slice(&rec.pos0.to_le_bytes());
    scratch.extend_from_slice(&bin_mq_nl.to_le_bytes());
    scratch.extend_from_slice(&flag_nc.to_le_bytes());
    scratch.extend_from_slice(&l_seq.to_le_bytes());
    scratch.extend_from_slice(&rec.rnext_idx.to_le_bytes());
    scratch.extend_from_slice(&rec.pnext0.to_le_bytes());
    scratch.extend_from_slice(&rec.tlen.to_le_bytes());

    scratch.extend_from_slice(rec.qname.as_bytes());
    scratch.push(0);
    for &op in &rec.cigar {
        scratch.extend_from_slice(&op.to_bam_word().to_le_bytes());
    }
    let mut i = 0;
    while i < rec.seq.len() {
        let hi = bam_seq_nibble(rec.seq[i]);
        let lo = if i + 1 < rec.seq.len() {
            bam_seq_nibble(rec.seq[i + 1])
        } else {
            0
        };
        scratch.push((hi << 4) | lo);
        i += 2;
    }
    if rec.qual.len() == rec.seq.len() {
        for &q in &rec.qual {
            scratch.push(q.saturating_sub(33));
        }
    } else {
        scratch.resize(scratch.len() + rec.seq.len(), 0xff);
    }

    if (rec.flag & 4) == 0 {
        let mut emitted_xs = false;
        for attr in &cfg.out_sam_attributes {
            match attr.as_str() {
                "NH" => push_bam_aux_i32(scratch, *b"NH", rec.nh),
                "HI" => push_bam_aux_i32(scratch, *b"HI", rec.hi),
                "AS" => push_bam_aux_i32(scratch, *b"AS", rec.as_score),
                "nM" => push_bam_aux_i32(scratch, *b"nM", rec.nm_mm),
                "NM" => push_bam_aux_i32(scratch, *b"NM", rec.nm_edit),
                "MD" => {
                    if let Some(md) = &rec.md {
                        scratch.extend_from_slice(b"MDZ");
                        scratch.extend_from_slice(md.as_bytes());
                        scratch.push(0);
                    }
                }
                "jM" => {
                    scratch.extend_from_slice(b"jMBc");
                    scratch.extend_from_slice(&(rec.jm.len() as u32).to_le_bytes());
                    for &v in &rec.jm {
                        scratch.push(v as u8);
                    }
                }
                "jI" => {
                    scratch.extend_from_slice(b"jIBi");
                    scratch.extend_from_slice(&(rec.ji.len() as u32).to_le_bytes());
                    for &v in &rec.ji {
                        scratch.extend_from_slice(&v.to_le_bytes());
                    }
                }
                "XS" => {
                    if let Some(xs) = rec.xs {
                        scratch.extend_from_slice(&[b'X', b'S', b'A', xs]);
                        emitted_xs = true;
                    }
                }
                _ => {}
            }
        }
        if !emitted_xs
            && cfg.out_sam_strand_field == crate::cli::SamStrandField::IntronMotif
        {
            if let Some(xs) = rec.xs {
                scratch.extend_from_slice(&[b'X', b'S', b'A', xs]);
            }
        }
    }

    let block_size = scratch.len() as u32;
    bgzf.write_all_raw(&block_size.to_le_bytes())?;
    bgzf.write_all_raw(scratch)?;
    Ok(())
}

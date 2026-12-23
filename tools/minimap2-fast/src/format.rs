//! Deterministic PAF and SAM output formatters matching minimap2 conventions.

use crate::align::AlignedHit;
use crate::cli::{Config, VERSION_STR};
use crate::fastx::{revcomp_ascii_into, FastxStore};
use crate::index::MinimizerIndex;
use std::fmt::Write as FmtWrite;

pub fn write_sam_header(out: &mut String, idx: &MinimizerIndex, cfg: &Config) {
    for c in &idx.contigs {
        let _ = writeln!(out, "@SQ\tSN:{}\tLN:{}", c.name, c.len);
    }
    if let Some(ref rg) = cfg.read_group {
        let expanded = rg.replace("\\t", "\t");
        let _ = writeln!(out, "{}", expanded);
    }
    let _ = writeln!(
        out,
        "@PG\tID:minimap2\tPN:minimap2-fast\tVN:{}\tCL:{}",
        VERSION_STR, cfg.cmdline
    );
}

#[inline]
fn cigar_op_char(op: u32) -> char {
    match op & 0xF {
        0 => 'M',
        1 => 'I',
        2 => 'D',
        3 => 'N',
        4 => 'S',
        5 => 'H',
        7 => '=',
        8 => 'X',
        _ => 'M',
    }
}

#[inline]
fn push_u32(out: &mut String, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10;
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    unsafe {
        out.as_mut_vec().extend_from_slice(&buf[i..]);
    }
}

#[inline]
fn push_i32(out: &mut String, v: i32) {
    if v < 0 {
        out.push('-');
        push_u32(out, v.wrapping_neg() as u32);
    } else {
        push_u32(out, v as u32);
    }
}

fn write_cigar(out: &mut String, cigar: &[u32], left_clip: i32, right_clip: i32, clip_char: char) {
    if left_clip > 0 {
        push_i32(out, left_clip);
        out.push(clip_char);
    }
    for &cop in cigar {
        let len = cop >> 4;
        if len > 0 {
            push_u32(out, len);
            out.push(cigar_op_char(cop));
        }
    }
    if right_clip > 0 {
        push_i32(out, right_clip);
        out.push(clip_char);
    }
}

/// Format all PAF lines for a single query read.
pub fn format_paf_read(
    out: &mut String,
    qname: &str,
    qlen: usize,
    hits: &[AlignedHit],
    idx: &MinimizerIndex,
) {
    for h in hits {
        let contig = &idx.contigs[h.rid as usize];
        out.push_str(qname);
        out.push('\t');
        push_u32(out, qlen as u32);
        out.push('\t');
        push_i32(out, h.q_start);
        out.push('\t');
        push_i32(out, h.q_end);
        out.push('\t');
        out.push(if h.rev { '-' } else { '+' });
        out.push('\t');
        out.push_str(&contig.name);
        out.push('\t');
        push_u32(out, contig.len);
        out.push('\t');
        push_i32(out, h.t_start);
        out.push('\t');
        push_i32(out, h.t_end);
        out.push('\t');
        push_i32(out, h.n_match);
        out.push('\t');
        push_i32(out, h.alen);
        out.push('\t');
        push_u32(out, h.mapq as u32);
        let tp = if h.is_primary { 'P' } else { 'S' };
        if h.has_cigar {
            out.push_str("\tNM:i:");
            push_i32(out, h.nm);
            out.push_str("\tms:i:");
            push_i32(out, h.max_seg_sc);
            out.push_str("\tAS:i:");
            push_i32(out, h.score);
            out.push_str("\tnn:i:");
            push_i32(out, h.nn);
            out.push_str("\ttp:A:");
            out.push(tp);
            out.push_str("\tcm:i:");
            push_i32(out, h.cm);
            out.push_str("\ts1:i:");
            push_i32(out, h.s1);
            out.push_str("\ts2:i:");
            push_i32(out, h.s2);
            let _ = write!(out, "\tde:f:{:.4}\trl:i:0\tcg:Z:", h.dv_or_de);
            write_cigar(out, &h.cigar, 0, 0, 'S');
            if let Some(ref cs) = h.cs {
                out.push_str("\tcs:Z:");
                out.push_str(cs);
            }
            out.push('\n');
        } else {
            out.push_str("\ttp:A:");
            out.push(tp);
            out.push_str("\tcm:i:");
            push_i32(out, h.cm);
            out.push_str("\ts1:i:");
            push_i32(out, h.s1);
            out.push_str("\ts2:i:");
            push_i32(out, h.s2);
            let _ = writeln!(out, "\tdv:f:{:.4}\trl:i:0", h.dv_or_de);
        }
    }
}

#[inline]
fn strip_pair_suffix(name: &str) -> &str {
    if name.ends_with("/1") || name.ends_with("/2") {
        &name[..name.len() - 2]
    } else {
        name
    }
}

pub fn extract_rg_id(rg: &Option<String>) -> Option<&str> {
    let s = rg.as_deref()?;
    for tok in s.split(|c| c == '\t' || c == ' ') {
        if let Some(id) = tok.strip_prefix("ID:") {
            return Some(id);
        }
    }
    if let Some(pos) = s.find("ID:") {
        let rest = &s[pos + 3..];
        let end = rest
            .find(|c: char| c == '\t' || c == '\\' || c == ' ')
            .unwrap_or(rest.len());
        return Some(&rest[..end]);
    }
    None
}

/// Reusable scratch for SAM formatting to avoid per-read temporary allocations.
#[derive(Default)]
pub struct SamScratch {
    pub seq_buf: Vec<u8>,
    pub qual_buf: Vec<u8>,
}

/// Format SAM records for a single-end read (including unmapped flag 4).
pub fn format_sam_se(
    out: &mut String,
    store: &FastxStore,
    rec_idx: usize,
    hits: &[AlignedHit],
    idx: &MinimizerIndex,
    cfg: &Config,
    rg_id: Option<&str>,
    scratch: &mut SamScratch,
) {
    let qname = store.name(rec_idx);
    let seq = store.seq(rec_idx);
    let qual = store.qual(rec_idx);

    if hits.is_empty() {
        let seq_s = std::str::from_utf8(seq).unwrap_or("*");
        let qual_s = qual
            .and_then(|q| std::str::from_utf8(q).ok())
            .unwrap_or("*");
        let _ = write!(
            out,
            "{}\t4\t*\t0\t0\t*\t*\t0\t0\t{}\t{}",
            qname, seq_s, qual_s
        );
        if let Some(id) = rg_id {
            let _ = write!(out, "\tRG:Z:{}", id);
        }
        out.push('\n');
        return;
    }

    let qlen = seq.len() as i32;
    for h in hits {
        let mut flag: u16 = 0;
        if h.rev {
            flag |= 0x10;
        }
        if !h.is_primary {
            flag |= 0x100;
        } else if h.is_supp {
            flag |= 0x800;
        }
        write_sam_record(
            out, qname, seq, qual, qlen, h, flag, "*", 0, 0, idx, cfg, rg_id, scratch,
        );
    }
}

/// Format SAM records for a paired-end mate pair (`-x sr -a ref r1 r2`).
#[allow(clippy::too_many_arguments)]
pub fn format_sam_pe(
    out: &mut String,
    store1: &FastxStore,
    store2: &FastxStore,
    rec_idx: usize,
    hits1: &[AlignedHit],
    hits2: &[AlignedHit],
    proper_pair: Option<i32>,
    idx: &MinimizerIndex,
    cfg: &Config,
    rg_id: Option<&str>,
    scratch: &mut SamScratch,
) {
    let qname = strip_pair_suffix(store1.name(rec_idx));
    let p1 = hits1.iter().find(|h| h.is_primary && !h.is_supp);
    let p2 = hits2.iter().find(|h| h.is_primary && !h.is_supp);

    let mut format_mate = |out: &mut String,
                           seq: &[u8],
                           qual: Option<&[u8]>,
                           hits: &[AlignedHit],
                           mate_pri: Option<&AlignedHit>,
                           is_first: bool| {
        let mate_flag: u16 = if is_first { 0x40 } else { 0x80 };
        if hits.is_empty() {
            let mut flag: u16 = 0x1 | 0x4 | mate_flag;
            let (rnext, pnext) = if let Some(m) = mate_pri {
                if m.rev {
                    flag |= 0x20;
                }
                (idx.contigs[m.rid as usize].name.as_str(), m.t_start + 1)
            } else {
                flag |= 0x8;
                ("*", 0)
            };
            let seq_s = std::str::from_utf8(seq).unwrap_or("*");
            let qual_s = qual
                .and_then(|q| std::str::from_utf8(q).ok())
                .unwrap_or("*");
            let _ = write!(
                out,
                "{}\t{}\t*\t0\t0\t*\t{}\t{}\t0\t{}\t{}",
                qname, flag, rnext, pnext, seq_s, qual_s
            );
            if let Some(id) = rg_id {
                let _ = write!(out, "\tRG:Z:{}", id);
            }
            out.push('\n');
            return;
        }

        let qlen = seq.len() as i32;
        for h in hits {
            let mut flag: u16 = 0x1 | mate_flag;
            if h.rev {
                flag |= 0x10;
            }
            if !h.is_primary {
                flag |= 0x100;
            } else if h.is_supp {
                flag |= 0x800;
            }
            let (rnext, pnext, tlen) = if let Some(m) = mate_pri {
                if m.rev {
                    flag |= 0x20;
                }
                let same_ref = m.rid == h.rid;
                if same_ref && h.is_primary && !h.is_supp {
                    if let Some(frag_len) = proper_pair {
                        flag |= 0x2;
                        let signed_tlen =
                            if h.t_start < m.t_start || (h.t_start == m.t_start && !h.rev) {
                                frag_len
                            } else {
                                -frag_len
                            };
                        ("=", m.t_start + 1, signed_tlen)
                    } else {
                        ("=", m.t_start + 1, 0)
                    }
                } else {
                    (
                        if same_ref {
                            "="
                        } else {
                            idx.contigs[m.rid as usize].name.as_str()
                        },
                        m.t_start + 1,
                        0,
                    )
                }
            } else {
                flag |= 0x8;
                ("*", 0, 0)
            };

            write_sam_record(
                out, qname, seq, qual, qlen, h, flag, rnext, pnext, tlen, idx, cfg, rg_id, scratch,
            );
        }
    };

    format_mate(out, store1.seq(rec_idx), store1.qual(rec_idx), hits1, p2, true);
    format_mate(out, store2.seq(rec_idx), store2.qual(rec_idx), hits2, p1, false);
}

#[allow(clippy::too_many_arguments)]
fn write_sam_record(
    out: &mut String,
    qname: &str,
    seq: &[u8],
    qual: Option<&[u8]>,
    qlen: i32,
    h: &AlignedHit,
    flag: u16,
    rnext: &str,
    pnext: i32,
    tlen: i32,
    idx: &MinimizerIndex,
    cfg: &Config,
    rg_id: Option<&str>,
    scratch: &mut SamScratch,
) {
    let contig = &idx.contigs[h.rid as usize];
    let left_clip = h.q_orient_start;
    let right_clip = qlen - h.q_orient_end;
    let use_hard = h.is_supp && !cfg.soft_clip_supp;
    let clip_ch = if use_hard { 'H' } else { 'S' };

    out.push_str(qname);
    out.push('\t');
    push_u32(out, flag as u32);
    out.push('\t');
    out.push_str(&contig.name);
    out.push('\t');
    push_i32(out, h.t_start + 1);
    out.push('\t');
    push_u32(out, h.mapq as u32);
    out.push('\t');
    write_cigar(out, &h.cigar, left_clip, right_clip, clip_ch);
    out.push('\t');
    out.push_str(rnext);
    out.push('\t');
    push_i32(out, pnext);
    out.push('\t');
    push_i32(out, tlen);
    out.push('\t');

    if !h.is_primary {
        out.push_str("*\t*");
    } else {
        let (s_lo, s_hi) = if use_hard {
            (h.q_orient_start as usize, h.q_orient_end as usize)
        } else {
            (0, seq.len())
        };
        if h.rev {
            revcomp_ascii_into(seq, &mut scratch.seq_buf);
            out.push_str(std::str::from_utf8(&scratch.seq_buf[s_lo..s_hi]).unwrap_or("*"));
        } else {
            out.push_str(std::str::from_utf8(&seq[s_lo..s_hi]).unwrap_or("*"));
        }
        out.push('\t');
        if let Some(q) = qual {
            if h.rev {
                scratch.qual_buf.clear();
                scratch.qual_buf.extend(q.iter().rev().copied());
                out.push_str(std::str::from_utf8(&scratch.qual_buf[s_lo..s_hi]).unwrap_or("*"));
            } else {
                out.push_str(std::str::from_utf8(&q[s_lo..s_hi]).unwrap_or("*"));
            }
        } else {
            out.push('*');
        }
    }

    let tp = if h.is_primary { 'P' } else { 'S' };
    out.push_str("\tNM:i:");
    push_i32(out, h.nm);
    out.push_str("\tms:i:");
    push_i32(out, h.max_seg_sc);
    out.push_str("\tAS:i:");
    push_i32(out, h.score);
    out.push_str("\tnn:i:");
    push_i32(out, h.nn);
    out.push_str("\ttp:A:");
    out.push(tp);
    out.push_str("\tcm:i:");
    push_i32(out, h.cm);
    out.push_str("\ts1:i:");
    push_i32(out, h.s1);
    out.push_str("\ts2:i:");
    push_i32(out, h.s2);
    let _ = write!(out, "\tde:f:{:.4}\trl:i:0", h.dv_or_de);
    if let Some(ref md) = h.md {
        out.push_str("\tMD:Z:");
        out.push_str(md);
    }
    if let Some(ref cs) = h.cs {
        out.push_str("\tcs:Z:");
        out.push_str(cs);
    }
    if let Some(id) = rg_id {
        out.push_str("\tRG:Z:");
        out.push_str(id);
    }
    out.push('\n');
}

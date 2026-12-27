//! Bowtie 1 (v0.12.7) exact zero-allocation tabular (8-column) and SAM (`-S`) output formatting.

use crate::align::{Hit, OutcomeTag, PairHit, PairOutcome, ReadOutcome};
use crate::cli::{AlignArgs, VERSION_STR};
use crate::ebwt::EbwtIndex;
use crate::simd::unpack_ref;
use std::fmt::Write as FmtWrite;

const BASE_CHAR: [u8; 4] = [b'A', b'C', b'G', b'T'];

pub struct FormatScratch {
    pub seq_buf: Vec<u8>,
    pub qual_buf: Vec<u8>,
    pub ref_buf: Vec<u8>,
    pub mm_buf: Vec<u8>,
}

impl Default for FormatScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl FormatScratch {
    pub fn new() -> Self {
        Self {
            seq_buf: Vec::with_capacity(256),
            qual_buf: Vec::with_capacity(256),
            ref_buf: Vec::with_capacity(256),
            mm_buf: Vec::with_capacity(128),
        }
    }
}

#[cfg(not(feature = "blood-backport"))]
#[inline(always)]
fn push_u32(out: &mut Vec<u8>, mut v: u32) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut tmp = [0u8; 10];
    let mut i = 10usize;
    while v > 0 {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&tmp[i..]);
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline(always)]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    packed_decimal::push_u64(out, v as u64);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u32::MAX] {
        bytes.truncate(1);
        push_u32(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline(always)]
fn push_i64(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
        push_u32(out, v.unsigned_abs() as u32);
    } else {
        push_u32(out, v as u32);
    }
}

#[inline(always)]
fn rc_ascii_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => b'T',
        b'C' | b'c' => b'G',
        b'G' | b'g' => b'C',
        b'T' | b't' => b'A',
        _ => b'N',
    }
}

#[inline(always)]
fn upper_base(b: u8) -> u8 {
    match b {
        b'a' => b'A',
        b'c' => b'C',
        b'g' => b'G',
        b't' => b'T',
        b'n' => b'N',
        other => other,
    }
}

#[inline]
fn orient_seq_qual(seq: &[u8], qual: &[u8], is_rc: bool, seq_out: &mut Vec<u8>, qual_out: &mut Vec<u8>) {
    seq_out.clear();
    qual_out.clear();
    if !is_rc {
        for &b in seq {
            seq_out.push(upper_base(b));
        }
        qual_out.extend_from_slice(qual);
    } else {
        for &b in seq.iter().rev() {
            seq_out.push(rc_ascii_base(b));
        }
        for &q in qual.iter().rev() {
            qual_out.push(q);
        }
    }
}

#[inline]
fn push_ref_name(idx: &EbwtIndex, args: &AlignArgs, ref_idx: u32, out: &mut Vec<u8>) {
    if args.refidx {
        push_u32(out, ref_idx);
    } else if args.fullref {
        out.extend_from_slice(idx.ref_names[ref_idx as usize].as_bytes());
    } else {
        out.extend_from_slice(idx.ref_short_names[ref_idx as usize].as_bytes());
    }
}

#[inline]
fn format_mm_bytes(oriented_seq: &[u8], ref_codes: &[u8], is_rc: bool, out: &mut Vec<u8>) {
    out.clear();
    let n = oriented_seq.len();
    let mut first = true;
    if !is_rc {
        for i in 0..n {
            let rb = BASE_CHAR[ref_codes[i] as usize];
            let qb = oriented_seq[i];
            if rb != qb {
                if !first {
                    out.push(b',');
                }
                first = false;
                push_u32(out, i as u32);
                out.push(b':');
                out.push(rb);
                out.push(b'>');
                out.push(qb);
            }
        }
    } else {
        for i in (0..n).rev() {
            let rb = BASE_CHAR[ref_codes[i] as usize];
            let qb = oriented_seq[i];
            if rb != qb {
                if !first {
                    out.push(b',');
                }
                first = false;
                push_u32(out, (n - 1 - i) as u32);
                out.push(b':');
                out.push(rb);
                out.push(b'>');
                out.push(qb);
            }
        }
    }
}

#[inline]
fn format_md_bytes(oriented_seq: &[u8], ref_codes: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut run = 0u32;
    for i in 0..oriented_seq.len() {
        let rb = BASE_CHAR[ref_codes[i] as usize];
        let qb = oriented_seq[i];
        if rb == qb {
            run += 1;
        } else {
            push_u32(out, run);
            out.push(rb);
            run = 0;
        }
    }
    push_u32(out, run);
}

pub fn format_sam_header(idx: &EbwtIndex, args: &AlignArgs) -> String {
    let mut hdr = String::new();
    if args.sam_nohead {
        return hdr;
    }
    hdr.push_str("@HD\tVN:1.0\tSO:unsorted\n");
    if !args.sam_nosq {
        for i in 0..idx.n_pat as usize {
            let rname = if args.fullref {
                &idx.ref_names[i]
            } else {
                &idx.ref_short_names[i]
            };
            let _ = writeln!(hdr, "@SQ\tSN:{rname}\tLN:{}", idx.plen[i]);
        }
    }
    if !args.sam_rg.is_empty() {
        hdr.push_str("@RG");
        for rg in &args.sam_rg {
            hdr.push('\t');
            hdr.push_str(rg);
        }
        hdr.push('\n');
    }
    let _ = writeln!(
        hdr,
        "@PG\tID:Bowtie\tVN:{VERSION_STR}\tCL:\"{}\"",
        args.raw_cmdline
    );
    hdr
}

#[inline]
fn trim_qname(name: &[u8]) -> &[u8] {
    for (i, &b) in name.iter().enumerate() {
        if b == b' ' || b == b'\t' {
            return &name[..i];
        }
    }
    name
}

#[inline]
fn trim_sam_pe_qname(name: &[u8]) -> &[u8] {
    let s = trim_qname(name);
    if s.len() >= 2 && s[s.len() - 2] == b'/' && (s[s.len() - 1] == b'1' || s[s.len() - 1] == b'2') {
        &s[..s.len() - 2]
    } else {
        s
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_single_output_fast(
    idx: &EbwtIndex,
    name: &[u8],
    seq: &[u8],
    qual: &[u8],
    outcome: &ReadOutcome,
    args: &AlignArgs,
    fs: &mut FormatScratch,
    out: &mut Vec<u8>,
) {
    match outcome {
        ReadOutcome::Aligned(hits, other) => {
            format_single_output_parts(idx, name, seq, qual, hits, OutcomeTag::Aligned(*other), args, fs, out);
        }
        ReadOutcome::Unaligned => {
            format_single_output_parts(idx, name, seq, qual, &[], OutcomeTag::Unaligned, args, fs, out);
        }
        ReadOutcome::MaxSuppressed => {
            format_single_output_parts(idx, name, seq, qual, &[], OutcomeTag::MaxSuppressed, args, fs, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_single_output_parts(
    idx: &EbwtIndex,
    name: &[u8],
    seq: &[u8],
    qual: &[u8],
    hits: &[Hit],
    tag: OutcomeTag,
    args: &AlignArgs,
    fs: &mut FormatScratch,
    out: &mut Vec<u8>,
) {
    if args.sam {
        let qname = trim_qname(name);
        match tag {
            OutcomeTag::Aligned(other) => {
                let is_cap_m = args.max_report_cap_m.map(|m| other > m).unwrap_or(false);
                let mapq = if is_cap_m { 0u32 } else { args.mapq as u32 };
                for h in hits {
                    let flag: u32 = if h.is_rc { 16 } else { 0 };
                    orient_seq_qual(seq, qual, h.is_rc, &mut fs.seq_buf, &mut fs.qual_buf);
                    fs.ref_buf.resize(seq.len(), 0);
                    unpack_ref(&idx.ref_packed, h.joined_off, &mut fs.ref_buf);
                    format_md_bytes(&fs.seq_buf, &fs.ref_buf, &mut fs.mm_buf);

                    out.extend_from_slice(qname);
                    out.push(b'\t');
                    push_u32(out, flag);
                    out.push(b'\t');
                    push_ref_name(idx, args, h.ref_idx, out);
                    out.push(b'\t');
                    push_u32(out, h.ref_off + 1);
                    out.push(b'\t');
                    push_u32(out, mapq);
                    out.push(b'\t');
                    push_u32(out, seq.len() as u32);
                    out.extend_from_slice(b"M\t*\t0\t0\t");
                    out.extend_from_slice(&fs.seq_buf);
                    out.push(b'\t');
                    out.extend_from_slice(&fs.qual_buf);
                    out.extend_from_slice(b"\tXA:i:");
                    push_u32(out, h.seed_mms as u32);
                    out.extend_from_slice(b"\tMD:Z:");
                    out.extend_from_slice(&fs.mm_buf);
                    out.extend_from_slice(b"\tNM:i:");
                    push_u32(out, h.total_mms as u32);
                    out.push(b'\n');
                }
            }
            OutcomeTag::Unaligned | OutcomeTag::MaxSuppressed => {
                let xm: u8 = if matches!(tag, OutcomeTag::MaxSuppressed) {
                    b'1'
                } else {
                    b'0'
                };
                orient_seq_qual(seq, qual, false, &mut fs.seq_buf, &mut fs.qual_buf);
                out.extend_from_slice(qname);
                out.extend_from_slice(b"\t4\t*\t0\t0\t*\t*\t0\t0\t");
                out.extend_from_slice(&fs.seq_buf);
                out.push(b'\t');
                out.extend_from_slice(&fs.qual_buf);
                out.extend_from_slice(b"\tXM:i:");
                out.push(xm);
                out.push(b'\n');
            }
        }
    } else if let OutcomeTag::Aligned(other) = tag {
        let suppress = !args.suppress_cols.is_empty();
        for h in hits {
            orient_seq_qual(seq, qual, h.is_rc, &mut fs.seq_buf, &mut fs.qual_buf);
            if h.total_mms > 0 {
                fs.ref_buf.resize(seq.len(), 0);
                unpack_ref(&idx.ref_packed, h.joined_off, &mut fs.ref_buf);
                format_mm_bytes(&fs.seq_buf, &fs.ref_buf, h.is_rc, &mut fs.mm_buf);
            } else {
                fs.mm_buf.clear();
            }
            let pos = h.ref_off + args.offbase;
            if !suppress {
                out.extend_from_slice(name);
                out.push(b'\t');
                out.push(if h.is_rc { b'-' } else { b'+' });
                out.push(b'\t');
                push_ref_name(idx, args, h.ref_idx, out);
                out.push(b'\t');
                push_u32(out, pos);
                out.push(b'\t');
                out.extend_from_slice(&fs.seq_buf);
                out.push(b'\t');
                out.extend_from_slice(&fs.qual_buf);
                out.push(b'\t');
                push_u32(out, other);
                out.push(b'\t');
                out.extend_from_slice(&fs.mm_buf);
                out.push(b'\n');
            } else {
                let mut first = true;
                for ci in 1..=8usize {
                    if args.suppress_cols.contains(&ci) {
                        continue;
                    }
                    if !first {
                        out.push(b'\t');
                    }
                    first = false;
                    match ci {
                        1 => out.extend_from_slice(name),
                        2 => out.push(if h.is_rc { b'-' } else { b'+' }),
                        3 => push_ref_name(idx, args, h.ref_idx, out),
                        4 => push_u32(out, pos),
                        5 => out.extend_from_slice(&fs.seq_buf),
                        6 => out.extend_from_slice(&fs.qual_buf),
                        7 => push_u32(out, other),
                        8 => out.extend_from_slice(&fs.mm_buf),
                        _ => {}
                    }
                }
                out.push(b'\n');
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_pair_output_fast(
    idx: &EbwtIndex,
    name1: &[u8],
    seq1: &[u8],
    qual1: &[u8],
    name2: &[u8],
    seq2: &[u8],
    qual2: &[u8],
    outcome: &PairOutcome,
    args: &AlignArgs,
    fs: &mut FormatScratch,
    out: &mut Vec<u8>,
) {
    match outcome {
        PairOutcome::Aligned(pairs, other) => {
            format_pair_output_parts(
                idx,
                name1,
                seq1,
                qual1,
                name2,
                seq2,
                qual2,
                pairs,
                OutcomeTag::Aligned(*other),
                args,
                fs,
                out,
            );
        }
        PairOutcome::Unaligned => {
            format_pair_output_parts(
                idx,
                name1,
                seq1,
                qual1,
                name2,
                seq2,
                qual2,
                &[],
                OutcomeTag::Unaligned,
                args,
                fs,
                out,
            );
        }
        PairOutcome::MaxSuppressed => {
            format_pair_output_parts(
                idx,
                name1,
                seq1,
                qual1,
                name2,
                seq2,
                qual2,
                &[],
                OutcomeTag::MaxSuppressed,
                args,
                fs,
                out,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_pair_output_parts(
    idx: &EbwtIndex,
    name1: &[u8],
    seq1: &[u8],
    qual1: &[u8],
    name2: &[u8],
    seq2: &[u8],
    qual2: &[u8],
    pairs: &[PairHit],
    tag: OutcomeTag,
    args: &AlignArgs,
    fs: &mut FormatScratch,
    out: &mut Vec<u8>,
) {
    if args.sam {
        let qname = trim_sam_pe_qname(name1);
        match tag {
            OutcomeTag::Aligned(other) => {
                let is_cap_m = args.max_report_cap_m.map(|m| other > m).unwrap_or(false);
                let mapq = if is_cap_m { 0u32 } else { args.mapq as u32 };
                for PairHit { h1, h2, .. } in pairs {
                    let m1_first = h1.ref_off <= h2.ref_off;
                    let (fh, fseq, fqual, f_is_m1, sh, sseq, squal) = if m1_first {
                        (h1, seq1, qual1, true, h2, seq2, qual2)
                    } else {
                        (h2, seq2, qual2, false, h1, seq1, qual1)
                    };
                    let tlen_abs = ((sh.ref_off + sseq.len() as u32) as i64) - (fh.ref_off as i64);
                    type SamMate<'a> = (&'a Hit, &'a [u8], &'a [u8], bool, &'a Hit, i64);
                    let items: [SamMate<'_>; 2] = [
                        (fh, fseq, fqual, f_is_m1, sh, tlen_abs),
                        (sh, sseq, squal, !f_is_m1, fh, -tlen_abs),
                    ];
                    for (h, rseq, rqual, is_m1, mh, tlen) in items {
                        let mut flag: u32 = 0x1 | 0x2;
                        if h.is_rc {
                            flag |= 0x10;
                        }
                        if mh.is_rc {
                            flag |= 0x20;
                        }
                        if is_m1 {
                            flag |= 0x40;
                        } else {
                            flag |= 0x80;
                        }
                        orient_seq_qual(rseq, rqual, h.is_rc, &mut fs.seq_buf, &mut fs.qual_buf);
                        fs.ref_buf.resize(rseq.len(), 0);
                        unpack_ref(&idx.ref_packed, h.joined_off, &mut fs.ref_buf);
                        format_md_bytes(&fs.seq_buf, &fs.ref_buf, &mut fs.mm_buf);

                        out.extend_from_slice(qname);
                        out.push(b'\t');
                        push_u32(out, flag);
                        out.push(b'\t');
                        push_ref_name(idx, args, h.ref_idx, out);
                        out.push(b'\t');
                        push_u32(out, h.ref_off + 1);
                        out.push(b'\t');
                        push_u32(out, mapq);
                        out.push(b'\t');
                        push_u32(out, rseq.len() as u32);
                        out.extend_from_slice(b"M\t=\t");
                        push_u32(out, mh.ref_off + 1);
                        out.push(b'\t');
                        push_i64(out, tlen);
                        out.push(b'\t');
                        out.extend_from_slice(&fs.seq_buf);
                        out.push(b'\t');
                        out.extend_from_slice(&fs.qual_buf);
                        out.extend_from_slice(b"\tXA:i:");
                        push_u32(out, h.seed_mms as u32);
                        out.extend_from_slice(b"\tMD:Z:");
                        out.extend_from_slice(&fs.mm_buf);
                        out.extend_from_slice(b"\tNM:i:");
                        push_u32(out, h.total_mms as u32);
                        out.push(b'\n');
                    }
                }
            }
            OutcomeTag::Unaligned | OutcomeTag::MaxSuppressed => {
                let xm: u8 = if matches!(tag, OutcomeTag::MaxSuppressed) {
                    b'1'
                } else {
                    b'0'
                };
                for (rseq, rqual, flag) in [(seq1, qual1, 77u32), (seq2, qual2, 141u32)] {
                    orient_seq_qual(rseq, rqual, false, &mut fs.seq_buf, &mut fs.qual_buf);
                    out.extend_from_slice(qname);
                    out.push(b'\t');
                    push_u32(out, flag);
                    out.extend_from_slice(b"\t*\t0\t0\t*\t*\t0\t0\t");
                    out.extend_from_slice(&fs.seq_buf);
                    out.push(b'\t');
                    out.extend_from_slice(&fs.qual_buf);
                    out.extend_from_slice(b"\tXM:i:");
                    out.push(xm);
                    out.push(b'\n');
                }
            }
        }
    } else if let OutcomeTag::Aligned(other) = tag {
        for PairHit { h1, h2, .. } in pairs {
            let m1_first = h1.ref_off <= h2.ref_off;
            type TabMate<'a> = (&'a Hit, &'a [u8], &'a [u8], &'a [u8], u8);
            let ordered: [TabMate<'_>; 2] = if m1_first {
                [(h1, name1, seq1, qual1, b'1'), (h2, name2, seq2, qual2, b'2')]
            } else {
                [(h2, name2, seq2, qual2, b'2'), (h1, name1, seq1, qual1, b'1')]
            };
            for (h, rname_r, rseq, rqual, mate_ch) in ordered {
                orient_seq_qual(rseq, rqual, h.is_rc, &mut fs.seq_buf, &mut fs.qual_buf);
                if h.total_mms > 0 {
                    fs.ref_buf.resize(rseq.len(), 0);
                    unpack_ref(&idx.ref_packed, h.joined_off, &mut fs.ref_buf);
                    format_mm_bytes(&fs.seq_buf, &fs.ref_buf, h.is_rc, &mut fs.mm_buf);
                } else {
                    fs.mm_buf.clear();
                }
                let pos = h.ref_off + args.offbase;
                out.extend_from_slice(rname_r);
                let has_suf = rname_r.len() >= 2
                    && rname_r[rname_r.len() - 2] == b'/'
                    && (rname_r[rname_r.len() - 1] == b'1' || rname_r[rname_r.len() - 1] == b'2');
                if !has_suf {
                    out.push(b'/');
                    out.push(mate_ch);
                }
                out.push(b'\t');
                out.push(if h.is_rc { b'-' } else { b'+' });
                out.push(b'\t');
                push_ref_name(idx, args, h.ref_idx, out);
                out.push(b'\t');
                push_u32(out, pos);
                out.push(b'\t');
                out.extend_from_slice(&fs.seq_buf);
                out.push(b'\t');
                out.extend_from_slice(&fs.qual_buf);
                out.push(b'\t');
                push_u32(out, other);
                out.push(b'\t');
                out.extend_from_slice(&fs.mm_buf);
                out.push(b'\n');
            }
        }
    }
}

use crate::align::{Alignment, PeResult, SeResult};
use crate::cli::AlignConfig;
use crate::index::Bt2Index;
use crate::simd::CigarOp;
use std::io::Write;

#[derive(Default, Clone, Copy)]
pub struct AlignStats {
    pub total_reads: u64,
    pub is_paired: bool,
    pub se_0: u64,
    pub se_1: u64,
    pub se_gt1: u64,
    pub pe_conc_0: u64,
    pub pe_conc_1: u64,
    pub pe_conc_gt1: u64,
    pub pe_disc_1: u64,
    pub pe_unp_0: u64,
    pub pe_unp_1: u64,
    pub pe_unp_gt1: u64,
}

impl AlignStats {
    pub fn merge(&mut self, other: &AlignStats) {
        self.total_reads += other.total_reads;
        self.se_0 += other.se_0;
        self.se_1 += other.se_1;
        self.se_gt1 += other.se_gt1;
        self.pe_conc_0 += other.pe_conc_0;
        self.pe_conc_1 += other.pe_conc_1;
        self.pe_conc_gt1 += other.pe_conc_gt1;
        self.pe_disc_1 += other.pe_disc_1;
        self.pe_unp_0 += other.pe_unp_0;
        self.pe_unp_1 += other.pe_unp_1;
        self.pe_unp_gt1 += other.pe_unp_gt1;
    }

    pub fn print_summary(&self) {
        let pct = |n: u64, d: u64| -> f64 {
            if d == 0 {
                0.0
            } else {
                (n as f64) * 100.0 / (d as f64)
            }
        };
        if !self.is_paired {
            eprintln!("{} reads; of these:", self.total_reads);
            eprintln!("  {} (100.00%) were unpaired; of these:", self.total_reads);
            eprintln!(
                "    {} ({:.2}%) aligned 0 times",
                self.se_0,
                pct(self.se_0, self.total_reads)
            );
            eprintln!(
                "    {} ({:.2}%) aligned exactly 1 time",
                self.se_1,
                pct(self.se_1, self.total_reads)
            );
            eprintln!(
                "    {} ({:.2}%) aligned >1 times",
                self.se_gt1,
                pct(self.se_gt1, self.total_reads)
            );
            let mapped = self.se_1 + self.se_gt1;
            eprintln!(
                "{:.2}% overall alignment rate",
                pct(mapped, self.total_reads)
            );
        } else {
            eprintln!("{} reads; of these:", self.total_reads);
            eprintln!("  {} (100.00%) were paired; of these:", self.total_reads);
            eprintln!(
                "    {} ({:.2}%) aligned concordantly 0 times",
                self.pe_conc_0,
                pct(self.pe_conc_0, self.total_reads)
            );
            eprintln!(
                "    {} ({:.2}%) aligned concordantly exactly 1 time",
                self.pe_conc_1,
                pct(self.pe_conc_1, self.total_reads)
            );
            eprintln!(
                "    {} ({:.2}%) aligned concordantly >1 times",
                self.pe_conc_gt1,
                pct(self.pe_conc_gt1, self.total_reads)
            );
            eprintln!("    ----");
            eprintln!(
                "    {} pairs aligned concordantly 0 times; of these:",
                self.pe_conc_0
            );
            eprintln!(
                "      {} ({:.2}%) aligned discordantly 1 time",
                self.pe_disc_1,
                pct(self.pe_disc_1, self.pe_conc_0)
            );
            let rem_pairs = self.pe_conc_0.saturating_sub(self.pe_disc_1);
            let rem_mates = rem_pairs * 2;
            eprintln!("    ----");
            eprintln!(
                "    {} pairs aligned 0 times concordantly or discordantly; of these:",
                rem_pairs
            );
            eprintln!("      {} mates make up the pairs; of these:", rem_mates);
            eprintln!(
                "        {} ({:.2}%) aligned 0 times",
                self.pe_unp_0,
                pct(self.pe_unp_0, rem_mates)
            );
            eprintln!(
                "        {} ({:.2}%) aligned exactly 1 time",
                self.pe_unp_1,
                pct(self.pe_unp_1, rem_mates)
            );
            eprintln!(
                "        {} ({:.2}%) aligned >1 times",
                self.pe_unp_gt1,
                pct(self.pe_unp_gt1, rem_mates)
            );
            let total_mates = self.total_reads * 2;
            let mapped_mates = (self.pe_conc_1 + self.pe_conc_gt1 + self.pe_disc_1) * 2
                + self.pe_unp_1
                + self.pe_unp_gt1;
            eprintln!(
                "{:.2}% overall alignment rate",
                pct(mapped_mates, total_mates)
            );
        }
    }
}

#[inline(always)]
fn push_i64(buf: &mut Vec<u8>, mut v: i64) {
    if v < 0 {
        buf.push(b'-');
        v = -v;
    }
    push_u64(buf, v as u64);
}

#[cfg(not(feature = "blood-backport"))]
#[inline(always)]
fn push_u64(buf: &mut Vec<u8>, mut v: u64) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut n = 0;
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        buf.push(tmp[n]);
    }
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline(always)]
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    packed_decimal::push_u64(buf, v);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u64::MAX] {
        bytes.truncate(1);
        push_u64(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline(always)]
fn push_cigar(buf: &mut Vec<u8>, cigar: &[CigarOp]) {
    for op in cigar {
        push_u64(buf, op.len as u64);
        buf.push(op.op);
    }
}

#[inline(always)]
fn push_seq_qual(buf: &mut Vec<u8>, seq: &[u8], qual: &[u8], is_rc: bool, omit_seq: bool) {
    if omit_seq {
        buf.extend_from_slice(b"*\t*");
        return;
    }
    const RC_LUT: [u8; 256] = {
        let mut t = [b'N'; 256];
        t[b'A' as usize] = b'T';
        t[b'a' as usize] = b'T';
        t[b'C' as usize] = b'G';
        t[b'c' as usize] = b'G';
        t[b'G' as usize] = b'C';
        t[b'g' as usize] = b'C';
        t[b'T' as usize] = b'A';
        t[b't' as usize] = b'A';
        t
    };
    if !is_rc {
        // Fast path: check if already uppercase ASCII (99.99% of FASTQ) and memcpy directly
        let mut all_upper = true;
        for &b in seq {
            if b >= b'a' {
                all_upper = false;
                break;
            }
        }
        if all_upper {
            buf.extend_from_slice(seq);
        } else {
            for &b in seq {
                buf.push(match b {
                    b'a' | b'A' => b'A',
                    b'c' | b'C' => b'C',
                    b'g' | b'G' => b'G',
                    b't' | b'T' => b'T',
                    _ => b'N',
                });
            }
        }
        buf.push(b'\t');
        buf.extend_from_slice(qual);
    } else {
        buf.reserve(seq.len() + qual.len() + 1);
        for &b in seq.iter().rev() {
            buf.push(RC_LUT[b as usize]);
        }
        buf.push(b'\t');
        for &q in qual.iter().rev() {
            buf.push(q);
        }
    }
}

pub fn write_sam_header<W: Write>(
    w: &mut W,
    idx: &Bt2Index,
    cfg: &AlignConfig,
) -> Result<(), String> {
    if cfg.no_head {
        return Ok(());
    }
    w.write_all(b"@HD\tVN:1.0\tSO:unsorted\n")
        .map_err(|e| format!("write error: {e}"))?;
    if !cfg.no_sq {
        let mut line = Vec::with_capacity(128);
        for r in &idx.refs {
            line.clear();
            line.extend_from_slice(b"@SQ\tSN:");
            line.extend_from_slice(r.name.as_bytes());
            line.extend_from_slice(b"\tLN:");
            push_u64(&mut line, r.len as u64);
            line.push(b'\n');
            w.write_all(&line).map_err(|e| format!("write error: {e}"))?;
        }
    }
    if let Some(ref rg_id) = cfg.rg_id {
        let mut line = Vec::with_capacity(128);
        line.extend_from_slice(b"@RG\tID:");
        line.extend_from_slice(rg_id.as_bytes());
        for tag in &cfg.rg_tags {
            line.push(b'\t');
            line.extend_from_slice(tag.as_bytes());
        }
        line.push(b'\n');
        w.write_all(&line).map_err(|e| format!("write error: {e}"))?;
    }
    let pg = format!(
        "@PG\tID:bowtie2\tPN:bowtie2\tVN:2.4.2\tCL:\"{}\"\n",
        cfg.cmdline
    );
    w.write_all(pg.as_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn format_aligned_record(
    buf: &mut Vec<u8>,
    idx: &Bt2Index,
    cfg: &AlignConfig,
    name: &[u8],
    seq: &[u8],
    qual: &[u8],
    aln: &Alignment,
    flag: u16,
    rnext: &[u8],
    pnext: usize,
    tlen: i64,
    yt: &[u8],
    omit_seq: bool,
) {
    buf.reserve(name.len() + seq.len() + qual.len() + 128);
    buf.extend_from_slice(name);
    buf.push(b'\t');
    push_u64(buf, flag as u64);
    buf.push(b'\t');
    buf.extend_from_slice(idx.refs[aln.ref_idx].name.as_bytes());
    buf.push(b'\t');
    push_u64(buf, (aln.ref_pos + 1) as u64);
    buf.push(b'\t');
    push_u64(buf, aln.mapq as u64);
    buf.push(b'\t');
    push_cigar(buf, aln.cigar.as_slice());
    buf.push(b'\t');
    buf.extend_from_slice(rnext);
    buf.push(b'\t');
    push_u64(buf, pnext as u64);
    buf.push(b'\t');
    push_i64(buf, tlen);
    buf.push(b'\t');
    push_seq_qual(buf, seq, qual, aln.is_rc, omit_seq);

    buf.extend_from_slice(b"\tAS:i:");
    push_i64(buf, aln.score as i64);
    if let Some(xs) = aln.second_score {
        buf.extend_from_slice(b"\tXS:i:");
        push_i64(buf, xs as i64);
    }
    buf.extend_from_slice(b"\tXN:i:");
    push_i64(buf, aln.xn as i64);
    buf.extend_from_slice(b"\tXM:i:");
    push_i64(buf, aln.xm as i64);
    buf.extend_from_slice(b"\tXO:i:");
    push_i64(buf, aln.xo as i64);
    buf.extend_from_slice(b"\tXG:i:");
    push_i64(buf, aln.xg as i64);
    buf.extend_from_slice(b"\tNM:i:");
    push_i64(buf, aln.nm as i64);
    buf.extend_from_slice(b"\tMD:Z:");
    buf.extend_from_slice(aln.md.as_bytes());
    buf.extend_from_slice(b"\tYT:Z:");
    buf.extend_from_slice(yt);
    if let Some(ref rg_id) = cfg.rg_id {
        buf.extend_from_slice(b"\tRG:Z:");
        buf.extend_from_slice(rg_id.as_bytes());
    }
    buf.push(b'\n');
}

#[allow(clippy::too_many_arguments)]
fn format_unaligned_record(
    buf: &mut Vec<u8>,
    cfg: &AlignConfig,
    name: &[u8],
    seq: &[u8],
    qual: &[u8],
    flag: u16,
    rname: &[u8],
    pos: usize,
    rnext: &[u8],
    pnext: usize,
    yt: &[u8],
) {
    buf.extend_from_slice(name);
    buf.push(b'\t');
    push_u64(buf, flag as u64);
    buf.push(b'\t');
    buf.extend_from_slice(rname);
    buf.push(b'\t');
    push_u64(buf, pos as u64);
    buf.extend_from_slice(b"\t0\t*\t");
    buf.extend_from_slice(rnext);
    buf.push(b'\t');
    push_u64(buf, pnext as u64);
    buf.extend_from_slice(b"\t0\t");
    push_seq_qual(buf, seq, qual, false, false);
    buf.extend_from_slice(b"\tYT:Z:");
    buf.extend_from_slice(yt);
    if let Some(ref rg_id) = cfg.rg_id {
        buf.extend_from_slice(b"\tRG:Z:");
        buf.extend_from_slice(rg_id.as_bytes());
    }
    buf.push(b'\n');
}

#[allow(clippy::too_many_arguments)]
pub fn format_se_sam(
    buf: &mut Vec<u8>,
    idx: &Bt2Index,
    cfg: &AlignConfig,
    name: &[u8],
    seq: &[u8],
    qual: &[u8],
    res: &SeResult,
    stats: &mut AlignStats,
) {
    stats.total_reads += 1;
    match &res.best {
        None => {
            stats.se_0 += 1;
            if !cfg.no_unal {
                format_unaligned_record(buf, cfg, name, seq, qual, 4, b"*", 0, b"*", 0, b"UU");
            }
        }
        Some(aln) => {
            if res.aligned_multi {
                stats.se_gt1 += 1;
            } else {
                stats.se_1 += 1;
            }
            let flag = if aln.is_rc { 16u16 } else { 0u16 };
            format_aligned_record(buf, idx, cfg, name, seq, qual, aln, flag, b"*", 0, 0, b"UU", false);
            for sec in &res.extras {
                let sflag = 256u16 | if sec.is_rc { 16u16 } else { 0u16 };
                format_aligned_record(
                    buf,
                    idx,
                    cfg,
                    name,
                    seq,
                    qual,
                    sec,
                    sflag,
                    b"*",
                    0,
                    0,
                    b"UU",
                    cfg.omit_sec_seq,
                );
            }
        }
    }
}

fn compute_tlen(a1: &Alignment, a2: &Alignment) -> (i64, i64) {
    if a1.ref_idx != a2.ref_idx {
        return (0, 0);
    }
    let s1 = a1.ref_pos as i64;
    let e1 = (a1.ref_pos + a1.ref_consumed) as i64;
    let s2 = a2.ref_pos as i64;
    let e2 = (a2.ref_pos + a2.ref_consumed) as i64;
    let span = e1.max(e2) - s1.min(s2);
    if s1 <= s2 {
        (span, -span)
    } else {
        (-span, span)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn format_pe_sam(
    buf: &mut Vec<u8>,
    idx: &Bt2Index,
    cfg: &AlignConfig,
    name1: &[u8],
    seq1: &[u8],
    qual1: &[u8],
    name2: &[u8],
    seq2: &[u8],
    qual2: &[u8],
    res: &PeResult,
    stats: &mut AlignStats,
) {
    stats.total_reads += 1;
    stats.is_paired = true;

    if let Some((ref a1, ref a2)) = res.conc {
        if res.conc_multi {
            stats.pe_conc_gt1 += 1;
        } else {
            stats.pe_conc_1 += 1;
        }
        let (t1, t2) = compute_tlen(a1, a2);
        let f1 = 0x1 | 0x2 | 0x40 | if a1.is_rc { 0x10 } else { 0 } | if a2.is_rc { 0x20 } else { 0 };
        let f2 = 0x1 | 0x2 | 0x80 | if a2.is_rc { 0x10 } else { 0 } | if a1.is_rc { 0x20 } else { 0 };
        let rn1: &[u8] = if a1.ref_idx == a2.ref_idx { b"=" } else { idx.refs[a2.ref_idx].name.as_bytes() };
        let rn2: &[u8] = if a1.ref_idx == a2.ref_idx { b"=" } else { idx.refs[a1.ref_idx].name.as_bytes() };
        format_aligned_record(buf, idx, cfg, name1, seq1, qual1, a1, f1, rn1, a2.ref_pos + 1, t1, b"CP", false);
        format_aligned_record(buf, idx, cfg, name2, seq2, qual2, a2, f2, rn2, a1.ref_pos + 1, t2, b"CP", false);
        return;
    }

    stats.pe_conc_0 += 1;

    if let Some((ref a1, ref a2)) = res.disc {
        stats.pe_disc_1 += 1;
        let (t1, t2) = compute_tlen(a1, a2);
        let f1 = 0x1 | 0x40 | if a1.is_rc { 0x10 } else { 0 } | if a2.is_rc { 0x20 } else { 0 };
        let f2 = 0x1 | 0x80 | if a2.is_rc { 0x10 } else { 0 } | if a1.is_rc { 0x20 } else { 0 };
        let rn1: &[u8] = if a1.ref_idx == a2.ref_idx { b"=" } else { idx.refs[a2.ref_idx].name.as_bytes() };
        let rn2: &[u8] = if a1.ref_idx == a2.ref_idx { b"=" } else { idx.refs[a1.ref_idx].name.as_bytes() };
        format_aligned_record(buf, idx, cfg, name1, seq1, qual1, a1, f1, rn1, a2.ref_pos + 1, t1, b"DP", false);
        format_aligned_record(buf, idx, cfg, name2, seq2, qual2, a2, f2, rn2, a1.ref_pos + 1, t2, b"DP", false);
        return;
    }

    match (&res.unp1, &res.unp2) {
        (Some(a1), None) => {
            if res.unp1_multi { stats.pe_unp_gt1 += 1; } else { stats.pe_unp_1 += 1; }
            stats.pe_unp_0 += 1;
            let f1 = 0x1 | 0x8 | 0x40 | if a1.is_rc { 0x10 } else { 0 };
            let f2 = 0x1 | 0x4 | 0x80 | if a1.is_rc { 0x20 } else { 0 };
            let rname1 = idx.refs[a1.ref_idx].name.as_bytes();
            format_aligned_record(buf, idx, cfg, name1, seq1, qual1, a1, f1, b"=", a1.ref_pos + 1, 0, b"UP", false);
            if !cfg.no_unal {
                format_unaligned_record(buf, cfg, name2, seq2, qual2, f2, rname1, a1.ref_pos + 1, b"=", a1.ref_pos + 1, b"UP");
            }
        }
        (None, Some(a2)) => {
            stats.pe_unp_0 += 1;
            if res.unp2_multi { stats.pe_unp_gt1 += 1; } else { stats.pe_unp_1 += 1; }
            let f1 = 0x1 | 0x4 | 0x40 | if a2.is_rc { 0x20 } else { 0 };
            let f2 = 0x1 | 0x8 | 0x80 | if a2.is_rc { 0x10 } else { 0 };
            let rname2 = idx.refs[a2.ref_idx].name.as_bytes();
            if !cfg.no_unal {
                format_unaligned_record(buf, cfg, name1, seq1, qual1, f1, rname2, a2.ref_pos + 1, b"=", a2.ref_pos + 1, b"UP");
            }
            format_aligned_record(buf, idx, cfg, name2, seq2, qual2, a2, f2, b"=", a2.ref_pos + 1, 0, b"UP", false);
        }
        (None, None) => {
            stats.pe_unp_0 += 2;
            if !cfg.no_unal {
                format_unaligned_record(buf, cfg, name1, seq1, qual1, 0x1 | 0x4 | 0x8 | 0x40, b"*", 0, b"*", 0, b"UP");
                format_unaligned_record(buf, cfg, name2, seq2, qual2, 0x1 | 0x4 | 0x8 | 0x80, b"*", 0, b"*", 0, b"UP");
            }
        }
        (Some(a1), Some(a2)) => {
            if res.unp1_multi { stats.pe_unp_gt1 += 1; } else { stats.pe_unp_1 += 1; }
            if res.unp2_multi { stats.pe_unp_gt1 += 1; } else { stats.pe_unp_1 += 1; }
            let f1 = 0x1 | 0x40 | if a1.is_rc { 0x10 } else { 0 } | if a2.is_rc { 0x20 } else { 0 };
            let f2 = 0x1 | 0x80 | if a2.is_rc { 0x10 } else { 0 } | if a1.is_rc { 0x20 } else { 0 };
            let rn1: &[u8] = if a1.ref_idx == a2.ref_idx { b"=" } else { idx.refs[a2.ref_idx].name.as_bytes() };
            let rn2: &[u8] = if a1.ref_idx == a2.ref_idx { b"=" } else { idx.refs[a1.ref_idx].name.as_bytes() };
            format_aligned_record(buf, idx, cfg, name1, seq1, qual1, a1, f1, rn1, a2.ref_pos + 1, 0, b"UP", false);
            format_aligned_record(buf, idx, cfg, name2, seq2, qual2, a2, f2, rn2, a1.ref_pos + 1, 0, b"UP", false);
        }
    }
}

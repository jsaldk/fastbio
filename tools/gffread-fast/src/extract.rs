//! Transcript filtering, spliced exon/CDS extraction, codon translation,
//! optional CUDA offload, and GFF3/GTF/BED formatting matching Cufflinks v2.2.1.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::thread;

use crate::cli::GffreadArgs;
use crate::fasta::GenomeStore;
use crate::gff::{parse_gff, GffOptions, Segment, Strand, Transcript};
use crate::gpu::{CudaBackend, GffCudaCds, GffCudaSeg};
use crate::mmap::MappedBytes;
use crate::simd;

const FASTA_WRAP: usize = 70;
const IO_BUF_CAP: usize = 1 << 20;

#[cfg(not(feature = "blood-backport"))]
#[inline]
fn push_u32(buf: &mut Vec<u8>, mut v: u32) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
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
#[inline]
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    packed_decimal::push_u64(buf, v as u64);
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

#[inline]
fn push_fasta_wrapped(buf: &mut Vec<u8>, seq: &[u8], width: usize) {
    let n_lines = (seq.len() + width - 1) / width;
    buf.reserve(seq.len() + n_lines);
    let mut i = 0usize;
    while i < seq.len() {
        let end = (i + width).min(seq.len());
        buf.extend_from_slice(&seq[i..end]);
        buf.push(b'\n');
        i = end;
    }
}

pub fn write_fasta_wrapped(out: &mut impl Write, seq: &[u8], width: usize) -> io::Result<()> {
    let mut i = 0usize;
    while i < seq.len() {
        let end = (i + width).min(seq.len());
        out.write_all(&seq[i..end])?;
        out.write_all(b"\n")?;
        i = end;
    }
    Ok(())
}

fn load_chr_map(path: &Path) -> io::Result<HashMap<String, String>> {
    let text = std::fs::read_to_string(path)?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        if let (Some(a), Some(b)) = (it.next(), it.next()) {
            map.insert(a.to_string(), b.to_string());
        }
    }
    Ok(map)
}

fn load_seq_info(path: &Path) -> io::Result<HashMap<String, (u64, String)>> {
    let text = std::fs::read_to_string(path)?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.splitn(3, '\t');
        if let (Some(name), Some(len_s)) = (it.next(), it.next()) {
            let len = len_s.parse::<u64>().unwrap_or(0);
            let desc = it.next().unwrap_or("").to_string();
            map.insert(name.to_string(), (len, desc));
        }
    }
    Ok(map)
}

fn is_canonical_splice(genome: &[u8], intron_start_1: u32, intron_end_1: u32, strand: Strand) -> bool {
    if intron_start_1 == 0 || intron_end_1 <= intron_start_1 + 1 {
        return true;
    }
    let s = (intron_start_1 - 1) as usize;
    let e = (intron_end_1 - 1) as usize;
    if e + 1 > genome.len() || s + 2 > genome.len() {
        return true;
    }
    let d0 = genome[s].to_ascii_uppercase();
    let d1 = genome[s + 1].to_ascii_uppercase();
    let a0 = genome[e - 1].to_ascii_uppercase();
    let a1 = genome[e].to_ascii_uppercase();
    if strand == Strand::Minus {
        matches!(
            (a1, a0, d1, d0),
            (b'C', b'A', b'C', b'T')
                | (b'C', b'A', b'G', b'C')
                | (b'T', b'A', b'G', b'T')
        )
    } else {
        matches!(
            (d0, d1, a0, a1),
            (b'G', b'T', b'A', b'G')
                | (b'G', b'C', b'A', b'G')
                | (b'A', b'T', b'A', b'C')
        )
    }
}

fn extract_segments_cpu(
    genome: &[u8],
    segs: &[Segment],
    strand: Strand,
    out: &mut Vec<u8>,
    simd_level: i32,
) {
    out.clear();
    let total: usize = segs.iter().map(|s| s.len() as usize).sum();
    out.reserve(total);
    if strand == Strand::Minus {
        for seg in segs.iter().rev() {
            let s = seg.start.saturating_sub(1) as usize;
            let e = (seg.end as usize).min(genome.len());
            if s >= e {
                continue;
            }
            let start_off = out.len();
            out.resize(start_off + (e - s), 0);
            simd::dna_revcomp_copy(&genome[s..e], &mut out[start_off..], simd_level);
        }
    } else {
        for seg in segs.iter() {
            let s = seg.start.saturating_sub(1) as usize;
            let e = (seg.end as usize).min(genome.len());
            if s >= e {
                continue;
            }
            let start_off = out.len();
            out.resize(start_off + (e - s), 0);
            simd::dna_upper_copy(&genome[s..e], &mut out[start_off..], simd_level);
        }
    }
}

#[inline]
fn cds_phase_trim(tx: &Transcript, dna: &[u8]) -> usize {
    if tx.cds.is_empty() {
        return 0;
    }
    let first_seg = if tx.strand == Strand::Minus {
        &tx.cds[tx.cds.len() - 1]
    } else {
        &tx.cds[0]
    };
    let p = if first_seg.phase == 255 { 0 } else { first_seg.phase as usize };
    p.min(dna.len())
}

fn projected_cds_coords(tx: &Transcript) -> Option<(u32, u32)> {
    if tx.cds.is_empty() {
        return None;
    }
    let total_exon = tx.exon_len();
    let cds_start_g = tx.cds[0].start;
    let cds_end_g = tx.cds[tx.cds.len() - 1].end;
    let mut spliced_pos = 0u32;
    let mut c_lo = None;
    let mut c_hi = None;
    for e in &tx.exons {
        let ov_s = e.start.max(cds_start_g);
        let ov_e = e.end.min(cds_end_g);
        if ov_s <= ov_e {
            let p1 = spliced_pos + (ov_s - e.start) + 1;
            let p2 = spliced_pos + (ov_e - e.start) + 1;
            c_lo = Some(c_lo.map_or(p1, |v: u32| v.min(p1)));
            c_hi = Some(c_hi.map_or(p2, |v: u32| v.max(p2)));
        }
        spliced_pos += e.len();
    }
    let (lo, hi) = (c_lo?, c_hi?);
    if tx.strand == Strand::Minus {
        Some((total_exon - hi + 1, total_exon - lo + 1))
    } else {
        Some((lo, hi))
    }
}

fn push_exon_coords(buf: &mut Vec<u8>, tx: &Transcript) {
    buf.extend_from_slice(b" segs:");
    let mut pos = 1u32;
    if tx.strand == Strand::Minus {
        for (i, e) in tx.exons.iter().rev().enumerate() {
            if i > 0 {
                buf.push(b',');
            }
            let len = e.len();
            push_u32(buf, pos);
            buf.push(b'-');
            push_u32(buf, pos + len - 1);
            pos += len;
        }
    } else {
        for (i, e) in tx.exons.iter().enumerate() {
            if i > 0 {
                buf.push(b',');
            }
            let len = e.len();
            push_u32(buf, pos);
            buf.push(b'-');
            push_u32(buf, pos + len - 1);
            pos += len;
        }
    }
}

#[inline]
fn format_w_record(buf: &mut Vec<u8>, tx: &Transcript, seq: &[u8], write_exon_coords: bool) {
    buf.push(b'>');
    buf.extend_from_slice(tx.id.as_bytes());
    if let Some(g) = tx.display_gene() {
        buf.extend_from_slice(b" gene=");
        buf.extend_from_slice(g.as_bytes());
    }
    if let Some((cs, ce)) = projected_cds_coords(tx) {
        buf.extend_from_slice(b" CDS=");
        push_u32(buf, cs);
        buf.push(b'-');
        push_u32(buf, ce);
    }
    if write_exon_coords {
        push_exon_coords(buf, tx);
    }
    buf.push(b'\n');
    push_fasta_wrapped(buf, seq, FASTA_WRAP);
}

#[inline]
fn format_x_record(buf: &mut Vec<u8>, tx: &Transcript, seq: &[u8], write_exon_coords: bool) {
    buf.push(b'>');
    buf.extend_from_slice(tx.id.as_bytes());
    if let Some(g) = tx.display_gene() {
        buf.extend_from_slice(b" gene=");
        buf.extend_from_slice(g.as_bytes());
    }
    if write_exon_coords {
        push_exon_coords(buf, tx);
    }
    buf.push(b'\n');
    push_fasta_wrapped(buf, seq, FASTA_WRAP);
}

#[inline]
fn format_y_record(buf: &mut Vec<u8>, tx: &Transcript, seq: &[u8]) {
    buf.push(b'>');
    buf.extend_from_slice(tx.id.as_bytes());
    if let Some(g) = tx.display_gene() {
        buf.extend_from_slice(b" gene=");
        buf.extend_from_slice(g.as_bytes());
    }
    buf.push(b'\n');
    push_fasta_wrapped(buf, seq, FASTA_WRAP);
}

#[inline]
fn has_internal_stop(prot: &[u8], simd_level: i32) -> bool {
    if prot.len() <= 1 {
        return false;
    }
    simd::find_stop(&prot[..prot.len() - 1], simd_level).is_some()
}

fn intron_chain_eq(a: &Transcript, b: &Transcript) -> bool {
    if a.seqid != b.seqid || a.strand != b.strand || a.exons.len() != b.exons.len() {
        return false;
    }
    if a.exons.len() <= 1 {
        return a.start == b.start && a.end == b.end;
    }
    for i in 0..a.exons.len() - 1 {
        if a.exons[i].end != b.exons[i].end || a.exons[i + 1].start != b.exons[i + 1].start {
            return false;
        }
    }
    true
}

fn merge_duplicates(
    txs: Vec<Transcript>,
    collapse_contained: bool,
    ignore_contain: bool,
    dup_out: Option<&Path>,
) -> io::Result<Vec<Transcript>> {
    let mut kept: Vec<Transcript> = Vec::with_capacity(txs.len());
    let mut dup_lines: Vec<String> = Vec::new();
    let mut active_by_chr: HashMap<String, Vec<usize>> = HashMap::new();

    for tx in txs {
        let mut merged_into = None;
        if let Some(cands) = active_by_chr.get(&tx.seqid) {
            for &ki in cands.iter().rev() {
                let k = &kept[ki];
                if k.end < tx.start {
                    break;
                }
                if k.strand != tx.strand {
                    continue;
                }
                let k_contained = tx.start >= k.start && tx.end <= k.end;
                let tx_contains_k = k.start >= tx.start && k.end <= tx.end;
                if intron_chain_eq(k, &tx) {
                    if ignore_contain || k_contained || tx_contains_k {
                        merged_into = Some(ki);
                        break;
                    }
                } else if ignore_contain && k.exons.len() == 1 && tx.exons.len() == 1 {
                    let ov = k.end.min(tx.end).saturating_sub(k.start.max(tx.start)) + 1;
                    let min_l = k.exon_len().min(tx.exon_len()).max(1);
                    if ov * 100 >= min_l * 80 {
                        merged_into = Some(ki);
                        break;
                    }
                } else if collapse_contained && k_contained && tx.exons.len() <= k.exons.len() {
                    merged_into = Some(ki);
                    break;
                }
            }
        }
        if let Some(ki) = merged_into {
            if dup_out.is_some() {
                dup_lines.push(format!("{}\t{}\t{}\n", kept[ki].id, tx.id, tx.seqid));
            }
        } else {
            let idx = kept.len();
            active_by_chr.entry(tx.seqid.clone()).or_default().push(idx);
            kept.push(tx);
        }
    }

    if let Some(p) = dup_out {
        let mut w = BufWriter::new(File::create(p)?);
        for l in dup_lines {
            w.write_all(l.as_bytes())?;
        }
    }
    Ok(kept)
}

fn write_gff3(
    w: &mut impl Write,
    txs: &[Transcript],
    non_tx: &[String],
    cmdline: &str,
    keep_attrs: bool,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(b"# ");
    buf.extend_from_slice(cmdline.as_bytes());
    buf.push(b'\n');
    if !txs.is_empty() || !non_tx.is_empty() {
        buf.extend_from_slice(b"##gff-version 3\n");
    }
    for tx in txs {
        let ch = tx.strand.as_char() as u8;
        buf.extend_from_slice(tx.seqid.as_bytes());
        buf.push(b'\t');
        buf.extend_from_slice(tx.source.as_bytes());
        buf.push(b'\t');
        buf.extend_from_slice(tx.ftype.as_bytes());
        buf.push(b'\t');
        push_u32(&mut buf, tx.start);
        buf.push(b'\t');
        push_u32(&mut buf, tx.end);
        buf.push(b'\t');
        buf.extend_from_slice(tx.score.as_bytes());
        buf.push(b'\t');
        buf.push(ch);
        buf.extend_from_slice(b"\t.\tID=");
        buf.extend_from_slice(tx.id.as_bytes());
        if let Some(ref gid) = tx.gene_id {
            buf.extend_from_slice(b";geneID=");
            buf.extend_from_slice(gid.as_bytes());
        }
        if let Some(ref gn) = tx.gene_name {
            buf.extend_from_slice(b";gene_name=");
            buf.extend_from_slice(gn.as_bytes());
        }
        if keep_attrs {
            for (k, v) in &tx.attrs {
                if !matches!(k.as_str(), "ID" | "Parent" | "geneID" | "gene_name" | "gene_id" | "transcript_id") {
                    buf.push(b';');
                    buf.extend_from_slice(k.as_bytes());
                    buf.push(b'=');
                    buf.extend_from_slice(v.as_bytes());
                }
            }
        }
        buf.push(b'\n');
        for e in &tx.exons {
            buf.extend_from_slice(tx.seqid.as_bytes());
            buf.push(b'\t');
            buf.extend_from_slice(tx.source.as_bytes());
            buf.extend_from_slice(b"\texon\t");
            push_u32(&mut buf, e.start);
            buf.push(b'\t');
            push_u32(&mut buf, e.end);
            buf.extend_from_slice(b"\t.\t");
            buf.push(ch);
            buf.extend_from_slice(b"\t.\tParent=");
            buf.extend_from_slice(tx.id.as_bytes());
            buf.push(b'\n');
        }
        for c in &tx.cds {
            let ph = if c.phase == 255 { b'.' } else { b'0' + c.phase };
            buf.extend_from_slice(tx.seqid.as_bytes());
            buf.push(b'\t');
            buf.extend_from_slice(tx.source.as_bytes());
            buf.extend_from_slice(b"\tCDS\t");
            push_u32(&mut buf, c.start);
            buf.push(b'\t');
            push_u32(&mut buf, c.end);
            buf.extend_from_slice(b"\t.\t");
            buf.push(ch);
            buf.push(b'\t');
            buf.push(ph);
            buf.extend_from_slice(b"\tParent=");
            buf.extend_from_slice(tx.id.as_bytes());
            buf.push(b'\n');
        }
        if buf.len() >= 64 * 1024 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    for l in non_tx {
        buf.extend_from_slice(l.as_bytes());
        buf.push(b'\n');
        if buf.len() >= 64 * 1024 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_gtf(w: &mut impl Write, txs: &[Transcript], keep_attrs: bool) -> io::Result<()> {
    let mut buf = Vec::with_capacity(64 * 1024);
    for tx in txs {
        let gid = tx.gene_id.as_deref().unwrap_or(&tx.id);
        let ch = tx.strand.as_char() as u8;
        for e in &tx.exons {
            buf.extend_from_slice(tx.seqid.as_bytes());
            buf.push(b'\t');
            buf.extend_from_slice(tx.source.as_bytes());
            buf.extend_from_slice(b"\texon\t");
            push_u32(&mut buf, e.start);
            buf.push(b'\t');
            push_u32(&mut buf, e.end);
            buf.extend_from_slice(b"\t.\t");
            buf.push(ch);
            buf.extend_from_slice(b"\t.\ttranscript_id \"");
            buf.extend_from_slice(tx.id.as_bytes());
            buf.extend_from_slice(b"\"; gene_id \"");
            buf.extend_from_slice(gid.as_bytes());
            buf.extend_from_slice(b"\";");
            if let Some(ref gn) = tx.gene_name {
                buf.extend_from_slice(b" gene_name \"");
                buf.extend_from_slice(gn.as_bytes());
                buf.extend_from_slice(b"\";");
            }
            if keep_attrs {
                for (k, v) in &tx.attrs {
                    if !matches!(k.as_str(), "transcript_id" | "gene_id" | "gene_name" | "ID" | "Parent") {
                        buf.push(b' ');
                        buf.extend_from_slice(k.as_bytes());
                        buf.extend_from_slice(b" \"");
                        buf.extend_from_slice(v.as_bytes());
                        buf.extend_from_slice(b"\";");
                    }
                }
            }
            buf.push(b'\n');
        }
        for c in &tx.cds {
            let ph = if c.phase == 255 { b'.' } else { b'0' + c.phase };
            buf.extend_from_slice(tx.seqid.as_bytes());
            buf.push(b'\t');
            buf.extend_from_slice(tx.source.as_bytes());
            buf.extend_from_slice(b"\tCDS\t");
            push_u32(&mut buf, c.start);
            buf.push(b'\t');
            push_u32(&mut buf, c.end);
            buf.extend_from_slice(b"\t.\t");
            buf.push(ch);
            buf.push(b'\t');
            buf.push(ph);
            buf.extend_from_slice(b"\ttranscript_id \"");
            buf.extend_from_slice(tx.id.as_bytes());
            buf.extend_from_slice(b"\"; gene_id \"");
            buf.extend_from_slice(gid.as_bytes());
            buf.extend_from_slice(b"\";");
            if let Some(ref gn) = tx.gene_name {
                buf.extend_from_slice(b" gene_name \"");
                buf.extend_from_slice(gn.as_bytes());
                buf.extend_from_slice(b"\";");
            }
            buf.push(b'\n');
        }
        if buf.len() >= 64 * 1024 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_bed12(w: &mut impl Write, txs: &[Transcript]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(64 * 1024);
    for tx in txs {
        let start0 = tx.start.saturating_sub(1);
        let end0 = tx.end;
        let thick_s = tx.cds.first().map(|c| c.start.saturating_sub(1)).unwrap_or(start0);
        let thick_e = tx.cds.last().map(|c| c.end).unwrap_or(start0);
        buf.extend_from_slice(tx.seqid.as_bytes());
        buf.push(b'\t');
        push_u32(&mut buf, start0);
        buf.push(b'\t');
        push_u32(&mut buf, end0);
        buf.push(b'\t');
        buf.extend_from_slice(tx.id.as_bytes());
        buf.extend_from_slice(b"\t0\t");
        buf.push(tx.strand.as_char() as u8);
        buf.push(b'\t');
        push_u32(&mut buf, thick_s);
        buf.push(b'\t');
        push_u32(&mut buf, thick_e);
        buf.extend_from_slice(b"\t0,0,0\t");
        push_u32(&mut buf, tx.exons.len() as u32);
        buf.push(b'\t');
        for (i, e) in tx.exons.iter().enumerate() {
            if i > 0 {
                buf.push(b',');
            }
            push_u32(&mut buf, e.len());
        }
        buf.push(b'\t');
        for (i, e) in tx.exons.iter().enumerate() {
            if i > 0 {
                buf.push(b',');
            }
            push_u32(&mut buf, e.start.saturating_sub(1).saturating_sub(start0));
        }
        buf.push(b'\n');
        if buf.len() >= 64 * 1024 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

fn extract_all_gpu(
    backend: &CudaBackend,
    device_id: i32,
    genome: &mut GenomeStore,
    txs: &[Transcript],
    need_w: bool,
    need_x: bool,
    need_y: bool,
) -> Result<Option<(Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<u8>)>, String> {
    if txs.is_empty() || !(need_w || need_x || need_y) {
        return Ok(None);
    }
    genome.ensure_flat();
    let mut segs: Vec<GffCudaSeg> = Vec::new();
    let mut tx_exon_ranges: Vec<(usize, usize)> = Vec::with_capacity(txs.len());
    let mut tx_cds_ranges: Vec<(usize, usize)> = Vec::with_capacity(txs.len());
    let mut cds_descs: Vec<GffCudaCds> = Vec::new();
    let mut cds_tx_map: Vec<usize> = Vec::new();
    let mut dna_cursor = 0u64;
    let mut prot_cursor = 0u64;

    for (ti, tx) in txs.iter().enumerate() {
        let Some(cid) = genome.get_id(&tx.seqid) else {
            tx_exon_ranges.push((0, 0));
            tx_cds_ranges.push((0, 0));
            continue;
        };
        let chr_base = genome.flat_offsets[cid];
        let chr_len = genome.seqs[cid].len() as u32;
        let is_rev = if tx.strand == Strand::Minus { 1u32 } else { 0u32 };

        if need_w {
            let start_off = dna_cursor as usize;
            let iter: Box<dyn Iterator<Item = &Segment>> = if is_rev != 0 {
                Box::new(tx.exons.iter().rev())
            } else {
                Box::new(tx.exons.iter())
            };
            for seg in iter {
                let s0 = seg.start.saturating_sub(1).min(chr_len);
                let e0 = seg.end.min(chr_len);
                if e0 > s0 {
                    let slen = e0 - s0;
                    segs.push(GffCudaSeg {
                        genome_off: chr_base + s0 as u64,
                        dst_off: dna_cursor,
                        seg_len: slen,
                        is_rev,
                    });
                    dna_cursor += slen as u64;
                }
            }
            tx_exon_ranges.push((start_off, dna_cursor as usize - start_off));
        } else {
            tx_exon_ranges.push((0, 0));
        }

        if (need_x || need_y) && !tx.cds.is_empty() {
            let start_off = dna_cursor as usize;
            let iter: Box<dyn Iterator<Item = &Segment>> = if is_rev != 0 {
                Box::new(tx.cds.iter().rev())
            } else {
                Box::new(tx.cds.iter())
            };
            for seg in iter {
                let s0 = seg.start.saturating_sub(1).min(chr_len);
                let e0 = seg.end.min(chr_len);
                if e0 > s0 {
                    let slen = e0 - s0;
                    segs.push(GffCudaSeg {
                        genome_off: chr_base + s0 as u64,
                        dst_off: dna_cursor,
                        seg_len: slen,
                        is_rev,
                    });
                    dna_cursor += slen as u64;
                }
            }
            let clen = dna_cursor as usize - start_off;
            tx_cds_ranges.push((start_off, clen));
            if need_y {
                let first_seg = if tx.strand == Strand::Minus {
                    &tx.cds[tx.cds.len() - 1]
                } else {
                    &tx.cds[0]
                };
                let phase = if first_seg.phase == 255 { 0 } else { first_seg.phase as usize };
                let phase = phase.min(clen);
                let p_off = (start_off + phase) as u64;
                let n_codons = (clen - phase) / 3;
                cds_descs.push(GffCudaCds {
                    dna_off: p_off,
                    prot_off: prot_cursor,
                    n_codons: n_codons as u32,
                    pad: 0,
                });
                cds_tx_map.push(ti);
                prot_cursor += n_codons as u64;
            }
        } else {
            tx_cds_ranges.push((0, 0));
        }
    }

    if segs.is_empty() || dna_cursor == 0 {
        return Ok(None);
    }

    let mut dna_out = vec![0u8; dna_cursor as usize];
    let mut prot_out = vec![0u8; prot_cursor as usize];
    let mut flags_out = vec![0u8; cds_descs.len()];

    backend.extract_and_translate(
        device_id,
        &genome.flat_buf,
        &segs,
        &mut dna_out,
        &cds_descs,
        &mut prot_out,
        if cds_descs.is_empty() { None } else { Some(&mut flags_out) },
    )?;

    let mut exon_seqs = vec![Vec::new(); txs.len()];
    let mut cds_seqs = vec![Vec::new(); txs.len()];
    let mut prot_seqs = vec![Vec::new(); txs.len()];
    let mut tx_flags = vec![0u8; txs.len()];

    for ti in 0..txs.len() {
        let (eo, el) = tx_exon_ranges[ti];
        if el > 0 {
            exon_seqs[ti] = dna_out[eo..eo + el].to_vec();
        }
        let (co, cl) = tx_cds_ranges[ti];
        if cl > 0 {
            cds_seqs[ti] = dna_out[co..co + cl].to_vec();
        }
    }
    for (ci, &ti) in cds_tx_map.iter().enumerate() {
        let d = cds_descs[ci];
        let po = d.prot_off as usize;
        let pl = d.n_codons as usize;
        prot_seqs[ti] = prot_out[po..po + pl].to_vec();
        tx_flags[ti] = flags_out[ci];
    }

    Ok(Some((exon_seqs, cds_seqs, prot_seqs, tx_flags)))
}

struct ChunkFormatted {
    w_buf: Vec<u8>,
    x_buf: Vec<u8>,
    y_buf: Vec<u8>,
    keeps: Vec<bool>,
}

pub fn run_gffread(args: &GffreadArgs, raw_cmdline: &str) -> Result<(), String> {
    let input_bytes = if args.input == "-" {
        use std::io::Read;
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf).map_err(|e| format!("stdin read failed: {e}"))?;
        MappedBytes::from_vec(buf)
    } else {
        MappedBytes::open_auto_gz(&args.input)
            .map_err(|e| format!("failed to open input '{}': {e}", args.input))?
    };

    let chr_map = if let Some(ref p) = args.chr_replace {
        Some(load_chr_map(p).map_err(|e| format!("failed to load -m file: {e}"))?)
    } else {
        None
    };
    let seq_desc = if let Some(ref p) = args.seq_info {
        Some(load_seq_info(p).map_err(|e| format!("failed to load -s file: {e}"))?)
    } else {
        None
    };

    let simd_level = args.simd.resolve();
    let opts = GffOptions {
        decode_url: args.decode_url,
        keep_full_attrs: args.full_attrs || args.ensembl_gtf_to_gff3,
        track_override: args.trackname.clone(),
        chr_map,
        warn_dups: args.warn_dups,
        simd_level,
        keep_non_transcript: args.non_transcript,
        first_exon_attrs_only: args.first_exon_attrs,
        seq_desc,
        merge_close_exons: args.merge_close_exons,
        force_exons: args.force_exons,
    };

    let ds = parse_gff(input_bytes.as_slice(), &opts)
        .map_err(|e| format!("failed to parse GFF/GTF: {e}"))?;
    let seq_names = ds.seq_names;

    // Fast structural filtering before genome loading
    let mut txs: Vec<Transcript> = ds
        .transcripts
        .into_iter()
        .filter(|tx| {
            if args.no_pseudo && tx.is_pseudo {
                return false;
            }
            if args.discard_single_exon && tx.exons.len() < 2 {
                return false;
            }
            if args.coding_only && tx.cds.is_empty() {
                return false;
            }
            if let Some(max_i) = args.max_intron {
                for w in tx.exons.windows(2) {
                    let intron = w[1].start.saturating_sub(w[0].end + 1);
                    if intron > max_i {
                        return false;
                    }
                }
            }
            if let Some(ref rg) = args.range {
                if let Some(ref c) = rg.chr {
                    if &tx.seqid != c {
                        return false;
                    }
                }
                if let Some(st) = rg.strand {
                    if tx.strand != st {
                        return false;
                    }
                }
                if args.range_contained {
                    if tx.start < rg.start || tx.end > rg.end {
                        return false;
                    }
                } else if tx.end < rg.start || tx.start > rg.end {
                    return false;
                }
            }
            true
        })
        .collect();

    if args.sort_alpha {
        txs.sort_by(|a, b| a.seqid.cmp(&b.seqid).then_with(|| a.start.cmp(&b.start)).then_with(|| a.id.cmp(&b.id)));
    } else if let Some(ref order_file) = args.sort_by {
        let content = std::fs::read_to_string(order_file)
            .map_err(|e| format!("failed to read --sort-by file: {e}"))?;
        let mut ord: HashMap<String, usize> = HashMap::new();
        for (i, l) in content.lines().enumerate() {
            if let Some(tok) = l.split_whitespace().next() {
                ord.insert(tok.to_string(), i);
            }
        }
        txs.sort_by(|a, b| {
            let oa = ord.get(&a.seqid).copied().unwrap_or(usize::MAX);
            let ob = ord.get(&b.seqid).copied().unwrap_or(usize::MAX);
            oa.cmp(&ob).then_with(|| a.start.cmp(&b.start)).then_with(|| a.id.cmp(&b.id))
        });
    }

    if args.merge || args.cluster_only {
        let collapse_k = args.merge && args.collapse_contained;
        let q_mode = args.merge && args.no_contain_restriction;
        if args.merge {
            txs = merge_duplicates(txs, collapse_k, q_mode, args.dupinfo.as_deref())
                .map_err(|e| format!("merge failed: {e}"))?;
        }
    }

    let need_w = args.out_exons_fa.is_some();
    let need_x = args.out_cds_fa.is_some();
    let need_y = args.out_prot_fa.is_some();
    let need_seq_filter = args.discard_inframe_stop || args.complete_cds || args.canonical_splice;
    let need_genome = need_w || need_x || need_y || need_seq_filter;

    let mut genome = if need_genome {
        let gpath = args.genome.as_ref().ok_or_else(|| {
            "genome FASTA (-g) is required for -w/-x/-y/-V/-J/-N".to_string()
        })?;
        Some(GenomeStore::load(gpath).map_err(|e| format!("failed to load genome '{}': {e}", gpath.display()))?)
    } else {
        None
    };

    let mut w_writer = match args.out_exons_fa {
        Some(ref p) => Some(BufWriter::with_capacity(
            IO_BUF_CAP,
            File::create(p).map_err(|e| format!("create {}: {e}", p.display()))?,
        )),
        None => None,
    };
    let mut x_writer = match args.out_cds_fa {
        Some(ref p) => Some(BufWriter::with_capacity(
            IO_BUF_CAP,
            File::create(p).map_err(|e| format!("create {}: {e}", p.display()))?,
        )),
        None => None,
    };
    let mut y_writer = match args.out_prot_fa {
        Some(ref p) => Some(BufWriter::with_capacity(
            IO_BUF_CAP,
            File::create(p).map_err(|e| format!("create {}: {e}", p.display()))?,
        )),
        None => None,
    };

    let mut keep_mask = vec![true; txs.len()];

    if let Some(ref mut gs) = genome {
        // Optional GPU path (only when --device gpu|auto, never in default --device cpu!)
        let mut used_gpu = false;
        if matches!(args.device.as_str(), "gpu" | "auto") {
            let gpu_ok_threshold = if args.device == "gpu" { 1 } else { 4096 };
            if txs.len() >= gpu_ok_threshold && !need_seq_filter && (need_w || need_x || need_y) {
                match CudaBackend::try_load(args.gpu_id) {
                    Ok(backend) => {
                        match extract_all_gpu(&backend, args.gpu_id, gs, &txs, need_w, need_x, need_y) {
                            Ok(Some((ws, xs, ys, _flags))) => {
                                let mut buf = Vec::with_capacity(4096);
                                if let Some(ref mut ww) = w_writer {
                                    for (i, tx) in txs.iter().enumerate() {
                                        if !ws[i].is_empty() {
                                            buf.clear();
                                            format_w_record(&mut buf, tx, &ws[i], args.write_exon_coords);
                                            ww.write_all(&buf).map_err(|e| e.to_string())?;
                                        }
                                    }
                                }
                                if let Some(ref mut xw) = x_writer {
                                    for (i, tx) in txs.iter().enumerate() {
                                        if !tx.cds.is_empty() && !xs[i].is_empty() {
                                            buf.clear();
                                            format_x_record(&mut buf, tx, &xs[i], args.write_exon_coords);
                                            xw.write_all(&buf).map_err(|e| e.to_string())?;
                                        }
                                    }
                                }
                                if let Some(ref mut yw) = y_writer {
                                    for (i, tx) in txs.iter().enumerate() {
                                        if !tx.cds.is_empty() && !ys[i].is_empty() {
                                            buf.clear();
                                            format_y_record(&mut buf, tx, &ys[i]);
                                            yw.write_all(&buf).map_err(|e| e.to_string())?;
                                        }
                                    }
                                }
                                used_gpu = true;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                if args.device == "gpu" {
                                    return Err(format!("GPU execution failed: {e}"));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        if args.device == "gpu" {
                            return Err(format!("GPU requested but unavailable: {e}"));
                        }
                    }
                }
            } else if args.device == "gpu" && !txs.is_empty() {
                if let Ok(backend) = CudaBackend::try_load(args.gpu_id) {
                    if let Ok(Some((ws, xs, ys, flags))) = extract_all_gpu(
                        &backend,
                        args.gpu_id,
                        gs,
                        &txs,
                        need_w,
                        need_x || need_seq_filter,
                        need_y || need_seq_filter,
                    ) {
                        if need_seq_filter {
                            for (i, tx) in txs.iter().enumerate() {
                                if !tx.cds.is_empty() {
                                    let f = flags[i];
                                    if args.discard_inframe_stop && (f & 1 != 0) {
                                        keep_mask[i] = false;
                                    }
                                    if args.complete_cds && ((f & 1 != 0) || (f & 2 == 0) || (f & 4 == 0)) {
                                        keep_mask[i] = false;
                                    }
                                }
                                if args.canonical_splice && tx.exons.len() > 1 {
                                    if let Some(chr) = gs.get(&tx.seqid) {
                                        for w in tx.exons.windows(2) {
                                            if !is_canonical_splice(chr, w[0].end + 1, w[1].start.saturating_sub(1), tx.strand) {
                                                keep_mask[i] = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let mut buf = Vec::with_capacity(4096);
                        if let Some(ref mut ww) = w_writer {
                            for (i, tx) in txs.iter().enumerate() {
                                if keep_mask[i] && !ws[i].is_empty() {
                                    buf.clear();
                                    format_w_record(&mut buf, tx, &ws[i], args.write_exon_coords);
                                    ww.write_all(&buf).map_err(|e| e.to_string())?;
                                }
                            }
                        }
                        if let Some(ref mut xw) = x_writer {
                            for (i, tx) in txs.iter().enumerate() {
                                if keep_mask[i] && !tx.cds.is_empty() && !xs[i].is_empty() {
                                    buf.clear();
                                    format_x_record(&mut buf, tx, &xs[i], args.write_exon_coords);
                                    xw.write_all(&buf).map_err(|e| e.to_string())?;
                                }
                            }
                        }
                        if let Some(ref mut yw) = y_writer {
                            for (i, tx) in txs.iter().enumerate() {
                                if keep_mask[i] && !tx.cds.is_empty() && !ys[i].is_empty() {
                                    buf.clear();
                                    format_y_record(&mut buf, tx, &ys[i]);
                                    yw.write_all(&buf).map_err(|e| e.to_string())?;
                                }
                            }
                        }
                        used_gpu = true;
                    }
                }
            }
        }

        if !used_gpu {
            // O(1) seqid_idx -> genome contig id table (avoids HashMap lookups per transcript).
            let seq_to_genome: Vec<Option<usize>> =
                seq_names.iter().map(|n| gs.get_id(n)).collect();

            let n_threads = args.threads.max(1).min(txs.len().max(1));

            if n_threads == 1 || txs.len() < 256 {
                // Zero-retention streaming path: reuses 3 scratch buffers across all transcripts.
                let mut tmp_dna = Vec::with_capacity(4096);
                let mut tmp_cds = Vec::with_capacity(4096);
                let mut tmp_prot = Vec::with_capacity(2048);
                let mut w_buf = Vec::with_capacity(64 * 1024);
                let mut x_buf = Vec::with_capacity(64 * 1024);
                let mut y_buf = Vec::with_capacity(32 * 1024);

                for (i, tx) in txs.iter().enumerate() {
                    let Some(gid) = seq_to_genome.get(tx.seqid_idx).copied().flatten() else {
                        continue;
                    };
                    let chr = gs.seqs[gid].as_slice();
                    if args.canonical_splice && tx.exons.len() > 1 {
                        let ok = tx.exons.windows(2).all(|w| {
                            is_canonical_splice(chr, w[0].end + 1, w[1].start.saturating_sub(1), tx.strand)
                        });
                        if !ok {
                            keep_mask[i] = false;
                            continue;
                        }
                    }
                    let mut keep = true;
                    let mut have_w = false;
                    let mut have_x = false;
                    let mut have_y = false;

                    if need_w {
                        extract_segments_cpu(chr, &tx.exons, tx.strand, &mut tmp_dna, simd_level);
                        have_w = !tmp_dna.is_empty();
                    }
                    if (need_x || need_y || args.discard_inframe_stop || args.complete_cds) && !tx.cds.is_empty() {
                        extract_segments_cpu(chr, &tx.cds, tx.strand, &mut tmp_cds, simd_level);
                        have_x = need_x && !tmp_cds.is_empty();
                        if need_y || args.discard_inframe_stop || args.complete_cds {
                            let trim = cds_phase_trim(tx, &tmp_cds);
                            tmp_prot.clear();
                            simd::translate_codons(&tmp_cds[trim..], &mut tmp_prot, simd_level);
                            let int_stop = has_internal_stop(&tmp_prot, simd_level);
                            if args.discard_inframe_stop && int_stop {
                                keep = false;
                            }
                            if args.complete_cds {
                                let has_start = tmp_prot.first() == Some(&b'M');
                                let has_end = tmp_prot.last() == Some(&b'.');
                                if int_stop || !has_start || !has_end {
                                    keep = false;
                                }
                            }
                            have_y = need_y && !tmp_prot.is_empty();
                        }
                    }
                    keep_mask[i] = keep;
                    if !keep {
                        continue;
                    }
                    if have_w {
                        format_w_record(&mut w_buf, tx, &tmp_dna, args.write_exon_coords);
                        if w_buf.len() >= 64 * 1024 {
                            if let Some(ref mut ww) = w_writer {
                                ww.write_all(&w_buf).map_err(|e| e.to_string())?;
                            }
                            w_buf.clear();
                        }
                    }
                    if have_x {
                        format_x_record(&mut x_buf, tx, &tmp_cds, args.write_exon_coords);
                        if x_buf.len() >= 64 * 1024 {
                            if let Some(ref mut xw) = x_writer {
                                xw.write_all(&x_buf).map_err(|e| e.to_string())?;
                            }
                            x_buf.clear();
                        }
                    }
                    if have_y {
                        format_y_record(&mut y_buf, tx, &tmp_prot);
                        if y_buf.len() >= 32 * 1024 {
                            if let Some(ref mut yw) = y_writer {
                                yw.write_all(&y_buf).map_err(|e| e.to_string())?;
                            }
                            y_buf.clear();
                        }
                    }
                }
                if !w_buf.is_empty() {
                    if let Some(ref mut ww) = w_writer {
                        ww.write_all(&w_buf).map_err(|e| e.to_string())?;
                    }
                }
                if !x_buf.is_empty() {
                    if let Some(ref mut xw) = x_writer {
                        xw.write_all(&x_buf).map_err(|e| e.to_string())?;
                    }
                }
                if !y_buf.is_empty() {
                    if let Some(ref mut yw) = y_writer {
                        yw.write_all(&y_buf).map_err(|e| e.to_string())?;
                    }
                }
            } else {
                // Bounded batch-parallel streaming: each worker formats into flat byte buffers,
                // guaranteeing 100% deterministic SHA-256 bit-exact output with 1t and low RSS.
                let gs_ref: &GenomeStore = gs;
                let txs_ref: &[Transcript] = &txs;
                let s2g_ref: &[Option<usize>] = &seq_to_genome;
                let batch_size = (n_threads * 1024).min(txs_ref.len());
                let mut batch_start = 0usize;
                while batch_start < txs_ref.len() {
                    let batch_end = (batch_start + batch_size).min(txs_ref.len());
                    let b_len = batch_end - batch_start;
                    let chunk_size = (b_len + n_threads - 1) / n_threads;

                    let chunks: Vec<ChunkFormatted> = thread::scope(|s| {
                        let mut handles = Vec::new();
                        let mut c_start = batch_start;
                        while c_start < batch_end {
                            let c_end = (c_start + chunk_size).min(batch_end);
                            handles.push(s.spawn(move || {
                                let n = c_end - c_start;
                                let mut tmp_dna = Vec::with_capacity(4096);
                                let mut tmp_cds = Vec::with_capacity(4096);
                                let mut tmp_prot = Vec::with_capacity(2048);
                                let mut w_buf = if need_w { Vec::with_capacity(n * 512) } else { Vec::new() };
                                let mut x_buf = if need_x { Vec::with_capacity(n * 512) } else { Vec::new() };
                                let mut y_buf = if need_y { Vec::with_capacity(n * 192) } else { Vec::new() };
                                let mut keeps = vec![true; n];

                                for (local_i, i) in (c_start..c_end).enumerate() {
                                    let tx = &txs_ref[i];
                                    let Some(gid) = s2g_ref.get(tx.seqid_idx).copied().flatten() else {
                                        continue;
                                    };
                                    let chr = gs_ref.seqs[gid].as_slice();
                                    if args.canonical_splice && tx.exons.len() > 1 {
                                        let ok = tx.exons.windows(2).all(|w| {
                                            is_canonical_splice(chr, w[0].end + 1, w[1].start.saturating_sub(1), tx.strand)
                                        });
                                        if !ok {
                                            keeps[local_i] = false;
                                            continue;
                                        }
                                    }
                                    let mut keep = true;
                                    let mut have_w = false;
                                    let mut have_x = false;
                                    let mut have_y = false;

                                    if need_w {
                                        extract_segments_cpu(chr, &tx.exons, tx.strand, &mut tmp_dna, simd_level);
                                        have_w = !tmp_dna.is_empty();
                                    }
                                    if (need_x || need_y || args.discard_inframe_stop || args.complete_cds) && !tx.cds.is_empty() {
                                        extract_segments_cpu(chr, &tx.cds, tx.strand, &mut tmp_cds, simd_level);
                                        have_x = need_x && !tmp_cds.is_empty();
                                        if need_y || args.discard_inframe_stop || args.complete_cds {
                                            let trim = cds_phase_trim(tx, &tmp_cds);
                                            tmp_prot.clear();
                                            simd::translate_codons(&tmp_cds[trim..], &mut tmp_prot, simd_level);
                                            let int_stop = has_internal_stop(&tmp_prot, simd_level);
                                            if args.discard_inframe_stop && int_stop {
                                                keep = false;
                                            }
                                            if args.complete_cds {
                                                let has_start = tmp_prot.first() == Some(&b'M');
                                                let has_end = tmp_prot.last() == Some(&b'.');
                                                if int_stop || !has_start || !has_end {
                                                    keep = false;
                                                }
                                            }
                                            have_y = need_y && !tmp_prot.is_empty();
                                        }
                                    }
                                    keeps[local_i] = keep;
                                    if !keep {
                                        continue;
                                    }
                                    if have_w {
                                        format_w_record(&mut w_buf, tx, &tmp_dna, args.write_exon_coords);
                                    }
                                    if have_x {
                                        format_x_record(&mut x_buf, tx, &tmp_cds, args.write_exon_coords);
                                    }
                                    if have_y {
                                        format_y_record(&mut y_buf, tx, &tmp_prot);
                                    }
                                }
                                ChunkFormatted { w_buf, x_buf, y_buf, keeps }
                            }));
                            c_start = c_end;
                        }
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });

                    let mut offset = batch_start;
                    for ch in chunks {
                        let klen = ch.keeps.len();
                        keep_mask[offset..offset + klen].copy_from_slice(&ch.keeps);
                        offset += klen;
                        if let Some(ref mut ww) = w_writer {
                            if !ch.w_buf.is_empty() {
                                ww.write_all(&ch.w_buf).map_err(|e| e.to_string())?;
                            }
                        }
                        if let Some(ref mut xw) = x_writer {
                            if !ch.x_buf.is_empty() {
                                xw.write_all(&ch.x_buf).map_err(|e| e.to_string())?;
                            }
                        }
                        if let Some(ref mut yw) = y_writer {
                            if !ch.y_buf.is_empty() {
                                yw.write_all(&ch.y_buf).map_err(|e| e.to_string())?;
                            }
                        }
                    }
                    batch_start = batch_end;
                }
            }
        }
    }

    drop(w_writer);
    drop(x_writer);
    drop(y_writer);

    // Write -o / default stdout GFF3/GTF/BED
    let should_write_records = args.out_gff.is_some() || (!need_w && !need_x && !need_y);
    if should_write_records {
        let filtered: Vec<Transcript> = txs
            .into_iter()
            .enumerate()
            .filter_map(|(i, tx)| if keep_mask[i] { Some(tx) } else { None })
            .collect();
        let target = args.out_gff.as_deref().unwrap_or("-");
        if target == "-" {
            let stdout = io::stdout();
            let mut w = BufWriter::with_capacity(IO_BUF_CAP, stdout.lock());
            if args.output_bed {
                write_bed12(&mut w, &filtered).map_err(|e| e.to_string())?;
            } else if args.output_gtf {
                write_gtf(&mut w, &filtered, args.full_attrs).map_err(|e| e.to_string())?;
            } else {
                write_gff3(&mut w, &filtered, &ds.non_transcript_lines, raw_cmdline, args.full_attrs)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            let mut w = BufWriter::with_capacity(
                IO_BUF_CAP,
                File::create(target).map_err(|e| format!("create {target}: {e}"))?,
            );
            if args.output_bed {
                write_bed12(&mut w, &filtered).map_err(|e| e.to_string())?;
            } else if args.output_gtf {
                write_gtf(&mut w, &filtered, args.full_attrs).map_err(|e| e.to_string())?;
            } else {
                write_gff3(&mut w, &filtered, &ds.non_transcript_lines, raw_cmdline, args.full_attrs)
                    .map_err(|e| e.to_string())?;
            }
        }
    }

    Ok(())
}

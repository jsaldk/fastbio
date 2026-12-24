// Unified pure-Rust SAM and BAM reader (zero htslib/libz).
// Stores exon blocks in a flat arena to minimize heap allocations and RSS.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

use crate::bgzf::BgzfReader;

#[derive(Clone, Copy, Debug)]
pub struct Alignment {
    pub qname_hash: u64,
    pub chrom_id: u32,
    pub start: u32,     // 0-based inclusive
    pub end: u32,       // 0-based exclusive
    pub exon_off: u32,
    pub exon_len: u16,
    pub flags: u16,
    pub nh: u16,        // NH tag (multi-hit count, default 1)
    pub strand: u8,     // 0 = '.', 1 = '+', 2 = '-'
}

pub struct AlignmentStore {
    pub chrom_names: Vec<String>,
    pub chrom_map: HashMap<String, u32>,
    pub alignments: Vec<Alignment>,
    pub exons: Vec<(u32, u32)>,
    pub total_mapped_reads: u64,
    pub total_mapped_fragments: f64,
    pub mean_read_len: f64,
    pub emp_frag_mean: Option<f64>,
    pub emp_frag_std: Option<f64>,
}

impl AlignmentStore {
    pub fn new() -> Self {
        Self {
            chrom_names: Vec::new(),
            chrom_map: HashMap::new(),
            alignments: Vec::new(),
            exons: Vec::new(),
            total_mapped_reads: 0,
            total_mapped_fragments: 0.0,
            mean_read_len: 100.0,
            emp_frag_mean: None,
            emp_frag_std: None,
        }
    }

    #[inline]
    pub fn get_or_add_chrom(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.chrom_map.get(name) {
            id
        } else {
            let id = self.chrom_names.len() as u32;
            self.chrom_names.push(name.to_string());
            self.chrom_map.insert(name.to_string(), id);
            id
        }
    }

    #[inline]
    pub fn aln_exons(&self, aln: &Alignment) -> &[(u32, u32)] {
        let off = aln.exon_off as usize;
        &self.exons[off..off + aln.exon_len as usize]
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn load_alignments(
    path: &Path,
    min_intron: u32,
    max_intron: u32,
) -> io::Result<AlignmentStore> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    let n = f.read(&mut magic)?;
    drop(f);

    let mut store = if n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        let f = File::open(path)?;
        let bgzf = BgzfReader::new(BufReader::with_capacity(256 * 1024, f));
        read_bam(bgzf, min_intron, max_intron)?
    } else if n >= 4 && &magic == b"BAM\x01" {
        let f = File::open(path)?;
        read_bam(BufReader::with_capacity(256 * 1024, f), min_intron, max_intron)?
    } else {
        let f = File::open(path)?;
        read_sam(BufReader::with_capacity(256 * 1024, f), min_intron, max_intron)?
    };

    store.alignments.sort_unstable_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.qname_hash.cmp(&b.qname_hash))
            .then_with(|| a.exon_off.cmp(&b.exon_off))
    });

    Ok(store)
}

fn push_exon(blocks: &mut Vec<(u32, u32)>, s: u32, e: u32) {
    if e <= s {
        return;
    }
    if let Some(last) = blocks.last_mut() {
        if last.1 == s {
            last.1 = e;
            return;
        }
    }
    blocks.push((s, e));
}

fn finalize_stats(
    store: &mut AlignmentStore,
    read_len_sum: u64,
    read_len_cnt: u64,
    frag_sum: f64,
    frag_sq_sum: f64,
    frag_cnt: u64,
    frag_weight_sum: f64,
) {
    if read_len_cnt > 0 {
        store.mean_read_len = read_len_sum as f64 / read_len_cnt as f64;
    }
    store.total_mapped_fragments = if frag_weight_sum > 0.0 {
        frag_weight_sum
    } else {
        store.total_mapped_reads as f64
    };
    if frag_cnt >= 32 {
        let mean = frag_sum / frag_cnt as f64;
        let var = (frag_sq_sum / frag_cnt as f64) - mean * mean;
        if mean >= 20.0 && var.is_finite() && var >= 0.0 {
            store.emp_frag_mean = Some(mean);
            store.emp_frag_std = Some(var.sqrt().max(1.0));
        }
    }
}

fn parse_u32_ascii(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut v = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(v)
}

fn parse_u16_ascii(bytes: &[u8]) -> Option<u16> {
    let v = parse_u32_ascii(bytes)?;
    if v <= u16::MAX as u32 {
        Some(v as u16)
    } else {
        None
    }
}

fn parse_i32_ascii(bytes: &[u8]) -> i32 {
    if bytes.is_empty() {
        return 0;
    }
    let (neg, rest) = if bytes[0] == b'-' {
        (true, &bytes[1..])
    } else if bytes[0] == b'+' {
        (false, &bytes[1..])
    } else {
        (false, bytes)
    };
    let mut v = 0i32;
    for &b in rest {
        if !b.is_ascii_digit() {
            return 0;
        }
        v = v.saturating_mul(10).saturating_add((b - b'0') as i32);
    }
    if neg { v.saturating_neg() } else { v }
}

fn read_sam<R: BufRead>(
    mut reader: R,
    min_intron: u32,
    max_intron: u32,
) -> io::Result<AlignmentStore> {
    let mut store = AlignmentStore::new();
    let mut line = Vec::with_capacity(512);
    let mut blocks: Vec<(u32, u32)> = Vec::with_capacity(16);
    let mut last_chrom: Vec<u8> = Vec::with_capacity(32);
    let mut last_chrom_id: u32 = 0;

    let mut read_len_sum = 0u64;
    let mut read_len_cnt = 0u64;
    let mut frag_sum = 0.0f64;
    let mut frag_sq_sum = 0.0f64;
    let mut frag_cnt = 0u64;
    let mut frag_weight_sum = 0.0f64;

    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        while let Some(&b) = line.last() {
            if b == b'\n' || b == b'\r' {
                line.pop();
            } else {
                break;
            }
        }
        if line.is_empty() {
            continue;
        }
        if line[0] == b'@' {
            if line.starts_with(b"@SQ\t") {
                for tok in line[4..].split(|&b| b == b'\t') {
                    if let Some(sn) = tok.strip_prefix(b"SN:") {
                        let s = String::from_utf8_lossy(sn);
                        store.get_or_add_chrom(&s);
                        break;
                    }
                }
            }
            continue;
        }
        let mut fields = line.split(|&b| b == b'\t');
        let qname = match fields.next() {
            Some(v) => v,
            None => continue,
        };
        let flag: u16 = match fields.next().and_then(parse_u16_ascii) {
            Some(v) => v,
            None => continue,
        };
        // Skip unmapped (0x4), QC-fail (0x200), duplicate (0x400), supplementary (0x800).
        if flag & (0x4 | 0x200 | 0x400 | 0x800) != 0 {
            continue;
        }
        let rname = match fields.next() {
            Some(v) if v != b"*" => v,
            _ => continue,
        };
        let pos_1b: u32 = match fields.next().and_then(parse_u32_ascii) {
            Some(v) if v >= 1 => v,
            _ => continue,
        };
        let _mapq = fields.next();
        let cigar = match fields.next() {
            Some(v) if v != b"*" => v,
            _ => continue,
        };
        let _rnext = fields.next();
        let _pnext = fields.next();
        let tlen: i32 = fields.next().map(parse_i32_ascii).unwrap_or(0);
        let seq = fields.next().unwrap_or(b"*");
        let _qual = fields.next();

        blocks.clear();
        let mut ref_pos = pos_1b - 1;
        let mut num = 0u32;
        let mut bad_intron = false;
        let mut aligned_read_len = 0u32;
        for &b in cigar {
            if b.is_ascii_digit() {
                num = num.saturating_mul(10).saturating_add((b - b'0') as u32);
            } else {
                match b {
                    b'M' | b'=' | b'X' => {
                        push_exon(&mut blocks, ref_pos, ref_pos + num);
                        ref_pos += num;
                        aligned_read_len += num;
                    }
                    b'D' => {
                        push_exon(&mut blocks, ref_pos, ref_pos + num);
                        ref_pos += num;
                    }
                    b'N' => {
                        if num < min_intron || num > max_intron {
                            bad_intron = true;
                        }
                        ref_pos += num;
                    }
                    b'I' => {
                        aligned_read_len += num;
                    }
                    b'S' | b'H' | b'P' => {}
                    _ => {}
                }
                num = 0;
            }
        }
        if bad_intron || blocks.is_empty() {
            continue;
        }

        let mut strand: u8 = 0;
        let mut nh: u16 = 1;
        for tag in fields {
            if tag.len() == 6 && tag.starts_with(b"XS:A:") {
                if tag[5] == b'+' {
                    strand = 1;
                } else if tag[5] == b'-' {
                    strand = 2;
                }
            } else if let Some(nh_b) = tag.strip_prefix(b"NH:i:") {
                if let Some(v) = parse_u16_ascii(nh_b) {
                    if v >= 1 {
                        nh = v;
                    }
                }
            }
        }

        let chrom_id = if !last_chrom.is_empty() && last_chrom.as_slice() == rname {
            last_chrom_id
        } else {
            let s = String::from_utf8_lossy(rname);
            let id = store.get_or_add_chrom(&s);
            last_chrom.clear();
            last_chrom.extend_from_slice(rname);
            last_chrom_id = id;
            id
        };
        let start = blocks[0].0;
        let end = blocks[blocks.len() - 1].1;
        let rlen = if seq != b"*" {
            seq.len() as u16
        } else {
            aligned_read_len.min(u16::MAX as u32) as u16
        };

        let exon_off = store.exons.len() as u32;
        store.exons.extend_from_slice(&blocks);

        store.alignments.push(Alignment {
            qname_hash: fnv1a_64(qname),
            chrom_id,
            start,
            end,
            exon_off,
            exon_len: blocks.len().min(u16::MAX as usize) as u16,
            flags: flag,
            nh,
            strand,
        });

        let w = 1.0 / (nh as f64);
        store.total_mapped_reads += 1;
        if flag & 0x1 != 0 && flag & 0x2 != 0 {
            frag_weight_sum += 0.5 * w;
            let atlen = tlen.unsigned_abs() as f64;
            if tlen > 0 && atlen >= 40.0 && atlen <= 2000.0 {
                frag_sum += atlen;
                frag_sq_sum += atlen * atlen;
                frag_cnt += 1;
            }
        } else {
            frag_weight_sum += w;
        }
        read_len_sum += rlen as u64;
        read_len_cnt += 1;
    }

    finalize_stats(
        &mut store,
        read_len_sum,
        read_len_cnt,
        frag_sum,
        frag_sq_sum,
        frag_cnt,
        frag_weight_sum,
    );
    Ok(store)
}

#[inline]
fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_bam<R: Read>(
    mut reader: R,
    min_intron: u32,
    max_intron: u32,
) -> io::Result<AlignmentStore> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"BAM\x01" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid BAM magic header",
        ));
    }
    let l_text = read_u32_le(&mut reader)? as usize;
    let mut text = vec![0u8; l_text];
    reader.read_exact(&mut text)?;

    let n_ref = read_u32_le(&mut reader)? as usize;
    let mut store = AlignmentStore::new();
    for _ in 0..n_ref {
        let l_name = read_u32_le(&mut reader)? as usize;
        let mut name = vec![0u8; l_name];
        reader.read_exact(&mut name)?;
        if let Some(&0) = name.last() {
            name.pop();
        }
        let _l_ref = read_u32_le(&mut reader)?;
        let s = String::from_utf8_lossy(&name);
        store.get_or_add_chrom(&s);
    }

    let mut rec = Vec::with_capacity(512);
    let mut blocks: Vec<(u32, u32)> = Vec::with_capacity(16);

    let mut read_len_sum = 0u64;
    let mut read_len_cnt = 0u64;
    let mut frag_sum = 0.0f64;
    let mut frag_sq_sum = 0.0f64;
    let mut frag_cnt = 0u64;
    let mut frag_weight_sum = 0.0f64;

    loop {
        let mut szb = [0u8; 4];
        match reader.read_exact(&mut szb) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let block_size = u32::from_le_bytes(szb) as usize;
        if block_size < 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BAM record",
            ));
        }
        rec.resize(block_size, 0);
        reader.read_exact(&mut rec)?;

        let ref_id = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let pos = i32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
        let l_read_name = rec[8] as usize;
        let n_cigar_op = u16::from_le_bytes([rec[12], rec[13]]) as usize;
        let flag = u16::from_le_bytes([rec[14], rec[15]]);
        let l_seq = u32::from_le_bytes([rec[16], rec[17], rec[18], rec[19]]) as usize;
        let tlen = i32::from_le_bytes([rec[28], rec[29], rec[30], rec[31]]);

        if ref_id < 0 || pos < 0 || (ref_id as usize) >= store.chrom_names.len() {
            continue;
        }
        if flag & (0x4 | 0x200 | 0x400 | 0x800) != 0 {
            continue;
        }

        let qname_start = 32usize;
        let cigar_start = qname_start + l_read_name;
        let seq_start = cigar_start + n_cigar_op * 4;
        let qual_start = seq_start + (l_seq + 1) / 2;
        let aux_start = qual_start + l_seq;
        if aux_start > block_size {
            continue;
        }

        let qname_bytes = if l_read_name > 0 {
            &rec[qname_start..qname_start + l_read_name - 1]
        } else {
            &[]
        };

        blocks.clear();
        let mut ref_pos = pos as u32;
        let mut bad_intron = false;
        let mut aligned_read_len = 0u32;
        for i in 0..n_cigar_op {
            let off = cigar_start + i * 4;
            let op_val = u32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]]);
            let op = op_val & 0xf;
            let len = op_val >> 4;
            match op {
                0 | 7 | 8 => {
                    push_exon(&mut blocks, ref_pos, ref_pos + len);
                    ref_pos += len;
                    aligned_read_len += len;
                }
                2 => {
                    push_exon(&mut blocks, ref_pos, ref_pos + len);
                    ref_pos += len;
                }
                3 => {
                    if len < min_intron || len > max_intron {
                        bad_intron = true;
                    }
                    ref_pos += len;
                }
                1 => aligned_read_len += len,
                _ => {}
            }
        }
        if bad_intron || blocks.is_empty() {
            continue;
        }

        let mut strand: u8 = 0;
        let mut nh: u16 = 1;
        let mut ap = aux_start;
        while ap + 3 <= block_size {
            let t0 = rec[ap];
            let t1 = rec[ap + 1];
            let vtype = rec[ap + 2];
            ap += 3;
            match vtype {
                b'A' => {
                    if ap + 1 > block_size {
                        break;
                    }
                    let ch = rec[ap];
                    if t0 == b'X' && t1 == b'S' {
                        strand = if ch == b'+' {
                            1
                        } else if ch == b'-' {
                            2
                        } else {
                            0
                        };
                    }
                    ap += 1;
                }
                b'c' | b'C' => {
                    if ap + 1 > block_size {
                        break;
                    }
                    if t0 == b'N' && t1 == b'H' && rec[ap] >= 1 {
                        nh = rec[ap] as u16;
                    }
                    ap += 1;
                }
                b's' | b'S' => {
                    if ap + 2 > block_size {
                        break;
                    }
                    if t0 == b'N' && t1 == b'H' {
                        let v = u16::from_le_bytes([rec[ap], rec[ap + 1]]);
                        if v >= 1 {
                            nh = v;
                        }
                    }
                    ap += 2;
                }
                b'i' | b'I' | b'f' => {
                    if ap + 4 > block_size {
                        break;
                    }
                    if t0 == b'N' && t1 == b'H' && vtype != b'f' {
                        let v = u32::from_le_bytes([rec[ap], rec[ap + 1], rec[ap + 2], rec[ap + 3]]);
                        if v >= 1 {
                            nh = v.min(u16::MAX as u32) as u16;
                        }
                    }
                    ap += 4;
                }
                b'Z' | b'H' => {
                    while ap < block_size && rec[ap] != 0 {
                        ap += 1;
                    }
                    ap += 1;
                }
                b'B' => {
                    if ap + 5 > block_size {
                        break;
                    }
                    let sub = rec[ap];
                    let cnt = u32::from_le_bytes([rec[ap + 1], rec[ap + 2], rec[ap + 3], rec[ap + 4]])
                        as usize;
                    let elem = match sub {
                        b'c' | b'C' => 1,
                        b's' | b'S' => 2,
                        b'i' | b'I' | b'f' => 4,
                        _ => break,
                    };
                    ap += 5 + cnt * elem;
                }
                _ => break,
            }
        }

        let start = blocks[0].0;
        let end = blocks[blocks.len() - 1].1;
        let rlen = if l_seq > 0 {
            l_seq.min(u16::MAX as usize) as u16
        } else {
            aligned_read_len.min(u16::MAX as u32) as u16
        };

        let exon_off = store.exons.len() as u32;
        store.exons.extend_from_slice(&blocks);

        store.alignments.push(Alignment {
            qname_hash: fnv1a_64(qname_bytes),
            chrom_id: ref_id as u32,
            start,
            end,
            exon_off,
            exon_len: blocks.len().min(u16::MAX as usize) as u16,
            flags: flag,
            nh,
            strand,
        });

        let w = 1.0 / (nh as f64);
        store.total_mapped_reads += 1;
        if flag & 0x1 != 0 && flag & 0x2 != 0 {
            frag_weight_sum += 0.5 * w;
            let atlen = tlen.unsigned_abs() as f64;
            if tlen > 0 && atlen >= 40.0 && atlen <= 2000.0 {
                frag_sum += atlen;
                frag_sq_sum += atlen * atlen;
                frag_cnt += 1;
            }
        } else {
            frag_weight_sum += w;
        }
        read_len_sum += rlen as u64;
        read_len_cnt += 1;
    }

    finalize_stats(
        &mut store,
        read_len_sum,
        read_len_cnt,
        frag_sum,
        frag_sq_sum,
        frag_cnt,
        frag_weight_sum,
    );
    Ok(store)
}

pub fn read_introns(exons: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(exons.len().saturating_sub(1));
    read_introns_into(exons, &mut out);
    out
}

#[inline]
pub fn read_introns_into(exons: &[(u32, u32)], out: &mut Vec<(u32, u32)>) {
    out.clear();
    for w in exons.windows(2) {
        if w[1].0 > w[0].1 {
            out.push((w[0].1, w[1].0));
        }
    }
}

//! Clean-room CSI v1 and TBI v1 BGZF index builder, parser, and region-query engine.
//! 100% bidirectionally compatible with htslib / bcftools 1.13.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::bgzf::{compress_bgzf_all, decompress_bgzf_or_gzip};

pub const CSI_MAGIC: &[u8; 4] = b"CSI\x01";
pub const TBI_MAGIC: &[u8; 4] = b"TBI\x01";

#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub beg: u64,
    pub end: u64,
}

#[derive(Clone, Debug)]
pub struct Bin {
    pub id: u32,
    pub loffset: u64,
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Debug)]
pub struct RefIndex {
    pub bins: Vec<Bin>,
    pub ioffsets: Vec<u64>, // TBI linear index (empty for CSI)
    pub n_mapped: u64,
    pub n_unmapped: u64,
    pub first_voff: u64,
    pub last_voff: u64,
}

#[derive(Clone, Debug)]
pub struct GenomicIndex {
    pub is_tbi: bool,
    pub min_shift: i32,
    pub depth: i32,
    pub names: Vec<String>,
    pub refs: Vec<RefIndex>,
    pub n_no_coor: u64,
}

/// Compute the CSI bin for 0-based half-open interval `[beg, end)`.
#[inline]
pub fn csi_reg2bin(beg: i64, end: i64, min_shift: i32, depth: i32) -> u32 {
    let mut end = end - 1;
    let mut l = depth;
    let mut s = min_shift;
    let mut t: i64 = ((1i64 << (depth * 3)) - 1) / 7;
    if beg < 0 {
        return 0;
    }
    if end < beg {
        end = beg;
    }
    while l > 0 {
        if (beg >> s) == (end >> s) {
            return (t + (beg >> s)) as u32;
        }
        l -= 1;
        s += 3;
        t -= 1i64 << (l * 3);
    }
    0
}

/// Compute all CSI/TBI bins overlapping 0-based half-open `[beg, end)`.
pub fn reg2bins(beg: i64, end: i64, min_shift: i32, depth: i32) -> Vec<u32> {
    let max_pos = 1i64 << (min_shift + 3 * depth);
    let beg = beg.clamp(0, max_pos - 1);
    let mut end = (end - 1).clamp(beg, max_pos - 1);
    if end < beg {
        end = beg;
    }
    let mut out = Vec::with_capacity(64);
    let mut t: i64 = 0;
    let mut s = min_shift + 3 * depth;
    for l in 0..=depth {
        let b = t + (beg >> s);
        let e = t + (end >> s);
        for k in b..=e {
            out.push(k as u32);
        }
        t += 1i64 << (3 * l);
        s -= 3;
    }
    out
}

#[inline]
pub fn pseudo_bin_id(depth: i32) -> u32 {
    (((1u64 << (3 * (depth as u32 + 1))) - 1) / 7) as u32 + 1
}

/// Incremental builder for CSI or TBI index.
pub struct IndexBuilder {
    pub is_tbi: bool,
    pub is_bcf: bool,
    pub min_shift: i32,
    pub depth: i32,
    pub names: Vec<String>,
    refs: Vec<RefBuilder>,
    pub n_no_coor: u64,
}

struct RefBuilder {
    bins: BTreeMap<u32, (u64, Vec<Chunk>)>, // bin_id -> (loffset, chunks)
    ioffsets: Vec<u64>,
    n_records: u64,
    first_voff: Option<u64>,
    last_voff: u64,
}

impl RefBuilder {
    fn new() -> Self {
        Self {
            bins: BTreeMap::new(),
            ioffsets: Vec::new(),
            n_records: 0,
            first_voff: None,
            last_voff: 0,
        }
    }
}

impl IndexBuilder {
    pub fn new_csi(is_bcf: bool, min_shift: i32, depth: i32, names: Vec<String>) -> Self {
        let n = names.len();
        let mut refs = Vec::with_capacity(n);
        for _ in 0..n {
            refs.push(RefBuilder::new());
        }
        Self {
            is_tbi: false,
            is_bcf,
            min_shift,
            depth,
            names,
            refs,
            n_no_coor: 0,
        }
    }

    pub fn new_tbi(names: Vec<String>) -> Self {
        let n = names.len();
        let mut refs = Vec::with_capacity(n);
        for _ in 0..n {
            refs.push(RefBuilder::new());
        }
        Self {
            is_tbi: true,
            is_bcf: false,
            min_shift: 14,
            depth: 5,
            names,
            refs,
            n_no_coor: 0,
        }
    }

    pub fn ensure_ref(&mut self, name: &str) -> usize {
        if let Some(pos) = self.names.iter().position(|n| n == name) {
            return pos;
        }
        let idx = self.names.len();
        self.names.push(name.to_string());
        self.refs.push(RefBuilder::new());
        idx
    }

    /// Add one record on contig `tid` spanning 0-based `[beg0, end0)` from virtual offset `voff_beg` to `voff_end`.
    #[inline]
    pub fn add_record(&mut self, tid: usize, beg0: i64, end0: i64, voff_beg: u64, voff_end: u64) {
        while self.refs.len() <= tid {
            self.refs.push(RefBuilder::new());
        }
        let rb = &mut self.refs[tid];
        rb.n_records += 1;
        if rb.first_voff.is_none() {
            rb.first_voff = Some(voff_beg);
        }
        rb.last_voff = voff_end;

        let bin = csi_reg2bin(beg0, end0.max(beg0 + 1), self.min_shift, self.depth);
        let entry = rb.bins.entry(bin).or_insert_with(|| (voff_beg, Vec::new()));
        if voff_beg < entry.0 {
            entry.0 = voff_beg;
        }
        if let Some(last) = entry.1.last_mut() {
            // Merge contiguous or same-BGZF-block chunks
            if last.end == voff_beg || (last.end >> 16) == (voff_beg >> 16) {
                last.end = voff_end;
            } else {
                entry.1.push(Chunk {
                    beg: voff_beg,
                    end: voff_end,
                });
            }
        } else {
            entry.1.push(Chunk {
                beg: voff_beg,
                end: voff_end,
            });
        }

        // Update TBI linear index (16kbp intervals)
        if self.is_tbi {
            let beg_intv = (beg0.max(0) >> 14) as usize;
            let end_intv = ((end0.max(beg0 + 1) - 1).max(0) >> 14) as usize;
            if rb.ioffsets.len() <= end_intv {
                rb.ioffsets.resize(end_intv + 1, 0);
            }
            for i in beg_intv..=end_intv {
                if rb.ioffsets[i] == 0 || voff_beg < rb.ioffsets[i] {
                    rb.ioffsets[i] = voff_beg;
                }
            }
        }
    }

    pub fn encode_bytes(&self) -> io::Result<Vec<u8>> {
        let mut raw = Vec::with_capacity(4096);
        let pbin = pseudo_bin_id(self.depth);

        if self.is_tbi {
            raw.extend_from_slice(TBI_MAGIC);
            raw.extend_from_slice(&(self.refs.len() as i32).to_le_bytes());
            raw.extend_from_slice(&2i32.to_le_bytes()); // format = VCF (2)
            raw.extend_from_slice(&1i32.to_le_bytes()); // col_seq = 1
            raw.extend_from_slice(&2i32.to_le_bytes()); // col_beg = 2
            raw.extend_from_slice(&0i32.to_le_bytes()); // col_end = 0
            raw.extend_from_slice(&(b'#' as i32).to_le_bytes()); // meta = '#'
            raw.extend_from_slice(&0i32.to_le_bytes()); // skip = 0
            let mut nm = Vec::new();
            for name in &self.names {
                nm.extend_from_slice(name.as_bytes());
                nm.push(0);
            }
            raw.extend_from_slice(&(nm.len() as i32).to_le_bytes());
            raw.extend_from_slice(&nm);

            for rb in &self.refs {
                let has_pbin = rb.n_records > 0;
                let n_bins = rb.bins.len() + if has_pbin { 1 } else { 0 };
                raw.extend_from_slice(&(n_bins as i32).to_le_bytes());
                for (&bid, &(_, ref chunks)) in &rb.bins {
                    raw.extend_from_slice(&bid.to_le_bytes());
                    raw.extend_from_slice(&(chunks.len() as i32).to_le_bytes());
                    for c in chunks {
                        raw.extend_from_slice(&c.beg.to_le_bytes());
                        raw.extend_from_slice(&c.end.to_le_bytes());
                    }
                }
                if has_pbin {
                    raw.extend_from_slice(&pbin.to_le_bytes());
                    raw.extend_from_slice(&2i32.to_le_bytes());
                    raw.extend_from_slice(&rb.first_voff.unwrap_or(0).to_le_bytes());
                    raw.extend_from_slice(&rb.last_voff.to_le_bytes());
                    raw.extend_from_slice(&rb.n_records.to_le_bytes());
                    raw.extend_from_slice(&0u64.to_le_bytes());
                }
                // Fill any zero gaps in linear index with previous non-zero offset
                raw.extend_from_slice(&(rb.ioffsets.len() as i32).to_le_bytes());
                let mut prev = 0u64;
                for &off in &rb.ioffsets {
                    let v = if off == 0 { prev } else { prev = off; off };
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            raw.extend_from_slice(&self.n_no_coor.to_le_bytes());
        } else {
            // CSI v1
            raw.extend_from_slice(CSI_MAGIC);
            raw.extend_from_slice(&self.min_shift.to_le_bytes());
            raw.extend_from_slice(&self.depth.to_le_bytes());

            if self.is_bcf {
                raw.extend_from_slice(&0i32.to_le_bytes()); // l_aux = 0 for BCF
            } else {
                let mut aux = Vec::new();
                aux.extend_from_slice(&2i32.to_le_bytes()); // fmt = VCF (2)
                aux.extend_from_slice(&1i32.to_le_bytes()); // col_seq = 1
                aux.extend_from_slice(&2i32.to_le_bytes()); // col_beg = 2
                aux.extend_from_slice(&0i32.to_le_bytes()); // col_end = 0
                aux.extend_from_slice(&(b'#' as i32).to_le_bytes()); // meta = '#'
                aux.extend_from_slice(&0i32.to_le_bytes()); // skip = 0
                let mut nm = Vec::new();
                for name in &self.names {
                    nm.extend_from_slice(name.as_bytes());
                    nm.push(0);
                }
                aux.extend_from_slice(&(nm.len() as i32).to_le_bytes());
                aux.extend_from_slice(&nm);
                raw.extend_from_slice(&(aux.len() as i32).to_le_bytes());
                raw.extend_from_slice(&aux);
            }

            raw.extend_from_slice(&(self.refs.len() as i32).to_le_bytes());
            for rb in &self.refs {
                let has_pbin = rb.n_records > 0;
                let n_bins = rb.bins.len() + if has_pbin { 1 } else { 0 };
                raw.extend_from_slice(&(n_bins as i32).to_le_bytes());
                for (&bid, &(loff, ref chunks)) in &rb.bins {
                    raw.extend_from_slice(&bid.to_le_bytes());
                    raw.extend_from_slice(&loff.to_le_bytes());
                    raw.extend_from_slice(&(chunks.len() as i32).to_le_bytes());
                    for c in chunks {
                        raw.extend_from_slice(&c.beg.to_le_bytes());
                        raw.extend_from_slice(&c.end.to_le_bytes());
                    }
                }
                if has_pbin {
                    raw.extend_from_slice(&pbin.to_le_bytes());
                    raw.extend_from_slice(&0u64.to_le_bytes());
                    raw.extend_from_slice(&2i32.to_le_bytes());
                    raw.extend_from_slice(&rb.first_voff.unwrap_or(0).to_le_bytes());
                    raw.extend_from_slice(&rb.last_voff.to_le_bytes());
                    raw.extend_from_slice(&rb.n_records.to_le_bytes());
                    raw.extend_from_slice(&0u64.to_le_bytes());
                }
            }
            raw.extend_from_slice(&self.n_no_coor.to_le_bytes());
        }

        compress_bgzf_all(&raw, 6)
    }
}

impl GenomicIndex {
    /// Locate an accompanying `.csi` or `.tbi` index for `data_path`.
    pub fn find_for_file(data_path: &Path) -> Option<PathBuf> {
        let s = data_path.to_string_lossy();
        let csi = PathBuf::from(format!("{}.csi", s));
        if csi.exists() {
            return Some(csi);
        }
        let tbi = PathBuf::from(format!("{}.tbi", s));
        if tbi.exists() {
            return Some(tbi);
        }
        None
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let raw_file = fs::read(path)?;
        let data = if raw_file.len() >= 2 && raw_file[0] == 0x1f && raw_file[1] == 0x8b {
            decompress_bgzf_or_gzip(&raw_file)?
        } else {
            raw_file
        };
        if data.len() < 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated CSI/TBI index file",
            ));
        }
        if &data[0..4] == CSI_MAGIC {
            Self::parse_csi(&data)
        } else if &data[0..4] == TBI_MAGIC {
            Self::parse_tbi(&data)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unrecognized index magic (expected CSI or TBI)",
            ))
        }
    }

    fn parse_csi(data: &[u8]) -> io::Result<Self> {
        let mut pos = 4usize;
        let min_shift = read_i32(data, &mut pos)?;
        let depth = read_i32(data, &mut pos)?;
        let l_aux = read_i32(data, &mut pos)? as usize;
        if pos + l_aux > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated CSI aux"));
        }
        let aux = &data[pos..pos + l_aux];
        pos += l_aux;
        let mut names = Vec::new();
        if aux.len() >= 28 {
            let l_nm = i32::from_le_bytes([aux[24], aux[25], aux[26], aux[27]]) as usize;
            if 28 + l_nm <= aux.len() {
                names = split_nul_names(&aux[28..28 + l_nm]);
            }
        }
        let n_ref = read_i32(data, &mut pos)? as usize;
        let pbin = pseudo_bin_id(depth);
        let mut refs = Vec::with_capacity(n_ref);
        for _ in 0..n_ref {
            let n_bin = read_i32(data, &mut pos)? as usize;
            let mut bins = Vec::with_capacity(n_bin);
            let mut n_mapped = 0u64;
            let mut n_unmapped = 0u64;
            let mut first_voff = 0u64;
            let mut last_voff = 0u64;
            for _ in 0..n_bin {
                let id = read_u32(data, &mut pos)?;
                let loffset = read_u64(data, &mut pos)?;
                let n_chunk = read_i32(data, &mut pos)? as usize;
                let mut chunks = Vec::with_capacity(n_chunk);
                for _ in 0..n_chunk {
                    let beg = read_u64(data, &mut pos)?;
                    let end = read_u64(data, &mut pos)?;
                    chunks.push(Chunk { beg, end });
                }
                if id == pbin && chunks.len() >= 2 {
                    first_voff = chunks[0].beg;
                    last_voff = chunks[0].end;
                    n_mapped = chunks[1].beg;
                    n_unmapped = chunks[1].end;
                } else {
                    bins.push(Bin {
                        id,
                        loffset,
                        chunks,
                    });
                }
            }
            refs.push(RefIndex {
                bins,
                ioffsets: Vec::new(),
                n_mapped,
                n_unmapped,
                first_voff,
                last_voff,
            });
        }
        let n_no_coor = if pos + 8 <= data.len() {
            read_u64(data, &mut pos)?
        } else {
            0
        };
        Ok(Self {
            is_tbi: false,
            min_shift,
            depth,
            names,
            refs,
            n_no_coor,
        })
    }

    fn parse_tbi(data: &[u8]) -> io::Result<Self> {
        let mut pos = 4usize;
        let n_ref = read_i32(data, &mut pos)? as usize;
        let _format = read_i32(data, &mut pos)?;
        let _col_seq = read_i32(data, &mut pos)?;
        let _col_beg = read_i32(data, &mut pos)?;
        let _col_end = read_i32(data, &mut pos)?;
        let _meta = read_i32(data, &mut pos)?;
        let _skip = read_i32(data, &mut pos)?;
        let l_nm = read_i32(data, &mut pos)? as usize;
        if pos + l_nm > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated TBI names"));
        }
        let names = split_nul_names(&data[pos..pos + l_nm]);
        pos += l_nm;

        let pbin = pseudo_bin_id(5);
        let mut refs = Vec::with_capacity(n_ref);
        for _ in 0..n_ref {
            let n_bin = read_i32(data, &mut pos)? as usize;
            let mut bins = Vec::with_capacity(n_bin);
            let mut n_mapped = 0u64;
            let mut n_unmapped = 0u64;
            let mut first_voff = 0u64;
            let mut last_voff = 0u64;
            for _ in 0..n_bin {
                let id = read_u32(data, &mut pos)?;
                let n_chunk = read_i32(data, &mut pos)? as usize;
                let mut chunks = Vec::with_capacity(n_chunk);
                for _ in 0..n_chunk {
                    let beg = read_u64(data, &mut pos)?;
                    let end = read_u64(data, &mut pos)?;
                    chunks.push(Chunk { beg, end });
                }
                if id == pbin && chunks.len() >= 2 {
                    first_voff = chunks[0].beg;
                    last_voff = chunks[0].end;
                    n_mapped = chunks[1].beg;
                    n_unmapped = chunks[1].end;
                } else {
                    bins.push(Bin {
                        id,
                        loffset: 0,
                        chunks,
                    });
                }
            }
            let n_intv = read_i32(data, &mut pos)? as usize;
            let mut ioffsets = Vec::with_capacity(n_intv);
            for _ in 0..n_intv {
                ioffsets.push(read_u64(data, &mut pos)?);
            }
            refs.push(RefIndex {
                bins,
                ioffsets,
                n_mapped,
                n_unmapped,
                first_voff,
                last_voff,
            });
        }
        let n_no_coor = if pos + 8 <= data.len() {
            read_u64(data, &mut pos)?
        } else {
            0
        };
        Ok(Self {
            is_tbi: true,
            min_shift: 14,
            depth: 5,
            names,
            refs,
            n_no_coor,
        })
    }

    pub fn total_records(&self) -> u64 {
        self.refs.iter().map(|r| r.n_mapped).sum::<u64>() + self.n_no_coor
    }

    /// Resolve contig name to index inside `self.refs` (using embedded names, or fallback contig map).
    pub fn resolve_tid(&self, chrom: &str, fallback_tid: Option<usize>) -> Option<usize> {
        if !self.names.is_empty() {
            self.names.iter().position(|n| n == chrom)
        } else {
            fallback_tid.filter(|&t| t < self.refs.len())
        }
    }

    /// Query merged virtual-offset chunks overlapping 0-based `[beg0, end0)` on `tid`.
    pub fn query_chunks(&self, tid: usize, beg0: i64, end0: i64) -> Vec<Chunk> {
        let Some(ri) = self.refs.get(tid) else {
            return Vec::new();
        };
        if ri.bins.is_empty() {
            return Vec::new();
        }
        let want_bins = reg2bins(beg0, end0, self.min_shift, self.depth);

        // Compute minimum offset from linear index (TBI) or finest-level loffset (CSI)
        let min_off = if self.is_tbi && !ri.ioffsets.is_empty() {
            let idx = (beg0.max(0) >> 14) as usize;
            if idx < ri.ioffsets.len() {
                ri.ioffsets[idx]
            } else {
                *ri.ioffsets.last().unwrap_or(&0)
            }
        } else {
            0u64
        };

        let mut chunks: Vec<Chunk> = Vec::new();
        for b in &ri.bins {
            if want_bins.binary_search(&b.id).is_ok() {
                for &c in &b.chunks {
                    if c.end > min_off {
                        chunks.push(Chunk {
                            beg: c.beg.max(min_off),
                            end: c.end,
                        });
                    }
                }
            }
        }
        if chunks.is_empty() {
            return chunks;
        }
        chunks.sort_unstable_by_key(|c| c.beg);
        let mut merged: Vec<Chunk> = Vec::with_capacity(chunks.len());
        for c in chunks {
            if let Some(last) = merged.last_mut() {
                if c.beg <= last.end || (c.beg >> 16) == (last.end >> 16) {
                    if c.end > last.end {
                        last.end = c.end;
                    }
                } else {
                    merged.push(c);
                }
            } else {
                merged.push(c);
            }
        }
        merged
    }
}

fn split_nul_names(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut s = 0usize;
    while s < bytes.len() {
        let e = memchr::memchr(0, &bytes[s..])
            .map(|r| s + r)
            .unwrap_or(bytes.len());
        if e > s {
            out.push(String::from_utf8_lossy(&bytes[s..e]).into_owned());
        }
        s = e + 1;
    }
    out
}

#[inline]
fn read_i32(data: &[u8], pos: &mut usize) -> io::Result<i32> {
    if *pos + 4 > data.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated i32"));
    }
    let v = i32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

#[inline]
fn read_u32(data: &[u8], pos: &mut usize) -> io::Result<u32> {
    if *pos + 4 > data.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated u32"));
    }
    let v = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

#[inline]
fn read_u64(data: &[u8], pos: &mut usize) -> io::Result<u64> {
    if *pos + 8 > data.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated u64"));
    }
    let v = u64::from_le_bytes([
        data[*pos],
        data[*pos + 1],
        data[*pos + 2],
        data[*pos + 3],
        data[*pos + 4],
        data[*pos + 5],
        data[*pos + 6],
        data[*pos + 7],
    ]);
    *pos += 8;
    Ok(v)
}

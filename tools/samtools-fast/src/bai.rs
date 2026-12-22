use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::bam::reg2bin;

pub const BAI_META_BIN: u32 = 37450;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub beg: u64,
    pub end: u64,
}

#[derive(Clone, Debug, Default)]
pub struct RefIndex {
    pub bins: BTreeMap<u32, Vec<Chunk>>,
    pub intervals: Vec<u64>,
    pub n_mapped: u64,
    pub n_unmapped: u64,
    pub ref_beg: u64,
    pub ref_end: u64,
    pub has_meta: bool,
}

#[derive(Clone, Debug)]
pub struct BaiIndex {
    pub refs: Vec<RefIndex>,
    pub n_no_coor: Option<u64>,
}

pub fn find_bai_path<P: AsRef<Path>>(bam_path: P) -> Option<PathBuf> {
    let p = bam_path.as_ref();
    let mut s = p.as_os_str().to_os_string();
    s.push(".bai");
    let cand1 = PathBuf::from(s);
    if cand1.is_file() {
        return Some(cand1);
    }
    if p.extension().and_then(|e| e.to_str()) == Some("bam") {
        let cand2 = p.with_extension("bai");
        if cand2.is_file() {
            return Some(cand2);
        }
    }
    None
}

pub fn reg2bins(beg: i32, mut end: i32) -> Vec<u32> {
    let mut out = Vec::with_capacity(64);
    if beg >= end {
        return out;
    }
    let beg = beg.max(0);
    if end > (1 << 29) {
        end = 1 << 29;
    }
    end -= 1;
    out.push(0);
    for k in (1 + (beg >> 26))..=(1 + (end >> 26)) {
        out.push(k as u32);
    }
    for k in (9 + (beg >> 23))..=(9 + (end >> 23)) {
        out.push(k as u32);
    }
    for k in (73 + (beg >> 20))..=(73 + (end >> 20)) {
        out.push(k as u32);
    }
    for k in (585 + (beg >> 17))..=(585 + (end >> 17)) {
        out.push(k as u32);
    }
    for k in (4681 + (beg >> 14))..=(4681 + (end >> 14)) {
        out.push(k as u32);
    }
    out
}

impl BaiIndex {
    pub fn read_from_path<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::with_capacity(256 * 1024, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"BAI\x01" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BAI magic (expected BAI\\x01)",
            ));
        }
        let n_ref = read_i32(&mut r)? as usize;
        let mut refs = Vec::with_capacity(n_ref);
        for _ in 0..n_ref {
            let n_bin = read_i32(&mut r)? as usize;
            let mut ridx = RefIndex::default();
            for _ in 0..n_bin {
                let bin = read_u32(&mut r)?;
                let n_chunk = read_i32(&mut r)? as usize;
                let mut chunks = Vec::with_capacity(n_chunk);
                for _ in 0..n_chunk {
                    let beg = read_u64(&mut r)?;
                    let end = read_u64(&mut r)?;
                    chunks.push(Chunk { beg, end });
                }
                if bin == BAI_META_BIN && chunks.len() >= 2 {
                    ridx.ref_beg = chunks[0].beg;
                    ridx.ref_end = chunks[0].end;
                    ridx.n_mapped = chunks[1].beg;
                    ridx.n_unmapped = chunks[1].end;
                    ridx.has_meta = true;
                } else {
                    ridx.bins.insert(bin, chunks);
                }
            }
            let n_intv = read_i32(&mut r)? as usize;
            ridx.intervals.reserve(n_intv);
            for _ in 0..n_intv {
                ridx.intervals.push(read_u64(&mut r)?);
            }
            refs.push(ridx);
        }
        let mut tail = [0u8; 8];
        let n_no_coor = match r.read_exact(&mut tail) {
            Ok(()) => Some(u64::from_le_bytes(tail)),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => None,
            Err(e) => return Err(e),
        };
        Ok(Self { refs, n_no_coor })
    }

    pub fn write_to_path<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        w.write_all(b"BAI\x01")?;
        w.write_all(&(self.refs.len() as i32).to_le_bytes())?;
        for ridx in &self.refs {
            let n_bin = ridx.bins.len() + usize::from(ridx.has_meta);
            w.write_all(&(n_bin as i32).to_le_bytes())?;
            for (&bin, chunks) in &ridx.bins {
                w.write_all(&bin.to_le_bytes())?;
                w.write_all(&(chunks.len() as i32).to_le_bytes())?;
                for c in chunks {
                    w.write_all(&c.beg.to_le_bytes())?;
                    w.write_all(&c.end.to_le_bytes())?;
                }
            }
            if ridx.has_meta {
                w.write_all(&BAI_META_BIN.to_le_bytes())?;
                w.write_all(&2i32.to_le_bytes())?;
                w.write_all(&ridx.ref_beg.to_le_bytes())?;
                w.write_all(&ridx.ref_end.to_le_bytes())?;
                w.write_all(&ridx.n_mapped.to_le_bytes())?;
                w.write_all(&ridx.n_unmapped.to_le_bytes())?;
            }
            w.write_all(&(ridx.intervals.len() as i32).to_le_bytes())?;
            for &ioff in &ridx.intervals {
                w.write_all(&ioff.to_le_bytes())?;
            }
        }
        if let Some(n_nc) = self.n_no_coor {
            w.write_all(&n_nc.to_le_bytes())?;
        }
        w.flush()
    }

    pub fn query_chunks(&self, tid: usize, beg: i32, end: i32) -> Vec<Chunk> {
        if tid >= self.refs.len() || beg >= end {
            return Vec::new();
        }
        let ridx = &self.refs[tid];
        if ridx.bins.is_empty() {
            return Vec::new();
        }
        let min_off = if ridx.intervals.is_empty() {
            0u64
        } else {
            let idx = ((beg.max(0) >> 14) as usize).min(ridx.intervals.len() - 1);
            let mut m = ridx.intervals[idx];
            if m == 0 {
                for i in (0..idx).rev() {
                    if ridx.intervals[i] != 0 {
                        m = ridx.intervals[i];
                        break;
                    }
                }
            }
            m
        };

        let bins = reg2bins(beg, end);
        let mut raw_chunks = Vec::new();
        for bin in bins {
            if let Some(cs) = ridx.bins.get(&bin) {
                for &c in cs {
                    if c.end > min_off {
                        raw_chunks.push(c);
                    }
                }
            }
        }
        if raw_chunks.is_empty() {
            return raw_chunks;
        }
        raw_chunks.sort_unstable_by_key(|c| (c.beg, c.end));

        let mut merged: Vec<Chunk> = Vec::with_capacity(raw_chunks.len());
        for c in raw_chunks {
            if let Some(last) = merged.last_mut() {
                if (c.beg >> 16) <= (last.end >> 16) {
                    if c.end > last.end {
                        last.end = c.end;
                    }
                    continue;
                }
            }
            merged.push(c);
        }
        merged
    }

    pub fn unplaced_start_voff(&self) -> u64 {
        let mut max_end = 0u64;
        for ridx in &self.refs {
            if ridx.has_meta && ridx.ref_end > max_end {
                max_end = ridx.ref_end;
            }
            for cs in ridx.bins.values() {
                for c in cs {
                    if c.end > max_end {
                        max_end = c.end;
                    }
                }
            }
        }
        max_end
    }
}

/// O(1)-per-record streaming BAI builder using a flat bin table for the active chromosome.
pub struct BaiBuilder {
    refs: Vec<RefIndex>,
    /// Reusable flat table of bins `0..37450` for `active_tid` (O(1) array indexing!).
    active_tid: i32,
    active_bins: Vec<Vec<Chunk>>,
    active_used: Vec<u32>,
    n_no_coor: u64,
    last_tid: i32,
    last_pos: i32,
    last_bin: u32,
}

impl BaiBuilder {
    pub fn new(n_ref: usize) -> Self {
        Self {
            refs: vec![RefIndex::default(); n_ref],
            active_tid: -1,
            active_bins: vec![Vec::new(); BAI_META_BIN as usize],
            active_used: Vec::with_capacity(2048),
            n_no_coor: 0,
            last_tid: -2,
            last_pos: -1,
            last_bin: u32::MAX,
        }
    }

    fn flush_active_tid(&mut self) {
        if self.active_tid < 0 {
            return;
        }
        let ridx = &mut self.refs[self.active_tid as usize];
        for &bin in &self.active_used {
            let chunks = std::mem::take(&mut self.active_bins[bin as usize]);
            if !chunks.is_empty() {
                ridx.bins.insert(bin, chunks);
            }
        }
        self.active_used.clear();
        self.active_tid = -1;
    }

    #[inline(always)]
    pub fn add_record(
        &mut self,
        tid: i32,
        pos: i32,
        end_pos: i32,
        is_unmapped: bool,
        beg_voff: u64,
        end_voff: u64,
    ) -> io::Result<()> {
        if tid < 0 {
            self.n_no_coor += 1;
            self.last_tid = i32::MAX;
            return Ok(());
        }
        if self.last_tid == i32::MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BAM is not coordinate-sorted (placed read after unplaced read)",
            ));
        }
        if tid < self.last_tid || (tid == self.last_tid && pos < self.last_pos) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "BAM is not coordinate-sorted (tid {} pos {} after tid {} pos {})",
                    tid, pos, self.last_tid, self.last_pos
                ),
            ));
        }

        if tid != self.active_tid {
            self.flush_active_tid();
            self.active_tid = tid;
        }

        let ridx = &mut self.refs[tid as usize];
        if !ridx.has_meta {
            ridx.ref_beg = beg_voff;
            ridx.has_meta = true;
        }
        ridx.ref_end = end_voff;
        if is_unmapped {
            ridx.n_unmapped += 1;
        } else {
            ridx.n_mapped += 1;
        }

        let eff_end = if is_unmapped || end_pos <= pos {
            pos + 1
        } else {
            end_pos
        };
        let bin = reg2bin(pos, eff_end) as u32;
        let bidx = bin as usize;
        let entry = &mut self.active_bins[bidx];
        if entry.is_empty() {
            self.active_used.push(bin);
            entry.push(Chunk {
                beg: beg_voff,
                end: end_voff,
            });
        } else {
            let last = entry.last_mut().unwrap();
            if (tid == self.last_tid && bin == self.last_bin)
                || (last.end >> 16) == (beg_voff >> 16)
                || last.end == beg_voff
            {
                last.end = end_voff;
            } else {
                entry.push(Chunk {
                    beg: beg_voff,
                    end: end_voff,
                });
            }
        }

        if pos >= 0 {
            let w_beg = (pos >> 14) as usize;
            let w_end = ((eff_end - 1).max(pos) >> 14) as usize;
            if ridx.intervals.len() <= w_end {
                ridx.intervals.resize(w_end + 1, 0);
            }
            for w in w_beg..=w_end {
                if ridx.intervals[w] == 0 {
                    ridx.intervals[w] = beg_voff;
                }
            }
        }

        self.last_tid = tid;
        self.last_pos = pos;
        self.last_bin = bin;
        Ok(())
    }

    pub fn finish(mut self) -> BaiIndex {
        self.flush_active_tid();
        BaiIndex {
            refs: self.refs,
            n_no_coor: Some(self.n_no_coor),
        }
    }
}

fn read_i32<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

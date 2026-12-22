use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::bam::BamHeader;

/// Parsed genomic region in 0-based half-open coordinates `[beg, end)`.
#[derive(Clone, Debug)]
pub enum Region {
    /// Placed region on `tid` covering 0-based `[beg, end)`.
    Interval { tid: usize, beg: i32, end: i32 },
    /// Unplaced unmapped reads (`*`).
    Unplaced,
}

/// Parse a samtools region string (`chr`, `chr:start`, `chr:start-end`, or `*`).
pub fn parse_region(spec: &str, hdr: &BamHeader) -> io::Result<Region> {
    if spec == "*" {
        return Ok(Region::Unplaced);
    }
    // Try exact match against full ref name first (handles chromosome names containing ':')
    if let Some(&tid) = hdr.ref_map.get(spec) {
        let len = hdr.refs[tid as usize].1 as i32;
        return Ok(Region::Interval {
            tid: tid as usize,
            beg: 0,
            end: len,
        });
    }
    let colon = spec.rfind(':').ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("region '{}' references unknown contig", spec),
        )
    })?;
    let rname = &spec[..colon];
    let coords = &spec[colon + 1..];
    let &tid = hdr.ref_map.get(rname).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown reference sequence '{}'", rname),
        )
    })?;
    let ref_len = hdr.refs[tid as usize].1 as i32;
    if coords.is_empty() {
        return Ok(Region::Interval {
            tid: tid as usize,
            beg: 0,
            end: ref_len,
        });
    }
    if let Some(dash) = coords.find('-') {
        let beg_str = coords[..dash].replace(',', "");
        let end_str = coords[dash + 1..].replace(',', "");
        let beg1: i32 = if beg_str.is_empty() {
            1
        } else {
            beg_str.parse().map_err(|_| invalid_reg(spec))?
        };
        let end1: i32 = if end_str.is_empty() {
            ref_len
        } else {
            end_str.parse().map_err(|_| invalid_reg(spec))?
        };
        let beg = (beg1 - 1).max(0);
        let end = end1.min(ref_len).max(beg);
        Ok(Region::Interval {
            tid: tid as usize,
            beg,
            end,
        })
    } else {
        let beg_str = coords.replace(',', "");
        let beg1: i32 = beg_str.parse().map_err(|_| invalid_reg(spec))?;
        let beg = (beg1 - 1).max(0);
        Ok(Region::Interval {
            tid: tid as usize,
            beg,
            end: ref_len.max(beg),
        })
    }
}

fn invalid_reg(spec: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("invalid region specification '{}'", spec),
    )
}

/// Merged, sorted 0-based half-open BED intervals indexed by `tid`.
#[derive(Clone, Debug)]
pub struct BedIntervals {
    /// For each `tid`, sorted, non-overlapping `(beg, end)` intervals.
    pub by_tid: Vec<Vec<(i32, i32)>>,
}

impl BedIntervals {
    pub fn from_path<P: AsRef<Path>>(path: P, hdr: &BamHeader) -> io::Result<Self> {
        let f = File::open(path)?;
        let r = BufReader::new(f);
        let mut by_tid: Vec<Vec<(i32, i32)>> = vec![Vec::new(); hdr.refs.len()];
        for line_res in r.lines() {
            let line = line_res?;
            let t = line.trim();
            if t.is_empty()
                || t.starts_with('#')
                || t.starts_with("track ")
                || t.starts_with("browser ")
            {
                continue;
            }
            let mut it = t.split_whitespace();
            let chr = match it.next() {
                Some(c) => c,
                None => continue,
            };
            let s_str = match it.next() {
                Some(s) => s,
                None => continue,
            };
            let beg: i32 = s_str.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("invalid BED start: {}", s_str))
            })?;
            let end: i32 = match it.next() {
                Some(e_str) => e_str.parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("invalid BED end: {}", e_str))
                })?,
                None => beg + 1,
            };
            if let Some(&tid) = hdr.ref_map.get(chr) {
                if end > beg {
                    by_tid[tid as usize].push((beg.max(0), end));
                }
            }
        }
        // Sort and merge overlapping/adjacent intervals per tid
        for ivs in &mut by_tid {
            if ivs.len() > 1 {
                ivs.sort_unstable();
                let mut merged: Vec<(i32, i32)> = Vec::with_capacity(ivs.len());
                for (b, e) in ivs.drain(..) {
                    if let Some(last) = merged.last_mut() {
                        if b <= last.1 {
                            if e > last.1 {
                                last.1 = e;
                            }
                            continue;
                        }
                    }
                    merged.push((b, e));
                }
                *ivs = merged;
            }
        }
        Ok(Self { by_tid })
    }

    /// Return true if `[beg, end)` overlaps any BED interval on `tid`.
    #[inline]
    pub fn overlaps(&self, tid: i32, beg: i32, end: i32) -> bool {
        if tid < 0 || (tid as usize) >= self.by_tid.len() || end <= beg {
            return false;
        }
        let ivs = &self.by_tid[tid as usize];
        if ivs.is_empty() {
            return false;
        }
        // First interval with interval.end > beg
        let idx = ivs.partition_point(|&(_, ie)| ie <= beg);
        idx < ivs.len() && ivs[idx].0 < end
    }

    /// Return true if 0-based position `pos` falls inside a BED interval on `tid`.
    #[allow(dead_code)]
    #[inline]
    pub fn contains_pos(&self, tid: usize, pos: i32) -> bool {
        if tid >= self.by_tid.len() {
            return false;
        }
        let ivs = &self.by_tid[tid];
        let idx = ivs.partition_point(|&(_, ie)| ie <= pos);
        idx < ivs.len() && ivs[idx].0 <= pos
    }
}

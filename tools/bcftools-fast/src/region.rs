use std::fs;
use std::io;
use std::path::Path;

use rustc_hash::FxHashMap;

#[derive(Clone, Debug)]
pub struct Region {
    pub chrom: String,
    pub beg: u64, // 1-based inclusive
    pub end: u64, // 1-based inclusive (u64::MAX for open-ended)
}

#[derive(Clone, Debug)]
pub struct RegionSet {
    pub exclude: bool,
    /// Ordered list of original regions (for indexed `-r`/`-R` queries).
    pub ordered: Vec<Region>,
    /// Per-chrom merged sorted 1-based inclusive intervals `(beg, end)` for O(log R) streaming lookup.
    by_chrom: FxHashMap<String, Vec<(u64, u64)>>,
}

impl RegionSet {
    pub fn empty() -> Self {
        Self {
            exclude: false,
            ordered: Vec::new(),
            by_chrom: FxHashMap::default(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    /// Parse comma-separated region list (optional leading `^` for target exclusion).
    pub fn parse_list(spec: &str, allow_exclude: bool) -> io::Result<Self> {
        let (exclude, body) = if allow_exclude && spec.starts_with('^') {
            (true, &spec[1..])
        } else {
            (false, spec)
        };
        let mut ordered = Vec::new();
        for tok in body.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            ordered.push(parse_single_region(t)?);
        }
        Ok(Self::from_regions(ordered, exclude))
    }

    /// Parse a regions/targets file (BED 0-based half-open if `.bed`/`.bed.gz`, else 1-based tab-delimited).
    pub fn parse_file(spec: &str, allow_exclude: bool) -> io::Result<Self> {
        let (exclude, path_str) = if allow_exclude && spec.starts_with('^') {
            (true, &spec[1..])
        } else {
            (false, spec)
        };
        let path = Path::new(path_str);
        let raw = fs::read(path)?;
        let bytes = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
            crate::bgzf::decompress_bgzf_or_gzip(&raw)?
        } else {
            raw
        };
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 region file"))?;
        let is_bed = path_str.ends_with(".bed") || path_str.ends_with(".bed.gz");
        let mut ordered = Vec::new();
        for line in text.lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') || l.starts_with("browser") || l.starts_with("track") {
                continue;
            }
            let cols: Vec<&str> = l.split('\t').collect();
            if cols.len() == 1 {
                ordered.push(parse_single_region(cols[0])?);
            } else if cols.len() == 2 {
                let pos: u64 = cols[1].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("invalid position '{}'", cols[1]))
                })?;
                ordered.push(Region {
                    chrom: cols[0].to_string(),
                    beg: pos,
                    end: pos,
                });
            } else {
                let raw_beg: u64 = cols[1].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("invalid start '{}'", cols[1]))
                })?;
                let end: u64 = cols[2].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("invalid end '{}'", cols[2]))
                })?;
                let beg = if is_bed { raw_beg + 1 } else { raw_beg };
                ordered.push(Region {
                    chrom: cols[0].to_string(),
                    beg: beg.max(1),
                    end,
                });
            }
        }
        Ok(Self::from_regions(ordered, exclude))
    }

    pub fn from_regions(ordered: Vec<Region>, exclude: bool) -> Self {
        let mut by_chrom: FxHashMap<String, Vec<(u64, u64)>> = FxHashMap::default();
        for r in &ordered {
            by_chrom.entry(r.chrom.clone()).or_default().push((r.beg, r.end));
        }
        for ivs in by_chrom.values_mut() {
            ivs.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ivs.len());
            for &(b, e) in ivs.iter() {
                if let Some(last) = merged.last_mut() {
                    if b <= last.1.saturating_add(1) {
                        if e > last.1 {
                            last.1 = e;
                        }
                    } else {
                        merged.push((b, e));
                    }
                } else {
                    merged.push((b, e));
                }
            }
            *ivs = merged;
        }
        Self {
            exclude,
            ordered,
            by_chrom,
        }
    }

    /// Check whether a variant on `chrom` spanning 1-based inclusive `[pos, end_pos]` matches this set.
    #[inline]
    pub fn matches(&self, chrom: &str, pos: u64, end_pos: u64) -> bool {
        let hit = if let Some(ivs) = self.by_chrom.get(chrom) {
            // Binary search for first interval with end >= pos
            let idx = ivs.partition_point(|&(_, e)| e < pos);
            idx < ivs.len() && ivs[idx].0 <= end_pos
        } else {
            false
        };
        if self.exclude { !hit } else { hit }
    }

    /// Check whether a variant matches by start position only (used for target exact overlap).
    #[inline]
    pub fn matches_bytes(&self, chrom: &[u8], pos: u64, end_pos: u64) -> bool {
        match std::str::from_utf8(chrom) {
            Ok(c) => self.matches(c, pos, end_pos),
            Err(_) => self.exclude,
        }
    }
}

pub fn parse_single_region(s: &str) -> io::Result<Region> {
    if let Some(colon) = s.rfind(':') {
        let chrom = &s[..colon];
        let coord = &s[colon + 1..];
        if coord.is_empty() {
            return Ok(Region {
                chrom: chrom.to_string(),
                beg: 1,
                end: u64::MAX,
            });
        }
        if let Some(dash) = coord.find('-') {
            let b_str = &coord[..dash];
            let e_str = &coord[dash + 1..];
            let beg = if b_str.is_empty() {
                1
            } else {
                b_str.parse::<u64>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("invalid region '{}'", s))
                })?
            };
            let end = if e_str.is_empty() {
                u64::MAX
            } else {
                e_str.parse::<u64>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("invalid region '{}'", s))
                })?
            };
            Ok(Region {
                chrom: chrom.to_string(),
                beg: beg.max(1),
                end,
            })
        } else {
            let pos = coord.parse::<u64>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("invalid region '{}'", s))
            })?;
            Ok(Region {
                chrom: chrom.to_string(),
                beg: pos.max(1),
                end: pos.max(1),
            })
        }
    } else {
        Ok(Region {
            chrom: s.to_string(),
            beg: 1,
            end: u64::MAX,
        })
    }
}

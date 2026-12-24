use crate::seqio;
use crate::simd::MmapFile;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;

pub const INDEX_MAGIC: &[u8; 8] = b"SNAPFAST";
pub const INDEX_VERSION: u32 = 2;
pub const EMPTY_SLOT: u64 = u64::MAX;
pub const OVERFLOW_BIT: u32 = 1u32 << 31;
pub const VAL_MASK: u32 = 0x7FFF_FFFF;

#[inline]
pub fn hash_seed(key: u64) -> u64 {
    let mut x = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn fastrange(h: u64, n: usize) -> usize {
    (((h as u128).wrapping_mul(n as u128)) >> 64) as usize
}

#[derive(Clone)]
pub struct ChromInfo {
    pub name: String,
    pub start: u64,
    pub len: u64,
}

enum IndexBacking {
    Owned {
        genome: Vec<u8>,
        slots: Vec<u64>,
        overflow: Vec<u32>,
    },
    Mapped {
        mmap: Arc<MmapFile>,
        genome_off: usize,
        genome_len: usize,
        slots_off: usize,
        slots_len: usize,
        overflow_off: usize,
        overflow_len: usize,
    },
}

pub struct GenomeIndex {
    pub seed_size: usize,
    pub padding: usize,
    pub chroms: Vec<ChromInfo>,
    pub table_size: usize,
    pub num_entries: u64,
    pub num_hits: u64,
    backing: IndexBacking,
}

impl GenomeIndex {
    #[inline]
    pub fn genome(&self) -> &[u8] {
        match &self.backing {
            IndexBacking::Owned { genome, .. } => genome.as_slice(),
            IndexBacking::Mapped { mmap, genome_off, genome_len, .. } => {
                &mmap.as_slice()[*genome_off..*genome_off + *genome_len]
            }
        }
    }

    #[inline]
    pub fn slots(&self) -> &[u64] {
        match &self.backing {
            IndexBacking::Owned { slots, .. } => slots.as_slice(),
            IndexBacking::Mapped { mmap, slots_off, slots_len, .. } => {
                let s = &mmap.as_slice()[*slots_off..*slots_off + (*slots_len * 8)];
                unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u64, *slots_len) }
            }
        }
    }

    #[inline]
    pub fn overflow(&self) -> &[u32] {
        match &self.backing {
            IndexBacking::Owned { overflow, .. } => overflow.as_slice(),
            IndexBacking::Mapped { mmap, overflow_off, overflow_len, .. } => {
                if *overflow_len == 0 {
                    return &[];
                }
                let s = &mmap.as_slice()[*overflow_off..*overflow_off + (*overflow_len * 4)];
                unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u32, *overflow_len) }
            }
        }
    }

    #[inline(always)]
    pub fn lookup_raw<'a>(slots: &'a [u64], overflow: &'a [u32], mut idx: usize, tag: u32) -> SeedHits<'a> {
        let n = slots.len();
        loop {
            let s = unsafe { *slots.get_unchecked(idx) };
            if s == EMPTY_SLOT {
                return SeedHits::Empty;
            }
            if (s >> 32) as u32 == tag {
                let low = s as u32;
                if low & OVERFLOW_BIT == 0 {
                    return SeedHits::Single(low as u64);
                } else {
                    let off = (low & VAL_MASK) as usize;
                    let cnt = unsafe { *overflow.get_unchecked(off) } as usize;
                    return SeedHits::Multi(unsafe { overflow.get_unchecked(off + 1..off + 1 + cnt) });
                }
            }
            idx += 1;
            if idx == n {
                idx = 0;
            }
        }
    }

    #[inline]
    pub fn lookup(&self, key: u64) -> SeedHits<'_> {
        let slots = self.slots();
        let h = hash_seed(key);
        let tag = (h >> 32) as u32;
        let idx = fastrange(h, slots.len());
        Self::lookup_raw(slots, self.overflow(), idx, tag)
    }

    #[inline]
    pub fn locate(&self, pos: u64) -> Option<(usize, u64)> {
        if self.chroms.len() == 1 {
            let c = &self.chroms[0];
            return if pos >= c.start && pos < c.start + c.len {
                Some((0, pos - c.start))
            } else {
                None
            };
        }
        let idx = self.chroms.partition_point(|c| c.start + c.len <= pos);
        let c = self.chroms.get(idx)?;
        if pos >= c.start && pos < c.start + c.len {
            Some((idx, pos - c.start))
        } else {
            None
        }
    }

    pub fn build(
        fasta: &Path,
        seed_size: usize,
        slack: f64,
        padding: usize,
        term_chars: &str,
        break_on_space: bool,
        threads: usize,
    ) -> io::Result<Self> {
        let raw_chroms = seqio::read_fasta_chroms(fasta, term_chars, break_on_space)?;
        if raw_chroms.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "no sequences found in FASTA"));
        }

        let mut genome = Vec::new();
        let mut chroms = Vec::with_capacity(raw_chroms.len());
        for (name, seq) in raw_chroms {
            if !chroms.is_empty() && padding > 0 {
                genome.resize(genome.len() + padding, 4);
            }
            let start = genome.len() as u64;
            let len = seq.len() as u64;
            genome.extend_from_slice(&seq);
            chroms.push(ChromInfo { name, start, len });
        }
        if padding > 0 {
            genome.resize(genome.len() + padding, 4);
        }

        let genome_len = genome.len();
        let seed_mask = if seed_size == 32 { u64::MAX } else { (1u64 << (2 * seed_size)) - 1 };

        let n_parts = if genome_len < 200_000 || threads <= 1 {
            1usize
        } else {
            threads.clamp(2, 16).next_power_of_two()
        };
        let part_mask = (n_parts - 1) as u64;

        let part_results: Vec<(Vec<(u64, u32)>, Vec<(u64, Vec<u32>)>)> = thread::scope(|scope| {
            let genome_ref = &genome;
            let handles: Vec<_> = (0..n_parts)
                .map(|pid| {
                    scope.spawn(move || {
                        let pid_u64 = pid as u64;
                        let mut singles: HashMap<u64, u32> = HashMap::new();
                        let mut multis: HashMap<u64, Vec<u32>> = HashMap::new();

                        let mut key: u64 = 0;
                        let mut valid: usize = 0;
                        for (pos, &code) in genome_ref.iter().enumerate() {
                            if code < 4 {
                                key = ((key << 2) | (code as u64)) & seed_mask;
                                valid += 1;
                                if valid >= seed_size {
                                    let h = hash_seed(key);
                                    if (h & part_mask) == pid_u64 {
                                        let seed_pos = (pos + 1 - seed_size) as u32;
                                        if let Some(v) = multis.get_mut(&key) {
                                            v.push(seed_pos);
                                        } else if let Some(first) = singles.remove(&key) {
                                            multis.insert(key, vec![first, seed_pos]);
                                        } else {
                                            singles.insert(key, seed_pos);
                                        }
                                    }
                                }
                            } else {
                                valid = 0;
                                key = 0;
                            }
                        }

                        let mut s_vec: Vec<(u64, u32)> = singles.into_iter().collect();
                        s_vec.sort_unstable_by_key(|&(k, _)| k);
                        let mut m_vec: Vec<(u64, Vec<u32>)> = multis.into_iter().collect();
                        m_vec.sort_unstable_by_key(|(k, _)| *k);
                        (s_vec, m_vec)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut num_entries = 0u64;
        let mut num_hits = 0u64;
        for (s_vec, m_vec) in &part_results {
            num_entries += (s_vec.len() + m_vec.len()) as u64;
            num_hits += s_vec.len() as u64;
            for (_, v) in m_vec {
                num_hits += v.len() as u64;
            }
        }

        let slack_factor = 1.0 + slack.clamp(0.15, 2.0);
        let table_size = ((num_entries as f64) * slack_factor).ceil() as usize;
        let table_size = table_size.max(16);

        let mut slots = vec![EMPTY_SLOT; table_size];
        let mut overflow: Vec<u32> = Vec::new();

        for (s_vec, m_vec) in part_results {
            for (k, pos) in s_vec {
                let h = hash_seed(k);
                let tag = (h >> 32) as u64;
                let mut idx = fastrange(h, table_size);
                while slots[idx] != EMPTY_SLOT {
                    idx += 1;
                    if idx == table_size { idx = 0; }
                }
                slots[idx] = (tag << 32) | ((pos & VAL_MASK) as u64);
            }
            for (k, mut positions) in m_vec {
                positions.sort_unstable();
                let off = overflow.len() as u32;
                overflow.push(positions.len() as u32);
                overflow.extend_from_slice(&positions);
                let h = hash_seed(k);
                let tag = (h >> 32) as u64;
                let mut idx = fastrange(h, table_size);
                while slots[idx] != EMPTY_SLOT {
                    idx += 1;
                    if idx == table_size { idx = 0; }
                }
                slots[idx] = (tag << 32) | ((OVERFLOW_BIT | (off & VAL_MASK)) as u64);
            }
        }

        Ok(Self {
            seed_size,
            padding,
            chroms,
            table_size,
            num_entries,
            num_hits,
            backing: IndexBacking::Owned { genome, slots, overflow },
        })
    }

    pub fn save(&self, out_dir: &Path) -> io::Result<()> {
        fs::create_dir_all(out_dir)?;
        let path = out_dir.join("snap_fast.idx");
        let mut w = BufWriter::with_capacity(4 << 20, File::create(path)?);
        let genome = self.genome();
        let slots = self.slots();
        let overflow = self.overflow();

        let mut pos = 0usize;
        w.write_all(INDEX_MAGIC)?; pos += 8;
        w.write_all(&INDEX_VERSION.to_le_bytes())?; pos += 4;
        w.write_all(&(self.seed_size as u32).to_le_bytes())?; pos += 4;
        w.write_all(&(self.chroms.len() as u32).to_le_bytes())?; pos += 4;
        w.write_all(&(self.padding as u32).to_le_bytes())?; pos += 4;
        w.write_all(&(genome.len() as u64).to_le_bytes())?; pos += 8;
        w.write_all(&(self.table_size as u64).to_le_bytes())?; pos += 8;
        w.write_all(&(overflow.len() as u64).to_le_bytes())?; pos += 8;
        w.write_all(&self.num_entries.to_le_bytes())?; pos += 8;
        w.write_all(&self.num_hits.to_le_bytes())?; pos += 8;

        for c in &self.chroms {
            let nb = c.name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes())?; pos += 4;
            w.write_all(nb)?; pos += nb.len();
            w.write_all(&c.start.to_le_bytes())?; pos += 8;
            w.write_all(&c.len.to_le_bytes())?; pos += 8;
        }

        let pad_g = (8 - (pos & 7)) & 7;
        if pad_g > 0 { w.write_all(&vec![0u8; pad_g])?; pos += pad_g; }
        w.write_all(genome)?; pos += genome.len();

        let pad_s = (8 - (pos & 7)) & 7;
        if pad_s > 0 { w.write_all(&vec![0u8; pad_s])?; pos += pad_s; }
        let slots_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(slots.as_ptr() as *const u8, slots.len() * 8)
        };
        w.write_all(slots_bytes)?; pos += slots_bytes.len();

        if !overflow.is_empty() {
            let pad_o = (4 - (pos & 3)) & 3;
            if pad_o > 0 { w.write_all(&vec![0u8; pad_o])?; }
            let ov_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(overflow.as_ptr() as *const u8, overflow.len() * 4)
            };
            w.write_all(ov_bytes)?;
        }
        w.flush()
    }

    pub fn load(index_dir: &Path) -> io::Result<Self> {
        let path = index_dir.join("snap_fast.idx");
        let mmap = Arc::new(MmapFile::open(&path)?);
        let data = mmap.as_slice();
        if data.len() < 64 || &data[0..8] != INDEX_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid snap-fast index magic in {}", path.display()),
            ));
        }

        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let u64_at = |off: usize| -> u64 {
            u64::from_le_bytes([
                data[off], data[off + 1], data[off + 2], data[off + 3],
                data[off + 4], data[off + 5], data[off + 6], data[off + 7],
            ])
        };

        let ver = u32_at(8);
        if ver != INDEX_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported index version {ver} (expected {INDEX_VERSION})"),
            ));
        }
        let seed_size = u32_at(12) as usize;
        let num_chroms = u32_at(16) as usize;
        let padding = u32_at(20) as usize;
        let genome_len = u64_at(24) as usize;
        let table_size = u64_at(32) as usize;
        let overflow_len = u64_at(40) as usize;
        let num_entries = u64_at(48);
        let num_hits = u64_at(56);

        let mut pos = 64usize;
        let mut chroms = Vec::with_capacity(num_chroms);
        for _ in 0..num_chroms {
            let nlen = u32_at(pos) as usize;
            pos += 4;
            let name = String::from_utf8(data[pos..pos + nlen].to_vec())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 chrom name"))?;
            pos += nlen;
            let start = u64_at(pos);
            let len = u64_at(pos + 8);
            pos += 16;
            chroms.push(ChromInfo { name, start, len });
        }

        pos = (pos + 7) & !7;
        let genome_off = pos;
        pos += genome_len;

        pos = (pos + 7) & !7;
        let slots_off = pos;
        pos += table_size * 8;

        pos = (pos + 3) & !3;
        let overflow_off = pos;

        if overflow_off + overflow_len * 4 > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated snap-fast index"));
        }

        Ok(Self {
            seed_size,
            padding,
            chroms,
            table_size,
            num_entries,
            num_hits,
            backing: IndexBacking::Mapped {
                mmap,
                genome_off,
                genome_len,
                slots_off,
                slots_len: table_size,
                overflow_off,
                overflow_len,
            },
        })
    }
}

pub enum SeedHits<'a> {
    Empty,
    Single(u64),
    Multi(&'a [u32]),
}

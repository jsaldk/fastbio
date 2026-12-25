use crate::seq::{base_to_2bit_u8, SeqReader};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::raw::{c_int, c_void};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"GMF1\0\0\0\0";
const VERSION: u32 = 1;
const EMPTY_KEY: u32 = u32::MAX;

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

struct MmapRegion {
    ptr: *const u8,
    len: usize,
}

// SAFETY: Mapping is immutable (PROT_READ | MAP_PRIVATE) for the lifetime of GenomeIndex.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

enum IndexBacking {
    Owned {
        ht_keys: Vec<u32>,
        ht_meta: Vec<u64>,
    },
    Mapped {
        _mmap: MmapRegion,
        keys_ptr: *const u8,
        meta_ptr: *const u8,
    },
}

// SAFETY: Mapped pointers point into immutable _mmap owned by this enum.
unsafe impl Send for IndexBacking {}
unsafe impl Sync for IndexBacking {}

#[derive(Clone, Debug)]
pub struct ChromInfo {
    pub name: String,
    pub offset: u32,
    pub len: u32,
    pub circular: bool,
}

pub struct GenomeIndex {
    pub k: usize,
    pub sampling: usize,
    pub chroms: Vec<ChromInfo>,
    pub genome: Vec<u8>,
    pub ht_mask: usize,
    backing: IndexBacking,
    pub positions: Vec<u32>,
    pub kmer_mask: u32,
}

#[inline(always)]
fn hash_kmer(k: u32) -> usize {
    let x = k.wrapping_mul(0x9E37_79B1u32);
    (x ^ (x >> 16)) as usize
}

pub fn index_file_path(dir: &Path, db: &str) -> PathBuf {
    dir.join(db).join(format!("{db}.gmf"))
}

/// Stable LSD radix sort on `pair.0` (k-mer, up to `2*k <= 30` bits).
/// Because input pairs are collected in ascending genomic position order,
/// stability guarantees exact `(kmer, pos)` ascending order in O(N) time.
fn radix_sort_pairs_by_kmer(pairs: &mut Vec<(u32, u32)>, k: usize) {
    let n = pairs.len();
    if n < 256 {
        pairs.sort_unstable_by_key(|&(km, pos)| (km, pos));
        return;
    }
    const RADIX_BITS: usize = 10;
    const RADIX: usize = 1 << RADIX_BITS;
    const MASK: u32 = (RADIX - 1) as u32;
    let passes = (2 * k).div_ceil(RADIX_BITS);

    let mut tmp: Vec<(u32, u32)> = vec![(0, 0); n];
    let mut counts = [0usize; RADIX];

    for pass in 0..passes {
        let shift = pass * RADIX_BITS;
        counts.fill(0);
        for &(km, _) in pairs.iter() {
            counts[((km >> shift) & MASK) as usize] += 1;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &p in pairs.iter() {
            let b = ((p.0 >> shift) & MASK) as usize;
            let dst = counts[b];
            counts[b] = dst + 1;
            tmp[dst] = p;
        }
        std::mem::swap(pairs, &mut tmp);
    }
}

impl GenomeIndex {
    pub fn build(fasta_files: &[PathBuf], k: usize, sampling: usize) -> Result<Self, String> {
        if !(8..=15).contains(&k) {
            return Err(format!("kmer size must be in 8..=15, got {k}"));
        }
        let sampling = sampling.max(1);
        let kmer_mask = if k == 16 { u32::MAX } else { (1u32 << (2 * k)) - 1 };

        let mut chroms = Vec::new();
        let mut genome = Vec::new();

        for path in fasta_files {
            let f = File::open(path)
                .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            let mut reader = SeqReader::new(f);
            while let Some(rec) = reader
                .next_record()
                .map_err(|e| format!("failed reading {}: {e}", path.display()))?
            {
                if rec.seq.is_empty() {
                    continue;
                }
                let offset = genome.len() as u32;
                let len = rec.seq.len() as u32;
                genome.extend_from_slice(&rec.seq);
                genome.push(b'N');
                chroms.push(ChromInfo {
                    name: rec.name,
                    offset,
                    len,
                    circular: false,
                });
            }
        }

        if chroms.is_empty() {
            return Err("no sequences found in input FASTA".to_string());
        }

        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(genome.len() / sampling + 1);
        for c in &chroms {
            let start = c.offset as usize;
            let end = start + c.len as usize;
            let seq = &genome[start..end];
            if seq.len() < k {
                continue;
            }
            let mut cur: u32 = 0;
            let mut valid: usize = 0;
            for (i, &b) in seq.iter().enumerate() {
                let code = base_to_2bit_u8(b);
                if code < 4 {
                    cur = ((cur << 2) | (code as u32)) & kmer_mask;
                    valid += 1;
                    if valid >= k {
                        let p = i + 1 - k;
                        if p.is_multiple_of(sampling) {
                            pairs.push((cur, (start + p) as u32));
                        }
                    }
                } else {
                    cur = 0;
                    valid = 0;
                }
            }
        }

        radix_sort_pairs_by_kmer(&mut pairs, k);

        let mut positions = Vec::with_capacity(pairs.len());
        let mut unique_count: usize = 0;
        let mut i = 0;
        while i < pairs.len() {
            let km = pairs[i].0;
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == km {
                j += 1;
            }
            unique_count += 1;
            i = j;
        }

        let target_slots = (unique_count.max(16) * 2).next_power_of_two();
        let ht_mask = target_slots - 1;
        let mut ht_keys = vec![EMPTY_KEY; target_slots];
        let mut ht_meta = vec![0u64; target_slots];

        i = 0;
        while i < pairs.len() {
            let km = pairs[i].0;
            let start_pos = positions.len() as u32;
            let mut j = i;
            while j < pairs.len() && pairs[j].0 == km {
                positions.push(pairs[j].1);
                j += 1;
            }
            let count = (j - i) as u32;
            let mut slot = hash_kmer(km) & ht_mask;
            while ht_keys[slot] != EMPTY_KEY {
                slot = (slot + 1) & ht_mask;
            }
            ht_keys[slot] = km;
            ht_meta[slot] = ((start_pos as u64) << 32) | (count as u64);
            i = j;
        }

        Ok(Self {
            k,
            sampling,
            chroms,
            genome,
            ht_mask,
            backing: IndexBacking::Owned { ht_keys, ht_meta },
            positions,
            kmer_mask,
        })
    }

    pub fn save(&self, dir: &Path, db: &str) -> Result<PathBuf, String> {
        let (ht_keys, ht_meta) = match &self.backing {
            IndexBacking::Owned { ht_keys, ht_meta } => (ht_keys, ht_meta),
            IndexBacking::Mapped { .. } => {
                return Err("cannot save a memory-mapped index".to_string());
            }
        };
        let db_dir = dir.join(db);
        std::fs::create_dir_all(&db_dir)
            .map_err(|e| format!("failed to create {}: {e}", db_dir.display()))?;
        let out_path = index_file_path(dir, db);
        let f = File::create(&out_path)
            .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);

        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.sampling as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.chroms.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.genome.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(ht_keys.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.positions.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;

        for c in &self.chroms {
            let nb = c.name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(nb).map_err(|e| e.to_string())?;
            w.write_all(&c.offset.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&c.len.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&[u8::from(c.circular)]).map_err(|e| e.to_string())?;
        }

        w.flush().map_err(|e| e.to_string())?;
        let mut f = w.into_inner().map_err(|e| e.to_string())?;
        f.write_all(&self.genome).map_err(|e| e.to_string())?;
        write_u32_slice(&mut f, ht_keys).map_err(|e| e.to_string())?;
        write_u64_slice(&mut f, ht_meta).map_err(|e| e.to_string())?;
        write_u32_slice(&mut f, &self.positions).map_err(|e| e.to_string())?;
        Ok(out_path)
    }

    pub fn load(dir: &Path, db: &str) -> Result<Self, String> {
        let path = index_file_path(dir, db);
        let f = File::open(&path)
            .map_err(|e| format!("failed to open index {}: {e}", path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("failed to stat {}: {e}", path.display()))?
            .len() as usize;
        let mut r = BufReader::with_capacity(64 * 1024, f);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != MAGIC {
            return Err(format!("invalid index magic in {}", path.display()));
        }
        let ver = read_u32(&mut r).map_err(|e| e.to_string())?;
        if ver != VERSION {
            return Err(format!("unsupported index version {ver}"));
        }
        let k = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let sampling = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let n_chroms = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let genome_len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;
        let ht_len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;
        let pos_len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;

        if ht_len == 0 || !ht_len.is_power_of_two() {
            return Err(format!(
                "corrupt index hash table size {ht_len} in {}",
                path.display()
            ));
        }

        let mut chroms = Vec::with_capacity(n_chroms);
        for _ in 0..n_chroms {
            let nlen = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
            let mut nbuf = vec![0u8; nlen];
            r.read_exact(&mut nbuf).map_err(|e| e.to_string())?;
            let name = String::from_utf8_lossy(&nbuf).into_owned();
            let offset = read_u32(&mut r).map_err(|e| e.to_string())?;
            let len = read_u32(&mut r).map_err(|e| e.to_string())?;
            let mut circ = [0u8; 1];
            r.read_exact(&mut circ).map_err(|e| e.to_string())?;
            chroms.push(ChromInfo {
                name,
                offset,
                len,
                circular: circ[0] != 0,
            });
        }

        let header_end = r.stream_position().map_err(|e| e.to_string())? as usize;
        let keys_off = header_end
            .checked_add(genome_len)
            .ok_or("index size overflow")?;
        let keys_bytes = ht_len.checked_mul(4).ok_or("index size overflow")?;
        let meta_off = keys_off
            .checked_add(keys_bytes)
            .ok_or("index size overflow")?;
        let meta_bytes = ht_len.checked_mul(8).ok_or("index size overflow")?;
        let pos_off = meta_off
            .checked_add(meta_bytes)
            .ok_or("index size overflow")?;
        let pos_bytes = pos_len.checked_mul(4).ok_or("index size overflow")?;
        let expected_end = pos_off
            .checked_add(pos_bytes)
            .ok_or("index size overflow")?;

        if file_len < expected_end {
            return Err(format!(
                "truncated index {} (got {file_len}, need {expected_end})",
                path.display()
            ));
        }

        let mut genome = vec![0u8; genome_len];
        r.read_exact(&mut genome).map_err(|e| e.to_string())?;

        // Zero-copy mmap for ht_keys & ht_meta (87% of file size; lazy-paged via OS page cache).
        let mut f = r.into_inner();
        let mmap_ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                file_len,
                PROT_READ,
                MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        let backing = if mmap_ptr != MAP_FAILED && !mmap_ptr.is_null() {
            let base = mmap_ptr as *const u8;
            IndexBacking::Mapped {
                _mmap: MmapRegion {
                    ptr: base,
                    len: file_len,
                },
                keys_ptr: unsafe { base.add(keys_off) },
                meta_ptr: unsafe { base.add(meta_off) },
            }
        } else {
            f.seek(SeekFrom::Start(keys_off as u64))
                .map_err(|e| e.to_string())?;
            let ht_keys = read_u32_vec(&mut f, ht_len).map_err(|e| e.to_string())?;
            let ht_meta = read_u64_vec(&mut f, ht_len).map_err(|e| e.to_string())?;
            IndexBacking::Owned { ht_keys, ht_meta }
        };

        f.seek(SeekFrom::Start(pos_off as u64))
            .map_err(|e| e.to_string())?;
        let positions = read_u32_vec(&mut f, pos_len).map_err(|e| e.to_string())?;

        let kmer_mask = if k == 16 { u32::MAX } else { (1u32 << (2 * k)) - 1 };
        Ok(Self {
            k,
            sampling,
            chroms,
            genome,
            ht_mask: ht_len - 1,
            backing,
            positions,
            kmer_mask,
        })
    }

    #[inline(always)]
    pub fn lookup(&self, kmer: u32) -> &[u32] {
        let mut slot = hash_kmer(kmer) & self.ht_mask;
        match &self.backing {
            IndexBacking::Mapped {
                keys_ptr, meta_ptr, ..
            } => loop {
                // SAFETY: slot <= ht_mask < ht_len and keys_ptr/meta_ptr cover ht_len entries.
                // read_unaligned handles any byte offset in GMF1 files soundly.
                let key = unsafe {
                    u32::from_le(std::ptr::read_unaligned(
                        keys_ptr.add(slot * 4) as *const u32,
                    ))
                };
                if key == kmer {
                    let meta = unsafe {
                        u64::from_le(std::ptr::read_unaligned(
                            meta_ptr.add(slot * 8) as *const u64,
                        ))
                    };
                    let off = (meta >> 32) as usize;
                    let cnt = (meta & 0xFFFF_FFFF) as usize;
                    return &self.positions[off..off + cnt];
                }
                if key == EMPTY_KEY {
                    return &[];
                }
                slot = (slot + 1) & self.ht_mask;
            },
            IndexBacking::Owned { ht_keys, ht_meta } => loop {
                let key = unsafe { *ht_keys.get_unchecked(slot) };
                if key == kmer {
                    let meta = unsafe { *ht_meta.get_unchecked(slot) };
                    let off = (meta >> 32) as usize;
                    let cnt = (meta & 0xFFFF_FFFF) as usize;
                    return &self.positions[off..off + cnt];
                }
                if key == EMPTY_KEY {
                    return &[];
                }
                slot = (slot + 1) & self.ht_mask;
            },
        }
    }

    #[inline]
    pub fn locate_chrom(&self, pos: u32) -> Option<usize> {
        let n = self.chroms.len();
        if n <= 16 {
            for (i, c) in self.chroms.iter().enumerate() {
                if pos < c.offset {
                    return None;
                }
                if pos < c.offset + c.len {
                    return Some(i);
                }
            }
            return None;
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            let c = &self.chroms[mid];
            if pos < c.offset {
                hi = mid;
            } else if pos >= c.offset + c.len {
                lo = mid + 1;
            } else {
                return Some(mid);
            }
        }
        None
    }
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn write_u32_slice<W: Write>(w: &mut W, s: &[u32]) -> std::io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes)
}

fn write_u64_slice<W: Write>(w: &mut W, s: &[u64]) -> std::io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) };
    w.write_all(bytes)
}

fn read_u32_vec<R: Read>(r: &mut R, len: usize) -> std::io::Result<Vec<u32>> {
    let mut v = vec![0u32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn read_u64_vec<R: Read>(r: &mut R, len: usize) -> std::io::Result<Vec<u64>> {
    let mut v = vec![0u64; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 8) };
    r.read_exact(bytes)?;
    Ok(v)
}

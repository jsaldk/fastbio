//! Compact, strictly sorted, deterministic binary KMC database (`<prefix>.kmc_pre` + `<prefix>.kmc_suf`).
//!
//! Format (`KMCF` v1):
//! - `<prefix>.kmc_pre`: 80-byte little-endian metadata header + `[u64; 257]` cumulative
//!   256-bucket prefix offsets (2,136 bytes total). No timestamps or volatile metadata.
//! - `<prefix>.kmc_suf`: 16-byte header (`b"KMCS"`, version=1, distinct_kmers) +
//!   strictly ascending k-mer keys (`u64` if `k <= 31`, `u128` if `32 <= k <= 64`) +
//!   contiguous counts (`u32` or `u64` when `FLAG_COUNT64` is set).

use crate::seqio::MmapFile;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const PRE_MAGIC: &[u8; 4] = b"KMCF";
pub const SUF_MAGIC: &[u8; 4] = b"KMCS";
pub const DB_VERSION: u32 = 1;
pub const NUM_BUCKETS: usize = 256;

pub const FLAG_CANONICAL: u32 = 1 << 0;
pub const FLAG_WIDE128: u32 = 1 << 1;
pub const FLAG_COUNT64: u32 = 1 << 2;

pub const PRE_HEADER_BYTES: usize = 80;
pub const PRE_TOTAL_BYTES: usize = PRE_HEADER_BYTES + (NUM_BUCKETS + 1) * 8;
pub const SUF_HEADER_BYTES: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbMeta {
    pub k: u32,
    pub flags: u32,
    pub min_count: u64,
    pub max_count: u64,
    pub max_counter: u64,
    pub distinct_kmers: u64,
    pub total_kmers: u64,
    pub below_min: u64,
    pub above_max: u64,
    pub bucket_offsets: [u64; NUM_BUCKETS + 1],
}

impl DbMeta {
    #[inline]
    pub fn canonical(&self) -> bool {
        (self.flags & FLAG_CANONICAL) != 0
    }

    #[inline]
    pub fn wide128(&self) -> bool {
        (self.flags & FLAG_WIDE128) != 0
    }

    #[inline]
    pub fn count64(&self) -> bool {
        (self.flags & FLAG_COUNT64) != 0
    }

    pub fn encode(&self) -> [u8; PRE_TOTAL_BYTES] {
        let mut buf = [0u8; PRE_TOTAL_BYTES];
        buf[0..4].copy_from_slice(PRE_MAGIC);
        buf[4..8].copy_from_slice(&DB_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&self.k.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.min_count.to_le_bytes());
        buf[24..32].copy_from_slice(&self.max_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.max_counter.to_le_bytes());
        buf[40..48].copy_from_slice(&self.distinct_kmers.to_le_bytes());
        buf[48..56].copy_from_slice(&self.total_kmers.to_le_bytes());
        buf[56..64].copy_from_slice(&self.below_min.to_le_bytes());
        buf[64..72].copy_from_slice(&self.above_max.to_le_bytes());
        buf[72..80].copy_from_slice(&0u64.to_le_bytes());
        for (i, &off) in self.bucket_offsets.iter().enumerate() {
            let s = PRE_HEADER_BYTES + i * 8;
            buf[s..s + 8].copy_from_slice(&off.to_le_bytes());
        }
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != PRE_TOTAL_BYTES {
            return Err(format!(
                "corrupted .kmc_pre: expected {} bytes, got {}",
                PRE_TOTAL_BYTES,
                bytes.len()
            ));
        }
        if &bytes[0..4] != PRE_MAGIC {
            return Err("corrupted or unsupported .kmc_pre magic (expected KMCF v1)".into());
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != DB_VERSION {
            return Err(format!("unsupported .kmc_pre version {ver}"));
        }
        let k = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if k == 0 || k > 64 {
            return Err(format!("invalid k={k} in .kmc_pre"));
        }
        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let min_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let max_count = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let max_counter = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let distinct_kmers = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
        let total_kmers = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
        let below_min = u64::from_le_bytes(bytes[56..64].try_into().unwrap());
        let above_max = u64::from_le_bytes(bytes[64..72].try_into().unwrap());

        let mut bucket_offsets = [0u64; NUM_BUCKETS + 1];
        for i in 0..=NUM_BUCKETS {
            let s = PRE_HEADER_BYTES + i * 8;
            bucket_offsets[i] = u64::from_le_bytes(bytes[s..s + 8].try_into().unwrap());
        }
        if bucket_offsets[0] != 0 || bucket_offsets[NUM_BUCKETS] != distinct_kmers {
            return Err("corrupted .kmc_pre: inconsistent bucket_offsets".into());
        }
        for i in 0..NUM_BUCKETS {
            if bucket_offsets[i] > bucket_offsets[i + 1] {
                return Err("corrupted .kmc_pre: non-monotonic bucket_offsets".into());
            }
        }

        Ok(Self {
            k,
            flags,
            min_count,
            max_count,
            max_counter,
            distinct_kmers,
            total_kmers,
            below_min,
            above_max,
            bucket_offsets,
        })
    }
}

pub fn db_paths(prefix: &str) -> (PathBuf, PathBuf) {
    let base = prefix
        .strip_suffix(".kmc_pre")
        .or_else(|| prefix.strip_suffix(".kmc_suf"))
        .unwrap_or(prefix);
    (
        PathBuf::from(format!("{base}.kmc_pre")),
        PathBuf::from(format!("{base}.kmc_suf")),
    )
}

pub struct SortedBucket64 {
    pub keys: Vec<u64>,
    pub counts_u32: Vec<u32>,
    pub counts_u64: Vec<u64>,
}

impl SortedBucket64 {
    pub fn empty() -> Self {
        Self {
            keys: Vec::new(),
            counts_u32: Vec::new(),
            counts_u64: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }
}

pub struct SortedBucket128 {
    pub keys: Vec<u128>,
    pub counts_u32: Vec<u32>,
    pub counts_u64: Vec<u64>,
}

impl SortedBucket128 {
    pub fn empty() -> Self {
        Self {
            keys: Vec::new(),
            counts_u32: Vec::new(),
            counts_u64: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }
}

/// Write a `k <= 31` (`u64`) database from 256 strictly sorted prefix buckets.
pub fn write_db_u64(
    prefix: &str,
    k: usize,
    canonical: bool,
    min_count: u64,
    max_count: u64,
    max_counter: u64,
    total_kmers: u64,
    below_min: u64,
    above_max: u64,
    buckets: &[SortedBucket64],
) -> Result<DbMeta, String> {
    assert_eq!(buckets.len(), NUM_BUCKETS);
    let mut bucket_offsets = [0u64; NUM_BUCKETS + 1];
    let mut distinct = 0u64;
    let mut need_u64_counts = false;
    for (i, b) in buckets.iter().enumerate() {
        bucket_offsets[i] = distinct;
        distinct += b.len() as u64;
        if !b.counts_u64.is_empty() {
            need_u64_counts = true;
        }
    }
    bucket_offsets[NUM_BUCKETS] = distinct;

    let mut flags = 0u32;
    if canonical {
        flags |= FLAG_CANONICAL;
    }
    if need_u64_counts {
        flags |= FLAG_COUNT64;
    }

    let meta = DbMeta {
        k: k as u32,
        flags,
        min_count,
        max_count,
        max_counter,
        distinct_kmers: distinct,
        total_kmers,
        below_min,
        above_max,
        bucket_offsets,
    };

    let (pre_path, suf_path) = db_paths(prefix);
    write_pre_file(&pre_path, &meta)?;

    let f = File::create(&suf_path)
        .map_err(|e| format!("failed to create '{}': {e}", suf_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 22, f);

    let mut hdr = [0u8; SUF_HEADER_BYTES];
    hdr[0..4].copy_from_slice(SUF_MAGIC);
    hdr[4..8].copy_from_slice(&DB_VERSION.to_le_bytes());
    hdr[8..16].copy_from_slice(&distinct.to_le_bytes());
    w.write_all(&hdr)
        .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;

    // Write keys contiguously (native little-endian x86_64/aarch64 zero-copy slice write)
    for b in buckets {
        if !b.keys.is_empty() {
            let bytes = unsafe {
                std::slice::from_raw_parts(b.keys.as_ptr() as *const u8, b.keys.len() * 8)
            };
            w.write_all(bytes)
                .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
        }
    }

    // Write counts contiguously
    if need_u64_counts {
        for b in buckets {
            if !b.counts_u64.is_empty() {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        b.counts_u64.as_ptr() as *const u8,
                        b.counts_u64.len() * 8,
                    )
                };
                w.write_all(bytes)
                    .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
            } else if !b.counts_u32.is_empty() {
                let tmp: Vec<u64> = b.counts_u32.iter().map(|&c| c as u64).collect();
                let bytes = unsafe {
                    std::slice::from_raw_parts(tmp.as_ptr() as *const u8, tmp.len() * 8)
                };
                w.write_all(bytes)
                    .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
            }
        }
    } else {
        for b in buckets {
            if !b.counts_u32.is_empty() {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        b.counts_u32.as_ptr() as *const u8,
                        b.counts_u32.len() * 4,
                    )
                };
                w.write_all(bytes)
                    .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
            }
        }
    }

    w.flush()
        .map_err(|e| format!("flush error '{}': {e}", suf_path.display()))?;
    Ok(meta)
}

/// Write a `32 <= k <= 64` (`u128`) database from 256 strictly sorted prefix buckets.
pub fn write_db_u128(
    prefix: &str,
    k: usize,
    canonical: bool,
    min_count: u64,
    max_count: u64,
    max_counter: u64,
    total_kmers: u64,
    below_min: u64,
    above_max: u64,
    buckets: &[SortedBucket128],
) -> Result<DbMeta, String> {
    assert_eq!(buckets.len(), NUM_BUCKETS);
    let mut bucket_offsets = [0u64; NUM_BUCKETS + 1];
    let mut distinct = 0u64;
    let mut need_u64_counts = false;
    for (i, b) in buckets.iter().enumerate() {
        bucket_offsets[i] = distinct;
        distinct += b.len() as u64;
        if !b.counts_u64.is_empty() {
            need_u64_counts = true;
        }
    }
    bucket_offsets[NUM_BUCKETS] = distinct;

    let mut flags = FLAG_WIDE128;
    if canonical {
        flags |= FLAG_CANONICAL;
    }
    if need_u64_counts {
        flags |= FLAG_COUNT64;
    }

    let meta = DbMeta {
        k: k as u32,
        flags,
        min_count,
        max_count,
        max_counter,
        distinct_kmers: distinct,
        total_kmers,
        below_min,
        above_max,
        bucket_offsets,
    };

    let (pre_path, suf_path) = db_paths(prefix);
    write_pre_file(&pre_path, &meta)?;

    let f = File::create(&suf_path)
        .map_err(|e| format!("failed to create '{}': {e}", suf_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 22, f);

    let mut hdr = [0u8; SUF_HEADER_BYTES];
    hdr[0..4].copy_from_slice(SUF_MAGIC);
    hdr[4..8].copy_from_slice(&DB_VERSION.to_le_bytes());
    hdr[8..16].copy_from_slice(&distinct.to_le_bytes());
    w.write_all(&hdr)
        .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;

    for b in buckets {
        if !b.keys.is_empty() {
            let bytes = unsafe {
                std::slice::from_raw_parts(b.keys.as_ptr() as *const u8, b.keys.len() * 16)
            };
            w.write_all(bytes)
                .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
        }
    }

    if need_u64_counts {
        for b in buckets {
            if !b.counts_u64.is_empty() {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        b.counts_u64.as_ptr() as *const u8,
                        b.counts_u64.len() * 8,
                    )
                };
                w.write_all(bytes)
                    .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
            } else if !b.counts_u32.is_empty() {
                let tmp: Vec<u64> = b.counts_u32.iter().map(|&c| c as u64).collect();
                let bytes = unsafe {
                    std::slice::from_raw_parts(tmp.as_ptr() as *const u8, tmp.len() * 8)
                };
                w.write_all(bytes)
                    .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
            }
        }
    } else {
        for b in buckets {
            if !b.counts_u32.is_empty() {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        b.counts_u32.as_ptr() as *const u8,
                        b.counts_u32.len() * 4,
                    )
                };
                w.write_all(bytes)
                    .map_err(|e| format!("write error '{}': {e}", suf_path.display()))?;
            }
        }
    }

    w.flush()
        .map_err(|e| format!("flush error '{}': {e}", suf_path.display()))?;
    Ok(meta)
}

fn write_pre_file(path: &Path, meta: &DbMeta) -> Result<(), String> {
    let mut f = File::create(path)
        .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
    let encoded = meta.encode();
    f.write_all(&encoded)
        .map_err(|e| format!("write error '{}': {e}", path.display()))?;
    f.flush()
        .map_err(|e| format!("flush error '{}': {e}", path.display()))?;
    Ok(())
}

pub fn read_meta(prefix: &str) -> Result<DbMeta, String> {
    let (pre_path, _) = db_paths(prefix);
    let mut f = File::open(&pre_path)
        .map_err(|e| format!("cannot open '{}': {e}", pre_path.display()))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .map_err(|e| format!("read error '{}': {e}", pre_path.display()))?;
    DbMeta::decode(&buf)
}

/// Memory-mapped read-only handle to a KMCF v1 database (`.kmc_pre` + `.kmc_suf`).
pub struct MmapDb {
    pub meta: DbMeta,
    suf: MmapFile,
}

impl MmapDb {
    pub fn open(prefix: &str) -> Result<Self, String> {
        let meta = read_meta(prefix)?;
        let (_, suf_path) = db_paths(prefix);
        let suf = MmapFile::open(&suf_path)
            .map_err(|e| format!("cannot open '{}': {e}", suf_path.display()))?;
        let bytes = suf.as_bytes();
        if bytes.len() < SUF_HEADER_BYTES {
            return Err(format!("corrupted '{}': truncated header", suf_path.display()));
        }
        if &bytes[0..4] != SUF_MAGIC {
            return Err(format!("corrupted '{}': invalid KMCS magic", suf_path.display()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != DB_VERSION {
            return Err(format!("unsupported .kmc_suf version {ver}"));
        }
        let suf_n = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        if suf_n != meta.distinct_kmers {
            return Err(format!(
                "corrupted database: .kmc_pre distinct={} != .kmc_suf distinct={}",
                meta.distinct_kmers, suf_n
            ));
        }

        let key_size = if meta.wide128() { 16usize } else { 8usize };
        let cnt_size = if meta.count64() { 8usize } else { 4usize };
        let expected_len = SUF_HEADER_BYTES
            .checked_add(
                (meta.distinct_kmers as usize)
                    .checked_mul(key_size + cnt_size)
                    .ok_or_else(|| "database size overflow".to_string())?,
            )
            .ok_or_else(|| "database size overflow".to_string())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "corrupted '{}': expected {} bytes, got {}",
                suf_path.display(),
                expected_len,
                bytes.len()
            ));
        }

        Ok(Self { meta, suf })
    }

    #[inline]
    pub fn keys_u64(&self) -> &[u64] {
        debug_assert!(!self.meta.wide128());
        let n = self.meta.distinct_kmers as usize;
        let ptr = unsafe { self.suf.as_bytes().as_ptr().add(SUF_HEADER_BYTES) as *const u64 };
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }

    #[inline]
    pub fn keys_u128(&self) -> &[u128] {
        debug_assert!(self.meta.wide128());
        let n = self.meta.distinct_kmers as usize;
        let ptr = unsafe { self.suf.as_bytes().as_ptr().add(SUF_HEADER_BYTES) as *const u128 };
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }

    #[inline]
    fn counts_byte_offset(&self) -> usize {
        let key_size = if self.meta.wide128() { 16usize } else { 8usize };
        SUF_HEADER_BYTES + (self.meta.distinct_kmers as usize) * key_size
    }

    #[inline]
    pub fn counts_u32(&self) -> &[u32] {
        debug_assert!(!self.meta.count64());
        let n = self.meta.distinct_kmers as usize;
        let ptr = unsafe {
            self.suf.as_bytes().as_ptr().add(self.counts_byte_offset()) as *const u32
        };
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }

    #[inline]
    pub fn counts_u64(&self) -> &[u64] {
        debug_assert!(self.meta.count64());
        let n = self.meta.distinct_kmers as usize;
        let ptr = unsafe {
            self.suf.as_bytes().as_ptr().add(self.counts_byte_offset()) as *const u64
        };
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }

    #[inline]
    pub fn bucket_range(&self, b: usize) -> (usize, usize) {
        (
            self.meta.bucket_offsets[b] as usize,
            self.meta.bucket_offsets[b + 1] as usize,
        )
    }

    #[inline]
    pub fn count_at(&self, idx: usize) -> u64 {
        if self.meta.count64() {
            self.counts_u64()[idx]
        } else {
            self.counts_u32()[idx] as u64
        }
    }
}

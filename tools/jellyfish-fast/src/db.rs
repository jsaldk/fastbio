//! Compact, deterministic sorted binary k-mer database (`JFST` v1).
//! Layout (little-endian, 64-byte header):
//!   [0..4]   magic = b"JFST"
//!   [4..8]   version = 1u32
//!   [8..12]  k: u32 (1..=31)
//!   [12..16] flags: u32 (bit 0 = canonical, bit 1 = u64 counts)
//!   [16..24] distinct: u64
//!   [24..32] total: u64
//!   [32..40] unique: u64
//!   [40..48] max_count: u64
//!   [48..56] reserved0: u64 = 0
//!   [56..64] reserved1: u64 = 0
//! Followed by:
//!   keys:   [u64; distinct] (strictly ascending)
//!   counts: [u32; distinct] if (flags & 2) == 0, else [u64; distinct]

use crate::seqio::MmapFile;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub const JFST_MAGIC: &[u8; 4] = b"JFST";
pub const JFST_VERSION: u32 = 1;
pub const JFST_HEADER_SIZE: usize = 64;
pub const FLAG_CANONICAL: u32 = 1 << 0;
pub const FLAG_COUNTS_U64: u32 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DbHeader {
    pub k: u32,
    pub canonical: bool,
    pub counts_u64: bool,
    pub distinct: u64,
    pub total: u64,
    pub unique: u64,
    pub max_count: u64,
}

impl DbHeader {
    pub fn to_bytes(&self) -> [u8; JFST_HEADER_SIZE] {
        let mut h = [0u8; JFST_HEADER_SIZE];
        h[0..4].copy_from_slice(JFST_MAGIC);
        h[4..8].copy_from_slice(&JFST_VERSION.to_le_bytes());
        h[8..12].copy_from_slice(&self.k.to_le_bytes());
        let mut flags = 0u32;
        if self.canonical {
            flags |= FLAG_CANONICAL;
        }
        if self.counts_u64 {
            flags |= FLAG_COUNTS_U64;
        }
        h[12..16].copy_from_slice(&flags.to_le_bytes());
        h[16..24].copy_from_slice(&self.distinct.to_le_bytes());
        h[24..32].copy_from_slice(&self.total.to_le_bytes());
        h[32..40].copy_from_slice(&self.unique.to_le_bytes());
        h[40..48].copy_from_slice(&self.max_count.to_le_bytes());
        h
    }

    pub fn from_bytes(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < JFST_HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated database header",
            ));
        }
        if &buf[0..4] != JFST_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid database magic (expected JFST)",
            ));
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != JFST_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported JFST database version {version}"),
            ));
        }
        let k = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if k == 0 || k > 31 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid k={k} in database header"),
            ));
        }
        let flags = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if (flags & !(FLAG_CANONICAL | FLAG_COUNTS_U64)) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown flags 0x{flags:x} in database header"),
            ));
        }
        let distinct = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let total = u64::from_le_bytes(buf[24..32].try_into().unwrap());
        let unique = u64::from_le_bytes(buf[32..40].try_into().unwrap());
        let max_count = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        Ok(Self {
            k,
            canonical: (flags & FLAG_CANONICAL) != 0,
            counts_u64: (flags & FLAG_COUNTS_U64) != 0,
            distinct,
            total,
            unique,
            max_count,
        })
    }
}

/// Sorted SoA partition representation for zero-copy JFST writing.
pub struct SortedPart {
    pub keys: Vec<u64>,
    pub counts_u32: Vec<u32>,
    pub counts_u64: Vec<u64>, // empty unless any count in this partition exceeded u32::MAX
}

impl SortedPart {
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

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub fn is_u64(&self) -> bool {
        !self.counts_u64.is_empty()
    }

    #[inline]
    pub fn count_at(&self, i: usize) -> u64 {
        if self.counts_u64.is_empty() {
            self.counts_u32[i] as u64
        } else {
            self.counts_u64[i]
        }
    }
}

#[cfg(target_endian = "little")]
fn write_u64_slice<W: Write>(w: &mut W, slice: &[u64]) -> io::Result<()> {
    if slice.is_empty() {
        return Ok(());
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 8)
    };
    w.write_all(bytes)
}

#[cfg(not(target_endian = "little"))]
fn write_u64_slice<W: Write>(w: &mut W, slice: &[u64]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(65536);
    for &v in slice {
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= 65536 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

#[cfg(target_endian = "little")]
fn write_u32_slice<W: Write>(w: &mut W, slice: &[u32]) -> io::Result<()> {
    if slice.is_empty() {
        return Ok(());
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4)
    };
    w.write_all(bytes)
}

#[cfg(not(target_endian = "little"))]
fn write_u32_slice<W: Write>(w: &mut W, slice: &[u32]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(65536);
    for &v in slice {
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= 65536 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

/// Write partitioned, already-sorted SoA slices to a deterministic JFST file with zero-copy writes.
pub fn write_sorted_parts_db(
    path: &Path,
    k: u32,
    canonical: bool,
    partitions: &[SortedPart],
) -> io::Result<DbHeader> {
    let mut distinct = 0u64;
    let mut total = 0u64;
    let mut unique = 0u64;
    let mut max_count = 0u64;
    for part in partitions {
        distinct += part.len() as u64;
        if part.is_u64() {
            for &c in &part.counts_u64 {
                total += c;
                if c == 1 {
                    unique += 1;
                }
                if c > max_count {
                    max_count = c;
                }
            }
        } else {
            for &c32 in &part.counts_u32 {
                let c = c32 as u64;
                total += c;
                if c == 1 {
                    unique += 1;
                }
                if c > max_count {
                    max_count = c;
                }
            }
        }
    }
    let counts_u64 = max_count > u32::MAX as u64;
    let header = DbHeader {
        k,
        canonical,
        counts_u64,
        distinct,
        total,
        unique,
        max_count,
    };

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    w.write_all(&header.to_bytes())?;

    for part in partitions {
        write_u64_slice(&mut w, &part.keys)?;
    }

    if counts_u64 {
        let mut buf: Vec<u64> = Vec::with_capacity(65536);
        for part in partitions {
            if part.is_u64() {
                write_u64_slice(&mut w, &part.counts_u64)?;
            } else {
                buf.clear();
                for &c in &part.counts_u32 {
                    buf.push(c as u64);
                    if buf.len() >= 65536 {
                        write_u64_slice(&mut w, &buf)?;
                        buf.clear();
                    }
                }
                write_u64_slice(&mut w, &buf)?;
            }
        }
    } else {
        for part in partitions {
            write_u32_slice(&mut w, &part.counts_u32)?;
        }
    }

    w.flush()?;
    Ok(header)
}

/// Write partitioned, already-sorted SoA slices to a plain text file (`kmer count\n`).
pub fn write_sorted_parts_text(
    path: &Path,
    k: usize,
    partitions: &[SortedPart],
) -> io::Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let mut kbuf = [0u8; 32];
    for part in partitions {
        for i in 0..part.len() {
            crate::kmer::decode_kmer(part.keys[i], k, &mut kbuf[..k]);
            w.write_all(&kbuf[..k])?;
            writeln!(w, " {}", part.count_at(i))?;
        }
    }
    w.flush()
}

/// Write partitioned, already-sorted `(kmer, count)` slices to a deterministic JFST file.
pub fn write_partitioned_db(
    path: &Path,
    k: u32,
    canonical: bool,
    partitions: &[Vec<(u64, u64)>],
) -> io::Result<DbHeader> {
    let mut distinct = 0u64;
    let mut total = 0u64;
    let mut unique = 0u64;
    let mut max_count = 0u64;
    for part in partitions {
        distinct += part.len() as u64;
        for &(_, c) in part {
            total += c;
            if c == 1 {
                unique += 1;
            }
            if c > max_count {
                max_count = c;
            }
        }
    }
    let counts_u64 = max_count > u32::MAX as u64;
    let header = DbHeader {
        k,
        canonical,
        counts_u64,
        distinct,
        total,
        unique,
        max_count,
    };

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    w.write_all(&header.to_bytes())?;

    // Write keys array in contiguous blocks
    let mut key_buf: Vec<u8> = Vec::with_capacity(1024 * 1024);
    for part in partitions {
        for &(km, _) in part {
            key_buf.extend_from_slice(&km.to_le_bytes());
            if key_buf.len() >= 1024 * 1024 {
                w.write_all(&key_buf)?;
                key_buf.clear();
            }
        }
    }
    if !key_buf.is_empty() {
        w.write_all(&key_buf)?;
        key_buf.clear();
    }

    // Write counts array
    let mut cnt_buf: Vec<u8> = Vec::with_capacity(1024 * 1024);
    if counts_u64 {
        for part in partitions {
            for &(_, c) in part {
                cnt_buf.extend_from_slice(&c.to_le_bytes());
                if cnt_buf.len() >= 1024 * 1024 {
                    w.write_all(&cnt_buf)?;
                    cnt_buf.clear();
                }
            }
        }
    } else {
        for part in partitions {
            for &(_, c) in part {
                cnt_buf.extend_from_slice(&(c as u32).to_le_bytes());
                if cnt_buf.len() >= 1024 * 1024 {
                    w.write_all(&cnt_buf)?;
                    cnt_buf.clear();
                }
            }
        }
    }
    if !cnt_buf.is_empty() {
        w.write_all(&cnt_buf)?;
    }
    w.flush()?;
    Ok(header)
}

/// Write partitioned, already-sorted `(kmer, count)` slices to a plain text file (`kmer count\n`).
pub fn write_partitioned_text(
    path: &Path,
    k: usize,
    partitions: &[Vec<(u64, u64)>],
) -> io::Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let mut kbuf = [0u8; 32];
    for part in partitions {
        for &(km, c) in part {
            crate::kmer::decode_kmer(km, k, &mut kbuf[..k]);
            w.write_all(&kbuf[..k])?;
            writeln!(w, " {c}")?;
        }
    }
    w.flush()
}

pub struct DbReader {
    mmap: MmapFile,
    pub header: DbHeader,
    keys_offset: usize,
    counts_offset: usize,
}

impl DbReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_bytes();
        let header = DbHeader::from_bytes(bytes)?;
        let n = usize::try_from(header.distinct).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "distinct count overflows usize")
        })?;
        let keys_bytes = n.checked_mul(8).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "keys array size overflow")
        })?;
        let cnt_elem = if header.counts_u64 { 8usize } else { 4usize };
        let counts_bytes = n.checked_mul(cnt_elem).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "counts array size overflow")
        })?;
        let keys_offset = JFST_HEADER_SIZE;
        let counts_offset = keys_offset.checked_add(keys_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "offset overflow")
        })?;
        let expected_len = counts_offset.checked_add(counts_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "file size overflow")
        })?;
        if bytes.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corrupted database: expected {} bytes, got {}",
                    expected_len,
                    bytes.len()
                ),
            ));
        }
        Ok(Self {
            mmap,
            header,
            keys_offset,
            counts_offset,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.header.distinct as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.header.distinct == 0
    }

    /// Zero-copy little-endian keys slice (when aligned, which mmap always guarantees).
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn keys_slice(&self) -> Option<&[u64]> {
        let b = self.mmap.as_bytes();
        let ptr = unsafe { b.as_ptr().add(self.keys_offset) };
        if (ptr as usize) & (std::mem::align_of::<u64>() - 1) != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(ptr as *const u64, self.len()) })
    }

    #[cfg(not(target_endian = "little"))]
    #[inline]
    pub fn keys_slice(&self) -> Option<&[u64]> {
        None
    }

    /// Zero-copy little-endian u32 counts slice when database uses 32-bit counts.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn counts_u32_slice(&self) -> Option<&[u32]> {
        if self.header.counts_u64 {
            return None;
        }
        let b = self.mmap.as_bytes();
        let ptr = unsafe { b.as_ptr().add(self.counts_offset) };
        if (ptr as usize) & (std::mem::align_of::<u32>() - 1) != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(ptr as *const u32, self.len()) })
    }

    #[cfg(not(target_endian = "little"))]
    #[inline]
    pub fn counts_u32_slice(&self) -> Option<&[u32]> {
        None
    }

    /// Zero-copy little-endian u64 counts slice when database uses 64-bit counts.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn counts_u64_slice(&self) -> Option<&[u64]> {
        if !self.header.counts_u64 {
            return None;
        }
        let b = self.mmap.as_bytes();
        let ptr = unsafe { b.as_ptr().add(self.counts_offset) };
        if (ptr as usize) & (std::mem::align_of::<u64>() - 1) != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(ptr as *const u64, self.len()) })
    }

    #[cfg(not(target_endian = "little"))]
    #[inline]
    pub fn counts_u64_slice(&self) -> Option<&[u64]> {
        None
    }

    #[inline]
    pub fn key_at(&self, idx: usize) -> u64 {
        let off = self.keys_offset + idx * 8;
        let b = self.mmap.as_bytes();
        u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }

    #[inline]
    pub fn count_at(&self, idx: usize) -> u64 {
        let b = self.mmap.as_bytes();
        if self.header.counts_u64 {
            let off = self.counts_offset + idx * 8;
            u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
        } else {
            let off = self.counts_offset + idx * 4;
            u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) as u64
        }
    }

    /// O(log N) branchless binary search for `kmer`. Returns `0` if absent.
    #[inline]
    pub fn query_kmer(&self, target: u64) -> u64 {
        if let Some(keys) = self.keys_slice() {
            let mut size = keys.len();
            if size == 0 {
                return 0;
            }
            let mut base = 0usize;
            while size > 1 {
                let half = size >> 1;
                let mid = base + half;
                let k = unsafe { *keys.get_unchecked(mid) };
                if k <= target {
                    base = mid;
                }
                size -= half;
            }
            if unsafe { *keys.get_unchecked(base) } == target {
                if let Some(c32) = self.counts_u32_slice() {
                    return (unsafe { *c32.get_unchecked(base) }) as u64;
                }
                return self.count_at(base);
            }
            return 0;
        }
        let mut lo = 0usize;
        let mut hi = self.len();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let k = self.key_at(mid);
            if k < target {
                lo = mid + 1;
            } else if k > target {
                hi = mid;
            } else {
                return self.count_at(mid);
            }
        }
        0
    }

    /// Interleaved prefetching batch binary search for up to `BATCH` queries.
    /// Overlaps DRAM latency across queries for huge speedups on L3-exceeding DBs.
    pub fn query_kmers_batch(&self, targets: &[u64], out_counts: &mut [u64]) {
        debug_assert_eq!(targets.len(), out_counts.len());
        let n = targets.len();
        if n == 0 {
            return;
        }
        let Some(keys) = self.keys_slice() else {
            for i in 0..n {
                out_counts[i] = self.query_kmer(targets[i]);
            }
            return;
        };
        let total = keys.len();
        if total == 0 {
            out_counts.fill(0);
            return;
        }
        let mut bases = [0usize; 32];
        let mut i = 0usize;
        while i < n {
            let b = (n - i).min(32);
            for j in 0..b {
                bases[j] = 0;
            }
            let mut size = total;
            while size > 1 {
                let half = size >> 1;
                #[cfg(target_arch = "x86_64")]
                for j in 0..b {
                    let mid = bases[j] + half;
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            keys.as_ptr().add(mid) as *const i8,
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                for j in 0..b {
                    let mid = bases[j] + half;
                    let k = unsafe { *keys.get_unchecked(mid) };
                    if k <= targets[i + j] {
                        bases[j] = mid;
                    }
                }
                size -= half;
            }
            if let Some(c32) = self.counts_u32_slice() {
                for j in 0..b {
                    let idx = bases[j];
                    out_counts[i + j] = if unsafe { *keys.get_unchecked(idx) } == targets[i + j] {
                        (unsafe { *c32.get_unchecked(idx) }) as u64
                    } else {
                        0
                    };
                }
            } else {
                for j in 0..b {
                    let idx = bases[j];
                    out_counts[i + j] = if unsafe { *keys.get_unchecked(idx) } == targets[i + j] {
                        self.count_at(idx)
                    } else {
                        0
                    };
                }
            }
            i += b;
        }
    }
}

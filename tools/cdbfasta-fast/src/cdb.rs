//! Clean-room Bernstein CDB (Constant Database) + CDBX `.cidx` binary format
//! reader and parallel writer.
//!
//! Format layout:
//! - `[0..2048)`: 256 header entries `(table_pos: u32_le, table_slots: u32_le)`.
//! - `[2048..data_end)`: sequential data records `(klen: u32_le, vlen: u32_le, key[klen], val[vlen])`.
//!   - `vlen == 8`: `(db_offset: u32_le, rec_len: u32_le)` when `db_offset <= u32::MAX`.
//!   - `vlen == 12`: `(db_offset: u64_le, rec_len: u32_le)` when `db_offset > u32::MAX`.
//! - `[data_end..tables_end)`: 256 open-addressed 2x-capacity hash tables of `(hash: u32_le, rec_pos: u32_le)`.
//! - `[tables_end..EOF)`: CDBX trailer:
//!   `db_name[db_name_len] | num_keys: u32_le | num_records: u32_le | db_size: u64_le | idx_flags: u32_le | db_name_len: u32_le | b"CDBX"`.

use std::fs::File;
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const CDB_HEADER_BYTES: usize = 2048;
pub const CDBX_MAGIC: &[u8; 4] = b"CDBX";

pub const IDX_FLAG_DEFAULT: u32 = 0x0;
pub const IDX_FLAG_MULTIKEY: u32 = 0x1;
pub const IDX_FLAG_SHORTCUT_ONLY: u32 = 0x2;
pub const IDX_FLAG_FULL_AND_SHORTCUT: u32 = 0x4;

#[inline]
pub fn cdb_hash(bytes: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in bytes {
        h = (h.wrapping_shl(5).wrapping_add(h)) ^ (b as u32);
    }
    h
}

#[inline]
pub fn cdb_hash_lower(bytes: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in bytes {
        let c = if b.is_ascii_uppercase() { b + 32 } else { b };
        h = (h.wrapping_shl(5).wrapping_add(h)) ^ (c as u32);
    }
    h
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[derive(Debug, Clone)]
pub struct CdbxStats {
    pub db_name: String,
    pub num_keys: u32,
    pub num_records: u32,
    pub db_size: u64,
    pub idx_flags: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordSpan {
    pub offset: u64,
    pub length: u32,
}

pub struct CdbReader<'a> {
    data: &'a [u8],
    header: [(u32, u32); 256],
    data_end: usize,
    stats: CdbxStats,
    sig: u64,
}

impl<'a> CdbReader<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < CDB_HEADER_BYTES + 28 {
            return Err("invalid or truncated .cidx file (too small)".to_string());
        }
        let n = data.len();
        if &data[n - 4..n] != CDBX_MAGIC {
            return Err("invalid .cidx file (missing CDBX trailer magic)".to_string());
        }
        let db_name_len = read_u32_le(data, n - 8) as usize;
        if n < CDB_HEADER_BYTES + 28 + db_name_len {
            return Err("corrupted .cidx trailer (invalid db_name length)".to_string());
        }
        let idx_flags = read_u32_le(data, n - 12);
        let db_size = read_u64_le(data, n - 20);
        let num_records = read_u32_le(data, n - 24);
        let num_keys = read_u32_le(data, n - 28);
        let name_start = n - 28 - db_name_len;
        let db_name = String::from_utf8_lossy(&data[name_start..name_start + db_name_len])
            .into_owned();

        let mut header = [(0u32, 0u32); 256];
        let mut data_end = name_start;
        for (i, slot) in header.iter_mut().enumerate() {
            let pos = read_u32_le(data, i * 8);
            let len = read_u32_le(data, i * 8 + 4);
            let end_byte = (pos as usize)
                .checked_add((len as usize).saturating_mul(8))
                .ok_or_else(|| "corrupted .cidx header overflow".to_string())?;
            if (pos as usize) < CDB_HEADER_BYTES || end_byte > name_start {
                return Err(format!(
                    "corrupted .cidx hash table bounds for bucket {i} (pos={pos}, len={len})"
                ));
            }
            if (len > 0 || i == 0) && (pos as usize) < data_end {
                data_end = pos as usize;
            }
            *slot = (pos, len);
        }
        if data_end < CDB_HEADER_BYTES {
            return Err("corrupted .cidx data section offset".to_string());
        }

        // Fast signature for GPU VRAM caching
        let mut sig: u64 = (n as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ ((num_keys as u64) << 32)
            ^ (num_records as u64)
            ^ db_size;
        sig ^= read_u64_le(data, 0);
        sig ^= read_u64_le(data, n - 20);

        Ok(Self {
            data,
            header,
            data_end,
            stats: CdbxStats {
                db_name,
                num_keys,
                num_records,
                db_size,
                idx_flags,
            },
            sig,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    #[inline]
    pub fn sig(&self) -> u64 {
        self.sig
    }

    #[inline]
    pub fn stats(&self) -> &CdbxStats {
        &self.stats
    }

    #[inline]
    fn decode_val(val: &[u8]) -> Option<RecordSpan> {
        match val.len() {
            8 => Some(RecordSpan {
                offset: read_u32_le(val, 0) as u64,
                length: read_u32_le(val, 4),
            }),
            12 => Some(RecordSpan {
                offset: read_u64_le(val, 0),
                length: read_u32_le(val, 8),
            }),
            16 => Some(RecordSpan {
                offset: read_u64_le(val, 0),
                length: read_u64_le(val, 8) as u32,
            }),
            _ => None,
        }
    }

    #[inline]
    fn key_eq(stored: &[u8], query: &[u8], case_insensitive: bool) -> bool {
        if stored.len() != query.len() {
            return false;
        }
        if !case_insensitive {
            stored == query
        } else {
            stored.iter().zip(query.iter()).all(|(&s, &q)| {
                let ql = if q.is_ascii_uppercase() { q + 32 } else { q };
                s == ql
            })
        }
    }

    #[inline]
    pub fn lookup_first(&self, key: &[u8], case_insensitive: bool) -> Option<RecordSpan> {
        let h = if case_insensitive {
            cdb_hash_lower(key)
        } else {
            cdb_hash(key)
        };
        let (tbl_pos, tbl_len) = self.header[(h & 0xff) as usize];
        if tbl_len == 0 {
            return None;
        }
        let mut slot = (h >> 8) % tbl_len;
        let base = tbl_pos as usize;
        for _ in 0..tbl_len {
            let spos = base + (slot as usize) * 8;
            let sh = read_u32_le(self.data, spos);
            let rec_pos = read_u32_le(self.data, spos + 4);
            if rec_pos == 0 {
                return None;
            }
            if sh == h {
                let rp = rec_pos as usize;
                if rp + 8 <= self.data_end {
                    let kl = read_u32_le(self.data, rp) as usize;
                    let vl = read_u32_le(self.data, rp + 4) as usize;
                    if kl == key.len()
                        && rp + 8 + kl + vl <= self.data_end
                        && Self::key_eq(&self.data[rp + 8..rp + 8 + kl], key, case_insensitive)
                    {
                        return Self::decode_val(&self.data[rp + 8 + kl..rp + 8 + kl + vl]);
                    }
                }
            }
            slot += 1;
            if slot == tbl_len {
                slot = 0;
            }
        }
        None
    }

    #[inline]
    pub fn lookup_all(&self, key: &[u8], case_insensitive: bool, out: &mut Vec<RecordSpan>) {
        let h = if case_insensitive {
            cdb_hash_lower(key)
        } else {
            cdb_hash(key)
        };
        let (tbl_pos, tbl_len) = self.header[(h & 0xff) as usize];
        if tbl_len == 0 {
            return;
        }
        let mut slot = (h >> 8) % tbl_len;
        let base = tbl_pos as usize;
        for _ in 0..tbl_len {
            let spos = base + (slot as usize) * 8;
            let sh = read_u32_le(self.data, spos);
            let rec_pos = read_u32_le(self.data, spos + 4);
            if rec_pos == 0 {
                return;
            }
            if sh == h {
                let rp = rec_pos as usize;
                if rp + 8 <= self.data_end {
                    let kl = read_u32_le(self.data, rp) as usize;
                    let vl = read_u32_le(self.data, rp + 4) as usize;
                    if kl == key.len()
                        && rp + 8 + kl + vl <= self.data_end
                        && Self::key_eq(&self.data[rp + 8..rp + 8 + kl], key, case_insensitive)
                    {
                        if let Some(sp) =
                            Self::decode_val(&self.data[rp + 8 + kl..rp + 8 + kl + vl])
                        {
                            out.push(sp);
                        }
                    }
                }
            }
            slot += 1;
            if slot == tbl_len {
                slot = 0;
            }
        }
    }

    pub fn for_each_key<F>(&self, mut f: F) -> io::Result<()>
    where
        F: FnMut(&'a [u8]) -> io::Result<()>,
    {
        let mut pos = CDB_HEADER_BYTES;
        while pos + 8 <= self.data_end {
            let kl = read_u32_le(self.data, pos) as usize;
            let vl = read_u32_le(self.data, pos + 4) as usize;
            let end = pos + 8 + kl + vl;
            if end > self.data_end {
                break;
            }
            f(&self.data[pos + 8..pos + 8 + kl])?;
            pos = end;
        }
        Ok(())
    }
}

/// Lightweight positional-read CDB reader for single-key / metadata queries
/// without mapping the entire `.cidx` file into process RSS.
pub struct CdbFileReader {
    file: File,
    file_len: u64,
    header: [(u32, u32); 256],
    data_end: u64,
    stats: CdbxStats,
}

impl CdbFileReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Error: cannot open file {}: {e}", path.as_ref().display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("Error: cannot stat file {}: {e}", path.as_ref().display()))?;
        if meta.is_dir() {
            return Err(format!(
                "Error: cannot open file {}: path is a directory",
                path.as_ref().display()
            ));
        }
        let n = meta.len();
        if n < (CDB_HEADER_BYTES + 28) as u64 {
            return Err("invalid or truncated .cidx file (too small)".to_string());
        }

        let mut hdr_buf = [0u8; CDB_HEADER_BYTES];
        read_exact_at(&file, &mut hdr_buf, 0)
            .map_err(|e| format!("failed to read .cidx header: {e}"))?;

        let mut trl_fixed = [0u8; 28];
        read_exact_at(&file, &mut trl_fixed, n - 28)
            .map_err(|e| format!("failed to read .cidx trailer: {e}"))?;

        if &trl_fixed[24..28] != CDBX_MAGIC {
            return Err("invalid .cidx file (missing CDBX trailer magic)".to_string());
        }
        let db_name_len = read_u32_le(&trl_fixed, 20) as u64;
        if n < (CDB_HEADER_BYTES as u64) + 28 + db_name_len {
            return Err("corrupted .cidx trailer (invalid db_name length)".to_string());
        }
        let idx_flags = read_u32_le(&trl_fixed, 16);
        let db_size = read_u64_le(&trl_fixed, 8);
        let num_records = read_u32_le(&trl_fixed, 4);
        let num_keys = read_u32_le(&trl_fixed, 0);
        let name_start = n - 28 - db_name_len;

        let mut name_buf = vec![0u8; db_name_len as usize];
        if db_name_len > 0 {
            read_exact_at(&file, &mut name_buf, name_start)
                .map_err(|e| format!("failed to read .cidx db_name: {e}"))?;
        }
        let db_name = String::from_utf8_lossy(&name_buf).into_owned();

        let mut header = [(0u32, 0u32); 256];
        let mut data_end = name_start;
        for (i, slot) in header.iter_mut().enumerate() {
            let pos = read_u32_le(&hdr_buf, i * 8);
            let len = read_u32_le(&hdr_buf, i * 8 + 4);
            let end_byte = (pos as u64)
                .checked_add((len as u64).saturating_mul(8))
                .ok_or_else(|| "corrupted .cidx header overflow".to_string())?;
            if (pos as usize) < CDB_HEADER_BYTES || end_byte > name_start {
                return Err(format!(
                    "corrupted .cidx hash table bounds for bucket {i} (pos={pos}, len={len})"
                ));
            }
            if (len > 0 || i == 0) && (pos as u64) < data_end {
                data_end = pos as u64;
            }
            *slot = (pos, len);
        }
        if data_end < CDB_HEADER_BYTES as u64 {
            return Err("corrupted .cidx data section offset".to_string());
        }

        Ok(Self {
            file,
            file_len: n,
            header,
            data_end,
            stats: CdbxStats {
                db_name,
                num_keys,
                num_records,
                db_size,
                idx_flags,
            },
        })
    }

    #[inline]
    pub fn stats(&self) -> &CdbxStats {
        &self.stats
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn lookup(
        &self,
        key: &[u8],
        case_insensitive: bool,
        all: bool,
        out: &mut Vec<RecordSpan>,
    ) -> Result<(), String> {
        let h = if case_insensitive {
            cdb_hash_lower(key)
        } else {
            cdb_hash(key)
        };
        let (tbl_pos, tbl_len) = self.header[(h & 0xff) as usize];
        if tbl_len == 0 {
            return Ok(());
        }
        let mut slot = (h >> 8) % tbl_len;
        let base = tbl_pos as u64;
        // Read in small 64-slot (512B) chunks starting at `slot` to avoid reading the whole bucket.
        const PROBE_CHUNK: u32 = 64;
        let mut chunk_buf = [0u8; (PROBE_CHUNK as usize) * 8];
        let mut rec_buf: Vec<u8> = Vec::with_capacity(key.len() + 24);
        let mut probed = 0u32;
        while probed < tbl_len {
            let run = (tbl_len - slot).min(tbl_len - probed).min(PROBE_CHUNK);
            let nbytes = (run as usize) * 8;
            read_exact_at(&self.file, &mut chunk_buf[..nbytes], base + (slot as u64) * 8)
                .map_err(|e| format!("failed to probe .cidx bucket: {e}"))?;
            for k in 0..run as usize {
                let sh = read_u32_le(&chunk_buf, k * 8);
                let rec_pos = read_u32_le(&chunk_buf, k * 8 + 4);
                if rec_pos == 0 {
                    return Ok(());
                }
                if sh == h {
                    let rp = rec_pos as u64;
                    if rp + 8 <= self.data_end {
                        let mut rh = [0u8; 8];
                        read_exact_at(&self.file, &mut rh, rp)
                            .map_err(|e| format!("failed to read .cidx record header: {e}"))?;
                        let kl = read_u32_le(&rh, 0) as usize;
                        let vl = read_u32_le(&rh, 4) as usize;
                        if kl == key.len() && rp + 8 + (kl as u64) + (vl as u64) <= self.data_end {
                            rec_buf.resize(kl + vl, 0);
                            read_exact_at(&self.file, &mut rec_buf, rp + 8)
                                .map_err(|e| format!("failed to read .cidx record payload: {e}"))?;
                            if CdbReader::key_eq(&rec_buf[..kl], key, case_insensitive) {
                                if let Some(sp) = CdbReader::decode_val(&rec_buf[kl..kl + vl]) {
                                    out.push(sp);
                                    if !all {
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            probed += run;
            slot += run;
            if slot == tbl_len {
                slot = 0;
            }
        }
        Ok(())
    }
}

pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during pread",
                ));
            }
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Fill a single hash bucket (zeroed `tbl_slice` of `slots * 8` bytes) using fast
/// direct linear probing with lazy DSU fallback if any probe exceeds 64 steps.
/// Produces 100% bit-identical table layout to Bernstein CDB / DSU probing.
pub fn fill_hash_bucket(tbl_slice: &mut [u8], entries: &[(u32, u32)], next_free: &mut Vec<u32>) {
    tbl_slice.fill(0);
    let slots = tbl_slice.len() / 8;
    if slots == 0 || entries.is_empty() {
        return;
    }
    let mut use_dsu = false;
    for &(h, pos) in entries {
        let s0 = ((h >> 8) as usize) % slots;
        if !use_dsu {
            let mut slot = s0;
            let mut steps = 0usize;
            loop {
                let so = slot * 8;
                let existing_pos = u32::from_le_bytes([
                    tbl_slice[so + 4],
                    tbl_slice[so + 5],
                    tbl_slice[so + 6],
                    tbl_slice[so + 7],
                ]);
                if existing_pos == 0 {
                    let pair = (h as u64) | ((pos as u64) << 32);
                    tbl_slice[so..so + 8].copy_from_slice(&pair.to_le_bytes());
                    break;
                }
                slot += 1;
                if slot == slots {
                    slot = 0;
                }
                steps += 1;
                if steps == 64 && slots >= 256 {
                    // Lazily initialize DSU from already-placed slots for O(N) worst-case safety
                    next_free.clear();
                    next_free.reserve(slots);
                    for s in 0..slots {
                        let o = s * 8;
                        let ep = u32::from_le_bytes([
                            tbl_slice[o + 4],
                            tbl_slice[o + 5],
                            tbl_slice[o + 6],
                            tbl_slice[o + 7],
                        ]);
                        if ep == 0 {
                            next_free.push(s as u32);
                        } else {
                            next_free.push(if s + 1 == slots { 0 } else { (s + 1) as u32 });
                        }
                    }
                    use_dsu = true;
                    let s = find_free_slot(next_free, slot);
                    let so2 = s * 8;
                    let pair = (h as u64) | ((pos as u64) << 32);
                    tbl_slice[so2..so2 + 8].copy_from_slice(&pair.to_le_bytes());
                    next_free[s] = if s + 1 == slots { 0 } else { (s + 1) as u32 };
                    break;
                }
            }
        } else {
            let s = find_free_slot(next_free, s0);
            let so = s * 8;
            let pair = (h as u64) | ((pos as u64) << 32);
            tbl_slice[so..so + 8].copy_from_slice(&pair.to_le_bytes());
            next_free[s] = if s + 1 == slots { 0 } else { (s + 1) as u32 };
        }
    }
}

/// Entry descriptor for parallel CDB `.cidx` construction.
/// `key_off` + `key_len` refer either into the mmap'd source buffer (when `is_lower_copy == 0`
/// and `owned_idx == u32::MAX`) or into an auxiliary owned key arena.
#[derive(Clone, Copy)]
pub struct CdbKeyItem {
    pub key_off: u64,
    pub key_len: u32,
    pub hash: u32,
    pub db_offset: u64,
    pub rec_len: u32,
    /// Bit 0: lowercase transform from `src_buf[key_off..key_off+key_len]`.
    /// Bit 1: read raw key bytes from `extra_keys[key_off..key_off+key_len]`.
    pub flags: u8,
}

pub const KEY_FLAG_LOWER_FROM_SRC: u8 = 1;
pub const KEY_FLAG_FROM_EXTRA: u8 = 2;

#[allow(clippy::too_many_arguments, clippy::uninit_vec)]
pub fn write_cidx_parallel<P: AsRef<Path>>(
    out_path: P,
    src_buf: &[u8],
    extra_keys: &[u8],
    items: &[CdbKeyItem],
    db_name: &str,
    num_records: u32,
    db_size: u64,
    idx_flags: u32,
    threads: usize,
) -> Result<(), String> {
    let n_keys = items.len();
    if n_keys > u32::MAX as usize {
        return Err("number of keys exceeds 32-bit CDB limit".to_string());
    }

    let nt = threads.clamp(1, 32);

    // 1. Compute per-bucket counts, per-item data positions, and 256-bucket radix partition
    let mut bucket_counts = [0usize; 256];
    let mut item_pos: Vec<u32> = Vec::with_capacity(n_keys);
    unsafe {
        item_pos.set_len(n_keys);
    }
    let data_end: u64;
    let mut bucket_starts = [0usize; 257];
    let mut bucket_entries: Vec<(u32, u32)>;

    if nt <= 1 || n_keys < 8192 {
        let mut cur_pos: u64 = CDB_HEADER_BYTES as u64;
        for (i, it) in items.iter().enumerate() {
            let vlen: u64 = if it.db_offset > u32::MAX as u64 { 12 } else { 8 };
            if cur_pos > u32::MAX as u64 {
                return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
            }
            item_pos[i] = cur_pos as u32;
            bucket_counts[(it.hash & 0xff) as usize] += 1;
            cur_pos += 8 + (it.key_len as u64) + vlen;
        }
        data_end = cur_pos;
        for b in 0..256 {
            bucket_starts[b + 1] = bucket_starts[b] + bucket_counts[b];
        }
        let mut bucket_write = [0usize; 256];
        bucket_write.copy_from_slice(&bucket_starts[..256]);
        bucket_entries = Vec::with_capacity(n_keys);
        unsafe {
            bucket_entries.set_len(n_keys);
        }
        for (i, it) in items.iter().enumerate() {
            let b = (it.hash & 0xff) as usize;
            let idx = bucket_write[b];
            bucket_entries[idx] = (it.hash, item_pos[i]);
            bucket_write[b] = idx + 1;
        }
    } else {
        let chunk = n_keys.div_ceil(nt);
        let n_chunks = n_keys.div_ceil(chunk);
        // Pass 1 (parallel): per-chunk bucket histograms & byte lengths
        let chunk_meta: Vec<([usize; 256], u64)> = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(n_chunks);
            for c in 0..n_chunks {
                let a = c * chunk;
                let b = (a + chunk).min(n_keys);
                let sub = &items[a..b];
                hs.push(s.spawn(move || {
                    let mut hist = [0usize; 256];
                    let mut bytes = 0u64;
                    for it in sub {
                        hist[(it.hash & 0xff) as usize] += 1;
                        let vlen: u64 = if it.db_offset > u32::MAX as u64 { 12 } else { 8 };
                        bytes += 8 + (it.key_len as u64) + vlen;
                    }
                    (hist, bytes)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut chunk_data_starts = vec![0u64; n_chunks];
        let mut cur_pos: u64 = CDB_HEADER_BYTES as u64;
        for c in 0..n_chunks {
            if cur_pos > u32::MAX as u64 {
                return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
            }
            chunk_data_starts[c] = cur_pos;
            cur_pos += chunk_meta[c].1;
            for (b, bc) in bucket_counts.iter_mut().enumerate() {
                *bc += chunk_meta[c].0[b];
            }
        }
        if cur_pos > u32::MAX as u64 {
            return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
        }
        data_end = cur_pos;

        for b in 0..256 {
            bucket_starts[b + 1] = bucket_starts[b] + bucket_counts[b];
        }
        let mut chunk_bucket_offs = vec![[0usize; 256]; n_chunks];
        for b in 0..256 {
            let mut off = bucket_starts[b];
            for c in 0..n_chunks {
                chunk_bucket_offs[c][b] = off;
                off += chunk_meta[c].0[b];
            }
        }

        // Pass 2 (parallel): compute item_pos and scatter into bucket_entries at disjoint ranges
        bucket_entries = Vec::with_capacity(n_keys);
        unsafe {
            bucket_entries.set_len(n_keys);
        }
        let entries_ptr = bucket_entries.as_mut_ptr() as usize;
        std::thread::scope(|s| {
            for (c, pos_slice) in item_pos.chunks_mut(chunk).enumerate() {
                let a = c * chunk;
                let b = (a + chunk).min(n_keys);
                let sub = &items[a..b];
                let mut dpos = chunk_data_starts[c];
                let mut write_offs = chunk_bucket_offs[c];
                s.spawn(move || {
                    let base = entries_ptr as *mut (u32, u32);
                    for (j, it) in sub.iter().enumerate() {
                        let p32 = dpos as u32;
                        pos_slice[j] = p32;
                        let bk = (it.hash & 0xff) as usize;
                        let widx = write_offs[bk];
                        write_offs[bk] = widx + 1;
                        unsafe {
                            *base.add(widx) = (it.hash, p32);
                        }
                        let vlen: u64 = if it.db_offset > u32::MAX as u64 { 12 } else { 8 };
                        dpos += 8 + (it.key_len as u64) + vlen;
                    }
                });
            }
        });
    }

    let mut header = [(0u32, 0u32); 256];
    let mut tbl_cursor = data_end;
    let mut bucket_byte_offs = [0usize; 256];
    let mut bucket_byte_lens = [0usize; 256];
    for b in 0..256 {
        if tbl_cursor > u32::MAX as u64 {
            return Err("index hash table exceeds 4 GiB CDB 32-bit pointer limit".to_string());
        }
        let slots = bucket_counts[b].saturating_mul(2);
        header[b] = (tbl_cursor as u32, slots as u32);
        bucket_byte_offs[b] = (tbl_cursor - data_end) as usize;
        let bytes = slots * 8;
        bucket_byte_lens[b] = bytes;
        tbl_cursor += bytes as u64;
    }

    let tables_bytes = (tbl_cursor - data_end) as usize;
    let db_name_bytes = db_name.as_bytes();
    let trailer_bytes = db_name_bytes.len() + 28;
    let total_size = (tbl_cursor as usize)
        .checked_add(trailer_bytes)
        .ok_or_else(|| "index output size overflow".to_string())?;

    // 3. Allocate full output image without single-threaded zeroing; every byte is initialized below
    let mut out_buf: Vec<u8> = Vec::with_capacity(total_size);
    unsafe {
        out_buf.set_len(total_size);
    }

    // Write 2048-byte CDB header
    for (b, &(pos, len)) in header.iter().enumerate() {
        let o = b * 8;
        out_buf[o..o + 4].copy_from_slice(&pos.to_le_bytes());
        out_buf[o + 4..o + 8].copy_from_slice(&len.to_le_bytes());
    }

    let data_len = (data_end as usize) - CDB_HEADER_BYTES;
    let (after_hdr, tail) = out_buf[CDB_HEADER_BYTES..].split_at_mut(data_len);
    let (tbl_slice, trailer_slice) = tail.split_at_mut(tables_bytes);

    // 3a. Fill data section (parallel when large)
    if nt <= 1 || n_keys < 4096 {
        fill_data_chunk(after_hdr, CDB_HEADER_BYTES as u32, items, &item_pos, src_buf, extra_keys);
    } else {
        let chunk_items = n_keys.div_ceil(nt);
        std::thread::scope(|s| {
            let mut rem_buf = after_hdr;
            let mut start_idx = 0usize;
            while start_idx < n_keys {
                let end_idx = (start_idx + chunk_items).min(n_keys);
                let byte_start = item_pos[start_idx] as usize;
                let byte_end = if end_idx < n_keys {
                    item_pos[end_idx] as usize
                } else {
                    data_end as usize
                };
                let slice_len = byte_end - byte_start;
                let (my_buf, rest) = rem_buf.split_at_mut(slice_len);
                rem_buf = rest;
                let my_items = &items[start_idx..end_idx];
                let my_pos = &item_pos[start_idx..end_idx];
                let base_pos = byte_start as u32;
                s.spawn(move || {
                    fill_data_chunk(my_buf, base_pos, my_items, my_pos, src_buf, extra_keys);
                });
                start_idx = end_idx;
            }
        });
    }

    // 3b. Fill 256 hash tables in parallel across threads (disjoint bucket ranges, O(N) DSU probing)
    if nt <= 1 || n_keys < 4096 {
        build_hash_buckets(
            tbl_slice,
            0,
            0..256,
            &bucket_starts,
            &bucket_entries,
            &bucket_byte_offs,
            &bucket_byte_lens,
        );
    } else {
        let b_per_t = 256_usize.div_ceil(nt);
        std::thread::scope(|s| {
            let mut rem_tbl = tbl_slice;
            let mut b0 = 0usize;
            while b0 < 256 {
                let b1 = (b0 + b_per_t).min(256);
                let off0 = bucket_byte_offs[b0];
                let off1 = if b1 < 256 {
                    bucket_byte_offs[b1]
                } else {
                    tables_bytes
                };
                let (my_tbl, rest) = rem_tbl.split_at_mut(off1 - off0);
                rem_tbl = rest;
                let entries_ref = &bucket_entries;
                let starts_ref = &bucket_starts;
                let offs_ref = &bucket_byte_offs;
                let lens_ref = &bucket_byte_lens;
                s.spawn(move || {
                    build_hash_buckets(
                        my_tbl,
                        off0,
                        b0..b1,
                        starts_ref,
                        entries_ref,
                        offs_ref,
                        lens_ref,
                    );
                });
                b0 = b1;
            }
        });
    }

    // 3c. Write CDBX trailer
    let mut tpos = 0usize;
    trailer_slice[tpos..tpos + db_name_bytes.len()].copy_from_slice(db_name_bytes);
    tpos += db_name_bytes.len();
    trailer_slice[tpos..tpos + 4].copy_from_slice(&(n_keys as u32).to_le_bytes());
    tpos += 4;
    trailer_slice[tpos..tpos + 4].copy_from_slice(&num_records.to_le_bytes());
    tpos += 4;
    trailer_slice[tpos..tpos + 8].copy_from_slice(&db_size.to_le_bytes());
    tpos += 8;
    trailer_slice[tpos..tpos + 4].copy_from_slice(&idx_flags.to_le_bytes());
    tpos += 4;
    trailer_slice[tpos..tpos + 4].copy_from_slice(&(db_name_bytes.len() as u32).to_le_bytes());
    tpos += 4;
    trailer_slice[tpos..tpos + 4].copy_from_slice(CDBX_MAGIC);

    // 4. Single sequential file write
    let mut f = File::create(out_path.as_ref())
        .map_err(|e| format!("failed to create '{}': {e}", out_path.as_ref().display()))?;
    f.write_all(&out_buf)
        .map_err(|e| format!("failed to write '{}': {e}", out_path.as_ref().display()))?;
    Ok(())
}

fn fill_data_chunk(
    dst: &mut [u8],
    base_pos: u32,
    items: &[CdbKeyItem],
    item_pos: &[u32],
    src_buf: &[u8],
    extra_keys: &[u8],
) {
    for (it, &pos) in items.iter().zip(item_pos.iter()) {
        let mut o = (pos - base_pos) as usize;
        let kl = it.key_len as usize;
        let vlen: u32 = if it.db_offset > u32::MAX as u64 { 12 } else { 8 };
        dst[o..o + 4].copy_from_slice(&it.key_len.to_le_bytes());
        dst[o + 4..o + 8].copy_from_slice(&vlen.to_le_bytes());
        o += 8;
        let kstart = it.key_off as usize;
        if (it.flags & KEY_FLAG_FROM_EXTRA) != 0 {
            dst[o..o + kl].copy_from_slice(&extra_keys[kstart..kstart + kl]);
        } else if (it.flags & KEY_FLAG_LOWER_FROM_SRC) != 0 {
            let s = &src_buf[kstart..kstart + kl];
            for (d, &b) in dst[o..o + kl].iter_mut().zip(s.iter()) {
                *d = if b.is_ascii_uppercase() { b + 32 } else { b };
            }
        } else {
            dst[o..o + kl].copy_from_slice(&src_buf[kstart..kstart + kl]);
        }
        o += kl;
        if vlen == 8 {
            dst[o..o + 4].copy_from_slice(&(it.db_offset as u32).to_le_bytes());
            dst[o + 4..o + 8].copy_from_slice(&it.rec_len.to_le_bytes());
        } else {
            dst[o..o + 8].copy_from_slice(&it.db_offset.to_le_bytes());
            dst[o + 8..o + 12].copy_from_slice(&it.rec_len.to_le_bytes());
        }
    }
}

#[inline]
fn find_free_slot(next_free: &mut [u32], mut x: usize) -> usize {
    let mut r = x;
    while next_free[r] as usize != r {
        r = next_free[r] as usize;
    }
    while next_free[x] as usize != r {
        let nxt = next_free[x] as usize;
        next_free[x] = r as u32;
        x = nxt;
    }
    r
}

fn build_hash_buckets(
    tbl_slice: &mut [u8],
    base_off: usize,
    buckets: std::ops::Range<usize>,
    bucket_starts: &[usize; 257],
    bucket_entries: &[(u32, u32)],
    bucket_byte_offs: &[usize; 256],
    bucket_byte_lens: &[usize; 256],
) {
    let mut next_free: Vec<u32> = Vec::new();
    for b in buckets {
        let blen = bucket_byte_lens[b];
        if blen == 0 {
            continue;
        }
        let local_off = bucket_byte_offs[b] - base_off;
        let my_tbl = &mut tbl_slice[local_off..local_off + blen];
        let entries = &bucket_entries[bucket_starts[b]..bucket_starts[b + 1]];
        fill_hash_bucket(my_tbl, entries, &mut next_free);
    }
}

use crate::cli::IndexArgs;
use crate::io::read_fasta_file;
use crate::kmer::{fast_range, hash64, hash64_alt, revcomp_kmer, PackedDna};
use crate::simd::{encode_2bit, KfastSlot, EMPTY_KEY, MISS_CONTIG};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::thread;

const IDX_MAGIC: &[u8; 8] = b"KFSTIDX2";
const IDX_FORMAT_VERSION: u32 = 2;
pub const KALLISTO_INDEX_VERSION: u32 = 10;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ContigMeta {
    pub ec_id: u32,
    pub len_kmers: u32,
    pub seq_base_offset: u64,
    pub tx_occ_offset: u32,
    pub tx_occ_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ContigTxOcc {
    pub tx_id: u32,
    /// Bits 0..30: 0-based start base position in transcript.
    /// Bit 31: 1 if contig runs forward on transcript, 0 if reverse-complement on transcript.
    pub pos_and_sense: u32,
}

impl ContigTxOcc {
    #[inline(always)]
    pub const fn new(tx_id: u32, pos: u32, sense: bool) -> Self {
        Self {
            tx_id,
            pos_and_sense: (pos & 0x7FFF_FFFF) | ((sense as u32) << 31),
        }
    }

    #[inline(always)]
    pub const fn pos(self) -> u32 {
        self.pos_and_sense & 0x7FFF_FFFF
    }

    #[inline(always)]
    pub const fn sense(self) -> bool {
        (self.pos_and_sense >> 31) != 0
    }
}

/* ==================== Minimal Zero-Dep POSIX Read-Only Mmap ==================== */

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_RANDOM: i32 = 1;

extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
}

struct MmapRegion {
    ptr: *const u8,
    len: usize,
}

// SAFETY: MmapRegion maps immutable read-only memory (`PROT_READ | MAP_PRIVATE`) owned until Drop.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    fn map_file(file: &File) -> io::Result<Self> {
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Index file is empty",
            ));
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == usize::MAX as *mut std::ffi::c_void {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn advise_random(&self, byte_offset: usize, byte_len: usize) {
        if byte_offset + byte_len <= self.len && byte_len > 0 {
            let page = 4096usize;
            let aligned = byte_offset & !(page - 1);
            let adj_len = (byte_offset + byte_len) - aligned;
            unsafe {
                madvise(self.ptr.add(aligned) as *mut std::ffi::c_void, adj_len, MADV_RANDOM);
            }
        }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe {
                munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

/// Zero-copy slice reference backed either by an owned `Vec<T>` or an `MmapRegion`.
struct MmapSlice<T> {
    ptr: *const T,
    len: usize,
}

unsafe impl<T: Sync> Send for MmapSlice<T> {}
unsafe impl<T: Sync> Sync for MmapSlice<T> {}

impl<T> MmapSlice<T> {
    #[inline(always)]
    fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

enum IndexStorage {
    Owned {
        target_lens: Vec<u32>,
        target_seq_offsets: Vec<u64>,
        target_seq_words: Vec<u64>,
        contigs: Vec<ContigMeta>,
        contig_seq_words: Vec<u64>,
        contig_tx_occ: Vec<ContigTxOcc>,
        ec_offsets: Vec<u32>,
        ec_txs: Vec<u32>,
        kmer_table: Vec<KfastSlot>,
    },
    Mapped {
        _mmap: MmapRegion,
        target_lens: MmapSlice<u32>,
        target_seq_offsets: MmapSlice<u64>,
        target_seq_words: MmapSlice<u64>,
        contigs: MmapSlice<ContigMeta>,
        contig_seq_words: MmapSlice<u64>,
        contig_tx_occ: MmapSlice<ContigTxOcc>,
        ec_offsets: MmapSlice<u32>,
        ec_txs: MmapSlice<u32>,
        kmer_table: MmapSlice<KfastSlot>,
    },
}

pub struct KallistoIndex {
    pub k: u32,
    pub target_names: Vec<String>,
    pub num_kmers: u64,
    pub target_n_bases: u64,
    pub contig_n_bases: u64,
    storage: IndexStorage,
}

impl KallistoIndex {
    #[inline(always)]
    pub fn target_lens(&self) -> &[u32] {
        match &self.storage {
            IndexStorage::Owned { target_lens, .. } => target_lens,
            IndexStorage::Mapped { target_lens, .. } => target_lens.as_slice(),
        }
    }

    #[inline(always)]
    pub fn target_seq_offsets(&self) -> &[u64] {
        match &self.storage {
            IndexStorage::Owned { target_seq_offsets, .. } => target_seq_offsets,
            IndexStorage::Mapped { target_seq_offsets, .. } => target_seq_offsets.as_slice(),
        }
    }

    #[inline(always)]
    pub fn target_seq_words(&self) -> &[u64] {
        match &self.storage {
            IndexStorage::Owned { target_seq_words, .. } => target_seq_words,
            IndexStorage::Mapped { target_seq_words, .. } => target_seq_words.as_slice(),
        }
    }

    #[inline(always)]
    pub fn contigs(&self) -> &[ContigMeta] {
        match &self.storage {
            IndexStorage::Owned { contigs, .. } => contigs,
            IndexStorage::Mapped { contigs, .. } => contigs.as_slice(),
        }
    }

    #[inline(always)]
    pub fn contig_seq_words(&self) -> &[u64] {
        match &self.storage {
            IndexStorage::Owned { contig_seq_words, .. } => contig_seq_words,
            IndexStorage::Mapped { contig_seq_words, .. } => contig_seq_words.as_slice(),
        }
    }

    #[inline(always)]
    pub fn contig_tx_occ(&self) -> &[ContigTxOcc] {
        match &self.storage {
            IndexStorage::Owned { contig_tx_occ, .. } => contig_tx_occ,
            IndexStorage::Mapped { contig_tx_occ, .. } => contig_tx_occ.as_slice(),
        }
    }

    #[inline(always)]
    pub fn ec_offsets(&self) -> &[u32] {
        match &self.storage {
            IndexStorage::Owned { ec_offsets, .. } => ec_offsets,
            IndexStorage::Mapped { ec_offsets, .. } => ec_offsets.as_slice(),
        }
    }

    #[inline(always)]
    pub fn ec_txs(&self) -> &[u32] {
        match &self.storage {
            IndexStorage::Owned { ec_txs, .. } => ec_txs,
            IndexStorage::Mapped { ec_txs, .. } => ec_txs.as_slice(),
        }
    }

    #[inline(always)]
    pub fn kmer_table(&self) -> &[KfastSlot] {
        match &self.storage {
            IndexStorage::Owned { kmer_table, .. } => kmer_table,
            IndexStorage::Mapped { kmer_table, .. } => kmer_table.as_slice(),
        }
    }

    #[inline(always)]
    pub fn get_contig_kmer_fwd(&self, pos: u64, k: u32) -> u64 {
        let words = self.contig_seq_words();
        let w = (pos >> 5) as usize;
        let bit_off = ((pos & 31) << 1) as u32;
        let bits = unsafe {
            if bit_off == 0 {
                *words.get_unchecked(w)
            } else {
                (*words.get_unchecked(w) << bit_off)
                    | (*words.get_unchecked(w + 1) >> (64 - bit_off))
            }
        };
        bits >> (64 - 2 * k)
    }

    #[inline(always)]
    pub fn get_contig_base(&self, pos: u64) -> u8 {
        let words = self.contig_seq_words();
        let w = (pos >> 5) as usize;
        let shift = 62 - ((pos & 31) << 1);
        unsafe { ((*words.get_unchecked(w) >> shift) & 3) as u8 }
    }

    #[inline(always)]
    pub fn get_target_kmer_fwd(&self, pos: u64, k: u32) -> u64 {
        let words = self.target_seq_words();
        let w = (pos >> 5) as usize;
        let bit_off = ((pos & 31) << 1) as u32;
        let bits = unsafe {
            if bit_off == 0 {
                *words.get_unchecked(w)
            } else {
                (*words.get_unchecked(w) << bit_off)
                    | (*words.get_unchecked(w + 1) >> (64 - bit_off))
            }
        };
        bits >> (64 - 2 * k)
    }

    pub fn decode_contig_ascii(&self, pos: u64, len: usize) -> Vec<u8> {
        const LUT: [u8; 4] = [b'A', b'C', b'G', b'T'];
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(LUT[self.get_contig_base(pos + i as u64) as usize]);
        }
        out
    }

    #[inline(always)]
    pub fn num_targets(&self) -> usize {
        self.target_names.len()
    }

    #[inline(always)]
    pub fn num_ecs(&self) -> usize {
        self.ec_offsets().len().saturating_sub(1)
    }

    #[inline(always)]
    pub fn ec_slice(&self, ec_id: u32) -> &[u32] {
        let offs = self.ec_offsets();
        let idx = ec_id as usize;
        let s = offs[idx] as usize;
        let e = offs[idx + 1] as usize;
        &self.ec_txs()[s..e]
    }

    #[inline(always)]
    pub fn contig_occ_slice(&self, contig_id: u32) -> &[ContigTxOcc] {
        let c = &self.contigs()[contig_id as usize];
        let s = c.tx_occ_offset as usize;
        let e = s + c.tx_occ_len as usize;
        &self.contig_tx_occ()[s..e]
    }

    #[inline]
    pub fn find_contig_tx_occ(&self, contig_id: u32, tx_id: u32) -> Option<ContigTxOcc> {
        let slice = self.contig_occ_slice(contig_id);
        let idx = slice.partition_point(|o| o.tx_id < tx_id);
        if idx < slice.len() && slice[idx].tx_id == tx_id {
            Some(slice[idx])
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn lookup_kmer(&self, key: u64) -> Option<(u32, u32, bool)> {
        let tbl = self.kmer_table();
        let cap = tbl.len() as u64;
        if cap == 0 || key == EMPTY_KEY {
            return None;
        }
        let mut s = fast_range(hash64(key), cap);
        let cap_usize = cap as usize;
        loop {
            let slot = unsafe { *tbl.get_unchecked(s) };
            if slot.key == key {
                return Some((slot.contig_id, slot.pos(), slot.sense()));
            }
            if slot.key == EMPTY_KEY {
                return None;
            }
            s += 1;
            if s == cap_usize {
                s = 0;
            }
        }
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::with_capacity(2 * 1024 * 1024, file);
        let mut written: usize = 0;

        let write_all_cnt = |w: &mut BufWriter<File>, bytes: &[u8], cnt: &mut usize| -> io::Result<()> {
            w.write_all(bytes)?;
            *cnt += bytes.len();
            Ok(())
        };

        write_all_cnt(&mut w, IDX_MAGIC, &mut written)?;
        for v in [
            IDX_FORMAT_VERSION,
            KALLISTO_INDEX_VERSION,
            self.k,
            self.target_names.len() as u32,
            self.contigs().len() as u32,
            self.num_ecs() as u32,
        ] {
            write_all_cnt(&mut w, &v.to_le_bytes(), &mut written)?;
        }
        for v in [
            self.num_kmers,
            self.kmer_table().len() as u64,
            self.target_n_bases,
            self.target_seq_words().len() as u64,
            self.contig_n_bases,
            self.contig_seq_words().len() as u64,
            self.contig_tx_occ().len() as u64,
            self.ec_txs().len() as u64,
        ] {
            write_all_cnt(&mut w, &v.to_le_bytes(), &mut written)?;
        }

        for name in &self.target_names {
            let b = name.as_bytes();
            write_all_cnt(&mut w, &(b.len() as u32).to_le_bytes(), &mut written)?;
            write_all_cnt(&mut w, b, &mut written)?;
        }

        let pad_to_8 = |w: &mut BufWriter<File>, cnt: &mut usize| -> io::Result<()> {
            let rem = *cnt & 7;
            if rem != 0 {
                let zeros = [0u8; 8];
                let p = 8 - rem;
                w.write_all(&zeros[..p])?;
                *cnt += p;
            }
            Ok(())
        };

        // Write every POD section 8-byte aligned for zero-copy mmap
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.target_lens(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.target_seq_offsets(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.target_seq_words(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.contigs(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.contig_seq_words(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.contig_tx_occ(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.ec_offsets(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.ec_txs(), &mut written)?;
        pad_to_8(&mut w, &mut written)?;
        write_pod_aligned(&mut w, self.kmer_table(), &mut written)?;

        w.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let region = MmapRegion::map_file(&file)?;
        let bytes = region.as_bytes();
        let mut cur = 0usize;

        let read_bytes = |cur: &mut usize, n: usize| -> io::Result<&[u8]> {
            let end = cur
                .checked_add(n)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Index offset overflow"))?;
            if end > bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Truncated index file",
                ));
            }
            let s = &bytes[*cur..end];
            *cur = end;
            Ok(s)
        };
        let get_u32 = |cur: &mut usize| -> io::Result<u32> {
            let b = read_bytes(cur, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let get_u64 = |cur: &mut usize| -> io::Result<u64> {
            let b = read_bytes(cur, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };

        let magic = read_bytes(&mut cur, 8)?;
        if magic != IDX_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid index file {}: unrecognized header magic",
                    path.display()
                ),
            ));
        }
        let fmt_ver = get_u32(&mut cur)?;
        if fmt_ver != IDX_FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported index format version {}", fmt_ver),
            ));
        }
        let _compat_ver = get_u32(&mut cur)?;
        let k = get_u32(&mut cur)?;
        let num_targets = get_u32(&mut cur)? as usize;
        let num_contigs = get_u32(&mut cur)? as usize;
        let num_ecs = get_u32(&mut cur)? as usize;
        let num_kmers = get_u64(&mut cur)?;
        let table_cap = get_u64(&mut cur)? as usize;
        let target_n_bases = get_u64(&mut cur)?;
        let target_words_len = get_u64(&mut cur)? as usize;
        let contig_n_bases = get_u64(&mut cur)?;
        let contig_words_len = get_u64(&mut cur)? as usize;
        let tx_occ_len = get_u64(&mut cur)? as usize;
        let ec_txs_len = get_u64(&mut cur)? as usize;

        let mut target_names = Vec::with_capacity(num_targets);
        for _ in 0..num_targets {
            let nlen = get_u32(&mut cur)? as usize;
            let nb = read_bytes(&mut cur, nlen)?;
            let s = std::str::from_utf8(nb)
                .map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "Non-UTF8 target name in index")
                })?
                .to_owned();
            target_names.push(s);
        }

        fn map_slice<T>(bytes: &[u8], cur: &mut usize, len: usize) -> io::Result<MmapSlice<T>> {
            *cur = (*cur + 7) & !7;
            let nbytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Index size overflow"))?;
            let end = cur
                .checked_add(nbytes)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Index end overflow"))?;
            if end > bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Truncated index POD section",
                ));
            }
            let ptr = unsafe { bytes.as_ptr().add(*cur) as *const T };
            *cur = end;
            Ok(MmapSlice { ptr, len })
        }

        let target_lens = map_slice::<u32>(bytes, &mut cur, num_targets)?;
        let target_seq_offsets = map_slice::<u64>(bytes, &mut cur, num_targets)?;
        let target_seq_words = map_slice::<u64>(bytes, &mut cur, target_words_len)?;
        let contigs = map_slice::<ContigMeta>(bytes, &mut cur, num_contigs)?;
        let contig_seq_words = map_slice::<u64>(bytes, &mut cur, contig_words_len)?;
        let contig_tx_occ = map_slice::<ContigTxOcc>(bytes, &mut cur, tx_occ_len)?;
        let ec_offsets = map_slice::<u32>(bytes, &mut cur, num_ecs + 1)?;
        let ec_txs = map_slice::<u32>(bytes, &mut cur, ec_txs_len)?;

        let kmer_start = (cur + 7) & !7;
        let kmer_table = map_slice::<KfastSlot>(bytes, &mut cur, table_cap)?;
        region.advise_random(kmer_start, table_cap * std::mem::size_of::<KfastSlot>());

        Ok(Self {
            k,
            target_names,
            num_kmers,
            target_n_bases,
            contig_n_bases,
            storage: IndexStorage::Mapped {
                _mmap: region,
                target_lens,
                target_seq_offsets,
                target_seq_words,
                contigs,
                contig_seq_words,
                contig_tx_occ,
                ec_offsets,
                ec_txs,
                kmer_table,
            },
        })
    }
}

fn write_pod_aligned<W: Write, T: Copy>(
    w: &mut W,
    slice: &[T],
    cnt: &mut usize,
) -> io::Result<()> {
    let nbytes = std::mem::size_of_val(slice);
    let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, nbytes) };
    w.write_all(bytes)?;
    *cnt += nbytes;
    Ok(())
}

/* =========================== Sharded T-DBG Builder =========================== */

const NUM_SHARDS: usize = 64;
const BOUNDARY_BIT: u8 = 0x10;

#[inline(always)]
const fn comp_mask(m: u8) -> u8 {
    let a = (m & 1) << 3;
    let c = (m & 2) << 1;
    let g = (m & 4) >> 1;
    let t = (m & 8) >> 3;
    (m & BOUNDARY_BIT) | a | c | g | t
}

#[inline(always)]
const fn is_unbranched(m: u8) -> bool {
    (m & BOUNDARY_BIT) == 0 && (m & 0x0F).count_ones() == 1
}

/// Partition by the TOP 6 bits of `hash64(kmer)` so each shard maps into a
/// contiguous disjoint range `[lo_p, hi_p)` of the final `fast_range` k-mer table!
#[inline(always)]
const fn shard_of_hash(h: u64) -> usize {
    (h >> 58) as usize
}

#[inline(always)]
const fn shard_of(kmer: u64) -> usize {
    shard_of_hash(hash64(kmer))
}

#[derive(Clone, Copy)]
struct ShardRec {
    kmer: u64,
    tx_id: u32,
    prev_mask: u8,
    next_mask: u8,
}

#[derive(Clone, Copy)]
struct ShardEntry {
    key: u64,
    color_h1: u64,
    color_h2: u32,
    last_tx: u32,
    prev_mask: u8,
    next_mask: u8,
    tx_count_sat: u16,
    contig_id: u32,
    pos_and_sense: u32,
}

impl ShardEntry {
    #[inline]
    const fn empty() -> Self {
        Self {
            key: EMPTY_KEY,
            color_h1: 0,
            color_h2: 0,
            last_tx: u32::MAX,
            prev_mask: 0,
            next_mask: 0,
            tx_count_sat: 0,
            contig_id: MISS_CONTIG,
            pos_and_sense: 0,
        }
    }

    #[inline(always)]
    const fn color_sig(&self) -> (u64, u32, u16) {
        (self.color_h1, self.color_h2, self.tx_count_sat)
    }
}

struct ShardTable {
    entries: Vec<ShardEntry>,
    len: usize,
    mask: usize,
}

impl ShardTable {
    fn new(init_cap: usize) -> Self {
        let cap = init_cap.next_power_of_two().max(1024);
        Self {
            entries: vec![ShardEntry::empty(); cap],
            len: 0,
            mask: cap - 1,
        }
    }

    fn grow(&mut self) {
        let new_cap = self.entries.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_entries = vec![ShardEntry::empty(); new_cap];
        for e in &self.entries {
            if e.key != EMPTY_KEY {
                let mut idx = (hash64(e.key) as usize) & new_mask;
                while new_entries[idx].key != EMPTY_KEY {
                    idx = (idx + 1) & new_mask;
                }
                new_entries[idx] = *e;
            }
        }
        self.entries = new_entries;
        self.mask = new_mask;
    }

    #[inline(always)]
    fn insert_occ_hashed(&mut self, rec: ShardRec, h: u64) {
        let mut idx = (h as usize) & self.mask;
        loop {
            let e = unsafe { self.entries.get_unchecked_mut(idx) };
            if e.key == rec.kmer {
                e.prev_mask |= rec.prev_mask;
                e.next_mask |= rec.next_mask;
                if e.last_tx != rec.tx_id {
                    e.last_tx = rec.tx_id;
                    let tx_key = (rec.tx_id as u64).wrapping_add(1);
                    e.color_h1 = e.color_h1.wrapping_add(hash64(tx_key));
                    e.color_h2 ^= hash64_alt(tx_key) as u32;
                    e.tx_count_sat = e.tx_count_sat.saturating_add(1);
                }
                return;
            }
            if e.key == EMPTY_KEY {
                let tx_key = (rec.tx_id as u64).wrapping_add(1);
                e.key = rec.kmer;
                e.color_h1 = hash64(tx_key);
                e.color_h2 = hash64_alt(tx_key) as u32;
                e.last_tx = rec.tx_id;
                e.prev_mask = rec.prev_mask;
                e.next_mask = rec.next_mask;
                e.tx_count_sat = 1;
                e.contig_id = MISS_CONTIG;
                e.pos_and_sense = 0;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn insert_occ_batch(&mut self, recs: &[ShardRec]) {
        if recs.is_empty() {
            return;
        }
        const PREFETCH_DIST: usize = 16;
        let mut hashes = [0u64; 64];
        let mut pos = 0usize;
        while pos < recs.len() {
            let m = (recs.len() - pos).min(64);
            let chunk = &recs[pos..pos + m];
            if (self.len + m) * 4 >= self.entries.len() * 3 {
                self.grow();
            }
            let mask = self.mask;
            for (j, r) in chunk.iter().enumerate() {
                hashes[j] = hash64(r.kmer);
            }
            let prime = m.min(PREFETCH_DIST);
            for &h in hashes.iter().take(prime) {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let slot_idx = (h as usize) & mask;
                    std::arch::x86_64::_mm_prefetch(
                        self.entries.as_ptr().add(slot_idx) as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            for j in 0..m {
                if j + PREFETCH_DIST < m {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        let slot_idx = (hashes[j + PREFETCH_DIST] as usize) & mask;
                        std::arch::x86_64::_mm_prefetch(
                            self.entries.as_ptr().add(slot_idx) as *const i8,
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                self.insert_occ_hashed(chunk[j], hashes[j]);
            }
            pos += m;
        }
    }

    #[inline(always)]
    fn find_slot(&self, kmer: u64) -> Option<usize> {
        let mut idx = (hash64(kmer) as usize) & self.mask;
        loop {
            let e = unsafe { self.entries.get_unchecked(idx) };
            if e.key == kmer {
                return Some(idx);
            }
            if e.key == EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

fn extract_tx_into_shards(
    enc: &[u8],
    tx_id: u32,
    k: u32,
    buckets: &mut [Vec<ShardRec>; NUM_SHARDS],
) {
    let k_usize = k as usize;
    let len = enc.len();
    if len < k_usize {
        return;
    }
    let mask = (1u64 << (2 * k)) - 1;
    let rev_shift = 2 * (k - 1);
    let mut fwd = 0u64;
    let mut rev = 0u64;

    for i in 0..len {
        let b = unsafe { *enc.get_unchecked(i) } & 3;
        fwd = ((fwd << 2) | (b as u64)) & mask;
        rev = (rev >> 2) | (((b ^ 3) as u64) << rev_shift);
        if i + 1 >= k_usize {
            let pos = i + 1 - k_usize;
            let fwd_prev = if pos > 0 {
                1u8 << (unsafe { *enc.get_unchecked(pos - 1) } & 3)
            } else {
                BOUNDARY_BIT
            };
            let fwd_next = if pos + k_usize < len {
                1u8 << (unsafe { *enc.get_unchecked(pos + k_usize) } & 3)
            } else {
                BOUNDARY_BIT
            };
            let (canon, prev_mask, next_mask) = if fwd <= rev {
                (fwd, fwd_prev, fwd_next)
            } else {
                (rev, comp_mask(fwd_next), comp_mask(fwd_prev))
            };
            let s = shard_of(canon);
            buckets[s].push(ShardRec {
                kmer: canon,
                tx_id,
                prev_mask,
                next_mask,
            });
        }
    }
}

#[inline(always)]
fn canon_at_packed(seqs: &PackedDna, base_off: u64, pos: usize, k: u32) -> (u64, bool) {
    let fwd = seqs.get_kmer_fwd(base_off + pos as u64, k);
    let rev = revcomp_kmer(fwd, k);
    if fwd <= rev {
        (fwd, true)
    } else {
        (rev, false)
    }
}

pub fn build_index(args: &IndexArgs) -> io::Result<KallistoIndex> {
    let k = args.k;
    let k_usize = k as usize;
    let threads = args.threads.max(1);

    let mut raw_records: Vec<(String, Vec<u8>)> = Vec::new();
    for fasta in &args.fasta_files {
        eprintln!("[build] loading fasta file {}", fasta.display());
        read_fasta_file(fasta, &mut raw_records)?;
    }
    eprintln!("[build] k-mer length: {}", k);

    let num_targets = raw_records.len();
    let mut target_names: Vec<String> = Vec::with_capacity(num_targets);
    let mut target_lens: Vec<u32> = Vec::with_capacity(num_targets);
    let mut name_counts: HashMap<String, usize> = if args.make_unique {
        HashMap::with_capacity(num_targets)
    } else {
        HashMap::new()
    };

    let mut total_bases: usize = 0;
    for (name, seq) in &raw_records {
        total_bases += seq.len();
        target_lens.push(seq.len() as u32);
        if args.make_unique {
            let cnt = name_counts.entry(name.clone()).or_insert(0);
            if *cnt == 0 {
                target_names.push(name.clone());
            } else {
                target_names.push(format!("{}_{}", name, *cnt));
            }
            *cnt += 1;
        } else {
            target_names.push(name.clone());
        }
    }

    // Encode transcripts to 2-bit and pack into target_seqs
    let mut target_seqs = PackedDna::with_capacity_bases(total_bases);
    let mut target_seq_offsets: Vec<u64> = Vec::with_capacity(num_targets);
    let mut enc_seqs: Vec<Vec<u8>> = Vec::with_capacity(num_targets);
    let mut replaced_ambig: u64 = 0;
    let mut rng_state: u64 = 42;

    for (_, seq) in raw_records.drain(..) {
        let mut enc = vec![0u8; seq.len()];
        let inv = encode_2bit(&seq, &mut enc);
        if inv > 0 {
            for b in &mut enc {
                if *b >= 4 {
                    rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    *b = (hash64(rng_state) & 3) as u8;
                    replaced_ambig += 1;
                }
            }
        }
        let off = target_seqs.append_enc(&enc);
        target_seq_offsets.push(off);
        enc_seqs.push(enc);
    }

    if replaced_ambig > 0 {
        eprintln!(
            "[build] warning: replaced {} non-ACGUT characters in the input sequence\n        with pseudorandom nucleotides",
            replaced_ambig
        );
    }

    eprint!("[build] counting k-mers ... ");
    // Right-sized shard tables: typical transcriptome has ~0.3-0.5 unique k-mers per total base;
    // starting at total_bases / NUM_SHARDS / 2 avoids massive over-allocation while keeping L3 hot.
    let est_per_shard = (total_bases / NUM_SHARDS / 2).max(1024);
    let mut shards: Vec<ShardTable> = (0..NUM_SHARDS)
        .map(|_| ShardTable::new(est_per_shard))
        .collect();

    if threads == 1 {
        let mut buckets: [Vec<ShardRec>; NUM_SHARDS] = std::array::from_fn(|_| Vec::new());
        let wave_base_limit: usize = 4_000_000;
        let mut wave_bases = 0usize;
        for (tx_id, enc) in enc_seqs.iter().enumerate() {
            extract_tx_into_shards(enc, tx_id as u32, k, &mut buckets);
            wave_bases += enc.len();
            if wave_bases >= wave_base_limit {
                for s in 0..NUM_SHARDS {
                    shards[s].insert_occ_batch(&buckets[s]);
                    buckets[s].clear();
                }
                wave_bases = 0;
            }
        }
        for s in 0..NUM_SHARDS {
            shards[s].insert_occ_batch(&buckets[s]);
            buckets[s].clear();
        }
    } else {
        let wave_base_limit: usize = 4_000_000;
        let mut worker_buckets_pool: Vec<[Vec<ShardRec>; NUM_SHARDS]> = (0..threads)
            .map(|_| std::array::from_fn(|_| Vec::new()))
            .collect();
        let mut t_start = 0usize;
        while t_start < num_targets {
            let mut t_end = t_start;
            let mut w_bases = 0usize;
            while t_end < num_targets && (w_bases < wave_base_limit || t_end == t_start) {
                w_bases += enc_seqs[t_end].len();
                t_end += 1;
            }

            let n_tx_wave = t_end - t_start;
            let n_workers = threads.min(n_tx_wave).max(1);
            let target_per_worker = w_bases.div_ceil(n_workers);
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_workers);
            let mut cur = t_start;
            for w in 0..n_workers {
                let r_start = cur;
                if w + 1 == n_workers {
                    cur = t_end;
                } else {
                    let mut acc = 0usize;
                    while cur < t_end && acc < target_per_worker {
                        acc += enc_seqs[cur].len();
                        cur += 1;
                    }
                }
                ranges.push((r_start, cur));
            }

            let enc_ref = &enc_seqs;
            thread::scope(|scope| {
                for (buckets, &(rs, re)) in worker_buckets_pool
                    .iter_mut()
                    .take(n_workers)
                    .zip(ranges.iter())
                {
                    scope.spawn(move || {
                        for b in buckets.iter_mut() {
                            b.clear();
                        }
                        for (tx_id, enc) in enc_ref.iter().enumerate().take(re).skip(rs) {
                            extract_tx_into_shards(enc, tx_id as u32, k, buckets);
                        }
                    });
                }
            });

            let shard_workers = threads.min(NUM_SHARDS);
            let shards_per_worker = NUM_SHARDS.div_ceil(shard_workers);
            let wb_ref = &worker_buckets_pool[..n_workers];
            thread::scope(|scope| {
                let mut rem = shards.as_mut_slice();
                let mut s_offset = 0usize;
                while !rem.is_empty() {
                    let take = shards_per_worker.min(rem.len());
                    let (chunk, rest) = rem.split_at_mut(take);
                    rem = rest;
                    let base_s = s_offset;
                    s_offset += take;
                    scope.spawn(move || {
                        for (local_i, shard_tbl) in chunk.iter_mut().enumerate() {
                            let s = base_s + local_i;
                            for wb in wb_ref {
                                shard_tbl.insert_occ_batch(&wb[s]);
                            }
                        }
                    });
                }
            });

            t_start = t_end;
        }
    }

    let num_kmers: u64 = shards.iter().map(|s| s.len as u64).sum();
    eprintln!("done.");
    eprint!("[build] building target de Bruijn graph ... ");

    // Pass 2: Lazy contig-jumping transcript walk (computes k-mers on-demand via PackedDna,
    // skipping interior k-mers of already-discovered shared exons!).
    let mut contigs: Vec<ContigMeta> = Vec::new();
    let mut contig_seqs = PackedDna::with_capacity_bases(num_kmers as usize);
    let mut contig_tx_lists: Vec<Vec<ContigTxOcc>> = Vec::new();
    let mask = (1u64 << (2 * k)) - 1;
    let rev_shift = 2 * (k - 1);

    for tx_idx in 0..num_targets {
        let len = target_lens[tx_idx] as usize;
        if len < k_usize {
            continue;
        }
        let n_km = len - k_usize + 1;
        let tx_off = target_seq_offsets[tx_idx];
        let enc = &enc_seqs[tx_idx];
        let tx_id = tx_idx as u32;

        let mut i = 0usize;
        while i < n_km {
            let (km, sense) = canon_at_packed(&target_seqs, tx_off, i, k);
            let sh = shard_of(km);
            let slot = shards[sh].find_slot(km).expect("kmer missing in Pass 2");
            let entry = shards[sh].entries[slot];

            if entry.contig_id != MISS_CONTIG {
                let cid = entry.contig_id;
                let c_pos = entry.pos_and_sense & 0x7FFF_FFFF;
                let c_sense = (entry.pos_and_sense >> 31) != 0;
                let dir_fwd = sense == c_sense;
                let clen = contigs[cid as usize].len_kmers as usize;

                let can_jump = if dir_fwd {
                    c_pos == 0 && i + clen <= n_km && {
                        let (end_km, end_sense) =
                            canon_at_packed(&target_seqs, tx_off, i + clen - 1, k);
                        let end_sh = shard_of(end_km);
                        if let Some(es) = shards[end_sh].find_slot(end_km) {
                            let ee = shards[end_sh].entries[es];
                            ee.contig_id == cid
                                && (ee.pos_and_sense & 0x7FFF_FFFF) == (clen as u32 - 1)
                                && ((ee.pos_and_sense >> 31) != 0) == end_sense
                        } else {
                            false
                        }
                    }
                } else {
                    c_pos == (clen as u32 - 1) && i + clen <= n_km && {
                        let (end_km, end_sense) =
                            canon_at_packed(&target_seqs, tx_off, i + clen - 1, k);
                        let end_sh = shard_of(end_km);
                        if let Some(es) = shards[end_sh].find_slot(end_km) {
                            let ee = shards[end_sh].entries[es];
                            ee.contig_id == cid
                                && (ee.pos_and_sense & 0x7FFF_FFFF) == 0
                                && ((ee.pos_and_sense >> 31) != 0) != end_sense
                        } else {
                            false
                        }
                    }
                };

                if can_jump {
                    contig_tx_lists[cid as usize].push(ContigTxOcc::new(tx_id, i as u32, dir_fwd));
                    i += clen;
                } else {
                    let occ_pos = if dir_fwd {
                        (i as u32).saturating_sub(c_pos)
                    } else {
                        let back = (clen as u32 - 1).saturating_sub(c_pos);
                        (i as u32).saturating_sub(back)
                    };
                    let list = &mut contig_tx_lists[cid as usize];
                    if list.last().is_none_or(|x| x.tx_id != tx_id) {
                        list.push(ContigTxOcc::new(tx_id, occ_pos, dir_fwd));
                    }
                    i += 1;
                }
            } else {
                // Start a brand-new maximal unitig at `i` using rolling forward/revcomp k-mer
                let cid = contigs.len() as u32;
                let base_color = entry.color_sig();

                {
                    let e = &mut shards[sh].entries[slot];
                    e.contig_id = cid;
                    e.pos_and_sense = (sense as u32) << 31;
                }

                let mut fwd = target_seqs.get_kmer_fwd(tx_off + i as u64, k);
                let mut rev = revcomp_kmer(fwd, k);
                let mut clen = 1usize;
                let mut prev_out_mask = if sense {
                    entry.next_mask
                } else {
                    entry.prev_mask
                };

                while i + clen < n_km && is_unbranched(prev_out_mask) {
                    let next_b = unsafe { *enc.get_unchecked(i + clen + k_usize - 1) } & 3;
                    fwd = ((fwd << 2) | (next_b as u64)) & mask;
                    rev = (rev >> 2) | (((next_b ^ 3) as u64) << rev_shift);
                    let (n_km_val, n_sense) = if fwd <= rev { (fwd, true) } else { (rev, false) };

                    let n_sh = shard_of(n_km_val);
                    let n_slot = shards[n_sh].find_slot(n_km_val).expect("next kmer missing");
                    let ne = shards[n_sh].entries[n_slot];

                    if ne.contig_id != MISS_CONTIG {
                        break;
                    }
                    let n_in_mask = if n_sense { ne.prev_mask } else { ne.next_mask };
                    if !is_unbranched(n_in_mask) || ne.color_sig() != base_color {
                        break;
                    }

                    {
                        let e_mut = &mut shards[n_sh].entries[n_slot];
                        e_mut.contig_id = cid;
                        e_mut.pos_and_sense =
                            ((clen as u32) & 0x7FFF_FFFF) | ((n_sense as u32) << 31);
                    }
                    prev_out_mask = if n_sense { ne.next_mask } else { ne.prev_mask };
                    clen += 1;
                }

                let seq_off = contig_seqs.append_enc(&enc[i..i + clen + k_usize - 1]);
                contigs.push(ContigMeta {
                    ec_id: 0,
                    len_kmers: clen as u32,
                    seq_base_offset: seq_off,
                    tx_occ_offset: 0,
                    tx_occ_len: 0,
                });
                contig_tx_lists.push(vec![ContigTxOcc::new(tx_id, i as u32, true)]);
                i += clen;
            }
        }
    }
    drop(enc_seqs);
    eprintln!("done");

    eprint!("[build] creating equivalence classes ... ");
    let mut ec_offsets: Vec<u32> = Vec::with_capacity(num_targets + contigs.len() / 2 + 1);
    let mut ec_txs: Vec<u32> = Vec::with_capacity(num_targets + contigs.len() * 2);
    ec_offsets.push(0);
    for t in 0..num_targets {
        ec_txs.push(t as u32);
        ec_offsets.push(ec_txs.len() as u32);
    }

    let mut multi_ec_map: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut contig_tx_occ: Vec<ContigTxOcc> = Vec::new();
    let mut uniq_txs: Vec<u32> = Vec::new();

    for (cid, mut occs) in contig_tx_lists.into_iter().enumerate() {
        occs.sort_unstable_by_key(|o| (o.tx_id, o.pos()));
        let occ_off = contig_tx_occ.len() as u32;
        contig_tx_occ.extend_from_slice(&occs);
        contigs[cid].tx_occ_offset = occ_off;
        contigs[cid].tx_occ_len = occs.len() as u32;

        uniq_txs.clear();
        for o in &occs {
            if uniq_txs.last().copied() != Some(o.tx_id) {
                uniq_txs.push(o.tx_id);
            }
        }

        let ec_id = if uniq_txs.len() == 1 {
            uniq_txs[0]
        } else if let Some(&existing) = multi_ec_map.get(&uniq_txs) {
            existing
        } else {
            let new_id = (ec_offsets.len() - 1) as u32;
            ec_txs.extend_from_slice(&uniq_txs);
            ec_offsets.push(ec_txs.len() as u32);
            multi_ec_map.insert(uniq_txs.clone(), new_id);
            new_id
        };
        contigs[cid].ec_id = ec_id;
    }
    drop(multi_ec_map);
    eprintln!("done");

    // Pass 4: Parallel lock-free flat table construction using monotonic top-6-bit fast_range partition!
    let table_cap = if num_kmers == 0 {
        0usize
    } else {
        ((num_kmers as usize).saturating_mul(3) / 2).max(64)
    };
    let mut kmer_table: Vec<KfastSlot> = Vec::with_capacity(table_cap);
    let cap_u64 = table_cap as u64;

    if table_cap > 0 {
        // Partition bounds `[bounds[p], bounds[p+1])` where every key in shard `p`
        // hashes via `fast_range(hash64(key), cap)` strictly inside `[bounds[p], bounds[p+1])`.
        let mut bounds = [0usize; NUM_SHARDS + 1];
        for (p, b) in bounds.iter_mut().enumerate() {
            *b = (((p as u128) * (table_cap as u128)) >> 6) as usize;
        }
        bounds[NUM_SHARDS] = table_cap;

        let n_workers = threads.min(NUM_SHARDS);
        let shards_per_worker = NUM_SHARDS.div_ceil(n_workers);

        let overflows: Vec<Vec<KfastSlot>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            let mut tbl_rem: &mut [std::mem::MaybeUninit<KfastSlot>] =
                &mut kmer_table.spare_capacity_mut()[..table_cap];
            let mut sh_iter = shards.drain(..);
            let mut p_cur = 0usize;

            while p_cur < NUM_SHARDS {
                let p_end = (p_cur + shards_per_worker).min(NUM_SHARDS);
                let slice_len = bounds[p_end] - bounds[p_cur];
                let (tbl_chunk_uninit, rest) = tbl_rem.split_at_mut(slice_len);
                tbl_rem = rest;
                let base_off = bounds[p_cur];
                let my_shards: Vec<ShardTable> = sh_iter.by_ref().take(p_end - p_cur).collect();
                p_cur = p_end;

                handles.push(scope.spawn(move || {
                    for slot in tbl_chunk_uninit.iter_mut() {
                        slot.write(KfastSlot::empty());
                    }
                    // SAFETY: Every element of `tbl_chunk_uninit` was just initialized above.
                    let tbl_chunk = unsafe {
                        std::slice::from_raw_parts_mut(
                            tbl_chunk_uninit.as_mut_ptr() as *mut KfastSlot,
                            tbl_chunk_uninit.len(),
                        )
                    };
                    let mut ovf = Vec::new();
                    let chunk_len = tbl_chunk.len();
                    for sh in my_shards {
                        for e in sh.entries {
                            if e.key != EMPTY_KEY {
                                let global_s = fast_range(hash64(e.key), cap_u64);
                                let mut local_s = global_s.saturating_sub(base_off);
                                let slot = KfastSlot {
                                    key: e.key,
                                    contig_id: e.contig_id,
                                    pos_and_sense: e.pos_and_sense,
                                };
                                while local_s < chunk_len && tbl_chunk[local_s].key != EMPTY_KEY {
                                    local_s += 1;
                                }
                                if local_s < chunk_len {
                                    tbl_chunk[local_s] = slot;
                                } else {
                                    ovf.push(slot);
                                }
                            }
                        }
                    }
                    ovf
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // SAFETY: All disjoint slices covering `0..table_cap` were initialized by workers above.
        unsafe {
            kmer_table.set_len(table_cap);
        }

        for ovf_vec in overflows {
            for slot in ovf_vec {
                let mut s = fast_range(hash64(slot.key), cap_u64);
                while kmer_table[s].key != EMPTY_KEY {
                    s += 1;
                    if s == table_cap {
                        s = 0;
                    }
                }
                kmer_table[s] = slot;
            }
        }
    }

    eprintln!(
        "[build] target de Bruijn graph has {} contigs and contains {} k-mers",
        contigs.len(),
        num_kmers
    );

    Ok(KallistoIndex {
        k,
        target_names,
        num_kmers,
        target_n_bases: target_seqs.n_bases,
        contig_n_bases: contig_seqs.n_bases,
        storage: IndexStorage::Owned {
            target_lens,
            target_seq_offsets,
            target_seq_words: target_seqs.words,
            contigs,
            contig_seq_words: contig_seqs.words,
            contig_tx_occ,
            ec_offsets,
            ec_txs,
            kmer_table,
        },
    })
}

pub fn inspect_index(index: &KallistoIndex, gfa_path: Option<&Path>) -> io::Result<()> {
    eprintln!("#[inspect] Index version number = {}", KALLISTO_INDEX_VERSION);
    eprintln!("#[inspect] k = {}", index.k);
    eprintln!("#[inspect] number of targets = {}", index.num_targets());
    eprintln!("#[inspect] number of equivalence classes = {}", index.num_ecs());
    eprintln!("#[inspect] number of contigs = {}", index.contigs().len());
    eprintln!("#[inspect] Number of k-mers in index = {}", index.num_kmers);

    let mut ec_size_counts: HashMap<usize, usize> = HashMap::new();
    for ec_id in 0..index.num_ecs() {
        let sz = index.ec_slice(ec_id as u32).len();
        *ec_size_counts.entry(sz).or_insert(0) += 1;
    }
    let mut kmer_ec_size: HashMap<usize, u64> = HashMap::new();
    for c in index.contigs() {
        let sz = index.ec_slice(c.ec_id).len();
        *kmer_ec_size.entry(sz).or_insert(0) += c.len_kmers as u64;
    }

    let mut sizes: Vec<usize> = ec_size_counts.keys().copied().collect();
    sizes.sort_unstable();
    println!("#EC.size\tNum.targets");
    for sz in &sizes {
        println!("{}\t{}", sz, ec_size_counts[sz]);
    }
    println!("\n");
    let mut ksizes: Vec<usize> = kmer_ec_size.keys().copied().collect();
    ksizes.sort_unstable();
    println!("#EC.size\tNum.kmers");
    for sz in &ksizes {
        println!("{}\t{}", sz, kmer_ec_size[sz]);
    }

    if let Some(gfa) = gfa_path {
        let f = File::create(gfa)?;
        let mut w = BufWriter::new(f);
        writeln!(w, "H\tVN:Z:1.0")?;
        for (cid, c) in index.contigs().iter().enumerate() {
            let seq_len = c.len_kmers as usize + index.k as usize - 1;
            let ascii = index.decode_contig_ascii(c.seq_base_offset, seq_len);
            let seq_str = std::str::from_utf8(&ascii).unwrap_or("");
            let txs = index.ec_slice(c.ec_id);
            write!(w, "S\t{}\t{}\tXT:S:", cid, seq_str)?;
            for (j, &t) in txs.iter().enumerate() {
                if j > 0 {
                    write!(w, ",")?;
                }
                write!(w, "{}", index.target_names[t as usize])?;
            }
            writeln!(w)?;
        }
        w.flush()?;
    }

    Ok(())
}

//! Native readers for the Kraken 2 database files: `opts.k2d`, `hash.k2d`,
//! `taxo.k2d`. Layouts follow Kraken 2.0.9-beta (`kraken2_data.h`,
//! `compact_hash.cc`, `taxonomy.cc`).

use crate::fastmod::FastMod;
use crate::util::{Fatal, MappedFile};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// `IndexOptions` as written by `build_db` (56 bytes on x86-64).
#[derive(Clone, Copy, Debug, Default)]
pub struct IndexOptions {
    pub k: usize,
    pub l: usize,
    pub spaced_seed_mask: u64,
    pub toggle_mask: u64,
    pub dna_db: bool,
    pub minimum_acceptable_hash_value: u64,
    pub revcom_version: i32,
}

impl IndexOptions {
    pub fn load(path: &str) -> IndexOptions {
        // Upstream zero-initialises the struct and reads up to sizeof() bytes,
        // so short (old) option files leave trailing fields zero.
        let data = std::fs::read(path).unwrap_or_default();
        let mut raw = [0u8; 56];
        let n = data.len().min(56);
        raw[..n].copy_from_slice(&data[..n]);
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        IndexOptions {
            k: u64_at(0) as usize,
            l: u64_at(8) as usize,
            spaced_seed_mask: u64_at(16),
            toggle_mask: u64_at(24),
            dna_db: raw[32] != 0,
            minimum_acceptable_hash_value: u64_at(40),
            revcom_version: i32::from_le_bytes(raw[48..52].try_into().unwrap()),
        }
    }
}

#[inline(always)]
pub fn murmur3(key: u64) -> u64 {
    let mut k = key;
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
    k ^= k >> 33;
    k
}

pub const HASH_HEADER_BYTES: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct HashHeader {
    pub capacity: u64,
    pub size: u64,
    pub key_bits: u64,
    pub value_bits: u64,
}

impl HashHeader {
    pub fn read(file: &File) -> HashHeader {
        Self::try_read(file).unwrap_or_else(|e| e.exit())
    }

    pub fn try_read(file: &File) -> Result<HashHeader, Fatal> {
        let mut h = [0u8; HASH_HEADER_BYTES];
        if file.read_exact_at(&mut h, 0).is_err() {
            return Err(Fatal::upstream(71, "Error reading in hash table"));
        }
        let f = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap());
        Ok(HashHeader { capacity: f(0), size: f(8), key_bits: f(16), value_bits: f(24) })
    }
    pub fn table_bytes(&self) -> u64 {
        self.capacity * 4
    }
}

/// Backing store of the 32-bit compact hash cells.
pub enum TableStore {
    /// Anonymous (huge-page advised) memory filled by parallel pread.
    Owned { ptr: *mut u32, bytes: usize },
    /// `--memory-mapping` (and GPU mode): the file itself is mapped, nothing is loaded.
    Mapped(MappedFile),
}

unsafe impl Send for TableStore {}
unsafe impl Sync for TableStore {}

impl Drop for TableStore {
    fn drop(&mut self) {
        if let TableStore::Owned { ptr, bytes } = *self {
            if bytes > 0 {
                unsafe { libc::munmap(ptr as *mut libc::c_void, bytes) };
            }
        }
    }
}

pub struct CompactHashTable {
    pub header: HashHeader,
    pub cells: *const u32,
    pub capacity: u64,
    pub value_bits: u32,
    pub value_mask: u32,
    pub fmod: FastMod,
    pub store: TableStore,
}

unsafe impl Send for CompactHashTable {}
unsafe impl Sync for CompactHashTable {}

impl CompactHashTable {
    fn with_store(header: HashHeader, cells: *const u32, store: TableStore) -> Result<Self, Fatal> {
        if header.capacity == 0 {
            return Err(Fatal::tool(65, "hash table capacity is zero"));
        }
        if header.value_bits == 0 || header.value_bits >= 32 || header.capacity > (u64::MAX >> 3) {
            return Err(Fatal::tool(65, "malformed hash table header"));
        }
        let value_bits = header.value_bits as u32;
        Ok(CompactHashTable {
            header,
            cells,
            capacity: header.capacity,
            value_bits,
            value_mask: ((1u64 << value_bits) - 1) as u32,
            fmod: FastMod::new(header.capacity),
            store,
        })
    }

    /// Load the table into anonymous memory, using `io_threads` parallel
    /// readers; `numa_interleave` spreads it over all NUMA nodes (worth it
    /// once several worker threads probe it, a ~15% loss for a single one).
    pub fn load(path: &str, io_threads: usize, numa_interleave: bool) -> Self {
        Self::try_load(path, io_threads, numa_interleave).unwrap_or_else(|e| e.exit())
    }

    pub fn try_load(path: &str, io_threads: usize, numa_interleave: bool) -> Result<Self, Fatal> {
        let file = File::open(path).map_err(|e| Fatal::tool(66, format!("unable to open {}: {}", path, e)))?;
        let header = HashHeader::try_read(&file)?;
        if header.capacity == 0 || header.capacity > (u64::MAX >> 3) {
            return Err(Fatal::tool(65, "malformed hash table header"));
        }
        let bytes = header.table_bytes() as usize;
        let ptr = alloc_huge(bytes, numa_interleave)?;
        let store = TableStore::Owned { ptr, bytes }; // frees on error
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, bytes) };
        parallel_pread(&file, HASH_HEADER_BYTES as u64, dst, io_threads.max(1))?;
        Self::with_store(header, ptr as *const u32, store)
    }

    /// Map the file without loading it (upstream `-M` / `--memory-mapping`).
    pub fn map(path: &str) -> Self {
        Self::try_map(path).unwrap_or_else(|e| e.exit())
    }

    pub fn try_map(path: &str) -> Result<Self, Fatal> {
        let file = File::open(path).map_err(|e| Fatal::tool(66, format!("unable to open {}: {}", path, e)))?;
        let mf = MappedFile::try_from_file(&file).map_err(|e| Fatal::tool(71, format!("unable to mmap {}: {}", path, e)))?;
        if mf.len() < HASH_HEADER_BYTES {
            return Err(Fatal::upstream(65, format!("Capacity mismatch in {}, aborting", path)));
        }
        let b = mf.bytes();
        let f = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let header = HashHeader { capacity: f(0), size: f(8), key_bits: f(16), value_bits: f(24) };
        if header.capacity > (u64::MAX >> 3) || (mf.len() - HASH_HEADER_BYTES) as u64 != header.table_bytes() {
            return Err(Fatal::upstream(65, format!("Capacity mismatch in {}, aborting", path)));
        }
        let cells = unsafe { b.as_ptr().add(HASH_HEADER_BYTES) } as *const u32;
        Self::with_store(header, cells, TableStore::Mapped(mf))
    }

    /// Header-only handle for when the cells live in VRAM.
    #[inline(always)]
    pub fn cell(&self, idx: u64) -> u32 {
        unsafe { *self.cells.add(idx as usize) }
    }

    /// Start of the probe sequence for `key`: (murmur hash, first index).
    #[inline(always)]
    pub fn probe_start(&self, key: u64) -> (u64, u64) {
        let hc = murmur3(key);
        (hc, self.fmod.rem(hc))
    }

    #[inline(always)]
    pub fn prefetch(&self, idx: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.cells.add(idx as usize) as *const i8, _MM_HINT_T0);
        }
    }

    /// `CompactHashTable::Get` with linear probing (upstream builds with
    /// `-DLINEAR_PROBING`).
    #[inline(always)]
    pub fn get_from(&self, hc: u64, first_idx: u64) -> u32 {
        let compacted_key = (hc >> (32 + self.value_bits)) as u32;
        let mut idx = first_idx;
        loop {
            let c = self.cell(idx);
            let v = c & self.value_mask;
            if v == 0 {
                return 0;
            }
            if (c >> self.value_bits) == compacted_key {
                return v;
            }
            idx += 1;
            if idx == self.capacity {
                idx = 0;
            }
            if idx == first_idx {
                return 0;
            }
        }
    }

    #[inline]
    pub fn get(&self, key: u64) -> u32 {
        let (hc, idx) = self.probe_start(key);
        self.get_from(hc, idx)
    }
}

fn alloc_huge(bytes: usize, numa_interleave: bool) -> Result<*mut u32, Fatal> {
    if bytes == 0 {
        return Ok(std::ptr::NonNull::<u32>::dangling().as_ptr());
    }
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return Err(Fatal::upstream(71, "unable to allocate hash table memory"));
        }
        libc::madvise(p, bytes, libc::MADV_HUGEPAGE);
        if numa_interleave {
            interleave_numa(p, bytes);
        }
        Ok(p as *mut u32)
    }
}

/// Spread the (not yet touched) pages over all online NUMA nodes. Random
/// probes from every core then share all memory controllers instead of
/// queueing on the node that happened to fault the table in.
fn interleave_numa(p: *mut libc::c_void, bytes: usize) {
    let Ok(online) = std::fs::read_to_string("/sys/devices/system/node/online") else { return };
    let mut mask = [0u64; 16]; // up to 1024 nodes
    let mut nodes = 0;
    for part in online.trim().split(',').filter(|x| !x.is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a.parse::<usize>(), b.parse::<usize>()),
            None => (part.parse::<usize>(), part.parse::<usize>()),
        };
        let (Ok(a), Ok(b)) = (a, b) else { return };
        for n in a..=b.min(mask.len() * 64 - 1) {
            mask[n / 64] |= 1 << (n % 64);
            nodes += 1;
        }
    }
    if nodes < 2 {
        return;
    }
    const MPOL_INTERLEAVE: libc::c_long = 3;
    // best effort: a refused policy (e.g. cpuset limits) keeps the default
    unsafe {
        libc::syscall(libc::SYS_mbind, p, bytes, MPOL_INTERLEAVE, mask.as_ptr(), (mask.len() * 64) as libc::c_ulong, 0 as libc::c_uint);
    }
}

/// Read `dst.len()` bytes at `offset` with several threads.
pub fn parallel_pread(file: &File, offset: u64, dst: &mut [u8], threads: usize) -> Result<(), Fatal> {
    parallel_pread_chunked(file, offset, dst, threads, 64 << 20)
}

/// `parallel_pread` with an explicit per-request chunk size.
pub fn parallel_pread_chunked(file: &File, offset: u64, dst: &mut [u8], threads: usize, chunk: usize) -> Result<(), Fatal> {
    let chunk = chunk.max(1);
    let n = dst.len();
    let nchunks = n.div_ceil(chunk).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let base = dst.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for _ in 0..threads.min(nchunks) {
            s.spawn(|| loop {
                let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if c >= nchunks {
                    break;
                }
                let start = c * chunk;
                let len = chunk.min(n - start);
                let buf = unsafe { std::slice::from_raw_parts_mut((base + start) as *mut u8, len) };
                if file.read_exact_at(buf, offset + start as u64).is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(Fatal::upstream(71, "Error reading in hash table"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct TaxonomyNode {
    pub parent_id: u64,
    pub first_child: u64,
    pub child_count: u64,
    pub name_offset: u64,
    pub rank_offset: u64,
    pub external_id: u64,
    pub godparent_id: u64,
}

pub struct Taxonomy {
    pub nodes: Vec<TaxonomyNode>,
    pub name_data: Vec<u8>,
    pub rank_data: Vec<u8>,
    /// parent of each internal node, as u32 for compact ancestor walks
    pub parents: Vec<u32>,
}

impl Taxonomy {
    pub fn load(path: &str) -> Taxonomy {
        Self::try_load(path).unwrap_or_else(|e| e.exit())
    }

    pub fn try_load(path: &str) -> Result<Taxonomy, Fatal> {
        let data = std::fs::read(path).map_err(|e| Fatal::tool(66, format!("unable to read {}: {}", path, e)))?;
        if data.len() < 8 + 24 || &data[..8] != b"K2TAXDAT" {
            return Err(Fatal::upstream(65, format!("malformed taxonomy file {}", path)));
        }
        let g = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
        let f = |o: usize| g(o) as usize;
        let (node_count, name_len, rank_len) = (f(8), f(16), f(24));
        let nodes_off = 32usize;
        let names_off = node_count
            .checked_mul(56)
            .and_then(|b| b.checked_add(nodes_off))
            .ok_or_else(|| Fatal::upstream(65, format!("read exhausted taxonomy information in {}", path)))?;
        let ranks_off = names_off.saturating_add(name_len);
        if names_off > data.len() || ranks_off.saturating_add(rank_len) > data.len() {
            return Err(Fatal::upstream(65, format!("read exhausted taxonomy information in {}", path)));
        }
        let mut nodes = Vec::with_capacity(node_count);
        for i in 0..node_count {
            let o = nodes_off + i * 56;
            nodes.push(TaxonomyNode {
                parent_id: g(o),
                first_child: g(o + 8),
                child_count: g(o + 16),
                name_offset: g(o + 24),
                rank_offset: g(o + 32),
                external_id: g(o + 40),
                godparent_id: g(o + 48),
            });
        }
        if node_count >= u32::MAX as usize - 4 {
            return Err(Fatal::tool(65, "taxonomy too large"));
        }
        if nodes.iter().any(|n| n.parent_id >= node_count as u64) {
            return Err(Fatal::tool(65, format!("malformed taxonomy file {}", path)));
        }
        let parents = nodes.iter().map(|n| n.parent_id as u32).collect();
        Ok(Taxonomy {
            nodes,
            name_data: data[names_off..names_off + name_len].to_vec(),
            rank_data: data[ranks_off..ranks_off + rank_len].to_vec(),
            parents,
        })
    }

    fn cstr(buf: &[u8], off: u64) -> &[u8] {
        let off = (off as usize).min(buf.len());
        let s = &buf[off..];
        match memchr::memchr(0, s) {
            Some(e) => &s[..e],
            None => s,
        }
    }

    pub fn name(&self, id: usize) -> &[u8] {
        Self::cstr(&self.name_data, self.nodes[id].name_offset)
    }

    pub fn rank(&self, id: usize) -> &[u8] {
        Self::cstr(&self.rank_data, self.nodes[id].rank_offset)
    }

    #[inline]
    pub fn is_a_ancestor_of_b(&self, a: u32, mut b: u32) -> bool {
        if a == 0 || b == 0 {
            return false;
        }
        while b > a {
            b = self.parents[b as usize];
        }
        b == a
    }

    #[inline]
    pub fn lca(&self, mut a: u32, mut b: u32) -> u32 {
        if a == 0 || b == 0 {
            return if a != 0 { a } else { b };
        }
        while a != b {
            if a > b {
                a = self.parents[a as usize];
            } else {
                b = self.parents[b as usize];
            }
        }
        a
    }
}

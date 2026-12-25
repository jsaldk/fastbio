//! Multi-threaded 256-partition cache-resident CPU k-mer counter + opt-in dual CUDA 13/12 backend.

use crate::cli::{DeviceMode, KmcOpts};
use crate::cuda_dl::CudaBackend;
use crate::db::{self, SortedBucket128, SortedBucket64, NUM_BUCKETS};
use crate::kmer::{
    radix_sort_soa_u128_u32_with_scratch, radix_sort_soa_u128_u64_with_scratch,
    radix_sort_soa_u64_u32, radix_sort_soa_u64_u32_with_scratch,
    radix_sort_soa_u64_u64_with_scratch, RadixScratchU128U32, RadixScratchU128U64,
    RadixScratchU64U32, RadixScratchU64U64, WideKmerState,
};
use crate::seqio::{
    detect_format, fasta_lookback_bases, is_gzip_magic, parse_fasta_slice, parse_fastq_slice,
    split_fasta_chunks, split_fastq_chunks, AutoReader, MmapFile, SeqFormat,
};
use crate::simd::{configure_simd, extract_kmers, KmcKmerState};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const EMPTY_KEY64: u64 = u64::MAX;

struct CountStats {
    below_min: u64,
    above_max: u64,
    total_kmers: u64,
}

/// Fast L2/L3-cache-resident open-addressing hash table for a single `k <= 31` partition.
struct PartTable64 {
    keys: Vec<u64>,
    counts: Vec<u32>,
    overflow: HashMap<u64, u64>,
    len: usize,
    mask: usize,
    shift: u32,
}

impl PartTable64 {
    fn empty() -> Self {
        Self {
            keys: Vec::new(),
            counts: Vec::new(),
            overflow: HashMap::new(),
            len: 0,
            mask: 0,
            shift: 64,
        }
    }

    fn ensure_init(&mut self, min_cap: usize) {
        if !self.keys.is_empty() {
            return;
        }
        let cap = min_cap.max(256).next_power_of_two();
        self.keys = vec![EMPTY_KEY64; cap];
        self.counts = vec![0u32; cap];
        self.mask = cap - 1;
        self.shift = 64 - cap.trailing_zeros();
    }

    #[inline(always)]
    fn hash_slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[cold]
    fn grow(&mut self, min_cap: usize) {
        let new_cap = (self.keys.len() * 2).max(min_cap.max(256).next_power_of_two());
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_cap.trailing_zeros();
        let mut new_keys = vec![EMPTY_KEY64; new_cap];
        let mut new_counts = vec![0u32; new_cap];

        for i in 0..self.keys.len() {
            let k = unsafe { *self.keys.get_unchecked(i) };
            if k != EMPTY_KEY64 {
                let mut slot = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> new_shift) as usize;
                while unsafe { *new_keys.get_unchecked(slot) } != EMPTY_KEY64 {
                    slot = (slot + 1) & new_mask;
                }
                unsafe {
                    *new_keys.get_unchecked_mut(slot) = k;
                    *new_counts.get_unchecked_mut(slot) = *self.counts.get_unchecked(i);
                }
            }
        }
        self.keys = new_keys;
        self.counts = new_counts;
        self.mask = new_mask;
        self.shift = new_shift;
    }

    #[cold]
    fn handle_overflow(&mut self, key: u64, slot: usize, delta: u32) {
        let c = unsafe { self.counts.get_unchecked_mut(slot) };
        if *c == u32::MAX {
            *self.overflow.entry(key).or_insert(u32::MAX as u64) += delta as u64;
        } else {
            let full = (*c as u64) + (delta as u64);
            *c = u32::MAX;
            self.overflow.insert(key, full);
        }
    }

    #[inline(always)]
    fn add_count(&mut self, key: u64, delta: u32) {
        if self.keys.is_empty() {
            self.ensure_init(256);
        }
        let mut slot = self.hash_slot(key);
        loop {
            let cur = unsafe { *self.keys.get_unchecked(slot) };
            if cur == key {
                let c = unsafe { self.counts.get_unchecked_mut(slot) };
                if *c <= u32::MAX - delta && *c != u32::MAX {
                    *c += delta;
                } else {
                    self.handle_overflow(key, slot, delta);
                }
                return;
            }
            if cur == EMPTY_KEY64 {
                unsafe {
                    *self.keys.get_unchecked_mut(slot) = key;
                    *self.counts.get_unchecked_mut(slot) = delta;
                }
                self.len += 1;
                if self.len * 10 >= self.keys.len() * 6 {
                    self.grow(self.keys.len() * 2);
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn insert_slice(&mut self, kmers: &[u64], init_hint: usize) {
        let n = kmers.len();
        if n == 0 {
            return;
        }
        if self.keys.is_empty() {
            let init = init_hint.max(n * 2).clamp(1024, 1 << 18);
            self.ensure_init(init);
        }
        const PREFETCH_DIST: usize = 8;
        let mut grow_limit = (self.keys.len() * 6) / 10;
        for i in 0..n {
            #[cfg(target_arch = "x86_64")]
            if i + PREFETCH_DIST < n {
                let pk = unsafe { *kmers.get_unchecked(i + PREFETCH_DIST) };
                let pslot = self.hash_slot(pk);
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        self.keys.as_ptr().add(pslot) as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            let key = unsafe { *kmers.get_unchecked(i) };
            let mut slot = self.hash_slot(key);
            loop {
                let cur = unsafe { *self.keys.get_unchecked(slot) };
                if cur == key {
                    let c = unsafe { self.counts.get_unchecked_mut(slot) };
                    if *c < u32::MAX - 1 {
                        *c += 1;
                    } else {
                        self.handle_overflow(key, slot, 1);
                    }
                    break;
                }
                if cur == EMPTY_KEY64 {
                    unsafe {
                        *self.keys.get_unchecked_mut(slot) = key;
                        *self.counts.get_unchecked_mut(slot) = 1;
                    }
                    self.len += 1;
                    if self.len >= grow_limit {
                        self.grow(self.keys.len() * 2);
                        grow_limit = (self.keys.len() * 6) / 10;
                    }
                    break;
                }
                slot = (slot + 1) & self.mask;
            }
        }
    }

    fn drain_sorted(
        &mut self,
        min_count: u64,
        max_count: u64,
        max_counter: u64,
        sort_bits: u32,
        sc32: &mut RadixScratchU64U32,
        sc64: &mut RadixScratchU64U64,
    ) -> (SortedBucket64, CountStats) {
        if self.len == 0 || self.keys.is_empty() {
            self.keys = Vec::new();
            self.counts = Vec::new();
            self.overflow = HashMap::new();
            return (
                SortedBucket64::empty(),
                CountStats {
                    below_min: 0,
                    above_max: 0,
                    total_kmers: 0,
                },
            );
        }

        let mut below_min = 0u64;
        let mut above_max = 0u64;
        let mut total_kmers = 0u64;

        if self.overflow.is_empty() && max_counter <= u32::MAX as u64 {
            let mut out_k = Vec::with_capacity(self.len);
            let mut out_c = Vec::with_capacity(self.len);
            let lo32 = min_count.min(u32::MAX as u64) as u32;
            let hi32 = max_count.min(u32::MAX as u64) as u32;
            let cs32 = max_counter as u32;
            for i in 0..self.keys.len() {
                let k = unsafe { *self.keys.get_unchecked(i) };
                if k != EMPTY_KEY64 {
                    let c = unsafe { *self.counts.get_unchecked(i) };
                    total_kmers += c as u64;
                    if (c as u64) < min_count {
                        below_min += 1;
                    } else if (c as u64) > max_count {
                        above_max += 1;
                    } else if c >= lo32 && c <= hi32 {
                        out_k.push(k);
                        out_c.push(c.min(cs32));
                    }
                }
            }
            self.keys = Vec::new();
            self.counts = Vec::new();
            radix_sort_soa_u64_u32_with_scratch(&mut out_k, &mut out_c, sort_bits, sc32);
            (
                SortedBucket64 {
                    keys: out_k,
                    counts_u32: out_c,
                    counts_u64: Vec::new(),
                },
                CountStats {
                    below_min,
                    above_max,
                    total_kmers,
                },
            )
        } else {
            let mut out_k = Vec::with_capacity(self.len);
            let mut out_c64 = Vec::with_capacity(self.len);
            let mut any_over_u32 = false;
            for i in 0..self.keys.len() {
                let k = unsafe { *self.keys.get_unchecked(i) };
                if k != EMPTY_KEY64 {
                    let c = if self.counts[i] == u32::MAX {
                        self.overflow.get(&k).copied().unwrap_or(u32::MAX as u64)
                    } else {
                        self.counts[i] as u64
                    };
                    total_kmers += c;
                    if c < min_count {
                        below_min += 1;
                    } else if c > max_count {
                        above_max += 1;
                    } else {
                        let capped = c.min(max_counter);
                        if capped > u32::MAX as u64 {
                            any_over_u32 = true;
                        }
                        out_k.push(k);
                        out_c64.push(capped);
                    }
                }
            }
            self.keys = Vec::new();
            self.counts = Vec::new();
            self.overflow = HashMap::new();
            if any_over_u32 {
                radix_sort_soa_u64_u64_with_scratch(&mut out_k, &mut out_c64, sort_bits, sc64);
                (
                    SortedBucket64 {
                        keys: out_k,
                        counts_u32: Vec::new(),
                        counts_u64: out_c64,
                    },
                    CountStats {
                        below_min,
                        above_max,
                        total_kmers,
                    },
                )
            } else {
                let mut out_c32: Vec<u32> = out_c64.into_iter().map(|v| v as u32).collect();
                radix_sort_soa_u64_u32_with_scratch(&mut out_k, &mut out_c32, sort_bits, sc32);
                (
                    SortedBucket64 {
                        keys: out_k,
                        counts_u32: out_c32,
                        counts_u64: Vec::new(),
                    },
                    CountStats {
                        below_min,
                        above_max,
                        total_kmers,
                    },
                )
            }
        }
    }
}

/// Open-addressing hash table for wide k-mers (`32 <= k <= 64`). Uses `counts[slot] == 0` as empty
/// so all 128-bit k-mer patterns (including 64 'T's = `u128::MAX`) are valid without collision.
struct PartTable128 {
    keys: Vec<u128>,
    counts: Vec<u32>,
    overflow: HashMap<u128, u64>,
    len: usize,
    mask: usize,
    shift: u32,
}

impl PartTable128 {
    fn empty() -> Self {
        Self {
            keys: Vec::new(),
            counts: Vec::new(),
            overflow: HashMap::new(),
            len: 0,
            mask: 0,
            shift: 64,
        }
    }

    fn ensure_init(&mut self, min_cap: usize) {
        if !self.keys.is_empty() {
            return;
        }
        let cap = min_cap.max(256).next_power_of_two();
        self.keys = vec![0u128; cap];
        self.counts = vec![0u32; cap];
        self.mask = cap - 1;
        self.shift = 64 - cap.trailing_zeros();
    }

    #[inline(always)]
    fn hash_slot(&self, key: u128) -> usize {
        let lo = key as u64;
        let hi = (key >> 64) as u64;
        let h = (lo ^ hi.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> self.shift) as usize
    }

    #[cold]
    fn grow(&mut self, min_cap: usize) {
        let new_cap = (self.keys.len() * 2).max(min_cap.max(256).next_power_of_two());
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_cap.trailing_zeros();
        let mut new_keys = vec![0u128; new_cap];
        let mut new_counts = vec![0u32; new_cap];

        for i in 0..self.keys.len() {
            let c = unsafe { *self.counts.get_unchecked(i) };
            if c != 0 {
                let k = unsafe { *self.keys.get_unchecked(i) };
                let lo = k as u64;
                let hi = (k >> 64) as u64;
                let h =
                    (lo ^ hi.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut slot = (h >> new_shift) as usize;
                while unsafe { *new_counts.get_unchecked(slot) } != 0 {
                    slot = (slot + 1) & new_mask;
                }
                unsafe {
                    *new_keys.get_unchecked_mut(slot) = k;
                    *new_counts.get_unchecked_mut(slot) = c;
                }
            }
        }
        self.keys = new_keys;
        self.counts = new_counts;
        self.mask = new_mask;
        self.shift = new_shift;
    }

    fn insert_slice(&mut self, kmers: &[u128], init_hint: usize) {
        let n = kmers.len();
        if n == 0 {
            return;
        }
        if self.keys.is_empty() {
            let init = init_hint.max(n * 2).clamp(1024, 1 << 17);
            self.ensure_init(init);
        }
        const PREFETCH_DIST: usize = 8;
        let mut grow_limit = (self.keys.len() * 6) / 10;
        for i in 0..n {
            #[cfg(target_arch = "x86_64")]
            if i + PREFETCH_DIST < n {
                let pk = unsafe { *kmers.get_unchecked(i + PREFETCH_DIST) };
                let pslot = self.hash_slot(pk);
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        self.keys.as_ptr().add(pslot) as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                    std::arch::x86_64::_mm_prefetch(
                        self.counts.as_ptr().add(pslot) as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
            let key = unsafe { *kmers.get_unchecked(i) };
            let mut slot = self.hash_slot(key);
            loop {
                let c = unsafe { *self.counts.get_unchecked(slot) };
                if c == 0 {
                    unsafe {
                        *self.keys.get_unchecked_mut(slot) = key;
                        *self.counts.get_unchecked_mut(slot) = 1;
                    }
                    self.len += 1;
                    if self.len >= grow_limit {
                        self.grow(self.keys.len() * 2);
                        grow_limit = (self.keys.len() * 6) / 10;
                    }
                    break;
                }
                if unsafe { *self.keys.get_unchecked(slot) } == key {
                    if c < u32::MAX - 1 {
                        unsafe {
                            *self.counts.get_unchecked_mut(slot) = c + 1;
                        }
                    } else if c == u32::MAX {
                        *self.overflow.entry(key).or_insert(u32::MAX as u64) += 1;
                    } else {
                        unsafe {
                            *self.counts.get_unchecked_mut(slot) = u32::MAX;
                        }
                        self.overflow.insert(key, c as u64 + 1);
                    }
                    break;
                }
                slot = (slot + 1) & self.mask;
            }
        }
    }

    fn drain_sorted(
        &mut self,
        min_count: u64,
        max_count: u64,
        max_counter: u64,
        sort_bits: u32,
        sc32: &mut RadixScratchU128U32,
        sc64: &mut RadixScratchU128U64,
    ) -> (SortedBucket128, CountStats) {
        if self.len == 0 || self.keys.is_empty() {
            self.keys = Vec::new();
            self.counts = Vec::new();
            self.overflow = HashMap::new();
            return (
                SortedBucket128::empty(),
                CountStats {
                    below_min: 0,
                    above_max: 0,
                    total_kmers: 0,
                },
            );
        }

        let mut below_min = 0u64;
        let mut above_max = 0u64;
        let mut total_kmers = 0u64;
        let mut out_k = Vec::with_capacity(self.len);
        let mut out_c64 = Vec::with_capacity(self.len);
        let mut any_over_u32 = false;

        for i in 0..self.keys.len() {
            let c_raw = unsafe { *self.counts.get_unchecked(i) };
            if c_raw != 0 {
                let k = unsafe { *self.keys.get_unchecked(i) };
                let c = if c_raw == u32::MAX {
                    self.overflow.get(&k).copied().unwrap_or(u32::MAX as u64)
                } else {
                    c_raw as u64
                };
                total_kmers += c;
                if c < min_count {
                    below_min += 1;
                } else if c > max_count {
                    above_max += 1;
                } else {
                    let capped = c.min(max_counter);
                    if capped > u32::MAX as u64 {
                        any_over_u32 = true;
                    }
                    out_k.push(k);
                    out_c64.push(capped);
                }
            }
        }
        self.keys = Vec::new();
        self.counts = Vec::new();
        self.overflow = HashMap::new();

        if any_over_u32 {
            radix_sort_soa_u128_u64_with_scratch(&mut out_k, &mut out_c64, sort_bits, sc64);
            (
                SortedBucket128 {
                    keys: out_k,
                    counts_u32: Vec::new(),
                    counts_u64: out_c64,
                },
                CountStats {
                    below_min,
                    above_max,
                    total_kmers,
                },
            )
        } else {
            let mut out_c32: Vec<u32> = out_c64.into_iter().map(|v| v as u32).collect();
            radix_sort_soa_u128_u32_with_scratch(&mut out_k, &mut out_c32, sort_bits, sc32);
            (
                SortedBucket128 {
                    keys: out_k,
                    counts_u32: out_c32,
                    counts_u64: Vec::new(),
                },
                CountStats {
                    below_min,
                    above_max,
                    total_kmers,
                },
            )
        }
    }
}

#[inline(always)]
fn part_index_u64(kmer: u64, part_shift: u32) -> usize {
    ((kmer >> part_shift) & 0xFF) as usize
}

#[inline(always)]
fn part_index_u128(kmer: u128, part_shift: u32) -> usize {
    ((kmer >> part_shift) & 0xFF) as usize
}

#[inline]
fn scatter_u64(kmers: &[u64], part_shift: u32, buckets: &mut [Vec<u64>]) {
    for &km in kmers {
        let p = part_index_u64(km, part_shift);
        unsafe { buckets.get_unchecked_mut(p) }.push(km);
    }
}

#[inline]
fn scatter_u128(kmers: &[u128], part_shift: u32, buckets: &mut [Vec<u128>]) {
    for &km in kmers {
        let p = part_index_u128(km, part_shift);
        unsafe { buckets.get_unchecked_mut(p) }.push(km);
    }
}

fn flush_wave_u64(
    thread_buckets: &mut [Vec<Vec<u64>>],
    tables: &[Mutex<PartTable64>],
    threads: usize,
    init_hint: usize,
) {
    let next_part = AtomicUsize::new(0);
    let n_workers = threads.clamp(1, NUM_BUCKETS);
    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| loop {
                let p = next_part.fetch_add(1, Ordering::Relaxed);
                if p >= NUM_BUCKETS {
                    break;
                }
                let incoming: usize = thread_buckets.iter().map(|tb| tb[p].len()).sum();
                if incoming == 0 {
                    continue;
                }
                let mut tbl = tables[p].lock().unwrap();
                if tbl.keys.is_empty() {
                    let init = init_hint.max(incoming / 2).clamp(1024, 1 << 18);
                    tbl.ensure_init(init);
                }
                for tb in thread_buckets.iter() {
                    if !tb[p].is_empty() {
                        tbl.insert_slice(&tb[p], init_hint);
                    }
                }
            });
        }
    });
    for tb in thread_buckets.iter_mut() {
        for b in tb.iter_mut() {
            b.clear();
        }
    }
}

fn flush_wave_u128(
    thread_buckets: &mut [Vec<Vec<u128>>],
    tables: &[Mutex<PartTable128>],
    threads: usize,
    init_hint: usize,
) {
    let next_part = AtomicUsize::new(0);
    let n_workers = threads.clamp(1, NUM_BUCKETS);
    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| loop {
                let p = next_part.fetch_add(1, Ordering::Relaxed);
                if p >= NUM_BUCKETS {
                    break;
                }
                let incoming: usize = thread_buckets.iter().map(|tb| tb[p].len()).sum();
                if incoming == 0 {
                    continue;
                }
                let mut tbl = tables[p].lock().unwrap();
                if tbl.keys.is_empty() {
                    let init = init_hint.max(incoming / 2).clamp(1024, 1 << 17);
                    tbl.ensure_init(init);
                }
                for tb in thread_buckets.iter() {
                    if !tb[p].is_empty() {
                        tbl.insert_slice(&tb[p], init_hint);
                    }
                }
            });
        }
    });
    for tb in thread_buckets.iter_mut() {
        for b in tb.iter_mut() {
            b.clear();
        }
    }
}

enum InputSource {
    Mmap { mmap: MmapFile, fmt: SeqFormat },
    Stream(String),
}

fn open_inputs(paths: &[String], expected_fmt: SeqFormat) -> Result<(Vec<InputSource>, u64), String> {
    let mut sources = Vec::with_capacity(paths.len());
    let mut total_bytes = 0u64;

    for p in paths {
        if p == "-" || p == "/dev/stdin" {
            sources.push(InputSource::Stream(p.clone()));
            continue;
        }
        let path = Path::new(p);
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("cannot open input '{p}': {e}"))?;
        if !meta.is_file() {
            sources.push(InputSource::Stream(p.clone()));
            continue;
        }
        let sz = meta.len();
        if sz == 0 {
            continue;
        }
        let mmap = MmapFile::open(path)
            .map_err(|e| format!("failed to mmap '{p}': {e}"))?;
        let bytes = mmap.as_bytes();
        if is_gzip_magic(bytes) {
            total_bytes = total_bytes.saturating_add(sz.saturating_mul(3));
            sources.push(InputSource::Stream(p.clone()));
        } else {
            let fmt = detect_format(bytes).ok_or_else(|| {
                format!("unrecognized sequence format in '{p}' (expected FASTA or FASTQ)")
            })?;
            if fmt != expected_fmt {
                return Err(format!(
                    "input '{p}' is {:?}, but CLI requested {:?} (use -fa/-fm for FASTA or -fq for FASTQ)",
                    fmt, expected_fmt
                ));
            }
            total_bytes = total_bytes.saturating_add(sz);
            sources.push(InputSource::Mmap { mmap, fmt });
        }
    }
    Ok((sources, total_bytes))
}

/// Fast direct-addressed CPU counter for `k <= 10` (`<= 4^10 = 1,048,576` slots).
fn run_cpu_direct(
    opts: &KmcOpts,
    sources: &[InputSource],
) -> Result<(Vec<SortedBucket64>, CountStats), String> {
    let k = opts.k;
    let space = 1usize << (2 * k);
    let canonical = opts.canonical;
    let threads = opts.threads;
    let part_shift = (2 * k).saturating_sub(8) as u32;

    let mut global_counts = vec![0u64; space];

    for src in sources {
        match src {
            InputSource::Mmap { mmap, fmt } => {
                let data = mmap.as_bytes();
                let chunks = match fmt {
                    SeqFormat::Fasta => split_fasta_chunks(data, threads),
                    SeqFormat::Fastq => split_fastq_chunks(data, threads),
                };
                let n_workers = chunks.len().min(threads).max(1);
                let next_chunk = AtomicUsize::new(0);
                let per_thread: Vec<Mutex<Vec<u64>>> = (0..n_workers)
                    .map(|_| Mutex::new(vec![0u64; space]))
                    .collect();

                std::thread::scope(|s| {
                    for wi in 0..n_workers {
                        let chunks_ref = &chunks;
                        let next_ref = &next_chunk;
                        let local_ref = &per_thread[wi];
                        let fmt_copy = *fmt;
                        s.spawn(move || {
                            let mut counts = local_ref.lock().unwrap();
                            let mut state = KmcKmerState::default();
                            let mut tmp = Vec::with_capacity(65536);
                            loop {
                                let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                if ci >= chunks_ref.len() {
                                    break;
                                }
                                let (a, b) = chunks_ref[ci];
                                match fmt_copy {
                                    SeqFormat::Fasta => {
                                        state.reset();
                                        let lb = fasta_lookback_bases(data, a, k);
                                        let seeded = !lb.is_empty();
                                        if seeded {
                                            let _ = extract_kmers(
                                                &lb, k, canonical, &mut state, &mut tmp,
                                            );
                                        }
                                        let mut first = true;
                                        parse_fasta_slice(&data[a..b], |seq, is_new| {
                                            if is_new && !(first && seeded) {
                                                state.reset();
                                            }
                                            first = false;
                                            let n = extract_kmers(
                                                seq, k, canonical, &mut state, &mut tmp,
                                            );
                                            for &km in &tmp[..n] {
                                                counts[km as usize] += 1;
                                            }
                                        });
                                    }
                                    SeqFormat::Fastq => {
                                        parse_fastq_slice(&data[a..b], |seq| {
                                            state.reset();
                                            let n = extract_kmers(
                                                seq, k, canonical, &mut state, &mut tmp,
                                            );
                                            for &km in &tmp[..n] {
                                                counts[km as usize] += 1;
                                            }
                                        });
                                    }
                                }
                            }
                        });
                    }
                });

                for m in per_thread {
                    let lc = m.into_inner().unwrap();
                    for i in 0..space {
                        global_counts[i] += lc[i];
                    }
                }
            }
            InputSource::Stream(path) => {
                let mut reader = AutoReader::open(path)
                    .map_err(|e| format!("failed to open '{path}': {e}"))?;
                let mut state = KmcKmerState::default();
                let mut tmp = Vec::with_capacity(65536);
                reader
                    .read_all_sequences(opts.format, |seq, is_new| {
                        if is_new {
                            state.reset();
                        }
                        let n = extract_kmers(seq, k, canonical, &mut state, &mut tmp);
                        for &km in &tmp[..n] {
                            global_counts[km as usize] += 1;
                        }
                    })
                    .map_err(|e| format!("failed reading '{path}': {e}"))?;
            }
        }
    }

    let mut buckets: Vec<SortedBucket64> =
        (0..NUM_BUCKETS).map(|_| SortedBucket64::empty()).collect();
    let mut below_min = 0u64;
    let mut above_max = 0u64;
    let mut total_kmers = 0u64;
    let need_u64 = opts.max_counter > u32::MAX as u64
        && global_counts
            .iter()
            .any(|&c| c >= opts.min_count && c <= opts.max_count && c.min(opts.max_counter) > u32::MAX as u64);

    for (km, &c) in global_counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        total_kmers += c;
        if c < opts.min_count {
            below_min += 1;
        } else if c > opts.max_count {
            above_max += 1;
        } else {
            let p = part_index_u64(km as u64, part_shift);
            let capped = c.min(opts.max_counter);
            buckets[p].keys.push(km as u64);
            if need_u64 {
                buckets[p].counts_u64.push(capped);
            } else {
                buckets[p].counts_u32.push(capped as u32);
            }
        }
    }

    Ok((
        buckets,
        CountStats {
            below_min,
            above_max,
            total_kmers,
        },
    ))
}

/// Partitioned 256-bucket CPU counter for `11 <= k <= 31`.
fn run_cpu_partitioned_u64(
    opts: &KmcOpts,
    sources: &[InputSource],
    total_bytes: u64,
) -> Result<(Vec<SortedBucket64>, CountStats), String> {
    let k = opts.k;
    let canonical = opts.canonical;
    let threads = opts.threads;
    let part_shift = (2 * k).saturating_sub(8) as u32;
    let sort_bits = part_shift;
    let divisor = if opts.format == SeqFormat::Fastq {
        1600u64
    } else {
        800u64
    };
    let init_hint = ((total_bytes / divisor) as usize).clamp(4096, 1 << 17);

    let tables: Vec<Mutex<PartTable64>> = (0..NUM_BUCKETS)
        .map(|_| Mutex::new(PartTable64::empty()))
        .collect();

    let mut thread_buckets: Vec<Vec<Vec<u64>>> = (0..threads)
        .map(|_| (0..NUM_BUCKETS).map(|_| Vec::new()).collect())
        .collect();

    let wave_bytes: usize = if opts.format == SeqFormat::Fastq {
        64 * 1024 * 1024
    } else {
        16 * 1024 * 1024
    };

    for src in sources {
        match src {
            InputSource::Mmap { mmap, fmt } => {
                let data = mmap.as_bytes();
                let n_waves = data.len().div_ceil(wave_bytes).max(1);
                let macro_chunks = match fmt {
                    SeqFormat::Fasta => split_fasta_chunks(data, n_waves),
                    SeqFormat::Fastq => split_fastq_chunks(data, n_waves),
                };

                for (wa, wb) in macro_chunks {
                    let wave_data = &data[wa..wb];
                    let sub_chunks = match fmt {
                        SeqFormat::Fasta => split_fasta_chunks(wave_data, threads),
                        SeqFormat::Fastq => split_fastq_chunks(wave_data, threads),
                    };
                    let n_workers = sub_chunks.len().min(threads).max(1);
                    let next_chunk = AtomicUsize::new(0);

                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_workers);
                        for tb in thread_buckets[..n_workers].iter_mut() {
                            let chunks_ref = &sub_chunks;
                            let next_ref = &next_chunk;
                            let fmt_copy = *fmt;
                            handles.push(s.spawn(move || {
                                let mut state = KmcKmerState::default();
                                let mut tmp = Vec::with_capacity(65536);
                                loop {
                                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                    if ci >= chunks_ref.len() {
                                        break;
                                    }
                                    let (sa, sb) = chunks_ref[ci];
                                    let ga = wa + sa;
                                    match fmt_copy {
                                        SeqFormat::Fasta => {
                                            state.reset();
                                            let lb = fasta_lookback_bases(data, ga, k);
                                            let seeded = !lb.is_empty();
                                            if seeded {
                                                let _ = extract_kmers(
                                                    &lb, k, canonical, &mut state, &mut tmp,
                                                );
                                            }
                                            let mut first = true;
                                            parse_fasta_slice(&wave_data[sa..sb], |seq, is_new| {
                                                if is_new && !(first && seeded) {
                                                    state.reset();
                                                }
                                                first = false;
                                                let n = extract_kmers(
                                                    seq, k, canonical, &mut state, &mut tmp,
                                                );
                                                scatter_u64(&tmp[..n], part_shift, tb);
                                            });
                                        }
                                        SeqFormat::Fastq => {
                                            parse_fastq_slice(&wave_data[sa..sb], |seq| {
                                                state.reset();
                                                let n = extract_kmers(
                                                    seq, k, canonical, &mut state, &mut tmp,
                                                );
                                                scatter_u64(&tmp[..n], part_shift, tb);
                                            });
                                        }
                                    }
                                }
                            }));
                        }
                        for h in handles {
                            h.join().unwrap();
                        }
                    });

                    flush_wave_u64(&mut thread_buckets[..n_workers], &tables, threads, init_hint);
                }
            }
            InputSource::Stream(path) => {
                let mut reader = AutoReader::open(path)
                    .map_err(|e| format!("failed to open '{path}': {e}"))?;
                let mut state = KmcKmerState::default();
                let mut tmp = Vec::with_capacity(65536);
                let mut buffered = 0usize;
                let flush_limit = 8_000_000usize;

                reader
                    .read_all_sequences(opts.format, |seq, is_new| {
                        if is_new {
                            state.reset();
                        }
                        let n = extract_kmers(seq, k, canonical, &mut state, &mut tmp);
                        scatter_u64(&tmp[..n], part_shift, &mut thread_buckets[0]);
                        buffered += n;
                        if buffered >= flush_limit {
                            flush_wave_u64(&mut thread_buckets[..1], &tables, threads, init_hint);
                            buffered = 0;
                        }
                    })
                    .map_err(|e| format!("failed reading '{path}': {e}"))?;

                if buffered > 0 {
                    flush_wave_u64(&mut thread_buckets[..1], &tables, threads, init_hint);
                }
            }
        }
    }

    drop(thread_buckets);

    let next_part = AtomicUsize::new(0);
    let results: Vec<Mutex<SortedBucket64>> = (0..NUM_BUCKETS)
        .map(|_| Mutex::new(SortedBucket64::empty()))
        .collect();
    let total_below = AtomicU64::new(0);
    let total_above = AtomicU64::new(0);
    let total_km = AtomicU64::new(0);
    let n_workers = threads.clamp(1, NUM_BUCKETS);

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| {
                let mut sc32 = RadixScratchU64U32::default();
                let mut sc64 = RadixScratchU64U64::default();
                loop {
                    let p = next_part.fetch_add(1, Ordering::Relaxed);
                    if p >= NUM_BUCKETS {
                        break;
                    }
                    let (sorted, st) = {
                        let mut tbl = tables[p].lock().unwrap();
                        tbl.drain_sorted(
                            opts.min_count,
                            opts.max_count,
                            opts.max_counter,
                            sort_bits,
                            &mut sc32,
                            &mut sc64,
                        )
                    };
                    total_below.fetch_add(st.below_min, Ordering::Relaxed);
                    total_above.fetch_add(st.above_max, Ordering::Relaxed);
                    total_km.fetch_add(st.total_kmers, Ordering::Relaxed);
                    *results[p].lock().unwrap() = sorted;
                }
            });
        }
    });

    Ok((
        results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect(),
        CountStats {
            below_min: total_below.load(Ordering::Relaxed),
            above_max: total_above.load(Ordering::Relaxed),
            total_kmers: total_km.load(Ordering::Relaxed),
        },
    ))
}

/// Partitioned 256-bucket CPU counter for wide k-mers (`32 <= k <= 64`).
fn run_cpu_partitioned_u128(
    opts: &KmcOpts,
    sources: &[InputSource],
    total_bytes: u64,
) -> Result<(Vec<SortedBucket128>, CountStats), String> {
    let k = opts.k;
    let canonical = opts.canonical;
    let threads = opts.threads;
    let part_shift = (2 * k).saturating_sub(8) as u32;
    let sort_bits = part_shift;
    let divisor = if opts.format == SeqFormat::Fastq {
        1600u64
    } else {
        800u64
    };
    let init_hint = ((total_bytes / divisor) as usize).clamp(4096, 1 << 16);

    let tables: Vec<Mutex<PartTable128>> = (0..NUM_BUCKETS)
        .map(|_| Mutex::new(PartTable128::empty()))
        .collect();

    let mut thread_buckets: Vec<Vec<Vec<u128>>> = (0..threads)
        .map(|_| (0..NUM_BUCKETS).map(|_| Vec::new()).collect())
        .collect();

    let wave_bytes: usize = if opts.format == SeqFormat::Fastq {
        64 * 1024 * 1024
    } else {
        16 * 1024 * 1024
    };

    for src in sources {
        match src {
            InputSource::Mmap { mmap, fmt } => {
                let data = mmap.as_bytes();
                let n_waves = data.len().div_ceil(wave_bytes).max(1);
                let macro_chunks = match fmt {
                    SeqFormat::Fasta => split_fasta_chunks(data, n_waves),
                    SeqFormat::Fastq => split_fastq_chunks(data, n_waves),
                };

                for (wa, wb) in macro_chunks {
                    let wave_data = &data[wa..wb];
                    let sub_chunks = match fmt {
                        SeqFormat::Fasta => split_fasta_chunks(wave_data, threads),
                        SeqFormat::Fastq => split_fastq_chunks(wave_data, threads),
                    };
                    let n_workers = sub_chunks.len().min(threads).max(1);
                    let next_chunk = AtomicUsize::new(0);

                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_workers);
                        for tb in thread_buckets[..n_workers].iter_mut() {
                            let chunks_ref = &sub_chunks;
                            let next_ref = &next_chunk;
                            let fmt_copy = *fmt;
                            handles.push(s.spawn(move || {
                                let mut state = WideKmerState::default();
                                let mut tmp = Vec::with_capacity(65536);
                                loop {
                                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                                    if ci >= chunks_ref.len() {
                                        break;
                                    }
                                    let (sa, sb) = chunks_ref[ci];
                                    let ga = wa + sa;
                                    match fmt_copy {
                                        SeqFormat::Fasta => {
                                            state.reset();
                                            let lb = fasta_lookback_bases(data, ga, k);
                                            let seeded = !lb.is_empty();
                                            if seeded {
                                                let _ = state.extract(&lb, k, canonical, &mut tmp);
                                            }
                                            let mut first = true;
                                            parse_fasta_slice(&wave_data[sa..sb], |seq, is_new| {
                                                if is_new && !(first && seeded) {
                                                    state.reset();
                                                }
                                                first = false;
                                                let n = state.extract(seq, k, canonical, &mut tmp);
                                                scatter_u128(&tmp[..n], part_shift, tb);
                                            });
                                        }
                                        SeqFormat::Fastq => {
                                            parse_fastq_slice(&wave_data[sa..sb], |seq| {
                                                state.reset();
                                                let n = state.extract(seq, k, canonical, &mut tmp);
                                                scatter_u128(&tmp[..n], part_shift, tb);
                                            });
                                        }
                                    }
                                }
                            }));
                        }
                        for h in handles {
                            h.join().unwrap();
                        }
                    });

                    flush_wave_u128(&mut thread_buckets[..n_workers], &tables, threads, init_hint);
                }
            }
            InputSource::Stream(path) => {
                let mut reader = AutoReader::open(path)
                    .map_err(|e| format!("failed to open '{path}': {e}"))?;
                let mut state = WideKmerState::default();
                let mut tmp = Vec::with_capacity(65536);
                let mut buffered = 0usize;
                let flush_limit = 4_000_000usize;

                reader
                    .read_all_sequences(opts.format, |seq, is_new| {
                        if is_new {
                            state.reset();
                        }
                        let n = state.extract(seq, k, canonical, &mut tmp);
                        scatter_u128(&tmp[..n], part_shift, &mut thread_buckets[0]);
                        buffered += n;
                        if buffered >= flush_limit {
                            flush_wave_u128(&mut thread_buckets[..1], &tables, threads, init_hint);
                            buffered = 0;
                        }
                    })
                    .map_err(|e| format!("failed reading '{path}': {e}"))?;

                if buffered > 0 {
                    flush_wave_u128(&mut thread_buckets[..1], &tables, threads, init_hint);
                }
            }
        }
    }

    drop(thread_buckets);

    let next_part = AtomicUsize::new(0);
    let results: Vec<Mutex<SortedBucket128>> = (0..NUM_BUCKETS)
        .map(|_| Mutex::new(SortedBucket128::empty()))
        .collect();
    let total_below = AtomicU64::new(0);
    let total_above = AtomicU64::new(0);
    let total_km = AtomicU64::new(0);
    let n_workers = threads.clamp(1, NUM_BUCKETS);

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| {
                let mut sc32 = RadixScratchU128U32::default();
                let mut sc64 = RadixScratchU128U64::default();
                loop {
                    let p = next_part.fetch_add(1, Ordering::Relaxed);
                    if p >= NUM_BUCKETS {
                        break;
                    }
                    let (sorted, st) = {
                        let mut tbl = tables[p].lock().unwrap();
                        tbl.drain_sorted(
                            opts.min_count,
                            opts.max_count,
                            opts.max_counter,
                            sort_bits,
                            &mut sc32,
                            &mut sc64,
                        )
                    };
                    total_below.fetch_add(st.below_min, Ordering::Relaxed);
                    total_above.fetch_add(st.above_max, Ordering::Relaxed);
                    total_km.fetch_add(st.total_kmers, Ordering::Relaxed);
                    *results[p].lock().unwrap() = sorted;
                }
            });
        }
    });

    Ok((
        results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect(),
        CountStats {
            below_min: total_below.load(Ordering::Relaxed),
            above_max: total_above.load(Ordering::Relaxed),
            total_kmers: total_km.load(Ordering::Relaxed),
        },
    ))
}

/// Pack a sequence source into flat `'N'`-separated DNA buffers for GPU ingestion.
/// Parallelizes packing across `threads` CPU workers for both large FASTQ and large FASTA mmap inputs!
fn pack_source_for_gpu(
    src: &InputSource,
    expected_fmt: SeqFormat,
    k: usize,
    max_batch: usize,
    threads: usize,
    mut on_batch: impl FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    match src {
        InputSource::Mmap { mmap, fmt } if mmap.len() >= 1024 * 1024 => {
            let data = mmap.as_bytes();
            let raw_wave = match fmt {
                SeqFormat::Fastq => (max_batch * 2).max(16 * 1024 * 1024),
                SeqFormat::Fasta => max_batch.max(16 * 1024 * 1024),
            };
            let n_waves = ((data.len() + raw_wave - 1) / raw_wave).max(1);
            let waves = match fmt {
                SeqFormat::Fastq => split_fastq_chunks(data, n_waves),
                SeqFormat::Fasta => split_fasta_chunks(data, n_waves),
            };

            for (wa, wb) in waves {
                let wdata = &data[wa..wb];
                let sub = match fmt {
                    SeqFormat::Fastq => split_fastq_chunks(wdata, threads.max(1)),
                    SeqFormat::Fasta => split_fasta_chunks(wdata, threads.max(1)),
                };
                let nw = sub.len();
                let mut packed: Vec<Vec<u8>> = (0..nw)
                    .map(|i| {
                        let sz = sub[i].1 - sub[i].0;
                        let est = if *fmt == SeqFormat::Fastq { sz / 2 } else { sz };
                        Vec::with_capacity(est + 1024)
                    })
                    .collect();

                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nw);
                    for (ps, &(sa, sb)) in packed.iter_mut().zip(sub.iter()) {
                        let ga = wa + sa;
                        let fmt_c = *fmt;
                        handles.push(s.spawn(move || match fmt_c {
                            SeqFormat::Fastq => {
                                parse_fastq_slice(&wdata[sa..sb], |seq| {
                                    if !ps.is_empty() {
                                        ps.push(b'N');
                                    }
                                    ps.extend_from_slice(seq);
                                });
                            }
                            SeqFormat::Fasta => {
                                let lb = fasta_lookback_bases(data, ga, k);
                                let seeded = !lb.is_empty();
                                if seeded {
                                    ps.extend_from_slice(&lb);
                                }
                                let mut first = true;
                                parse_fasta_slice(&wdata[sa..sb], |seq, is_new| {
                                    if is_new && !(first && seeded) && !ps.is_empty() {
                                        ps.push(b'N');
                                    }
                                    first = false;
                                    ps.extend_from_slice(seq);
                                });
                            }
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });

                let total_len: usize = packed.iter().map(|v| v.len() + 1).sum();
                let mut seq_buf = Vec::with_capacity(total_len);
                for ps in packed {
                    if ps.is_empty() {
                        continue;
                    }
                    if !seq_buf.is_empty() {
                        seq_buf.push(b'N');
                    }
                    seq_buf.extend_from_slice(&ps);
                }
                if !seq_buf.is_empty() {
                    on_batch(&seq_buf)?;
                }
            }
            Ok(())
        }
        InputSource::Mmap { mmap, fmt } => {
            let mut seq_buf = Vec::with_capacity(mmap.len().min(max_batch));
            match fmt {
                SeqFormat::Fasta => {
                    parse_fasta_slice(mmap.as_bytes(), |seq, is_new| {
                        if is_new && !seq_buf.is_empty() {
                            seq_buf.push(b'N');
                        }
                        seq_buf.extend_from_slice(seq);
                    });
                }
                SeqFormat::Fastq => {
                    parse_fastq_slice(mmap.as_bytes(), |seq| {
                        if !seq_buf.is_empty() {
                            seq_buf.push(b'N');
                        }
                        seq_buf.extend_from_slice(seq);
                    });
                }
            }
            if !seq_buf.is_empty() {
                on_batch(&seq_buf)?;
            }
            Ok(())
        }
        InputSource::Stream(path) => {
            let mut reader = AutoReader::open(path)
                .map_err(|e| format!("failed to open '{path}': {e}"))?;
            let mut seq_buf: Vec<u8> = Vec::with_capacity(max_batch.min(64 * 1024 * 1024));
            let mut err: Option<String> = None;
            let k_minus_1 = k.saturating_sub(1);

            reader
                .read_all_sequences(expected_fmt, |seq, is_new| {
                    if err.is_some() {
                        return;
                    }
                    if seq_buf.len() + seq.len() + 1 > max_batch && !seq_buf.is_empty() {
                        let tail = if !is_new && k_minus_1 > 0 && seq_buf.len() >= k_minus_1 {
                            seq_buf[seq_buf.len() - k_minus_1..].to_vec()
                        } else {
                            Vec::new()
                        };
                        if let Err(e) = on_batch(&seq_buf) {
                            err = Some(e);
                            return;
                        }
                        seq_buf.clear();
                        if !tail.is_empty() {
                            seq_buf.extend_from_slice(&tail);
                        }
                    }
                    if is_new && !seq_buf.is_empty() {
                        seq_buf.push(b'N');
                    }
                    seq_buf.extend_from_slice(seq);
                })
                .map_err(|e| format!("failed reading '{path}': {e}"))?;

            if let Some(e) = err {
                return Err(e);
            }
            if !seq_buf.is_empty() {
                on_batch(&seq_buf)?;
            }
            Ok(())
        }
    }
}

fn run_gpu_u64(
    opts: &KmcOpts,
    sources: &[InputSource],
    total_input_bytes: u64,
    backend: &CudaBackend,
) -> Result<(Vec<SortedBucket64>, CountStats), String> {
    let k = opts.k;
    let canonical = opts.canonical;
    let threads = opts.threads;
    let part_shift = (2 * k).saturating_sub(8) as u32;
    let sort_bits = part_shift;

    // Estimate slots from input size (2x distinct headroom, bounded by 1<<27)
    let est_distinct = (total_input_bytes / 2).clamp(1 << 19, 1 << 26);
    let requested_slots = (est_distinct * 2).next_power_of_two().min(1 << 27);

    let mut ctx = backend.create_ctx(k, canonical, requested_slots)?;
    if opts.verbose {
        eprintln!(
            "kmc-fast: GPU backend {} ({}, cc {}.{}, slots={}, vram={:.1} MiB)",
            backend.flavor,
            backend.device_name,
            backend.cc_major,
            backend.cc_minor,
            ctx.table_slots,
            ctx.vram_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mut host_tables: Option<Vec<Mutex<PartTable64>>> = None;
    let mut g_keys: Vec<u64> = Vec::new();
    let mut g_counts: Vec<u32> = Vec::new();

    let flush_to_host = |ctx: &mut crate::cuda_dl::CudaCounterCtx<'_>,
                         host_tables: &mut Option<Vec<Mutex<PartTable64>>>,
                         g_keys: &mut Vec<u64>,
                         g_counts: &mut Vec<u32>|
     -> Result<(), String> {
        let st = ctx.extract_filtered(0, u64::MAX, u64::MAX, g_keys, g_counts, true)?;
        if st.kept == 0 {
            return Ok(());
        }
        let tables = host_tables.get_or_insert_with(|| {
            (0..NUM_BUCKETS)
                .map(|_| Mutex::new(PartTable64::empty()))
                .collect()
        });
        let mut bk: Vec<Vec<(u64, u32)>> = (0..NUM_BUCKETS).map(|_| Vec::new()).collect();
        for (&km, &cnt) in g_keys.iter().zip(g_counts.iter()) {
            bk[part_index_u64(km, part_shift)].push((km, cnt));
        }
        let next_p = AtomicUsize::new(0);
        let nw = threads.min(NUM_BUCKETS).max(1);
        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let p = next_p.fetch_add(1, Ordering::Relaxed);
                    if p >= NUM_BUCKETS {
                        break;
                    }
                    if bk[p].is_empty() {
                        continue;
                    }
                    let mut tbl = tables[p].lock().unwrap();
                    if tbl.keys.is_empty() {
                        tbl.ensure_init((bk[p].len() * 2).clamp(1024, 1 << 18));
                    }
                    for &(km, cnt) in &bk[p] {
                        tbl.add_count(km, cnt);
                    }
                });
            }
        });
        Ok(())
    };

    let max_batch: usize = 64 * 1024 * 1024;
    for src in sources {
        pack_source_for_gpu(src, opts.format, k, max_batch, threads, |seq_buf| {
            match ctx.ingest(seq_buf) {
                Ok((_dist, need_flush)) => {
                    if need_flush {
                        flush_to_host(&mut ctx, &mut host_tables, &mut g_keys, &mut g_counts)?;
                    }
                    Ok(())
                }
                Err((-2, _)) => {
                    // Probe overflow: flush partial table to host and retry this batch cleanly?
                    // Wait: partial writes may have occurred during the overflowing batch.
                    // In practice table_slots is huge (up to 134M slots); fail closed cleanly if overflowed.
                    Err("GPU hash table probe overflow (try CPU mode or smaller batch)".into())
                }
                Err((_, msg)) => Err(format!("GPU ingest error: {msg}")),
            }
        })?;
    }

    if host_tables.is_none() {
        // Fast single-flush path: filter [min_count, max_count] and cap at max_counter directly on GPU!
        let st = ctx.extract_filtered(
            opts.min_count,
            opts.max_count,
            opts.max_counter,
            &mut g_keys,
            &mut g_counts,
            false,
        )?;
        let n = st.kept;
        let nw = threads.min(NUM_BUCKETS).max(1);
        let chunk_sz = (n + nw - 1) / nw.max(1);

        // Parallel histogram + scatter into 256 prefix buckets
        let mut local_k: Vec<Vec<Vec<u64>>> = (0..nw)
            .map(|_| (0..NUM_BUCKETS).map(|_| Vec::new()).collect())
            .collect();
        let mut local_c: Vec<Vec<Vec<u32>>> = (0..nw)
            .map(|_| (0..NUM_BUCKETS).map(|_| Vec::new()).collect())
            .collect();

        if n > 0 {
            let keys_ref = &g_keys;
            let cnts_ref = &g_counts;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nw);
                for (wi, (lk, lc)) in local_k.iter_mut().zip(local_c.iter_mut()).enumerate() {
                    let a = wi * chunk_sz;
                    let b = ((wi + 1) * chunk_sz).min(n);
                    handles.push(s.spawn(move || {
                        if a >= b {
                            return;
                        }
                        for i in a..b {
                            let km = unsafe { *keys_ref.get_unchecked(i) };
                            let cn = unsafe { *cnts_ref.get_unchecked(i) };
                            let p = part_index_u64(km, part_shift);
                            unsafe {
                                lk.get_unchecked_mut(p).push(km);
                                lc.get_unchecked_mut(p).push(cn);
                            }
                        }
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });
        }
        drop(g_keys);
        drop(g_counts);

        let results: Vec<Mutex<SortedBucket64>> = (0..NUM_BUCKETS)
            .map(|_| Mutex::new(SortedBucket64::empty()))
            .collect();
        let next_p = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| loop {
                    let p = next_p.fetch_add(1, Ordering::Relaxed);
                    if p >= NUM_BUCKETS {
                        break;
                    }
                    let tot: usize = local_k.iter().map(|v| v[p].len()).sum();
                    if tot == 0 {
                        continue;
                    }
                    let mut bk = Vec::with_capacity(tot);
                    let mut bc = Vec::with_capacity(tot);
                    for wi in 0..nw {
                        bk.extend_from_slice(&local_k[wi][p]);
                        bc.extend_from_slice(&local_c[wi][p]);
                    }
                    radix_sort_soa_u64_u32(&mut bk, &mut bc, sort_bits);
                    *results[p].lock().unwrap() = SortedBucket64 {
                        keys: bk,
                        counts_u32: bc,
                        counts_u64: Vec::new(),
                    };
                });
            }
        });

        Ok((
            results
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect(),
            CountStats {
                below_min: st.below_min,
                above_max: st.above_max,
                total_kmers: st.total_kmers,
            },
        ))
    } else {
        // Multi-flush path: drain final GPU batch into host tables, then parallel filter/cap/sort
        flush_to_host(&mut ctx, &mut host_tables, &mut g_keys, &mut g_counts)?;
        drop(g_keys);
        drop(g_counts);
        let tables = host_tables.unwrap();
        let results: Vec<Mutex<SortedBucket64>> = (0..NUM_BUCKETS)
            .map(|_| Mutex::new(SortedBucket64::empty()))
            .collect();
        let next_p = AtomicUsize::new(0);
        let total_below = AtomicU64::new(0);
        let total_above = AtomicU64::new(0);
        let total_km = AtomicU64::new(0);
        let nw = threads.min(NUM_BUCKETS).max(1);

        std::thread::scope(|s| {
            for _ in 0..nw {
                s.spawn(|| {
                    let mut sc32 = RadixScratchU64U32::default();
                    let mut sc64 = RadixScratchU64U64::default();
                    loop {
                        let p = next_p.fetch_add(1, Ordering::Relaxed);
                        if p >= NUM_BUCKETS {
                            break;
                        }
                        let (sorted, st) = {
                            let mut tbl = tables[p].lock().unwrap();
                            tbl.drain_sorted(
                                opts.min_count,
                                opts.max_count,
                                opts.max_counter,
                                sort_bits,
                                &mut sc32,
                                &mut sc64,
                            )
                        };
                        total_below.fetch_add(st.below_min, Ordering::Relaxed);
                        total_above.fetch_add(st.above_max, Ordering::Relaxed);
                        total_km.fetch_add(st.total_kmers, Ordering::Relaxed);
                        *results[p].lock().unwrap() = sorted;
                    }
                });
            }
        });

        Ok((
            results
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect(),
            CountStats {
                below_min: total_below.load(Ordering::Relaxed),
                above_max: total_above.load(Ordering::Relaxed),
                total_kmers: total_km.load(Ordering::Relaxed),
            },
        ))
    }
}

pub fn run_kmc(opts: &KmcOpts) -> Result<(), String> {
    let t0 = Instant::now();

    let wd = Path::new(&opts.work_dir);
    if !wd.is_dir() {
        return Err(format!(
            "working directory '{}' does not exist or is not a directory",
            opts.work_dir
        ));
    }

    let active_isa = configure_simd(opts.simd)?;
    let (sources, total_bytes) = open_inputs(&opts.input_files, opts.format)?;

    if opts.k <= 31 {
        // Decide CPU vs GPU strictly honoring default pure-CPU rule (zero CUDA opens on DeviceMode::Cpu)
        let cuda_backend = match opts.device {
            DeviceMode::Cpu => None,
            DeviceMode::Gpu => Some(CudaBackend::try_load()?),
            DeviceMode::Auto => CudaBackend::try_load().ok(),
        };

        let (buckets, stats) = if let Some(ref backend) = cuda_backend {
            run_gpu_u64(opts, &sources, total_bytes, backend)?
        } else if opts.k <= 10 {
            run_cpu_direct(opts, &sources)?
        } else {
            run_cpu_partitioned_u64(opts, &sources, total_bytes)?
        };

        let meta = db::write_db_u64(
            &opts.output_prefix,
            opts.k,
            opts.canonical,
            opts.min_count,
            opts.max_count,
            opts.max_counter,
            stats.total_kmers,
            stats.below_min,
            stats.above_max,
            &buckets,
        )?;

        if opts.verbose {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "kmc-fast: k={} canonical={} simd={} device={} threads={} distinct={} total={} below_min={} above_max={} time={:.4}s",
                meta.k,
                meta.canonical(),
                active_isa,
                if cuda_backend.is_some() { "gpu" } else { "cpu" },
                opts.threads,
                meta.distinct_kmers,
                meta.total_kmers,
                meta.below_min,
                meta.above_max,
                dt
            );
        }
    } else {
        if opts.device == DeviceMode::Gpu {
            return Err(format!(
                "GPU mode currently supports k in 1..=31 (got -k{}); use --device cpu or --device auto",
                opts.k
            ));
        }
        let (buckets, stats) = run_cpu_partitioned_u128(opts, &sources, total_bytes)?;
        let meta = db::write_db_u128(
            &opts.output_prefix,
            opts.k,
            opts.canonical,
            opts.min_count,
            opts.max_count,
            opts.max_counter,
            stats.total_kmers,
            stats.below_min,
            stats.above_max,
            &buckets,
        )?;
        if opts.verbose {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "kmc-fast: k={} (wide128) canonical={} threads={} distinct={} total={} time={:.4}s",
                meta.k,
                meta.canonical(),
                opts.threads,
                meta.distinct_kmers,
                meta.total_kmers,
                dt
            );
        }
    }

    Ok(())
}

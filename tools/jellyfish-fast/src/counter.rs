//! Multi-threaded 256-partition cache-resident CPU k-mer counter + opt-in GPU backend.

use crate::cli::{CountOpts, DeviceMode};
use crate::cuda_dl::CudaBackend;
use crate::db::{self, DbHeader, SortedPart};
use crate::kmer::{radix_sort_pairs, radix_sort_soa_u32};
use crate::seqio::{
    detect_format, fasta_lookback_bases, is_gzip_magic, parse_fasta_slice, parse_fastq_slice,
    split_fasta_chunks, split_fastq_chunks, AutoReader, MmapFile, SeqFormat,
};
use crate::simd::{configure_simd, extract_kmers, JfKmerState};
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const NUM_PARTS: usize = 256;
const EMPTY_KEY: u64 = u64::MAX;

/// Fast L2/L3-cache-resident open-addressing hash table for a single k-mer partition.
/// Lazily allocated by the owning worker thread to avoid single-threaded page faults.
struct PartTable {
    keys: Vec<u64>,
    counts: Vec<u32>,
    overflow: HashMap<u64, u64>,
    len: usize,
    mask: usize,
    shift: u32,
}

impl PartTable {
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

    #[inline]
    fn is_empty_alloc(&self) -> bool {
        self.keys.is_empty()
    }

    fn ensure_init(&mut self, min_cap: usize) {
        if !self.keys.is_empty() {
            return;
        }
        let cap = min_cap.max(256).next_power_of_two();
        self.keys = vec![EMPTY_KEY; cap];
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
        let mut new_keys = vec![EMPTY_KEY; new_cap];
        let mut new_counts = vec![0u32; new_cap];

        for i in 0..self.keys.len() {
            let k = unsafe { *self.keys.get_unchecked(i) };
            if k != EMPTY_KEY {
                let mut slot = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> new_shift) as usize;
                while unsafe { *new_keys.get_unchecked(slot) } != EMPTY_KEY {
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

    #[inline(always)]
    fn insert_zero(&mut self, key: u64) {
        if self.keys.is_empty() {
            self.ensure_init(256);
        } else if (self.len + 1) * 10 >= self.keys.len() * 6 {
            self.grow(self.keys.len() * 2);
        }
        let mut slot = self.hash_slot(key);
        loop {
            let cur = unsafe { *self.keys.get_unchecked(slot) };
            if cur == key {
                return;
            }
            if cur == EMPTY_KEY {
                unsafe {
                    *self.keys.get_unchecked_mut(slot) = key;
                    *self.counts.get_unchecked_mut(slot) = 0;
                }
                self.len += 1;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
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
    fn add_count(&mut self, key: u64, delta: u32, only_existing: bool) {
        if self.keys.is_empty() {
            if only_existing {
                return;
            }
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
            if cur == EMPTY_KEY {
                if only_existing {
                    return;
                }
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

    fn insert_slice(&mut self, kmers: &[u64], only_existing: bool) {
        let n = kmers.len();
        if n == 0 {
            return;
        }
        if self.keys.is_empty() {
            if only_existing {
                return;
            }
            let init = (n / 2).clamp(1024, 1 << 17);
            self.ensure_init(init);
        }

        const PREFETCH_DIST: usize = 8;
        if only_existing {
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
                let k = unsafe { *kmers.get_unchecked(i) };
                self.add_count(k, 1, true);
            }
        } else {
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
                    if cur == EMPTY_KEY {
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
    }

    fn drain_sorted(
        &mut self,
        lower: Option<u64>,
        upper: Option<u64>,
        sort_bits: u32,
    ) -> SortedPart {
        if self.len == 0 || self.keys.is_empty() {
            self.keys = Vec::new();
            self.counts = Vec::new();
            self.overflow = HashMap::new();
            return SortedPart::empty();
        }
        let lo = lower.unwrap_or(0);
        let hi = upper.unwrap_or(u64::MAX);

        if self.overflow.is_empty() {
            let mut out_k = Vec::with_capacity(self.len);
            let mut out_c = Vec::with_capacity(self.len);
            let lo32 = lo.min(u32::MAX as u64) as u32;
            let hi32 = hi.min(u32::MAX as u64) as u32;
            if lo <= u32::MAX as u64 {
                for i in 0..self.keys.len() {
                    let k = unsafe { *self.keys.get_unchecked(i) };
                    if k != EMPTY_KEY {
                        let c = unsafe { *self.counts.get_unchecked(i) };
                        if c >= lo32 && c <= hi32 {
                            out_k.push(k);
                            out_c.push(c);
                        }
                    }
                }
            }
            self.keys = Vec::new();
            self.counts = Vec::new();
            radix_sort_soa_u32(&mut out_k, &mut out_c, sort_bits);
            SortedPart {
                keys: out_k,
                counts_u32: out_c,
                counts_u64: Vec::new(),
            }
        } else {
            let mut pairs = Vec::with_capacity(self.len);
            for i in 0..self.keys.len() {
                let k = unsafe { *self.keys.get_unchecked(i) };
                if k != EMPTY_KEY {
                    let c = if self.counts[i] == u32::MAX {
                        self.overflow.get(&k).copied().unwrap_or(u32::MAX as u64)
                    } else {
                        self.counts[i] as u64
                    };
                    if c >= lo && c <= hi {
                        pairs.push((k, c));
                    }
                }
            }
            self.keys = Vec::new();
            self.counts = Vec::new();
            self.overflow = HashMap::new();
            radix_sort_pairs(&mut pairs, sort_bits);
            let mut out_k = Vec::with_capacity(pairs.len());
            let mut out_c = Vec::with_capacity(pairs.len());
            for (k, c) in pairs {
                out_k.push(k);
                out_c.push(c);
            }
            SortedPart {
                keys: out_k,
                counts_u32: Vec::new(),
                counts_u64: out_c,
            }
        }
    }
}

fn effective_min_qual(opts: &CountOpts) -> u8 {
    if let Some(ch) = opts.min_qual_char {
        return ch;
    }
    if let Some(mq) = opts.min_quality {
        let v = opts.quality_start + mq;
        if v <= 0 {
            return 0;
        }
        if v > 255 {
            return 255;
        }
        return v as u8;
    }
    0
}

#[inline(always)]
fn part_index(kmer: u64, part_shift: u32) -> usize {
    ((kmer >> part_shift) & 0xFF) as usize
}

#[inline]
fn scatter_kmers(kmers: &[u64], part_shift: u32, buckets: &mut [Vec<u64>]) {
    for &km in kmers {
        let p = part_index(km, part_shift);
        unsafe { buckets.get_unchecked_mut(p) }.push(km);
    }
}

/// Extract all distinct k-mers from `--if` filter file into the 256 partition tables at count 0.
fn load_if_filter(
    path: &str,
    k: usize,
    canonical: bool,
    part_shift: u32,
    tables: &mut [PartTable],
) -> Result<Vec<u64>, String> {
    let mut reader = AutoReader::open(path)
        .map_err(|e| format!("failed to open --if file '{path}': {e}"))?;
    let mut state = JfKmerState::default();
    let mut tmp = Vec::with_capacity(65536);
    let mut all_keys = Vec::new();

    reader
        .read_all_into_records(|seq, _qual, is_new| {
            if is_new {
                state.reset();
            }
            let n = extract_kmers(seq, None, 0, k, canonical, &mut state, &mut tmp);
            for &km in &tmp[..n] {
                let p = part_index(km, part_shift);
                let prev_len = tables[p].len;
                tables[p].insert_zero(km);
                if tables[p].len > prev_len {
                    all_keys.push(km);
                }
            }
        })
        .map_err(|e| format!("failed reading --if file '{path}': {e}"))?;

    Ok(all_keys)
}

enum InputSource {
    Mmap {
        mmap: MmapFile,
        fmt: SeqFormat,
    },
    Stream(String),
}

fn open_inputs(paths: &[String]) -> Result<(Vec<InputSource>, u64), String> {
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
            total_bytes = total_bytes.saturating_add(sz);
            sources.push(InputSource::Mmap { mmap, fmt });
        }
    }
    Ok((sources, total_bytes))
}

fn flush_wave_into_tables(
    thread_buckets: &mut [Vec<Vec<u64>>],
    tables: &[Mutex<PartTable>],
    only_existing: bool,
    threads: usize,
) {
    let next_part = AtomicUsize::new(0);
    let n_workers = threads.min(NUM_PARTS).max(1);
    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| {
                loop {
                    let p = next_part.fetch_add(1, Ordering::Relaxed);
                    if p >= NUM_PARTS {
                        break;
                    }
                    let incoming: usize = thread_buckets.iter().map(|tb| tb[p].len()).sum();
                    if incoming == 0 {
                        continue;
                    }
                    let mut tbl = tables[p].lock().unwrap();
                    if !only_existing && tbl.is_empty_alloc() {
                        let init = (incoming / 2).clamp(1024, 1 << 18);
                        tbl.ensure_init(init);
                    }
                    for tb in thread_buckets.iter() {
                        if !tb[p].is_empty() {
                            tbl.insert_slice(&tb[p], only_existing);
                        }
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

/// Fast direct-addressed CPU counter for small k <= 10 (at most 4^10 = 1,048,576 entries).
fn run_count_cpu_direct(
    opts: &CountOpts,
    sources: &[InputSource],
    min_qual: u8,
) -> Result<Vec<SortedPart>, String> {
    let k = opts.k;
    let space = 1usize << (2 * k);
    let canonical = opts.canonical;
    let threads = opts.threads;
    let only_existing = opts.if_file.is_some();

    let mut allowed: Option<Vec<u8>> = None;
    if let Some(ref if_path) = opts.if_file {
        let mut mask = vec![0u8; space];
        let mut reader = AutoReader::open(if_path)
            .map_err(|e| format!("failed to open --if file '{if_path}': {e}"))?;
        let mut state = JfKmerState::default();
        let mut tmp = Vec::with_capacity(65536);
        reader
            .read_all_into_records(|seq, _, is_new| {
                if is_new {
                    state.reset();
                }
                let n = extract_kmers(seq, None, 0, k, canonical, &mut state, &mut tmp);
                for &km in &tmp[..n] {
                    mask[km as usize] = 1;
                }
            })
            .map_err(|e| format!("failed reading --if file '{if_path}': {e}"))?;
        allowed = Some(mask);
    }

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
                            let mut state = JfKmerState::default();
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
                                                &lb, None, 0, k, canonical, &mut state, &mut tmp,
                                            );
                                        }
                                        let mut first = true;
                                        parse_fasta_slice(&data[a..b], |seq, is_new| {
                                            if is_new && !(first && seeded) {
                                                state.reset();
                                            }
                                            first = false;
                                            let n = extract_kmers(
                                                seq, None, 0, k, canonical, &mut state, &mut tmp,
                                            );
                                            for &km in &tmp[..n] {
                                                counts[km as usize] += 1;
                                            }
                                        });
                                    }
                                    SeqFormat::Fastq => {
                                        parse_fastq_slice(&data[a..b], |seq, qual| {
                                            state.reset();
                                            let n = extract_kmers(
                                                seq,
                                                Some(qual),
                                                min_qual,
                                                k,
                                                canonical,
                                                &mut state,
                                                &mut tmp,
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
                let mut state = JfKmerState::default();
                let mut tmp = Vec::with_capacity(65536);
                reader
                    .read_all_into_records(|seq, qual, is_new| {
                        if is_new {
                            state.reset();
                        }
                        let n = extract_kmers(seq, qual, min_qual, k, canonical, &mut state, &mut tmp);
                        for &km in &tmp[..n] {
                            global_counts[km as usize] += 1;
                        }
                    })
                    .map_err(|e| format!("failed reading '{path}': {e}"))?;
            }
        }
    }

    let lo = opts.lower_count.unwrap_or(0);
    let hi = opts.upper_count.unwrap_or(u64::MAX);
    let mut keys = Vec::new();
    let mut counts_u32 = Vec::new();
    let mut counts_u64 = Vec::new();
    let any_u64 = global_counts.iter().any(|&c| c > u32::MAX as u64);

    for (km, &c) in global_counts.iter().enumerate() {
        let keep = if only_existing {
            allowed.as_ref().unwrap()[km] != 0 && c >= lo && c <= hi
        } else {
            c > 0 && c >= lo && c <= hi
        };
        if keep {
            keys.push(km as u64);
            if any_u64 {
                counts_u64.push(c);
            } else {
                counts_u32.push(c as u32);
            }
        }
    }
    Ok(vec![SortedPart {
        keys,
        counts_u32,
        counts_u64,
    }])
}

/// Partitioned 256-bucket L2/L3-cache-resident CPU counter for k in 11..=31.
fn run_count_cpu_partitioned(
    opts: &CountOpts,
    sources: &[InputSource],
    min_qual: u8,
) -> Result<Vec<SortedPart>, String> {
    let k = opts.k;
    let canonical = opts.canonical;
    let threads = opts.threads;
    let part_shift = (2 * k).saturating_sub(8) as u32;
    let sort_bits = part_shift;
    let only_existing = opts.if_file.is_some();

    let mut raw_tables: Vec<PartTable> = (0..NUM_PARTS).map(|_| PartTable::empty()).collect();
    if let Some(ref if_path) = opts.if_file {
        let _ = load_if_filter(if_path, k, canonical, part_shift, &mut raw_tables)?;
    }
    let tables: Vec<Mutex<PartTable>> = raw_tables.into_iter().map(Mutex::new).collect();

    // Reuse staging buckets across waves to eliminate repeated mmap/munmap TLB shootdowns!
    let mut thread_buckets: Vec<Vec<Vec<u64>>> = (0..threads)
        .map(|_| (0..NUM_PARTS).map(|_| Vec::new()).collect())
        .collect();

    // Wave size: ~64 MiB raw input per wave (~32-64M k-mers; fewer wave barriers & better flush batching)
    let wave_bytes: usize = 64 * 1024 * 1024;

    for src in sources {
        match src {
            InputSource::Mmap { mmap, fmt } => {
                let data = mmap.as_bytes();
                let n_waves = ((data.len() + wave_bytes - 1) / wave_bytes).max(1);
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
                                let mut state = JfKmerState::default();
                                let mut tmp = Vec::with_capacity(16384);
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
                                                    &lb, None, 0, k, canonical, &mut state, &mut tmp,
                                                );
                                            }
                                            let mut first = true;
                                            parse_fasta_slice(&wave_data[sa..sb], |seq, is_new| {
                                                if is_new && !(first && seeded) {
                                                    state.reset();
                                                }
                                                first = false;
                                                let n = extract_kmers(
                                                    seq, None, 0, k, canonical, &mut state, &mut tmp,
                                                );
                                                scatter_kmers(&tmp[..n], part_shift, tb);
                                            });
                                        }
                                        SeqFormat::Fastq => {
                                            parse_fastq_slice(&wave_data[sa..sb], |seq, qual| {
                                                state.reset();
                                                let n = extract_kmers(
                                                    seq,
                                                    Some(qual),
                                                    min_qual,
                                                    k,
                                                    canonical,
                                                    &mut state,
                                                    &mut tmp,
                                                );
                                                scatter_kmers(&tmp[..n], part_shift, tb);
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

                    flush_wave_into_tables(
                        &mut thread_buckets[..n_workers],
                        &tables,
                        only_existing,
                        threads,
                    );
                }
            }
            InputSource::Stream(path) => {
                let mut reader = AutoReader::open(path)
                    .map_err(|e| format!("failed to open '{path}': {e}"))?;
                let mut state = JfKmerState::default();
                let mut tmp = Vec::with_capacity(65536);
                let mut buffered = 0usize;
                let flush_limit = 16_000_000usize;

                reader
                    .read_all_into_records(|seq, qual, is_new| {
                        if is_new {
                            state.reset();
                        }
                        let n = extract_kmers(seq, qual, min_qual, k, canonical, &mut state, &mut tmp);
                        scatter_kmers(&tmp[..n], part_shift, &mut thread_buckets[0]);
                        buffered += n;
                        if buffered >= flush_limit {
                            flush_wave_into_tables(
                                &mut thread_buckets[..1],
                                &tables,
                                only_existing,
                                threads,
                            );
                            buffered = 0;
                        }
                    })
                    .map_err(|e| format!("failed reading '{path}': {e}"))?;

                if buffered > 0 {
                    flush_wave_into_tables(
                        &mut thread_buckets[..1],
                        &tables,
                        only_existing,
                        threads,
                    );
                }
            }
        }
    }

    // Free staging buckets BEFORE parallel sort to reduce peak RSS!
    drop(thread_buckets);

    // Parallel compact + SoA LSD radix sort across all 256 partitions
    let next_part = AtomicUsize::new(0);
    let results: Vec<Mutex<SortedPart>> = (0..NUM_PARTS)
        .map(|_| Mutex::new(SortedPart::empty()))
        .collect();
    let lower = opts.lower_count;
    let upper = opts.upper_count;
    let n_workers = threads.min(NUM_PARTS).max(1);

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| {
                loop {
                    let p = next_part.fetch_add(1, Ordering::Relaxed);
                    if p >= NUM_PARTS {
                        break;
                    }
                    let sorted = {
                        let mut tbl = tables[p].lock().unwrap();
                        tbl.drain_sorted(lower, upper, sort_bits)
                    };
                    *results[p].lock().unwrap() = sorted;
                }
            });
        }
    });

    Ok(results
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect())
}

/// Pack a sequence slice into flat DNA (+ optional qual) buffers separated by 'N' sentinel bytes.
/// For large mmap'd FASTA/FASTQ files, packs chunks in parallel across `threads` CPU workers.
fn pack_source_into_gpu(
    src: &InputSource,
    min_qual: u8,
    max_batch: usize,
    threads: usize,
    mut on_batch: impl FnMut(&[u8], Option<&[u8]>) -> Result<(), String>,
) -> Result<(), String> {
    let want_qual = min_qual > 0;

    match src {
        InputSource::Mmap { mmap, fmt } if *fmt == SeqFormat::Fastq && mmap.len() >= 1024 * 1024 => {
            let data = mmap.as_bytes();
            // Process in macro-waves of ~2 * max_batch raw FASTQ (~max_batch DNA bases)
            let raw_wave = (max_batch * 2).max(16 * 1024 * 1024);
            let n_waves = ((data.len() + raw_wave - 1) / raw_wave).max(1);
            let waves = split_fastq_chunks(data, n_waves);

            for (wa, wb) in waves {
                let wdata = &data[wa..wb];
                let sub = split_fastq_chunks(wdata, threads.max(1));
                let nw = sub.len();
                let mut packed_seq: Vec<Vec<u8>> = (0..nw)
                    .map(|i| Vec::with_capacity((sub[i].1 - sub[i].0) / 2 + 1024))
                    .collect();
                let mut packed_qual: Vec<Vec<u8>> = if want_qual {
                    (0..nw)
                        .map(|i| Vec::with_capacity((sub[i].1 - sub[i].0) / 2 + 1024))
                        .collect()
                } else {
                    (0..nw).map(|_| Vec::new()).collect()
                };

                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nw);
                    for ((ps, pq), &(sa, sb)) in packed_seq
                        .iter_mut()
                        .zip(packed_qual.iter_mut())
                        .zip(sub.iter())
                    {
                        handles.push(s.spawn(move || {
                            parse_fastq_slice(&wdata[sa..sb], |seq, qual| {
                                let slen = if want_qual {
                                    seq.len().min(qual.len())
                                } else {
                                    seq.len()
                                };
                                if !ps.is_empty() {
                                    ps.push(b'N');
                                    if want_qual {
                                        pq.push(0);
                                    }
                                }
                                ps.extend_from_slice(&seq[..slen]);
                                if want_qual {
                                    pq.extend_from_slice(&qual[..slen]);
                                }
                            });
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });

                // Concatenate per-thread buffers (separated by 'N') into one contiguous batch
                let total_len: usize = packed_seq.iter().map(|v| v.len() + 1).sum();
                let mut seq_buf = Vec::with_capacity(total_len);
                let mut qual_buf = if want_qual {
                    Vec::with_capacity(total_len)
                } else {
                    Vec::new()
                };
                for (ps, pq) in packed_seq.into_iter().zip(packed_qual.into_iter()) {
                    if ps.is_empty() {
                        continue;
                    }
                    if !seq_buf.is_empty() {
                        seq_buf.push(b'N');
                        if want_qual {
                            qual_buf.push(0);
                        }
                    }
                    seq_buf.extend_from_slice(&ps);
                    if want_qual {
                        qual_buf.extend_from_slice(&pq);
                    }
                }
                if !seq_buf.is_empty() {
                    let qopt = if want_qual {
                        Some(qual_buf.as_slice())
                    } else {
                        None
                    };
                    on_batch(&seq_buf, qopt)?;
                }
            }
            return Ok(());
        }
        _ => {}
    }

    let mut seq_buf: Vec<u8> = Vec::with_capacity(max_batch.min(64 * 1024 * 1024));
    let mut qual_buf: Vec<u8> = if want_qual {
        Vec::with_capacity(max_batch.min(64 * 1024 * 1024))
    } else {
        Vec::new()
    };

    let flush = |sb: &mut Vec<u8>,
                 qb: &mut Vec<u8>,
                 cb: &mut dyn FnMut(&[u8], Option<&[u8]>) -> Result<(), String>|
     -> Result<(), String> {
        if sb.is_empty() {
            return Ok(());
        }
        let qopt = if want_qual { Some(qb.as_slice()) } else { None };
        cb(sb.as_slice(), qopt)?;
        sb.clear();
        qb.clear();
        Ok(())
    };

    match src {
        InputSource::Mmap { mmap, fmt } => {
            let data = mmap.as_bytes();
            match fmt {
                SeqFormat::Fasta => {
                    let mut err: Option<String> = None;
                    let mut in_contig = false;
                    parse_fasta_slice(data, |chunk, is_new| {
                        if err.is_some() {
                            return;
                        }
                        if is_new && in_contig && !seq_buf.is_empty() {
                            seq_buf.push(b'N');
                            if want_qual {
                                qual_buf.push(0);
                            }
                        }
                        if is_new && !seq_buf.is_empty() && seq_buf.len() + chunk.len() + 1 > max_batch {
                            if let Err(e) = flush(&mut seq_buf, &mut qual_buf, &mut on_batch) {
                                err = Some(e);
                                return;
                            }
                        }
                        seq_buf.extend_from_slice(chunk);
                        if want_qual {
                            qual_buf.resize(seq_buf.len(), 255);
                        }
                        in_contig = true;
                    });
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
                SeqFormat::Fastq => {
                    let mut err: Option<String> = None;
                    parse_fastq_slice(data, |seq, qual| {
                        if err.is_some() {
                            return;
                        }
                        let slen = if want_qual {
                            seq.len().min(qual.len())
                        } else {
                            seq.len()
                        };
                        if !seq_buf.is_empty() && seq_buf.len() + slen + 1 > max_batch {
                            if let Err(e) = flush(&mut seq_buf, &mut qual_buf, &mut on_batch) {
                                err = Some(e);
                                return;
                            }
                        }
                        if !seq_buf.is_empty() {
                            seq_buf.push(b'N');
                            if want_qual {
                                qual_buf.push(0);
                            }
                        }
                        seq_buf.extend_from_slice(&seq[..slen]);
                        if want_qual {
                            qual_buf.extend_from_slice(&qual[..slen]);
                        }
                    });
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
            }
        }
        InputSource::Stream(path) => {
            let mut reader = AutoReader::open(path)
                .map_err(|e| format!("failed to open '{path}': {e}"))?;
            let mut err: Option<String> = None;
            let mut has_any = false;
            reader
                .read_all_into_records(|seq, qual, is_new| {
                    if err.is_some() {
                        return;
                    }
                    let slen = match qual {
                        Some(q) if want_qual => seq.len().min(q.len()),
                        _ => seq.len(),
                    };
                    if is_new && !seq_buf.is_empty() && seq_buf.len() + slen + 1 > max_batch {
                        if let Err(e) = flush(&mut seq_buf, &mut qual_buf, &mut on_batch) {
                            err = Some(e);
                            return;
                        }
                    }
                    if is_new && has_any && !seq_buf.is_empty() {
                        seq_buf.push(b'N');
                        if want_qual {
                            qual_buf.push(0);
                        }
                    }
                    seq_buf.extend_from_slice(&seq[..slen]);
                    if want_qual {
                        if let Some(q) = qual {
                            qual_buf.extend_from_slice(&q[..slen]);
                        } else {
                            qual_buf.resize(seq_buf.len(), 255);
                        }
                    }
                    has_any = true;
                })
                .map_err(|e| format!("failed reading '{path}': {e}"))?;
            if let Some(e) = err {
                return Err(e);
            }
        }
    }

    flush(&mut seq_buf, &mut qual_buf, &mut on_batch)?;
    Ok(())
}

fn run_count_gpu(
    opts: &CountOpts,
    backend: &CudaBackend,
    sources: &[InputSource],
    total_bytes: u64,
    min_qual: u8,
) -> Result<Vec<SortedPart>, String> {
    let k = opts.k;
    let canonical = opts.canonical;
    let threads = opts.threads;
    let part_shift = (2 * k).saturating_sub(8) as u32;
    let sort_bits = part_shift;
    let only_existing = opts.if_file.is_some();

    let mut if_keys: Vec<u64> = Vec::new();
    let requested_slots = if let Some(ref if_path) = opts.if_file {
        let mut tmp_tables: Vec<PartTable> = (0..NUM_PARTS).map(|_| PartTable::empty()).collect();
        if_keys = load_if_filter(if_path, k, canonical, part_shift, &mut tmp_tables)?;
        ((if_keys.len() as u64).saturating_mul(2).max(1 << 20)).next_power_of_two()
    } else {
        let est = (total_bytes.saturating_mul(2)).clamp(1 << 20, 1 << 27);
        est.next_power_of_two()
    };

    let mut ctx = backend.create_ctx(k, canonical, requested_slots, only_existing)?;
    if only_existing && !if_keys.is_empty() {
        ctx.preinsert_keys(&if_keys)?;
    }

    let table_slots = ctx.table_slots;
    // Cap each GPU slice to <= 20% of table_slots (max 32 MiB) so a single slice can never push
    // a <= 50% full table past 70% occupancy — avoiding unnecessary mid-run flushes on high-coverage reads!
    let safe_batch = ((table_slots * 20 / 100) as usize).clamp(4 * 1024 * 1024, 32 * 1024 * 1024);

    let mut host_tables: Option<Vec<Mutex<PartTable>>> = None;
    let mut tmp_keys: Vec<u64> = Vec::new();
    let mut tmp_counts: Vec<u32> = Vec::new();
    let mut flushes: usize = 0;

    let merge_into_host =
        |keys: &[u64], counts: &[u32], ht: &mut Option<Vec<Mutex<PartTable>>>| {
            let tables = ht.get_or_insert_with(|| {
                (0..NUM_PARTS)
                    .map(|_| Mutex::new(PartTable::empty()))
                    .collect()
            });
            let mut buckets: Vec<Vec<(u64, u32)>> = (0..NUM_PARTS).map(|_| Vec::new()).collect();
            for (&km, &cnt) in keys.iter().zip(counts.iter()) {
                let p = part_index(km, part_shift);
                buckets[p].push((km, cnt));
            }
            let next_part = AtomicUsize::new(0);
            let n_workers = threads.min(NUM_PARTS).max(1);
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    let buckets_ref = &buckets;
                    let tables_ref = tables.as_slice();
                    let next_ref = &next_part;
                    s.spawn(move || {
                        loop {
                            let p = next_ref.fetch_add(1, Ordering::Relaxed);
                            if p >= NUM_PARTS {
                                break;
                            }
                            if buckets_ref[p].is_empty() {
                                continue;
                            }
                            let mut tbl = tables_ref[p].lock().unwrap();
                            for &(km, cnt) in &buckets_ref[p] {
                                if only_existing {
                                    tbl.insert_zero(km);
                                    if cnt > 0 {
                                        tbl.add_count(km, cnt, true);
                                    }
                                } else {
                                    tbl.add_count(km, cnt, false);
                                }
                            }
                        }
                    });
                }
            });
        };

    let mut occ_est: u64 = if_keys.len() as u64;

    for src in sources {
        pack_source_into_gpu(src, min_qual, safe_batch, threads, |seq, qual| {
            let mut start = 0usize;
            let k_minus_1 = k - 1;
            let mut step = seq.len().min(safe_batch).max(1);
            while start < seq.len() {
                let end = (start + step).min(seq.len());
                let s_slice = &seq[start..end];
                let q_slice = qual.map(|q| &q[start..end]);

                if !only_existing && occ_est >= (table_slots * 50 / 100) {
                    ctx.extract(&mut tmp_keys, &mut tmp_counts, true)?;
                    merge_into_host(&tmp_keys, &tmp_counts, &mut host_tables);
                    flushes += 1;
                    occ_est = 0;
                }

                match ctx.ingest(s_slice, q_slice, min_qual) {
                    Ok((dist, need_flush)) => {
                        occ_est = dist;
                        if need_flush && !only_existing {
                            ctx.extract(&mut tmp_keys, &mut tmp_counts, true)?;
                            merge_into_host(&tmp_keys, &tmp_counts, &mut host_tables);
                            flushes += 1;
                            occ_est = 0;
                        }
                        if end >= seq.len() {
                            break;
                        }
                        start = end.saturating_sub(k_minus_1);
                    }
                    Err((-2, _)) if !only_existing && step > 1024 * 1024 => {
                        ctx.extract(&mut tmp_keys, &mut tmp_counts, true)?;
                        merge_into_host(&tmp_keys, &tmp_counts, &mut host_tables);
                        flushes += 1;
                        occ_est = 0;
                        step /= 2;
                    }
                    Err((_, msg)) => return Err(format!("GPU ingest error: {msg}")),
                }
            }
            Ok(())
        })?;
    }

    ctx.extract(&mut tmp_keys, &mut tmp_counts, false)?;
    drop(ctx);

    let lo = opts.lower_count.unwrap_or(0);
    let hi = opts.upper_count.unwrap_or(u64::MAX);

    if flushes == 0 {
        // FAST PATH: single GPU wave — keys are already globally unique!
        // Scatter into 256 SoA partitions in parallel across `threads` workers, then radix sort.
        let n_all = tmp_keys.len();
        let n_workers = threads.min(NUM_PARTS).max(1);
        let lo32 = lo.min(u32::MAX as u64) as u32;
        let hi32 = hi.min(u32::MAX as u64) as u32;
        let keep_any = lo <= u32::MAX as u64 && n_all > 0;

        let mut parts: Vec<SortedPart> = (0..NUM_PARTS).map(|_| SortedPart::empty()).collect();

        if keep_any {
            let chunk = (n_all + n_workers - 1) / n_workers;
            let mut t_keys: Vec<Vec<Vec<u64>>> = (0..n_workers)
                .map(|_| (0..NUM_PARTS).map(|_| Vec::new()).collect())
                .collect();
            let mut t_cnts: Vec<Vec<Vec<u32>>> = (0..n_workers)
                .map(|_| (0..NUM_PARTS).map(|_| Vec::new()).collect())
                .collect();

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_workers);
                for (wi, (tk, tc)) in t_keys.iter_mut().zip(t_cnts.iter_mut()).enumerate() {
                    let start = wi * chunk;
                    let end = (start + chunk).min(n_all);
                    let ks = &tmp_keys;
                    let cs = &tmp_counts;
                    handles.push(s.spawn(move || {
                        if start >= end {
                            return;
                        }
                        for i in start..end {
                            let c = unsafe { *cs.get_unchecked(i) };
                            if c >= lo32 && c <= hi32 {
                                let km = unsafe { *ks.get_unchecked(i) };
                                let p = part_index(km, part_shift);
                                unsafe {
                                    tk.get_unchecked_mut(p).push(km);
                                    tc.get_unchecked_mut(p).push(c);
                                }
                            }
                        }
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });
            drop(tmp_keys);
            drop(tmp_counts);

            let parts_mutex: Vec<Mutex<SortedPart>> = parts.into_iter().map(Mutex::new).collect();
            let next_part = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    s.spawn(|| {
                        loop {
                            let p = next_part.fetch_add(1, Ordering::Relaxed);
                            if p >= NUM_PARTS {
                                break;
                            }
                            let total_p: usize = t_keys.iter().map(|tk| tk[p].len()).sum();
                            if total_p == 0 {
                                continue;
                            }
                            let mut pk = Vec::with_capacity(total_p);
                            let mut pc = Vec::with_capacity(total_p);
                            for wi in 0..n_workers {
                                pk.extend_from_slice(&t_keys[wi][p]);
                                pc.extend_from_slice(&t_cnts[wi][p]);
                            }
                            radix_sort_soa_u32(&mut pk, &mut pc, sort_bits);
                            *parts_mutex[p].lock().unwrap() = SortedPart {
                                keys: pk,
                                counts_u32: pc,
                                counts_u64: Vec::new(),
                            };
                        }
                    });
                }
            });
            parts = parts_mutex
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect();
        }
        Ok(parts)
    } else {
        merge_into_host(&tmp_keys, &tmp_counts, &mut host_tables);
        drop(tmp_keys);
        drop(tmp_counts);
        let tables = host_tables.unwrap();
        let next_part = AtomicUsize::new(0);
        let results: Vec<Mutex<SortedPart>> = (0..NUM_PARTS)
            .map(|_| Mutex::new(SortedPart::empty()))
            .collect();
        let n_workers = threads.min(NUM_PARTS).max(1);
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(|| {
                    loop {
                        let p = next_part.fetch_add(1, Ordering::Relaxed);
                        if p >= NUM_PARTS {
                            break;
                        }
                        let sorted = {
                            let mut tbl = tables[p].lock().unwrap();
                            tbl.drain_sorted(opts.lower_count, opts.upper_count, sort_bits)
                        };
                        *results[p].lock().unwrap() = sorted;
                    }
                });
            }
        });
        Ok(results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect())
    }
}

pub fn run_count(opts: &CountOpts) -> Result<DbHeader, String> {
    let t0 = Instant::now();
    let _isa = configure_simd(opts.simd)?;
    let (sources, total_bytes) = open_inputs(&opts.inputs)?;
    let min_qual = effective_min_qual(opts);

    let partitions = match opts.device {
        DeviceMode::Cpu => {
            if opts.k <= 10 {
                run_count_cpu_direct(opts, &sources, min_qual)?
            } else {
                run_count_cpu_partitioned(opts, &sources, min_qual)?
            }
        }
        DeviceMode::Gpu => {
            let backend = CudaBackend::try_load()
                .map_err(|e| format!("--device gpu requested but no usable GPU backend: {e}"))?;
            run_count_gpu(opts, &backend, &sources, total_bytes, min_qual)?
        }
        DeviceMode::Auto => match CudaBackend::try_load() {
            Ok(backend) => run_count_gpu(opts, &backend, &sources, total_bytes, min_qual)?,
            Err(_) => {
                if opts.k <= 10 {
                    run_count_cpu_direct(opts, &sources, min_qual)?
                } else {
                    run_count_cpu_partitioned(opts, &sources, min_qual)?
                }
            }
        },
    };

    let t_count = t0.elapsed();
    let out_path = Path::new(&opts.output);

    let header = if opts.text {
        db::write_sorted_parts_text(out_path, opts.k, &partitions)
            .map_err(|e| format!("failed to write text output '{}': {e}", opts.output))?;
        let mut distinct = 0u64;
        let mut total = 0u64;
        let mut unique = 0u64;
        let mut max_count = 0u64;
        for part in &partitions {
            distinct += part.len() as u64;
            for i in 0..part.len() {
                let c = part.count_at(i);
                total += c;
                if c == 1 {
                    unique += 1;
                }
                if c > max_count {
                    max_count = c;
                }
            }
        }
        DbHeader {
            k: opts.k as u32,
            canonical: opts.canonical,
            counts_u64: max_count > u32::MAX as u64,
            distinct,
            total,
            unique,
            max_count,
        }
    } else {
        db::write_sorted_parts_db(out_path, opts.k as u32, opts.canonical, &partitions)
            .map_err(|e| format!("failed to write database '{}': {e}", opts.output))?
    };

    if let Some(ref tf) = opts.timing_file {
        let t_total = t0.elapsed();
        let mut f = File::create(tf)
            .map_err(|e| format!("failed to write timing file '{tf}': {e}"))?;
        let _ = writeln!(
            f,
            "Counting  {:.6}\nWriting   {:.6}\nTotal     {:.6}",
            t_count.as_secs_f64(),
            (t_total - t_count).as_secs_f64(),
            t_total.as_secs_f64()
        );
    }

    Ok(header)
}

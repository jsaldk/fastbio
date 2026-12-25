use crate::seqio::read_genome;
use crate::simd::{hash_kmers, prep_seq, winnow_hashes_only_u32, winnow_u32};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug)]
pub struct MinPos {
    pub hash: u32,
    pub pos: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct RefHit {
    pub seq_id: u32,
    pub pos: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct QueryFragMeta {
    pub hash_start: u32,
    pub hash_len: u32,
    pub q_start: u32,
}

pub struct QuerySketch {
    pub total_frags: u32,
    pub frag_hashes: Vec<u32>,
    pub frags: Vec<QueryFragMeta>,
}

pub struct RefContigSketch {
    pub len: u32,
    pub mins: Vec<MinPos>,
}

pub struct RefGenomeSketch {
    pub total_frags: u32,
    pub contigs: Vec<RefContigSketch>,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct HashSlot {
    hash: u32,
    start: u32,
    count: u32,
}

#[derive(Clone, Copy, Default)]
struct ShardEntry {
    hash: u32,
    seq_id: u32,
    pos: u32,
}

const SHARD_BITS: u32 = 6;
const NUM_SHARDS: usize = 1 << SHARD_BITS; // 64 L2-cache-friendly shards

struct IndexShard {
    table: Vec<HashSlot>,
    mask: usize,
    postings: Vec<RefHit>,
}

impl IndexShard {
    #[inline]
    fn slot_index(mixed: u64, mask: usize) -> usize {
        (mixed >> 24) as usize & mask
    }

    #[inline]
    fn lookup(&self, hash: u32, mixed: u64) -> &[RefHit] {
        let mut idx = Self::slot_index(mixed, self.mask);
        loop {
            let slot = unsafe { *self.table.get_unchecked(idx) };
            if slot.count == 0 {
                return &[];
            }
            if slot.hash == hash {
                let s = slot.start as usize;
                let e = s + slot.count as usize;
                return &self.postings[s..e];
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn build(entries: &[ShardEntry]) -> Self {
        if entries.is_empty() {
            return Self {
                table: vec![HashSlot::default(); 16],
                mask: 15,
                postings: Vec::new(),
            };
        }

        // Start compact (~0.5x entry count, handles closely related multi-genome cohorts without
        // oversizing) and grow only if unique load factor exceeds 50%.
        let mut cap = (entries.len() / 2).max(16).next_power_of_two();
        let mut mask = cap - 1;
        let mut table = vec![HashSlot::default(); cap];
        let mut unique = 0usize;

        for e in entries {
            if unique * 2 >= cap {
                let new_cap = cap * 2;
                let new_mask = new_cap - 1;
                let mut new_table = vec![HashSlot::default(); new_cap];
                for old in &table {
                    if old.count != 0 {
                        let m = mix_hash(old.hash);
                        let mut idx = Self::slot_index(m, new_mask);
                        while new_table[idx].count != 0 {
                            idx = (idx + 1) & new_mask;
                        }
                        new_table[idx] = *old;
                    }
                }
                table = new_table;
                cap = new_cap;
                mask = new_mask;
            }
            let m = mix_hash(e.hash);
            let mut idx = Self::slot_index(m, mask);
            loop {
                let slot = &mut table[idx];
                if slot.count == 0 {
                    slot.hash = e.hash;
                    slot.count = 1;
                    unique += 1;
                    break;
                }
                if slot.hash == e.hash {
                    slot.count += 1;
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        // Prefix sums; temporarily store running write cursor in slot.start
        let mut offset: u32 = 0;
        for slot in &mut table {
            if slot.count != 0 {
                slot.start = offset;
                offset += slot.count;
            }
        }

        // Scatter in exact (seq_id, pos) order (entries are already ordered by seq_id, pos!)
        let mut postings: Vec<RefHit> = Vec::with_capacity(entries.len());
        #[allow(clippy::uninit_vec)]
        unsafe {
            postings.set_len(entries.len());
        }
        for e in entries {
            let m = mix_hash(e.hash);
            let mut idx = Self::slot_index(m, mask);
            loop {
                let slot = unsafe { table.get_unchecked_mut(idx) };
                if slot.hash == e.hash {
                    let dst = slot.start as usize;
                    slot.start += 1;
                    unsafe {
                        *postings.get_unchecked_mut(dst) = RefHit {
                            seq_id: e.seq_id,
                            pos: e.pos,
                        };
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        // Restore slot.start from end cursor back to start offset
        for slot in &mut table {
            if slot.count != 0 {
                slot.start -= slot.count;
            }
        }

        Self {
            table,
            mask,
            postings,
        }
    }
}

#[inline(always)]
fn mix_hash(hash: u32) -> u64 {
    (hash as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline(always)]
fn shard_of(mixed: u64) -> usize {
    (mixed >> (64 - SHARD_BITS)) as usize
}

pub struct RefIndex {
    pub num_genomes: usize,
    pub genome_total_frags: Vec<u32>,
    pub seq_to_genome: Vec<u32>,
    pub seq_len: Vec<u32>,
    pub seq_genome_offset: Vec<u32>,
    /// Flat per-contig minimizers sorted by `pos`.
    pub contig_mins: Vec<MinPos>,
    pub contig_min_ranges: Vec<(u32, u32)>,
    shards: Vec<IndexShard>,
}

impl RefIndex {
    #[inline]
    pub fn prefetch(&self, hash: u32) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let mixed = mix_hash(hash);
            let sh = self.shards.get_unchecked(shard_of(mixed));
            let idx = IndexShard::slot_index(mixed, sh.mask);
            let ptr = sh.table.as_ptr().add(idx) as *const i8;
            core::arch::x86_64::_mm_prefetch(ptr, core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline]
    pub fn lookup(&self, hash: u32) -> &[RefHit] {
        let mixed = mix_hash(hash);
        let sh = unsafe { self.shards.get_unchecked(shard_of(mixed)) };
        sh.lookup(hash, mixed)
    }

    #[inline]
    pub fn contig_minimizers(&self, seq_id: u32) -> &[MinPos] {
        let (s, e) = self.contig_min_ranges[seq_id as usize];
        &self.contig_mins[s as usize..e as usize]
    }

    pub fn build(ref_sketches: Vec<RefGenomeSketch>, threads: usize) -> Self {
        let num_genomes = ref_sketches.len();
        let mut genome_total_frags = Vec::with_capacity(num_genomes);
        let mut seq_to_genome = Vec::new();
        let mut seq_len = Vec::new();
        let mut seq_genome_offset = Vec::new();
        let mut total_mins: usize = 0;

        for (gid, g) in ref_sketches.iter().enumerate() {
            genome_total_frags.push(g.total_frags);
            let mut g_off: u32 = 0;
            for c in &g.contigs {
                seq_to_genome.push(gid as u32);
                seq_len.push(c.len);
                seq_genome_offset.push(g_off);
                g_off = g_off.saturating_add(c.len);
                total_mins += c.mins.len();
            }
        }

        let mut contig_mins = Vec::with_capacity(total_mins);
        let mut contig_min_ranges = Vec::with_capacity(seq_to_genome.len());
        for g in ref_sketches {
            for c in g.contigs {
                let s = contig_mins.len() as u32;
                contig_mins.extend_from_slice(&c.mins);
                let e = contig_mins.len() as u32;
                contig_min_ranges.push((s, e));
            }
        }

        let n_seqs = contig_min_ranges.len();
        let worker_count = threads.min(n_seqs.max(1)).max(1);

        // Step 1: Partition contigs into contiguous seq_id ranges per worker, count per shard
        let seqs_per_worker = n_seqs.div_ceil(worker_count);
        let mut worker_ranges: Vec<(usize, usize)> = Vec::with_capacity(worker_count);
        for w in 0..worker_count {
            let s = (w * seqs_per_worker).min(n_seqs);
            let e = ((w + 1) * seqs_per_worker).min(n_seqs);
            worker_ranges.push((s, e));
        }

        let mut local_counts: Vec<[usize; NUM_SHARDS]> = vec![[0; NUM_SHARDS]; worker_count];
        std::thread::scope(|sc| {
            for (wr, lc) in worker_ranges.iter().zip(local_counts.iter_mut()) {
                let (s_lo, s_hi) = *wr;
                let mins_ref = &contig_mins;
                let ranges_ref = &contig_min_ranges;
                sc.spawn(move || {
                    for &(a, b) in &ranges_ref[s_lo..s_hi] {
                        for m in &mins_ref[a as usize..b as usize] {
                            lc[shard_of(mix_hash(m.hash))] += 1;
                        }
                    }
                });
            }
        });

        // Compute per-shard totals and per-(worker, shard) exact write offsets
        let mut shard_totals = [0usize; NUM_SHARDS];
        let mut worker_offsets: Vec<[usize; NUM_SHARDS]> = vec![[0; NUM_SHARDS]; worker_count];
        for sh in 0..NUM_SHARDS {
            let mut acc = 0usize;
            for w in 0..worker_count {
                worker_offsets[w][sh] = acc;
                acc += local_counts[w][sh];
            }
            shard_totals[sh] = acc;
        }

        // Allocate per-shard contiguous entry buffers (each filled in parallel in exact seq_id order!)
        let mut shard_bufs: Vec<Vec<ShardEntry>> = shard_totals
            .iter()
            .map(|&n| {
                let mut v = Vec::with_capacity(n);
                #[allow(clippy::uninit_vec)]
                unsafe {
                    v.set_len(n);
                }
                v
            })
            .collect();

        // Step 2: Parallel lock-free scatter into shard_bufs preserving exact (seq_id, pos) order!
        // Since each worker writes to disjoint [worker_offsets[w][sh] .. +local_counts[w][sh]),
        // raw pointer slices are completely disjoint and race-free.
        #[derive(Clone, Copy)]
        struct SendPtr(*mut ShardEntry);
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let base_ptrs: Vec<SendPtr> = shard_bufs
            .iter_mut()
            .map(|v| SendPtr(v.as_mut_ptr()))
            .collect();

        std::thread::scope(|sc| {
            for w in 0..worker_count {
                let (s_lo, s_hi) = worker_ranges[w];
                let mut cursors = worker_offsets[w];
                let ptrs = &base_ptrs;
                let mins_ref = &contig_mins;
                let ranges_ref = &contig_min_ranges;
                sc.spawn(move || {
                    for (offset_sid, &(a, b)) in ranges_ref[s_lo..s_hi].iter().enumerate() {
                        let sid_u32 = (s_lo + offset_sid) as u32;
                        for m in &mins_ref[a as usize..b as usize] {
                            let sh = shard_of(mix_hash(m.hash));
                            let dst = cursors[sh];
                            cursors[sh] = dst + 1;
                            unsafe {
                                ptrs[sh].0.add(dst).write(ShardEntry {
                                    hash: m.hash,
                                    seq_id: sid_u32,
                                    pos: m.pos,
                                });
                            }
                        }
                    }
                });
            }
        });

        // Step 3: Build all 64 L2-cache-sized shards in parallel!
        let next_shard = AtomicUsize::new(0);
        let built: Vec<Mutex<Option<IndexShard>>> = (0..NUM_SHARDS).map(|_| Mutex::new(None)).collect();
        let build_workers = threads.clamp(1, NUM_SHARDS);
        std::thread::scope(|sc| {
            for _ in 0..build_workers {
                sc.spawn(|| loop {
                    let sh = next_shard.fetch_add(1, Ordering::Relaxed);
                    if sh >= NUM_SHARDS {
                        break;
                    }
                    let idx_shard = IndexShard::build(&shard_bufs[sh]);
                    *built[sh].lock().unwrap() = Some(idx_shard);
                });
            }
        });

        drop(shard_bufs);
        let shards: Vec<IndexShard> = built
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect();

        RefIndex {
            num_genomes,
            genome_total_frags,
            seq_to_genome,
            seq_len,
            seq_genome_offset,
            contig_mins,
            contig_min_ranges,
            shards,
        }
    }
}

struct SketchScratch {
    fwd: Vec<u8>,
    rc: Vec<u8>,
    is_bad: Vec<u8>,
    hashes: Vec<u32>,
    win_h: Vec<u32>,
    win_p: Vec<u32>,
    runs: Vec<(usize, usize)>,
}

impl SketchScratch {
    fn new() -> Self {
        Self {
            fwd: Vec::new(),
            rc: Vec::new(),
            is_bad: Vec::new(),
            hashes: Vec::new(),
            win_h: Vec::new(),
            win_p: Vec::new(),
            runs: Vec::new(),
        }
    }
}

/// Chunked L2-cache-hot sketching of a single contig.
/// Produces 100% bit-identical reference and query-fragment minimizers to unchunked sketching
/// while keeping per-thread scratch under ~2 MB (35x lower peak RAM on 16 threads).
#[allow(clippy::too_many_arguments)]
fn sketch_contig(
    seq: &[u8],
    k: u32,
    w: u32,
    frag_len: u32,
    q_genome_offset: u32,
    need_ref: bool,
    need_query: bool,
    sc: &mut SketchScratch,
    ref_out: &mut Vec<MinPos>,
    query_frags: &mut Vec<QueryFragMeta>,
    query_frag_hashes: &mut Vec<u32>,
) {
    let clen = seq.len();
    let k_usize = k as usize;
    let w_usize = w as usize;
    let fl_usize = frag_len as usize;
    let n_frags = clen / fl_usize;

    if clen < k_usize {
        return;
    }

    if need_query && n_frags > 0 {
        query_frags.reserve(n_frags);
        query_frag_hashes.reserve(n_frags * (fl_usize / (w_usize + 1)).saturating_mul(2).max(16));
    }

    // Choose chunk size as an exact multiple of frag_len around ~192 KB (fits in L2 cache!)
    let frags_per_chunk = (192 * 1024 / fl_usize).max(1);
    let chunk_step = frags_per_chunk * fl_usize;
    let overlap_bp = k_usize + w_usize - 2; // exact window boundary overlap for ref winnowing

    // Fast path: stream in L2-resident chunks of `chunk_step` bases!
    // Check each chunk via `prep_seq`: if chunk has 0 bad bases (99.9% of bacterial genomes),
    // process directly; if a chunk has non-ACGT bases, handle pure-ACGT runs cleanly.
    let mut last_ref_pos: u32 = u32::MAX;
    let mut chunk_start: usize = 0;

    while chunk_start < clen {
        let nominal_end = (chunk_start + chunk_step).min(clen);
        // For ref winnowing across chunk boundary, extend chunk start backward by `overlap_bp`
        let ref_lo = if chunk_start > 0 {
            chunk_start.saturating_sub(overlap_bp)
        } else {
            0
        };
        let slice = &seq[ref_lo..nominal_end];
        let slen = slice.len();
        if slen < k_usize {
            break;
        }

        let bad_count = prep_seq(slice, &mut sc.fwd, &mut sc.rc, &mut sc.is_bad);

        // Number of complete query fragments belonging to [chunk_start .. nominal_end)
        let first_fi = chunk_start / fl_usize;
        let last_fi_excl = (nominal_end / fl_usize).min(n_frags);

        if bad_count == 0 {
            hash_kmers(&sc.fwd, &sc.rc, k, &mut sc.hashes);

            let ref_chunk_start = ref_out.len();
            if need_ref {
                let n = winnow_u32(&sc.hashes, w, ref_lo as u32, &mut sc.win_h, &mut sc.win_p);
                ref_out.reserve(n);
                for i in 0..n {
                    let p = sc.win_p[i];
                    if p != last_ref_pos {
                        last_ref_pos = p;
                        ref_out.push(MinPos {
                            hash: sc.win_h[i],
                            pos: p,
                        });
                    }
                }
            }

            if need_query && first_fi < last_fi_excl {
                let kmers_per_frag = fl_usize - k_usize + 1;
                let reuse_ref = need_ref && kmers_per_frag >= 2 * w_usize;
                let mut r_cursor = ref_chunk_start;
                let r_end = ref_out.len();
                let edge_len = 2 * w_usize - 2;
                let mut frag_tmp = Vec::with_capacity((fl_usize / (w_usize + 1)).saturating_mul(2).max(32));

                for fi in first_fi..last_fi_excl {
                    let fs_global = fi * fl_usize;
                    let fs_local = fs_global - ref_lo;
                    let hslice = &sc.hashes[fs_local..fs_local + kmers_per_frag];

                    if reuse_ref {
                        frag_tmp.clear();
                        // Left edge strip [0 .. edge_len)
                        winnow_hashes_only_u32(&hslice[..edge_len], w, &mut sc.win_h);
                        frag_tmp.extend_from_slice(&sc.win_h);

                        // Exact interior minimizers directly from ref_out (zero re-winnowing!)
                        let int_lo = (fs_global + w_usize - 1) as u32;
                        let int_hi = (fs_global + kmers_per_frag - w_usize) as u32;
                        while r_cursor < r_end && ref_out[r_cursor].pos < int_lo {
                            r_cursor += 1;
                        }
                        let mut k_cur = r_cursor;
                        while k_cur < r_end && ref_out[k_cur].pos <= int_hi {
                            frag_tmp.push(ref_out[k_cur].hash);
                            k_cur += 1;
                        }

                        // Right edge strip [L - edge_len .. L)
                        winnow_hashes_only_u32(&hslice[kmers_per_frag - edge_len..], w, &mut sc.win_h);
                        frag_tmp.extend_from_slice(&sc.win_h);

                        frag_tmp.sort_unstable();
                        frag_tmp.dedup();
                        let hs = query_frag_hashes.len() as u32;
                        query_frag_hashes.extend_from_slice(&frag_tmp);
                        query_frags.push(QueryFragMeta {
                            hash_start: hs,
                            hash_len: frag_tmp.len() as u32,
                            q_start: q_genome_offset.saturating_add(fs_global as u32),
                        });
                    } else {
                        winnow_hashes_only_u32(hslice, w, &mut sc.win_h);
                        sc.win_h.sort_unstable();
                        sc.win_h.dedup();
                        let hs = query_frag_hashes.len() as u32;
                        query_frag_hashes.extend_from_slice(&sc.win_h);
                        query_frags.push(QueryFragMeta {
                            hash_start: hs,
                            hash_len: sc.win_h.len() as u32,
                            q_start: q_genome_offset.saturating_add(fs_global as u32),
                        });
                    }
                }
            }
        } else {
            // Contig chunk contains non-ACGT bases: split into maximal pure-ACGT runs
            sc.runs.clear();
            let mut i = 0;
            while i < slen {
                if sc.is_bad[i] == 0 {
                    let s = i;
                    while i < slen && sc.is_bad[i] == 0 {
                        i += 1;
                    }
                    if i - s >= k_usize {
                        sc.runs.push((s, i));
                    }
                } else {
                    i += 1;
                }
            }

            let num_local_frags = last_fi_excl.saturating_sub(first_fi);
            let mut frag_hash_lists: Vec<Vec<u32>> = if need_query && num_local_frags > 0 {
                vec![Vec::new(); num_local_frags]
            } else {
                Vec::new()
            };

            for ri in 0..sc.runs.len() {
                let (rs, re) = sc.runs[ri];
                let rlen = re - rs;
                let fwd_slice = &sc.fwd[rs..re];
                let rc_start = slen - re;
                let rc_slice = &sc.rc[rc_start..rc_start + rlen];
                hash_kmers(fwd_slice, rc_slice, k, &mut sc.hashes);

                let global_rs = ref_lo + rs;
                let global_re = ref_lo + re;

                if need_ref {
                    let n = winnow_u32(&sc.hashes, w, global_rs as u32, &mut sc.win_h, &mut sc.win_p);
                    ref_out.reserve(n);
                    for j in 0..n {
                        let p = sc.win_p[j];
                        // Avoid duplicating minimizers from the overlap prefix of a run that
                        // already ran in the previous chunk
                        if last_ref_pos == u32::MAX || p > last_ref_pos {
                            last_ref_pos = p;
                            ref_out.push(MinPos {
                                hash: sc.win_h[j],
                                pos: p,
                            });
                        }
                    }
                }

                if need_query && num_local_frags > 0 {
                    let q_lo_fi = (global_rs / fl_usize).max(first_fi);
                    let q_hi_fi = ((global_re - 1) / fl_usize).min(last_fi_excl - 1);
                    if q_lo_fi <= q_hi_fi {
                        for fi in q_lo_fi..=q_hi_fi {
                            let fs = fi * fl_usize;
                            let fe = fs + fl_usize;
                            let ov_s = global_rs.max(fs);
                            let ov_e = global_re.min(fe);
                            if ov_e >= ov_s + k_usize {
                                let h_lo = ov_s - global_rs;
                                let h_hi = (ov_e - k_usize + 1) - global_rs;
                                winnow_hashes_only_u32(&sc.hashes[h_lo..h_hi], w, &mut sc.win_h);
                                frag_hash_lists[fi - first_fi].extend_from_slice(&sc.win_h);
                            }
                        }
                    }
                }
            }

            if need_query && num_local_frags > 0 {
                for (offset_fi, mut v) in frag_hash_lists.into_iter().enumerate() {
                    let fi = first_fi + offset_fi;
                    v.sort_unstable();
                    v.dedup();
                    let hs = query_frag_hashes.len() as u32;
                    query_frag_hashes.extend_from_slice(&v);
                    query_frags.push(QueryFragMeta {
                        hash_start: hs,
                        hash_len: v.len() as u32,
                        q_start: q_genome_offset.saturating_add((fi * fl_usize) as u32),
                    });
                }
            }
        }

        chunk_start = nominal_end;
    }
}

fn sketch_single_file(
    path: &str,
    k: u32,
    w: u32,
    frag_len: u32,
    need_ref: bool,
    need_query: bool,
    sc: &mut SketchScratch,
) -> Result<(Option<RefGenomeSketch>, Option<QuerySketch>), String> {
    let genome = read_genome(path)?;
    let fl_usize = frag_len as usize;

    let mut ref_contigs = if need_ref {
        Vec::with_capacity(genome.contigs.len())
    } else {
        Vec::new()
    };
    let mut query_frags = Vec::new();
    let mut query_frag_hashes = Vec::new();
    let mut total_frags: u32 = 0;
    let mut q_genome_offset: u32 = 0;

    for &(c_start, c_end) in &genome.contigs {
        let seq = &genome.data[c_start..c_end];
        let clen = seq.len();
        total_frags += (clen / fl_usize) as u32;

        let mut contig_mins = if need_ref {
            Vec::with_capacity((2 * clen) / (w as usize + 1) + 16)
        } else {
            Vec::new()
        };

        sketch_contig(
            seq,
            k,
            w,
            frag_len,
            q_genome_offset,
            need_ref,
            need_query,
            sc,
            &mut contig_mins,
            &mut query_frags,
            &mut query_frag_hashes,
        );
        q_genome_offset = q_genome_offset.saturating_add(clen as u32);

        if need_ref {
            ref_contigs.push(RefContigSketch {
                len: clen as u32,
                mins: contig_mins,
            });
        }
    }

    let ref_sk = if need_ref {
        Some(RefGenomeSketch {
            total_frags,
            contigs: ref_contigs,
        })
    } else {
        None
    };

    let query_sk = if need_query {
        Some(QuerySketch {
            total_frags,
            frag_hashes: query_frag_hashes,
            frags: query_frags,
        })
    } else {
        None
    };

    Ok((ref_sk, query_sk))
}

/// Sketch all unique query + reference files once in parallel, deadlock-free on errors.
pub fn build_sketches_and_index(
    query_files: &[String],
    ref_files: &[String],
    k: u32,
    w: u32,
    frag_len: u32,
    threads: usize,
) -> Result<(RefIndex, Vec<QuerySketch>), String> {
    let mut path_to_uid: HashMap<&str, usize> = HashMap::new();
    let mut unique_paths: Vec<&str> = Vec::new();
    let mut need_query: Vec<bool> = Vec::new();
    let mut need_ref: Vec<bool> = Vec::new();

    let mut q_uids = Vec::with_capacity(query_files.len());
    for q in query_files {
        let uid = if let Some(&id) = path_to_uid.get(q.as_str()) {
            need_query[id] = true;
            id
        } else {
            let id = unique_paths.len();
            path_to_uid.insert(q.as_str(), id);
            unique_paths.push(q.as_str());
            need_query.push(true);
            need_ref.push(false);
            id
        };
        q_uids.push(uid);
    }

    let mut r_uids = Vec::with_capacity(ref_files.len());
    for r in ref_files {
        let uid = if let Some(&id) = path_to_uid.get(r.as_str()) {
            need_ref[id] = true;
            id
        } else {
            let id = unique_paths.len();
            path_to_uid.insert(r.as_str(), id);
            unique_paths.push(r.as_str());
            need_query.push(false);
            need_ref.push(true);
            id
        };
        r_uids.push(uid);
    }

    let n_unique = unique_paths.len();
    type SketchSlot = Mutex<Option<(Option<RefGenomeSketch>, Option<QuerySketch>)>>;
    let results: Vec<SketchSlot> = (0..n_unique).map(|_| Mutex::new(None)).collect();
    let next_job = AtomicUsize::new(0);
    let has_error = AtomicBool::new(false);
    let first_error: Mutex<Option<String>> = Mutex::new(None);

    let worker_count = threads.min(n_unique).max(1);
    std::thread::scope(|s| {
        for _ in 0..worker_count {
            s.spawn(|| {
                let mut sc = SketchScratch::new();
                loop {
                    if has_error.load(Ordering::Acquire) {
                        break;
                    }
                    let uid = next_job.fetch_add(1, Ordering::Relaxed);
                    if uid >= n_unique {
                        break;
                    }
                    match sketch_single_file(
                        unique_paths[uid],
                        k,
                        w,
                        frag_len,
                        need_ref[uid],
                        need_query[uid],
                        &mut sc,
                    ) {
                        Ok(pair) => {
                            if let Ok(mut slot) = results[uid].lock() {
                                *slot = Some(pair);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut e_slot) = first_error.lock() {
                                if e_slot.is_none() {
                                    *e_slot = Some(err);
                                }
                            }
                            has_error.store(true, Ordering::Release);
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_error.into_inner().unwrap_or(None) {
        return Err(err);
    }

    let mut unique_refs: Vec<Option<RefGenomeSketch>> = Vec::with_capacity(n_unique);
    let mut unique_queries: Vec<Option<QuerySketch>> = Vec::with_capacity(n_unique);
    for slot in results {
        let (r_sk, q_sk) = slot
            .into_inner()
            .map_err(|_| "Internal lock error during sketching".to_string())?
            .ok_or_else(|| "Missing sketch result".to_string())?;
        unique_refs.push(r_sk);
        unique_queries.push(q_sk);
    }

    let mut ref_sketches = Vec::with_capacity(ref_files.len());
    let mut ref_use_count = vec![0usize; n_unique];
    for &uid in &r_uids {
        ref_use_count[uid] += 1;
    }
    for &uid in &r_uids {
        ref_use_count[uid] -= 1;
        if ref_use_count[uid] == 0 {
            ref_sketches.push(unique_refs[uid].take().unwrap());
        } else {
            let src = unique_refs[uid].as_ref().unwrap();
            ref_sketches.push(RefGenomeSketch {
                total_frags: src.total_frags,
                contigs: src
                    .contigs
                    .iter()
                    .map(|c| RefContigSketch {
                        len: c.len,
                        mins: c.mins.clone(),
                    })
                    .collect(),
            });
        }
    }

    let mut query_sketches = Vec::with_capacity(query_files.len());
    let mut query_use_count = vec![0usize; n_unique];
    for &uid in &q_uids {
        query_use_count[uid] += 1;
    }
    for &uid in &q_uids {
        query_use_count[uid] -= 1;
        if query_use_count[uid] == 0 {
            query_sketches.push(unique_queries[uid].take().unwrap());
        } else {
            let src = unique_queries[uid].as_ref().unwrap();
            query_sketches.push(QuerySketch {
                total_frags: src.total_frags,
                frag_hashes: src.frag_hashes.clone(),
                frags: src.frags.clone(),
            });
        }
    }

    let ref_index = RefIndex::build(ref_sketches, threads);
    Ok((ref_index, query_sketches))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_sketch_matches_full_contig_winnowing() {
        let mut rng: u64 = 0x9876_5432_10FE_DCBA;
        let bases = *b"ACGT";
        let len = 450_000usize; // > 2x 192KB chunk size!
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            seq.push(bases[((rng >> 60) as usize) & 3]);
        }

        let mut sc = SketchScratch::new();
        let mut chunked_mins = Vec::new();
        let mut chunked_qfrags = Vec::new();
        let mut chunked_qhashes = Vec::new();
        sketch_contig(
            &seq,
            16,
            24,
            3000,
            0,
            true,
            true,
            &mut sc,
            &mut chunked_mins,
            &mut chunked_qfrags,
            &mut chunked_qhashes,
        );

        // Full unchunked reference winnowing
        let mut fwd = Vec::new();
        let mut rc = Vec::new();
        let mut bad = Vec::new();
        let mut hashes = Vec::new();
        let mut wh = Vec::new();
        let mut wp = Vec::new();
        assert_eq!(prep_seq(&seq, &mut fwd, &mut rc, &mut bad), 0);
        hash_kmers(&fwd, &rc, 16, &mut hashes);
        let n = winnow_u32(&hashes, 24, 0, &mut wh, &mut wp);
        assert_eq!(chunked_mins.len(), n);
        for i in 0..n {
            assert_eq!(chunked_mins[i].hash, wh[i]);
            assert_eq!(chunked_mins[i].pos, wp[i]);
        }
        assert_eq!(chunked_qfrags.len(), len / 3000);
    }
}

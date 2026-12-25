//! Pass 2 (`-ustat`) WindowMasker repeat interval engine.
//!
//! Uses C11 AVX-512/AVX2/scalar SIMD prefix-sum window classification and an exact
//! associative-monoid component reduction so parallel tiling across multi-megabase
//! chromosomes and GPU tiles is 100.00% mathematically identical to sequential execution.

use crate::counts::{revcomp_code, UnitCounts};
use crate::fasta::FastaArena;
use crate::simd::{self, SimdLevel};

/// Effective Pass 2 scoring and masking parameters.
#[derive(Clone, Copy, Debug)]
pub struct MaskParams {
    pub unit_len: u32,
    pub win_len: usize,
    pub k_units: usize,
    pub t_low: u32,
    pub t_extend: u32,
    pub t_thres: u32,
    pub t_high: u32,
    pub set_t_low: u32,
    pub set_t_high: u32,
    pub ext_sum: u64,
    pub thr_sum: u64,
}

impl MaskParams {
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        uc: &UnitCounts,
        win_override: Option<usize>,
        t_low_ov: Option<u32>,
        t_ext_ov: Option<u32>,
        t_thr_ov: Option<u32>,
        t_high_ov: Option<u32>,
        set_t_low_ov: Option<u32>,
        set_t_high_ov: Option<u32>,
    ) -> Result<Self, String> {
        let unit_len = uc.unit_len;
        let win_len = win_override.unwrap_or((unit_len as usize) + 4);
        if win_len < unit_len as usize {
            return Err(format!(
                "-window ({win_len}) must be >= unit length ({unit_len})"
            ));
        }
        let k_units = win_len - (unit_len as usize) + 1;
        let t_low = t_low_ov.unwrap_or(uc.t_low);
        let t_high = t_high_ov.unwrap_or(uc.t_high);
        let set_t_low = set_t_low_ov.unwrap_or(t_low.div_ceil(2));
        let set_t_high = set_t_high_ov.unwrap_or(t_high);
        let t_extend = match t_ext_ov {
            Some(0) | None => uc.t_extend,
            Some(v) => v,
        };
        let mut t_thres = t_thr_ov.unwrap_or(uc.t_threshold);
        if t_extend > t_thres {
            t_thres = t_extend;
        }
        let ext_sum = (t_extend as u64) * (k_units as u64);
        let thr_sum = (t_thres as u64) * (k_units as u64);
        Ok(Self {
            unit_len,
            win_len,
            k_units,
            t_low,
            t_extend,
            t_thres,
            t_high,
            set_t_low,
            set_t_high,
            ext_sum,
            thr_sum,
        })
    }
}

/// Associative-monoid element representing a connected span of `score >= T_extend` windows
/// and the bounding `[trig_start, trig_end]` of any `score >= T_threshold` windows inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtComp {
    pub ext_start: u32,
    pub ext_end: u32,
    pub trig_start: u32, // u32::MAX if no trigger window in this component
    pub trig_end: u32,
}

impl ExtComp {
    #[inline]
    pub fn has_trigger(&self) -> bool {
        self.trig_start != u32::MAX
    }
}

/// Merge an ordered slice of `ExtComp` across chunk/tile boundaries into final `(from, to)`
/// masked intervals.
pub fn finalize_components(comps: &[ExtComp], out: &mut Vec<(u32, u32)>) {
    if comps.is_empty() {
        return;
    }
    let mut cur = comps[0];
    for &c in &comps[1..] {
        if c.ext_start <= cur.ext_end.saturating_add(1) {
            if c.ext_end > cur.ext_end {
                cur.ext_end = c.ext_end;
            }
            if c.has_trigger() {
                if !cur.has_trigger() {
                    cur.trig_start = c.trig_start;
                    cur.trig_end = c.trig_end;
                } else {
                    if c.trig_start < cur.trig_start {
                        cur.trig_start = c.trig_start;
                    }
                    if c.trig_end > cur.trig_end {
                        cur.trig_end = c.trig_end;
                    }
                }
            }
        } else {
            if cur.has_trigger() {
                out.push((cur.trig_start, cur.trig_end));
            }
            cur = c;
        }
    }
    if cur.has_trigger() {
        out.push((cur.trig_start, cur.trig_end));
    }
}

/// Unit score lookup table (direct flat array for `L <= 13`, open-addressed hash table for `L >= 14`).
pub enum ScoreTable {
    FlatU16 {
        table: Vec<u16>,
        unit_len: u32,
    },
    Hash {
        keys: Vec<u32>, // u32::MAX = empty (note: for L=16 canonical code < 0xFFFF_FFFF because 0xFFFF_FFFF's rc is 0!)
        vals: Vec<u32>,
        mask: usize,
        default_val: u32,
        unit_len: u32,
    },
}

impl ScoreTable {
    pub fn build(uc: &UnitCounts, params: &MaskParams, threads: usize) -> Self {
        let max_possible = params
            .t_high
            .max(params.set_t_high)
            .max(params.set_t_low)
            .max(params.t_low);
        if params.unit_len <= 13 && max_possible <= u16::MAX as u32 {
            let size = 1usize << (2 * params.unit_len);
            let def = params.set_t_low as u16;
            let mut table = if threads > 1 && size >= (1 << 20) {
                let mut v = vec![def; size];
                let n_chunks = threads.min(16);
                let chunk_sz = size.div_ceil(n_chunks);
                std::thread::scope(|s| {
                    for ch in v.chunks_mut(chunk_sz) {
                        s.spawn(move || {
                            ch.fill(def);
                        });
                    }
                });
                v
            } else {
                vec![def; size]
            };
            let ul = params.unit_len;
            let tl = params.t_low;
            let th = params.t_high;
            let stl = params.set_t_low as u16;
            let sth = params.set_t_high as u16;

            for &(code, cnt) in &uc.entries {
                let sc: u16 = if cnt < tl {
                    stl
                } else if cnt > th {
                    sth
                } else {
                    cnt as u16
                };
                let rc = revcomp_code(code, ul);
                unsafe {
                    *table.get_unchecked_mut(code as usize) = sc;
                    *table.get_unchecked_mut(rc as usize) = sc;
                }
            }
            ScoreTable::FlatU16 {
                table,
                unit_len: ul,
            }
        } else {
            let cap = (uc.entries.len().saturating_mul(2) + 16)
                .next_power_of_two()
                .max(64);
            let mask = cap - 1;
            let mut keys = vec![u32::MAX; cap];
            let mut vals = vec![0u32; cap];
            let tl = params.t_low;
            let th = params.t_high;
            let stl = params.set_t_low;
            let sth = params.set_t_high;
            for &(code, cnt) in &uc.entries {
                let sc = if cnt < tl {
                    stl
                } else if cnt > th {
                    sth
                } else {
                    cnt
                };
                let mut idx = (hash_u32(code) as usize) & mask;
                while keys[idx] != u32::MAX && keys[idx] != code {
                    idx = (idx + 1) & mask;
                }
                keys[idx] = code;
                vals[idx] = sc;
            }
            ScoreTable::Hash {
                keys,
                vals,
                mask,
                default_val: stl,
                unit_len: params.unit_len,
            }
        }
    }

    pub fn flat_u16_slice(&self) -> Option<&[u16]> {
        match self {
            ScoreTable::FlatU16 { table, .. } => Some(table.as_slice()),
            ScoreTable::Hash { .. } => None,
        }
    }

    #[inline(always)]
    fn lookup_hash(&self, canon: u32) -> u32 {
        match self {
            ScoreTable::Hash {
                keys,
                vals,
                mask,
                default_val,
                ..
            } => {
                let mut idx = (hash_u32(canon) as usize) & *mask;
                loop {
                    let k = unsafe { *keys.get_unchecked(idx) };
                    if k == canon {
                        return unsafe { *vals.get_unchecked(idx) };
                    }
                    if k == u32::MAX {
                        return *default_val;
                    }
                    idx = (idx + 1) & *mask;
                }
            }
            ScoreTable::FlatU16 { table, .. } => table[canon as usize] as u32,
        }
    }
}

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Reusable per-worker scratch buffers so scanning performs zero per-contig/per-run allocations
/// and keeps encoded DNA + prefix sums + bitmasks hot in L1d cache.
struct ScanScratch {
    dna: Vec<u8>,
    prefix: Vec<u32>,
    ext_bits: Vec<u16>,
    trig_bits: Vec<u16>,
}

impl ScanScratch {
    fn new() -> Self {
        Self {
            dna: Vec::with_capacity(32_768 + 64),
            prefix: Vec::with_capacity(4096 + 64),
            ext_bits: Vec::with_capacity(256),
            trig_bits: Vec::with_capacity(256),
        }
    }
}

/// Mask all sequences in `arena` on CPU using SIMD + flattened work-stealing + L1-resident tiling.
pub fn mask_arena_cpu(
    arena: &FastaArena,
    table: &ScoreTable,
    params: &MaskParams,
    threads: usize,
    simd_level: SimdLevel,
) -> Vec<Vec<(u32, u32)>> {
    let n = arena.len();
    if n == 0 {
        return Vec::new();
    }
    let eff_threads = threads.max(1);
    if eff_threads == 1 {
        let mut scratch = ScanScratch::new();
        let mut comps = Vec::new();
        let mut out = Vec::with_capacity(n);
        for idx in 0..n {
            let seq = arena.seq(idx);
            let mut ivs = Vec::new();
            if seq.len() >= params.win_len {
                comps.clear();
                let n_win = seq.len() - params.win_len + 1;
                scan_seq_window_range(seq, 0, n_win, table, params, simd_level, &mut scratch, &mut comps);
                finalize_components(&comps, &mut ivs);
            }
            out.push(ivs);
        }
        return out;
    }

    let total_win: usize = arena
        .seq_lens
        .iter()
        .map(|&l| {
            let lu = l as usize;
            if lu >= params.win_len {
                lu - params.win_len + 1
            } else {
                0
            }
        })
        .sum();
    if total_win == 0 {
        return vec![Vec::new(); n];
    }

    // Build a single flat task queue across all sequences so one thread-scope barrier
    // balances both multi-chromosome eukaryotic genomes and multi-contig metagenomes.
    let target_chunk = (total_win / (eff_threads * 4)).max(65_536);
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    let mut seq_task_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    for idx in 0..n {
        let start_t = tasks.len();
        let len = arena.seq_lens[idx] as usize;
        if len >= params.win_len {
            let n_win = len - params.win_len + 1;
            if n_win < 131_072 {
                tasks.push((idx, 0, n_win));
            } else {
                let mut ws = 0usize;
                while ws < n_win {
                    let we = (ws + target_chunk).min(n_win);
                    tasks.push((idx, ws, we));
                    ws = we;
                }
            }
        }
        seq_task_ranges.push((start_t, tasks.len()));
    }

    let n_tasks = tasks.len();
    let mut task_comps: Vec<Vec<ExtComp>> = vec![Vec::new(); n_tasks];
    let tc_ptr = task_comps.as_mut_ptr() as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let tasks_ref = &tasks;

    std::thread::scope(|s| {
        for _ in 0..eff_threads.min(n_tasks) {
            let nc = &next;
            s.spawn(move || {
                let mut scratch = ScanScratch::new();
                loop {
                    let tid = nc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if tid >= n_tasks {
                        break;
                    }
                    let (sidx, ws, we) = tasks_ref[tid];
                    let mut comps = Vec::new();
                    scan_seq_window_range(
                        arena.seq(sidx),
                        ws,
                        we,
                        table,
                        params,
                        simd_level,
                        &mut scratch,
                        &mut comps,
                    );
                    unsafe {
                        *((tc_ptr as *mut Vec<ExtComp>).add(tid)) = comps;
                    }
                }
            });
        }
    });

    let mut results: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n);
    let mut merged = Vec::new();
    for &(st, en) in &seq_task_ranges {
        let mut ivs = Vec::new();
        if st == en {
            // empty
        } else if st + 1 == en {
            finalize_components(&task_comps[st], &mut ivs);
        } else {
            merged.clear();
            for tc in task_comps.iter().take(en).skip(st) {
                merged.extend_from_slice(tc);
            }
            finalize_components(&merged, &mut ivs);
        }
        results.push(ivs);
    }
    results
}

/// Mask a single DNA sequence (parallelized into exact associative-monoid tiles when
/// `threads > 1 && seq.len() >= 131_072`).
pub fn mask_single_seq(
    seq: &[u8],
    table: &ScoreTable,
    params: &MaskParams,
    threads: usize,
    simd_level: SimdLevel,
) -> Vec<(u32, u32)> {
    let len = seq.len();
    if len < params.win_len {
        return Vec::new();
    }
    let n_win = len - params.win_len + 1;
    if threads <= 1 || len < 131_072 {
        let mut scratch = ScanScratch::new();
        let mut comps = Vec::new();
        scan_seq_window_range(seq, 0, n_win, table, params, simd_level, &mut scratch, &mut comps);
        let mut out = Vec::new();
        finalize_components(&comps, &mut out);
        return out;
    }

    let n_chunks = threads.min((n_win / 32_768).max(1));
    let chunk_w = n_win.div_ceil(n_chunks);
    let mut per_chunk: Vec<Vec<ExtComp>> = vec![Vec::new(); n_chunks];
    std::thread::scope(|s| {
        for (cid, slot) in per_chunk.iter_mut().enumerate() {
            let ws = cid * chunk_w;
            let we = (ws + chunk_w).min(n_win);
            if ws >= we {
                continue;
            }
            s.spawn(move || {
                let mut scratch = ScanScratch::new();
                scan_seq_window_range(seq, ws, we, table, params, simd_level, &mut scratch, slot);
            });
        }
    });

    let total: usize = per_chunk.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total);
    for v in per_chunk {
        all.extend_from_slice(&v);
    }
    let mut out = Vec::new();
    finalize_components(&all, &mut out);
    out
}

/// Scan window start indices `[w_start, w_end)` of `seq` in L1-resident tiles
/// and emit exact `ExtComp` records.
#[allow(clippy::too_many_arguments)]
fn scan_seq_window_range(
    seq: &[u8],
    w_start: usize,
    w_end: usize,
    table: &ScoreTable,
    params: &MaskParams,
    simd_level: SimdLevel,
    scratch: &mut ScanScratch,
    out: &mut Vec<ExtComp>,
) {
    if w_start >= w_end {
        return;
    }
    let w_len = params.win_len;
    const ENCODE_TILE_W: usize = 32_768;

    let mut ws = w_start;
    while ws < w_end {
        let we = (ws + ENCODE_TILE_W).min(w_end);
        let base_start = ws;
        let base_end = (we - 1 + w_len).min(seq.len());
        let sub = &seq[base_start..base_end];
        if sub.len() < w_len {
            break;
        }

        scratch.dna.resize(sub.len(), 0);
        let has_bad = simd::encode_dna_strict(sub, &mut scratch.dna, simd_level);

        if !has_bad {
            scan_clean_run(
                &scratch.dna,
                base_start,
                table,
                params,
                simd_level,
                &mut scratch.prefix,
                &mut scratch.ext_bits,
                &mut scratch.trig_bits,
                out,
            );
        } else {
            let mut i = 0usize;
            let n = scratch.dna.len();
            while i < n {
                while i < n && scratch.dna[i] == 4 {
                    i += 1;
                }
                let rs = i;
                while i < n && scratch.dna[i] != 4 {
                    i += 1;
                }
                if i - rs >= w_len {
                    scan_clean_run(
                        &scratch.dna[rs..i],
                        base_start + rs,
                        table,
                        params,
                        simd_level,
                        &mut scratch.prefix,
                        &mut scratch.ext_bits,
                        &mut scratch.trig_bits,
                        out,
                    );
                }
            }
        }
        ws = we;
    }
}

/// Scan a clean `{0,1,2,3}` ACGT run starting at sequence offset `run_offset`,
/// using L1-cached prefix sums + C11 AVX-512/AVX2/scalar 16-window bitmask classification!
#[allow(clippy::too_many_arguments)]
fn scan_clean_run(
    dna: &[u8],
    run_offset: usize,
    table: &ScoreTable,
    params: &MaskParams,
    simd_level: SimdLevel,
    prefix: &mut Vec<u32>,
    ext_bits: &mut Vec<u16>,
    trig_bits: &mut Vec<u16>,
    out: &mut Vec<ExtComp>,
) {
    let ul = params.unit_len as usize;
    let w_len = params.win_len;
    let k = params.k_units;
    if dna.len() < w_len {
        return;
    }
    let n_win_total = dna.len() - w_len + 1;

    // Can we use u32 SIMD prefix sums? Safe whenever max chunk sum fits in u32 (< 2^32).
    // For chunk of 4096 windows + K units, if FlatU16 (max score <= 65535) and K <= 4096,
    // max sum = 8192 * 65535 = 536M << 4.29B!
    let use_u32_simd = matches!(table, ScoreTable::FlatU16 { .. })
        && k <= 4096
        && params.ext_sum <= u32::MAX as u64
        && params.thr_sum <= u32::MAX as u64;

    if !use_u32_simd {
        scan_clean_run_u64_scalar(dna, run_offset, table, params, out);
        return;
    }

    let flat = match table {
        ScoreTable::FlatU16 { table, .. } => table.as_slice(),
        _ => unreachable!(),
    };
    let mask: u32 = if params.unit_len == 16 {
        u32::MAX
    } else {
        (1u32 << (2 * params.unit_len)) - 1
    };

    const TILE_W: usize = 4096;
    let pref_len = TILE_W + k + 1;
    if prefix.len() < pref_len {
        prefix.resize(pref_len, 0);
    }
    let bits_len = (TILE_W + 15) >> 4;
    if ext_bits.len() < bits_len {
        ext_bits.resize(bits_len, 0);
    }
    if trig_bits.len() < bits_len {
        trig_bits.resize(bits_len, 0);
    }

    let ext_sum_u32 = params.ext_sum as u32;
    let thr_sum_u32 = params.thr_sum as u32;

    let mut active = false;
    let mut cur = ExtComp {
        ext_start: 0,
        ext_end: 0,
        trig_start: u32::MAX,
        trig_end: 0,
    };

    let mut w_base = 0usize;
    while w_base < n_win_total {
        let tile_w = (n_win_total - w_base).min(TILE_W);
        let tile_u = tile_w + k - 1;

        // Build prefix sum `prefix[0..=tile_u]` for units starting at `w_base .. w_base + tile_u`.
        let mut u: u32 = 0;
        for j in 0..(ul - 1) {
            u = ((u << 2) | (unsafe { *dna.get_unchecked(w_base + j) } as u32)) & mask;
        }
        let mut acc: u32 = 0;
        prefix[0] = 0;
        for j in 0..tile_u {
            let b = unsafe { *dna.get_unchecked(w_base + j + ul - 1) } as u32;
            u = ((u << 2) | b) & mask;
            let sc = unsafe { *flat.get_unchecked(u as usize) } as u32;
            acc = acc.wrapping_add(sc);
            unsafe {
                *prefix.get_unchecked_mut(j + 1) = acc;
            }
        }

        // SIMD-classify all `tile_w` windows in groups of 16!
        let n_groups = (tile_w + 15) >> 4;
        simd::classify_prefix_windows(
            &prefix[..=tile_u],
            tile_w,
            k as u32,
            ext_sum_u32,
            thr_sum_u32,
            &mut ext_bits[..n_groups],
            &mut trig_bits[..n_groups],
            simd_level,
        );

        // Scan bitmasks — skip all-zero 16-window words in 1 branch!
        for g in 0..n_groups {
            let mut eb = unsafe { *ext_bits.get_unchecked(g) };
            if eb == 0 {
                // If an active component ended strictly before this group, flush it now.
                if active {
                    let grp_start = (run_offset + w_base + (g << 4)) as u32;
                    if grp_start > cur.ext_end + 1 {
                        // Drop interior no-trigger components (keep boundary ones!)
                        if cur.has_trigger() || cur.ext_start == run_offset as u32 {
                            out.push(cur);
                        }
                        active = false;
                    }
                }
                continue;
            }
            let tb = unsafe { *trig_bits.get_unchecked(g) };
            let grp_base = run_offset + w_base + (g << 4);
            while eb != 0 {
                let bit = eb.trailing_zeros() as usize;
                eb &= eb - 1;
                let ws = (grp_base + bit) as u32;
                let we = ws + (w_len as u32) - 1;
                let is_trig = ((tb >> bit) & 1) != 0;
                if active && ws <= cur.ext_end + 1 {
                    if we > cur.ext_end {
                        cur.ext_end = we;
                    }
                } else {
                    if active && (cur.has_trigger() || cur.ext_start == run_offset as u32) {
                        out.push(cur);
                    }
                    active = true;
                    cur = ExtComp {
                        ext_start: ws,
                        ext_end: we,
                        trig_start: u32::MAX,
                        trig_end: 0,
                    };
                }
                if is_trig {
                    if !cur.has_trigger() {
                        cur.trig_start = ws;
                    }
                    cur.trig_end = we;
                }
            }
        }

        w_base += tile_w;
    }

    if active {
        // Always emit trailing active component (it may bridge across a chunk boundary!)
        let last_end = (run_offset + dna.len() - 1) as u32;
        if cur.has_trigger()
            || cur.ext_start == run_offset as u32
            || cur.ext_end + 1 >= last_end.saturating_sub(w_len as u32)
        {
            out.push(cur);
        }
    }
}

/// General `u64` scalar fallback for `L >= 14`, huge `-window`, or huge scores > 65535.
fn scan_clean_run_u64_scalar(
    dna: &[u8],
    run_offset: usize,
    table: &ScoreTable,
    params: &MaskParams,
    out: &mut Vec<ExtComp>,
) {
    let ul = params.unit_len as usize;
    let w_len = params.win_len;
    let k = params.k_units;
    let n_u = dna.len() - ul + 1;
    let n_win = dna.len() - w_len + 1;

    let mask: u32 = if params.unit_len == 16 {
        u32::MAX
    } else {
        (1u32 << (2 * params.unit_len)) - 1
    };
    let shift = 2 * (params.unit_len - 1);

    let mut u_sc = vec![0u32; n_u];
    let mut u: u32 = 0;
    let mut rc: u32 = 0;
    for (p, &b_u8) in dna.iter().enumerate() {
        let b = b_u8 as u32;
        u = ((u << 2) | b) & mask;
        rc = (rc >> 2) | ((b ^ 3) << shift);
        if p + 1 >= ul {
            let sc = match table {
                ScoreTable::FlatU16 { table, .. } => table[u as usize] as u32,
                ScoreTable::Hash { .. } => {
                    let c = if u < rc { u } else { rc };
                    table.lookup_hash(c)
                }
            };
            u_sc[p + 1 - ul] = sc;
        }
    }

    let mut wsum: u64 = 0;
    for &sc in u_sc.iter().take(k) {
        wsum += sc as u64;
    }

    let mut active = false;
    let mut cur = ExtComp {
        ext_start: 0,
        ext_end: 0,
        trig_start: u32::MAX,
        trig_end: 0,
    };

    for w in 0..n_win {
        if w > 0 {
            wsum += (u_sc[w + k - 1] as u64) - (u_sc[w - 1] as u64);
        }
        let ws = (run_offset + w) as u32;
        let we = ws + (w_len as u32) - 1;
        let is_trig = wsum >= params.thr_sum;
        let is_ext = is_trig || wsum >= params.ext_sum;
        if is_ext {
            if active && ws <= cur.ext_end + 1 {
                if we > cur.ext_end {
                    cur.ext_end = we;
                }
            } else {
                if active {
                    out.push(cur);
                }
                active = true;
                cur = ExtComp {
                    ext_start: ws,
                    ext_end: we,
                    trig_start: u32::MAX,
                    trig_end: 0,
                };
            }
            if is_trig {
                if !cur.has_trigger() {
                    cur.trig_start = ws;
                }
                cur.trig_end = we;
            }
        } else if active && ws > cur.ext_end + 1 {
            out.push(cur);
            active = false;
        }
    }
    if active {
        out.push(cur);
    }
}

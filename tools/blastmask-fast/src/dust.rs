//! Clean-room Morgulis et al. (2006) Symmetric DUST (SDUST) DNA low-complexity masker.
//!
//! Reference: A. Morgulis, E.M. Gertz, A.A. Schaffer, and R. Agarwala,
//! "A fast and symmetric DUST implementation to mask low-complexity DNA sequences",
//! Journal of Computational Biology 13(5):1028-1040 (2006).

use crate::simd::{self, SimdLevel};

#[derive(Clone, Copy, Debug)]
pub struct DustParams {
    pub window: usize,
    pub level: usize,
    pub linker: usize,
}

impl DustParams {
    pub fn new(window: usize, level: usize, linker: usize) -> Self {
        Self {
            window,
            level,
            linker,
        }
    }

    /// Minimum pair-sum `r` required for ANY triplet window to possibly exceed `level`.
    #[inline]
    pub fn r_min(&self) -> u32 {
        let l_min = self.level / 5;
        ((self.level * l_min) / 10 + 1) as u32
    }
}

#[derive(Clone, Copy, Debug)]
struct Perfect {
    start: u32,
    finish: u32,
    r: u32,
    l: u32, // finish - start (number of triplets minus 1)
}

/// Reusable per-thread scratch buffers to eliminate per-sequence heap allocations in SDUST.
pub struct DustScratch {
    dna: Vec<u8>,
    tri: Vec<u8>,
    p_list: Vec<Perfect>,
    p_scratch: Vec<Perfect>,
}

impl DustScratch {
    pub fn new() -> Self {
        Self {
            dna: Vec::with_capacity(4096),
            tri: Vec::with_capacity(4096),
            p_list: Vec::with_capacity(128),
            p_scratch: Vec::with_capacity(128),
        }
    }
}

impl Default for DustScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn resize_uninit_u8(buf: &mut Vec<u8>, len: usize) {
    if buf.len() < len {
        buf.reserve(len - buf.len());
    }
    unsafe { buf.set_len(len); }
}

/// Mask a single ASCII DNA sequence using exact SDUST Algorithm 1.
/// Handles multi-threading inside long chromosomes (`len >= 131072` when `threads > 1`)
/// via exact overlapped tiling with mathematically identical `-linker` merging.
pub fn mask_dna_sequence(
    seq: &[u8],
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Vec<(u32, u32)> {
    let mut scratch = DustScratch::new();
    mask_dna_sequence_with_scratch(seq, params, simd_level, threads, &mut scratch)
}

/// Mask a single ASCII DNA sequence reusing `scratch` buffers across sequences.
pub fn mask_dna_sequence_with_scratch(
    seq: &[u8],
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
    scratch: &mut DustScratch,
) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    mask_dna_sequence_into(seq, params, simd_level, threads, scratch, &mut out);
    out
}

/// Mask a single ASCII DNA sequence reusing both `scratch` and caller-owned `out`.
pub fn mask_dna_sequence_into(
    seq: &[u8],
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
    scratch: &mut DustScratch,
    out: &mut Vec<(u32, u32)>,
) {
    out.clear();
    let len = seq.len();
    if len < 3 {
        return;
    }

    // Step 1: SIMD-encode DNA to {0,1,2,3} with sentinel 4 for N/'-'.
    resize_uninit_u8(&mut scratch.dna, len);
    let dna = &mut scratch.dna[..len];
    let has_n = simd::encode_dna(seq, dna, simd_level);

    // If sequence has any `N` / `-`, split out hard-gap runs (> window N's) which are masked
    // verbatim without `-linker` merging, and replace isolated/short N's deterministically.
    if has_n {
        let v = mask_dna_with_ns(
            dna,
            params,
            simd_level,
            threads,
            &mut scratch.tri,
            &mut scratch.p_list,
            &mut scratch.p_scratch,
        );
        out.extend_from_slice(&v);
        return;
    }

    // Step 2: SIMD-pack 6-bit triplets.
    let n_tri = len - 2;
    resize_uninit_u8(&mut scratch.tri, n_tri);
    let tri = &mut scratch.tri[..n_tri];
    simd::pack_triplets(dna, tri, simd_level);

    // Parallel chunked SDUST for long contigs when threads > 1
    if threads > 1 && n_tri >= 131_072 {
        let v = mask_triplets_parallel(tri, params, threads);
        out.extend_from_slice(&v);
    } else {
        sdust_range_with_scratch(
            tri,
            0,
            n_tri,
            params,
            &mut scratch.p_list,
            &mut scratch.p_scratch,
            out,
        );
        merge_intervals(out, params.linker as u32);
    }
}

/// Process a DNA sequence that contains `N` / `-` characters.
fn mask_dna_with_ns(
    dna: &mut [u8],
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
    tri_buf: &mut Vec<u8>,
    p_list: &mut Vec<Perfect>,
    p_scratch: &mut Vec<Perfect>,
) -> Vec<(u32, u32)> {
    let len = dna.len();
    let w = params.window;

    // Identify contiguous runs of `4` (N/'-') of length > window (hard gaps),
    // and deterministically map shorter N runs to 2-bit bases.
    let mut hard_gaps: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    let mut n_ordinal = 0u64;
    while i < len {
        if dna[i] == 4 {
            let start = i;
            while i < len && dna[i] == 4 {
                i += 1;
            }
            let run_len = i - start;
            if run_len > w {
                hard_gaps.push((start, i)); // [start, i)
            } else {
                for b in &mut dna[start..i] {
                    // Deterministic pseudo-random 2-bit base for short N runs
                    *b = deterministic_n_base(n_ordinal);
                    n_ordinal += 1;
                }
            }
        } else {
            i += 1;
        }
    }

    if hard_gaps.is_empty() {
        let n_tri = len - 2;
        resize_uninit_u8(tri_buf, n_tri);
        let tri = &mut tri_buf[..n_tri];
        simd::pack_triplets(dna, tri, simd_level);
        if threads > 1 && n_tri >= 131_072 {
            return mask_triplets_parallel(tri, params, threads);
        }
        let mut out = Vec::new();
        sdust_range_with_scratch(tri, 0, n_tri, params, p_list, p_scratch, &mut out);
        merge_intervals(&mut out, params.linker as u32);
        return out;
    }

    // Process clean segments between hard gaps independently, emitting hard gaps unmerged.
    let mut result: Vec<(u32, u32)> = Vec::new();
    let mut seg_start = 0usize;
    for &(gs, ge) in &hard_gaps {
        if gs > seg_start && gs - seg_start >= 3 {
            let seg = &dna[seg_start..gs];
            let n_tri = seg.len() - 2;
            resize_uninit_u8(tri_buf, n_tri);
            let tri = &mut tri_buf[..n_tri];
            simd::pack_triplets(seg, tri, simd_level);
            let local = if threads > 1 && n_tri >= 131_072 {
                mask_triplets_parallel(tri, params, threads)
            } else {
                let mut v = Vec::new();
                sdust_range_with_scratch(tri, 0, n_tri, params, p_list, p_scratch, &mut v);
                merge_intervals(&mut v, params.linker as u32);
                v
            };
            let off = seg_start as u32;
            for (a, b) in local {
                result.push((a + off, b + off));
            }
        }
        result.push((gs as u32, (ge - 1) as u32));
        seg_start = ge;
    }
    if len > seg_start && len - seg_start >= 3 {
        let seg = &dna[seg_start..len];
        let n_tri = seg.len() - 2;
        resize_uninit_u8(tri_buf, n_tri);
        let tri = &mut tri_buf[..n_tri];
        simd::pack_triplets(seg, tri, simd_level);
        let local = if threads > 1 && n_tri >= 131_072 {
            mask_triplets_parallel(tri, params, threads)
        } else {
            let mut v = Vec::new();
            sdust_range_with_scratch(tri, 0, n_tri, params, p_list, p_scratch, &mut v);
            merge_intervals(&mut v, params.linker as u32);
            v
        };
        let off = seg_start as u32;
        for (a, b) in local {
            result.push((a + off, b + off));
        }
    }
    result
}

#[inline]
fn deterministic_n_base(idx: u64) -> u8 {
    // High-entropy splitmix64 hash for short-run N ambiguities (<= window)
    let mut z = idx.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z & 3) as u8
}

/// Parallel overlapped SDUST across a single large triplet array.
/// Every chunk `[c_start, c_end)` runs exact SDUST over `[c_start - W_tri, c_end + W_tri)`
/// and emits ONLY perfect intervals whose `start` lies in `[c_start, c_end)`.
/// Merging all chunk intervals with `-linker` is mathematically 100% identical to sequential SDUST.
pub fn mask_triplets_parallel(
    tri: &[u8],
    params: DustParams,
    threads: usize,
) -> Vec<(u32, u32)> {
    let n_tri = tri.len();
    let n_chunks = threads.min((n_tri / 32_768).max(1));
    if n_chunks <= 1 {
        let mut raw = Vec::new();
        sdust_range(tri, 0, n_tri, params, &mut raw);
        merge_intervals(&mut raw, params.linker as u32);
        return raw;
    }

    let chunk_size = n_tri.div_ceil(n_chunks);
    let mut per_chunk: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_chunks];

    std::thread::scope(|s| {
        for (cid, slot) in per_chunk.iter_mut().enumerate() {
            let c_start = cid * chunk_size;
            let c_end = (c_start + chunk_size).min(n_tri);
            if c_start >= c_end {
                continue;
            }
            s.spawn(move || {
                sdust_range(tri, c_start, c_end, params, slot);
            });
        }
    });

    let total_est: usize = per_chunk.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total_est);
    for v in per_chunk {
        all.extend_from_slice(&v);
    }
    merge_intervals(&mut all, params.linker as u32);
    all
}

/// Exact Morgulis et al. (2006) SDUST Algorithm 1 over triplet stream `tri`,
/// emitting raw (unmerged) base intervals `(start, finish + 2)` for every saved
/// perfect interval whose `start` is in `[emit_start, emit_end)`.
pub fn sdust_range(
    tri: &[u8],
    emit_start: usize,
    emit_end: usize,
    params: DustParams,
    out: &mut Vec<(u32, u32)>,
) {
    let cap = params.window.saturating_sub(2).min(128);
    let mut p_list: Vec<Perfect> = Vec::with_capacity(cap);
    let mut p_scratch: Vec<Perfect> = Vec::with_capacity(cap);
    sdust_range_with_scratch(tri, emit_start, emit_end, params, &mut p_list, &mut p_scratch, out);
}

fn sdust_range_with_scratch(
    tri: &[u8],
    emit_start: usize,
    emit_end: usize,
    params: DustParams,
    p_list: &mut Vec<Perfect>,
    p_scratch: &mut Vec<Perfect>,
    out: &mut Vec<(u32, u32)>,
) {
    let n_tri = tri.len();
    if emit_start >= emit_end || n_tri < 2 || params.window < 3 {
        return;
    }
    let w_tri = params.window - 2; // max triplets in window (62 for window=64)
    let level = params.level as u32;
    let r_min = params.r_min();

    // Context margins needed so `P` for every `start in [emit_start, emit_end)` is exact:
    let run_start = emit_start.saturating_sub(w_tri);
    let run_end = (emit_end + w_tri).min(n_tri);

    // Fast path for standard windows (w_tri <= 255, e.g. default window=64):
    // `[u8; 64]` fits in a single 64-byte cache line (2x smaller copy in find_perfect)
    // and avoids bounds checks on 6-bit triplet indices.
    if w_tri <= 255 {
        let mut c_w = [0u8; 64];
        let mut c_v = [0u8; 64];
        let mut r_w: u32 = 0;
        let mut r_v: u32 = 0;
        let mut w_start: usize = run_start;
        let mut l_pos: usize = run_start;

        p_list.clear();
        p_scratch.clear();

        let save_at = |target_start: u32, p_list: &mut Vec<Perfect>, out: &mut Vec<(u32, u32)>| {
            if let Some(last) = p_list.last() {
                if last.start == target_start {
                    let mut max_fin = last.finish;
                    p_list.pop();
                    while let Some(back) = p_list.last() {
                        if back.start == target_start {
                            if back.finish > max_fin {
                                max_fin = back.finish;
                            }
                            p_list.pop();
                        } else {
                            break;
                        }
                    }
                    let s_usize = target_start as usize;
                    if s_usize >= emit_start && s_usize < emit_end {
                        out.push((target_start, max_fin + 2));
                    }
                }
            }
        };

        for t in run_start..run_end {
            if t - w_start >= w_tri {
                if !p_list.is_empty() {
                    save_at(w_start as u32, p_list, out);
                }
                let old_tri = (unsafe { *tri.get_unchecked(w_start) } & 63) as usize;
                let cw = unsafe { *c_w.get_unchecked(old_tri) } - 1;
                unsafe { *c_w.get_unchecked_mut(old_tri) = cw };
                r_w -= cw as u32;
                if l_pos == w_start {
                    let cv = unsafe { *c_v.get_unchecked(old_tri) } - 1;
                    unsafe { *c_v.get_unchecked_mut(old_tri) = cv };
                    r_v -= cv as u32;
                    l_pos += 1;
                }
                w_start += 1;
            }

            let cur = (unsafe { *tri.get_unchecked(t) } & 63) as usize;
            let prev_cw = unsafe { *c_w.get_unchecked(cur) };
            r_w += prev_cw as u32;
            unsafe { *c_w.get_unchecked_mut(cur) = prev_cw + 1 };

            let prev_cv = unsafe { *c_v.get_unchecked(cur) };
            r_v += prev_cv as u32;
            unsafe { *c_v.get_unchecked_mut(cur) = prev_cv + 1 };

            while r_v >= r_min && l_pos <= t {
                let rem = (unsafe { *tri.get_unchecked(l_pos) } & 63) as usize;
                let cv = unsafe { *c_v.get_unchecked(rem) } - 1;
                unsafe { *c_v.get_unchecked_mut(rem) = cv };
                r_v -= cv as u32;
                l_pos += 1;
            }

            if prev_cw == 0 || l_pos <= w_start {
                continue;
            }
            let min_l = (t - (l_pos - 1)) as u32;
            if 10u32 * r_w <= level * min_l {
                continue;
            }

            let mut cc = c_v;
            let mut r = r_v;

            let mut p_idx = 0usize;
            let p_len = p_list.len();
            let mut max_r: u32 = level;
            let mut max_l: u32 = 10;

            while p_idx < p_len && (p_list[p_idx].start as usize) >= l_pos {
                let p = p_list[p_idx];
                if (p.r as u64) * (max_l as u64) > (max_r as u64) * (p.l as u64) {
                    max_r = p.r;
                    max_l = p.l;
                }
                p_idx += 1;
            }

            p_scratch.clear();
            let mut prev_emit_idx = 0usize;
            let mut inserted_any = false;

            let mut j = l_pos;
            while j > w_start {
                j -= 1;
                let tj = (unsafe { *tri.get_unchecked(j) } & 63) as usize;
                let c = unsafe { *cc.get_unchecked(tj) };
                r += c as u32;
                unsafe { *cc.get_unchecked_mut(tj) = c + 1 };

                while p_idx < p_len && (p_list[p_idx].start as usize) >= j {
                    let p = p_list[p_idx];
                    if (p.r as u64) * (max_l as u64) > (max_r as u64) * (p.l as u64) {
                        max_r = p.r;
                        max_l = p.l;
                    }
                    p_idx += 1;
                }

                let l = (t - j) as u32;
                let lhs = (r as u64) * (max_l as u64);
                let rhs = (max_r as u64) * (l as u64);
                let is_perfect = if max_l == 10 && max_r == level {
                    lhs > rhs
                } else {
                    lhs >= rhs
                };
                if is_perfect {
                    max_r = r;
                    max_l = l;
                    let mut copy_end = p_idx;
                    while copy_end > prev_emit_idx && p_list[copy_end - 1].start == j as u32 {
                        copy_end -= 1;
                    }
                    p_scratch.extend_from_slice(&p_list[prev_emit_idx..copy_end]);
                    p_scratch.push(Perfect {
                        start: j as u32,
                        finish: t as u32,
                        r,
                        l,
                    });
                    prev_emit_idx = p_idx;
                    inserted_any = true;
                }
            }

            if inserted_any {
                p_scratch.extend_from_slice(&p_list[prev_emit_idx..]);
                std::mem::swap(p_list, p_scratch);
            }
        }

        while !p_list.is_empty() {
            let s = p_list.last().unwrap().start;
            save_at(s, p_list, out);
        }
        return;
    }

    let mut c_w = [0u16; 64];
    let mut c_v = [0u16; 64];
    let mut r_w: u32 = 0;
    let mut r_v: u32 = 0;
    let mut w_start: usize = run_start;
    let mut l_pos: usize = run_start;

    p_list.clear();
    p_scratch.clear();

    let save_at = |target_start: u32, p_list: &mut Vec<Perfect>, out: &mut Vec<(u32, u32)>| {
        // Since `p_list` is sorted by `start` descending, entries with `start == target_start`
        // (the smallest possible `start` in the window) sit at the BACK of `p_list`.
        if let Some(last) = p_list.last() {
            if last.start == target_start {
                let mut max_fin = last.finish;
                p_list.pop();
                while let Some(back) = p_list.last() {
                    if back.start == target_start {
                        if back.finish > max_fin {
                            max_fin = back.finish;
                        }
                        p_list.pop();
                    } else {
                        break;
                    }
                }
                let s_usize = target_start as usize;
                if s_usize >= emit_start && s_usize < emit_end {
                    out.push((target_start, max_fin + 2));
                }
            }
        }
    };

    for t in run_start..run_end {
        // 1. Shift window left boundary if window already holds `w_tri` triplets.
        if t - w_start >= w_tri {
            if !p_list.is_empty() {
                save_at(w_start as u32, p_list, out);
            }
            let old_tri = tri[w_start] as usize;
            let cw = c_w[old_tri] - 1;
            c_w[old_tri] = cw;
            r_w -= cw as u32;
            if l_pos == w_start {
                let cv = c_v[old_tri] - 1;
                c_v[old_tri] = cv;
                r_v -= cv as u32;
                l_pos += 1;
            }
            w_start += 1;
        }

        // 2. Add new triplet `cur = tri[t]` to W and V.
        let cur = tri[t] as usize;
        let prev_cw = c_w[cur];
        r_w += prev_cw as u32;
        c_w[cur] = prev_cw + 1;

        let prev_cv = c_v[cur];
        r_v += prev_cv as u32;
        c_v[cur] = prev_cv + 1;

        // Maintain invariant: `r_v < r_min` (so no suffix starting at j >= l_pos can score > level).
        while r_v >= r_min && l_pos <= t {
            let rem = tri[l_pos] as usize;
            let cv = c_v[rem] - 1;
            c_v[rem] = cv;
            r_v -= cv as u32;
            l_pos += 1;
        }

        // 3. Exact O(1) early-exit pruning:
        //    - If `prev_cw == 0`, no suffix's `r` increased while every length increased -> skip.
        //    - If `l_pos == w_start`, then `r_w == r_v < r_min` -> no suffix can score > level.
        //    - If `10 * r_w <= level * (t - l_pos + 1)`, no `j < l_pos` can score > level.
        if prev_cw == 0 || l_pos <= w_start {
            continue;
        }
        let min_l = (t - (l_pos - 1)) as u32;
        if 10u32 * r_w <= level * min_l {
            continue;
        }

        // 4. Exact `find_perfect(t)` scanning `j` from `l_pos - 1` down to `w_start`.
        let mut cc = c_v;
        let mut r = r_v;

        // Walk `p_list` (sorted by `start` descending) in sync with `j`.
        let mut p_idx = 0usize;
        let p_len = p_list.len();
        // Best sub-interval score seen so far, initialized to threshold `level / 10`.
        let mut max_r: u32 = level;
        let mut max_l: u32 = 10;

        // First advance `p_idx` past any existing perfect intervals with `p.start >= l_pos`
        // (they are strictly contained inside every suffix `[j ..= t]` for `j < l_pos`!).
        while p_idx < p_len && (p_list[p_idx].start as usize) >= l_pos {
            let p = p_list[p_idx];
            if (p.r as u64) * (max_l as u64) > (max_r as u64) * (p.l as u64) {
                max_r = p.r;
                max_l = p.l;
            }
            p_idx += 1;
        }

        p_scratch.clear();
        let mut prev_emit_idx = 0usize;
        let mut inserted_any = false;

        let mut j = l_pos;
        while j > w_start {
            j -= 1;
            let tj = tri[j] as usize;
            let c = cc[tj];
            r += c as u32;
            cc[tj] = c + 1;

            // Advance through any existing perfect intervals with `p.start >= j`
            while p_idx < p_len && (p_list[p_idx].start as usize) >= j {
                let p = p_list[p_idx];
                if (p.r as u64) * (max_l as u64) > (max_r as u64) * (p.l as u64) {
                    max_r = p.r;
                    max_l = p.l;
                }
                p_idx += 1;
            }

            let l = (t - j) as u32;
            // Strict `>` over max proper sub-interval score (and over threshold `level / 10`):
            // Notice: if `max_r/max_l` is from a proper subinterval of `[j..=t]`,
            // Morgulis Algorithm 1 requires `score(j, t) >= max_score` when `max_score` is from
            // a subinterval, wait: strictly `> T` AND `>=` any proper subinterval (no proper
            // subinterval has STRICTLY higher score!).
            // Let's check: when `max_r == level && max_l == 10` (threshold), require strict `>`!
            // When `max_r/max_l > level/10` (an actual subinterval), require `>=`!
            let lhs = (r as u64) * (max_l as u64);
            let rhs = (max_r as u64) * (l as u64);
            let is_perfect = if max_l == 10 && max_r == level {
                lhs > rhs
            } else {
                lhs >= rhs
            };
            if is_perfect {
                max_r = r;
                max_l = l;
                // Replace any dominated older entry with identical `start == j` (guarantees |P| <= w_tri).
                let mut copy_end = p_idx;
                while copy_end > prev_emit_idx && p_list[copy_end - 1].start == j as u32 {
                    copy_end -= 1;
                }
                p_scratch.extend_from_slice(&p_list[prev_emit_idx..copy_end]);
                p_scratch.push(Perfect {
                    start: j as u32,
                    finish: t as u32,
                    r,
                    l,
                });
                prev_emit_idx = p_idx;
                inserted_any = true;
            }
        }

        if inserted_any {
            p_scratch.extend_from_slice(&p_list[prev_emit_idx..]);
            std::mem::swap(p_list, p_scratch);
        }
    }

    // 5. Flush all remaining perfect intervals in `p_list` from smallest `start` upward.
    while !p_list.is_empty() {
        let s = p_list.last().unwrap().start;
        save_at(s, p_list, out);
    }
}

/// Merge sorted/emitted 0-based inclusive intervals whenever `next.0 <= cur.1 + linker`.
pub fn merge_intervals(intervals: &mut Vec<(u32, u32)>, linker: u32) {
    if intervals.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    let mut cur = intervals[0];
    for i in 1..intervals.len() {
        let nxt = intervals[i];
        if nxt.0 <= cur.1.saturating_add(linker) {
            if nxt.1 > cur.1 {
                cur.1 = nxt.1;
            }
        } else {
            intervals[write] = cur;
            write += 1;
            cur = nxt;
        }
    }
    intervals[write] = cur;
    intervals.truncate(write + 1);
}

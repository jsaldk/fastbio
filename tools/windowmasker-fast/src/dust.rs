//! Clean-room Morgulis et al. (2006) Symmetric DUST (SDUST) low-complexity masker
//! for optional `-dust true` / `-dust_level <N>` union masking in `windowmasker-fast`.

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
    l: u32,
}

pub fn mask_dna_sequence(
    seq: &[u8],
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Vec<(u32, u32)> {
    let len = seq.len();
    if len < 3 {
        return Vec::new();
    }
    let mut dna = vec![0u8; len];
    let has_n = simd::encode_dna_dust(seq, &mut dna, simd_level);
    if has_n {
        return mask_dna_with_ns(&mut dna, params, simd_level, threads);
    }
    let n_tri = len - 2;
    let mut tri = vec![0u8; n_tri];
    simd::pack_triplets(&dna, &mut tri, simd_level);
    if threads > 1 && n_tri >= 131_072 {
        mask_triplets_parallel(&tri, params, threads)
    } else {
        let mut raw = Vec::new();
        sdust_range(&tri, 0, n_tri, params, &mut raw);
        merge_intervals(&mut raw, params.linker as u32);
        raw
    }
}

fn mask_dna_with_ns(
    dna: &mut [u8],
    params: DustParams,
    simd_level: SimdLevel,
    threads: usize,
) -> Vec<(u32, u32)> {
    let len = dna.len();
    let w = params.window;
    let mut hard_gaps: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    let mut n_ordinal = 0u64;
    while i < len {
        if dna[i] == 4 {
            let start = i;
            while i < len && dna[i] == 4 {
                i += 1;
            }
            if i - start > w {
                hard_gaps.push((start, i));
            } else {
                for b in &mut dna[start..i] {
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
        let mut tri = vec![0u8; n_tri];
        simd::pack_triplets(dna, &mut tri, simd_level);
        if threads > 1 && n_tri >= 131_072 {
            return mask_triplets_parallel(&tri, params, threads);
        }
        let mut out = Vec::new();
        sdust_range(&tri, 0, n_tri, params, &mut out);
        merge_intervals(&mut out, params.linker as u32);
        return out;
    }

    // WindowMasker `-dust true` does not mask long `N` assembly gaps as low-complexity;
    // process clean flanking segments in parallel without emitting `N` gap spans.
    let mut result: Vec<(u32, u32)> = Vec::new();
    let mut seg_start = 0usize;
    for &(gs, ge) in &hard_gaps {
        if gs > seg_start && gs - seg_start >= 3 {
            let seg = &dna[seg_start..gs];
            let mut tri = vec![0u8; seg.len() - 2];
            simd::pack_triplets(seg, &mut tri, simd_level);
            let local = if threads > 1 && tri.len() >= 131_072 {
                mask_triplets_parallel(&tri, params, threads)
            } else {
                let mut l = Vec::new();
                sdust_range(&tri, 0, tri.len(), params, &mut l);
                merge_intervals(&mut l, params.linker as u32);
                l
            };
            let off = seg_start as u32;
            for (a, b) in local {
                result.push((a + off, b + off));
            }
        }
        seg_start = ge;
    }
    if len > seg_start && len - seg_start >= 3 {
        let seg = &dna[seg_start..len];
        let mut tri = vec![0u8; seg.len() - 2];
        simd::pack_triplets(seg, &mut tri, simd_level);
        let local = if threads > 1 && tri.len() >= 131_072 {
            mask_triplets_parallel(&tri, params, threads)
        } else {
            let mut l = Vec::new();
            sdust_range(&tri, 0, tri.len(), params, &mut l);
            merge_intervals(&mut l, params.linker as u32);
            l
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
    let mut z = idx.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z & 3) as u8
}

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
    let chunk_size = (n_tri + n_chunks - 1) / n_chunks;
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

pub fn sdust_range(
    tri: &[u8],
    emit_start: usize,
    emit_end: usize,
    params: DustParams,
    out: &mut Vec<(u32, u32)>,
) {
    let n_tri = tri.len();
    if emit_start >= emit_end || n_tri < 2 || params.window < 3 {
        return;
    }
    let w_tri = params.window - 2;
    let level = params.level as u32;
    let r_min = params.r_min();

    let run_start = emit_start.saturating_sub(w_tri);
    let run_end = (emit_end + w_tri).min(n_tri);

    let mut c_w = [0u16; 64];
    let mut c_v = [0u16; 64];
    let mut r_w: u32 = 0;
    let mut r_v: u32 = 0;
    let mut w_start: usize = run_start;
    let mut l_pos: usize = run_start;

    let mut p_list: Vec<Perfect> = Vec::with_capacity(w_tri.min(128));
    let mut p_scratch: Vec<Perfect> = Vec::with_capacity(w_tri.min(128));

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
            save_at(w_start as u32, &mut p_list, out);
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

        let cur = tri[t] as usize;
        let prev_cw = c_w[cur];
        r_w += prev_cw as u32;
        c_w[cur] = prev_cw + 1;

        let prev_cv = c_v[cur];
        r_v += prev_cv as u32;
        c_v[cur] = prev_cv + 1;

        while r_v >= r_min && l_pos <= t {
            let rem = tri[l_pos] as usize;
            let cv = c_v[rem] - 1;
            c_v[rem] = cv;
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
            let tj = tri[j] as usize;
            let c = cc[tj];
            r += c as u32;
            cc[tj] = c + 1;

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
            std::mem::swap(&mut p_list, &mut p_scratch);
        }
    }

    while !p_list.is_empty() {
        let target = p_list.last().unwrap().start;
        save_at(target, &mut p_list, out);
    }
}

pub fn merge_intervals(ivs: &mut Vec<(u32, u32)>, linker: u32) {
    if ivs.len() <= 1 {
        return;
    }
    ivs.sort_unstable();
    let mut write = 0usize;
    for read in 1..ivs.len() {
        let (a, b) = ivs[read];
        let (_, cur_end) = ivs[write];
        if a <= cur_end.saturating_add(linker) {
            if b > cur_end {
                ivs[write].1 = b;
            }
        } else {
            write += 1;
            ivs[write] = (a, b);
        }
    }
    ivs.truncate(write + 1);
}

/// Union-merge WindowMasker intervals with SDUST intervals (merging overlapping and adjacent
/// intervals with `a <= prev_b + 1`, matching NCBI BLAST+ `windowmasker -dust true`).
pub fn union_merge_intervals(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    if b.is_empty() {
        return a.to_vec();
    }
    if a.is_empty() {
        return b.to_vec();
    }
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() || j < b.len() {
        let next = if i < a.len() && (j >= b.len() || a[i] <= b[j]) {
            let v = a[i];
            i += 1;
            v
        } else {
            let v = b[j];
            j += 1;
            v
        };
        if let Some(last) = out.last_mut() {
            if next.0 <= last.1.saturating_add(1) {
                if next.1 > last.1 {
                    last.1 = next.1;
                }
                continue;
            }
        }
        out.push(next);
    }
    out
}

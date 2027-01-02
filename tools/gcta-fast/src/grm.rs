use crate::cuda::CudaBackend;
use crate::linalg::SpinBarrier;
use crate::plink::{bed_row_dosage_stats, read_fam, FamEntry, PlinkData};
use crate::simd::syrk_block_f64;
use std::fs::File;
use std::io::{BufWriter, Read, Write};

pub struct GrmData {
    pub ids: Vec<(String, String)>,
    pub n: usize,
    /// Lower-triangular packed row-major matrix of length n*(n+1)/2 (i >= j)
    pub grm: Vec<f64>,
    /// Pairwise non-missing SNP counts (length n*(n+1)/2)
    pub counts: Vec<f32>,
}

#[inline]
pub fn tri_idx(i: usize, j: usize) -> usize {
    debug_assert!(i >= j);
    i * (i + 1) / 2 + j
}

/// Filter SNPs by autosome and MAF threshold, returning `(snp_idx, mean_2p, inv_std)`.
#[allow(dead_code)]
pub fn select_snps(
    plink: &PlinkData,
    autosome_only: bool,
    maf_min: f64,
) -> Vec<(usize, f64, f64)> {
    select_snps_par(plink, autosome_only, maf_min, 1)
}

#[inline]
fn select_snps_range(
    plink: &PlinkData,
    autosome_only: bool,
    maf_min: f64,
    m0: usize,
    m1: usize,
) -> Vec<(usize, f64, f64)> {
    let n = plink.fam.len();
    let bps = plink.bed_bytes_per_snp;
    let mut selected = Vec::with_capacity(m1 - m0);

    for m in m0..m1 {
        let bim = &plink.bim[m];
        if autosome_only && !bim.is_autosome {
            continue;
        }
        let row = &plink.bed_data[m * bps..(m + 1) * bps];
        let (sum, cnt) = bed_row_dosage_stats(row, n);
        if cnt == 0 {
            continue;
        }
        let mean_2p = (sum as f64) / (cnt as f64);
        let p = 0.5 * mean_2p;
        let maf = p.min(1.0 - p);
        if maf < maf_min {
            continue;
        }
        let var = 2.0 * p * (1.0 - p);
        if var <= 0.0 || !var.is_finite() {
            continue;
        }
        selected.push((m, mean_2p, 1.0 / var.sqrt()));
    }
    selected
}

/// Parallel LUT-accelerated SNP filtering (exact same SNP order and IEEE-754 stats as `select_snps`).
pub fn select_snps_par(
    plink: &PlinkData,
    autosome_only: bool,
    maf_min: f64,
    n_threads: usize,
) -> Vec<(usize, f64, f64)> {
    let m_total = plink.bim.len();
    let threads = n_threads.max(1).min(m_total.max(1));
    if threads <= 1 || m_total < 2048 {
        return select_snps_range(plink, autosome_only, maf_min, 0, m_total);
    }

    let chunk = (m_total + threads - 1) / threads;
    let mut parts: Vec<Vec<(usize, f64, f64)>> = Vec::with_capacity(threads);
    std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let m0 = t * chunk;
            if m0 >= m_total {
                break;
            }
            let m1 = (m0 + chunk).min(m_total);
            handles.push(sc.spawn(move || {
                select_snps_range(plink, autosome_only, maf_min, m0, m1)
            }));
        }
        for h in handles {
            parts.push(h.join().unwrap());
        }
    });
    let total_sel: usize = parts.iter().map(|v| v.len()).sum();
    let mut selected = Vec::with_capacity(total_sel);
    for mut p in parts {
        selected.append(&mut p);
    }
    selected
}

fn build_lower_tri_ranges(n: usize, threads: usize) -> Vec<(usize, usize)> {
    let total_work = n * (n + 1) / 2;
    let mut ranges = Vec::with_capacity(threads);
    let mut cur = 0usize;
    for t in 0..threads {
        let target = total_work * (t + 1) / threads;
        let mut end = cur;
        while end < n && (end * (end + 1) / 2) < target {
            end += 1;
        }
        if t == threads - 1 {
            end = n;
        }
        if end > cur {
            ranges.push((cur, end));
            cur = end;
        }
    }
    ranges
}

/// Pre-identify which selected SNPs contain at least one missing genotype using the
/// 4-individuals/byte BED LUT. Returns `(miss_slot, n_miss_snps)` where `miss_slot[k]`
/// is `0..n_miss_snps` if SNP `selected[k]` has missing calls, or `u32::MAX` otherwise.
fn build_missing_snp_slots(
    plink: &PlinkData,
    selected: &[(usize, f64, f64)],
    n_threads: usize,
) -> (Vec<u32>, usize) {
    let n = plink.fam.len() as u64;
    let bps = plink.bed_bytes_per_snp;
    let m_used = selected.len();
    let mut has_miss = vec![0u8; m_used];
    let threads = n_threads.max(1).min(m_used.max(1));

    if threads <= 1 || m_used < 2048 {
        for (k, &(m, _, _)) in selected.iter().enumerate() {
            let row = &plink.bed_data[m * bps..(m + 1) * bps];
            let (_, cnt) = bed_row_dosage_stats(row, n as usize);
            if cnt < n {
                has_miss[k] = 1;
            }
        }
    } else {
        let chunk = (m_used + threads - 1) / threads;
        let bed = &plink.bed_data;
        std::thread::scope(|sc| {
            let mut rest = has_miss.as_mut_slice();
            let mut offset = 0usize;
            while !rest.is_empty() {
                let take = chunk.min(rest.len());
                let (head, tail) = rest.split_at_mut(take);
                let sel_slice = &selected[offset..offset + take];
                sc.spawn(move || {
                    for (dst, &(m, _, _)) in head.iter_mut().zip(sel_slice.iter()) {
                        let row = &bed[m * bps..(m + 1) * bps];
                        let (_, cnt) = bed_row_dosage_stats(row, n as usize);
                        if cnt < n {
                            *dst = 1;
                        }
                    }
                });
                offset += take;
                rest = tail;
            }
        });
    }

    let mut miss_slot = vec![u32::MAX; m_used];
    let mut n_miss_snps = 0usize;
    for (k, &flag) in has_miss.iter().enumerate() {
        if flag != 0 {
            miss_slot[k] = n_miss_snps as u32;
            n_miss_snps += 1;
        }
    }
    (miss_slot, n_miss_snps)
}

/// Decode a chunk of up to `BK = 256` SNPs for individuals `i0..i1` (`i0 % 4 == 0`) directly into
/// contiguous `w_chunk` rows (plus `diag_adj` and per-individual missing bitsets `indiv_miss`).
/// Processing 4 individuals per BED byte eliminates stride-2KB writes and avoids missingness transpose.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn decode_w_chunk_range(
    bed_data: &[u8],
    bps: usize,
    selected: &[(usize, f64, f64)],
    miss_slot: &[u32],
    offset: usize,
    count: usize,
    k_padded: usize,
    i0: usize,
    i1: usize,
    grm_v1_diag: bool,
    w_indiv: usize,
    w_ptr: *mut f64,
    diag_ptr: *mut f64,
    im_ptr: *mut u64,
) {
    debug_assert_eq!(i0 & 3, 0);
    const BK: usize = 256;
    let mut w_lut = [[0.0f64; 4]; BK];
    let mut d_lut = [[0.0f64; 4]; BK];
    let mut row_off = [0usize; BK];
    let mut ms_word = [0usize; BK];
    let mut ms_mask = [0u64; BK];

    for lk in 0..count {
        let (m, mean_2p, inv_std) = selected[offset + lk];
        row_off[lk] = m * bps;
        w_lut[lk] = [
            (2.0 - mean_2p) * inv_std,
            0.0,
            (1.0 - mean_2p) * inv_std,
            (0.0 - mean_2p) * inv_std,
        ];
        if !grm_v1_diag {
            let p = 0.5 * mean_2p;
            let var = 2.0 * p * (1.0 - p);
            let a = 2.0 * p - 1.0;
            let b = 2.0 * p * p;
            d_lut[lk] = [
                (a * 2.0 - b) / var,
                0.0,
                (a * 1.0 - b) / var,
                (a * 0.0 - b) / var,
            ];
        }
        let ms = miss_slot[offset + lk];
        if ms != u32::MAX {
            ms_word[lk] = (ms as usize) >> 6;
            ms_mask[lk] = 1u64 << (ms & 63);
        }
    }

    let track_miss = w_indiv > 0;
    let mut i = i0;
    while i + 4 <= i1 {
        let byte_idx = i >> 2;
        let r0 = std::slice::from_raw_parts_mut(w_ptr.add(i * k_padded), k_padded);
        let r1 = std::slice::from_raw_parts_mut(w_ptr.add((i + 1) * k_padded), k_padded);
        let r2 = std::slice::from_raw_parts_mut(w_ptr.add((i + 2) * k_padded), k_padded);
        let r3 = std::slice::from_raw_parts_mut(w_ptr.add((i + 3) * k_padded), k_padded);
        r0[count..k_padded].fill(0.0);
        r1[count..k_padded].fill(0.0);
        r2[count..k_padded].fill(0.0);
        r3[count..k_padded].fill(0.0);

        let mut da0 = if !grm_v1_diag { *diag_ptr.add(i) } else { 0.0 };
        let mut da1 = if !grm_v1_diag { *diag_ptr.add(i + 1) } else { 0.0 };
        let mut da2 = if !grm_v1_diag { *diag_ptr.add(i + 2) } else { 0.0 };
        let mut da3 = if !grm_v1_diag { *diag_ptr.add(i + 3) } else { 0.0 };

        for lk in 0..count {
            let byte = *bed_data.get_unchecked(row_off[lk] + byte_idx);
            let c0 = (byte & 3) as usize;
            let c1 = ((byte >> 2) & 3) as usize;
            let c2 = ((byte >> 4) & 3) as usize;
            let c3 = ((byte >> 6) & 3) as usize;
            let wl = &w_lut[lk];
            *r0.get_unchecked_mut(lk) = *wl.get_unchecked(c0);
            *r1.get_unchecked_mut(lk) = *wl.get_unchecked(c1);
            *r2.get_unchecked_mut(lk) = *wl.get_unchecked(c2);
            *r3.get_unchecked_mut(lk) = *wl.get_unchecked(c3);

            if track_miss && (c0 == 1 || c1 == 1 || c2 == 1 || c3 == 1) {
                let widx = ms_word[lk];
                let mask = ms_mask[lk];
                if c0 == 1 {
                    *im_ptr.add(i * w_indiv + widx) |= mask;
                }
                if c1 == 1 {
                    *im_ptr.add((i + 1) * w_indiv + widx) |= mask;
                }
                if c2 == 1 {
                    *im_ptr.add((i + 2) * w_indiv + widx) |= mask;
                }
                if c3 == 1 {
                    *im_ptr.add((i + 3) * w_indiv + widx) |= mask;
                }
            }

            if !grm_v1_diag {
                let dl = &d_lut[lk];
                if c0 != 1 {
                    da0 += *dl.get_unchecked(c0);
                }
                if c1 != 1 {
                    da1 += *dl.get_unchecked(c1);
                }
                if c2 != 1 {
                    da2 += *dl.get_unchecked(c2);
                }
                if c3 != 1 {
                    da3 += *dl.get_unchecked(c3);
                }
            }
        }

        if !grm_v1_diag {
            *diag_ptr.add(i) = da0;
            *diag_ptr.add(i + 1) = da1;
            *diag_ptr.add(i + 2) = da2;
            *diag_ptr.add(i + 3) = da3;
        }
        i += 4;
    }

    while i < i1 {
        let byte_idx = i >> 2;
        let shift = (i & 3) * 2;
        let ri = std::slice::from_raw_parts_mut(w_ptr.add(i * k_padded), k_padded);
        ri[count..k_padded].fill(0.0);
        let mut da = if !grm_v1_diag { *diag_ptr.add(i) } else { 0.0 };
        for lk in 0..count {
            let byte = *bed_data.get_unchecked(row_off[lk] + byte_idx);
            let c = ((byte >> shift) & 3) as usize;
            *ri.get_unchecked_mut(lk) = *w_lut[lk].get_unchecked(c);
            if c == 1 {
                if track_miss {
                    *im_ptr.add(i * w_indiv + ms_word[lk]) |= ms_mask[lk];
                }
            } else if !grm_v1_diag {
                da += *d_lut[lk].get_unchecked(c);
            }
        }
        if !grm_v1_diag {
            *diag_ptr.add(i) = da;
        }
        i += 1;
    }
}

/// Compute exact Yang 2010 GRM (v2 diagonal adjustment matching GCTA 1.93.2 beta).
/// Uses fixed chunking (BK = 256, padded to multiple of 8) and 8-lane IEEE-754 dot products
/// so scalar / AVX2 / AVX-512, 1t / Nt, and FP64 CUDA are bit-exact with each other.
pub fn compute_grm(
    plink: &PlinkData,
    selected: &[(usize, f64, f64)],
    n_threads: usize,
    simd_level: i32,
    cuda: Option<&CudaBackend>,
    grm_v1_diag: bool,
) -> Result<GrmData, String> {
    let n = plink.fam.len();
    let m_used = selected.len();
    let n_tri = n * (n + 1) / 2;
    let bps = plink.bed_bytes_per_snp;

    if n == 0 || m_used == 0 {
        return Err("no valid samples or SNPs available for GRM computation".to_string());
    }

    let mut c_full = vec![0.0f64; n * n];
    let mut diag_adj = vec![0.0f64; n];

    // Pre-identify missing SNPs so workers write directly into per-individual bitsets
    // with zero per-SNP Vec<u64> allocations and zero transpose phase.
    let (miss_slot, n_miss_snps) = build_missing_snp_slots(plink, selected, n_threads);
    let n_complete_snps = (m_used - n_miss_snps) as u64;
    let w_indiv = if n_miss_snps > 0 {
        (n_miss_snps + 63) / 64
    } else {
        0
    };
    let mut indiv_miss = vec![0u64; n * w_indiv];

    // Process SNPs in chunks of BK = 256 (multiple of 8)
    const BK: usize = 256;
    const BM: usize = 64;
    let mut w_chunk = vec![0.0f64; n * BK];

    let mut grm = vec![0.0f64; n_tri];
    let mut counts = vec![0.0f32; n_tri];

    let m_used_u64 = m_used as u64;

    if let Some(cu) = cuda {
        let use_cuda_streaming = cu.has_streaming_syrk();
        if use_cuda_streaming {
            cu.syrk_init_acc(n)?;
        }

        let mut offset = 0usize;
        while offset < m_used {
            let count = (m_used - offset).min(BK);
            let k_padded = (count + 7) & !7;
            unsafe {
                decode_w_chunk_range(
                    &plink.bed_data,
                    bps,
                    selected,
                    &miss_slot,
                    offset,
                    count,
                    k_padded,
                    0,
                    n,
                    grm_v1_diag,
                    w_indiv,
                    w_chunk.as_mut_ptr(),
                    diag_adj.as_mut_ptr(),
                    indiv_miss.as_mut_ptr(),
                );
            }
            if use_cuda_streaming {
                cu.syrk_push_chunk(&w_chunk[..n * k_padded], n, k_padded)?;
            } else {
                cu.syrk_accum(&w_chunk[..n * k_padded], n, k_padded, &mut c_full)?;
            }
            offset += count;
        }
        if use_cuda_streaming {
            cu.syrk_finalize(&mut c_full, n)?;
        }

        if !grm_v1_diag {
            for i in 0..n {
                c_full[i * n + i] += diag_adj[i];
            }
        }
        if n_miss_snps == 0 {
            let m_f = m_used as f64;
            let m_f32 = m_used as f32;
            for i in 0..n {
                let base = i * (i + 1) / 2;
                let ci = &c_full[i * n..i * n + i + 1];
                for j in 0..=i {
                    grm[base + j] = ci[j] / m_f;
                    counts[base + j] = m_f32;
                }
            }
        } else {
            fill_grm_with_counts(
                0,
                n,
                n,
                w_indiv,
                m_used_u64,
                n_complete_snps,
                &indiv_miss,
                &c_full,
                &mut grm,
                &mut counts,
            );
        }
    } else if n_threads <= 1 || n < 16 {
        let mut offset = 0usize;
        while offset < m_used {
            let count = (m_used - offset).min(BK);
            let k_padded = (count + 7) & !7;
            unsafe {
                decode_w_chunk_range(
                    &plink.bed_data,
                    bps,
                    selected,
                    &miss_slot,
                    offset,
                    count,
                    k_padded,
                    0,
                    n,
                    grm_v1_diag,
                    w_indiv,
                    w_chunk.as_mut_ptr(),
                    diag_adj.as_mut_ptr(),
                    indiv_miss.as_mut_ptr(),
                );
            }
            // 2D L2-cache-tiled SYRK even at 1 thread (keeps W[i0..i1] and W[j0..j1] in L2)
            let mut i0 = 0usize;
            while i0 < n {
                let i1 = (i0 + BM).min(n);
                let mut j0 = 0usize;
                while j0 < i1 {
                    let j1 = (j0 + BM).min(i1);
                    syrk_block_f64(
                        &w_chunk[..n * k_padded],
                        k_padded,
                        k_padded,
                        i0,
                        i1,
                        j0,
                        j1,
                        &mut c_full,
                        n,
                        simd_level,
                    );
                    j0 = j1;
                }
                i0 = i1;
            }
            offset += count;
        }

        if !grm_v1_diag {
            for i in 0..n {
                c_full[i * n + i] += diag_adj[i];
            }
        }
        if n_miss_snps == 0 {
            let m_f = m_used as f64;
            let m_f32 = m_used as f32;
            for i in 0..n {
                let base = i * (i + 1) / 2;
                let ci = &c_full[i * n..i * n + i + 1];
                for j in 0..=i {
                    grm[base + j] = ci[j] / m_f;
                    counts[base + j] = m_f32;
                }
            }
        } else {
            fill_grm_with_counts(
                0,
                n,
                n,
                w_indiv,
                m_used_u64,
                n_complete_snps,
                &indiv_miss,
                &c_full,
                &mut grm,
                &mut counts,
            );
        }
    } else {
        // Persistent worker pool across ALL SNP chunks + final GRM normalization:
        // zero per-chunk thread spawns, parallel contiguous BED decode, parallel SYRK, parallel counts.
        let threads = n_threads.min((n + 3) / 4).max(1);
        let syrk_ranges = build_lower_tri_ranges(n, threads);
        let n_workers = syrk_ranges.len();
        let n_byte_blocks = (n + 3) / 4;
        let barrier = SpinBarrier::new(n_workers);

        let w_ptr = w_chunk.as_mut_ptr() as usize;
        let c_ptr = c_full.as_mut_ptr() as usize;
        let diag_ptr = diag_adj.as_mut_ptr() as usize;
        let im_ptr = indiv_miss.as_mut_ptr() as usize;
        let grm_ptr = grm.as_mut_ptr() as usize;
        let cnt_ptr = counts.as_mut_ptr() as usize;
        let bed_ref = &plink.bed_data;
        let miss_slot_ref = &miss_slot;

        std::thread::scope(|sc| {
            for (tid, &(r0, r1)) in syrk_ranges.iter().enumerate() {
                let b_ref = &barrier;
                let blk0 = tid * n_byte_blocks / n_workers;
                let blk1 = (tid + 1) * n_byte_blocks / n_workers;
                let dec_i0 = (blk0 * 4).min(n);
                let dec_i1 = (blk1 * 4).min(n);
                sc.spawn(move || {
                    let mut local_gen = 0usize;
                    let mut offset = 0usize;
                    while offset < m_used {
                        let count = (m_used - offset).min(BK);
                        let k_padded = (count + 7) & !7;
                        if dec_i0 < dec_i1 {
                            unsafe {
                                decode_w_chunk_range(
                                    bed_ref,
                                    bps,
                                    selected,
                                    miss_slot_ref,
                                    offset,
                                    count,
                                    k_padded,
                                    dec_i0,
                                    dec_i1,
                                    grm_v1_diag,
                                    w_indiv,
                                    w_ptr as *mut f64,
                                    diag_ptr as *mut f64,
                                    im_ptr as *mut u64,
                                );
                            }
                        }
                        b_ref.wait(&mut local_gen);

                        let w_ro = unsafe {
                            std::slice::from_raw_parts(w_ptr as *const f64, n * k_padded)
                        };
                        let c_mut =
                            unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut f64, n * n) };
                        let mut i0 = r0;
                        while i0 < r1 {
                            let i1 = (i0 + BM).min(r1);
                            let mut j0 = 0usize;
                            while j0 < i1 {
                                let j1 = (j0 + BM).min(i1);
                                syrk_block_f64(
                                    w_ro, k_padded, k_padded, i0, i1, j0, j1, c_mut, n, simd_level,
                                );
                                j0 = j1;
                            }
                            i0 = i1;
                        }
                        b_ref.wait(&mut local_gen);

                        offset += count;
                    }

                    // Apply diagonal v2 adjustment + compute final GRM and pairwise counts on owned rows r0..r1
                    let c_mut =
                        unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut f64, n * n) };
                    if !grm_v1_diag {
                        let diag_ro =
                            unsafe { std::slice::from_raw_parts(diag_ptr as *const f64, n) };
                        for i in r0..r1 {
                            c_mut[i * n + i] += diag_ro[i];
                        }
                    }

                    if n_miss_snps == 0 {
                        let m_f = m_used as f64;
                        let m_f32 = m_used as f32;
                        for i in r0..r1 {
                            let base = i * (i + 1) / 2;
                            let ci = &c_mut[i * n..i * n + i + 1];
                            for j in 0..=i {
                                unsafe {
                                    *((grm_ptr as *mut f64).add(base + j)) = ci[j] / m_f;
                                    *((cnt_ptr as *mut f32).add(base + j)) = m_f32;
                                }
                            }
                        }
                    } else {
                        let im_ro = unsafe {
                            std::slice::from_raw_parts(im_ptr as *const u64, n * w_indiv)
                        };
                        for i in r0..r1 {
                            let base = i * (i + 1) / 2;
                            let im_i = &im_ro[i * w_indiv..(i + 1) * w_indiv];
                            let ci = &c_mut[i * n..i * n + i + 1];
                            for j in 0..=i {
                                let nij = if i == j {
                                    let mut mc = 0u64;
                                    for ww in 0..w_indiv {
                                        mc += im_i[ww].count_ones() as u64;
                                    }
                                    m_used_u64 - mc
                                } else {
                                    let im_j = &im_ro[j * w_indiv..(j + 1) * w_indiv];
                                    let mut mc = 0u64;
                                    for ww in 0..w_indiv {
                                        mc += (im_i[ww] | im_j[ww]).count_ones() as u64;
                                    }
                                    (n_complete_snps + n_miss_snps as u64) - mc
                                };
                                let val = if nij > 0 { ci[j] / (nij as f64) } else { 0.0 };
                                unsafe {
                                    *((grm_ptr as *mut f64).add(base + j)) = val;
                                    *((cnt_ptr as *mut f32).add(base + j)) = nij as f32;
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    let ids = plink
        .fam
        .iter()
        .map(|e| (e.fid.clone(), e.iid.clone()))
        .collect();

    Ok(GrmData {
        ids,
        n,
        grm,
        counts,
    })
}

#[allow(clippy::too_many_arguments)]
fn fill_grm_with_counts(
    r0: usize,
    r1: usize,
    n: usize,
    w_indiv: usize,
    m_used_u64: u64,
    n_complete_snps: u64,
    indiv_miss: &[u64],
    c_full: &[f64],
    grm: &mut [f64],
    counts: &mut [f32],
) {
    let n_miss_snps = m_used_u64 - n_complete_snps;
    for i in r0..r1 {
        let base = i * (i + 1) / 2;
        let im_i = &indiv_miss[i * w_indiv..(i + 1) * w_indiv];
        let ci = &c_full[i * n..i * n + i + 1];
        for j in 0..=i {
            let im_j = &indiv_miss[j * w_indiv..(j + 1) * w_indiv];
            let mut mc = 0u64;
            for ww in 0..w_indiv {
                mc += (im_i[ww] | im_j[ww]).count_ones() as u64;
            }
            let nij = (n_complete_snps + n_miss_snps) - mc;
            grm[base + j] = if nij > 0 { ci[j] / (nij as f64) } else { 0.0 };
            counts[base + j] = nij as f32;
        }
    }
}


/// Write binary GRM files compatible with GCTA: `<out>.grm.bin`, `<out>.grm.N.bin`, `<out>.grm.id`.
pub fn write_grm_bin(prefix: &str, data: &GrmData) -> Result<(), String> {
    let id_path = format!("{}.grm.id", prefix);
    let bin_path = format!("{}.grm.bin", prefix);
    let n_path = format!("{}.grm.N.bin", prefix);

    {
        let f = File::create(&id_path).map_err(|e| format!("cannot create [{}]: {}", id_path, e))?;
        let mut w = BufWriter::new(f);
        for (fid, iid) in &data.ids {
            writeln!(w, "{}\t{}", fid, iid).map_err(|e| format!("write error [{}]: {}", id_path, e))?;
        }
    }

    {
        let f = File::create(&bin_path).map_err(|e| format!("cannot create [{}]: {}", bin_path, e))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for &val in &data.grm {
            let f32_val = val as f32;
            w.write_all(&f32_val.to_le_bytes())
                .map_err(|e| format!("write error [{}]: {}", bin_path, e))?;
        }
    }

    {
        let f = File::create(&n_path).map_err(|e| format!("cannot create [{}]: {}", n_path, e))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for &val in &data.counts {
            w.write_all(&val.to_le_bytes())
                .map_err(|e| format!("write error [{}]: {}", n_path, e))?;
        }
    }

    Ok(())
}

/// Write gzipped text GRM file `<out>.grm.gz` + `<out>.grm.id` using pure-std RFC 1952 gzip
/// (stored DEFLATE blocks + IEEE CRC-32; readable by gzip and GCTA).
pub fn write_grm_gz(prefix: &str, data: &GrmData) -> Result<(), String> {
    let id_path = format!("{}.grm.id", prefix);
    let gz_path = format!("{}.grm.gz", prefix);

    {
        let f = File::create(&id_path).map_err(|e| format!("cannot create [{}]: {}", id_path, e))?;
        let mut w = BufWriter::new(f);
        for (fid, iid) in &data.ids {
            writeln!(w, "{}\t{}", fid, iid).map_err(|e| format!("write error [{}]: {}", id_path, e))?;
        }
    }

    let f = File::create(&gz_path).map_err(|e| format!("cannot create [{}]: {}", gz_path, e))?;
    let mut gz = GzipStoredWriter::new(BufWriter::with_capacity(1 << 20, f))?;
    let mut line = String::with_capacity(64);
    for i in 0..data.n {
        let base = i * (i + 1) / 2;
        for j in 0..=i {
            line.clear();
            use std::fmt::Write as _;
            let _ = writeln!(line, "{}\t{}\t{}\t{:.6}", i + 1, j + 1, data.counts[base + j], data.grm[base + j]);
            gz.write_bytes(line.as_bytes())?;
        }
    }
    gz.finish()
}

/// Read binary GRM files `<prefix>.grm.bin`, `<prefix>.grm.id` (and optionally `<prefix>.grm.N.bin`).
pub fn read_grm_bin(prefix: &str) -> Result<GrmData, String> {
    let id_path = format!("{}.grm.id", prefix);
    let bin_path = format!("{}.grm.bin", prefix);
    let n_path = format!("{}.grm.N.bin", prefix);

    let fam_entries: Vec<FamEntry> = read_fam(&id_path)?;
    let n = fam_entries.len();
    let ids = fam_entries.into_iter().map(|e| (e.fid, e.iid)).collect();
    let n_tri = n * (n + 1) / 2;

    let mut f = File::open(&bin_path).map_err(|e| format!("cannot open [{}]: {}", bin_path, e))?;
    let mut raw = vec![0u8; n_tri * 4];
    f.read_exact(&mut raw)
        .map_err(|e| format!("cannot read {} f32 entries from [{}]: {}", n_tri, bin_path, e))?;

    let mut grm = Vec::with_capacity(n_tri);
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        grm.push(v as f64);
    }

    let mut counts = vec![0.0f32; n_tri];
    if let Ok(mut nf) = File::open(&n_path) {
        let mut nraw = vec![0u8; n_tri * 4];
        if nf.read_exact(&mut nraw).is_ok() {
            for (dst, chunk) in counts.iter_mut().zip(nraw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
    }

    Ok(GrmData {
        ids,
        n,
        grm,
        counts,
    })
}

/// Expand lower-triangular packed GRM into a dense row-major `n x n` symmetric `f64` matrix.
pub fn grm_to_dense(data: &GrmData) -> Vec<f64> {
    let n = data.n;
    let mut mat = vec![0.0f64; n * n];
    for i in 0..n {
        let base = i * (i + 1) / 2;
        for j in 0..=i {
            let v = data.grm[base + j];
            mat[i * n + j] = v;
            mat[j * n + i] = v;
        }
    }
    mat
}

struct GzipStoredWriter<W: Write> {
    inner: W,
    buf: Vec<u8>,
    crc: u32,
    total_len: u32,
}

impl<W: Write> GzipStoredWriter<W> {
    fn new(mut inner: W) -> Result<Self, String> {
        let header: [u8; 10] = [0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03];
        inner.write_all(&header).map_err(|e| format!("gzip header write error: {}", e))?;
        Ok(Self {
            inner,
            buf: Vec::with_capacity(65535),
            crc: 0,
            total_len: 0,
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < bytes.len() {
            let avail = 65535 - self.buf.len();
            let take = avail.min(bytes.len() - off);
            self.buf.extend_from_slice(&bytes[off..off + take]);
            off += take;
            if self.buf.len() == 65535 {
                self.flush_block(false)?;
            }
        }
        Ok(())
    }

    fn flush_block(&mut self, is_final: bool) -> Result<(), String> {
        let len = self.buf.len() as u16;
        let nlen = !len;
        let bfinal = if is_final { 1u8 } else { 0u8 };
        self.inner.write_all(&[bfinal]).map_err(|e| format!("gzip write error: {}", e))?;
        self.inner.write_all(&len.to_le_bytes()).map_err(|e| format!("gzip write error: {}", e))?;
        self.inner.write_all(&nlen.to_le_bytes()).map_err(|e| format!("gzip write error: {}", e))?;
        self.inner.write_all(&self.buf).map_err(|e| format!("gzip write error: {}", e))?;
        self.crc = crc32_update(self.crc, &self.buf);
        self.total_len = self.total_len.wrapping_add(self.buf.len() as u32);
        self.buf.clear();
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.flush_block(true)?;
        self.inner.write_all(&self.crc.to_le_bytes()).map_err(|e| format!("gzip trailer write error: {}", e))?;
        self.inner.write_all(&self.total_len.to_le_bytes()).map_err(|e| format!("gzip trailer write error: {}", e))?;
        self.inner.flush().map_err(|e| format!("gzip flush error: {}", e))
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xedb8_8320;
            } else {
                c >>= 1;
            }
            k += 1;
        }
        t[i as usize] = c;
        i += 1;
    }
    t
};

fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c = CRC32_TABLE[((c ^ (b as u32)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

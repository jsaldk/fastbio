use rayon::prelude::*;

use crate::alignment::Alignment;
use crate::matrix::SimilarityMatrix;

extern "C" {
    pub fn trimal_simd_level() -> libc::c_int;
    pub fn trimal_simd_name(level: libc::c_int) -> *const libc::c_char;

    fn trimal_identity_row(
        enc: *const u8,
        n_seqs: usize,
        stride: usize,
        row_i: usize,
        ident_out: *mut f32,
        weight_out: *mut f32,
    );

    fn trimal_accum_rows_f32(
        w_mat: *const f32,
        row_stride: usize,
        col_len: usize,
        row_ids: *const u32,
        n_rows: usize,
        acc_out: *mut f32,
        overwrite: libc::c_int,
    );
}

#[derive(Debug, Clone)]
pub struct PairwiseIdentities {
    pub n_seqs: usize,
    /// Optional symmetric `n_seqs x n_seqs` identity matrix (`ident[i*n + i] = 0.0`).
    /// Allocated only when `-sident`, `-clusters`, or `-maxidentity` needs exact `ident[i][j]`.
    pub ident: Option<Vec<f32>>,
    /// Symmetric `n_seqs x n_seqs` distance weight matrix:
    /// `weight[i*n + j] = 100.0 - ident[i*n + j] * 100.0`, diagonal `0.0`.
    pub weight: Vec<f32>,
    /// `row_sums[i] = sum_{j != i} weight[i, j]` in `f64`.
    pub row_sums: Vec<f64>,
    /// `total_weight = sum_{i < j} weight[i, j]` in `f64`.
    pub total_weight: f64,
}

impl PairwiseIdentities {
    #[inline]
    pub fn get_ident(&self, i: usize, j: usize) -> f32 {
        if i == j {
            return 0.0;
        }
        if let Some(ref id) = self.ident {
            id[i * self.n_seqs + j]
        } else {
            (100.0f32 - self.weight[i * self.n_seqs + j]) * 0.01f32
        }
    }
}

/// Cache-blocked 64x64 parallel upper-to-lower symmetric matrix mirror.
/// Avoids TLB thrashing on large N (4,000..10,000+).
fn mirror_upper_to_lower(mat: &mut [f32], n: usize, use_par: bool) {
    const TILE: usize = 64;
    if n <= 1 {
        return;
    }
    let n_tiles = n.div_ceil(TILE);
    // Lower-triangle tiles have tile_r >= tile_c; diagonal tiles mirror in-place,
    // off-diagonal tiles (tile_r > tile_c) read strictly from upper triangle (tile_c, tile_r)
    // and write strictly to lower triangle (tile_r, tile_c), so tiles are disjoint!
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n_tiles * (n_tiles + 1) / 2);
    for tr in 0..n_tiles {
        for tc in 0..=tr {
            pairs.push((tr, tc));
        }
    }

    let base_addr = mat.as_mut_ptr() as usize;
    let process_tile = |&(tr, tc): &(usize, usize)| {
        let ptr = base_addr as *mut f32;
        let r0 = tr * TILE;
        let r1 = (r0 + TILE).min(n);
        let c0 = tc * TILE;
        let c1 = (c0 + TILE).min(n);
        if tr == tc {
            for r in r0..r1 {
                for c in c0..r {
                    unsafe {
                        let v = *ptr.add(c * n + r);
                        *ptr.add(r * n + c) = v;
                    }
                }
            }
        } else {
            for r in r0..r1 {
                for c in c0..c1 {
                    unsafe {
                        let v = *ptr.add(c * n + r);
                        *ptr.add(r * n + c) = v;
                    }
                }
            }
        }
    };

    if use_par && n >= 256 {
        pairs.par_iter().for_each(process_tile);
    } else {
        pairs.iter().for_each(process_tile);
    }
}

fn encode_row(dst: &mut [u8], src: &[u8], indet: u8) {
    for (c, &b) in src.iter().enumerate() {
        dst[c] = if b == b'-' || b == indet { 0 } else { b };
    }
}

/// Greedy -maxidentity only needs to know which later rows are covered by
/// earlier representatives. A bounded batch of SIMD rows replaces both N²
/// matrices. The order is trimAl's existing descending length / tie order.
pub(crate) fn greedy_representatives(
    aln: &Alignment,
    order: &[usize],
    max_id: f32,
) -> Vec<usize> {
    let n = order.len();
    if n <= 1 || max_id == 1.0 {
        return order.to_vec();
    }

    let stride = aln.n_cols().div_ceil(64).max(1) * 64;
    let indet = aln.seq_type.indet_byte();
    let mut enc = vec![0u8; n * stride];
    for (&idx, dst) in order.iter().zip(enc.chunks_mut(stride)) {
        encode_row(dst, &aln.sequences[idx], indet);
    }

    let batch = if n >= 128 && n * aln.n_cols() >= 40_000 {
        // Warm the C dispatch cache before entering the parallel loop.
        let _ = crate::simd_level();
        rayon::current_num_threads().min(16) * 2
    } else {
        1
    };
    let mut covered = vec![false; n];
    let mut reps = Vec::with_capacity(n);
    // The existing C kernel also writes weights. Reuse that scratch space.
    let mut scratch = vec![0f32; batch * 2 * n];
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        if covered[start..end].iter().all(|&v| v) {
            continue;
        }
        let rows = &mut scratch[..(end - start) * 2 * n];
        let compute = |(offset, row): (usize, &mut [f32])| {
            let i = start + offset;
            if !covered[i] && i + 1 < n {
                let (ids, weights) = row.split_at_mut(n);
                // SAFETY: n padded rows and two disjoint n-float output
                // slices. The kernel writes only entries j > i.
                unsafe {
                    trimal_identity_row(
                        enc.as_ptr(),
                        n,
                        stride,
                        i,
                        ids.as_mut_ptr(),
                        weights.as_mut_ptr(),
                    );
                }
            }
        };
        if batch == 1 {
            compute((0, &mut *rows));
        } else {
            rows.par_chunks_mut(2 * n).enumerate().for_each(compute);
        }
        // A representative may cover another candidate within this batch.
        // Recheck before applying its row, since similarity is not transitive.
        for (offset, row) in rows.chunks(2 * n).enumerate() {
            let i = start + offset;
            if !covered[i] {
                reps.push(order[i]);
                for (flag, &v) in covered[i + 1..].iter_mut().zip(&row[i + 1..n]) {
                    *flag |= v > max_id;
                }
            }
        }
    }
    reps
}

/// Single-pass SIMD + Rayon pairwise identity & weight matrix construction.
pub fn compute_pairwise_identities(aln: &Alignment, need_ident: bool) -> PairwiseIdentities {
    let n = aln.n_seqs();
    let l = aln.n_cols();
    let indet = aln.seq_type.indet_byte();

    if n == 0 {
        return PairwiseIdentities {
            n_seqs: 0,
            ident: if need_ident { Some(Vec::new()) } else { None },
            weight: Vec::new(),
            row_sums: Vec::new(),
            total_weight: 0.0,
        };
    }

    // Avoid Rayon thread-pool spawn overhead on tiny alignments.
    let use_par = n * l >= 40_000 && n >= 128;

    let stride = (l + 63) & !63;
    let mut enc = vec![0u8; n * stride];
    if use_par {
        enc.par_chunks_mut(stride)
            .enumerate()
            .for_each(|(i, dst)| encode_row(dst, &aln.sequences[i], indet));
    } else {
        for (i, dst) in enc.chunks_mut(stride).enumerate() {
            encode_row(dst, &aln.sequences[i], indet);
        }
    }

    let mut weight = vec![0.0f32; n * n];
    let mut ident = if need_ident {
        Some(vec![0.0f32; n * n])
    } else {
        None
    };

    let enc_ref = &enc;
    if let Some(ref mut id_mat) = ident {
        if use_par {
            id_mat
                .par_chunks_mut(n)
                .zip(weight.par_chunks_mut(n))
                .enumerate()
                .for_each(|(i, (id_row, w_row))| {
                    if i + 1 < n {
                        unsafe {
                            trimal_identity_row(
                                enc_ref.as_ptr(),
                                n,
                                stride,
                                i,
                                id_row.as_mut_ptr(),
                                w_row.as_mut_ptr(),
                            );
                        }
                    }
                });
        } else {
            for (i, (id_row, w_row)) in id_mat.chunks_mut(n).zip(weight.chunks_mut(n)).enumerate() {
                if i + 1 < n {
                    unsafe {
                        trimal_identity_row(
                            enc_ref.as_ptr(),
                            n,
                            stride,
                            i,
                            id_row.as_mut_ptr(),
                            w_row.as_mut_ptr(),
                        );
                    }
                }
            }
        }
        mirror_upper_to_lower(id_mat, n, use_par);
    } else if use_par {
        weight
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, w_row)| {
                if i + 1 < n {
                    unsafe {
                        trimal_identity_row(
                            enc_ref.as_ptr(),
                            n,
                            stride,
                            i,
                            std::ptr::null_mut(),
                            w_row.as_mut_ptr(),
                        );
                    }
                }
            });
    } else {
        for (i, w_row) in weight.chunks_mut(n).enumerate() {
            if i + 1 < n {
                unsafe {
                    trimal_identity_row(
                        enc_ref.as_ptr(),
                        n,
                        stride,
                        i,
                        std::ptr::null_mut(),
                        w_row.as_mut_ptr(),
                    );
                }
            }
        }
    }

    mirror_upper_to_lower(&mut weight, n, use_par);

    let row_sums: Vec<f64> = if use_par {
        weight
            .par_chunks(n)
            .map(|row| row.iter().map(|&v| v as f64).sum::<f64>())
            .collect()
    } else {
        weight
            .chunks(n)
            .map(|row| row.iter().map(|&v| v as f64).sum::<f64>())
            .collect()
    };
    let total_weight = 0.5 * row_sums.iter().sum::<f64>();

    PairwiseIdentities {
        n_seqs: n,
        ident,
        weight,
        row_sums,
        total_weight,
    }
}

/// Build a compact column-major residue-code matrix (`l * n` bytes) via
/// cache-friendly row-major tiles, fusing undefined-symbol detection.
/// Encoding: `255` = gap/indeterminate, `0..num_syms` = defined symbol, `num_syms` = unknown valid symbol.
fn build_col_codes(
    aln: &Alignment,
    sim_mat: &SimilarityMatrix,
    indet: u8,
    use_par: bool,
) -> (Vec<u8>, [bool; 256]) {
    let n = aln.n_seqs();
    let l = aln.n_cols();
    let unk = sim_mat.num_syms as u8;
    let mut lut = [unk; 256];
    for (b, &code) in sim_mat.byte_to_idx.iter().enumerate() {
        if code >= 0 {
            lut[b] = code as u8;
        }
    }
    lut[b'-' as usize] = 255;
    lut[indet as usize] = 255;

    let mut col_codes = vec![0u8; l * n];
    const COL_TILE: usize = 64;
    let n_tiles = l.div_ceil(COL_TILE);

    let warned = if use_par && l >= 64 {
        col_codes
            .par_chunks_mut(COL_TILE * n)
            .enumerate()
            .fold(
                || [false; 256],
                |mut w, (tile_idx, tile_buf)| {
                    let c0 = tile_idx * COL_TILE;
                    let c_len = (l - c0).min(COL_TILE);
                    for (seq_i, seq) in aln.sequences.iter().enumerate() {
                        let src = &seq[c0..c0 + c_len];
                        for (dc, &b) in src.iter().enumerate() {
                            let code = lut[b as usize];
                            if code == unk {
                                w[b as usize] = true;
                            }
                            tile_buf[dc * n + seq_i] = code;
                        }
                    }
                    w
                },
            )
            .reduce(
                || [false; 256],
                |mut a, b| {
                    for i in 0..256 {
                        a[i] |= b[i];
                    }
                    a
                },
            )
    } else {
        let mut w = [false; 256];
        for tile_idx in 0..n_tiles {
            let c0 = tile_idx * COL_TILE;
            let c_len = (l - c0).min(COL_TILE);
            let tile_base = c0 * n;
            for (seq_i, seq) in aln.sequences.iter().enumerate() {
                let src = &seq[c0..c0 + c_len];
                for (dc, &b) in src.iter().enumerate() {
                    let code = lut[b as usize];
                    if code == unk {
                        w[b as usize] = true;
                    }
                    col_codes[tile_base + dc * n + seq_i] = code;
                }
            }
        }
        w
    };

    (col_codes, warned)
}

/// Computes per-column `(Q, MDK)` vectors using algebraic residue-group reformulation,
/// majority-group complement elimination, column-major residue-code packing, and
/// 8-row-unrolled AVX-512/AVX2 f32 row-accumulation kernels.
pub fn compute_column_similarities(
    aln: &Alignment,
    sim_mat: &SimilarityMatrix,
    ident: &PairwiseIdentities,
    gaps_window: Option<&[i32]>,
) -> (Vec<f32>, Vec<f32>) {
    let n = aln.n_seqs();
    let l = aln.n_cols();
    let indet = aln.seq_type.indet_byte();
    let n_groups = sim_mat.num_syms + 1;
    let unk_slot = sim_mat.num_syms;

    let w_mat = &ident.weight;
    let row_sums = &ident.row_sums;
    let total_w = ident.total_weight;
    let use_par = n * l >= 40_000 && n >= 128;

    let (col_codes, warned) = build_col_codes(aln, sim_mat, indet, use_par);

    // Emit concise warning for undefined non-gap/non-indet symbols in deterministic byte order.
    for (byte_val, &seen) in warned.iter().enumerate() {
        if seen {
            let b = byte_val as u8;
            if b.is_ascii_alphabetic() {
                eprintln!(
                    "Error: the symbol '{}' accesing the matrix is not defined in this object",
                    b as char
                );
            } else {
                eprintln!("Error: the symbol '{}' is incorrect", b as char);
            }
        }
    }

    let compute_col = |groups: &mut [Vec<u32>],
                       excl: &mut Vec<u32>,
                       acc: &mut Vec<f32>,
                       active: &mut Vec<usize>,
                       col: usize|
     -> (f32, f32) {
        if let Some(gw) = gaps_window {
            if (gw[col] as f32 / n as f32) >= 0.8f32 {
                return (0.0f32, 0.0f32);
            }
        }

        for g in groups.iter_mut() {
            g.clear();
        }
        excl.clear();

        let col_slice = &col_codes[col * n..(col + 1) * n];
        for (seq_i, &code) in col_slice.iter().enumerate() {
            if code == 255 {
                excl.push(seq_i as u32);
            } else {
                groups[code as usize].push(seq_i as u32);
            }
        }

        active.clear();
        for (slot, g) in groups.iter().enumerate() {
            if !g.is_empty() {
                active.push(slot);
            }
        }

        let m_valid = n - excl.len();
        if m_valid <= 1 {
            return (0.0f32, 1.0f32);
        }
        if active.len() == 1 && active[0] != unk_slot {
            return (0.0f32, 1.0f32);
        }

        active.sort_unstable_by_key(|&s| groups[s].len());
        let max_slot = *active.last().unwrap();
        let s_max = &groups[max_slot];
        let n_minority = m_valid - s_max.len();
        let n_excl = excl.len();

        // Denominator: sum_{j < k in valid} W[j, k].
        let den: f64 = if n_excl == 0 {
            total_w
        } else if n_excl <= n / 2 {
            let excl_row_sum: f64 = excl.iter().map(|&i| row_sums[i as usize]).sum();
            let excl_internal: f64 = if n_excl <= 1 {
                0.0
            } else if n_excl <= 32 {
                let mut s = 0.0f64;
                for a_idx in 0..n_excl {
                    let r_off = excl[a_idx] as usize * n;
                    for b_idx in (a_idx + 1)..n_excl {
                        s += w_mat[r_off + excl[b_idx] as usize] as f64;
                    }
                }
                s
            } else {
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        n,
                        excl.as_ptr(),
                        n_excl,
                        acc.as_mut_ptr(),
                        1,
                    );
                }
                0.5 * excl.iter().map(|&i| acc[i as usize] as f64).sum::<f64>()
            };
            total_w - excl_row_sum + excl_internal
        } else {
            let mut first = 1;
            for &slot in active.iter() {
                let g = &groups[slot];
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        n,
                        g.as_ptr(),
                        g.len(),
                        acc.as_mut_ptr(),
                        first,
                    );
                }
                first = 0;
            }
            let mut sum_valid = 0.0f64;
            for &slot in active.iter() {
                for &idx in &groups[slot] {
                    sum_valid += acc[idx as usize] as f64;
                }
            }
            0.5 * sum_valid
        };

        let mut num = 0.0f64;
        let use_sparse = n_minority <= 64 && (n_minority + n_excl) * 4 < n;

        if use_sparse {
            let k_act = active.len();
            for ai in 0..(k_act - 1) {
                let sa = active[ai];
                let ga = &groups[sa];
                let d_a_max = sim_mat.dist(sa, max_slot) as f64;

                let mut sum_a_max = 0.0f64;
                for &i in ga {
                    let r_off = i as usize * n;
                    let mut non_max = 0.0f64;
                    for &e in excl.iter() {
                        non_max += w_mat[r_off + e as usize] as f64;
                    }
                    for &sb in &active[..(k_act - 1)] {
                        for &j in &groups[sb] {
                            non_max += w_mat[r_off + j as usize] as f64;
                        }
                    }
                    sum_a_max += row_sums[i as usize] - non_max;
                }
                num += d_a_max * sum_a_max;

                for &sb in &active[(ai + 1)..(k_act - 1)] {
                    let gb = &groups[sb];
                    let d_ab = sim_mat.dist(sa, sb) as f64;
                    let mut s_ab = 0.0f64;
                    for &i in ga {
                        let r_off = i as usize * n;
                        for &j in gb {
                            s_ab += w_mat[r_off + j as usize] as f64;
                        }
                    }
                    num += d_ab * s_ab;
                }

                if sa == unk_slot && ga.len() > 1 {
                    let mut s_uu = 0.0f64;
                    for x in 0..ga.len() {
                        let r_off = ga[x] as usize * n;
                        for &y in &ga[(x + 1)..] {
                            s_uu += w_mat[r_off + y as usize] as f64;
                        }
                    }
                    num += -s_uu;
                }
            }
            if max_slot == unk_slot && s_max.len() > 1 {
                let mut s_uu = 0.0f64;
                for &i in s_max {
                    let r_off = i as usize * n;
                    let mut non_max = 0.0f64;
                    for &e in excl.iter() {
                        non_max += w_mat[r_off + e as usize] as f64;
                    }
                    for &sb in &active[..(k_act - 1)] {
                        for &j in &groups[sb] {
                            non_max += w_mat[r_off + j as usize] as f64;
                        }
                    }
                    s_uu += row_sums[i as usize] - non_max;
                }
                num += -0.5 * s_uu;
            }
        } else {
            let k_act = active.len();
            for ai in 0..(k_act - 1) {
                let sa = active[ai];
                let ga = &groups[sa];
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        n,
                        ga.as_ptr(),
                        ga.len(),
                        acc.as_mut_ptr(),
                        1,
                    );
                }
                for &sb in &active[(ai + 1)..k_act] {
                    let d_ab = sim_mat.dist(sa, sb) as f64;
                    let s_ab: f64 = groups[sb].iter().map(|&j| acc[j as usize] as f64).sum();
                    num += d_ab * s_ab;
                }
                if sa == unk_slot && ga.len() > 1 {
                    let s_uu: f64 = 0.5 * ga.iter().map(|&j| acc[j as usize] as f64).sum::<f64>();
                    num += -s_uu;
                }
            }
            if max_slot == unk_slot && s_max.len() > 1 {
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        n,
                        s_max.as_ptr(),
                        s_max.len(),
                        acc.as_mut_ptr(),
                        1,
                    );
                }
                let s_uu: f64 = 0.5 * s_max.iter().map(|&j| acc[j as usize] as f64).sum::<f64>();
                num += -s_uu;
            }
        }

        let q = if den == 0.0 {
            0.0f32
        } else {
            (num as f32) / (den as f32)
        };
        let mut mdk = (-(q as f64)).exp() as f32;
        if mdk > 1.0 {
            mdk = 1.0;
        }
        (q, mdk)
    };

    // When w_mat exceeds typical L3 slice capacity (> 16 MB, i.e. n > 2048),
    // compute column similarities in symmetric upper-triangle L3 tiles (B x B <= 4 MB)
    // so every column reuses the same L3-resident weight tile instead of streaming from DRAM.
    if n > 2048 && use_par {
        return compute_column_similarities_tiled(
            n,
            l,
            &col_codes,
            sim_mat,
            w_mat,
            gaps_window,
            n_groups,
            unk_slot,
        );
    }

    let group_cap = (n / n_groups.max(1)).max(16);
    let results: Vec<(f32, f32)> = if use_par {
        (0..l)
            .into_par_iter()
            .map_init(
                || {
                    (
                        (0..n_groups)
                            .map(|_| Vec::with_capacity(group_cap))
                            .collect::<Vec<_>>(),
                        Vec::with_capacity(group_cap),
                        vec![0.0f32; n],
                        Vec::with_capacity(n_groups),
                    )
                },
                |(groups, excl, acc, active), col| compute_col(groups, excl, acc, active, col),
            )
            .collect()
    } else {
        let mut groups: Vec<Vec<u32>> = (0..n_groups)
            .map(|_| Vec::with_capacity(group_cap))
            .collect();
        let mut excl: Vec<u32> = Vec::with_capacity(group_cap);
        let mut acc: Vec<f32> = vec![0.0f32; n];
        let mut active: Vec<usize> = Vec::with_capacity(n_groups);
        (0..l)
            .map(|col| compute_col(&mut groups, &mut excl, &mut acc, &mut active, col))
            .collect()
    };

    let mut q_vec = Vec::with_capacity(l);
    let mut mdk_vec = Vec::with_capacity(l);
    for (q, m) in results {
        q_vec.push(q);
        mdk_vec.push(m);
    }
    (q_vec, mdk_vec)
}

#[allow(clippy::too_many_arguments)]
fn compute_column_similarities_tiled(
    n: usize,
    l: usize,
    col_codes: &[u8],
    sim_mat: &SimilarityMatrix,
    w_mat: &[f32],
    gaps_window: Option<&[i32]>,
    n_groups: usize,
    unk_slot: usize,
) -> (Vec<f32>, Vec<f32>) {
    const TILE: usize = 1024;
    let mut q_vec = vec![0.0f32; l];
    let mut mdk_vec = vec![0.0f32; l];

    // Identify columns that actually need similarity computation.
    let mut active_cols: Vec<usize> = Vec::with_capacity(l);
    for col in 0..l {
        if let Some(gw) = gaps_window {
            if (gw[col] as f32 / n as f32) >= 0.8f32 {
                continue;
            }
        }
        let col_slice = &col_codes[col * n..(col + 1) * n];
        let mut n_valid = 0usize;
        let mut first_sym = 255u8;
        let mut all_same = true;
        for &code in col_slice {
            if code != 255 {
                n_valid += 1;
                if first_sym == 255 {
                    first_sym = code;
                } else if code != first_sym {
                    all_same = false;
                }
            }
        }
        if n_valid <= 1 || (all_same && first_sym as usize != unk_slot) {
            mdk_vec[col] = 1.0f32;
            continue;
        }
        active_cols.push(col);
    }

    if active_cols.is_empty() {
        return (q_vec, mdk_vec);
    }

    let n_act = active_cols.len();
    let mut num_acc = vec![0.0f64; n_act];
    let mut den_acc = vec![0.0f64; n_act];
    let n_blocks = n.div_ceil(TILE);
    let group_cap = (TILE / n_groups.max(1)).max(16);

    for br in 0..n_blocks {
        let r0 = br * TILE;
        let r1 = (r0 + TILE).min(n);
        for bc in br..n_blocks {
            let c0 = bc * TILE;
            let c1 = (c0 + TILE).min(n);
            let c_len = c1 - c0;
            let tile_base = &w_mat[c0..];
            let is_diag = br == bc;

            let tile_res: Vec<(f64, f64)> = active_cols
                .par_iter()
                .map_init(
                    || {
                        (
                            (0..n_groups)
                                .map(|_| Vec::with_capacity(group_cap))
                                .collect::<Vec<_>>(),
                            (0..n_groups)
                                .map(|_| Vec::with_capacity(group_cap))
                                .collect::<Vec<_>>(),
                            vec![0.0f32; c_len],
                            Vec::with_capacity(n_groups),
                            Vec::with_capacity(n_groups),
                        )
                    },
                    |(gr, gc, acc, act_r, act_c), &col| {
                        let col_slice = &col_codes[col * n..(col + 1) * n];
                        for g in gr.iter_mut() {
                            g.clear();
                        }
                        act_r.clear();
                        for (seq_i, &code) in col_slice.iter().enumerate().take(r1).skip(r0) {
                            if code != 255 {
                                gr[code as usize].push(seq_i as u32);
                            }
                        }
                        for (slot, g) in gr.iter().enumerate() {
                            if !g.is_empty() {
                                act_r.push(slot);
                            }
                        }
                        if act_r.is_empty() {
                            return (0.0f64, 0.0f64);
                        }

                        let mut num = 0.0f64;
                        let mut den = 0.0f64;

                        if is_diag {
                            let k_act = act_r.len();
                            for ai in 0..k_act {
                                let sa = act_r[ai];
                                let ga = &gr[sa];
                                unsafe {
                                    trimal_accum_rows_f32(
                                        tile_base.as_ptr(),
                                        n,
                                        c_len,
                                        ga.as_ptr(),
                                        ga.len(),
                                        acc.as_mut_ptr(),
                                        1,
                                    );
                                }
                                let s_aa: f64 = 0.5
                                    * ga.iter()
                                        .map(|&j| acc[j as usize - c0] as f64)
                                        .sum::<f64>();
                                den += s_aa;
                                if sa == unk_slot && ga.len() > 1 {
                                    num -= s_aa;
                                }
                                for &sb in &act_r[(ai + 1)..k_act] {
                                    let s_ab: f64 = gr[sb]
                                        .iter()
                                        .map(|&j| acc[j as usize - c0] as f64)
                                        .sum();
                                    den += s_ab;
                                    num += sim_mat.dist(sa, sb) as f64 * s_ab;
                                }
                            }
                        } else {
                            for g in gc.iter_mut() {
                                g.clear();
                            }
                            act_c.clear();
                            for (seq_j, &code) in col_slice.iter().enumerate().take(c1).skip(c0) {
                                if code != 255 {
                                    gc[code as usize].push((seq_j - c0) as u32);
                                }
                            }
                            for (slot, g) in gc.iter().enumerate() {
                                if !g.is_empty() {
                                    act_c.push(slot);
                                }
                            }
                            if act_c.is_empty() {
                                return (0.0f64, 0.0f64);
                            }
                            for &sa in act_r.iter() {
                                let ga = &gr[sa];
                                unsafe {
                                    trimal_accum_rows_f32(
                                        tile_base.as_ptr(),
                                        n,
                                        c_len,
                                        ga.as_ptr(),
                                        ga.len(),
                                        acc.as_mut_ptr(),
                                        1,
                                    );
                                }
                                for &sb in act_c.iter() {
                                    let s_ab: f64 =
                                        gc[sb].iter().map(|&j| acc[j as usize] as f64).sum();
                                    den += s_ab;
                                    if sa != sb {
                                        num += sim_mat.dist(sa, sb) as f64 * s_ab;
                                    } else if sa == unk_slot {
                                        num -= s_ab;
                                    }
                                }
                            }
                        }
                        (num, den)
                    },
                )
                .collect();

            for (i, (num, den)) in tile_res.into_iter().enumerate() {
                num_acc[i] += num;
                den_acc[i] += den;
            }
        }
    }

    for (i, &col) in active_cols.iter().enumerate() {
        let den = den_acc[i];
        let q = if den == 0.0 {
            0.0f32
        } else {
            (num_acc[i] as f32) / (den as f32)
        };
        let mut mdk = (-(q as f64)).exp() as f32;
        if mdk > 1.0 {
            mdk = 1.0;
        }
        q_vec[col] = q;
        mdk_vec[col] = mdk;
    }

    (q_vec, mdk_vec)
}

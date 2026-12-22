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
        n_seqs: usize,
        row_ids: *const u32,
        n_rows: usize,
        acc_out: *mut f32,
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
    let n_tiles = (n + TILE - 1) / TILE;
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
            .for_each(|(i, dst)| {
                let src = &aln.sequences[i];
                for (c, &b) in src.iter().enumerate() {
                    dst[c] = if b == b'-' || b == indet { 0 } else { b };
                }
            });
    } else {
        for (i, dst) in enc.chunks_mut(stride).enumerate() {
            let src = &aln.sequences[i];
            for (c, &b) in src.iter().enumerate() {
                dst[c] = if b == b'-' || b == indet { 0 } else { b };
            }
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

/// Computes per-column `(Q, MDK)` vectors using algebraic residue-group reformulation,
/// majority-group complement elimination, and AVX-512/AVX2 f32 row-accumulation kernels.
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

    // Emit concise O(N * L) warning for undefined non-gap/non-indet symbols (never O(L * N^2)).
    let mut warned = [false; 256];
    for seq in &aln.sequences {
        for &b in seq {
            if b != b'-' && b != indet && sim_mat.byte_to_idx[b as usize] < 0 && !warned[b as usize]
            {
                warned[b as usize] = true;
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
    }

    let w_mat = &ident.weight;
    let row_sums = &ident.row_sums;
    let total_w = ident.total_weight;
    let use_par = n * l >= 40_000 && n >= 128;

    let compute_col = |groups: &mut Vec<Vec<u32>>,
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

        for seq_i in 0..n {
            let b = aln.sequences[seq_i][col];
            if b == b'-' || b == indet {
                excl.push(seq_i as u32);
            } else {
                let code = sim_mat.byte_to_idx[b as usize];
                let slot = if code >= 0 { code as usize } else { unk_slot };
                groups[slot].push(seq_i as u32);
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
                acc.fill(0.0);
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        excl.as_ptr(),
                        n_excl,
                        acc.as_mut_ptr(),
                    );
                }
                0.5 * excl.iter().map(|&i| acc[i as usize] as f64).sum::<f64>()
            };
            total_w - excl_row_sum + excl_internal
        } else {
            acc.fill(0.0);
            for &slot in active.iter() {
                let g = &groups[slot];
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        g.as_ptr(),
                        g.len(),
                        acc.as_mut_ptr(),
                    );
                }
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
                    for bi in 0..(k_act - 1) {
                        for &j in &groups[active[bi]] {
                            non_max += w_mat[r_off + j as usize] as f64;
                        }
                    }
                    sum_a_max += row_sums[i as usize] - non_max;
                }
                num += d_a_max * sum_a_max;

                for bi in (ai + 1)..(k_act - 1) {
                    let sb = active[bi];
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
                        for y in (x + 1)..ga.len() {
                            s_uu += w_mat[r_off + ga[y] as usize] as f64;
                        }
                    }
                    num += (-1.0f64) * s_uu;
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
                    for bi in 0..(k_act - 1) {
                        for &j in &groups[active[bi]] {
                            non_max += w_mat[r_off + j as usize] as f64;
                        }
                    }
                    s_uu += row_sums[i as usize] - non_max;
                }
                num += (-0.5f64) * s_uu;
            }
        } else {
            let k_act = active.len();
            for ai in 0..(k_act - 1) {
                let sa = active[ai];
                let ga = &groups[sa];
                acc.fill(0.0);
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        ga.as_ptr(),
                        ga.len(),
                        acc.as_mut_ptr(),
                    );
                }
                for bi in (ai + 1)..k_act {
                    let sb = active[bi];
                    let d_ab = sim_mat.dist(sa, sb) as f64;
                    let s_ab: f64 = groups[sb].iter().map(|&j| acc[j as usize] as f64).sum();
                    num += d_ab * s_ab;
                }
                if sa == unk_slot && ga.len() > 1 {
                    let s_uu: f64 = 0.5 * ga.iter().map(|&j| acc[j as usize] as f64).sum::<f64>();
                    num += (-1.0f64) * s_uu;
                }
            }
            if max_slot == unk_slot && s_max.len() > 1 {
                acc.fill(0.0);
                unsafe {
                    trimal_accum_rows_f32(
                        w_mat.as_ptr(),
                        n,
                        s_max.as_ptr(),
                        s_max.len(),
                        acc.as_mut_ptr(),
                    );
                }
                let s_uu: f64 = 0.5 * s_max.iter().map(|&j| acc[j as usize] as f64).sum::<f64>();
                num += (-1.0f64) * s_uu;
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

    let results: Vec<(f32, f32)> = if use_par {
        (0..l)
            .into_par_iter()
            .map_init(
                || {
                    (
                        (0..n_groups).map(|_| Vec::new()).collect::<Vec<_>>(),
                        Vec::new(),
                        vec![0.0f32; n],
                        Vec::with_capacity(n_groups),
                    )
                },
                |(groups, excl, acc, active), col| compute_col(groups, excl, acc, active, col),
            )
            .collect()
    } else {
        let mut groups: Vec<Vec<u32>> = (0..n_groups).map(|_| Vec::new()).collect();
        let mut excl: Vec<u32> = Vec::new();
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

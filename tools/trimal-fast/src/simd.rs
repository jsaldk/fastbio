use rayon::prelude::*;

use crate::alignment::Alignment;
use crate::matrix::SimilarityMatrix;

#[repr(C)]
pub(crate) struct TrimalEncodedC {
    pub dense: *const u8,
    pub dense_stride: usize,
    pub nz: *const u32,
    pub sparse_offsets: *const u32,
    pub sparse_entries: *const u32,
    pub sparse_sigs: *const u64,
}

// SAFETY: TrimalEncodedC holds immutable read-only pointers owned by EncodedAlignment.
unsafe impl Sync for TrimalEncodedC {}

extern "C" {
    pub fn trimal_simd_level() -> libc::c_int;
    pub fn trimal_simd_name(level: libc::c_int) -> *const libc::c_char;

    pub(crate) fn trimal_identity_range(
        enc: *const TrimalEncodedC,
        row_i: usize,
        j_begin: usize,
        j_end: usize,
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

/// Occupancy-sorted dense-prefix + CSR sparse-tail encoding of an alignment.
/// All-gap columns (`occ == 0`) are dropped; dense prefix holds columns with
/// `occ >= N / 64` (rounded up to 64 bytes), and rare columns live in a CSR tail
/// gated by 64-bit bloom masks.
pub(crate) struct EncodedAlignment {
    pub dense_stride: usize,
    pub enc_dense: Vec<u8>,
    pub nz: Vec<u32>,
    pub has_sparse: bool,
    pub sparse_offsets: Vec<u32>,
    pub sparse_entries: Vec<u32>,
    pub sparse_sigs: Vec<u64>,
}

impl EncodedAlignment {
    pub(crate) fn build(aln: &Alignment, order: Option<&[usize]>, use_par: bool) -> Self {
        let n = order.map_or_else(|| aln.n_seqs(), |o| o.len());
        let l = aln.n_cols();
        let indet = aln.seq_type.indet_byte();
        if n == 0 || l == 0 {
            return Self {
                dense_stride: 0,
                enc_dense: Vec::new(),
                nz: vec![0; n],
                has_sparse: false,
                sparse_offsets: Vec::new(),
                sparse_entries: Vec::new(),
                sparse_sigs: Vec::new(),
            };
        }

        let seq_at = |r: usize| -> &[u8] {
            let idx = match order {
                Some(o) => o[r],
                None => r,
            };
            &aln.sequences[idx]
        };

        // Pass 1: per-column non-zero occupancy and per-sequence non-zero counts.
        let mut nz = vec![0u32; n];
        let occ: Vec<u32> = if use_par {
            const CHUNK: usize = 64;
            nz.par_chunks_mut(CHUNK)
                .enumerate()
                .fold(
                    || vec![0u32; l],
                    |mut local_occ, (ch, nz_chunk)| {
                        let r0 = ch * CHUNK;
                        for (dr, nz_slot) in nz_chunk.iter_mut().enumerate() {
                            let src = seq_at(r0 + dr);
                            let mut cnt = 0u32;
                            for (c, &b) in src.iter().enumerate() {
                                if b != b'-' && b != indet && b != 0 {
                                    local_occ[c] += 1;
                                    cnt += 1;
                                }
                            }
                            *nz_slot = cnt;
                        }
                        local_occ
                    },
                )
                .reduce(
                    || vec![0u32; l],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        } else {
            let mut occ = vec![0u32; l];
            for (r, nz_slot) in nz.iter_mut().enumerate() {
                let src = seq_at(r);
                let mut cnt = 0u32;
                for (c, &b) in src.iter().enumerate() {
                    if b != b'-' && b != indet && b != 0 {
                        occ[c] += 1;
                        cnt += 1;
                    }
                }
                *nz_slot = cnt;
            }
            occ
        };

        let mut nonempty: Vec<usize> = (0..l).filter(|&c| occ[c] > 0).collect();
        if nonempty.is_empty() {
            return Self {
                dense_stride: 0,
                enc_dense: Vec::new(),
                nz,
                has_sparse: false,
                sparse_offsets: Vec::new(),
                sparse_entries: Vec::new(),
                sparse_sigs: Vec::new(),
            };
        }

        nonempty.sort_unstable_by(|&a, &b| occ[b].cmp(&occ[a]).then_with(|| a.cmp(&b)));
        let n_nonempty = nonempty.len();
        let full_stride = n_nonempty.div_ceil(64) * 64;
        let thresh = n / 64;
        let n_dense_raw = nonempty.partition_point(|&c| (occ[c] as usize) >= thresh);
        let d_cand = n_dense_raw.div_ceil(64) * 64;
        let n_dense_cols = d_cand.min(n_nonempty);
        let n_tail = n_nonempty - n_dense_cols;
        let total_sparse: u64 = nonempty[n_dense_cols..]
            .iter()
            .map(|&c| occ[c] as u64)
            .sum();

        let use_sparse = n_tail > 0
            && d_cand < full_stride * 3 / 4
            && n_tail < (1 << 24)
            && total_sparse <= u32::MAX as u64;

        if !use_sparse {
            let dense_stride = full_stride;
            let mut enc_dense = vec![0u8; n * dense_stride];
            if n_nonempty == l {
                let pack = |(r, dst): (usize, &mut [u8])| {
                    let src = seq_at(r);
                    for (c, &b) in src.iter().enumerate() {
                        if b != b'-' && b != indet && b != 0 {
                            dst[c] = b;
                        }
                    }
                };
                if use_par {
                    enc_dense.par_chunks_mut(dense_stride).enumerate().for_each(pack);
                } else {
                    enc_dense.chunks_mut(dense_stride).enumerate().for_each(pack);
                }
            } else {
                nonempty.sort_unstable();
                let cols_ref = &nonempty;
                let pack = |(r, dst): (usize, &mut [u8])| {
                    let src = seq_at(r);
                    for (k, &c) in cols_ref.iter().enumerate() {
                        let b = src[c];
                        if b != b'-' && b != indet && b != 0 {
                            dst[k] = b;
                        }
                    }
                };
                if use_par {
                    enc_dense.par_chunks_mut(dense_stride).enumerate().for_each(pack);
                } else {
                    enc_dense.chunks_mut(dense_stride).enumerate().for_each(pack);
                }
            }
            return Self {
                dense_stride,
                enc_dense,
                nz,
                has_sparse: false,
                sparse_offsets: Vec::new(),
                sparse_entries: Vec::new(),
                sparse_sigs: Vec::new(),
            };
        }

        // Dense prefix + CSR sparse tail, remapped in ascending original column order
        // so each sequence packs in one forward pass with ascending tail_col indices.
        let dense_stride = d_cand;
        let mut col_map = vec![-1i32; l];
        for &c in &nonempty[..n_dense_cols] {
            col_map[c] = 1;
        }
        for &c in &nonempty[n_dense_cols..] {
            col_map[c] = -2;
        }
        let mut d_idx = 0i32;
        let mut t_idx = 0i32;
        for m in &mut col_map {
            if *m == 1 {
                *m = d_idx;
                d_idx += 1;
            } else if *m == -2 {
                *m = -(t_idx + 2);
                t_idx += 1;
            }
        }

        let mut enc_dense = vec![0u8; n * dense_stride];
        let mut sparse_sigs = vec![0u64; n];
        const CHUNK: usize = 64;

        let pack_chunk = |ch: usize,
                          mut dense_chunk: Option<&mut [u8]>,
                          sig_chunk: &mut [u64]|
         -> (Vec<u32>, Vec<u32>) {
            let r0 = ch * CHUNK;
            let n_rows = sig_chunk.len();
            let mut counts = Vec::with_capacity(n_rows);
            let mut entries = Vec::new();
            for dr in 0..n_rows {
                let src = seq_at(r0 + dr);
                let start_len = entries.len();
                let mut sig = 0u64;
                if let Some(ref mut dc) = dense_chunk {
                    let dst = &mut dc[dr * dense_stride..(dr + 1) * dense_stride];
                    for (c, &b) in src.iter().enumerate() {
                        if b == b'-' || b == indet || b == 0 {
                            continue;
                        }
                        let m = col_map[c];
                        if m >= 0 {
                            dst[m as usize] = b;
                        } else if m <= -2 {
                            let tc = (-m - 2) as u32;
                            entries.push((tc << 8) | (b as u32));
                            sig |= 1u64 << (tc & 63);
                        }
                    }
                } else {
                    for (c, &b) in src.iter().enumerate() {
                        if b == b'-' || b == indet || b == 0 {
                            continue;
                        }
                        let m = col_map[c];
                        if m <= -2 {
                            let tc = (-m - 2) as u32;
                            entries.push((tc << 8) | (b as u32));
                            sig |= 1u64 << (tc & 63);
                        }
                    }
                }
                sig_chunk[dr] = sig;
                counts.push((entries.len() - start_len) as u32);
            }
            (counts, entries)
        };

        let chunk_outputs: Vec<(Vec<u32>, Vec<u32>)> = if dense_stride > 0 {
            if use_par {
                enc_dense
                    .par_chunks_mut(CHUNK * dense_stride)
                    .zip(sparse_sigs.par_chunks_mut(CHUNK))
                    .enumerate()
                    .map(|(ch, (dc, sc))| pack_chunk(ch, Some(dc), sc))
                    .collect()
            } else {
                enc_dense
                    .chunks_mut(CHUNK * dense_stride)
                    .zip(sparse_sigs.chunks_mut(CHUNK))
                    .enumerate()
                    .map(|(ch, (dc, sc))| pack_chunk(ch, Some(dc), sc))
                    .collect()
            }
        } else if use_par {
            sparse_sigs
                .par_chunks_mut(CHUNK)
                .enumerate()
                .map(|(ch, sc)| pack_chunk(ch, None, sc))
                .collect()
        } else {
            sparse_sigs
                .chunks_mut(CHUNK)
                .enumerate()
                .map(|(ch, sc)| pack_chunk(ch, None, sc))
                .collect()
        };

        let mut sparse_offsets = Vec::with_capacity(n + 1);
        sparse_offsets.push(0u32);
        let mut sparse_entries = Vec::with_capacity(total_sparse as usize);
        let mut acc_off = 0u32;
        for (counts, entries) in chunk_outputs {
            for cnt in counts {
                acc_off += cnt;
                sparse_offsets.push(acc_off);
            }
            sparse_entries.extend_from_slice(&entries);
        }
        debug_assert_eq!(sparse_entries.len(), total_sparse as usize);
        debug_assert_eq!(*sparse_offsets.last().unwrap() as usize, sparse_entries.len());

        Self {
            dense_stride,
            enc_dense,
            nz,
            has_sparse: true,
            sparse_offsets,
            sparse_entries,
            sparse_sigs,
        }
    }

    #[inline]
    pub(crate) fn as_c(&self) -> TrimalEncodedC {
        if self.has_sparse {
            TrimalEncodedC {
                dense: self.enc_dense.as_ptr(),
                dense_stride: self.dense_stride,
                nz: self.nz.as_ptr(),
                sparse_offsets: self.sparse_offsets.as_ptr(),
                sparse_entries: self.sparse_entries.as_ptr(),
                sparse_sigs: self.sparse_sigs.as_ptr(),
            }
        } else {
            TrimalEncodedC {
                dense: self.enc_dense.as_ptr(),
                dense_stride: self.dense_stride,
                nz: self.nz.as_ptr(),
                sparse_offsets: std::ptr::null(),
                sparse_entries: std::ptr::null(),
                sparse_sigs: std::ptr::null(),
            }
        }
    }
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

    let use_par = n >= 128 && n * aln.n_cols() >= 40_000;
    let enc = EncodedAlignment::build(aln, Some(order), use_par);
    let c_enc = enc.as_c();

    let batch = if use_par {
        rayon::current_num_threads().min(16) * 2
    } else {
        1
    };
    let mut covered = vec![false; n];
    let mut reps = Vec::with_capacity(n);
    let mut scratch = vec![0f32; batch * n];
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        if covered[start..end].iter().all(|&v| v) {
            continue;
        }
        let rows = &mut scratch[..(end - start) * n];
        let compute = |(offset, ids): (usize, &mut [f32])| {
            let i = start + offset;
            if !covered[i] && i + 1 < n {
                // SAFETY: c_enc points to immutable EncodedAlignment of length n;
                // ids[i+1..n] has exact length n - (i + 1).
                unsafe {
                    trimal_identity_range(
                        &c_enc,
                        i,
                        i + 1,
                        n,
                        ids.as_mut_ptr().add(i + 1),
                        std::ptr::null_mut(),
                    );
                }
            }
        };
        if batch == 1 {
            compute((0, &mut *rows));
        } else {
            rows.par_chunks_mut(n).enumerate().for_each(compute);
        }
        // A representative may cover another candidate within this batch.
        // Recheck before applying its row, since similarity is not transitive.
        for (offset, row) in rows.chunks(n).enumerate() {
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
    let enc = EncodedAlignment::build(aln, None, use_par);
    let c_enc = enc.as_c();

    let mut weight = vec![0.0f32; n * n];
    let mut ident = if need_ident {
        Some(vec![0.0f32; n * n])
    } else {
        None
    };

    if let Some(ref mut id_mat) = ident {
        let compute_row = |(i, (id_row, w_row)): (usize, (&mut [f32], &mut [f32]))| {
            if i + 1 < n {
                unsafe {
                    trimal_identity_range(
                        &c_enc,
                        i,
                        i + 1,
                        n,
                        id_row.as_mut_ptr().add(i + 1),
                        w_row.as_mut_ptr().add(i + 1),
                    );
                }
            }
        };
        if use_par {
            id_mat
                .par_chunks_mut(n)
                .zip(weight.par_chunks_mut(n))
                .enumerate()
                .for_each(compute_row);
        } else {
            id_mat
                .chunks_mut(n)
                .zip(weight.chunks_mut(n))
                .enumerate()
                .for_each(compute_row);
        }
        mirror_upper_to_lower(id_mat, n, use_par);
    } else {
        let compute_row = |(i, w_row): (usize, &mut [f32])| {
            if i + 1 < n {
                unsafe {
                    trimal_identity_range(
                        &c_enc,
                        i,
                        i + 1,
                        n,
                        std::ptr::null_mut(),
                        w_row.as_mut_ptr().add(i + 1),
                    );
                }
            }
        };
        if use_par {
            weight.par_chunks_mut(n).enumerate().for_each(compute_row);
        } else {
            weight.chunks_mut(n).enumerate().for_each(compute_row);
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

#[cfg(test)]
mod encoded_tests {
    use super::*;
    use crate::alignment::{Format, SeqType};

    fn make_aln(seq_type: SeqType, sequences: Vec<Vec<u8>>) -> Alignment {
        let n = sequences.len();
        let cols = sequences.first().map_or(0, Vec::len);
        let names: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        Alignment {
            filename: String::new(),
            seq_names: names.clone(),
            seq_headers: names,
            sequences,
            n_cols: cols,
            input_format: Format::Fasta,
            seq_type,
            col_map: (0..cols).collect(),
            seq_map: (0..n).collect(),
        }
    }

    fn naive_pair(a: &[u8], b: &[u8], indet: u8) -> (f32, f32) {
        let mut hit = 0u64;
        let mut dst = 0u64;
        for (&ca, &cb) in a.iter().zip(b.iter()) {
            let ea = if ca == b'-' || ca == indet { 0 } else { ca };
            let eb = if cb == b'-' || cb == indet { 0 } else { cb };
            if (ea | eb) != 0 {
                dst += 1;
                if ea == eb {
                    hit += 1;
                }
            }
        }
        let id = (hit as f32) / (dst as f32);
        let w = 100.0f32 - id * 100.0f32;
        (id, w)
    }

    fn assert_f32_bits_eq(got: f32, expected: f32, ctx: &str) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{ctx}: expected NaN, got {got}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ctx}: got {got} ({:#x}) != expected {expected} ({:#x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    fn verify_encoded(aln: &Alignment, expect_sparse: Option<bool>, label: &str) {
        let n = aln.n_seqs();
        let indet = aln.seq_type.indet_byte();
        for use_par in [false, true] {
            let enc = EncodedAlignment::build(aln, None, use_par);
            if let Some(sp) = expect_sparse {
                assert_eq!(enc.has_sparse, sp, "{label} use_par={use_par}");
            }
            let c_enc = enc.as_c();
            let mut id_both = vec![0.0f32; n];
            let mut w_both = vec![0.0f32; n];
            let mut id_only = vec![0.0f32; n];
            let mut w_only = vec![0.0f32; n];
            for i in 0..n {
                let len = n - (i + 1);
                if len == 0 {
                    continue;
                }
                unsafe {
                    trimal_identity_range(
                        &c_enc,
                        i,
                        i + 1,
                        n,
                        id_both.as_mut_ptr(),
                        w_both.as_mut_ptr(),
                    );
                    trimal_identity_range(
                        &c_enc,
                        i,
                        i + 1,
                        n,
                        id_only.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    trimal_identity_range(
                        &c_enc,
                        i,
                        i + 1,
                        n,
                        std::ptr::null_mut(),
                        w_only.as_mut_ptr(),
                    );
                }
                for off in 0..len {
                    let j = i + 1 + off;
                    let (exp_id, exp_w) = naive_pair(&aln.sequences[i], &aln.sequences[j], indet);
                    let ctx = format!("{label} par={use_par} ({i},{j})");
                    assert_f32_bits_eq(id_both[off], exp_id, &ctx);
                    assert_f32_bits_eq(w_both[off], exp_w, &ctx);
                    assert_f32_bits_eq(id_only[off], exp_id, &ctx);
                    assert_f32_bits_eq(w_only[off], exp_w, &ctx);
                }
            }
        }
    }

    #[test]
    fn encoded_identity_exact_dense_sparse_and_long() {
        let mut state = 42u32;
        let aa = b"ACDEFGHIKLMNPQRSTVWYX";
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as usize
        };

        // 1) Mixed dense prefix + sparse tail + all-gap columns + all-gap/indet sequences.
        let n = 160usize;
        let l = 600usize;
        let mut seqs = vec![vec![b'-'; l]; n];
        for r in 0..n {
            if r == 0 {
                continue; // all gaps
            }
            if r == 1 {
                seqs[r].fill(b'X'); // all indet
                continue;
            }
            // Dense cols 0..96
            for c in 0..96 {
                if next() % 4 != 0 {
                    seqs[r][c] = aa[next() % aa.len()];
                }
            }
            // All-gap cols 96..140 stay '-'
            // Sparse tail cols 140..600: keep occ = 1 (< N/64 = 2) on >300 tail cols
            let c1 = 140 + (r % (l - 140));
            seqs[r][c1] = aa[next() % aa.len()];
            let c2 = 140 + ((r + 170) % (l - 140));
            seqs[r][c2] = aa[next() % aa.len()];
        }
        let aln_mixed = make_aln(SeqType::Aa, seqs);
        verify_encoded(&aln_mixed, Some(true), "mixed_dense_sparse");

        // 2) Pure sparse tail (dense_stride == 0): N=200 -> thresh=3, occ<=2 stays sparse.
        let n_sp2 = 200usize;
        let mut sp_seqs2 = vec![vec![b'-'; 400]; n_sp2];
        for r in 0..n_sp2 {
            sp_seqs2[r][r] = aa[r % 20];
            sp_seqs2[r][(r + 1) % n_sp2] = aa[(r + 3) % 20];
        }
        let aln_pure_sparse = make_aln(SeqType::Aa, sp_seqs2);
        assert_eq!(EncodedAlignment::build(&aln_pure_sparse, None, false).dense_stride, 0);
        verify_encoded(&aln_pure_sparse, Some(true), "pure_sparse_zero_dense");

        // 3) Long dense alignment (> 255*32 = 8160 bytes) exercising multi-chunk AVX2 flush.
        let n_long = 12usize;
        let l_long = 9000usize;
        let mut long_seqs = vec![vec![b'-'; l_long]; n_long];
        for r in 0..n_long {
            for c in 0..l_long {
                let v = next() % 24;
                if v < 20 {
                    long_seqs[r][c] = aa[v];
                } else if v == 20 {
                    long_seqs[r][c] = b'X';
                }
            }
        }
        let aln_long = make_aln(SeqType::Aa, long_seqs);
        verify_encoded(&aln_long, Some(false), "long_multi_chunk_avx2");
    }
}

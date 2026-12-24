use crate::cuda::CudaBackend;
use crate::plink::{decode_a1_dosage, read_fam, FamEntry, PlinkData};
use crate::simd::syrk_block_f64;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::sync::Arc;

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
pub fn select_snps(
    plink: &PlinkData,
    autosome_only: bool,
    maf_min: f64,
) -> Vec<(usize, f64, f64)> {
    let n = plink.fam.len();
    let bps = plink.bed_bytes_per_snp;
    let mut selected = Vec::with_capacity(plink.bim.len());

    for (m, bim) in plink.bim.iter().enumerate() {
        if autosome_only && !bim.is_autosome {
            continue;
        }
        let row = &plink.bed_data[m * bps..(m + 1) * bps];
        let mut sum: u64 = 0;
        let mut cnt: u64 = 0;
        for i in 0..n {
            let code = (row[i >> 2] >> ((i & 3) * 2)) & 0x03;
            if code != 1 {
                sum += decode_a1_dosage(code) as u64;
                cnt += 1;
            }
        }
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

    // Track missingness only for SNPs that actually have at least one missing call.
    let mut missing_snp_rows: Vec<Vec<u64>> = Vec::new();
    let n_words_per_snp = (n + 63) / 64;
    let mut miss_counts_per_indiv = vec![0u64; n];
    let mut n_complete_snps: u64 = 0;

    // Process SNPs in chunks of BK = 256 (multiple of 8)
    const BK: usize = 256;
    let mut w_chunk = vec![0.0f64; n * BK];

    let use_cuda_streaming = cuda.map(|c| c.has_streaming_syrk()).unwrap_or(false);
    if use_cuda_streaming {
        cuda.unwrap().syrk_init_acc(n)?;
    }

    let mut offset = 0usize;
    while offset < m_used {
        let count = (m_used - offset).min(BK);
        let k_padded = (count + 7) & !7;
        // Zero tile region we will fill (especially padding lanes)
        for i in 0..n {
            let row_slice = &mut w_chunk[i * k_padded..(i + 1) * k_padded];
            row_slice[count..k_padded].fill(0.0);
        }

        for (local_k, &(m, mean_2p, inv_std)) in selected[offset..offset + count].iter().enumerate() {
            let row = &plink.bed_data[m * bps..(m + 1) * bps];
            let p = 0.5 * mean_2p;
            let var = 2.0 * p * (1.0 - p);
            let mut has_miss = false;
            let mut miss_bits: Option<Vec<u64>> = None;

            for i in 0..n {
                let code = (row[i >> 2] >> ((i & 3) * 2)) & 0x03;
                if code == 1 {
                    w_chunk[i * k_padded + local_k] = 0.0;
                    has_miss = true;
                    miss_counts_per_indiv[i] += 1;
                    let bits = miss_bits.get_or_insert_with(|| vec![0u64; n_words_per_snp]);
                    bits[i >> 6] |= 1u64 << (i & 63);
                } else {
                    let g = decode_a1_dosage(code) as f64;
                    let w = (g - mean_2p) * inv_std;
                    w_chunk[i * k_padded + local_k] = w;
                    if !grm_v1_diag {
                        // Exact difference between GCTA v2 diagonal (g^2 - (1+2p)g + 2p^2)/var
                        // and v1 diagonal (g - 2p)^2 / var = -(g - 2p) / var? No:
                        // (g^2 - (1+2p)g + 2p^2) - (g^2 - 4pg + 4p^2) = (2p - 1)g - 2p^2.
                        diag_adj[i] += ((2.0 * p - 1.0) * g - 2.0 * p * p) / var;
                    }
                }
            }
            if has_miss {
                missing_snp_rows.push(miss_bits.unwrap());
            } else {
                n_complete_snps += 1;
            }
        }

        if let Some(cu) = cuda {
            if use_cuda_streaming {
                cu.syrk_push_chunk(&w_chunk[..n * k_padded], n, k_padded)?;
            } else {
                cu.syrk_accum(&w_chunk[..n * k_padded], n, k_padded, &mut c_full)?;
            }
        } else {
            syrk_chunk_cpu(&w_chunk[..n * k_padded], n, k_padded, &mut c_full, n_threads, simd_level);
        }

        offset += count;
    }

    if use_cuda_streaming {
        cuda.unwrap().syrk_finalize(&mut c_full, n)?;
    }

    // Apply diagonal v2 adjustment if enabled (note: v1 vs v2 matches off-diagonal identically)
    if !grm_v1_diag {
        for i in 0..n {
            c_full[i * n + i] += diag_adj[i];
        }
    }

    // Compute exact pairwise counts N_ij using compact per-individual missing bitsets
    let n_miss_snps = missing_snp_rows.len();
    let mut grm = vec![0.0f64; n_tri];
    let mut counts = vec![0.0f32; n_tri];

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
        // Transpose missingness to per-individual bitsets over the missing SNPs only
        let w_indiv = (n_miss_snps + 63) / 64;
        let mut indiv_miss = vec![0u64; n * w_indiv];
        for (sm, bits) in missing_snp_rows.iter().enumerate() {
            let word_idx = sm >> 6;
            let bit_mask = 1u64 << (sm & 63);
            for (blk, &mask) in bits.iter().enumerate() {
                let mut msk = mask;
                while msk != 0 {
                    let tz = msk.trailing_zeros() as usize;
                    let i = blk * 64 + tz;
                    if i < n {
                        indiv_miss[i * w_indiv + word_idx] |= bit_mask;
                    }
                    msk &= msk - 1;
                }
            }
        }

        let m_used_u64 = m_used as u64;
        let indiv_miss_arc = Arc::new(indiv_miss);
        let c_ref = &c_full;
        let threads = n_threads.max(1).min(n);

        if threads <= 1 {
            fill_grm_with_counts(0, n, n, w_indiv, m_used_u64, n_complete_snps, &indiv_miss_arc, c_ref, &mut grm, &mut counts);
        } else {
            // Split lower triangle rows evenly by work (i+1 elements per row)
            let total_elems = n_tri;
            let mut ranges = Vec::with_capacity(threads);
            let mut cur_start = 0usize;
            for t in 0..threads {
                let target = total_elems * (t + 1) / threads;
                let mut r_end = cur_start;
                while r_end < n && (r_end * (r_end + 1) / 2) < target {
                    r_end += 1;
                }
                if t == threads - 1 {
                    r_end = n;
                }
                if r_end > cur_start {
                    ranges.push((cur_start, r_end));
                    cur_start = r_end;
                }
            }

            std::thread::scope(|s| {
                let grm_ptr = grm.as_mut_ptr() as usize;
                let cnt_ptr = counts.as_mut_ptr() as usize;
                for (r0, r1) in ranges {
                    let im = Arc::clone(&indiv_miss_arc);
                    s.spawn(move || {
                        for i in r0..r1 {
                            let base = i * (i + 1) / 2;
                            let im_i = &im[i * w_indiv..(i + 1) * w_indiv];
                            let ci = &c_ref[i * n..i * n + i + 1];
                            for j in 0..=i {
                                let nij = if i == j {
                                    let mut mc = 0u64;
                                    for ww in 0..w_indiv {
                                        mc += im_i[ww].count_ones() as u64;
                                    }
                                    m_used_u64 - mc
                                } else {
                                    let im_j = &im[j * w_indiv..(j + 1) * w_indiv];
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
                    });
                }
            });
        }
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

fn syrk_chunk_cpu(
    w: &[f64],
    n: usize,
    k_padded: usize,
    c: &mut [f64],
    n_threads: usize,
    simd_level: i32,
) {
    const BM: usize = 64;
    if n_threads <= 1 || n <= BM {
        syrk_block_f64(w, k_padded, k_padded, 0, n, 0, n, c, n, simd_level);
        return;
    }

    // Build list of lower-triangular row-stripe jobs (each thread writes disjoint rows of C)
    let mut row_ranges = Vec::new();
    let threads = n_threads.min((n + 3) / 4).max(1);
    let total_work = n * (n + 1) / 2;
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
            row_ranges.push((cur, end));
            cur = end;
        }
    }

    let c_ptr = c.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for (i0, i1) in row_ranges {
            s.spawn(move || {
                // Process in column blocks for cache locality
                let c_mut = unsafe { std::slice::from_raw_parts_mut(c_ptr as *mut f64, n * n) };
                let mut j0 = 0usize;
                while j0 < i1 {
                    let j1 = (j0 + BM).min(i1);
                    syrk_block_f64(w, k_padded, k_padded, i0, i1, j0, j1, c_mut, n, simd_level);
                    j0 = j1;
                }
            });
        }
    });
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

fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xedb8_8320;
            } else {
                c >>= 1;
            }
        }
    }
    !c
}

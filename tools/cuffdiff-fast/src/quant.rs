// Equivalence-class builder, SIMD EM abundance estimation, deterministic bootstrap
// assignment-uncertainty variance, and optional batched CUDA dispatch.

use std::collections::HashMap;
use std::path::Path;
use std::thread;

use crate::bias::{FragBiasModel, GenomeFasta};
use crate::cuda_shim::CudaBackend;
use crate::cxb::SampleAbundance;
use crate::gtf::{RefTranscript, Reference};
use crate::sam_bam::{load_alignments, Alignment, AlignmentStore};

extern "C" {
    pub fn cuffdiff_simd_select_mode(requested: i32) -> i32;
    pub fn cuffdiff_simd_active_name() -> *const std::os::raw::c_char;
    pub fn cuffdiff_simd_em_locus(
        n_tx: u32,
        n_ec: u32,
        eff_len: *const f64,
        ec_counts: *const f64,
        ec_offsets: *const u32,
        ec_tx_idx: *const u32,
        max_iter: u32,
        tol: f64,
        out_alpha: *mut f64,
        out_counts: *mut f64,
        scratch: *mut f64,
    ) -> i32;
    pub fn cuffdiff_simd_js_distance(n: u32, p: *const f64, q: *const f64) -> f64;
    pub fn cuffdiff_simd_mean_var(
        n: u32,
        vals: *const f64,
        out_mean: *mut f64,
        out_var: *mut f64,
    );
}

pub fn select_simd(mode_str: &str) -> Result<String, String> {
    let code = match mode_str {
        "auto" => 0,
        "scalar" => 1,
        "avx2" => 2,
        "avx512" => 3,
        other => return Err(format!("unknown --simd mode: {other} (expected auto|avx512|avx2|scalar)")),
    };
    unsafe {
        cuffdiff_simd_select_mode(code);
        let p = cuffdiff_simd_active_name();
        Ok(std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned())
    }
}

#[derive(Clone, Debug)]
pub struct QuantConfig {
    pub library_type: String,
    pub frag_len_mean: f64,
    pub frag_len_std: f64,
    pub max_mle_iterations: u32,
    pub min_intron: u32,
    pub max_intron: u32,
    pub no_eff_len_correction: bool,
    pub no_length_correction: bool,
    pub num_frag_count_draws: u32,
    pub seed: u64,
    pub num_threads: usize,
    pub em_tol: f64,
}

#[derive(Clone, Debug)]
pub struct LocusEC {
    pub eff_len: Vec<f64>,
    pub ec_counts: Vec<f64>,
    pub ec_offsets: Vec<u32>,
    pub ec_tx_idx: Vec<u32>,
}

/// Truncated-normal expected effective transcript length (matching Cufflinks v2.2.1):
/// computes E[max(1, tx_len - l + 1) | 1 <= l <= tx_len] for l ~ N(mu, sigma).
fn effective_length(tx_len: f64, mu: f64, sigma: f64) -> f64 {
    if tx_len <= 1.0 {
        return 1.0;
    }
    if sigma <= 1e-6 {
        return (tx_len - mu + 1.0).max(1.0);
    }
    // 32-point midpoint quadrature over [lo, hi] covering +/- 4 sigma clipped to [1, tx_len].
    let lo = (mu - 4.0 * sigma).max(1.0);
    let hi = (mu + 4.0 * sigma).min(tx_len);
    if hi <= lo {
        return 1.0;
    }
    const N: usize = 32;
    let dx = (hi - lo) / N as f64;
    let inv_s2 = 0.5 / (sigma * sigma);
    let mut wsum = 0.0;
    let mut lsum = 0.0;
    for i in 0..N {
        let l = lo + (i as f64 + 0.5) * dx;
        let z = l - mu;
        let w = (-z * z * inv_s2).exp();
        wsum += w;
        lsum += w * (tx_len - l + 1.0);
    }
    if wsum > 0.0 {
        (lsum / wsum).max(1.0)
    } else {
        (tx_len - mu + 1.0).max(1.0)
    }
}

fn tx_is_compatible(
    tx: &RefTranscript,
    tx_introns: &[(u32, u32)],
    exons: &[(u32, u32)],
    aln: &Alignment,
    lib_type: &str,
) -> bool {
    if exons.is_empty() {
        return false;
    }
    let (tx_start, tx_end) = tx.span();
    if aln.start + 2 < tx_start || aln.end > tx_end + 2 {
        return false;
    }

    // Optional strand check for stranded libraries.
    if tx.strand == '+' || tx.strand == '-' {
        let is_read2 = (aln.flags & 0x80) != 0;
        let is_rev = (aln.flags & 0x10) != 0;
        let inferred = match lib_type {
            "fr-firststrand" => {
                if is_read2 {
                    if is_rev { '-' } else { '+' }
                } else {
                    if is_rev { '+' } else { '-' }
                }
            }
            "fr-secondstrand" => {
                if is_read2 {
                    if is_rev { '+' } else { '-' }
                } else {
                    if is_rev { '-' } else { '+' }
                }
            }
            "ff-firststrand" => {
                if is_rev { '+' } else { '-' }
            }
            "ff-secondstrand" => {
                if is_rev { '-' } else { '+' }
            }
            _ => '.',
        };
        if inferred != '.' && inferred != tx.strand {
            return false;
        }
    }

    // Every exon block of the alignment must overlap transcript exons.
    let mut ti = 0usize;
    for &(as_, ae) in exons {
        while ti < tx.exons.len() && tx.exons[ti].1 <= as_ {
            ti += 1;
        }
        if ti >= tx.exons.len() {
            return false;
        }
        let (ts, te) = tx.exons[ti];
        // Allow up to 2 bp boundary overhang on terminal blocks.
        if as_ + 2 < ts || ae > te + 2 {
            // Check if this exon block bridges only an intron? If it extends into an intron significantly, reject.
            let ov = ae.min(te).saturating_sub(as_.max(ts));
            if ov + 4 < ae.saturating_sub(as_) {
                return false;
            }
        }
    }

    // Every splice junction of the alignment must match an exact intron of the transcript.
    if exons.len() >= 2 {
        for w in exons.windows(2) {
            let j_s = w[0].1;
            let j_e = w[1].0;
            if j_e <= j_s {
                continue;
            }
            if !tx_introns.contains(&(j_s, j_e)) {
                return false;
            }
        }
    }
    true
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn uniform01(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64) * (1.0 / 9007199254740992.0)
}

fn std_normal(state: &mut u64) -> f64 {
    let u1 = uniform01(state).max(1e-12);
    let u2 = uniform01(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn compute_boot_var_cpu(
    locus_idx: usize,
    ec: &LocusEC,
    alpha: &[f64],
    point_counts: &[f64],
    max_iter: u32,
    tol: f64,
    n_boot: u32,
    seed: u64,
) -> Vec<f64> {
    let n_tx = ec.eff_len.len();
    let mut out = vec![0.0; n_tx];
    if n_tx <= 1 || n_boot == 0 {
        return out;
    }
    let has_ambig = (0..ec.ec_counts.len()).any(|e| {
        ec.ec_counts[e] > 0.0 && (ec.ec_offsets[e + 1] - ec.ec_offsets[e]) > 1
    });
    if !has_ambig {
        return out;
    }

    let inv_len: Vec<f64> = ec.eff_len.iter().map(|&l| 1.0 / l.max(1.0)).collect();
    let mut sum = vec![0.0; n_tx];
    let mut sum2 = vec![0.0; n_tx];
    let mut b_alpha = vec![0.0; n_tx];
    let mut b_counts = vec![0.0; n_tx];
    let mut new_alpha = vec![0.0; n_tx];
    let mut rng = seed ^ ((locus_idx as u64).wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(0x517cc1b727220a95));
    let boot_iters = max_iter.min(60);

    for _ in 0..n_boot {
        b_alpha.copy_from_slice(alpha);
        for bi in 0..boot_iters {
            b_counts.fill(0.0);
            for e in 0..ec.ec_counts.len() {
                let c = ec.ec_counts[e];
                if c <= 0.0 {
                    continue;
                }
                let beg = ec.ec_offsets[e] as usize;
                let end = ec.ec_offsets[e + 1] as usize;
                let k = end - beg;
                if k == 0 {
                    continue;
                }
                let bc = if bi == 0 {
                    (c + c.sqrt() * std_normal(&mut rng)).max(0.0)
                } else {
                    c
                };
                if k == 1 {
                    b_counts[ec.ec_tx_idx[beg] as usize] += bc;
                    continue;
                }
                let mut denom = 0.0;
                for &tx in &ec.ec_tx_idx[beg..end] {
                    denom += b_alpha[tx as usize];
                }
                if denom <= 0.0 {
                    continue;
                }
                let scale = bc / denom;
                for &tx in &ec.ec_tx_idx[beg..end] {
                    b_counts[tx as usize] += b_alpha[tx as usize] * scale;
                }
            }
            let mut z = 0.0;
            for t in 0..n_tx {
                let v = b_counts[t] * inv_len[t];
                new_alpha[t] = v;
                z += v;
            }
            if z <= 0.0 {
                break;
            }
            let inv_z = 1.0 / z;
            let mut max_diff = 0.0_f64;
            for t in 0..n_tx {
                let na = new_alpha[t] * inv_z;
                let d = (na - b_alpha[t]).abs();
                if d > max_diff {
                    max_diff = d;
                }
                b_alpha[t] = na;
            }
            if max_diff <= tol * 10.0 && bi >= 1 {
                break;
            }
        }
        for t in 0..n_tx {
            let c = b_counts[t];
            sum[t] += c;
            sum2[t] += c * c;
        }
    }

    let inv_n = 1.0 / n_boot as f64;
    for t in 0..n_tx {
        let mean = sum[t] * inv_n;
        let var = (sum2[t] * inv_n) - (mean * mean);
        out[t] = (var - point_counts[t]).max(0.0);
    }
    out
}

pub fn build_sample_loci(
    reference: &Reference,
    store: &AlignmentStore,
    cfg: &QuantConfig,
    bias_fasta: Option<&GenomeFasta>,
) -> (Vec<LocusEC>, f64, f64, f64) {
    // Use configured transcriptomic fragment length distribution rather than raw SAM TLEN,
    // because TLEN includes introns on spliced RNA-seq alignments.
    let frag_mean = cfg.frag_len_mean;
    let frag_std = cfg.frag_len_std;

    // Pre-index transcript introns once.
    let tx_introns: Vec<Vec<(u32, u32)>> = reference.transcripts.iter().map(|t| t.introns()).collect();

    // Group alignments by chrom_id and sort by start position for fast sweep.
    let mut by_chrom: Vec<Vec<usize>> = vec![Vec::new(); store.chrom_names.len()];
    for (ai, aln) in store.alignments.iter().enumerate() {
        by_chrom[aln.chrom_id as usize].push(ai);
    }
    for v in &mut by_chrom {
        v.sort_unstable_by_key(|&ai| store.alignments[ai].start);
    }

    // Group genes by chrom_id.
    let mut genes_by_chrom: HashMap<u32, Vec<usize>> = HashMap::new();
    for (gi, g) in reference.genes.iter().enumerate() {
        if let Some(&cid) = store.chrom_map.get(&g.chrom) {
            genes_by_chrom.entry(cid).or_default().push(gi);
        }
    }

    let mut loci: Vec<LocusEC> = reference
        .genes
        .iter()
        .map(|g| {
            let eff_len: Vec<f64> = g
                .tx_indices
                .iter()
                .map(|&ti| {
                    let raw = reference.transcripts[ti].length() as f64;
                    if cfg.no_length_correction {
                        1000.0
                    } else if cfg.no_eff_len_correction {
                        raw.max(1.0)
                    } else {
                        effective_length(raw, frag_mean, frag_std)
                    }
                })
                .collect();
            LocusEC {
                eff_len,
                ec_counts: Vec::new(),
                ec_offsets: vec![0],
                ec_tx_idx: Vec::new(),
            }
        })
        .collect();

    let mut compatible_fragments = 0.0_f64;
    let mut bias_model = bias_fasta.map(|_| FragBiasModel::new());
    let mut tx_compat_mass = if bias_fasta.is_some() {
        vec![0.0_f64; reference.transcripts.len()]
    } else {
        Vec::new()
    };

    // Reusable scratch maps across all loci on all chromosomes to cut heap churn.
    let mut frag_compat: HashMap<u64, (u64, f64, bool)> = HashMap::new();
    let mut frag_compat_big: HashMap<u64, (Vec<u32>, f64)> = HashMap::new();
    let mut ec_map: HashMap<u64, f64> = HashMap::new();
    let mut ec_map_big: HashMap<Vec<u32>, f64> = HashMap::new();
    let mut sorted_bm: Vec<(u64, f64)> = Vec::new();
    let mut sorted_big: Vec<(Vec<u32>, f64)> = Vec::new();

    for (&cid, g_indices) in &genes_by_chrom {
        let alns = &by_chrom[cid as usize];
        if alns.is_empty() {
            continue;
        }
        let chrom_seq = bias_fasta.and_then(|fa| fa.chrom_seq(&store.chrom_names[cid as usize]));
        let mut cursor = 0usize;
        for &gi in g_indices {
            let g = &reference.genes[gi];
            let n_tx = g.tx_indices.len();
            if n_tx == 0 {
                continue;
            }
            while cursor < alns.len() && store.alignments[alns[cursor]].end <= g.start {
                cursor += 1;
            }
            frag_compat.clear();
            frag_compat_big.clear();
            let use_bitmask = n_tx <= 64;

            let mut idx = cursor;
            while idx < alns.len() {
                let ai = alns[idx];
                let aln = &store.alignments[ai];
                if aln.start >= g.end {
                    break;
                }
                idx += 1;
                if aln.end <= g.start {
                    continue;
                }
                let ex = store.aln_exons(aln);
                let w = 1.0 / (aln.nh.max(1) as f64);

                if use_bitmask {
                    let mut mask = 0u64;
                    for (local_t, &ti) in g.tx_indices.iter().enumerate() {
                        if tx_is_compatible(
                            &reference.transcripts[ti],
                            &tx_introns[ti],
                            ex,
                            aln,
                            &cfg.library_type,
                        ) {
                            mask |= 1u64 << local_t;
                        }
                    }
                    if mask == 0 {
                        continue;
                    }
                    if let (Some(ref mut bm), Some(seq)) = (&mut bias_model, chrom_seq) {
                        let is_minus = (aln.flags & 0x10) != 0;
                        let is_pe = (aln.flags & 0x1) != 0;
                        let anchor = if is_minus { aln.end } else { aln.start };
                        let bw = if is_pe { 0.5 * w } else { w };
                        bm.add_observed_genomic(seq, anchor, is_minus, bw);
                    }
                    let is_pe = (aln.flags & 0x1) != 0;
                    if is_pe {
                        let e = frag_compat.entry(aln.qname_hash).or_insert((mask, w, false));
                        if !e.2 {
                            e.0 &= mask;
                            e.2 = true;
                        } else {
                            let inter = e.0 & mask;
                            if inter != 0 {
                                e.0 = inter;
                            }
                        }
                    } else {
                        let key = aln.qname_hash ^ (ai as u64).wrapping_mul(0x9e3779b97f4a7c15);
                        frag_compat.insert(key, (mask, w, true));
                    }
                } else {
                    let mut hits = Vec::new();
                    for (local_t, &ti) in g.tx_indices.iter().enumerate() {
                        if tx_is_compatible(
                            &reference.transcripts[ti],
                            &tx_introns[ti],
                            ex,
                            aln,
                            &cfg.library_type,
                        ) {
                            hits.push(local_t as u32);
                        }
                    }
                    if hits.is_empty() {
                        continue;
                    }
                    if let (Some(ref mut bm), Some(seq)) = (&mut bias_model, chrom_seq) {
                        let is_minus = (aln.flags & 0x10) != 0;
                        let is_pe = (aln.flags & 0x1) != 0;
                        let anchor = if is_minus { aln.end } else { aln.start };
                        let bw = if is_pe { 0.5 * w } else { w };
                        bm.add_observed_genomic(seq, anchor, is_minus, bw);
                    }
                    let is_pe = (aln.flags & 0x1) != 0;
                    let key = if is_pe {
                        aln.qname_hash
                    } else {
                        aln.qname_hash ^ (ai as u64).wrapping_mul(0x9e3779b97f4a7c15)
                    };
                    if let Some(e) = frag_compat_big.get_mut(&key) {
                        if is_pe {
                            let mut inter = Vec::new();
                            for &t in &e.0 {
                                if hits.binary_search(&t).is_ok() {
                                    inter.push(t);
                                }
                            }
                            if !inter.is_empty() {
                                e.0 = inter;
                            }
                        }
                    } else {
                        frag_compat_big.insert(key, (hits, w));
                    }
                }
            }

            ec_map.clear();
            ec_map_big.clear();

            if use_bitmask {
                for (_qh, &(mask, w, _)) in &frag_compat {
                    if mask != 0 {
                        *ec_map.entry(mask).or_insert(0.0) += w;
                        compatible_fragments += w;
                    }
                }
                sorted_bm.clear();
                sorted_bm.extend(ec_map.iter().map(|(&m, &c)| (m, c)));
                sorted_bm.sort_unstable_by_key(|&(m, _)| m);
                let loc = &mut loci[gi];
                let has_bias = bias_fasta.is_some();
                for &(mask, c) in &sorted_bm {
                    loc.ec_counts.push(c);
                    let mut m = mask;
                    let k = m.count_ones() as f64;
                    let share = if has_bias && k > 0.0 { c / k } else { 0.0 };
                    while m != 0 {
                        let tz = m.trailing_zeros();
                        loc.ec_tx_idx.push(tz);
                        if has_bias {
                            tx_compat_mass[g.tx_indices[tz as usize]] += share;
                        }
                        m &= m - 1;
                    }
                    loc.ec_offsets.push(loc.ec_tx_idx.len() as u32);
                }
            } else {
                for (_, (hits, w)) in &frag_compat_big {
                    if !hits.is_empty() {
                        *ec_map_big.entry(hits.clone()).or_insert(0.0) += *w;
                        compatible_fragments += *w;
                    }
                }
                sorted_big.clear();
                sorted_big.extend(ec_map_big.iter().map(|(h, &c)| (h.clone(), c)));
                sorted_big.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                let loc = &mut loci[gi];
                let has_bias = bias_fasta.is_some();
                for (hits, c) in sorted_big.drain(..) {
                    loc.ec_counts.push(c);
                    if has_bias && !hits.is_empty() {
                        let share = c / (hits.len() as f64);
                        for &tz in &hits {
                            tx_compat_mass[g.tx_indices[tz as usize]] += share;
                        }
                    }
                    loc.ec_tx_idx.extend_from_slice(&hits);
                    loc.ec_offsets.push(loc.ec_tx_idx.len() as u32);
                }
            }
        }
    }

    // Apply fragment sequence bias correction (-b / --frag-bias-correct) to effective lengths.
    if let (Some(fa), Some(mut bm)) = (bias_fasta, bias_model) {
        let mut tx_seqs: Vec<Option<Vec<u8>>> = vec![None; reference.transcripts.len()];
        for (ti, tx) in reference.transcripts.iter().enumerate() {
            let m = tx_compat_mass[ti];
            if m > 0.0 {
                if let Some(seq) = fa.transcript_seq(tx) {
                    bm.add_expected_transcript(&seq, m);
                    tx_seqs[ti] = Some(seq);
                }
            }
        }
        bm.finalize();
        if bm.active {
            for (gi, g) in reference.genes.iter().enumerate() {
                let loc = &mut loci[gi];
                for (lt, &ti) in g.tx_indices.iter().enumerate() {
                    let seq_opt = match tx_seqs[ti].take() {
                        Some(s) => Some(s),
                        None => fa.transcript_seq(&reference.transcripts[ti]),
                    };
                    if let Some(seq) = seq_opt {
                        let bf = bm.transcript_bias_factor(&seq);
                        loc.eff_len[lt] = (loc.eff_len[lt] * bf).max(1.0);
                    }
                }
            }
        }
    }

    (loci, compatible_fragments, frag_mean, frag_std)
}

pub fn solve_loci_cpu(
    loci: &[LocusEC],
    cfg: &QuantConfig,
    seed_offset: u64,
) -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = loci.len();
    let threads = cfg.num_threads.max(1).min(n.max(1));
    let chunk = (n + threads - 1) / threads;
    let mut results: Vec<Option<(Vec<f64>, Vec<f64>, Vec<f64>)>> = (0..n).map(|_| None).collect();

    if threads <= 1 || n < 32 {
        for (i, ec) in loci.iter().enumerate() {
            results[i] = Some(solve_one_cpu(i, ec, cfg, seed_offset));
        }
    } else {
        let mut slices: Vec<Vec<(usize, (Vec<f64>, Vec<f64>, Vec<f64>))>> = Vec::with_capacity(threads);
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..threads {
                let beg = t * chunk;
                let end = (beg + chunk).min(n);
                if beg >= end {
                    continue;
                }
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(end - beg);
                    for i in beg..end {
                        local.push((i, solve_one_cpu(i, &loci[i], cfg, seed_offset)));
                    }
                    local
                }));
            }
            for h in handles {
                slices.push(h.join().unwrap());
            }
        });
        for v in slices {
            for (i, r) in v {
                results[i] = Some(r);
            }
        }
    }

    results.into_iter().map(|o| o.unwrap()).collect()
}

fn solve_one_cpu(
    idx: usize,
    ec: &LocusEC,
    cfg: &QuantConfig,
    seed_offset: u64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_tx = ec.eff_len.len();
    let mut alpha = vec![0.0; n_tx];
    let mut counts = vec![0.0; n_tx];
    let mut scratch = vec![0.0; 2 * n_tx];
    let n_ec = ec.ec_counts.len();

    if n_tx > 0 {
        unsafe {
            cuffdiff_simd_em_locus(
                n_tx as u32,
                n_ec as u32,
                ec.eff_len.as_ptr(),
                ec.ec_counts.as_ptr(),
                ec.ec_offsets.as_ptr(),
                ec.ec_tx_idx.as_ptr(),
                cfg.max_mle_iterations,
                cfg.em_tol,
                alpha.as_mut_ptr(),
                counts.as_mut_ptr(),
                scratch.as_mut_ptr(),
            );
        }
    }

    let boot_var = compute_boot_var_cpu(
        idx,
        ec,
        &alpha,
        &counts,
        cfg.max_mle_iterations,
        cfg.em_tol,
        cfg.num_frag_count_draws,
        cfg.seed.wrapping_add(seed_offset),
    );
    (alpha, counts, boot_var)
}

pub fn solve_samples_gpu(
    all_loci: &[Vec<LocusEC>],
    cfg: &QuantConfig,
    cuda: &CudaBackend,
) -> Result<Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>>, i32> {
    // Flatten ALL (sample, locus) jobs into a single batched GPU launch.
    let mut locus_tx_off = vec![0u32];
    let mut locus_ec_off = vec![0u32];
    let mut eff_len = Vec::new();
    let mut ec_counts = Vec::new();
    let mut ec_offsets = Vec::new();
    let mut ec_tx_idx = Vec::new();

    for sample_loci in all_loci {
        for loc in sample_loci {
            let tx_base = eff_len.len() as u32;
            eff_len.extend_from_slice(&loc.eff_len);
            let n_ec = loc.ec_counts.len();
            let nnz_base = ec_tx_idx.len() as u32;
            for e in 0..n_ec {
                ec_offsets.push(nnz_base + loc.ec_offsets[e]);
                ec_counts.push(loc.ec_counts[e]);
            }
            for &tx in &loc.ec_tx_idx {
                ec_tx_idx.push(tx_base + tx);
            }
            locus_tx_off.push(eff_len.len() as u32);
            locus_ec_off.push(ec_counts.len() as u32);
        }
    }
    ec_offsets.push(ec_tx_idx.len() as u32);

    let n_loci = (locus_tx_off.len() - 1) as u32;
    let total_tx = eff_len.len() as u32;
    let total_ec = ec_counts.len() as u32;
    let total_nnz = ec_tx_idx.len() as u32;

    let mut out_alpha = vec![0.0; eff_len.len()];
    let mut out_counts = vec![0.0; eff_len.len()];
    let mut out_boot_var = vec![0.0; eff_len.len()];

    cuda.em_batch(
        n_loci,
        total_tx,
        total_ec,
        total_nnz,
        &locus_tx_off,
        &locus_ec_off,
        &eff_len,
        &ec_counts,
        &ec_offsets,
        &ec_tx_idx,
        cfg.max_mle_iterations,
        cfg.em_tol,
        cfg.num_frag_count_draws,
        cfg.seed,
        &mut out_alpha,
        &mut out_counts,
        &mut out_boot_var,
    )?;

    let mut out = Vec::with_capacity(all_loci.len());
    let mut pos = 0usize;
    for sample_loci in all_loci {
        let mut s_out = Vec::with_capacity(sample_loci.len());
        for loc in sample_loci {
            let n = loc.eff_len.len();
            s_out.push((
                out_alpha[pos..pos + n].to_vec(),
                out_counts[pos..pos + n].to_vec(),
                out_boot_var[pos..pos + n].to_vec(),
            ));
            pos += n;
        }
        out.push(s_out);
    }
    Ok(out)
}

pub fn assemble_sample_abundance(
    reference: &Reference,
    loci: &[LocusEC],
    solved: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
    total_mapped_fragments: f64,
    compatible_fragments: f64,
    frag_mean: f64,
    frag_std: f64,
) -> SampleAbundance {
    let n_tx = reference.transcripts.len();
    let n_genes = reference.genes.len();
    let mut tx_eff_len = vec![1.0; n_tx];
    let mut tx_counts = vec![0.0; n_tx];
    let mut tx_boot_var = vec![0.0; n_tx];
    let mut gene_counts = vec![0.0; n_genes];
    let mut gene_boot_var = vec![0.0; n_genes];

    for (gi, loc) in loci.iter().enumerate() {
        let g = &reference.genes[gi];
        let (_, ref counts, ref bvar) = solved[gi];
        let mut g_cnt = 0.0;
        let mut g_var = 0.0;
        for (lt, &ti) in g.tx_indices.iter().enumerate() {
            tx_eff_len[ti] = loc.eff_len[lt];
            tx_counts[ti] = counts[lt];
            tx_boot_var[ti] = bvar[lt];
            g_cnt += counts[lt];
            g_var += bvar[lt];
        }
        gene_counts[gi] = g_cnt;
        gene_boot_var[gi] = g_var;
    }

    SampleAbundance {
        gtf_hash: reference.gtf_hash,
        total_mapped_fragments,
        compatible_fragments,
        frag_len_mean: frag_mean,
        frag_len_std: frag_std,
        tx_eff_len,
        tx_counts,
        tx_boot_var,
        gene_counts,
        gene_boot_var,
    }
}

pub fn load_or_build_sample(
    path: &Path,
    reference: &Reference,
    cfg: &QuantConfig,
    bias_fasta: Option<&GenomeFasta>,
) -> Result<(Option<(Vec<LocusEC>, f64, f64, f64, f64)>, Option<SampleAbundance>), String> {
    if SampleAbundance::is_cxb_file(path) {
        let ab = SampleAbundance::read_cxb(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if ab.tx_counts.len() != reference.transcripts.len() {
            return Err(format!(
                "CXB {} has {} transcripts, GTF has {}",
                path.display(),
                ab.tx_counts.len(),
                reference.transcripts.len()
            ));
        }
        return Ok((None, Some(ab)));
    }
    let store = load_alignments(path, cfg.min_intron, cfg.max_intron)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let total_mapped = store.total_mapped_fragments;
    let (loci, compat, fmean, fstd) = build_sample_loci(reference, &store, cfg, bias_fasta);
    Ok((Some((loci, total_mapped, compat, fmean, fstd)), None))
}

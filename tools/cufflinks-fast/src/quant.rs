// Compatibility equivalence-class construction + batched EM quantification.
// Dispatches to C11 AVX-512/AVX2/scalar SIMD or optional CUDA Driver API shim.

use std::collections::HashMap;
use std::os::raw::c_char;

use crate::assemble::Locus;
use crate::cuda_shim::CudaBackend;
use crate::output::TranscriptResult;
use crate::sam_bam::{read_introns, read_introns_into, AlignmentStore};

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

extern "C" {
    pub fn cufflinks_simd_select_mode(requested: i32) -> i32;
    pub fn cufflinks_simd_active_name() -> *const c_char;
    pub fn cufflinks_simd_em_locus(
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
}

pub fn active_simd_name() -> String {
    unsafe {
        let p = cufflinks_simd_active_name();
        if p.is_null() {
            "scalar".to_string()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub struct QuantConfig {
    pub threads: usize,
    pub frag_len_mean: f64,
    pub frag_len_std: f64,
    pub max_mle_iterations: u32,
    pub tol: f64,
    pub min_isoform_frac: f64,
    pub no_effective_length_correction: bool,
    pub no_length_correction: bool,
    pub multi_read_correct: bool,
    pub filter_minor_isoforms: bool,
}

struct LocusProblem {
    eff_len: Vec<f64>,
    tx_len: Vec<u32>,
    ec_counts: Vec<f64>,
    ec_offsets: Vec<u32>,
    ec_tx_idx: Vec<u32>,
}

const OVERHANG_TOL: u32 = 8;

#[inline]
fn exon_overlaps(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Map a genomic coordinate inside a transcript's exons to spliced transcript coordinate.
fn genomic_to_tx_pos(pos: u32, tx_exons: &[(u32, u32)]) -> Option<u32> {
    let mut acc = 0u32;
    for &(s, e) in tx_exons {
        if pos >= s && pos <= e {
            return Some(acc + (pos - s));
        }
        acc += e.saturating_sub(s);
    }
    None
}

fn paired_tx_frag_len(
    s1: u32,
    e1: u32,
    s2: u32,
    e2: u32,
    tx_exons: &[(u32, u32)],
) -> Option<u32> {
    let gs = s1.min(s2);
    let ge = e1.max(e2);
    let ts = genomic_to_tx_pos(gs, tx_exons)?;
    let te = genomic_to_tx_pos(ge, tx_exons)?;
    if te >= ts {
        Some(te - ts)
    } else {
        None
    }
}

fn is_compatible_read(
    read_exons: &[(u32, u32)],
    read_introns: &[(u32, u32)],
    tx_exons: &[(u32, u32)],
    tx_introns: &[(u32, u32)],
) -> bool {
    if read_exons.is_empty() || tx_exons.is_empty() {
        return false;
    }
    let rs = read_exons[0].0;
    let re = read_exons.last().unwrap().1;
    let ts = tx_exons[0].0;
    let te = tx_exons.last().unwrap().1;
    if rs + OVERHANG_TOL < ts || re > te.saturating_add(OVERHANG_TOL) {
        return false;
    }
    // Every intron in the read must exactly match an intron in the transcript.
    for ri in read_introns {
        if !tx_introns.contains(ri) {
            return false;
        }
    }
    // Every exon block of the read must overlap a transcript exon (no intron-only retention).
    for &rexb in read_exons {
        if !tx_exons.iter().any(|&texb| exon_overlaps(rexb, texb)) {
            return false;
        }
        // Reject reads that spill deeply into an intron.
        for &(is, ie) in tx_introns {
            if rexb.0 < ie && rexb.1 > is {
                let ov = rexb.1.min(ie).saturating_sub(rexb.0.max(is));
                if ov > OVERHANG_TOL {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn add_ec(ec_map: &mut HashMap<Vec<u32>, f64>, key: &[u32], w: f64) {
    if let Some(v) = ec_map.get_mut(key) {
        *v += w;
    } else {
        ec_map.insert(key.to_vec(), w);
    }
}

#[inline]
fn add_ec_owned(ec_map: &mut HashMap<Vec<u32>, f64>, key: Vec<u32>, w: f64) {
    if let Some(v) = ec_map.get_mut(key.as_slice()) {
        *v += w;
    } else {
        ec_map.insert(key, w);
    }
}

fn build_locus_problem(
    store: &AlignmentStore,
    locus: &Locus,
    cfg: &QuantConfig,
    multi_rescue: Option<(f64, &HashMap<u64, f64>)>,
) -> LocusProblem {
    let n_tx = locus.transcripts.len();
    let mut tx_len = Vec::with_capacity(n_tx);
    let mut eff_len = Vec::with_capacity(n_tx);
    let mut tx_introns: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n_tx);

    let flen = cfg.frag_len_mean.max(1.0);
    for tx in &locus.transcripts {
        let l: u32 = tx.exons.iter().map(|(s, e)| e.saturating_sub(*s)).sum();
        tx_len.push(l);
        let el = if cfg.no_length_correction {
            1.0
        } else if cfg.no_effective_length_correction || (l as f64) <= flen {
            (l as f64).max(1.0)
        } else {
            ((l as f64) - flen + 1.0).max(1.0)
        };
        eff_len.push(el);
        tx_introns.push(read_introns(&tx.exons));
    }

    // Group paired-end mates sharing the same qname_hash within this locus into fragments.
    let slice = &store.alignments[locus.aln_range.0..locus.aln_range.1];
    let mut ec_map: HashMap<Vec<u32>, f64> = HashMap::new();
    let mut pair_compat: HashMap<u64, (u32, u32, u32, Vec<u32>, f64)> = HashMap::new();
    let mut compat: Vec<u32> = Vec::with_capacity(n_tx);
    let mut r_intr: Vec<(u32, u32)> = Vec::with_capacity(8);
    let mut scores: Vec<(u32, f64)> = Vec::with_capacity(n_tx);
    let mut filtered: Vec<u32> = Vec::with_capacity(n_tx);
    let flen_mean = cfg.frag_len_mean.max(1.0);
    let flen_std = cfg.frag_len_std.max(1.0);

    for a in slice {
        let ex = store.aln_exons(a);
        if ex.len() >= 2 {
            read_introns_into(ex, &mut r_intr);
        } else {
            r_intr.clear();
        }

        compat.clear();
        for (ti, tx) in locus.transcripts.iter().enumerate() {
            if is_compatible_read(ex, &r_intr, &tx.exons, &tx_introns[ti]) {
                compat.push(ti as u32);
            }
        }
        if compat.is_empty() {
            continue;
        }
        let w = if a.nh > 1 {
            if let Some((lmass, qsum_map)) = multi_rescue {
                match qsum_map.get(&a.qname_hash) {
                    Some(&denom) if denom > 0.0 => lmass / denom,
                    _ => 1.0 / (a.nh as f64),
                }
            } else {
                1.0 / (a.nh as f64)
            }
        } else {
            1.0
        };

        if a.flags & 0x1 != 0 && a.flags & 0x2 != 0 {
            if let Some((cnt, s1, e1, prev, _pw)) = pair_compat.get_mut(&a.qname_hash) {
                if *cnt == 1 {
                    // Intersect compatible transcripts from mate 1 and mate 2.
                    prev.retain(|t| compat.contains(t));
                    *cnt = 2;
                    if prev.len() > 1 {
                        // Compute Gaussian fragment-length plausibility on each compatible isoform.
                        let mut best_l = f64::NEG_INFINITY;
                        scores.clear();
                        for &ti in prev.iter() {
                            if let Some(fl) = paired_tx_frag_len(
                                *s1,
                                *e1,
                                a.start,
                                a.end,
                                &locus.transcripts[ti as usize].exons,
                            ) {
                                let z = ((fl as f64) - flen_mean) / flen_std;
                                let ll = -0.5 * z * z;
                                if ll > best_l {
                                    best_l = ll;
                                }
                                scores.push((ti, ll));
                            }
                        }
                        if scores.len() == prev.len() && best_l.is_finite() {
                            // Drop transcripts whose implied spliced fragment length is far less likely
                            // than the best-fitting isoform (delta log-likelihood < -2.0).
                            filtered.clear();
                            for &(ti, ll) in &scores {
                                if ll >= best_l - 2.0 {
                                    filtered.push(ti);
                                }
                            }
                            if !filtered.is_empty() {
                                prev.clear();
                                prev.extend_from_slice(&filtered);
                            }
                        }
                    }
                    if let Some((_, _, _, owned_prev, owned_pw)) = pair_compat.remove(&a.qname_hash) {
                        if !owned_prev.is_empty() {
                            add_ec_owned(&mut ec_map, owned_prev, owned_pw);
                        }
                    }
                    continue;
                }
            }
            pair_compat.insert(a.qname_hash, (1, a.start, a.end, compat.clone(), w));
        } else {
            add_ec(&mut ec_map, &compat, w);
        }
    }
    // Flush orphan single-mate paired reads.
    for (_, (_, _, _, c, w)) in pair_compat {
        if !c.is_empty() {
            add_ec_owned(&mut ec_map, c, w);
        }
    }

    // Sort equivalence classes deterministically for bit-exact reproducibility across modes!
    let mut ecs: Vec<(Vec<u32>, f64)> = ec_map.into_iter().collect();
    ecs.sort_by(|a, b| a.0.cmp(&b.0));

    let mut ec_counts = Vec::with_capacity(ecs.len());
    let mut ec_offsets = Vec::with_capacity(ecs.len() + 1);
    let mut ec_tx_idx = Vec::new();
    ec_offsets.push(0);
    for (txs, cnt) in ecs {
        ec_counts.push(cnt);
        ec_tx_idx.extend_from_slice(&txs);
        ec_offsets.push(ec_tx_idx.len() as u32);
    }

    LocusProblem {
        eff_len,
        tx_len,
        ec_counts,
        ec_offsets,
        ec_tx_idx,
    }
}

fn solve_cpu_problem(prob: &LocusProblem, cfg: &QuantConfig) -> (Vec<f64>, Vec<f64>) {
    let n_tx = prob.eff_len.len();
    let mut out_alpha = vec![0.0f64; n_tx];
    let mut out_counts = vec![0.0f64; n_tx];
    let mut scratch = vec![0.0f64; n_tx * 2];
    unsafe {
        cufflinks_simd_em_locus(
            n_tx as u32,
            prob.ec_counts.len() as u32,
            prob.eff_len.as_ptr(),
            prob.ec_counts.as_ptr(),
            prob.ec_offsets.as_ptr(),
            prob.ec_tx_idx.as_ptr(),
            cfg.max_mle_iterations,
            cfg.tol,
            out_alpha.as_mut_ptr(),
            out_counts.as_mut_ptr(),
            scratch.as_mut_ptr(),
        );
    }
    (out_alpha, out_counts)
}

pub fn quantify_loci(
    store: &AlignmentStore,
    loci: &[Locus],
    cfg: &QuantConfig,
    cuda: Option<&CudaBackend>,
) -> Vec<TranscriptResult> {
    if loci.is_empty() {
        return Vec::new();
    }

    let n_loci = loci.len();
    let n_threads = cfg.threads.max(1).min(n_loci);

    // Step 1: Build equivalence-class compatibility problems in parallel (deterministic order).
    let mut problems: Vec<Option<LocusProblem>> = (0..n_loci).map(|_| None).collect();
    if n_threads <= 1 {
        for (i, locus) in loci.iter().enumerate() {
            problems[i] = Some(build_locus_problem(store, locus, cfg, None));
        }
    } else {
        let chunk_sz = (n_loci + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            let mut offset = 0usize;
            for slot_chunk in problems.chunks_mut(chunk_sz) {
                let loci_slice = &loci[offset..offset + slot_chunk.len()];
                offset += slot_chunk.len();
                s.spawn(move || {
                    for (slot, locus) in slot_chunk.iter_mut().zip(loci_slice.iter()) {
                        *slot = Some(build_locus_problem(store, locus, cfg, None));
                    }
                });
            }
        });
    }
    let mut problems: Vec<LocusProblem> = problems.into_iter().map(|p| p.unwrap()).collect();

    // Step 2: Run EM across all loci (GPU batch if enabled, else CPU SIMD threads).
    let mut solutions: Vec<Option<(Vec<f64>, Vec<f64>)>> = (0..n_loci).map(|_| None).collect();
    let mut solved_on_gpu = false;

    if let Some(gpu) = cuda {
        let mut locus_tx_off = Vec::with_capacity(n_loci + 1);
        let mut locus_ec_off = Vec::with_capacity(n_loci + 1);
        let mut eff_len = Vec::new();
        let mut ec_counts = Vec::new();
        let mut ec_offsets = Vec::new();
        let mut ec_tx_idx = Vec::new();

        locus_tx_off.push(0u32);
        locus_ec_off.push(0u32);
        for prob in &problems {
            let nnz_base = ec_tx_idx.len() as u32;
            eff_len.extend_from_slice(&prob.eff_len);
            ec_counts.extend_from_slice(&prob.ec_counts);
            for &eo in &prob.ec_offsets[..prob.ec_counts.len()] {
                ec_offsets.push(nnz_base + eo);
            }
            ec_tx_idx.extend_from_slice(&prob.ec_tx_idx);
            locus_tx_off.push(eff_len.len() as u32);
            locus_ec_off.push(ec_counts.len() as u32);
        }
        ec_offsets.push(ec_tx_idx.len() as u32);

        let total_tx = eff_len.len();
        let total_ec = ec_counts.len();
        let total_nnz = ec_tx_idx.len();
        let mut out_alpha = vec![0.0f64; total_tx];
        let mut out_counts = vec![0.0f64; total_tx];
        let mut out_iters = vec![0i32; n_loci];

        if gpu
            .em_batch(
                n_loci as u32,
                total_tx as u32,
                total_ec as u32,
                total_nnz as u32,
                &locus_tx_off,
                &locus_ec_off,
                &eff_len,
                &ec_counts,
                &ec_offsets,
                &ec_tx_idx,
                cfg.max_mle_iterations,
                cfg.tol,
                &mut out_alpha,
                &mut out_counts,
                &mut out_iters,
            )
            .is_ok()
        {
            for i in 0..n_loci {
                let tb = locus_tx_off[i] as usize;
                let te = locus_tx_off[i + 1] as usize;
                if out_iters[i] >= 0 {
                    solutions[i] = Some((out_alpha[tb..te].to_vec(), out_counts[tb..te].to_vec()));
                } else {
                    // Fallback to CPU SIMD for huge loci exceeding shared-memory cap (>128 isoforms).
                    solutions[i] = Some(solve_cpu_problem(&problems[i], cfg));
                }
            }
            solved_on_gpu = true;
        }
    }

    if !solved_on_gpu {
        if n_threads <= 1 {
            for (i, prob) in problems.iter().enumerate() {
                solutions[i] = Some(solve_cpu_problem(prob, cfg));
            }
        } else {
            let chunk_sz = (n_loci + n_threads - 1) / n_threads;
            std::thread::scope(|s| {
                let mut offset = 0usize;
                for slot_chunk in solutions.chunks_mut(chunk_sz) {
                    let prob_slice = &problems[offset..offset + slot_chunk.len()];
                    offset += slot_chunk.len();
                    s.spawn(move || {
                        for (slot, prob) in slot_chunk.iter_mut().zip(prob_slice.iter()) {
                            *slot = Some(solve_cpu_problem(prob, cfg));
                        }
                    });
                }
            });
        }
    }

    // Step 2b: Optional 2-pass multi-read rescue (-u/--multi-read-correct).
    if cfg.multi_read_correct {
        let mut locus_mass = vec![0.0f64; n_loci];
        let mut has_multi = vec![false; n_loci];
        for i in 0..n_loci {
            let prob = &problems[i];
            let (_, counts) = solutions[i].as_ref().unwrap();
            let mut m = 0.0f64;
            for (t, &c) in counts.iter().enumerate() {
                m += c / prob.eff_len[t].max(1.0);
            }
            locus_mass[i] = m;
            let slice = &store.alignments[loci[i].aln_range.0..loci[i].aln_range.1];
            if slice.iter().any(|a| a.nh > 1) {
                has_multi[i] = true;
            }
        }

        let mut qname_mass_sum: HashMap<u64, f64> = HashMap::new();
        for i in 0..n_loci {
            if !has_multi[i] {
                continue;
            }
            let lm = locus_mass[i];
            let slice = &store.alignments[loci[i].aln_range.0..loci[i].aln_range.1];
            let mut seen_in_locus: HashMap<u64, ()> = HashMap::new();
            for a in slice {
                if a.nh > 1 && seen_in_locus.insert(a.qname_hash, ()).is_none() {
                    *qname_mass_sum.entry(a.qname_hash).or_insert(0.0) += lm;
                }
            }
        }

        if !qname_mass_sum.is_empty() {
            for i in 0..n_loci {
                if !has_multi[i] {
                    continue;
                }
                let p2 = build_locus_problem(
                    store,
                    &loci[i],
                    cfg,
                    Some((locus_mass[i], &qname_mass_sum)),
                );
                solutions[i] = Some(solve_cpu_problem(&p2, cfg));
                problems[i] = p2;
            }
        }
    }

    // Step 3: Convert alpha & expected fragment counts to FPKM / coverage / CI.
    let norm_total = store.total_mapped_fragments.max(1.0);
    let read_len = store.mean_read_len.max(1.0);
    let mut results = Vec::new();

    for (i, locus) in loci.iter().enumerate() {
        let prob = &problems[i];
        let (alpha, counts) = solutions[i].as_ref().unwrap();
        let max_alpha = alpha.iter().copied().fold(0.0f64, f64::max);

        for (t, tx) in locus.transcripts.iter().enumerate() {
            let a = alpha[t];
            if cfg.filter_minor_isoforms && max_alpha > 0.0 && a < cfg.min_isoform_frac * max_alpha
            {
                continue;
            }
            let cnt = counts[t];
            let elen = prob.eff_len[t].max(1.0);
            let tlen = prob.tx_len[t];
            let fpkm = (cnt * 1.0e9) / (elen * norm_total);
            let cov = if tlen > 0 {
                (cnt * read_len) / (tlen as f64)
            } else {
                0.0
            };
            let se = if cnt > 0.0 {
                fpkm / cnt.sqrt()
            } else {
                0.0
            };
            let lo = (fpkm - 1.96 * se).max(0.0);
            let hi = fpkm + 1.96 * se;

            results.push(TranscriptResult {
                chrom: tx.chrom.clone(),
                strand: tx.strand,
                gene_id: tx.gene_id.clone(),
                transcript_id: tx.transcript_id.clone(),
                exons: tx.exons.clone(),
                length: tlen,
                eff_length: elen,
                coverage: cov,
                fpkm,
                fpkm_conf_lo: lo,
                fpkm_conf_hi: hi,
                frac: a,
                expected_count: cnt,
            });
        }
    }

    results
}

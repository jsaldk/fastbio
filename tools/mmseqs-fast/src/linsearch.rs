//! Linear-time k-mer search (`easy-linsearch` & `linsearch`), CPU AVX-512/AVX2 + CUDA 13/12 GPU.
//!
//! Algorithm:
//! 1. Resolve reduced-alphabet k-mer parameters (BLOSUM62 13-letter alphabet by default,
//!    auto `k = max(10, floor(ln(target_residues) / ln(8.7)))`, `kmer_per_seq = 21`, `hash_shift = 67`).
//! 2. Extract k-mers from the smaller of `(Q, T)` using SIMD reduced-alphabet translation
//!    (`csrc/kmer_avx2.c` / `csrc/kmer_avx512.c`), O(1) backwards rolling polynomial, and
//!    zero-memset max-heap top-`m` selection.
//! 3. Build an L2-resident 1-bit Bloom pre-filter + compact L3-resident open-addressed hash
//!    table over the smaller DB's k-mers, then stream the larger DB's k-mers in parallel
//!    against it (zero sorting of the larger DB, O(min(|Q|,|T|)) index memory!).
//! 4. Deterministically deduplicate `(qid, tid)` pairs (`1t == 16t` identical) with diagonal
//!    mode selection and coverage pre-filtering.
//! 5. Run exact striped Smith-Waterman alignment (CPU AVX-512/AVX2 or GPU CUDA 13/12 via
//!    `gpu_align_all`), supporting both `--result-direction 0` (query-centric) and `1`
//!    (target-centric + `swapresults`, upstream default).

use crate::align::evalue::Evaluer;
use crate::align::{self, AlignOpts, AlnHit};
use crate::cluster::cov::can_be_covered;
use crate::cluster::kmermatcher::{build_lut27, sequence_kmers_fast, spaced_pattern, ExtractScratch, KmerParams};
use crate::cluster::reduced::ReducedAlphabet;
use crate::cluster::LINCLUST_ALPH_SIZE;
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::{effective_threads, par_for, SendPtr};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy)]
struct SmallOcc {
    kmer: u64,
    id: u32,
    pos: u32,
}

#[derive(Clone, Copy)]
struct TableSlot {
    kmer: u64,
    start: u32,
    len: u32,
}

/// Compact open-addressed hash table + 1-bit L2-resident Bloom pre-filter over the smaller DB's k-mers.
struct SmallKmerIndex {
    bloom: Vec<u64>,
    bloom_mask: usize,
    slots: Vec<TableSlot>,
    slot_mask: usize,
    occs: Vec<(u32, u32)>, // (seq_id, pos)
}

impl SmallKmerIndex {
    fn build(mut raw: Vec<SmallOcc>) -> Self {
        if raw.is_empty() {
            return SmallKmerIndex {
                bloom: vec![0u64; 64],
                bloom_mask: 64 * 64 - 1,
                slots: vec![TableSlot { kmer: u64::MAX, start: 0, len: 0 }; 16],
                slot_mask: 15,
                occs: Vec::new(),
            };
        }
        raw.sort_unstable_by(|a, b| a.kmer.cmp(&b.kmer).then(a.id.cmp(&b.id)).then(a.pos.cmp(&b.pos)));
        let n = raw.len();
        let mut unique = 1usize;
        for i in 1..n {
            if raw[i].kmer != raw[i - 1].kmer {
                unique += 1;
            }
        }
        // ~16 bits per unique k-mer for low false-positive rate while staying L2/L3 resident.
        let bloom_bits = (unique * 16).next_power_of_two().clamp(4096, 1 << 26);
        let mut bloom = vec![0u64; bloom_bits >> 6];
        let bloom_mask = bloom_bits - 1;

        let cap = (unique * 2).next_power_of_two().max(16);
        let slot_mask = cap - 1;
        let mut slots = vec![TableSlot { kmer: u64::MAX, start: 0, len: 0 }; cap];
        let mut occs = Vec::with_capacity(n);

        let mut i = 0usize;
        while i < n {
            let km = raw[i].kmer;
            let start = occs.len() as u32;
            let mut j = i;
            while j < n && raw[j].kmer == km {
                occs.push((raw[j].id, raw[j].pos));
                j += 1;
            }
            let len = (j - i) as u32;
            let h = mix64(km);
            let b1 = (h as usize) & bloom_mask;
            let b2 = ((h >> 24) as usize) & bloom_mask;
            bloom[b1 >> 6] |= 1u64 << (b1 & 63);
            bloom[b2 >> 6] |= 1u64 << (b2 & 63);

            let mut idx = (h as usize) & slot_mask;
            while slots[idx].len != 0 {
                idx = (idx + 1) & slot_mask;
            }
            slots[idx] = TableSlot { kmer: km, start, len };
            i = j;
        }
        SmallKmerIndex { bloom, bloom_mask, slots, slot_mask, occs }
    }

    #[inline]
    fn lookup(&self, km: u64) -> &[(u32, u32)] {
        let h = mix64(km);
        let b1 = (h as usize) & self.bloom_mask;
        let w1 = unsafe { *self.bloom.get_unchecked(b1 >> 6) };
        if (w1 & (1u64 << (b1 & 63))) == 0 {
            return &[];
        }
        let b2 = ((h >> 24) as usize) & self.bloom_mask;
        let w2 = unsafe { *self.bloom.get_unchecked(b2 >> 6) };
        if (w2 & (1u64 << (b2 & 63))) == 0 {
            return &[];
        }
        let mut idx = (h as usize) & self.slot_mask;
        loop {
            let sl = unsafe { *self.slots.get_unchecked(idx) };
            if sl.len == 0 {
                return &[];
            }
            if sl.kmer == km {
                let s = sl.start as usize;
                return unsafe { self.occs.get_unchecked(s..s + sl.len as usize) };
            }
            idx = (idx + 1) & self.slot_mask;
        }
    }
}

/// Extract all selected k-mers from `db` in parallel into a flat `Vec<SmallOcc>`.
#[allow(clippy::too_many_arguments)]
fn extract_all_kmers(
    db: &SeqDb,
    red: &ReducedAlphabet,
    lut27: &[u8; 27],
    pat: &[usize],
    contiguous: bool,
    base: u64,
    mul_top: &[u64; 32],
    kp: &KmerParams,
    threads: usize,
) -> Vec<SmallOcc> {
    let n = db.n();
    if n == 0 {
        return Vec::new();
    }
    let threads = effective_threads(threads).min(n);
    let per = n.div_ceil(threads);
    let mut parts: Vec<Vec<SmallOcc>> = (0..threads)
        .map(|_| Vec::with_capacity((per + 16) * (kp.kmers_per_seq + 1)))
        .collect();
    std::thread::scope(|s| {
        for (t, buf) in parts.iter_mut().enumerate() {
            let lo = (t * per).min(n);
            let hi = ((t + 1) * per).min(n);
            s.spawn(move || {
                let mut scratch = ExtractScratch::new();
                for id in lo..hi {
                    let raw = db.raw_seq(id);
                    sequence_kmers_fast(raw, red, lut27, pat, contiguous, base, mul_top, kp, &mut scratch, |kmer, pos| {
                        buf.push(SmallOcc { kmer, id: id as u32, pos });
                    });
                }
            });
        }
    });
    let total: usize = parts.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for mut p in parts {
        out.append(&mut p);
    }
    out
}

/// Linear-time k-mer prefilter matching `q` against `t`.
/// Returns query-centric `Vec<Vec<PrefHit>>` (deterministic across all thread counts).
pub fn linsearch_prefilter(q: &SeqDb, t: &SeqDb, p: &Params) -> Vec<Vec<PrefHit>> {
    let nq = q.n();
    let nt = t.n();
    if nq == 0 || nt == 0 {
        return vec![Vec::new(); nq];
    }
    let prof = crate::util::prof_enabled();
    let t0 = Instant::now();
    let threads = effective_threads(p.threads);
    let kp = KmerParams::resolve(p, LINCLUST_ALPH_SIZE, t.total_residues());
    let red = ReducedAlphabet::blosum62(kp.alph_size);
    let lut27 = build_lut27(&red.aa2num, red.x_code);
    let pat = spaced_pattern(kp.kmer_size, kp.spaced);
    let contiguous = !kp.spaced;
    let base = (red.size - 1) as u64;
    let pow_km1 = base.wrapping_pow((kp.kmer_size.saturating_sub(1)) as u32);
    let mut mul_top = [0u64; 32];
    for (c, mt) in mul_top.iter_mut().enumerate() {
        *mt = (c as u64).wrapping_mul(pow_km1);
    }

    // Index the smaller DB in an L2/L3-resident Bloom+hash table and stream the larger DB against it.
    let index_q = q.total_residues() <= t.total_residues();
    let (small_db, large_db) = if index_q { (q, t) } else { (t, q) };
    let small_occs = extract_all_kmers(small_db, &red, &lut27, &pat, contiguous, base, &mul_top, &kp, threads);
    let idx = SmallKmerIndex::build(small_occs);
    let t_idx = t0.elapsed().as_secs_f64();

    // Stream large_db in parallel; collect raw (qid, tid, diag = qpos - tpos) matches.
    let n_large = large_db.n();
    let mut t_matches: Vec<Vec<(u32, u32, i32)>> = (0..threads).map(|_| Vec::new()).collect();
    let next_seq = AtomicUsize::new(0);
    let chunk = 512usize;
    let cov = p.cov;
    let cov_mode = p.cov_mode;
    std::thread::scope(|s| {
        for buf in t_matches.iter_mut() {
            let next_seq = &next_seq;
            let idx = &idx;
            let red = &red;
            let lut27 = &lut27;
            let pat = &pat;
            let mul_top = &mul_top;
            let kp = &kp;
            s.spawn(move || {
                let mut scratch = ExtractScratch::new();
                loop {
                    let start = next_seq.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n_large {
                        break;
                    }
                    let end = (start + chunk).min(n_large);
                    for lid in start..end {
                        let raw = large_db.raw_seq(lid);
                        let llen = raw.len() as f32;
                        sequence_kmers_fast(raw, red, lut27, pat, contiguous, base, mul_top, kp, &mut scratch, |kmer, lpos| {
                            let hits = idx.lookup(kmer);
                            if hits.is_empty() {
                                return;
                            }
                            for &(sid, spos) in hits {
                                let (qid, tid, diag, qlen, tlen) = if index_q {
                                    (sid, lid as u32, spos as i32 - lpos as i32, q.len[sid as usize] as f32, llen)
                                } else {
                                    (lid as u32, sid, lpos as i32 - spos as i32, llen, t.len[sid as usize] as f32)
                                };
                                if cov == 0.0 || can_be_covered(cov, cov_mode, qlen, tlen) {
                                    buf.push((qid, tid, diag));
                                }
                            }
                        });
                    }
                }
            });
        }
    });
    let t_stream = t0.elapsed().as_secs_f64();

    // Group matches by qid into flat CSR and deterministically reduce per-query (tid, diag)
    // to unique (tid, best_diag, hit_count) hits.
    let mut q_cnt = vec![0u32; nq + 1];
    let mut total_m = 0usize;
    for buf in &t_matches {
        total_m += buf.len();
        for &(qid, _, _) in buf {
            q_cnt[qid as usize + 1] += 1;
        }
    }
    for i in 1..=nq {
        q_cnt[i] += q_cnt[i - 1];
    }
    let mut flat: Vec<(u32, i32)> = vec![(0, 0); total_m];
    let mut cursor = q_cnt[..nq].to_vec();
    for buf in t_matches {
        for (qid, tid, diag) in buf {
            let slot = cursor[qid as usize] as usize;
            cursor[qid as usize] = (slot + 1) as u32;
            flat[slot] = (tid, diag);
        }
    }

    let mut out: Vec<Vec<PrefHit>> = vec![Vec::new(); nq];
    let out_ptr = SendPtr(out.as_mut_ptr());
    let flat_ptr = SendPtr(flat.as_mut_ptr());
    let q_cnt_ref = &q_cnt;
    let max_seqs = p.max_seqs;
    par_for(nq, threads, 64, |_, qi| {
        let lo = q_cnt_ref[qi] as usize;
        let hi = q_cnt_ref[qi + 1] as usize;
        if lo == hi {
            return;
        }
        let fp = &flat_ptr;
        let op = &out_ptr;
        // SAFETY: disjoint slices [lo..hi] per query qi.
        let sl = unsafe { std::slice::from_raw_parts_mut(fp.0.add(lo), hi - lo) };
        sl.sort_unstable();
        let mut hits: Vec<PrefHit> = Vec::new();
        let mut i = 0usize;
        while i < sl.len() {
            let tid = sl[i].0;
            let mut j = i;
            let mut best_diag = sl[i].1;
            let mut best_cnt = 0i32;
            let mut total_cnt = 0i32;
            while j < sl.len() && sl[j].0 == tid {
                let d = sl[j].1;
                let mut k = j + 1;
                while k < sl.len() && sl[k].0 == tid && sl[k].1 == d {
                    k += 1;
                }
                let c = (k - j) as i32;
                total_cnt += c;
                if c > best_cnt {
                    best_cnt = c;
                    best_diag = d;
                }
                j = k;
            }
            hits.push(PrefHit { target: tid, score: total_cnt, diag: best_diag });
            i = j;
        }
        if hits.len() > 1 {
            // Deterministic order: descending shared k-mer count, tie-break target asc.
            hits.sort_unstable_by(|a, b| b.score.cmp(&a.score).then(a.target.cmp(&b.target)));
        }
        if max_seqs > 0 && hits.len() > max_seqs {
            hits.truncate(max_seqs);
        }
        unsafe { *op.0.add(qi) = hits };
    });

    if prof {
        let total_hits: usize = out.iter().map(|v| v.len()).sum();
        eprintln!(
            "  [prof linsearch_pref] k={} alph={} index_q={} small_idx={:.3}s stream={:.3}s reduce={:.3}s raw_m={total_m} pairs={total_hits}",
            kp.kmer_size,
            kp.alph_size,
            index_q,
            t_idx,
            t_stream - t_idx,
            t0.elapsed().as_secs_f64() - t_stream
        );
    }
    out
}

/// Invert a compressed CIGAR string (`I <-> D`) when swapping query and target.
fn invert_cigar(bt: &[u8]) -> Vec<u8> {
    bt.iter()
        .map(|&c| match c {
            b'I' => b'D',
            b'D' => b'I',
            _ => c,
        })
        .collect()
}

/// Full `linsearch` / `easy-linsearch` pipeline: linear k-mer prefilter + exact striped SW
/// (CPU AVX-512/AVX2 or GPU CUDA 13/12 when `--device gpu` or `--device auto` with enough pairs).
pub fn run_linsearch(q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool, log: &crate::workflow::Log) -> Vec<Vec<AlnHit>> {
    run_linsearch_traced(q, t, p, same_db, log, None).expect("disabled tracing performs no I/O")
}

/// Stream stage snapshots without sorting, deduplicating or copying the hit vectors.
fn write_pairs<H>(
    path: &Path,
    q: &SeqDb,
    t: &SeqDb,
    groups: &[Vec<H>],
    indices: impl Fn(usize, &H) -> (usize, usize),
) -> io::Result<()> {
    let mut out = BufWriter::new(std::fs::File::create_new(path)?);
    for (i, hits) in groups.iter().enumerate() {
        for hit in hits {
            let (qi, ti) = indices(i, hit);
            writeln!(out, "{}\t{}", q.id(qi), t.id(ti))?;
        }
    }
    out.flush()
}

pub(crate) fn run_linsearch_traced(
    q: &SeqDb,
    t: &SeqDb,
    p: &Params,
    same_db: bool,
    log: &crate::workflow::Log,
    trace: Option<&Path>,
) -> io::Result<Vec<Vec<AlnHit>>> {
    if let Some(dir) = trace {
        std::fs::create_dir(dir)?;
    }
    let t0 = Instant::now();
    let pref = linsearch_prefilter(q, t, p);
    let cand_pairs: usize = pref.iter().map(|v| v.len()).sum();
    log.info(&format!("linsearch prefilter: {} candidate pairs in {:.3}s", cand_pairs, t0.elapsed().as_secs_f64()));
    if let Some(dir) = trace {
        write_pairs(&dir.join("prefilter.tsv"), q, t, &pref, |qi, h| (qi, h.target as usize))?;
    }

    let t1 = Instant::now();
    let res = if p.result_direction == 1 && !same_db {
        // Target-centric SW + swapresults (matches upstream `linsearch --result-direction 1`
        // composition-bias direction and E-value scaling).
        let nt = t.n();
        let mut rev_pref: Vec<Vec<PrefHit>> = vec![Vec::new(); nt];
        for (qi, hits) in pref.iter().enumerate() {
            for h in hits {
                rev_pref[h.target as usize].push(PrefHit {
                    target: qi as u32,
                    score: h.score,
                    diag: -h.diag,
                });
            }
        }
        for v in &mut rev_pref {
            if v.len() > 1 {
                v.sort_unstable_by_key(|h| h.target);
            }
        }
        let mut rp = p.clone();
        rp.evalue = 100_000.0;
        rp.cov_mode = match p.cov_mode {
            1 => 2,
            2 => 1,
            3 => 4,
            4 => 3,
            m => m,
        };
        let rev_aln = align_with_device(t, q, &rev_pref, &rp, false, &AlignOpts::default());
        if let Some(dir) = trace {
            // Before swapresults, rows are indexed by target and h.target identifies the query.
            write_pairs(&dir.join("aligned.tsv"), q, t, &rev_aln, |ti, h| (h.target as usize, ti))?;
        }
        // Swap back to query-centric, recompute E-value against target DB residues, filter & sort.
        let ev_t = Evaluer::new("blosum62.out", p.gap_open, p.gap_extend, t.total_residues().max(1) as u64);
        let mut out: Vec<Vec<AlnHit>> = vec![Vec::new(); q.n()];
        for (ti, hits) in rev_aln.into_iter().enumerate() {
            for h in hits {
                let qi = h.target as usize;
                // Upstream `swapresults` recomputes E-value from the stored bit score.
                let raw_from_bits = ev_t.raw_from_bits(h.score as f64);
                let new_eval_raw = ev_t.evalue(raw_from_bits, h.tlen as f64);
                let new_eval: f64 = crate::align::output::fmt_e3(new_eval_raw).parse::<f64>().unwrap();
                if new_eval_raw > p.evalue {
                    continue;
                }
                out[qi].push(AlnHit {
                    target: ti as u32,
                    score: h.score,
                    raw: h.raw,
                    seq_id: h.seq_id,
                    evalue: new_eval,
                    qstart: h.tstart,
                    qend: h.tend,
                    qlen: h.tlen,
                    tstart: h.qstart,
                    tend: h.qend,
                    tlen: h.qlen,
                    aln_len: h.aln_len,
                    qcov: h.tcov,
                    tcov: h.qcov,
                    backtrace: h.backtrace.map(|b| invert_cigar(&b)),
                });
            }
        }
        for v in &mut out {
            if v.len() > 1 {
                v.sort_by(|a, b| {
                    use std::cmp::Ordering::*;
                    if a.evalue != b.evalue {
                        return if a.evalue < b.evalue { Less } else { Greater };
                    }
                    if a.score != b.score {
                        return b.score.cmp(&a.score);
                    }
                    if a.tlen != b.tlen {
                        return a.tlen.cmp(&b.tlen);
                    }
                    a.target.cmp(&b.target)
                });
            }
        }
        out
    } else {
        let aligned = align_with_device(q, t, &pref, p, same_db, &AlignOpts::default());
        if let Some(dir) = trace {
            write_pairs(&dir.join("aligned.tsv"), q, t, &aligned, |qi, h| (qi, h.target as usize))?;
        }
        aligned
    };
    let nhits: usize = res.iter().map(|v| v.len()).sum();
    log.info(&format!("linsearch align: {} hits in {:.3}s", nhits, t1.elapsed().as_secs_f64()));
    if let Some(dir) = trace {
        write_pairs(&dir.join("retained.tsv"), q, t, &res, |qi, h| (qi, h.target as usize))?;
    }
    Ok(res)
}

/// Return true when `align_with_device` will dispatch to CUDA GPU for `total_pairs`.
pub fn will_use_gpu(total_pairs: usize, p: &Params) -> bool {
    match p.device.as_str() {
        "gpu" => total_pairs > 0 && p.alt_alignment == 0 && p.score_bias == 0.0 && crate::gpu::gpu_available().is_some(),
        "auto" => total_pairs >= 150_000 && p.alt_alignment == 0 && p.score_bias == 0.0 && crate::gpu::gpu_available().is_some(),
        _ => false,
    }
}

/// Dispatch `align_all` to GPU (when requested or auto-threshold met) or CPU SIMD.
pub fn align_with_device(q: &SeqDb, t: &SeqDb, pref: &[Vec<PrefHit>], p: &Params, same_db: bool, o: &AlignOpts) -> Vec<Vec<AlnHit>> {
    let total_pairs: usize = pref.iter().map(|v| v.len()).sum();
    if will_use_gpu(total_pairs, p) {
        match crate::gpu::gpu_align_all(q, t, pref, p, same_db, o) {
            Ok(v) => return v,
            Err(e) => {
                if p.device == "gpu" {
                    eprintln!("Error: GPU alignment failed: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
    align::align_all_opts(q, t, pref, p, same_db, o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::SubMatrix;

    fn example_dbs() -> (SeqDb, SeqDb) {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let qfa = b">q1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQCGVWPAACRESVPALL\n";
        let tfa = b">t1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQCGVWPAACRESVPALL\n>t2\nWWWWPPPPGGGGCCCCHHHHWWWWPPPPGGGGCCCCHHHHWWWWPPPPGGGGCCCCHHHH\n";
        let q = SeqDb::parse_fasta(qfa, &m).unwrap();
        let t = SeqDb::parse_fasta(tfa, &m).unwrap();
        (q, t)
    }

    #[test]
    fn trace_normalizes_both_directions_and_refuses_reuse() -> io::Result<()> {
        let (q, t) = example_dbs();
        let t = t.permuted(&[1, 0]); // The exact match has distinct query and target indices.
        let log = crate::workflow::Log::new(0);
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        for direction in [0, 1] {
            let p = Params {
                threads: 1, device: "cpu".into(), result_direction: direction, ..Params::easy_linsearch()
            };
            let dir = std::env::temp_dir().join(format!("linsearch-{}-{nonce}-{direction}", std::process::id()));
            let result = run_linsearch_traced(&q, &t, &p, false, &log, Some(&dir))?;
            assert_eq!(result, run_linsearch(&q, &t, &p, false, &log));
            for stage in ["prefilter.tsv", "aligned.tsv", "retained.tsv"] {
                let data = std::fs::read_to_string(dir.join(stage))?;
                assert!(data.lines().any(|pair| pair == "q1\tt1"), "{stage}: {data}");
            }
            let err = run_linsearch_traced(&q, &t, &p, false, &log, Some(&dir)).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
            std::fs::remove_dir_all(dir)?;
        }
        Ok(())
    }

    #[test]
    fn linsearch_finds_exact_and_homolog_deterministic() {
        let (q, t) = example_dbs();
        let log = crate::workflow::Log::new(0);
        let p1 = Params { threads: 1, device: "cpu".into(), ..Params::easy_linsearch() };
        let p4 = Params { threads: 4, device: "cpu".into(), ..Params::easy_linsearch() };
        let r1 = run_linsearch(&q, &t, &p1, false, &log);
        let r4 = run_linsearch(&q, &t, &p4, false, &log);
        assert_eq!(r1, r4);
        assert_eq!(r1[0].len(), 1);
        assert_eq!(r1[0][0].target, 0);
        assert!((r1[0][0].seq_id - 1.0).abs() < 1e-6);
    }
}

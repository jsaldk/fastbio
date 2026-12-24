use crate::kmer::{base_to_2bit, canonical, KmerTable};
use crate::seqio::{self, SeqRecord};
use crate::simd;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct CorrectOpts {
    pub reads_file: String,
    pub prefix: Option<String>,
    pub outfile: Option<String>,
    pub threads: usize,
    pub discard: bool,
    pub algorithm: String,
    pub metrics: Option<String>,
    pub k: usize,
    pub kmer_threshold: u32,
    pub kmer_rounds: usize,
    pub learn: bool,
    pub verbose: bool,
}

impl Default for CorrectOpts {
    fn default() -> Self {
        Self {
            reads_file: String::new(),
            prefix: None,
            outfile: None,
            threads: 1,
            discard: false,
            algorithm: "kmer".to_string(),
            metrics: None,
            k: 31,
            kmer_threshold: 3,
            kmer_rounds: 10,
            learn: false,
            verbose: false,
        }
    }
}

/// Compute coverage for every k-mer in `codes` (length >= k) using O(1) rolling 2-bit updates.
fn fill_kmer_covs(codes: &[u8], k: usize, kt: &KmerTable, out: &mut [u32]) {
    let k_mask: u64 = (1u64 << (2 * k)) - 1;
    let rc_shift: usize = 2 * (k - 1);
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut valid = 0usize;
    let n_kmers = codes.len() - k + 1;
    for i in 0..codes.len() {
        let c = codes[i];
        if c < 4 {
            fwd = ((fwd << 2) | c as u64) & k_mask;
            rev = (rev >> 2) | (((3 - c) as u64) << rc_shift);
            valid += 1;
            if valid >= k {
                let ki = i + 1 - k;
                if ki < n_kmers {
                    out[ki] = kt.get_canonical(canonical(fwd, rev));
                }
            }
        } else {
            fwd = 0;
            rev = 0;
            valid = 0;
            if i + 1 >= k {
                let ki = i + 1 - k;
                if ki < n_kmers {
                    out[ki] = 0;
                }
            }
        }
    }
}

/// Precompute (fwd, rev) 2-bit encodings for every k-mer in `codes`.
fn fill_kmer_pairs(codes: &[u8], k: usize, fwds: &mut [u64], revs: &mut [u64], valids: &mut [bool]) {
    let k_mask: u64 = (1u64 << (2 * k)) - 1;
    let rc_shift: usize = 2 * (k - 1);
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut valid = 0usize;
    let n_kmers = codes.len() - k + 1;
    for i in 0..codes.len() {
        let c = codes[i];
        if c < 4 {
            fwd = ((fwd << 2) | c as u64) & k_mask;
            rev = (rev >> 2) | (((3 - c) as u64) << rc_shift);
            valid += 1;
            if valid >= k {
                let ki = i + 1 - k;
                if ki < n_kmers {
                    fwds[ki] = fwd;
                    revs[ki] = rev;
                    valids[ki] = true;
                }
            }
        } else {
            fwd = 0;
            rev = 0;
            valid = 0;
            if i + 1 >= k {
                let ki = i + 1 - k;
                if ki < n_kmers {
                    valids[ki] = false;
                }
            }
        }
    }
}

const ACGT_BYTES: [u8; 4] = [b'A', b'C', b'G', b'T'];

#[inline]
fn eval_sub_fast(
    pos: usize,
    old_c: u8,
    new_c: u8,
    k: usize,
    n_kmers: usize,
    fwds: &[u64],
    revs: &[u64],
    valids: &[bool],
    covs: &[u32],
    kt: &KmerTable,
    thresh: u32,
) -> (usize, usize, u32) {
    let start = pos.saturating_sub(k - 1);
    let end = pos.min(n_kmers - 1);
    let mut cur_solid = 0usize;
    let mut new_solid = 0usize;
    let mut min_cov = u32::MAX;
    let xor_fwd_base = (old_c ^ new_c) as u64;
    let xor_rev_base = ((3 - old_c) ^ (3 - new_c)) as u64;
    for s in start..=end {
        if covs[s] >= thresh {
            cur_solid += 1;
        }
        let c = if valids[s] {
            let offset_from_end = (s + k - 1) - pos;
            let offset_from_start = pos - s;
            let nf = fwds[s] ^ (xor_fwd_base << (2 * offset_from_end));
            let nr = revs[s] ^ (xor_rev_base << (2 * offset_from_start));
            kt.get_canonical(canonical(nf, nr))
        } else {
            0
        };
        if c >= thresh {
            new_solid += 1;
        }
        if c < min_cov {
            min_cov = c;
        }
    }
    (cur_solid, new_solid, if min_cov == u32::MAX { 0 } else { min_cov })
}

fn correct_read(
    rec: &mut SeqRecord,
    kt: &KmerTable,
    thresh: u32,
    max_rounds: usize,
    discard: bool,
    codes: &mut Vec<u8>,
    covs: &mut Vec<u32>,
    fwds: &mut Vec<u64>,
    revs: &mut Vec<u64>,
    valids: &mut Vec<bool>,
) -> (bool, usize) {
    let k = kt.k;
    let len = rec.seq.len();
    if len < k {
        return (!discard, 0);
    }

    let n_kmers = len - k + 1;
    codes.resize(len, 0);
    for (dst, &b) in codes.iter_mut().zip(rec.seq.iter()) {
        *dst = base_to_2bit(b);
    }
    covs.resize(n_kmers, 0);
    fill_kmer_covs(codes, k, kt, covs);

    // Fast path: already all solid!
    if covs.iter().all(|&c| c >= thresh) {
        return (true, 0);
    }

    fwds.resize(n_kmers, 0);
    revs.resize(n_kmers, 0);
    valids.resize(n_kmers, false);
    fill_kmer_pairs(codes, k, fwds, revs, valids);

    let mut corrections = 0usize;

    for _round in 0..max_rounds {
        let mut first_bad = None;
        for (i, &c) in covs.iter().enumerate() {
            if c < thresh {
                first_bad = Some(i);
                break;
            }
        }
        let Some(bad_i) = first_bad else {
            break;
        };

        let mut best_pos = None;
        let mut best_c = 0u8;
        let mut best_solid = 0usize;
        let mut best_min_cov = 0u32;
        let mut best_gain = 0usize;

        let win_start = bad_i;
        let win_end = (bad_i + k).min(len);
        for p in win_start..win_end {
            let old_c = codes[p];
            if old_c >= 4 {
                continue;
            }
            for new_c in 0u8..4u8 {
                if new_c == old_c {
                    continue;
                }
                let (cur_solid, ns, nm) = eval_sub_fast(
                    p, old_c, new_c, k, n_kmers, fwds, revs, valids, covs, kt, thresh,
                );
                if ns > cur_solid {
                    let gain = ns - cur_solid;
                    if gain > best_gain
                        || (gain == best_gain && ns > best_solid)
                        || (gain == best_gain && ns == best_solid && nm > best_min_cov)
                    {
                        best_pos = Some(p);
                        best_c = new_c;
                        best_solid = ns;
                        best_min_cov = nm;
                        best_gain = gain;
                    }
                }
            }
        }

        if let Some(p) = best_pos {
            let old_c = codes[p];
            codes[p] = best_c;
            let xor_fwd_base = (old_c ^ best_c) as u64;
            let xor_rev_base = ((3 - old_c) ^ (3 - best_c)) as u64;
            let start = p.saturating_sub(k - 1);
            let end = p.min(n_kmers - 1);
            for s in start..=end {
                if valids[s] {
                    let off_end = (s + k - 1) - p;
                    let off_start = p - s;
                    fwds[s] ^= xor_fwd_base << (2 * off_end);
                    revs[s] ^= xor_rev_base << (2 * off_start);
                    covs[s] = kt.get_canonical(canonical(fwds[s], revs[s]));
                }
            }
            corrections += 1;
        } else {
            break;
        }
    }

    let keep = if discard {
        covs.iter().all(|&c| c >= thresh)
    } else {
        true
    };

    if corrections > 0 {
        for (dst, &c) in rec.seq.iter_mut().zip(codes.iter()) {
            if c < 4 {
                *dst = ACGT_BYTES[c as usize];
            }
        }
    }
    (keep, corrections)
}

pub fn run(opts: &CorrectOpts) -> Result<(), String> {
    if opts.reads_file.is_empty() {
        return Err("correct: no reads file provided".to_string());
    }
    let k = opts.k.min(31).max(7);
    let threads = opts.threads.max(1);
    let outfile = opts
        .outfile
        .clone()
        .unwrap_or_else(|| format!("{}.ec.fa", opts.reads_file));

    let mut records = seqio::read_records(&opts.reads_file)
        .map_err(|e| format!("correct: failed reading {}: {}", opts.reads_file, e))?;

    let kt = KmerTable::build(&records, k, threads);
    let thresh = if opts.learn {
        kt.learn_threshold()
    } else {
        opts.kmer_threshold.max(1)
    };

    let n = records.len();
    let mut keep = vec![true; n];
    let total_corr = AtomicUsize::new(0);
    let total_disc = AtomicUsize::new(0);

    let n_threads = threads.min(n.max(1));
    let chunk_size = (n + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (rc_chunk, kp_chunk) in records
            .chunks_mut(chunk_size.max(1))
            .zip(keep.chunks_mut(chunk_size.max(1)))
        {
            let kt = &kt;
            let total_corr = &total_corr;
            let total_disc = &total_disc;
            s.spawn(move || {
                let mut lc = 0usize;
                let mut ld = 0usize;
                let mut codes = Vec::with_capacity(256);
                let mut covs = Vec::with_capacity(256);
                let mut fwds = Vec::with_capacity(256);
                let mut revs = Vec::with_capacity(256);
                let mut valids = Vec::with_capacity(256);
                for (rec, kp) in rc_chunk.iter_mut().zip(kp_chunk.iter_mut()) {
                    let (ok, nc) = correct_read(
                        rec,
                        kt,
                        thresh,
                        opts.kmer_rounds,
                        opts.discard,
                        &mut codes,
                        &mut covs,
                        &mut fwds,
                        &mut revs,
                        &mut valids,
                    );
                    *kp = ok;
                    lc += nc;
                    if !ok {
                        ld += 1;
                    }
                }
                total_corr.fetch_add(lc, Ordering::Relaxed);
                total_disc.fetch_add(ld, Ordering::Relaxed);
            });
        }
    });

    let passed: Vec<SeqRecord> = records
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(r, ok)| if ok { Some(r) } else { None })
        .collect();

    let buf = seqio::format_records(&passed, outfile.ends_with(".fa") || outfile.ends_with(".fasta"));
    std::fs::write(&outfile, &buf)
        .map_err(|e| format!("correct: failed writing {}: {}", outfile, e))?;

    if let Some(ref mpath) = opts.metrics {
        let mtxt = format!(
            "reads_in\t{}\nreads_out\t{}\ndiscarded\t{}\ncorrections\t{}\nk\t{}\nthreshold\t{}\n",
            n,
            passed.len(),
            total_disc.load(Ordering::Relaxed),
            total_corr.load(Ordering::Relaxed),
            k,
            thresh
        );
        std::fs::write(mpath, mtxt)
            .map_err(|e| format!("correct: failed writing metrics {}: {}", mpath, e))?;
    }

    if opts.verbose {
        eprintln!(
            "correct: {} reads -> {} out ({} discarded, {} bases corrected, k={}, thresh={}, simd={})",
            n,
            passed.len(),
            total_disc.load(Ordering::Relaxed),
            total_corr.load(Ordering::Relaxed),
            k,
            thresh,
            simd::active_name()
        );
    }
    Ok(())
}

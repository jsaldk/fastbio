use crate::index;
use crate::kmer::{self, KmerTable};
use crate::seqio::{self, SeqRecord};
use crate::simd;
use std::collections::HashSet;

pub struct FilterOpts {
    pub reads_file: String,
    pub prefix: Option<String>,
    pub outfile: Option<String>,
    pub threads: usize,
    pub no_duplicate_check: bool,
    pub substring_only: bool,
    pub no_kmer_check: bool,
    pub homopolymer_check: bool,
    pub low_complexity_check: bool,
    pub k: usize,
    pub kmer_threshold: u32,
    pub verbose: bool,
}

impl Default for FilterOpts {
    fn default() -> Self {
        Self {
            reads_file: String::new(),
            prefix: None,
            outfile: None,
            threads: 1,
            no_duplicate_check: false,
            substring_only: false,
            no_kmer_check: false,
            homopolymer_check: false,
            low_complexity_check: false,
            k: 27,
            kmer_threshold: 3,
            verbose: false,
        }
    }
}

fn has_long_homopolymer(seq: &[u8], max_run: usize) -> bool {
    if seq.is_empty() {
        return false;
    }
    let mut prev = seq[0] & 0xDF;
    let mut run = 1usize;
    for &b in &seq[1..] {
        let u = b & 0xDF;
        if u == prev {
            run += 1;
            if run >= max_run {
                return true;
            }
        } else {
            prev = u;
            run = 1;
        }
    }
    false
}

pub fn run(opts: &FilterOpts) -> Result<(), String> {
    if opts.reads_file.is_empty() {
        return Err("filter: no reads file provided".to_string());
    }
    let outfile = opts
        .outfile
        .clone()
        .unwrap_or_else(|| format!("{}.filter.pass.fa", opts.reads_file));
    let threads = opts.threads.max(1);
    let k = opts.k.min(31).max(7);

    let records = seqio::read_records(&opts.reads_file)
        .map_err(|e| format!("filter: failed reading {}: {}", opts.reads_file, e))?;
    let n_in = records.len();

    let mut keep = vec![true; n_in];

    // 1. Exact duplicate removal (canonical fwd/rc)
    if !opts.no_duplicate_check && !opts.substring_only {
        let mut seen: HashSet<u64> = HashSet::with_capacity(n_in);
        for (i, rec) in records.iter().enumerate() {
            let h = kmer::canonical_seq_hash(&rec.seq);
            if !seen.insert(h) {
                keep[i] = false;
            }
        }
    }

    // 2. K-mer depth filter (O(1) rolling 2-bit k-mer, parallelized across threads)
    if !opts.no_kmer_check {
        let kt = KmerTable::build(&records, k, threads);
        let thresh = opts.kmer_threshold.max(1);
        let k_mask: u64 = (1u64 << (2 * k)) - 1;
        let rc_shift: usize = 2 * (k - 1);
        let n_threads = threads.min(n_in.max(1));
        let chunk = (n_in + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            for (rc_chunk, kp_chunk) in records
                .chunks(chunk.max(1))
                .zip(keep.chunks_mut(chunk.max(1)))
            {
                let kt = &kt;
                s.spawn(move || {
                    for (rec, kp) in rc_chunk.iter().zip(kp_chunk.iter_mut()) {
                        if !*kp || rec.seq.len() < k {
                            continue;
                        }
                        let mut fwd = 0u64;
                        let mut rev = 0u64;
                        let mut valid = 0usize;
                        let mut ok = true;
                        for &b in &rec.seq {
                            let c = kmer::base_to_2bit(b);
                            if c < 4 {
                                fwd = ((fwd << 2) | c as u64) & k_mask;
                                rev = (rev >> 2) | (((3 - c) as u64) << rc_shift);
                                valid += 1;
                                if valid >= k && kt.get_canonical(kmer::canonical(fwd, rev)) < thresh {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            *kp = false;
                        }
                    }
                });
            }
        });
    }

    // 3. Optional homopolymer / low-complexity checks
    if opts.homopolymer_check || opts.low_complexity_check {
        for (i, rec) in records.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            if opts.homopolymer_check && has_long_homopolymer(&rec.seq, 12) {
                keep[i] = false;
            } else if opts.low_complexity_check && seqio::dust_score(&rec.seq) > 4.0 {
                keep[i] = false;
            }
        }
    }

    let passed: Vec<SeqRecord> = records
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(r, ok)| if ok { Some(r) } else { None })
        .collect();

    let buf = seqio::format_records(&passed, outfile.ends_with(".fa") || outfile.ends_with(".fasta"));
    std::fs::write(&outfile, &buf)
        .map_err(|e| format!("filter: failed writing {}: {}", outfile, e))?;

    // Rebuild index sidecar for passed reads
    let out_prefix = seqio::default_prefix(&outfile);
    let _ = index::build_sfidx(&out_prefix, &passed);

    if opts.verbose {
        eprintln!(
            "filter: {} -> {} passed (dup={}, kmer={}, k={}, x={}, simd={})",
            n_in,
            passed.len(),
            !opts.no_duplicate_check,
            !opts.no_kmer_check,
            k,
            opts.kmer_threshold,
            simd::active_name()
        );
    }
    Ok(())
}

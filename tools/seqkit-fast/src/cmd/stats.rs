use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, open_mmap_chunks, ChunkData, FastxChunkReader, Format, RawChunk, DEFAULT_CHUNK_BYTES};
use crate::hot_kernel::{
    try_fast_fasta_stats_chunk, try_fast_fasta_stats_file, try_fast_fasta_stats_stream,
    StreamStatsOutcome,
};
use crate::io::{open_input_with_threads, OutputWriter};
use crate::seq_util::{avg_qual_from_hist, fq_encoding_offset, guess_seq_type, SeqType};
use crate::simd::count_gc_gap_default;
use crossbeam_channel::bounded;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

pub fn help_text() -> &'static str {
    "Compute summary statistics of FASTA/FASTQ files.\n\n\
Usage:\n  seqkit-fast stats [flags] [files...]\n\n\
Flags:\n\
  -a, --all                  all statistics (Q1/Q2/Q3, sum_gap, N50, N50_num, Q20, Q30, AvgQual, GC)\n\
  -T, --tabular              tab-delimited machine-readable output\n\
  -b, --basename             display file basename only\n\
  -N, --N strings            append extra Nx statistics (0..100)\n\
  -G, --gap-letters string   gap characters (default \"- .\")\n\
  -E, --fq-encoding string   FASTQ encoding (default \"sanger\")\n\
  -i, --stdin-label string   label for stdin (default \"-\")\n\
  -e, --skip-err             skip errored files with warning\n\
  -S, --skip-file-check      skip pre-checking input file existence\n\
  -h, --help                 show help\n"
}

const SMALL_LEN_BUCKETS: usize = 4096;

struct PartialStats {
    format: Option<Format>,
    seq_type: Option<SeqType>,
    num_seqs: u64,
    sum_len: u64,
    min_len: u64,
    max_len: u64,
    sum_gap: u64,
    sum_gc: u64,
    qual_hist: [u64; 256],
    small_lens: Box<[u64; SMALL_LEN_BUCKETS]>,
    large_lens: FxHashMap<u64, u64>,
}

impl PartialStats {
    fn new() -> Self {
        Self {
            format: None,
            seq_type: None,
            num_seqs: 0,
            sum_len: 0,
            min_len: u64::MAX,
            max_len: 0,
            sum_gap: 0,
            sum_gc: 0,
            qual_hist: [0u64; 256],
            small_lens: Box::new([0u64; SMALL_LEN_BUCKETS]),
            large_lens: FxHashMap::default(),
        }
    }

    fn merge(&mut self, other: PartialStats) {
        if self.format.is_none() {
            self.format = other.format;
        }
        if self.seq_type.is_none() {
            self.seq_type = other.seq_type;
        }
        if other.num_seqs == 0 {
            return;
        }
        self.num_seqs += other.num_seqs;
        self.sum_len += other.sum_len;
        if other.min_len < self.min_len {
            self.min_len = other.min_len;
        }
        if other.max_len > self.max_len {
            self.max_len = other.max_len;
        }
        self.sum_gap += other.sum_gap;
        self.sum_gc += other.sum_gc;
        for i in 0..256 {
            self.qual_hist[i] += other.qual_hist[i];
        }
        for i in 0..SMALL_LEN_BUCKETS {
            self.small_lens[i] += other.small_lens[i];
        }
        for (k, v) in other.large_lens {
            *self.large_lens.entry(k).or_insert(0) += v;
        }
    }
}

struct FileStats {
    label: String,
    format: Format,
    seq_type: Option<SeqType>,
    num_seqs: u64,
    sum_len: u64,
    min_len: u64,
    avg_len: f64,
    max_len: u64,
    q1: f64,
    q2: f64,
    q3: f64,
    sum_gap: u64,
    n50: u64,
    n50_num: u64,
    q20: f64,
    q30: f64,
    avg_qual: f64,
    gc: f64,
    extra_nx: Vec<u64>,
}

#[derive(Clone)]
struct StatsCfg {
    all: bool,
    extra_n: Vec<f64>,
    default_gaps: bool,
    gap_lut: [u8; 256],
    qual_offset: u8,
    forced_type: Option<SeqType>,
    guess_len: usize,
    basename: bool,
    stdin_label: String,
}

fn nth_from_sorted(pairs: &[(u64, u64)], mut idx: u64) -> u64 {
    for &(len, cnt) in pairs {
        if idx < cnt {
            return len;
        }
        idx -= cnt;
    }
    pairs.last().map(|p| p.0).unwrap_or(0)
}

fn median_range(pairs: &[(u64, u64)], lo: u64, hi: u64) -> f64 {
    let m = hi - lo;
    if m == 0 {
        return 0.0;
    }
    if m % 2 == 1 {
        nth_from_sorted(pairs, lo + m / 2) as f64
    } else {
        let a = nth_from_sorted(pairs, lo + m / 2 - 1);
        let b = nth_from_sorted(pairs, lo + m / 2);
        (a as f64 + b as f64) / 2.0
    }
}

fn compute_quartiles_and_nx(
    small_lens: &[u64; SMALL_LEN_BUCKETS],
    large_lens: &FxHashMap<u64, u64>,
    num_seqs: u64,
    sum_len: u64,
    extra_n: &[f64],
) -> (f64, f64, f64, u64, u64, Vec<u64>) {
    if num_seqs == 0 {
        return (0.0, 0.0, 0.0, 0, 0, vec![0; extra_n.len()]);
    }
    let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(64 + large_lens.len());
    for (len, &cnt) in small_lens.iter().enumerate() {
        if cnt > 0 {
            pairs.push((len as u64, cnt));
        }
    }
    if !large_lens.is_empty() {
        let mut large: Vec<(u64, u64)> = large_lens.iter().map(|(&k, &v)| (k, v)).collect();
        large.sort_unstable_by_key(|p| p.0);
        pairs.extend(large);
    }
    if pairs.is_empty() {
        return (0.0, 0.0, 0.0, 0, 0, vec![0; extra_n.len()]);
    }

    let q2 = median_range(&pairs, 0, num_seqs);
    let (q1, q3) = if num_seqs.is_multiple_of(2) {
        (
            median_range(&pairs, 0, num_seqs / 2),
            median_range(&pairs, num_seqs / 2, num_seqs),
        )
    } else {
        (
            median_range(&pairs, 0, num_seqs / 2 + 1),
            median_range(&pairs, num_seqs / 2, num_seqs),
        )
    };

    // Descending by distinct length for N50 / N50_num / extra Nx
    let half = (sum_len as f64) * 0.5;
    let mut cum: u64 = 0;
    let mut n50: u64 = 0;
    let mut n50_num: u64 = 0;
    for (idx, &(len, cnt)) in pairs.iter().rev().enumerate() {
        cum += len * cnt;
        if (cum as f64) >= half {
            n50 = len;
            n50_num = (idx as u64) + 1;
            break;
        }
    }

    let mut extra_vals = Vec::with_capacity(extra_n.len());
    for &p in extra_n {
        let thresh = (sum_len as f64) * (p / 100.0);
        let mut c: u64 = 0;
        let mut val: u64 = 0;
        for &(len, cnt) in pairs.iter().rev() {
            c += len * cnt;
            if (c as f64) >= thresh {
                val = len;
                break;
            }
        }
        extra_vals.push(val);
    }

    (q1, q2, q3, n50, n50_num, extra_vals)
}

struct QualHist4 {
    h0: [u64; 256],
    h1: [u64; 256],
    h2: [u64; 256],
    h3: [u64; 256],
}

impl QualHist4 {
    fn new() -> Self {
        Self {
            h0: [0u64; 256],
            h1: [0u64; 256],
            h2: [0u64; 256],
            h3: [0u64; 256],
        }
    }

    #[inline]
    fn add(&mut self, qual: &[u8]) {
        let mut i = 0;
        let len = qual.len();
        while i + 4 <= len {
            self.h0[qual[i] as usize] += 1;
            self.h1[qual[i + 1] as usize] += 1;
            self.h2[qual[i + 2] as usize] += 1;
            self.h3[qual[i + 3] as usize] += 1;
            i += 4;
        }
        while i < len {
            self.h0[qual[i] as usize] += 1;
            i += 1;
        }
    }

    fn flush_into(&self, dst: &mut [u64; 256]) {
        for (k, d) in dst.iter_mut().enumerate() {
            *d += self.h0[k] + self.h1[k] + self.h2[k] + self.h3[k];
        }
    }
}

fn process_chunk_stats(
    chunk: &crate::fastx::RawChunk,
    cfg: &StatsCfg,
    scratch: &mut Vec<u8>,
    qhist: &mut QualHist4,
    acc: &mut PartialStats,
) -> Result<(), String> {
    if acc.format.is_none() {
        acc.format = Some(chunk.format);
    }
    let need_all = cfg.all || !cfg.extra_n.is_empty();
    let is_fastq = chunk.format == Format::Fastq;

    if !need_all && chunk.format == Format::Fasta && acc.seq_type.is_some() {
        if let Some((n, sum, mn, mx)) = try_fast_fasta_stats_chunk(chunk.data.as_slice())? {
            if n > 0 {
                acc.num_seqs += n;
                acc.sum_len += sum;
                if mn < acc.min_len {
                    acc.min_len = mn;
                }
                if mx > acc.max_len {
                    acc.max_len = mx;
                }
            }
            return Ok(());
        }
    }

    for_each_record_in_chunk(chunk, scratch, |rec| {
        let len = rec.seq.len() as u64;
        if acc.seq_type.is_none() {
            acc.seq_type = Some(
                cfg.forced_type
                    .unwrap_or_else(|| guess_seq_type(rec.seq, cfg.guess_len)),
            );
        }
        acc.num_seqs += 1;
        acc.sum_len += len;
        if len < acc.min_len {
            acc.min_len = len;
        }
        if len > acc.max_len {
            acc.max_len = len;
        }
        if need_all {
            let lu = rec.seq.len();
            if lu < SMALL_LEN_BUCKETS {
                acc.small_lens[lu] += 1;
            } else {
                *acc.large_lens.entry(len).or_insert(0) += 1;
            }
        }
        if cfg.all {
            if cfg.default_gaps {
                let (gc, gap) = count_gc_gap_default(rec.seq);
                acc.sum_gc += gc;
                acc.sum_gap += gap;
            } else {
                let (gc, _) = count_gc_gap_default(rec.seq);
                acc.sum_gc += gc;
                let mut g = 0u64;
                for &b in rec.seq {
                    g += cfg.gap_lut[b as usize] as u64;
                }
                acc.sum_gap += g;
            }
            if is_fastq {
                if let Some(q) = rec.qual {
                    qhist.add(q);
                }
            }
        }
        Ok(())
    })
}

fn stat_one_file(path: &str, cfg: &StatsCfg, threads: usize) -> Result<FileStats, String> {
    let label = if path == "-" {
        cfg.stdin_label.clone()
    } else if cfg.basename {
        Path::new(path)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string())
    } else {
        path.to_string()
    };

    let mut total = PartialStats::new();
    let basic_only = !cfg.all && cfg.extra_n.is_empty();

    if basic_only {
        if let Some(fast) = try_fast_fasta_stats_file(path, threads, cfg.forced_type, cfg.guess_len)? {
            let avg_len = if fast.num_seqs == 0 {
                0.0
            } else {
                (fast.sum_len as f64) / (fast.num_seqs as f64)
            };
            return Ok(FileStats {
                label,
                format: Format::Fasta,
                seq_type: fast.seq_type,
                num_seqs: fast.num_seqs,
                sum_len: fast.sum_len,
                min_len: fast.min_len,
                avg_len,
                max_len: fast.max_len,
                q1: 0.0,
                q2: 0.0,
                q3: 0.0,
                sum_gap: 0,
                n50: 0,
                n50_num: 0,
                q20: 0.0,
                q30: 0.0,
                avg_qual: 0.0,
                gc: 0.0,
                extra_nx: Vec::new(),
            });
        }
    }

    if let Some((map, format, ranges)) = open_mmap_chunks(path, DEFAULT_CHUNK_BYTES)? {
        if threads <= 1 || ranges.len() <= 1 {
            let mut scratch = Vec::new();
            let mut qhist = QualHist4::new();
            for (id, (start, end)) in ranges.into_iter().enumerate() {
                let chunk = RawChunk {
                    id: id as u64,
                    format,
                    data: ChunkData::Mmap {
                        map: map.clone(),
                        start,
                        end,
                    },
                };
                process_chunk_stats(&chunk, cfg, &mut scratch, &mut qhist, &mut total)?;
            }
            qhist.flush_into(&mut total.qual_hist);
        } else {
            let next_idx = AtomicUsize::new(0);
            let cancel = AtomicBool::new(false);
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let partials: Mutex<Vec<(u64, PartialStats)>> = Mutex::new(Vec::new());
            let set_err = |msg: String| {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(msg);
                }
                cancel.store(true, Ordering::SeqCst);
            };
            let n_workers = threads.min(ranges.len());
            let ranges_ref = &ranges;
            let map_ref = &map;
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    let next_ref = &next_idx;
                    let cancel_w = &cancel;
                    let set_err_w = &set_err;
                    let partials_ref = &partials;
                    s.spawn(move || {
                        let mut scratch = Vec::new();
                        let mut local = PartialStats::new();
                        let mut qhist = QualHist4::new();
                        let mut first_id = u64::MAX;
                        loop {
                            if cancel_w.load(Ordering::Relaxed) {
                                break;
                            }
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= ranges_ref.len() {
                                break;
                            }
                            let (start, end) = ranges_ref[idx];
                            if (idx as u64) < first_id {
                                first_id = idx as u64;
                            }
                            let chunk = RawChunk {
                                id: idx as u64,
                                format,
                                data: ChunkData::Mmap {
                                    map: map_ref.clone(),
                                    start,
                                    end,
                                },
                            };
                            if let Err(e) = process_chunk_stats(&chunk, cfg, &mut scratch, &mut qhist, &mut local) {
                                set_err_w(e);
                                break;
                            }
                        }
                        qhist.flush_into(&mut local.qual_hist);
                        partials_ref.lock().unwrap().push((first_id, local));
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            let mut vec = partials.into_inner().unwrap();
            vec.sort_by_key(|p| p.0);
            for (_, p) in vec {
                total.merge(p);
            }
        }
    } else {
        let reader = open_input_with_threads(path, threads)?;
        let reader: Box<dyn Read + Send> = if basic_only {
            match try_fast_fasta_stats_stream(reader, cfg.forced_type, cfg.guess_len)? {
                StreamStatsOutcome::Done(fmt, fast) => {
                    let avg_len = if fast.num_seqs == 0 {
                        0.0
                    } else {
                        (fast.sum_len as f64) / (fast.num_seqs as f64)
                    };
                    return Ok(FileStats {
                        label,
                        format: fmt,
                        seq_type: fast.seq_type,
                        num_seqs: fast.num_seqs,
                        sum_len: fast.sum_len,
                        min_len: fast.min_len,
                        avg_len,
                        max_len: fast.max_len,
                        q1: 0.0,
                        q2: 0.0,
                        q3: 0.0,
                        sum_gap: 0,
                        n50: 0,
                        n50_num: 0,
                        q20: 0.0,
                        q30: 0.0,
                        avg_qual: 0.0,
                        gc: 0.0,
                        extra_nx: Vec::new(),
                    });
                }
                StreamStatsOutcome::NotFasta(first_block, rest) => {
                    Box::new(Cursor::new(first_block).chain(rest))
                }
            }
        } else {
            reader
        };
        let mut cr = FastxChunkReader::new(reader);

        if threads <= 1 {
            let mut scratch = Vec::new();
            let mut raw_buf = Vec::with_capacity(1024 * 1024);
            let mut qhist = QualHist4::new();
            while let Some(chunk) = cr.next_chunk_reuse(raw_buf)? {
                process_chunk_stats(&chunk, cfg, &mut scratch, &mut qhist, &mut total)?;
                raw_buf = chunk.data.into_owned_vec().unwrap_or_else(|| Vec::with_capacity(1024 * 1024));
            }
            qhist.flush_into(&mut total.qual_hist);
        } else {
            let cap = (threads * 2).max(4);
            let (tx, rx) = bounded(cap);
            let (tx_free, rx_free) = bounded::<Vec<u8>>(cap + threads + 2);
            let cancel = AtomicBool::new(false);
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let partials: Mutex<Vec<(u64, PartialStats)>> = Mutex::new(Vec::new());

            let set_err = |msg: String| {
                {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(msg);
                    }
                }
                cancel.store(true, Ordering::SeqCst);
            };

            std::thread::scope(|s| {
                let cancel_r = &cancel;
                let set_err_r = &set_err;
                s.spawn(move || {
                    let _tx = tx;
                    loop {
                        if cancel_r.load(Ordering::Relaxed) {
                            break;
                        }
                        let reuse = rx_free.try_recv().unwrap_or_else(|_| Vec::with_capacity(1024 * 1024));
                        match cr.next_chunk_reuse(reuse) {
                            Ok(Some(chunk)) => {
                                if _tx.send(chunk).is_err() {
                                    break;
                                }
                            }
                            Ok(None) => break,
                            Err(e) => {
                                set_err_r(e);
                                break;
                            }
                        }
                    }
                });

                for _ in 0..threads {
                    let rx_w = rx.clone();
                    let tx_f = tx_free.clone();
                    let cancel_w = &cancel;
                    let set_err_w = &set_err;
                    let partials_ref = &partials;
                    s.spawn(move || {
                        let mut scratch = Vec::new();
                        let mut local = PartialStats::new();
                        let mut qhist = QualHist4::new();
                        let mut first_id = u64::MAX;
                        while let Ok(chunk) = rx_w.recv() {
                            if cancel_w.load(Ordering::Relaxed) {
                                if let Some(v) = chunk.data.into_owned_vec() {
                                    let _ = tx_f.try_send(v);
                                }
                                break;
                            }
                            if chunk.id < first_id {
                                first_id = chunk.id;
                            }
                            let res = process_chunk_stats(&chunk, cfg, &mut scratch, &mut qhist, &mut local);
                            if let Some(v) = chunk.data.into_owned_vec() {
                                let _ = tx_f.try_send(v);
                            }
                            if let Err(e) = res {
                                set_err_w(e);
                                break;
                            }
                        }
                        qhist.flush_into(&mut local.qual_hist);
                        partials_ref.lock().unwrap().push((first_id, local));
                    });
                }
                drop(rx);
                drop(tx_free);
            });

            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            let mut vec = partials.into_inner().unwrap();
            vec.sort_by_key(|p| p.0);
            for (_, p) in vec {
                total.merge(p);
            }
        }
    }

    let format = total.format.unwrap_or(Format::Unknown);
    let min_len = if total.num_seqs == 0 { 0 } else { total.min_len };
    let avg_len = if total.num_seqs == 0 {
        0.0
    } else {
        (total.sum_len as f64) / (total.num_seqs as f64)
    };

    let (q1, q2, q3, n50, n50_num, extra_nx) = if cfg.all || !cfg.extra_n.is_empty() {
        compute_quartiles_and_nx(
            &total.small_lens,
            &total.large_lens,
            total.num_seqs,
            total.sum_len,
            &cfg.extra_n,
        )
    } else {
        (0.0, 0.0, 0.0, 0, 0, Vec::new())
    };

    let (q20, q30, avg_qual, gc) = if cfg.all && total.sum_len > 0 {
        let mut q20_cnt = 0u64;
        let mut q30_cnt = 0u64;
        let mut q_tot = 0u64;
        if format == Format::Fastq {
            for (byte_val, &cnt) in total.qual_hist.iter().enumerate() {
                if cnt > 0 {
                    q_tot += cnt;
                    let q = (byte_val as u8).saturating_sub(cfg.qual_offset);
                    if q >= 20 {
                        q20_cnt += cnt;
                    }
                    if q >= 30 {
                        q30_cnt += cnt;
                    }
                }
            }
        }
        let q20_pct = if q_tot > 0 {
            (q20_cnt as f64) * 100.0 / (q_tot as f64)
        } else {
            0.0
        };
        let q30_pct = if q_tot > 0 {
            (q30_cnt as f64) * 100.0 / (q_tot as f64)
        } else {
            0.0
        };
        let aq = if q_tot > 0 {
            avg_qual_from_hist(&total.qual_hist, cfg.qual_offset)
        } else {
            0.0
        };
        let gc_pct = (total.sum_gc as f64) * 100.0 / (total.sum_len as f64);
        (q20_pct, q30_pct, aq, gc_pct)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    Ok(FileStats {
        label,
        format,
        seq_type: total.seq_type,
        num_seqs: total.num_seqs,
        sum_len: total.sum_len,
        min_len,
        avg_len,
        max_len: total.max_len,
        q1,
        q2,
        q3,
        sum_gap: total.sum_gap,
        n50,
        n50_num,
        q20,
        q30,
        avg_qual,
        gc,
        extra_nx,
    })
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len <= 3 {
        return s;
    }
    let mut out = String::with_capacity(len + len / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn fmt_pretty_float(val: f64, decimals: usize) -> String {
    let s = format!("{:.*}", decimals, val);
    // Split integer and fractional parts, add commas to integer part, strip trailing zeros
    let (int_part, frac_part) = match s.split_once('.') {
        Some((i, f)) => (i, f),
        None => (s.as_str(), ""),
    };
    let int_fmt = if let Ok(n) = int_part.parse::<u64>() {
        fmt_commas(n)
    } else {
        int_part.to_string()
    };
    let trimmed = frac_part.trim_end_matches('0');
    if trimmed.is_empty() {
        int_fmt
    } else {
        format!("{}.{}", int_fmt, trimmed)
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('a'), long: "all", kind: ArgKind::Bool },
        FlagSpec { short: Some('T'), long: "tabular", kind: ArgKind::Bool },
        FlagSpec { short: Some('b'), long: "basename", kind: ArgKind::Bool },
        FlagSpec { short: Some('e'), long: "skip-err", kind: ArgKind::Bool },
        FlagSpec { short: Some('S'), long: "skip-file-check", kind: ArgKind::Bool },
        FlagSpec { short: Some('G'), long: "gap-letters", kind: ArgKind::Value },
        FlagSpec { short: Some('E'), long: "fq-encoding", kind: ArgKind::Value },
        FlagSpec { short: Some('i'), long: "stdin-label", kind: ArgKind::Value },
        FlagSpec { short: Some('N'), long: "N", kind: ArgKind::MultiCsv },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let all = parsed.flag("all");
    let tabular = parsed.flag("tabular");
    let basename = parsed.flag("basename");
    let skip_err = parsed.flag("skip-err");
    let gap_str = parsed.val("gap-letters").unwrap_or("- .");
    let default_gaps = gap_str == "- .";
    let mut gap_lut = [0u8; 256];
    for b in gap_str.bytes() {
        gap_lut[b as usize] = 1;
    }
    let qual_offset = fq_encoding_offset(parsed.val("fq-encoding").unwrap_or("sanger"))?;
    let stdin_label = parsed.val("stdin-label").unwrap_or("-").to_string();
    let forced_type = SeqType::from_opt(&parsed.global.seq_type)?;

    let mut extra_n = Vec::new();
    let mut extra_n_names = Vec::new();
    for s in parsed.multi("N") {
        let v: f64 = s
            .parse()
            .map_err(|_| format!("invalid -N value '{}'", s))?;
        if !(0.0..=100.0).contains(&v) {
            return Err(format!("-N value out of range [0, 100]: {}", s));
        }
        extra_n.push(v);
        extra_n_names.push(format!("N{}", s));
    }

    let files = parsed.input_files()?;
    let cfg = StatsCfg {
        all,
        extra_n,
        default_gaps,
        gap_lut,
        qual_offset,
        forced_type,
        guess_len: parsed.global.alphabet_guess_seq_length,
        basename,
        stdin_label,
    };

    let threads = parsed.global.threads.max(1);
    let results: Vec<Result<FileStats, String>> = if files.len() > 1 && threads > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.min(files.len()))
            .build()
            .map_err(|e| format!("thread pool error: {}", e))?;
        let per_file_threads = (threads / files.len()).max(1);
        pool.install(|| {
            files
                .par_iter()
                .map(|p| stat_one_file(p, &cfg, per_file_threads))
                .collect()
        })
    } else {
        files
            .iter()
            .map(|p| stat_one_file(p, &cfg, threads))
            .collect()
    };

    let mut stats_rows = Vec::with_capacity(results.len());
    for res in results {
        match res {
            Ok(st) => stats_rows.push(st),
            Err(e) => {
                if skip_err {
                    eprintln!("[WARN] {}", e);
                } else {
                    return Err(e);
                }
            }
        }
    }

    let mut headers: Vec<String> = vec![
        "file", "format", "type", "num_seqs", "sum_len", "min_len", "avg_len", "max_len",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if all {
        for h in [
            "Q1", "Q2", "Q3", "sum_gap", "N50", "N50_num", "Q20(%)", "Q30(%)", "AvgQual", "GC(%)",
        ] {
            headers.push(h.to_string());
        }
    }
    headers.extend(extra_n_names);

    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut text = String::with_capacity(1024);

    if tabular {
        text.push_str(&headers.join("\t"));
        text.push('\n');
        for st in &stats_rows {
            let fmt_str = match st.format {
                Format::Fasta => "FASTA",
                Format::Fastq => "FASTQ",
                Format::Unknown => "",
            };
            let type_str = st.seq_type.map(|t| t.as_str()).unwrap_or("");
            text.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}",
                st.label, fmt_str, type_str, st.num_seqs, st.sum_len, st.min_len, st.avg_len, st.max_len
            ));
            if all {
                text.push_str(&format!(
                    "\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
                    st.q1, st.q2, st.q3, st.sum_gap, st.n50, st.n50_num, st.q20, st.q30, st.avg_qual, st.gc
                ));
            }
            for &v in &st.extra_nx {
                text.push('\t');
                text.push_str(&v.to_string());
            }
            text.push('\n');
        }
    } else {
        let mut rows: Vec<Vec<String>> = Vec::with_capacity(stats_rows.len() + 1);
        rows.push(headers);
        for st in &stats_rows {
            let fmt_str = match st.format {
                Format::Fasta => "FASTA",
                Format::Fastq => "FASTQ",
                Format::Unknown => "",
            };
            let type_str = st.seq_type.map(|t| t.as_str()).unwrap_or("");
            let mut r = vec![
                st.label.clone(),
                fmt_str.to_string(),
                type_str.to_string(),
                fmt_commas(st.num_seqs),
                fmt_commas(st.sum_len),
                fmt_commas(st.min_len),
                fmt_pretty_float(st.avg_len, 1),
                fmt_commas(st.max_len),
            ];
            if all {
                r.push(fmt_pretty_float(st.q1, 1));
                r.push(fmt_pretty_float(st.q2, 1));
                r.push(fmt_pretty_float(st.q3, 1));
                r.push(fmt_commas(st.sum_gap));
                r.push(fmt_commas(st.n50));
                r.push(fmt_commas(st.n50_num));
                r.push(fmt_pretty_float(st.q20, 2));
                r.push(fmt_pretty_float(st.q30, 2));
                r.push(fmt_pretty_float(st.avg_qual, 2));
                r.push(fmt_pretty_float(st.gc, 2));
            }
            for &v in &st.extra_nx {
                r.push(fmt_commas(v));
            }
            rows.push(r);
        }

        let ncols = rows[0].len();
        let mut widths = vec![0usize; ncols];
        for r in &rows {
            for (c, cell) in r.iter().enumerate() {
                if cell.len() > widths[c] {
                    widths[c] = cell.len();
                }
            }
        }
        for r in &rows {
            for (c, cell) in r.iter().enumerate() {
                if c > 0 {
                    text.push_str("  ");
                }
                if c < 3 {
                    // Left-align file, format, type
                    text.push_str(cell);
                    if c + 1 < ncols {
                        for _ in cell.len()..widths[c] {
                            text.push(' ');
                        }
                    }
                } else {
                    // Right-align numeric columns
                    for _ in cell.len()..widths[c] {
                        text.push(' ');
                    }
                    text.push_str(cell);
                }
            }
            text.push('\n');
        }
    }

    out.write_all(text.as_bytes())?;
    out.finish()?;
    Ok(())
}

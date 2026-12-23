use std::cmp::Ordering;
use std::io::{self, Write};

use rayon::prelude::*;

use crate::io::{
    default_threads, index_chroms, lookup_chrom_slice, unescape_delim, BedError, BedRec, BedStream,
    InputData, OutBuf,
};

fn print_help() {
    println!(
        "closest-features (bedops-fast 0.1.0)\n\
         \n\
         Usage:\n\
         \x20 closest-features [options] <input.bed> <query.bed>\n\
         \n\
         Options:\n\
         \x20 --closest          Report only the single closest element (ties go to left)\n\
         \x20 --dist             Include signed distances (0 for overlaps)\n\
         \x20 --no-overlaps      Ignore overlapping query elements\n\
         \x20 --no-ref           Do not print the reference input element\n\
         \x20 --no-query         Do not print the query feature column(s)\n\
         \x20 --shortest         Prefer shorter element on exact distance ties\n\
         \x20 --delim <str>      Column delimiter (default '|')\n\
         \x20 --chrom <chr>      Process only the specified chromosome\n\
         \x20 --ec               Validate input sorting and BED formatting strictly\n\
         \x20 --header           Skip header lines\n\
         \x20 --help             Show this help message\n\
         \x20 --version          Show version information"
    );
}

#[inline]
fn is_left_overlap(rs: u64, re: u64, qs: u64, qe: u64) -> bool {
    qs <= rs || (qe < re && (qs - rs) < (re - qs) && (qs - rs) <= (re - qe + 1))
}

#[derive(Clone, Copy)]
struct QRec<'a> {
    start: u64,
    end: u64,
    line: &'a [u8],
}

impl<'a> From<BedRec<'a>> for QRec<'a> {
    #[inline]
    fn from(r: BedRec<'a>) -> Self {
        Self {
            start: r.start,
            end: r.end,
            line: r.line,
        }
    }
}

struct CfOpts {
    closest: bool,
    dist: bool,
    no_overlaps: bool,
    no_ref: bool,
    no_query: bool,
    shortest: bool,
    delim: Vec<u8>,
    chrom: Option<Vec<u8>>,
    ec: bool,
    header: bool,
}

fn emit_feature(
    out: &mut OutBuf<'_>,
    opts: &CfOpts,
    first_col: &mut bool,
    feat: Option<(&[u8], i64)>,
) {
    if !opts.no_query {
        if !*first_col {
            out.push_bytes(&opts.delim);
        }
        *first_col = false;
        match feat {
            Some((line, _)) => out.push_bytes(line),
            None => out.push_bytes(b"NA"),
        }
    }
    if opts.dist {
        if !*first_col {
            out.push_bytes(&opts.delim);
        }
        *first_col = false;
        match feat {
            Some((_, d)) => out.push_i64(d),
            None => out.push_bytes(b"NA"),
        }
    }
}

fn sweep_closest<'a>(
    r_stream: &mut BedStream<'a>,
    q_stream: &mut BedStream<'a>,
    opts: &CfOpts,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut cur_chrom: Option<&[u8]> = None;
    let mut best_non_l: Option<QRec<'_>> = None;
    let mut active: Vec<QRec<'_>> = Vec::with_capacity(64);
    let mut q_peek: Option<BedRec<'_>> = q_stream.next_rec()?;

    while let Some(r) = r_stream.next_rec()? {
        if cur_chrom != Some(r.chrom) {
            cur_chrom = Some(r.chrom);
            best_non_l = None;
            active.clear();
            while let Some(q) = q_peek {
                if q.chrom < r.chrom {
                    q_peek = q_stream.next_rec()?;
                } else {
                    break;
                }
            }
        }

        let mut write_idx = 0usize;
        for idx in 0..active.len() {
            let q = active[idx];
            if q.end <= r.start {
                update_best_non_l(&mut best_non_l, q, opts.shortest);
            } else {
                active[write_idx] = q;
                write_idx += 1;
            }
        }
        active.truncate(write_idx);

        while let Some(q) = q_peek {
            if q.chrom != r.chrom || q.start >= r.end {
                break;
            }
            let qr = QRec::from(q);
            if qr.end <= r.start {
                update_best_non_l(&mut best_non_l, qr, opts.shortest);
            } else {
                active.push(qr);
            }
            q_peek = q_stream.next_rec()?;
        }

        let mut best_non_r: Option<QRec<'_>> = None;
        let mut left_le: Option<QRec<'_>> = None;
        let mut left_gt: Option<QRec<'_>> = None;
        let mut right_ovr: Option<QRec<'_>> = None;

        for &q in &active {
            if q.start >= r.end {
                if best_non_r.is_none() {
                    best_non_r = Some(q);
                }
            } else if q.end > r.start {
                if !opts.no_overlaps {
                    if is_left_overlap(r.start, r.end, q.start, q.end) {
                        if q.start <= r.start {
                            left_le = Some(q);
                        } else if left_gt.is_none() {
                            left_gt = Some(q);
                        }
                    } else {
                        right_ovr = Some(q);
                    }
                }
            }
        }

        if best_non_r.is_none() {
            if let Some(q) = q_peek {
                if q.chrom == r.chrom && q.start >= r.end {
                    best_non_r = Some(QRec::from(q));
                }
            }
        }

        let left_res: Option<(&[u8], i64)> = if let Some(q) = left_le.or(left_gt) {
            Some((q.line, 0))
        } else if let Some(q) = best_non_l {
            let d = -((r.start - q.end + 1) as i64);
            Some((q.line, d))
        } else {
            None
        };

        let right_res: Option<(&[u8], i64)> = if let Some(q) = right_ovr {
            Some((q.line, 0))
        } else if let Some(q) = best_non_r {
            let d = (q.start - r.end + 1) as i64;
            Some((q.line, d))
        } else {
            None
        };

        let mut first_col = true;
        if !opts.no_ref {
            out.push_bytes(r.line);
            first_col = false;
        }

        if opts.closest || opts.shortest {
            let chosen = match (left_res, right_res) {
                (Some(l), Some(ri)) => {
                    let dl = l.1.unsigned_abs();
                    let dr = ri.1.unsigned_abs();
                    match dl.cmp(&dr) {
                        Ordering::Less | Ordering::Equal => Some(l),
                        Ordering::Greater => Some(ri),
                    }
                }
                (Some(l), None) => Some(l),
                (None, Some(ri)) => Some(ri),
                (None, None) => None,
            };
            emit_feature(out, opts, &mut first_col, chosen);
        } else {
            emit_feature(out, opts, &mut first_col, left_res);
            emit_feature(out, opts, &mut first_col, right_res);
        }

        out.push_byte(b'\n');
        out.maybe_flush()?;
    }

    if opts.ec {
        while q_stream.next_rec()?.is_some() {}
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), BedError> {
    let mut opts = CfOpts {
        closest: false,
        dist: false,
        no_overlaps: false,
        no_ref: false,
        no_query: false,
        shortest: false,
        delim: b"|".to_vec(),
        chrom: None,
        ec: false,
        header: false,
    };
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            "--version" | "-V" => {
                println!("closest-features (bedops-fast 0.1.0)");
                return Ok(());
            }
            "--closest" => opts.closest = true,
            "--dist" => opts.dist = true,
            "--no-overlaps" => opts.no_overlaps = true,
            "--no-ref" => opts.no_ref = true,
            "--no-query" => opts.no_query = true,
            "--shortest" => opts.shortest = true,
            "--ec" => opts.ec = true,
            "--header" => opts.header = true,
            "--delim" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--delim requires a value".into()))?;
                opts.delim = unescape_delim(v);
            }
            "--chrom" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--chrom requires a chromosome name".into()))?;
                opts.chrom = Some(v.as_bytes().to_vec());
            }
            "-" => files.push("-".into()),
            s if s.starts_with("--") => {
                return Err(BedError::Usage(format!(
                    "unknown option '{s}' for closest-features"
                )));
            }
            _ => files.push(args[i].clone()),
        }
        i += 1;
    }

    if files.len() != 2 {
        return Err(BedError::Usage(
            "closest-features requires exactly 2 input files: <input.bed> <query.bed>".into(),
        ));
    }

    let r_data = InputData::open(&files[0])?;
    let q_data = InputData::open(&files[1])?;
    let r_bytes = r_data.as_bytes();
    let q_bytes = q_data.as_bytes();

    let threads = default_threads();
    let can_parallel = !opts.ec
        && opts.chrom.is_none()
        && threads > 1
        && (r_bytes.len() + q_bytes.len()) >= 512 * 1024;

    if can_parallel {
        let r_idx = index_chroms(r_bytes, opts.header);
        if r_idx.len() >= 2 {
            let q_idx = index_chroms(q_bytes, opts.header);
            let n_threads = threads.min(r_idx.len());
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| BedError::Io(format!("failed to create thread pool: {e}")))?;

            let stdout = io::stdout();
            let mut lock = stdout.lock();

            for wave in r_idx.chunks(n_threads) {
                let bufs: Vec<Vec<u8>> = pool.install(|| {
                    wave.par_iter()
                        .map(|&(ch, rs, re)| {
                            let (qs, qe) = lookup_chrom_slice(&q_idx, ch);
                            let mut r_stream =
                                BedStream::from_range(r_bytes, rs, re, &files[0], opts.header);
                            let mut q_stream =
                                BedStream::from_range(q_bytes, qs, qe, &files[1], opts.header);
                            let mut out_vec = Vec::with_capacity((re - rs).saturating_mul(2));
                            let mut out = OutBuf::from_vec(&mut out_vec);
                            sweep_closest(&mut r_stream, &mut q_stream, &opts, &mut out)?;
                            drop(out);
                            Ok(out_vec)
                        })
                        .collect::<Result<Vec<_>, BedError>>()
                })?;
                for b in bufs {
                    if !b.is_empty() {
                        lock.write_all(&b)?;
                    }
                }
            }
            lock.flush()?;
            return Ok(());
        }
    }

    let mut r_stream = BedStream::new(
        r_bytes,
        &files[0],
        opts.header,
        opts.ec,
        opts.chrom.as_deref(),
    );
    let mut q_stream = BedStream::new(
        q_bytes,
        &files[1],
        opts.header,
        opts.ec,
        opts.chrom.as_deref(),
    );
    let stdout = io::stdout();
    let mut out = OutBuf::new(stdout.lock());
    sweep_closest(&mut r_stream, &mut q_stream, &opts, &mut out)?;
    out.flush()
}

#[inline]
fn update_best_non_l<'a>(best: &mut Option<QRec<'a>>, cand: QRec<'a>, shortest: bool) {
    match best {
        None => *best = Some(cand),
        Some(prev) => {
            if cand.end > prev.end {
                *best = Some(cand);
            } else if cand.end == prev.end {
                if shortest {
                    if (cand.end - cand.start) < (prev.end - prev.start) {
                        *best = Some(cand);
                    }
                } else {
                    *best = Some(cand);
                }
            }
        }
    }
}

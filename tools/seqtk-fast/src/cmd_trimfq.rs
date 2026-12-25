use crate::fastx::{
    ChunkedStreamReader, FastxRec, PlainFile, RawInput, SliceScanner, StdoutWriter, StreamReader,
};
use crate::parallel::{
    resolve_threads, run_parallel_plain_ordered, run_parallel_stream_ordered, split_plain_fastx,
};
use crate::simd;
use crate::OptParser;
use std::io;

struct TrimOpts {
    min_len: usize,
    left: usize,
    right: usize,
    fixed_len: isize,
    delta: [f64; 256],
    all_pos_thresh: Option<i8>,
}

impl TrimOpts {
    fn new(param: f64, min_len: usize, left: usize, right: usize, fixed_len: isize) -> Self {
        let mut q_int2real = [0.0f64; 128];
        for (i, slot) in q_int2real.iter_mut().enumerate() {
            *slot = 10.0f64.powf(-((i as i32 - 33) as f64) / 10.0);
        }
        let mut delta = [0.0f64; 256];
        for (b, slot) in delta.iter_mut().enumerate() {
            let q = ((b as u8) as i8 as i32).clamp(36, 127);
            *slot = param - q_int2real[q as usize];
        }
        let mut all_pos_thresh = None;
        for q in 36..=127 {
            if delta[q as usize] > 0.0 {
                all_pos_thresh = Some(q as i8);
                break;
            }
        }
        Self {
            min_len,
            left,
            right,
            fixed_len,
            delta,
            all_pos_thresh,
        }
    }
}

#[inline]
fn trim_bounds(seq_len: usize, qual: &[u8], opts: &TrimOpts) -> (usize, usize) {
    if opts.left != 0 || opts.right != 0 || opts.fixed_len > 0 {
        let mut beg = opts.left as isize;
        let mut end = (seq_len as isize) - (opts.right as isize);
        if beg >= end {
            beg = 0;
            end = 0;
        }
        if opts.fixed_len > 0 && end - beg > opts.fixed_len {
            end = beg + opts.fixed_len;
        }
        return (beg.max(0) as usize, end.max(0) as usize);
    }

    if qual.len() <= opts.min_len {
        return (0, seq_len);
    }

    // SIMD fast path: if every quality byte has delta > 0, Mott score increases monotonically -> keep full read!
    if let Some(thresh) = opts.all_pos_thresh {
        if simd::all_qual_ge(qual, thresh) {
            return (0, qual.len());
        }
    }

    let mut beg = 0usize;
    let mut tmp = 0usize;
    let mut end = qual.len();
    let mut s = 0.0f64;
    let mut max = 0.0f64;

    for (i, &qb) in qual.iter().enumerate() {
        s += opts.delta[qb as usize];
        if s > max {
            max = s;
            beg = tmp;
            end = i + 1;
        }
        if s < 0.0 {
            s = 0.0;
            tmp = i + 1;
        }
    }

    if max == 0.0 {
        beg = 0;
        end = opts.min_len;
    }

    if end - beg < opts.min_len {
        let mut is: i32 = 0;
        for &qb in qual.iter().take(opts.min_len) {
            is += (qb as i8 as i32) - 33;
        }
        let mut imax = is;
        beg = 0;
        for i in opts.min_len..qual.len() {
            is += (qual[i] as i8 as i32) - (qual[i - opts.min_len] as i8 as i32);
            if imax < is {
                imax = is;
                beg = i - opts.min_len + 1;
            }
        }
        end = beg + opts.min_len;
    }

    (beg, end)
}

#[inline]
fn process_record_into(rec: FastxRec<'_>, opts: &TrimOpts, out: &mut Vec<u8>) {
    let (beg, end) = trim_bounds(rec.seq.len(), rec.qual, opts);
    let has_qual = !rec.qual.is_empty();
    let slen = end - beg;
    let extra = if !rec.comment.is_empty() { 1 + rec.comment.len() } else { 0 };
    let qextra = if has_qual { 3 + slen } else { 0 };
    out.reserve(1 + rec.name.len() + extra + 1 + slen + 1 + qextra);
    out.push(if has_qual { b'@' } else { b'>' });
    out.extend_from_slice(rec.name);
    if !rec.comment.is_empty() {
        out.push(b' ');
        out.extend_from_slice(rec.comment);
    }
    out.push(b'\n');
    out.extend_from_slice(&rec.seq[beg..end]);
    out.push(b'\n');
    if has_qual {
        out.extend_from_slice(b"+\n");
        out.extend_from_slice(&rec.qual[beg..end]);
        out.push(b'\n');
    }
}

fn process_chunk(chunk: &[u8], opts: &TrimOpts) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(chunk.len());
    let mut scanner = SliceScanner::new(chunk);
    while let Ok(Some(rec)) = scanner.next_record() {
        process_record_into(rec, opts, &mut out);
    }
    Ok(out)
}

pub fn run(args: &[String], global_threads: usize) -> i32 {
    let mut param = 0.05f64;
    let mut min_len = 30usize;
    let mut left = 0usize;
    let mut right = 0usize;
    let mut fixed_len = -1isize;
    let mut threads = global_threads;

    let mut parser = OptParser::new(args, "l:q:b:e:L:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'q' => param = val.unwrap().parse().unwrap_or(0.05),
            'l' => min_len = val.unwrap().parse::<i32>().unwrap_or(30).max(0) as usize,
            'b' => left = val.unwrap().parse::<i32>().unwrap_or(0).max(0) as usize,
            'e' => right = val.unwrap().parse::<i32>().unwrap_or(0).max(0) as usize,
            'L' => fixed_len = val.unwrap().parse::<isize>().unwrap_or(-1),
            '@' => threads = val.unwrap().parse().unwrap_or(0),
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() {
        eprintln!();
        eprintln!("Usage:   seqtk trimfq [options] <in.fq>\n");
        eprintln!(
            "Options: -q FLOAT    error rate threshold (disabled by -b/-e) [{:.2}]",
            param
        );
        eprintln!(
            "         -l INT      maximally trim down to INT bp (disabled by -b/-e) [{}]",
            min_len
        );
        eprintln!("         -b INT      trim INT bp from left (non-zero to disable -q/-l) [0]");
        eprintln!("         -e INT      trim INT bp from right (non-zero to disable -q/-l) [0]");
        eprintln!(
            "         -L INT      retain at most INT bp from the 5'-end (non-zero to disable -q/-l) [0]"
        );
        eprintln!();
        return 1;
    }

    let opts = TrimOpts::new(param, min_len, left, right, fixed_len);
    let path = pos_args[0].as_str();

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());

    let res: io::Result<()> = (|| {
        if let Some(pf) = PlainFile::open_if_plain(path)? {
            let eff_t = resolve_threads(threads, Some(pf.len()));
            if eff_t > 1 {
                if let Some(slices) = split_plain_fastx(&pf, 2 * 1024 * 1024)? {
                    run_parallel_plain_ordered(
                        &pf,
                        &slices,
                        eff_t,
                        |s| process_chunk(s, &opts),
                        |buf| writer.write_all(buf),
                    )?;
                    return writer.flush();
                }
            }
        } else {
            let eff_t = resolve_threads(threads, None);
            if eff_t > 1 {
                let raw = RawInput::open(path)?;
                let chunked = ChunkedStreamReader::from_raw(raw);
                run_parallel_stream_ordered(
                    chunked,
                    eff_t,
                    2 * 1024 * 1024,
                    |c| process_chunk(c, &opts),
                    |buf| writer.write_all(buf),
                )?;
                return writer.flush();
            }
        }

        let mut out = Vec::with_capacity(1024 * 1024);
        let mut reader = StreamReader::open(path)?;
        while let Some(rec) = reader.next_record()? {
            process_record_into(rec, &opts, &mut out);
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    match res {
        Ok(()) => 0,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("[trimfq] I/O error: {}", e);
            1
        }
    }
}

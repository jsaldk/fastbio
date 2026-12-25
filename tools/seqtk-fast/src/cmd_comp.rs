use crate::fastx::{
    push_i64, push_u64, read_reg_map, ChunkedStreamReader, FastxRec, PlainFile, RawInput, RegMap,
    SliceScanner, StdoutWriter, StreamReader,
};
use crate::parallel::{
    resolve_threads, run_parallel_plain_ordered, run_parallel_stream_ordered, split_plain_fastx,
};
use crate::simd;
use crate::OptParser;
use std::io::{self, IsTerminal};

#[inline]
fn comp_counts_parallel_if_huge(
    seq: &[u8],
    prev_b: u8,
    next_b: u8,
    upper_only: bool,
    threads: usize,
) -> [i64; 11] {
    if threads <= 1 || seq.len() < 4 * 1024 * 1024 {
        let mut cnt = [0i64; 11];
        simd::comp_counts(seq, prev_b, next_b, upper_only, &mut cnt);
        return cnt;
    }
    let chunk = seq.len().div_ceil(threads);
    let mut totals = [0i64; 11];
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let s = t * chunk;
            if s >= seq.len() {
                break;
            }
            let e = (s + chunk).min(seq.len());
            let pb = if s > 0 { seq[s - 1] } else { prev_b };
            let nb = if e < seq.len() { seq[e] } else { next_b };
            let slice = &seq[s..e];
            handles.push(scope.spawn(move || {
                let mut local = [0i64; 11];
                simd::comp_counts(slice, pb, nb, upper_only, &mut local);
                local
            }));
        }
        for h in handles {
            if let Ok(local) = h.join() {
                for i in 0..11 {
                    totals[i] += local[i];
                }
            }
        }
    });
    totals
}

#[inline]
fn format_comp_record(
    rec: FastxRec<'_>,
    upper_only: bool,
    reg_map: Option<&RegMap>,
    intra_threads: usize,
    out: &mut Vec<u8>,
) {
    let seq = rec.seq;
    if let Some(map) = reg_map {
        if let Some(iter) = map.get_iter(rec.name) {
            for (beg_i, end_i) in iter {
                let beg = beg_i.max(0) as usize;
                let end = end_i.max(0) as usize;
                let eff_beg = beg.min(seq.len());
                let eff_end = end.min(seq.len());
                let cnt = if eff_beg < eff_end {
                    let pb = if eff_beg > 0 { seq[eff_beg - 1] } else { 0 };
                    let nb = if eff_end < seq.len() { seq[eff_end] } else { 0 };
                    comp_counts_parallel_if_huge(
                        &seq[eff_beg..eff_end],
                        pb,
                        nb,
                        upper_only,
                        intra_threads,
                    )
                } else {
                    [0i64; 11]
                };
                out.extend_from_slice(rec.name);
                out.push(b'\t');
                push_i64(out, beg_i as i64);
                out.push(b'\t');
                push_i64(out, end_i as i64);
                for &v in &cnt {
                    out.push(b'\t');
                    push_i64(out, v);
                }
                out.push(b'\n');
            }
        }
    } else {
        let cnt = comp_counts_parallel_if_huge(seq, 0, 0, upper_only, intra_threads);
        out.reserve(rec.name.len() + 128);
        out.extend_from_slice(rec.name);
        out.push(b'\t');
        push_u64(out, seq.len() as u64);
        for &v in &cnt {
            out.push(b'\t');
            push_i64(out, v);
        }
        out.push(b'\n');
    }
}

fn process_chunk(chunk: &[u8], upper_only: bool, reg_map: Option<&RegMap>) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(chunk.len() / 5 + 4096);
    let mut scanner = SliceScanner::new(chunk);
    while let Ok(Some(rec)) = scanner.next_record() {
        format_comp_record(rec, upper_only, reg_map, 1, &mut out);
    }
    Ok(out)
}

pub fn run(args: &[String], global_threads: usize) -> i32 {
    let mut upper_only = false;
    let mut reg_file: Option<String> = None;
    let mut threads = global_threads;

    let mut parser = OptParser::new(args, "ur:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'u' => upper_only = true,
            'r' => reg_file = Some(val.unwrap().to_string()),
            '@' => threads = val.unwrap().parse().unwrap_or(0),
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() && io::stdin().is_terminal() {
        eprintln!("Usage:  seqtk comp [-u] [-r in.bed] <in.fa>\n");
        eprintln!("Output format: chr, length, #A, #C, #G, #T, #2, #3, #4, #CpG, #tv, #ts, #CpG-ts");
        return 1;
    }

    let reg_map = match reg_file {
        Some(rf) => match read_reg_map(&rf) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("[comp] failed to read {}: {}", rf, e);
                return 1;
            }
        },
        None => None,
    };

    let path = if pos_args.is_empty() {
        "-"
    } else {
        pos_args[0].as_str()
    };

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());

    let res: io::Result<()> = (|| {
        if let Some(pf) = PlainFile::open_if_plain(path)? {
            let eff_t = resolve_threads(threads, Some(pf.len()));
            if eff_t > 1 {
                if let Some(slices) = split_plain_fastx(&pf, 2 * 1024 * 1024)? {
                    if slices.len() >= 2 {
                        run_parallel_plain_ordered(
                            &pf,
                            &slices,
                            eff_t,
                            |s| process_chunk(s, upper_only, reg_map.as_ref()),
                            |buf| writer.write_all(buf),
                        )?;
                        return writer.flush();
                    }
                }
            }
            let mut out = Vec::with_capacity(1024 * 1024);
            let mut reader = StreamReader::open(path)?;
            while let Some(rec) = reader.next_record()? {
                format_comp_record(rec, upper_only, reg_map.as_ref(), eff_t, &mut out);
                if out.len() >= 1024 * 1024 {
                    writer.write_all(&out)?;
                    out.clear();
                }
            }
            if !out.is_empty() {
                writer.write_all(&out)?;
            }
            return writer.flush();
        }

        let eff_t = resolve_threads(threads, None);
        if eff_t > 1 {
            let raw = RawInput::open(path)?;
            let chunked = ChunkedStreamReader::from_raw(raw);
            run_parallel_stream_ordered(
                chunked,
                eff_t,
                2 * 1024 * 1024,
                |c| process_chunk(c, upper_only, reg_map.as_ref()),
                |buf| writer.write_all(buf),
            )?;
            return writer.flush();
        }

        let mut out = Vec::with_capacity(1024 * 1024);
        let mut reader = StreamReader::open(path)?;
        while let Some(rec) = reader.next_record()? {
            format_comp_record(rec, upper_only, reg_map.as_ref(), 1, &mut out);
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
            eprintln!("[comp] I/O error: {}", e);
            1
        }
    }
}

use crate::fasta;
use crate::simd;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::thread;

fn print_help_and_exit(text: &str) -> ! {
    let _ = io::stdout().write_all(text.as_bytes());
    std::process::exit(0);
}

fn print_version_000_and_exit() -> ! {
    let _ = io::stdout().write_all(b"0.0.0\n");
    std::process::exit(0);
}

fn print_version_003_and_exit() -> ! {
    let _ = io::stdout().write_all(b"0.0.3\n");
    std::process::exit(0);
}

fn split_short_arg<'a>(arg: &'a str, opt: &str) -> Option<&'a str> {
    if arg == opt {
        Some("")
    } else if arg.starts_with(opt) && arg.len() > opt.len() {
        let rest = &arg[opt.len()..];
        Some(rest.strip_prefix('=').unwrap_or(rest))
    } else {
        None
    }
}

fn split_long_arg<'a>(arg: &'a str, opt: &str) -> Option<&'a str> {
    if arg == opt {
        Some("")
    } else if let Some(rest) = arg.strip_prefix(opt) {
        rest.strip_prefix('=')
    } else {
        None
    }
}

fn parse_val<T: std::str::FromStr>(val: &str, name: &str) -> Result<T, String> {
    val.parse::<T>()
        .map_err(|_| format!("Invalid value for {name}: {val}"))
}

fn next_val<'a>(
    args: &'a [String],
    i: &mut usize,
    inline: &'a str,
    name: &str,
) -> Result<&'a str, String> {
    if !inline.is_empty() {
        return Ok(inline);
    }
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Missing argument for {name}"))
}

fn effective_files(files: Vec<String>) -> Vec<String> {
    if files.is_empty() {
        vec!["/dev/stdin".to_string()]
    } else {
        files
    }
}

fn is_header_print(quiet: bool, verbose: bool, n_files: usize) -> bool {
    if verbose {
        true
    } else if quiet {
        false
    } else {
        n_files > 1
    }
}

fn format_g6(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    // Match C++ std::ostream default precision=6 (%g)
    let abs = v.abs();
    let exp = abs.log10().floor() as i32;
    let s = if !(-4..6).contains(&exp) {
        let raw = format!("{v:.5e}");
        // Strip trailing zeros in mantissa and leading zeros in exponent if needed
        let parts: Vec<&str> = raw.split('e').collect();
        let mant = parts[0].trim_end_matches('0').trim_end_matches('.');
        let e: i32 = parts[1].parse().unwrap_or(0);
        format!("{mant}e{e:+03}")
    } else {
        let dec = (5 - exp).max(0) as usize;
        let raw = format!("{v:.dec$}");
        if raw.contains('.') {
            raw.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            raw
        }
    };
    s
}

// ============================================================================
// one
// ============================================================================
const ONE_HELP: &str = "\
Usage: one_cmdline [options] file:string+

All content written on one line

Options (default value in (), *required):
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_one(args: &[String], threads: usize) -> Result<(), String> {
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(ONE_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    let files = effective_files(files);
    let stdout = io::stdout();

    fn process_one_chunk(chunk: &[u8], local: &mut Vec<u8>) {
        let mut pos = 0usize;
        let n = chunk.len();
        while pos < n {
            let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                Some(rel) => pos + rel,
                None => n,
            };
            let seq_start = if h_end < n { h_end + 1 } else { n };
            local.extend_from_slice(&chunk[pos..seq_start]);
            if h_end == n {
                local.push(b'\n');
            }
            let rec_end = fasta::find_next_header(chunk, seq_start);
            let seq = &chunk[seq_start..rec_end];
            let s = seq.strip_suffix(b"\n").unwrap_or(seq);
            simd::copy_strip_nl_into(s, local);
            local.push(b'\n');
            pos = rec_end;
        }
    }

    for path in &files {
        if path != "-" && path != "/dev/stdin" {
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let slice: &[u8] = &data;
            let ranges = fasta::split_chunk_boundaries(slice, fasta::workers_for_file(threads, slice.len()));
            if ranges.is_empty() {
                continue;
            }
            if ranges.len() == 1 {
                let (lo, hi) = ranges[0];
                let chunk = &slice[lo..hi];
                let mut local = Vec::with_capacity(chunk.len().min(8 * 1024 * 1024) + 1024);
                let mut lock = stdout.lock();
                let mut pos = 0usize;
                let n = chunk.len();
                while pos < n {
                    let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                        Some(rel) => pos + rel,
                        None => n,
                    };
                    let seq_start = if h_end < n { h_end + 1 } else { n };
                    local.extend_from_slice(&chunk[pos..seq_start]);
                    if h_end == n {
                        local.push(b'\n');
                    }
                    let rec_end = fasta::find_next_header(chunk, seq_start);
                    let seq = &chunk[seq_start..rec_end];
                    let s = seq.strip_suffix(b"\n").unwrap_or(seq);
                    simd::copy_strip_nl_into(s, &mut local);
                    local.push(b'\n');
                    pos = rec_end;
                    if local.len() >= 8 * 1024 * 1024 {
                        lock.write_all(&local).map_err(|e| e.to_string())?;
                        local.clear();
                    }
                }
                if !local.is_empty() {
                    lock.write_all(&local).map_err(|e| e.to_string())?;
                }
                continue;
            }
            let parts: Vec<Vec<u8>> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(ranges.len());
                for (lo, hi) in ranges {
                    hs.push(s.spawn(move || {
                        let chunk = &slice[lo..hi];
                        let mut local = Vec::with_capacity(chunk.len());
                        process_one_chunk(chunk, &mut local);
                        local
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let ptrs: Vec<*const u8> = parts.iter().map(|p| p.as_ptr()).collect();
            let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
            fasta::writev_stdout(&ptrs, &lens).map_err(|e| e.to_string())?;
            continue;
        }

        let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());
        let mut scratch = Vec::with_capacity(128 * 1024);
        let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
        fasta::for_each_record(reader, |hdr, seq, _, _| {
            out.write_all(b">")?;
            out.write_all(hdr)?;
            out.write_all(b"\n")?;
            let s = seq.strip_suffix(b"\n").unwrap_or(seq);
            if scratch.len() < s.len() {
                scratch.resize(s.len(), 0);
            }
            let n = simd::copy_strip_nl(s, &mut scratch);
            out.write_all(&scratch[..n])?;
            out.write_all(b"\n")?;
            Ok(true)
        })
        .map_err(|e| format!("{path}: {e}"))?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

// ============================================================================
// sizes
// ============================================================================
const SIZES_HELP: &str = "\
Usage: sizes_cmdline [options] file:string+

Display the sizes of the sequences in fasta file

Options (default value in (), *required):
 -H, --header                             Print headers before size (false)
 -i, --index                              Print in addition starting offset of each sequence (false)
 -q, --quiet                              Never print headers giving file names (false)
 -v, --verbose                            Always print headers giving file names (false)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_sizes(args: &[String], threads: usize) -> Result<(), String> {
    let mut show_hdr = false;
    let mut show_idx = false;
    let mut quiet = false;
    let mut verbose = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(SIZES_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-H" || a == "--header" {
            show_hdr = true;
        } else if a == "-i" || a == "--index" {
            show_idx = true;
        } else if a == "-q" || a == "--quiet" {
            quiet = true;
        } else if a == "-v" || a == "--verbose" {
            verbose = true;
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    let files = effective_files(files);
    let print_fn = is_header_print(quiet, verbose, files.len());
    let stdout = io::stdout();

    fn process_sizes_chunk(
        chunk: &[u8],
        base_off: u64,
        show_hdr: bool,
        show_idx: bool,
        local: &mut Vec<u8>,
    ) {
        let mut pos = 0usize;
        let n = chunk.len();
        while pos < n {
            let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                Some(rel) => pos + rel,
                None => n,
            };
            let seq_start = if h_end < n { h_end + 1 } else { n };
            let rec_end = fasta::find_next_header(chunk, seq_start);
            let seq = &chunk[seq_start..rec_end];
            let nls = simd::count_byte(seq, b'\n');
            let len = (seq.len() as u64).saturating_sub(nls);
            if show_hdr {
                let hdr = if h_end > pos { &chunk[pos + 1..h_end] } else { &[] };
                local.extend_from_slice(fasta::header_first_word(hdr));
                local.push(b' ');
            }
            fasta::push_u64(local, len);
            if show_idx {
                let start_off = base_off + seq_start as u64;
                let end_off = base_off + rec_end as u64;
                local.push(b' ');
                fasta::push_u64(local, start_off);
                local.push(b' ');
                fasta::push_u64(local, end_off);
            }
            local.push(b'\n');
            pos = rec_end;
        }
    }

    for path in &files {
        if print_fn {
            let mut lock = stdout.lock();
            writeln!(lock, "==> {path} <==").map_err(|e| e.to_string())?;
        }
        if path != "-" && path != "/dev/stdin" {
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let slice: &[u8] = &data;
            let ranges = fasta::split_chunk_boundaries(slice, fasta::workers_for_file(threads, slice.len()));
            if ranges.is_empty() {
                continue;
            }
            if ranges.len() == 1 {
                let (lo, hi) = ranges[0];
                let mut local = Vec::with_capacity(64 * 1024);
                process_sizes_chunk(&slice[lo..hi], lo as u64, show_hdr, show_idx, &mut local);
                let mut lock = stdout.lock();
                lock.write_all(&local).map_err(|e| e.to_string())?;
                continue;
            }
            let parts: Vec<Vec<u8>> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(ranges.len());
                for (lo, hi) in ranges {
                    hs.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(16 * 1024);
                        process_sizes_chunk(
                            &slice[lo..hi],
                            lo as u64,
                            show_hdr,
                            show_idx,
                            &mut local,
                        );
                        local
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let ptrs: Vec<*const u8> = parts.iter().map(|p| p.as_ptr()).collect();
            let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
            fasta::writev_stdout(&ptrs, &lens).map_err(|e| e.to_string())?;
            continue;
        }

        let mut out = BufWriter::with_capacity(1024 * 1024, stdout.lock());
        let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
        let mut line_buf = Vec::with_capacity(64);
        fasta::for_each_record_size(reader, |hdr, len, start_off, end_off| {
            line_buf.clear();
            if show_hdr {
                line_buf.extend_from_slice(fasta::header_first_word(hdr));
                line_buf.push(b' ');
            }
            fasta::push_u64(&mut line_buf, len);
            if show_idx {
                line_buf.push(b' ');
                fasta::push_u64(&mut line_buf, start_off);
                line_buf.push(b' ');
                fasta::push_u64(&mut line_buf, end_off);
            }
            line_buf.push(b'\n');
            out.write_all(&line_buf)
        })
        .map_err(|e| format!("{path}: {e}"))?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

// ============================================================================
// head
// ============================================================================
const HEAD_HELP: &str = "\
Usage: head_cmdline [options] file:string+

Output the head of fasta files

Options (default value in (), *required):
 -n, --entries=[-]K                       Print the first K entries. With a leading -, print all but the last K entries. (10)
 -c, --bytes=K                            Print up to the entry containing byte K in file
 -q, --quiet                              Never print headers giving file names (false)
 -v, --verbose                            Always print headers giving file names (false)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_head(args: &[String]) -> Result<(), String> {
    let mut entries: i64 = 10;
    let mut bytes_limit: Option<u64> = None;
    let mut quiet = false;
    let mut verbose = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(HEAD_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-q" || a == "--quiet" {
            quiet = true;
        } else if a == "-v" || a == "--verbose" {
            verbose = true;
        } else if let Some(v) = split_short_arg(a, "-n").or_else(|| split_long_arg(a, "--entries")) {
            let s = next_val(args, &mut i, v, "-n")?;
            entries = parse_val(s, "-n")?;
        } else if let Some(v) = split_short_arg(a, "-c").or_else(|| split_long_arg(a, "--bytes")) {
            let s = next_val(args, &mut i, v, "-c")?;
            bytes_limit = Some(parse_val(s, "-c")?);
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    let files = effective_files(files);
    let print_fn = is_header_print(quiet, verbose, files.len());
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());

    for path in &files {
        if print_fn {
            writeln!(out, "==> {path} <==").map_err(|e| e.to_string())?;
        }
        if let Some(blim) = bytes_limit {
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let recs = fasta::scan_records(&data);
            for r in recs {
                out.write_all(r.raw(&data)).map_err(|e| e.to_string())?;
                if (r.end as u64) >= blim {
                    break;
                }
            }
        } else if entries >= 0 {
            let limit = entries as usize;
            let mut count = 0usize;
            let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
            fasta::for_each_record(reader, |hdr, seq, _, _| {
                if count >= limit {
                    return Ok(false);
                }
                out.write_all(b">")?;
                out.write_all(hdr)?;
                out.write_all(b"\n")?;
                out.write_all(seq)?;
                count += 1;
                Ok(count < limit)
            })
            .map_err(|e| format!("{path}: {e}"))?;
        } else {
            let skip_last = (-entries) as usize;
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let recs = fasta::scan_records(&data);
            let keep = recs.len().saturating_sub(skip_last);
            for r in &recs[..keep] {
                out.write_all(r.raw(&data)).map_err(|e| e.to_string())?;
            }
        }
    }
    out.flush().map_err(|e| e.to_string())
}

// ============================================================================
// tail
// ============================================================================
const TAIL_HELP: &str = "\
Usage: tail_cmdline [options] file:string+

Output the tail of fasta files

Options (default value in (), *required):
 -n, --entries=[+]K                       Print the last K entries. With a leading +, print all but the first K entries. (10)
 -c, --bytes=+K                           With a leading +, print entries starting at or after byte K
 -q, --quiet                              Never print headers giving file names (false)
 -v, --verbose                            Always print headers giving file names (false)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_tail(args: &[String]) -> Result<(), String> {
    let mut entries_str = "10".to_string();
    let mut bytes_str: Option<String> = None;
    let mut quiet = false;
    let mut verbose = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(TAIL_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-q" || a == "--quiet" {
            quiet = true;
        } else if a == "-v" || a == "--verbose" {
            verbose = true;
        } else if let Some(v) = split_short_arg(a, "-n").or_else(|| split_long_arg(a, "--entries")) {
            entries_str = next_val(args, &mut i, v, "-n")?.to_string();
        } else if let Some(v) = split_short_arg(a, "-c").or_else(|| split_long_arg(a, "--bytes")) {
            bytes_str = Some(next_val(args, &mut i, v, "-c")?.to_string());
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    let files = effective_files(files);
    let print_fn = is_header_print(quiet, verbose, files.len());
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());

    for path in &files {
        if print_fn {
            writeln!(out, "==> {path} <==").map_err(|e| e.to_string())?;
        }
        if let Some(bs) = &bytes_str {
            let plus = bs.starts_with('+');
            let bval: u64 = parse_val(bs.trim_start_matches('+'), "-c")?;
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let recs = fasta::scan_records(&data);
            if plus {
                for r in recs {
                    if (r.start as u64) >= bval {
                        out.write_all(r.raw(&data)).map_err(|e| e.to_string())?;
                    }
                }
            } else {
                let target = (data.len() as u64).saturating_sub(bval);
                for r in recs {
                    if (r.start as u64) >= target {
                        out.write_all(r.raw(&data)).map_err(|e| e.to_string())?;
                    }
                }
            }
        } else if let Some(rest) = entries_str.strip_prefix('+') {
            let skip: usize = parse_val(rest, "-n")?;
            let skip0 = skip.saturating_sub(1);
            let mut idx = 0usize;
            let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
            fasta::for_each_record(reader, |hdr, seq, _, _| {
                if idx >= skip0 {
                    out.write_all(b">")?;
                    out.write_all(hdr)?;
                    out.write_all(b"\n")?;
                    out.write_all(seq)?;
                }
                idx += 1;
                Ok(true)
            })
            .map_err(|e| format!("{path}: {e}"))?;
        } else {
            let k: usize = parse_val(&entries_str, "-n")?;
            if k == 0 {
                continue;
            }
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let recs = fasta::scan_records(&data);
            // Match ufasta 0.0.3 exact ring-buffer output order:
            // slot[i % k] = recs[i], then emit slot[0..min(len, k)]
            if recs.len() <= k {
                for r in &recs {
                    out.write_all(r.raw(&data)).map_err(|e| e.to_string())?;
                }
            } else {
                let mut ring = vec![recs[0]; k];
                for (idx, r) in recs.iter().enumerate() {
                    ring[idx % k] = *r;
                }
                for r in &ring {
                    out.write_all(r.raw(&data)).map_err(|e| e.to_string())?;
                }
            }
        }
    }
    out.flush().map_err(|e| e.to_string())
}

// ============================================================================
// rc
// ============================================================================
const RC_HELP: &str = "\
Usage: rc_cmdline [options] file:string+

Reverse complement all reads in file

Options (default value in (), *required):
 -C, --canonical                          Output canonical sequences (false)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_rc(args: &[String], threads: usize) -> Result<(), String> {
    let mut canonical = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(RC_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-C" || a == "--canonical" {
            canonical = true;
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    let files = effective_files(files);
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());

    for path in &files {
        if canonical {
            // Empirical parity with ufasta 0.0.3 rc -C (pass-through)
            let mut reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
            io::copy(&mut reader, &mut out).map_err(|e| format!("{path}: {e}"))?;
            continue;
        }

        if path != "-" && path != "/dev/stdin" {
            // Zero-copy mmap + direct-into-output-buffer revcomp preserving exact record order
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let slice: &[u8] = &data;
            let ranges = fasta::split_chunk_boundaries(slice, fasta::workers_for_file(threads, slice.len()));
            if ranges.is_empty() {
                continue;
            }
            if ranges.len() == 1 {
                drop(out);
                let (lo, hi) = ranges[0];
                let chunk = &slice[lo..hi];
                let mut local = Vec::with_capacity(chunk.len().min(8 * 1024 * 1024) + 1024);
                let mut lock = stdout.lock();
                let mut pos = 0usize;
                let n = chunk.len();
                while pos < n {
                    let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                        Some(rel) => pos + rel,
                        None => n,
                    };
                    let seq_start = if h_end < n { h_end + 1 } else { n };
                    local.extend_from_slice(&chunk[pos..seq_start]);
                    let rec_end = fasta::find_next_header(chunk, seq_start);
                    let seq = &chunk[seq_start..rec_end];
                    let had_nl = seq.ends_with(b"\n");
                    let body = if had_nl { &seq[..seq.len() - 1] } else { seq };
                    simd::revcomp_bytes_into(body, &mut local);
                    if had_nl {
                        local.push(b'\n');
                    }
                    pos = rec_end;
                    if local.len() >= 8 * 1024 * 1024 {
                        lock.write_all(&local).map_err(|e| e.to_string())?;
                        local.clear();
                    }
                }
                if !local.is_empty() {
                    lock.write_all(&local).map_err(|e| e.to_string())?;
                }
                drop(lock);
                out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());
                continue;
            }
            let parts: Vec<Vec<u8>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(ranges.len());
                for (lo, hi) in ranges {
                    handles.push(s.spawn(move || {
                        let chunk = &slice[lo..hi];
                        let mut local = Vec::with_capacity(chunk.len());
                        let mut pos = 0usize;
                        let n = chunk.len();
                        while pos < n {
                            let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                                Some(rel) => pos + rel,
                                None => n,
                            };
                            let seq_start = if h_end < n { h_end + 1 } else { n };
                            local.extend_from_slice(&chunk[pos..seq_start]);
                            let rec_end = fasta::find_next_header(chunk, seq_start);
                            let seq = &chunk[seq_start..rec_end];
                            let had_nl = seq.ends_with(b"\n");
                            let body = if had_nl { &seq[..seq.len() - 1] } else { seq };
                            simd::revcomp_bytes_into(body, &mut local);
                            if had_nl {
                                local.push(b'\n');
                            }
                            pos = rec_end;
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            drop(out);
            let ptrs: Vec<*const u8> = parts.iter().map(|p| p.as_ptr()).collect();
            let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
            fasta::writev_stdout(&ptrs, &lens).map_err(|e| e.to_string())?;
            out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());
        } else {
            let mut rc_buf = Vec::with_capacity(128 * 1024);
            let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
            fasta::for_each_record(reader, |hdr, seq, _, _| {
                out.write_all(b">")?;
                out.write_all(hdr)?;
                out.write_all(b"\n")?;
                let had_nl = seq.ends_with(b"\n");
                let body = if had_nl { &seq[..seq.len() - 1] } else { seq };
                if rc_buf.len() < body.len() {
                    rc_buf.resize(body.len(), 0);
                }
                simd::revcomp_bytes(body, &mut rc_buf[..body.len()]);
                out.write_all(&rc_buf[..body.len()])?;
                if had_nl {
                    out.write_all(b"\n")?;
                }
                Ok(true)
            })
            .map_err(|e| format!("{path}: {e}"))?;
        }
    }
    out.flush().map_err(|e| e.to_string())
}

// ============================================================================
// n50 / stats
// ============================================================================
const N50_HELP: &str = "\
Usage: n50_cmdline [options] file:string+

Compute statistics on fasta

If no -N or -E switch is passed, it computes the N50. Otherwise
compute all the statistics asked for. The E-size is always displayed
last.

Options (default value in (), *required):
 -H, --no-header                          Do not display header (false)
 -a, --all                                All statistics and N50 if not other Nx specified (false)
 -s, --size=N                             Use N as size of genome, instead of total size in files
 -N                                       Compute Nx statistic
 -E, --Esize                              Compute the E-size (false)
 -S, --sum                                Compute sum of size of all entries (false)
 -A, --average                            Compute average length of all entries (false)
 -C, --count                              Compute the number of sequences (false)
 -f, --from-sizes                         Read list of contig sizes instead of fasta (false)
 -t, --terse                              Old terse headers (false)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_n50(args: &[String], threads: usize) -> Result<(), String> {
    let mut no_header = false;
    let mut all = false;
    let mut genome_size: Option<u64> = None;
    let mut nx_list: Vec<f64> = Vec::new();
    let mut esize = false;
    let mut show_sum = false;
    let mut show_avg = false;
    let mut show_count = false;
    let mut from_sizes = false;
    let mut terse = false;
    let mut files = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(N50_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-H" || a == "--no-header" {
            no_header = true;
        } else if a == "-a" || a == "--all" {
            all = true;
        } else if a == "-E" || a == "--Esize" {
            esize = true;
        } else if a == "-S" || a == "--sum" {
            show_sum = true;
        } else if a == "-A" || a == "--average" {
            show_avg = true;
        } else if a == "-C" || a == "--count" {
            show_count = true;
        } else if a == "-f" || a == "--from-sizes" {
            from_sizes = true;
        } else if a == "-t" || a == "--terse" {
            terse = true;
        } else if let Some(v) = split_short_arg(a, "-s").or_else(|| split_long_arg(a, "--size")) {
            let s = next_val(args, &mut i, v, "-s")?;
            genome_size = Some(parse_val(s, "-s")?);
        } else if let Some(v) = split_short_arg(a, "-N") {
            let s = next_val(args, &mut i, v, "-N")?;
            nx_list.push(parse_val(s, "-N")?);
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }

    if all {
        show_sum = true;
        show_avg = true;
        esize = true;
        show_count = true;
        if nx_list.is_empty() {
            nx_list.push(50.0);
        }
    } else if nx_list.is_empty() && !esize && !show_sum && !show_avg && !show_count {
        nx_list.push(50.0);
    }

    let files = effective_files(files);
    let mut lengths: Vec<u64> = Vec::new();
    let mut total_sum: u64 = 0;

    for path in &files {
        if from_sizes {
            let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
            for line in BufReader::new(reader).lines() {
                let l = line.map_err(|e| e.to_string())?;
                let t = l.trim();
                if t.is_empty() {
                    continue;
                }
                let val: u64 = t.parse().map_err(|_| format!("invalid size: {t}"))?;
                total_sum += val;
                lengths.push(val);
            }
        } else if path == "-" || path == "/dev/stdin" {
            let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
            fasta::for_each_record_size(reader, |_, len, _, _| {
                total_sum += len;
                lengths.push(len);
                Ok(())
            })
            .map_err(|e| format!("{path}: {e}"))?;
        } else {
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let slice: &[u8] = &data;
            let ranges = fasta::split_chunk_boundaries(slice, fasta::workers_for_file(threads, slice.len()));
            if !ranges.is_empty() {
                if ranges.len() == 1 {
                    let (lo, hi) = ranges[0];
                    let chunk = &slice[lo..hi];
                    lengths.reserve(chunk.len() / 2000);
                    let mut pos = 0usize;
                    let n = chunk.len();
                    while pos < n {
                        let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                            Some(rel) => pos + rel,
                            None => n,
                        };
                        let seq_start = if h_end < n { h_end + 1 } else { n };
                        let rec_end = fasta::find_next_header(chunk, seq_start);
                        let seq = &chunk[seq_start..rec_end];
                        let nls = simd::count_byte(seq, b'\n');
                        let l = (seq.len() as u64).saturating_sub(nls);
                        total_sum += l;
                        lengths.push(l);
                        pos = rec_end;
                    }
                } else {
                    let parts: Vec<(u64, Vec<u64>)> = thread::scope(|s| {
                        let mut hs = Vec::with_capacity(ranges.len());
                        for (lo, hi) in ranges {
                            hs.push(s.spawn(move || {
                                let chunk = &slice[lo..hi];
                                let mut v = Vec::with_capacity(chunk.len() / 2000);
                                let mut sum = 0u64;
                                let mut pos = 0usize;
                                let n = chunk.len();
                                while pos < n {
                                    let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                                        Some(rel) => pos + rel,
                                        None => n,
                                    };
                                    let seq_start = if h_end < n { h_end + 1 } else { n };
                                    let rec_end = fasta::find_next_header(chunk, seq_start);
                                    let seq = &chunk[seq_start..rec_end];
                                    let nls = simd::count_byte(seq, b'\n');
                                    let l = (seq.len() as u64).saturating_sub(nls);
                                    sum += l;
                                    v.push(l);
                                    pos = rec_end;
                                }
                                (sum, v)
                            }));
                        }
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for (ps, pv) in parts {
                        total_sum += ps;
                        lengths.extend_from_slice(&pv);
                    }
                }
            }
        }
    }

    lengths.sort_unstable_by(|a, b| b.cmp(a));
    let target_base = genome_size.unwrap_or(total_sum);
    let mut out = String::new();

    for x in &nx_list {
        if !no_header {
            out.push_str(&format!("N{} ", format_g6(*x)));
        }
        let thresh = (target_base as f64) * (*x / 100.0);
        let mut acc: u64 = 0;
        let mut found = None;
        for &l in &lengths {
            acc += l;
            if (acc as f64) >= thresh {
                found = Some(l);
                break;
            }
        }
        match found {
            Some(v) => out.push_str(&format!("{v}\n")),
            None => out.push_str("-\n"),
        }
    }

    if show_sum {
        if !no_header {
            out.push_str(if terse { "S " } else { "Sequence " });
        }
        out.push_str(&format!("{total_sum}\n"));
    }
    if show_avg {
        if !no_header {
            out.push_str(if terse { "A " } else { "Average " });
        }
        let avg = if lengths.is_empty() {
            0.0
        } else {
            (total_sum as f64) / (lengths.len() as f64)
        };
        out.push_str(&format!("{}\n", format_g6(avg)));
    }
    if esize {
        if !no_header {
            out.push_str(if terse { "E " } else { "E-size " });
        }
        let e = if target_base == 0 {
            0.0
        } else {
            let sq: u128 = lengths.iter().map(|&l| (l as u128) * (l as u128)).sum();
            (sq as f64) / (target_base as f64)
        };
        out.push_str(&format!("{}\n", format_g6(e)));
    }
    if show_count {
        if !no_header {
            out.push_str(if terse { "C " } else { "Count " });
        }
        out.push_str(&format!("{}\n", lengths.len()));
    }

    io::stdout()
        .write_all(out.as_bytes())
        .map_err(|e| e.to_string())
}

// ============================================================================
// extract
// ============================================================================
const EXTRACT_HELP: &str = "\
Usage: extract_cmdline [options] file:string+

Match a header and output the content.

Options (default value in (), *required):
 -v, --invert-match                       Invert the sense of matching, to select non-matching headers (false)
 -n, --name=NAME                          Extract read with NAME, exact match
 -f, --name-file=path                     File of read names to extract
 -p, --probabilistic=PROBA                Select sequences with probability PROBA
 -m, --max-count=NUM                      Stop reading after NUM matching headers
 -s, --start=NUM                          Output content starting at byte NUM, 0-based
 -e, --end=NUM                            Output content up to byte NUM
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_extract(args: &[String]) -> Result<(), String> {
    let mut invert = false;
    let mut exact_names: HashSet<Vec<u8>> = HashSet::new();
    let mut has_name_filter = false;
    let mut proba: Option<f64> = None;
    let mut max_count: Option<u64> = None;
    let mut start_off: Option<usize> = None;
    let mut end_off: Option<usize> = None;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(EXTRACT_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-v" || a == "--invert-match" {
            invert = true;
        } else if let Some(v) = split_short_arg(a, "-n").or_else(|| split_long_arg(a, "--name")) {
            let s = next_val(args, &mut i, v, "-n")?;
            exact_names.insert(s.as_bytes().to_vec());
            has_name_filter = true;
        } else if let Some(v) =
            split_short_arg(a, "-f").or_else(|| split_long_arg(a, "--name-file"))
        {
            let p = next_val(args, &mut i, v, "-f")?;
            let f = File::open(p).map_err(|e| format!("{p}: {e}"))?;
            for line in BufReader::new(f).lines() {
                let l = line.map_err(|e| e.to_string())?;
                let t = l.trim();
                if !t.is_empty() {
                    exact_names.insert(t.as_bytes().to_vec());
                }
            }
            has_name_filter = true;
        } else if let Some(v) =
            split_short_arg(a, "-p").or_else(|| split_long_arg(a, "--probabilistic"))
        {
            let s = next_val(args, &mut i, v, "-p")?;
            proba = Some(parse_val(s, "-p")?);
        } else if let Some(v) =
            split_short_arg(a, "-m").or_else(|| split_long_arg(a, "--max-count"))
        {
            let s = next_val(args, &mut i, v, "-m")?;
            max_count = Some(parse_val(s, "-m")?);
        } else if let Some(v) = split_short_arg(a, "-s").or_else(|| split_long_arg(a, "--start")) {
            let s = next_val(args, &mut i, v, "-s")?;
            start_off = Some(parse_val(s, "-s")?);
        } else if let Some(v) = split_short_arg(a, "-e").or_else(|| split_long_arg(a, "--end")) {
            let s = next_val(args, &mut i, v, "-e")?;
            end_off = Some(parse_val(s, "-e")?);
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }

    let files = effective_files(files);
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());
    let mut matched_count: u64 = 0;
    let mut rng_state: u64 = 0x9e3779b97f4a7c15u64;

    for path in &files {
        if let Some(mc) = max_count {
            if matched_count >= mc {
                break;
            }
        }
        let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
        fasta::for_each_record(reader, |hdr, seq, _, _| {
            let name = fasta::header_first_word(hdr);
            let mut hit = if has_name_filter {
                exact_names.contains(name)
            } else {
                true
            };
            if let Some(p) = proba {
                if hit {
                    rng_state ^= rng_state << 13;
                    rng_state ^= rng_state >> 7;
                    rng_state ^= rng_state << 17;
                    let u = (rng_state as f64) / (u64::MAX as f64);
                    hit = u < p;
                }
            }
            if invert {
                hit = !hit;
            }
            if hit {
                out.write_all(b">")?;
                out.write_all(hdr)?;
                out.write_all(b"\n")?;
                if start_off.is_some() || end_off.is_some() {
                    let body = seq.strip_suffix(b"\n").unwrap_or(seq);
                    let s = start_off.unwrap_or(0).min(body.len());
                    let e = end_off.unwrap_or(body.len()).min(body.len());
                    if s < e {
                        out.write_all(&body[s..e])?;
                        out.write_all(b"\n")?;
                    }
                } else {
                    out.write_all(seq)?;
                }
                matched_count += 1;
                if let Some(mc) = max_count {
                    if matched_count >= mc {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        })
        .map_err(|e| format!("{path}: {e}"))?;
    }
    out.flush().map_err(|e| e.to_string())
}

// ============================================================================
// format
// ============================================================================
const FORMAT_HELP: &str = "\
Usage: format_cmdline [options] file:string+

Format fasta files

Options (default value in (), *required):
 -l, --line-length=L                      Wrap length to L characters (70)
 -L, --lower-case                         Change all bases to lower case (false)
 -U, --upper-case                         Change all bases to upper case (false)
 -s, --spaces                             Remove white spaces (false)
 -H, --header                             Shorten header to first word after > (false)
     --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_format(args: &[String], threads: usize) -> Result<(), String> {
    let mut line_len: usize = 70;
    let mut case_dir: i32 = 0; // 1=upper, -1=lower
    let mut strip_ws = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "--usage" {
            print_help_and_exit(FORMAT_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "-L" || a == "--lower-case" {
            case_dir = -1;
        } else if a == "-U" || a == "--upper-case" {
            case_dir = 1;
        } else if a == "-s" || a == "--spaces" {
            strip_ws = true;
        } else if a == "-H" || a == "--header" {
            // ufasta 0.0.3 keeps header as-is
        } else if let Some(v) =
            split_short_arg(a, "-l").or_else(|| split_long_arg(a, "--line-length"))
        {
            let s = next_val(args, &mut i, v, "-l")?;
            line_len = parse_val(s, "-l")?;
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    if line_len == 0 {
        return Err("line length must be > 0".to_string());
    }
    let files = effective_files(files);
    let stdout = io::stdout();

    #[inline]
    fn write_wrapped(src: &[u8], line_len: usize, out: &mut Vec<u8>) {
        if src.is_empty() {
            return;
        }
        let n_lines = src.len().div_ceil(line_len);
        out.reserve(src.len() + n_lines);
        let mut off = 0usize;
        while off + line_len <= src.len() {
            out.extend_from_slice(&src[off..off + line_len]);
            out.push(b'\n');
            off += line_len;
        }
        if off < src.len() {
            out.extend_from_slice(&src[off..]);
            out.push(b'\n');
        }
    }

    for path in &files {
        if path != "-" && path != "/dev/stdin" {
            let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
            let slice: &[u8] = &data;
            let ranges = fasta::split_chunk_boundaries(slice, fasta::workers_for_file(threads, slice.len()));
            if ranges.is_empty() {
                continue;
            }
            if ranges.len() == 1 {
                let (lo, hi) = ranges[0];
                let chunk = &slice[lo..hi];
                let mut flat = Vec::with_capacity(128 * 1024);
                let mut local = Vec::with_capacity(chunk.len().min(8 * 1024 * 1024) + 1024);
                let mut lock = stdout.lock();
                let mut pos = 0usize;
                let n = chunk.len();
                while pos < n {
                    let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                        Some(rel) => pos + rel,
                        None => n,
                    };
                    let seq_start = if h_end < n { h_end + 1 } else { n };
                    local.extend_from_slice(&chunk[pos..seq_start]);
                    if h_end == n {
                        local.push(b'\n');
                    }
                    let rec_end = fasta::find_next_header(chunk, seq_start);
                    let seq = &chunk[seq_start..rec_end];
                    if flat.len() < seq.len() {
                        flat.resize(seq.len(), 0);
                    }
                    let wn = simd::copy_strip_nl_case(seq, &mut flat, case_dir, strip_ws);
                    write_wrapped(&flat[..wn], line_len, &mut local);
                    pos = rec_end;
                    if local.len() >= 8 * 1024 * 1024 {
                        lock.write_all(&local).map_err(|e| e.to_string())?;
                        local.clear();
                    }
                }
                if !local.is_empty() {
                    lock.write_all(&local).map_err(|e| e.to_string())?;
                }
                continue;
            }
            let parts: Vec<Vec<u8>> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(ranges.len());
                for (lo, hi) in ranges {
                    hs.push(s.spawn(move || {
                        let chunk = &slice[lo..hi];
                        let mut flat = Vec::with_capacity(128 * 1024);
                        let mut local = Vec::with_capacity(chunk.len() + chunk.len() / line_len + 64);
                        let mut pos = 0usize;
                        let n = chunk.len();
                        while pos < n {
                            let h_end = match simd::find_byte(&chunk[pos..], b'\n') {
                                Some(rel) => pos + rel,
                                None => n,
                            };
                            let seq_start = if h_end < n { h_end + 1 } else { n };
                            local.extend_from_slice(&chunk[pos..seq_start]);
                            if h_end == n {
                                local.push(b'\n');
                            }
                            let rec_end = fasta::find_next_header(chunk, seq_start);
                            let seq = &chunk[seq_start..rec_end];
                            if flat.len() < seq.len() {
                                flat.resize(seq.len(), 0);
                            }
                            let wn = simd::copy_strip_nl_case(seq, &mut flat, case_dir, strip_ws);
                            write_wrapped(&flat[..wn], line_len, &mut local);
                            pos = rec_end;
                        }
                        local
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let ptrs: Vec<*const u8> = parts.iter().map(|p| p.as_ptr()).collect();
            let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
            fasta::writev_stdout(&ptrs, &lens).map_err(|e| e.to_string())?;
            continue;
        }

        let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());
        let mut flat = Vec::with_capacity(128 * 1024);
        let mut wrapped = Vec::with_capacity(128 * 1024);
        let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
        fasta::for_each_record(reader, |hdr, seq, _, _| {
            out.write_all(b">")?;
            out.write_all(hdr)?;
            out.write_all(b"\n")?;
            if flat.len() < seq.len() {
                flat.resize(seq.len(), 0);
            }
            let n = simd::copy_strip_nl_case(seq, &mut flat, case_dir, strip_ws);
            wrapped.clear();
            write_wrapped(&flat[..n], line_len, &mut wrapped);
            out.write_all(&wrapped)?;
            Ok(true)
        })
        .map_err(|e| format!("{path}: {e}"))?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

// ============================================================================
// hsort / sort
// ============================================================================
const SORT_HELP: &str = "\
Usage: sort_cmdline [options] file:path+

Sort fasta file according to header

Options (default value in (), *required):
 -n, --numeric-sort                       Compare according to string numerical value (false)
 -R, --random-sort                        Random order (false)
 -f, --ignore-case                        Case insensitive sorting (false)
 -C, --character=uint32                   Starting character of sorting key (1)
 -H, --header-full                        Use full line of header as sorting key, not first word (false)
 -k, --key=uint32                         1-index of column in header to sort by (1)
     --write-seed=PATH                    Write seed used by random order to PATH
     --read-seed=PATH                     Read seed for random order from PATH
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

fn extract_sort_key(hdr_no_gt: &[u8], full: bool, col_1: usize, char_1: usize) -> &[u8] {
    let base = if full {
        hdr_no_gt
    } else if col_1 <= 1 {
        fasta::header_first_word(hdr_no_gt)
    } else {
        let mut idx = 0usize;
        let mut cur_col = 0usize;
        let mut start = 0usize;
        let mut end = 0usize;
        while idx < hdr_no_gt.len() {
            while idx < hdr_no_gt.len() && (hdr_no_gt[idx] == b' ' || hdr_no_gt[idx] == b'\t') {
                idx += 1;
            }
            if idx >= hdr_no_gt.len() {
                break;
            }
            cur_col += 1;
            let s = idx;
            while idx < hdr_no_gt.len() && hdr_no_gt[idx] != b' ' && hdr_no_gt[idx] != b'\t' {
                idx += 1;
            }
            if cur_col == col_1 {
                start = s;
                end = idx;
                break;
            }
        }
        if cur_col == col_1 {
            &hdr_no_gt[start..end]
        } else {
            &[]
        }
    };
    let c0 = char_1.saturating_sub(1);
    if c0 >= base.len() {
        &[]
    } else {
        &base[c0..]
    }
}

pub fn cmd_sort(args: &[String]) -> Result<(), String> {
    let mut numeric = false;
    let mut random = false;
    let mut ignore_case = false;
    let mut char_1: usize = 1;
    let mut full = false;
    let mut col_1: usize = 1;
    let mut write_seed: Option<String> = None;
    let mut read_seed: Option<String> = None;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(SORT_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_003_and_exit();
        } else if a == "-n" || a == "--numeric-sort" {
            numeric = true;
        } else if a == "-R" || a == "--random-sort" {
            random = true;
        } else if a == "-f" || a == "--ignore-case" {
            ignore_case = true;
        } else if a == "-H" || a == "--header-full" {
            full = true;
        } else if let Some(v) =
            split_short_arg(a, "-C").or_else(|| split_long_arg(a, "--character"))
        {
            char_1 = parse_val(next_val(args, &mut i, v, "-C")?, "-C")?;
        } else if let Some(v) = split_short_arg(a, "-k").or_else(|| split_long_arg(a, "--key")) {
            col_1 = parse_val(next_val(args, &mut i, v, "-k")?, "-k")?;
        } else if let Some(v) = split_long_arg(a, "--write-seed") {
            write_seed = Some(next_val(args, &mut i, v, "--write-seed")?.to_string());
        } else if let Some(v) = split_long_arg(a, "--read-seed") {
            read_seed = Some(next_val(args, &mut i, v, "--read-seed")?.to_string());
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }

    let files = effective_files(files);
    let mut all_bufs: Vec<fasta::InputBuf> = Vec::with_capacity(files.len());
    let mut entries: Vec<(usize, fasta::RecordSpan)> = Vec::new();
    for (fi, path) in files.iter().enumerate() {
        let data = fasta::InputBuf::open(path).map_err(|e| format!("{path}: {e}"))?;
        let recs = fasta::scan_records(&data);
        entries.reserve(recs.len());
        for r in recs {
            entries.push((fi, r));
        }
        all_bufs.push(data);
    }

    if random {
        let mut seed: u64 = 0x517cc1b727220a95u64;
        if let Some(rp) = &read_seed {
            let mut b = [0u8; 8];
            let mut f = File::open(rp).map_err(|e| format!("{rp}: {e}"))?;
            let n = f.read(&mut b).map_err(|e| e.to_string())?;
            if n == 8 {
                seed = u64::from_le_bytes(b);
            }
        }
        if let Some(wp) = &write_seed {
            let mut f = File::create(wp).map_err(|e| format!("{wp}: {e}"))?;
            f.write_all(&seed.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        let mut st = seed;
        let mut i = entries.len();
        while i > 1 {
            i -= 1;
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let j = (st as usize) % (i + 1);
            entries.swap(i, j);
        }
    } else if numeric {
        let mut keyed: Vec<(i64, &[u8], usize, fasta::RecordSpan)> = entries
            .into_iter()
            .map(|(fi, r)| {
                let k = extract_sort_key(&all_bufs[fi][r.start + 1..r.header_end], full, col_1, char_1);
                let n: i64 = std::str::from_utf8(k).ok().and_then(|s| s.parse().ok()).unwrap_or(0);
                (n, k, fi, r)
            })
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        entries = keyed.into_iter().map(|(_, _, fi, r)| (fi, r)).collect();
    } else if ignore_case {
        entries.sort_by(|&(fa, a), &(fb, b)| {
            let ka = extract_sort_key(&all_bufs[fa][a.start + 1..a.header_end], full, col_1, char_1);
            let kb = extract_sort_key(&all_bufs[fb][b.start + 1..b.header_end], full, col_1, char_1);
            ka.iter()
                .map(|c| c.to_ascii_lowercase())
                .cmp(kb.iter().map(|c| c.to_ascii_lowercase()))
        });
    } else {
        let mut keyed: Vec<(&[u8], usize, fasta::RecordSpan)> = entries
            .into_iter()
            .map(|(fi, r)| {
                let k = extract_sort_key(&all_bufs[fi][r.start + 1..r.header_end], full, col_1, char_1);
                (k, fi, r)
            })
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(b.0));
        entries = keyed.into_iter().map(|(_, fi, r)| (fi, r)).collect();
    }

    let mut ptrs: Vec<*const u8> = Vec::with_capacity(entries.len());
    let mut lens: Vec<usize> = Vec::with_capacity(entries.len());
    for (fi, r) in &entries {
        let raw = r.raw(&all_bufs[*fi]);
        ptrs.push(raw.as_ptr());
        lens.push(raw.len());
    }
    fasta::writev_stdout(&ptrs, &lens).map_err(|e| e.to_string())
}

// ============================================================================
// dsort
// ============================================================================
const DSORT_HELP: &str = "\
Usage: dsort_cmdline [options] file:path+

Sort the data inside of fasta file

Sort, line by line, the data within each entry of the
fasta file.

Options (default value in (), *required):
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_dsort(args: &[String]) -> Result<(), String> {
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(DSORT_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }
    let files = effective_files(files);
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());

    for path in &files {
        let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
        fasta::for_each_record(reader, |hdr, seq, _, _| {
            out.write_all(b">")?;
            out.write_all(hdr)?;
            out.write_all(b"\n")?;
            if !seq.is_empty() {
                let mut lines: Vec<&[u8]> = seq
                    .strip_suffix(b"\n")
                    .unwrap_or(seq)
                    .split(|&b| b == b'\n')
                    .collect();
                lines.sort_unstable();
                for l in lines {
                    out.write_all(l)?;
                    out.write_all(b"\n")?;
                }
            }
            Ok(true)
        })
        .map_err(|e| format!("{path}: {e}"))?;
    }
    out.flush().map_err(|e| e.to_string())
}

// ============================================================================
// rsort
// ============================================================================
const RSORT_HELP: &str = "\
Usage: rsort_cmdline [options] file:path+

Sort a fasta file in a streaming fashion



Options (default value in (), *required):
 -s, --start=int64                        Starting value (0)
 -k, --key=uint32                         1-index of column in header to sort by (1)
 -p, --prefix                             Skip prefix of key until first number (false)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_rsort(args: &[String]) -> Result<(), String> {
    let mut expected: i64 = 0;
    let mut col_1: usize = 1;
    let mut skip_prefix = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(RSORT_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_003_and_exit();
        } else if a == "-p" || a == "--prefix" {
            skip_prefix = true;
        } else if let Some(v) = split_short_arg(a, "-s").or_else(|| split_long_arg(a, "--start")) {
            expected = parse_val(next_val(args, &mut i, v, "-s")?, "-s")?;
        } else if let Some(v) = split_short_arg(a, "-k").or_else(|| split_long_arg(a, "--key")) {
            col_1 = parse_val(next_val(args, &mut i, v, "-k")?, "-k")?;
        } else if a == "--" {
            files.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            files.push(a.clone());
        }
        i += 1;
    }

    let files = effective_files(files);
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, stdout.lock());
    let mut pending: HashMap<i64, Vec<u8>> = HashMap::new();

    for path in &files {
        let reader = fasta::open_input(path).map_err(|e| format!("{path}: {e}"))?;
        fasta::for_each_record(reader, |hdr, seq, _, _| {
            let key_bytes = extract_sort_key(hdr, false, col_1, 1);
            let num_slice = if skip_prefix {
                let mut p = 0;
                while p < key_bytes.len() && !key_bytes[p].is_ascii_digit() && key_bytes[p] != b'-' {
                    p += 1;
                }
                if p >= key_bytes.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("No number after key prefix:: >{}", String::from_utf8_lossy(hdr)),
                    ));
                }
                &key_bytes[p..]
            } else {
                key_bytes
            };
            let mut end = 0;
            if end < num_slice.len() && num_slice[end] == b'-' {
                end += 1;
            }
            while end < num_slice.len() && num_slice[end].is_ascii_digit() {
                end += 1;
            }
            let val: i64 = std::str::from_utf8(&num_slice[..end])
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            if val < expected || pending.contains_key(&val) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Repeated key: >{}", String::from_utf8_lossy(hdr)),
                ));
            }
            if val == expected {
                out.write_all(b">")?;
                out.write_all(hdr)?;
                out.write_all(b"\n")?;
                out.write_all(seq)?;
                expected += 1;
                while let Some(buf) = pending.remove(&expected) {
                    out.write_all(&buf)?;
                    expected += 1;
                }
            } else {
                let mut rec = Vec::with_capacity(hdr.len() + seq.len() + 2);
                rec.push(b'>');
                rec.extend_from_slice(hdr);
                rec.push(b'\n');
                rec.extend_from_slice(seq);
                pending.insert(val, rec);
            }
            Ok(true)
        })
        .map_err(|e| format!("{path}: {e}"))?;
    }

    if !pending.is_empty() {
        let mut keys: Vec<i64> = pending.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            out.write_all(&pending[&k]).map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())
}

// ============================================================================
// split
// ============================================================================
const SPLIT_HELP: &str = "\
Usage: split_cmdline [options] output:PATH+

Split an input fasta file into many different files

Options (default value in (), *required):
 -i, --input=PATH                         Input fasta file (/dev/stdin)
 -U, --usage                              Usage
 -h, --help                               This message
 -V, --version                            Version
";

pub fn cmd_split(args: &[String]) -> Result<(), String> {
    let mut input = "/dev/stdin".to_string();
    let mut outputs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" || a == "-U" || a == "--usage" {
            print_help_and_exit(SPLIT_HELP);
        } else if a == "-V" || a == "--version" {
            print_version_000_and_exit();
        } else if let Some(v) = split_short_arg(a, "-i").or_else(|| split_long_arg(a, "--input")) {
            input = next_val(args, &mut i, v, "-i")?.to_string();
        } else if a == "--" {
            outputs.extend_from_slice(&args[i + 1..]);
            break;
        } else {
            outputs.push(a.clone());
        }
        i += 1;
    }
    if outputs.is_empty() {
        return Err("No output files specified".to_string());
    }
    let mut writers: Vec<BufWriter<File>> = outputs
        .iter()
        .map(|p| {
            File::create(p)
                .map(|f| BufWriter::with_capacity(256 * 1024, f))
                .map_err(|e| format!("{p}: {e}"))
        })
        .collect::<Result<_, _>>()?;
    let n_out = writers.len();
    let mut idx = 0usize;
    let reader = fasta::open_input(&input).map_err(|e| format!("{input}: {e}"))?;
    fasta::for_each_record(reader, |hdr, seq, _, _| {
        let w = &mut writers[idx % n_out];
        w.write_all(b">")?;
        w.write_all(hdr)?;
        w.write_all(b"\n")?;
        w.write_all(seq)?;
        idx += 1;
        Ok(true)
    })
    .map_err(|e| format!("{input}: {e}"))?;

    for mut w in writers {
        w.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

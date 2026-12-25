use std::cmp::Ordering;
use std::io;

use memchr::memchr;

use crate::io::{
    binary_search_chrom_end, binary_search_chrom_start, chrom_at_offset, is_header_line,
    skip_leading_headers, strip_cr, BedError, BedStream, InputData, OutBuf,
};

fn print_help() {
    println!(
        "bedextract (bedops-fast {})\n\
         \n\
         Usage:\n\
         \x20 bedextract --list-chr <sorted.bed>\n\
         \x20 bedextract <chrom> <sorted.bed>\n\
         \x20 bedextract <query.bed> <target.bed>\n\
         \n\
         Options:\n\
         \x20 --list-chr   Print unique chromosome names in sorted order\n\
         \x20 --help       Show this help message\n\
         \x20 --version    Show version information",
        crate::VERSION
    );
}

fn list_chr(path: &str) -> Result<(), BedError> {
    let data = InputData::open(path)?;
    let buf = data.as_bytes();
    let stdout = io::stdout();
    let mut out = OutBuf::new(stdout.lock());

    if buf.is_empty() {
        return Ok(());
    }

    // Fast binary-search chromosome jump over sorted BED buffer: O(C log N) instead of O(N)!
    let mut pos = skip_leading_headers(buf, true);
    while pos < buf.len() {
        let nl = memchr(b'\n', &buf[pos..])
            .map(|i| pos + i)
            .unwrap_or(buf.len());
        let line = strip_cr(&buf[pos..nl]);
        if line.is_empty() || is_header_line(line) {
            pos = if nl < buf.len() { nl + 1 } else { buf.len() };
            continue;
        }
        let ch = chrom_at_offset(buf, pos);
        out.write_line(ch)?;
        let next_pos = binary_search_chrom_end(buf, pos, ch);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    out.flush()
}

fn extract_chrom(chrom: &str, path: &str) -> Result<(), BedError> {
    let data = InputData::open(path)?;
    let buf = data.as_bytes();
    if buf.is_empty() {
        return Ok(());
    }
    let target = chrom.as_bytes();
    let base = skip_leading_headers(buf, true);
    let start = binary_search_chrom_start(buf, base, target);
    if start >= buf.len() {
        return Ok(());
    }
    // Confirm the line at `start` actually matches `target`.
    if chrom_at_offset(buf, start) != target {
        return Ok(());
    }
    let end = binary_search_chrom_end(buf, start, target);
    let stdout = io::stdout();
    let mut out = OutBuf::new(stdout.lock());
    out.write_raw_slice(&buf[start..end])?;
    // Ensure trailing newline if input lacked one at EOF.
    if end == buf.len() && end > start && buf[end - 1] != b'\n' {
        out.push_byte(b'\n');
    }
    out.flush()
}

fn extract_overlaps(query_path: &str, target_path: &str) -> Result<(), BedError> {
    let q_data = InputData::open(query_path)?;
    let t_data = InputData::open(target_path)?;
    let mut q_stream = BedStream::new(q_data.as_bytes(), query_path, false, false, None);
    let mut t_stream = BedStream::new(t_data.as_bytes(), target_path, false, false, None);

    let stdout = io::stdout();
    let mut out = OutBuf::new(stdout.lock());

    let mut cur_t = t_stream.next_rec()?;
    while let Some(q) = q_stream.next_rec()? {
        loop {
            let Some(t) = cur_t else {
                return out.flush();
            };
            match t.chrom.cmp(q.chrom) {
                Ordering::Less => {
                    cur_t = t_stream.next_rec()?;
                }
                Ordering::Greater => {
                    break;
                }
                Ordering::Equal => {
                    if t.end <= q.start {
                        cur_t = t_stream.next_rec()?;
                    } else if t.start < q.end {
                        out.write_line(q.line)?;
                        break;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    out.flush()
}

pub fn run(args: &[String]) -> Result<(), BedError> {
    if args.is_empty() {
        return Err(BedError::Usage(
            "bedextract requires arguments; run 'bedextract --help'".into(),
        ));
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return Ok(());
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("bedextract (bedops-fast {})", crate::VERSION);
        return Ok(());
    }

    if args[0] == "--list-chr" {
        if args.len() != 2 {
            return Err(BedError::Usage(
                "bedextract --list-chr expects exactly 1 input file".into(),
            ));
        }
        return list_chr(&args[1]);
    }

    if args.len() != 2 {
        return Err(BedError::Usage(
            "bedextract expects either '--list-chr <file>', '<chrom> <file>', or '<query.bed> <target.bed>'".into(),
        ));
    }

    let first = &args[0];
    let second = &args[1];
    // Match BEDOPS behavior: if first arg is an existing file on disk, mode 3 (query vs target);
    // otherwise treat first arg as chromosome name.
    if std::path::Path::new(first).is_file() {
        extract_overlaps(first, second)
    } else {
        extract_chrom(first, second)
    }
}

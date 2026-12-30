use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{write_fasta_record, write_fastq_record};
use crate::io::{open_input_with_threads, OutputWriter};
use std::io::{BufRead, BufReader};

pub fn help_text() -> &'static str {
    "Convert tab-delimited (name, seq[, qual]) input to FASTA/FASTQ.\n\n\
Usage:\n  seqkit-fast tab2fx [flags] [files...]\n\n\
Flags:\n\
  -p, --comment-line-prefix strings   comment line prefixes to skip (default \"#,//\")\n\
  -b, --buffer-size string            buffer size (compatibility flag)\n\
  -h, --help                          show help\n"
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('p'), long: "comment-line-prefix", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('b'), long: "buffer-size", kind: ArgKind::Value },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let prefixes: Vec<Vec<u8>> = {
        let p = parsed.multi("comment-line-prefix");
        if p.is_empty() {
            vec![b"#".to_vec(), b"//".to_vec()]
        } else {
            p.into_iter().map(|s| s.into_bytes()).collect()
        }
    };

    let line_width = parsed.global.line_width;
    let files = parsed.input_files()?;
    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut buf = Vec::with_capacity(256 * 1024);
    let mut line = Vec::with_capacity(4096);

    for path in &files {
        let reader = open_input_with_threads(path, parsed.global.threads)?;
        let mut br = BufReader::with_capacity(256 * 1024, reader);
        loop {
            line.clear();
            let n = br
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("read error: {}", e))?;
            if n == 0 {
                break;
            }
            while matches!(line.last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
            if line.is_empty() {
                continue;
            }
            if prefixes.iter().any(|p| !p.is_empty() && line.starts_with(p)) {
                continue;
            }
            let mut cols = line.split(|&b| b == b'\t');
            let name = cols.next().unwrap_or(b"");
            let seq = cols.next().unwrap_or(b"");
            let qual = cols.next().unwrap_or(b"");
            if !qual.is_empty() {
                write_fastq_record(&mut buf, name, seq, qual);
            } else {
                write_fasta_record(&mut buf, name, seq, line_width);
            }
            if buf.len() >= 256 * 1024 {
                out.write_all(&buf)?;
                buf.clear();
            }
        }
    }
    if !buf.is_empty() {
        out.write_all(&buf)?;
    }
    out.finish()?;
    Ok(())
}

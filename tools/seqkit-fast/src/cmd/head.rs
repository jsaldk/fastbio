use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, write_record, FastxChunkReader};
use crate::io::{open_input, OutputWriter};

pub fn help_text() -> &'static str {
    "Print the first N FASTA/FASTQ records.\n\n\
Usage:\n  seqkit-fast head [flags] [files...]\n\n\
Flags:\n\
  -n, --number int   number of records to print (default 10)\n\
  -h, --help         show help\n"
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![FlagSpec {
        short: Some('n'),
        long: "number",
        kind: ArgKind::Value,
    }];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let limit = parsed.val_usize("number", 10)?;
    let line_width = parsed.global.line_width;
    let files = parsed.input_files()?;

    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    if limit == 0 {
        out.finish()?;
        return Ok(());
    }

    let mut count = 0usize;
    let mut scratch = Vec::new();
    let mut out_buf = Vec::with_capacity(64 * 1024);

    'files: for path in &files {
        let reader = open_input(path)?;
        let mut cr = FastxChunkReader::with_chunk_size(reader, 64 * 1024);
        while let Some(chunk) = cr.next_chunk()? {
            out_buf.clear();
            let mut stopped = false;
            for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
                if count >= limit {
                    stopped = true;
                    return Ok(());
                }
                write_record(&mut out_buf, rec.name, rec.seq, rec.qual, line_width);
                count += 1;
                if count >= limit {
                    stopped = true;
                }
                Ok(())
            })?;
            if !out_buf.is_empty() {
                out.write_all(&out_buf)?;
            }
            if stopped {
                break 'files;
            }
        }
    }

    out.finish()?;
    Ok(())
}

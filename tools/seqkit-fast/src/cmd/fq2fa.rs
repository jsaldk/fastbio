use crate::cli::parse_args;
use crate::fastx::{for_each_record_in_chunk, write_fasta_record};
use crate::pipeline::run_parallel_files;

pub fn help_text() -> &'static str {
    "Convert FASTQ records to FASTA format.\n\n\
Usage:\n  seqkit-fast fq2fa [flags] [files...]\n\n\
Flags:\n\
  -h, --help   show help\n"
}

pub fn run(args: &[String]) -> Result<(), String> {
    let parsed = parse_args(args, &[])?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }
    let files = parsed.input_files()?;
    run_parallel_files(
        &files,
        parsed.global.threads,
        &parsed.global.out_file,
        parsed.global.compress_level,
        &(),
        |_, chunk, out| {
            let mut scratch = Vec::new();
            for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                write_fasta_record(out, rec.name, rec.seq, 0);
                Ok(())
            })
        },
    )
}

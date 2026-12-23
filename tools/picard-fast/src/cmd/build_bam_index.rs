use std::io;
use std::path::PathBuf;

use crate::bai::{default_picard_bai_path, BaiBuilder};
use crate::bam::BamReader;
use crate::cli::PicardArgs;
use crate::io_util::init_thread_pool;

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(raw_args, &[])?;
    if args.help {
        println!(
            "USAGE: BuildBamIndex INPUT=<file.bam> [OUTPUT=<file.bai>] [THREADS=<n>]\n\
             Generates a BAM index (.bai) file compatible with Picard and samtools."
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let input = args.require_str("INPUT")?;
    let output = match args.get_str("OUTPUT") {
        Some(o) => PathBuf::from(o),
        None => default_picard_bai_path(&input),
    };

    let mut reader = BamReader::open(&input, global.threads)?;
    let mut builder = BaiBuilder::new(reader.header.refs.len());

    reader.for_each_record_with_voff_pipelined(|rec, beg_voff, end_voff| {
        builder.add_record(
            rec.tid(),
            rec.pos(),
            rec.end_pos(),
            rec.is_unmapped(),
            beg_voff,
            end_voff,
        )
    })?;

    let index = builder.finish();
    index.write_to_path(&output)?;
    Ok(())
}

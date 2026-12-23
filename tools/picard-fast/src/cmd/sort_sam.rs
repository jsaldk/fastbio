use std::io;

use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput, AlignmentOutput};
use crate::sort_util::{update_header_sort_order, RecordSorter, SortOrder};

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(raw_args, &[])?;
    if args.help {
        println!(
            "USAGE: SortSam INPUT=<in.bam|sam> OUTPUT=<out.bam|sam> SORT_ORDER=<coordinate|queryname|unsorted|duplicate> [CREATE_INDEX=true] [THREADS=<n>]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let input_path = args.require_str("INPUT")?;
    let output_path = args.require_str("OUTPUT")?;
    let sort_order_str = args.require_str("SORT_ORDER")?;
    let sort_order = SortOrder::parse(&sort_order_str)?;

    let mut input = AlignmentInput::open(&input_path, global.threads)?;
    let mut header = input.header().clone();
    update_header_sort_order(&mut header, sort_order);

    let create_index = global.create_index && sort_order == SortOrder::Coordinate;

    if sort_order == SortOrder::Unsorted {
        let mut out = AlignmentOutput::create(
            &output_path,
            &header,
            global.compression_level,
            global.threads,
            false,
        )?;
        input.for_each_record(|rec| out.write_record(rec.raw))?;
        return out.finish();
    }

    let mut sorter = RecordSorter::new(
        sort_order,
        global.max_records_in_ram,
        global.threads,
        global.tmp_dir.as_deref(),
    )?;

    input.for_each_record(|rec| sorter.push(rec.raw))?;

    let mut out = AlignmentOutput::create(
        &output_path,
        &header,
        global.compression_level,
        global.threads,
        create_index,
    )?;

    sorter.drain_sorted(|rec| out.write_record(rec))?;
    out.finish()
}

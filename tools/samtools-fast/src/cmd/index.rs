use std::io;
use std::path::PathBuf;

use crate::bai::BaiBuilder;
use crate::bam::{BamReader, BAM_FUNMAP};
use crate::io_util::init_thread_pool;

pub fn run(args: &[String]) -> io::Result<()> {
    let mut threads: usize = 1;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-b" {
            // BAI format (default)
        } else if a == "-c" {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "CSI index format (-c) is not supported; use -b for BAI",
            ));
        } else if a == "-@" || a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "missing argument for -@")
            })?;
            let extra: usize = v.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid thread count '{}'", v))
            })?;
            threads = extra + 1;
        } else if let Some(rest) = a.strip_prefix("-@") {
            let extra: usize = rest.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid thread count '{}'", rest))
            })?;
            threads = extra + 1;
        } else if a == "-m" {
            i += 1;
        } else if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools index [-b] [-@ INT] <in.bam> [out.bai]");
            return Ok(());
        } else if a.starts_with('-') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("index: unrecognized option '{}'", a),
            ));
        } else {
            positional.push(a.to_string());
        }
        i += 1;
    }

    if positional.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: samtools index [-b] [-@ INT] <in.bam> [out.bai]",
        ));
    }

    let in_bam = &positional[0];
    let out_bai = if positional.len() >= 2 {
        PathBuf::from(&positional[1])
    } else {
        let mut s = PathBuf::from(in_bam).into_os_string();
        s.push(".bai");
        PathBuf::from(s)
    };

    init_thread_pool(threads);
    let mut reader = BamReader::open(in_bam, threads)?;
    let mut builder = BaiBuilder::new(reader.header.refs.len());

    reader.for_each_record_with_voff_pipelined(|rec, beg_voff, end_voff| {
        let tid = rec.tid();
        let pos = rec.pos();
        let is_unmap = (rec.flag() & BAM_FUNMAP) != 0;
        let end_pos = if tid >= 0 && !is_unmap {
            rec.end_pos()
        } else {
            pos + 1
        };
        builder.add_record(tid, pos, end_pos, is_unmap, beg_voff, end_voff)
    })?;

    let bai = builder.finish();
    bai.write_to_path(&out_bai)
}

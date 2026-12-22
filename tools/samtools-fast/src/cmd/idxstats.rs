use std::io::{self, Write};

use crate::bai::{find_bai_path, BaiIndex};
use crate::bam::BamReader;

pub fn run(args: &[String]) -> io::Result<()> {
    let mut input_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-@" || a == "--threads" {
            i += 1;
        } else if a.starts_with("-@") {
            // ignored, idxstats is O(1) from BAI
        } else if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools idxstats <in.bam>");
            return Ok(());
        } else {
            input_path = Some(a.to_string());
        }
        i += 1;
    }

    let bam_path = input_path.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "Usage: samtools idxstats <in.bam>")
    })?;

    let bai_path = find_bai_path(&bam_path).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("samtools idxstats: failed to load index for \"{}\"", bam_path),
        )
    })?;

    // Only reads the BAM header (first BGZF block(s)), never decompresses alignments.
    let reader = BamReader::open(&bam_path, 1)?;
    let bai = BaiIndex::read_from_path(&bai_path)?;

    let mut out = io::BufWriter::new(io::stdout().lock());
    for (tid, (name, len)) in reader.header.refs.iter().enumerate() {
        let (mapped, unmapped) = if tid < bai.refs.len() {
            (bai.refs[tid].n_mapped, bai.refs[tid].n_unmapped)
        } else {
            (0, 0)
        };
        writeln!(out, "{}\t{}\t{}\t{}", name, len, mapped, unmapped)?;
    }
    writeln!(out, "*\t0\t0\t{}", bai.n_no_coor.unwrap_or(0))?;
    out.flush()
}

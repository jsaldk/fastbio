use crate::bam::{load_bam_inputs, BamHeader, BamRecordIter};
use crate::bgzf::{write_bam_bytes, write_bam_file};
use crate::commands::GlobalOpts;
use std::io;
use std::path::Path;

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut out_file: Option<&str> = None;
    let mut by_name = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-in" => {
                i += 1;
                in_files.push(args.get(i).ok_or("missing value for -in")?.clone());
            }
            "-out" => {
                i += 1;
                out_file = Some(args.get(i).ok_or("missing value for -out")?.as_str());
            }
            "-byname" => by_name = true,
            "-n" | "-mem" => {
                // Accepted for CLI compatibility; in-memory fast sort handles batch directly
                i += 1;
                let _ = args.get(i).ok_or("missing value for sort option")?;
            }
            other => return Err(format!("unknown sort option: {}", other)),
        }
        i += 1;
    }

    let bams = load_bam_inputs(&in_files, None, g.threads)?;
    let raw = &bams[0];
    let hdr = BamHeader::parse(raw)?;
    let mut recs: Vec<_> = BamRecordIter::new(raw, hdr.raw_bytes_end).collect();

    if by_name {
        recs.sort_by(|a, b| a.read_name().cmp(b.read_name()));
    } else {
        recs.sort_by(|a, b| {
            let ka = if a.ref_id < 0 { u32::MAX } else { a.ref_id as u32 };
            let kb = if b.ref_id < 0 { u32::MAX } else { b.ref_id as u32 };
            ka.cmp(&kb)
                .then_with(|| a.pos.cmp(&b.pos))
                .then_with(|| a.read_name().cmp(b.read_name()))
        });
    }

    let total_rec_bytes: usize = recs.iter().map(|r| r.raw.len()).sum();
    let mut out_raw = hdr.serialize();
    out_raw.reserve(total_rec_bytes);
    for r in recs {
        out_raw.extend_from_slice(r.raw);
    }

    match out_file {
        Some(p) => write_bam_file(Path::new(p), &out_raw, g.threads),
        None => {
            let mut stdout = io::stdout().lock();
            write_bam_bytes(&mut stdout, &out_raw, false, g.threads)
        }
    }
}

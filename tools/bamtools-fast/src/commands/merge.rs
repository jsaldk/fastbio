use crate::bam::{load_bam_inputs, BamHeader, BamRecord, BamRecordIter, Region};
use crate::bgzf::{write_bam_bytes, write_bam_file};
use crate::commands::GlobalOpts;
use std::io;
use std::path::Path;

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut list_file = None;
    let mut out_file: Option<&str> = None;
    let mut force_compression = false;
    let mut region: Option<Region> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-in" => {
                i += 1;
                in_files.push(args.get(i).ok_or("missing value for -in")?.clone());
            }
            "-list" => {
                i += 1;
                list_file = Some(args.get(i).ok_or("missing value for -list")?.as_str());
            }
            "-out" => {
                i += 1;
                out_file = Some(args.get(i).ok_or("missing value for -out")?.as_str());
            }
            "-region" => {
                i += 1;
                region = Some(Region::parse(args.get(i).ok_or("missing value for -region")?)?);
            }
            "-forceCompression" => force_compression = true,
            other => return Err(format!("unknown merge option: {}", other)),
        }
        i += 1;
    }

    let bams = load_bam_inputs(&in_files, list_file, g.threads)?;
    if bams.is_empty() {
        return Err("merge requires at least one input BAM file".to_string());
    }
    let first_hdr = BamHeader::parse(&bams[0])?;

    let mut all_recs: Vec<BamRecord<'_>> = Vec::new();
    for raw in &bams {
        let hdr = BamHeader::parse(raw)?;
        for rec in BamRecordIter::new(raw, hdr.raw_bytes_end) {
            if let Some(ref reg) = region {
                if !reg.matches(&hdr, &rec) {
                    continue;
                }
            }
            all_recs.push(rec);
        }
    }

    // Preserve coordinate order matching bamtools merge
    all_recs.sort_by(|a, b| {
        let ka = if a.ref_id < 0 { u32::MAX } else { a.ref_id as u32 };
        let kb = if b.ref_id < 0 { u32::MAX } else { b.ref_id as u32 };
        ka.cmp(&kb).then_with(|| a.pos.cmp(&b.pos))
    });

    let total_rec_bytes: usize = all_recs.iter().map(|r| r.raw.len()).sum();
    let mut out_raw = first_hdr.serialize();
    out_raw.reserve(total_rec_bytes);
    for r in all_recs {
        out_raw.extend_from_slice(r.raw);
    }

    match out_file {
        Some(p) => write_bam_file(Path::new(p), &out_raw, g.threads),
        None => {
            let mut stdout = io::stdout().lock();
            write_bam_bytes(&mut stdout, &out_raw, force_compression, g.threads)
        }
    }
}

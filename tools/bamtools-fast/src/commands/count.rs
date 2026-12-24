use crate::bam::{count_complete_records, stream_bam_inputs, BamRecordIter, Region};
use crate::commands::GlobalOpts;

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut list_file = None;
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
            "-region" => {
                i += 1;
                region = Some(Region::parse(args.get(i).ok_or("missing value for -region")?)?);
            }
            other => return Err(format!("unknown count option: {}", other)),
        }
        i += 1;
    }

    let mut count = 0u64;
    stream_bam_inputs(
        &in_files,
        list_file,
        g.threads,
        |_bi, _hdr| Ok(()),
        |_bi, hdr, data| {
            if let Some(ref reg) = region {
                for rec in BamRecordIter::new(data, 0) {
                    if reg.matches(hdr, &rec) {
                        count += 1;
                    }
                }
            } else {
                count += count_complete_records(data);
            }
            Ok(())
        },
    )?;
    println!("{}", count);
    Ok(())
}

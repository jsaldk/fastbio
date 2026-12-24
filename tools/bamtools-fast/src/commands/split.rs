use crate::bam::{load_bam_inputs, BamHeader, BamRecordIter};
use crate::bgzf::write_bam_file;
use crate::commands::GlobalOpts;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug)]
enum SplitMode {
    Mapped,
    Paired,
    Reference,
    Tag([u8; 2], String),
}

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut stub: Option<String> = None;
    let mut ref_prefix = "REF_".to_string();
    let mut tag_prefix = "TAG_".to_string();
    let mut mode: Option<SplitMode> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-in" => {
                i += 1;
                in_files.push(args.get(i).ok_or("missing value for -in")?.clone());
            }
            "-stub" => {
                i += 1;
                stub = Some(args.get(i).ok_or("missing value for -stub")?.clone());
            }
            "-refPrefix" => {
                i += 1;
                ref_prefix = args.get(i).ok_or("missing value for -refPrefix")?.clone();
            }
            "-tagPrefix" => {
                i += 1;
                tag_prefix = args.get(i).ok_or("missing value for -tagPrefix")?.clone();
            }
            "-mapped" => mode = Some(SplitMode::Mapped),
            "-paired" => mode = Some(SplitMode::Paired),
            "-reference" => mode = Some(SplitMode::Reference),
            "-tag" => {
                i += 1;
                let t = args.get(i).ok_or("missing value for -tag")?;
                let tb = t.as_bytes();
                if tb.len() != 2 {
                    return Err(format!("invalid tag name '{}'", t));
                }
                mode = Some(SplitMode::Tag([tb[0], tb[1]], t.clone()));
            }
            other => return Err(format!("unknown split option: {}", other)),
        }
        i += 1;
    }

    let split_mode = mode.ok_or("split requires one of -mapped, -paired, -reference, -tag")?;
    let base_stub = match stub {
        Some(s) => s,
        None => match in_files.first() {
            Some(p) => p.strip_suffix(".bam").unwrap_or(p).to_string(),
            None => "split".to_string(),
        },
    };

    let bams = load_bam_inputs(&in_files, None, g.threads)?;
    let raw = &bams[0];
    let hdr = BamHeader::parse(raw)?;
    let hdr_bytes = hdr.serialize();

    let mut buckets: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for rec in BamRecordIter::new(raw, hdr.raw_bytes_end) {
        let key = match &split_mode {
            SplitMode::Mapped => {
                if rec.is_mapped() {
                    format!("{}.MAPPED.bam", base_stub)
                } else {
                    format!("{}.UNMAPPED.bam", base_stub)
                }
            }
            SplitMode::Paired => {
                if rec.is_paired() {
                    format!("{}.PAIRED.bam", base_stub)
                } else {
                    format!("{}.SINGLE.bam", base_stub)
                }
            }
            SplitMode::Reference => {
                if rec.ref_id >= 0 && (rec.ref_id as usize) < hdr.refs.len() {
                    format!("{}.{}{}.bam", base_stub, ref_prefix, hdr.refs[rec.ref_id as usize].name)
                } else {
                    format!("{}.{}UNMAPPED.bam", base_stub, ref_prefix)
                }
            }
            SplitMode::Tag(tag, tname) => {
                if let Some(val) = rec.find_tag(*tag) {
                    format!("{}.{}{}_{}.bam", base_stub, tag_prefix, tname, val.as_string())
                } else {
                    format!("{}.{}NONE.bam", base_stub, tag_prefix)
                }
            }
        };
        let entry = buckets.entry(key).or_insert_with(|| hdr_bytes.clone());
        entry.extend_from_slice(rec.raw);
    }

    for (path, data) in buckets {
        write_bam_file(Path::new(&path), &data, g.threads)?;
    }
    Ok(())
}

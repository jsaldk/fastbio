use crate::bam::{load_bam_inputs, BamHeader};
use crate::commands::GlobalOpts;
use std::io::{self, Write};

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut list_file = None;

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
            other => return Err(format!("unknown header option: {}", other)),
        }
        i += 1;
    }

    let bams = load_bam_inputs(&in_files, list_file, g.threads)?;
    let mut stdout = io::stdout().lock();
    for raw in &bams {
        let hdr = BamHeader::parse(raw)?;
        stdout
            .write_all(hdr.text.as_bytes())
            .map_err(|e| e.to_string())?;
        if !hdr.text.ends_with('\n') && !hdr.text.is_empty() {
            stdout.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

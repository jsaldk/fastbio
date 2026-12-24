use crate::bam::{stream_bam_inputs, BamRecordIter, Region};
use crate::commands::GlobalOpts;
use crate::simd;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{self, BufWriter, Write};

fn revcomp_in_place(seq: &mut [u8]) {
    seq.reverse();
    for b in seq.iter_mut() {
        *b = match *b {
            b'A' => b'T',
            b'T' => b'A',
            b'C' => b'G',
            b'G' => b'C',
            b'a' => b't',
            b't' => b'a',
            b'c' => b'g',
            b'g' => b'c',
            b'R' => b'Y',
            b'Y' => b'R',
            b'M' => b'K',
            b'K' => b'M',
            b'W' => b'W',
            b'S' => b'S',
            b'B' => b'V',
            b'V' => b'B',
            b'D' => b'H',
            b'H' => b'D',
            other => other,
        };
    }
}

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut list_file = None;
    let mut out_file: Option<&str> = None;
    let mut format: Option<String> = None;
    let mut region: Option<Region> = None;
    let mut no_header = false;
    let mut mapqual = false;
    let mut _fasta_file: Option<&str> = None;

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
            "-format" => {
                i += 1;
                format = Some(args.get(i).ok_or("missing value for -format")?.to_ascii_lowercase());
            }
            "-region" => {
                i += 1;
                region = Some(Region::parse(args.get(i).ok_or("missing value for -region")?)?);
            }
            "-noheader" => no_header = true,
            "-mapqual" => mapqual = true,
            "-fasta" => {
                i += 1;
                _fasta_file = Some(args.get(i).ok_or("missing value for -fasta")?.as_str());
            }
            other => return Err(format!("unknown convert option: {}", other)),
        }
        i += 1;
    }

    let fmt = format.ok_or("convert requires -format <fasta|fastq|sam|bed|json|yaml|pileup>")?;
    match fmt.as_str() {
        "fasta" | "fastq" | "sam" | "bed" | "json" | "yaml" | "pileup" => {}
        other => return Err(format!("unsupported convert format: {}", other)),
    }

    let mut writer: Box<dyn Write> = match out_file {
        Some(p) => Box::new(BufWriter::with_capacity(512 * 1024, File::create(p).map_err(|e| e.to_string())?)),
        None => Box::new(BufWriter::with_capacity(512 * 1024, io::stdout())),
    };

    let mut seq_buf = Vec::with_capacity(512);
    let mut qual_buf = Vec::with_capacity(512);
    let mut line = String::with_capacity(2048);
    let mut wrote_header = false;

    stream_bam_inputs(
        &in_files,
        list_file,
        g.threads,
        |_bi, _hdr| Ok(()),
        |bi, hdr, data| {
            if fmt == "sam" && !no_header && !wrote_header && bi == 0 {
                wrote_header = true;
                if !hdr.text.is_empty() {
                    writer.write_all(hdr.text.as_bytes()).map_err(|e| e.to_string())?;
                    if !hdr.text.ends_with('\n') {
                        writer.write_all(b"\n").map_err(|e| e.to_string())?;
                    }
                }
            }
            for rec in BamRecordIter::new(data, 0) {
                if let Some(ref reg) = region {
                    if !reg.matches(hdr, &rec) {
                        continue;
                    }
                }
                line.clear();
                match fmt.as_str() {
                    "fasta" => {
                        simd::decode_seq(rec.seq_bytes(), rec.l_seq, &mut seq_buf, g.simd);
                        if rec.is_reverse() {
                            revcomp_in_place(&mut seq_buf);
                        }
                        let name = rec.read_name_str();
                        let _ = writeln!(line, ">{}", name);
                        let seq_s = std::str::from_utf8(&seq_buf).unwrap_or("");
                        for chunk in seq_s.as_bytes().chunks(50) {
                            line.push_str(std::str::from_utf8(chunk).unwrap_or(""));
                            line.push('\n');
                        }
                    }
                    "fastq" => {
                        simd::decode_seq(rec.seq_bytes(), rec.l_seq, &mut seq_buf, g.simd);
                        simd::encode_qual(rec.qual_bytes(), &mut qual_buf, g.simd);
                        if rec.is_reverse() {
                            revcomp_in_place(&mut seq_buf);
                            qual_buf.reverse();
                        }
                        let name = rec.read_name_str();
                        if rec.is_paired() && rec.is_first_mate() {
                            let _ = writeln!(line, "@{}/1", name);
                        } else if rec.is_paired() && rec.is_second_mate() {
                            let _ = writeln!(line, "@{}/2", name);
                        } else {
                            let _ = writeln!(line, "@{}", name);
                        }
                        line.push_str(std::str::from_utf8(&seq_buf).unwrap_or(""));
                        line.push_str("\n+\n");
                        line.push_str(std::str::from_utf8(&qual_buf).unwrap_or(""));
                        line.push('\n');
                    }
                    "sam" => {
                        let rname = hdr.ref_name(rec.ref_id);
                        let pos1 = if rec.ref_id >= 0 && rec.pos >= 0 { rec.pos + 1 } else { 0 };
                        let mrname = if rec.next_ref_id == -1 {
                            "*"
                        } else if rec.next_ref_id == rec.ref_id {
                            "="
                        } else {
                            hdr.ref_name(rec.next_ref_id)
                        };
                        let mpos1 = if rec.next_ref_id >= 0 && rec.next_pos >= 0 { rec.next_pos + 1 } else { 0 };
                        let _ = write!(
                            line,
                            "{}\t{}\t{}\t{}\t{}\t",
                            rec.read_name_str(),
                            rec.flag,
                            rname,
                            pos1,
                            rec.mapq
                        );
                        rec.format_cigar(&mut line);
                        let _ = write!(line, "\t{}\t{}\t{}\t", mrname, mpos1, rec.tlen);
                        if rec.l_seq == 0 {
                            line.push('*');
                        } else {
                            simd::decode_seq(rec.seq_bytes(), rec.l_seq, &mut seq_buf, g.simd);
                            line.push_str(std::str::from_utf8(&seq_buf).unwrap_or("*"));
                        }
                        line.push('\t');
                        if rec.l_seq == 0 || rec.has_missing_qual() {
                            line.push('*');
                        } else {
                            simd::encode_qual(rec.qual_bytes(), &mut qual_buf, g.simd);
                            line.push_str(std::str::from_utf8(&qual_buf).unwrap_or("*"));
                        }
                        rec.format_sam_aux(&mut line);
                        line.push('\n');
                    }
                    "bed" => {
                        if !rec.is_mapped() || rec.ref_id < 0 {
                            continue;
                        }
                        let rname = hdr.ref_name(rec.ref_id);
                        let end = rec.aligned_end();
                        let strand = if rec.is_reverse() { '-' } else { '+' };
                        let _ = writeln!(
                            line,
                            "{}\t{}\t{}\t{}\t{}\t{}",
                            rname, rec.pos, end, rec.read_name_str(), rec.mapq, strand
                        );
                    }
                    "json" => {
                        simd::decode_seq(rec.seq_bytes(), rec.l_seq, &mut seq_buf, g.simd);
                        let seq_s = std::str::from_utf8(&seq_buf).unwrap_or("");
                        let rname = hdr.ref_name(rec.ref_id);
                        let _ = writeln!(
                            line,
                            "{{\"name\":\"{}\",\"flag\":{},\"ref\":\"{}\",\"pos\":{},\"mapq\":{},\"seq\":\"{}\"}}",
                            rec.read_name_str(), rec.flag, rname, rec.pos, rec.mapq, seq_s
                        );
                    }
                    "yaml" => {
                        simd::decode_seq(rec.seq_bytes(), rec.l_seq, &mut seq_buf, g.simd);
                        let seq_s = std::str::from_utf8(&seq_buf).unwrap_or("");
                        let rname = hdr.ref_name(rec.ref_id);
                        let _ = writeln!(
                            line,
                            "---\nname: {}\nflag: {}\nref: {}\npos: {}\nmapq: {}\nseq: {}",
                            rec.read_name_str(), rec.flag, rname, rec.pos, rec.mapq, seq_s
                        );
                    }
                    "pileup" => {
                        if !rec.is_mapped() || rec.ref_id < 0 {
                            continue;
                        }
                        let rname = hdr.ref_name(rec.ref_id);
                        let _ = write!(line, "{}\t{}\tN\t1", rname, rec.pos + 1);
                        if mapqual {
                            let _ = write!(line, "\t{}", rec.mapq);
                        }
                        line.push('\n');
                    }
                    _ => unreachable!(),
                }
                writer.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
            }
            Ok(())
        },
    )?;

    writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

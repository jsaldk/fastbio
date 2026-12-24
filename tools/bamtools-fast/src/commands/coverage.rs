use crate::bam::{stream_bam_inputs, BamHeader, BamRecordIter};
use crate::commands::GlobalOpts;
use std::fs::File;
use std::io::{self, BufWriter, Write};

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_file = Vec::new();
    let mut out_file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-in" => {
                i += 1;
                in_file.push(args.get(i).ok_or("missing value for -in")?.clone());
            }
            "-out" => {
                i += 1;
                out_file = Some(args.get(i).ok_or("missing value for -out")?.as_str());
            }
            other => return Err(format!("unknown coverage option: {}", other)),
        }
        i += 1;
    }

    let mut writer: Box<dyn Write> = match out_file {
        Some(p) => Box::new(BufWriter::with_capacity(256 * 1024, File::create(p).map_err(|e| e.to_string())?)),
        None => Box::new(BufWriter::with_capacity(256 * 1024, io::stdout())),
    };

    // Match bamtools 2.3.0 coverage: single-pass per-reference coordinate depth sweep
    let mut cur_ref: i32 = -1;
    let mut ref_cov: Vec<u32> = Vec::new();
    let mut buf = String::with_capacity(65536);

    let flush_ref = |rid: i32, cov: &[u32], hdr: &BamHeader, w: &mut dyn Write, buf: &mut String| -> Result<(), String> {
        if rid < 0 || (rid as usize) >= hdr.refs.len() {
            return Ok(());
        }
        let rname = &hdr.refs[rid as usize].name;
        buf.clear();
        let first = match cov.iter().position(|&d| d > 0) {
            Some(p) => p,
            None => return Ok(()),
        };
        let last = cov.iter().rposition(|&d| d > 0).unwrap_or(first);
        for (pos, &d) in cov[first..=last].iter().enumerate() {
            use std::fmt::Write as _;
            let _ = writeln!(buf, "{}\t{}\t{}", rname, first + pos, d);
            if buf.len() >= 60000 {
                w.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            w.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
            buf.clear();
        }
        Ok(())
    };

    let mut last_hdr: Option<BamHeader> = None;
    let mut seen_first = false;
    let in_slice: Vec<String> = in_file.into_iter().take(1).collect();

    stream_bam_inputs(
        &in_slice,
        None,
        g.threads,
        |bi, hdr| {
            if bi == 0 {
                seen_first = true;
                last_hdr = Some(hdr.clone());
            }
            Ok(())
        },
        |bi, hdr, data| {
            if bi != 0 {
                return Ok(());
            }
            for rec in BamRecordIter::new(data, 0) {
                if !rec.is_mapped() || rec.ref_id < 0 || (rec.ref_id as usize) >= hdr.refs.len() {
                    continue;
                }
                if rec.ref_id != cur_ref {
                    if cur_ref >= 0 {
                        flush_ref(cur_ref, &ref_cov, hdr, &mut *writer, &mut buf)?;
                    }
                    cur_ref = rec.ref_id;
                    let rlen = hdr.refs[cur_ref as usize].len.max(0) as usize;
                    ref_cov.clear();
                    ref_cov.resize(rlen, 0);
                }
                let rlen = ref_cov.len();
                let start = rec.pos.max(0) as usize;
                let end = rec.aligned_end().max(0) as usize;
                let stop = end.min(rlen);
                for p in start..stop {
                    ref_cov[p] = ref_cov[p].saturating_add(1);
                }
            }
            Ok(())
        },
    )?;

    if seen_first && cur_ref >= 0 {
        if let Some(ref hdr) = last_hdr {
            flush_ref(cur_ref, &ref_cov, hdr, &mut *writer, &mut buf)?;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

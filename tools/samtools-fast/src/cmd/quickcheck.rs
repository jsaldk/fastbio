use std::fs::File;
use std::io::{self, Read};

use crate::bam::BamReader;
use crate::bgzf::has_bgzf_eof;
use crate::sam::parse_sam_header;

pub fn run(args: &[String]) -> io::Result<i32> {
    let mut verbose: u8 = 0;
    let mut quiet = false;
    let mut files: Vec<String> = Vec::new();

    for a in args {
        if a == "-v" {
            verbose = verbose.saturating_add(1);
        } else if a == "-q" {
            quiet = true;
        } else if a == "-qv" || a == "-vq" {
            quiet = true;
            verbose = verbose.saturating_add(1);
        } else if a.starts_with("-vv") && a[1..].bytes().all(|b| b == b'v') {
            verbose = verbose.saturating_add((a.len() - 1) as u8);
        } else if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools quickcheck [options] <input> [...]");
            return Ok(0);
        } else if a.starts_with('-') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("quickcheck: unrecognized option '{}'", a),
            ));
        } else {
            files.push(a.clone());
        }
    }

    if files.is_empty() {
        eprintln!("Usage: samtools quickcheck [options] <input> [...]");
        return Ok(1);
    }

    let mut ret_code = 0i32;
    for path in &files {
        match check_one(path) {
            Ok(()) => {
                if verbose >= 2 {
                    println!("{} passed quickcheck", path);
                }
            }
            Err((code, msg)) => {
                ret_code |= code;
                if verbose >= 1 {
                    println!("{}", path);
                }
                if !quiet {
                    eprintln!("{} {}", path, msg);
                }
            }
        }
    }
    Ok(ret_code)
}

fn check_one(path: &str) -> Result<(), (i32, String)> {
    let mut f = File::open(path).map_err(|e| (2, format!("could not be opened: {}", e)))?;
    let meta = f
        .metadata()
        .map_err(|e| (2, format!("could not stat file: {}", e)))?;
    if meta.len() == 0 {
        return Err((4, "was empty.".to_string()));
    }
    let mut magic = [0u8; 4];
    let n = f
        .read(&mut magic)
        .map_err(|e| (4, format!("could not read header: {}", e)))?;

    let is_bgzf = n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b;
    let is_raw_bam = n == 4 && &magic == b"BAM\x01";

    if is_bgzf || is_raw_bam {
        let reader = BamReader::open(path, 1)
            .map_err(|e| (8, format!("failed BAM header check: {}", e)))?;
        if reader.header.refs.is_empty() {
            return Err((8, "had no targets in header.".to_string()));
        }
        if is_bgzf {
            let eof_ok = has_bgzf_eof(&mut f)
                .map_err(|e| (16, format!("failed EOF check: {}", e)))?;
            if !eof_ok {
                return Err((
                    16,
                    "was missing EOF block when one should be present.".to_string(),
                ));
            }
        }
        Ok(())
    } else {
        // SAM header check (read first 64 KiB for header)
        let mut buf = Vec::with_capacity(65536);
        buf.extend_from_slice(&magic[..n]);
        let mut take_f = f.take(65536);
        let _ = take_f.read_to_end(&mut buf);
        let (hdr, _) = parse_sam_header(&buf)
            .map_err(|e| (8, format!("failed SAM header check: {}", e)))?;
        if hdr.refs.is_empty() {
            return Err((8, "had no targets in header.".to_string()));
        }
        Ok(())
    }
}

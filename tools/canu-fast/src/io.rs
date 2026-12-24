use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read as IoRead, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use crate::cli::SimdMode;
use crate::seq::{decode_seq, encode_seq, Read};

fn is_gzip_file(path: &Path) -> std::io::Result<bool> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    Ok(n == 2 && magic[0] == 0x1f && magic[1] == 0x8b)
}

pub fn read_reads(path: &Path, mode: SimdMode, min_len: usize) -> Result<Vec<Read>, String> {
    let gz = is_gzip_file(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    if gz {
        let mut child = Command::new("gzip")
            .args(["-dc", "--"])
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to invoke gzip -dc for '{}': {e}", path.display()))?;
        let stdout = child.stdout.take().ok_or("failed to capture gzip stdout")?;
        let mut reader = BufReader::with_capacity(1 << 20, stdout);
        let reads = parse_fasta_or_fastq(&mut reader, mode, min_len)?;
        let st = child.wait().map_err(|e| format!("gzip wait failed: {e}"))?;
        if !st.success() {
            return Err(format!("gzip -dc failed on '{}'", path.display()));
        }
        Ok(reads)
    } else {
        let f = File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
        let mut reader = BufReader::with_capacity(1 << 20, f);
        parse_fasta_or_fastq(&mut reader, mode, min_len)
    }
}

fn parse_fasta_or_fastq<R: BufRead>(
    reader: &mut R,
    mode: SimdMode,
    min_len: usize,
) -> Result<Vec<Read>, String> {
    let mut reads = Vec::new();
    let mut line = String::with_capacity(4096);
    let mut first = true;
    let mut is_fastq = false;

    let mut cur_id = String::new();
    let mut cur_seq: Vec<u8> = Vec::with_capacity(16384);

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("read error: {e}"))?;
        if n == 0 {
            break;
        }
        let s = line.trim_end_matches(|c| c == '\n' || c == '\r');
        if s.is_empty() {
            continue;
        }
        if first {
            first = false;
            if s.starts_with('@') {
                is_fastq = true;
            } else if s.starts_with('>') {
                is_fastq = false;
            } else {
                return Err("unrecognized sequence format (expected FASTA '>' or FASTQ '@')".into());
            }
        }
        if is_fastq {
            let id = s
                .strip_prefix('@')
                .unwrap_or(s)
                .split_whitespace()
                .next()
                .unwrap_or("read")
                .to_string();
            // seq line
            line.clear();
            if reader.read_line(&mut line).map_err(|e| format!("read error: {e}"))? == 0 {
                break;
            }
            let seq_raw = line.trim_end_matches(|c| c == '\n' || c == '\r').as_bytes();
            if seq_raw.len() >= min_len {
                reads.push(Read {
                    id,
                    seq: encode_seq(mode, seq_raw),
                });
            }
            // '+' line
            line.clear();
            let _ = reader.read_line(&mut line);
            // qual line
            line.clear();
            let _ = reader.read_line(&mut line);
        } else if let Some(hdr) = s.strip_prefix('>') {
            if !cur_id.is_empty() && cur_seq.len() >= min_len {
                reads.push(Read {
                    id: std::mem::take(&mut cur_id),
                    seq: encode_seq(mode, &cur_seq),
                });
            }
            cur_id = hdr.split_whitespace().next().unwrap_or("read").to_string();
            cur_seq.clear();
        } else {
            cur_seq.extend_from_slice(s.as_bytes());
        }
    }

    if !is_fastq && !cur_id.is_empty() && cur_seq.len() >= min_len {
        reads.push(Read {
            id: cur_id,
            seq: encode_seq(mode, &cur_seq),
        });
    }

    Ok(reads)
}

pub fn write_fasta(path: &Path, records: &[Read], line_width: usize) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed '{}': {e}", parent.display()))?;
    }
    let f = File::create(path).map_err(|e| format!("create failed '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    write_fasta_to(&mut w, records, line_width)?;
    w.flush().map_err(|e| format!("flush failed: {e}"))
}

pub fn write_fasta_gz(path: &Path, records: &[Read], line_width: usize) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed '{}': {e}", parent.display()))?;
    }
    let mut payload = Vec::new();
    write_fasta_to(&mut payload, records, line_width)?;
    let gz = gzip_stored(&payload);
    fs::write(path, gz).map_err(|e| format!("write failed '{}': {e}", path.display()))
}

fn write_fasta_to<W: Write>(w: &mut W, records: &[Read], line_width: usize) -> Result<(), String> {
    for r in records {
        writeln!(w, ">{} len={}", r.id, r.seq.len()).map_err(|e| format!("write error: {e}"))?;
        let ascii = decode_seq(&r.seq);
        if line_width == 0 {
            w.write_all(&ascii).map_err(|e| format!("write error: {e}"))?;
            w.write_all(b"\n").map_err(|e| format!("write error: {e}"))?;
        } else {
            for chunk in ascii.chunks(line_width) {
                w.write_all(chunk).map_err(|e| format!("write error: {e}"))?;
                w.write_all(b"\n").map_err(|e| format!("write error: {e}"))?;
            }
        }
    }
    Ok(())
}

/// Deterministic zero-dependency RFC 1952 gzip encoder using stored DEFLATE blocks.
pub fn gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 64 + (data.len() / 65535) * 5);
    // Gzip header: ID1, ID2, CM=8(deflate), FLG=0, MTIME=0, XFL=0, OS=3(Unix)
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03]);

    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    } else {
        let mut pos = 0usize;
        while pos < data.len() {
            let chunk = (data.len() - pos).min(65535);
            let is_last = pos + chunk == data.len();
            out.push(if is_last { 0x01 } else { 0x00 });
            let len = chunk as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&data[pos..pos + chunk]);
            pos += chunk;
        }
    }

    let crc = crc32_ieee(data);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};

pub struct GenomeSeqs {
    /// Concatenated raw sequence bytes for all contigs in the file.
    pub data: Vec<u8>,
    /// (start, end) byte ranges into `data` for each contig.
    pub contigs: Vec<(usize, usize)>,
}

fn read_line_trimmed(reader: &mut dyn BufRead, buf: &mut Vec<u8>) -> Result<Option<usize>, String> {
    buf.clear();
    let n = reader.read_until(b'\n', buf).map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(None);
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    Ok(Some(buf.len()))
}

fn parse_fasta<R: BufRead>(
    reader: &mut R,
    path: &str,
    data: &mut Vec<u8>,
    contigs: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let mut cur_start = data.len();
    let mut in_header = false;
    let mut at_line_start = true;
    let mut has_contig = true;

    loop {
        let buf = reader
            .fill_buf()
            .map_err(|e| format!("Failed reading FASTA '{}': {}", path, e))?;
        if buf.is_empty() {
            break;
        }
        let mut i = 0;
        let len = buf.len();
        while i < len {
            if in_header {
                if let Some(rel_nl) = buf[i..].iter().position(|&b| b == b'\n') {
                    i += rel_nl + 1;
                    in_header = false;
                    at_line_start = true;
                } else {
                    i = len;
                }
            } else if at_line_start {
                let b = buf[i];
                if b == b'>' {
                    if has_contig {
                        contigs.push((cur_start, data.len()));
                    }
                    cur_start = data.len();
                    has_contig = true;
                    in_header = true;
                    i += 1;
                } else if b == b'\n' || b == b'\r' {
                    i += 1;
                } else {
                    at_line_start = false;
                }
            } else {
                // Inside a sequence line: scan until newline
                let end = match buf[i..].iter().position(|&b| b == b'\n') {
                    Some(rel_nl) => i + rel_nl,
                    None => len,
                };
                let mut slice = &buf[i..end];
                if end < len && slice.last() == Some(&b'\r') {
                    slice = &slice[..slice.len() - 1];
                }
                if !slice.is_empty() {
                    if slice.iter().any(|&b| b <= b' ') {
                        for &b in slice {
                            if b > b' ' {
                                data.push(b);
                            }
                        }
                    } else {
                        data.extend_from_slice(slice);
                    }
                }
                if end < len {
                    i = end + 1;
                    at_line_start = true;
                } else {
                    i = len;
                }
            }
        }
        reader.consume(len);
    }

    if has_contig {
        contigs.push((cur_start, data.len()));
    }
    Ok(())
}

pub fn read_genome(path: &str) -> Result<GenomeSeqs, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open '{}': {}", path, e))?;
    let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut magic = [0u8; 2];
    let n_read = file
        .read(&mut magic)
        .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
    if n_read == 0 {
        return Err(format!("Input sequence file '{}' is empty", path));
    }
    let is_gz = n_read == 2 && magic[0] == 0x1f && magic[1] == 0x8b;

    let file = File::open(path).map_err(|e| format!("Failed to reopen '{}': {}", path, e))?;
    let cap_hint = if is_gz {
        file_len.saturating_mul(4)
    } else {
        file_len
    }
    .clamp(1024 * 1024, 256 * 1024 * 1024);
    let mut data = Vec::with_capacity(cap_hint);
    let mut contigs: Vec<(usize, usize)> = Vec::new();

    if is_gz {
        let mut reader = BufReader::with_capacity(
            256 * 1024,
            MultiGzDecoder::new(BufReader::with_capacity(128 * 1024, file)),
        );
        read_genome_from_bufread(&mut reader, path, &mut data, &mut contigs)?;
    } else {
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        read_genome_from_bufread(&mut reader, path, &mut data, &mut contigs)?;
    }

    if contigs.is_empty() {
        return Err(format!("No contigs parsed from '{}'", path));
    }

    Ok(GenomeSeqs { data, contigs })
}

fn read_genome_from_bufread<R: BufRead>(
    reader: &mut R,
    path: &str,
    data: &mut Vec<u8>,
    contigs: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let mut line = Vec::with_capacity(1024);

    // Find first non-empty line to determine FASTA vs FASTQ
    let first_byte = loop {
        match read_line_trimmed(reader, &mut line)
            .map_err(|e| format!("Failed reading '{}': {}", path, e))?
        {
            None => return Err(format!("Input sequence file '{}' has no records", path)),
            Some(0) => continue,
            Some(_) => break line[0],
        }
    };

    match first_byte {
        b'>' => parse_fasta(reader, path, data, contigs),
        b'@' => {
            // FASTQ: header already read in `line`
            let mut rec_idx = 0usize;
            loop {
                rec_idx += 1;
                let start = data.len();
                // Read sequence line(s) until '+'
                loop {
                    match read_line_trimmed(reader, &mut line)
                        .map_err(|e| format!("Failed reading FASTQ '{}': {}", path, e))?
                    {
                        None => {
                            return Err(format!(
                                "Malformed FASTQ '{}': unexpected EOF before '+' in record {}",
                                path, rec_idx
                            ));
                        }
                        Some(0) => continue,
                        Some(_) if line[0] == b'+' => {
                            break;
                        }
                        Some(_) => {
                            data.extend_from_slice(&line);
                        }
                    }
                }
                let seq_len = data.len() - start;
                // Read quality line(s) matching seq_len
                let mut qual_len = 0usize;
                while qual_len < seq_len {
                    match read_line_trimmed(reader, &mut line)
                        .map_err(|e| format!("Failed reading FASTQ '{}': {}", path, e))?
                    {
                        None => {
                            return Err(format!(
                                "Malformed FASTQ '{}': truncated quality in record {}",
                                path, rec_idx
                            ));
                        }
                        Some(n) => qual_len += n,
                    }
                }
                if qual_len != seq_len {
                    return Err(format!(
                        "Malformed FASTQ '{}': quality length ({}) != sequence length ({}) in record {}",
                        path, qual_len, seq_len, rec_idx
                    ));
                }
                contigs.push((start, data.len()));

                // Advance to next '@' header or EOF
                let got_next = loop {
                    match read_line_trimmed(reader, &mut line)
                        .map_err(|e| format!("Failed reading FASTQ '{}': {}", path, e))?
                    {
                        None => break false,
                        Some(0) => continue,
                        Some(_) => {
                            if line[0] != b'@' {
                                return Err(format!(
                                    "Malformed FASTQ '{}': expected '@' at record {}, found '{}'",
                                    path,
                                    rec_idx + 1,
                                    line[0] as char
                                ));
                            }
                            break true;
                        }
                    }
                };
                if !got_next {
                    break;
                }
            }
            Ok(())
        }
        other => Err(format!(
            "Malformed sequence file '{}': expected '>' (FASTA) or '@' (FASTQ), found '{}'",
            path, other as char
        )),
    }
}

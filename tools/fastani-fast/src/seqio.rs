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

pub fn read_genome(path: &str) -> Result<GenomeSeqs, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open '{}': {}", path, e))?;
    let mut magic = [0u8; 2];
    let n_read = file
        .read(&mut magic)
        .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
    if n_read == 0 {
        return Err(format!("Input sequence file '{}' is empty", path));
    }
    let is_gz = n_read == 2 && magic[0] == 0x1f && magic[1] == 0x8b;

    let file = File::open(path).map_err(|e| format!("Failed to reopen '{}': {}", path, e))?;
    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::with_capacity(
            256 * 1024,
            MultiGzDecoder::new(BufReader::with_capacity(128 * 1024, file)),
        ))
    } else {
        Box::new(BufReader::with_capacity(256 * 1024, file))
    };

    let mut line = Vec::with_capacity(1024);
    let mut data = Vec::with_capacity(1024 * 1024);
    let mut contigs: Vec<(usize, usize)> = Vec::new();

    // Find first non-empty line to determine FASTA vs FASTQ
    let first_byte = loop {
        match read_line_trimmed(&mut *reader, &mut line)
            .map_err(|e| format!("Failed reading '{}': {}", path, e))?
        {
            None => return Err(format!("Input sequence file '{}' has no records", path)),
            Some(0) => continue,
            Some(_) => break line[0],
        }
    };

    match first_byte {
        b'>' => {
            let mut cur_start = data.len();
            let mut has_contig = true;
            loop {
                match read_line_trimmed(&mut *reader, &mut line)
                    .map_err(|e| format!("Failed reading FASTA '{}': {}", path, e))?
                {
                    None => {
                        if has_contig {
                            contigs.push((cur_start, data.len()));
                        }
                        break;
                    }
                    Some(0) => continue,
                    Some(_) => {
                        if line[0] == b'>' {
                            if has_contig {
                                contigs.push((cur_start, data.len()));
                            }
                            cur_start = data.len();
                            has_contig = true;
                        } else {
                            // Strip any ASCII whitespace inside sequence lines
                            if line.iter().any(|&b| b <= b' ') {
                                for &b in &line {
                                    if b > b' ' {
                                        data.push(b);
                                    }
                                }
                            } else {
                                data.extend_from_slice(&line);
                            }
                        }
                    }
                }
            }
        }
        b'@' => {
            // FASTQ: header already read in `line`
            let mut rec_idx = 0usize;
            loop {
                rec_idx += 1;
                let start = data.len();
                // Read sequence line(s) until '+'
                loop {
                    match read_line_trimmed(&mut *reader, &mut line)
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
                    match read_line_trimmed(&mut *reader, &mut line)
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
                    match read_line_trimmed(&mut *reader, &mut line)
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
        }
        other => {
            return Err(format!(
                "Malformed sequence file '{}': expected '>' (FASTA) or '@' (FASTQ), found '{}'",
                path, other as char
            ));
        }
    }

    if contigs.is_empty() {
        return Err(format!("No contigs parsed from '{}'", path));
    }

    Ok(GenomeSeqs { data, contigs })
}

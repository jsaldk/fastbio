use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Contig {
    pub id: String,
    /// Original ASCII nucleotide bytes (preserving case for --outseq)
    pub raw_seq: Vec<u8>,
    /// Encoded bytes: 0=A, 1=C, 2=G, 3=T/U, 4=degenerate/N
    pub enc_fwd: Vec<u8>,
}

pub struct FastaData {
    pub contigs: Vec<Contig>,
    pub total_nt: u64,
    /// Preserved raw input bytes when --incseq is requested
    pub raw_input: Option<Vec<u8>>,
}

const fn build_enc_lut() -> [u8; 256] {
    let mut lut = [0xFFu8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut[b'U' as usize] = 3;
    lut[b'u' as usize] = 3;
    let deg = b"NnRrYySsWwKkMmBbDdHhVvXx";
    let mut i = 0;
    while i < deg.len() {
        lut[deg[i] as usize] = 4;
        i += 1;
    }
    lut[b' ' as usize] = 0xFE;
    lut[b'\t' as usize] = 0xFE;
    lut[b'\r' as usize] = 0xFE;
    lut
}

const ENC_LUT: [u8; 256] = build_enc_lut();

/// Reverse-complement an original ASCII sequence preserving case (matching bedtools getfasta -s).
pub fn revcomp_ascii(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        let c = match b {
            b'A' => b'T',
            b'T' | b'U' => b'A',
            b'C' => b'G',
            b'G' => b'C',
            b'a' => b't',
            b't' | b'u' => b'a',
            b'c' => b'g',
            b'g' => b'c',
            b'R' => b'Y',
            b'Y' => b'R',
            b'S' => b'S',
            b'W' => b'W',
            b'K' => b'M',
            b'M' => b'K',
            b'B' => b'V',
            b'V' => b'B',
            b'D' => b'H',
            b'H' => b'D',
            b'r' => b'y',
            b'y' => b'r',
            b's' => b's',
            b'w' => b'w',
            b'k' => b'm',
            b'm' => b'k',
            b'b' => b'v',
            b'v' => b'b',
            b'd' => b'h',
            b'h' => b'd',
            other => other,
        };
        out.push(c);
    }
    out
}

pub fn load_fasta(path: Option<&Path>, keep_raw_input: bool, keep_raw_seq: bool) -> Result<FastaData, String> {
    let mut raw_input_buf: Option<Vec<u8>> = if keep_raw_input { Some(Vec::new()) } else { None };
    let init_cap = match path {
        Some(p) => File::open(p)
            .ok()
            .and_then(|f| f.metadata().ok())
            .map(|m| (m.len() as usize).min(16 * 1024 * 1024))
            .unwrap_or(1024 * 1024),
        None => 1024 * 1024,
    };

    let mut contigs: Vec<Contig> = Vec::new();
    let mut total_nt: u64 = 0;
    let mut cur_id: Option<String> = None;
    let mut cur_raw: Vec<u8> = if keep_raw_seq { Vec::with_capacity(init_cap) } else { Vec::new() };
    let mut cur_enc: Vec<u8> = Vec::with_capacity(init_cap);

    // Alphabet check counters (matching nhmmer's DNA/RNA vs protein rejection)
    let mut sample_canonical: u64 = 0;
    let mut sample_total: u64 = 0;
    let mut saw_protein_only = false;
    let mut saw_any_byte = false;
    let mut in_header = false;
    let mut hdr_buf: Vec<u8> = Vec::new();
    let mut hdr_done = false;

    let mut process_chunk = |chunk: &[u8]| -> Result<(), String> {
        if chunk.is_empty() {
            return Ok(());
        }
        saw_any_byte = true;
        if let Some(ref mut raw) = raw_input_buf {
            raw.extend_from_slice(chunk);
        }

        let mut pos = 0usize;
        let len = chunk.len();
        while pos < len {
            if in_header {
                if let Some(rel_nl) = chunk[pos..].iter().position(|&b| b == b'\n') {
                    if !hdr_done {
                        for &b in &chunk[pos..pos + rel_nl] {
                            if b == b' ' || b == b'\t' || b == b'\r' {
                                hdr_done = true;
                                break;
                            }
                            hdr_buf.push(b);
                        }
                    }
                    let id = String::from_utf8_lossy(&hdr_buf).into_owned();
                    if id.is_empty() {
                        return Err("Malformed FASTA header: empty sequence identifier".to_string());
                    }
                    cur_id = Some(id);
                    hdr_buf.clear();
                    in_header = false;
                    hdr_done = false;
                    pos += rel_nl + 1;
                } else {
                    if !hdr_done {
                        for &b in &chunk[pos..] {
                            if b == b' ' || b == b'\t' || b == b'\r' {
                                hdr_done = true;
                                break;
                            }
                            hdr_buf.push(b);
                        }
                    }
                    pos = len;
                }
                continue;
            }

            let b0 = chunk[pos];
            if b0 == b'>' {
                if let Some(id) = cur_id.take() {
                    total_nt += cur_enc.len() as u64;
                    contigs.push(Contig {
                        id,
                        raw_seq: std::mem::take(&mut cur_raw),
                        enc_fwd: std::mem::take(&mut cur_enc),
                    });
                }
                in_header = true;
                hdr_done = false;
                hdr_buf.clear();
                pos += 1;
                continue;
            }
            if b0 == b'\n' || b0 == b'\r' {
                pos += 1;
                continue;
            }

            if cur_id.is_none() {
                return Err("Failed to autodetect FASTA format: expected '>' header".to_string());
            }

            let line_end = chunk[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map(|rel| pos + rel)
                .unwrap_or(len);
            let line = &chunk[pos..line_end];
            cur_enc.reserve(line.len());
            if keep_raw_seq {
                cur_raw.reserve(line.len());
            }
            for &b in line {
                let e = ENC_LUT[b as usize];
                if e <= 4 {
                    if sample_total < 4000 {
                        sample_total += 1;
                        if e < 4 {
                            sample_canonical += 1;
                        }
                    }
                    cur_enc.push(e);
                    if keep_raw_seq {
                        cur_raw.push(b);
                    }
                } else if e == 0xFE || b == b'\r' {
                    continue;
                } else if b.is_ascii_alphabetic() {
                    saw_protein_only = true;
                    if sample_total < 4000 {
                        sample_total += 1;
                    }
                } else {
                    return Err(format!(
                        "Invalid character '{}' in target sequence",
                        b as char
                    ));
                }
            }
            pos = if line_end < len { line_end + 1 } else { len };
        }
        Ok(())
    };

    let mut read_stream = |reader: &mut dyn Read| -> Result<(), String> {
        let mut head = [0u8; 2];
        let mut n_head = 0usize;
        while n_head < 2 {
            let r = reader
                .read(&mut head[n_head..])
                .map_err(|e| format!("Failed to read target sequences: {}", e))?;
            if r == 0 {
                break;
            }
            n_head += r;
        }
        if n_head == 0 {
            return Ok(());
        }
        let is_gz = n_head == 2 && head[0] == 0x1f && head[1] == 0x8b;
        let chained = std::io::Cursor::new(head[..n_head].to_vec()).chain(reader);
        let mut buf = vec![0u8; 256 * 1024];
        if is_gz {
            let mut dec = MultiGzDecoder::new(chained);
            loop {
                let n = dec
                    .read(&mut buf)
                    .map_err(|e| format!("Failed to decompress gzip input: {}", e))?;
                if n == 0 {
                    break;
                }
                process_chunk(&buf[..n])?;
            }
        } else {
            let mut r = chained;
            loop {
                let n = r
                    .read(&mut buf)
                    .map_err(|e| format!("Failed to read target sequences: {}", e))?;
                if n == 0 {
                    break;
                }
                process_chunk(&buf[..n])?;
            }
        }
        Ok(())
    };

    match path {
        Some(p) => {
            let mut f = File::open(p)
                .map_err(|e| format!("Failed to open target sequence file {}: {}", p.display(), e))?;
            read_stream(&mut f)?;
        }
        None => {
            let stdin = io::stdin();
            let mut reader = BufReader::with_capacity(256 * 1024, stdin.lock());
            read_stream(&mut reader)?;
        }
    }

    if !saw_any_byte {
        return Err("Failed to autodetect format for empty target sequence database".to_string());
    }
    if in_header {
        let id = String::from_utf8_lossy(&hdr_buf).into_owned();
        if id.is_empty() {
            return Err("Malformed FASTA header: empty sequence identifier".to_string());
        }
        cur_id = Some(id);
    }

    if let Some(id) = cur_id.take() {
        total_nt += cur_enc.len() as u64;
        contigs.push(Contig {
            id,
            raw_seq: cur_raw,
            enc_fwd: cur_enc,
        });
    }

    if contigs.is_empty() {
        return Err("Failed to autodetect FASTA format: no sequences found".to_string());
    }
    if total_nt == 0 {
        return Err("Invalid alphabet type in target: empty sequence (expect DNA or RNA)".to_string());
    }
    if saw_protein_only && (sample_total == 0 || sample_canonical * 100 < sample_total * 75) {
        return Err("Invalid alphabet type in target: expect DNA or RNA".to_string());
    }
    if saw_protein_only {
        return Err("Invalid alphabet type in target: expect DNA or RNA".to_string());
    }

    Ok(FastaData {
        contigs,
        total_nt,
        raw_input: raw_input_buf,
    })
}

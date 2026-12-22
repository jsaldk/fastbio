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

/// Reverse-complement an encoded 0..=4 sequence.
pub fn revcomp_enc(enc: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(enc.len());
    for &b in enc.iter().rev() {
        out.push(if b < 4 { 3 - b } else { 4 });
    }
    out
}

pub fn load_fasta(path: Option<&Path>, keep_raw_input: bool, keep_raw_seq: bool) -> Result<FastaData, String> {
    let raw_bytes: Vec<u8> = match path {
        Some(p) => {
            let mut f = File::open(p)
                .map_err(|e| format!("Failed to open target sequence file {}: {}", p.display(), e))?;
            let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
            let mut buf = Vec::with_capacity(meta_len);
            f.read_to_end(&mut buf)
                .map_err(|e| format!("Failed to read target sequence file {}: {}", p.display(), e))?;
            maybe_decompress(buf)?
        }
        None => {
            let stdin = io::stdin();
            let mut reader = BufReader::new(stdin.lock());
            let mut buf = Vec::new();
            reader
                .read_to_end(&mut buf)
                .map_err(|e| format!("Failed to read target sequences from stdin: {}", e))?;
            maybe_decompress(buf)?
        }
    };

    if raw_bytes.is_empty() {
        return Err("Failed to autodetect format for empty target sequence database".to_string());
    }

    let mut contigs: Vec<Contig> = Vec::new();
    let mut total_nt: u64 = 0;
    let mut cur_id: Option<String> = None;
    let init_cap = raw_bytes.len().min(8 * 1024 * 1024);
    let mut cur_raw: Vec<u8> = if keep_raw_seq { Vec::with_capacity(init_cap) } else { Vec::new() };
    let mut cur_enc: Vec<u8> = Vec::with_capacity(init_cap);

    // Alphabet check counters (matching nhmmer's DNA/RNA vs protein rejection)
    let mut sample_canonical: u64 = 0;
    let mut sample_total: u64 = 0;
    let mut saw_protein_only = false;

    for line in raw_bytes.split(|&b| b == b'\n') {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(id) = cur_id.take() {
                total_nt += cur_enc.len() as u64;
                contigs.push(Contig {
                    id,
                    raw_seq: std::mem::take(&mut cur_raw),
                    enc_fwd: std::mem::take(&mut cur_enc),
                });
            }
            let hdr = &line[1..];
            let id_end = hdr
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .unwrap_or(hdr.len());
            let id = String::from_utf8_lossy(&hdr[..id_end]).into_owned();
            if id.is_empty() {
                return Err("Malformed FASTA header: empty sequence identifier".to_string());
            }
            cur_id = Some(id);
        } else {
            if cur_id.is_none() {
                return Err("Failed to autodetect FASTA format: expected '>' header".to_string());
            }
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
                } else if e == 0xFE {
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
        }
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
        raw_input: if keep_raw_input { Some(raw_bytes) } else { None },
    })
}

fn maybe_decompress(buf: Vec<u8>) -> Result<Vec<u8>, String> {
    if buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b {
        let mut dec = MultiGzDecoder::new(&buf[..]);
        let mut out = Vec::new();
        dec.read_to_end(&mut out)
            .map_err(|e| format!("Failed to decompress gzip input: {}", e))?;
        Ok(out)
    } else {
        Ok(buf)
    }
}

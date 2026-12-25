use std::io::{BufRead, BufReader, Read};

#[derive(Clone, Debug)]
pub struct SeqRecord {
    pub name: String,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
}

const CANON_LUT: [u8; 256] = {
    let mut t = [b'N'; 256];
    t[b'A' as usize] = b'A';
    t[b'a' as usize] = b'A';
    t[b'C' as usize] = b'C';
    t[b'c' as usize] = b'C';
    t[b'G' as usize] = b'G';
    t[b'g' as usize] = b'G';
    t[b'T' as usize] = b'T';
    t[b't' as usize] = b'T';
    t[b'U' as usize] = b'T';
    t[b'u' as usize] = b'T';
    t
};

const REVCOMP_LUT: [u8; 256] = {
    let mut t = [b'N'; 256];
    t[b'A' as usize] = b'T';
    t[b'a' as usize] = b'T';
    t[b'C' as usize] = b'G';
    t[b'c' as usize] = b'G';
    t[b'G' as usize] = b'C';
    t[b'g' as usize] = b'C';
    t[b'T' as usize] = b'A';
    t[b't' as usize] = b'A';
    t[b'U' as usize] = b'A';
    t[b'u' as usize] = b'A';
    t
};

const BASE_2BIT_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
};

#[allow(dead_code)]
#[inline(always)]
pub fn canon_base(b: u8) -> u8 {
    CANON_LUT[b as usize]
}

#[inline(always)]
pub fn revcomp_base(b: u8) -> u8 {
    REVCOMP_LUT[b as usize]
}

#[inline]
pub fn revcomp_into(seq: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(seq.len());
    for &b in seq.iter().rev() {
        out.push(REVCOMP_LUT[b as usize]);
    }
}

#[allow(dead_code)]
pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    revcomp_into(seq, &mut out);
    out
}

#[allow(dead_code)]
#[inline(always)]
pub fn base_to_2bit(b: u8) -> Option<u32> {
    let v = BASE_2BIT_LUT[b as usize];
    if v < 4 {
        Some(v as u32)
    } else {
        None
    }
}

#[inline(always)]
pub fn base_to_2bit_u8(b: u8) -> u8 {
    BASE_2BIT_LUT[b as usize]
}

fn parse_header_name(line: &str) -> String {
    let s = line.trim_end();
    let s = s.strip_prefix('>').or_else(|| s.strip_prefix('@')).unwrap_or(s);
    s.split_whitespace().next().unwrap_or("").to_string()
}

pub struct SeqReader<R: Read> {
    reader: BufReader<R>,
    line: String,
    eof: bool,
    pending_header: Option<String>,
}

impl<R: Read> SeqReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            reader: BufReader::with_capacity(1 << 20, inner),
            line: String::with_capacity(256),
            eof: false,
            pending_header: None,
        }
    }

    pub fn next_record(&mut self) -> std::io::Result<Option<SeqRecord>> {
        if self.eof && self.pending_header.is_none() {
            return Ok(None);
        }

        let (is_fastq, name) = if let Some(h) = self.pending_header.take() {
            (h.starts_with('@'), parse_header_name(&h))
        } else {
            loop {
                self.line.clear();
                let n = self.reader.read_line(&mut self.line)?;
                if n == 0 {
                    self.eof = true;
                    return Ok(None);
                }
                let trimmed = self.line.trim();
                if !trimmed.is_empty() {
                    break (trimmed.starts_with('@'), parse_header_name(trimmed));
                }
            }
        };

        if is_fastq {
            self.line.clear();
            let n = self.reader.read_line(&mut self.line)?;
            if n == 0 {
                self.eof = true;
                return Ok(None);
            }
            let seq_bytes = self.line.trim_end().as_bytes();
            let mut seq = Vec::with_capacity(seq_bytes.len());
            for &b in seq_bytes {
                seq.push(CANON_LUT[b as usize]);
            }
            self.line.clear();
            let _ = self.reader.read_line(&mut self.line)?; // '+'
            self.line.clear();
            let nq = self.reader.read_line(&mut self.line)?;
            let qual = if nq > 0 {
                self.line.trim_end().as_bytes().to_vec()
            } else {
                vec![b'I'; seq.len()]
            };
            return Ok(Some(SeqRecord { name, seq, qual }));
        }

        // FASTA
        let mut seq = Vec::with_capacity(512);
        loop {
            self.line.clear();
            let n = self.reader.read_line(&mut self.line)?;
            if n == 0 {
                self.eof = true;
                break;
            }
            if self.line.starts_with('>') || self.line.starts_with('@') {
                self.pending_header = Some(std::mem::take(&mut self.line));
                self.line.reserve(256);
                break;
            }
            for b in self.line.trim_end().bytes() {
                if !b.is_ascii_whitespace() {
                    seq.push(CANON_LUT[b as usize]);
                }
            }
        }
        Ok(Some(SeqRecord {
            name,
            seq,
            qual: Vec::new(),
        }))
    }

    pub fn read_chunk(&mut self, max_records: usize) -> std::io::Result<Vec<SeqRecord>> {
        let mut out = Vec::with_capacity(max_records);
        for _ in 0..max_records {
            match self.next_record()? {
                Some(r) => out.push(r),
                None => break,
            }
        }
        Ok(out)
    }
}

use std::io::{BufRead, BufReader, Read};

#[derive(Clone, Debug)]
pub struct SeqRecord {
    pub name: String,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
}

#[inline]
pub fn canon_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => b'A',
        b'C' | b'c' => b'C',
        b'G' | b'g' => b'G',
        b'T' | b't' | b'U' | b'u' => b'T',
        _ => b'N',
    }
}

#[inline]
pub fn revcomp_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => b'T',
        b'C' | b'c' => b'G',
        b'G' | b'g' => b'C',
        b'T' | b't' | b'U' | b'u' => b'A',
        _ => b'N',
    }
}

pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(revcomp_base(b));
    }
    out
}

pub fn rev_qual(qual: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(qual.len());
    out.extend(qual.iter().rev().copied());
    out
}

pub fn base_to_2bit(b: u8) -> Option<u32> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' | b'U' | b'u' => Some(3),
        _ => None,
    }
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

        let header = if let Some(h) = self.pending_header.take() {
            h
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
                    break self.line.clone();
                }
            }
        };

        if header.starts_with('@') {
            let name = parse_header_name(&header);
            self.line.clear();
            let n = self.reader.read_line(&mut self.line)?;
            if n == 0 {
                self.eof = true;
                return Ok(None);
            }
            let seq: Vec<u8> = self
                .line
                .trim_end()
                .bytes()
                .map(canon_base)
                .collect();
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
        let name = parse_header_name(&header);
        let mut seq = Vec::with_capacity(512);
        loop {
            self.line.clear();
            let n = self.reader.read_line(&mut self.line)?;
            if n == 0 {
                self.eof = true;
                break;
            }
            if self.line.starts_with('>') || self.line.starts_with('@') {
                self.pending_header = Some(self.line.clone());
                break;
            }
            for b in self.line.trim_end().bytes() {
                if !b.is_ascii_whitespace() {
                    seq.push(canon_base(b));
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

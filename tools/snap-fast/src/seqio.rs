use crate::gzip;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::Path;

pub const BASE_TO_CODE: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0; t[b'a' as usize] = 0;
    t[b'C' as usize] = 1; t[b'c' as usize] = 1;
    t[b'G' as usize] = 2; t[b'g' as usize] = 2;
    t[b'T' as usize] = 3; t[b't' as usize] = 3;
    t
};

pub const COMP_ASCII: [u8; 256] = {
    let mut t = [b'N'; 256];
    t[b'A' as usize] = b'T'; t[b'a' as usize] = b'T';
    t[b'C' as usize] = b'G'; t[b'c' as usize] = b'G';
    t[b'G' as usize] = b'C'; t[b'g' as usize] = b'C';
    t[b'T' as usize] = b'A'; t[b't' as usize] = b'A';
    t
};

#[inline(always)]
pub fn base_to_code(b: u8) -> u8 {
    BASE_TO_CODE[b as usize]
}

#[inline]
pub fn revcomp_code(c: u8) -> u8 {
    if c < 4 { 3 - c } else { 4 }
}

pub fn revcomp_seq_ascii(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' => b'A',
            _ => b'N',
        });
    }
    out
}

pub struct ReadRecord {
    pub name: String,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
    pub encoded: Vec<u8>,
    pub encoded_rc: Vec<u8>,
}

pub struct SeqReader {
    inner: Box<dyn BufRead>,
    peek_line: Option<String>,
}

impl SeqReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 2];
        let n = f.read(&mut magic)?;
        let is_gz = (n == 2 && gzip::is_gzip_magic(&magic))
            || path.extension().and_then(|e| e.to_str()) == Some("gz");
        let f2 = File::open(path)?;
        let inner: Box<dyn BufRead> = if is_gz {
            let raw = gzip::decompress_gzip_reader(BufReader::with_capacity(1 << 20, f2))?;
            Box::new(Cursor::new(raw))
        } else {
            Box::new(BufReader::with_capacity(1 << 20, f2))
        };
        Ok(Self { inner, peek_line: None })
    }

    fn read_line_into(&mut self, dst: &mut String) -> io::Result<bool> {
        dst.clear();
        if let Some(l) = self.peek_line.take() {
            dst.push_str(&l);
            return Ok(true);
        }
        let n = self.inner.read_line(dst)?;
        if n == 0 {
            return Ok(false);
        }
        while dst.ends_with('\n') || dst.ends_with('\r') {
            dst.pop();
        }
        Ok(true)
    }

    pub fn next_batch(&mut self, max_reads: usize) -> io::Result<Vec<ReadRecord>> {
        let mut out = Vec::with_capacity(max_reads.min(4096));
        while out.len() < max_reads {
            match self.next_record()? {
                Some(rec) => out.push(rec),
                None => break,
            }
        }
        Ok(out)
    }

    pub fn next_record(&mut self) -> io::Result<Option<ReadRecord>> {
        let mut header = String::new();
        loop {
            if !self.read_line_into(&mut header)? {
                return Ok(None);
            }
            if !header.is_empty() {
                break;
            }
        }

        let first = header.as_bytes()[0];
        if first == b'@' {
            let raw_name = header[1..].split_whitespace().next().unwrap_or("");
            let name = raw_name.strip_suffix("/1").or_else(|| raw_name.strip_suffix("/2")).unwrap_or(raw_name).to_string();
            let mut seq_line = String::new();
            if !self.read_line_into(&mut seq_line)? {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "FASTQ missing sequence line"));
            }
            let mut plus = String::new();
            if !self.read_line_into(&mut plus)? {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "FASTQ missing + line"));
            }
            let mut qual_line = String::new();
            if !self.read_line_into(&mut qual_line)? {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "FASTQ missing quality line"));
            }
            let seq = seq_line.into_bytes();
            let mut qual = qual_line.into_bytes();
            if qual.len() != seq.len() {
                qual.resize(seq.len(), b'I');
            }
            let n = seq.len();
            let mut encoded = Vec::with_capacity(n);
            let mut encoded_rc = vec![0u8; n];
            for (i, &b) in seq.iter().enumerate() {
                let c = base_to_code(b);
                encoded.push(c);
                encoded_rc[n - 1 - i] = revcomp_code(c);
            }
            Ok(Some(ReadRecord { name, seq, qual, encoded, encoded_rc }))
        } else if first == b'>' {
            let raw_name = header[1..].split_whitespace().next().unwrap_or("");
            let name = raw_name.strip_suffix("/1").or_else(|| raw_name.strip_suffix("/2")).unwrap_or(raw_name).to_string();
            let mut seq = Vec::new();
            let mut line = String::new();
            while self.read_line_into(&mut line)? {
                if line.starts_with('>') || line.starts_with('@') {
                    self.peek_line = Some(line);
                    break;
                }
                seq.extend_from_slice(line.as_bytes());
            }
            let n = seq.len();
            let qual = vec![b'I'; n];
            let mut encoded = Vec::with_capacity(n);
            let mut encoded_rc = vec![0u8; n];
            for (i, &b) in seq.iter().enumerate() {
                let c = base_to_code(b);
                encoded.push(c);
                encoded_rc[n - 1 - i] = revcomp_code(c);
            }
            Ok(Some(ReadRecord { name, seq, qual, encoded, encoded_rc }))
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected sequence header starting with '{}'", first as char),
            ))
        }
    }
}

pub fn read_fasta_chroms(
    path: &Path,
    term_chars: &str,
    break_on_space: bool,
) -> io::Result<Vec<(String, Vec<u8>)>> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    let is_gz = (n == 2 && gzip::is_gzip_magic(&magic))
        || path.extension().and_then(|e| e.to_str()) == Some("gz");
    let f2 = File::open(path)?;
    let mut reader: Box<dyn BufRead> = if is_gz {
        let raw = gzip::decompress_gzip_reader(BufReader::with_capacity(1 << 20, f2))?;
        Box::new(Cursor::new(raw))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, f2))
    };

    let mut chroms: Vec<(String, Vec<u8>)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut line = String::with_capacity(256);

    loop {
        line.clear();
        let bytes = reader.read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\n', '\r'][..]);
        if let Some(rest) = trimmed.strip_prefix('>') {
            if let Some(name) = cur_name.take() {
                chroms.push((name, std::mem::take(&mut cur_seq)));
            }
            let mut end = rest.len();
            for (idx, ch) in rest.char_indices() {
                if (break_on_space && ch.is_whitespace()) || term_chars.contains(ch) {
                    end = idx;
                    break;
                }
            }
            cur_name = Some(rest[..end].to_string());
        } else if !trimmed.is_empty() {
            for &b in trimmed.as_bytes() {
                cur_seq.push(base_to_code(b));
            }
        }
    }
    if let Some(name) = cur_name.take() {
        chroms.push((name, cur_seq));
    }
    Ok(chroms)
}

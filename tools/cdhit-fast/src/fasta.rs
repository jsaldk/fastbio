//! FASTA/FASTQ reader replicating `SequenceDB::Read` of CD-HIT 4.8.1 byte for byte:
//! identifier truncation (-d), validation (`Sequence::Format`), the `-l` length filter,
//! and the raw record byte range used when writing representatives.

use crate::gz;

pub struct Record {
    /// identifier as CD-HIT stores it (including the leading '>' or '@')
    pub ident: (u32, u32), // range into Db::text
    /// raw record byte range in the (decompressed) input
    pub raw: (u64, u64),
    /// encoded residues range into Db::seq
    pub seq: (u64, u32),
}

pub struct Db {
    pub input: Vec<u8>,
    pub text: Vec<u8>,
    pub seq: Vec<u8>,
    pub recs: Vec<Record>,
    pub warnings: Vec<String>,
}

impl Db {
    pub fn ident(&self, i: usize) -> &[u8] {
        let (a, b) = self.recs[i].ident;
        &self.text[a as usize..b as usize]
    }
    pub fn seq(&self, i: usize) -> &[u8] {
        let (a, l) = self.recs[i].seq;
        &self.seq[a as usize..a as usize + l as usize]
    }
    pub fn len(&self, i: usize) -> usize {
        self.recs[i].seq.1 as usize
    }
    pub fn raw(&self, i: usize) -> &[u8] {
        let (a, l) = self.recs[i].raw;
        &self.input[a as usize..(a + l) as usize]
    }
}

#[inline]
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

pub fn read_file(path: &str) -> Result<Vec<u8>, String> {
    let data = std::fs::read(path).map_err(|_| "Failed to open the database file".to_string())?;
    if path.ends_with(".gz") {
        gz::gunzip(&data).map_err(|e| format!("failed to decompress {}: {}", path, e))
    } else {
        Ok(data)
    }
}

/// Parse `input` like CD-HIT. `map` converts uppercase letters A..Z (index ch-'A') to codes.
pub fn parse(input: Vec<u8>, des_len: i32, min_length: i32, map: &[u8; 26], file: &str) -> Result<Db, String> {
    let mut db = Db { input: Vec::new(), text: Vec::new(), seq: Vec::new(), recs: Vec::new(), warnings: Vec::new() };
    let buf = &input[..];
    let n = buf.len();
    let mut pos = 0usize;

    // current record state
    let mut have_ident = false;
    let mut ident: Vec<u8> = Vec::new();
    let mut des_begin = 0u64;
    let mut tot_length = 0u64;
    let mut raw_seq: Vec<u8> = Vec::new();

    let finalize = |db: &mut Db, have_ident: bool, ident: &[u8], raw_seq: &mut Vec<u8>, des_begin: u64, tot_length: u64| {
        if raw_seq.is_empty() {
            return;
        }
        // Sequence::Format
        let mut size = raw_seq.len();
        while size > 0 && c_isspace(raw_seq[size - 1]) {
            size -= 1;
        }
        if size > 0 && raw_seq[size - 1] == b'*' {
            size -= 1;
        }
        let bad = raw_seq[..size].iter().filter(|&&c| !(c.is_ascii_alphabetic() || c_isspace(c))).count();
        if !have_ident || bad > 0 {
            let mut w = format!("Warning: from file \"{}\",\nDiscarding invalid sequence or sequence without identifier and description!\n\n", file);
            if have_ident {
                w.push_str(&String::from_utf8_lossy(ident));
                w.push('\n');
            }
            w.push_str(&String::from_utf8_lossy(&raw_seq[..size]));
            w.push('\n');
            db.warnings.push(w);
            raw_seq.clear();
            return;
        }
        let start = db.seq.len();
        for &c in &raw_seq[..size] {
            if c.is_ascii_alphabetic() {
                db.seq.push(map[(c.to_ascii_uppercase() - b'A') as usize]);
            }
        }
        let len = db.seq.len() - start;
        if len as i64 > min_length as i64 {
            let ia = db.text.len() as u32;
            db.text.extend_from_slice(ident);
            let ib = db.text.len() as u32;
            db.recs.push(Record { ident: (ia, ib), raw: (des_begin, tot_length), seq: (start as u64, len as u32) });
        } else {
            db.seq.truncate(start);
        }
        raw_seq.clear();
    };

    while pos < n {
        let end = match memchr(b'\n', &buf[pos..]) {
            Some(k) => pos + k + 1,
            None => n,
        };
        let line = &buf[pos..end];
        let c0 = line[0];
        if c0 == b'+' {
            tot_length += line.len() as u64;
            // quality line
            if end >= n {
                return Err("can not read quality score after".into());
            }
            let qend = match memchr(b'\n', &buf[end..]) {
                Some(k) => end + k + 1,
                None => n,
            };
            tot_length += (qend - end) as u64;
            pos = qend;
            continue;
        } else if c0 == b'>' || c0 == b'@' {
            finalize(&mut db, have_ident, &ident, &mut raw_seq, des_begin, tot_length);
            tot_length = line.len() as u64;
            des_begin = pos as u64;
            // identifier extraction
            let mut dsize = line.len();
            let mut i = 0usize;
            if line[i] == b'>' || line[i] == b'@' || line[i] == b'+' {
                i += 1;
            }
            if i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
                i += 1;
            }
            if des_len > 0 && (des_len as usize) < dsize {
                dsize = des_len as usize;
            }
            while i < dsize && !c_isspace(line[i]) {
                i += 1;
            }
            ident.clear();
            ident.extend_from_slice(&line[..i.min(line.len())]);
            have_ident = true;
        } else {
            tot_length += line.len() as u64;
            raw_seq.extend_from_slice(line);
        }
        pos = end;
    }
    finalize(&mut db, have_ident, &ident, &mut raw_seq, des_begin, tot_length);
    db.input = input;
    Ok(db)
}

#[inline]
pub fn memchr(c: u8, s: &[u8]) -> Option<usize> {
    s.iter().position(|&b| b == c)
}

/// CD-HIT protein alphabet: letters to 0..20 (X/J/O/U -> 20, B -> N, Z -> E).
pub const AA2IDX: [u8; 26] = [0, 2, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14, 5, 1, 15, 16, 20, 19, 17, 20, 18, 6];
/// CD-HIT nucleotide alphabet: A C G T/U -> 0..3, all else 4.
pub const NA2IDX: [u8; 26] = [0, 4, 1, 4, 4, 4, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4];

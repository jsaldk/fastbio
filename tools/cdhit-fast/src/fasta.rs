//! FASTA/FASTQ reader replicating `SequenceDB::Read` of CD-HIT 4.8.1 byte for byte:
//! identifier truncation (-d), validation (`Sequence::Format`), the `-l` length filter,
//! and the raw record byte range used when writing representatives.
//!
//! Streaming plain-file parser uses PR #95 AVX2 line-bitmap (`cdf_lf_bitmap`) over 1 MiB
//! chunks + single-pass 256-entry LUT validation/encoding (zero per-line Vec copies).

use crate::gz;
use std::fs::File;
use std::io::{Cursor, Read};

extern "C" {
    fn cdf_lf_bitmap(level: i32, input: *const u8, n: usize, output: *mut u8);
}

pub struct Record {
    /// raw record byte offset in the (decompressed) input
    pub raw_off: u64,
    /// encoded residues byte offset in Db::seq
    pub seq_off: u64,
    /// raw record byte length
    pub raw_len: u32,
    /// encoded sequence length
    pub seq_len: u32,
    /// identifier range (start, end) into Db::text (including leading '>' or '@')
    pub ident: (u32, u32),
}

pub struct Db {
    /// Kept in RAM only for `.gz` or non-regular inputs; plain files stream on demand.
    pub input: Option<Vec<u8>>,
    pub source_path: Option<String>,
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
        let r = &self.recs[i];
        &self.seq[r.seq_off as usize..r.seq_off as usize + r.seq_len as usize]
    }
    pub fn len(&self, i: usize) -> usize {
        self.recs[i].seq_len as usize
    }
}

#[inline(always)]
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

/// Stream regular plain FASTA/FASTQ files without retaining the raw input buffer in RAM;
/// `.gz` and non-regular files fall back to in-memory decompression.
pub fn read_and_parse(path: &str, des_len: i32, min_length: i32, map: &[u8; 26]) -> Result<Db, String> {
    if !path.ends_with(".gz") {
        let f = File::open(path).map_err(|_| "Failed to open the database file".to_string())?;
        if let Ok(meta) = f.metadata() {
            if meta.is_file() {
                let mut db = parse_reader(f, meta.len() as usize, des_len, min_length, map, path)?;
                db.source_path = Some(path.to_string());
                db.seq.shrink_to_fit();
                db.text.shrink_to_fit();
                db.recs.shrink_to_fit();
                return Ok(db);
            }
        }
    }
    let data = read_file(path)?;
    parse(data, des_len, min_length, map, path)
}

/// Parse `input` like CD-HIT. `map` converts uppercase letters A..Z (index ch-'A') to codes.
pub fn parse(input: Vec<u8>, des_len: i32, min_length: i32, map: &[u8; 26], file: &str) -> Result<Db, String> {
    let mut db = parse_reader(Cursor::new(&input[..]), input.len(), des_len, min_length, map, file)?;
    db.input = Some(input);
    db.seq.shrink_to_fit();
    db.text.shrink_to_fit();
    db.recs.shrink_to_fit();
    Ok(db)
}

const CODE_SPACE: u8 = 254;
const CODE_BAD: u8 = 255;

fn build_lut(map: &[u8; 26]) -> [u8; 256] {
    let mut lut = [CODE_BAD; 256];
    for i in 0..26u8 {
        let code = map[i as usize];
        lut[(b'A' + i) as usize] = code;
        lut[(b'a' + i) as usize] = code;
    }
    for &sp in &[b' ', b'\t', b'\n', 0x0b, 0x0c, b'\r'] {
        lut[sp as usize] = CODE_SPACE;
    }
    lut
}

fn parse_reader<R: Read>(mut reader: R, size_hint: usize, des_len: i32, min_length: i32, map: &[u8; 26], file: &str) -> Result<Db, String> {
    let lut = build_lut(map);
    let level = crate::simd::c_level();
    let mut db = Db {
        input: None,
        source_path: None,
        text: Vec::with_capacity((size_hint / 16).min(16 << 20)),
        seq: Vec::with_capacity(size_hint),
        recs: Vec::with_capacity((size_hint / 400).min(1 << 20)),
        warnings: Vec::new(),
    };

    // current record state
    let mut have_ident = false;
    let mut ident: Vec<u8> = Vec::with_capacity(256);
    let mut des_begin = 0u64;
    let mut tot_length = 0u64;
    let mut raw_seq: Vec<u8> = Vec::with_capacity(4096);
    let mut expect_qual = false;

    let finalize = |db: &mut Db, have_ident: bool, ident: &[u8], raw_seq: &mut Vec<u8>, des_begin: u64, tot_length: u64| {
        if raw_seq.is_empty() {
            return;
        }
        let mut size = raw_seq.len();
        while size > 0 && lut[raw_seq[size - 1] as usize] == CODE_SPACE {
            size -= 1;
        }
        if size > 0 && raw_seq[size - 1] == b'*' {
            size -= 1;
        }
        let start = db.seq.len();
        let mut ok = have_ident;
        if ok {
            db.seq.reserve(size);
            let mut out_len = start;
            let dst = db.seq.as_mut_ptr();
            for &c in &raw_seq[..size] {
                let code = unsafe { *lut.get_unchecked(c as usize) };
                if code < CODE_SPACE {
                    unsafe { *dst.add(out_len) = code };
                    out_len += 1;
                } else if code == CODE_BAD {
                    ok = false;
                    break;
                }
            }
            if ok {
                unsafe { db.seq.set_len(out_len) };
            }
        }
        if !ok {
            db.seq.truncate(start);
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
        let len = db.seq.len() - start;
        if len as i64 > min_length as i64 {
            let ia = db.text.len() as u32;
            db.text.extend_from_slice(ident);
            let ib = db.text.len() as u32;
            db.recs.push(Record {
                raw_off: des_begin,
                seq_off: start as u64,
                raw_len: tot_length as u32,
                seq_len: len as u32,
                ident: (ia, ib),
            });
        } else {
            db.seq.truncate(start);
        }
        raw_seq.clear();
    };

    const CHUNK: usize = 1 << 20;
    let mut buf = vec![0u8; CHUNK + 4096];
    let mut bitmap = vec![0u8; (CHUNK + 4096).div_ceil(8) + 8];
    let mut carry = 0usize;
    let mut pos: u64 = 0;

    let process_line = |line: &[u8], line_start: u64, db: &mut Db, have_ident: &mut bool, ident: &mut Vec<u8>, des_begin: &mut u64, tot_length: &mut u64, raw_seq: &mut Vec<u8>, expect_qual: &mut bool| {
        let nread = line.len() as u64;
        if *expect_qual {
            *expect_qual = false;
            *tot_length += nread;
            return;
        }
        let c0 = line[0];
        if c0 == b'+' {
            *tot_length += nread;
            *expect_qual = true;
            return;
        }
        if c0 == b'>' || c0 == b'@' {
            finalize(db, *have_ident, ident, raw_seq, *des_begin, *tot_length);
            *tot_length = nread;
            *des_begin = line_start;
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
            *have_ident = true;
        } else {
            *tot_length += nread;
            raw_seq.extend_from_slice(line);
        }
    };

    loop {
        if carry == buf.len() {
            let new_len = buf.len() * 2;
            buf.resize(new_len, 0);
            bitmap.resize(new_len.div_ceil(8) + 8, 0);
        }
        let n = reader.read(&mut buf[carry..]).map_err(|_| "Failed to open the database file".to_string())?;
        let filled = carry + n;
        if filled == 0 {
            break;
        }
        let bm_bytes = filled.div_ceil(8);
        unsafe { cdf_lf_bitmap(level, buf.as_ptr(), filled, bitmap.as_mut_ptr()) };

        let mut line_off = 0usize;
        let full_u64 = bm_bytes / 8;
        for wi in 0..full_u64 {
            let mut word = u64::from_le_bytes(bitmap[wi * 8..wi * 8 + 8].try_into().unwrap());
            let base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let lf_pos = base + tz;
                let end = lf_pos + 1;
                let line = &buf[line_off..end];
                let line_start = pos;
                pos += line.len() as u64;
                process_line(line, line_start, &mut db, &mut have_ident, &mut ident, &mut des_begin, &mut tot_length, &mut raw_seq, &mut expect_qual);
                line_off = end;
                word &= word - 1;
            }
        }
        for (bi, &bval) in bitmap.iter().enumerate().take(bm_bytes).skip(full_u64 * 8) {
            let mut byte = bval;
            let base = bi * 8;
            while byte != 0 {
                let tz = byte.trailing_zeros() as usize;
                let lf_pos = base + tz;
                if lf_pos < filled {
                    let end = lf_pos + 1;
                    let line = &buf[line_off..end];
                    let line_start = pos;
                    pos += line.len() as u64;
                    process_line(line, line_start, &mut db, &mut have_ident, &mut ident, &mut des_begin, &mut tot_length, &mut raw_seq, &mut expect_qual);
                    line_off = end;
                }
                byte &= byte - 1;
            }
        }

        if n == 0 {
            if line_off < filled {
                let line = &buf[line_off..filled];
                process_line(line, pos, &mut db, &mut have_ident, &mut ident, &mut des_begin, &mut tot_length, &mut raw_seq, &mut expect_qual);
            }
            break;
        }
        carry = filled - line_off;
        if carry > 0 {
            buf.copy_within(line_off..filled, 0);
        }
    }
    if expect_qual {
        return Err("can not read quality score after".into());
    }
    finalize(&mut db, have_ident, &ident, &mut raw_seq, des_begin, tot_length);
    Ok(db)
}

/// CD-HIT protein alphabet: letters to 0..20 (X/J/O/U -> 20, B -> N, Z -> E).
pub const AA2IDX: [u8; 26] = [0, 2, 4, 3, 6, 13, 7, 8, 9, 20, 11, 10, 12, 2, 20, 14, 5, 1, 15, 16, 20, 19, 17, 20, 18, 6];
/// CD-HIT nucleotide alphabet: A C G T/U -> 0..3, all else 4.
pub const NA2IDX: [u8; 26] = [0, 4, 1, 4, 4, 4, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 4, 4, 4, 4, 4];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_parse_matches_in_memory_parse() {
        let content = b">s1 desc one\nACDEFGHIKLMNPQRSTVWY\nACDEFGHIKLM*\n>s2 short\nACDE\n>s3\nMNPQRSTVWYACDEFGHIKL";
        let mem = parse(content.to_vec(), 0, 10, &AA2IDX, "mem.fa").unwrap();
        let st = parse_reader(Cursor::new(&content[..]), content.len(), 0, 10, &AA2IDX, "mem.fa").unwrap();
        assert!(st.input.is_none());
        assert_eq!(mem.recs.len(), st.recs.len());
        assert_eq!(mem.seq, st.seq);
        assert_eq!(mem.text, st.text);
        for i in 0..mem.recs.len() {
            assert_eq!(mem.recs[i].ident, st.recs[i].ident);
            assert_eq!((mem.recs[i].raw_off, mem.recs[i].raw_len), (st.recs[i].raw_off, st.recs[i].raw_len));
            assert_eq!((mem.recs[i].seq_off, mem.recs[i].seq_len), (st.recs[i].seq_off, st.recs[i].seq_len));
        }
    }
}

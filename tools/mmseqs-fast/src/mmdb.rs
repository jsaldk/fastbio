//! Reader/writer for the MMseqs2 database format (`<db>`, `<db>.index`, `<db>.dbtype`,
//! `<db>_h*`, `<db>.lookup`, `<db>.source`), so `createdb`/`search`/`convertalis` interoperate
//! with upstream MMseqs2 tools.

use crate::matrix::SubMatrix;
use crate::seqdb::SeqDb;
use std::fs::File;
use std::io::{BufWriter, Read, Write};

pub const DBTYPE_AMINO_ACIDS: u32 = 0;
pub const DBTYPE_NUCLEOTIDES: u32 = 1;
pub const DBTYPE_ALIGNMENT_RES: u32 = 5;
pub const DBTYPE_CLUSTER_RES: u32 = 6;
pub const DBTYPE_PREFILTER_RES: u32 = 7;
pub const DBTYPE_INDEX_DB: u32 = 9;
pub const DBTYPE_GENERIC_DB: u32 = 12;
const DBTYPE_MASK: u32 = 0x0000_FFFF;
const COMPRESSED_BIT: u32 = 1 << 31;

pub fn is_db(path: &str) -> bool {
    std::path::Path::new(&format!("{path}.dbtype")).exists()
}

pub fn read_dbtype(path: &str) -> Result<u32, String> {
    let mut b = [0u8; 4];
    File::open(format!("{path}.dbtype"))
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(|e| format!("cannot read {path}.dbtype: {e}"))?;
    let raw = u32::from_le_bytes(b);
    if raw & COMPRESSED_BIT != 0 {
        return Err(format!("{path}: compressed MMseqs2 databases are not supported (recreate with --compressed 0)"));
    }
    Ok(raw & DBTYPE_MASK)
}

pub fn write_dbtype(path: &str, dbtype: u32) -> Result<(), String> {
    std::fs::write(format!("{path}.dbtype"), dbtype.to_le_bytes()).map_err(|e| format!("cannot write {path}.dbtype: {e}"))
}

/// Raw DB: concatenated data plus index entries (key, offset, length incl. trailing '\0').
pub struct RawDb {
    pub data: Vec<u8>,
    pub index: Vec<(u32, usize, usize)>,
}

impl RawDb {
    /// Entry payload without the trailing '\0'.
    pub fn entry(&self, i: usize) -> &[u8] {
        let (_, o, l) = self.index[i];
        let mut e = &self.data[o..o + l];
        if let Some((&0, rest)) = e.split_last() {
            e = rest;
        }
        e
    }
}

fn read_data_files(path: &str) -> Result<Vec<u8>, String> {
    if std::path::Path::new(path).is_file() {
        return std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"));
    }
    let mut out = Vec::new();
    let mut i = 0;
    while let Ok(mut f) = File::open(format!("{path}.{i}")) {
        f.read_to_end(&mut out).map_err(|e| format!("cannot read {path}.{i}: {e}"))?;
        i += 1;
    }
    if i == 0 {
        return Err(format!("database data file {path} not found"));
    }
    Ok(out)
}

pub fn read_raw(path: &str) -> Result<RawDb, String> {
    let data = read_data_files(path)?;
    let idx = std::fs::read_to_string(format!("{path}.index")).map_err(|e| format!("cannot read {path}.index: {e}"))?;
    let mut index = Vec::new();
    for (ln, line) in idx.lines().enumerate() {
        let mut it = line.split('\t');
        let parse = |s: Option<&str>| -> Result<usize, String> {
            s.and_then(|v| v.trim().parse().ok()).ok_or_else(|| format!("{path}.index line {}: malformed", ln + 1))
        };
        let key = parse(it.next())? as u32;
        let off = parse(it.next())?;
        let len = parse(it.next())?;
        if off + len > data.len() {
            return Err(format!("{path}.index line {}: entry exceeds data size", ln + 1));
        }
        index.push((key, off, len));
    }
    index.sort_by_key(|e| e.0);
    Ok(RawDb { data, index })
}

/// Read an amino-acid sequence DB created by MMseqs2 `createdb` (or ours). Entries ordered by key.
pub fn read_seq_db(path: &str, m: &SubMatrix) -> Result<(SeqDb, Vec<u32>), String> {
    let t = read_dbtype(path)?;
    if t != DBTYPE_AMINO_ACIDS {
        return Err(format!("{path}: only amino-acid sequence databases are supported (dbtype {t})"));
    }
    let seqs = read_raw(path)?;
    let hdrs = read_raw(&format!("{path}_h"))?;
    if hdrs.index.len() != seqs.index.len() {
        return Err(format!("{path}: header and sequence DB sizes differ"));
    }
    let mut db = SeqDb::empty();
    let mut keys = Vec::with_capacity(seqs.index.len());
    let mut raw_tmp = Vec::new();
    for i in 0..seqs.index.len() {
        let key = seqs.index[i].0;
        if hdrs.index[i].0 != key {
            return Err(format!("{path}: header DB key mismatch at entry {i}"));
        }
        let s = seqs.entry(i);
        raw_tmp.clear();
        raw_tmp.extend(s.iter().copied().filter(|&c| c > b' '));
        let h = String::from_utf8_lossy(hdrs.entry(i));
        db.push_entry(h.trim_end_matches('\n'), &raw_tmp, m);
        keys.push(key);
    }
    Ok((db, keys))
}

/// Read FASTA (plain or gzip) or an MMseqs2 sequence DB, whichever `path` is.
pub fn read_any(path: &str, m: &SubMatrix) -> Result<SeqDb, String> {
    read_any_threads(path, m, crate::util::effective_threads(8))
}

pub fn read_any_threads(path: &str, m: &SubMatrix, threads: usize) -> Result<SeqDb, String> {
    if is_db(path) {
        Ok(read_seq_db(path, m)?.0)
    } else {
        SeqDb::read_fasta_threads(path, m, threads)
    }
}

pub struct DbWriter {
    path: String,
    data: BufWriter<File>,
    index: Vec<(u32, usize, usize)>,
    off: usize,
    dbtype: u32,
}

impl DbWriter {
    pub fn create(path: &str, dbtype: u32) -> Result<DbWriter, String> {
        let f = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
        Ok(DbWriter { path: path.to_string(), data: BufWriter::with_capacity(1 << 20, f), index: Vec::new(), off: 0, dbtype })
    }
    /// Write one entry; a terminating '\0' is appended.
    pub fn write(&mut self, key: u32, payload: &[u8]) -> Result<(), String> {
        self.write_terminated(key, payload, &[0])
    }
    fn write_terminated(&mut self, key: u32, payload: &[u8], suffix: &[u8]) -> Result<(), String> {
        self.data.write_all(payload).and_then(|_| self.data.write_all(suffix)).map_err(|e| format!("write {}: {e}", self.path))?;
        let len = payload.len() + suffix.len();
        self.index.push((key, self.off, len));
        self.off += len;
        Ok(())
    }
    pub fn close(mut self) -> Result<(), String> {
        self.data.flush().map_err(|e| format!("write {}: {e}", self.path))?;
        self.index.sort_by_key(|e| e.0);
        let mut s = String::with_capacity(self.index.len() * 24);
        use std::fmt::Write as _;
        for (k, o, l) in &self.index {
            let _ = writeln!(s, "{k}\t{o}\t{l}");
        }
        std::fs::write(format!("{}.index", self.path), s).map_err(|e| format!("write {}.index: {e}", self.path))?;
        write_dbtype(&self.path, self.dbtype)
    }
}

/// `createdb`: write sequence DB + header DB + lookup + source for one or more FASTA inputs.
pub fn write_seq_db(path: &str, db: &SeqDb, file_of_entry: &[u32], sources: &[String]) -> Result<(), String> {
    let mut w = DbWriter::create(path, DBTYPE_AMINO_ACIDS)?;
    let mut hw = DbWriter::create(&format!("{path}_h"), DBTYPE_GENERIC_DB)?;
    let mut buf = Vec::new();
    let mut lookup = String::new();
    use std::fmt::Write as _;
    let borrow = std::env::var("FASTBIO_CREATEDB_BORROW").as_deref() == Ok("1");
    for i in 0..db.n() {
        if borrow {
            w.write_terminated(i as u32, db.raw_seq(i), b"\n\0")?;
            hw.write_terminated(i as u32, db.header_bytes(i), b"\n\0")?;
        } else {
            buf.clear();
            buf.extend_from_slice(db.raw_seq(i));
            buf.push(b'\n');
            w.write(i as u32, &buf)?;
            buf.clear();
            buf.extend_from_slice(db.header_bytes(i));
            buf.push(b'\n');
            hw.write(i as u32, &buf)?;
        }
        let _ = writeln!(lookup, "{}\t{}\t{}", i, db.id(i), file_of_entry[i]);
    }
    w.close()?;
    hw.close()?;
    std::fs::write(format!("{path}.lookup"), lookup).map_err(|e| format!("write {path}.lookup: {e}"))?;
    let mut src = String::new();
    for (i, s) in sources.iter().enumerate() {
        let base = std::path::Path::new(s).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| s.clone());
        let _ = writeln!(src, "{i}\t{base}");
    }
    std::fs::write(format!("{path}.source"), src).map_err(|e| format!("write {path}.source: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_seq_db() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let db = SeqDb::parse_fasta(b">sp|P1|A one\nACDE\n>q2\nWWY\n", &m).unwrap();
        let base = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".into());
        let dir = std::path::Path::new(&base).join(format!("mmsf_mmdb_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("db").to_string_lossy().to_string();
        write_seq_db(&p, &db, &[0, 0], &["in.fasta".into()]).unwrap();
        let (r, keys) = read_seq_db(&p, &m).unwrap();
        assert_eq!(keys, vec![0, 1]);
        assert_eq!(r.hdr_buf, db.hdr_buf);
        assert_eq!(r.hdr_off, db.hdr_off);
        assert_eq!(r.id(0), "P1");
        assert_eq!(r.enc, db.enc);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

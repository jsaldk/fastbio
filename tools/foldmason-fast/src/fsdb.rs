//! Native Foldseek structure database reader/writer (`db`, `db_ss`, `db_ca`, `db_h`,
//! `.index`, `.dbtype`, `.lookup`, `.source`), interoperable with stock Foldseek.

use crate::matrix::build_aa2num;
use crate::structure::{collect_input_files, read_structure_file, EncodedChain, ParseOpts};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

pub const DBTYPE_AMINO_ACIDS: u32 = 0;
pub const DBTYPE_ALIGNMENT_RES: u32 = 5;
pub const DBTYPE_CLUSTER_RES: u32 = 6;
pub const DBTYPE_GENERIC_DB: u32 = 12;
pub const DBTYPE_CA_ALPHA: u32 = 101;
const DBTYPE_MASK: u32 = 0x0000_FFFF;
const COMPRESSED_BIT: u32 = 1 << 31;

/// In-memory structure database with flat cache-friendly arrays.
pub struct StructDb {
    pub keys: Vec<u32>,
    pub names: Vec<String>,
    pub headers: Vec<String>,
    pub aa_raw: Vec<u8>,
    pub aa_enc: Vec<u8>,
    pub ss_raw: Vec<u8>,
    pub ss_enc: Vec<u8>,
    pub ca: Vec<[f32; 3]>,
    pub has_ca: bool,
    pub off: Vec<usize>,
    pub len: Vec<u32>,
    pub file_idx: Vec<u32>,
    pub sources: Vec<String>,
}

impl StructDb {
    pub fn empty() -> StructDb {
        StructDb {
            keys: Vec::new(),
            names: Vec::new(),
            headers: Vec::new(),
            aa_raw: Vec::new(),
            aa_enc: Vec::new(),
            ss_raw: Vec::new(),
            ss_enc: Vec::new(),
            ca: Vec::new(),
            has_ca: true,
            off: Vec::new(),
            len: Vec::new(),
            file_idx: Vec::new(),
            sources: Vec::new(),
        }
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.len.len()
    }

    #[inline]
    pub fn total_residues(&self) -> usize {
        self.aa_enc.len()
    }

    #[inline]
    pub fn aa(&self, i: usize) -> &[u8] {
        let o = self.off[i];
        &self.aa_enc[o..o + self.len[i] as usize]
    }

    #[inline]
    pub fn aa_ascii(&self, i: usize) -> &[u8] {
        let o = self.off[i];
        &self.aa_raw[o..o + self.len[i] as usize]
    }

    #[inline]
    pub fn ss(&self, i: usize) -> &[u8] {
        let o = self.off[i];
        &self.ss_enc[o..o + self.len[i] as usize]
    }

    #[inline]
    pub fn ss_ascii(&self, i: usize) -> &[u8] {
        let o = self.off[i];
        &self.ss_raw[o..o + self.len[i] as usize]
    }

    #[inline]
    pub fn ca_coords(&self, i: usize) -> &[[f32; 3]] {
        let o = self.off[i];
        &self.ca[o..o + self.len[i] as usize]
    }

    pub fn push_chain(&mut self, key: u32, ch: EncodedChain, file_id: u32, aa2num: &[u8; 256]) {
        let l = ch.aa.len();
        debug_assert_eq!(l, ch.ss.len());
        debug_assert_eq!(l, ch.ca.len());
        self.keys.push(key);
        self.names.push(ch.name);
        self.headers.push(ch.header);
        self.off.push(self.aa_raw.len());
        self.len.push(l as u32);
        self.file_idx.push(file_id);
        for &c in &ch.aa {
            self.aa_raw.push(c);
            self.aa_enc.push(aa2num[c as usize]);
        }
        for &c in &ch.ss {
            self.ss_raw.push(c);
            self.ss_enc.push(aa2num[c as usize]);
        }
        self.ca.extend_from_slice(&ch.ca);
    }

    /// Build a subset StructDb containing only the indices in `indices`.
    pub fn subset(&self, indices: &[usize]) -> StructDb {
        let mut out = StructDb::empty();
        out.has_ca = self.has_ca;
        out.sources = self.sources.clone();
        for &i in indices {
            let l = self.len[i] as usize;
            let o = self.off[i];
            out.keys.push(self.keys[i]);
            out.names.push(self.names[i].clone());
            out.headers.push(self.headers[i].clone());
            out.off.push(out.aa_raw.len());
            out.len.push(self.len[i]);
            out.file_idx.push(self.file_idx[i]);
            out.aa_raw.extend_from_slice(&self.aa_raw[o..o + l]);
            out.aa_enc.extend_from_slice(&self.aa_enc[o..o + l]);
            out.ss_raw.extend_from_slice(&self.ss_raw[o..o + l]);
            out.ss_enc.extend_from_slice(&self.ss_enc[o..o + l]);
            out.ca.extend_from_slice(&self.ca[o..o + l]);
        }
        out
    }
}

pub fn is_foldseek_db(path: &str) -> bool {
    Path::new(&format!("{path}.dbtype")).exists() && Path::new(&format!("{path}_ss.dbtype")).exists()
}

pub fn is_mmseqs_db(path: &str) -> bool {
    Path::new(&format!("{path}.dbtype")).exists()
}

pub fn read_dbtype(path: &str) -> Result<u32, String> {
    let mut b = [0u8; 4];
    File::open(format!("{path}.dbtype"))
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(|e| format!("cannot read {path}.dbtype: {e}"))?;
    let raw = u32::from_le_bytes(b);
    if raw & COMPRESSED_BIT != 0 {
        return Err(format!("{path}: compressed databases are not supported"));
    }
    Ok(raw & DBTYPE_MASK)
}

pub fn write_dbtype(path: &str, dbtype: u32) -> Result<(), String> {
    std::fs::write(format!("{path}.dbtype"), dbtype.to_le_bytes())
        .map_err(|e| format!("cannot write {path}.dbtype: {e}"))
}

pub struct RawDb {
    pub data: Vec<u8>,
    pub index: Vec<(u32, usize, usize)>,
}

impl RawDb {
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
    if Path::new(path).is_file() {
        return std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"));
    }
    let mut out = Vec::new();
    let mut i = 0;
    while let Ok(mut f) = File::open(format!("{path}.{i}")) {
        f.read_to_end(&mut out).map_err(|e| format!("cannot read {path}.{i}: {e}"))?;
        i += 1;
    }
    if i == 0 {
        return Err(format!("database data file not found: {path}"));
    }
    Ok(out)
}

pub fn read_raw(path: &str) -> Result<RawDb, String> {
    let data = read_data_files(path)?;
    let idx = std::fs::read_to_string(format!("{path}.index"))
        .map_err(|e| format!("cannot read {path}.index: {e}"))?;
    let mut index = Vec::new();
    for (ln, line) in idx.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut it = line.split('\t');
        let parse = |s: Option<&str>| -> Result<usize, String> {
            s.and_then(|v| v.trim().parse().ok())
                .ok_or_else(|| format!("{path}.index line {}: malformed", ln + 1))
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

/// Decode Foldseek `_ca` entry (either diff-encoded i32+i16*1000 or plain f32x3).
pub fn decode_ca(bytes: &[u8], l: usize) -> Vec<[f32; 3]> {
    if l == 0 {
        return Vec::new();
    }
    let diff_bytes = 3 * (4 + 2 * (l - 1));
    if bytes.len() == diff_bytes || bytes.len() == diff_bytes + 1 {
        let mut out = vec![[0.0f32; 3]; l];
        let stride = 4 + 2 * (l - 1);
        for (axis, base) in (0..3).map(|a| (a, a * stride)) {
            let mut cur = i32::from_le_bytes([bytes[base], bytes[base + 1], bytes[base + 2], bytes[base + 3]]);
            out[0][axis] = cur as f32 * 0.001;
            for (k, pt) in out.iter_mut().enumerate().take(l).skip(1) {
                let p = base + 4 + 2 * (k - 1);
                let d = i16::from_le_bytes([bytes[p], bytes[p + 1]]) as i32;
                cur += d;
                pt[axis] = cur as f32 * 0.001;
            }
        }
        return out;
    }
    if bytes.len() >= 12 * l {
        let mut out = vec![[0.0f32; 3]; l];
        for (axis, base) in (0..3).map(|a| (a, a * l * 4)) {
            for (k, pt) in out.iter_mut().enumerate().take(l) {
                let p = base + k * 4;
                pt[axis] = f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
            }
        }
        return out;
    }
    vec![[f32::NAN; 3]; l]
}

/// Encode C-alpha coordinates in Foldseek `_ca` format (mode 2: diff i32+i16 with automatic float fallback; mode 1: float).
pub fn encode_ca(ca: &[[f32; 3]], coord_store_mode: u8, buf: &mut Vec<u8>) {
    buf.clear();
    let l = ca.len();
    if l == 0 {
        return;
    }
    if coord_store_mode == 2 {
        let mut fits = true;
        let mut q = vec![[0i32; 3]; l];
        for (i, p) in ca.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                fits = false;
                break;
            }
            for a in 0..3 {
                let v = (p[a] as f64 * 1000.0).round();
                if v < i32::MIN as f64 || v > i32::MAX as f64 {
                    fits = false;
                    break;
                }
                q[i][a] = v as i32;
                if i > 0 {
                    let d = q[i][a] as i64 - q[i - 1][a] as i64;
                    if d < i16::MIN as i64 || d > i16::MAX as i64 {
                        fits = false;
                        break;
                    }
                }
            }
            if !fits {
                break;
            }
        }
        if fits {
            buf.reserve(3 * (4 + 2 * (l - 1)) + 1);
            for axis in 0..3 {
                buf.extend_from_slice(&q[0][axis].to_le_bytes());
                for pair in q.windows(2) {
                    let d = (pair[1][axis] - pair[0][axis]) as i16;
                    buf.extend_from_slice(&d.to_le_bytes());
                }
            }
            // Foldseek diff-encoded _ca appends a trailing 0 byte before the DB null terminator.
            buf.push(0);
            return;
        }
    }
    // Plain f32 planar layout: x[0..l], y[0..l], z[0..l]
    buf.reserve(12 * l);
    for axis in 0..3 {
        for p in ca {
            buf.extend_from_slice(&p[axis].to_le_bytes());
        }
    }
}

pub fn read_foldseek_db(path: &str) -> Result<StructDb, String> {
    let t = read_dbtype(path)?;
    if t != DBTYPE_AMINO_ACIDS {
        return Err(format!("{path}: expected amino-acid structure DB (dbtype 0), got {t}"));
    }
    let aa_db = read_raw(path)?;
    let ss_db = read_raw(&format!("{path}_ss"))?;
    let h_db = read_raw(&format!("{path}_h"))?;
    if aa_db.index.len() != ss_db.index.len() || aa_db.index.len() != h_db.index.len() {
        return Err(format!("{path}: mismatched entry counts between db, _ss, and _h"));
    }
    let ca_db = if Path::new(&format!("{path}_ca.index")).exists() {
        Some(read_raw(&format!("{path}_ca"))?)
    } else {
        None
    };
    let aa2num = build_aa2num();
    let mut db = StructDb::empty();
    db.has_ca = ca_db.is_some();
    for i in 0..aa_db.index.len() {
        let key = aa_db.index[i].0;
        if ss_db.index[i].0 != key || h_db.index[i].0 != key {
            return Err(format!("{path}: key mismatch at entry {i}"));
        }
        let aa: Vec<u8> = aa_db.entry(i).iter().copied().filter(|&c| c > b' ').collect();
        let ss: Vec<u8> = ss_db.entry(i).iter().copied().filter(|&c| c > b' ').collect();
        if aa.len() != ss.len() {
            return Err(format!("{path}: AA/3Di length mismatch at key {key} ({} vs {})", aa.len(), ss.len()));
        }
        let hdr = String::from_utf8_lossy(h_db.entry(i)).trim_end_matches(['\n', '\r']).to_string();
        let name = hdr.split_whitespace().next().unwrap_or("").to_string();
        let ca = if let Some(ref cdb) = ca_db {
            if i < cdb.index.len() && cdb.index[i].0 == key {
                decode_ca(cdb.entry(i), aa.len())
            } else {
                vec![[f32::NAN; 3]; aa.len()]
            }
        } else {
            vec![[f32::NAN; 3]; aa.len()]
        };
        db.push_chain(key, EncodedChain { name, header: hdr, aa, ss, ca }, 0, &aa2num);
    }
    Ok(db)
}

/// Load either an existing Foldseek DB or parse PDB/mmCIF/.gz/.tar files/directories in parallel.
pub fn load_structures(paths: &[String], opts: ParseOpts, threads: usize) -> Result<StructDb, String> {
    if paths.is_empty() {
        return Err("no input structures provided".into());
    }
    if paths.len() == 1 && is_foldseek_db(&paths[0]) {
        return read_foldseek_db(&paths[0]);
    }
    let files = collect_input_files(paths)?;
    if files.is_empty() {
        return Err(format!("no structure files found in {:?}", paths));
    }
    let parsed: Vec<Result<Vec<EncodedChain>, String>> =
        crate::util::par_map(files.len(), threads, 1, |_, i| read_structure_file(&files[i], opts));
    let aa2num = build_aa2num();
    let mut db = StructDb::empty();
    for (fi, res) in parsed.into_iter().enumerate() {
        let chains = res?;
        db.sources.push(files[fi].to_string_lossy().to_string());
        for ch in chains {
            let key = db.n() as u32;
            db.push_chain(key, ch, fi as u32, &aa2num);
        }
    }
    if db.n() == 0 {
        return Err("no valid protein chains (>3 residues with C-alpha) found in input".into());
    }
    Ok(db)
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
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        let f = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
        Ok(DbWriter {
            path: path.to_string(),
            data: BufWriter::with_capacity(1 << 20, f),
            index: Vec::new(),
            off: 0,
            dbtype,
        })
    }

    pub fn write(&mut self, key: u32, payload: &[u8]) -> Result<(), String> {
        self.data
            .write_all(payload)
            .and_then(|_| self.data.write_all(&[0]))
            .map_err(|e| format!("write {}: {e}", self.path))?;
        let len = payload.len() + 1;
        self.index.push((key, self.off, len));
        self.off += len;
        Ok(())
    }

    pub fn close(mut self) -> Result<(), String> {
        self.data.flush().map_err(|e| format!("flush {}: {e}", self.path))?;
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

/// Write a full Foldseek structure DB (`db`, `db_ss`, `db_ca`, `db_h`, `.lookup`, `.source`).
pub fn write_foldseek_db(path: &str, db: &StructDb, coord_store_mode: u8, write_lookup: bool) -> Result<(), String> {
    let mut w_aa = DbWriter::create(path, DBTYPE_AMINO_ACIDS)?;
    let mut w_ss = DbWriter::create(&format!("{path}_ss"), DBTYPE_AMINO_ACIDS)?;
    let mut w_h = DbWriter::create(&format!("{path}_h"), DBTYPE_GENERIC_DB)?;
    let mut w_ca = DbWriter::create(&format!("{path}_ca"), DBTYPE_CA_ALPHA)?;
    let mut buf = Vec::new();
    let mut lookup = String::new();
    use std::fmt::Write as _;
    for i in 0..db.n() {
        let key = db.keys[i];
        buf.clear();
        buf.extend_from_slice(db.aa_ascii(i));
        buf.push(b'\n');
        w_aa.write(key, &buf)?;

        buf.clear();
        buf.extend_from_slice(db.ss_ascii(i));
        buf.push(b'\n');
        w_ss.write(key, &buf)?;

        buf.clear();
        buf.extend_from_slice(db.headers[i].as_bytes());
        buf.push(b'\n');
        w_h.write(key, &buf)?;

        encode_ca(db.ca_coords(i), coord_store_mode, &mut buf);
        w_ca.write(key, &buf)?;

        let _ = writeln!(lookup, "{}\t{}\t{}", key, db.names[i], db.file_idx[i]);
    }
    w_aa.close()?;
    w_ss.close()?;
    w_h.close()?;
    w_ca.close()?;
    if write_lookup {
        std::fs::write(format!("{path}.lookup"), lookup).map_err(|e| format!("write {path}.lookup: {e}"))?;
    }
    let mut src = String::new();
    for (i, s) in db.sources.iter().enumerate() {
        let base = Path::new(s).file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| s.clone());
        let stem = base.split('.').next().unwrap_or(&base);
        let _ = writeln!(src, "{i}\t{stem}");
    }
    std::fs::write(format!("{path}.source"), src).map_err(|e| format!("write {path}.source: {e}"))
}

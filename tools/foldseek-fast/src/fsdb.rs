//! Native Foldseek structure database reader/writer (`db`, `db_ss`, `db_ca`, `db_h`,
//! `.index`, `.dbtype`, `.lookup`, `.source`), interoperable with stock Foldseek.

use crate::matrix::build_aa2num;
use crate::structure::{collect_input_files, read_structure_file, EncodedChain, ParseOpts};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const DBTYPE_AMINO_ACIDS: u32 = 0;
pub const DBTYPE_ALIGNMENT_RES: u32 = 5;
pub const DBTYPE_CLUSTER_RES: u32 = 6;
pub const DBTYPE_GENERIC_DB: u32 = 12;
pub const DBTYPE_CA_ALPHA: u32 = 101;
const DBTYPE_MASK: u32 = 0x0000_FFFF;
const COMPRESSED_BIT: u32 = 1 << 31;

/// In-memory structure database with flat cache-friendly arrays.
/// For Foldseek DBs read from disk, C-alpha coordinates stay in raw compressed form (`ca_raw` + `ca_slice`)
/// and are decoded lazily only for structures that need 3D metrics, avoiding unnecessary I/O and RAM.
pub struct StructDb {
    pub keys: Vec<u32>,
    pub names: Vec<String>,
    pub headers: Vec<String>,
    pub aa_raw: Vec<u8>,
    pub aa_enc: Vec<u8>,
    pub ss_raw: Vec<u8>,
    pub ss_enc: Vec<u8>,
    pub ca: Vec<[f32; 3]>,
    pub ca_raw: Vec<u8>,
    pub ca_slice: Vec<(usize, usize)>,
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
            ca_raw: Vec::new(),
            ca_slice: Vec::new(),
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

    #[inline]
    pub fn has_eager_ca(&self) -> bool {
        !self.ca.is_empty()
    }

    /// Decode C-alpha coordinates for entry `i` into `out` (works for both eager and lazy DBs).
    pub fn decode_ca_into(&self, i: usize, out: &mut Vec<[f32; 3]>) {
        let l = self.len[i] as usize;
        if !self.ca.is_empty() {
            let o = self.off[i];
            out.clear();
            out.extend_from_slice(&self.ca[o..o + l]);
        } else if i < self.ca_slice.len() && self.ca_slice[i].1 > 0 {
            let (co, cl) = self.ca_slice[i];
            decode_ca_to_buf(&self.ca_raw[co..co + cl], l, out);
        } else {
            out.clear();
            out.resize(l, [f32::NAN; 3]);
        }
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
        let eager_ca = !self.ca.is_empty();
        let lazy_ca = !eager_ca && !self.ca_slice.is_empty();
        if lazy_ca {
            out.ca_slice.reserve(indices.len());
        }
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
            if eager_ca {
                out.ca.extend_from_slice(&self.ca[o..o + l]);
            } else if lazy_ca {
                let (co, cl) = self.ca_slice[i];
                let dst = out.ca_raw.len();
                out.ca_raw.extend_from_slice(&self.ca_raw[co..co + cl]);
                out.ca_slice.push((dst, cl));
            }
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

#[inline]
fn parse_u64_bytes(b: &[u8]) -> Option<usize> {
    let mut start = 0;
    let mut end = b.len();
    while start < end && b[start] <= b' ' {
        start += 1;
    }
    while end > start && b[end - 1] <= b' ' {
        end -= 1;
    }
    if start >= end {
        return None;
    }
    let mut v = 0usize;
    for &c in &b[start..end] {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((c - b'0') as usize)?;
    }
    Some(v)
}

pub fn read_raw(path: &str) -> Result<RawDb, String> {
    let data = read_data_files(path)?;
    let index = read_index(path, data.len())?;
    Ok(RawDb { data, index })
}

fn read_index(path: &str, data_len: usize) -> Result<Vec<(u32, usize, usize)>, String> {
    let idx_bytes = std::fs::read(format!("{path}.index"))
        .map_err(|e| format!("cannot read {path}.index: {e}"))?;
    let mut index = Vec::with_capacity(idx_bytes.len() / 16 + 16);
    let mut sorted = true;
    let mut prev_key = 0u32;
    let mut pos = 0usize;
    let nbytes = idx_bytes.len();
    let mut ln = 0usize;
    while pos < nbytes {
        let line_start = pos;
        while pos < nbytes && idx_bytes[pos] != b'\n' {
            pos += 1;
        }
        let mut line_end = pos;
        if pos < nbytes {
            pos += 1;
        }
        ln += 1;
        while line_end > line_start && (idx_bytes[line_end - 1] == b'\r' || idx_bytes[line_end - 1] == b' ') {
            line_end -= 1;
        }
        let line = &idx_bytes[line_start..line_end];
        if line.is_empty() {
            continue;
        }
        let mut t1 = 0;
        while t1 < line.len() && line[t1] != b'\t' {
            t1 += 1;
        }
        let mut t2 = (t1 + 1).min(line.len());
        while t2 < line.len() && line[t2] != b'\t' {
            t2 += 1;
        }
        if t1 >= line.len() || t2 >= line.len() {
            return Err(format!("{path}.index line {ln}: malformed"));
        }
        let key = parse_u64_bytes(&line[..t1])
            .ok_or_else(|| format!("{path}.index line {ln}: malformed"))? as u32;
        let off = parse_u64_bytes(&line[t1 + 1..t2])
            .ok_or_else(|| format!("{path}.index line {ln}: malformed"))?;
        let len = parse_u64_bytes(&line[t2 + 1..])
            .ok_or_else(|| format!("{path}.index line {ln}: malformed"))?;
        if off > data_len || len > data_len - off {
            return Err(format!("{path}.index line {ln}: entry exceeds data size"));
        }
        if !index.is_empty() && key < prev_key {
            sorted = false;
        }
        prev_key = key;
        index.push((key, off, len));
    }
    if !sorted {
        index.sort_by_key(|e| e.0);
    }
    Ok(index)
}

/// Opt in only for distinct, on-disk targets with a single coordinate file.
/// The prefilter uses AA and 3Di only. Shards retain the usual reader.
pub fn defer_target_ca(path: &str) -> bool {
    std::env::var("FOLDSEEK_FAST_SPARSE_CA").as_deref() == Ok("1")
        && is_foldseek_db(path)
        && Path::new(&format!("{path}_ca")).is_file()
        && Path::new(&format!("{path}_ca.index")).is_file()
}

/// Attach coordinates for the union of prefilter candidates, before any
/// parallel alignment. Entry indices stay fixed. All read errors propagate.
/// The caller must pass the complete set of target indices used by alignment.
pub fn load_target_ca(
    db: &mut StructDb,
    path: &str,
    targets: impl Iterator<Item = usize>,
) -> Result<(), String> {
    let ca = format!("{path}_ca");
    let mut file = File::open(&ca).map_err(|e| format!("cannot open {ca}: {e}"))?;
    let size = file.metadata().map_err(|e| format!("cannot stat {ca}: {e}"))?.len();
    let size = usize::try_from(size).map_err(|_| format!("{ca}: file too large"))?;
    let index = read_index(&ca, size)?;
    let mut wanted = vec![false; db.n()];
    for i in targets {
        *wanted.get_mut(i).ok_or_else(|| format!("{ca}: invalid target {i}"))? = true;
    }
    let mut selected = 0usize;
    for (i, &(_, _, len)) in index.iter().take(db.n()).enumerate() {
        if wanted[i] {
            selected = selected.saturating_add(len);
        }
    }
    // A dense candidate set favors sequential I/O. This is a trial threshold.
    let sparse = selected <= size / 8;
    let mut slices = vec![(0, 0); db.n()];
    let mut data = Vec::new();
    if sparse {
        let mut ranges = Vec::new();
        for (i, &(key, off, len)) in index.iter().take(db.n()).enumerate() {
            if wanted[i] && key == db.keys[i] && len != 0 {
                ranges.push((off, len, i));
            }
        }
        ranges.sort_unstable();
        data.reserve_exact(selected);
        let mut cursor = 0;
        for (off, len, i) in ranges {
            let start = data.len();
            data.resize(start + len, 0);
            if cursor != off {
                file.seek(SeekFrom::Start(off as u64)).map_err(|e| format!("seek {ca}: {e}"))?;
            }
            file.read_exact(&mut data[start..]).map_err(|e| format!("read {ca} at {off}: {e}"))?;
            cursor = off + len;
            slices[i] = (start, len - usize::from(data[start + len - 1] == 0));
        }
    } else {
        data.resize(size, 0);
        file.read_exact(&mut data).map_err(|e| format!("read {ca}: {e}"))?;
        for (i, &(key, off, len)) in index.iter().take(db.n()).enumerate() {
            if key == db.keys[i] && len != 0 {
                slices[i] = (off, len - usize::from(data[off + len - 1] == 0));
            }
        }
    }
    if crate::util::prof_enabled() {
        eprintln!("[PROF] target CA sparse={sparse} payload_bytes={} file_bytes={size}", data.len());
    }
    db.ca_raw = data;
    db.ca_slice = slices;
    db.has_ca = true;
    Ok(())
}

/// Decode Foldseek `_ca` entry into a reusable buffer (diff-encoded i32+i16*1000 or plain f32x3).
pub fn decode_ca_to_buf(bytes: &[u8], l: usize, out: &mut Vec<[f32; 3]>) {
    out.clear();
    if l == 0 {
        return;
    }
    let diff_bytes = 3 * (4 + 2 * (l - 1));
    if bytes.len() == diff_bytes || bytes.len() == diff_bytes + 1 {
        out.resize(l, [0.0f32; 3]);
        let stride = 4 + 2 * (l - 1);
        for axis in 0..3 {
            let base = axis * stride;
            let mut cur = i32::from_le_bytes([bytes[base], bytes[base + 1], bytes[base + 2], bytes[base + 3]]);
            out[0][axis] = cur as f32 * 0.001;
            for (k, pt) in out.iter_mut().enumerate().skip(1) {
                let p = base + 4 + 2 * (k - 1);
                let d = i16::from_le_bytes([bytes[p], bytes[p + 1]]) as i32;
                cur += d;
                pt[axis] = cur as f32 * 0.001;
            }
        }
        return;
    }
    if bytes.len() >= 12 * l {
        out.resize(l, [0.0f32; 3]);
        for axis in 0..3 {
            let base = axis * l * 4;
            for (k, pt) in out.iter_mut().enumerate() {
                let p = base + k * 4;
                pt[axis] = f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
            }
        }
        return;
    }
    out.resize(l, [f32::NAN; 3]);
}

/// Decode Foldseek `_ca` entry (either diff-encoded i32+i16*1000 or plain f32x3).
pub fn decode_ca(bytes: &[u8], l: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(l);
    decode_ca_to_buf(bytes, l, &mut out);
    out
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
            for (axis, q0_axis) in q[0].iter().enumerate() {
                buf.extend_from_slice(&q0_axis.to_le_bytes());
                for i in 1..l {
                    let d = (q[i][axis] - q[i - 1][axis]) as i16;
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

#[inline]
fn trim_seq_bytes(mut s: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = s.split_last() {
        if last <= b' ' {
            s = rest;
        } else {
            break;
        }
    }
    s
}

pub fn read_foldseek_db_opts(path: &str, need_ca: bool, threads: usize) -> Result<StructDb, String> {
    let t = read_dbtype(path)?;
    if t != DBTYPE_AMINO_ACIDS {
        return Err(format!("{path}: expected amino-acid structure DB (dbtype 0), got {t}"));
    }
    let aa_db = read_raw(path)?;
    let ss_db = read_raw(&format!("{path}_ss"))?;
    let h_db = read_raw(&format!("{path}_h"))?;
    let n = aa_db.index.len();
    if n != ss_db.index.len() || n != h_db.index.len() {
        return Err(format!("{path}: mismatched entry counts between db, _ss, and _h"));
    }
    let ca_db = if need_ca && Path::new(&format!("{path}_ca.index")).exists() {
        Some(read_raw(&format!("{path}_ca"))?)
    } else {
        None
    };

    let mut keys = Vec::with_capacity(n);
    let mut names = Vec::with_capacity(n);
    let mut headers = Vec::with_capacity(n);
    let mut off = Vec::with_capacity(n);
    let mut len = Vec::with_capacity(n);
    let mut ca_slice = if ca_db.is_some() { Vec::with_capacity(n) } else { Vec::new() };
    let mut total_res = 0usize;

    for i in 0..n {
        let key = aa_db.index[i].0;
        if ss_db.index[i].0 != key || h_db.index[i].0 != key {
            return Err(format!("{path}: key mismatch at entry {i}"));
        }
        let aa_s = trim_seq_bytes(aa_db.entry(i));
        let ss_s = trim_seq_bytes(ss_db.entry(i));
        let al = if aa_s.iter().all(|&c| c > b' ') {
            aa_s.len()
        } else {
            aa_s.iter().filter(|&&c| c > b' ').count()
        };
        let sl = if ss_s.iter().all(|&c| c > b' ') {
            ss_s.len()
        } else {
            ss_s.iter().filter(|&&c| c > b' ').count()
        };
        if al != sl {
            return Err(format!("{path}: AA/3Di length mismatch at key {key} ({al} vs {sl})"));
        }
        let h_bytes = h_db.entry(i);
        let mut he = h_bytes.len();
        while he > 0 && (h_bytes[he - 1] == b'\n' || h_bytes[he - 1] == b'\r') {
            he -= 1;
        }
        let hdr_b = &h_bytes[..he];
        let hdr = match std::str::from_utf8(hdr_b) {
            Ok(s) => s.to_string(),
            Err(_) => String::from_utf8_lossy(hdr_b).into_owned(),
        };
        let name = hdr.split_whitespace().next().unwrap_or("").to_string();
        keys.push(key);
        names.push(name);
        headers.push(hdr);
        off.push(total_res);
        len.push(al as u32);
        total_res += al;

        if let Some(ref cdb) = ca_db {
            if i < cdb.index.len() && cdb.index[i].0 == key {
                let (_, co, mut cl) = cdb.index[i];
                if cl > 0 && cdb.data[co + cl - 1] == 0 {
                    cl -= 1;
                }
                ca_slice.push((co, cl));
            } else {
                ca_slice.push((0, 0));
            }
        }
    }

    let aa2num = build_aa2num();
    let mut aa_raw = vec![0u8; total_res];
    let mut aa_enc = vec![0u8; total_res];
    let mut ss_raw = vec![0u8; total_res];
    let mut ss_enc = vec![0u8; total_res];

    let p_aar = crate::util::SendPtr(aa_raw.as_mut_ptr());
    let p_aae = crate::util::SendPtr(aa_enc.as_mut_ptr());
    let p_ssr = crate::util::SendPtr(ss_raw.as_mut_ptr());
    let p_sse = crate::util::SendPtr(ss_enc.as_mut_ptr());
    let threads = crate::util::effective_threads(threads);
    crate::util::par_for(n, threads, 512, |_, i| {
        let p_aar = &p_aar;
        let p_aae = &p_aae;
        let p_ssr = &p_ssr;
        let p_sse = &p_sse;
        let dst = off[i];
        let l = len[i] as usize;
        let a_s = trim_seq_bytes(aa_db.entry(i));
        let s_s = trim_seq_bytes(ss_db.entry(i));
        unsafe {
            if a_s.len() == l {
                std::ptr::copy_nonoverlapping(a_s.as_ptr(), p_aar.0.add(dst), l);
                for k in 0..l {
                    *p_aae.0.add(dst + k) = aa2num[a_s[k] as usize];
                }
            } else {
                let mut k = 0;
                for &c in a_s {
                    if c > b' ' {
                        *p_aar.0.add(dst + k) = c;
                        *p_aae.0.add(dst + k) = aa2num[c as usize];
                        k += 1;
                    }
                }
            }
            if s_s.len() == l {
                std::ptr::copy_nonoverlapping(s_s.as_ptr(), p_ssr.0.add(dst), l);
                for k in 0..l {
                    *p_sse.0.add(dst + k) = aa2num[s_s[k] as usize];
                }
            } else {
                let mut k = 0;
                for &c in s_s {
                    if c > b' ' {
                        *p_ssr.0.add(dst + k) = c;
                        *p_sse.0.add(dst + k) = aa2num[c as usize];
                        k += 1;
                    }
                }
            }
        }
    });

    let has_ca = ca_db.is_some();
    let ca_raw = ca_db.map(|c| c.data).unwrap_or_default();

    Ok(StructDb {
        keys,
        names,
        headers,
        aa_raw,
        aa_enc,
        ss_raw,
        ss_enc,
        ca: Vec::new(),
        ca_raw,
        ca_slice,
        has_ca,
        off,
        len,
        file_idx: vec![0u32; n],
        sources: Vec::new(),
    })
}

pub fn read_foldseek_db(path: &str) -> Result<StructDb, String> {
    read_foldseek_db_opts(path, true, 0)
}

/// Load either an existing Foldseek DB or parse PDB/mmCIF/.gz/.tar files/directories in parallel.
pub fn load_structures_opts(paths: &[String], opts: ParseOpts, need_ca: bool, threads: usize) -> Result<StructDb, String> {
    if paths.is_empty() {
        return Err("no input structures provided".into());
    }
    if paths.len() == 1 && is_foldseek_db(&paths[0]) {
        return read_foldseek_db_opts(&paths[0], need_ca, threads);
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

pub fn load_structures(paths: &[String], opts: ParseOpts, threads: usize) -> Result<StructDb, String> {
    load_structures_opts(paths, opts, true, threads)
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
    let mut ca_tmp = Vec::new();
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

        db.decode_ca_into(i, &mut ca_tmp);
        encode_ca(&ca_tmp, coord_store_mode, &mut buf);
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

#[cfg(test)]
mod sparse_ca_tests {
    use super::*;

    #[test]
    fn subset_matches_eager_bytes_and_rejects_bad_ranges() {
        let dir = std::env::temp_dir().join(format!("fsf_ca_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("db");
        let path = base.to_str().unwrap();
        let ca = format!("{path}_ca");
        let mut db = StructDb::empty();
        db.keys = (0..32).collect();
        db.len = vec![3; 32];
        let mut writer = DbWriter::create(&ca, DBTYPE_CA_ALPHA).unwrap();
        // Physical order differs from key order. Include both coordinate formats.
        for k in (0..32).rev() {
            let mut payload = Vec::new();
            encode_ca(&[[k as f32, 1.0, 2.0]; 3], 1 + (k % 2) as u8, &mut payload);
            writer.write(k, &payload).unwrap();
        }
        writer.close().unwrap();
        let raw = read_raw(&ca).unwrap();
        load_target_ca(&mut db, path, [3, 29, 3].into_iter()).unwrap();
        assert_eq!(db.ca_raw.len(), raw.index[3].2 + raw.index[29].2);
        for i in [3, 29] {
            let (o, n) = db.ca_slice[i];
            assert_eq!(&db.ca_raw[o..o + n], raw.entry(i));
        }
        assert_eq!(db.ca_slice[0], (0, 0));
        load_target_ca(&mut db, path, 0..32).unwrap();
        assert_eq!(db.ca_raw, raw.data);
        for i in 0..32 {
            let mut actual = Vec::new();
            db.decode_ca_into(i, &mut actual);
            assert_eq!(actual, decode_ca(raw.entry(i), 3));
        }
        load_target_ca(&mut db, path, std::iter::empty()).unwrap();
        assert!(db.ca_raw.is_empty());
        assert!(load_target_ca(&mut db, path, std::iter::once(32)).is_err());
        std::fs::write(format!("{ca}.index"), b"0\t1\t99999999\n").unwrap();
        assert!(load_target_ca(&mut db, path, std::iter::once(0)).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

//! Compact binary index (`IPS6IDX1`) for InterProScan v6 `entries.json`.
//!
//! Layout (all integers little-endian):
//! - Header (64 bytes):
//!   - magic: `[u8; 8]` = `b"IPS6IDX1"`
//!   - version: `u32` = `1`
//!   - entry_count: `u32`
//!   - db_table_offset: `u64`
//!   - type_table_offset: `u64`
//!   - rep_type_table_offset: `u64`
//!   - records_offset: `u64`
//!   - string_pool_offset: `u64`
//!   - total_len: `u64`
//! - Intern tables (`db`, `type`, `rep_type`):
//!   - `count: u32`, followed by `count` entries of `(len: u16, utf8_bytes)`
//! - Sorted records table (`entry_count * RECORD_SIZE` bytes, sorted by `acc` UTF-8 bytes):
//!   - `acc_off: u32`
//!   - `name_off: u32` (`NULL_OFFSET` if null)
//!   - `desc_off: u32` (`NULL_OFFSET` if null)
//!   - `int_off: u32` (`NULL_OFFSET` if null)
//!   - `acc_len: u16`
//!   - `name_len: u16`
//!   - `desc_len: u16`
//!   - `int_len: u16`
//!   - `db_id: u16` (`NULL_ID` if null)
//!   - `type_id: u16` (`NULL_ID` if null)
//!   - `rep_type_id: u16` (`NULL_ID` if null)
//!   - `rep_index: u16`
//! - String pool: raw UTF-8 bytes referenced by record offsets and lengths.

use crate::json::{write_json_string, write_opt_json_string, Cursor, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"IPS6IDX1";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const RECORD_SIZE: usize = 32;
pub const NULL_OFFSET: u32 = u32::MAX;
pub const NULL_ID: u16 = u16::MAX;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: Option<String>,
    pub description: Option<String>,
    pub entry_type: Option<String>,
    pub integrated: Option<String>,
    pub representative_type: Option<String>,
    pub representative_index: u16,
    pub database: Option<String>,
}

impl Entry {
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(160);
        out.push_str("{\"name\": ");
        write_opt_json_string(&mut out, self.name.as_deref());
        out.push_str(", \"description\": ");
        write_opt_json_string(&mut out, self.description.as_deref());
        out.push_str(", \"type\": ");
        write_opt_json_string(&mut out, self.entry_type.as_deref());
        out.push_str(", \"integrated\": ");
        write_opt_json_string(&mut out, self.integrated.as_deref());
        out.push_str(", \"representative\": {\"type\": ");
        write_opt_json_string(&mut out, self.representative_type.as_deref());
        out.push_str(", \"index\": ");
        out.push_str(&self.representative_index.to_string());
        out.push_str("}, \"database\": ");
        write_opt_json_string(&mut out, self.database.as_deref());
        out.push('}');
        out
    }
}

#[derive(Clone, Copy)]
struct RawRecord {
    acc_off: u32,
    name_off: u32,
    desc_off: u32,
    int_off: u32,
    acc_len: u16,
    name_len: u16,
    desc_len: u16,
    int_len: u16,
    db_id: u16,
    type_id: u16,
    rep_type_id: u16,
    rep_index: u16,
}

impl RawRecord {
    fn encode(&self) -> [u8; RECORD_SIZE] {
        let mut buf = [0u8; RECORD_SIZE];
        buf[0..4].copy_from_slice(&self.acc_off.to_le_bytes());
        buf[4..8].copy_from_slice(&self.name_off.to_le_bytes());
        buf[8..12].copy_from_slice(&self.desc_off.to_le_bytes());
        buf[12..16].copy_from_slice(&self.int_off.to_le_bytes());
        buf[16..18].copy_from_slice(&self.acc_len.to_le_bytes());
        buf[18..20].copy_from_slice(&self.name_len.to_le_bytes());
        buf[20..22].copy_from_slice(&self.desc_len.to_le_bytes());
        buf[22..24].copy_from_slice(&self.int_len.to_le_bytes());
        buf[24..26].copy_from_slice(&self.db_id.to_le_bytes());
        buf[26..28].copy_from_slice(&self.type_id.to_le_bytes());
        buf[28..30].copy_from_slice(&self.rep_type_id.to_le_bytes());
        buf[30..32].copy_from_slice(&self.rep_index.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8; RECORD_SIZE]) -> Self {
        Self {
            acc_off: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            name_off: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            desc_off: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            int_off: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
            acc_len: u16::from_le_bytes(buf[16..18].try_into().unwrap()),
            name_len: u16::from_le_bytes(buf[18..20].try_into().unwrap()),
            desc_len: u16::from_le_bytes(buf[20..22].try_into().unwrap()),
            int_len: u16::from_le_bytes(buf[22..24].try_into().unwrap()),
            db_id: u16::from_le_bytes(buf[24..26].try_into().unwrap()),
            type_id: u16::from_le_bytes(buf[26..28].try_into().unwrap()),
            rep_type_id: u16::from_le_bytes(buf[28..30].try_into().unwrap()),
            rep_index: u16::from_le_bytes(buf[30..32].try_into().unwrap()),
        }
    }
}

struct InternTable {
    map: HashMap<String, u16>,
    items: Vec<String>,
}

impl InternTable {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            items: Vec::new(),
        }
    }

    fn intern(&mut self, s: &str) -> Result<u16> {
        if let Some(&id) = self.map.get(s) {
            return Ok(id);
        }
        let id = u16::try_from(self.items.len())
            .map_err(|_| "intern table exceeded u16 capacity".to_string())?;
        if id == NULL_ID {
            return Err("intern table exceeded NULL_ID sentinel".to_string());
        }
        self.items.push(s.to_owned());
        self.map.insert(s.to_owned(), id);
        Ok(id)
    }

    fn write_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(&(self.items.len() as u32).to_le_bytes())?;
        for s in &self.items {
            let bytes = s.as_bytes();
            let len = u16::try_from(bytes.len())
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "intern string too long"))?;
            w.write_all(&len.to_le_bytes())?;
            w.write_all(bytes)?;
        }
        Ok(())
    }
}

fn push_pool(pool: &mut Vec<u8>, s: &str) -> Result<(u32, u16)> {
    let bytes = s.as_bytes();
    let off = u32::try_from(pool.len())
        .map_err(|_| "string pool exceeded 4 GiB u32 offset limit".to_string())?;
    let len = u16::try_from(bytes.len())
        .map_err(|_| format!("string length {} exceeded u16 limit", bytes.len()))?;
    pool.extend_from_slice(bytes);
    Ok((off, len))
}

fn push_pool_dedup(pool: &mut Vec<u8>, dedup: &mut HashMap<String, (u32, u16)>, s: &str) -> Result<(u32, u16)> {
    if let Some(&span) = dedup.get(s) {
        return Ok(span);
    }
    let span = push_pool(pool, s)?;
    dedup.insert(s.to_owned(), span);
    Ok(span)
}

/// Statistics returned by [`build_index`].
pub struct BuildStats {
    pub entry_count: u32,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub db_count: usize,
    pub type_count: usize,
    pub rep_type_count: usize,
}

/// Builds a compact binary index from an InterPro `entries.json` file.
pub fn build_index(input_path: &Path, output_path: &Path) -> Result<BuildStats> {
    let raw = std::fs::read(input_path)
        .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
    let input_bytes = raw.len() as u64;
    let stats = build_index_from_bytes(&raw, output_path)?;
    Ok(BuildStats {
        input_bytes,
        ..stats
    })
}

pub fn build_index_from_bytes(raw: &[u8], output_path: &Path) -> Result<BuildStats> {
    let mut cur = Cursor::new(raw);
    let mut db_table = InternTable::new();
    let mut type_table = InternTable::new();
    let mut rep_type_table = InternTable::new();

    // Reserve roughly 35% of input JSON size for pool and 500k records when large.
    let est_entries = raw.len() / 200;
    let mut pool = Vec::with_capacity(raw.len() / 3);
    let mut records = Vec::with_capacity(est_entries);
    let mut int_dedup: HashMap<String, (u32, u16)> = HashMap::new();

    let mut acc_buf = String::with_capacity(64);
    let mut key_buf = String::with_capacity(32);
    let mut val_buf = String::with_capacity(256);

    cur.expect_byte(b'{')?;
    cur.skip_ws();
    if !cur.eat_byte(b'}') {
        loop {
            cur.parse_string_into(&mut acc_buf)?;
            let (acc_off, acc_len) = push_pool(&mut pool, &acc_buf)?;
            cur.expect_byte(b':')?;
            cur.expect_byte(b'{')?;

            let mut name_off = NULL_OFFSET;
            let mut name_len = 0u16;
            let mut desc_off = NULL_OFFSET;
            let mut desc_len = 0u16;
            let mut int_off = NULL_OFFSET;
            let mut int_len = 0u16;
            let mut db_id = NULL_ID;
            let mut type_id = NULL_ID;
            let mut rep_type_id = NULL_ID;
            let mut rep_index = 0u16;

            cur.skip_ws();
            if !cur.eat_byte(b'}') {
                loop {
                    cur.parse_string_into(&mut key_buf)?;
                    cur.expect_byte(b':')?;
                    match key_buf.as_str() {
                        "name" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                let (o, l) = push_pool(&mut pool, &val_buf)?;
                                name_off = o;
                                name_len = l;
                            }
                        }
                        "description" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                let (o, l) = push_pool(&mut pool, &val_buf)?;
                                desc_off = o;
                                desc_len = l;
                            }
                        }
                        "type" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                type_id = type_table.intern(&val_buf)?;
                            }
                        }
                        "integrated" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                let (o, l) = push_pool_dedup(&mut pool, &mut int_dedup, &val_buf)?;
                                int_off = o;
                                int_len = l;
                            }
                        }
                        "database" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                db_id = db_table.intern(&val_buf)?;
                            }
                        }
                        "representative" => {
                            cur.skip_ws();
                            if cur.peek() == Some(b'n') {
                                cur.parse_null()?;
                            } else {
                                cur.expect_byte(b'{')?;
                                cur.skip_ws();
                                if !cur.eat_byte(b'}') {
                                    let mut rkey = String::with_capacity(16);
                                    loop {
                                        cur.parse_string_into(&mut rkey)?;
                                        cur.expect_byte(b':')?;
                                        match rkey.as_str() {
                                            "type" => {
                                                if cur.parse_opt_string_into(&mut val_buf)? {
                                                    rep_type_id = rep_type_table.intern(&val_buf)?;
                                                }
                                            }
                                            "index" => {
                                                let idx = cur.parse_u32()?;
                                                rep_index = u16::try_from(idx).map_err(|_| {
                                                    format!("representative.index {} exceeds u16", idx)
                                                })?;
                                            }
                                            _ => cur.skip_value()?,
                                        }
                                        if cur.eat_byte(b',') {
                                            continue;
                                        }
                                        cur.expect_byte(b'}')?;
                                        break;
                                    }
                                }
                            }
                        }
                        _ => cur.skip_value()?,
                    }
                    if cur.eat_byte(b',') {
                        continue;
                    }
                    cur.expect_byte(b'}')?;
                    break;
                }
            }

            records.push(RawRecord {
                acc_off,
                name_off,
                desc_off,
                int_off,
                acc_len,
                name_len,
                desc_len,
                int_len,
                db_id,
                type_id,
                rep_type_id,
                rep_index,
            });

            if cur.eat_byte(b',') {
                continue;
            }
            cur.expect_byte(b'}')?;
            break;
        }
    }

    records.sort_unstable_by(|a, b| {
        let sa = &pool[a.acc_off as usize..a.acc_off as usize + a.acc_len as usize];
        let sb = &pool[b.acc_off as usize..b.acc_off as usize + b.acc_len as usize];
        sa.cmp(sb)
    });

    let entry_count = u32::try_from(records.len())
        .map_err(|_| "entry count exceeds u32 capacity".to_string())?;

    let mut db_bytes = Vec::new();
    db_table
        .write_to(&mut db_bytes)
        .map_err(|e| format!("failed to serialize db table: {}", e))?;
    let mut type_bytes = Vec::new();
    type_table
        .write_to(&mut type_bytes)
        .map_err(|e| format!("failed to serialize type table: {}", e))?;
    let mut rep_type_bytes = Vec::new();
    rep_type_table
        .write_to(&mut rep_type_bytes)
        .map_err(|e| format!("failed to serialize rep_type table: {}", e))?;

    let db_table_offset = HEADER_SIZE as u64;
    let type_table_offset = db_table_offset + db_bytes.len() as u64;
    let rep_type_table_offset = type_table_offset + type_bytes.len() as u64;
    let records_offset = rep_type_table_offset + rep_type_bytes.len() as u64;
    let string_pool_offset = records_offset + (records.len() as u64 * RECORD_SIZE as u64);
    let total_len = string_pool_offset + pool.len() as u64;

    let mut header = [0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&entry_count.to_le_bytes());
    header[16..24].copy_from_slice(&db_table_offset.to_le_bytes());
    header[24..32].copy_from_slice(&type_table_offset.to_le_bytes());
    header[32..40].copy_from_slice(&rep_type_table_offset.to_le_bytes());
    header[40..48].copy_from_slice(&records_offset.to_le_bytes());
    header[48..56].copy_from_slice(&string_pool_offset.to_le_bytes());
    header[56..64].copy_from_slice(&total_len.to_le_bytes());

    let file = File::create(output_path)
        .map_err(|e| format!("failed to create {}: {}", output_path.display(), e))?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    let io_err = |e: std::io::Error| format!("failed to write {}: {}", output_path.display(), e);
    w.write_all(&header).map_err(io_err)?;
    w.write_all(&db_bytes).map_err(io_err)?;
    w.write_all(&type_bytes).map_err(io_err)?;
    w.write_all(&rep_type_bytes).map_err(io_err)?;
    for rec in &records {
        w.write_all(&rec.encode()).map_err(io_err)?;
    }
    w.write_all(&pool).map_err(io_err)?;
    w.flush().map_err(io_err)?;

    Ok(BuildStats {
        entry_count,
        input_bytes: raw.len() as u64,
        output_bytes: total_len,
        db_count: db_table.items.len(),
        type_count: type_table.items.len(),
        rep_type_count: rep_type_table.items.len(),
    })
}

/// On-disk reader supporting O(log N) binary-search lookups without loading the full index.
pub struct IndexReader {
    file: File,
    entry_count: u32,
    records_offset: u64,
    string_pool_offset: u64,
    string_pool_len: u64,
    db_table: Vec<String>,
    type_table: Vec<String>,
    rep_type_table: Vec<String>,
}

impl IndexReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat {}: {}", path.display(), e))?
            .len();
        if file_len < HEADER_SIZE as u64 {
            return Err("index file is truncated (smaller than header)".to_string());
        }
        let mut header = [0u8; HEADER_SIZE];
        file.read_exact(&mut header)
            .map_err(|e| format!("failed to read index header: {}", e))?;
        if &header[0..8] != MAGIC {
            return Err("invalid index magic (expected IPS6IDX1)".to_string());
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(format!("unsupported index version {}", version));
        }
        let entry_count = u32::from_le_bytes(header[12..16].try_into().unwrap());
        let db_table_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let type_table_offset = u64::from_le_bytes(header[24..32].try_into().unwrap());
        let rep_type_table_offset = u64::from_le_bytes(header[32..40].try_into().unwrap());
        let records_offset = u64::from_le_bytes(header[40..48].try_into().unwrap());
        let string_pool_offset = u64::from_le_bytes(header[48..56].try_into().unwrap());
        let total_len = u64::from_le_bytes(header[56..64].try_into().unwrap());

        if total_len != file_len {
            return Err(format!(
                "index file length mismatch: header={}, actual={}",
                total_len, file_len
            ));
        }
        let string_pool_len = total_len
            .checked_sub(string_pool_offset)
            .ok_or_else(|| "invalid string_pool_offset".to_string())?;

        let db_table = read_intern_table(&mut file, db_table_offset)?;
        let type_table = read_intern_table(&mut file, type_table_offset)?;
        let rep_type_table = read_intern_table(&mut file, rep_type_table_offset)?;

        Ok(Self {
            file,
            entry_count,
            records_offset,
            string_pool_offset,
            string_pool_len,
            db_table,
            type_table,
            rep_type_table,
        })
    }

    pub fn lookup(&mut self, acc: &str) -> Result<Option<Entry>> {
        let needle = acc.as_bytes();
        let mut lo: u32 = 0;
        let mut hi: u32 = self.entry_count;
        let mut rec_buf = [0u8; RECORD_SIZE];
        let mut key_buf = Vec::with_capacity(64);

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec_pos = self.records_offset + (mid as u64 * RECORD_SIZE as u64);
            self.file
                .seek(SeekFrom::Start(rec_pos))
                .map_err(|e| format!("seek error: {}", e))?;
            self.file
                .read_exact(&mut rec_buf)
                .map_err(|e| format!("read record error: {}", e))?;
            let rec = RawRecord::decode(&rec_buf);

            self.read_pool_bytes(rec.acc_off, rec.acc_len, &mut key_buf)?;
            match key_buf.as_slice().cmp(needle) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    return Ok(Some(self.materialize(&rec)?));
                }
            }
        }
        Ok(None)
    }

    fn read_pool_bytes(&mut self, off: u32, len: u16, buf: &mut Vec<u8>) -> Result<()> {
        let end = off as u64 + len as u64;
        if end > self.string_pool_len {
            return Err("corrupt index: string span out of bounds".to_string());
        }
        buf.resize(len as usize, 0);
        self.file
            .seek(SeekFrom::Start(self.string_pool_offset + off as u64))
            .map_err(|e| format!("seek pool error: {}", e))?;
        self.file
            .read_exact(buf)
            .map_err(|e| format!("read pool error: {}", e))?;
        Ok(())
    }

    fn read_opt_pool_string(&mut self, off: u32, len: u16) -> Result<Option<String>> {
        if off == NULL_OFFSET {
            return Ok(None);
        }
        let mut buf = Vec::new();
        self.read_pool_bytes(off, len, &mut buf)?;
        let s = String::from_utf8(buf)
            .map_err(|e| format!("corrupt index: invalid utf-8 string: {}", e))?;
        Ok(Some(s))
    }

    fn materialize(&mut self, rec: &RawRecord) -> Result<Entry> {
        let name = self.read_opt_pool_string(rec.name_off, rec.name_len)?;
        let description = self.read_opt_pool_string(rec.desc_off, rec.desc_len)?;
        let integrated = self.read_opt_pool_string(rec.int_off, rec.int_len)?;
        let entry_type = lookup_intern(&self.type_table, rec.type_id, "type")?;
        let representative_type =
            lookup_intern(&self.rep_type_table, rec.rep_type_id, "representative.type")?;
        let database = lookup_intern(&self.db_table, rec.db_id, "database")?;
        Ok(Entry {
            name,
            description,
            entry_type,
            integrated,
            representative_type,
            representative_index: rec.rep_index,
            database,
        })
    }
}

fn read_intern_table(file: &mut File, offset: u64) -> Result<Vec<String>> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek intern table error: {}", e))?;
    let mut count_buf = [0u8; 4];
    file.read_exact(&mut count_buf)
        .map_err(|e| format!("read intern count error: {}", e))?;
    let count = u32::from_le_bytes(count_buf) as usize;
    let mut items = Vec::with_capacity(count);
    let mut len_buf = [0u8; 2];
    for _ in 0..count {
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("read intern len error: {}", e))?;
        let len = u16::from_le_bytes(len_buf) as usize;
        let mut s_buf = vec![0u8; len];
        file.read_exact(&mut s_buf)
            .map_err(|e| format!("read intern string error: {}", e))?;
        let s = String::from_utf8(s_buf)
            .map_err(|e| format!("invalid utf-8 in intern table: {}", e))?;
        items.push(s);
    }
    Ok(items)
}

fn lookup_intern(table: &[String], id: u16, field: &str) -> Result<Option<String>> {
    if id == NULL_ID {
        return Ok(None);
    }
    table
        .get(id as usize)
        .cloned()
        .map(Some)
        .ok_or_else(|| format!("corrupt index: {} id {} out of range", field, id))
}

/// Entry lookup backend supporting a prebuilt `IPS6IDX1` file, an in-memory
/// fallback parsed from `entries.json`, or no InterPro entries (`interpro_dir == "-"`).
pub enum EntryIndex {
    None,
    File(IndexReader),
    Memory(HashMap<String, Entry>),
}

impl EntryIndex {
    pub fn lookup(&mut self, acc: &str) -> Result<Option<Entry>> {
        match self {
            Self::None => Ok(None),
            Self::File(reader) => reader.lookup(acc),
            Self::Memory(map) => Ok(map.get(acc).cloned()),
        }
    }

    /// Resolves an entry index for `add-xrefs`:
    /// - If `interpro_dir` is `None`, returns `EntryIndex::None`.
    /// - If `idx_path` is supplied and exists as a file, opens it as `IPS6IDX1`.
    /// - Otherwise checks `<interpro_dir>/entries.idx` (when `idx_path` is `None`).
    /// - If no `.idx` exists, falls back to reading `<interpro_dir>/entries.json` into memory.
    /// - Returns `EntryIndex::None` if neither file exists when `idx_path` is `None` (matching `ProcessXrefs.groovy`).
    pub fn open_with_fallback(
        idx_path: Option<&Path>,
        interpro_dir: Option<&Path>,
    ) -> Result<Self> {
        let Some(ipr_dir) = interpro_dir else {
            return Ok(Self::None);
        };
        if let Some(path) = idx_path {
            if path.is_file() {
                return Ok(Self::File(IndexReader::open(path)?));
            }
            let entries_json = ipr_dir.join("entries.json");
            if entries_json.is_file() {
                return Ok(Self::Memory(load_entries_json(&entries_json)?));
            }
            return Err(format!(
                "entries index '{}' not found and '{}' is absent",
                path.display(),
                entries_json.display()
            ));
        }
        let default_idx = ipr_dir.join("entries.idx");
        if default_idx.is_file() {
            return Ok(Self::File(IndexReader::open(&default_idx)?));
        }
        let entries_json = ipr_dir.join("entries.json");
        if entries_json.is_file() {
            return Ok(Self::Memory(load_entries_json(&entries_json)?));
        }
        Ok(Self::None)
    }

    pub fn mode_name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::File(_) => "idx",
            Self::Memory(_) => "entries.json",
        }
    }
}

/// Parses an InterPro `entries.json` file directly into memory for fallback lookups
/// when no prebuilt `entries.idx` is present or writable.
pub fn load_entries_json(input_path: &Path) -> Result<HashMap<String, Entry>> {
    let raw = std::fs::read(input_path)
        .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
    parse_entries_json(&raw)
}

pub fn parse_entries_json(raw: &[u8]) -> Result<HashMap<String, Entry>> {
    let mut cur = Cursor::new(raw);
    let mut map = HashMap::with_capacity(raw.len() / 200);
    let mut acc_buf = String::with_capacity(64);
    let mut key_buf = String::with_capacity(32);
    let mut val_buf = String::with_capacity(256);

    cur.expect_byte(b'{')?;
    cur.skip_ws();
    if !cur.eat_byte(b'}') {
        loop {
            cur.parse_string_into(&mut acc_buf)?;
            cur.expect_byte(b':')?;
            cur.expect_byte(b'{')?;

            let mut entry = Entry {
                name: None,
                description: None,
                entry_type: None,
                integrated: None,
                representative_type: None,
                representative_index: 0,
                database: None,
            };

            cur.skip_ws();
            if !cur.eat_byte(b'}') {
                loop {
                    cur.parse_string_into(&mut key_buf)?;
                    cur.expect_byte(b':')?;
                    match key_buf.as_str() {
                        "name" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                entry.name = Some(val_buf.clone());
                            }
                        }
                        "description" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                entry.description = Some(val_buf.clone());
                            }
                        }
                        "type" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                entry.entry_type = Some(val_buf.clone());
                            }
                        }
                        "integrated" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                entry.integrated = Some(val_buf.clone());
                            }
                        }
                        "database" => {
                            if cur.parse_opt_string_into(&mut val_buf)? {
                                entry.database = Some(val_buf.clone());
                            }
                        }
                        "representative" => {
                            cur.skip_ws();
                            if cur.peek() == Some(b'n') {
                                cur.parse_null()?;
                            } else {
                                cur.expect_byte(b'{')?;
                                cur.skip_ws();
                                if !cur.eat_byte(b'}') {
                                    let mut rkey = String::with_capacity(16);
                                    loop {
                                        cur.parse_string_into(&mut rkey)?;
                                        cur.expect_byte(b':')?;
                                        match rkey.as_str() {
                                            "type" => {
                                                if cur.parse_opt_string_into(&mut val_buf)? {
                                                    entry.representative_type =
                                                        Some(val_buf.clone());
                                                }
                                            }
                                            "index" => {
                                                let idx = cur.parse_u32()?;
                                                entry.representative_index = u16::try_from(idx)
                                                    .map_err(|_| {
                                                        format!(
                                                            "representative.index {} exceeds u16",
                                                            idx
                                                        )
                                                    })?;
                                            }
                                            _ => cur.skip_value()?,
                                        }
                                        if cur.eat_byte(b',') {
                                            continue;
                                        }
                                        cur.expect_byte(b'}')?;
                                        break;
                                    }
                                }
                            }
                        }
                        _ => cur.skip_value()?,
                    }
                    if cur.eat_byte(b',') {
                        continue;
                    }
                    cur.expect_byte(b'}')?;
                    break;
                }
            }

            map.insert(acc_buf.clone(), entry);
            if cur.eat_byte(b',') {
                continue;
            }
            cur.expect_byte(b'}')?;
            break;
        }
    }
    Ok(map)
}

/// Formats a batch lookup result as a single JSON object.
pub fn format_lookup_json(results: &[(String, Option<Entry>)]) -> String {
    let mut out = String::with_capacity(results.len() * 180 + 2);
    out.push('{');
    for (i, (acc, entry)) in results.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_json_string(&mut out, acc);
        out.push_str(": ");
        match entry {
            Some(e) => out.push_str(&e.to_json()),
            None => out.push_str("null"),
        }
    }
    out.push('}');
    out
}

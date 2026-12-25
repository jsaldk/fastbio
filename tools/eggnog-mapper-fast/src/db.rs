use crate::sha256::{fnv1a64, sha256_hex};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

pub const ENMX_MAGIC: &[u8; 8] = b"ENMX0001";
pub const UPSTREAM_VERSION_PIN: &str = "2.1.5";
pub const UPSTREAM_COMMIT_PIN: &str = "a3b56b5";
pub const DEFAULT_DB_VERSION_PIN: &str = "5.0.2";

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub offset: u32,
    pub len: u32,
}

impl Span {
    pub const EMPTY: Span = Span { offset: 0, len: 0 };
}

#[derive(Clone, Copy, Debug)]
pub struct ProtRecord {
    pub name: Span,
    pub ogs: Span,
    pub orthoindex: Span,
    pub fields: [Span; 13],
}

#[derive(Clone, Copy, Debug)]
pub struct OgRecord {
    pub og: Span,
    pub level: Span,
    pub name: Span,
    pub description: Span,
    pub cog_categories: Span,
}

#[derive(Clone, Copy, Debug)]
pub struct EventRecord {
    pub id: u64,
    pub level: Span,
    pub side1: Span,
    pub side2: Span,
}

pub struct AnnotIndex {
    pub db_version: String,
    pub content_sha256: String,
    strings: Vec<u8>,
    prots: Vec<ProtRecord>,
    prot_hash_table: Vec<u32>,
    ogs: Vec<OgRecord>,
    events: Vec<EventRecord>,
    taxa: HashMap<String, String>,
}

const EMPTY_SLOT: u32 = u32::MAX;

impl AnnotIndex {
    #[inline]
    pub fn str_at(&self, s: Span) -> &str {
        if s.len == 0 {
            return "";
        }
        let start = s.offset as usize;
        let end = start + s.len as usize;
        std::str::from_utf8(&self.strings[start..end]).unwrap_or("")
    }

    pub fn prot_count(&self) -> usize {
        self.prots.len()
    }

    pub fn og_count(&self) -> usize {
        self.ogs.len()
    }

    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    pub fn get_prot(&self, name: &str) -> Option<&ProtRecord> {
        if self.prot_hash_table.is_empty() {
            return None;
        }
        let mask = self.prot_hash_table.len() - 1;
        let mut slot = (fnv1a64(name.as_bytes()) as usize) & mask;
        loop {
            let idx = self.prot_hash_table[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            let rec = &self.prots[idx as usize];
            if self.str_at(rec.name) == name {
                return Some(rec);
            }
            slot = (slot + 1) & mask;
        }
    }

    pub fn get_og(&self, og: &str, level: &str) -> Option<&OgRecord> {
        self.ogs
            .binary_search_by(|r| {
                self.str_at(r.og)
                    .cmp(og)
                    .then_with(|| self.str_at(r.level).cmp(level))
            })
            .ok()
            .map(|i| &self.ogs[i])
    }

    pub fn iter_events_by_id(&self, id: u64) -> impl Iterator<Item = &EventRecord> {
        let start = self.events.partition_point(|e| e.id < id);
        self.events[start..].iter().take_while(move |e| e.id == id)
    }

    pub fn tax_name(&self, taxid: &str) -> Option<&str> {
        self.taxa.get(taxid).map(|s| s.as_str())
    }

    pub fn from_tsv_dir(dir: &Path) -> Result<Self, String> {
        let prots_path = dir.join("prots.tsv");
        let og_path = dir.join("og.tsv");
        let events_path = dir.join("events.tsv");
        let version_path = dir.join("version.txt");
        let taxa_path = dir.join("taxa.tsv");

        let db_version = if version_path.is_file() {
            fs::read_to_string(&version_path)
                .map_err(|e| format!("failed to read {}: {e}", version_path.display()))?
                .trim()
                .to_string()
        } else {
            DEFAULT_DB_VERSION_PIN.to_string()
        };

        let mut strings = Vec::new();
        let mut prots = Vec::new();
        let mut ogs = Vec::new();
        let mut events = Vec::new();
        let mut taxa = HashMap::new();

        let intern = |pool: &mut Vec<u8>, val: &str| -> Result<Span, String> {
            let trimmed = val.trim();
            if trimmed.is_empty() || trimmed == "-" {
                return Ok(Span::EMPTY);
            }
            let offset = u32::try_from(pool.len())
                .map_err(|_| "string pool exceeded u32 offset limit".to_string())?;
            let len = u32::try_from(trimmed.len())
                .map_err(|_| "string token exceeded u32 length limit".to_string())?;
            pool.extend_from_slice(trimmed.as_bytes());
            Ok(Span { offset, len })
        };

        // prots.tsv:
        // name ogs orthoindex pname gos ec ko pathway module reaction rclass brite tc cazy bigg pfam
        let prots_file = File::open(&prots_path)
            .map_err(|e| format!("failed to open {}: {e}", prots_path.display()))?;
        for (lineno, line_res) in BufReader::new(prots_file).lines().enumerate() {
            let line = line_res
                .map_err(|e| format!("read error in {}:{}: {e}", prots_path.display(), lineno + 1))?;
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 16 {
                return Err(format!(
                    "{}:{}: expected >= 16 tab columns, got {}",
                    prots_path.display(),
                    lineno + 1,
                    cols.len()
                ));
            }
            let name = intern(&mut strings, cols[0])?;
            let ogs_span = intern(&mut strings, cols[1])?;
            let orthoindex = intern(&mut strings, cols[2])?;
            let mut fields = [Span::EMPTY; 13];
            for (i, dst) in fields.iter_mut().enumerate() {
                *dst = intern(&mut strings, cols[3 + i])?;
            }
            prots.push(ProtRecord {
                name,
                ogs: ogs_span,
                orthoindex,
                fields,
            });
        }

        // og.tsv: og level nm description COG_categories
        if og_path.is_file() {
            let f = File::open(&og_path)
                .map_err(|e| format!("failed to open {}: {e}", og_path.display()))?;
            for (lineno, line_res) in BufReader::new(f).lines().enumerate() {
                let line = line_res
                    .map_err(|e| format!("read error in {}:{}: {e}", og_path.display(), lineno + 1))?;
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 5 {
                    return Err(format!(
                        "{}:{}: expected >= 5 tab columns, got {}",
                        og_path.display(),
                        lineno + 1,
                        cols.len()
                    ));
                }
                ogs.push(OgRecord {
                    og: intern(&mut strings, cols[0])?,
                    level: intern(&mut strings, cols[1])?,
                    name: intern(&mut strings, cols[2])?,
                    description: intern(&mut strings, cols[3])?,
                    cog_categories: intern(&mut strings, cols[4])?,
                });
            }
        }

        // events.tsv: id level side1 side2
        if events_path.is_file() {
            let f = File::open(&events_path)
                .map_err(|e| format!("failed to open {}: {e}", events_path.display()))?;
            for (lineno, line_res) in BufReader::new(f).lines().enumerate() {
                let line = line_res.map_err(|e| {
                    format!("read error in {}:{}: {e}", events_path.display(), lineno + 1)
                })?;
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 4 {
                    return Err(format!(
                        "{}:{}: expected >= 4 tab columns, got {}",
                        events_path.display(),
                        lineno + 1,
                        cols.len()
                    ));
                }
                let id = cols[0].trim().parse::<u64>().map_err(|e| {
                    format!(
                        "{}:{}: invalid event id '{}': {e}",
                        events_path.display(),
                        lineno + 1,
                        cols[0]
                    )
                })?;
                events.push(EventRecord {
                    id,
                    level: intern(&mut strings, cols[1])?,
                    side1: intern(&mut strings, cols[2])?,
                    side2: intern(&mut strings, cols[3])?,
                });
            }
        }

        // optional taxa.tsv: taxid name
        if taxa_path.is_file() {
            let f = File::open(&taxa_path)
                .map_err(|e| format!("failed to open {}: {e}", taxa_path.display()))?;
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((tid, name)) = line.split_once('\t') {
                    taxa.insert(tid.trim().to_string(), name.trim().to_string());
                }
            }
        }

        // Deterministic sort orders
        prots.sort_by(|a, b| {
            let sa = std::str::from_utf8(&strings[a.name.offset as usize..(a.name.offset + a.name.len) as usize]).unwrap_or("");
            let sb = std::str::from_utf8(&strings[b.name.offset as usize..(b.name.offset + b.name.len) as usize]).unwrap_or("");
            sa.cmp(sb)
        });
        ogs.sort_by(|a, b| {
            let oa = std::str::from_utf8(&strings[a.og.offset as usize..(a.og.offset + a.og.len) as usize]).unwrap_or("");
            let ob = std::str::from_utf8(&strings[b.og.offset as usize..(b.og.offset + b.og.len) as usize]).unwrap_or("");
            let la = std::str::from_utf8(&strings[a.level.offset as usize..(a.level.offset + a.level.len) as usize]).unwrap_or("");
            let lb = std::str::from_utf8(&strings[b.level.offset as usize..(b.level.offset + b.level.len) as usize]).unwrap_or("");
            oa.cmp(ob).then_with(|| la.cmp(lb))
        });
        events.sort_by(|a, b| {
            a.id.cmp(&b.id).then_with(|| {
                let la = std::str::from_utf8(&strings[a.level.offset as usize..(a.level.offset + a.level.len) as usize]).unwrap_or("");
                let lb = std::str::from_utf8(&strings[b.level.offset as usize..(b.level.offset + b.level.len) as usize]).unwrap_or("");
                la.cmp(lb)
            })
        });

        let prot_hash_table = build_prot_hash_table(&strings, &prots);
        let payload = serialize_payload(&db_version, &strings, &prots, &ogs, &events, &taxa);
        let content_sha256 = sha256_hex(&payload);

        Ok(Self {
            db_version,
            content_sha256,
            strings,
            prots,
            prot_hash_table,
            ogs,
            events,
            taxa,
        })
    }

    pub fn save_enmx(&self, path: &Path) -> Result<(), String> {
        let payload = serialize_payload(
            &self.db_version,
            &self.strings,
            &self.prots,
            &self.ogs,
            &self.events,
            &self.taxa,
        );
        let digest = sha256_hex(&payload);
        let mut f = File::create(path)
            .map_err(|e| format!("failed to create index {}: {e}", path.display()))?;
        f.write_all(ENMX_MAGIC)
            .and_then(|_| f.write_all(digest.as_bytes()))
            .and_then(|_| f.write_all(&payload))
            .map_err(|e| format!("failed to write index {}: {e}", path.display()))?;
        Ok(())
    }

    pub fn load_enmx(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read index {}: {e}", path.display()))?;
        if bytes.len() < 8 + 64 {
            return Err(format!("truncated index file: {}", path.display()));
        }
        if &bytes[..8] != ENMX_MAGIC {
            return Err(format!("invalid ENMX magic in {}", path.display()));
        }
        let expected_sha = std::str::from_utf8(&bytes[8..72])
            .map_err(|_| format!("invalid checksum header in {}", path.display()))?
            .to_string();
        let payload = &bytes[72..];
        let actual_sha = sha256_hex(payload);
        if actual_sha != expected_sha {
            return Err(format!(
                "index SHA-256 mismatch in {}: expected {expected_sha}, got {actual_sha}",
                path.display()
            ));
        }

        let mut c = Cursor::new(payload);
        let db_version = c.read_string()?;
        let strings_len = c.read_u32()? as usize;
        let strings = c.read_bytes(strings_len)?.to_vec();

        let prot_count = c.read_u32()? as usize;
        let mut prots = Vec::with_capacity(prot_count);
        for _ in 0..prot_count {
            let name = c.read_span()?;
            let ogs = c.read_span()?;
            let orthoindex = c.read_span()?;
            let mut fields = [Span::EMPTY; 13];
            for slot in &mut fields {
                *slot = c.read_span()?;
            }
            prots.push(ProtRecord {
                name,
                ogs,
                orthoindex,
                fields,
            });
        }

        let og_count = c.read_u32()? as usize;
        let mut ogs = Vec::with_capacity(og_count);
        for _ in 0..og_count {
            ogs.push(OgRecord {
                og: c.read_span()?,
                level: c.read_span()?,
                name: c.read_span()?,
                description: c.read_span()?,
                cog_categories: c.read_span()?,
            });
        }

        let event_count = c.read_u32()? as usize;
        let mut events = Vec::with_capacity(event_count);
        for _ in 0..event_count {
            events.push(EventRecord {
                id: c.read_u64()?,
                level: c.read_span()?,
                side1: c.read_span()?,
                side2: c.read_span()?,
            });
        }

        let taxa_count = c.read_u32()? as usize;
        let mut taxa = HashMap::with_capacity(taxa_count);
        for _ in 0..taxa_count {
            let k = c.read_string()?;
            let v = c.read_string()?;
            taxa.insert(k, v);
        }

        let prot_hash_table = build_prot_hash_table(&strings, &prots);
        Ok(Self {
            db_version,
            content_sha256: expected_sha,
            strings,
            prots,
            prot_hash_table,
            ogs,
            events,
            taxa,
        })
    }
}

fn build_prot_hash_table(strings: &[u8], prots: &[ProtRecord]) -> Vec<u32> {
    if prots.is_empty() {
        return Vec::new();
    }
    let cap = (prots.len() * 2).next_power_of_two().max(16);
    let mut table = vec![EMPTY_SLOT; cap];
    let mask = cap - 1;
    for (i, rec) in prots.iter().enumerate() {
        let s = &strings[rec.name.offset as usize..(rec.name.offset + rec.name.len) as usize];
        let mut slot = (fnv1a64(s) as usize) & mask;
        while table[slot] != EMPTY_SLOT {
            slot = (slot + 1) & mask;
        }
        table[slot] = i as u32;
    }
    table
}

fn write_span(out: &mut Vec<u8>, s: Span) {
    out.extend_from_slice(&s.offset.to_le_bytes());
    out.extend_from_slice(&s.len.to_le_bytes());
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn serialize_payload(
    db_version: &str,
    strings: &[u8],
    prots: &[ProtRecord],
    ogs: &[OgRecord],
    events: &[EventRecord],
    taxa: &HashMap<String, String>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(strings.len() + prots.len() * 128 + ogs.len() * 40 + events.len() * 32 + 64);
    write_string(&mut out, db_version);
    out.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    out.extend_from_slice(strings);

    out.extend_from_slice(&(prots.len() as u32).to_le_bytes());
    for p in prots {
        write_span(&mut out, p.name);
        write_span(&mut out, p.ogs);
        write_span(&mut out, p.orthoindex);
        for &f in &p.fields {
            write_span(&mut out, f);
        }
    }

    out.extend_from_slice(&(ogs.len() as u32).to_le_bytes());
    for o in ogs {
        write_span(&mut out, o.og);
        write_span(&mut out, o.level);
        write_span(&mut out, o.name);
        write_span(&mut out, o.description);
        write_span(&mut out, o.cog_categories);
    }

    out.extend_from_slice(&(events.len() as u32).to_le_bytes());
    for e in events {
        out.extend_from_slice(&e.id.to_le_bytes());
        write_span(&mut out, e.level);
        write_span(&mut out, e.side1);
        write_span(&mut out, e.side2);
    }

    let mut taxa_sorted: Vec<(&str, &str)> = taxa.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    taxa_sorted.sort_by(|a, b| a.0.cmp(b.0));
    out.extend_from_slice(&(taxa_sorted.len() as u32).to_le_bytes());
    for (k, v) in taxa_sorted {
        write_string(&mut out, k);
        write_string(&mut out, v);
    }
    out
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "index offset overflow".to_string())?;
        if end > self.data.len() {
            return Err("unexpected EOF in ENMX index".to_string());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_span(&mut self) -> Result<Span, String> {
        Ok(Span {
            offset: self.read_u32()?,
            len: self.read_u32()?,
        })
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b)
            .map(|s| s.to_string())
            .map_err(|e| format!("invalid utf-8 in ENMX index: {e}"))
    }
}

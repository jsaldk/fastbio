use std::io;

use rustc_hash::FxHashMap;

use crate::simd::{find_first_tabs, parse_u64_fast};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderValType {
    Integer,
    Float,
    Flag,
    Character,
    String,
}

impl HeaderValType {
    pub fn from_str(s: &str) -> Self {
        match s {
            "Integer" => Self::Integer,
            "Float" => Self::Float,
            "Flag" => Self::Flag,
            "Character" => Self::Character,
            _ => Self::String,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContigDef {
    pub id: String,
    pub length: Option<u64>,
    pub idx: usize,
}

#[derive(Clone, Debug)]
pub struct TagDef {
    pub id: String,
    pub number: String,
    pub ty: HeaderValType,
    pub bcf_idx: u32,
}

#[derive(Clone, Debug)]
pub struct VcfHeader {
    pub meta_lines: Vec<String>,
    pub samples: Vec<String>,
    pub sample_map: FxHashMap<String, usize>,
    pub contigs: Vec<ContigDef>,
    pub contig_map: FxHashMap<String, usize>,
    /// Unified BCF ID dictionary (`BCF_DT_ID`): index -> name (PASS is always index 0).
    pub id_dict: Vec<String>,
    pub id_to_idx: FxHashMap<String, u32>,
    pub filters: FxHashMap<String, u32>,
    pub infos: FxHashMap<String, TagDef>,
    pub formats: FxHashMap<String, TagDef>,
}

impl VcfHeader {
    pub fn new_empty() -> Self {
        let mut h = Self {
            meta_lines: Vec::new(),
            samples: Vec::new(),
            sample_map: FxHashMap::default(),
            contigs: Vec::new(),
            contig_map: FxHashMap::default(),
            id_dict: Vec::new(),
            id_to_idx: FxHashMap::default(),
            filters: FxHashMap::default(),
            infos: FxHashMap::default(),
            formats: FxHashMap::default(),
        };
        h.ensure_id_idx("PASS", Some(0));
        h.filters.insert("PASS".to_string(), 0);
        h
    }

    pub fn parse_from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 VCF header"))?;
        Self::parse_from_str(text)
    }

    pub fn parse_from_str(text: &str) -> io::Result<Self> {
        let mut h = Self::new_empty();
        let mut saw_chrom_line = false;
        let mut deferred_tags: Vec<(TagKind, String, String, HeaderValType, Option<u32>)> = Vec::new();
        let mut deferred_contigs: Vec<(String, Option<u64>, Option<usize>)> = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if line.starts_with("##") {
                h.meta_lines.push(line.to_string());
                if let Some(rest) = line.strip_prefix("##contig=<").and_then(|s| s.strip_suffix('>')) {
                    let kv = parse_structured_meta(rest);
                    if let Some(id) = kv.get("ID") {
                        let len = kv.get("length").and_then(|v| v.parse::<u64>().ok());
                        let idx = kv.get("IDX").and_then(|v| v.parse::<usize>().ok());
                        deferred_contigs.push((id.clone(), len, idx));
                    }
                } else if let Some(rest) = line.strip_prefix("##FILTER=<").and_then(|s| s.strip_suffix('>')) {
                    let kv = parse_structured_meta(rest);
                    if let Some(id) = kv.get("ID") {
                        let idx = kv.get("IDX").and_then(|v| v.parse::<u32>().ok());
                        deferred_tags.push((TagKind::Filter, id.clone(), "0".into(), HeaderValType::Flag, idx));
                    }
                } else if let Some(rest) = line.strip_prefix("##INFO=<").and_then(|s| s.strip_suffix('>')) {
                    let kv = parse_structured_meta(rest);
                    if let Some(id) = kv.get("ID") {
                        let num = kv.get("Number").cloned().unwrap_or_else(|| ".".into());
                        let ty = kv.get("Type").map(|s| HeaderValType::from_str(s)).unwrap_or(HeaderValType::String);
                        let idx = kv.get("IDX").and_then(|v| v.parse::<u32>().ok());
                        deferred_tags.push((TagKind::Info, id.clone(), num, ty, idx));
                    }
                } else if let Some(rest) = line.strip_prefix("##FORMAT=<").and_then(|s| s.strip_suffix('>')) {
                    let kv = parse_structured_meta(rest);
                    if let Some(id) = kv.get("ID") {
                        let num = kv.get("Number").cloned().unwrap_or_else(|| ".".into());
                        let ty = kv.get("Type").map(|s| HeaderValType::from_str(s)).unwrap_or(HeaderValType::String);
                        let idx = kv.get("IDX").and_then(|v| v.parse::<u32>().ok());
                        deferred_tags.push((TagKind::Format, id.clone(), num, ty, idx));
                    }
                }
            } else if line.starts_with("#CHROM") {
                saw_chrom_line = true;
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 8 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "malformed #CHROM header line (fewer than 8 columns)",
                    ));
                }
                if cols.len() >= 10 {
                    for (i, &s) in cols[9..].iter().enumerate() {
                        h.sample_map.insert(s.to_string(), i);
                        h.samples.push(s.to_string());
                    }
                }
                break;
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "VCF missing #CHROM header line before records",
                ));
            }
        }

        if !saw_chrom_line {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "VCF missing #CHROM header line",
            ));
        }

        // First register entries that explicitly have IDX=
        for (id, len, idx_opt) in &deferred_contigs {
            if let Some(idx) = *idx_opt {
                h.register_contig_at(id, *len, idx);
            }
        }
        for (id, len, idx_opt) in &deferred_contigs {
            if idx_opt.is_none() {
                h.ensure_contig(id, *len);
            }
        }

        for (kind, id, num, ty, idx_opt) in &deferred_tags {
            if let Some(idx) = *idx_opt {
                let actual = h.ensure_id_idx(id, Some(idx));
                h.insert_tag(*kind, id, num, *ty, actual);
            }
        }
        for (kind, id, num, ty, idx_opt) in &deferred_tags {
            if idx_opt.is_none() {
                let actual = h.ensure_id_idx(id, None);
                h.insert_tag(*kind, id, num, *ty, actual);
            }
        }

        Ok(h)
    }

    fn insert_tag(&mut self, kind: TagKind, id: &str, num: &str, ty: HeaderValType, idx: u32) {
        match kind {
            TagKind::Filter => {
                self.filters.insert(id.to_string(), idx);
            }
            TagKind::Info => {
                self.infos.insert(
                    id.to_string(),
                    TagDef {
                        id: id.to_string(),
                        number: num.to_string(),
                        ty,
                        bcf_idx: idx,
                    },
                );
            }
            TagKind::Format => {
                self.formats.insert(
                    id.to_string(),
                    TagDef {
                        id: id.to_string(),
                        number: num.to_string(),
                        ty,
                        bcf_idx: idx,
                    },
                );
            }
        }
    }

    pub fn ensure_id_idx(&mut self, id: &str, requested: Option<u32>) -> u32 {
        if let Some(&existing) = self.id_to_idx.get(id) {
            return existing;
        }
        let idx = match requested {
            Some(r) => {
                let ru = r as usize;
                if self.id_dict.len() <= ru {
                    self.id_dict.resize(ru + 1, String::new());
                }
                if self.id_dict[ru].is_empty() {
                    self.id_dict[ru] = id.to_string();
                    r
                } else {
                    let next = self.id_dict.len() as u32;
                    self.id_dict.push(id.to_string());
                    next
                }
            }
            None => {
                let next = self.id_dict.len() as u32;
                self.id_dict.push(id.to_string());
                next
            }
        };
        self.id_to_idx.insert(id.to_string(), idx);
        idx
    }

    fn register_contig_at(&mut self, id: &str, length: Option<u64>, idx: usize) {
        if self.contig_map.contains_key(id) {
            return;
        }
        if self.contigs.len() <= idx {
            self.contigs.resize(
                idx + 1,
                ContigDef {
                    id: String::new(),
                    length: None,
                    idx: 0,
                },
            );
        }
        if self.contigs[idx].id.is_empty() {
            self.contigs[idx] = ContigDef {
                id: id.to_string(),
                length,
                idx,
            };
            self.contig_map.insert(id.to_string(), idx);
        } else {
            self.ensure_contig(id, length);
        }
    }

    pub fn ensure_contig(&mut self, id: &str, length: Option<u64>) -> usize {
        if let Some(&idx) = self.contig_map.get(id) {
            if self.contigs[idx].length.is_none() && length.is_some() {
                self.contigs[idx].length = length;
            }
            return idx;
        }
        let idx = self.contigs.len();
        self.contigs.push(ContigDef {
            id: id.to_string(),
            length,
            idx,
        });
        self.contig_map.insert(id.to_string(), idx);
        idx
    }

    pub fn add_contig_meta(&mut self, id: &str, length: Option<u64>) -> usize {
        let existed = self.contig_map.contains_key(id);
        let idx = self.ensure_contig(id, length);
        if !existed {
            let line = match length {
                Some(l) => format!("##contig=<ID={},length={}>", id, l),
                None => format!("##contig=<ID={}>", id),
            };
            self.meta_lines.push(line);
        }
        idx
    }

    pub fn add_filter_meta(&mut self, id: &str, desc: &str) {
        if !self.filters.contains_key(id) {
            let idx = self.ensure_id_idx(id, None);
            self.filters.insert(id.to_string(), idx);
            self.meta_lines
                .push(format!("##FILTER=<ID={},Description=\"{}\">", id, desc));
        }
    }

    pub fn add_info_meta(&mut self, id: &str, number: &str, ty: &str, desc: &str) {
        if !self.infos.contains_key(id) {
            let idx = self.ensure_id_idx(id, None);
            self.insert_tag(TagKind::Info, id, number, HeaderValType::from_str(ty), idx);
            self.meta_lines.push(format!(
                "##INFO=<ID={},Number={},Type={},Description=\"{}\">",
                id, number, ty, desc
            ));
        }
    }

    pub fn add_format_meta(&mut self, id: &str, number: &str, ty: &str, desc: &str) {
        if !self.formats.contains_key(id) {
            let idx = self.ensure_id_idx(id, None);
            self.insert_tag(TagKind::Format, id, number, HeaderValType::from_str(ty), idx);
            self.meta_lines.push(format!(
                "##FORMAT=<ID={},Number={},Type={},Description=\"{}\">",
                id, number, ty, desc
            ));
        }
    }

    pub fn append_version_lines(&mut self, cmd_name: &str, args: &[String]) {
        self.meta_lines
            .push(format!("##bcftools_{}Version=1.13+htslib-1.13+ds", cmd_name));
        let joined = args.join(" ");
        self.meta_lines
            .push(format!("##bcftools_{}Command={}", cmd_name, joined));
    }

    pub fn subset_samples(&self, indices: &[usize]) -> Self {
        let mut h = self.clone();
        h.samples = indices.iter().map(|&i| self.samples[i].clone()).collect();
        h.sample_map.clear();
        for (new_i, s) in h.samples.iter().enumerate() {
            h.sample_map.insert(s.clone(), new_i);
        }
        h
    }

    pub fn drop_samples(&self) -> Self {
        let mut h = self.clone();
        h.samples.clear();
        h.sample_map.clear();
        h.meta_lines.retain(|l| !l.starts_with("##FORMAT=<"));
        h
    }

    /// Format header as VCF text (always ends with `\n`, stripping BCF `IDX=` tags).
    pub fn to_vcf_string(&self) -> String {
        let mut out = String::with_capacity(self.meta_lines.len() * 64 + 128);
        for line in &self.meta_lines {
            if let Some(stripped) = strip_bcf_idx_attr(line) {
                out.push_str(&stripped);
            } else {
                out.push_str(line);
            }
            out.push('\n');
        }
        out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO");
        if !self.samples.is_empty() {
            out.push_str("\tFORMAT");
            for s in &self.samples {
                out.push('\t');
                out.push_str(s);
            }
        }
        out.push('\n');
        out
    }

    /// Format header for BCF v2.2 (ensures `##FILTER=<ID=PASS,...>` exists so IDX=0 is PASS).
    pub fn to_bcf_header_string(&self) -> String {
        let mut out = String::with_capacity(self.meta_lines.len() * 64 + 256);
        let has_pass = self
            .meta_lines
            .iter()
            .any(|l| l.starts_with("##FILTER=<ID=PASS,") || l.starts_with("##FILTER=<ID=PASS>"));
        let mut inserted_pass = has_pass;
        for line in &self.meta_lines {
            out.push_str(line);
            out.push('\n');
            if !inserted_pass && line.starts_with("##fileformat=") {
                out.push_str("##FILTER=<ID=PASS,Description=\"All filters passed\">\n");
                inserted_pass = true;
            }
        }
        if !inserted_pass {
            out.push_str("##FILTER=<ID=PASS,Description=\"All filters passed\">\n");
        }
        out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO");
        if !self.samples.is_empty() {
            out.push_str("\tFORMAT");
            for s in &self.samples {
                out.push('\t');
                out.push_str(s);
            }
        }
        out.push('\n');
        out
    }

    pub fn contig_index(&self, chrom: &[u8]) -> Option<usize> {
        let s = std::str::from_utf8(chrom).ok()?;
        self.contig_map.get(s).copied()
    }
}

#[derive(Clone, Copy)]
enum TagKind {
    Filter,
    Info,
    Format,
}

fn strip_bcf_idx_attr(line: &str) -> Option<String> {
    if !line.starts_with("##") || !line.ends_with('>') {
        return None;
    }
    let idx_pos = line.rfind(",IDX=")?;
    let num_part = &line[idx_pos + 5..line.len() - 1];
    if !num_part.is_empty() && num_part.bytes().all(|b| b.is_ascii_digit()) {
        let mut s = String::with_capacity(line.len() - (line.len() - 1 - idx_pos));
        s.push_str(&line[..idx_pos]);
        s.push('>');
        return Some(s);
    }
    None
}

/// Parse key=value pairs inside `##INFO=<...>`, respecting quoted strings.
pub fn parse_structured_meta(s: &str) -> FxHashMap<String, String> {
    let mut map = FxHashMap::default();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && bytes[i] != b',' {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            i += 1;
            continue;
        }
        let key = &s[key_start..i];
        i += 1; // skip '='
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let mut v = String::new();
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    v.push(bytes[i + 1] as char);
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    v.push(bytes[i] as char);
                    i += 1;
                }
            }
            if i < bytes.len() && bytes[i] == b',' {
                i += 1;
            }
            v
        } else {
            let val_start = i;
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            let v = s[val_start..i].to_string();
            if i < bytes.len() && bytes[i] == b',' {
                i += 1;
            }
            v
        };
        map.insert(key.to_string(), val);
    }
    map
}

/// Zero-copy view over a single text VCF record line (without trailing `\r\n`).
#[derive(Clone, Copy, Debug)]
pub struct VcfLineView<'a> {
    pub raw: &'a [u8],
    pub chrom: &'a [u8],
    pub pos_bytes: &'a [u8],
    pub pos: u64, // 1-based VCF POS
    pub id: &'a [u8],
    pub ref_allele: &'a [u8],
    pub alt: &'a [u8],
    pub qual: &'a [u8],
    pub filter: &'a [u8],
    pub info: &'a [u8],
    pub format: Option<&'a [u8]>,
    pub samples_slice: Option<&'a [u8]>, // everything after FORMAT\t
}

impl<'a> VcfLineView<'a> {
    #[inline]
    pub fn parse(line: &'a [u8]) -> io::Result<Self> {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        let (tabs, ntabs) = find_first_tabs::<9>(line);
        if ntabs < 7 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "malformed VCF record (fewer than 8 tab-separated columns)",
            ));
        }
        let chrom = &line[..tabs[0]];
        let pos_bytes = &line[tabs[0] + 1..tabs[1]];
        let pos = parse_u64_fast(pos_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid VCF POS integer")
        })?;
        let id = &line[tabs[1] + 1..tabs[2]];
        let ref_allele = &line[tabs[2] + 1..tabs[3]];
        let alt = &line[tabs[3] + 1..tabs[4]];
        let qual = &line[tabs[4] + 1..tabs[5]];
        let filter = &line[tabs[5] + 1..tabs[6]];
        let (info, format, samples_slice) = if ntabs == 7 {
            (&line[tabs[6] + 1..], None, None)
        } else if ntabs == 8 {
            (
                &line[tabs[6] + 1..tabs[7]],
                Some(&line[tabs[7] + 1..]),
                None,
            )
        } else {
            (
                &line[tabs[6] + 1..tabs[7]],
                Some(&line[tabs[7] + 1..tabs[8]]),
                Some(&line[tabs[8] + 1..]),
            )
        };
        Ok(Self {
            raw: line,
            chrom,
            pos_bytes,
            pos,
            id,
            ref_allele,
            alt,
            qual,
            filter,
            info,
            format,
            samples_slice,
        })
    }

    /// Reference end position (1-based inclusive), respecting INFO/END if larger than `pos + ref.len() - 1`.
    #[inline]
    pub fn end_pos(&self) -> u64 {
        let default_end = self.pos + (self.ref_allele.len().max(1) as u64) - 1;
        if let Some(Some(end_bytes)) = crate::simd::info_field_lookup(self.info, b"END") {
            if let Some(e) = parse_u64_fast(end_bytes) {
                if e >= self.pos {
                    return e;
                }
            }
        }
        default_end
    }
}

/// Bitflags for variant allele classification (matching `bcftools` variant types).
pub const VTYPE_REF: u8 = 0;
pub const VTYPE_SNP: u8 = 1 << 0;
pub const VTYPE_MNP: u8 = 1 << 1;
pub const VTYPE_INDEL: u8 = 1 << 2;
pub const VTYPE_OTHER: u8 = 1 << 3;
pub const VTYPE_BND: u8 = 1 << 4;
pub const VTYPE_OVERLAP: u8 = 1 << 5;

/// Classify a single `(ref_allele, alt_allele)` pair matching `bcftools 1.13` semantics.
/// Returns `(vtype_bit, indel_len, snp_ref_base, snp_alt_base)`.
#[inline]
pub fn classify_allele(ref_a: &[u8], alt_a: &[u8]) -> (u8, i32, u8, u8) {
    if alt_a.is_empty() || alt_a == b"." {
        return (VTYPE_REF, 0, 0, 0);
    }
    if alt_a == b"*" {
        return (VTYPE_OVERLAP, 0, 0, 0);
    }
    if alt_a[0] == b'<' || alt_a[alt_a.len() - 1] == b'>' {
        return (VTYPE_OTHER, 0, 0, 0);
    }
    if memchr::memchr2(b'[', b']', alt_a).is_some() {
        return (VTYPE_BND, 0, 0, 0);
    }
    // Check for identical
    if ref_a.len() == alt_a.len() {
        if ref_a.len() == 1 {
            let r = ref_a[0].to_ascii_uppercase();
            let a = alt_a[0].to_ascii_uppercase();
            if r == a {
                return (VTYPE_REF, 0, 0, 0);
            }
            if is_acgt(r) && is_acgt(a) {
                return (VTYPE_SNP, 0, r, a);
            }
            return (VTYPE_OTHER, 0, 0, 0);
        }
        // Multi-base same length: count differing positions
        let mut diffs = 0usize;
        let mut diff_pos = 0usize;
        for i in 0..ref_a.len() {
            if !ref_a[i].eq_ignore_ascii_case(&alt_a[i]) {
                diffs += 1;
                diff_pos = i;
            }
        }
        if diffs == 0 {
            return (VTYPE_REF, 0, 0, 0);
        }
        if diffs == 1 {
            let r = ref_a[diff_pos].to_ascii_uppercase();
            let a = alt_a[diff_pos].to_ascii_uppercase();
            if is_acgt(r) && is_acgt(a) {
                return (VTYPE_SNP, 0, r, a);
            }
            return (VTYPE_OTHER, 0, 0, 0);
        }
        return (VTYPE_MNP, 0, 0, 0);
    }

    // Different lengths: trim common suffix and prefix
    let mut r_end = ref_a.len();
    let mut a_end = alt_a.len();
    while r_end > 0 && a_end > 0 && ref_a[r_end - 1].eq_ignore_ascii_case(&alt_a[a_end - 1]) {
        r_end -= 1;
        a_end -= 1;
    }
    let mut start = 0usize;
    while start < r_end && start < a_end && ref_a[start].eq_ignore_ascii_case(&alt_a[start]) {
        start += 1;
    }
    let r_rem = r_end - start;
    let a_rem = a_end - start;
    if r_rem == 0 || a_rem == 0 {
        let ilen = (alt_a.len() as i32) - (ref_a.len() as i32);
        return (VTYPE_INDEL, ilen, 0, 0);
    }
    // Complex substitution (e.g., ACT -> TCGA)
    (VTYPE_OTHER, (alt_a.len() as i32) - (ref_a.len() as i32), 0, 0)
}

#[inline(always)]
pub fn is_acgt(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T')
}

/// Returns `Some(true)` for transition, `Some(false)` for transversion, `None` for non-ACGT or equal.
#[inline(always)]
pub fn is_transition(r: u8, a: u8) -> Option<bool> {
    let ru = r.to_ascii_uppercase();
    let au = a.to_ascii_uppercase();
    if ru == au || !is_acgt(ru) || !is_acgt(au) {
        return None;
    }
    Some(matches!(
        (ru, au),
        (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')
    ))
}

/// Substitution index `0..12` in exact `bcftools stats` ST order:
/// `A>C, A>G, A>T, C>A, C>G, C>T, G>A, G>C, G>T, T>A, T>C, T>G`.
#[inline(always)]
pub fn sub_type_index(r: u8, a: u8) -> Option<usize> {
    let ri = match r.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => return None,
    };
    let ai = match a.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => return None,
    };
    if ri == ai {
        return None;
    }
    let off = if ai > ri { ai - 1 } else { ai };
    Some(ri * 3 + off)
}

pub const SUB_TYPE_NAMES: [&str; 12] = [
    "A>C", "A>G", "A>T", "C>A", "C>G", "C>T", "G>A", "G>C", "G>T", "T>A", "T>C", "T>G",
];

/// Classify an entire site (possibly multiallelic). Returns `(type_mask, n_alt)`.
#[inline]
pub fn classify_site(ref_a: &[u8], alt_field: &[u8]) -> (u8, usize) {
    if alt_field.is_empty() || alt_field == b"." {
        return (VTYPE_REF, 0);
    }
    let mut mask = 0u8;
    let mut n_alt = 0usize;
    let mut start = 0usize;
    loop {
        let end = memchr::memchr(b',', &alt_field[start..])
            .map(|r| start + r)
            .unwrap_or(alt_field.len());
        let a = &alt_field[start..end];
        let (vt, _, _, _) = classify_allele(ref_a, a);
        mask |= vt;
        n_alt += 1;
        if end == alt_field.len() {
            break;
        }
        start = end + 1;
    }
    (mask, n_alt)
}

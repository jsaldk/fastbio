use crate::mmap::InputBuf;

/// Minimal clean-room read-only NCBI BLAST v4 database reader (`.pin/.phr/.psq` and `.nin/.nhr/.nsq`)
/// for resolving `BL_ORD_ID` OIDs in `Blast4-archive` files to exact IDs, titles, lengths, and sequences.
pub struct BlastDb {
    pub is_prot: bool,
    pub title: String,
    pub date: String,
    pub num_oids: u32,
    pub total_length: u64,
    hdr_offsets: Vec<u32>,
    seq_offsets: Vec<u32>,
    amb_offsets: Vec<u32>,
    phr: InputBuf,
    psq: InputBuf,
}

#[derive(Clone, Debug)]
pub struct DbSeqInfo {
    pub accver: String,
    pub seqid: String,
    pub acc: String,
    pub gi: u64,
    pub title: String,
    pub all_titles: String,
    pub all_seqids: String,
    pub all_accs: String,
    pub length: usize,
}

const NCBI_STDAA: &[u8; 28] = b"-ABCDEFGHIKLMNPQRSTVWXYZU*OJ";
const NCBI_2NA: &[u8; 4] = b"ACGT";
const NCBI_4NA: &[u8; 16] = b"-ACMGRSVTWYHKDBN";

#[inline]
fn read_be_u32(b: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > b.len() {
        return Err("truncated BLAST db index header".to_string());
    }
    let v = u32::from_be_bytes([b[*off], b[*off + 1], b[*off + 2], b[*off + 3]]);
    *off += 4;
    Ok(v)
}

#[inline]
fn read_le_u64(b: &[u8], off: &mut usize) -> Result<u64, String> {
    if *off + 8 > b.len() {
        return Err("truncated BLAST db index volume length".to_string());
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b[*off..*off + 8]);
    *off += 8;
    Ok(u64::from_le_bytes(arr))
}

impl BlastDb {
    pub fn open(prefix: &str, prefer_prot: bool) -> Result<Self, String> {
        let exts = if prefer_prot {
            [("pin", "phr", "psq", true), ("nin", "nhr", "nsq", false)]
        } else {
            [("nin", "nhr", "nsq", false), ("pin", "phr", "psq", true)]
        };
        let mut last_err = String::new();
        for (ie, he, se, is_prot) in exts {
            let pin_p = format!("{prefix}.{ie}");
            let phr_p = format!("{prefix}.{he}");
            let psq_p = format!("{prefix}.{se}");
            match (InputBuf::open(&pin_p), InputBuf::open(&phr_p), InputBuf::open(&psq_p)) {
                (Ok(pin), Ok(phr), Ok(psq)) => {
                    return Self::parse(is_prot, pin.as_bytes(), phr, psq);
                }
                (Err(e), _, _) => last_err = format!("{pin_p}: {e}"),
                (_, Err(e), _) => last_err = format!("{phr_p}: {e}"),
                (_, _, Err(e)) => last_err = format!("{psq_p}: {e}"),
            }
        }
        Err(format!("cannot open BLAST db '{prefix}': {last_err}"))
    }

    fn parse(is_prot: bool, pin: &[u8], phr: InputBuf, psq: InputBuf) -> Result<Self, String> {
        let mut off = 0usize;
        let version = read_be_u32(pin, &mut off)?;
        if version != 4 && version != 5 {
            return Err(format!("unsupported BLAST db index version {version}"));
        }
        let _db_type = read_be_u32(pin, &mut off)?;
        let title_len = read_be_u32(pin, &mut off)? as usize;
        if off + title_len > pin.len() {
            return Err("truncated BLAST db title".to_string());
        }
        let title = String::from_utf8_lossy(&pin[off..off + title_len]).into_owned();
        off += title_len;

        let date_len = read_be_u32(pin, &mut off)? as usize;
        if off + date_len > pin.len() {
            return Err("truncated BLAST db date".to_string());
        }
        let date = String::from_utf8_lossy(&pin[off..off + date_len])
            .trim_end_matches(|c: char| c == '\0' || c.is_ascii_whitespace())
            .to_string();
        off += date_len;

        let num_oids = read_be_u32(pin, &mut off)?;
        let total_length = read_le_u64(pin, &mut off)?;
        let _max_oid_len = read_be_u32(pin, &mut off)?;

        let n_off = (num_oids as usize) + 1;
        let need_bytes = n_off * 4 * (if is_prot { 2 } else { 3 });
        if off + need_bytes > pin.len() {
            return Err("truncated BLAST db offset arrays".to_string());
        }

        let mut hdr_offsets = Vec::with_capacity(n_off);
        for _ in 0..n_off {
            hdr_offsets.push(read_be_u32(pin, &mut off)?);
        }
        let mut seq_offsets = Vec::with_capacity(n_off);
        for _ in 0..n_off {
            seq_offsets.push(read_be_u32(pin, &mut off)?);
        }
        let mut amb_offsets = Vec::new();
        if !is_prot {
            amb_offsets.reserve(n_off);
            for _ in 0..n_off {
                amb_offsets.push(read_be_u32(pin, &mut off)?);
            }
        }

        Ok(BlastDb {
            is_prot,
            title,
            date,
            num_oids,
            total_length,
            hdr_offsets,
            seq_offsets,
            amb_offsets,
            phr,
            psq,
        })
    }

    pub fn seq_len(&self, oid: u32) -> usize {
        let idx = oid as usize;
        if idx >= self.num_oids as usize {
            return 0;
        }
        if self.is_prot {
            let a = self.seq_offsets[idx] as usize;
            let b = self.seq_offsets[idx + 1] as usize;
            if b > a && b <= self.psq.len() {
                // Protein sequences in .psq end with a NUL sentinel byte.
                let raw = b - a;
                let bytes = self.psq.as_bytes();
                if raw > 0 && bytes[b - 1] == 0 {
                    raw - 1
                } else {
                    raw
                }
            } else {
                0
            }
        } else {
            let a = self.seq_offsets[idx] as usize;
            let b = self.amb_offsets[idx] as usize;
            if b <= a || b > self.psq.len() {
                return 0;
            }
            let bytes = self.psq.as_bytes();
            let last = bytes[b - 1];
            let rem = (last & 0x03) as usize;
            (b - a - 1) * 4 + rem
        }
    }

    /// Fast range-sliced sequence fetch (avoids decoding multi-Mbp chromosomes per HSP).
    pub fn fetch_seq_range(&self, oid: u32, start: usize, len: usize) -> Vec<u8> {
        let idx = oid as usize;
        if idx >= self.num_oids as usize || len == 0 {
            return Vec::new();
        }
        let bytes = self.psq.as_bytes();
        if self.is_prot {
            let a = self.seq_offsets[idx] as usize;
            let mut b = self.seq_offsets[idx + 1] as usize;
            if b > bytes.len() {
                b = bytes.len();
            }
            if b > a && bytes[b - 1] == 0 {
                b -= 1;
            }
            let r0 = a.saturating_add(start).min(b);
            let r1 = r0.saturating_add(len).min(b);
            let mut out = Vec::with_capacity(r1 - r0);
            for &code in &bytes[r0..r1] {
                out.push(NCBI_STDAA.get(code as usize).copied().unwrap_or(b'X'));
            }
            out
        } else {
            let a = self.seq_offsets[idx] as usize;
            let amb_start = self.amb_offsets[idx] as usize;
            let next_start = self.seq_offsets[idx + 1] as usize;
            if amb_start <= a || amb_start > bytes.len() {
                return Vec::new();
            }
            let slen = self.seq_len(oid);
            let r0 = start.min(slen);
            let r1 = r0.saturating_add(len).min(slen);
            let mut out = Vec::with_capacity(r1 - r0);
            for p in r0..r1 {
                let byte = bytes[a + (p >> 2)];
                let shift = 6 - ((p & 3) << 1);
                out.push(NCBI_2NA[((byte >> shift) & 0x03) as usize]);
            }
            // Apply only ambiguity records overlapping [r0, r1).
            if amb_start + 4 <= next_start && next_start <= bytes.len() {
                let n_amb = u32::from_be_bytes([
                    bytes[amb_start],
                    bytes[amb_start + 1],
                    bytes[amb_start + 2],
                    bytes[amb_start + 3],
                ]);
                let mut pos = amb_start + 4;
                let is_long = (n_amb & 0x8000_0000) != 0;
                let cnt = (n_amb & 0x7FFF_FFFF) as usize;
                for _ in 0..cnt {
                    let (code, run, amb_s) = if is_long {
                        if pos + 8 > next_start {
                            break;
                        }
                        let w1 = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
                        let w2 = u32::from_be_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
                        pos += 8;
                        (((w1 >> 28) & 0x0F) as usize, ((w1 & 0x0FFF_FFFF) as usize) + 1, w2 as usize)
                    } else {
                        if pos + 4 > next_start {
                            break;
                        }
                        let w = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
                        pos += 4;
                        (((w >> 28) & 0x0F) as usize, (((w >> 24) & 0x0F) as usize) + 1, (w & 0x00FF_FFFF) as usize)
                    };
                    let amb_e = amb_s.saturating_add(run);
                    if amb_e <= r0 || amb_s >= r1 {
                        continue;
                    }
                    let ch = NCBI_4NA[code];
                    let lo = amb_s.max(r0) - r0;
                    let hi = amb_e.min(r1) - r0;
                    for slot in &mut out[lo..hi] {
                        *slot = ch;
                    }
                }
            }
            out
        }
    }

    pub fn fetch_seq(&self, oid: u32) -> Vec<u8> {
        let idx = oid as usize;
        if idx >= self.num_oids as usize {
            return Vec::new();
        }
        let bytes = self.psq.as_bytes();
        if self.is_prot {
            let a = self.seq_offsets[idx] as usize;
            let mut b = self.seq_offsets[idx + 1] as usize;
            if b > bytes.len() {
                b = bytes.len();
            }
            if b > a && bytes[b - 1] == 0 {
                b -= 1;
            }
            let mut out = Vec::with_capacity(b.saturating_sub(a));
            for &code in &bytes[a..b] {
                let ch = NCBI_STDAA.get(code as usize).copied().unwrap_or(b'X');
                out.push(ch);
            }
            out
        } else {
            let a = self.seq_offsets[idx] as usize;
            let amb_start = self.amb_offsets[idx] as usize;
            let next_start = self.seq_offsets[idx + 1] as usize;
            if amb_start <= a || amb_start > bytes.len() {
                return Vec::new();
            }
            let packed_bytes = amb_start - a;
            let last = bytes[amb_start - 1];
            let rem = (last & 0x03) as usize;
            let slen = (packed_bytes - 1) * 4 + rem;
            let mut out = Vec::with_capacity(slen);
            for &byte in &bytes[a..amb_start] {
                for shift in [6, 4, 2, 0] {
                    if out.len() >= slen {
                        break;
                    }
                    out.push(NCBI_2NA[((byte >> shift) & 0x03) as usize]);
                }
            }
            // Apply NCBI ambiguity records (if any).
            if amb_start + 4 <= next_start && next_start <= bytes.len() {
                let n_amb = u32::from_be_bytes([
                    bytes[amb_start],
                    bytes[amb_start + 1],
                    bytes[amb_start + 2],
                    bytes[amb_start + 3],
                ]);
                let mut pos = amb_start + 4;
                let is_long = (n_amb & 0x8000_0000) != 0;
                let cnt = (n_amb & 0x7FFF_FFFF) as usize;
                for _ in 0..cnt {
                    if is_long {
                        if pos + 8 > next_start {
                            break;
                        }
                        let w1 = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
                        let w2 = u32::from_be_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
                        pos += 8;
                        let code = ((w1 >> 28) & 0x0F) as usize;
                        let run = ((w1 & 0x0FFF_FFFF) as usize) + 1;
                        let start = w2 as usize;
                        let ch = NCBI_4NA[code];
                        for k in start..start.saturating_add(run).min(out.len()) {
                            out[k] = ch;
                        }
                    } else {
                        if pos + 4 > next_start {
                            break;
                        }
                        let w = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
                        pos += 4;
                        let code = ((w >> 28) & 0x0F) as usize;
                        let run = (((w >> 24) & 0x0F) as usize) + 1;
                        let start = (w & 0x00FF_FFFF) as usize;
                        let ch = NCBI_4NA[code];
                        for k in start..start.saturating_add(run).min(out.len()) {
                            out[k] = ch;
                        }
                    }
                }
            }
            out
        }
    }

    pub fn fetch_info(&self, oid: u32) -> DbSeqInfo {
        let idx = oid as usize;
        let slen = self.seq_len(oid);
        if idx >= self.num_oids as usize {
            return DbSeqInfo {
                accver: format!("BL_ORD_ID:{oid}"),
                seqid: format!("BL_ORD_ID:{oid}"),
                acc: format!("BL_ORD_ID:{oid}"),
                gi: 0,
                title: String::new(),
                all_titles: String::new(),
                all_seqids: format!("BL_ORD_ID:{oid}"),
                all_accs: format!("BL_ORD_ID:{oid}"),
                length: slen,
            };
        }
        let a = self.hdr_offsets[idx] as usize;
        let b = (self.hdr_offsets[idx + 1] as usize).min(self.phr.len());
        let raw = &self.phr.as_bytes()[a..b];
        parse_phr_defline_set(raw, oid, slen)
    }
}

/// Minimal clean-room BER parser for NCBI `Blast-def-line-set` stored in `.phr`/`.nhr`.
fn parse_phr_defline_set(raw: &[u8], oid: u32, slen: usize) -> DbSeqInfo {
    let mut titles: Vec<String> = Vec::new();
    let mut seqids: Vec<String> = Vec::new();
    let mut accvers: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();
    let mut first_gi = 0u64;

    // Walk BER TLVs extracting context [0] title, [1] seqid (simple heuristic preserving exact NCBI order).
    let mut pos = 0usize;
    let mut inside_defline = false;
    while pos < raw.len() {
        let tag = raw[pos];
        pos += 1;
        if tag == 0x00 {
            if pos < raw.len() && raw[pos] == 0x00 {
                pos += 1;
            }
            continue;
        }
        if pos >= raw.len() {
            break;
        }
        let (len, is_indef) = read_ber_len(raw, &mut pos);
        if tag == 0x30 {
            inside_defline = true;
            let _ = (len, is_indef);
            continue;
        }
        if inside_defline && tag == 0xA0 && is_indef {
            // [0] title ::= VisibleString
            if let Some(s) = try_read_ber_vstr(raw, &mut pos) {
                titles.push(s);
            }
            continue;
        }
        if inside_defline && tag == 0xA1 && is_indef {
            // [1] seqid ::= SEQUENCE OF Seq-id
            if let Some((sid, av, ac, gi)) = try_read_seqid_list(raw, &mut pos) {
                if first_gi == 0 && gi != 0 {
                    first_gi = gi;
                }
                seqids.push(sid);
                accvers.push(av);
                accs.push(ac);
            }
            continue;
        }
        if !is_indef && pos + len <= raw.len() {
            pos += len;
        }
    }

    let first_title = titles.first().cloned().unwrap_or_default();
    let mut seqid = seqids.first().cloned().unwrap_or_default();
    let mut accver = accvers.first().cloned().unwrap_or_default();
    let mut acc = accs.first().cloned().unwrap_or_default();

    // When BL_ORD_ID / unparsed headers are used, title holds the original FASTA defline.
    if (seqid.is_empty() || seqid.starts_with("BL_ORD_ID:")) && !first_title.is_empty() {
        let tok = first_title.split_ascii_whitespace().next().unwrap_or("");
        if !tok.is_empty() {
            seqid = tok.to_string();
            accver = tok.to_string();
            acc = tok.to_string();
        }
    }
    if seqid.is_empty() {
        seqid = format!("BL_ORD_ID:{oid}");
        accver = seqid.clone();
        acc = seqid.clone();
    }

    let clean_title = if let Some(sp) = first_title.find(|c: char| c.is_ascii_whitespace()) {
        if first_title.starts_with(&seqid) {
            first_title[sp..].trim_start().to_string()
        } else {
            first_title.clone()
        }
    } else if first_title == seqid {
        String::new()
    } else {
        first_title.clone()
    };

    let all_titles = if titles.is_empty() {
        clean_title.clone()
    } else {
        titles.join("<>")
    };
    let all_seqids = if seqids.is_empty() {
        seqid.clone()
    } else {
        seqids.join(";")
    };
    let all_accs = if accs.is_empty() {
        acc.clone()
    } else {
        accs.join(";")
    };

    DbSeqInfo {
        accver,
        seqid,
        acc,
        gi: first_gi,
        title: if clean_title.is_empty() { first_title } else { clean_title },
        all_titles,
        all_seqids,
        all_accs,
        length: slen,
    }
}

fn read_ber_len(raw: &[u8], pos: &mut usize) -> (usize, bool) {
    if *pos >= raw.len() {
        return (0, false);
    }
    let b = raw[*pos];
    *pos += 1;
    if b == 0x80 {
        return (0, true);
    }
    if (b & 0x80) == 0 {
        return (b as usize, false);
    }
    let n = (b & 0x7F) as usize;
    let mut v = 0usize;
    for _ in 0..n {
        if *pos >= raw.len() {
            break;
        }
        v = (v << 8) | (raw[*pos] as usize);
        *pos += 1;
    }
    (v, false)
}

fn try_read_ber_vstr(raw: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= raw.len() || raw[*pos] != 0x1A {
        return None;
    }
    *pos += 1;
    let (len, is_indef) = read_ber_len(raw, pos);
    if is_indef || *pos + len > raw.len() {
        return None;
    }
    let s = String::from_utf8_lossy(&raw[*pos..*pos + len]).into_owned();
    *pos += len;
    if *pos + 2 <= raw.len() && raw[*pos] == 0x00 && raw[*pos + 1] == 0x00 {
        *pos += 2;
    }
    Some(s)
}

fn try_read_ber_int(raw: &[u8], pos: &mut usize) -> Option<u64> {
    if *pos >= raw.len() || raw[*pos] != 0x02 {
        return None;
    }
    *pos += 1;
    let (len, is_indef) = read_ber_len(raw, pos);
    if is_indef || *pos + len > raw.len() {
        return None;
    }
    let mut v = 0u64;
    for &b in &raw[*pos..*pos + len] {
        v = (v << 8) | (b as u64);
    }
    *pos += len;
    if *pos + 2 <= raw.len() && raw[*pos] == 0x00 && raw[*pos + 1] == 0x00 {
        *pos += 2;
    }
    Some(v)
}

fn try_read_seqid_list(raw: &[u8], pos: &mut usize) -> Option<(String, String, String, u64)> {
    if *pos + 2 > raw.len() || raw[*pos] != 0x30 || raw[*pos + 1] != 0x80 {
        return None;
    }
    *pos += 2;
    let mut gi = 0u64;
    let mut result: Option<(String, String, String)> = None;
    let mut depth = 1usize;

    while *pos < raw.len() && depth > 0 {
        let tag = raw[*pos];
        if tag == 0x00 && *pos + 1 < raw.len() && raw[*pos + 1] == 0x00 {
            *pos += 2;
            depth -= 1;
            continue;
        }
        *pos += 1;
        let (len, is_indef) = read_ber_len(raw, pos);
        if is_indef {
            // Check well-known Seq-id choices at depth 1.
            if depth == 1 && tag == 0xA0 {
                // local ::= Object-id
                let mut lp = *pos;
                if lp + 2 <= raw.len() && raw[lp] == 0xA1 && raw[lp + 1] == 0x80 {
                    lp += 2;
                    if let Some(s) = try_read_ber_vstr(raw, &mut lp) {
                        result = Some((s.clone(), s.clone(), s));
                        *pos = lp;
                        continue;
                    }
                }
            } else if depth == 1 && tag == 0xA7 {
                // swissprot ::= Textseq-id
                let mut lp = *pos;
                if let Some((acc, ver, name)) = try_read_textseq(raw, &mut lp) {
                    let av = match ver {
                        Some(v) => format!("{acc}.{v}"),
                        None => acc.clone(),
                    };
                    let sid = if let Some(n) = name {
                        format!("sp|{av}|{n}")
                    } else {
                        format!("sp|{av}|")
                    };
                    result = Some((sid, av, acc));
                    *pos = lp;
                    continue;
                }
            } else if depth == 1 && (tag == 0xA4 || tag == 0xA5 || tag == 0xAC || tag == 0xA9) {
                let mut lp = *pos;
                if let Some((acc, ver, _name)) = try_read_textseq(raw, &mut lp) {
                    let av = match ver {
                        Some(v) => format!("{acc}.{v}"),
                        None => acc.clone(),
                    };
                    let pfx = match tag {
                        0xA4 => "gb",
                        0xA5 => "emb",
                        0xAC => "dbj",
                        _ => "ref",
                    };
                    result = Some((format!("{pfx}|{av}|"), av, acc));
                    *pos = lp;
                    continue;
                }
            } else if depth == 1 && tag == 0xAB {
                let mut lp = *pos;
                if let Some(g) = try_read_ber_int(raw, &mut lp) {
                    gi = g;
                    *pos = lp;
                    continue;
                }
            }
            depth += 1;
        } else if *pos + len <= raw.len() {
            *pos += len;
        }
    }
    // Consume trailing EOC of [1] wrapper if present.
    if *pos + 2 <= raw.len() && raw[*pos] == 0x00 && raw[*pos + 1] == 0x00 {
        *pos += 2;
    }
    result.map(|(s, av, ac)| (s, av, ac, gi))
}

fn try_read_textseq(raw: &[u8], pos: &mut usize) -> Option<(String, Option<u32>, Option<String>)> {
    if *pos + 2 > raw.len() || raw[*pos] != 0x30 || raw[*pos + 1] != 0x80 {
        return None;
    }
    *pos += 2;
    let mut name = None;
    let mut acc = String::new();
    let mut ver = None;
    while *pos + 1 < raw.len() {
        let tag = raw[*pos];
        if tag == 0x00 && raw[*pos + 1] == 0x00 {
            *pos += 2;
            break;
        }
        *pos += 1;
        let (_len, is_indef) = read_ber_len(raw, pos);
        if !is_indef {
            break;
        }
        match tag {
            0xA0 => name = try_read_ber_vstr(raw, pos),
            0xA1 => {
                if let Some(a) = try_read_ber_vstr(raw, pos) {
                    acc = a;
                }
            }
            0xA2 => {
                let _ = try_read_ber_vstr(raw, pos);
            }
            0xA3 => {
                if let Some(v) = try_read_ber_int(raw, pos) {
                    ver = Some(v as u32);
                }
            }
            _ => break,
        }
    }
    // Trailing EOC of choice tag
    if *pos + 2 <= raw.len() && raw[*pos] == 0x00 && raw[*pos + 1] == 0x00 {
        *pos += 2;
    }
    if acc.is_empty() {
        None
    } else {
        Some((acc, ver, name))
    }
}

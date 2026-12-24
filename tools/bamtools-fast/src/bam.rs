use std::fmt::Write as FmtWrite;

pub const FLAG_PAIRED: u16 = 0x0001;
pub const FLAG_PROPER_PAIR: u16 = 0x0002;
pub const FLAG_UNMAPPED: u16 = 0x0004;
pub const FLAG_MATE_UNMAPPED: u16 = 0x0008;
pub const FLAG_REVERSE: u16 = 0x0010;
pub const FLAG_MATE_REVERSE: u16 = 0x0020;
pub const FLAG_FIRST_MATE: u16 = 0x0040;
pub const FLAG_SECOND_MATE: u16 = 0x0080;
pub const FLAG_SECONDARY: u16 = 0x0100;
pub const FLAG_QCFAIL: u16 = 0x0200;
pub const FLAG_DUPLICATE: u16 = 0x0400;
pub const FLAG_SUPPLEMENTARY: u16 = 0x0800;

pub const CIGAR_CHARS: [u8; 9] = *b"MIDNSHP=X";

#[derive(Clone, Debug)]
pub struct RefSeq {
    pub name: String,
    pub len: i32,
}

#[derive(Clone, Debug)]
pub struct BamHeader {
    pub raw_bytes_end: usize,
    pub text: String,
    pub refs: Vec<RefSeq>,
}

impl BamHeader {
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 || &data[..4] != b"BAM\x01" {
            return Err("invalid BAM magic header".to_string());
        }
        let l_text = read_i32(data, 4)? as usize;
        let text_start: usize = 8;
        let text_end = text_start.checked_add(l_text).ok_or("BAM header overflow")?;
        if text_end + 4 > data.len() {
            return Err("truncated BAM header text".to_string());
        }
        let raw_text = &data[text_start..text_end];
        let trimmed = raw_text
            .iter()
            .position(|&b| b == 0)
            .map(|p| &raw_text[..p])
            .unwrap_or(raw_text);
        let text = String::from_utf8_lossy(trimmed).into_owned();
        let n_ref = read_i32(data, text_end)? as usize;
        let mut pos = text_end + 4;
        let mut refs = Vec::with_capacity(n_ref);
        for _ in 0..n_ref {
            let l_name = read_i32(data, pos)? as usize;
            pos += 4;
            if pos + l_name + 4 > data.len() {
                return Err("truncated BAM reference dictionary".to_string());
            }
            let nb = &data[pos..pos + l_name];
            let nt = nb.iter().position(|&b| b == 0).map(|p| &nb[..p]).unwrap_or(nb);
            let name = String::from_utf8_lossy(nt).into_owned();
            pos += l_name;
            let len = read_i32(data, pos)?;
            pos += 4;
            refs.push(RefSeq { name, len });
        }
        Ok(Self {
            raw_bytes_end: pos,
            text,
            refs,
        })
    }

    pub fn ref_name(&self, ref_id: i32) -> &str {
        if ref_id >= 0 && (ref_id as usize) < self.refs.len() {
            &self.refs[ref_id as usize].name
        } else {
            "*"
        }
    }

    pub fn ref_id_by_name(&self, name: &str) -> Option<i32> {
        self.refs
            .iter()
            .position(|r| r.name == name)
            .map(|i| i as i32)
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.raw_bytes_end + 16);
        out.extend_from_slice(b"BAM\x01");
        let tb = self.text.as_bytes();
        out.extend_from_slice(&(tb.len() as i32).to_le_bytes());
        out.extend_from_slice(tb);
        out.extend_from_slice(&(self.refs.len() as i32).to_le_bytes());
        for r in &self.refs {
            let nb = r.name.as_bytes();
            let l_name = nb.len() + 1;
            out.extend_from_slice(&(l_name as i32).to_le_bytes());
            out.extend_from_slice(nb);
            out.push(0);
            out.extend_from_slice(&r.len.to_le_bytes());
        }
        out
    }
}

#[derive(Copy, Clone, Debug)]
pub struct BamRecord<'a> {
    pub raw: &'a [u8], // includes 4-byte block_size prefix
    pub payload: &'a [u8],
    pub ref_id: i32,
    pub pos: i32,
    pub l_read_name: usize,
    pub mapq: u8,
    pub bin: u16,
    pub n_cigar_op: usize,
    pub flag: u16,
    pub l_seq: usize,
    pub next_ref_id: i32,
    pub next_pos: i32,
    pub tlen: i32,
    pub name_off: usize,
    pub cigar_off: usize,
    pub seq_off: usize,
    pub qual_off: usize,
    pub aux_off: usize,
}

impl<'a> BamRecord<'a> {
    #[inline]
    pub fn read_name(&self) -> &'a [u8] {
        let nb = &self.payload[self.name_off..self.name_off + self.l_read_name];
        nb.strip_suffix(&[0]).unwrap_or(nb)
    }

    #[inline]
    pub fn read_name_str(&self) -> &'a str {
        std::str::from_utf8(self.read_name()).unwrap_or("")
    }

    #[inline]
    pub fn cigar_bytes(&self) -> &'a [u8] {
        &self.payload[self.cigar_off..self.seq_off]
    }

    #[inline]
    pub fn cigar_op(&self, i: usize) -> (u32, u8) {
        let off = self.cigar_off + i * 4;
        let v = u32::from_le_bytes([
            self.payload[off],
            self.payload[off + 1],
            self.payload[off + 2],
            self.payload[off + 3],
        ]);
        let op = (v & 0x0f) as usize;
        let len = v >> 4;
        let ch = if op < CIGAR_CHARS.len() { CIGAR_CHARS[op] } else { b'?' };
        (len, ch)
    }

    #[inline]
    pub fn seq_bytes(&self) -> &'a [u8] {
        &self.payload[self.seq_off..self.qual_off]
    }

    #[inline]
    pub fn qual_bytes(&self) -> &'a [u8] {
        &self.payload[self.qual_off..self.aux_off]
    }

    #[inline]
    pub fn aux_bytes(&self) -> &'a [u8] {
        &self.payload[self.aux_off..]
    }

    #[inline]
    pub fn is_mapped(&self) -> bool {
        (self.flag & FLAG_UNMAPPED) == 0
    }

    #[inline]
    pub fn is_paired(&self) -> bool {
        (self.flag & FLAG_PAIRED) != 0
    }

    #[inline]
    pub fn is_proper_pair(&self) -> bool {
        (self.flag & FLAG_PROPER_PAIR) != 0
    }

    #[inline]
    pub fn is_reverse(&self) -> bool {
        (self.flag & FLAG_REVERSE) != 0
    }

    #[inline]
    pub fn is_mate_mapped(&self) -> bool {
        (self.flag & FLAG_MATE_UNMAPPED) == 0
    }

    #[inline]
    pub fn is_mate_reverse(&self) -> bool {
        (self.flag & FLAG_MATE_REVERSE) != 0
    }

    #[inline]
    pub fn is_first_mate(&self) -> bool {
        (self.flag & FLAG_FIRST_MATE) != 0
    }

    #[inline]
    pub fn is_second_mate(&self) -> bool {
        (self.flag & FLAG_SECOND_MATE) != 0
    }

    #[inline]
    pub fn is_primary(&self) -> bool {
        (self.flag & FLAG_SECONDARY) == 0
    }

    #[inline]
    pub fn is_failed_qc(&self) -> bool {
        (self.flag & FLAG_QCFAIL) != 0
    }

    #[inline]
    pub fn is_duplicate(&self) -> bool {
        (self.flag & FLAG_DUPLICATE) != 0
    }

    #[inline]
    pub fn is_singleton(&self) -> bool {
        self.is_paired() && self.is_mapped() && !self.is_mate_mapped()
    }

    pub fn aligned_end(&self) -> i32 {
        let mut cur = self.pos;
        let mut any = false;
        for i in 0..self.n_cigar_op {
            let off = self.cigar_off + i * 4;
            let v = u32::from_le_bytes([
                self.payload[off],
                self.payload[off + 1],
                self.payload[off + 2],
                self.payload[off + 3],
            ]);
            let op = v & 0x0f;
            let len = (v >> 4) as i32;
            // M=0, D=2, N=3, ==7, X=8 consume reference
            if op == 0 || op == 2 || op == 3 || op == 7 || op == 8 {
                cur = cur.saturating_add(len);
                any = true;
            }
        }
        if any { cur } else { self.pos.saturating_add(1) }
    }

    pub fn find_tag(&self, tag: [u8; 2]) -> Option<AuxValue<'a>> {
        let aux = self.aux_bytes();
        let mut p = 0usize;
        while p + 3 <= aux.len() {
            let t = [aux[p], aux[p + 1]];
            let ty = aux[p + 2];
            p += 3;
            match ty {
                b'A' => {
                    if p + 1 > aux.len() { break; }
                    let val = AuxValue::Char(aux[p]);
                    p += 1;
                    if t == tag { return Some(val); }
                }
                b'c' => {
                    if p + 1 > aux.len() { break; }
                    let val = AuxValue::Int(aux[p] as i8 as i64);
                    p += 1;
                    if t == tag { return Some(val); }
                }
                b'C' => {
                    if p + 1 > aux.len() { break; }
                    let val = AuxValue::Int(aux[p] as i64);
                    p += 1;
                    if t == tag { return Some(val); }
                }
                b's' => {
                    if p + 2 > aux.len() { break; }
                    let val = AuxValue::Int(i16::from_le_bytes([aux[p], aux[p + 1]]) as i64);
                    p += 2;
                    if t == tag { return Some(val); }
                }
                b'S' => {
                    if p + 2 > aux.len() { break; }
                    let val = AuxValue::Int(u16::from_le_bytes([aux[p], aux[p + 1]]) as i64);
                    p += 2;
                    if t == tag { return Some(val); }
                }
                b'i' => {
                    if p + 4 > aux.len() { break; }
                    let val = AuxValue::Int(i32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]) as i64);
                    p += 4;
                    if t == tag { return Some(val); }
                }
                b'I' => {
                    if p + 4 > aux.len() { break; }
                    let val = AuxValue::Int(u32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]) as i64);
                    p += 4;
                    if t == tag { return Some(val); }
                }
                b'f' => {
                    if p + 4 > aux.len() { break; }
                    let val = AuxValue::Float(f32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]));
                    p += 4;
                    if t == tag { return Some(val); }
                }
                b'Z' | b'H' => {
                    let start = p;
                    while p < aux.len() && aux[p] != 0 { p += 1; }
                    let s = &aux[start..p];
                    if p < aux.len() { p += 1; }
                    if t == tag {
                        return Some(if ty == b'Z' { AuxValue::Str(s) } else { AuxValue::Hex(s) });
                    }
                }
                b'B' => {
                    if p + 5 > aux.len() { break; }
                    let sub = aux[p];
                    let cnt = u32::from_le_bytes([aux[p + 1], aux[p + 2], aux[p + 3], aux[p + 4]]) as usize;
                    p += 5;
                    let elem = match sub {
                        b'c' | b'C' => 1,
                        b's' | b'S' => 2,
                        b'i' | b'I' | b'f' => 4,
                        _ => break,
                    };
                    let bytes = cnt.saturating_mul(elem);
                    if p + bytes > aux.len() { break; }
                    let sl = &aux[p..p + bytes];
                    p += bytes;
                    if t == tag {
                        return Some(AuxValue::Array(sub, sl));
                    }
                }
                _ => break,
            }
        }
        None
    }

    pub fn format_sam_aux(&self, out: &mut String) {
        let aux = self.aux_bytes();
        let mut p = 0usize;
        while p + 3 <= aux.len() {
            let t0 = aux[p] as char;
            let t1 = aux[p + 1] as char;
            let ty = aux[p + 2];
            p += 3;
            match ty {
                b'A' => {
                    if p + 1 > aux.len() { break; }
                    let _ = write!(out, "\t{}{}:A:{}", t0, t1, aux[p] as char);
                    p += 1;
                }
                b'c' => {
                    if p + 1 > aux.len() { break; }
                    let _ = write!(out, "\t{}{}:i:{}", t0, t1, aux[p] as i8);
                    p += 1;
                }
                b'C' => {
                    if p + 1 > aux.len() { break; }
                    let _ = write!(out, "\t{}{}:i:{}", t0, t1, aux[p]);
                    p += 1;
                }
                b's' => {
                    if p + 2 > aux.len() { break; }
                    let v = i16::from_le_bytes([aux[p], aux[p + 1]]);
                    let _ = write!(out, "\t{}{}:i:{}", t0, t1, v);
                    p += 2;
                }
                b'S' => {
                    if p + 2 > aux.len() { break; }
                    let v = u16::from_le_bytes([aux[p], aux[p + 1]]);
                    let _ = write!(out, "\t{}{}:i:{}", t0, t1, v);
                    p += 2;
                }
                b'i' => {
                    if p + 4 > aux.len() { break; }
                    let v = i32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                    let _ = write!(out, "\t{}{}:i:{}", t0, t1, v);
                    p += 4;
                }
                b'I' => {
                    if p + 4 > aux.len() { break; }
                    let v = u32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                    let _ = write!(out, "\t{}{}:i:{}", t0, t1, v);
                    p += 4;
                }
                b'f' => {
                    if p + 4 > aux.len() { break; }
                    let v = f32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                    let _ = write!(out, "\t{}{}:f:{}", t0, t1, v);
                    p += 4;
                }
                b'Z' | b'H' => {
                    let start = p;
                    while p < aux.len() && aux[p] != 0 { p += 1; }
                    let s = std::str::from_utf8(&aux[start..p]).unwrap_or("");
                    let _ = write!(out, "\t{}{}:{}:{}", t0, t1, ty as char, s);
                    if p < aux.len() { p += 1; }
                }
                b'B' => {
                    if p + 5 > aux.len() { break; }
                    let sub = aux[p];
                    let cnt = u32::from_le_bytes([aux[p + 1], aux[p + 2], aux[p + 3], aux[p + 4]]) as usize;
                    p += 5;
                    let elem = match sub {
                        b'c' | b'C' => 1,
                        b's' | b'S' => 2,
                        b'i' | b'I' | b'f' => 4,
                        _ => break,
                    };
                    let bytes = cnt.saturating_mul(elem);
                    if p + bytes > aux.len() { break; }
                    let _ = write!(out, "\t{}{}:B:{}", t0, t1, sub as char);
                    for i in 0..cnt {
                        let o = p + i * elem;
                        match sub {
                            b'c' => { let _ = write!(out, ",{}", aux[o] as i8); }
                            b'C' => { let _ = write!(out, ",{}", aux[o]); }
                            b's' => { let _ = write!(out, ",{}", i16::from_le_bytes([aux[o], aux[o + 1]])); }
                            b'S' => { let _ = write!(out, ",{}", u16::from_le_bytes([aux[o], aux[o + 1]])); }
                            b'i' => { let _ = write!(out, ",{}", i32::from_le_bytes([aux[o], aux[o + 1], aux[o + 2], aux[o + 3]])); }
                            b'I' => { let _ = write!(out, ",{}", u32::from_le_bytes([aux[o], aux[o + 1], aux[o + 2], aux[o + 3]])); }
                            b'f' => { let _ = write!(out, ",{}", f32::from_le_bytes([aux[o], aux[o + 1], aux[o + 2], aux[o + 3]])); }
                            _ => {}
                        }
                    }
                    p += bytes;
                }
                _ => break,
            }
        }
    }

    pub fn format_cigar(&self, out: &mut String) {
        if self.n_cigar_op == 0 {
            out.push('*');
            return;
        }
        for i in 0..self.n_cigar_op {
            let (len, ch) = self.cigar_op(i);
            let _ = write!(out, "{}{}", len, ch as char);
        }
    }

    pub fn has_missing_qual(&self) -> bool {
        let q = self.qual_bytes();
        !q.is_empty() && q.iter().all(|&b| b == 0xff)
    }
}

#[derive(Copy, Clone, Debug)]
pub enum AuxValue<'a> {
    Char(u8),
    Int(i64),
    Float(f32),
    Str(&'a [u8]),
    Hex(&'a [u8]),
    Array(u8, &'a [u8]),
}

impl<'a> AuxValue<'a> {
    pub fn as_string(&self) -> String {
        match self {
            AuxValue::Char(c) => (*c as char).to_string(),
            AuxValue::Int(i) => i.to_string(),
            AuxValue::Float(f) => format!("{}", f),
            AuxValue::Str(s) | AuxValue::Hex(s) => String::from_utf8_lossy(s).into_owned(),
            AuxValue::Array(sub, bytes) => format!("{}:{}B", *sub as char, bytes.len()),
        }
    }
}

pub struct BamRecordIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BamRecordIter<'a> {
    pub fn new(data: &'a [u8], start_offset: usize) -> Self {
        Self { data, pos: start_offset }
    }
}

impl<'a> Iterator for BamRecordIter<'a> {
    type Item = BamRecord<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let pos = self.pos;
        if pos + 4 > self.data.len() {
            return None;
        }
        let bsize = u32::from_le_bytes([
            self.data[pos],
            self.data[pos + 1],
            self.data[pos + 2],
            self.data[pos + 3],
        ]) as usize;
        let end = pos + 4 + bsize;
        if bsize < 32 || end > self.data.len() {
            return None;
        }
        let payload = &self.data[pos + 4..end];
        let ref_id = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        let aln_pos = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
        let l_read_name = payload[8] as usize;
        let mapq = payload[9];
        let bin = u16::from_le_bytes([payload[10], payload[11]]);
        let n_cigar_op = u16::from_le_bytes([payload[12], payload[13]]) as usize;
        let flag = u16::from_le_bytes([payload[14], payload[15]]);
        let l_seq = u32::from_le_bytes([payload[16], payload[17], payload[18], payload[19]]) as usize;
        let next_ref_id = i32::from_le_bytes([payload[20], payload[21], payload[22], payload[23]]);
        let next_pos = i32::from_le_bytes([payload[24], payload[25], payload[26], payload[27]]);
        let tlen = i32::from_le_bytes([payload[28], payload[29], payload[30], payload[31]]);

        let name_off = 32;
        let cigar_off = name_off + l_read_name;
        let seq_off = cigar_off + n_cigar_op * 4;
        let qual_off = seq_off + (l_seq + 1) / 2;
        let aux_off = qual_off + l_seq;
        if aux_off > payload.len() {
            return None;
        }

        self.pos = end;
        Some(BamRecord {
            raw: &self.data[pos..end],
            payload,
            ref_id,
            pos: aln_pos,
            l_read_name,
            mapq,
            bin,
            n_cigar_op,
            flag,
            l_seq,
            next_ref_id,
            next_pos,
            tlen,
            name_off,
            cigar_off,
            seq_off,
            qual_off,
            aux_off,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Region {
    pub ref_name: String,
    pub start: i32, // 0-based inclusive
    pub end: Option<i32>, // 0-based exclusive
}

impl Region {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let s = spec.trim();
        if let Some((rname, rest)) = s.split_once(':') {
            if let Some((st, en)) = rest.split_once("..") {
                let start = st.parse::<i32>().map_err(|_| format!("invalid region start: {}", spec))?;
                let end = en.parse::<i32>().map_err(|_| format!("invalid region end: {}", spec))?;
                Ok(Self { ref_name: rname.to_string(), start: start.max(0), end: Some(end) })
            } else if let Some((st, en)) = rest.split_once('-') {
                let start = st.parse::<i32>().map_err(|_| format!("invalid region start: {}", spec))?;
                let end = en.parse::<i32>().map_err(|_| format!("invalid region end: {}", spec))?;
                Ok(Self { ref_name: rname.to_string(), start: (start - 1).max(0), end: Some(end) })
            } else {
                let start = rest.parse::<i32>().map_err(|_| format!("invalid region start: {}", spec))?;
                Ok(Self { ref_name: rname.to_string(), start: (start - 1).max(0), end: None })
            }
        } else {
            Ok(Self { ref_name: s.to_string(), start: 0, end: None })
        }
    }

    pub fn matches(&self, hdr: &BamHeader, rec: &BamRecord<'_>) -> bool {
        let rid = match hdr.ref_id_by_name(&self.ref_name) {
            Some(id) => id,
            None => return false,
        };
        if rec.ref_id != rid || !rec.is_mapped() {
            return false;
        }
        let r_end = rec.aligned_end();
        if r_end <= self.start {
            return false;
        }
        if let Some(e) = self.end {
            if rec.pos >= e {
                return false;
            }
        }
        true
    }
}

#[inline]
fn read_i32(data: &[u8], off: usize) -> Result<i32, String> {
    if off + 4 > data.len() {
        return Err("unexpected end of BAM data".to_string());
    }
    Ok(i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]))
}

pub fn read_list_file(path: &str) -> Result<Vec<String>, String> {
    let txt = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read list file {}: {}", path, e))?;
    Ok(txt
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.to_string())
        .collect())
}

pub fn load_bam_inputs(in_files: &[String], list_file: Option<&str>, threads: usize) -> Result<Vec<Vec<u8>>, String> {
    let mut paths = in_files.to_vec();
    if let Some(lf) = list_file {
        paths.extend(read_list_file(lf)?);
    }
    if paths.is_empty() {
        return Ok(vec![crate::bgzf::read_bam_stdin(threads)?]);
    }
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        if p == "-" {
            out.push(crate::bgzf::read_bam_stdin(threads)?);
        } else {
            out.push(crate::bgzf::read_bam_file(std::path::Path::new(&p), threads)?);
        }
    }
    Ok(out)
}

fn bam_header_end(data: &[u8]) -> Result<Option<usize>, String> {
    if data.len() < 8 {
        return Ok(None);
    }
    if &data[..4] != b"BAM\x01" {
        return Err("invalid BAM magic header".to_string());
    }
    let l_text = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let text_end = 8usize.checked_add(l_text).ok_or("BAM header overflow")?;
    if text_end.checked_add(4).map_or(true, |e| e > data.len()) {
        return Ok(None);
    }
    let n_ref = u32::from_le_bytes([
        data[text_end],
        data[text_end + 1],
        data[text_end + 2],
        data[text_end + 3],
    ]) as usize;
    let mut pos = text_end + 4;
    for _ in 0..n_ref {
        if pos + 4 > data.len() {
            return Ok(None);
        }
        let l_name = u32::from_le_bytes([
            data[pos],
            data[pos + 1],
            data[pos + 2],
            data[pos + 3],
        ]) as usize;
        pos = match pos.checked_add(4 + l_name + 4) {
            Some(next) if next <= data.len() => next,
            Some(_) => return Ok(None),
            None => return Err("BAM header overflow".to_string()),
        };
    }
    Ok(Some(pos))
}

/// Find the byte offset immediately after the last complete BAM record in `data`.
#[inline]
pub fn complete_records_end(data: &[u8]) -> usize {
    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let bsize = u32::from_le_bytes([
            data[pos],
            data[pos + 1],
            data[pos + 2],
            data[pos + 3],
        ]) as usize;
        let end = pos + 4 + bsize;
        if bsize < 32 || end > data.len() {
            break;
        }
        pos = end;
    }
    pos
}

/// Fast record count over a buffer containing complete BAM records.
#[inline]
pub fn count_complete_records(data: &[u8]) -> u64 {
    let mut pos = 0usize;
    let mut count = 0u64;
    while pos + 4 <= data.len() {
        let bsize = u32::from_le_bytes([
            data[pos],
            data[pos + 1],
            data[pos + 2],
            data[pos + 3],
        ]) as usize;
        let end = pos + 4 + bsize;
        if bsize < 32 || end > data.len() {
            break;
        }
        count += 1;
        pos = end;
    }
    count
}

/// Stream BAM inputs with bounded memory, invoking `on_header` once per input and
/// `on_records` with slices guaranteed to contain complete BAM records.
pub fn stream_bam_inputs<FH, FR>(
    in_files: &[String],
    list_file: Option<&str>,
    threads: usize,
    mut on_header: FH,
    mut on_records: FR,
) -> Result<(), String>
where
    FH: FnMut(usize, &BamHeader) -> Result<(), String>,
    FR: FnMut(usize, &BamHeader, &[u8]) -> Result<(), String>,
{
    let mut paths = in_files.to_vec();
    if let Some(lf) = list_file {
        paths.extend(read_list_file(lf)?);
    }
    if paths.is_empty() {
        paths.push("-".to_string());
    }

    for (bi, p) in paths.iter().enumerate() {
        let mut hdr: Option<BamHeader> = None;
        let mut hdr_buf: Vec<u8> = Vec::new();
        let mut carry: Vec<u8> = Vec::new();

        let mut handle_chunk = |chunk: &[u8]| -> Result<(), String> {
            let rec_slice = if hdr.is_none() {
                hdr_buf.extend_from_slice(chunk);
                if let Some(end) = bam_header_end(&hdr_buf)? {
                    let parsed = BamHeader::parse(&hdr_buf[..end])?;
                    on_header(bi, &parsed)?;
                    hdr = Some(parsed);
                    let tail = &hdr_buf[end..];
                    if !tail.is_empty() {
                        carry.extend_from_slice(tail);
                    }
                    hdr_buf.clear();
                    &[][..]
                } else {
                    return Ok(());
                }
            } else {
                chunk
            };

            let h = hdr.as_ref().unwrap();
            if carry.is_empty() {
                let done = complete_records_end(rec_slice);
                if done > 0 {
                    on_records(bi, h, &rec_slice[..done])?;
                }
                if done < rec_slice.len() {
                    carry.extend_from_slice(&rec_slice[done..]);
                }
            } else {
                carry.extend_from_slice(rec_slice);
                let done = complete_records_end(&carry);
                if done > 0 {
                    on_records(bi, h, &carry[..done])?;
                    let rem = carry.len() - done;
                    if rem > 0 {
                        carry.copy_within(done.., 0);
                    }
                    carry.truncate(rem);
                }
            }
            Ok(())
        };

        if p == "-" {
            crate::bgzf::stream_bam_stdin(threads, &mut handle_chunk)?;
        } else {
            crate::bgzf::stream_bam_file(std::path::Path::new(p), threads, &mut handle_chunk)?;
        }

        if hdr.is_none() {
            return Err("truncated or invalid BAM header".to_string());
        }
    }
    Ok(())
}

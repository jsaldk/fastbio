use std::io;
use std::path::Path;

use rustc_hash::FxHashMap;

use crate::bgzf::{BgzfReader, FlatBatch};

pub const BAM_FPAIRED: u16 = 0x001;
pub const BAM_FPROPER_PAIR: u16 = 0x002;
pub const BAM_FUNMAP: u16 = 0x004;
pub const BAM_FMUNMAP: u16 = 0x008;
pub const BAM_FREVERSE: u16 = 0x010;
pub const BAM_FMREVERSE: u16 = 0x020;
pub const BAM_FREAD1: u16 = 0x040;
pub const BAM_FREAD2: u16 = 0x080;
pub const BAM_FSECONDARY: u16 = 0x100;
pub const BAM_FQCFAIL: u16 = 0x200;
pub const BAM_FDUP: u16 = 0x400;
pub const BAM_FSUPPLEMENTARY: u16 = 0x800;

pub const CIGAR_OPS: [u8; 9] = *b"MIDNSHP=X";

#[derive(Clone, Debug, Default)]
pub struct ReadGroupInfo {
    pub id: String,
    pub lb: Option<String>,
    pub sm: Option<String>,
    pub pu: Option<String>,
}

#[derive(Clone, Debug)]
pub struct BamHeader {
    pub text: Vec<u8>,
    pub refs: Vec<(String, u32)>,
    pub ref_map: FxHashMap<String, i32>,
}

impl BamHeader {
    pub fn new(text: Vec<u8>, refs: Vec<(String, u32)>) -> Self {
        let mut ref_map = FxHashMap::default();
        ref_map.reserve(refs.len());
        for (i, (name, _)) in refs.iter().enumerate() {
            ref_map.insert(name.clone(), i as i32);
        }
        Self {
            text,
            refs,
            ref_map,
        }
    }

    pub fn encode_bam_header(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"BAM\x01");
        out.extend_from_slice(&(self.text.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.text);
        out.extend_from_slice(&(self.refs.len() as u32).to_le_bytes());
        for (name, len) in &self.refs {
            let l_name = (name.len() + 1) as u32;
            out.extend_from_slice(&l_name.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.push(0);
            out.extend_from_slice(&len.to_le_bytes());
        }
    }

    pub fn sort_order(&self) -> Option<String> {
        for line in self.text.split(|&b| b == b'\n') {
            if line.starts_with(b"@HD\t") {
                for field in line[4..].split(|&b| b == b'\t') {
                    if let Some(rest) = field.strip_prefix(b"SO:") {
                        if let Ok(s) = std::str::from_utf8(rest) {
                            return Some(s.trim().to_string());
                        }
                    }
                }
            }
        }
        None
    }

    pub fn set_sort_order(&mut self, so: &str) {
        let text = std::mem::take(&mut self.text);
        let mut out = Vec::with_capacity(text.len() + 32);
        let mut found_hd = false;
        for line in text.split(|&b| b == b'\n') {
            if line.is_empty() {
                continue;
            }
            if !found_hd && line.starts_with(b"@HD\t") {
                found_hd = true;
                let mut replaced = false;
                let mut first = true;
                for field in line.split(|&b| b == b'\t') {
                    if !first {
                        out.push(b'\t');
                    }
                    first = false;
                    if field.starts_with(b"SO:") {
                        out.extend_from_slice(b"SO:");
                        out.extend_from_slice(so.as_bytes());
                        replaced = true;
                    } else {
                        out.extend_from_slice(field);
                    }
                }
                if !replaced {
                    out.extend_from_slice(b"\tSO:");
                    out.extend_from_slice(so.as_bytes());
                }
                out.push(b'\n');
            } else {
                out.extend_from_slice(line);
                out.push(b'\n');
            }
        }
        if !found_hd {
            let mut prefixed = Vec::with_capacity(out.len() + 32);
            prefixed.extend_from_slice(b"@HD\tVN:1.6\tSO:");
            prefixed.extend_from_slice(so.as_bytes());
            prefixed.push(b'\n');
            prefixed.extend_from_slice(&out);
            self.text = prefixed;
        } else {
            self.text = out;
        }
    }

    pub fn read_groups(&self) -> Vec<ReadGroupInfo> {
        let mut rgs = Vec::new();
        for line in self.text.split(|&b| b == b'\n') {
            if !line.starts_with(b"@RG\t") {
                continue;
            }
            let mut info = ReadGroupInfo::default();
            for field in line[4..].split(|&b| b == b'\t') {
                if let Some(v) = field.strip_prefix(b"ID:") {
                    info.id = String::from_utf8_lossy(v).into_owned();
                } else if let Some(v) = field.strip_prefix(b"LB:") {
                    info.lb = Some(String::from_utf8_lossy(v).into_owned());
                } else if let Some(v) = field.strip_prefix(b"SM:") {
                    info.sm = Some(String::from_utf8_lossy(v).into_owned());
                } else if let Some(v) = field.strip_prefix(b"PU:") {
                    info.pu = Some(String::from_utf8_lossy(v).into_owned());
                }
            }
            if !info.id.is_empty() {
                rgs.push(info);
            }
        }
        rgs
    }

    pub fn add_pg_record(&mut self, base_id: &str, pn: &str, vn: &str, cl: &str) -> String {
        let mut existing_ids: Vec<String> = Vec::new();
        for line in self.text.split(|&b| b == b'\n') {
            if line.starts_with(b"@PG\t") {
                for field in line[4..].split(|&b| b == b'\t') {
                    if let Some(v) = field.strip_prefix(b"ID:") {
                        existing_ids.push(String::from_utf8_lossy(v).into_owned());
                    }
                }
            }
        }
        let mut chosen = base_id.to_string();
        if existing_ids.contains(&chosen) {
            let mut n = 1usize;
            while existing_ids.contains(&format!("{}.{}", base_id, n)) {
                n += 1;
            }
            chosen = format!("{}.{}", base_id, n);
        }
        if !self.text.is_empty() && *self.text.last().unwrap() != b'\n' {
            self.text.push(b'\n');
        }
        let line = format!("@PG\tID:{}\tVN:{}\tCL:{}\tPN:{}\n", chosen, vn, cl, pn);
        self.text.extend_from_slice(line.as_bytes());
        chosen
    }

    pub fn add_comment(&mut self, comment: &str) {
        if !self.text.is_empty() && *self.text.last().unwrap() != b'\n' {
            self.text.push(b'\n');
        }
        self.text.extend_from_slice(b"@CO\t");
        self.text.extend_from_slice(comment.as_bytes());
        self.text.push(b'\n');
    }

    pub fn replace_read_groups(&mut self, rg_line: &str) {
        let text = std::mem::take(&mut self.text);
        let mut out = Vec::with_capacity(text.len() + rg_line.len() + 2);
        let mut inserted = false;
        for line in text.split(|&b| b == b'\n') {
            if line.is_empty() {
                continue;
            }
            if line.starts_with(b"@RG\t") {
                if !inserted {
                    out.extend_from_slice(rg_line.as_bytes());
                    out.push(b'\n');
                    inserted = true;
                }
                continue;
            }
            if !inserted && (line.starts_with(b"@PG\t") || line.starts_with(b"@CO\t")) {
                out.extend_from_slice(rg_line.as_bytes());
                out.push(b'\n');
                inserted = true;
            }
            out.extend_from_slice(line);
            out.push(b'\n');
        }
        if !inserted {
            out.extend_from_slice(rg_line.as_bytes());
            out.push(b'\n');
        }
        self.text = out;
    }
}

/// Zero-copy view of a validated BAM record body (excluding leading 4-byte `block_size`).
#[derive(Clone, Copy)]
pub struct BamRecRef<'a> {
    pub raw: &'a [u8],
}

impl<'a> BamRecRef<'a> {
    #[inline(always)]
    pub fn from_validated(raw: &'a [u8]) -> Self {
        Self { raw }
    }

    #[inline]
    pub fn validate(raw: &'a [u8], n_ref: i32) -> io::Result<Self> {
        if raw.len() < 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BAM record (< 32 bytes)",
            ));
        }
        let tid = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let l_read_name = raw[8] as usize;
        let n_cigar_op = u16::from_le_bytes([raw[12], raw[13]]) as usize;
        let l_seq = i32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let mtid = i32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);

        if l_read_name == 0 || l_seq < 0 || tid < -1 || tid >= n_ref || mtid < -1 || mtid >= n_ref {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BAM record header fields",
            ));
        }
        let l_seq_u = l_seq as usize;
        let fixed = 32usize + l_read_name + n_cigar_op * 4 + ((l_seq_u + 1) >> 1) + l_seq_u;
        if fixed > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BAM record payload",
            ));
        }
        Ok(Self { raw })
    }

    #[inline(always)]
    pub fn tid(&self) -> i32 {
        i32::from_le_bytes([self.raw[0], self.raw[1], self.raw[2], self.raw[3]])
    }

    #[inline(always)]
    pub fn pos(&self) -> i32 {
        i32::from_le_bytes([self.raw[4], self.raw[5], self.raw[6], self.raw[7]])
    }

    #[inline(always)]
    pub fn l_read_name(&self) -> usize {
        self.raw[8] as usize
    }

    #[inline(always)]
    pub fn mapq(&self) -> u8 {
        self.raw[9]
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn bin(&self) -> u16 {
        u16::from_le_bytes([self.raw[10], self.raw[11]])
    }

    #[inline(always)]
    pub fn n_cigar_op(&self) -> usize {
        u16::from_le_bytes([self.raw[12], self.raw[13]]) as usize
    }

    #[inline(always)]
    pub fn flag(&self) -> u16 {
        u16::from_le_bytes([self.raw[14], self.raw[15]])
    }

    #[inline(always)]
    pub fn l_seq(&self) -> usize {
        i32::from_le_bytes([self.raw[16], self.raw[17], self.raw[18], self.raw[19]]) as usize
    }

    #[inline(always)]
    pub fn mtid(&self) -> i32 {
        i32::from_le_bytes([self.raw[20], self.raw[21], self.raw[22], self.raw[23]])
    }

    #[inline(always)]
    pub fn mpos(&self) -> i32 {
        i32::from_le_bytes([self.raw[24], self.raw[25], self.raw[26], self.raw[27]])
    }

    #[inline(always)]
    pub fn tlen(&self) -> i32 {
        i32::from_le_bytes([self.raw[28], self.raw[29], self.raw[30], self.raw[31]])
    }

    #[inline(always)]
    pub fn qname(&self) -> &'a [u8] {
        let len = self.l_read_name();
        let s = &self.raw[32..32 + len];
        if s.last() == Some(&0) {
            &s[..len - 1]
        } else {
            s
        }
    }

    #[inline(always)]
    pub fn cigar_offset(&self) -> usize {
        32 + self.l_read_name()
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn cigar_op(&self, idx: usize) -> u32 {
        let off = self.cigar_offset() + idx * 4;
        u32::from_le_bytes([
            self.raw[off],
            self.raw[off + 1],
            self.raw[off + 2],
            self.raw[off + 3],
        ])
    }

    #[inline(always)]
    pub fn seq_offset(&self) -> usize {
        self.cigar_offset() + self.n_cigar_op() * 4
    }

    #[inline(always)]
    pub fn seq_packed(&self) -> &'a [u8] {
        let off = self.seq_offset();
        let bytes = (self.l_seq() + 1) >> 1;
        &self.raw[off..off + bytes]
    }

    #[inline(always)]
    pub fn qual_offset(&self) -> usize {
        self.seq_offset() + ((self.l_seq() + 1) >> 1)
    }

    #[inline(always)]
    pub fn qual(&self) -> &'a [u8] {
        let off = self.qual_offset();
        &self.raw[off..off + self.l_seq()]
    }

    #[inline(always)]
    pub fn aux_offset(&self) -> usize {
        self.qual_offset() + self.l_seq()
    }

    #[inline(always)]
    pub fn aux(&self) -> &'a [u8] {
        &self.raw[self.aux_offset()..]
    }

    #[inline]
    pub fn is_unmapped(&self) -> bool {
        (self.flag() & BAM_FUNMAP) != 0
    }

    #[inline]
    pub fn is_reverse(&self) -> bool {
        (self.flag() & BAM_FREVERSE) != 0
    }

    #[inline]
    pub fn ref_len(&self) -> i32 {
        if self.is_unmapped() {
            return 1;
        }
        let n = self.n_cigar_op();
        if n == 0 {
            return 1;
        }
        let mut rlen = 0i32;
        let base = self.cigar_offset();
        for i in 0..n {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let op = op_len & 0x0F;
            if op == 0 || op == 2 || op == 3 || op == 7 || op == 8 {
                rlen += (op_len >> 4) as i32;
            }
        }
        if rlen == 0 { 1 } else { rlen }
    }

    #[inline]
    pub fn end_pos(&self) -> i32 {
        self.pos() + self.ref_len()
    }

    /// 1-based alignment end (inclusive), matching htsjdk `getAlignmentEnd()`.
    #[inline]
    pub fn alignment_end_1based(&self) -> i32 {
        if self.is_unmapped() {
            return 0;
        }
        let n = self.n_cigar_op();
        if n == 0 {
            return self.pos() + 1;
        }
        let mut rlen = 0i32;
        let base = self.cigar_offset();
        for i in 0..n {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let op = op_len & 0x0F;
            if op == 0 || op == 2 || op == 3 || op == 7 || op == 8 {
                rlen += (op_len >> 4) as i32;
            }
        }
        self.pos() + rlen
    }

    /// 1-based unclipped start (`pos_1based - leading_clips`), matching htsjdk `getUnclippedStart()`.
    #[inline]
    pub fn unclipped_start_1based(&self) -> i32 {
        let mut start = self.pos() + 1;
        let n = self.n_cigar_op();
        let base = self.cigar_offset();
        for i in 0..n {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let op = op_len & 0x0F;
            if op == 4 || op == 5 {
                start -= (op_len >> 4) as i32;
            } else {
                break;
            }
        }
        start
    }

    /// 1-based unclipped end (`alignment_end_1based + trailing_clips`), matching htsjdk `getUnclippedEnd()`.
    #[inline]
    pub fn unclipped_end_1based(&self) -> i32 {
        let n = self.n_cigar_op();
        let base = self.cigar_offset();
        let mut rlen = 0i32;
        for i in 0..n {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let op = op_len & 0x0F;
            if op == 0 || op == 2 || op == 3 || op == 7 || op == 8 {
                rlen += (op_len >> 4) as i32;
            }
        }
        let mut end = self.pos() + rlen;
        for i in (0..n).rev() {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let op = op_len & 0x0F;
            if op == 4 || op == 5 {
                end += (op_len >> 4) as i32;
            } else {
                break;
            }
        }
        end
    }

    /// Unclipped 5' position (1-based): `unclipped_end` if reverse strand, else `unclipped_start`.
    #[inline]
    pub fn unclipped_five_prime(&self) -> i32 {
        if self.is_reverse() {
            self.unclipped_end_1based()
        } else {
            self.unclipped_start_1based()
        }
    }

    /// Format CIGAR string into `buf`.
    pub fn format_cigar(&self, buf: &mut Vec<u8>) {
        let n = self.n_cigar_op();
        if n == 0 {
            buf.push(b'*');
            return;
        }
        let mut ibuf = itoa::Buffer::new();
        let base = self.cigar_offset();
        for i in 0..n {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let len = op_len >> 4;
            let op = (op_len & 0x0F) as usize;
            buf.extend_from_slice(ibuf.format(len).as_bytes());
            buf.push(if op < CIGAR_OPS.len() { CIGAR_OPS[op] } else { b'?' });
        }
    }

    /// Find an aux string (`Z`) tag by 2-byte key (e.g. `b"RG"`, `b"MC"`, `b"DT"`).
    #[inline]
    pub fn get_aux_z(&self, key: &[u8; 2]) -> Option<&'a [u8]> {
        let aux = self.aux();
        let mut p = 0;
        while p + 3 <= aux.len() {
            let k0 = aux[p];
            let k1 = aux[p + 1];
            let vt = aux[p + 2];
            p += 3;
            let end = aux_value_end(aux, p, vt)?;
            if k0 == key[0] && k1 == key[1] && vt == b'Z' {
                let s = &aux[p..end];
                return Some(if s.last() == Some(&0) { &s[..s.len() - 1] } else { s });
            }
            p = end;
        }
        None
    }

    /// Find an aux integer tag by 2-byte key (e.g. `b"NM"`, `b"MQ"`).
    #[allow(dead_code)]
    #[inline]
    pub fn get_aux_int(&self, key: &[u8; 2]) -> Option<i64> {
        let aux = self.aux();
        let mut p = 0;
        while p + 3 <= aux.len() {
            let k0 = aux[p];
            let k1 = aux[p + 1];
            let vt = aux[p + 2];
            p += 3;
            let end = aux_value_end(aux, p, vt)?;
            if k0 == key[0] && k1 == key[1] {
                return match vt {
                    b'c' => Some((aux[p] as i8) as i64),
                    b'C' => Some(aux[p] as i64),
                    b's' => Some(i16::from_le_bytes([aux[p], aux[p + 1]]) as i64),
                    b'S' => Some(u16::from_le_bytes([aux[p], aux[p + 1]]) as i64),
                    b'i' => Some(i32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]) as i64),
                    b'I' => Some(u32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]) as i64),
                    _ => None,
                };
            }
            p = end;
        }
        None
    }
}

#[inline]
pub fn aux_value_end(aux: &[u8], start: usize, vtype: u8) -> Option<usize> {
    match vtype {
        b'A' | b'c' | b'C' => (start < aux.len()).then_some(start + 1),
        b's' | b'S' => (start + 2 <= aux.len()).then_some(start + 2),
        b'i' | b'I' | b'f' => (start + 4 <= aux.len()).then_some(start + 4),
        b'Z' | b'H' => match memchr::memchr(0, &aux[start..]) {
            Some(off) => Some(start + off + 1),
            None => Some(aux.len()),
        },
        b'B' => {
            if start + 5 > aux.len() {
                return None;
            }
            let elem_size = match aux[start] {
                b'c' | b'C' => 1usize,
                b's' | b'S' => 2usize,
                b'i' | b'I' | b'f' => 4usize,
                _ => return None,
            };
            let count = u32::from_le_bytes([
                aux[start + 1],
                aux[start + 2],
                aux[start + 3],
                aux[start + 4],
            ]) as usize;
            let end = start + 5 + count.checked_mul(elem_size)?;
            (end <= aux.len()).then_some(end)
        }
        _ => None,
    }
}

/// Remove any aux tags whose 2-byte key is in `remove_keys`, writing kept aux bytes to `dst`.
pub fn copy_aux_filtering(aux: &[u8], remove_keys: &[[u8; 2]], dst: &mut Vec<u8>) {
    let mut p = 0;
    while p + 3 <= aux.len() {
        let tag_start = p;
        let k = [aux[p], aux[p + 1]];
        let vt = aux[p + 2];
        p += 3;
        let Some(end) = aux_value_end(aux, p, vt) else {
            break;
        };
        if !remove_keys.contains(&k) {
            dst.extend_from_slice(&aux[tag_start..end]);
        }
        p = end;
    }
}

#[inline]
pub fn append_aux_z(dst: &mut Vec<u8>, key: &[u8; 2], val: &[u8]) {
    dst.push(key[0]);
    dst.push(key[1]);
    dst.push(b'Z');
    dst.extend_from_slice(val);
    dst.push(0);
}

#[inline]
pub fn append_aux_int(dst: &mut Vec<u8>, key: &[u8; 2], v: i32) {
    dst.push(key[0]);
    dst.push(key[1]);
    if v >= 0 && v <= u8::MAX as i32 {
        dst.push(b'C');
        dst.push(v as u8);
    } else if v >= 0 && v <= u16::MAX as i32 {
        dst.push(b'S');
        dst.extend_from_slice(&(v as u16).to_le_bytes());
    } else if v >= i8::MIN as i32 && v <= i8::MAX as i32 {
        dst.push(b'c');
        dst.push((v as i8) as u8);
    } else if v >= i16::MIN as i32 && v <= i16::MAX as i32 {
        dst.push(b's');
        dst.extend_from_slice(&(v as i16).to_le_bytes());
    } else {
        dst.push(b'i');
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

/// Compute unclipped end 1-based from a CIGAR ASCII string (e.g. `MC` tag) and 1-based pos.
pub fn unclipped_end_from_cigar_str(pos_1based: i32, cigar: &[u8]) -> i32 {
    let mut rlen = 0i32;
    let mut trailing_clip = 0i32;
    let mut i = 0;
    while i < cigar.len() {
        let mut val = 0i32;
        while i < cigar.len() && cigar[i].is_ascii_digit() {
            val = val * 10 + (cigar[i] - b'0') as i32;
            i += 1;
        }
        if i >= cigar.len() {
            break;
        }
        let op = cigar[i];
        i += 1;
        match op {
            b'M' | b'D' | b'N' | b'=' | b'X' => {
                rlen += val;
                trailing_clip = 0;
            }
            b'S' | b'H' => {
                trailing_clip += val;
            }
            _ => {
                trailing_clip = 0;
            }
        }
    }
    pos_1based - 1 + rlen + trailing_clip
}

/// Compute unclipped start 1-based from a CIGAR ASCII string (e.g. `MC` tag) and 1-based pos.
pub fn unclipped_start_from_cigar_str(pos_1based: i32, cigar: &[u8]) -> i32 {
    let mut lead = 0i32;
    let mut i = 0;
    while i < cigar.len() {
        let mut val = 0i32;
        while i < cigar.len() && cigar[i].is_ascii_digit() {
            val = val * 10 + (cigar[i] - b'0') as i32;
            i += 1;
        }
        if i >= cigar.len() {
            break;
        }
        let op = cigar[i];
        i += 1;
        if op == b'S' || op == b'H' {
            lead += val;
        } else {
            break;
        }
    }
    pos_1based - lead
}

#[inline]
pub fn reg2bin(beg: i32, mut end: i32) -> u16 {
    end -= 1;
    if (beg >> 14) == (end >> 14) {
        return (((1 << 15) - 1) / 7 + (beg >> 14)) as u16;
    }
    if (beg >> 17) == (end >> 17) {
        return (((1 << 12) - 1) / 7 + (beg >> 17)) as u16;
    }
    if (beg >> 20) == (end >> 20) {
        return (((1 << 9) - 1) / 7 + (beg >> 20)) as u16;
    }
    if (beg >> 23) == (end >> 23) {
        return (((1 << 6) - 1) / 7 + (beg >> 23)) as u16;
    }
    if (beg >> 26) == (end >> 26) {
        return (1 + (beg >> 26)) as u16;
    }
    0
}

pub struct BamReader {
    bgzf: BgzfReader,
    pub header: BamHeader,
    batch: FlatBatch,
    pos: usize,
    span_idx: usize,
    scratch: Vec<u8>,
}

impl BamReader {
    pub fn open<P: AsRef<Path>>(path: P, threads: usize) -> io::Result<Self> {
        let bgzf = BgzfReader::open_path(path, threads)?;
        Self::from_bgzf(bgzf)
    }

    pub fn from_bgzf(bgzf: BgzfReader) -> io::Result<Self> {
        let mut r = Self {
            bgzf,
            header: BamHeader::new(Vec::new(), Vec::new()),
            batch: FlatBatch::new(),
            pos: 0,
            span_idx: 0,
            scratch: Vec::with_capacity(4096),
        };
        r.header = r.read_header()?;
        Ok(r)
    }

    fn refill_batch(&mut self) -> io::Result<bool> {
        loop {
            if self.pos < self.batch.slab.len() {
                return Ok(true);
            }
            self.pos = 0;
            self.span_idx = 0;
            if !self.bgzf.fill_flat_batch(&mut self.batch, 0, None)? {
                return Ok(false);
            }
        }
    }

    #[inline]
    fn voffset_at(&mut self, slab_pos: usize) -> u64 {
        let spans = &self.batch.spans;
        while self.span_idx < spans.len() && slab_pos >= spans[self.span_idx].end {
            self.span_idx += 1;
        }
        if self.span_idx < spans.len() {
            let sp = spans[self.span_idx];
            if slab_pos >= sp.start && slab_pos < sp.end {
                return (sp.coffset << 16) | ((slab_pos - sp.start) as u64);
            }
        }
        self.bgzf.current_coffset() << 16
    }

    fn read_exact_bytes(&mut self, mut dst: &mut [u8]) -> io::Result<bool> {
        let mut read_any = false;
        while !dst.is_empty() {
            if !self.refill_batch()? {
                if !read_any {
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF inside BAM stream",
                ));
            }
            let avail = self.batch.slab.len() - self.pos;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.batch.slab[self.pos..self.pos + take]);
            self.pos += take;
            dst = &mut dst[take..];
            read_any = true;
        }
        Ok(true)
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        if !self.read_exact_bytes(&mut b)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading BAM header u32",
            ));
        }
        Ok(u32::from_le_bytes(b))
    }

    fn read_header(&mut self) -> io::Result<BamHeader> {
        if !self.bgzf.fill_flat_batch(&mut self.batch, 0, Some(2))? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty BAM stream",
            ));
        }
        let mut magic = [0u8; 4];
        if !self.read_exact_bytes(&mut magic)? || &magic != b"BAM\x01" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BAM magic (expected BAM\\x01)",
            ));
        }
        let l_text = self.read_u32()? as usize;
        let mut text = vec![0u8; l_text];
        if l_text > 0 && !self.read_exact_bytes(&mut text)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM header text",
            ));
        }
        while text.last() == Some(&0) {
            text.pop();
        }
        let n_ref = self.read_u32()? as usize;
        let mut refs = Vec::with_capacity(n_ref);
        for _ in 0..n_ref {
            let l_name = self.read_u32()? as usize;
            if l_name == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BAM reference name length is 0",
                ));
            }
            let mut name_buf = vec![0u8; l_name];
            if !self.read_exact_bytes(&mut name_buf)? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated BAM reference name",
                ));
            }
            if name_buf.last() == Some(&0) {
                name_buf.pop();
            }
            let name = String::from_utf8(name_buf).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 BAM reference name")
            })?;
            let l_ref = self.read_u32()?;
            refs.push((name, l_ref));
        }
        Ok(BamHeader::new(text, refs))
    }

    #[inline]
    pub fn next_record(&mut self) -> io::Result<Option<BamRecRef<'_>>> {
        if self.pos >= self.batch.slab.len() && !self.refill_batch()? {
            return Ok(None);
        }
        let n_ref = self.header.refs.len() as i32;
        let rem = self.batch.slab.len() - self.pos;
        if rem >= 4 {
            let p = self.pos;
            let bsize = u32::from_le_bytes([
                self.batch.slab[p],
                self.batch.slab[p + 1],
                self.batch.slab[p + 2],
                self.batch.slab[p + 3],
            ]) as usize;
            if rem >= 4 + bsize {
                let start = p + 4;
                let end = start + bsize;
                self.pos = end;
                return Ok(Some(BamRecRef::validate(&self.batch.slab[start..end], n_ref)?));
            }
        }

        let mut len_buf = [0u8; 4];
        if !self.read_exact_bytes(&mut len_buf)? {
            return Ok(None);
        }
        let bsize = u32::from_le_bytes(len_buf) as usize;
        self.scratch.resize(bsize, 0);
        let mut buf = std::mem::take(&mut self.scratch);
        let res = self.read_exact_bytes(&mut buf);
        self.scratch = buf;
        if !res? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        Ok(Some(BamRecRef::validate(&self.scratch[..bsize], n_ref)?))
    }

    #[inline]
    pub fn next_record_with_voff(&mut self) -> io::Result<Option<(BamRecRef<'_>, u64, u64)>> {
        if self.pos >= self.batch.slab.len() && !self.refill_batch()? {
            return Ok(None);
        }
        let beg_voff = self.voffset_at(self.pos);
        let n_ref = self.header.refs.len() as i32;

        let rem = self.batch.slab.len() - self.pos;
        if rem >= 4 {
            let p = self.pos;
            let bsize = u32::from_le_bytes([
                self.batch.slab[p],
                self.batch.slab[p + 1],
                self.batch.slab[p + 2],
                self.batch.slab[p + 3],
            ]) as usize;
            if rem >= 4 + bsize {
                let start = p + 4;
                let end = start + bsize;
                self.pos = end;
                let end_voff = self.voffset_at(end);
                let rec = BamRecRef::validate(&self.batch.slab[start..end], n_ref)?;
                return Ok(Some((rec, beg_voff, end_voff)));
            }
        }

        let mut len_buf = [0u8; 4];
        if !self.read_exact_bytes(&mut len_buf)? {
            return Ok(None);
        }
        let bsize = u32::from_le_bytes(len_buf) as usize;
        self.scratch.resize(bsize, 0);
        let mut buf = std::mem::take(&mut self.scratch);
        let res = self.read_exact_bytes(&mut buf);
        self.scratch = buf;
        if !res? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        let end_voff = self.voffset_at(self.pos);
        let rec = BamRecRef::validate(&self.scratch[..bsize], n_ref)?;
        Ok(Some((rec, beg_voff, end_voff)))
    }

    /// Double-buffered pipelined record walker using `rayon::join`. Zero-deadlock on error.
    pub fn for_each_record_pipelined<F>(&mut self, mut visit: F) -> io::Result<()>
    where
        F: FnMut(BamRecRef<'_>) -> io::Result<()> + Send,
    {
        let n_ref = self.header.refs.len() as i32;
        let threads = self.bgzf.threads();
        if threads <= 1 {
            while let Some(rec) = self.next_record()? {
                visit(rec)?;
            }
            return Ok(());
        }

        let mut cur_buf = std::mem::replace(&mut self.batch, FlatBatch::new());
        let mut cur_start = self.pos;
        self.pos = 0;
        self.span_idx = 0;

        let mut next_buf = FlatBatch::new();
        let mut carry: Vec<u8> = Vec::with_capacity(4096);

        let scan_slab = |slab: &[u8],
                         start_off: usize,
                         carry: &mut Vec<u8>,
                         visit: &mut F|
         -> io::Result<()> {
            let mut p = start_off;
            if !carry.is_empty() {
                if carry.len() < 4 {
                    let take = (4 - carry.len()).min(slab.len() - p);
                    carry.extend_from_slice(&slab[p..p + take]);
                    p += take;
                    if carry.len() < 4 {
                        return Ok(());
                    }
                }
                let bsize = u32::from_le_bytes([carry[0], carry[1], carry[2], carry[3]]) as usize;
                let total_need = 4 + bsize;
                if carry.len() < total_need {
                    let take = (total_need - carry.len()).min(slab.len() - p);
                    carry.extend_from_slice(&slab[p..p + take]);
                    p += take;
                }
                if carry.len() == total_need {
                    let rec = BamRecRef::validate(&carry[4..total_need], n_ref)?;
                    visit(rec)?;
                    carry.clear();
                } else {
                    return Ok(());
                }
            }

            let len = slab.len();
            while p + 4 <= len {
                let bsize = u32::from_le_bytes([slab[p], slab[p + 1], slab[p + 2], slab[p + 3]]) as usize;
                let end = p + 4 + bsize;
                if end > len {
                    break;
                }
                let rec = BamRecRef::validate(&slab[p + 4..end], n_ref)?;
                visit(rec)?;
                p = end;
            }
            if p < len {
                carry.extend_from_slice(&slab[p..len]);
            }
            Ok(())
        };

        let bgzf = &mut self.bgzf;
        loop {
            let (fill_res, scan_res) = rayon::join(
                || bgzf.fill_flat_batch(&mut next_buf, 0, None),
                || scan_slab(&cur_buf.slab, cur_start, &mut carry, &mut visit),
            );
            scan_res?;
            let got_more = fill_res?;
            cur_start = 0;
            if !got_more {
                break;
            }
            std::mem::swap(&mut cur_buf, &mut next_buf);
        }

        if !carry.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        Ok(())
    }

    pub fn for_each_record_with_voff_pipelined<F>(&mut self, mut visit: F) -> io::Result<()>
    where
        F: FnMut(BamRecRef<'_>, u64, u64) -> io::Result<()> + Send,
    {
        let n_ref = self.header.refs.len() as i32;
        let threads = self.bgzf.threads();
        if threads <= 1 {
            while let Some((rec, bv, ev)) = self.next_record_with_voff()? {
                visit(rec, bv, ev)?;
            }
            return Ok(());
        }

        let mut cur_buf = std::mem::replace(&mut self.batch, FlatBatch::new());
        let mut cur_start = self.pos;
        self.pos = 0;
        self.span_idx = 0;

        let mut next_buf = FlatBatch::new();
        let mut carry: Vec<u8> = Vec::with_capacity(4096);
        let mut carry_beg_voff: u64 = 0;

        let voff_in = |spans: &[crate::bgzf::BlockSpan],
                       span_i: &mut usize,
                       pos: usize,
                       fallback_coff: u64|
         -> u64 {
            while *span_i < spans.len() && pos >= spans[*span_i].end {
                *span_i += 1;
            }
            if *span_i < spans.len() {
                let sp = spans[*span_i];
                if pos >= sp.start && pos < sp.end {
                    return (sp.coffset << 16) | ((pos - sp.start) as u64);
                }
            }
            fallback_coff << 16
        };

        let bgzf = &mut self.bgzf;
        loop {
            let after_cur_coff = bgzf.current_coffset();
            let (fill_res, scan_res) = rayon::join(
                || bgzf.fill_flat_batch(&mut next_buf, 0, None),
                || -> io::Result<()> {
                    let slab = &cur_buf.slab;
                    let spans = &cur_buf.spans;
                    let mut span_i = 0usize;
                    let mut p = cur_start;

                    if !carry.is_empty() {
                        if carry.len() < 4 {
                            let take = (4 - carry.len()).min(slab.len() - p);
                            carry.extend_from_slice(&slab[p..p + take]);
                            p += take;
                            if carry.len() < 4 {
                                return Ok(());
                            }
                        }
                        let bsize =
                            u32::from_le_bytes([carry[0], carry[1], carry[2], carry[3]]) as usize;
                        let total_need = 4 + bsize;
                        if carry.len() < total_need {
                            let take = (total_need - carry.len()).min(slab.len() - p);
                            carry.extend_from_slice(&slab[p..p + take]);
                            p += take;
                        }
                        if carry.len() == total_need {
                            let ev = voff_in(spans, &mut span_i, p, after_cur_coff);
                            let rec = BamRecRef::validate(&carry[4..total_need], n_ref)?;
                            visit(rec, carry_beg_voff, ev)?;
                            carry.clear();
                        } else {
                            return Ok(());
                        }
                    }

                    let len = slab.len();
                    while p + 4 <= len {
                        let bsize =
                            u32::from_le_bytes([slab[p], slab[p + 1], slab[p + 2], slab[p + 3]])
                                as usize;
                        let end = p + 4 + bsize;
                        if end > len {
                            break;
                        }
                        let bv = voff_in(spans, &mut span_i, p, after_cur_coff);
                        let ev = voff_in(spans, &mut span_i, end, after_cur_coff);
                        let rec = BamRecRef::validate(&slab[p + 4..end], n_ref)?;
                        visit(rec, bv, ev)?;
                        p = end;
                    }
                    if p < len {
                        carry_beg_voff = voff_in(spans, &mut span_i, p, after_cur_coff);
                        carry.extend_from_slice(&slab[p..len]);
                    }
                    Ok(())
                },
            );
            scan_res?;
            let got_more = fill_res?;
            cur_start = 0;
            if !got_more {
                break;
            }
            std::mem::swap(&mut cur_buf, &mut next_buf);
        }

        if !carry.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        Ok(())
    }

    /// Zero-copy parallel-ready batch: decompresses directly into internal reusable `batch.slab`,
    /// preserving any partial trailing record from the previous batch, and returns `(&[u8], &[(usize, usize)])`
    /// of ALL complete validated records in the batch with ZERO record copying!
    #[allow(clippy::type_complexity)]
    pub fn next_zero_copy_batch<'a>(
        &'a mut self,
        spans: &'a mut Vec<(usize, usize)>,
    ) -> io::Result<Option<(&'a [u8], &'a [(usize, usize)])>> {
        spans.clear();
        let n_ref = self.header.refs.len() as i32;

        loop {
            let rem = self.batch.slab.len() - self.pos;
            if self.pos > 0 && rem > 0 {
                self.batch.slab.copy_within(self.pos.., 0);
            }
            self.batch.slab.truncate(rem);
            self.pos = 0;

            let mut got_more = false;
            if rem < 1024 * 1024 {
                got_more = self.bgzf.fill_flat_batch(&mut self.batch, rem, None)?;
            }

            let total = self.batch.slab.len();
            if total == 0 {
                return Ok(None);
            }

            let mut p = 0;
            while p + 4 <= total {
                let bsize = u32::from_le_bytes([
                    self.batch.slab[p],
                    self.batch.slab[p + 1],
                    self.batch.slab[p + 2],
                    self.batch.slab[p + 3],
                ]) as usize;
                if p + 4 + bsize > total {
                    break;
                }
                let start = p + 4;
                let end = start + bsize;
                BamRecRef::validate(&self.batch.slab[start..end], n_ref)?;
                spans.push((start, end));
                p = end;
            }
            self.pos = p;

            if !spans.is_empty() {
                return Ok(Some((&self.batch.slab[..p], spans.as_slice())));
            }
            if !got_more {
                if self.pos < total {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BAM record at EOF",
                    ));
                }
                return Ok(None);
            }
        }
    }

    pub fn next_record_batch(
        &mut self,
        max_bytes: usize,
        slab: &mut Vec<u8>,
        spans: &mut Vec<(usize, usize)>,
    ) -> io::Result<bool> {
        slab.clear();
        spans.clear();
        while slab.len() < max_bytes {
            match self.next_record()? {
                Some(rec) => {
                    let s = slab.len();
                    slab.extend_from_slice(rec.raw);
                    spans.push((s, slab.len()));
                }
                None => break,
            }
        }
        Ok(!spans.is_empty())
    }
}

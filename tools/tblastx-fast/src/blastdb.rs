//! Zero-dependency POSIX `mmap` reader for NCBI BLAST+ v4 and v5 nucleotide databases
//! (`.nin/.nhr/.nsq` and `.nal` multi-volume aliases).

use std::fs::{self, File};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::fasta::split_fasta_header;

extern "C" {
    fn mmap(
        addr: *mut u8,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

struct MmapFile {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Cannot open '{}': {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("Cannot stat '{}': {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Ok(Self { ptr: std::ptr::null_mut(), len: 0 });
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr == usize::MAX as *mut u8 {
            return Err(format!("mmap failed on '{}'", path.display()));
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe { munmap(self.ptr, self.len); }
        }
    }
}

#[inline]
fn be32(d: &[u8], off: usize) -> Result<u32, String> {
    let b = d
        .get(off..off + 4)
        .ok_or_else(|| "BLAST index file truncated".to_string())?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_idx_string(d: &[u8], at: &mut usize) -> Result<String, String> {
    let n = be32(d, *at)? as usize;
    let s = d
        .get(*at + 4..*at + 4 + n)
        .ok_or_else(|| "BLAST index string truncated".to_string())?;
    *at += 4 + n;
    let end = s.iter().rposition(|&c| c != 0).map(|p| p + 1).unwrap_or(0);
    String::from_utf8(s[..end].to_vec()).map_err(|_| "BLAST index string is not UTF-8".into())
}

pub struct NuclVolume {
    pub base: String,
    pub version: u32,
    pub title: String,
    pub date: String,
    pub num_oids: u32,
    pub vol_len: u64,
    pub max_len: u32,
    idx: MmapFile,
    seq: MmapFile,
    hdr: MmapFile,
    hdr_arr: usize,
    seq_arr: usize,
    amb_arr: usize,
}

impl NuclVolume {
    pub fn open(base: &str) -> Result<Self, String> {
        let idx_path = PathBuf::from(format!("{base}.nin"));
        let idx = MmapFile::open(&idx_path)?;
        let d = idx.as_slice();
        let version = be32(d, 0)?;
        if version != 4 && version != 5 {
            return Err(format!("{}: unsupported BLAST DB version {version}", idx_path.display()));
        }
        let seq_type = be32(d, 4)?;
        if seq_type != 0 {
            return Err(format!(
                "{}: expected nucleotide BLAST database (type 0), got type {seq_type}",
                idx_path.display()
            ));
        }
        let mut at = 8usize;
        if version == 5 {
            be32(d, at)?;
            at += 4;
        }
        let title = read_idx_string(d, &mut at)?;
        if version == 5 {
            let _lmdb = read_idx_string(d, &mut at)?;
        }
        let date = read_idx_string(d, &mut at)?;
        let num_oids = be32(d, at)?;
        let lb = d
            .get(at + 4..at + 12)
            .ok_or_else(|| format!("{}: truncated volume length", idx_path.display()))?;
        let vol_len = u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], lb[5], lb[6], lb[7]]);
        let max_len = be32(d, at + 12)?;
        let hdr_arr = at + 16;
        let region = 4 * (num_oids as usize + 1);
        let seq_arr = hdr_arr + region;
        let amb_arr = seq_arr + region;
        if amb_arr + region > d.len() {
            return Err(format!("{}: offset arrays exceed file size", idx_path.display()));
        }

        let seq = MmapFile::open(Path::new(&format!("{base}.nsq")))?;
        let hdr = MmapFile::open(Path::new(&format!("{base}.nhr")))?;

        Ok(Self {
            base: base.to_string(),
            version,
            title,
            date,
            num_oids,
            vol_len,
            max_len,
            idx,
            seq,
            hdr,
            hdr_arr,
            seq_arr,
            amb_arr,
        })
    }

    #[inline]
    fn idx_off(&self, arr: usize, i: u32) -> usize {
        let d = self.idx.as_slice();
        let p = arr + 4 * (i as usize);
        u32::from_be_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]) as usize
    }

    #[inline]
    pub fn nucl_len(&self, oid: u32) -> usize {
        let s = self.idx_off(self.seq_arr, oid);
        let a = self.idx_off(self.amb_arr, oid);
        if a <= s {
            return 0;
        }
        let chunk = &self.seq.as_slice()[s..a];
        let rem = (chunk[chunk.len() - 1] & 3) as usize;
        (chunk.len() - 1) * 4 + rem
    }

    pub fn decode_nucleotide(&self, oid: u32, out: &mut Vec<u8>) {
        let s = self.idx_off(self.seq_arr, oid);
        let a = self.idx_off(self.amb_arr, oid);
        let next_s = self.idx_off(self.seq_arr, oid + 1);
        out.clear();
        if a <= s {
            return;
        }
        let data = self.seq.as_slice();
        let packed = &data[s..a];
        let n_bytes = packed.len();
        let rem = (packed[n_bytes - 1] & 3) as usize;
        let total_bases = (n_bytes - 1) * 4 + rem;
        out.resize(total_bases, 0);

        let full_bytes = n_bytes - 1;
        let mut dst = 0usize;
        for &byte in &packed[..full_bytes] {
            out[dst] = (byte >> 6) & 3;
            out[dst + 1] = (byte >> 4) & 3;
            out[dst + 2] = (byte >> 2) & 3;
            out[dst + 3] = byte & 3;
            dst += 4;
        }
        if rem > 0 {
            let last = packed[full_bytes];
            for k in 0..rem {
                out[dst + k] = (last >> (6 - 2 * k)) & 3;
            }
        }

        if next_s > a + 4 {
            let amb = &data[a..next_s];
            let raw_cnt = u32::from_be_bytes([amb[0], amb[1], amb[2], amb[3]]);
            let is_64 = (raw_cnt & 0x8000_0000) != 0;
            let count = (raw_cnt & 0x7FFF_FFFF) as usize;
            if !is_64 {
                for i in 0..count {
                    let off = 4 + 4 * i;
                    if off + 4 > amb.len() { break; }
                    let rec = u32::from_be_bytes([amb[off], amb[off + 1], amb[off + 2], amb[off + 3]]);
                    let run_len = (((rec >> 24) & 0x0F) as usize) + 1;
                    let pos = (rec & 0x00FF_FFFF) as usize;
                    let end = (pos + run_len).min(total_bases);
                    for x in &mut out[pos..end] {
                        *x = 4;
                    }
                }
            } else {
                let n_recs = count / 2;
                for i in 0..n_recs {
                    let off = 4 + 8 * i;
                    if off + 8 > amb.len() { break; }
                    let w0 = u32::from_be_bytes([amb[off], amb[off + 1], amb[off + 2], amb[off + 3]]);
                    let pos = u32::from_be_bytes([amb[off + 4], amb[off + 5], amb[off + 6], amb[off + 7]]) as usize;
                    let run_len = (((w0 >> 16) & 0x0FFF) as usize) + 1;
                    let end = (pos + run_len).min(total_bases);
                    for x in &mut out[pos..end] {
                        *x = 4;
                    }
                }
            }
        }
    }

    pub fn header_id_and_title(&self, oid: u32) -> (String, String) {
        let s = self.idx_off(self.hdr_arr, oid);
        let e = self.idx_off(self.hdr_arr, oid + 1);
        parse_asn1_defline(&self.hdr.as_slice()[s..e], oid)
    }
}

pub struct NuclBlastDb {
    pub name: String,
    pub vols: Vec<NuclVolume>,
    pub vol_starts: Vec<u32>,
    pub total_length: i64,
    pub num_seqs: usize,
}

impl NuclBlastDb {
    pub fn open(name: &str) -> Result<Self, String> {
        let vol_bases = resolve_volumes(name)?;
        let mut vols = Vec::with_capacity(vol_bases.len());
        let mut vol_starts = Vec::with_capacity(vol_bases.len() + 1);
        let mut acc_oids: u64 = 0;
        let mut total_len: u64 = 0;
        for vb in &vol_bases {
            let v = NuclVolume::open(vb)?;
            vol_starts.push(acc_oids as u32);
            acc_oids += v.num_oids as u64;
            total_len += v.vol_len;
            vols.push(v);
        }
        vol_starts.push(acc_oids as u32);
        Ok(Self {
            name: name.to_string(),
            vols,
            vol_starts,
            total_length: total_len as i64,
            num_seqs: acc_oids as usize,
        })
    }

    #[inline]
    pub fn locate(&self, oid: u32) -> (&NuclVolume, u32) {
        if self.vols.len() == 1 {
            return (&self.vols[0], oid);
        }
        let i = self.vol_starts.partition_point(|&s| s <= oid) - 1;
        (&self.vols[i], oid - self.vol_starts[i])
    }

    #[inline]
    pub fn header_id_and_title(&self, oid: u32) -> (String, String) {
        let (v, local) = self.locate(oid);
        v.header_id_and_title(local)
    }

    #[inline]
    pub fn decode_nucleotide(&self, oid: u32, out: &mut Vec<u8>) {
        let (v, local) = self.locate(oid);
        v.decode_nucleotide(local, out);
    }

    #[inline]
    pub fn nucl_len(&self, oid: u32) -> usize {
        let (v, local) = self.locate(oid);
        v.nucl_len(local)
    }
}

fn resolve_volumes(name: &str) -> Result<Vec<String>, String> {
    let mut search_roots = vec![PathBuf::new()];
    if let Ok(bdb) = std::env::var("BLASTDB") {
        for dir in bdb.split(':') {
            if !dir.is_empty() {
                search_roots.push(PathBuf::from(dir));
            }
        }
    }
    for root in &search_roots {
        let base = if root.as_os_str().is_empty() {
            PathBuf::from(name)
        } else {
            root.join(name)
        };
        let base_str = base.to_string_lossy().to_string();
        if Path::new(&format!("{base_str}.nin")).exists() {
            return Ok(vec![base_str]);
        }
        let alias_path = PathBuf::from(format!("{base_str}.nal"));
        if alias_path.exists() {
            return parse_alias_file(&alias_path);
        }
    }
    Err(format!(
        "BLAST nucleotide database '{}' not found (looked for .nin and .nal)",
        name
    ))
}

fn parse_alias_file(path: &Path) -> Result<Vec<String>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read alias file '{}': {e}", path.display()))?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut vols = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("DBLIST") {
            let mut rest = rest.trim();
            while !rest.is_empty() {
                let tok = if let Some(q) = rest.strip_prefix('"') {
                    if let Some(end) = q.find('"') {
                        let s = &q[..end];
                        rest = q[end + 1..].trim_start();
                        s
                    } else {
                        break;
                    }
                } else {
                    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                    let s = &rest[..end];
                    rest = rest[end..].trim_start();
                    s
                };
                let full = if Path::new(tok).is_absolute() {
                    tok.to_string()
                } else {
                    parent.join(tok).to_string_lossy().to_string()
                };
                vols.extend(resolve_volumes(&full)?);
            }
        }
    }
    if vols.is_empty() {
        return Err(format!("Alias file '{}' contained no DBLIST entries", path.display()));
    }
    Ok(vols)
}

fn parse_asn1_defline(bytes: &[u8], oid: u32) -> (String, String) {
    let mut title: Option<String> = None;
    let mut seqid_str: Option<String> = None;

    let skip_tag_len = |b: &[u8], mut p: usize| -> Option<(u8, Option<usize>, usize)> {
        if p >= b.len() { return None; }
        let tag = b[p];
        p += 1;
        if p >= b.len() { return None; }
        let lb = b[p];
        p += 1;
        if lb == 0x80 {
            Some((tag, None, p))
        } else if lb < 0x80 {
            Some((tag, Some(lb as usize), p))
        } else {
            let n = (lb & 0x7F) as usize;
            if n > 4 || p + n > b.len() { return None; }
            let mut len = 0usize;
            for k in 0..n {
                len = (len << 8) | (b[p + k] as usize);
            }
            Some((tag, Some(len), p + n))
        }
    };

    if let Some((0x30, _, p1)) = skip_tag_len(bytes, 0) {
        if let Some((0x30, _, p2)) = skip_tag_len(bytes, p1) {
            let mut i = p2;
            while i < bytes.len() {
                if bytes[i] == 0x00 && bytes.get(i + 1) == Some(&0x00) { break; }
                let Some((tag, len_opt, val_start)) = skip_tag_len(bytes, i) else { break; };
                if tag == 0xA0 {
                    if let Some((0x1A, Some(slen), sstart)) = skip_tag_len(bytes, val_start) {
                        if let Some(sl) = bytes.get(sstart..sstart + slen) {
                            if let Ok(s) = std::str::from_utf8(sl) {
                                title = Some(s.to_string());
                            }
                        }
                    }
                } else if tag == 0xA1 {
                    let end = len_opt
                        .map(|l| (val_start + l).min(bytes.len()))
                        .unwrap_or_else(|| find_eoc(bytes, val_start));
                    seqid_str = extract_seqid(&bytes[val_start..end]);
                    break;
                }
                i = len_opt.map(|l| val_start + l).unwrap_or_else(|| find_eoc(bytes, val_start));
            }
        }
    }

    let raw_title = title.unwrap_or_default();
    let id = match seqid_str {
        Some(s) if !s.is_empty() && !s.starts_with("gnl|BL_ORD_ID|") => s,
        _ => {
            let (first_tok, _) = split_fasta_header(&raw_title);
            if !first_tok.is_empty() {
                first_tok
            } else {
                format!("Subject_{}", oid + 1)
            }
        }
    };
    let full_title = if raw_title.is_empty() { id.clone() } else { raw_title };
    (id, full_title)
}

fn find_eoc(b: &[u8], start: usize) -> usize {
    let mut depth = 1usize;
    let mut p = start;
    while p < b.len() && depth > 0 {
        if b[p] == 0x00 && b.get(p + 1) == Some(&0x00) {
            depth -= 1;
            p += 2;
            continue;
        }
        let tag = b[p];
        p += 1;
        if p >= b.len() { break; }
        let lb = b[p];
        p += 1;
        if lb == 0x80 {
            if tag & 0x20 != 0 { depth += 1; }
        } else if lb < 0x80 {
            p += lb as usize;
        } else {
            let n = (lb & 0x7F) as usize;
            let mut len = 0usize;
            for k in 0..n.min(4) {
                if p + k < b.len() { len = (len << 8) | (b[p + k] as usize); }
            }
            p += n + len;
        }
    }
    p.min(b.len())
}

fn extract_seqid(buf: &[u8]) -> Option<String> {
    let mut strings: Vec<String> = Vec::new();
    let mut p = 0usize;
    while p + 2 <= buf.len() {
        let tag = buf[p];
        let lb = buf[p + 1];
        if tag == 0x1A && lb < 0x80 {
            let slen = lb as usize;
            if p + 2 + slen <= buf.len() {
                if let Ok(s) = std::str::from_utf8(&buf[p + 2..p + 2 + slen]) {
                    strings.push(s.to_string());
                }
                p += 2 + slen;
                continue;
            }
        }
        p += 1;
    }
    if strings.is_empty() { return None; }
    if strings.iter().any(|s| s == "BL_ORD_ID") {
        return Some("gnl|BL_ORD_ID|0".to_string());
    }
    Some(strings[0].clone())
}

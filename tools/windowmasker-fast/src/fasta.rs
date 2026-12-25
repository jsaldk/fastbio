//! Fast contiguous-arena FASTA parser with optional transparent gzip support,
//! `-fa_list`, `-checkdup`, and `-ids` / `-exclude_ids` filtering.

use crate::gzip;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read};

/// Fast 8-byte SWAR search for `b'\n'` starting at `pos`.
#[inline]
fn find_newline(data: &[u8], mut pos: usize) -> usize {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL_MASK: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    let n = data.len();
    while pos + 8 <= n {
        let word = u64::from_ne_bytes(unsafe {
            *(data.as_ptr().add(pos) as *const [u8; 8])
        });
        let x = word ^ NL_MASK;
        let has_zero = x.wrapping_sub(LO) & !x & HI;
        if has_zero != 0 {
            #[cfg(target_endian = "little")]
            let idx = (has_zero.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let idx = (has_zero.leading_zeros() >> 3) as usize;
            return pos + idx;
        }
        pos += 8;
    }
    while pos < n && data[pos] != b'\n' {
        pos += 1;
    }
    pos
}

/// Fast 8-byte SWAR check for any byte `<= b' '` (ASCII whitespace / control).
#[inline]
fn has_ascii_ws(line: &[u8]) -> bool {
    const HI: u64 = 0x8080_8080_8080_8080;
    const TH: u64 = 0x2121_2121_2121_2121; // b' ' + 1
    let mut i = 0usize;
    let n = line.len();
    while i + 8 <= n {
        let w = u64::from_ne_bytes(unsafe {
            *(line.as_ptr().add(i) as *const [u8; 8])
        });
        if (w.wrapping_sub(TH) & !w & HI) != 0 {
            return true;
        }
        i += 8;
    }
    for &b in &line[i..] {
        if b <= b' ' {
            return true;
        }
    }
    false
}

/// Compact arena storing all parsed FASTA headers and sequences contiguously.
pub struct FastaArena {
    pub headers: Vec<u8>,
    pub hdr_offsets: Vec<(usize, usize)>,
    pub seqs: Vec<u8>,
    pub seq_offsets: Vec<u64>,
    pub seq_lens: Vec<u32>,
}

impl FastaArena {
    pub fn new() -> Self {
        Self {
            headers: Vec::new(),
            hdr_offsets: Vec::new(),
            seqs: Vec::new(),
            seq_offsets: Vec::new(),
            seq_lens: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.seq_lens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seq_lens.is_empty()
    }

    #[inline]
    pub fn header(&self, idx: usize) -> &[u8] {
        let (s, e) = self.hdr_offsets[idx];
        &self.headers[s..e]
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = self.seq_offsets[idx] as usize;
        let l = self.seq_lens[idx] as usize;
        &self.seqs[s..s + l]
    }

    pub fn total_residues(&self) -> usize {
        self.seqs.len()
    }

    /// Extract first whitespace-delimited ID token from a header.
    #[inline]
    pub fn seq_id_str(&self, idx: usize) -> &str {
        let h = self.header(idx);
        let end = h
            .iter()
            .position(|&b| b == b' ' || b == b'\t')
            .unwrap_or(h.len());
        std::str::from_utf8(&h[..end]).unwrap_or("")
    }

    /// Append FASTA records from raw bytes into this arena.
    pub fn extend_from_fasta(&mut self, data: &[u8]) {
        let est_seqs = (data.len() / 1024).max(16);
        self.headers.reserve(data.len() / 16 + 64);
        self.hdr_offsets.reserve(est_seqs);
        self.seqs.reserve(data.len());
        self.seq_offsets.reserve(est_seqs);
        self.seq_lens.reserve(est_seqs);

        let mut pos = 0usize;
        let n = data.len();
        let mut in_record = false;
        let mut cur_seq_start = self.seqs.len();

        while pos < n {
            let line_start = pos;
            let line_end = find_newline(data, pos);
            pos = if line_end < n { line_end + 1 } else { n };

            let mut end = line_end;
            if end > line_start && data[end - 1] == b'\r' {
                end -= 1;
            }
            let line = &data[line_start..end];
            if line.is_empty() {
                continue;
            }
            if line[0] == b'>' {
                if in_record {
                    self.seq_offsets.push(cur_seq_start as u64);
                    self.seq_lens.push((self.seqs.len() - cur_seq_start) as u32);
                }
                let h_start = self.headers.len();
                self.headers.extend_from_slice(&line[1..]);
                let h_end = self.headers.len();
                self.hdr_offsets.push((h_start, h_end));
                cur_seq_start = self.seqs.len();
                in_record = true;
            } else if in_record {
                if !has_ascii_ws(line) {
                    self.seqs.extend_from_slice(line);
                } else {
                    for &b in line {
                        if b > b' ' {
                            self.seqs.push(b);
                        }
                    }
                }
            }
        }

        if in_record {
            self.seq_offsets.push(cur_seq_start as u64);
            self.seq_lens.push((self.seqs.len() - cur_seq_start) as u32);
        }
    }
}

impl Default for FastaArena {
    fn default() -> Self {
        Self::new()
    }
}

pub fn read_input_bytes(path: &str) -> io::Result<Vec<u8>> {
    let raw = if path == "-" {
        let mut buf = Vec::with_capacity(1 << 20);
        io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        let mut f = File::open(path)?;
        let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let mut buf = Vec::with_capacity(meta_len);
        f.read_to_end(&mut buf)?;
        buf
    };
    if gzip::is_gzip(&raw) {
        gzip::decompress_gzip(&raw)
    } else {
        Ok(raw)
    }
}

pub fn parse_fasta(data: &[u8]) -> FastaArena {
    let mut arena = FastaArena::new();
    arena.extend_from_fasta(data);
    arena
}

pub fn load_fasta_inputs(path: &str, fa_list: bool) -> Result<FastaArena, String> {
    if !fa_list {
        let raw = read_input_bytes(path)
            .map_err(|e| format!("failed to read input '{path}': {e}"))?;
        return Ok(parse_fasta(&raw));
    }
    let list_bytes = read_input_bytes(path)
        .map_err(|e| format!("failed to read fa_list '{path}': {e}"))?;
    let list_str = String::from_utf8(list_bytes)
        .map_err(|e| format!("fa_list '{path}' is not valid UTF-8: {e}"))?;
    let mut arena = FastaArena::new();
    for line in list_str.lines() {
        let p = line.trim();
        if p.is_empty() || p.starts_with('#') {
            continue;
        }
        let raw = read_input_bytes(p)
            .map_err(|e| format!("failed to read FASTA '{p}' from fa_list: {e}"))?;
        arena.extend_from_fasta(&raw);
    }
    Ok(arena)
}

pub fn load_id_set(path: &str) -> Result<HashSet<String>, String> {
    let bytes = read_input_bytes(path)
        .map_err(|e| format!("failed to read id list '{path}': {e}"))?;
    let s = String::from_utf8(bytes)
        .map_err(|e| format!("id list '{path}' is not valid UTF-8: {e}"))?;
    let mut set = HashSet::new();
    for line in s.lines() {
        let t = line.trim();
        if !t.is_empty() {
            set.insert(t.to_string());
        }
    }
    Ok(set)
}

/// Filter an arena according to optional `-ids` / `-exclude_ids` lists.
pub fn filter_arena_by_ids(
    arena: FastaArena,
    include_ids: Option<&HashSet<String>>,
    exclude_ids: Option<&HashSet<String>>,
) -> FastaArena {
    if include_ids.is_none() && exclude_ids.is_none() {
        return arena;
    }
    let mut out = FastaArena::new();
    for idx in 0..arena.len() {
        let id = arena.seq_id_str(idx);
        let full_hdr = std::str::from_utf8(arena.header(idx)).unwrap_or("");
        if let Some(inc) = include_ids {
            if !inc.contains(id) && !inc.contains(full_hdr) {
                continue;
            }
        }
        if let Some(exc) = exclude_ids {
            if exc.contains(id) || exc.contains(full_hdr) {
                continue;
            }
        }
        let hs = out.headers.len();
        out.headers.extend_from_slice(arena.header(idx));
        out.hdr_offsets.push((hs, out.headers.len()));
        let ss = out.seqs.len();
        let seq = arena.seq(idx);
        out.seqs.extend_from_slice(seq);
        out.seq_offsets.push(ss as u64);
        out.seq_lens.push(seq.len() as u32);
    }
    out
}

/// Deduplicate sequences with identical sequence IDs when `-checkdup true` is set.
pub fn dedup_arena_by_id(arena: FastaArena) -> FastaArena {
    let mut seen: HashSet<String> = HashSet::with_capacity(arena.len());
    let mut out = FastaArena::new();
    for idx in 0..arena.len() {
        let id = arena.seq_id_str(idx).to_string();
        if !seen.insert(id) {
            continue;
        }
        let hs = out.headers.len();
        out.headers.extend_from_slice(arena.header(idx));
        out.hdr_offsets.push((hs, out.headers.len()));
        let ss = out.seqs.len();
        let seq = arena.seq(idx);
        out.seqs.extend_from_slice(seq);
        out.seq_offsets.push(ss as u64);
        out.seq_lens.push(seq.len() as u32);
    }
    out
}

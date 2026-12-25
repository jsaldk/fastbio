//! Fast FASTA (plain or `.gz`) parser and lightweight low-complexity soft-masker.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::inflate::{gunzip, is_gzip};
use crate::scoring::{AA_CODE_MASK, AA_MASK_BIT, AA_RED_INVALID, AA_SENTINEL, AA_TO_RED13, ASCII_TO_AA};

/// In-memory collection of protein sequences stored contiguously with `AA_SENTINEL` delimiters.
#[derive(Clone, Debug)]
pub struct SeqSet {
    /// Contiguous packed amino acid bytes (`0..23` in low 5 bits, optional `AA_MASK_BIT`, `24` sentinel before/after each seq).
    pub seqs: Vec<u8>,
    /// Start offset of sequence `i` inside `seqs`.
    pub offsets: Vec<u64>,
    /// Length of sequence `i`.
    pub lengths: Vec<u32>,
    /// Concatenated sequence IDs (first whitespace-delimited token of header).
    pub ids: Vec<u8>,
    /// Start offset of ID `i` inside `ids` (`len == num_seqs + 1`).
    pub id_offsets: Vec<u64>,
    /// Concatenated full titles (header line without leading `>`).
    pub titles: Vec<u8>,
    /// Start offset of title `i` inside `titles` (`len == num_seqs + 1`).
    pub title_offsets: Vec<u64>,
    /// Sum of all sequence lengths.
    pub total_letters: u64,
    /// Maximum sequence length.
    pub max_len: u32,
}

impl SeqSet {
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    #[inline]
    pub fn seq_slice(&self, idx: usize) -> &[u8] {
        let start = self.offsets[idx] as usize;
        let len = self.lengths[idx] as usize;
        &self.seqs[start..start + len]
    }

    #[inline]
    pub fn id_str(&self, idx: usize) -> &str {
        let a = self.id_offsets[idx] as usize;
        let b = self.id_offsets[idx + 1] as usize;
        std::str::from_utf8(&self.ids[a..b]).unwrap_or("")
    }

    #[inline]
    pub fn title_str(&self, idx: usize) -> &str {
        let a = self.title_offsets[idx] as usize;
        let b = self.title_offsets[idx + 1] as usize;
        std::str::from_utf8(&self.titles[a..b]).unwrap_or("")
    }
}

/// Read an entire file, transparently decompressing `.gz` streams.
pub fn read_file_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut raw = Vec::with_capacity(meta_len);
    f.read_to_end(&mut raw)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if is_gzip(&raw) {
        gunzip(&raw).map_err(|e| format!("failed to decompress {}: {e}", path.display()))
    } else {
        Ok(raw)
    }
}

/// Parse protein FASTA bytes into a contiguous `SeqSet`.
/// Fails closed if the file is non-empty and does not contain valid FASTA records.
pub fn parse_fasta_bytes(data: &[u8]) -> Result<SeqSet, String> {
    // Skip leading whitespace / BOM.
    let mut p = 0usize;
    if data.len() >= 3 && data[0] == 0xEF && data[1] == 0xBB && data[2] == 0xBF {
        p = 3;
    }
    while p < data.len() && data[p].is_ascii_whitespace() {
        p += 1;
    }
    if p == data.len() {
        return Err("empty FASTA input".into());
    }
    if data[p] != b'>' {
        return Err("malformed FASTA input: expected '>' at start of first record".into());
    }

    let approx_seqs = (data.len() / 400).max(64);
    let mut seqs = Vec::with_capacity(data.len().saturating_sub(data.len() / 8) + 64);
    seqs.push(AA_SENTINEL);
    let mut offsets = Vec::with_capacity(approx_seqs);
    let mut lengths = Vec::with_capacity(approx_seqs);
    let mut ids = Vec::with_capacity(approx_seqs * 20);
    let mut id_offsets = Vec::with_capacity(approx_seqs + 1);
    id_offsets.push(0u64);
    let mut titles = Vec::with_capacity(approx_seqs * 64);
    let mut title_offsets = Vec::with_capacity(approx_seqs + 1);
    title_offsets.push(0u64);

    let mut total_letters = 0u64;
    let mut max_len = 0u32;

    while p < data.len() {
        if data[p] != b'>' {
            return Err(format!("malformed FASTA near byte offset {p}: expected '>'"));
        }
        p += 1;
        let line_start = p;
        while p < data.len() && data[p] != b'\n' {
            p += 1;
        }
        let mut line_end = p;
        if line_end > line_start && data[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        if p < data.len() && data[p] == b'\n' {
            p += 1;
        }

        // Trim leading spaces after '>'
        let mut t_start = line_start;
        while t_start < line_end && (data[t_start] == b' ' || data[t_start] == b'\t') {
            t_start += 1;
        }
        let title_bytes = &data[t_start..line_end];
        let mut id_end = t_start;
        while id_end < line_end && !data[id_end].is_ascii_whitespace() {
            id_end += 1;
        }
        let id_bytes = &data[t_start..id_end];
        if id_bytes.is_empty() {
            return Err(format!("malformed FASTA header with empty sequence ID near offset {line_start}"));
        }

        ids.extend_from_slice(id_bytes);
        id_offsets.push(ids.len() as u64);
        titles.extend_from_slice(title_bytes);
        title_offsets.push(titles.len() as u64);

        let seq_start = seqs.len() as u64;
        offsets.push(seq_start);

        while p < data.len() && data[p] != b'>' {
            let b = data[p];
            if b > b' ' {
                let code = ASCII_TO_AA[b as usize];
                seqs.push(code);
            }
            p += 1;
        }
        let len = (seqs.len() as u64 - seq_start) as u32;
        lengths.push(len);
        total_letters += len as u64;
        if len > max_len {
            max_len = len;
        }
        seqs.push(AA_SENTINEL);
    }

    if lengths.is_empty() {
        return Err("no FASTA sequences parsed".into());
    }

    Ok(SeqSet {
        seqs,
        offsets,
        lengths,
        ids,
        id_offsets,
        titles,
        title_offsets,
        total_letters,
        max_len,
    })
}

pub fn load_fasta(path: &Path) -> Result<SeqSet, String> {
    use std::io::{BufRead, BufReader};

    let mut f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut magic = [0u8; 2];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if n >= 2 && magic[0] == 0x1F && magic[1] == 0x8B {
        let mut raw = Vec::with_capacity(meta_len);
        raw.extend_from_slice(&magic[..n]);
        f.read_to_end(&mut raw)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let data = gunzip(&raw).map_err(|e| format!("failed to decompress {}: {e}", path.display()))?;
        return parse_fasta_bytes(&data);
    }

    // Stream plain FASTA directly into SeqSet to avoid holding a second full-file copy in RAM.
    use std::io::{Seek, SeekFrom};
    f.seek(SeekFrom::Start(0))
        .map_err(|e| format!("failed to seek {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, f);
    let approx_seqs = (meta_len / 400).max(64);
    let mut seqs = Vec::with_capacity(meta_len.saturating_sub(meta_len / 8) + 64);
    seqs.push(AA_SENTINEL);
    let mut offsets = Vec::with_capacity(approx_seqs);
    let mut lengths = Vec::with_capacity(approx_seqs);
    let mut ids = Vec::with_capacity(approx_seqs * 20);
    let mut id_offsets = Vec::with_capacity(approx_seqs + 1);
    id_offsets.push(0u64);
    let mut titles = Vec::with_capacity(approx_seqs * 64);
    let mut title_offsets = Vec::with_capacity(approx_seqs + 1);
    title_offsets.push(0u64);

    let mut total_letters = 0u64;
    let mut max_len = 0u32;
    let mut line = Vec::with_capacity(1024);
    let mut in_seq = false;
    let mut seq_start = 0u64;

    loop {
        line.clear();
        let bytes_read = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if bytes_read == 0 {
            break;
        }
        let mut s = line.as_slice();
        if !in_seq {
            if s.len() >= 3 && s[0] == 0xEF && s[1] == 0xBB && s[2] == 0xBF {
                s = &s[3..];
            }
            let mut k = 0;
            while k < s.len() && s[k].is_ascii_whitespace() {
                k += 1;
            }
            if k == s.len() {
                continue;
            }
            s = &s[k..];
            if s[0] != b'>' {
                return Err("malformed FASTA input: expected '>' at start of first record".into());
            }
        }
        if s[0] == b'>' {
            if in_seq {
                let len = (seqs.len() as u64 - seq_start) as u32;
                lengths.push(len);
                total_letters += len as u64;
                if len > max_len {
                    max_len = len;
                }
                seqs.push(AA_SENTINEL);
            }
            let mut end = s.len();
            if end > 0 && s[end - 1] == b'\n' {
                end -= 1;
            }
            if end > 0 && s[end - 1] == b'\r' {
                end -= 1;
            }
            let mut t_start = 1;
            while t_start < end && (s[t_start] == b' ' || s[t_start] == b'\t') {
                t_start += 1;
            }
            let title_bytes = &s[t_start..end];
            let mut id_end = t_start;
            while id_end < end && !s[id_end].is_ascii_whitespace() {
                id_end += 1;
            }
            let id_bytes = &s[t_start..id_end];
            if id_bytes.is_empty() {
                return Err("malformed FASTA header with empty sequence ID".into());
            }
            ids.extend_from_slice(id_bytes);
            id_offsets.push(ids.len() as u64);
            titles.extend_from_slice(title_bytes);
            title_offsets.push(titles.len() as u64);
            seq_start = seqs.len() as u64;
            offsets.push(seq_start);
            in_seq = true;
        } else {
            for &b in s {
                if b > b' ' {
                    seqs.push(ASCII_TO_AA[b as usize]);
                }
            }
        }
    }

    if !in_seq {
        return Err("empty FASTA input".into());
    }
    let len = (seqs.len() as u64 - seq_start) as u32;
    lengths.push(len);
    total_letters += len as u64;
    if len > max_len {
        max_len = len;
    }
    seqs.push(AA_SENTINEL);

    Ok(SeqSet {
        seqs,
        offsets,
        lengths,
        ids,
        id_offsets,
        titles,
        title_offsets,
        total_letters,
        max_len,
    })
}

/// Fast deterministic low-complexity soft-masker (SEG/tantan-inspired sliding entropy + short
/// tandem repeat detector). Sets `AA_MASK_BIT` (0x80) on residues inside strongly repetitive or
/// low-entropy windows (e.g., poly-Q, poly-E, di-/tri-peptide repeats) so seeding skips them
/// without touching normal globular domains.
pub fn soft_mask_low_complexity(seqs: &mut [u8], offsets: &[u64], lengths: &[u32]) {
    soft_mask_low_complexity_parallel(seqs, offsets, lengths, 1);
}

#[inline]
fn mask_one_seq(s: &mut [u8]) {
    const WIN: usize = 12;
    let len = s.len();
    if len < WIN {
        return;
    }

    // 1. Short exact tandem repeats (period 1..3, run >= 9)
    for period in 1..=3usize {
        let mut run = 0usize;
        for i in period..len {
            let a = s[i] & AA_CODE_MASK;
            let b = s[i - period] & AA_CODE_MASK;
            if a == b && a < 20 {
                run += 1;
                if run >= 9 {
                    let start = i + 1 - run.min(i + 1);
                    let from = start.saturating_sub(period);
                    for x in &mut s[from..=i] {
                        *x |= AA_MASK_BIT;
                    }
                }
            } else {
                run = 0;
            }
        }
    }

    // 2. Tantan-style longer tandem repeats (period 4..=48, e.g. LRR-24, WD40-40, Ankyrin-33, TPR-34)
    // Uses Kadane self-similarity scoring on balanced RED13 (+3 match, -2 mismatch; random mean = -1.52/aa).
    if len >= 36 {
        let mut red_stack = [0u8; 2048];
        let mut red_heap = Vec::new();
        let red: &mut [u8] = if len <= red_stack.len() {
            &mut red_stack[..len]
        } else {
            red_heap.resize(len, 0u8);
            &mut red_heap[..len]
        };
        for i in 0..len {
            let aa = (s[i] & AA_CODE_MASK) as usize;
            red[i] = if aa < 24 { AA_TO_RED13[aa] } else { AA_RED_INVALID };
        }
        let max_p = 48usize.min(len / 2);
        for p in 4..=max_p {
            let mut cur = 0i32;
            let mut start = p;
            let mut best = 0i32;
            let mut best_start = p;
            let mut best_end = p;
            let mut i = p;
            while i < len {
                if cur == 0 {
                    // Exact 8-byte SWAR skip: jump over non-matching spans with zero mispredicts.
                    while i + 8 <= len {
                        let w1 = u64::from_le_bytes(red[i..i + 8].try_into().unwrap());
                        let w2 = u64::from_le_bytes(red[i - p..i - p + 8].try_into().unwrap());
                        let diff = w1 ^ w2;
                        let eq_mask = diff.wrapping_sub(0x0101_0101_0101_0101)
                            & !diff
                            & 0x8080_8080_8080_8080;
                        if eq_mask == 0 {
                            i += 8;
                        } else {
                            let off = (eq_mask.trailing_zeros() >> 3) as usize;
                            i += off;
                            break;
                        }
                    }
                    if i >= len {
                        break;
                    }
                    let a = red[i];
                    if a == red[i - p] && a < AA_RED_INVALID {
                        cur = 3;
                        best = 3;
                        start = i;
                        best_start = i;
                        best_end = i;
                    }
                    i += 1;
                    continue;
                }
                let a = red[i];
                let sc = if a == red[i - p] && a < AA_RED_INVALID { 3 } else { -2 };
                cur += sc;
                if cur <= 0 {
                    if best >= 58 {
                        let m_lo = best_start.saturating_sub(p);
                        for x in &mut s[m_lo..=best_end] {
                            *x |= AA_MASK_BIT;
                        }
                    }
                    cur = 0;
                    best = 0;
                } else if cur > best {
                    best = cur;
                    best_start = start;
                    best_end = i;
                }
                i += 1;
            }
            if best >= 58 {
                let m_lo = best_start.saturating_sub(p);
                for x in &mut s[m_lo..=best_end] {
                    *x |= AA_MASK_BIT;
                }
            }
        }
    }

    // 3. Sliding-window low compositional complexity (<= 3 distinct residues in 12-mer)
    let mut counts = [0u8; 25];
    let mut distinct = 0u32;
    for &b in s.iter().take(WIN) {
        let c = (b & AA_CODE_MASK) as usize;
        if c < 24 {
            if counts[c] == 0 {
                distinct += 1;
            }
            counts[c] += 1;
        }
    }
    if distinct <= 2 {
        for x in &mut s[0..WIN] {
            *x |= AA_MASK_BIT;
        }
    }
    for i in WIN..len {
        let out_c = (s[i - WIN] & AA_CODE_MASK) as usize;
        if out_c < 24 {
            counts[out_c] -= 1;
            if counts[out_c] == 0 {
                distinct -= 1;
            }
        }
        let in_c = (s[i] & AA_CODE_MASK) as usize;
        if in_c < 24 {
            if counts[in_c] == 0 {
                distinct += 1;
            }
            counts[in_c] += 1;
        }
        if distinct <= 2 {
            for x in &mut s[i + 1 - WIN..=i] {
                *x |= AA_MASK_BIT;
            }
        }
    }
}

pub fn soft_mask_low_complexity_parallel(
    seqs: &mut [u8],
    offsets: &[u64],
    lengths: &[u32],
    threads: usize,
) {
    let n = lengths.len();
    if threads <= 1 || n < 512 {
        for idx in 0..n {
            let off = offsets[idx] as usize;
            let len = lengths[idx] as usize;
            mask_one_seq(&mut seqs[off..off + len]);
        }
        return;
    }
    let nw = threads.min(n);
    let chunk = n.div_ceil(nw);
    let base_ptr = seqs.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for t in 0..nw {
            let lo = t * chunk;
            let hi = (lo + chunk).min(n);
            if lo >= hi {
                continue;
            }
            sc.spawn(move || {
                for idx in lo..hi {
                    let off = offsets[idx] as usize;
                    let len = lengths[idx] as usize;
                    let s = unsafe {
                        std::slice::from_raw_parts_mut((base_ptr as *mut u8).add(off), len)
                    };
                    mask_one_seq(s);
                }
            });
        }
    });
}

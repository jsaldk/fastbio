use crate::params::{GAP_SYM, UNKNOWN_SYMBOL};
use flate2::write::GzEncoder;
use flate2::Compression;
use memchr::memchr;
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::io::AsRawFd;

pub const MAPPING_TABLE: &[u8; 24] = b"ARNDCQEGHILKMFPSTWYVBZX*";

/// Lookup table from uppercase ASCII byte to symbol index (0..23), or 255 for unknown.
pub const fn build_char_lut() -> [u8; 256] {
    let mut lut = [255u8; 256];
    let mut i = 0;
    while i < 24 {
        lut[MAPPING_TABLE[i] as usize] = i as u8;
        i += 1;
    }
    lut
}

pub static CHAR_LUT: [u8; 256] = build_char_lut();

#[derive(Debug, Clone)]
pub struct Sequence {
    pub id: String,              // includes leading '>'
    pub original_no: usize,      // index in input FASTA
    pub sequence_no: usize,      // index in unique sorted set
    pub data: Vec<u8>,           // encoded symbols 0..23 (gap-stripped)
    pub uppercase: Vec<bool>,    // per-residue uppercase flag
    pub extra_symbols: Vec<(u32, u8)>, // (pos, original uppercase char) for non-standard symbols
}

impl Sequence {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Decode residue at position `pos` (0-based in ungapped sequence) to original ASCII byte.
    #[inline]
    pub fn decode_residue(&self, pos: usize, extra_cursor: &mut usize) -> u8 {
        let mut ch = if *extra_cursor < self.extra_symbols.len()
            && self.extra_symbols[*extra_cursor].0 as usize == pos
        {
            let c = self.extra_symbols[*extra_cursor].1;
            *extra_cursor += 1;
            c
        } else {
            let sym = self.data[pos] as usize;
            if sym < 24 { MAPPING_TABLE[sym] } else { b'X' }
        };
        if !self.uppercase[pos] {
            ch = ch.wrapping_add(32);
        }
        ch
    }
}

/// Gapped sequence used in 2-input profile-profile mode and refinement.
#[derive(Debug, Clone)]
pub struct GappedSeq {
    pub id: String,
    pub original_no: usize,
    pub sequence_no: usize,
    pub symbols: Vec<u8>,        // 0-based ungapped symbols (0..23)
    pub n_gaps: Vec<u32>,        // length = symbols.len() + 1; n_gaps[0] = leading gaps, n_gaps[k] = gaps after symbols[k-1]
    pub gapped_size: usize,
    pub uppercase: Vec<bool>,
    pub extra_symbols: Vec<(u32, u8)>,
}

impl GappedSeq {
    pub fn from_sequence(s: &Sequence) -> Self {
        let n = s.data.len();
        Self {
            id: s.id.clone(),
            original_no: s.original_no,
            sequence_no: s.sequence_no,
            symbols: s.data.clone(),
            n_gaps: vec![0u32; n + 1],
            gapped_size: n,
            uppercase: s.uppercase.clone(),
            extra_symbols: s.extra_symbols.clone(),
        }
    }

    /// Construct from ungapped sequence + column mapping (0-based root columns for each residue) + total width.
    pub fn from_col_map(s: &Sequence, col_map: &[u32], width: usize) -> Self {
        let n = s.data.len();
        let mut n_gaps = vec![0u32; n + 1];
        if n == 0 {
            n_gaps[0] = width as u32;
        } else {
            n_gaps[0] = col_map[0];
            for i in 1..n {
                n_gaps[i] = col_map[i] - col_map[i - 1] - 1;
            }
            n_gaps[n] = (width as u32) - col_map[n - 1] - 1;
        }
        Self {
            id: s.id.clone(),
            original_no: s.original_no,
            sequence_no: s.sequence_no,
            symbols: s.data.clone(),
            n_gaps,
            gapped_size: width,
            uppercase: s.uppercase.clone(),
            extra_symbols: s.extra_symbols.clone(),
        }
    }

    /// Decode to aligned ASCII bytes of length `gapped_size`.
    pub fn decode_to_bytes(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(self.gapped_size);
        let mut extra_cur = 0usize;
        for _ in 0..self.n_gaps[0] {
            out.push(b'-');
        }
        for i in 0..self.symbols.len() {
            let mut ch = if extra_cur < self.extra_symbols.len()
                && self.extra_symbols[extra_cur].0 as usize == i
            {
                let c = self.extra_symbols[extra_cur].1;
                extra_cur += 1;
                c
            } else {
                let sym = self.symbols[i] as usize;
                if sym < 24 { MAPPING_TABLE[sym] } else { b'X' }
            };
            if !self.uppercase[i] {
                ch = ch.wrapping_add(32);
            }
            out.push(ch);
            for _ in 0..self.n_gaps[i + 1] {
                out.push(b'-');
            }
        }
    }

    /// Decode to dense symbol array of length `gapped_size` (`0..23` or `GAP_SYM`).
    pub fn decode_symbols(&self, out: &mut Vec<u8>) {
        out.clear();
        out.resize(self.gapped_size, GAP_SYM);
        let mut pos = self.n_gaps[0] as usize;
        for i in 0..self.symbols.len() {
            out[pos] = self.symbols[i];
            pos += 1 + self.n_gaps[i + 1] as usize;
        }
    }

    /// Symbol at 1-based column `col` (1..=gapped_size).
    pub fn get_symbol_1based(&self, col: usize) -> u8 {
        let mut pos = self.n_gaps[0] as usize;
        if col <= pos {
            return GAP_SYM;
        }
        for i in 0..self.symbols.len() {
            pos += 1;
            if col == pos {
                return self.symbols[i];
            }
            pos += self.n_gaps[i + 1] as usize;
            if col <= pos {
                return GAP_SYM;
            }
        }
        GAP_SYM
    }

    pub fn eq_alignment(&self, other: &GappedSeq) -> bool {
        self.gapped_size == other.gapped_size
            && self.symbols.len() == other.symbols.len()
            && self.n_gaps == other.n_gaps
            && self.symbols == other.symbols
    }
}

/// Read entire file via mmap (zero-copy) or STDIN into a byte buffer.
enum InputBytes {
    Mmap { ptr: *mut libc::c_void, len: usize },
    Owned(Vec<u8>),
}

impl InputBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            InputBytes::Mmap { ptr, len } => unsafe {
                std::slice::from_raw_parts(*ptr as *const u8, *len)
            },
            InputBytes::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for InputBytes {
    fn drop(&mut self) {
        if let InputBytes::Mmap { ptr, len } = self {
            if !ptr.is_null() && *len > 0 {
                unsafe {
                    libc::munmap(*ptr, *len);
                }
            }
        }
    }
}

fn load_input_bytes(path: &str) -> io::Result<InputBytes> {
    if path == "STDIN" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        return Ok(InputBytes::Owned(buf));
    }
    let file = File::open(path)?;
    let meta = file.metadata()?;
    let len = meta.len() as usize;
    if len == 0 {
        return Ok(InputBytes::Owned(Vec::new()));
    }
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        let mut buf = Vec::with_capacity(len);
        let mut f = file;
        f.read_to_end(&mut buf)?;
        return Ok(InputBytes::Owned(buf));
    }
    unsafe {
        libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
    }
    Ok(InputBytes::Mmap { ptr, len })
}

/// Fast FASTA parser for single-input MSA mode (strips '-' gaps).
pub fn load_fasta_sequences(path: &str) -> io::Result<Vec<Sequence>> {
    let bytes = load_input_bytes(path)?;
    let raw = bytes.as_slice();
    let mut seqs: Vec<Sequence> = Vec::new();
    let mut pos = 0usize;
    let n = raw.len();

    let mut cur_id: Option<String> = None;
    let mut cur_data: Vec<u8> = Vec::new();
    let mut cur_upper: Vec<bool> = Vec::new();
    let mut cur_extra: Vec<(u32, u8)> = Vec::new();

    let flush = |seqs: &mut Vec<Sequence>,
                 cur_id: &mut Option<String>,
                 cur_data: &mut Vec<u8>,
                 cur_upper: &mut Vec<bool>,
                 cur_extra: &mut Vec<(u32, u8)>| {
        if let Some(id) = cur_id.take() {
            let idx = seqs.len();
            seqs.push(Sequence {
                id,
                original_no: idx,
                sequence_no: idx,
                data: std::mem::take(cur_data),
                uppercase: std::mem::take(cur_upper),
                extra_symbols: std::mem::take(cur_extra),
            });
        }
    };

    while pos < n {
        let line_end = memchr(b'\n', &raw[pos..]).map(|o| pos + o).unwrap_or(n);
        let mut line = &raw[pos..line_end];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        pos = if line_end < n { line_end + 1 } else { n };

        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            flush(&mut seqs, &mut cur_id, &mut cur_data, &mut cur_upper, &mut cur_extra);
            cur_id = Some(String::from_utf8_lossy(line).into_owned());
        } else if cur_id.is_some() {
            for &b in line {
                if b <= b' ' || b == b'-' {
                    continue;
                }
                let (c_up, is_up) = if b > b'Z' {
                    (b.wrapping_sub(32), false)
                } else {
                    (b, true)
                };
                let code = CHAR_LUT[c_up as usize];
                let out_pos = cur_data.len() as u32;
                if code == 255 {
                    cur_extra.push((out_pos, c_up));
                    cur_data.push(UNKNOWN_SYMBOL);
                } else {
                    cur_data.push(code);
                }
                cur_upper.push(is_up);
            }
        }
    }
    flush(&mut seqs, &mut cur_id, &mut cur_data, &mut cur_upper, &mut cur_extra);
    Ok(seqs)
}

/// FASTA parser for 2-input profile-profile mode (preserves '-' gaps).
pub fn load_fasta_gapped(path: &str) -> io::Result<Vec<GappedSeq>> {
    let bytes = load_input_bytes(path)?;
    let raw = bytes.as_slice();
    let mut seqs: Vec<GappedSeq> = Vec::new();
    let mut pos = 0usize;
    let n = raw.len();

    let mut cur_id: Option<String> = None;
    let mut cur_raw: Vec<u8> = Vec::new();

    let flush = |seqs: &mut Vec<GappedSeq>, cur_id: &mut Option<String>, cur_raw: &mut Vec<u8>| {
        if let Some(id) = cur_id.take() {
            let idx = seqs.len();
            let gapped_size = cur_raw.len();
            let mut symbols = Vec::new();
            let mut n_gaps = vec![0u32];
            let mut uppercase = Vec::new();
            let mut extra_symbols = Vec::new();
            for &b in cur_raw.iter() {
                if b == b'-' {
                    *n_gaps.last_mut().unwrap() += 1;
                } else {
                    let (c_up, is_up) = if b > b'Z' {
                        (b.wrapping_sub(32), false)
                    } else {
                        (b, true)
                    };
                    let code = CHAR_LUT[c_up as usize];
                    let sym_pos = symbols.len() as u32;
                    if code == 255 {
                        extra_symbols.push((sym_pos, c_up));
                        symbols.push(UNKNOWN_SYMBOL);
                    } else {
                        symbols.push(code);
                    }
                    uppercase.push(is_up);
                    n_gaps.push(0);
                }
            }
            seqs.push(GappedSeq {
                id,
                original_no: idx,
                sequence_no: idx,
                symbols,
                n_gaps,
                gapped_size,
                uppercase,
                extra_symbols,
            });
            cur_raw.clear();
        }
    };

    while pos < n {
        let line_end = memchr(b'\n', &raw[pos..]).map(|o| pos + o).unwrap_or(n);
        let mut line = &raw[pos..line_end];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        pos = if line_end < n { line_end + 1 } else { n };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            flush(&mut seqs, &mut cur_id, &mut cur_raw);
            cur_id = Some(String::from_utf8_lossy(line).into_owned());
        } else if cur_id.is_some() {
            for &b in line {
                if b > b' ' {
                    cur_raw.push(b);
                }
            }
        }
    }
    flush(&mut seqs, &mut cur_id, &mut cur_raw);
    Ok(seqs)
}

/// Sort sequences descending by length, tie-breaking lexicographically by encoded symbols (stable).
pub fn sort_sequences(seqs: &mut [Sequence]) {
    seqs.sort_by(|a, b| {
        b.data
            .len()
            .cmp(&a.data.len())
            .then_with(|| a.data.cmp(&b.data))
    });
}

/// Deduplicate sorted sequences. Returns (unique_indices into sorted `seqs`, sorted_to_unique mapping).
pub fn deduplicate_sorted(seqs: &[Sequence], keep_duplicates: bool) -> (Vec<usize>, Vec<usize>) {
    let n = seqs.len();
    if keep_duplicates || n == 0 {
        return ((0..n).collect(), (0..n).collect());
    }
    let mut unique_indices = Vec::with_capacity(n);
    let mut sorted_to_unique = vec![0usize; n];
    unique_indices.push(0);
    let mut cur_u = 0usize;
    for i in 1..n {
        if seqs[i].data != seqs[i - 1].data {
            cur_u += 1;
            unique_indices.push(i);
        }
        sorted_to_unique[i] = cur_u;
    }
    (unique_indices, sorted_to_unique)
}

/// Write aligned sequences directly in parallel into contiguous buffer(s), 60-char wrapped, optional gzip & column trimming.
#[allow(clippy::too_many_arguments)]
pub fn write_fasta_from_col_maps(
    output_path: &str,
    sorted_seqs: &[Sequence],
    sorted_to_unique: &[usize],
    unique_col_maps: &[Vec<u32>],
    width: usize,
    gzip: bool,
    gzip_level: u32,
    rare_col_threshold: Option<f32>,
) -> io::Result<()> {
    let n_total = sorted_seqs.len();
    // Map original input order -> sorted index
    let mut orig_to_sorted = vec![0usize; n_total];
    for (si, s) in sorted_seqs.iter().enumerate() {
        orig_to_sorted[s.original_no] = si;
    }

    // Optional column trimming
    let accepted: Option<Vec<bool>> = rare_col_threshold.map(|thr| {
        let mut counts = vec![0u32; width];
        for &u_idx in sorted_to_unique {
            for &col in &unique_col_maps[u_idx] {
                counts[col as usize] += 1;
            }
        }
        let min_sym = (n_total as f32 * thr) as u32;
        counts.into_iter().map(|c| c >= min_sym).collect()
    });

    // Format each sequence in parallel in original input order
    let chunks: Vec<Vec<u8>> = (0..n_total)
        .into_par_iter()
        .map(|orig_i| {
            let si = orig_to_sorted[orig_i];
            let s = &sorted_seqs[si];
            let u_idx = sorted_to_unique[si];
            let cmap = &unique_col_maps[u_idx];

            let mut row = vec![b'-'; width];
            let mut extra_cur = 0usize;
            for (pos, &col) in cmap.iter().enumerate() {
                row[col as usize] = s.decode_residue(pos, &mut extra_cur);
            }

            let trimmed_row: Vec<u8>;
            let final_row: &[u8] = if let Some(ref acc) = accepted {
                trimmed_row = row
                    .iter()
                    .enumerate()
                    .filter_map(|(c, &ch)| if acc[c] { Some(ch) } else { None })
                    .collect();
                &trimmed_row
            } else {
                &row
            };

            let n_lines = final_row.len().div_ceil(60);
            let mut out = Vec::with_capacity(s.id.len() + 1 + final_row.len() + n_lines);
            out.extend_from_slice(s.id.as_bytes());
            out.push(b'\n');
            for chunk in final_row.chunks(60) {
                out.extend_from_slice(chunk);
                out.push(b'\n');
            }
            out
        })
        .collect();

    write_chunks(output_path, &chunks, gzip, gzip_level)
}

/// Write materialized GappedSeqs (already in original order) to FASTA or gzip.
pub fn write_fasta_gapped(
    output_path: &str,
    seqs: &[&GappedSeq],
    gzip: bool,
    gzip_level: u32,
    rare_col_threshold: Option<f32>,
) -> io::Result<()> {
    if seqs.is_empty() {
        return write_chunks(output_path, &[], gzip, gzip_level);
    }
    let width = seqs[0].gapped_size;
    let n_total = seqs.len();

    let accepted: Option<Vec<bool>> = rare_col_threshold.map(|thr| {
        let mut counts = vec![0u32; width];
        for s in seqs {
            let mut pos = s.n_gaps[0] as usize;
            for j in 0..s.symbols.len() {
                counts[pos] += 1;
                pos += 1 + s.n_gaps[j + 1] as usize;
            }
        }
        let min_sym = (n_total as f32 * thr) as u32;
        counts.into_iter().map(|c| c >= min_sym).collect()
    });

    let chunks: Vec<Vec<u8>> = seqs
        .par_iter()
        .map(|s| {
            let mut row = Vec::with_capacity(width);
            s.decode_to_bytes(&mut row);
            let trimmed: Vec<u8>;
            let final_row: &[u8] = if let Some(ref acc) = accepted {
                trimmed = row
                    .iter()
                    .enumerate()
                    .filter_map(|(c, &ch)| if acc[c] { Some(ch) } else { None })
                    .collect();
                &trimmed
            } else {
                &row
            };
            let n_lines = final_row.len().div_ceil(60);
            let mut out = Vec::with_capacity(s.id.len() + 1 + final_row.len() + n_lines);
            out.extend_from_slice(s.id.as_bytes());
            out.push(b'\n');
            for chunk in final_row.chunks(60) {
                out.extend_from_slice(chunk);
                out.push(b'\n');
            }
            out
        })
        .collect();

    write_chunks(output_path, &chunks, gzip, gzip_level)
}

fn write_chunks(output_path: &str, chunks: &[Vec<u8>], gzip: bool, gzip_level: u32) -> io::Result<()> {
    let total_bytes: usize = chunks.iter().map(|c| c.len()).sum();
    let mut flat = Vec::with_capacity(total_bytes);
    for c in chunks {
        flat.extend_from_slice(c);
    }

    if output_path == "STDOUT" {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        if gzip {
            let mut enc = GzEncoder::new(lock, Compression::new(gzip_level.min(9)));
            enc.write_all(&flat)?;
            let _ = enc.finish()?;
        } else {
            lock.write_all(&flat)?;
            lock.flush()?;
        }
    } else {
        let file = File::create(output_path)?;
        if gzip {
            let mut enc = GzEncoder::new(file, Compression::new(gzip_level.min(9)));
            enc.write_all(&flat)?;
            let _ = enc.finish()?;
        } else {
            let mut f = file;
            f.write_all(&flat)?;
        }
    }
    Ok(())
}

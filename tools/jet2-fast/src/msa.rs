//! Fast aligned FASTA / A2M parsing, identity calculation, and deduplication.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::matrices::{aa_to_idx, EXT_IDX, GAP_IDX};

/// Fast non-cryptographic FxHasher for exact O(N * L) deduplication.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0usize;
        while i + 8 <= bytes.len() {
            let chunk = u64::from_ne_bytes([
                bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
                bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
            ]);
            h = (h.rotate_left(5) ^ chunk).wrapping_mul(0x517cc1b727220a95);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ (bytes[i] as u64)).wrapping_mul(0x517cc1b727220a95);
            i += 1;
        }
        self.0 = h;
    }
}

type FxBuildHasher = BuildHasherDefault<FxHasher>;

/// Parsed MSA in flat row-major layout (`n_seqs * aln_len` bytes, values `0..25`).
/// Sequence 0 is the reference query.
pub struct Msa {
    /// Alignment width (number of columns).
    pub aln_len: usize,
    /// Query sequence residues (length `aln_len`).
    pub query: Vec<u8>,
    /// Number of homolog sequences stored (excluding query).
    pub n_homologs: usize,
    /// Flat row-major homolog sequences (`n_homologs * aln_len`).
    pub homologs: Vec<u8>,
    /// Homolog header names (lowercased, substring after first `;`).
    pub names: Vec<String>,
    /// Integer percent identity against query (`0..=100`).
    pub identities: Vec<u8>,
    /// Ungapped positions in query (column indices in `0..aln_len`).
    pub query_cols: Vec<usize>,
    /// Query residue indices at each ungapped position.
    pub query_ungapped: Vec<u8>,
}

impl Msa {
    #[inline]
    pub fn homolog(&self, idx: usize) -> &[u8] {
        let start = idx * self.aln_len;
        &self.homologs[start..start + self.aln_len]
    }
}

#[inline]
fn extract_name(header: &str) -> String {
    let h = header.strip_prefix('>').unwrap_or(header).trim();
    let tail = match h.find(';') {
        Some(pos) => &h[pos + 1..],
        None => header.trim(),
    };
    tail.to_ascii_lowercase()
}

/// Read up to `max_homologs + 1` records from an aligned FASTA or A2M file.
///
/// For A2M files (lowercase insertions or `.` gap characters when lengths differ),
/// insertions are stripped automatically so every sequence aligns to the query.
pub fn read_msa(path: &Path, max_homologs: usize) -> Result<Msa, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open MSA {}: {}", path.display(), e))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);

    let mut line_buf: Vec<u8> = Vec::with_capacity(512);
    let mut cur_name = String::new();
    let mut cur_seq: Vec<u8> = Vec::with_capacity(512);
    let mut in_record = false;
    let mut record_count = 0usize;
    let max_records = max_homologs.saturating_add(1);

    let mut query: Vec<u8> = Vec::new();
    let mut aln_len = 0usize;
    let mut is_a2m_strip = false;
    let mut homologs: Vec<u8> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut identities: Vec<u8> = Vec::new();
    let mut n_homologs = 0usize;

    let mut flush_record = |rec_idx: usize, name: &str, raw: &mut Vec<u8>| -> Result<(), String> {
        if raw.last() == Some(&b'*') {
            raw.pop();
        }
        if rec_idx == 1 {
            // Query record: detect whether lowercase / '.' stripping is needed.
            let has_lower_or_dot = raw.iter().any(|&b| b.is_ascii_lowercase() || b == b'.');
            is_a2m_strip = has_lower_or_dot;
            if is_a2m_strip {
                query = raw
                    .iter()
                    .copied()
                    .filter(|&b| b != b'.' && !b.is_ascii_lowercase())
                    .map(aa_to_idx)
                    .collect();
            } else {
                query = raw.iter().copied().map(aa_to_idx).collect();
            }
            aln_len = query.len();
            if aln_len == 0 {
                return Err(format!("zero-length query sequence in {}", path.display()));
            }
            // Pre-allocate approximately for homolog storage.
            homologs.reserve(max_homologs.min(20_000) * aln_len);
            names.reserve(max_homologs.min(20_000));
            identities.reserve(max_homologs.min(20_000));
        } else {
            // Fast path: encode directly if length matches.
            let start = homologs.len();
            let mut matches = 0usize;
            if is_a2m_strip {
                // Only keep match/gap columns (uppercase or '-').
                let mut col = 0usize;
                for &b in raw.iter() {
                    if b == b'.' || b.is_ascii_lowercase() {
                        continue;
                    }
                    if col >= aln_len {
                        // Length mismatch — check if equal-length aligned A2M (rare).
                        homologs.truncate(start);
                        return Ok(());
                    }
                    let idx = aa_to_idx(b);
                    if idx == query[col] {
                        matches += 1;
                    }
                    homologs.push(idx);
                    col += 1;
                }
                if col != aln_len {
                    homologs.truncate(start);
                    return Ok(());
                }
            } else {
                if raw.len() != aln_len {
                    return Ok(());
                }
                for (col, &b) in raw.iter().enumerate() {
                    let idx = aa_to_idx(b);
                    if idx == query[col] {
                        matches += 1;
                    }
                    homologs.push(idx);
                }
            }
            let id_pct = ((matches * 100) / aln_len) as u8;
            names.push(name.to_string());
            identities.push(id_pct);
            n_homologs += 1;
        }
        Ok(())
    };

    loop {
        line_buf.clear();
        let n = reader
            .read_until(b'\n', &mut line_buf)
            .map_err(|e| format!("I/O error reading {}: {}", path.display(), e))?;
        if n == 0 {
            break;
        }
        let mut s = 0usize;
        let mut e = line_buf.len();
        while s < e && line_buf[s].is_ascii_whitespace() {
            s += 1;
        }
        while e > s && line_buf[e - 1].is_ascii_whitespace() {
            e -= 1;
        }
        if s == e {
            continue;
        }
        let trimmed = &line_buf[s..e];
        if trimmed[0] == b'>' {
            if in_record {
                flush_record(record_count, &cur_name, &mut cur_seq)?;
                if record_count >= max_records {
                    in_record = false;
                    break;
                }
            }
            record_count += 1;
            if record_count > max_records {
                in_record = false;
                break;
            }
            let hdr = std::str::from_utf8(trimmed)
                .map_err(|err| format!("invalid UTF-8 header in {}: {}", path.display(), err))?;
            cur_name = extract_name(hdr);
            cur_seq.clear();
            in_record = true;
        } else if in_record {
            if trimmed.iter().any(|b| b.is_ascii_whitespace()) {
                for &b in trimmed {
                    if !b.is_ascii_whitespace() {
                        cur_seq.push(b);
                    }
                }
            } else {
                cur_seq.extend_from_slice(trimmed);
            }
        } else {
            return Err(format!("bad FASTA format in {}: data before '>' header", path.display()));
        }
    }

    if in_record {
        flush_record(record_count, &cur_name, &mut cur_seq)?;
    }

    if record_count == 0 || aln_len == 0 {
        return Err(format!("empty MSA: {}", path.display()));
    }

    let mut query_cols = Vec::with_capacity(aln_len);
    let mut query_ungapped = Vec::with_capacity(aln_len);
    for (col, &r) in query.iter().enumerate() {
        if r != GAP_IDX && r != EXT_IDX {
            query_cols.push(col);
            query_ungapped.push(r);
        }
    }
    if query_ungapped.is_empty() {
        return Err(format!("query sequence is entirely gaps in {}", path.display()));
    }

    Ok(Msa {
        aln_len,
        query,
        n_homologs,
        homologs,
        names,
        identities,
        query_cols,
        query_ungapped,
    })
}

/// Exact O(N * L) deduplication matching JET2's filter order:
/// 1. Remove exact duplicate residue sequences (keep first occurrence).
/// 2. Remove duplicate lowercased sequence names (keep highest identity).
/// 3. Filter identity to `[min_id, max_id]` inclusive (integer percent).
///
/// Returns 4 identity-bin vectors of homolog indices:
/// `[0..=39]`, `[40..=59]`, `[60..=79]`, `[80..=99]`.
pub fn filter_and_bin(msa: &Msa, min_id: u8, max_id: u8) -> [Vec<usize>; 4] {
    let aln_len = msa.aln_len;

    // Step 1: exact sequence deduplication (first occurrence wins).
    let mut seen_seqs: HashSet<&[u8], FxBuildHasher> =
        HashSet::with_capacity_and_hasher(msa.n_homologs, FxBuildHasher::default());
    let mut unique_idxs: Vec<usize> = Vec::with_capacity(msa.n_homologs);
    for i in 0..msa.n_homologs {
        let s = &msa.homologs[i * aln_len..(i + 1) * aln_len];
        if seen_seqs.insert(s) {
            unique_idxs.push(i);
        }
    }

    // Step 2: duplicate name deduplication (highest identity wins; on tie keep later?
    // Match Blast.java: if seqI.identity > seqJ.identity drop J, else drop I).
    let mut best_by_name: HashMap<&str, usize, FxBuildHasher> =
        HashMap::with_capacity_and_hasher(unique_idxs.len(), FxBuildHasher::default());
    let mut alive: Vec<bool> = vec![true; unique_idxs.len()];
    for (pos, &idx) in unique_idxs.iter().enumerate() {
        let name = msa.names[idx].as_str();
        if let Some(&prev_pos) = best_by_name.get(name) {
            let prev_idx = unique_idxs[prev_pos];
            if msa.identities[prev_idx] > msa.identities[idx] {
                alive[pos] = false;
            } else {
                alive[prev_pos] = false;
                best_by_name.insert(name, pos);
            }
        } else {
            best_by_name.insert(name, pos);
        }
    }

    // Step 3: identity filtering + binning into [0..=39], [40..=59], [60..=79], [80..=99].
    let mut bins: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (pos, &idx) in unique_idxs.iter().enumerate() {
        if !alive[pos] {
            continue;
        }
        let id = msa.identities[idx];
        if id < min_id || id > max_id {
            continue;
        }
        if id <= 39 {
            bins[0].push(idx);
        } else if id <= 59 {
            bins[1].push(idx);
        } else if id <= 79 {
            bins[2].push(idx);
        } else if id <= 99 {
            bins[3].push(idx);
        }
    }
    bins
}

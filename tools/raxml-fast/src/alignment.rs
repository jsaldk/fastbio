//! PHYLIP (sequential & interleaved, relaxed long taxon names) and FASTA (.gz supported)
//! alignment parser + automatic site-pattern compression.

use crate::gzip::maybe_gunzip;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Dna,
    Protein,
}

impl DataType {
    #[inline]
    pub fn n_states(self) -> usize {
        match self {
            DataType::Dna => 4,
            DataType::Protein => 20,
        }
    }

    #[inline]
    pub fn n_tip_codes(self) -> usize {
        match self {
            DataType::Dna => 16,     // bitmasks 0..15 (1..15 used)
            DataType::Protein => 24, // 0..19 AA, 20=X/-/?, 21=B(DN), 22=Z(EQ), 23=J(IL)
        }
    }
}

#[derive(Debug, Clone)]
pub struct Alignment {
    pub data_type: DataType,
    pub taxa: Vec<String>,
    pub n_taxa: usize,
    pub n_sites: usize,
    pub n_patterns: usize,
    pub stride: usize, // padded to multiple of 64 for SIMD/GPU alignment
    /// tip_seqs[taxon][p] = encoded tip code (length `stride` per taxon, zero-padded)
    pub tip_seqs: Vec<Vec<u8>>,
    /// Flat row-major tip_seqs for GPU upload: `n_taxa * stride`
    pub tip_seqs_flat: Vec<u8>,
    /// Pattern weights (`f64`, length `stride`, zero-padded)
    pub weights: Vec<f64>,
    /// Pattern integer weights (`u32`, length `n_patterns`)
    pub int_weights: Vec<u32>,
    /// Original site index -> compressed pattern index (length `n_sites`)
    pub site_to_pattern: Vec<usize>,
    /// If pattern `p` is constant/invariant with unique state `s` (0..S-1), `Some(s)`, else `None`
    pub invar_state: Vec<Option<u8>>,
    /// Empirical state frequencies computed from alignment (length S)
    pub emp_freqs: Vec<f64>,
    /// Proportion of gaps / completely undetermined characters (0.0..1.0)
    pub gap_prop: f64,
    /// Number of invariant patterns and columns
    pub n_invar_patterns: usize,
    pub n_invar_cols: usize,
}

#[inline]
pub fn encode_dna(b: u8) -> Result<u8, String> {
    // 4-bit IUPAC mask: bit0=A, bit1=C, bit2=G, bit3=T
    match b.to_ascii_uppercase() {
        b'A' => Ok(1),
        b'C' => Ok(2),
        b'G' => Ok(4),
        b'T' | b'U' => Ok(8),
        b'M' => Ok(1 | 2),          // A or C
        b'R' => Ok(1 | 4),          // A or G
        b'W' => Ok(1 | 8),          // A or T
        b'S' => Ok(2 | 4),          // C or G
        b'Y' => Ok(2 | 8),          // C or T
        b'K' => Ok(4 | 8),          // G or T
        b'V' => Ok(1 | 2 | 4),      // A, C, G
        b'H' => Ok(1 | 2 | 8),      // A, C, T
        b'D' => Ok(1 | 4 | 8),      // A, G, T
        b'B' => Ok(2 | 4 | 8),      // C, G, T
        b'N' | b'-' | b'?' | b'X' | b'.' | b'O' => Ok(15),
        other => Err(format!(
            "Error: invalid DNA character '{}' (0x{:02x}) in alignment",
            other as char, other
        )),
    }
}

#[inline]
pub fn encode_aa(b: u8) -> Result<u8, String> {
    // Order: A R N D C Q E G H I L K M F P S T W Y V
    match b.to_ascii_uppercase() {
        b'A' => Ok(0),
        b'R' => Ok(1),
        b'N' => Ok(2),
        b'D' => Ok(3),
        b'C' => Ok(4),
        b'Q' => Ok(5),
        b'E' => Ok(6),
        b'G' => Ok(7),
        b'H' => Ok(8),
        b'I' => Ok(9),
        b'L' => Ok(10),
        b'K' => Ok(11),
        b'M' => Ok(12),
        b'F' => Ok(13),
        b'P' => Ok(14),
        b'S' => Ok(15),
        b'T' => Ok(16),
        b'W' => Ok(17),
        b'Y' => Ok(18),
        b'V' => Ok(19),
        b'X' | b'-' | b'?' | b'*' | b'.' | b'O' | b'U' => Ok(20),
        b'B' => Ok(21), // D or N
        b'Z' => Ok(22), // E or Q
        b'J' => Ok(23), // I or L
        other => Err(format!(
            "Error: invalid protein character '{}' (0x{:02x}) in alignment",
            other as char, other
        )),
    }
}

#[inline]
pub fn tip_code_mask_u32(dt: DataType, code: u8) -> u32 {
    match dt {
        DataType::Dna => {
            let m = (code & 15) as u32;
            if m == 0 {
                15
            } else {
                m
            }
        }
        DataType::Protein => match code {
            0..=19 => 1u32 << code,
            21 => (1u32 << 2) | (1u32 << 3),   // B = N | D
            22 => (1u32 << 5) | (1u32 << 6),   // Z = Q | E
            23 => (1u32 << 9) | (1u32 << 10),  // J = I | L
            _ => (1u32 << 20) - 1,             // X / - / ?
        },
    }
}

impl Alignment {
    pub fn from_file(path: &Path, dt: DataType) -> Result<Self, String> {
        let raw = fs::read(path)
            .map_err(|e| format!("Error: cannot read alignment '{}': {e}", path.display()))?;
        let bytes = maybe_gunzip(&raw).map_err(|e| {
            format!(
                "Error: failed to decompress alignment '{}': {e}",
                path.display()
            )
        })?;
        let text = String::from_utf8(bytes).map_err(|e| {
            format!(
                "Error: alignment '{}' is not valid UTF-8: {e}",
                path.display()
            )
        })?;
        Self::parse_str(&text, dt)
    }

    pub fn parse_str(text: &str, dt: DataType) -> Result<Self, String> {
        let first_non_empty = text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .ok_or_else(|| "Error: alignment file is empty".to_string())?;

        let (taxa, seqs) = if first_non_empty.starts_with('>') {
            parse_fasta(text)?
        } else {
            parse_phylip(text)?
        };

        Self::build(taxa, seqs, dt)
    }

    fn build(taxa: Vec<String>, raw_seqs: Vec<Vec<u8>>, dt: DataType) -> Result<Self, String> {
        let n_taxa = taxa.len();
        if n_taxa < 3 {
            return Err(format!(
                "Error: alignment has only {n_taxa} taxa (need at least 3)"
            ));
        }
        let n_sites = raw_seqs[0].len();
        if n_sites == 0 {
            return Err("Error: alignment has 0 sites".to_string());
        }
        for (i, s) in raw_seqs.iter().enumerate() {
            if s.len() != n_sites {
                return Err(format!(
                    "Error: taxon '{}' has length {} != expected {}",
                    taxa[i],
                    s.len(),
                    n_sites
                ));
            }
        }
        // Check duplicate taxon names
        let mut seen = HashMap::with_capacity(n_taxa);
        for name in &taxa {
            if seen.insert(name.as_str(), ()).is_some() {
                return Err(format!("Error: duplicate taxon name '{name}' in alignment"));
            }
        }

        // Encode sequences + compute empirical frequencies and gap proportion
        let n_states = dt.n_states();
        let mut encoded = vec![vec![0u8; n_sites]; n_taxa];
        let mut state_counts = vec![0.0f64; n_states];
        let mut total_unambig = 0.0f64;
        let mut gap_count = 0usize;

        for t in 0..n_taxa {
            for col in 0..n_sites {
                let code = match dt {
                    DataType::Dna => encode_dna(raw_seqs[t][col])?,
                    DataType::Protein => encode_aa(raw_seqs[t][col])?,
                };
                encoded[t][col] = code;
                let mask = tip_code_mask_u32(dt, code);
                let pop = mask.count_ones();
                if pop == n_states as u32 {
                    gap_count += 1;
                } else if pop == 1 {
                    let s = mask.trailing_zeros() as usize;
                    state_counts[s] += 1.0;
                    total_unambig += 1.0;
                } else {
                    // Fractional contribution for partial ambiguities
                    let w = 1.0 / (pop as f64);
                    for s in 0..n_states {
                        if (mask & (1u32 << s)) != 0 {
                            state_counts[s] += w;
                        }
                    }
                    total_unambig += 1.0;
                }
            }
        }

        let mut emp_freqs = vec![1.0 / (n_states as f64); n_states];
        if total_unambig > 0.0 {
            let mut sum = 0.0;
            for s in 0..n_states {
                // Clamp tiny floor so Pi is strictly positive (prevents 0 frequency singular Q)
                let f = (state_counts[s] / total_unambig).max(1e-6);
                emp_freqs[s] = f;
                sum += f;
            }
            for f in &mut emp_freqs {
                *f /= sum;
            }
        }
        let gap_prop = (gap_count as f64) / ((n_taxa * n_sites) as f64);

        // Site pattern compression (preserving deterministic first-appearance order)
        let mut pat_map: HashMap<Vec<u8>, usize> = HashMap::with_capacity(n_sites.min(65536));
        let mut patterns_cols: Vec<Vec<u8>> = Vec::new();
        let mut int_weights: Vec<u32> = Vec::new();
        let mut site_to_pattern = vec![0usize; n_sites];
        let mut col_buf = vec![0u8; n_taxa];

        for col in 0..n_sites {
            for t in 0..n_taxa {
                col_buf[t] = encoded[t][col];
            }
            if let Some(&pid) = pat_map.get(&col_buf) {
                int_weights[pid] += 1;
                site_to_pattern[col] = pid;
            } else {
                let pid = patterns_cols.len();
                pat_map.insert(col_buf.clone(), pid);
                patterns_cols.push(col_buf.clone());
                int_weights.push(1);
                site_to_pattern[col] = pid;
            }
        }

        let n_patterns = patterns_cols.len();
        // Pad stride to multiple of 64 (for 64-wide chunked tree reduction + 64B cache lines)
        let stride = ((n_patterns + 63) / 64) * 64;

        let mut tip_seqs = vec![vec![0u8; stride]; n_taxa];
        let mut tip_seqs_flat = vec![0u8; n_taxa * stride];
        let mut weights = vec![0.0f64; stride];
        let mut invar_state = vec![None; stride];
        let mut n_invar_patterns = 0usize;
        let mut n_invar_cols = 0usize;

        let all_mask = (1u32 << n_states) - 1;
        for p in 0..n_patterns {
            weights[p] = int_weights[p] as f64;
            let mut and_mask = all_mask;
            let mut any_obs = false;
            for t in 0..n_taxa {
                let code = patterns_cols[p][t];
                tip_seqs[t][p] = code;
                tip_seqs_flat[t * stride + p] = code;
                let m = tip_code_mask_u32(dt, code);
                if m != all_mask {
                    any_obs = true;
                }
                and_mask &= m;
            }
            // Pattern is invariant if all taxa are compatible with a unique single state
            if any_obs && and_mask.count_ones() == 1 {
                let st = and_mask.trailing_zeros() as u8;
                invar_state[p] = Some(st);
                n_invar_patterns += 1;
                n_invar_cols += int_weights[p] as usize;
            }
        }

        Ok(Self {
            data_type: dt,
            taxa,
            n_taxa,
            n_sites,
            n_patterns,
            stride,
            tip_seqs,
            tip_seqs_flat,
            weights,
            int_weights,
            site_to_pattern,
            invar_state,
            emp_freqs,
            gap_prop,
            n_invar_patterns,
            n_invar_cols,
        })
    }

    pub fn invar_pi_vec(&self, pi: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; self.stride];
        for p in 0..self.n_patterns {
            if let Some(s) = self.invar_state[p] {
                out[p] = pi[s as usize];
            }
        }
        out
    }

    pub fn taxon_index(&self, name: &str) -> Option<usize> {
        self.taxa.iter().position(|t| t == name)
    }
}

fn parse_fasta(text: &str) -> Result<(Vec<String>, Vec<Vec<u8>>), String> {
    let mut taxa = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('>') {
            let name = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| "Error: empty FASTA header".to_string())?;
            taxa.push(name.to_string());
            seqs.push(Vec::new());
        } else {
            let cur = seqs
                .last_mut()
                .ok_or_else(|| "Error: FASTA sequence data before header".to_string())?;
            for &b in trimmed.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur.push(b);
                }
            }
        }
    }
    if taxa.is_empty() {
        return Err("Error: no sequences found in FASTA alignment".to_string());
    }
    Ok((taxa, seqs))
}

fn parse_phylip(text: &str) -> Result<(Vec<String>, Vec<Vec<u8>>), String> {
    let mut lines = text.lines();
    let header = loop {
        match lines.next() {
            Some(l) if l.trim().is_empty() => continue,
            Some(l) => break l.trim(),
            None => return Err("Error: empty PHYLIP alignment".to_string()),
        }
    };
    let mut hparts = header.split_whitespace();
    let n_taxa: usize = hparts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Error: invalid PHYLIP header '{header}'"))?;
    let n_sites: usize = hparts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Error: invalid PHYLIP header '{header}'"))?;

    let rem: Vec<&str> = lines
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if rem.len() < n_taxa {
        return Err(format!(
            "Error: PHYLIP declares {n_taxa} taxa but only {} non-empty lines follow",
            rem.len()
        ));
    }

    // Try relaxed PHYLIP: first block has `n_taxa` lines of `<name><ws><seq_chunk>`
    // Supports BOTH sequential (a taxon's sequence spans multiple lines before next taxon)
    // and interleaved (blocks of `n_taxa` lines repeat).
    let mut taxa = Vec::with_capacity(n_taxa);
    let mut seqs = vec![Vec::with_capacity(n_sites); n_taxa];

    // Heuristic: parse first line to see if it completes `n_sites` or if sequential vs interleaved
    let mut line_idx = 0usize;
    let first_seq_len = split_phylip_first_line(rem[0])?.1.len();

    if first_seq_len >= n_sites {
        // One line per taxon (or exact relaxed PHYLIP)
        for t in 0..n_taxa {
            if line_idx >= rem.len() {
                return Err("Error: unexpected EOF in PHYLIP alignment".to_string());
            }
            let (name, chunk) = split_phylip_first_line(rem[line_idx])?;
            taxa.push(name);
            seqs[t].extend_from_slice(&chunk);
            line_idx += 1;
        }
    } else {
        // Check if sequential: does rem[1] look like continuation (no whitespace-separated taxon name or line count matches sequential)?
        // Actually in interleaved PHYLIP, the first `n_taxa` lines ALL have `<name> <seq>` with identical seq chunk length (<= n_sites).
        // In sequential PHYLIP, lines 1..k belong to taxon 0 until seqs[0].len() == n_sites, and those lines have ONLY sequence chars.
        let is_interleaved = if rem.len() >= n_taxa {
            let mut same_block = true;
            for t in 0..n_taxa {
                if let Ok((_, ch)) = split_phylip_first_line(rem[t]) {
                    if ch.len() != first_seq_len {
                        same_block = false;
                        break;
                    }
                } else {
                    same_block = false;
                    break;
                }
            }
            same_block
        } else {
            false
        };

        if is_interleaved {
            for t in 0..n_taxa {
                let (name, chunk) = split_phylip_first_line(rem[t])?;
                taxa.push(name);
                seqs[t].extend_from_slice(&chunk);
            }
            line_idx = n_taxa;
            while line_idx < rem.len() && seqs[0].len() < n_sites {
                for t in 0..n_taxa {
                    if line_idx >= rem.len() {
                        return Err("Error: truncated interleaved PHYLIP block".to_string());
                    }
                    for &b in rem[line_idx].as_bytes() {
                        if !b.is_ascii_whitespace() {
                            seqs[t].push(b);
                        }
                    }
                    line_idx += 1;
                }
            }
        } else {
            // Sequential PHYLIP
            for t in 0..n_taxa {
                if line_idx >= rem.len() {
                    return Err("Error: truncated sequential PHYLIP alignment".to_string());
                }
                let (name, chunk) = split_phylip_first_line(rem[line_idx])?;
                taxa.push(name);
                seqs[t].extend_from_slice(&chunk);
                line_idx += 1;
                while seqs[t].len() < n_sites {
                    if line_idx >= rem.len() {
                        return Err(format!(
                            "Error: truncated sequential PHYLIP sequence for '{}'",
                            taxa[t]
                        ));
                    }
                    for &b in rem[line_idx].as_bytes() {
                        if !b.is_ascii_whitespace() {
                            seqs[t].push(b);
                        }
                    }
                    line_idx += 1;
                }
            }
        }
    }

    for t in 0..n_taxa {
        if seqs[t].len() != n_sites {
            return Err(format!(
                "Error: PHYLIP taxon '{}' length {} != declared {}",
                taxa[t],
                seqs[t].len(),
                n_sites
            ));
        }
    }
    Ok((taxa, seqs))
}

fn split_phylip_first_line(line: &str) -> Result<(String, Vec<u8>), String> {
    let mut parts = line.split_whitespace();
    let name = parts
        .next()
        .ok_or_else(|| "Error: malformed PHYLIP line".to_string())?
        .to_string();
    let mut seq = Vec::new();
    for p in parts {
        seq.extend_from_slice(p.as_bytes());
    }
    if seq.is_empty() {
        return Err(format!(
            "Error: PHYLIP line for taxon '{name}' has no sequence data"
        ));
    }
    Ok((name, seq))
}

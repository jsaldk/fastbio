use crate::cli::DataTypeArg;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqType {
    Dna,
    Aa,
}

impl SeqType {
    pub fn num_states(self) -> usize {
        match self {
            SeqType::Dna => 4,
            SeqType::Aa => 20,
        }
    }

    pub fn full_mask(self) -> u32 {
        match self {
            SeqType::Dna => 0xF,
            SeqType::Aa => 0xFFFFF,
        }
    }

    pub fn state_chars(self) -> &'static [u8] {
        match self {
            SeqType::Dna => b"ACGT",
            SeqType::Aa => b"ARNDCQEGHILKMFPSTWYV",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Alignment {
    pub seq_type: SeqType,
    pub names: Vec<String>,
    pub n_taxa: usize,
    pub n_sites: usize,
    pub n_patterns: usize,
    pub site_to_pattern: Vec<usize>,
    pub pat_weights: Vec<f64>,
    /// `[n_taxa][n_patterns]`: `< M` for unambiguous state, `255` for gap/ambiguous
    pub tip_states: Vec<Vec<u8>>,
    /// `[n_taxa][n_patterns]`: state bitmask
    pub tip_masks: Vec<Vec<u32>>,
    /// `[n_patterns]`: bitwise AND of all taxa masks at pattern `s`
    pub invar_masks: Vec<u32>,
    /// Empirical state frequencies from alignment
    pub empirical_freqs: Vec<f64>,
    pub n_constant_sites: usize,
    pub n_invar_sites: usize,
    pub n_parsimony_inf_sites: usize,
}

pub fn dna_char_to_state_mask(ch: u8) -> Result<(u8, u32), String> {
    let c = ch.to_ascii_uppercase();
    match c {
        b'A' => Ok((0, 0b0001)),
        b'C' => Ok((1, 0b0010)),
        b'G' => Ok((2, 0b0100)),
        b'T' | b'U' => Ok((3, 0b1000)),
        b'R' => Ok((255, 0b0101)), // A|G
        b'Y' => Ok((255, 0b1010)), // C|T
        b'M' => Ok((255, 0b0011)), // A|C
        b'K' => Ok((255, 0b1100)), // G|T
        b'S' => Ok((255, 0b0110)), // C|G
        b'W' => Ok((255, 0b1001)), // A|T
        b'H' => Ok((255, 0b1011)), // A|C|T
        b'B' => Ok((255, 0b1110)), // C|G|T
        b'V' => Ok((255, 0b0111)), // A|C|G
        b'D' => Ok((255, 0b1101)), // A|G|T
        b'N' | b'-' | b'?' | b'.' | b'~' | b'X' => Ok((255, 0b1111)),
        _ => Err(format!("Invalid DNA alignment character '{}'", ch as char)),
    }
}

pub fn aa_char_to_state_mask(ch: u8) -> Result<(u8, u32), String> {
    let c = ch.to_ascii_uppercase();
    // PAML order: A R N D C Q E G H I L K M F P S T W Y V
    match c {
        b'A' => Ok((0, 1 << 0)),
        b'R' => Ok((1, 1 << 1)),
        b'N' => Ok((2, 1 << 2)),
        b'D' => Ok((3, 1 << 3)),
        b'C' => Ok((4, 1 << 4)),
        b'Q' => Ok((5, 1 << 5)),
        b'E' => Ok((6, 1 << 6)),
        b'G' => Ok((7, 1 << 7)),
        b'H' => Ok((8, 1 << 8)),
        b'I' => Ok((9, 1 << 9)),
        b'L' => Ok((10, 1 << 10)),
        b'K' => Ok((11, 1 << 11)),
        b'M' => Ok((12, 1 << 12)),
        b'F' => Ok((13, 1 << 13)),
        b'P' => Ok((14, 1 << 14)),
        b'S' => Ok((15, 1 << 15)),
        b'T' => Ok((16, 1 << 16)),
        b'W' => Ok((17, 1 << 17)),
        b'Y' => Ok((18, 1 << 18)),
        b'V' => Ok((19, 1 << 19)),
        b'B' => Ok((255, (1 << 2) | (1 << 3))),   // N|D
        b'Z' => Ok((255, (1 << 5) | (1 << 6))),   // Q|E
        b'J' => Ok((255, (1 << 9) | (1 << 10))),  // I|L
        b'X' | b'-' | b'?' | b'.' | b'~' | b'*' | b'U' | b'O' => Ok((255, 0xFFFFF)),
        _ => Err(format!("Invalid protein alignment character '{}'", ch as char)),
    }
}

fn parse_fasta(content: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut seqs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(name) = cur_name.take() {
                seqs.push((name, std::mem::take(&mut cur_seq)));
            }
            let name = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                return Err("FASTA record has empty sequence name".to_string());
            }
            cur_name = Some(name);
        } else {
            if cur_name.is_none() {
                return Err("FASTA data encountered before first '>' header".to_string());
            }
            for &b in line.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b);
                }
            }
        }
    }
    if let Some(name) = cur_name {
        seqs.push((name, cur_seq));
    }
    if seqs.is_empty() {
        return Err("Empty FASTA alignment".to_string());
    }
    Ok(seqs)
}

fn parse_phylip(content: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() && lines[idx].trim().is_empty() {
        idx += 1;
    }
    if idx >= lines.len() {
        return Err("Empty PHYLIP alignment".to_string());
    }
    let header_parts: Vec<&str> = lines[idx].split_whitespace().collect();
    if header_parts.len() < 2 {
        return Err(format!("Malformed PHYLIP header: '{}'", lines[idx].trim()));
    }
    let n_taxa: usize = header_parts[0]
        .parse()
        .map_err(|_| format!("Invalid PHYLIP taxa count '{}'", header_parts[0]))?;
    let n_sites: usize = header_parts[1]
        .parse()
        .map_err(|_| format!("Invalid PHYLIP site count '{}'", header_parts[1]))?;
    if n_taxa < 3 || n_sites == 0 {
        return Err(format!(
            "Invalid PHYLIP dimensions: {} taxa x {} sites",
            n_taxa, n_sites
        ));
    }
    idx += 1;

    // Collect non-empty lines after header
    let body: Vec<&str> = lines[idx..]
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if body.len() < n_taxa {
        return Err(format!(
            "PHYLIP file has only {} non-empty sequence lines for {} taxa",
            body.len(),
            n_taxa
        ));
    }

    // Try reading first n_taxa lines as taxon name + initial sequence segment
    let mut names = Vec::with_capacity(n_taxa);
    let mut seqs: Vec<Vec<u8>> = Vec::with_capacity(n_taxa);

    // Check if sequential (first taxon spans multiple lines until reaching n_sites)
    // vs interleaved (first n_taxa lines each start with a taxon name)
    let first_line_seq_len = {
        let mut it = body[0].split_whitespace();
        let _name = it.next();
        it.map(|s| s.len()).sum::<usize>()
    };

    if first_line_seq_len == n_sites && body.len() == n_taxa {
        // Simple single-line-per-taxon PHYLIP
        for &line in &body {
            let mut it = line.split_whitespace();
            let name = it
                .next()
                .ok_or_else(|| "Empty PHYLIP sequence line".to_string())?;
            let mut seq = Vec::with_capacity(n_sites);
            for tok in it {
                seq.extend_from_slice(tok.as_bytes());
            }
            names.push(name.to_string());
            seqs.push(seq);
        }
    } else {
        // Distinguish interleaved vs wrapped sequential:
        // In interleaved PHYLIP, line 1 (second line) starts with a new taxon name (contains whitespace
        // separating name and sequence or length <= n_sites), whereas in wrapped sequential line 1 is
        // purely continuation sequence for taxon 0.
        // Try interleaved first if body.len() % n_taxa == 0 and first n_taxa lines each have >= 2 whitespace tokens.
        let looks_interleaved = body.len() % n_taxa == 0
            && (0..n_taxa).all(|t| body[t].split_whitespace().count() >= 2);
        if looks_interleaved {
            for t in 0..n_taxa {
                let mut it = body[t].split_whitespace();
                let name = it.next().unwrap().to_string();
                let mut seq = Vec::with_capacity(n_sites);
                for tok in it {
                    seq.extend_from_slice(tok.as_bytes());
                }
                names.push(name);
                seqs.push(seq);
            }
            let n_blocks = body.len() / n_taxa;
            for b in 1..n_blocks {
                for t in 0..n_taxa {
                    for tok in body[b * n_taxa + t].split_whitespace() {
                        seqs[t].extend_from_slice(tok.as_bytes());
                    }
                }
            }
            if seqs.iter().any(|s| s.len() != n_sites) {
                names.clear();
                seqs.clear();
            }
        }

        // Fall back to sequential parsing if interleaved didn't match exact n_sites
        if seqs.is_empty() {
            let mut line_i = 0usize;
            for _t in 0..n_taxa {
                if line_i >= body.len() {
                    return Err("Unexpected EOF in sequential PHYLIP alignment".to_string());
                }
                let mut it = body[line_i].split_whitespace();
                let name = it
                    .next()
                    .ok_or_else(|| "Missing taxon name in PHYLIP".to_string())?
                    .to_string();
                let mut seq = Vec::with_capacity(n_sites);
                for tok in it {
                    seq.extend_from_slice(tok.as_bytes());
                }
                line_i += 1;
                while seq.len() < n_sites {
                    if line_i >= body.len() {
                        return Err(format!(
                            "Taxon '{}' has {} sites, expected {}",
                            name,
                            seq.len(),
                            n_sites
                        ));
                    }
                    for tok in body[line_i].split_whitespace() {
                        seq.extend_from_slice(tok.as_bytes());
                    }
                    line_i += 1;
                }
                names.push(name);
                seqs.push(seq);
            }
        }
    }

    let mut out = Vec::with_capacity(n_taxa);
    for (n, s) in names.into_iter().zip(seqs.into_iter()) {
        if s.len() != n_sites {
            return Err(format!(
                "PHYLIP taxon '{}' length {} != header site count {}",
                n,
                s.len(),
                n_sites
            ));
        }
        out.push((n, s));
    }
    Ok(out)
}

fn detect_seq_type(raw: &[(String, Vec<u8>)]) -> SeqType {
    let mut dna_chars = 0usize;
    let mut non_gap = 0usize;
    let mut aa_only = 0usize;
    for (_, seq) in raw {
        for &b in seq {
            let c = b.to_ascii_uppercase();
            if matches!(c, b'-' | b'?' | b'.' | b'~' | b'N' | b'X' | b'*') {
                continue;
            }
            non_gap += 1;
            if matches!(c, b'A' | b'C' | b'G' | b'T' | b'U') {
                dna_chars += 1;
            } else if matches!(c, b'E' | b'F' | b'I' | b'L' | b'P' | b'Q') {
                aa_only += 1;
            }
        }
    }
    if non_gap == 0 {
        return SeqType::Dna;
    }
    if aa_only == 0 && dna_chars * 100 >= non_gap * 85 {
        SeqType::Dna
    } else {
        SeqType::Aa
    }
}

impl Alignment {
    pub fn from_file(path: &Path, dtype: DataTypeArg) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read alignment '{}': {}", path.display(), e))?;
        Self::from_str(&content, dtype)
    }

    pub fn from_str(content: &str, dtype: DataTypeArg) -> Result<Self, String> {
        let trimmed = content.trim_start();
        if trimmed.is_empty() {
            return Err("Alignment file is empty".to_string());
        }
        let raw = if trimmed.starts_with('>') {
            parse_fasta(content)?
        } else {
            parse_phylip(content)?
        };

        let n_taxa = raw.len();
        if n_taxa < 3 {
            return Err(format!(
                "Alignment must contain at least 3 sequences (found {})",
                n_taxa
            ));
        }
        let n_sites = raw[0].1.len();
        if n_sites == 0 {
            return Err("Alignment has 0 sites".to_string());
        }
        let mut seen = HashMap::with_capacity(n_taxa);
        for (i, (name, seq)) in raw.iter().enumerate() {
            if seq.len() != n_sites {
                return Err(format!(
                    "Sequence '{}' has length {}, expected {}",
                    name,
                    seq.len(),
                    n_sites
                ));
            }
            if seen.insert(name.clone(), i).is_some() {
                return Err(format!("Duplicate sequence name '{}' in alignment", name));
            }
        }

        let seq_type = match dtype {
            DataTypeArg::Auto => detect_seq_type(&raw),
            DataTypeArg::Dna => SeqType::Dna,
            DataTypeArg::Aa => SeqType::Aa,
        };
        let m = seq_type.num_states();
        let full_mask = seq_type.full_mask();

        // Parse states/masks and compute empirical frequencies
        let mut col_st = vec![vec![255u8; n_sites]; n_taxa];
        let mut col_mk = vec![vec![full_mask; n_sites]; n_taxa];
        let mut counts = vec![0.0f64; m];
        let mut total_unambig = 0.0f64;

        for t in 0..n_taxa {
            let seq = &raw[t].1;
            for s in 0..n_sites {
                let (st, mk) = match seq_type {
                    SeqType::Dna => dna_char_to_state_mask(seq[s])?,
                    SeqType::Aa => aa_char_to_state_mask(seq[s])?,
                };
                col_st[t][s] = st;
                col_mk[t][s] = mk;
                if (st as usize) < m {
                    counts[st as usize] += 1.0;
                    total_unambig += 1.0;
                }
            }
        }

        let mut empirical_freqs = vec![1.0 / (m as f64); m];
        if total_unambig > 0.0 {
            let mut sum = 0.0;
            for i in 0..m {
                let f = (counts[i] / total_unambig).max(1e-4);
                empirical_freqs[i] = f;
                sum += f;
            }
            for f in &mut empirical_freqs {
                *f /= sum;
            }
        }

        // Compress identical site columns deterministically (preserving first-seen order)
        let mut pat_map: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut site_to_pattern = vec![0usize; n_sites];
        let mut pat_weights: Vec<f64> = Vec::new();
        let mut pat_cols_st: Vec<Vec<u8>> = Vec::new();
        let mut pat_cols_mk: Vec<Vec<u32>> = Vec::new();

        let mut col_key = vec![0u32; n_taxa];
        let mut n_constant_sites = 0usize;
        let mut n_invar_sites = 0usize;
        let mut n_parsimony_inf_sites = 0usize;

        for s in 0..n_sites {
            let mut and_mask = full_mask;
            let mut state_counts = [0u32; 20];
            let mut first_st = 255u8;
            let mut all_same_unambig = true;

            for t in 0..n_taxa {
                let st = col_st[t][s];
                let mk = col_mk[t][s];
                col_key[t] = mk;
                and_mask &= mk;
                if (st as usize) < m {
                    state_counts[st as usize] += 1;
                    if first_st == 255 {
                        first_st = st;
                    } else if st != first_st {
                        all_same_unambig = false;
                    }
                } else if mk != full_mask {
                    all_same_unambig = false;
                }
            }

            if and_mask != 0 {
                n_invar_sites += 1;
                if all_same_unambig && first_st != 255 {
                    n_constant_sites += 1;
                }
            }
            let states_ge2 = state_counts[..m].iter().filter(|&&c| c >= 2).count();
            if states_ge2 >= 2 {
                n_parsimony_inf_sites += 1;
            }

            if let Some(&pid) = pat_map.get(&col_key) {
                site_to_pattern[s] = pid;
                pat_weights[pid] += 1.0;
            } else {
                let pid = pat_weights.len();
                pat_map.insert(col_key.clone(), pid);
                site_to_pattern[s] = pid;
                pat_weights.push(1.0);
                let mut cst = Vec::with_capacity(n_taxa);
                let mut cmk = Vec::with_capacity(n_taxa);
                for t in 0..n_taxa {
                    cst.push(col_st[t][s]);
                    cmk.push(col_mk[t][s]);
                }
                pat_cols_st.push(cst);
                pat_cols_mk.push(cmk);
            }
        }

        let n_patterns = pat_weights.len();
        let mut tip_states = vec![vec![255u8; n_patterns]; n_taxa];
        let mut tip_masks = vec![vec![full_mask; n_patterns]; n_taxa];
        let mut invar_masks = vec![0u32; n_patterns];

        for p in 0..n_patterns {
            let mut and_mask = full_mask;
            for t in 0..n_taxa {
                tip_states[t][p] = pat_cols_st[p][t];
                tip_masks[t][p] = pat_cols_mk[p][t];
                and_mask &= pat_cols_mk[p][t];
            }
            invar_masks[p] = and_mask;
        }

        let names = raw.into_iter().map(|(n, _)| n).collect();

        Ok(Self {
            seq_type,
            names,
            n_taxa,
            n_sites,
            n_patterns,
            site_to_pattern,
            pat_weights,
            tip_states,
            tip_masks,
            invar_masks,
            empirical_freqs,
            n_constant_sites,
            n_invar_sites,
            n_parsimony_inf_sites,
        })
    }

    pub fn invar_likelihoods(&self, pi: &[f64]) -> Vec<f64> {
        let m = self.seq_type.num_states();
        let mut out = vec![0.0f64; self.n_patterns];
        for p in 0..self.n_patterns {
            let mk = self.invar_masks[p];
            if mk != 0 {
                let mut s = 0.0;
                for i in 0..m {
                    if (mk >> i) & 1 != 0 {
                        s += pi[i];
                    }
                }
                out[p] = s;
            }
        }
        out
    }

    pub fn tip_states_flat(&self) -> Vec<u8> {
        let mut flat = Vec::with_capacity(self.n_taxa * self.n_patterns);
        for t in 0..self.n_taxa {
            flat.extend_from_slice(&self.tip_states[t]);
        }
        flat
    }

    pub fn tip_masks_flat(&self) -> Vec<u32> {
        let mut flat = Vec::with_capacity(self.n_taxa * self.n_patterns);
        for t in 0..self.n_taxa {
            flat.extend_from_slice(&self.tip_masks[t]);
        }
        flat
    }
}

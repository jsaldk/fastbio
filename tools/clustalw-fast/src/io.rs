use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, Read};

use flate2::read::MultiGzDecoder;

use crate::params::{
    res_index_aa, UserParams, AMINO_ACID_CODES, GAP_POS1, GAP_POS2, MAXNAMES, MAX_AA,
    MINNAMESTODISPLAY,
};

#[derive(Clone, Debug)]
pub struct SeqRecord {
    pub name: String,
    pub title: String,
    /// 1-indexed encoded sequence: index 0 is dummy 0, residues at 1..=len.
    pub encoded: Vec<u8>,
    pub raw_chars: Vec<u8>,
    pub unique_id: usize,
}

#[derive(Clone, Debug)]
pub struct AlignmentData {
    pub seqs: Vec<SeqRecord>, // 0-indexed internally; ClustalW seq 1 == seqs[0]
    pub seq_weights: Vec<i32>,
    pub output_index: Vec<usize>, // 1-indexed sequence numbers in output order
    pub max_names: usize,
    pub max_aln_len: usize,
}

impl AlignmentData {
    pub fn num_seqs(&self) -> usize {
        self.seqs.len()
    }

    /// 1-indexed sequence length (excluding leading dummy 0)
    pub fn seq_len(&self, seq1: usize) -> usize {
        self.seqs[seq1 - 1].encoded.len().saturating_sub(1)
    }

    pub fn length_longest(&self) -> usize {
        self.seqs
            .iter()
            .map(|s| s.encoded.len().saturating_sub(1))
            .max()
            .unwrap_or(0)
    }

    pub fn calculate_max_lengths(&mut self) {
        let longest = self.length_longest();
        self.max_aln_len = longest * 2;
        self.max_names = self
            .seqs
            .iter()
            .map(|s| s.name.len())
            .max()
            .unwrap_or(0)
            .clamp(MINNAMESTODISPLAY, MAXNAMES);
    }

    pub fn is_gap(&self, seq1: usize, col1: usize) -> bool {
        let s = &self.seqs[seq1 - 1].encoded;
        if col1 >= s.len() {
            return true;
        }
        let v = s[col1];
        v == GAP_POS1 || v == GAP_POS2 || (v as usize) > MAX_AA
    }

    pub fn countid(&self, s1: usize, s2: usize) -> f32 {
        let a = &self.seqs[s1 - 1].encoded;
        let b = &self.seqs[s2 - 1].encoded;
        let l1 = a.len().saturating_sub(1);
        let l2 = b.len().saturating_sub(1);
        let lim = l1.min(l2);
        let mut count = 0i32;
        let mut total = 0i32;
        for i in 1..=lim {
            let c1 = a[i];
            let c2 = b[i];
            if (c1 as usize) <= MAX_AA && (c2 as usize) <= MAX_AA {
                total += 1;
                if c1 == c2 {
                    count += 1;
                }
            }
        }
        if total == 0 {
            0.0
        } else {
            100.0 * (count as f32) / (total as f32)
        }
    }
}

fn build_chartab() -> [u8; 256] {
    let mut tab = [0u8; 256];
    for &c in AMINO_ACID_CODES {
        tab[c as usize] = c;
        tab[c.to_ascii_lowercase() as usize] = c;
    }
    tab
}

pub fn blank_to_underscore(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            ' ' | ';' | ',' | '(' | ')' | ':' => '_',
            _ => c,
        })
        .collect()
}

pub fn check_dna_flag(raw: &[u8]) -> bool {
    let mut num_residues = 0usize;
    let mut num_bases = 0usize;
    for &c in raw {
        if c != b'-' {
            num_residues += 1;
            if matches!(c, b'A' | b'C' | b'G' | b'T' | b'U' | b'N') {
                num_bases += 1;
            }
        }
    }
    if num_bases == 0 || num_residues == 0 {
        return false;
    }
    let ratio = (num_bases as f32) / (num_residues as f32);
    ratio >= 0.85
}

fn encode_raw(raw: &[u8]) -> Vec<u8> {
    let mut enc = Vec::with_capacity(raw.len() + 1);
    enc.push(0);
    for &c in raw {
        if c == b'-' {
            enc.push(GAP_POS2);
        } else if let Some(idx) = res_index_aa(c) {
            enc.push(idx);
        } else {
            enc.push(GAP_POS2);
        }
    }
    enc
}

fn read_file_bytes(path: &str) -> Result<Vec<u8>, String> {
    let clean_path = path.strip_prefix("file://").unwrap_or(path);
    let file = File::open(clean_path)
        .map_err(|e| format!("Cannot open input file ({clean_path}): {e}"))?;
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .map_err(|e| format!("Failed reading input file ({clean_path}): {e}"))?;

    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut decoder = MultiGzDecoder::new(&raw[..]);
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .map_err(|e| format!("Failed decompressing gzip input ({clean_path}): {e}"))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn split_lines_cross_platform(data: &[u8]) -> Vec<&str> {
    let text = std::str::from_utf8(data).unwrap_or("");
    if text.contains('\n') {
        text.split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .collect()
    } else if text.contains('\r') {
        text.split('\r').collect()
    } else {
        vec![text]
    }
}

fn is_clustal_blankline(line: &str) -> bool {
    for b in line.bytes() {
        if !(b.is_ascii_digit()
            || b.is_ascii_whitespace()
            || b == b'*'
            || b == b':'
            || b == b'.')
        {
            return false;
        }
    }
    true
}

fn parse_fasta(lines: &[&str], chartab: &[u8; 256], max_len: usize) -> Result<Vec<(String, String, Vec<u8>)>, String> {
    let mut records = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for &line in lines {
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(name) = cur_name.take() {
                if cur_seq.is_empty() {
                    return Err(format!("Empty sequence found: {name}"));
                }
                if cur_seq.len() > max_len {
                    return Err(format!("Sequence too big: {name}"));
                }
                records.push((name, String::new(), std::mem::take(&mut cur_seq)));
            }
            let trimmed = rest.trim_start_matches(' ');
            let truncated = if trimmed.len() > MAXNAMES {
                &trimmed[..MAXNAMES]
            } else {
                trimmed
            };
            let first_word = truncated.split(' ').next().unwrap_or("");
            let cleaned = blank_to_underscore(first_word.trim_end());
            cur_name = Some(cleaned);
        } else if cur_name.is_some() {
            for (idx, b) in line.bytes().enumerate() {
                if b == b'>' && idx != 0 {
                    return Err("Multiple angle brackets inside sequence found: invalid format".to_string());
                }
                if b == b'\r' || b == b'\n' || b == 0 || b == b'>' {
                    break;
                }
                let mapped = chartab[b as usize];
                if mapped != 0 {
                    cur_seq.push(mapped);
                }
            }
        }
    }

    if let Some(name) = cur_name {
        if cur_seq.is_empty() {
            return Err(format!("Empty sequence found: {name}"));
        }
        if cur_seq.len() > max_len {
            return Err(format!("Sequence too big: {name}"));
        }
        records.push((name, String::new(), cur_seq));
    }

    Ok(records)
}

fn parse_pir(lines: &[&str], chartab: &[u8; 256], max_len: usize) -> Result<Vec<(String, String, Vec<u8>)>, String> {
    let mut records = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if line.starts_with('>') && line.len() >= 4 && line.as_bytes()[3] == b';' {
            let name_raw = line[4..].trim();
            let name_trunc = &name_raw[..name_raw.len().min(MAXNAMES)];
            let name = blank_to_underscore(name_trunc.split_whitespace().next().unwrap_or(""));
            i += 1;
            let title = if i < lines.len() {
                let t = lines[i].trim().to_string();
                i += 1;
                t
            } else {
                String::new()
            };
            let mut seq = Vec::new();
            while i < lines.len() && !lines[i].starts_with('>') {
                let mut done = false;
                for b in lines[i].bytes() {
                    if b == b'*' {
                        done = true;
                        break;
                    }
                    let m = chartab[b as usize];
                    if m != 0 {
                        seq.push(m);
                    }
                }
                i += 1;
                if done {
                    break;
                }
            }
            if seq.is_empty() {
                return Err(format!("Empty sequence found: {name}"));
            }
            if seq.len() > max_len {
                return Err(format!("Sequence too big: {name}"));
            }
            records.push((name, title, seq));
        } else {
            i += 1;
        }
    }
    Ok(records)
}

fn parse_clustal(lines: &[&str], chartab: &[u8; 256], max_len: usize) -> Result<Vec<(String, String, Vec<u8>)>, String> {
    let mut order: Vec<String> = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut idx = 0usize;

    // Skip title line
    while idx < lines.len() && is_clustal_blankline(lines[idx]) {
        idx += 1;
    }
    if idx < lines.len() {
        idx += 1; // header line
    }

    let mut block_row = 0usize;
    let mut in_block = false;
    while idx < lines.len() {
        let line = lines[idx];
        idx += 1;
        if is_clustal_blankline(line) || line.starts_with('!') {
            if in_block {
                in_block = false;
                block_row = 0;
            }
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(sname_raw) = parts.next() else {
            continue;
        };
        let Some(tseq) = parts.next() else {
            continue;
        };
        let sname_trunc = &sname_raw[..sname_raw.len().min(MAXNAMES)];
        let name = blank_to_underscore(sname_trunc);
        if !in_block {
            in_block = true;
            block_row = 0;
        }
        if block_row == order.len() {
            order.push(name);
            seqs.push(Vec::new());
        }
        for b in tseq.bytes() {
            let m = chartab[b as usize];
            if m != 0 {
                seqs[block_row].push(m);
            }
        }
        block_row += 1;
    }

    let mut records = Vec::with_capacity(order.len());
    for (name, seq) in order.into_iter().zip(seqs.into_iter()) {
        if seq.is_empty() {
            return Err(format!("Empty sequence found: {name}"));
        }
        if seq.len() > max_len {
            return Err(format!("Sequence too big: {name}"));
        }
        records.push((name, String::new(), seq));
    }
    Ok(records)
}

fn parse_gde(lines: &[&str], chartab: &[u8; 256], max_len: usize) -> Result<Vec<(String, String, Vec<u8>)>, String> {
    let mut records = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for &line in lines {
        if line.starts_with('#') || line.starts_with('%') {
            if let Some(name) = cur_name.take() {
                if cur_seq.is_empty() {
                    return Err(format!("Empty sequence found: {name}"));
                }
                if cur_seq.len() > max_len {
                    return Err(format!("Sequence too big: {name}"));
                }
                records.push((name, String::new(), std::mem::take(&mut cur_seq)));
            }
            let rest = line[1..].trim();
            let trunc = &rest[..rest.len().min(MAXNAMES)];
            cur_name = Some(blank_to_underscore(trunc.split_whitespace().next().unwrap_or("")));
        } else if line.starts_with('"') {
            if let Some(name) = cur_name.take() {
                if !cur_seq.is_empty() {
                    records.push((name, String::new(), std::mem::take(&mut cur_seq)));
                }
            }
        } else if cur_name.is_some() {
            for b in line.bytes() {
                let m = chartab[b as usize];
                if m != 0 {
                    cur_seq.push(m);
                }
            }
        }
    }
    if let Some(name) = cur_name {
        if cur_seq.is_empty() {
            return Err(format!("Empty sequence found: {name}"));
        }
        if cur_seq.len() > max_len {
            return Err(format!("Sequence too big: {name}"));
        }
        records.push((name, String::new(), cur_seq));
    }
    Ok(records)
}

pub fn read_sequences(path: &str, params: &mut UserParams) -> Result<AlignmentData, String> {
    let raw_bytes = read_file_bytes(path)?;
    if raw_bytes.is_empty() {
        return Err(format!("No sequences in file ({path})"));
    }
    let lines = split_lines_cross_platform(&raw_bytes);
    let chartab = build_chartab();

    let first_non_empty = lines
        .iter()
        .copied()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| format!("No sequences in file ({path})"))?;

    let records = if first_non_empty.starts_with("CLUSTAL")
        || first_non_empty.starts_with("clustal")
        || first_non_empty.starts_with("MUSCLE")
    {
        parse_clustal(&lines, &chartab, params.max_allowed_seq_len)?
    } else if first_non_empty.starts_with('>') {
        if first_non_empty.len() >= 4
            && first_non_empty.as_bytes()[3] == b';'
            && matches!(
                &first_non_empty[1..3],
                "P1" | "F1" | "DL" | "DC" | "RL" | "RC" | "N1" | "N3"
            )
        {
            parse_pir(&lines, &chartab, params.max_allowed_seq_len)?
        } else {
            parse_fasta(&lines, &chartab, params.max_allowed_seq_len)?
        }
    } else if first_non_empty.starts_with('#') || first_non_empty.starts_with('%') {
        parse_gde(&lines, &chartab, params.max_allowed_seq_len)?
    } else {
        return Err(format!(
            "Unrecognized sequence file format in ({path}): expected FASTA, CLUSTAL, PIR, or GDE"
        ));
    };

    if records.is_empty() {
        return Err(format!("No sequences in file ({path})"));
    }

    // Duplicate name check (exact ClustalW 2.1 behavior: fail if any duplicate names)
    let mut seen = HashSet::with_capacity(records.len());
    for (name, _, _) in &records {
        if !seen.insert(name.as_str()) {
            return Err(format!(
                "Multiple sequences found with same name (found {name} at least twice)!"
            ));
        }
    }

    // Auto-detect DNA vs Protein exactly like ClustalW 2.1 FileReader::readSeqs:
    // ClustalW 2.1 checks `if (i == 1)` (the 2nd sequence, 0-indexed) when >=2 sequences.
    if !params.explicit_dna_flag {
        if records.len() >= 2 {
            params.dna_flag = check_dna_flag(&records[1].2);
        } else {
            params.dna_flag = false;
        }
    }

    let n = records.len();
    let mut seqs = Vec::with_capacity(n);
    let mut output_index = Vec::with_capacity(n);
    for (idx, (name, title, raw)) in records.into_iter().enumerate() {
        let encoded = encode_raw(&raw);
        seqs.push(SeqRecord {
            name,
            title,
            encoded,
            raw_chars: raw,
            unique_id: idx + 1,
        });
        output_index.push(idx + 1);
    }

    let mut aln = AlignmentData {
        seqs,
        seq_weights: vec![0; n + 1],
        output_index,
        max_names: 0,
        max_aln_len: 0,
    };
    aln.calculate_max_lengths();
    Ok(aln)
}

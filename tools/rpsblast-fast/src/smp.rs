//! Parsers for NCBI ASN.1 text `PssmWithParameters` (.smp) and ASCII PSSM (.pssm) files.

use std::fs;
use std::path::Path;

use crate::alphabet::{ascii_to_ncbistdaa, AA_SIZE, STD_AA, STD_AA_PROBS};
use crate::matrix::{blosum62_table, matrix_karlin_params};

#[derive(Clone, Debug)]
pub struct ParsedPssm {
    pub id: String,
    pub title: String,
    pub seq_stdaa: Vec<u8>,
    pub scores: Option<Vec<i32>>,      // [len * 28]
    pub freq_ratios: Option<Vec<f64>>, // [len * 28]
    pub scaling_factor: Option<f64>,
    pub kappa: Option<f64>,
    pub matrix_name: Option<String>,
    pub gap_open: Option<i32>,
    pub gap_extend: Option<i32>,
}

pub fn parse_pssm_file(path: &Path) -> Result<ParsedPssm, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let trimmed = text.trim_start();
    if trimmed.starts_with("PssmWithParameters") || trimmed.starts_with("Pssm") {
        parse_smp_asn1(&text, path)
    } else if trimmed.starts_with("Last position-specific scoring matrix")
        || text.contains("Standard ungapped")
    {
        parse_ascii_pssm(&text, path)
    } else {
        Err(format!(
            "unrecognized PSSM format in {} (expected ASN.1 PssmWithParameters .smp or ASCII PSSM)",
            path.display()
        ))
    }
}

fn parse_smp_asn1(text: &str, path: &Path) -> Result<ParsedPssm, String> {
    let num_rows = extract_int_field(text, "numRows").unwrap_or(28) as usize;
    let num_cols = extract_int_field(text, "numColumns")
        .ok_or_else(|| format!("missing numColumns in {}", path.display()))? as usize;
    let by_row = extract_bool_field(text, "byRow").unwrap_or(false);

    let mut id = extract_seq_id(text).unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Profile")
            .to_string()
    });
    if id.is_empty() {
        id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Profile")
            .to_string();
    }
    let title = extract_quoted_field(text, "title").unwrap_or_else(|| id.clone());
    let mut seq_stdaa = extract_seq_data(text, num_cols);
    if seq_stdaa.len() != num_cols {
        seq_stdaa.resize(num_cols, 21);
    }

    let matrix_name = extract_quoted_field(text, "matrixName");
    let gap_open = extract_int_field(text, "gapOpen");
    let gap_extend = extract_int_field(text, "gapExtend");
    let scaling_factor = extract_int_field(text, "scalingFactor").map(|v| v as f64);

    let kappa = extract_asn_real(text, "kappa");

    let scores = extract_int_list(text, "scores").map(|vals| {
        reorder_matrix_i32(&vals, num_rows, num_cols, by_row)
    });

    let freq_ratios = extract_real_list(text, "freqRatios").map(|vals| {
        reorder_matrix_f64(&vals, num_rows, num_cols, by_row)
    });

    Ok(ParsedPssm {
        id,
        title,
        seq_stdaa,
        scores,
        freq_ratios,
        scaling_factor,
        kappa,
        matrix_name,
        gap_open,
        gap_extend,
    })
}

fn reorder_matrix_i32(vals: &[i32], num_rows: usize, num_cols: usize, by_row: bool) -> Vec<i32> {
    let mut out = vec![-1i32; num_cols * AA_SIZE];
    for c in 0..num_cols {
        out[c * AA_SIZE] = -32768;
    }
    if by_row {
        for r in 0..num_rows.min(AA_SIZE) {
            for c in 0..num_cols {
                let idx = r * num_cols + c;
                if idx < vals.len() {
                    out[c * AA_SIZE + r] = vals[idx];
                }
            }
        }
    } else {
        for c in 0..num_cols {
            for r in 0..num_rows.min(AA_SIZE) {
                let idx = c * num_rows + r;
                if idx < vals.len() {
                    out[c * AA_SIZE + r] = vals[idx];
                }
            }
        }
    }
    out
}

fn reorder_matrix_f64(vals: &[f64], num_rows: usize, num_cols: usize, by_row: bool) -> Vec<f64> {
    let mut out = vec![0.0f64; num_cols * AA_SIZE];
    if by_row {
        for r in 0..num_rows.min(AA_SIZE) {
            for c in 0..num_cols {
                let idx = r * num_cols + c;
                if idx < vals.len() {
                    out[c * AA_SIZE + r] = vals[idx];
                }
            }
        }
    } else {
        for c in 0..num_cols {
            for r in 0..num_rows.min(AA_SIZE) {
                let idx = c * num_rows + r;
                if idx < vals.len() {
                    out[c * AA_SIZE + r] = vals[idx];
                }
            }
        }
    }
    out
}

fn find_word(text: &str, key: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let klen = key.len();
    let mut start = 0usize;
    while let Some(pos) = text[start..].find(key) {
        let abs = start + pos;
        let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric() && bytes[abs - 1] != b'-' && bytes[abs - 1] != b'_';
        let after = abs + klen;
        let after_ok = after >= bytes.len() || !bytes[after].is_ascii_alphanumeric() && bytes[after] != b'-' && bytes[after] != b'_';
        if before_ok && after_ok {
            return Some(after);
        }
        start = abs + 1;
    }
    None
}

fn extract_int_field(text: &str, key: &str) -> Option<i32> {
    let after = find_word(text, key)?;
    let rest = text[after..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '-'))
        .unwrap_or(rest.len());
    rest[..end].parse::<i32>().ok()
}

fn extract_bool_field(text: &str, key: &str) -> Option<bool> {
    let after = find_word(text, key)?;
    let rest = text[after..].trim_start();
    if rest.starts_with("TRUE") {
        Some(true)
    } else if rest.starts_with("FALSE") {
        Some(false)
    } else {
        None
    }
}

fn extract_quoted_field(text: &str, key: &str) -> Option<String> {
    let after = find_word(text, key)?;
    let rest = text[after..].trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if chars.peek() == Some(&'"') {
                chars.next();
                out.push('"');
            } else {
                break;
            }
        } else if c == '\r' || c == '\n' {
            // ASN.1 VisibleString line wraps are not part of string content
            continue;
        } else {
            out.push(c);
        }
    }
    Some(out)
}

fn extract_seq_id(text: &str) -> Option<String> {
    let id_pos = find_word(text, "id")?;
    let sub = &text[id_pos..text.len().min(id_pos + 600)];
    if let Some(s) = extract_quoted_field(sub, "str") {
        return Some(s);
    }
    if let Some(acc) = extract_quoted_field(sub, "accession") {
        return Some(acc);
    }
    if let Some(n) = extract_int_field(sub, "gi") {
        return Some(format!("gi|{n}"));
    }
    if let Some(n) = extract_int_field(sub, "id") {
        return Some(n.to_string());
    }
    None
}

fn extract_seq_data(text: &str, expected_len: usize) -> Vec<u8> {
    if let Some(after) = find_word(text, "ncbistdaa") {
        let rest = &text[after..];
        if let Some(q1) = rest.find('\'') {
            let after_q1 = &rest[q1 + 1..];
            if let Some(q2) = after_q1.find('\'') {
                let hex = &after_q1[..q2];
                let mut out = Vec::with_capacity(expected_len);
                let mut hi: Option<u8> = None;
                for b in hex.bytes() {
                    let nib = match b {
                        b'0'..=b'9' => Some(b - b'0'),
                        b'a'..=b'f' => Some(b - b'a' + 10),
                        b'A'..=b'F' => Some(b - b'A' + 10),
                        _ => None,
                    };
                    if let Some(n) = nib {
                        if let Some(h) = hi.take() {
                            out.push((h << 4) | n);
                        } else {
                            hi = Some(n);
                        }
                    }
                }
                return out;
            }
        }
    }
    if let Some(s) = extract_quoted_field(text, "ncbieaa") {
        return s
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .map(ascii_to_ncbistdaa)
            .collect();
    }
    vec![21u8; expected_len]
}

fn extract_asn_real(text: &str, key: &str) -> Option<f64> {
    let after = find_word(text, key)?;
    let rest = text[after..].trim_start();
    if let Some(brace) = rest.strip_prefix('{') {
        let end = brace.find('}')?;
        let parts: Vec<f64> = brace[..end]
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect();
        if parts.len() == 3 {
            return Some(parts[0] * parts[1].powf(parts[2]));
        }
    }
    None
}

fn extract_brace_block<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let after = find_word(text, key)?;
    let rest = text[after..].trim_start();
    let rest = rest.strip_prefix('{')?;
    let mut depth = 1i32;
    for (i, b) in rest.bytes().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[..i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_int_list(text: &str, key: &str) -> Option<Vec<i32>> {
    let block = extract_brace_block(text, key)?;
    let mut vals = Vec::new();
    let mut num = 0i32;
    let mut neg = false;
    let mut in_num = false;
    for b in block.bytes() {
        match b {
            b'-' if !in_num => {
                neg = true;
                in_num = true;
                num = 0;
            }
            b'0'..=b'9' => {
                if !in_num {
                    in_num = true;
                    neg = false;
                    num = 0;
                }
                num = num.saturating_mul(10).saturating_add((b - b'0') as i32);
            }
            _ => {
                if in_num {
                    vals.push(if neg { -num } else { num });
                    in_num = false;
                    neg = false;
                }
            }
        }
    }
    if in_num {
        vals.push(if neg { -num } else { num });
    }
    if vals.is_empty() {
        None
    } else {
        Some(vals)
    }
}

fn extract_real_list(text: &str, key: &str) -> Option<Vec<f64>> {
    let block = extract_brace_block(text, key)?;
    let mut vals = Vec::new();
    let mut pos = 0usize;
    let b = block.as_bytes();
    while pos < b.len() {
        if b[pos] == b'{' {
            if let Some(end) = block[pos + 1..].find('}') {
                let inner = &block[pos + 1..pos + 1 + end];
                let parts: Vec<f64> = inner
                    .split(',')
                    .filter_map(|p| p.trim().parse::<f64>().ok())
                    .collect();
                if parts.len() == 3 {
                    vals.push(parts[0] * parts[1].powf(parts[2]));
                } else {
                    vals.push(0.0);
                }
                pos += end + 2;
                continue;
            }
        }
        pos += 1;
    }
    if vals.is_empty() {
        None
    } else {
        Some(vals)
    }
}

/// Parse PSI-BLAST ASCII PSSM (`-out_ascii_pssm`) into a `ParsedPssm`.
fn parse_ascii_pssm(text: &str, path: &Path) -> Result<ParsedPssm, String> {
    let mut col_order: Vec<u8> = Vec::new();
    let mut seq_stdaa: Vec<u8> = Vec::new();
    let mut scores_flat: Vec<i32> = Vec::new();
    let mut kappa: Option<f64> = None;

    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("PSI Gapped") {
            let toks: Vec<&str> = t.split_whitespace().collect();
            if toks.len() >= 4 {
                kappa = toks[3].parse::<f64>().ok();
            }
            continue;
        }
        if col_order.is_empty() && t.starts_with("A ") && t.contains("R ") && t.contains("N ") {
            let toks: Vec<&str> = t.split_whitespace().collect();
            if toks.len() >= 20 {
                for tok in &toks[..20] {
                    if let Some(ch) = tok.bytes().next() {
                        col_order.push(ascii_to_ncbistdaa(ch));
                    }
                }
            }
            continue;
        }
        if !col_order.is_empty() {
            let toks: Vec<&str> = t.split_whitespace().collect();
            if toks.len() >= 22 && toks[0].parse::<usize>().is_ok() && toks[1].len() == 1 {
                let res_aa = ascii_to_ncbistdaa(toks[1].as_bytes()[0]);
                seq_stdaa.push(res_aa);
                let mut row = [-1i32; AA_SIZE];
                row[0] = -32768;
                row[25] = -4; // '*'
                for (i, &aa_idx) in col_order.iter().enumerate() {
                    if let Ok(sc) = toks[2 + i].parse::<i32>() {
                        row[aa_idx as usize] = sc;
                    }
                }
                // Ambiguity codes B (D/N), Z (E/Q), X (weighted avg), U (C), O (K), J (I/L)
                row[2] = (row[4] + row[13]) / 2;
                row[23] = (row[5] + row[15]) / 2;
                row[24] = row[3];
                row[26] = row[10];
                row[27] = (row[9] + row[11]) / 2;
                let mut x_avg = 0.0;
                for &a in &STD_AA {
                    x_avg += STD_AA_PROBS[a as usize] * (row[a as usize] as f64);
                }
                row[21] = x_avg.round() as i32;
                scores_flat.extend_from_slice(&row);
            }
        }
    }

    if seq_stdaa.is_empty() {
        return Err(format!("no PSSM rows parsed from {}", path.display()));
    }
    let id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Profile")
        .to_string();

    Ok(ParsedPssm {
        id: id.clone(),
        title: id,
        seq_stdaa,
        scores: Some(scores_flat),
        freq_ratios: None,
        scaling_factor: Some(1.0),
        kappa,
        matrix_name: Some("BLOSUM62".to_string()),
        gap_open: Some(11),
        gap_extend: Some(1),
    })
}

/// Convert `freq_ratios` (when `finalData.scores` is absent) into integer PSSM scores using `scale`.
pub fn scores_from_freq_ratios(
    seq_stdaa: &[u8],
    freq_ratios: &[f64],
    matrix_name: &str,
    gap_open: i32,
    gap_extend: i32,
    scale: f64,
) -> Vec<i32> {
    let params = matrix_karlin_params(matrix_name, gap_open, gap_extend);
    let b62 = blosum62_table();
    let len = seq_stdaa.len();
    let mut out = vec![-1i32; len * AA_SIZE];

    for (c, &aa) in seq_stdaa.iter().enumerate().take(len) {
        let base = c * AA_SIZE;
        out[base] = -32768;
        let cons = (aa as usize).min(AA_SIZE - 1);
        for a in 1..AA_SIZE {
            let fr = freq_ratios[base + a];
            if fr > 0.0 {
                out[base + a] = (scale * fr.ln() / params.lambda_ungap).round() as i32;
            } else {
                out[base + a] = ((b62[cons][a] as f64) * scale).round() as i32;
            }
        }
    }
    out
}

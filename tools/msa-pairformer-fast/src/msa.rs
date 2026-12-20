use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub const PAD_TOK: i32 = 26;
pub const MASK_TOK: i32 = 27;
pub const DIM_LOGITS: usize = 26;

/// Exact MSA_Pairformer aa2tok_d mapping.
#[inline]
pub fn aa_to_tok(c: u8) -> Option<i32> {
    match c {
        b'A' => Some(0),
        b'R' => Some(1),
        b'N' => Some(2),
        b'D' => Some(3),
        b'C' => Some(4),
        b'E' => Some(5),
        b'Q' => Some(6),
        b'G' => Some(7),
        b'H' => Some(8),
        b'I' => Some(9),
        b'L' => Some(10),
        b'K' => Some(11),
        b'M' => Some(12),
        b'F' => Some(13),
        b'P' => Some(14),
        b'S' => Some(15),
        b'T' => Some(16),
        b'W' => Some(17),
        b'Y' => Some(18),
        b'V' => Some(19),
        b'X' => Some(20),
        b'B' => Some(21),
        b'Z' => Some(22),
        b'U' => Some(23),
        b'O' => Some(24),
        b'-' => Some(25),
        _ => None,
    }
}

/// Parse A2M/A3M/FASTA MSA file (upper-casing, stripping lowercase insertions/`.`/`*`, capping at max_seqs).
pub fn parse_msa_tokens(path: &Path, max_seqs: usize) -> Result<(usize, usize, Vec<i32>, String)> {
    let f = File::open(path).with_context(|| format!("open msa {}", path.display()))?;
    let r = BufReader::new(f);
    let mut seqs: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_rec = false;
    for line in r.lines() {
        let line = line?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('>') {
            if in_rec {
                seqs.push(std::mem::take(&mut cur));
                if max_seqs > 0 && seqs.len() >= max_seqs {
                    in_rec = false;
                    break;
                }
            }
            in_rec = true;
        } else if in_rec {
            for b in t.bytes() {
                if b.is_ascii_lowercase() || b == b'.' || b == b'*' {
                    continue;
                }
                cur.push(b.to_ascii_uppercase() as char);
            }
        }
    }
    if in_rec && !cur.is_empty() && (max_seqs == 0 || seqs.len() < max_seqs) {
        seqs.push(cur);
    }
    if seqs.is_empty() {
        bail!("no sequences parsed from {}", path.display());
    }
    let l = seqs[0].len();
    let s = seqs.len();
    let query = seqs[0].clone();
    let mut toks = Vec::with_capacity(s * l);
    for (si, seq) in seqs.iter().enumerate() {
        if seq.len() != l {
            bail!(
                "MSA length mismatch at seq {si}: got {}, expected {l}",
                seq.len()
            );
        }
        for b in seq.bytes() {
            toks.push(aa_to_tok(b).unwrap_or(20));
        }
    }
    Ok((s, l, toks, query))
}

#[derive(Debug, Clone)]
pub struct MutPair {
    pub wt_aa: char,
    pub mt_aa: char,
    pub wt_idx: usize,
    pub mt_idx: usize,
}

#[derive(Debug, Clone)]
pub struct MutSpec {
    pub variant_ids: Vec<String>,
    /// For each variant, list of (pos_0based, wt_aa, mt_aa)
    pub variant_muts: Vec<Vec<(usize, char, char)>>,
    /// Unique sorted positions -> unique (wt, mt) pairs
    pub positions: Vec<(usize, Vec<MutPair>)>,
    pub output_col_name: String,
}

#[derive(Debug, Deserialize)]
struct MutJsonFile {
    positions: Vec<MutJsonPos>,
}
#[derive(Debug, Deserialize)]
struct MutJsonPos {
    pos: usize,
    pairs: Vec<MutJsonPair>,
}
#[derive(Debug, Deserialize)]
struct MutJsonPair {
    wt_aa: String,
    mt_aa: String,
    wt_idx: usize,
    mt_idx: usize,
}

/// Load a `*_mut_positions.json` fixture (e.g. ccdb_mut_positions.json, casp3_mut_positions.json).
pub fn load_mut_positions_json(path: &Path) -> Result<MutSpec> {
    let data = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let parsed: MutJsonFile = serde_json::from_str(&data).context("parse mut positions json")?;
    let mut positions = Vec::with_capacity(parsed.positions.len());
    let mut variant_ids = Vec::new();
    let mut variant_muts = Vec::new();
    for p in parsed.positions {
        let mut pairs = Vec::with_capacity(p.pairs.len());
        for pr in p.pairs {
            let wt = pr.wt_aa.chars().next().unwrap_or('X').to_ascii_uppercase();
            let mt = pr.mt_aa.chars().next().unwrap_or('X').to_ascii_uppercase();
            let vid = format!("{wt}{}{mt}", p.pos + 1);
            variant_ids.push(vid);
            variant_muts.push(vec![(p.pos, wt, mt)]);
            pairs.push(MutPair {
                wt_aa: wt,
                mt_aa: mt,
                wt_idx: pr.wt_idx,
                mt_idx: pr.mt_idx,
            });
        }
        positions.push((p.pos, pairs));
    }
    positions.sort_by_key(|(pos, _)| *pos);
    Ok(MutSpec {
        variant_ids,
        variant_muts,
        positions,
        output_col_name: "variant_id".to_string(),
    })
}

/// Parse a simple CSV line respecting double-quoted fields.
fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_q && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_q = !in_q;
                }
            }
            ',' if !in_q => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn parse_mutation_str(raw: &str) -> Vec<(usize, char, char)> {
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c == ':' || c == ';' || c == ',' || c == '/' || c.is_whitespace()) {
        let s = tok.trim();
        if s.len() < 3 {
            continue;
        }
        let bytes = s.as_bytes();
        let wt = (bytes[0] as char).to_ascii_uppercase();
        let mt = (bytes[bytes.len() - 1] as char).to_ascii_uppercase();
        if !wt.is_ascii_alphabetic() || !mt.is_ascii_alphabetic() {
            continue;
        }
        if let Ok(pos1) = s[1..s.len() - 1].parse::<usize>() {
            if pos1 >= 1 {
                out.push((pos1 - 1, wt, mt));
            }
        }
    }
    out
}

/// Load a DMS CSV (`variant_id` / `mutant` columns).
pub fn load_mut_csv(
    path: &Path,
    variant_col: Option<&str>,
    mutant_col: Option<&str>,
    seq_len: usize,
) -> Result<MutSpec> {
    let f = File::open(path).with_context(|| format!("open csv {}", path.display()))?;
    let mut lines = BufReader::new(f).lines();
    let header_line = lines.next().context("empty csv")??;
    let headers = split_csv_line(header_line.trim_end_matches(&['\r', '\n'][..]));
    let lower: HashMap<String, usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| (h.trim().to_ascii_lowercase(), i))
        .collect();

    let pick = |pref: Option<&str>, fallbacks: &[&str]| -> Option<usize> {
        if let Some(p) = pref {
            if let Some(&idx) = lower.get(&p.to_ascii_lowercase()) {
                return Some(idx);
            }
        }
        for fb in fallbacks {
            if let Some(&idx) = lower.get(&fb.to_ascii_lowercase()) {
                return Some(idx);
            }
        }
        None
    };

    let m_idx = pick(mutant_col, &["mutant", "mutation", "variant_id"])
        .context("missing mutant column in csv")?;
    let v_idx = pick(variant_col, &["variant_id", "mutant", "mutation"]).unwrap_or(m_idx);
    let out_col_name = headers[v_idx].trim().to_string();

    let mut variant_ids = Vec::new();
    let mut variant_muts = Vec::new();
    let mut by_pos: BTreeMap<usize, BTreeSet<(char, char)>> = BTreeMap::new();

    for line in lines {
        let line = line?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            continue;
        }
        let fields = split_csv_line(trimmed);
        if fields.len() <= m_idx || fields.len() <= v_idx {
            continue;
        }
        let vid = fields[v_idx].trim().to_string();
        let muts = parse_mutation_str(fields[m_idx].trim());
        for &(pos, wt, mt) in &muts {
            if pos < seq_len {
                by_pos.entry(pos).or_default().insert((wt, mt));
            }
        }
        variant_ids.push(vid);
        variant_muts.push(muts);
    }

    let mut positions = Vec::with_capacity(by_pos.len());
    for (pos, set) in by_pos {
        let mut pairs = Vec::with_capacity(set.len());
        for (wt, mt) in set {
            if let (Some(wt_i), Some(mt_i)) = (aa_to_tok(wt as u8), aa_to_tok(mt as u8)) {
                let wi = wt_i as usize;
                let mi = mt_i as usize;
                if wi < DIM_LOGITS && mi < DIM_LOGITS {
                    pairs.push(MutPair {
                        wt_aa: wt,
                        mt_aa: mt,
                        wt_idx: wi,
                        mt_idx: mi,
                    });
                }
            }
        }
        positions.push((pos, pairs));
    }
    Ok(MutSpec {
        variant_ids,
        variant_muts,
        positions,
        output_col_name: out_col_name,
    })
}

pub fn log_softmax_26(logits: &[f32]) -> [f32; DIM_LOGITS] {
    let mut mx = f32::NEG_INFINITY;
    for &v in &logits[..DIM_LOGITS] {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f64;
    for &v in &logits[..DIM_LOGITS] {
        sum += ((v - mx) as f64).exp();
    }
    let lse = mx + (sum.ln() as f32);
    let mut out = [0.0f32; DIM_LOGITS];
    for i in 0..DIM_LOGITS {
        out[i] = logits[i] - lse;
    }
    out
}

pub fn write_scores_csv(path: &Path, spec: &MutSpec, token_lookup: &HashMap<String, f32>) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "{},msa_pairformer_score", spec.output_col_name)?;
    for (vid, muts) in spec.variant_ids.iter().zip(spec.variant_muts.iter()) {
        let mut total = 0.0f64;
        for &(pos, wt, mt) in muts {
            if wt == mt {
                continue;
            }
            let key = format!("{wt}{}{mt}", pos + 1);
            if let Some(&s) = token_lookup.get(&key) {
                total += s as f64;
            }
        }
        writeln!(w, "{vid},{total:.8}")?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aa_and_mutation_parsing() {
        assert_eq!(aa_to_tok(b'A'), Some(0));
        assert_eq!(aa_to_tok(b'V'), Some(19));
        assert_eq!(aa_to_tok(b'-'), Some(25));
        assert_eq!(parse_mutation_str("Q2A:M1L"), vec![(1, 'Q', 'A'), (0, 'M', 'L')]);
    }

    #[test]
    fn test_log_softmax_26() {
        let logits = [0.0f32; DIM_LOGITS];
        let lp = log_softmax_26(&logits);
        let expect = -(DIM_LOGITS as f32).ln();
        for v in lp {
            assert!((v - expect).abs() < 1e-6);
        }
    }
}

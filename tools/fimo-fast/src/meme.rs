//! Clean-room MEME v4/v5 motif file and background frequency file parser.

use crate::gzip::read_file_or_stdin;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alphabet {
    Dna,
    Protein,
}

impl Alphabet {
    #[inline]
    pub fn len(self) -> usize {
        match self {
            Alphabet::Dna => 4,
            Alphabet::Protein => 20,
        }
    }

    #[inline]
    pub fn letters(self) -> &'static [u8] {
        match self {
            Alphabet::Dna => b"ACGT",
            Alphabet::Protein => b"ACDEFGHIKLMNPQRSTVWY",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Alphabet::Dna => "nucleotide",
            Alphabet::Protein => "protein",
        }
    }

    /// Published NCBI non-redundant database (NRDB) 0-order background letter frequencies.
    pub fn nrdb_background(self) -> Vec<f64> {
        let raw: &[f64] = match self {
            Alphabet::Dna => &[0.274262, 0.225210, 0.225210, 0.274262],
            Alphabet::Protein => &[
                0.073164, // A
                0.018145, // C
                0.051688, // D
                0.062279, // E
                0.040243, // F
                0.069259, // G
                0.022405, // H
                0.056227, // I
                0.058435, // K
                0.091622, // L
                0.023044, // M
                0.046032, // N
                0.050624, // P
                0.040715, // Q
                0.051846, // R
                0.073729, // S
                0.059352, // T
                0.064299, // V
                0.013328, // W
                0.032650, // Y
            ],
        };
        normalize_bg(raw)
    }

    pub fn uniform_background(self) -> Vec<f64> {
        vec![1.0 / self.len() as f64; self.len()]
    }

    #[inline]
    pub fn encode_char(self, b: u8) -> u8 {
        let u = b.to_ascii_uppercase();
        match self {
            Alphabet::Dna => match u {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' | b'U' => 3,
                _ => 4,
            },
            Alphabet::Protein => match u {
                b'A' => 0,
                b'C' => 1,
                b'D' => 2,
                b'E' => 3,
                b'F' => 4,
                b'G' => 5,
                b'H' => 6,
                b'I' => 7,
                b'K' => 8,
                b'L' => 9,
                b'M' => 10,
                b'N' => 11,
                b'P' => 12,
                b'Q' => 13,
                b'R' => 14,
                b'S' => 15,
                b'T' => 16,
                b'V' => 17,
                b'W' => 18,
                b'Y' => 19,
                _ => 20,
            },
        }
    }
}

pub fn normalize_bg(raw: &[f64]) -> Vec<f64> {
    let sum: f64 = raw.iter().copied().sum();
    if sum <= 0.0 || !sum.is_finite() {
        vec![1.0 / raw.len() as f64; raw.len()]
    } else {
        raw.iter().map(|&x| (x / sum).max(1e-12)).collect()
    }
}

#[derive(Clone, Debug)]
pub struct Motif {
    pub id: String,
    pub alt_id: String,
    pub index_1based: usize,
    pub width: usize,
    pub nsites: f64,
    pub evalue: f64,
    /// Letter probability matrix: [width * alength], row-major.
    pub probs: Vec<f64>,
}

impl Motif {
    pub fn consensus(&self, alpha: Alphabet) -> String {
        let alen = alpha.len();
        let letters = alpha.letters();
        let mut s = String::with_capacity(self.width);
        for j in 0..self.width {
            let row = &self.probs[j * alen..(j + 1) * alen];
            let mut best_a = 0usize;
            let mut best_p = -1.0f64;
            for (a, &p) in row.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_a = a;
                }
            }
            s.push(letters[best_a] as char);
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct MemeFile {
    pub version: String,
    pub alphabet: Alphabet,
    pub both_strands: bool,
    pub motif_bg: Option<Vec<f64>>,
    pub motifs: Vec<Motif>,
}

pub fn parse_meme_file(path: &str) -> Result<MemeFile, String> {
    let bytes = read_file_or_stdin(path)?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("MEME motif file '{path}' is not valid UTF-8"))?;
    parse_meme_str(&text, path)
}

pub fn parse_meme_str(text: &str, label: &str) -> Result<MemeFile, String> {
    let mut version = String::new();
    let mut alphabet: Option<Alphabet> = None;
    let mut both_strands = false;
    let mut motif_bg: Option<Vec<f64>> = None;
    let mut motifs: Vec<Motif> = Vec::new();

    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut saw_meme_header = false;

    while i < lines.len() {
        let line = lines[i].trim();
        if line.is_empty() {
            i += 1;
            continue;
        }
        if line.starts_with("MEME version") {
            saw_meme_header = true;
            version = line["MEME version".len()..].trim().to_string();
            i += 1;
            continue;
        }
        if line.starts_with("ALPHABET") {
            let rest = line["ALPHABET".len()..].trim();
            let rest = rest.strip_prefix('=').unwrap_or(rest).trim();
            let upper = rest.to_ascii_uppercase();
            if upper.contains("DNA") || upper.contains("RNA") || upper == "ACGT" || upper == "ACGU"
            {
                alphabet = Some(Alphabet::Dna);
                both_strands = true;
            } else if upper.contains("PROTEIN")
                || upper.contains("AMINO")
                || upper == "ACDEFGHIKLMNPQRSTVWY"
                || upper.len() >= 20
            {
                alphabet = Some(Alphabet::Protein);
                both_strands = false;
            } else if upper.is_empty() {
                // MEME v5 multi-line ALPHABET block; scan until END ALPHABET
                let mut letters_seen = 0usize;
                i += 1;
                while i < lines.len() {
                    let al = lines[i].trim();
                    if al.starts_with("END ALPHABET") {
                        break;
                    }
                    if !al.is_empty() && !al.starts_with('#') {
                        let tok = al.split_whitespace().next().unwrap_or("");
                        if tok.len() == 1 && tok.as_bytes()[0].is_ascii_alphabetic() {
                            letters_seen += 1;
                        }
                    }
                    i += 1;
                }
                if letters_seen >= 20 {
                    alphabet = Some(Alphabet::Protein);
                    both_strands = false;
                } else if letters_seen == 4 {
                    alphabet = Some(Alphabet::Dna);
                    both_strands = true;
                }
            }
            i += 1;
            continue;
        }
        if line.starts_with("strands:") {
            let s = line["strands:".len()..].trim();
            both_strands = s.contains('+') && s.contains('-');
            i += 1;
            continue;
        }
        if line.starts_with("Background letter frequencies") {
            let alpha = alphabet.unwrap_or(Alphabet::Dna);
            let mut bg = vec![0.0f64; alpha.len()];
            let mut found = 0usize;
            i += 1;
            while i < lines.len() {
                let bl = lines[i].trim();
                if bl.is_empty()
                    || bl.starts_with("MOTIF")
                    || bl.starts_with("strands:")
                    || bl.starts_with("ALPHABET")
                {
                    break;
                }
                if bl.starts_with('#') {
                    i += 1;
                    continue;
                }
                let toks: Vec<&str> = bl.split_whitespace().collect();
                if toks.len() < 2 || toks.len() % 2 != 0 {
                    break;
                }
                let mut ok_pair = false;
                for pair in toks.chunks_exact(2) {
                    if pair[0].len() == 1 {
                        let idx = alpha.encode_char(pair[0].as_bytes()[0]) as usize;
                        if idx < alpha.len() {
                            if let Ok(val) = pair[1].parse::<f64>() {
                                bg[idx] = val;
                                found += 1;
                                ok_pair = true;
                            }
                        }
                    }
                }
                if !ok_pair {
                    break;
                }
                i += 1;
            }
            if found == alpha.len() {
                motif_bg = Some(normalize_bg(&bg));
            }
            continue;
        }
        if line.starts_with("MOTIF ") || line.starts_with("MOTIF\t") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() < 2 {
                return Err(format!("malformed MOTIF line in '{label}': '{line}'"));
            }
            let id = toks[1].to_string();
            let alt_id = if toks.len() >= 3 {
                toks[2].to_string()
            } else {
                String::new()
            };
            i += 1;

            // Scan forward for letter-probability matrix header
            let mut alength_opt: Option<usize> = None;
            let mut width_opt: Option<usize> = None;
            let mut nsites = 20.0f64;
            let mut evalue = 0.0f64;
            let mut found_lpm = false;

            while i < lines.len() {
                let l = lines[i].trim();
                if l.starts_with("MOTIF ") || l.starts_with("MOTIF\t") {
                    break;
                }
                if l.starts_with("letter-probability matrix:") {
                    found_lpm = true;
                    let rest = &l["letter-probability matrix:".len()..];
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    let mut k = 0usize;
                    while k < parts.len() {
                        let p = parts[k];
                        if let Some(val) = p.strip_prefix("alength=") {
                            let s = if !val.is_empty() {
                                val
                            } else if k + 1 < parts.len() {
                                k += 1;
                                parts[k]
                            } else {
                                ""
                            };
                            alength_opt = s.parse::<usize>().ok();
                        } else if let Some(val) = p.strip_prefix("w=") {
                            let s = if !val.is_empty() {
                                val
                            } else if k + 1 < parts.len() {
                                k += 1;
                                parts[k]
                            } else {
                                ""
                            };
                            width_opt = s.parse::<usize>().ok();
                        } else if let Some(val) = p.strip_prefix("nsites=") {
                            let s = if !val.is_empty() {
                                val
                            } else if k + 1 < parts.len() {
                                k += 1;
                                parts[k]
                            } else {
                                ""
                            };
                            if let Ok(v) = s.parse::<f64>() {
                                if v > 0.0 && v.is_finite() {
                                    nsites = v;
                                }
                            }
                        } else if let Some(val) = p.strip_prefix("E=") {
                            let s = if !val.is_empty() {
                                val
                            } else if k + 1 < parts.len() {
                                k += 1;
                                parts[k]
                            } else {
                                ""
                            };
                            if let Ok(v) = s.parse::<f64>() {
                                if v.is_finite() {
                                    evalue = v;
                                }
                            }
                        }
                        k += 1;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            if !found_lpm {
                return Err(format!(
                    "MOTIF '{id}' in '{label}' is missing 'letter-probability matrix:'"
                ));
            }

            let alpha = match (alphabet, alength_opt) {
                (Some(a), Some(al)) if a.len() == al => a,
                (Some(a), None) => a,
                (None, Some(4)) => {
                    alphabet = Some(Alphabet::Dna);
                    both_strands = true;
                    Alphabet::Dna
                }
                (None, Some(20)) => {
                    alphabet = Some(Alphabet::Protein);
                    both_strands = false;
                    Alphabet::Protein
                }
                (Some(a), Some(al)) => {
                    return Err(format!(
                        "MOTIF '{id}' alength={al} does not match alphabet length {} in '{label}'",
                        a.len()
                    ));
                }
                (_, Some(al)) => {
                    return Err(format!(
                        "unsupported alphabet length {al} in MOTIF '{id}' of '{label}'"
                    ));
                }
                (None, None) => Alphabet::Dna,
            };
            let alen = alpha.len();

            let mut probs = Vec::new();
            let mut rows = 0usize;
            while i < lines.len() {
                if let Some(w) = width_opt {
                    if rows >= w {
                        break;
                    }
                }
                let rl = lines[i].trim();
                if rl.is_empty() {
                    if rows > 0 {
                        break;
                    }
                    i += 1;
                    continue;
                }
                if rl.starts_with("MOTIF ")
                    || rl.starts_with("URL")
                    || rl.starts_with("log-odds")
                {
                    break;
                }
                let vals: Result<Vec<f64>, _> =
                    rl.split_whitespace().map(|s| s.parse::<f64>()).collect();
                match vals {
                    Ok(v) if v.len() == alen => {
                        for &x in &v {
                            if !x.is_finite() || x < 0.0 {
                                return Err(format!(
                                    "invalid probability {x} in MOTIF '{id}' row {}",
                                    rows + 1
                                ));
                            }
                        }
                        let row_sum: f64 = v.iter().copied().sum();
                        if row_sum > 0.0 {
                            for x in v {
                                probs.push(x / row_sum);
                            }
                        } else {
                            for _ in 0..alen {
                                probs.push(1.0 / alen as f64);
                            }
                        }
                        rows += 1;
                        i += 1;
                    }
                    Ok(v) => {
                        return Err(format!(
                            "MOTIF '{id}' row {} has {} columns, expected {alen}",
                            rows + 1,
                            v.len()
                        ));
                    }
                    Err(_) => {
                        if rows == 0 {
                            return Err(format!(
                                "invalid probability row in MOTIF '{id}': '{rl}'"
                            ));
                        }
                        break;
                    }
                }
            }
            if rows == 0 {
                return Err(format!("MOTIF '{id}' in '{label}' has zero probability rows"));
            }
            if let Some(w) = width_opt {
                if rows != w {
                    return Err(format!(
                        "MOTIF '{id}' in '{label}' declared w={w} but has {rows} rows"
                    ));
                }
            }

            let idx1 = motifs.len() + 1;
            motifs.push(Motif {
                id,
                alt_id,
                index_1based: idx1,
                width: rows,
                nsites,
                evalue,
                probs,
            });
            continue;
        }
        i += 1;
    }

    if !saw_meme_header && motifs.is_empty() {
        return Err(format!(
            "'{label}' is not a valid MEME motif file (missing 'MEME version' and MOTIF entries)"
        ));
    }
    if motifs.is_empty() {
        return Err(format!("no motifs found in '{label}'"));
    }

    let final_alpha = alphabet.unwrap_or(Alphabet::Dna);
    Ok(MemeFile {
        version,
        alphabet: final_alpha,
        both_strands: if final_alpha == Alphabet::Dna {
            both_strands
        } else {
            false
        },
        motif_bg,
        motifs,
    })
}

/// Parse a standalone MEME 0-order background file (`<letter> <freq>` lines, `#` comments).
pub fn parse_background_file(path: &str, alpha: Alphabet) -> Result<Vec<f64>, String> {
    let bytes = read_file_or_stdin(path)?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("background file '{path}' is not valid UTF-8"))?;
    let alen = alpha.len();
    let mut bg = vec![0.0f64; alen];
    let mut seen = vec![false; alen];
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.len() >= 2 && toks[0].len() == 1 {
            let idx = alpha.encode_char(toks[0].as_bytes()[0]) as usize;
            if idx < alen {
                let v: f64 = toks[1].parse().map_err(|_| {
                    format!("invalid background frequency '{}' in '{path}'", toks[1])
                })?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!(
                        "non-positive background frequency {v} in '{path}'"
                    ));
                }
                bg[idx] = v;
                seen[idx] = true;
            }
        }
    }
    if !seen.iter().all(|&x| x) {
        return Err(format!(
            "background file '{path}' does not specify all {} {} letter frequencies",
            alen,
            alpha.name()
        ));
    }
    Ok(normalize_bg(&bg))
}

//! Genetic code tables: anticodon (5'->3') -> amino acid isotype and mRNA codon.
//! Supports standard universal genetic code, organellar/mitochondrial variants,
//! selenocysteine (TCA -> SeC(p)/SeC(e)), and optional custom -g code files.

use crate::cli::DomainMode;
use std::collections::HashMap;
use std::fs;

#[derive(Debug, Clone)]
pub struct GeneticCode {
    /// Map from 3-letter DNA anticodon (5'->3', e.g., "CAT") to 3-letter isotype (e.g., "Met")
    anticodon_map: HashMap<[u8; 3], String>,
}

/// Convert 3-letter DNA anticodon (5'->3') to 3-letter DNA mRNA codon (5'->3', reverse complement).
pub fn anticodon_to_codon(ac: &str) -> String {
    let b = ac.as_bytes();
    if b.len() != 3 {
        return "???".to_string();
    }
    let mut out = [b'?'; 3];
    for i in 0..3 {
        out[2 - i] = match b[i].to_ascii_uppercase() {
            b'A' => b'T',
            b'T' | b'U' => b'A',
            b'C' => b'G',
            b'G' => b'C',
            _ => b'N',
        };
    }
    String::from_utf8_lossy(&out).to_string()
}

fn codon_to_aa_standard(codon: &[u8; 3]) -> &'static str {
    match codon {
        b"TTT" | b"TTC" => "Phe",
        b"TTA" | b"TTG" | b"CTT" | b"CTC" | b"CTA" | b"CTG" => "Leu",
        b"ATT" | b"ATC" | b"ATA" => "Ile",
        b"ATG" => "Met",
        b"GTT" | b"GTC" | b"GTA" | b"GTG" => "Val",
        b"TCT" | b"TCC" | b"TCA" | b"TCG" | b"AGT" | b"AGC" => "Ser",
        b"CCT" | b"CCC" | b"CCA" | b"CCG" => "Pro",
        b"ACT" | b"ACC" | b"ACA" | b"ACG" => "Thr",
        b"GCT" | b"GCC" | b"GCA" | b"GCG" => "Ala",
        b"TAT" | b"TAC" => "Tyr",
        b"TAA" | b"TAG" => "Sup",
        b"TGA" => "SeC",
        b"CAT" | b"CAC" => "His",
        b"CAA" | b"CAG" => "Gln",
        b"AAT" | b"AAC" => "Asn",
        b"AAA" | b"AAG" => "Lys",
        b"GAT" | b"GAC" => "Asp",
        b"GAA" | b"GAG" => "Glu",
        b"TGT" | b"TGC" => "Cys",
        b"TGG" => "Trp",
        b"CGT" | b"CGC" | b"CGA" | b"CGG" | b"AGA" | b"AGG" => "Arg",
        b"GGT" | b"GGC" | b"GGA" | b"GGG" => "Gly",
        _ => "Undet",
    }
}

impl GeneticCode {
    pub fn for_mode(mode: DomainMode, custom_file: Option<&str>) -> Result<Self, String> {
        let mut anticodon_map = HashMap::with_capacity(64);
        let bases = [b'A', b'C', b'G', b'T'];
        for &b0 in &bases {
            for &b1 in &bases {
                for &b2 in &bases {
                    let ac = [b0, b1, b2];
                    let codon = [comp_char(b2), comp_char(b1), comp_char(b0)];
                    let mut aa = codon_to_aa_standard(&codon).to_string();
                    if aa == "SeC" {
                        aa = match mode {
                            DomainMode::Bacterial => "SeC(p)".to_string(),
                            DomainMode::Eukaryotic | DomainMode::General => "SeC(e)".to_string(),
                            DomainMode::Archaeal => "SeC(p)".to_string(),
                            DomainMode::Organellar => "Trp".to_string(),
                        };
                    }
                    if mode == DomainMode::Organellar && &codon == b"ATA" {
                        aa = "Met".to_string();
                    }
                    anticodon_map.insert(ac, aa);
                }
            }
        }

        if let Some(path) = custom_file {
            let txt = fs::read_to_string(path)
                .map_err(|e| format!("failed to read genetic code file '{path}': {e}"))?;
            for line in txt.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 && parts[0].len() == 3 {
                    // Format: CODON AA (standard tRNAscan-SE gcode file)
                    let cb = parts[0].as_bytes();
                    let ac = [
                        comp_char(cb[2].to_ascii_uppercase()),
                        comp_char(cb[1].to_ascii_uppercase()),
                        comp_char(cb[0].to_ascii_uppercase()),
                    ];
                    anticodon_map.insert(ac, parts[1].to_string());
                }
            }
        }

        Ok(Self { anticodon_map })
    }

    pub fn isotype_for_anticodon(&self, ac: &str) -> String {
        let b = ac.as_bytes();
        if b.len() != 3 {
            return "Undet".to_string();
        }
        let key = [
            b[0].to_ascii_uppercase(),
            b[1].to_ascii_uppercase(),
            b[2].to_ascii_uppercase(),
        ];
        self.anticodon_map
            .get(&key)
            .cloned()
            .unwrap_or_else(|| "Undet".to_string())
    }
}

#[inline(always)]
fn comp_char(c: u8) -> u8 {
    match c {
        b'A' => b'T',
        b'T' | b'U' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'N',
    }
}

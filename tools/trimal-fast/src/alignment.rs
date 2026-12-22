#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqType {
    Dna,
    Rna,
    Aa,
    DnaDeg,
    RnaDeg,
}

impl SeqType {
    pub fn indet_byte(self) -> u8 {
        match self {
            SeqType::Aa => b'X',
            _ => b'N',
        }
    }

    pub fn is_protein(self) -> bool {
        matches!(self, SeqType::Aa)
    }

    pub fn nexus_datatype(self) -> &'static str {
        match self {
            SeqType::Aa => "PROTEIN",
            SeqType::Rna | SeqType::RnaDeg => "RNA",
            SeqType::Dna | SeqType::DnaDeg => "DNA",
        }
    }

    pub fn mega_datatype(self) -> &'static str {
        match self {
            SeqType::Aa => "protein",
            _ => "dna",
        }
    }

    pub fn pir_prefix(self) -> &'static str {
        match self {
            SeqType::Aa => "P1",
            SeqType::Rna | SeqType::RnaDeg => "RL",
            SeqType::Dna | SeqType::DnaDeg => "DL",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Clustal,
    Fasta,
    Mega,
    Nbrf,
    Nexus,
    Phylip,
    Phylip32,
    PhylipPaml,
}

#[derive(Debug, Clone)]
pub struct Alignment {
    pub filename: String,
    pub seq_names: Vec<String>,
    /// Raw FASTA header text after `>` (used by `-keepheader`).
    pub seq_headers: Vec<String>,
    /// Row-major aligned sequences (`n_seqs` rows of `n_cols` ASCII bytes).
    pub sequences: Vec<Vec<u8>>,
    pub n_cols: usize,
    pub input_format: Format,
    pub seq_type: SeqType,
    /// Original 0-based column index for each retained column.
    pub col_map: Vec<usize>,
    /// Original 0-based sequence index for each retained sequence.
    pub seq_map: Vec<usize>,
}

impl Alignment {
    pub fn n_seqs(&self) -> usize {
        self.sequences.len()
    }

    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    pub fn detect_seq_type(sequences: &[Vec<u8>]) -> SeqType {
        let mut g_dna = 0usize;
        let mut g_rna = 0usize;
        let mut ext_dna = 0usize;
        let mut ext_rna = 0usize;

        for seq in sequences {
            let mut checked = 0usize;
            let mut hit_dna = 0usize;
            let mut hit_rna = 0usize;
            let mut degen = 0usize;

            for &b in seq {
                if checked >= 100 {
                    break;
                }
                if b == b'-' || b == b'.' || b == b'?' {
                    continue;
                }
                checked += 1;
                match b {
                    b'A' | b'a' | b'C' | b'c' | b'G' | b'g' | b'N' | b'n' => {
                        hit_dna += 1;
                        hit_rna += 1;
                    }
                    b'T' | b't' => hit_dna += 1,
                    b'U' | b'u' => hit_rna += 1,
                    b'M' | b'm' | b'R' | b'r' | b'W' | b'w' | b'S' | b's' | b'Y' | b'y'
                    | b'K' | b'k' | b'V' | b'v' | b'H' | b'h' | b'D' | b'd' | b'B' | b'b' => {
                        degen += 1;
                    }
                    _ => {}
                }
            }

            if checked == 0 {
                continue;
            }
            let ratio_dna = (degen + hit_dna) as f32 / checked as f32;
            let ratio_rna = (degen + hit_rna) as f32 / checked as f32;

            if ratio_dna < 0.95 && ratio_rna < 0.95 {
                return SeqType::Aa;
            } else if hit_rna > hit_dna && degen == 0 {
                g_rna += 1;
            } else if hit_rna > hit_dna && degen != 0 {
                ext_rna += 1;
            } else if hit_rna < hit_dna && degen == 0 {
                g_dna += 1;
            } else if hit_rna < hit_dna && degen != 0 {
                ext_dna += 1;
            }
        }

        if ext_dna != 0 && ext_dna > ext_rna {
            SeqType::DnaDeg
        } else if ext_rna != 0 && ext_dna < ext_rna {
            SeqType::RnaDeg
        } else if g_rna > g_dna {
            SeqType::Rna
        } else {
            SeqType::Dna
        }
    }

    pub fn subset(&self, keep_seqs: &[bool], keep_cols: &[bool]) -> Alignment {
        let kept_col_indices: Vec<usize> = keep_cols
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| if k { Some(i) } else { None })
            .collect();
        let new_n_cols = kept_col_indices.len();

        let mut new_names = Vec::new();
        let mut new_headers = Vec::new();
        let mut new_seqs = Vec::new();
        let mut new_seq_map = Vec::new();

        for (i, &ks) in keep_seqs.iter().enumerate() {
            if !ks {
                continue;
            }
            new_names.push(self.seq_names[i].clone());
            new_headers.push(self.seq_headers[i].clone());
            let mut row = Vec::with_capacity(new_n_cols);
            let src = &self.sequences[i];
            for &c in &kept_col_indices {
                row.push(src[c]);
            }
            new_seqs.push(row);
            new_seq_map.push(self.seq_map[i]);
        }

        let new_col_map: Vec<usize> = kept_col_indices.iter().map(|&c| self.col_map[c]).collect();

        Alignment {
            filename: self.filename.clone(),
            seq_names: new_names,
            seq_headers: new_headers,
            sequences: new_seqs,
            n_cols: new_n_cols,
            input_format: self.input_format,
            seq_type: self.seq_type,
            col_map: new_col_map,
            seq_map: new_seq_map,
        }
    }
}

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::cli::SeqMode;
use crate::gzip::read_file_maybe_gz;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub header: String,
    pub raw_seq: Vec<u8>,
}

pub fn read_fasta(path: &Path, max_seqs: usize) -> Result<Vec<FastaRecord>, String> {
    let bytes = read_file_maybe_gz(path)?;
    let mut records: Vec<FastaRecord> = Vec::new();
    let mut cur_header: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for line in bytes.split(|&b| b == b'\n') {
        let line = match line.last() {
            Some(b'\r') => &line[..line.len() - 1],
            _ => line,
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(hdr) = cur_header.take() {
                records.push(FastaRecord {
                    header: hdr,
                    raw_seq: std::mem::take(&mut cur_seq),
                });
                if records.len() >= max_seqs {
                    return Err(format!(
                        "input exceeds maximum allowed sequence count ({max_seqs}); increase with -s"
                    ));
                }
            }
            let h = String::from_utf8_lossy(&line[1..]).trim_end().to_string();
            cur_header = Some(h);
        } else if cur_header.is_some() {
            for &ch in line {
                if ch.is_ascii_alphabetic() || ch == b'*' {
                    cur_seq.push(ch.to_ascii_uppercase());
                }
            }
        }
    }
    if let Some(hdr) = cur_header.take() {
        records.push(FastaRecord {
            header: hdr,
            raw_seq: cur_seq,
        });
    }
    if records.is_empty() {
        return Err(format!("no FASTA sequences found in '{}'", path.display()));
    }
    Ok(records)
}

#[inline]
fn base_idx(b: u8) -> Option<usize> {
    match b.to_ascii_uppercase() {
        b'T' | b'U' => Some(0),
        b'C' => Some(1),
        b'A' => Some(2),
        b'G' => Some(3),
        _ => None,
    }
}

pub fn translate_codon(c: &[u8]) -> u8 {
    // Standard NCBI genetic code table 1 (T=0, C=1, A=2, G=3)
    const TABLE: &[u8; 64] = b"FFLLSSSSYYXXCCXWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
    if c.len() < 3 {
        return b'X';
    }
    match (base_idx(c[0]), base_idx(c[1]), base_idx(c[2])) {
        (Some(a), Some(b), Some(d)) => TABLE[(a << 4) | (b << 2) | d],
        _ => b'X',
    }
}

#[inline]
fn is_stop_codon(c: &[u8]) -> bool {
    if c.len() < 3 {
        return false;
    }
    matches!(
        (
            c[0].to_ascii_uppercase(),
            c[1].to_ascii_uppercase(),
            c[2].to_ascii_uppercase()
        ),
        (b'T' | b'U', b'A', b'A') | (b'T' | b'U', b'A', b'G') | (b'T' | b'U', b'G', b'A')
    )
}

#[derive(Clone, Debug)]
pub struct PreparedSeq {
    pub header: String,
    pub align_seq: Vec<u8>,
    pub orig_dna: Option<Vec<u8>>,
    pub codon_offset: usize,
    pub orf_dna_slice: Option<Vec<u8>>,
}

/// Find (frame, start_nt, end_nt) of the longest ORF in forward frames 0..3.
fn find_longest_orf(dna: &[u8]) -> (usize, usize, usize) {
    let mut best_frame = 0usize;
    let mut best_start = 0usize;
    let mut best_end = 0usize;
    for frame in 0..3 {
        let mut p = frame;
        let mut cur_start = frame;
        while p + 3 <= dna.len() {
            if is_stop_codon(&dna[p..p + 3]) {
                let end = p + 3;
                if end - cur_start > best_end - best_start {
                    best_frame = frame;
                    best_start = cur_start;
                    best_end = end;
                }
                cur_start = end;
            }
            p += 3;
        }
        let end = p;
        if end > cur_start && end - cur_start > best_end - best_start {
            best_frame = frame;
            best_start = cur_start;
            best_end = end;
        }
    }
    (best_frame, best_start, best_end)
}

pub fn prepare_sequences(records: &[FastaRecord], mode: SeqMode) -> Vec<PreparedSeq> {
    records
        .iter()
        .map(|rec| match mode {
            SeqMode::Protein | SeqMode::Dna => PreparedSeq {
                header: rec.header.clone(),
                align_seq: rec.raw_seq.clone(),
                orig_dna: None,
                codon_offset: 0,
                orf_dna_slice: None,
            },
            SeqMode::TranslateFull => {
                let n_codons = rec.raw_seq.len() / 3;
                let mut aa = Vec::with_capacity(n_codons);
                for k in 0..n_codons {
                    aa.push(translate_codon(&rec.raw_seq[k * 3..k * 3 + 3]));
                }
                PreparedSeq {
                    header: rec.header.clone(),
                    align_seq: aa,
                    orig_dna: Some(rec.raw_seq[..n_codons * 3].to_vec()),
                    codon_offset: 0,
                    orf_dna_slice: None,
                }
            }
            SeqMode::TranslateLongestOrf => {
                let (_frame, st, en) = find_longest_orf(&rec.raw_seq);
                let slice = &rec.raw_seq[st..en];
                let n_codons = slice.len() / 3;
                let mut aa = Vec::with_capacity(n_codons);
                for k in 0..n_codons {
                    aa.push(translate_codon(&slice[k * 3..k * 3 + 3]));
                }
                PreparedSeq {
                    header: rec.header.clone(),
                    align_seq: aa,
                    orig_dna: Some(slice[..n_codons * 3].to_vec()),
                    codon_offset: 0,
                    orf_dna_slice: Some(slice[..n_codons * 3].to_vec()),
                }
            }
            SeqMode::TranslateOrfFrame => {
                let (frame, _st, _en) = find_longest_orf(&rec.raw_seq);
                let slice = if frame <= rec.raw_seq.len() {
                    &rec.raw_seq[frame..]
                } else {
                    &[]
                };
                let n_codons = slice.len() / 3;
                let mut aa = Vec::with_capacity(n_codons);
                for k in 0..n_codons {
                    aa.push(translate_codon(&slice[k * 3..k * 3 + 3]));
                }
                PreparedSeq {
                    header: rec.header.clone(),
                    align_seq: aa,
                    orig_dna: Some(slice[..n_codons * 3].to_vec()),
                    codon_offset: frame,
                    orf_dna_slice: None,
                }
            }
        })
        .collect()
}

/// Retranslate aligned AA rows back to DNA codons when -T/-L/-O is active without -P.
pub fn retranslate_alignment(
    prepared: &[PreparedSeq],
    aligned_aa: &[Vec<u8>],
) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(prepared.len());
    for (seq, row) in prepared.iter().zip(aligned_aa.iter()) {
        let dna = seq.orig_dna.as_deref().unwrap_or(&[]);
        let mut dna_row = Vec::with_capacity(row.len() * 3);
        let mut codon_idx = 0usize;
        for &ch in row {
            if ch == b'-' {
                dna_row.extend_from_slice(b"---");
            } else {
                let start = codon_idx * 3;
                codon_idx += 1;
                if start + 3 <= dna.len() {
                    let is_upper = ch.is_ascii_uppercase();
                    for k in 0..3 {
                        let b = dna[start + k];
                        dna_row.push(if is_upper {
                            b.to_ascii_uppercase()
                        } else {
                            b.to_ascii_lowercase()
                        });
                    }
                } else {
                    dna_row.extend_from_slice(b"nnn");
                }
            }
        }
        out.push(dna_row);
    }
    out
}

pub fn write_aligned_fasta(
    path: Option<&Path>,
    headers: &[String],
    rows: &[Vec<u8>],
    line_len: usize,
) -> Result<(), String> {
    let wrap = line_len.max(1);
    let write_to = |w: &mut dyn Write| -> std::io::Result<()> {
        for (hdr, row) in headers.iter().zip(rows.iter()) {
            writeln!(w, ">{hdr}")?;
            if row.is_empty() {
                writeln!(w)?;
                continue;
            }
            for chunk in row.chunks(wrap) {
                w.write_all(chunk)?;
                w.write_all(b"\n")?;
            }
        }
        w.flush()
    };

    if let Some(p) = path {
        let f = File::create(p).map_err(|e| format!("cannot create '{}': {e}", p.display()))?;
        let mut bw = BufWriter::new(f);
        write_to(&mut bw).map_err(|e| format!("write error on '{}': {e}", p.display()))
    } else {
        let stdout = std::io::stdout();
        let mut bw = BufWriter::new(stdout.lock());
        write_to(&mut bw).map_err(|e| format!("stdout write error: {e}"))
    }
}

pub fn write_block_stdout(
    headers: &[String],
    rows: &[Vec<u8>],
    block_width: usize,
    seq_mode: SeqMode,
    output_aa_only: bool,
) -> Result<(), String> {
    let stdout = std::io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    let in_desc = match seq_mode {
        SeqMode::Protein => "Input sequences in aminoacids",
        SeqMode::Dna
        | SeqMode::TranslateFull
        | SeqMode::TranslateLongestOrf
        | SeqMode::TranslateOrfFrame => "Input sequences in DNA",
    };
    let out_desc = match seq_mode {
        SeqMode::Protein => "Alignment output in aminoacids",
        SeqMode::Dna => "Alignment output in DNA",
        SeqMode::TranslateFull | SeqMode::TranslateLongestOrf | SeqMode::TranslateOrfFrame => {
            if output_aa_only {
                "Alignment output in aminoacids"
            } else {
                "Alignment output in DNA"
            }
        }
    };
    let _ = writeln!(w, "************************************************************");
    let _ = writeln!(w, "*                Multiple Sequence Alignment               *");
    let _ = writeln!(w, "* {:^56} *", in_desc);
    let _ = writeln!(w, "* {:^56} *", out_desc);
    let _ = writeln!(w, "************************************************************\n");
    let _ = writeln!(w, "   ALIGNMENT OUTPUT:");
    let _ = writeln!(w, "   -----------------\n");

    let aln_len = rows.first().map(|r| r.len()).unwrap_or(0);
    let width = block_width.max(10);
    let mut offsets = vec![1usize; rows.len()];

    let mut col = 0usize;
    while col < aln_len {
        let end = (col + width).min(aln_len);
        for (i, (hdr, row)) in headers.iter().zip(rows.iter()).enumerate() {
            let short_name: String = hdr.chars().take(12).collect();
            let _ = write!(w, "{short_name:>12} {:>9}   ", offsets[i]);
            let mut p = col;
            while p < end {
                let g_end = (p + 10).min(end);
                let _ = w.write_all(&row[p..g_end]);
                for &b in &row[p..g_end] {
                    if b != b'-' {
                        offsets[i] += 1;
                    }
                }
                if g_end < end {
                    let _ = w.write_all(b" ");
                }
                p = g_end;
            }
            let _ = writeln!(w);
        }
        let _ = writeln!(w, "\n");
        col = end;
    }
    w.flush().map_err(|e| format!("stdout flush error: {e}"))
}

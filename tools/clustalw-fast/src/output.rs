use std::fmt::Write as FmtWrite;
use std::fs;

use crate::io::AlignmentData;
use crate::params::{
    aa_code, get_path_prefix, OutputFormat, UserParams, GCG_LINELENGTH, INT_SCALE_FACTOR,
    LINELENGTH, MAXNAMESTODISPLAY, MAX_AA, MINNAMESTODISPLAY, PAGEWIDTH, REVISION_LEVEL,
};

const STRONG_GROUPS: [&[u8]; 9] = [
    b"STA", b"NEQK", b"NHQK", b"NDEQ", b"QHRK", b"MILV", b"MILF", b"HY", b"FYW",
];

const WEAK_GROUPS: [&[u8]; 11] = [
    b"CSA",
    b"ATV",
    b"SAG",
    b"STNK",
    b"STPA",
    b"SGND",
    b"SNDEQK",
    b"NDEQHK",
    b"NEQHRK",
    b"FVLIM",
    b"HFY",
];

const fn build_group_masks<const G: usize>(groups: [&[u8]; G]) -> [u16; 256] {
    let mut lut = [0u16; 256];
    let mut g = 0;
    while g < G {
        let grp = groups[g];
        let mut i = 0;
        while i < grp.len() {
            lut[grp[i] as usize] |= 1u16 << g;
            i += 1;
        }
        g += 1;
    }
    lut
}

const STRONG_MASK: [u16; 256] = build_group_masks(STRONG_GROUPS);
const WEAK_MASK: [u16; 256] = build_group_masks(WEAK_GROUPS);

fn nameonly(s: &str) -> &str {
    s.split('/').next().unwrap_or(s)
}

fn gcg_checksum(seq: &[u8]) -> i32 {
    let mut check = 0i64;
    for (i, &ch) in seq.iter().enumerate() {
        check += (((i % 57) + 1) as i64) * (ch.to_ascii_uppercase() as i64);
    }
    (check % 10000) as i32
}

pub fn default_output_path(params: &UserParams) -> String {
    if !params.outfile.is_empty() {
        return params.outfile.clone();
    }
    let prefix = get_path_prefix(&params.infile);
    let ext = match params.output_format {
        OutputFormat::Clustal => "aln",
        OutputFormat::Fasta => "fasta",
        OutputFormat::Gcg => "msf",
        OutputFormat::Gde => "gde",
        OutputFormat::Phylip => "phy",
        OutputFormat::Pir => "pir",
        OutputFormat::Nexus => "nxs",
    };
    format!("{prefix}{ext}")
}

pub fn write_alignment(aln: &AlignmentData, params: &UserParams) -> Result<String, String> {
    let out_path = default_output_path(params);
    let content = match params.output_format {
        OutputFormat::Clustal => format_clustal(aln, params),
        OutputFormat::Fasta => format_fasta(aln, params),
        OutputFormat::Phylip => format_phylip(aln),
        OutputFormat::Nexus => format_nexus(aln, params),
        OutputFormat::Pir => format_pir(aln),
        OutputFormat::Gcg => format_gcg(aln, params),
        OutputFormat::Gde => format_gde(aln, params),
    };
    fs::write(&out_path, content)
        .map_err(|e| format!("Cannot open/write output file [{out_path}]: {e}"))?;
    Ok(out_path)
}

pub fn format_clustal(aln: &AlignmentData, params: &UserParams) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let names_width = aln
        .max_names
        .clamp(MINNAMESTODISPLAY, MAXNAMESTODISPLAY);

    let mut line_length = PAGEWIDTH.saturating_sub(names_width);
    line_length -= line_length % 10;
    if line_length > LINELENGTH || line_length == 0 {
        line_length = LINELENGTH;
    }

    let chunks = length.div_ceil(line_length);

    let mut out = String::with_capacity(nseqs * (length + 64));
    let _ = writeln!(
        out,
        "CLUSTAL {REVISION_LEVEL} multiple sequence alignment\n"
    );

    let mut seq_no = vec![0usize; nseqs + 1];

    for lv1 in 1..=chunks {
        let pos = (lv1 - 1) * line_length + 1;
        let ptr = length.min(pos + line_length - 1);
        out.push('\n');

        for ii in 1..=nseqs {
            let i = aln.output_index[ii - 1];
            let s = &aln.seqs[i - 1];
            let slen = s.encoded.len().saturating_sub(1);
            let mut printed_any = false;
            let mut seq_line = String::with_capacity(ptr - pos + 1);

            for j in pos..=ptr {
                if j <= slen {
                    let val = s.encoded[j];
                    if (val as usize) > MAX_AA {
                        seq_line.push('-');
                    } else {
                        seq_line.push(aa_code(val) as char);
                        seq_no[i] += 1;
                        printed_any = true;
                    }
                } else {
                    seq_line.push('-');
                }
            }

            let disp_name = if s.name.len() > names_width {
                &s.name[..names_width]
            } else {
                &s.name
            };
            let _ = write!(out, "{:<width$}{}", disp_name, seq_line, width = names_width + 6);
            if params.cl_seq_numbers && printed_any {
                let _ = write!(out, " {}", seq_no[i]);
            }
            out.push('\n');
        }

        // Conservation line (bitmask LUT with early exit, 100% bit-identical to upstream).
        let mut cons = String::with_capacity(ptr - pos + 1);
        let first_enc = &aln.seqs[0].encoded;
        let first_len = first_enc.len().saturating_sub(1);
        let dna_flag = params.dna_flag;

        for col in pos..=ptr {
            let mut sym = ' ';
            if nseqs > 0 && col <= first_len {
                let f_res = first_enc[col];
                if (f_res as usize) <= MAX_AA {
                    let mut all_ident = true;
                    let mut strong_m = if dna_flag { 0u16 } else { (1u16 << 9) - 1 };
                    let mut weak_m = if dna_flag { 0u16 } else { (1u16 << 11) - 1 };
                    for j in 0..nseqs {
                        let enc_j = &aln.seqs[j].encoded;
                        if col + 1 > enc_j.len() {
                            all_ident = false;
                            strong_m = 0;
                            weak_m = 0;
                            break;
                        }
                        let r_j = enc_j[col];
                        if r_j != f_res {
                            all_ident = false;
                        }
                        if !dna_flag {
                            if (r_j as usize) <= MAX_AA + 1 {
                                let ch = aa_code(r_j) as usize;
                                strong_m &= STRONG_MASK[ch];
                                weak_m &= WEAK_MASK[ch];
                            } else {
                                strong_m = 0;
                                weak_m = 0;
                            }
                        }
                        if !all_ident && strong_m == 0 && weak_m == 0 {
                            break;
                        }
                    }
                    if all_ident {
                        sym = '*';
                    } else if !dna_flag {
                        if strong_m != 0 {
                            sym = ':';
                        } else if weak_m != 0 {
                            sym = '.';
                        }
                    }
                }
            }
            cons.push(sym);
        }

        for _ in 0..(names_width + 6) {
            out.push(' ');
        }
        out.push_str(&cons);
        out.push('\n');
    }

    out
}

pub fn format_fasta(aln: &AlignmentData, _params: &UserParams) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let mut line_length = PAGEWIDTH.saturating_sub(aln.max_names);
    line_length -= line_length % 10;
    if line_length > LINELENGTH || line_length == 0 {
        line_length = LINELENGTH;
    }

    let mut out = String::with_capacity(nseqs * (length + 64));
    for ii in 1..=nseqs {
        let i = aln.output_index[ii - 1];
        let s = &aln.seqs[i - 1];
        let slen = s.encoded.len().saturating_sub(1);
        let _ = writeln!(out, ">{}", nameonly(&s.name));
        let mut chars = Vec::with_capacity(length);
        for j in 1..=length {
            if j <= slen {
                let val = s.encoded[j];
                if (val as usize) > MAX_AA {
                    chars.push(b'-');
                } else {
                    chars.push(aa_code(val));
                }
            } else {
                break;
            }
        }
        for (idx, &ch) in chars.iter().enumerate() {
            out.push(ch as char);
            if (idx + 1) % line_length == 0 || idx + 1 == chars.len() {
                out.push('\n');
            }
        }
    }
    out
}

pub fn format_phylip(aln: &AlignmentData) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let chunks = length.div_ceil(GCG_LINELENGTH);

    let mut out = String::new();
    let _ = write!(out, "{:>6} {:>6}", nseqs, length);

    for block in 1..=chunks {
        let pos1 = (block - 1) * GCG_LINELENGTH + 1;
        let pos2 = length.min(pos1 + GCG_LINELENGTH - 1);
        for ii in 1..=nseqs {
            let i = aln.output_index[ii - 1];
            let s = &aln.seqs[i - 1];
            let slen = s.encoded.len().saturating_sub(1);
            if block == 1 {
                let short = &s.name[..s.name.len().min(10)];
                let _ = write!(out, "\n{:<10} ", short);
            } else {
                out.push_str("\n           ");
            }
            for j in pos1..=pos2 {
                if j > slen {
                    break;
                }
                let val = s.encoded[j];
                let ch = if (val as usize) > MAX_AA {
                    '-'
                } else {
                    aa_code(val) as char
                };
                out.push(ch);
                if j % 10 == 0 {
                    out.push(' ');
                }
            }
        }
        out.push('\n');
    }
    out
}

pub fn format_nexus(aln: &AlignmentData, params: &UserParams) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let chunks = length.div_ceil(GCG_LINELENGTH);
    let dtype = if params.dna_flag { "DNA " } else { "PROTEIN " };

    let mut out = String::new();
    let _ = writeln!(out, "#NEXUS");
    let _ = writeln!(out, "BEGIN DATA;");
    let _ = writeln!(out, "dimensions ntax={nseqs} nchar={length};");
    let _ = writeln!(out, "format missing=?");
    let _ = writeln!(out, "interleave datatype={dtype}gap= -;");
    out.push_str("\nmatrix");

    for block in 1..=chunks {
        let pos1 = (block - 1) * GCG_LINELENGTH + 1;
        let pos2 = length.min(pos1 + GCG_LINELENGTH - 1);
        for ii in 1..=nseqs {
            let i = aln.output_index[ii - 1];
            let s = &aln.seqs[i - 1];
            let slen = s.encoded.len().saturating_sub(1);
            let _ = write!(out, "\n{:<width$} ", s.name, width = aln.max_names + 1);
            for j in pos1..=pos2 {
                if j > slen {
                    break;
                }
                let val = s.encoded[j];
                let ch = if (val as usize) > MAX_AA {
                    '-'
                } else {
                    aa_code(val) as char
                };
                out.push(ch);
            }
        }
        out.push('\n');
    }
    out.push_str(";\nend;\n");
    out
}

pub fn format_pir(aln: &AlignmentData) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let mut line_length = PAGEWIDTH.saturating_sub(aln.max_names);
    line_length -= line_length % 10;
    if line_length > LINELENGTH || line_length == 0 {
        line_length = LINELENGTH;
    }

    let mut out = String::new();
    for ii in 1..=nseqs {
        let i = aln.output_index[ii - 1];
        let s = &aln.seqs[i - 1];
        let slen = s.encoded.len().saturating_sub(1);
        let _ = writeln!(out, ">P1;{}\n{}", s.name, s.title);
        let mut chars = Vec::with_capacity(length);
        for j in 1..=length {
            if j > slen {
                break;
            }
            let val = s.encoded[j];
            chars.push(if (val as usize) > MAX_AA {
                b'-'
            } else {
                aa_code(val)
            });
        }
        for (idx, &ch) in chars.iter().enumerate() {
            out.push(ch as char);
            if (idx + 1) % line_length == 0 || idx + 1 == chars.len() {
                out.push('\n');
            }
        }
        out.push_str("*\n");
    }
    out
}

pub fn format_gcg(aln: &AlignmentData, params: &UserParams) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let mut all_checks = vec![0i32; nseqs + 1];
    for (i, check) in all_checks.iter_mut().enumerate().take(nseqs + 1).skip(1) {
        let s = &aln.seqs[i - 1];
        let slen = s.encoded.len().saturating_sub(1);
        let mut buf = Vec::with_capacity(length);
        for j in 1..=length {
            if j <= slen {
                let val = s.encoded[j];
                buf.push(if (val as usize) > MAX_AA {
                    b'.'
                } else {
                    aa_code(val)
                });
            } else {
                buf.push(b'.');
            }
        }
        *check = gcg_checksum(&buf);
    }
    let mut grand = 0i64;
    for ii in 1..=nseqs {
        let idx = aln.output_index[ii - 1];
        grand += all_checks[idx] as i64;
    }
    let grand = (grand % 10000) as i32;

    let mut out = String::new();
    out.push_str("PileUp\n\n\n\n");
    let t_ch = if params.dna_flag { 'N' } else { 'P' };
    let _ = writeln!(
        out,
        "   MSF:{:>5}  Type: {}    Check:{:>6}   .. \n",
        length, t_ch, grand
    );

    for ii in 1..=nseqs {
        let i = aln.output_index[ii - 1];
        let w = ((aln.seq_weights.get(i - 1).copied().unwrap_or(0) * 100) as f32)
            / (INT_SCALE_FACTOR as f32);
        let _ = writeln!(
            out,
            " Name: {} oo  Len:{:>5}  Check:{:>6}  Weight:  {:.1}",
            aln.seqs[i - 1].name, length, all_checks[i], w
        );
    }
    out.push_str("\n//\n");

    let chunks = length.div_ceil(GCG_LINELENGTH);
    for block in 1..=chunks {
        out.push_str("\n\n");
        let pos1 = (block - 1) * GCG_LINELENGTH + 1;
        let pos2 = length.min(pos1 + GCG_LINELENGTH - 1);
        for ii in 1..=nseqs {
            let i = aln.output_index[ii - 1];
            let s = &aln.seqs[i - 1];
            let slen = s.encoded.len().saturating_sub(1);
            let _ = write!(out, "\n{:<width$} ", s.name, width = aln.max_names + 5);
            for j in pos1..=pos2 {
                let ch = if j <= slen {
                    let val = s.encoded[j];
                    if (val as usize) > MAX_AA {
                        '.'
                    } else {
                        aa_code(val) as char
                    }
                } else {
                    '.'
                };
                out.push(ch);
                if j % 10 == 0 {
                    out.push(' ');
                }
            }
        }
    }
    out.push_str("\n\n");
    out
}

pub fn format_gde(aln: &AlignmentData, params: &UserParams) -> String {
    let nseqs = aln.num_seqs();
    let length = aln.length_longest();
    let mut line_length = PAGEWIDTH.saturating_sub(aln.max_names);
    line_length -= line_length % 10;
    if line_length > LINELENGTH || line_length == 0 {
        line_length = LINELENGTH;
    }
    let prefix = if params.dna_flag { '#' } else { '%' };

    let mut out = String::new();
    for ii in 1..=nseqs {
        let i = aln.output_index[ii - 1];
        let s = &aln.seqs[i - 1];
        let slen = s.encoded.len().saturating_sub(1);
        let _ = writeln!(out, "{}{}", prefix, s.name);
        let mut chars = Vec::with_capacity(length);
        for j in 1..=length {
            if j > slen {
                break;
            }
            let val = s.encoded[j];
            let mut ch = if (val as usize) > MAX_AA {
                b'-'
            } else {
                aa_code(val)
            };
            if params.lowercase {
                ch = ch.to_ascii_lowercase();
            }
            chars.push(ch);
        }
        for (idx, &ch) in chars.iter().enumerate() {
            out.push(ch as char);
            if (idx + 1) % line_length == 0 || idx + 1 == chars.len() {
                out.push('\n');
            }
        }
    }
    out
}

pub fn write_stats(path: &str, aln: &AlignmentData, params: &UserParams) -> Result<(), String> {
    let n = aln.num_seqs();
    let aln_len = aln.length_longest();
    let mut out = String::new();
    let _ = writeln!(out, "nseqs: {n}");
    let _ = writeln!(out, "aln_len: {aln_len}");
    let _ = writeln!(
        out,
        "type: {}",
        if params.dna_flag { "DNA" } else { "PROTEIN" }
    );
    fs::write(path, out).map_err(|e| format!("Cannot write stats file [{path}]: {e}"))
}

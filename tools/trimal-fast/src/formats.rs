use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::alignment::{Alignment, Format};

pub fn load_alignment(path: Option<&Path>) -> Result<Alignment, String> {
    let (raw, filename) = match path {
        Some(p) => {
            let content = fs::read_to_string(p)
                .map_err(|e| format!("cannot read '{}': {e}", p.display()))?;
            (content, p.to_string_lossy().to_string())
        }
        None => {
            let mut content = String::new();
            io::stdin()
                .read_to_string(&mut content)
                .map_err(|e| format!("cannot read stdin: {e}"))?;
            (content, "stdin".to_string())
        }
    };

    let fmt = detect_format(&raw)?;
    let (seq_names, seq_headers, sequences) = match fmt {
        Format::Fasta => parse_fasta(&raw)?,
        Format::Nbrf => parse_nbrf(&raw)?,
        Format::Clustal => parse_clustal(&raw)?,
        Format::Nexus => parse_nexus(&raw)?,
        Format::Mega => parse_mega(&raw)?,
        Format::Phylip | Format::Phylip32 | Format::PhylipPaml => parse_phylip(&raw)?,
    };

    if seq_names.is_empty() {
        return Err("empty alignment".to_string());
    }
    let n_cols = sequences[0].len();
    for (i, s) in sequences.iter().enumerate() {
        if s.len() != n_cols {
            return Err(format!(
                "sequences are not aligned: '{}' has length {}, expected {}",
                seq_names[i],
                s.len(),
                n_cols
            ));
        }
    }

    let seq_type = Alignment::detect_seq_type(&sequences);
    let n_seqs = sequences.len();

    Ok(Alignment {
        filename,
        seq_names,
        seq_headers,
        sequences,
        n_cols,
        input_format: fmt,
        seq_type,
        col_map: (0..n_cols).collect(),
        seq_map: (0..n_seqs).collect(),
    })
}

fn detect_format(raw: &str) -> Result<Format, String> {
    let first_non_empty = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| "empty alignment input".to_string())?;

    let upper = first_non_empty.to_ascii_uppercase();
    if upper.starts_with("CLUSTAL")
        || upper.starts_with("MUSCLE")
        || upper.starts_with("PROBCONS")
        || upper.starts_with("T-COFFEE")
    {
        return Ok(Format::Clustal);
    }
    if upper.starts_with("#NEXUS") {
        return Ok(Format::Nexus);
    }
    if upper.starts_with("#MEGA") {
        return Ok(Format::Mega);
    }
    if first_non_empty.starts_with('>') {
        if first_non_empty.len() >= 4
            && first_non_empty.as_bytes()[3] == b';'
            && matches!(
                &upper[1..3],
                "P1" | "F1" | "DL" | "DC" | "RL" | "RC" | "N1" | "N3"
            )
        {
            return Ok(Format::Nbrf);
        }
        return Ok(Format::Fasta);
    }

    let toks: Vec<&str> = first_non_empty.split_whitespace().collect();
    if toks.len() >= 2
        && toks[0].parse::<usize>().is_ok()
        && toks[1].parse::<usize>().is_ok()
    {
        return Ok(Format::Phylip);
    }

    Err("unrecognized input alignment format".to_string())
}

fn parse_fasta(raw: &str) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>), String> {
    let mut names = Vec::new();
    let mut headers = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        let stripped = trimmed.trim_start();
        if stripped.is_empty() {
            continue;
        }
        if let Some(after_gt) = stripped.strip_prefix('>') {
            let raw_hdr = trimmed.strip_prefix('>').unwrap_or(after_gt).to_string();
            headers.push(raw_hdr);
            // trimAl tokenizes FASTA sequence names on " \t\n,:".
            let name_tok = after_gt
                .trim_start_matches(|c: char| c == ' ' || c == '\t' || c == ',' || c == ':')
                .split(|c: char| c == ' ' || c == '\t' || c == ',' || c == ':')
                .next()
                .unwrap_or("")
                .to_string();
            names.push(name_tok);
            seqs.push(Vec::new());
        } else if let Some(cur) = seqs.last_mut() {
            for b in stripped.bytes() {
                if !b.is_ascii_whitespace() {
                    cur.push(b);
                }
            }
        }
    }

    Ok((names, headers, seqs))
}

fn parse_nbrf(raw: &str) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>), String> {
    let mut names = Vec::new();
    let mut headers = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut expect_title = false;

    for line in raw.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with('>') {
            let name = s
                .split_once(';')
                .map(|(_, rest)| rest.split_whitespace().next().unwrap_or(""))
                .unwrap_or("")
                .to_string();
            headers.push(name.clone());
            names.push(name);
            seqs.push(Vec::new());
            expect_title = true;
        } else if expect_title {
            expect_title = false;
        } else if let Some(cur) = seqs.last_mut() {
            for b in s.bytes() {
                if b == b'*' {
                    break;
                }
                if !b.is_ascii_whitespace() {
                    cur.push(b);
                }
            }
        }
    }
    Ok((names, headers, seqs))
}

fn parse_clustal(raw: &str) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>), String> {
    let mut names: Vec<String> = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut lines = raw.lines();
    let _header = lines.next();

    for line in lines {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.trim().is_empty() {
            continue;
        }
        // Conservation consensus lines start with whitespace.
        if trimmed.starts_with(' ') || trimmed.starts_with('\t') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let name = match parts.next() {
            Some(n) => n,
            None => continue,
        };
        let chunk = match parts.next() {
            Some(c) => c,
            None => continue,
        };
        if let Some(pos) = names.iter().position(|x| x == name) {
            seqs[pos].extend_from_slice(chunk.as_bytes());
        } else {
            names.push(name.to_string());
            seqs.push(chunk.as_bytes().to_vec());
        }
    }
    let headers = names.clone();
    Ok((names, headers, seqs))
}

fn parse_phylip(raw: &str) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>), String> {
    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| "empty PHYLIP file".to_string())?;
    let htoks: Vec<&str> = header.split_whitespace().collect();
    if htoks.len() < 2 {
        return Err("invalid PHYLIP header".to_string());
    }
    let n_seqs: usize = htoks[0]
        .parse()
        .map_err(|_| "invalid sequence count in PHYLIP header".to_string())?;
    let n_cols: usize = htoks[1]
        .parse()
        .map_err(|_| "invalid residue count in PHYLIP header".to_string())?;

    let remaining: Vec<&str> = lines.collect();
    let mut names = Vec::with_capacity(n_seqs);
    let mut seqs: Vec<Vec<u8>> = Vec::with_capacity(n_seqs);

    // Detect sequential (PHYLIP 3.2) vs interleaved (PHYLIP 4):
    // In sequential, each sequence completes `n_cols` residues before the next sequence name.
    let mut idx = 0usize;
    let first_line = remaining
        .first()
        .ok_or_else(|| "PHYLIP file has no sequence lines".to_string())?;
    let mut first_toks = first_line.split_whitespace();
    let first_name = first_toks.next().unwrap_or("");
    let first_res_len: usize = first_toks.map(|t| t.len()).sum();

    let is_sequential = if n_seqs == 1 || first_res_len >= n_cols {
        false
    } else if remaining.len() > 1 {
        let second = remaining[1];
        second.starts_with(' ') || second.starts_with('\t')
    } else {
        false
    };

    if is_sequential {
        for _ in 0..n_seqs {
            if idx >= remaining.len() {
                return Err("unexpected EOF in sequential PHYLIP".to_string());
            }
            let mut toks = remaining[idx].split_whitespace();
            let name = toks.next().unwrap_or("").to_string();
            let mut seq = Vec::with_capacity(n_cols);
            for t in toks {
                seq.extend_from_slice(t.as_bytes());
            }
            idx += 1;
            while seq.len() < n_cols && idx < remaining.len() {
                for t in remaining[idx].split_whitespace() {
                    seq.extend_from_slice(t.as_bytes());
                }
                idx += 1;
            }
            names.push(name);
            seqs.push(seq);
        }
    } else {
        let _ = first_name;
        for _ in 0..n_seqs {
            if idx >= remaining.len() {
                return Err("unexpected EOF in PHYLIP first block".to_string());
            }
            let mut toks = remaining[idx].split_whitespace();
            let name = toks.next().unwrap_or("").to_string();
            let mut seq = Vec::with_capacity(n_cols);
            for t in toks {
                seq.extend_from_slice(t.as_bytes());
            }
            names.push(name);
            seqs.push(seq);
            idx += 1;
        }
        while idx < remaining.len() {
            for s in 0..n_seqs {
                if idx >= remaining.len() {
                    break;
                }
                for t in remaining[idx].split_whitespace() {
                    seqs[s].extend_from_slice(t.as_bytes());
                }
                idx += 1;
            }
        }
    }

    let headers = names.clone();
    Ok((names, headers, seqs))
}

fn parse_nexus(raw: &str) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>), String> {
    let mut in_matrix = false;
    let mut names: Vec<String> = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();

    for line in raw.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('[') {
            continue;
        }
        let up = s.to_ascii_uppercase();
        if !in_matrix {
            if up == "MATRIX" || up.starts_with("MATRIX ") {
                in_matrix = true;
            }
            continue;
        }
        if s.starts_with(';') || up.starts_with("END") {
            break;
        }
        let clean = s.trim_end_matches(';');
        let mut toks = clean.split_whitespace();
        let name = match toks.next() {
            Some(n) => n,
            None => continue,
        };
        let mut chunk = Vec::new();
        for t in toks {
            chunk.extend_from_slice(t.as_bytes());
        }
        if let Some(pos) = names.iter().position(|x| x == name) {
            seqs[pos].extend_from_slice(&chunk);
        } else {
            names.push(name.to_string());
            seqs.push(chunk);
        }
        if s.ends_with(';') {
            break;
        }
    }

    let headers = names.clone();
    Ok((names, headers, seqs))
}

fn parse_mega(raw: &str) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>), String> {
    let mut names: Vec<String> = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut first_line = true;

    for line in raw.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if first_line {
            first_line = false;
            continue;
        }
        if s.starts_with('!') || s.starts_with(';') {
            continue;
        }
        if let Some(rest) = s.strip_prefix('#') {
            let mut toks = rest.split_whitespace();
            let name = toks.next().unwrap_or("").to_string();
            let mut chunk = Vec::new();
            for t in toks {
                chunk.extend_from_slice(t.as_bytes());
            }
            if let Some(pos) = names.iter().position(|x| x == &name) {
                seqs[pos].extend_from_slice(&chunk);
            } else {
                names.push(name);
                seqs.push(chunk);
            }
        } else if let Some(cur) = seqs.last_mut() {
            for t in s.split_whitespace() {
                cur.extend_from_slice(t.as_bytes());
            }
        }
    }

    let headers = names.clone();
    Ok((names, headers, seqs))
}

fn display_name(aln: &Alignment, idx: usize, short_names: bool, keep_header: bool) -> String {
    if keep_header && aln.input_format == Format::Fasta && !aln.seq_headers[idx].is_empty() {
        return aln.seq_headers[idx].clone();
    }
    let name = &aln.seq_names[idx];
    if short_names && name.len() > 10 {
        name[..10].to_string()
    } else {
        name.clone()
    }
}

pub fn write_alignment<W: Write>(
    aln: &Alignment,
    out_fmt: Format,
    short_names: bool,
    keep_header: bool,
    out: &mut W,
) -> io::Result<()> {
    if aln.n_seqs() == 0 || aln.n_cols() == 0 {
        return Ok(());
    }
    match out_fmt {
        Format::Fasta => write_fasta(aln, short_names, keep_header, out),
        Format::Clustal => write_clustal(aln, out),
        Format::Phylip => write_phylip(aln, short_names, out),
        Format::PhylipPaml => write_phylip_paml(aln, short_names, out),
        Format::Phylip32 => write_phylip32(aln, short_names, out),
        Format::Nexus => write_nexus(aln, out),
        Format::Nbrf => write_nbrf(aln, out),
        Format::Mega => write_mega(aln, out),
    }
}

fn write_fasta<W: Write>(
    aln: &Alignment,
    short_names: bool,
    keep_header: bool,
    out: &mut W,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(aln.n_seqs() * (aln.n_cols() + 32));
    for i in 0..aln.n_seqs() {
        let name = display_name(aln, i, short_names, keep_header);
        buf.push(b'>');
        buf.extend_from_slice(name.as_bytes());
        buf.push(b'\n');
        let seq = &aln.sequences[i];
        for chunk in seq.chunks(60) {
            buf.extend_from_slice(chunk);
            buf.push(b'\n');
        }
    }
    out.write_all(&buf)
}

fn write_clustal<W: Write>(aln: &Alignment, out: &mut W) -> io::Result<()> {
    let max_name = aln.seq_names.iter().map(|s| s.len()).max().unwrap_or(0);
    let pad_w = max_name + 5;
    writeln!(out, "CLUSTAL multiple sequence alignment")?;
    writeln!(out)?;
    let l = aln.n_cols();
    let mut pos = 0;
    while pos < l {
        let end = (pos + 60).min(l);
        for i in 0..aln.n_seqs() {
            write!(out, "{:<width$}", aln.seq_names[i], width = pad_w)?;
            out.write_all(&aln.sequences[i][pos..end])?;
            writeln!(out)?;
        }
        writeln!(out)?;
        writeln!(out)?;
        pos = end;
    }
    Ok(())
}

fn write_phylip<W: Write>(aln: &Alignment, short_names: bool, out: &mut W) -> io::Result<()> {
    let names: Vec<String> = (0..aln.n_seqs())
        .map(|i| display_name(aln, i, short_names, false))
        .collect();
    let max_name = names.iter().map(|s| s.len()).max().unwrap_or(0);
    let pad_w = max_name + 3;
    let l = aln.n_cols();

    writeln!(out, " {} {}", aln.n_seqs(), l)?;
    let first_end = l.min(60);
    for i in 0..aln.n_seqs() {
        write!(out, "{:<width$}", names[i], width = pad_w)?;
        out.write_all(&aln.sequences[i][0..first_end])?;
        writeln!(out)?;
    }
    writeln!(out)?;

    let mut pos = first_end;
    while pos < l {
        let end = (pos + 60).min(l);
        for i in 0..aln.n_seqs() {
            out.write_all(&aln.sequences[i][pos..end])?;
            writeln!(out)?;
        }
        writeln!(out)?;
        writeln!(out)?;
        pos = end;
    }
    if first_end == l {
        writeln!(out)?;
    }
    Ok(())
}

fn write_phylip_paml<W: Write>(aln: &Alignment, short_names: bool, out: &mut W) -> io::Result<()> {
    let names: Vec<String> = (0..aln.n_seqs())
        .map(|i| display_name(aln, i, short_names, false))
        .collect();
    let max_name = names.iter().map(|s| s.len()).max().unwrap_or(0);
    let pad_w = max_name + 3;
    writeln!(out, " {} {}", aln.n_seqs(), aln.n_cols())?;
    for i in 0..aln.n_seqs() {
        write!(out, "{:<width$}", names[i], width = pad_w)?;
        out.write_all(&aln.sequences[i])?;
        writeln!(out)?;
    }
    writeln!(out)
}

fn write_phylip32<W: Write>(aln: &Alignment, short_names: bool, out: &mut W) -> io::Result<()> {
    let names: Vec<String> = (0..aln.n_seqs())
        .map(|i| display_name(aln, i, short_names, false))
        .collect();
    let max_name = names.iter().map(|s| s.len()).max().unwrap_or(0);
    let pad_w = max_name + 3;
    let l = aln.n_cols();

    writeln!(out, " {} {}", aln.n_seqs(), l)?;
    for i in 0..aln.n_seqs() {
        let seq = &aln.sequences[i];
        let mut pos = 0;
        let mut first_line = true;
        while pos < l {
            if first_line {
                write!(out, "{:<width$}", names[i], width = pad_w)?;
                first_line = false;
            } else {
                write!(out, "{:<width$}", "", width = pad_w)?;
            }
            let line_end = (pos + 50).min(l);
            let mut p = pos;
            while p < line_end {
                let g_end = (p + 10).min(line_end);
                out.write_all(&seq[p..g_end])?;
                out.write_all(b" ")?;
                p = g_end;
            }
            writeln!(out)?;
            pos = line_end;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn write_nexus<W: Write>(aln: &Alignment, out: &mut W) -> io::Result<()> {
    let max_name = aln.seq_names.iter().map(|s| s.len()).max().unwrap_or(0);
    let l = aln.n_cols();
    writeln!(out, "#NEXUS")?;
    writeln!(out, "BEGIN DATA;")?;
    writeln!(out, " DIMENSIONS NTAX={} NCHAR={};", aln.n_seqs(), l)?;
    writeln!(
        out,
        "FORMAT DATATYPE={} INTERLEAVE=yes GAP=-;",
        aln.seq_type.nexus_datatype()
    )?;
    for name in &aln.seq_names {
        writeln!(
            out,
            "[Name: {:<width$} Len: {}]",
            name,
            l,
            width = max_name + 3
        )?;
    }
    writeln!(out)?;
    writeln!(out, "MATRIX")?;

    let pad_w = max_name + 5;
    let mut pos = 0;
    while pos < l {
        let end = (pos + 50).min(l);
        for i in 0..aln.n_seqs() {
            write!(out, "{:<width$}", aln.seq_names[i], width = pad_w)?;
            let mut p = pos;
            let mut first = true;
            while p < end {
                if !first {
                    out.write_all(b" ")?;
                }
                first = false;
                let g_end = (p + 10).min(end);
                out.write_all(&aln.sequences[i][p..g_end])?;
                p = g_end;
            }
            writeln!(out)?;
        }
        writeln!(out)?;
        pos = end;
    }
    writeln!(out, ";")?;
    writeln!(out, "END;")
}

fn write_nbrf<W: Write>(aln: &Alignment, out: &mut W) -> io::Result<()> {
    let prefix = aln.seq_type.pir_prefix();
    let l = aln.n_cols();
    for i in 0..aln.n_seqs() {
        writeln!(out, ">{};{}", prefix, aln.seq_names[i])?;
        writeln!(out, "{} {} bases", aln.seq_names[i], l)?;
        let seq = &aln.sequences[i];
        let mut pos = 0;
        while pos < l {
            let line_end = (pos + 50).min(l);
            let mut p = pos;
            while p < line_end {
                let g_end = (p + 10).min(line_end);
                out.write_all(b" ")?;
                out.write_all(&seq[p..g_end])?;
                p = g_end;
            }
            if line_end == l {
                out.write_all(b"*")?;
            }
            writeln!(out)?;
            pos = line_end;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn write_mega<W: Write>(aln: &Alignment, out: &mut W) -> io::Result<()> {
    let l = aln.n_cols();
    writeln!(out, "#MEGA")?;
    writeln!(out, "!Title {};", aln.filename)?;
    writeln!(
        out,
        "!Format DataType={} NSeqs={} Nsites={} indel=- CodeTable=Standard;",
        aln.seq_type.mega_datatype(),
        aln.n_seqs(),
        l
    )?;
    writeln!(out)?;
    for i in 0..aln.n_seqs() {
        writeln!(out, "#{}", aln.seq_names[i])?;
        let seq = &aln.sequences[i];
        let mut pos = 0;
        while pos < l {
            let line_end = (pos + 50).min(l);
            let mut p = pos;
            while p < line_end {
                let g_end = (p + 10).min(line_end);
                out.write_all(&seq[p..g_end])?;
                out.write_all(b" ")?;
                p = g_end;
            }
            writeln!(out)?;
            pos = line_end;
        }
        writeln!(out)?;
    }
    Ok(())
}

pub fn write_colnumbering<W: Write>(aln: &Alignment, out: &mut W) -> io::Result<()> {
    if aln.col_map.is_empty() {
        return Ok(());
    }
    write!(out, "#ColumnsMap\t")?;
    for (i, &c) in aln.col_map.iter().enumerate() {
        if i + 1 < aln.col_map.len() {
            write!(out, "{c}, ")?;
        } else {
            writeln!(out, "{c}")?;
        }
    }
    Ok(())
}

pub fn write_html_summary<P: AsRef<Path>>(
    orig: &Alignment,
    trimmed: &Alignment,
    path: P,
) -> io::Result<()> {
    let mut f = fs::File::create(path)?;
    let n_seqs = orig.n_seqs();
    let n_cols = orig.n_cols();
    let mut sel_col = vec![false; n_cols];
    for &c in &trimmed.col_map {
        if c < n_cols {
            sel_col[c] = true;
        }
    }
    let mut sel_seq = vec![false; n_seqs];
    for &s in &trimmed.seq_map {
        if s < n_seqs {
            sel_seq[s] = true;
        }
    }

    let max_name = orig.seq_names.iter().map(|s| s.len()).max().unwrap_or(0);
    writeln!(f, "<!DOCTYPE html>")?;
    writeln!(f, "<html><head>")?;
    writeln!(
        f,
        "    <meta http-equiv=\"Content-Type\" content=\"text/html;charset=ISO-8859-1\" />"
    )?;
    writeln!(f, "    <title>trimAl v1.4 Summary</title>")?;
    writeln!(f, "    <style type=\"text/css\">")?;
    writeln!(f, "    .sel  {{ background-color: #3366ff; color: #ffffff; }}")?;
    writeln!(f, "    .nsel {{ background-color: #cccccc; }}")?;
    writeln!(f, "    </style>")?;
    writeln!(f, "  </head>")?;
    writeln!(f, "  <body>")?;
    writeln!(f, "    <pre>")?;
    writeln!(
        f,
        "Selected Sequences: {} / {}    Selected Columns: {} / {}",
        trimmed.n_seqs(),
        n_seqs,
        trimmed.n_cols(),
        n_cols
    )?;

    let block = 120usize;
    let mut pos = 0;
    while pos < n_cols {
        let end = (pos + block).min(n_cols);
        writeln!(f)?;
        for i in 0..n_seqs {
            let cls = if sel_seq[i] { "sel" } else { "nsel" };
            write!(
                f,
                "<span class={cls}>{:<width$}</span>  ",
                orig.seq_names[i],
                width = max_name + 2
            )?;
            for c in pos..end {
                let ch = orig.sequences[i][c] as char;
                if sel_seq[i] && sel_col[c] {
                    write!(f, "<span class=sel>{ch}</span>")?;
                } else {
                    write!(f, "{ch}")?;
                }
            }
            writeln!(f)?;
        }
        pos = end;
    }

    writeln!(f, "    </pre>")?;
    writeln!(f, "  </body>")?;
    writeln!(f, "</html>")
}

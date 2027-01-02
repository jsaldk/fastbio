use memchr::memchr_iter;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Unconditional SIMD-accelerated line iterator over a byte slice using `memchr(b'\n')`.
pub struct SimdLines<'a> {
    data: &'a [u8],
    pos: usize,
    iter: memchr::Memchr<'a>,
    done: bool,
}

impl<'a> SimdLines<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            iter: memchr_iter(b'\n', data),
            done: data.is_empty(),
        }
    }
}

impl<'a> Iterator for SimdLines<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if let Some(nl) = self.iter.next() {
            let mut end = nl;
            if end > self.pos && self.data[end - 1] == b'\r' {
                end -= 1;
            }
            let slice = &self.data[self.pos..end];
            self.pos = nl + 1;
            if self.pos >= self.data.len() {
                self.done = true;
            }
            Some(slice)
        } else {
            self.done = true;
            let mut end = self.data.len();
            if end > self.pos && self.data[end - 1] == b'\r' {
                end -= 1;
            }
            Some(&self.data[self.pos..end])
        }
    }
}

pub fn split_lines_simd(data: &[u8]) -> Vec<&[u8]> {
    SimdLines::new(data).collect()
}

pub fn trim_ascii(b: &[u8]) -> &[u8] {
    let mut s = 0;
    let mut e = b.len();
    while s < e && b[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && b[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    &b[s..e]
}

/// Format a PHYLIP 10-character fixed-width taxon name (left-aligned, space-padded).
pub fn format_phylip_name(name: &str) -> String {
    let mut out = String::with_capacity(10);
    for ch in name.chars().take(10) {
        out.push(ch);
    }
    while out.len() < 10 {
        out.push(' ');
    }
    out
}

/// Format a taxon name for Newick output (trim trailing spaces, internal spaces -> '_').
pub fn format_newick_name(name: &str) -> String {
    let trimmed = name.trim_end();
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii_whitespace() {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct MsaDataset {
    pub names: Vec<String>,
    pub seqs: Vec<Vec<u8>>,
    pub ntaxa: usize,
    pub nsites: usize,
}

fn parse_header_two_usize(line: &[u8]) -> Result<(usize, usize), String> {
    let s = std::str::from_utf8(line).map_err(|_| "invalid UTF-8 in PHYLIP header".to_string())?;
    let mut it = s.split_whitespace();
    let a = it
        .next()
        .ok_or_else(|| "missing taxon count in PHYLIP header".to_string())?
        .parse::<usize>()
        .map_err(|_| "invalid taxon count in PHYLIP header".to_string())?;
    let b = it
        .next()
        .ok_or_else(|| "missing site count in PHYLIP header".to_string())?
        .parse::<usize>()
        .map_err(|_| "invalid site count in PHYLIP header".to_string())?;
    if a < 2 || b == 0 {
        return Err(format!(
            "invalid PHYLIP MSA dimensions: ntaxa={}, nsites={}",
            a, b
        ));
    }
    Ok((a, b))
}

fn append_seq_chars(dst: &mut Vec<u8>, bytes: &[u8], limit: usize) {
    for &c in bytes {
        if dst.len() >= limit {
            break;
        }
        if !c.is_ascii_whitespace() && !c.is_ascii_digit() {
            dst.push(c.to_ascii_uppercase());
        }
    }
}

/// Parse one or more PHYLIP MSA datasets (interleaved or sequential) using SIMD line scanning.
pub fn parse_msa_datasets(
    data: &[u8],
    interleaved: bool,
    num_datasets: usize,
) -> Result<Vec<MsaDataset>, String> {
    let lines = split_lines_simd(data);
    let mut idx = 0usize;
    let mut datasets = Vec::with_capacity(num_datasets);

    for ds in 0..num_datasets {
        while idx < lines.len() && trim_ascii(lines[idx]).is_empty() {
            idx += 1;
        }
        if idx >= lines.len() {
            return Err(format!(
                "unexpected EOF: expected dataset {} of {}",
                ds + 1,
                num_datasets
            ));
        }
        let (ntaxa, nsites) = parse_header_two_usize(lines[idx])?;
        idx += 1;

        let mut names = Vec::with_capacity(ntaxa);
        let mut seqs: Vec<Vec<u8>> = (0..ntaxa).map(|_| Vec::with_capacity(nsites)).collect();

        if interleaved {
            // First block: each taxon starts with 10-char fixed-width name + sequence chars
            for t in 0..ntaxa {
                while idx < lines.len() && trim_ascii(lines[idx]).is_empty() {
                    idx += 1;
                }
                if idx >= lines.len() {
                    return Err(format!(
                        "unexpected EOF reading taxon {} in dataset {}",
                        t + 1,
                        ds + 1
                    ));
                }
                let line = lines[idx];
                idx += 1;
                let name_len = line.len().min(10);
                let name_raw = std::str::from_utf8(&line[..name_len])
                    .map_err(|_| "invalid UTF-8 in taxon name".to_string())?;
                names.push(format_phylip_name(name_raw));
                if line.len() > 10 {
                    append_seq_chars(&mut seqs[t], &line[10..], nsites);
                }
            }
            // Subsequent interleaved blocks until all sequences reach nsites
            while seqs.iter().any(|s| s.len() < nsites) {
                for t in 0..ntaxa {
                    while idx < lines.len() && trim_ascii(lines[idx]).is_empty() {
                        idx += 1;
                    }
                    if idx >= lines.len() {
                        return Err(format!(
                            "truncated interleaved sequence for taxon {} in dataset {} (got {}/{})",
                            t + 1,
                            ds + 1,
                            seqs[t].len(),
                            nsites
                        ));
                    }
                    let line = lines[idx];
                    idx += 1;
                    append_seq_chars(&mut seqs[t], line, nsites);
                }
            }
        } else {
            // Sequential: each taxon reads name + all nsites across consecutive lines
            for t in 0..ntaxa {
                while idx < lines.len() && trim_ascii(lines[idx]).is_empty() {
                    idx += 1;
                }
                if idx >= lines.len() {
                    return Err(format!(
                        "unexpected EOF reading sequential taxon {} in dataset {}",
                        t + 1,
                        ds + 1
                    ));
                }
                let first = lines[idx];
                idx += 1;
                let name_len = first.len().min(10);
                let name_raw = std::str::from_utf8(&first[..name_len])
                    .map_err(|_| "invalid UTF-8 in taxon name".to_string())?;
                names.push(format_phylip_name(name_raw));
                if first.len() > 10 {
                    append_seq_chars(&mut seqs[t], &first[10..], nsites);
                }
                while seqs[t].len() < nsites {
                    if idx >= lines.len() {
                        return Err(format!(
                            "truncated sequential sequence for taxon {} in dataset {} (got {}/{})",
                            t + 1,
                            ds + 1,
                            seqs[t].len(),
                            nsites
                        ));
                    }
                    let line = lines[idx];
                    idx += 1;
                    append_seq_chars(&mut seqs[t], line, nsites);
                }
            }
        }

        for t in 0..ntaxa {
            if seqs[t].len() != nsites {
                return Err(format!(
                    "sequence length mismatch for taxon {} in dataset {}: got {}, expected {}",
                    t + 1,
                    ds + 1,
                    seqs[t].len(),
                    nsites
                ));
            }
        }

        datasets.push(MsaDataset {
            names,
            seqs,
            ntaxa,
            nsites,
        });
    }

    Ok(datasets)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixShape {
    Square,
    Lower,
    Upper,
}

#[derive(Clone, Debug)]
pub struct DistDataset {
    pub names: Vec<String>,
    pub ntaxa: usize,
    /// Packed strict upper-triangular symmetric distance matrix (`ntaxa * (ntaxa - 1) / 2` entries):
    /// row `i` stores `j in (i + 1)..ntaxa` contiguously at `upper_row_offset(ntaxa, i) + (j - i - 1)`.
    pub upper: Vec<f64>,
}

impl DistDataset {
    #[inline(always)]
    pub fn upper_len(n: usize) -> usize {
        (n * n.saturating_sub(1)) >> 1
    }

    #[inline(always)]
    pub fn upper_row_offset(n: usize, i: usize) -> usize {
        (i * (2 * n - 1 - i)) >> 1
    }

    #[inline(always)]
    pub fn upper_index(n: usize, i: usize, j: usize) -> usize {
        debug_assert!(i < j && j < n);
        Self::upper_row_offset(n, i) + (j - i - 1)
    }

    #[inline(always)]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i == j {
            0.0
        } else if i < j {
            self.upper[Self::upper_index(self.ntaxa, i, j)]
        } else {
            self.upper[Self::upper_index(self.ntaxa, j, i)]
        }
    }
}

/// Parse one or more PHYLIP distance matrices directly into packed strict upper triangles
/// (50% less memory than a full N x N square matrix) using SIMD line scanning.
pub fn parse_dist_datasets(
    data: &[u8],
    shape: MatrixShape,
    subreplicates: bool,
    num_datasets: usize,
) -> Result<Vec<DistDataset>, String> {
    let lines = split_lines_simd(data);
    let mut idx = 0usize;
    let mut datasets = Vec::with_capacity(num_datasets);

    for ds in 0..num_datasets {
        while idx < lines.len() && trim_ascii(lines[idx]).is_empty() {
            idx += 1;
        }
        if idx >= lines.len() {
            return Err(format!(
                "unexpected EOF: expected distance matrix {} of {}",
                ds + 1,
                num_datasets
            ));
        }
        let hdr = std::str::from_utf8(trim_ascii(lines[idx]))
            .map_err(|_| "invalid UTF-8 in distance matrix header".to_string())?;
        let ntaxa = hdr
            .split_whitespace()
            .next()
            .ok_or_else(|| "missing taxon count in distance matrix".to_string())?
            .parse::<usize>()
            .map_err(|_| "invalid taxon count in distance matrix".to_string())?;
        if ntaxa < 2 {
            return Err(format!("distance matrix requires >= 2 taxa, got {}", ntaxa));
        }
        idx += 1;

        let mut names = Vec::with_capacity(ntaxa);
        let mut upper = vec![0.0f64; DistDataset::upper_len(ntaxa)];
        let mut vals: Vec<f64> = Vec::with_capacity(ntaxa);

        for i in 0..ntaxa {
            while idx < lines.len() && trim_ascii(lines[idx]).is_empty() {
                idx += 1;
            }
            if idx >= lines.len() {
                return Err(format!(
                    "unexpected EOF reading taxon {} of {} in dataset {}",
                    i + 1,
                    ntaxa,
                    ds + 1
                ));
            }
            let first = lines[idx];
            idx += 1;

            let name_len = first.len().min(10);
            let name_raw = std::str::from_utf8(&first[..name_len])
                .map_err(|_| "invalid UTF-8 in taxon name".to_string())?;
            names.push(format_phylip_name(name_raw));

            let expected_entries = match shape {
                MatrixShape::Square => ntaxa,
                MatrixShape::Lower => i,
                MatrixShape::Upper => ntaxa - 1 - i,
            };
            let expected_tokens = if subreplicates {
                expected_entries * 2
            } else {
                expected_entries
            };

            vals.clear();
            let mut tok_count = 0usize;

            let parse_chunk = |chunk: &[u8],
                               vals: &mut Vec<f64>,
                               tok_count: &mut usize|
             -> Result<(), String> {
                let s = std::str::from_utf8(chunk)
                    .map_err(|_| "invalid UTF-8 in distance matrix values".to_string())?;
                for tok in s.split_whitespace() {
                    if *tok_count >= expected_tokens {
                        return Err(format!(
                            "too many distance entries on row {} of dataset {}",
                            i + 1,
                            ds + 1
                        ));
                    }
                    if subreplicates && (*tok_count % 2 == 1) {
                        let _reps: f64 = tok.parse().map_err(|_| {
                            format!("invalid replicate count '{}' on row {}", tok, i + 1)
                        })?;
                    } else {
                        let v: f64 = tok.parse().map_err(|_| {
                            format!("invalid distance '{}' on row {}", tok, i + 1)
                        })?;
                        if !v.is_finite() {
                            return Err(format!(
                                "non-finite distance '{}' on row {}",
                                tok,
                                i + 1
                            ));
                        }
                        vals.push(v);
                    }
                    *tok_count += 1;
                }
                Ok(())
            };

            if first.len() > 10 {
                parse_chunk(&first[10..], &mut vals, &mut tok_count)?;
            }
            while tok_count < expected_tokens {
                if idx >= lines.len() {
                    return Err(format!(
                        "truncated distance row {} in dataset {} (got {}/{} entries)",
                        i + 1,
                        ds + 1,
                        vals.len(),
                        expected_entries
                    ));
                }
                let line = lines[idx];
                idx += 1;
                parse_chunk(line, &mut vals, &mut tok_count)?;
            }

            match shape {
                MatrixShape::Square => {
                    // Check symmetry against already-parsed upper triangle for j < i, and average
                    for j in 0..i {
                        let u_idx = DistDataset::upper_index(ntaxa, j, i);
                        let a = upper[u_idx];
                        let b = vals[j];
                        if (a - b).abs() > 1e-3 {
                            return Err(format!(
                                "distance matrix is not symmetric at ({},{}) vs ({},{}): {:.6} vs {:.6}",
                                j + 1,
                                i + 1,
                                i + 1,
                                j + 1,
                                a,
                                b
                            ));
                        }
                        upper[u_idx] = 0.5 * (a + b);
                    }
                    let row_off = DistDataset::upper_row_offset(ntaxa, i);
                    upper[row_off..row_off + (ntaxa - 1 - i)].copy_from_slice(&vals[i + 1..ntaxa]);
                }
                MatrixShape::Lower => {
                    for (j, &v) in vals.iter().enumerate() {
                        upper[DistDataset::upper_index(ntaxa, j, i)] = v;
                    }
                }
                MatrixShape::Upper => {
                    let row_off = DistDataset::upper_row_offset(ntaxa, i);
                    upper[row_off..row_off + vals.len()].copy_from_slice(&vals);
                }
            }
        }

        datasets.push(DistDataset {
            names,
            ntaxa,
            upper,
        });
    }

    Ok(datasets)
}

/// Interactive PHYLIP stdin line reader with clean EOF error handling.
pub struct MenuReader {
    reader: BufReader<io::Stdin>,
}

impl MenuReader {
    pub fn new() -> Self {
        Self {
            reader: BufReader::new(io::stdin()),
        }
    }

    pub fn read_line_trimmed(&mut self) -> Result<String, String> {
        let mut buf = String::new();
        let n = self
            .reader
            .read_line(&mut buf)
            .map_err(|e| format!("failed reading stdin: {}", e))?;
        if n == 0 {
            return Err("unexpected end-of-file on stdin".to_string());
        }
        Ok(buf.trim().to_string())
    }

    pub fn read_usize(&mut self, prompt: &str) -> Result<usize, String> {
        println!("{}", prompt);
        let _ = io::stdout().flush();
        for _ in 0..10 {
            let line = self.read_line_trimmed()?;
            if let Some(tok) = line.split_whitespace().next() {
                if let Ok(v) = tok.parse::<usize>() {
                    if v >= 1 {
                        return Ok(v);
                    }
                }
            }
            println!("{}", prompt);
            let _ = io::stdout().flush();
        }
        Err(format!("invalid integer input for prompt: {}", prompt))
    }

    pub fn read_odd_seed(&mut self) -> Result<u64, String> {
        println!("\nRandom number seed (must be odd)?");
        let _ = io::stdout().flush();
        for _ in 0..10 {
            let line = self.read_line_trimmed()?;
            if let Some(tok) = line.split_whitespace().next() {
                if let Ok(v) = tok.parse::<i64>() {
                    if v > 0 && (v % 2 == 1) {
                        return Ok(v as u64);
                    }
                }
            }
            println!("Random number seed (must be odd)?");
            let _ = io::stdout().flush();
        }
        Err("invalid odd random seed".to_string())
    }

    pub fn read_f64(&mut self, prompt: &str) -> Result<f64, String> {
        println!("{}", prompt);
        let _ = io::stdout().flush();
        for _ in 0..10 {
            let line = self.read_line_trimmed()?;
            if let Some(tok) = line.split_whitespace().next() {
                if let Ok(v) = tok.parse::<f64>() {
                    if v.is_finite() {
                        return Ok(v);
                    }
                }
            }
            println!("{}", prompt);
            let _ = io::stdout().flush();
        }
        Err(format!("invalid floating-point input for prompt: {}", prompt))
    }
}

/// Open an output file matching PHYLIP 3.697 interactive R/A/F/Q handling when interactive.
pub fn open_output_writer(
    tool_name: &str,
    default_path: &str,
    interactive: bool,
    menu: Option<&mut MenuReader>,
) -> Result<(BufWriter<File>, String), String> {
    let mut path = default_path.to_string();
    let mut append = false;

    if interactive && Path::new(&path).exists() {
        let reader = menu.ok_or_else(|| "missing stdin reader".to_string())?;
        loop {
            println!(
                "\n{}: the file \"{}\" that you wanted to\n     use as output file already exists.\n     Do you want to Replace it, Append to it,\n     write to a new File, or Quit?\n     (please type R, A, F, or Q)",
                tool_name, path
            );
            let _ = io::stdout().flush();
            let ans = reader.read_line_trimmed()?;
            let ch = ans.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'R' => {
                    append = false;
                    break;
                }
                'A' => {
                    append = true;
                    break;
                }
                'F' => {
                    println!("Please enter a new file name>");
                    let _ = io::stdout().flush();
                    let new_name = reader.read_line_trimmed()?;
                    if !new_name.is_empty() {
                        path = new_name;
                        if !Path::new(&path).exists() {
                            append = false;
                            break;
                        }
                    }
                }
                'Q' => {
                    return Err("user quit at file replacement prompt".to_string());
                }
                _ => {}
            }
        }
    }

    let file = if append {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("failed to open '{}' for append: {}", path, e))?
    } else {
        File::create(&path)
            .map_err(|e| format!("failed to create '{}': {}", path, e))?
    };
    Ok((BufWriter::with_capacity(1024 * 1024, file), path))
}

/// Write a PHYLIP distance matrix (square or lower-triangular) from packed strict upper triangle
/// with 6 decimal places.
pub fn write_dist_matrix_upper<W: Write>(
    w: &mut W,
    names: &[String],
    upper: &[f64],
    lower: bool,
    two_spaces: bool,
) -> io::Result<()> {
    let n = names.len();
    writeln!(w, "{:5}", n)?;
    let sep = if two_spaces { "  " } else { " " };
    let per_line = if two_spaces { 6 } else { 7 };

    for i in 0..n {
        write!(w, "{}", format_phylip_name(&names[i]))?;
        let cols = if lower { i } else { n };
        if cols == 0 {
            writeln!(w)?;
            continue;
        }
        let row_off = DistDataset::upper_row_offset(n, i);
        for j in 0..cols {
            if j > 0 && (j % per_line == 0) {
                writeln!(w)?;
            }
            let val = if i == j {
                0.0
            } else if i < j {
                upper[row_off + (j - i - 1)]
            } else {
                upper[DistDataset::upper_index(n, j, i)]
            };
            let val = if val.abs() < 5e-7 { 0.0 } else { val };
            write!(w, "{}{:.6}", sep, val)?;
        }
        writeln!(w)?;
    }
    Ok(())
}

/// Write a PHYLIP similarity table in vertical column blocks from packed strict upper triangle
/// (diagonal = 1.0) matching PHYLIP 3.697.
pub fn write_similarity_table_upper<W: Write>(
    w: &mut W,
    names: &[String],
    upper: &[f64],
    two_spaces: bool,
) -> io::Result<()> {
    let n = names.len();
    let per_block = if two_spaces { 6 } else { 7 };
    writeln!(w, "  ")?;
    writeln!(w, "  Table of similarity between sequences")?;
    let mut col_start = 0usize;
    while col_start < n {
        let col_end = (col_start + per_block).min(n);
        if two_spaces {
            write!(w, "            ")?;
            for name in &names[col_start..col_end] {
                write!(w, "{:<10}", name.trim_end())?;
            }
            writeln!(w)?;
            for i in 0..n {
                write!(w, "{}", format_phylip_name(&names[i]))?;
                for j in col_start..col_end {
                    let v = if i == j {
                        1.0
                    } else if i < j {
                        upper[DistDataset::upper_index(n, i, j)]
                    } else {
                        upper[DistDataset::upper_index(n, j, i)]
                    };
                    write!(w, "  {:.6}", v)?;
                }
                writeln!(w)?;
            }
        } else {
            write!(w, "         ")?;
            for name in &names[col_start..col_end] {
                write!(w, "{:<9}", name.trim_end())?;
            }
            writeln!(w)?;
            for i in 0..n {
                write!(w, "{:<8}", name_trim_take(&names[i], 8))?;
                for j in col_start..col_end {
                    let v = if i == j {
                        1.0
                    } else if i < j {
                        upper[DistDataset::upper_index(n, i, j)]
                    } else {
                        upper[DistDataset::upper_index(n, j, i)]
                    };
                    write!(w, " {:.6}", v)?;
                }
                writeln!(w)?;
            }
        }
        writeln!(w)?;
        col_start = col_end;
    }
    Ok(())
}

fn name_trim_take(s: &str, max_len: usize) -> &str {
    let t = s.trim_end();
    if t.len() <= max_len {
        t
    } else {
        &t[..max_len]
    }
}

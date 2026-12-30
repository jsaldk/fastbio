//! PHYLIP / FASTA alignment parsers, PHYLIP distance matrix parsers (square, lower,
//! upper, multi-dataset), Newick user-tree parser, and exact FastME output writers.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::cli::{DataType, Options};

#[derive(Clone, Debug)]
pub struct DistanceMatrix {
    pub names: Vec<String>,
    /// Strict upper triangle (`n * (n - 1) / 2` entries): row `i` stores `j in (i + 1)..n`
    /// contiguously at `upper_row_offset(n, i) + (j - i - 1)`.
    pub upper: Vec<f64>,
}

impl DistanceMatrix {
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

    #[cfg(test)]
    pub fn from_square(names: Vec<String>, data: &[f64]) -> Self {
        let n = names.len();
        debug_assert_eq!(data.len(), n * n);
        let mut upper = Vec::with_capacity(Self::upper_len(n));
        for i in 0..n {
            upper.extend_from_slice(&data[i * n + (i + 1)..(i + 1) * n]);
        }
        DistanceMatrix { names, upper }
    }

    #[inline(always)]
    pub fn n(&self) -> usize {
        self.names.len()
    }

    #[inline(always)]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        let n = self.names.len();
        if i == j {
            0.0
        } else if i < j {
            self.upper[Self::upper_index(n, i, j)]
        } else {
            self.upper[Self::upper_index(n, j, i)]
        }
    }

    #[inline(always)]
    pub fn get_unchecked_pair(&self, i: usize, j: usize) -> f64 {
        let n = self.names.len();
        if i == j {
            0.0
        } else if i < j {
            unsafe { *self.upper.get_unchecked(Self::upper_index(n, i, j)) }
        } else {
            unsafe { *self.upper.get_unchecked(Self::upper_index(n, j, i)) }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Alignment {
    pub names: Vec<String>,
    /// Raw ASCII uppercase sequence bytes, all of equal length `seq_len`.
    pub seqs: Vec<Vec<u8>>,
    pub seq_len: usize,
}

impl Alignment {
    pub fn n_taxa(&self) -> usize {
        self.names.len()
    }
}

/// Parse `n_datasets` PHYLIP distance matrices (square, lower-triangular, or upper-triangular)
/// from a single input file.
pub fn parse_distance_matrices(content: &str, n_datasets: usize) -> Result<Vec<DistanceMatrix>, String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(n_datasets);

    for ds in 0..n_datasets {
        while pos < lines.len() && lines[pos].trim().is_empty() {
            pos += 1;
        }
        if pos >= lines.len() {
            return Err(format!(
                "Unexpected EOF while reading distance matrix dataset {} of {}.",
                ds + 1,
                n_datasets
            ));
        }

        let header_tokens: Vec<&str> = lines[pos].split_whitespace().collect();
        if header_tokens.is_empty() {
            return Err(format!("Empty header in dataset {}.", ds + 1));
        }
        let n: usize = header_tokens[0].parse().map_err(|_| {
            format!(
                "Invalid taxon count '{}' in distance matrix dataset {}.",
                header_tokens[0],
                ds + 1
            )
        })?;
        if n < 2 {
            return Err(format!(
                "Distance matrix dataset {} has only {} taxa (need >= 2).",
                ds + 1,
                n
            ));
        }
        pos += 1;

        // Collect rows for this dataset. Peek format (square vs lower vs upper).
        // Detect triangular vs square from first two non-empty rows.
        let save_pos = pos;
        let mut first_line_vals = 0usize;
        let mut second_line_vals = 0usize;
        {
            let mut p = save_pos;
            while p < lines.len() && lines[p].trim().is_empty() {
                p += 1;
            }
            if p < lines.len() {
                let toks: Vec<&str> = lines[p].split_whitespace().collect();
                if !toks.is_empty() {
                    first_line_vals = toks.len() - 1;
                }
                p += 1;
            }
            while p < lines.len() && lines[p].trim().is_empty() {
                p += 1;
            }
            if p < lines.len() {
                let toks: Vec<&str> = lines[p].split_whitespace().collect();
                if !toks.is_empty() {
                    // Check if second line is a continuation (first token is numeric) or a new taxon
                    if toks[0].parse::<f64>().is_err() {
                        second_line_vals = toks.len() - 1;
                    } else {
                        second_line_vals = usize::MAX; // wrapped square row
                    }
                }
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MatShape {
            Square,
            LowerStrict, // row i has i entries (0..i)
            LowerDiag,   // row i has i+1 entries (0..=i)
            UpperStrict, // row i has n-1-i entries
            UpperDiag,   // row i has n-i entries
        }

        let shape = if first_line_vals == 0 && second_line_vals == 1 {
            MatShape::LowerStrict
        } else if first_line_vals == 1 && second_line_vals == 2 && n > 2 {
            MatShape::LowerDiag
        } else if first_line_vals == n - 1 && second_line_vals == n.saturating_sub(2) && n > 2 {
            MatShape::UpperStrict
        } else if first_line_vals == n && second_line_vals == n - 1 && n > 2 {
            MatShape::UpperDiag
        } else {
            MatShape::Square
        };

#[inline]
fn parse_fast_f64(tok: &[u8]) -> Result<f64, ()> {
    const INV_POW10: [f64; 19] = [
        1.0,
        1e-1,
        1e-2,
        1e-3,
        1e-4,
        1e-5,
        1e-6,
        1e-7,
        1e-8,
        1e-9,
        1e-10,
        1e-11,
        1e-12,
        1e-13,
        1e-14,
        1e-15,
        1e-16,
        1e-17,
        1e-18,
    ];
    if tok.is_empty() {
        return Err(());
    }
    let mut idx = 0usize;
    let neg = if tok[0] == b'-' {
        idx = 1;
        true
    } else if tok[0] == b'+' {
        idx = 1;
        false
    } else {
        false
    };
    if idx >= tok.len() {
        return Err(());
    }
    let mut mant: u64 = 0;
    let mut digits = 0usize;
    let mut frac_digits = 0usize;
    let mut seen_dot = false;
    while idx < tok.len() {
        let b = tok[idx];
        if b.is_ascii_digit() {
            if digits >= 18 {
                // Fallback to std parser for >18 digits
                return std::str::from_utf8(tok)
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or(());
            }
            mant = mant * 10 + (b - b'0') as u64;
            digits += 1;
            if seen_dot {
                frac_digits += 1;
            }
            idx += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            idx += 1;
        } else {
            // Scientific notation or non-standard token -> fallback to exact std::str::parse
            return std::str::from_utf8(tok)
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .ok_or(());
        }
    }
    if digits == 0 {
        return Err(());
    }
    let v = (mant as f64) * INV_POW10[frac_digits];
    Ok(if neg { -v } else { v })
}

        // Fast parallel zero-copy path for single-line square PHYLIP matrices (n >= 64),
        // storing ONLY the strict upper triangle (50% less memory than a full square).
        if shape == MatShape::Square
            && n >= 64
            && first_line_vals == n
            && pos + n <= lines.len()
        {
            let slice = &lines[pos..pos + n];
            if slice.iter().all(|l| !l.trim().is_empty()) {
                use rayon::prelude::*;
                #[derive(Clone, Copy)]
                struct SendPtr(*mut f64);
                unsafe impl Send for SendPtr {}
                unsafe impl Sync for SendPtr {}

                let mut upper = vec![0.0f64; DistanceMatrix::upper_len(n)];
                let mut names_fast = vec![String::new(); n];
                let mut val_starts = vec![0usize; n];
                let ptr = SendPtr(upper.as_mut_ptr());

                // Phase 1 (parallel over rows): parse taxon name, validate diagonal, write upper j > row_idx.
                let ok_p1 = names_fast
                    .par_iter_mut()
                    .zip(val_starts.par_iter_mut())
                    .enumerate()
                    .try_for_each(|(row_idx, (name_dst, vstart_dst))| -> Result<(), ()> {
                        let b = slice[row_idx].as_bytes();
                        let len = b.len();
                        let mut p = 0usize;
                        while p < len && b[p].is_ascii_whitespace() {
                            p += 1;
                        }
                        let name_start = p;
                        while p < len && !b[p].is_ascii_whitespace() {
                            p += 1;
                        }
                        if p == name_start {
                            return Err(());
                        }
                        *name_dst = slice[row_idx][name_start..p].to_string();
                        *vstart_dst = p;

                        let row_off = DistanceMatrix::upper_row_offset(n, row_idx);
                        let ptr_copy = ptr;
                        let base = ptr_copy.0;
                        let mut col = 0usize;
                        while p < len {
                            while p < len && b[p].is_ascii_whitespace() {
                                p += 1;
                            }
                            if p >= len {
                                break;
                            }
                            let t_start = p;
                            while p < len && !b[p].is_ascii_whitespace() {
                                p += 1;
                            }
                            if col >= n {
                                return Err(());
                            }
                            if col == row_idx {
                                let _ = parse_fast_f64(&b[t_start..p])?;
                            } else if col > row_idx {
                                let v = parse_fast_f64(&b[t_start..p])?;
                                // SAFETY: each row_idx owns disjoint slice [row_off .. row_off + n - 1 - row_idx).
                                unsafe {
                                    *base.add(row_off + (col - row_idx - 1)) = v;
                                }
                            }
                            col += 1;
                        }
                        if col != n {
                            return Err(());
                        }
                        Ok(())
                    })
                    .is_ok();

                // Phase 2 (parallel over rows): parse lower triangle j < row_idx and symmetrize into column row_idx.
                let ok_all = ok_p1
                    && (1..n)
                        .into_par_iter()
                        .try_for_each(|row_idx| -> Result<(), ()> {
                            let b = slice[row_idx].as_bytes();
                            let len = b.len();
                            let mut p = val_starts[row_idx];
                            let ptr_copy = ptr;
                            let base = ptr_copy.0;
                            for col in 0..row_idx {
                                while p < len && b[p].is_ascii_whitespace() {
                                    p += 1;
                                }
                                let t_start = p;
                                while p < len && !b[p].is_ascii_whitespace() {
                                    p += 1;
                                }
                                let bval = parse_fast_f64(&b[t_start..p])?;
                                // SAFETY: thread `row_idx` exclusively accesses column `row_idx` (col < row_idx).
                                unsafe {
                                    let slot = base.add(DistanceMatrix::upper_index(n, col, row_idx));
                                    let aval = *slot;
                                    if (aval - bval).abs() > 1e-12 {
                                        *slot = 0.5 * (aval + bval);
                                    }
                                }
                            }
                            Ok(())
                        })
                        .is_ok();

                if ok_all {
                    pos += n;
                    out.push(DistanceMatrix {
                        names: names_fast,
                        upper,
                    });
                    continue;
                }
            }
        }

        let mut names = Vec::with_capacity(n);
        let mut upper = vec![0.0f64; DistanceMatrix::upper_len(n)];
        let mut vals = Vec::with_capacity(n);

        for row_idx in 0..n {
            while pos < lines.len() && lines[pos].trim().is_empty() {
                pos += 1;
            }
            if pos >= lines.len() {
                return Err(format!(
                    "Unexpected EOF at row {} of {} in dataset {}.",
                    row_idx + 1,
                    n,
                    ds + 1
                ));
            }

            let expected = match shape {
                MatShape::Square => n,
                MatShape::LowerStrict => row_idx,
                MatShape::LowerDiag => row_idx + 1,
                MatShape::UpperStrict => n - 1 - row_idx,
                MatShape::UpperDiag => n - row_idx,
            };

            let line = lines[pos];
            pos += 1;
            let mut toks = line.split_whitespace();
            let name = toks
                .next()
                .ok_or_else(|| format!("Empty taxon line {} in dataset {}.", row_idx + 1, ds + 1))?;
            names.push(name.to_string());

            vals.clear();
            for t in toks {
                let v: f64 = t.parse().map_err(|_| {
                    format!(
                        "Invalid float '{}' in row {} ('{}') of dataset {}.",
                        t,
                        row_idx + 1,
                        name,
                        ds + 1
                    )
                })?;
                if !v.is_finite() {
                    return Err(format!(
                        "Non-finite distance '{}' in row {} of dataset {}.",
                        t,
                        row_idx + 1,
                        ds + 1
                    ));
                }
                vals.push(v);
            }

            while vals.len() < expected {
                while pos < lines.len() && lines[pos].trim().is_empty() {
                    pos += 1;
                }
                if pos >= lines.len() {
                    return Err(format!(
                        "Incomplete distance row {} ('{}') in dataset {}: expected {} values, got {}.",
                        row_idx + 1,
                        name,
                        ds + 1,
                        expected,
                        vals.len()
                    ));
                }
                for t in lines[pos].split_whitespace() {
                    let v: f64 = t.parse().map_err(|_| {
                        format!(
                            "Invalid continuation float '{}' in row {} of dataset {}.",
                            t,
                            row_idx + 1,
                            ds + 1
                        )
                    })?;
                    if !v.is_finite() {
                        return Err(format!(
                            "Non-finite distance '{}' in row {} of dataset {}.",
                            t,
                            row_idx + 1,
                            ds + 1
                        ));
                    }
                    vals.push(v);
                }
                pos += 1;
            }

            if vals.len() != expected {
                return Err(format!(
                    "Row {} ('{}') in dataset {} has {} values, expected {}.",
                    row_idx + 1,
                    name,
                    ds + 1,
                    vals.len(),
                    expected
                ));
            }

            match shape {
                MatShape::Square => {
                    for j in 0..row_idx {
                        let idx = DistanceMatrix::upper_index(n, j, row_idx);
                        let a = upper[idx];
                        let b = vals[j];
                        if (a - b).abs() > 1e-12 {
                            upper[idx] = 0.5 * (a + b);
                        }
                    }
                    let row_off = DistanceMatrix::upper_row_offset(n, row_idx);
                    for j in (row_idx + 1)..n {
                        upper[row_off + (j - row_idx - 1)] = vals[j];
                    }
                }
                MatShape::LowerStrict | MatShape::LowerDiag => {
                    for j in 0..row_idx {
                        upper[DistanceMatrix::upper_index(n, j, row_idx)] = vals[j];
                    }
                }
                MatShape::UpperStrict => {
                    let row_off = DistanceMatrix::upper_row_offset(n, row_idx);
                    upper[row_off..row_off + (n - 1 - row_idx)].copy_from_slice(&vals);
                }
                MatShape::UpperDiag => {
                    let row_off = DistanceMatrix::upper_row_offset(n, row_idx);
                    upper[row_off..row_off + (n - 1 - row_idx)].copy_from_slice(&vals[1..]);
                }
            }
        }

        out.push(DistanceMatrix { names, upper });
    }

    Ok(out)
}

/// Parse `n_datasets` PHYLIP (interleaved or sequential) or FASTA alignments.
pub fn parse_alignments(content: &str, n_datasets: usize) -> Result<Vec<Alignment>, String> {
    let trimmed = content.trim_start();
    if trimmed.starts_with('>') {
        if n_datasets != 1 {
            return Err("FASTA input supports only a single dataset (-D 1).".to_string());
        }
        return Ok(vec![parse_fasta(content)?]);
    }

    let lines: Vec<&str> = content.lines().collect();
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(n_datasets);

    for ds in 0..n_datasets {
        while pos < lines.len() && lines[pos].trim().is_empty() {
            pos += 1;
        }
        if pos >= lines.len() {
            return Err(format!(
                "Unexpected EOF while reading alignment dataset {} of {}.",
                ds + 1,
                n_datasets
            ));
        }

        let hdr: Vec<&str> = lines[pos].split_whitespace().collect();
        if hdr.len() < 2 {
            return Err(format!(
                "Invalid PHYLIP alignment header '{}' in dataset {}.",
                lines[pos].trim(),
                ds + 1
            ));
        }
        let n_taxa: usize = hdr[0].parse().map_err(|_| {
            format!(
                "Invalid taxon count '{}' in alignment dataset {}.",
                hdr[0],
                ds + 1
            )
        })?;
        let seq_len: usize = hdr[1].parse().map_err(|_| {
            format!(
                "Invalid sequence length '{}' in alignment dataset {}.",
                hdr[1],
                ds + 1
            )
        })?;
        if n_taxa < 2 || seq_len == 0 {
            return Err(format!(
                "Invalid alignment dimensions {} x {} in dataset {}.",
                n_taxa,
                seq_len,
                ds + 1
            ));
        }
        pos += 1;

        let mut names = Vec::with_capacity(n_taxa);
        let mut seqs: Vec<Vec<u8>> = (0..n_taxa).map(|_| Vec::with_capacity(seq_len)).collect();

        // Read the first block of n_taxa lines (or full sequential taxa).
        // Detect sequential vs interleaved:
        // Read first taxon line. If its sequence chars < seq_len, peek the next non-empty line:
        // If we can read n_taxa lines each having a name + sequence snippet of similar length, it's interleaved;
        // if subsequent lines have no name (only sequence chars) until taxon 0 reaches seq_len, it's sequential!
        while pos < lines.len() && lines[pos].trim().is_empty() {
            pos += 1;
        }
        if pos >= lines.len() {
            return Err(format!("Empty alignment body in dataset {}.", ds + 1));
        }

        let (name0, seq0_part) = split_phylip_name_seq(lines[pos], seq_len)?;
        let first_len = seq0_part.len();

        // Check if single-line per taxon (first_len == seq_len)
        if first_len == seq_len {
            names.push(name0);
            seqs[0].extend_from_slice(&seq0_part);
            pos += 1;
            for t in 1..n_taxa {
                while pos < lines.len() && lines[pos].trim().is_empty() {
                    pos += 1;
                }
                if pos >= lines.len() {
                    return Err(format!(
                        "Unexpected EOF reading taxon {} of {} in dataset {}.",
                        t + 1,
                        n_taxa,
                        ds + 1
                    ));
                }
                let (nm, sq) = split_phylip_name_seq(lines[pos], seq_len)?;
                if sq.len() != seq_len {
                    return Err(format!(
                        "Taxon '{}' has length {}, expected {} in dataset {}.",
                        nm,
                        sq.len(),
                        seq_len,
                        ds + 1
                    ));
                }
                names.push(nm);
                seqs[t].extend_from_slice(&sq);
                pos += 1;
            }
        } else {
            // Distinguish sequential vs interleaved:
            // Try reading n_taxa consecutive non-empty lines and see if they all have the same chunk length as line 0
            // and if line 1 starts with a taxon name (not pure continuation of taxon 0).
            let mut look = pos + 1;
            while look < lines.len() && lines[look].trim().is_empty() {
                look += 1;
            }
            let is_sequential = if look < lines.len() {
                // In sequential format, continuation lines for taxon 0 either have leading whitespace or contain
                // only sequence characters with no separate name column, AND taxon 0 reaches seq_len before taxon 1.
                // Check if counting pure sequence chars on lines[pos+1..] reaches seq_len with a single token/no new name.
                let next_line = lines[look];
                let next_trimmed = next_line.trim();
                let next_has_space = next_trimmed.contains(char::is_whitespace);
                // If line 0 had a whitespace gap separating name from seq, and line 1 has NO whitespace and its
                // non-space chars + first_len <= seq_len, it's sequential; OR if n_taxa lines don't all start with names.
                let mut can_be_interleaved = true;
                let mut p_chk = pos;
                let mut chunk_lens = Vec::with_capacity(n_taxa);
                for _ in 0..n_taxa {
                    while p_chk < lines.len() && lines[p_chk].trim().is_empty() {
                        p_chk += 1;
                    }
                    if p_chk >= lines.len() {
                        can_be_interleaved = false;
                        break;
                    }
                    if let Ok((_, sq)) = split_phylip_name_seq(lines[p_chk], seq_len) {
                        chunk_lens.push(sq.len());
                    } else {
                        can_be_interleaved = false;
                        break;
                    }
                    p_chk += 1;
                }
                if can_be_interleaved
                    && chunk_lens.len() == n_taxa
                    && chunk_lens.iter().all(|&l| l == first_len && l > 0)
                {
                    // Could still be sequential if chunk_lens happen to equal first_len; check if line after first block is blank or continuation
                    let mut p_after = p_chk;
                    let saw_blank = p_after < lines.len() && lines[p_after].trim().is_empty();
                    while p_after < lines.len() && lines[p_after].trim().is_empty() {
                        p_after += 1;
                    }
                    if saw_blank {
                        false // interleaved blocks separated by blank line
                    } else if !next_has_space && first_len < seq_len {
                        true
                    } else {
                        false
                    }
                } else {
                    true
                }
            } else {
                false
            };

            if is_sequential {
                for t in 0..n_taxa {
                    while pos < lines.len() && lines[pos].trim().is_empty() {
                        pos += 1;
                    }
                    if pos >= lines.len() {
                        return Err(format!(
                            "Unexpected EOF reading sequential taxon {} in dataset {}.",
                            t + 1,
                            ds + 1
                        ));
                    }
                    let (nm, sq) = split_phylip_name_seq(lines[pos], seq_len)?;
                    names.push(nm);
                    seqs[t].extend_from_slice(&sq);
                    pos += 1;
                    while seqs[t].len() < seq_len {
                        while pos < lines.len() && lines[pos].trim().is_empty() {
                            pos += 1;
                        }
                        if pos >= lines.len() {
                            return Err(format!(
                                "Incomplete sequential taxon '{}' ({}/{}) in dataset {}.",
                                names[t],
                                seqs[t].len(),
                                seq_len,
                                ds + 1
                            ));
                        }
                        append_seq_chars(lines[pos], &mut seqs[t]);
                        pos += 1;
                    }
                    if seqs[t].len() != seq_len {
                        return Err(format!(
                            "Sequential taxon '{}' has {} chars, expected {} in dataset {}.",
                            names[t],
                            seqs[t].len(),
                            seq_len,
                            ds + 1
                        ));
                    }
                }
            } else {
                // Interleaved PHYLIP
                for t in 0..n_taxa {
                    while pos < lines.len() && lines[pos].trim().is_empty() {
                        pos += 1;
                    }
                    if pos >= lines.len() {
                        return Err(format!(
                            "Unexpected EOF reading interleaved taxon {} in dataset {}.",
                            t + 1,
                            ds + 1
                        ));
                    }
                    let (nm, sq) = split_phylip_name_seq(lines[pos], seq_len)?;
                    names.push(nm);
                    seqs[t].extend_from_slice(&sq);
                    pos += 1;
                }
                while seqs[0].len() < seq_len {
                    for t in 0..n_taxa {
                        while pos < lines.len() && lines[pos].trim().is_empty() {
                            pos += 1;
                        }
                        if pos >= lines.len() {
                            return Err(format!(
                                "Incomplete interleaved block at taxon '{}' ({}/{}) in dataset {}.",
                                names[t],
                                seqs[t].len(),
                                seq_len,
                                ds + 1
                            ));
                        }
                        append_seq_chars(lines[pos], &mut seqs[t]);
                        pos += 1;
                    }
                }
                for t in 0..n_taxa {
                    if seqs[t].len() != seq_len {
                        return Err(format!(
                            "Interleaved taxon '{}' has {} chars, expected {} in dataset {}.",
                            names[t],
                            seqs[t].len(),
                            seq_len,
                            ds + 1
                        ));
                    }
                }
            }
        }

        out.push(Alignment {
            names,
            seqs,
            seq_len,
        });
    }

    Ok(out)
}

fn split_phylip_name_seq(line: &str, expected_len: usize) -> Result<(String, Vec<u8>), String> {
    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
    if trimmed.trim().is_empty() {
        return Err("Unexpected blank line where taxon sequence was expected.".to_string());
    }
    // Relaxed PHYLIP: first whitespace splits name from sequence.
    // Strict 10-char PHYLIP fallback: if there is no whitespace in the first 10 chars and line.len() > 10.
    let bytes = trimmed.as_bytes();
    let mut first_ws = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_whitespace() {
            first_ws = Some(i);
            break;
        }
    }

    let (name_raw, seq_raw) = match first_ws {
        Some(ws_pos) if ws_pos > 0 => (&trimmed[..ws_pos], &trimmed[ws_pos..]),
        None if trimmed.len() > 10 => (&trimmed[..10], &trimmed[10..]),
        _ => {
            // Leading whitespace? Trim leading spaces then split.
            let t = trimmed.trim_start();
            match t.find(char::is_whitespace) {
                Some(p) => (&t[..p], &t[p..]),
                None if t.len() > 10 => (&t[..10], &t[10..]),
                None => return Err(format!("Cannot split taxon name and sequence in line '{}'.", trimmed)),
            }
        }
    };

    let mut seq = Vec::with_capacity(expected_len.min(seq_raw.len()));
    append_seq_chars(seq_raw, &mut seq);
    Ok((name_raw.trim().to_string(), seq))
}

#[inline]
fn append_seq_chars(s: &str, dst: &mut Vec<u8>) {
    for &b in s.as_bytes() {
        if !b.is_ascii_whitespace() && !b.is_ascii_digit() {
            dst.push(b.to_ascii_uppercase());
        }
    }
}

fn parse_fasta(content: &str) -> Result<Alignment, String> {
    let mut names = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(hdr) = t.strip_prefix('>') {
            let nm = hdr
                .split_whitespace()
                .next()
                .ok_or_else(|| "Empty FASTA sequence header.".to_string())?;
            names.push(nm.to_string());
            seqs.push(Vec::new());
        } else {
            let cur = seqs
                .last_mut()
                .ok_or_else(|| "Sequence data before first FASTA '>' header.".to_string())?;
            append_seq_chars(t, cur);
        }
    }
    if names.len() < 2 {
        return Err("FASTA alignment must contain at least 2 sequences.".to_string());
    }
    let seq_len = seqs[0].len();
    if seq_len == 0 {
        return Err("FASTA alignment has zero-length sequences.".to_string());
    }
    for (i, s) in seqs.iter().enumerate() {
        if s.len() != seq_len {
            return Err(format!(
                "FASTA sequence '{}' has length {}, expected {}.",
                names[i],
                s.len(),
                seq_len
            ));
        }
    }
    Ok(Alignment {
        names,
        seqs,
        seq_len,
    })
}

/// Write a PHYLIP square distance matrix with exact FastME formatting.
pub fn write_distance_matrix(
    path: &Path,
    mat: &DistanceMatrix,
    precision: usize,
    append: bool,
) -> Result<(), String> {
    let file = open_out_file(path, append)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    let n = mat.n();
    writeln!(w, "{}", n).map_err(|e| format!("Failed writing matrix '{}': {}", path.display(), e))?;
    for i in 0..n {
        write!(w, "{:<10}", mat.names[i])
            .map_err(|e| format!("Failed writing matrix '{}': {}", path.display(), e))?;
        for j in 0..n {
            let val = mat.get(i, j);
            let v = if val.abs() < 1e-15 { 0.0 } else { val };
            write!(w, " {:.* } ", precision, v)
                .map_err(|e| format!("Failed writing matrix '{}': {}", path.display(), e))?;
        }
        writeln!(w).map_err(|e| format!("Failed writing matrix '{}': {}", path.display(), e))?;
    }
    writeln!(w).map_err(|e| format!("Failed writing matrix '{}': {}", path.display(), e))?;
    w.flush()
        .map_err(|e| format!("Failed flushing matrix '{}': {}", path.display(), e))
}

pub fn open_out_file(path: &Path, append: bool) -> Result<File, String> {
    let res = if append {
        OpenOptions::new().create(true).append(true).open(path)
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
    };
    res.map_err(|e| format!("Cannot open output file '{}': {}", path.display(), e))
}

/// Write a summary info file matching FastME 2.1.5 style.
pub fn write_info_file(
    path: &Path,
    opts: &Options,
    dataset_logs: &[String],
    append: bool,
) -> Result<(), String> {
    let file = open_out_file(path, append)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "\n - fastme-fast 0.1.0 (FastME 2.1.5 compatible) -\n")
        .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "-------------------------------------------------------------------------------"
    )
    .map_err(|e| e.to_string())?;
    writeln!(w, "Settings for this run:\n").map_err(|e| e.to_string())?;
    match opts.data_type {
        DataType::Matrix => {
            writeln!(w, "  I                                      Input data type  Matrix")
                .map_err(|e| e.to_string())?;
        }
        DataType::Dna(m) => {
            writeln!(w, "  I                                      Input data type  DNA")
                .map_err(|e| e.to_string())?;
            writeln!(
                w,
                "  E                                   evolutionary model  {}",
                m.name()
            )
            .map_err(|e| e.to_string())?;
            match opts.gamma_alpha {
                Some(a) => writeln!(
                    w,
                    "  G                    Gamma rate variation across sites  yes (alpha = {:.4})",
                    a
                ),
                None => writeln!(
                    w,
                    "  G                    Gamma rate variation across sites  no"
                ),
            }
            .map_err(|e| e.to_string())?;
            writeln!(
                w,
                "  R                              Remove sites with gaps   {}",
                if opts.remove_gap { "yes" } else { "no" }
            )
            .map_err(|e| e.to_string())?;
        }
        DataType::Protein(m) => {
            writeln!(w, "  I                                      Input data type  Protein")
                .map_err(|e| e.to_string())?;
            writeln!(
                w,
                "  E                                   evolutionary model  {}",
                m.name()
            )
            .map_err(|e| e.to_string())?;
            match opts.gamma_alpha {
                Some(a) => writeln!(
                    w,
                    "  G                    Gamma rate variation across sites  yes (alpha = {:.4})",
                    a
                ),
                None => writeln!(
                    w,
                    "  G                    Gamma rate variation across sites  no"
                ),
            }
            .map_err(|e| e.to_string())?;
            writeln!(
                w,
                "  R                              Remove sites with gaps   {}",
                if opts.remove_gap { "yes" } else { "no" }
            )
            .map_err(|e| e.to_string())?;
        }
    }
    writeln!(
        w,
        "  D                                   Number of datasets  {}",
        opts.datasets
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "  M                         Initial tree building method  {}",
        if opts.user_tree.is_some() {
            "User"
        } else {
            opts.method.name()
        }
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "  N                                   NNI postprocessing  {}",
        opts.nni.name()
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "  S                                   SPR postprocessing  {}",
        if opts.spr { "yes" } else { "no" }
    )
    .map_err(|e| e.to_string())?;
    if opts.bootstrap > 0 {
        writeln!(
            w,
            "  B                                 Bootstrap replicates  {}",
            opts.bootstrap
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(
        w,
        "\n-------------------------------------------------------------------------------"
    )
    .map_err(|e| e.to_string())?;
    for (idx, log) in dataset_logs.iter().enumerate() {
        writeln!(w, "Dataset {}", idx + 1).map_err(|e| e.to_string())?;
        if !log.is_empty() {
            write!(w, "{}", log).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

/// Parsed raw Newick tree node before converting to unrooted `Tree`.
#[derive(Debug)]
pub struct NewickNode {
    pub label: Option<String>,
    pub length: Option<f64>,
    pub children: Vec<NewickNode>,
}

/// Parse one or more Newick trees from a file string.
pub fn parse_newick_trees(content: &str) -> Result<Vec<NewickNode>, String> {
    let bytes = content.as_bytes();
    let mut pos = 0usize;
    let mut trees = Vec::new();
    while pos < bytes.len() {
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }
        let node = parse_newick_subtree(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b';' {
            return Err("Malformed Newick tree: missing ';' terminator.".to_string());
        }
        pos += 1;
        trees.push(node);
    }
    if trees.is_empty() {
        return Err("User tree file contains no Newick trees.".to_string());
    }
    Ok(trees)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_newick_subtree(b: &[u8], pos: &mut usize) -> Result<NewickNode, String> {
    skip_ws(b, pos);
    let mut children = Vec::new();
    if *pos < b.len() && b[*pos] == b'(' {
        *pos += 1;
        loop {
            children.push(parse_newick_subtree(b, pos)?);
            skip_ws(b, pos);
            if *pos >= b.len() {
                return Err("Malformed Newick tree: unclosed '('.".to_string());
            }
            if b[*pos] == b',' {
                *pos += 1;
            } else if b[*pos] == b')' {
                *pos += 1;
                break;
            } else {
                return Err(format!(
                    "Malformed Newick tree: expected ',' or ')' at byte {}.",
                    *pos
                ));
            }
        }
    }
    skip_ws(b, pos);
    let start = *pos;
    while *pos < b.len()
        && !matches!(b[*pos], b':' | b',' | b')' | b';' | b'(')
        && !b[*pos].is_ascii_whitespace()
    {
        *pos += 1;
    }
    let label = if *pos > start {
        Some(String::from_utf8_lossy(&b[start..*pos]).to_string())
    } else {
        None
    };
    skip_ws(b, pos);
    let mut length = None;
    if *pos < b.len() && b[*pos] == b':' {
        *pos += 1;
        skip_ws(b, pos);
        let lstart = *pos;
        while *pos < b.len()
            && !matches!(b[*pos], b',' | b')' | b';')
            && !b[*pos].is_ascii_whitespace()
        {
            *pos += 1;
        }
        let s = String::from_utf8_lossy(&b[lstart..*pos]);
        let v: f64 = s
            .parse()
            .map_err(|_| format!("Invalid Newick branch length '{}'.", s))?;
        length = Some(v);
    }
    Ok(NewickNode {
        label,
        length,
        children,
    })
}

pub fn build_name_index(names: &[String]) -> Result<HashMap<String, usize>, String> {
    let mut map = HashMap::with_capacity(names.len());
    for (i, nm) in names.iter().enumerate() {
        if map.insert(nm.clone(), i).is_some() {
            return Err(format!("Duplicate taxon name '{}'.", nm));
        }
    }
    Ok(map)
}

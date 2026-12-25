//! FASTA / depth file input parsing and MetaBAT 2 compatible output writers.

use crate::cli::Config;
use crate::gzip::read_file_maybe_gzip;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Contig {
    pub name: String,
    pub header: String,
    pub seq: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct DepthTable {
    pub n_samples: usize,
    /// Map from contig name -> (means, vars) of length n_samples
    pub by_name: HashMap<String, (Vec<f32>, Vec<f32>)>,
}

fn push_fasta_line(
    line: &[u8],
    saw_header: &mut bool,
    cur_name: &mut Option<String>,
    cur_header: &mut String,
    cur_seq: &mut Vec<u8>,
    contigs: &mut Vec<Contig>,
) -> Result<(), String> {
    let line = match line.last() {
        Some(&b'\n') => &line[..line.len() - 1],
        _ => line,
    };
    let line = match line.last() {
        Some(&b'\r') => &line[..line.len() - 1],
        _ => line,
    };
    if line.is_empty() {
        return Ok(());
    }
    if line[0] == b'>' {
        *saw_header = true;
        if let Some(name) = cur_name.take() {
            contigs.push(Contig {
                name,
                header: std::mem::take(cur_header),
                seq: std::mem::take(cur_seq),
            });
        }
        let hdr = String::from_utf8_lossy(&line[1..]).trim().to_string();
        let name = hdr.split_whitespace().next().unwrap_or("").to_string();
        if name.is_empty() {
            return Err("Malformed FASTA: empty contig name after '>'".to_string());
        }
        *cur_name = Some(name);
        *cur_header = hdr;
    } else {
        if !*saw_header {
            return Err("Malformed FASTA: sequence data before first '>' header".to_string());
        }
        cur_seq.extend_from_slice(line);
    }
    Ok(())
}

pub fn read_fasta(path: &Path) -> Result<Vec<Contig>, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("Failed to read FASTA {}: {e}", path.display()))?;
    let mut magic = [0u8; 2];
    let n_read = f
        .read(&mut magic)
        .map_err(|e| format!("Failed to read FASTA {}: {e}", path.display()))?;
    if n_read == 0 {
        return Err(format!("Empty FASTA input file: {}", path.display()));
    }

    let mut contigs = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_header = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut saw_header = false;

    if n_read == 2 && magic[0] == 0x1F && magic[1] == 0x8B {
        drop(f);
        let bytes = read_file_maybe_gzip(path)
            .map_err(|e| format!("Failed to read FASTA {}: {e}", path.display()))?;
        if bytes.is_empty() {
            return Err(format!("Empty FASTA input file: {}", path.display()));
        }
        for line in bytes.split(|&b| b == b'\n') {
            push_fasta_line(
                line,
                &mut saw_header,
                &mut cur_name,
                &mut cur_header,
                &mut cur_seq,
                &mut contigs,
            )?;
        }
    } else {
        // Stream plain FASTA line-by-line so peak RSS never holds raw file + parsed contigs at once.
        let mut reader = BufReader::with_capacity(256 * 1024, f);
        let mut line_buf = Vec::with_capacity(4096);
        line_buf.extend_from_slice(&magic[..n_read]);
        if line_buf.last() != Some(&b'\n') {
            reader
                .read_until(b'\n', &mut line_buf)
                .map_err(|e| format!("Failed to read FASTA {}: {e}", path.display()))?;
        }
        push_fasta_line(
            &line_buf,
            &mut saw_header,
            &mut cur_name,
            &mut cur_header,
            &mut cur_seq,
            &mut contigs,
        )?;
        loop {
            line_buf.clear();
            let got = reader
                .read_until(b'\n', &mut line_buf)
                .map_err(|e| format!("Failed to read FASTA {}: {e}", path.display()))?;
            if got == 0 {
                break;
            }
            push_fasta_line(
                &line_buf,
                &mut saw_header,
                &mut cur_name,
                &mut cur_header,
                &mut cur_seq,
                &mut contigs,
            )?;
        }
    }

    if let Some(name) = cur_name {
        contigs.push(Contig {
            name,
            header: cur_header,
            seq: cur_seq,
        });
    }

    if contigs.is_empty() {
        return Err(format!("No FASTA records found in {}", path.display()));
    }
    Ok(contigs)
}

/// Compute effective per-sample variance with Poisson floor and modest 5% mapping/GC CV floor.
#[inline]
pub fn effective_sample_var(mean: f32, raw_var: f32) -> f32 {
    let base = raw_var.max(mean).max(1.0);
    let rel = 0.05f32 * mean;
    base + rel * rel
}

pub fn read_depth_file(path: &Path, cv_ext: bool) -> Result<DepthTable, String> {
    let bytes = read_file_maybe_gzip(path)
        .map_err(|e| format!("Failed to read depth file {}: {e}", path.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("Depth file {} is not valid UTF-8: {e}", path.display()))?;

    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines
        .next()
        .ok_or_else(|| format!("Empty depth file: {}", path.display()))?;
    let hdr_cols: Vec<&str> = header.split('\t').collect();

    let n_samples = if cv_ext {
        if hdr_cols.len() < 2 {
            return Err(format!(
                "Malformed --cvExt depth file {}: expected >= 2 tab-separated columns",
                path.display()
            ));
        }
        hdr_cols.len() - 1
    } else {
        if hdr_cols.len() < 5 || !(hdr_cols.len() - 3).is_multiple_of(2) {
            return Err(format!(
                "Malformed depth file {}: expected contigName, contigLen, totalAvgDepth, and (mean, var) pairs (got {} columns)",
                path.display(),
                hdr_cols.len()
            ));
        }
        (hdr_cols.len() - 3) / 2
    };

    let est_rows = (text.len() / 64).max(16);
    let mut by_name = HashMap::with_capacity(est_rows);
    for (line_no, line) in lines.enumerate() {
        let mut cols = line.split('\t');
        let name = cols
            .next()
            .ok_or_else(|| format!("Malformed depth line {}: empty line", line_no + 2))?
            .trim()
            .to_string();
        if cv_ext {
            let mut means = Vec::with_capacity(n_samples);
            let mut vars = Vec::with_capacity(n_samples);
            for s in 0..n_samples {
                let raw = cols.next().ok_or_else(|| {
                    format!(
                        "Malformed --cvExt depth line {}: expected {} columns, got {}",
                        line_no + 2,
                        1 + n_samples,
                        1 + s
                    )
                })?;
                let m = raw.trim().parse::<f32>().map_err(|_| {
                    format!(
                        "Invalid float '{}' in depth file line {} col {}",
                        raw,
                        line_no + 2,
                        2 + s
                    )
                })?;
                if !m.is_finite() || m < 0.0 {
                    return Err(format!(
                        "Negative or non-finite coverage in depth file line {}",
                        line_no + 2
                    ));
                }
                means.push(m);
                // In --cvExt mode no variance column exists; model mild overdispersion (1.5*m) + floor
                vars.push(effective_sample_var(m, 1.5 * m));
            }
            by_name.insert(name, (means, vars));
        } else {
            // Skip contigLen and totalAvgDepth
            if cols.next().is_none() || cols.next().is_none() {
                return Err(format!(
                    "Malformed depth line {}: expected {} columns",
                    line_no + 2,
                    3 + 2 * n_samples
                ));
            }
            let mut means = Vec::with_capacity(n_samples);
            let mut vars = Vec::with_capacity(n_samples);
            for s in 0..n_samples {
                let raw_m = cols.next().ok_or_else(|| {
                    format!(
                        "Malformed depth line {}: expected {} columns, got {}",
                        line_no + 2,
                        3 + 2 * n_samples,
                        3 + 2 * s
                    )
                })?;
                let raw_v = cols.next().ok_or_else(|| {
                    format!(
                        "Malformed depth line {}: expected {} columns, got {}",
                        line_no + 2,
                        3 + 2 * n_samples,
                        4 + 2 * s
                    )
                })?;
                let m = raw_m.trim().parse::<f32>().map_err(|_| {
                    format!(
                        "Invalid mean float '{}' in depth file line {}",
                        raw_m,
                        line_no + 2
                    )
                })?;
                let v = raw_v.trim().parse::<f32>().map_err(|_| {
                    format!(
                        "Invalid var float '{}' in depth file line {}",
                        raw_v,
                        line_no + 2
                    )
                })?;
                if !m.is_finite() || m < 0.0 || !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "Negative or non-finite depth/variance in line {}",
                        line_no + 2
                    ));
                }
                means.push(m);
                vars.push(effective_sample_var(m, v));
            }
            by_name.insert(name, (means, vars));
        }
    }

    Ok(DepthTable { n_samples, by_name })
}

fn write_fasta_record<W: Write>(w: &mut W, contig: &Contig) -> std::io::Result<()> {
    w.write_all(b">")?;
    w.write_all(contig.header.as_bytes())?;
    w.write_all(b"\n")?;
    for chunk in contig.seq.chunks(80) {
        w.write_all(chunk)?;
        w.write_all(b"\n")?;
    }
    Ok(())
}

pub struct OutputSummary {
    pub num_bins: usize,
    pub total_binned_bases: usize,
    pub binned_large_bases: usize,
    pub binned_small_bases: usize,
}

/// Write MetaBAT 2 compatible output files:
/// - `<outFile>.1.fa` .. `<outFile>.K.fa` (or `<outFile>.1` .. `<outFile>.K` with `-l`)
/// - `<outFile>` tab-separated cluster membership matrix when `--saveCls`
/// - `<outFile>.unbinned.fa` (or `.unbinned` with `-l`) when `--unbinned`
/// - `<outFile>.tooShort.fa` / `<outFile>.lowDepth.fa` when `--unbinned` and such contigs exist
pub fn write_outputs(
    cfg: &Config,
    contigs: &[Contig],
    contig_bin: &[usize],
    is_too_short: &[bool],
    is_low_depth: &[bool],
    num_bins: usize,
) -> Result<OutputSummary, String> {
    if let Some(parent) = cfg.out_file.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create output directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }

    let base = cfg.out_file.to_string_lossy();
    let mut bin_members: Vec<Vec<usize>> = vec![Vec::new(); num_bins + 1];
    let mut total_binned_bases = 0usize;
    let mut binned_large_bases = 0usize;
    let mut binned_small_bases = 0usize;

    for (idx, &b) in contig_bin.iter().enumerate() {
        if b > 0 && b <= num_bins {
            bin_members[b].push(idx);
            let clen = contigs[idx].seq.len();
            total_binned_bases += clen;
            if clen >= cfg.min_contig {
                binned_large_bases += clen;
            } else {
                binned_small_bases += clen;
            }
        }
    }

    if !cfg.no_bin_out {
        for (b, members) in bin_members.iter().enumerate().take(num_bins + 1).skip(1) {
            let path = if cfg.only_label {
                format!("{base}.{b}")
            } else {
                format!("{base}.{b}.fa")
            };
            let f = File::create(&path)
                .map_err(|e| format!("Failed to create bin file {path}: {e}"))?;
            let mut w = BufWriter::with_capacity(256 * 1024, f);
            for &idx in members {
                if cfg.only_label {
                    writeln!(w, "{}", contigs[idx].name)
                        .map_err(|e| format!("Write error on {path}: {e}"))?;
                } else {
                    write_fasta_record(&mut w, &contigs[idx])
                        .map_err(|e| format!("Write error on {path}: {e}"))?;
                }
            }
            w.flush().map_err(|e| format!("Flush error on {path}: {e}"))?;
        }
    }

    if cfg.save_cls {
        let path = base.to_string();
        let f = File::create(&path)
            .map_err(|e| format!("Failed to create saveCls file {path}: {e}"))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        for (idx, c) in contigs.iter().enumerate() {
            if is_too_short[idx] || is_low_depth[idx] {
                continue;
            }
            writeln!(w, "{}\t{}", c.name, contig_bin[idx])
                .map_err(|e| format!("Write error on {path}: {e}"))?;
        }
        w.flush().map_err(|e| format!("Flush error on {path}: {e}"))?;
    }

    if cfg.unbinned {
        let mut unbinned_ids = Vec::new();
        let mut too_short_ids = Vec::new();
        let mut low_depth_ids = Vec::new();

        for idx in 0..contigs.len() {
            if contig_bin[idx] == 0 {
                if is_too_short[idx] {
                    too_short_ids.push(idx);
                } else if is_low_depth[idx] {
                    low_depth_ids.push(idx);
                } else {
                    unbinned_ids.push(idx);
                }
            }
        }

        let write_group = |suffix: &str, ids: &[usize]| -> Result<(), String> {
            if ids.is_empty() {
                return Ok(());
            }
            let path = if cfg.only_label {
                format!("{base}.{suffix}")
            } else {
                format!("{base}.{suffix}.fa")
            };
            let f = File::create(&path)
                .map_err(|e| format!("Failed to create {path}: {e}"))?;
            let mut w = BufWriter::with_capacity(256 * 1024, f);
            for &idx in ids {
                if cfg.only_label {
                    writeln!(w, "{}", contigs[idx].name)
                        .map_err(|e| format!("Write error on {path}: {e}"))?;
                } else {
                    write_fasta_record(&mut w, &contigs[idx])
                        .map_err(|e| format!("Write error on {path}: {e}"))?;
                }
            }
            w.flush().map_err(|e| format!("Flush error on {path}: {e}"))?;
            Ok(())
        };

        write_group("unbinned", &unbinned_ids)?;
        write_group("tooShort", &too_short_ids)?;
        write_group("lowDepth", &low_depth_ids)?;
    }

    Ok(OutputSummary {
        num_bins,
        total_binned_bases,
        binned_large_bases,
        binned_small_bases,
    })
}

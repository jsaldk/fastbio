use crate::fasta::{revcomp_ascii, Contig};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub const BARRNAP_VERSION: &str = "0.9";

/// Expected rRNA gene lengths matching Barrnap 0.9 `%LENG` table exactly.
pub fn expected_gene_len(gene: &str) -> Option<usize> {
    match gene {
        "5S_rRNA" => Some(119),
        "16S_rRNA" => Some(1585),
        "23S_rRNA" => Some(3232),
        "5_8S_rRNA" => Some(156),
        "18S_rRNA" => Some(1869),
        "28S_rRNA" => Some(2912),
        "12S_rRNA" => Some(954),
        _ => None,
    }
}

pub const BARRNAP_MAXLEN: usize = 3878; // int(1.2 * 3232)

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Hit {
    pub model_idx: usize,
    pub gene: String,
    pub contig_idx: usize,
    pub seqid: String,
    /// 1-based inclusive start coordinate on forward strand
    pub begin: usize,
    /// 1-based inclusive end coordinate on forward strand
    pub end: usize,
    pub strand: char, // '+' or '-'
    pub score_bits: f64,
    pub bias_bits: f64,
    pub evalue: f64,
    pub hmm_from: usize,
    pub hmm_to: usize,
    pub env_from: usize,
    pub env_to: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct GffFeature {
    pub seqid: String,
    pub begin: usize,
    pub end: usize,
    pub evalue_str: String,
    pub strand: char,
    pub tags: String,
    pub contig_idx: usize,
    pub gene: String,
    pub model_idx: usize,
    pub score_bits: f64,
}

/// Format E-value matching nhmmer's `%9.2g` (trimmed) exactly.
pub fn format_evalue(ev: f64) -> String {
    if ev == 0.0 || ev < 1e-308 {
        return "0".to_string();
    }
    // Emulate C printf("%.2g", ev)
    if ev >= 1e-4 && ev < 100.0 {
        let s = format!("{:.1e}", ev);
        // Convert scientific to %.2g form
        let v: f64 = s.parse().unwrap_or(ev);
        if v >= 10.0 {
            format!("{:.0}", v)
        } else if v >= 1.0 {
            let t = format!("{:.1}", v);
            t.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            // Find leading significant digits
            let exp = v.abs().log10().floor() as i32;
            let prec = (1 - exp).max(0) as usize;
            let t = format!("{:.*}", prec, v);
            t.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    } else {
        let s = format!("{:.1e}", ev);
        // Rust formats 6.5e-11 or 9.6e-7; C %.2g pads 1-digit exponent with leading 0 (e.g. 9.6e-07)!
        if let Some(pos) = s.find('e') {
            let mant = &s[..pos];
            let exp_part = &s[pos + 1..];
            let (sign, digits) = if let Some(rest) = exp_part.strip_prefix('-') {
                ("-", rest)
            } else if let Some(rest) = exp_part.strip_prefix('+') {
                ("+", rest)
            } else {
                ("+", exp_part)
            };
            let padded = if digits.len() == 1 {
                format!("0{}", digits)
            } else {
                digits.to_string()
            };
            let clean_mant = if mant.ends_with(".0") {
                &mant[..mant.len() - 2]
            } else {
                mant
            };
            format!("{}e{}{}", clean_mant, sign, padded)
        } else {
            s
        }
    }
}

pub fn filter_and_format_hits(
    hits: &[Hit],
    reject_frac: f64,
    lencutoff_frac: f64,
    quiet: bool,
) -> Result<(Vec<GffFeature>, Vec<GffFeature>), String> {
    let mut gff_feats = Vec::new();
    let mut bed_order = Vec::new();

    for h in hits {
        let exp_len = expected_gene_len(&h.gene)
            .ok_or_else(|| format!("Detected unknown gene '{}' in scan, aborting.", h.gene))?;

        let mut prod = h.gene.replace("_r", " ribosomal ").replace("5_8", "5.8");
        let len = h.end - h.begin + 1;
        let reject_nt = (reject_frac * (exp_len as f64)).floor() as usize;
        let cutoff_nt = (lencutoff_frac * (exp_len as f64)).floor() as usize;

        if len < reject_nt {
            if !quiet {
                eprintln!(
                    "[barrnap] Rejecting short {} nt predicted {}. Adjust via --reject option.",
                    len, h.gene
                );
            }
            continue;
        }

        let mut note = String::new();
        if len < cutoff_nt {
            let pct = (100 * len) / exp_len;
            note = format!("aligned only {} percent of the {}", pct, prod);
            prod.push_str(" (partial)");
        }

        if !quiet {
            eprintln!(
                "[barrnap] Found: {} {} L={}/{} {}..{} {} {}",
                h.gene, h.seqid, len, exp_len, h.begin, h.end, h.strand, prod
            );
        }

        let mut tags = format!("Name={};product={}", h.gene, prod);
        if !note.is_empty() {
            tags.push_str(";note=");
            tags.push_str(&note);
        }

        let feat = GffFeature {
            seqid: h.seqid.clone(),
            begin: h.begin,
            end: h.end,
            evalue_str: format_evalue(h.evalue),
            strand: h.strand,
            tags,
            contig_idx: h.contig_idx,
            gene: h.gene.clone(),
            model_idx: h.model_idx,
            score_bits: h.score_bits,
        };
        bed_order.push(feat.clone());
        gff_feats.push(feat);
    }

    // Sort GFF3 by seqid lexicographically, then start pos ascending (matching barrnap gff_sort)
    gff_feats.sort_by(|a, b| {
        a.seqid
            .cmp(&b.seqid)
            .then_with(|| a.begin.cmp(&b.begin))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.gene.cmp(&b.gene))
    });

    Ok((gff_feats, bed_order))
}

pub fn write_gff3(
    feats: &[GffFeature],
    raw_fasta: Option<&[u8]>,
) -> Result<(), String> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    writeln!(out, "##gff-version 3").map_err(|e| format!("Failed to write GFF3: {}", e))?;
    for f in feats {
        writeln!(
            out,
            "{}\tbarrnap:{}\trRNA\t{}\t{}\t{}\t{}\t.\t{}",
            f.seqid, BARRNAP_VERSION, f.begin, f.end, f.evalue_str, f.strand, f.tags
        )
        .map_err(|e| format!("Failed to write GFF3: {}", e))?;
    }
    if let Some(raw) = raw_fasta {
        writeln!(out, "##FASTA").map_err(|e| format!("Failed to write ##FASTA: {}", e))?;
        out.write_all(raw)
            .map_err(|e| format!("Failed to write FASTA body: {}", e))?;
    }
    out.flush()
        .map_err(|e| format!("Failed to flush GFF3 output: {}", e))
}

pub fn write_outseq(path: &Path, bed_feats: &[GffFeature], contigs: &[Contig]) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("Failed to create --outseq file {}: {}", path.display(), e))?;
    let mut out = BufWriter::new(file);

    for f in bed_feats {
        let contig = &contigs[f.contig_idx];
        let start0 = f.begin - 1;
        let end = f.end.min(contig.raw_seq.len());
        let slice = &contig.raw_seq[start0..end];
        writeln!(
            out,
            ">{}::{}:{}-{}({})",
            f.gene, f.seqid, start0, end, f.strand
        )
        .map_err(|e| format!("Failed to write --outseq header: {}", e))?;
        if f.strand == '-' {
            let rc = revcomp_ascii(slice);
            out.write_all(&rc)
                .map_err(|e| format!("Failed to write --outseq sequence: {}", e))?;
        } else {
            out.write_all(slice)
                .map_err(|e| format!("Failed to write --outseq sequence: {}", e))?;
        }
        writeln!(out).map_err(|e| format!("Failed to write --outseq newline: {}", e))?;
    }
    out.flush()
        .map_err(|e| format!("Failed to flush --outseq: {}", e))
}

// Exact Cufflinks v2.2.1 output writers:
//   transcripts.gtf
//   isoforms.fpkm_tracking
//   genes.fpkm_tracking

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TranscriptResult {
    pub chrom: String,
    pub strand: char,
    pub gene_id: String,
    pub transcript_id: String,
    pub exons: Vec<(u32, u32)>, // 0-based half-open
    pub length: u32,
    #[allow(dead_code)]
    pub eff_length: f64,
    pub coverage: f64,
    pub fpkm: f64,
    pub fpkm_conf_lo: f64,
    pub fpkm_conf_hi: f64,
    pub frac: f64,
    #[allow(dead_code)]
    pub expected_count: f64,
}

#[inline]
fn fmt_num(v: f64) -> String {
    if !v.is_finite() || v <= 0.0 || v < 1e-9 {
        "0".to_string()
    } else if v >= 1e6 {
        format!("{v:.2}")
    } else if v >= 1.0 {
        format!("{v:.4}")
    } else {
        format!("{v:.6}")
    }
}

pub fn write_outputs(out_dir: &Path, results: &[TranscriptResult]) -> io::Result<()> {
    fs::create_dir_all(out_dir)?;

    let mut sorted: Vec<&TranscriptResult> = results.iter().collect();
    sorted.sort_by(|a, b| {
        let sa = a.exons.first().map(|e| e.0).unwrap_or(0);
        let sb = b.exons.first().map(|e| e.0).unwrap_or(0);
        let ea = a.exons.last().map(|e| e.1).unwrap_or(0);
        let eb = b.exons.last().map(|e| e.1).unwrap_or(0);
        a.chrom
            .cmp(&b.chrom)
            .then_with(|| sa.cmp(&sb))
            .then_with(|| ea.cmp(&eb))
            .then_with(|| a.transcript_id.cmp(&b.transcript_id))
    });

    // 1. transcripts.gtf
    let gtf_path = out_dir.join("transcripts.gtf");
    let mut gtf = BufWriter::with_capacity(128 * 1024, File::create(gtf_path)?);
    for tx in &sorted {
        if tx.exons.is_empty() {
            continue;
        }
        let t_start = tx.exons.first().unwrap().0 + 1;
        let t_end = tx.exons.last().unwrap().1;
        let fpkm_s = fmt_num(tx.fpkm);
        let frac_s = fmt_num(tx.frac);
        let lo_s = fmt_num(tx.fpkm_conf_lo);
        let hi_s = fmt_num(tx.fpkm_conf_hi);
        let cov_s = fmt_num(tx.coverage);
        writeln!(
            gtf,
            "{}\tCufflinks\ttranscript\t{}\t{}\t1000\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\"; FPKM \"{}\"; frac \"{}\"; conf_lo \"{}\"; conf_hi \"{}\"; cov \"{}\";",
            tx.chrom, t_start, t_end, tx.strand, tx.gene_id, tx.transcript_id,
            fpkm_s, frac_s, lo_s, hi_s, cov_s
        )?;
        let iter: Box<dyn Iterator<Item = (usize, &(u32, u32))>> = if tx.strand == '-' {
            Box::new(tx.exons.iter().rev().enumerate())
        } else {
            Box::new(tx.exons.iter().enumerate())
        };
        for (i, (es, ee)) in iter {
            writeln!(
                gtf,
                "{}\tCufflinks\texon\t{}\t{}\t1000\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\"; exon_number \"{}\"; FPKM \"{}\"; frac \"{}\"; conf_lo \"{}\"; conf_hi \"{}\"; cov \"{}\";",
                tx.chrom, es + 1, ee, tx.strand, tx.gene_id, tx.transcript_id,
                i + 1, fpkm_s, frac_s, lo_s, hi_s, cov_s
            )?;
        }
    }
    gtf.flush()?;

    // 2. isoforms.fpkm_tracking
    let iso_path = out_dir.join("isoforms.fpkm_tracking");
    let mut iso = BufWriter::with_capacity(128 * 1024, File::create(iso_path)?);
    writeln!(
        iso,
        "tracking_id\tclass_code\tnearest_ref_id\tgene_id\tgene_short_name\ttss_id\tlocus\tlength\tcoverage\tFPKM\tFPKM_conf_lo\tFPKM_conf_hi\tFPKM_status"
    )?;
    for tx in &sorted {
        let start = tx.exons.first().map(|e| e.0).unwrap_or(0);
        let end = tx.exons.last().map(|e| e.1).unwrap_or(0);
        writeln!(
            iso,
            "{}\t-\t-\t{}\t-\t-\t{}:{}-{}\t{}\t{}\t{}\t{}\t{}\tOK",
            tx.transcript_id,
            tx.gene_id,
            tx.chrom,
            start,
            end,
            tx.length,
            fmt_num(tx.coverage),
            fmt_num(tx.fpkm),
            fmt_num(tx.fpkm_conf_lo),
            fmt_num(tx.fpkm_conf_hi),
        )?;
    }
    iso.flush()?;

    // 3. genes.fpkm_tracking
    let mut genes: BTreeMap<String, (String, u32, u32, f64, f64, f64)> = BTreeMap::new();
    for tx in &sorted {
        let s = tx.exons.first().map(|e| e.0).unwrap_or(0);
        let e = tx.exons.last().map(|e| e.1).unwrap_or(0);
        let entry = genes
            .entry(tx.gene_id.clone())
            .or_insert_with(|| (tx.chrom.clone(), s, e, 0.0, 0.0, 0.0));
        if s < entry.1 {
            entry.1 = s;
        }
        if e > entry.2 {
            entry.2 = e;
        }
        entry.3 += tx.fpkm;
        entry.4 += tx.fpkm_conf_lo;
        entry.5 += tx.fpkm_conf_hi;
    }

    let gene_path = out_dir.join("genes.fpkm_tracking");
    let mut gene = BufWriter::with_capacity(64 * 1024, File::create(gene_path)?);
    writeln!(
        gene,
        "tracking_id\tclass_code\tnearest_ref_id\tgene_id\tgene_short_name\ttss_id\tlocus\tlength\tcoverage\tFPKM\tFPKM_conf_lo\tFPKM_conf_hi\tFPKM_status"
    )?;
    for (gid, (chrom, start, end, fpkm, lo, hi)) in genes {
        writeln!(
            gene,
            "{}\t-\t-\t{}\t-\t-\t{}:{}-{}\t-\t-\t{}\t{}\t{}\tOK",
            gid,
            gid,
            chrom,
            start,
            end,
            fmt_num(fpkm),
            fmt_num(lo),
            fmt_num(hi),
        )?;
    }
    gene.flush()?;

    Ok(())
}

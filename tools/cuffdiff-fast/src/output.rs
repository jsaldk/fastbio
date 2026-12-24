// Exact Cufflinks v2.2.1 output writers for cuffdiff and cuffnorm.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::cxb::SampleAbundance;
use crate::gtf::Reference;
use crate::stats::{CondFeatureStats, DiffRow, NormalizedDataset, SplicingRow};

fn fmt_log2fc(v: f64) -> String {
    if v.is_nan() {
        "0".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        format!("{v:.6}")
    }
}

pub fn write_exp_diff(path: &Path, rows: &[DiffRow]) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(128 * 1024, File::create(path)?);
    writeln!(
        w,
        "test_id\tgene_id\tgene\tlocus\tsample_1\tsample_2\tstatus\tvalue_1\tvalue_2\tlog2(fold_change)\ttest_stat\tp_value\tq_value\tsignificant"
    )?;
    for r in rows {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{:.6}\t{:.6e}\t{:.6e}\t{}",
            r.test_id,
            r.gene_id,
            r.gene_name,
            r.locus,
            r.sample_1,
            r.sample_2,
            r.status,
            r.value_1,
            r.value_2,
            fmt_log2fc(r.log2_fc),
            r.test_stat,
            r.p_value,
            r.q_value,
            if r.significant { "yes" } else { "no" }
        )?;
    }
    w.flush()
}

pub fn write_splicing_diff(path: &Path, rows: &[SplicingRow]) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(128 * 1024, File::create(path)?);
    writeln!(
        w,
        "test_id\tgene_id\tgene\tlocus\tsample_1\tsample_2\tstatus\tvalue_1\tvalue_2\tsqrt(JS)\ttest_stat\tp_value\tq_value\tsignificant"
    )?;
    for r in rows {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6e}\t{:.6e}\t{}",
            r.test_id,
            r.gene_id,
            r.gene_name,
            r.locus,
            r.sample_1,
            r.sample_2,
            r.status,
            r.value_1,
            r.value_2,
            r.js_dist,
            r.test_stat,
            r.p_value,
            r.q_value,
            if r.significant { "yes" } else { "no" }
        )?;
    }
    w.flush()
}

pub fn write_fpkm_tracking(
    path: &Path,
    labels: &[String],
    stats: &[Vec<CondFeatureStats>],
    rows_meta: &[(String, String, String, String, String, String)], // (tracking_id, gene_id, gene_name, tss_id, locus, length)
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(128 * 1024, File::create(path)?);
    write!(
        w,
        "tracking_id\tclass_code\tnearest_ref_id\tgene_id\tgene_short_name\ttss_id\tlocus\tlength\tcoverage"
    )?;
    for l in labels {
        write!(w, "\t{l}_FPKM\t{l}_conf_lo\t{l}_conf_hi\t{l}_status")?;
    }
    writeln!(w)?;
    for (i, (tid, gid, gname, tss, locus, len)) in rows_meta.iter().enumerate() {
        write!(w, "{tid}\t-\t-\t{gid}\t{gname}\t{tss}\t{locus}\t{len}\t-")?;
        for c in 0..labels.len() {
            let s = &stats[c][i];
            write!(
                w,
                "\t{:.6}\t{:.6}\t{:.6}\t{}",
                s.fpkm, s.conf_lo, s.conf_hi, s.status
            )?;
        }
        writeln!(w)?;
    }
    w.flush()
}

pub fn write_count_tracking(
    path: &Path,
    labels: &[String],
    stats: &[Vec<CondFeatureStats>],
    tracking_ids: &[String],
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(128 * 1024, File::create(path)?);
    write!(w, "tracking_id")?;
    for l in labels {
        write!(
            w,
            "\t{l}_count\t{l}_count_variance\t{l}_count_uncertainty_var\t{l}_count_dispersion_var\t{l}_status"
        )?;
    }
    writeln!(w)?;
    for (i, tid) in tracking_ids.iter().enumerate() {
        write!(w, "{tid}")?;
        for c in 0..labels.len() {
            let s = &stats[c][i];
            write!(
                w,
                "\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}",
                s.count, s.count_var, s.count_uncert_var, s.count_disp_var, s.status
            )?;
        }
        writeln!(w)?;
    }
    w.flush()
}

pub fn write_read_group_tracking(
    path: &Path,
    labels: &[String],
    cond_samples: &[Vec<usize>],
    tracking_ids: &[String],
    samples: &[SampleAbundance],
    norm: &NormalizedDataset,
    is_gene: bool,
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(128 * 1024, File::create(path)?);
    writeln!(
        w,
        "tracking_id\tcondition\treplicate\traw_frags\tinternal_scaled_frags\texternal_scaled_frags\tFPKM\teffective_length\tstatus"
    )?;
    for (i, tid) in tracking_ids.iter().enumerate() {
        for (ci, reps) in cond_samples.iter().enumerate() {
            for (ri, &si) in reps.iter().enumerate() {
                let raw = if is_gene {
                    samples[si].gene_counts[i]
                } else {
                    samples[si].tx_counts[i]
                };
                let scaled = if is_gene {
                    norm.gene_norm[si][i]
                } else {
                    norm.tx_norm[si][i]
                };
                let fpkm = if is_gene {
                    norm.gene_fpkm[si][i]
                } else {
                    norm.tx_fpkm[si][i]
                };
                let eff_len = if is_gene {
                    0.0
                } else {
                    samples[si].tx_eff_len[i]
                };
                writeln!(
                    w,
                    "{tid}\t{}\t{ri}\t{raw:.6}\t{scaled:.6}\t{scaled:.6}\t{fpkm:.6}\t{eff_len:.2}\tOK",
                    labels[ci]
                )?;
            }
        }
    }
    w.flush()
}

pub fn write_run_info(path: &Path, params: &[(&str, String)]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "param\tvalue")?;
    for (k, v) in params {
        writeln!(w, "{k}\t{v}")?;
    }
    w.flush()
}

pub fn write_cuffnorm_tables(
    out_dir: &Path,
    reference: &Reference,
    labels: &[String],
    cond_samples: &[Vec<usize>],
    sample_paths: &[String],
    samples: &[SampleAbundance],
    norm: &NormalizedDataset,
) -> io::Result<()> {
    let mut col_names = Vec::new();
    for (ci, reps) in cond_samples.iter().enumerate() {
        for ri in 0..reps.len() {
            col_names.push(format!("{}_{ri}", labels[ci]));
        }
    }

    // samples.table
    {
        let mut w = BufWriter::new(File::create(out_dir.join("samples.table"))?);
        writeln!(
            w,
            "sample_id\tfile\ttotal_mass\tinternal_scale\texternal_scale"
        )?;
        let mut col = 0usize;
        for reps in cond_samples {
            for &si in reps {
                writeln!(
                    w,
                    "{}\t{}\t{:.6}\t{:.6}\t{:.6}",
                    col_names[col],
                    sample_paths[si],
                    norm.total_frags[si],
                    norm.size_factors[si],
                    norm.size_factors[si]
                )?;
                col += 1;
            }
        }
        w.flush()?;
    }

    let flat_order: Vec<usize> = cond_samples.iter().flat_map(|r| r.iter().copied()).collect();

    // genes.fpkm_table & genes.count_table
    let gene_ids: Vec<&str> = reference.genes.iter().map(|g| g.gene_id.as_str()).collect();
    write_matrix_table(&out_dir.join("genes.fpkm_table"), &col_names, &gene_ids, &flat_order, &norm.gene_fpkm)?;
    write_matrix_table(&out_dir.join("genes.count_table"), &col_names, &gene_ids, &flat_order, &norm.gene_norm)?;

    // isoforms.fpkm_table & isoforms.count_table
    let tx_ids: Vec<&str> = reference.transcripts.iter().map(|t| t.transcript_id.as_str()).collect();
    write_matrix_table(&out_dir.join("isoforms.fpkm_table"), &col_names, &tx_ids, &flat_order, &norm.tx_fpkm)?;
    write_matrix_table(&out_dir.join("isoforms.count_table"), &col_names, &tx_ids, &flat_order, &norm.tx_norm)?;

    let _ = samples;
    Ok(())
}

fn write_matrix_table(
    path: &Path,
    col_names: &[String],
    row_ids: &[&str],
    sample_order: &[usize],
    mat: &[Vec<f64>],
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(128 * 1024, File::create(path)?);
    write!(w, "tracking_id")?;
    for c in col_names {
        write!(w, "\t{c}")?;
    }
    writeln!(w)?;
    for (ri, &id) in row_ids.iter().enumerate() {
        write!(w, "{id}")?;
        for &si in sample_order {
            write!(w, "\t{:.6}", mat[si][ri])?;
        }
        writeln!(w)?;
    }
    w.flush()
}

use crate::annot::{AnnotatedRow, SeedHit, ANNOTATIONS_HEADER};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub fn write_seed_orthologs(
    path: &Path,
    hits: &[SeedHit],
    no_comments: bool,
    call_info: &str,
) -> Result<(), String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    if !no_comments {
        writeln!(w, "## {call_info}").map_err(|e| e.to_string())?;
    }
    writeln!(w, "#query\tseed_ortholog\tevalue\tscore").map_err(|e| e.to_string())?;
    for h in hits {
        writeln!(
            w,
            "{}\t{}\t{}\t{}",
            h.query, h.seed_ortholog, h.raw_evalue, h.raw_score
        )
        .map_err(|e| e.to_string())?;
    }
    if !no_comments {
        writeln!(w, "## {} queries scanned", hits.len()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

pub fn write_annotations(
    path: &Path,
    rows: &[Option<AnnotatedRow>],
    no_comments: bool,
    call_info: &str,
    elapsed_secs: f64,
    include_md5: bool,
) -> Result<usize, String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    if !no_comments {
        writeln!(w, "## {call_info}").map_err(|e| e.to_string())?;
    }
    write!(
        w,
        "#query\tseed_ortholog\tevalue\tscore\teggNOG_OGs\tmax_annot_lvl\tCOG_category\tDescription"
    )
    .map_err(|e| e.to_string())?;
    for h in ANNOTATIONS_HEADER {
        write!(w, "\t{h}").map_err(|e| e.to_string())?;
    }
    if include_md5 {
        write!(w, "\tmd5").map_err(|e| e.to_string())?;
    }
    writeln!(w).map_err(|e| e.to_string())?;

    let mut written = 0usize;
    for row in rows.iter().flatten() {
        write!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            nonempty(&row.query),
            nonempty(&row.seed_ortholog),
            nonempty(&row.evalue),
            nonempty(&row.score),
            nonempty(&row.eggnog_ogs),
            nonempty(&row.max_annot_lvl),
            nonempty(&row.cog_category),
            nonempty(&row.description),
        )
        .map_err(|e| e.to_string())?;
        for field in &row.fields {
            write!(w, "\t{}", nonempty(field)).map_err(|e| e.to_string())?;
        }
        if include_md5 {
            write!(w, "\t-").map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        written += 1;
    }

    if !no_comments {
        let rate = if elapsed_secs > 0.0 {
            rows.len() as f64 / elapsed_secs
        } else {
            0.0
        };
        writeln!(w, "## {} queries scanned", rows.len()).map_err(|e| e.to_string())?;
        writeln!(w, "## Total time (seconds): {elapsed_secs:.6}").map_err(|e| e.to_string())?;
        writeln!(w, "## Rate: {rate:.2} q/s").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(written)
}

pub fn write_orthologs(
    path: &Path,
    rows: &[Option<AnnotatedRow>],
    no_comments: bool,
    call_info: &str,
) -> Result<usize, String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    if !no_comments {
        writeln!(w, "## {call_info}").map_err(|e| e.to_string())?;
    }
    writeln!(w, "#query\torth_type\tspecies\torthologs").map_err(|e| e.to_string())?;
    let mut written = 0usize;
    for row in rows.iter().flatten() {
        for o in &row.ortholog_rows {
            writeln!(
                w,
                "{}\t{}\t{}\t{}",
                o.query, o.orth_type, o.species_label, o.orthologs
            )
            .map_err(|e| e.to_string())?;
            written += 1;
        }
    }
    if !no_comments {
        writeln!(w, "## {} queries scanned", rows.len()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(written)
}

#[inline]
fn nonempty(s: &str) -> &str {
    let t = s.trim();
    if t.is_empty() {
        "-"
    } else {
        t
    }
}

//! FASTA3 output formatters: `-m 0` (classic), `-m 8` (BLAST tabular),
//! `-m 8C` (commented BLAST tabular), `-m 9` (classic + summary columns), `-m 10` (machine-parseable).

use std::io::Write;

use crate::align::Alignment;
use crate::cli::{Config, OutputFormat, Program};
use crate::fasta::SeqDb;
use crate::stats::ScoreStatsModel;

#[derive(Clone, Debug)]
pub struct ScoredHit {
    pub target_idx: usize,
    pub is_revcomp: bool,
    pub initn: i32,
    pub init1: i32,
    pub opt: i32,
    pub best_d: i32,
    pub z_score: f64,
    pub bits: f64,
    pub evalue: f64,
    pub aln: Option<Alignment>,
}

pub fn format_evalue(e: f64) -> String {
    if e == 0.0 {
        return "0".to_string();
    }
    if (0.01..10.0).contains(&e) {
        let s = format!("{e:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else if (10.0..1000.0).contains(&e) {
        format!("{e:.1}")
    } else {
        format!("{e:.2e}")
    }
}

pub fn write_header(w: &mut impl Write, cfg: &Config) -> Result<(), String> {
    if matches!(cfg.out_fmt, OutputFormat::BlastTab | OutputFormat::BlastTabC) {
        return Ok(());
    }
    let prog_name = match cfg.program {
        Program::Ssearch => "SSEARCH",
        Program::Fasta => "FASTA",
    };
    writeln!(w, "# fasta3-fast ({prog_name}) v0.2.0").map_err(|e| e.to_string())?;
    if cfg.program == Program::Ssearch {
        writeln!(w, "SSEARCH searches a sequence data bank").map_err(|e| e.to_string())?;
        writeln!(w, " fasta3-fast v0.2.0 (FASTA3.4/3.6 compatible)").map_err(|e| e.to_string())?;
        writeln!(w, "Please cite:").map_err(|e| e.to_string())?;
        writeln!(w, " T. F. Smith and M. S. Waterman, (1981) J. Mol. Biol. 147:195-197;")
            .map_err(|e| e.to_string())?;
        writeln!(w, " W.R. Pearson (1991) Genomics 11:635-650\n").map_err(|e| e.to_string())?;
    } else {
        writeln!(w, "FASTA searches a protein or DNA sequence data bank")
            .map_err(|e| e.to_string())?;
        writeln!(w, " fasta3-fast v0.2.0 (FASTA3.4/3.6 compatible)").map_err(|e| e.to_string())?;
        writeln!(w, "Please cite:").map_err(|e| e.to_string())?;
        writeln!(w, " W.R. Pearson & D.J. Lipman PNAS (1988) 85:2444-2448\n")
            .map_err(|e| e.to_string())?;
    }
    writeln!(
        w,
        "Query library {} vs {} library",
        cfg.query_path, cfg.library_path
    )
    .map_err(|e| e.to_string())?;
    writeln!(w, "searching {} library\n", cfg.library_path).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn write_query_results(
    w: &mut impl Write,
    cfg: &Config,
    q_idx: usize,
    q_db: &SeqDb,
    t_db: &SeqDb,
    stats: &ScoreStatsModel,
    hits: &[ScoredHit],
) -> Result<(), String> {
    let q_meta = &q_db.metas[q_idx];
    let unit = if cfg.is_dna { "nt" } else { "aa" };

    match cfg.out_fmt {
        OutputFormat::BlastTab | OutputFormat::BlastTabC => {
            if cfg.out_fmt == OutputFormat::BlastTabC {
                let prog = match cfg.program {
                    Program::Ssearch => "ssearch",
                    Program::Fasta => "fasta",
                };
                writeln!(w, "# fasta3-fast {prog} 0.2.0").map_err(|e| e.to_string())?;
                writeln!(w, "# Query: {} {} - {} {}", q_meta.id, q_meta.desc, q_meta.len, unit)
                    .map_err(|e| e.to_string())?;
                writeln!(w, "# Database: {}", cfg.library_path).map_err(|e| e.to_string())?;
                writeln!(
                    w,
                    "# Fields: query id, subject id, % identity, alignment length, mismatches, gap opens, q. start, q. end, s. start, s. end, evalue, bit score"
                )
                .map_err(|e| e.to_string())?;
                writeln!(w, "# {} hits found", hits.len()).map_err(|e| e.to_string())?;
            }
            for h in hits {
                let t_meta = &t_db.metas[h.target_idx];
                if let Some(aln) = &h.aln {
                    let (qstart, qend) = if h.is_revcomp {
                        let qlen = q_meta.len as usize;
                        (qlen - aln.q_start + 1, qlen - aln.q_end + 1)
                    } else {
                        (aln.q_start, aln.q_end)
                    };
                    writeln!(
                        w,
                        "{}\t{}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2e}\t{:.1}",
                        q_meta.id,
                        t_meta.id,
                        aln.pct_ident(),
                        aln.aln_len,
                        aln.n_mismatch,
                        aln.n_gap_opens,
                        qstart,
                        qend,
                        aln.t_start,
                        aln.t_end,
                        h.evalue,
                        h.bits,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            return Ok(());
        }
        OutputFormat::Classic | OutputFormat::SummaryTab | OutputFormat::Machine10 => {}
    }

    if q_meta.desc.is_empty() {
        writeln!(w, "  {}>>>{} - {} {}", q_idx + 1, q_meta.id, q_meta.len, unit)
            .map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            "  {}>>>{} {} - {} {}",
            q_idx + 1,
            q_meta.id,
            q_meta.desc,
            q_meta.len,
            unit
        )
        .map_err(|e| e.to_string())?;
    }
    writeln!(w, " vs  {} library\n", cfg.library_path).map_err(|e| e.to_string())?;
    writeln!(
        w,
        " {:>6} residues in {:>5} sequences",
        t_db.total_residues,
        t_db.len()
    )
    .map_err(|e| e.to_string())?;

    if stats.use_regression {
        writeln!(
            w,
            " Pearson length-regressed statistics: a={:.2}, b={:.2}, sd={:.2} (N={})",
            stats.intercept, stats.slope, stats.std_dev, stats.n_fitted
        )
        .map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            " Altschul/Gish params: n0: {} Lambda: {:.3} K: {:.3} H: {:.3}",
            q_meta.len, cfg.matrix.lambda, cfg.matrix.k, cfg.matrix.h
        )
        .map_err(|e| e.to_string())?;
    }

    if cfg.program == Program::Ssearch {
        writeln!(
            w,
            "\n Smith-Waterman (fasta3-fast) function [{} matrix ({}:{})], gap-penalty: -{}/-{}",
            cfg.matrix.name, cfg.matrix.max_score, cfg.matrix.min_score, cfg.gap_first, cfg.gap_ext
        )
        .map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            "\n FASTA (fasta3-fast) function [{} matrix ({}:{})] ktup: {}, gap-penalty: -{}/-{}",
            cfg.matrix.name,
            cfg.matrix.max_score,
            cfg.matrix.min_score,
            cfg.ktup,
            cfg.gap_first,
            cfg.gap_ext
        )
        .map_err(|e| e.to_string())?;
    }

    let score_col = if cfg.program == Program::Ssearch {
        "s-w"
    } else {
        "opt"
    };
    if cfg.out_fmt == OutputFormat::SummaryTab {
        writeln!(
            w,
            "The best scores are:                                      {} bits E({})\t%_id  %_gid   sw  alen  an0  ax0  pn0  px0  an1  ax1 pn1 px1 gapq gapl  fs",
            score_col,
            t_db.len()
        )
        .map_err(|e| e.to_string())?;
    } else {
        writeln!(
            w,
            "The best scores are:                                      {} bits E({})",
            score_col,
            t_db.len()
        )
        .map_err(|e| e.to_string())?;
    }

    let n_scores = hits.len().min(cfg.max_scores);
    for h in &hits[..n_scores] {
        let t_meta = &t_db.metas[h.target_idx];
        let full_label = if t_meta.desc.is_empty() {
            t_meta.id.clone()
        } else {
            format!("{} {}", t_meta.id, t_meta.desc)
        };
        let trunc: String = full_label.chars().take(48).collect();
        let strand_tag = if cfg.is_dna {
            if h.is_revcomp { " [r]" } else { " [f]" }
        } else {
            ""
        };
        let ev_str = format_evalue(h.evalue);
        if cfg.out_fmt == OutputFormat::SummaryTab {
            if let Some(aln) = &h.aln {
                writeln!(
                    w,
                    "{:<48} ({:>4}){} {:>4} {:>5.1} {:>7}\t{:.3} {:.3} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>4} {:>3} {:>3} {:>3} {:>3} {:>3}",
                    trunc,
                    t_meta.len,
                    strand_tag,
                    h.opt,
                    h.bits,
                    ev_str,
                    aln.pct_ident() / 100.0,
                    aln.pct_gid() / 100.0,
                    h.opt,
                    aln.aln_len,
                    aln.q_start,
                    aln.q_end,
                    1,
                    q_meta.len,
                    aln.t_start,
                    aln.t_end,
                    1,
                    t_meta.len,
                    aln.n_gaps_q,
                    aln.n_gaps_t,
                    0,
                )
                .map_err(|e| e.to_string())?;
            }
        } else {
            writeln!(
                w,
                "{:<48} ({:>4}){} {:>4} {:>5.1} {:>7}",
                trunc, t_meta.len, strand_tag, h.opt, h.bits, ev_str
            )
            .map_err(|e| e.to_string())?;
        }
    }
    writeln!(w).map_err(|e| e.to_string())?;

    if cfg.out_fmt == OutputFormat::Machine10 {
        write_machine10(w, cfg, q_idx, q_db, t_db, hits)?;
        return Ok(());
    }

    let n_alns = hits.len().min(cfg.max_alns);
    for h in &hits[..n_alns] {
        let Some(aln) = &h.aln else { continue };
        let t_meta = &t_db.metas[h.target_idx];
        let full_label = if t_meta.desc.is_empty() {
            t_meta.id.clone()
        } else {
            format!("{} {}", t_meta.id, t_meta.desc)
        };
        writeln!(w, ">>{:<56} ({} {})", full_label, t_meta.len, unit).map_err(|e| e.to_string())?;
        let rc_prefix = if h.is_revcomp { "rev-comp " } else { "" };
        if cfg.program == Program::Ssearch {
            writeln!(
                w,
                " {}s-w opt: {}  Z-score: {:.1}  bits: {:.1} E(): {}",
                rc_prefix,
                h.opt,
                h.z_score,
                h.bits,
                format_evalue(h.evalue)
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(
                w,
                " {}initn: {} init1: {} opt: {}  Z-score: {:.1}  bits: {:.1} E(): {}",
                rc_prefix,
                h.initn,
                h.init1,
                h.opt,
                h.z_score,
                h.bits,
                format_evalue(h.evalue)
            )
            .map_err(|e| e.to_string())?;
        }
        let sw_label = if cfg.program == Program::Ssearch {
            "Smith-Waterman score"
        } else {
            "banded Smith-Waterman score"
        };
        writeln!(
            w,
            "{}: {};  {:.3}% identity ({:.3}% ungapped) in {} {} overlap ({}-{}:{}-{})\n",
            sw_label,
            aln.score,
            aln.pct_ident(),
            aln.pct_gid(),
            aln.aln_len,
            unit,
            aln.q_start,
            aln.q_end,
            aln.t_start,
            aln.t_end,
        )
        .map_err(|e| e.to_string())?;

        write_pairwise_blocks(w, &q_meta.id, &t_meta.id, aln, cfg.line_width)?;
        writeln!(w).map_err(|e| e.to_string())?;
    }

    Ok(())
}

fn write_pairwise_blocks(
    w: &mut impl Write,
    q_id: &str,
    t_id: &str,
    aln: &Alignment,
    width: usize,
) -> Result<(), String> {
    let q_tag: String = q_id.chars().take(6).collect();
    let t_tag: String = t_id.chars().take(6).collect();
    let mut pos = 0usize;
    let total = aln.aln_len;
    let mut q_coord = aln.q_start;
    let mut t_coord = aln.t_start;

    while pos < total {
        let end = (pos + width).min(total);
        let qs = std::str::from_utf8(&aln.q_aln[pos..end]).unwrap_or("");
        let ms = std::str::from_utf8(&aln.mid_aln[pos..end]).unwrap_or("");
        let ts = std::str::from_utf8(&aln.t_aln[pos..end]).unwrap_or("");
        let q_res = aln.q_aln[pos..end].iter().filter(|&&c| c != b'-').count();
        let t_res = aln.t_aln[pos..end].iter().filter(|&&c| c != b'-').count();

        writeln!(w, "{:<6} {:>6} {} {:<6}", q_tag, q_coord, qs, q_coord + q_res.saturating_sub(1))
            .map_err(|e| e.to_string())?;
        writeln!(w, "              {}", ms).map_err(|e| e.to_string())?;
        writeln!(w, "{:<6} {:>6} {} {:<6}\n", t_tag, t_coord, ts, t_coord + t_res.saturating_sub(1))
            .map_err(|e| e.to_string())?;

        q_coord += q_res;
        t_coord += t_res;
        pos = end;
    }
    Ok(())
}

fn write_machine10(
    w: &mut impl Write,
    cfg: &Config,
    q_idx: usize,
    q_db: &SeqDb,
    t_db: &SeqDb,
    hits: &[ScoredHit],
) -> Result<(), String> {
    let q_meta = &q_db.metas[q_idx];
    let unit = if cfg.is_dna { "nt" } else { "aa" };
    writeln!(
        w,
        ">>>{}, {} {} vs {} library",
        q_meta.id, q_meta.len, unit, cfg.library_path
    )
    .map_err(|e| e.to_string())?;
    let prog = match cfg.program {
        Program::Ssearch => "ssearch",
        Program::Fasta => "fasta",
    };
    writeln!(w, "; pg_name: fasta3-fast ({prog})").map_err(|e| e.to_string())?;
    writeln!(w, "; pg_ver: 0.2.0").map_err(|e| e.to_string())?;
    writeln!(
        w,
        "; pg_matrix: {} ({}:{})",
        cfg.matrix.name, cfg.matrix.max_score, cfg.matrix.min_score
    )
    .map_err(|e| e.to_string())?;
    writeln!(w, "; pg_gap-pen: -{} -{}", cfg.gap_first, cfg.gap_ext)
        .map_err(|e| e.to_string())?;

    let n_alns = hits.len().min(cfg.max_alns);
    for h in &hits[..n_alns] {
        let Some(aln) = &h.aln else { continue };
        let t_meta = &t_db.metas[h.target_idx];
        writeln!(w, ">>{} {}", t_meta.id, t_meta.desc).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_score: {}", h.opt).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_zscore: {:.1}", h.z_score).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_bits: {:.1}", h.bits).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_expect: {:.3e}", h.evalue).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_ident: {:.3}", aln.pct_ident() / 100.0).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_gident: {:.3}", aln.pct_gid() / 100.0).map_err(|e| e.to_string())?;
        writeln!(w, "; sw_overlap: {}", aln.aln_len).map_err(|e| e.to_string())?;
        writeln!(w, ">{} ..", q_meta.id).map_err(|e| e.to_string())?;
        writeln!(w, "; sq_len: {}", q_meta.len).map_err(|e| e.to_string())?;
        writeln!(w, "; al_start: {}", aln.q_start).map_err(|e| e.to_string())?;
        writeln!(w, "; al_stop: {}", aln.q_end).map_err(|e| e.to_string())?;
        writeln!(w, "{}", std::str::from_utf8(&aln.q_aln).unwrap_or(""))
            .map_err(|e| e.to_string())?;
        writeln!(w, ">{} ..", t_meta.id).map_err(|e| e.to_string())?;
        writeln!(w, "; sq_len: {}", t_meta.len).map_err(|e| e.to_string())?;
        writeln!(w, "; al_start: {}", aln.t_start).map_err(|e| e.to_string())?;
        writeln!(w, "; al_stop: {}", aln.t_end).map_err(|e| e.to_string())?;
        writeln!(w, "{}", std::str::from_utf8(&aln.t_aln).unwrap_or(""))
            .map_err(|e| e.to_string())?;
    }
    writeln!(w, ">>><<<").map_err(|e| e.to_string())?;
    Ok(())
}

pub fn write_footer(w: &mut impl Write, cfg: &Config, q_db: &SeqDb, t_db: &SeqDb) -> Result<(), String> {
    if matches!(cfg.out_fmt, OutputFormat::BlastTab | OutputFormat::BlastTabC) {
        return Ok(());
    }
    writeln!(
        w,
        "\n{} residues in {} query   sequences",
        q_db.total_residues,
        q_db.len()
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "{} residues in {} library sequences",
        t_db.total_residues,
        t_db.len()
    )
    .map_err(|e| e.to_string())?;
    let prog = match cfg.program {
        Program::Ssearch => "SSEARCH",
        Program::Fasta => "FASTA",
    };
    writeln!(w, "\nFunction used was {prog} [fasta3-fast v0.2.0]")
        .map_err(|e| e.to_string())?;
    Ok(())
}

//! Exact NCBI BLAST+ 2.9.0 `tblastx` output formatters (`-outfmt 0`, `6`, `7`, `10`).

use std::io::Write;

use crate::alphabet::aa_to_ascii;
use crate::cli::{CliArgs, OutFmtKind, TabCol};
use crate::gencode::aa_to_nt_coords;
use crate::matrix::ScoreMatrix;
use crate::sumstats::ScoredHsp;

#[derive(Clone, Debug)]
pub struct SubjectHit {
    pub s_idx: u32,
    pub s_id: String,
    pub s_title: String,
    pub s_nt_len: usize,
    pub best_evalue: f64,
    pub best_score: i32,
    pub best_bitscore: f64,
    pub hsps: Vec<ScoredHsp>,
}

#[derive(Clone, Debug)]
pub struct QueryResult {
    pub q_id: String,
    pub q_title: String,
    pub q_nt_len: usize,
    pub search_space: f64,
    pub hits: Vec<SubjectHit>,
}

pub struct DbSummary {
    pub name: String,
    pub is_subject_file: bool,
    pub num_seqs: usize,
    pub total_nt: i64,
}

/// Format bitscore matching NCBI BLAST+ tabular conventions (`%.1f` for `<100`, `%.0f` for `>=100`).
pub fn fmt_bitscore(bs: f64) -> String {
    if bs >= 99.95 {
        format!("{:.0}", bs)
    } else if bs >= 9.995 {
        format!("{:.1}", bs)
    } else {
        format!("{:.2}", bs)
    }
}

/// Format E-value matching NCBI BLAST+ tabular conventions.
pub fn fmt_evalue(ev: f64) -> String {
    if ev == 0.0 || ev < 1e-180 {
        "0.0".to_string()
    } else if ev < 1e-99 {
        // e.g. 6.41e-100
        let s = format!("{:.2e}", ev);
        s
    } else if ev < 1e-3 {
        let s = format!("{:.2e}", ev);
        // Normalize exponent to at least 2 digits like NCBI (e-05)
        if let Some(pos) = s.find("e-") {
            let exp = &s[pos + 2..];
            if exp.len() == 1 {
                return format!("{}e-0{}", &s[..pos], exp);
            }
        }
        s
    } else if ev < 0.1 {
        format!("{:.3}", ev)
    } else if ev < 10.0 {
        format!("{:.2}", ev)
    } else {
        format!("{:.1}", ev)
    }
}

fn fmt_frame_signed(f: i8) -> String {
    if f > 0 {
        format!("+{f}")
    } else {
        format!("{f}")
    }
}

fn compute_qcovs(q_nt_len: usize, hsps: &[ScoredHsp]) -> u32 {
    if q_nt_len == 0 || hsps.is_empty() {
        return 0;
    }
    let mut intervals: Vec<(usize, usize)> = hsps
        .iter()
        .map(|h| {
            let (s, e) = aa_to_nt_coords(q_nt_len, h.q_frame, h.q_aa_start as usize, h.q_aa_end as usize);
            (s.min(e), s.max(e))
        })
        .collect();
    intervals.sort_unstable();
    let mut covered = 0usize;
    let mut cur_s = intervals[0].0;
    let mut cur_e = intervals[0].1;
    for &(s, e) in &intervals[1..] {
        if s <= cur_e + 1 {
            cur_e = cur_e.max(e);
        } else {
            covered += cur_e - cur_s + 1;
            cur_s = s;
            cur_e = e;
        }
    }
    covered += cur_e - cur_s + 1;
    (((covered as f64) * 100.0 / (q_nt_len as f64)).round() as u32).min(100)
}

fn format_tab_row(
    cols: &[TabCol],
    delim: &str,
    q: &QueryResult,
    hit: &SubjectHit,
    hsp: &ScoredHsp,
    qcovs_cache: u32,
) -> String {
    let aln_len = (hsp.q_aa_end - hsp.q_aa_start) as usize;
    let pident = if aln_len > 0 {
        (hsp.nident as f64) * 100.0 / (aln_len as f64)
    } else {
        0.0
    };
    let ppos = if aln_len > 0 {
        (hsp.positive as f64) * 100.0 / (aln_len as f64)
    } else {
        0.0
    };
    let (qs, qe) = aa_to_nt_coords(q.q_nt_len, hsp.q_frame, hsp.q_aa_start as usize, hsp.q_aa_end as usize);
    let (ss, se) = aa_to_nt_coords(hit.s_nt_len, hsp.s_frame, hsp.s_aa_start as usize, hsp.s_aa_end as usize);
    let qcovhsp = if q.q_nt_len > 0 {
        ((((qe.abs_diff(qs) + 1) as f64) * 100.0 / (q.q_nt_len as f64)).round() as u32).min(100)
    } else {
        0
    };

    let mut out = String::with_capacity(128);
    for (ci, &col) in cols.iter().enumerate() {
        if ci > 0 {
            out.push_str(delim);
        }
        match col {
            TabCol::QSeqId | TabCol::QAcc | TabCol::QAccVer => out.push_str(&q.q_id),
            TabCol::SSeqId | TabCol::SAcc | TabCol::SAccVer => out.push_str(&hit.s_id),
            TabCol::PIdent => out.push_str(&format!("{pident:.3}")),
            TabCol::Length => out.push_str(&aln_len.to_string()),
            TabCol::Mismatch => out.push_str(&hsp.mismatch.to_string()),
            TabCol::GapOpen | TabCol::Gaps => out.push('0'),
            TabCol::QStart => out.push_str(&qs.to_string()),
            TabCol::QEnd => out.push_str(&qe.to_string()),
            TabCol::SStart => out.push_str(&ss.to_string()),
            TabCol::SEnd => out.push_str(&se.to_string()),
            TabCol::EValue => out.push_str(&fmt_evalue(hsp.evalue)),
            TabCol::BitScore => out.push_str(&fmt_bitscore(hsp.bitscore)),
            TabCol::Score => out.push_str(&hsp.raw_score.to_string()),
            TabCol::QLen => out.push_str(&q.q_nt_len.to_string()),
            TabCol::SLen => out.push_str(&hit.s_nt_len.to_string()),
            TabCol::QFrame => out.push_str(&hsp.q_frame.to_string()),
            TabCol::SFrame => out.push_str(&hsp.s_frame.to_string()),
            TabCol::Frames => {
                out.push_str(&format!("{}/{}", hsp.q_frame, hsp.s_frame));
            }
            TabCol::QSeq => {
                for &b in &hsp.qseq {
                    out.push(aa_to_ascii(b) as char);
                }
            }
            TabCol::SSeq => {
                for &b in &hsp.sseq {
                    out.push(aa_to_ascii(b) as char);
                }
            }
            TabCol::NIdent => out.push_str(&hsp.nident.to_string()),
            TabCol::Positive => out.push_str(&hsp.positive.to_string()),
            TabCol::PPos => out.push_str(&format!("{ppos:.2}")),
            TabCol::QTitle => out.push_str(&q.q_title),
            TabCol::STitle => out.push_str(&hit.s_title),
            TabCol::QCovHsp => out.push_str(&qcovhsp.to_string()),
            TabCol::QCovS => out.push_str(&qcovs_cache.to_string()),
        }
    }
    out
}

pub fn write_results<W: Write>(
    w: &mut W,
    results: &[QueryResult],
    cfg: &CliArgs,
    mat: &ScoreMatrix,
    db: &DbSummary,
    threshold: i32,
    window_size: i32,
) -> Result<(), String> {
    let map_err = |e: std::io::Error| format!("Output write error: {e}");
    match cfg.outfmt.kind {
        OutFmtKind::Tabular | OutFmtKind::Csv => {
            for q in results {
                for hit in &q.hits {
                    let qcovs = if cfg.outfmt.cols.contains(&TabCol::QCovS) {
                        compute_qcovs(q.q_nt_len, &hit.hsps)
                    } else {
                        0
                    };
                    for hsp in &hit.hsps {
                        let line = format_tab_row(
                            &cfg.outfmt.cols,
                            &cfg.outfmt.delim,
                            q,
                            hit,
                            hsp,
                            qcovs,
                        );
                        writeln!(w, "{line}").map_err(map_err)?;
                    }
                }
            }
        }
        OutFmtKind::TabularComment => {
            let fields: Vec<&str> = cfg.outfmt.cols.iter().map(|c| c.header_label()).collect();
            let fields_str = fields.join(", ");
            for q in results {
                writeln!(w, "# TBLASTX 2.9.0+").map_err(map_err)?;
                writeln!(w, "# Query: {}", q.q_title).map_err(map_err)?;
                if db.is_subject_file {
                    writeln!(w, "# Subject: {}", db.name).map_err(map_err)?;
                } else {
                    writeln!(w, "# Database: {}", db.name).map_err(map_err)?;
                }
                let total_hsps: usize = q.hits.iter().map(|h| h.hsps.len()).sum();
                if total_hsps > 0 {
                    writeln!(w, "# Fields: {fields_str}").map_err(map_err)?;
                }
                writeln!(w, "# {total_hsps} hits found").map_err(map_err)?;
                for hit in &q.hits {
                    let qcovs = if cfg.outfmt.cols.contains(&TabCol::QCovS) {
                        compute_qcovs(q.q_nt_len, &hit.hsps)
                    } else {
                        0
                    };
                    for hsp in &hit.hsps {
                        let line = format_tab_row(
                            &cfg.outfmt.cols,
                            &cfg.outfmt.delim,
                            q,
                            hit,
                            hsp,
                            qcovs,
                        );
                        writeln!(w, "{line}").map_err(map_err)?;
                    }
                }
            }
            writeln!(w, "# BLAST processed {} queries", results.len()).map_err(map_err)?;
        }
        OutFmtKind::Pairwise => {
            writeln!(w, "TBLASTX 2.9.0+\n\n").map_err(map_err)?;
            writeln!(
                w,
                "Reference: Stephen F. Altschul, Thomas L. Madden, Alejandro A.\n\
                 Schaffer, Jinghui Zhang, Zheng Zhang, Webb Miller, and David J.\n\
                 Lipman (1997), \"Gapped BLAST and PSI-BLAST: a new generation of\n\
                 protein database search programs\", Nucleic Acids Res. 25:3389-3402.\n\n"
            )
            .map_err(map_err)?;
            if db.is_subject_file {
                writeln!(w, "Database: User specified sequence set (Input: {}).", db.name)
                    .map_err(map_err)?;
            } else {
                writeln!(w, "Database: {}", db.name).map_err(map_err)?;
            }
            writeln!(w, "           {} sequences; {} total letters\n\n", db.num_seqs, db.total_nt)
                .map_err(map_err)?;

            for q in results {
                writeln!(w, "Query= {}\n", q.q_title).map_err(map_err)?;
                writeln!(w, "Length={}", q.q_nt_len).map_err(map_err)?;
                if q.hits.is_empty() {
                    writeln!(w, "\n***** No hits found *****\n").map_err(map_err)?;
                } else {
                    writeln!(
                        w,
                        "                                                                      Score        E\n\
                         Sequences producing significant alignments:                          (Bits)     Value  N\n"
                    )
                    .map_err(map_err)?;
                    let max_d = cfg.max_target_seqs.unwrap_or(cfg.num_descriptions);
                    for hit in q.hits.iter().take(max_d) {
                        let label = if hit.s_title.len() > 67 {
                            &hit.s_title[..67]
                        } else {
                            &hit.s_title
                        };
                        let n_best = hit.hsps.first().map(|h| h.num_linked).unwrap_or(1);
                        writeln!(
                            w,
                            "{:<68}  {:>6}     {:<10} {}",
                            label,
                            fmt_bitscore(hit.best_bitscore),
                            fmt_evalue(hit.best_evalue),
                            n_best
                        )
                        .map_err(map_err)?;
                    }
                    writeln!(w).map_err(map_err)?;

                    let max_a = cfg.max_target_seqs.unwrap_or(cfg.num_alignments);
                    for hit in q.hits.iter().take(max_a) {
                        writeln!(w, "> {}", hit.s_title).map_err(map_err)?;
                        writeln!(w, "Length={}\n", hit.s_nt_len).map_err(map_err)?;
                        for hsp in &hit.hsps {
                            let aln_len = hsp.qseq.len();
                            let id_pct = if aln_len > 0 {
                                ((hsp.nident as f64) * 100.0 / (aln_len as f64)).round() as u32
                            } else {
                                0
                            };
                            let pos_pct = if aln_len > 0 {
                                ((hsp.positive as f64) * 100.0 / (aln_len as f64)).round() as u32
                            } else {
                                0
                            };
                            let exp_label = if hsp.num_linked > 1 {
                                format!("Expect({}) = {}", hsp.num_linked, fmt_evalue(hsp.evalue))
                            } else {
                                format!("Expect = {}", fmt_evalue(hsp.evalue))
                            };
                            writeln!(
                                w,
                                " Score = {} bits ({}),  {}",
                                fmt_bitscore(hsp.bitscore),
                                hsp.raw_score,
                                exp_label
                            )
                            .map_err(map_err)?;
                            writeln!(
                                w,
                                " Identities = {}/{} ({}%), Positives = {}/{} ({}%), Gaps = 0/{} (0%)",
                                hsp.nident, aln_len, id_pct, hsp.positive, aln_len, pos_pct, aln_len
                            )
                            .map_err(map_err)?;
                            writeln!(
                                w,
                                " Frame = {}/{}\n",
                                fmt_frame_signed(hsp.q_frame),
                                fmt_frame_signed(hsp.s_frame)
                            )
                            .map_err(map_err)?;

                            // Print 60-aa wrapped alignment blocks
                            let mut off = 0usize;
                            while off < aln_len {
                                let end = (off + 60).min(aln_len);
                                let (qs, qe) = aa_to_nt_coords(
                                    q.q_nt_len,
                                    hsp.q_frame,
                                    hsp.q_aa_start as usize + off,
                                    hsp.q_aa_start as usize + end,
                                );
                                let (ss, se) = aa_to_nt_coords(
                                    hit.s_nt_len,
                                    hsp.s_frame,
                                    hsp.s_aa_start as usize + off,
                                    hsp.s_aa_start as usize + end,
                                );
                                let mut qline = String::with_capacity(end - off);
                                let mut mline = String::with_capacity(end - off);
                                let mut sline = String::with_capacity(end - off);
                                for k in off..end {
                                    let qa = hsp.qseq[k];
                                    let sa = hsp.sseq[k];
                                    let qc = aa_to_ascii(qa) as char;
                                    let sc = aa_to_ascii(sa) as char;
                                    qline.push(qc);
                                    sline.push(sc);
                                    if qa == sa {
                                        mline.push(qc);
                                    } else if mat.score(qa, sa) > 0 {
                                        mline.push('+');
                                    } else {
                                        mline.push(' ');
                                    }
                                }
                                writeln!(w, "Query  {:<5} {}  {}", qs, qline, qe).map_err(map_err)?;
                                writeln!(w, "             {}", mline).map_err(map_err)?;
                                writeln!(w, "Sbjct  {:<5} {}  {}\n", ss, sline, se).map_err(map_err)?;
                                off = end;
                            }
                            writeln!(w).map_err(map_err)?;
                        }
                    }
                }
                writeln!(w, "\nLambda      K        H").map_err(map_err)?;
                writeln!(
                    w,
                    "   {:.3}    {:.3}    {:.3} \n",
                    mat.ungapped.lambda, mat.ungapped.k, mat.ungapped.h
                )
                .map_err(map_err)?;
                writeln!(w, "Effective search space used: {}\n\n", q.search_space as i64)
                    .map_err(map_err)?;
            }
            writeln!(w, "Matrix: {}", mat.name).map_err(map_err)?;
            writeln!(w, "Neighboring words threshold: {}", threshold).map_err(map_err)?;
            writeln!(w, "Window for multiple hits: {}", window_size).map_err(map_err)?;
        }
    }
    Ok(())
}

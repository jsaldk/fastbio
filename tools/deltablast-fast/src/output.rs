//! NCBI BLAST+ output formatters for DELTA-BLAST:
//! - `-outfmt 0`: Pairwise alignments (with optional `Results from domain search` when `-show_domain_hits`)
//! - `-outfmt 6`: Tabular (with custom columns and `delim=` support)
//! - `-outfmt 7`: Commented tabular (`# DELTABLAST 2.9.0+`, `# Iteration: N`, optional domain hits)
//! - `-outfmt 10`: Comma-separated values (with custom columns and `delim=` support)

use std::io::Write;

use crate::rps_search::RpsDomainHit;
use crate::rpsdb::RpsDb;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFmtKind {
    Pairwise0,
    Tabular6,
    Tabular7,
    Csv10,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Col {
    Qseqid,
    Sseqid,
    Qacc,
    Sacc,
    Qaccver,
    Saccver,
    Pident,
    Length,
    Mismatch,
    Gapopen,
    Gaps,
    Qstart,
    Qend,
    Sstart,
    Send,
    Evalue,
    Bitscore,
    Score,
    Qlen,
    Slen,
    Qcovs,
    Qcovhsp,
    Btop,
    Stitle,
    Qtitle,
    Nident,
    Positive,
    Ppos,
    Qseq,
    Sseq,
}

impl Col {
    fn from_kw(kw: &str) -> Result<Self, String> {
        Ok(match kw {
            "qseqid" => Col::Qseqid,
            "sseqid" => Col::Sseqid,
            "qacc" => Col::Qacc,
            "sacc" => Col::Sacc,
            "qaccver" => Col::Qaccver,
            "saccver" => Col::Saccver,
            "pident" => Col::Pident,
            "length" => Col::Length,
            "mismatch" => Col::Mismatch,
            "gapopen" => Col::Gapopen,
            "gaps" => Col::Gaps,
            "qstart" => Col::Qstart,
            "qend" => Col::Qend,
            "sstart" => Col::Sstart,
            "send" => Col::Send,
            "evalue" => Col::Evalue,
            "bitscore" => Col::Bitscore,
            "score" => Col::Score,
            "qlen" => Col::Qlen,
            "slen" => Col::Slen,
            "qcovs" => Col::Qcovs,
            "qcovhsp" => Col::Qcovhsp,
            "btop" => Col::Btop,
            "stitle" => Col::Stitle,
            "qtitle" => Col::Qtitle,
            "nident" => Col::Nident,
            "positive" => Col::Positive,
            "ppos" => Col::Ppos,
            "qseq" => Col::Qseq,
            "sseq" => Col::Sseq,
            _ => return Err(format!("Unsupported -outfmt column specifier '{kw}'")),
        })
    }

    pub fn header_label(self) -> &'static str {
        match self {
            Col::Qseqid | Col::Qacc | Col::Qaccver => "query acc.ver",
            Col::Sseqid | Col::Sacc | Col::Saccver => "subject acc.ver",
            Col::Pident => "% identity",
            Col::Length => "alignment length",
            Col::Mismatch => "mismatches",
            Col::Gapopen => "gap opens",
            Col::Gaps => "gaps",
            Col::Qstart => "q. start",
            Col::Qend => "q. end",
            Col::Sstart => "s. start",
            Col::Send => "s. end",
            Col::Evalue => "evalue",
            Col::Bitscore => "bit score",
            Col::Score => "score",
            Col::Qlen => "query length",
            Col::Slen => "subject length",
            Col::Qcovs => "% query coverage per subject",
            Col::Qcovhsp => "% query coverage per hsp",
            Col::Btop => "BTOP",
            Col::Stitle => "subject title",
            Col::Qtitle => "query title",
            Col::Nident => "identical",
            Col::Positive => "positives",
            Col::Ppos => "% positives",
            Col::Qseq => "query seq",
            Col::Sseq => "subject seq",
        }
    }
}

pub const STD_COLS: [Col; 12] = [
    Col::Qseqid,
    Col::Sseqid,
    Col::Pident,
    Col::Length,
    Col::Mismatch,
    Col::Gapopen,
    Col::Qstart,
    Col::Qend,
    Col::Sstart,
    Col::Send,
    Col::Evalue,
    Col::Bitscore,
];

#[derive(Clone, Debug)]
pub struct OutFmtSpec {
    pub kind: OutFmtKind,
    pub cols: Vec<Col>,
    pub delim: String,
    pub need_btop: bool,
    pub need_seqs: bool,
    pub need_pairwise: bool,
}

pub fn parse_outfmt(spec: &str) -> Result<OutFmtSpec, String> {
    let tokens: Vec<&str> = spec.split_whitespace().collect();
    if tokens.is_empty() {
        return Err("Empty -outfmt specification".into());
    }
    let kind = match tokens[0] {
        "0" => OutFmtKind::Pairwise0,
        "6" => OutFmtKind::Tabular6,
        "7" => OutFmtKind::Tabular7,
        "10" => OutFmtKind::Csv10,
        other => {
            return Err(format!(
                "Unsupported -outfmt mode '{other}'. Supported modes: 0 (pairwise), 6 (tabular), 7 (commented tabular), 10 (CSV)."
            ));
        }
    };
    let mut delim = if kind == OutFmtKind::Csv10 {
        ",".to_string()
    } else {
        "\t".to_string()
    };
    let mut cols = Vec::new();
    for &tok in &tokens[1..] {
        if let Some(d) = tok.strip_prefix("delim=") {
            delim = d.to_string();
        } else if tok == "std" {
            cols.extend_from_slice(&STD_COLS);
        } else {
            cols.push(Col::from_kw(tok)?);
        }
    }
    if cols.is_empty() {
        cols.extend_from_slice(&STD_COLS);
    }
    let need_btop = cols.contains(&Col::Btop);
    let need_seqs = cols.contains(&Col::Qseq) || cols.contains(&Col::Sseq);
    let need_pairwise = kind == OutFmtKind::Pairwise0;
    Ok(OutFmtSpec {
        kind,
        cols,
        delim,
        need_btop,
        need_seqs,
        need_pairwise,
    })
}

#[derive(Clone, Debug)]
pub struct FinalHsp {
    pub qseqid: String,
    pub qtitle: String,
    pub sseqid: String,
    pub stitle: String,
    pub pident: f64,
    pub length: usize,
    pub nident: usize,
    pub positive: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub gaps: usize,
    pub qstart: usize,
    pub qend: usize,
    pub sstart: usize,
    pub send: usize,
    pub evalue: f64,
    pub bitscore: f64,
    pub score: i32,
    pub qlen: usize,
    pub slen: usize,
    pub qcovs: usize,
    pub qcovhsp: usize,
    pub btop: String,
    pub qseq: String,
    pub sseq: String,
    pub q_aln: Vec<u8>,
    pub mid_aln: Vec<u8>,
    pub s_aln: Vec<u8>,
    pub subj_oid: u32,
}

pub fn format_evalue(ev: f64) -> String {
    if ev < 1e-180 {
        "0.0".to_string()
    } else if ev < 1e-4 {
        let s = format!("{:.2e}", ev);
        if let Some((m, e)) = s.split_once('e') {
            if let Ok(exp) = e.parse::<i32>() {
                return if exp < 0 {
                    format!("{m}e-{:02}", -exp)
                } else {
                    format!("{m}e+{:02}", exp)
                };
            }
        }
        s
    } else if ev < 1.0 {
        format!("{:.3}", ev)
    } else if ev < 10.0 {
        format!("{:.2}", ev)
    } else {
        format!("{:.1}", ev)
    }
}

pub fn format_bitscore(bs: f64) -> String {
    if bs >= 100.0 {
        format!("{:.0}", bs)
    } else {
        format!("{:.1}", bs)
    }
}

pub fn write_pairwise_header(
    w: &mut impl Write,
    rps_db: &RpsDb,
    target_label: &str,
    target_num_seqs: usize,
    target_total_len: i64,
) -> Result<(), String> {
    writeln!(w, "DELTABLAST 2.9.0+\n").map_err(|e| e.to_string())?;
    writeln!(
        w,
        "Reference for DELTA-BLAST: Grzegorz M. Boratyn, Alejandro A.\n\
         Schaffer, Richa Agarwala, Stephen F. Altschul, David J. Lipman and\n\
         Thomas L. Madden (2012) \"Domain enhanced lookup time accelerated\n\
         BLAST\", Biology Direct 7:12.\n"
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "Conserved Domain Database: {}\n           {} sequences; {} total letters\n",
        rps_db.title,
        rps_db.profiles.len(),
        rps_db.total_letters
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "Database: {}\n           {} sequences; {} total letters\n",
        target_label, target_num_seqs, target_total_len
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn write_domain_hits_section(
    w: &mut impl Write,
    spec: &OutFmtSpec,
    qtitle: &str,
    qlen: usize,
    rps_db: &RpsDb,
    domain_hits: &[RpsDomainHit],
    line_length: usize,
) -> Result<(), String> {
    match spec.kind {
        OutFmtKind::Pairwise0 => {
            writeln!(w, "Results from domain search\n").map_err(|e| e.to_string())?;
            writeln!(w, "Query= {qtitle}\n\nLength={qlen}").map_err(|e| e.to_string())?;
            if domain_hits.is_empty() {
                writeln!(w, "\n***** No conserved domain hits found *****\n")
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            writeln!(
                w,
                "                                                                      Score        E\n\
                 Sequences producing significant alignments:                          (Bits)     Value\n"
            )
            .map_err(|e| e.to_string())?;
            for h in domain_hits {
                let p = &rps_db.profiles[h.prof_id];
                let mut desc = format!("{} {}", p.id, p.title);
                if desc.len() > 67 {
                    desc.truncate(64);
                    desc.push_str("...");
                }
                writeln!(
                    w,
                    "{:<68} {:<10} {}",
                    desc,
                    format_bitscore(h.bitscore),
                    format_evalue(h.evalue)
                )
                .map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
            for h in domain_hits {
                let p = &rps_db.profiles[h.prof_id];
                writeln!(w, ">{} {}", p.id, p.title).map_err(|e| e.to_string())?;
                writeln!(w, "Length={}\n", p.len).map_err(|e| e.to_string())?;
                let pct_id = if h.length > 0 {
                    (h.identical * 100 + h.length / 2) / h.length
                } else {
                    0
                };
                let pct_pos = if h.length > 0 {
                    (h.positives * 100 + h.length / 2) / h.length
                } else {
                    0
                };
                let pct_gap = if h.length > 0 {
                    (h.gaps * 100 + h.length / 2) / h.length
                } else {
                    0
                };
                writeln!(
                    w,
                    " Score = {} bits ({}),  Expect = {}, Method: Composition-based stats.",
                    format_bitscore(h.bitscore),
                    h.raw_score,
                    format_evalue(h.evalue)
                )
                .map_err(|e| e.to_string())?;
                writeln!(
                    w,
                    " Identities = {}/{} ({}%), Positives = {}/{} ({}%), Gaps = {}/{} ({}%)\n",
                    h.identical, h.length, pct_id, h.positives, h.length, pct_pos, h.gaps, h.length, pct_gap
                )
                .map_err(|e| e.to_string())?;
                write_aligned_blocks(
                    w,
                    &h.qseq_aln,
                    &h.mid_aln,
                    &h.sseq_aln,
                    h.qstart,
                    h.sstart,
                    line_length,
                )?;
            }
            writeln!(w, "\nLambda      K        H\n   0.267   0.0410   0.140\n")
                .map_err(|e| e.to_string())?;
        }
        OutFmtKind::Tabular7 => {
            writeln!(w, "# DELTABLAST 2.9.0+ (Domain search)").map_err(|e| e.to_string())?;
            writeln!(w, "# Query: {qtitle}").map_err(|e| e.to_string())?;
            writeln!(w, "# Conserved Domain Database: {}", rps_db.title)
                .map_err(|e| e.to_string())?;
            writeln!(w, "# {} domain hits found", domain_hits.len()).map_err(|e| e.to_string())?;
            for h in domain_hits {
                let p = &rps_db.profiles[h.prof_id];
                writeln!(
                    w,
                    "# Domain: {}\tqstart={}\tqend={}\tsstart={}\tsend={}\tevalue={}\tbitscore={}",
                    p.id,
                    h.qstart,
                    h.qend,
                    h.sstart,
                    h.send,
                    format_evalue(h.evalue),
                    format_bitscore(h.bitscore)
                )
                .map_err(|e| e.to_string())?;
            }
        }
        OutFmtKind::Tabular6 | OutFmtKind::Csv10 => {
            // In BLAST+ tabular/CSV mode, domain hits are not mixed into target rows
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn write_iteration_hits(
    w: &mut impl Write,
    iteration: usize,
    num_iterations: usize,
    db_label: &str,
    qtitle: &str,
    qlen: usize,
    spec: &OutFmtSpec,
    hsps: &[FinalHsp],
    converged: bool,
    line_length: usize,
    num_descriptions: usize,
    num_alignments: usize,
) -> Result<(), String> {
    if spec.kind == OutFmtKind::Pairwise0 {
        if num_iterations != 1 {
            writeln!(w, "Results from round {iteration}\n").map_err(|e| e.to_string())?;
        }
        writeln!(w, "Query= {qtitle}\n\nLength={qlen}").map_err(|e| e.to_string())?;
        if hsps.is_empty() {
            writeln!(w, "\n***** No hits found *****\n").map_err(|e| e.to_string())?;
            if converged && num_iterations != 1 {
                writeln!(w, "\nSearch has CONVERGED!\n").map_err(|e| e.to_string())?;
            }
            return Ok(());
        }
        // Group HSPs by subject preserving hit order
        let mut subj_groups: Vec<Vec<&FinalHsp>> = Vec::new();
        for h in hsps {
            if let Some(last) = subj_groups.last_mut() {
                if last[0].subj_oid == h.subj_oid {
                    last.push(h);
                    continue;
                }
            }
            subj_groups.push(vec![h]);
        }
        writeln!(
            w,
            "                                                                      Score        E\n\
             Sequences producing significant alignments:                          (Bits)     Value\n"
        )
        .map_err(|e| e.to_string())?;
        for grp in subj_groups.iter().take(num_descriptions) {
            let best = grp[0];
            let mut desc = if best.stitle.starts_with(&best.sseqid) {
                best.stitle.clone()
            } else {
                format!("{} {}", best.sseqid, best.stitle)
            };
            if desc.len() > 67 {
                desc.truncate(64);
                desc.push_str("...");
            }
            writeln!(
                w,
                "{:<68} {:<10} {}",
                desc,
                format_bitscore(best.bitscore),
                format_evalue(best.evalue)
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
        for grp in subj_groups.iter().take(num_alignments) {
            let first = grp[0];
            writeln!(w, ">{} {}", first.sseqid, first.stitle).map_err(|e| e.to_string())?;
            writeln!(w, "Length={}\n", first.slen).map_err(|e| e.to_string())?;
            for h in grp {
                let pct_id = if h.length > 0 {
                    (h.nident * 100 + h.length / 2) / h.length
                } else {
                    0
                };
                let pct_pos = if h.length > 0 {
                    (h.positive * 100 + h.length / 2) / h.length
                } else {
                    0
                };
                let pct_gap = if h.length > 0 {
                    (h.gaps * 100 + h.length / 2) / h.length
                } else {
                    0
                };
                writeln!(
                    w,
                    " Score = {} bits ({}),  Expect = {}, Method: Composition-based stats.",
                    format_bitscore(h.bitscore),
                    h.score,
                    format_evalue(h.evalue)
                )
                .map_err(|e| e.to_string())?;
                writeln!(
                    w,
                    " Identities = {}/{} ({}%), Positives = {}/{} ({}%), Gaps = {}/{} ({}%)\n",
                    h.nident, h.length, pct_id, h.positive, h.length, pct_pos, h.gaps, h.length, pct_gap
                )
                .map_err(|e| e.to_string())?;
                write_aligned_blocks(
                    w,
                    &h.q_aln,
                    &h.mid_aln,
                    &h.s_aln,
                    h.qstart,
                    h.sstart,
                    line_length,
                )?;
            }
        }
        if converged && num_iterations != 1 {
            writeln!(w, "\nSearch has CONVERGED!\n").map_err(|e| e.to_string())?;
        }
        return Ok(());
    }

    if spec.kind == OutFmtKind::Tabular7 {
        writeln!(w, "# DELTABLAST 2.9.0+").map_err(|e| e.to_string())?;
        if num_iterations != 1 {
            writeln!(w, "# Iteration: {iteration}").map_err(|e| e.to_string())?;
        }
        writeln!(w, "# Query: {qtitle}").map_err(|e| e.to_string())?;
        writeln!(w, "# Database: {db_label}").map_err(|e| e.to_string())?;
        if !hsps.is_empty() {
            let labels: Vec<&str> = spec.cols.iter().map(|c| c.header_label()).collect();
            writeln!(w, "# Fields: {}", labels.join(", ")).map_err(|e| e.to_string())?;
        }
        writeln!(w, "# {} hits found", hsps.len()).map_err(|e| e.to_string())?;
    }

    let delim_bytes = spec.delim.as_bytes();
    for h in hsps {
        for (i, &col) in spec.cols.iter().enumerate() {
            if i > 0 {
                w.write_all(delim_bytes).map_err(|e| e.to_string())?;
            }
            match col {
                Col::Qseqid | Col::Qacc | Col::Qaccver => write!(w, "{}", h.qseqid),
                Col::Sseqid | Col::Sacc | Col::Saccver => write!(w, "{}", h.sseqid),
                Col::Pident => write!(w, "{:.3}", h.pident),
                Col::Length => write!(w, "{}", h.length),
                Col::Mismatch => write!(w, "{}", h.mismatch),
                Col::Gapopen => write!(w, "{}", h.gapopen),
                Col::Gaps => write!(w, "{}", h.gaps),
                Col::Qstart => write!(w, "{}", h.qstart),
                Col::Qend => write!(w, "{}", h.qend),
                Col::Sstart => write!(w, "{}", h.sstart),
                Col::Send => write!(w, "{}", h.send),
                Col::Evalue => write!(w, "{}", format_evalue(h.evalue)),
                Col::Bitscore => write!(w, "{}", format_bitscore(h.bitscore)),
                Col::Score => write!(w, "{}", h.score),
                Col::Qlen => write!(w, "{}", h.qlen),
                Col::Slen => write!(w, "{}", h.slen),
                Col::Qcovs => write!(w, "{}", h.qcovs),
                Col::Qcovhsp => write!(w, "{}", h.qcovhsp),
                Col::Btop => write!(w, "{}", h.btop),
                Col::Stitle => write!(w, "{}", h.stitle),
                Col::Qtitle => write!(w, "{}", h.qtitle),
                Col::Nident => write!(w, "{}", h.nident),
                Col::Positive => write!(w, "{}", h.positive),
                Col::Ppos => {
                    let ppos = if h.length > 0 {
                        100.0 * (h.positive as f64) / (h.length as f64)
                    } else {
                        0.0
                    };
                    write!(w, "{:.2}", ppos)
                }
                Col::Qseq => write!(w, "{}", h.qseq),
                Col::Sseq => write!(w, "{}", h.sseq),
            }
            .map_err(|e| e.to_string())?;
        }
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }

    if spec.kind == OutFmtKind::Tabular7 && converged && num_iterations != 1 {
        writeln!(w, "Search has CONVERGED!").map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn write_outfmt7_footer(w: &mut impl Write, spec: &OutFmtSpec) -> Result<(), String> {
    if spec.kind == OutFmtKind::Tabular7 {
        writeln!(w, "# BLAST processed queries").map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_aligned_blocks(
    w: &mut impl Write,
    q_aln: &[u8],
    mid_aln: &[u8],
    s_aln: &[u8],
    qstart: usize,
    sstart: usize,
    line_len: usize,
) -> Result<(), String> {
    let width = line_len.max(10);
    let total = q_aln.len();
    let mut pos = 0usize;
    let mut q_cur = qstart;
    let mut s_cur = sstart;
    while pos < total {
        let end = (pos + width).min(total);
        let q_chunk = &q_aln[pos..end];
        let m_chunk = &mid_aln[pos..end];
        let s_chunk = &s_aln[pos..end];
        let q_adv = q_chunk.iter().filter(|&&b| b != b'-').count();
        let s_adv = s_chunk.iter().filter(|&&b| b != b'-').count();
        let q_end_c = if q_adv > 0 { q_cur + q_adv - 1 } else { q_cur };
        let s_end_c = if s_adv > 0 { s_cur + s_adv - 1 } else { s_cur };
        writeln!(
            w,
            "Query  {:<5} {}  {}",
            q_cur,
            String::from_utf8_lossy(q_chunk),
            q_end_c
        )
        .map_err(|e| e.to_string())?;
        writeln!(w, "             {}", String::from_utf8_lossy(m_chunk))
            .map_err(|e| e.to_string())?;
        writeln!(
            w,
            "Sbjct  {:<5} {}  {}\n",
            s_cur,
            String::from_utf8_lossy(s_chunk),
            s_end_c
        )
        .map_err(|e| e.to_string())?;
        q_cur += q_adv;
        s_cur += s_adv;
        pos = end;
    }
    Ok(())
}

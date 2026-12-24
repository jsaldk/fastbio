//! NCBI BLAST+ compatible output formatters for `-outfmt 0`, `6`, `7`, and `10`
//! including custom column specifiers and `delim=`.

use std::fs::File;
use std::io::{self, BufWriter, Write};

use crate::engine::{Hsp, ProgramMode, QueryResult, SearchOpts};
use crate::matrix::KarlinParams;
use crate::rpsdb::RpsDb;

#[derive(Clone, Debug)]
pub enum OutFmt {
    Pairwise,
    Tabular {
        comments: bool,
        delim: String,
        cols: Vec<String>,
    },
}

const DEFAULT_TAB_COLS: &[&str] = &[
    "qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart",
    "send", "evalue", "bitscore",
];

const SUPPORTED_COLS: &[&str] = &[
    "qseqid", "qgi", "qacc", "qaccver", "qlen", "sseqid", "sallseqid", "sgi", "sacc", "saccver",
    "sallacc", "slen", "qstart", "qend", "sstart", "send", "qseq", "sseq", "evalue", "bitscore",
    "score", "length", "pident", "nident", "mismatch", "positive", "gapopen", "gaps", "ppos",
    "frames", "qframe", "sframe", "btop", "qcovs", "qcovhsp", "stitle", "salltitles", "qtitle",
    "std",
];

pub fn parse_outfmt(spec: &str) -> Result<OutFmt, String> {
    let toks: Vec<&str> = spec.split_whitespace().collect();
    if toks.is_empty() {
        return Err("empty -outfmt specification".into());
    }
    let code = toks[0]
        .parse::<u32>()
        .map_err(|_| format!("invalid -outfmt code: '{}'", toks[0]))?;

    match code {
        0 => {
            if toks.len() > 1 {
                return Err("-outfmt 0 does not accept custom columns".into());
            }
            Ok(OutFmt::Pairwise)
        }
        6 | 7 | 10 => {
            let mut delim = if code == 10 {
                ",".to_string()
            } else {
                "\t".to_string()
            };
            let mut cols: Vec<String> = Vec::new();
            for &t in &toks[1..] {
                if let Some(d) = t.strip_prefix("delim=") {
                    delim = d.to_string();
                } else if t == "std" {
                    for &c in DEFAULT_TAB_COLS {
                        cols.push(c.to_string());
                    }
                } else {
                    if !SUPPORTED_COLS.contains(&t) {
                        return Err(format!("unsupported -outfmt column specifier: '{t}'"));
                    }
                    cols.push(t.to_string());
                }
            }
            if cols.is_empty() {
                cols = DEFAULT_TAB_COLS.iter().map(|s| s.to_string()).collect();
            }
            Ok(OutFmt::Tabular {
                comments: code == 7,
                delim,
                cols,
            })
        }
        _ => Err(format!(
            "unsupported -outfmt '{code}' (supported: 0, 6, 7, 10)"
        )),
    }
}

pub fn write_results(
    db: &RpsDb,
    results: &[QueryResult],
    opts: &SearchOpts,
    params: &KarlinParams,
    fmt: &OutFmt,
) -> Result<(), String> {
    if opts.out_path == "-" {
        let stdout = io::stdout();
        let mut w = BufWriter::new(stdout.lock());
        render_all(&mut w, db, results, opts, params, fmt)
            .map_err(|e| format!("write stdout failed: {e}"))?;
        w.flush().map_err(|e| format!("flush stdout failed: {e}"))
    } else {
        let f = File::create(&opts.out_path)
            .map_err(|e| format!("failed to create output '{}': {e}", opts.out_path))?;
        let mut w = BufWriter::new(f);
        render_all(&mut w, db, results, opts, params, fmt)
            .map_err(|e| format!("write '{}' failed: {e}", opts.out_path))?;
        w.flush()
            .map_err(|e| format!("flush '{}' failed: {e}", opts.out_path))
    }
}

fn render_all<W: Write>(
    w: &mut W,
    db: &RpsDb,
    results: &[QueryResult],
    opts: &SearchOpts,
    params: &KarlinParams,
    fmt: &OutFmt,
) -> io::Result<()> {
    match fmt {
        OutFmt::Pairwise => render_pairwise(w, db, results, opts, params),
        OutFmt::Tabular {
            comments,
            delim,
            cols,
        } => render_tabular(w, db, results, opts, *comments, delim, cols),
    }
}

fn prog_header(prog: ProgramMode) -> &'static str {
    match prog {
        ProgramMode::RpsBlast => "RPSBLAST 2.9.0+",
        ProgramMode::RpsTblastn => "RPSTBLASTN 2.9.0+",
        ProgramMode::MakeProfileDb => "MAKEPROFILEDB 2.9.0+",
    }
}

fn format_evalue(ev: f64) -> String {
    if ev == 0.0 || ev < 1e-180 {
        return "0.0".to_string();
    }
    if ev < 1e-4 {
        format!("{ev:.2e}")
    } else if ev < 0.01 {
        format!("{ev:.2e}")
    } else if ev < 0.1 {
        format!("{ev:.3}")
    } else if ev < 1.0 {
        format!("{ev:.2}")
    } else if ev < 10.0 {
        format!("{ev:.1}")
    } else {
        format!("{ev:.0}")
    }
}

fn format_bitscore(bits: f64) -> String {
    if bits >= 100.0 {
        format!("{bits:.0}")
    } else {
        format!("{bits:.1}")
    }
}

fn format_btop(q: &[u8], s: &[u8]) -> String {
    let mut out = String::new();
    let mut run = 0usize;
    for (&qc, &sc) in q.iter().zip(s.iter()) {
        if qc == sc && qc != b'-' {
            run += 1;
        } else {
            if run > 0 {
                out.push_str(&run.to_string());
                run = 0;
            }
            out.push(qc as char);
            out.push(sc as char);
        }
    }
    if run > 0 {
        out.push_str(&run.to_string());
    }
    out
}

fn render_tabular<W: Write>(
    w: &mut W,
    db: &RpsDb,
    results: &[QueryResult],
    opts: &SearchOpts,
    comments: bool,
    delim: &str,
    cols: &[String],
) -> io::Result<()> {
    let prog = prog_header(opts.program);
    for qr in results {
        let total_hits: usize = qr.subjects.iter().map(|s| s.hsps.len()).sum();
        if comments {
            writeln!(w, "# {prog}")?;
            writeln!(w, "# Query: {}", qr.query_title)?;
            writeln!(w, "# Database: {}", db.db_path)?;
            if total_hits > 0 {
                writeln!(w, "# Fields: {}", cols.join(", "))?;
            }
            writeln!(w, "# {total_hits} hits found")?;
        }
        for subj in &qr.subjects {
            let prof = &db.profiles[subj.prof_id];
            // Precompute qcovs if requested
            let need_qcovs = cols.iter().any(|c| c == "qcovs");
            let qcovs = if need_qcovs && qr.query_len > 0 {
                let mut intervals: Vec<(usize, usize)> = subj
                    .hsps
                    .iter()
                    .map(|h| (h.qstart.min(h.qend), h.qstart.max(h.qend)))
                    .collect();
                intervals.sort_unstable();
                let mut covered = 0usize;
                let mut cur_s = 0usize;
                let mut cur_e = 0usize;
                for (a, b) in intervals {
                    if cur_e == 0 {
                        cur_s = a;
                        cur_e = b;
                    } else if a <= cur_e + 1 {
                        cur_e = cur_e.max(b);
                    } else {
                        covered += cur_e - cur_s + 1;
                        cur_s = a;
                        cur_e = b;
                    }
                }
                if cur_e > 0 {
                    covered += cur_e - cur_s + 1;
                }
                ((covered as f64) * 100.0 / (qr.query_len as f64)).round() as usize
            } else {
                0
            };

            for hsp in &subj.hsps {
                for (ci, col) in cols.iter().enumerate() {
                    if ci > 0 {
                        w.write_all(delim.as_bytes())?;
                    }
                    write_tab_field(w, col, qr, prof, hsp, qcovs)?;
                }
                w.write_all(b"\n")?;
            }
        }
    }
    if comments {
        writeln!(w, "# BLAST processed {} queries", results.len())?;
    }
    Ok(())
}

fn write_tab_field<W: Write>(
    w: &mut W,
    col: &str,
    qr: &QueryResult,
    prof: &crate::rpsdb::ProfileMeta,
    hsp: &Hsp,
    qcovs: usize,
) -> io::Result<()> {
    match col {
        "qseqid" => write!(w, "{}", qr.query_id),
        "qgi" => write!(w, "0"),
        "qacc" | "qaccver" => write!(w, "{}", qr.query_acc),
        "qlen" => write!(w, "{}", qr.query_len),
        "qtitle" => write!(w, "{}", qr.query_title),
        "sseqid" | "sallseqid" => write!(w, "{}", prof.id),
        "sgi" => write!(w, "0"),
        "sacc" | "saccver" | "sallacc" => write!(w, "{}", prof.acc),
        "slen" => write!(w, "{}", prof.len),
        "stitle" | "salltitles" => write!(w, "{}", prof.title),
        "qstart" => write!(w, "{}", hsp.qstart),
        "qend" => write!(w, "{}", hsp.qend),
        "sstart" => write!(w, "{}", hsp.sstart),
        "send" => write!(w, "{}", hsp.send),
        "qseq" => w.write_all(&hsp.qseq_aln),
        "sseq" => w.write_all(&hsp.sseq_aln),
        "evalue" => write!(w, "{}", format_evalue(hsp.evalue)),
        "bitscore" => write!(w, "{}", format_bitscore(hsp.bitscore)),
        "score" => write!(w, "{}", hsp.raw_score),
        "length" => write!(w, "{}", hsp.length),
        "pident" => {
            let p = (hsp.identical as f64) * 100.0 / (hsp.length.max(1) as f64);
            write!(w, "{p:.3}")
        }
        "nident" => write!(w, "{}", hsp.identical),
        "mismatch" => write!(w, "{}", hsp.mismatches),
        "positive" => write!(w, "{}", hsp.positives),
        "gapopen" => write!(w, "{}", hsp.gapopen),
        "gaps" => write!(w, "{}", hsp.gaps),
        "ppos" => {
            let p = (hsp.positives as f64) * 100.0 / (hsp.length.max(1) as f64);
            write!(w, "{p:.2}")
        }
        "qframe" => write!(w, "{}", hsp.qframe),
        "sframe" => write!(w, "0"),
        "frames" => write!(w, "{}/0", hsp.qframe),
        "btop" => write!(w, "{}", format_btop(&hsp.qseq_aln, &hsp.sseq_aln)),
        "qcovs" => write!(w, "{qcovs}"),
        "qcovhsp" => {
            let span = hsp.qstart.abs_diff(hsp.qend) + 1;
            let c = if qr.query_len > 0 {
                ((span as f64) * 100.0 / (qr.query_len as f64)).round() as usize
            } else {
                0
            };
            write!(w, "{c}")
        }
        _ => Ok(()),
    }
}

fn render_pairwise<W: Write>(
    w: &mut W,
    db: &RpsDb,
    results: &[QueryResult],
    opts: &SearchOpts,
    params: &KarlinParams,
) -> io::Result<()> {
    writeln!(w, "{}\n\n", prog_header(opts.program))?;
    writeln!(
        w,
        "Reference: Stephen F. Altschul, Thomas L. Madden, Alejandro A.\n\
         Schaffer, Jinghui Zhang, Zheng Zhang, Webb Miller, and David J.\n\
         Lipman (1997), \"Gapped BLAST and PSI-BLAST: a new generation of\n\
         protein database search programs\", Nucleic Acids Res. 25:3389-3402.\n\n"
    )?;
    writeln!(w, "Database: {}", db.title)?;
    writeln!(
        w,
        "           {} sequences; {} total letters\n\n",
        db.profiles.len(),
        db.total_letters
    )?;

    let is_rpsblast = opts.program == ProgramMode::RpsBlast;
    let k_gapped = if is_rpsblast {
        params.k_gap * 1.2
    } else {
        params.k_gap
    };
    let line_len = opts.line_length.max(10);

    for qr in results {
        writeln!(w, "Query= {}\n", qr.query_title)?;
        writeln!(w, "Length={}", qr.query_len)?;

        if qr.subjects.is_empty() {
            writeln!(w, "\n***** No hits found *****\n")?;
        } else {
            writeln!(
                w,
                "                                                                      Score        E"
            )?;
            writeln!(
                w,
                "Sequences producing significant alignments:                          (Bits)     Value\n"
            )?;
            for subj in qr.subjects.iter().take(opts.num_descriptions) {
                let prof = &db.profiles[subj.prof_id];
                let top = &subj.hsps[0];
                let mut desc = format!("{} {}", prof.id, prof.title);
                if desc.len() > 68 {
                    desc.truncate(65);
                    desc.push_str("...");
                }
                writeln!(
                    w,
                    "{:<70}{:<11}{}",
                    desc,
                    format_bitscore(top.bitscore),
                    format_evalue(top.evalue)
                )?;
            }
            writeln!(w)?;

            for subj in qr.subjects.iter().take(opts.num_alignments) {
                let prof = &db.profiles[subj.prof_id];
                writeln!(w, ">{} {}", prof.id, prof.title)?;
                writeln!(w, "Length={}\n", prof.len)?;

                for hsp in &subj.hsps {
                    let pid = (hsp.identical * 100) / hsp.length.max(1);
                    let ppos = (hsp.positives * 100) / hsp.length.max(1);
                    let pgap = (hsp.gaps * 100) / hsp.length.max(1);
                    writeln!(
                        w,
                        " Score = {} bits ({}),  Expect = {}",
                        format_bitscore(hsp.bitscore),
                        hsp.raw_score,
                        format_evalue(hsp.evalue)
                    )?;
                    writeln!(
                        w,
                        " Identities = {}/{} ({}%), Positives = {}/{} ({}%), Gaps = {}/{} ({}%)",
                        hsp.identical,
                        hsp.length,
                        pid,
                        hsp.positives,
                        hsp.length,
                        ppos,
                        hsp.gaps,
                        hsp.length,
                        pgap
                    )?;
                    if hsp.qframe != 0 {
                        writeln!(w, " Frame = {:+}", hsp.qframe)?;
                    }
                    writeln!(w)?;

                    let mut q_cur = hsp.qstart as isize;
                    let q_step: isize = if hsp.qframe == 0 {
                        1
                    } else if hsp.qframe > 0 {
                        3
                    } else {
                        -3
                    };
                    let mut s_cur = hsp.sstart;
                    let mut off = 0usize;
                    while off < hsp.length {
                        let end = (off + line_len).min(hsp.length);
                        let q_chunk = &hsp.qseq_aln[off..end];
                        let m_chunk = &hsp.mid_aln[off..end];
                        let s_chunk = &hsp.sseq_aln[off..end];

                        let q_res = q_chunk.iter().filter(|&&c| c != b'-').count() as isize;
                        let s_res = s_chunk.iter().filter(|&&c| c != b'-').count();
                        let q_blk_start = q_cur;
                        let q_blk_end = if q_res == 0 {
                            q_cur
                        } else if q_step > 0 {
                            q_cur + q_res * q_step - 1
                        } else {
                            q_cur + q_res * q_step + 1
                        };
                        let s_blk_start = s_cur;
                        let s_blk_end = if s_res == 0 { s_cur } else { s_cur + s_res - 1 };

                        writeln!(
                            w,
                            "Query  {:<5} {}  {}",
                            q_blk_start,
                            String::from_utf8_lossy(q_chunk),
                            q_blk_end
                        )?;
                        writeln!(w, "             {}", String::from_utf8_lossy(m_chunk))?;
                        writeln!(
                            w,
                            "Sbjct  {:<5} {}  {}\n",
                            s_blk_start,
                            String::from_utf8_lossy(s_chunk),
                            s_blk_end
                        )?;

                        q_cur += q_res * q_step;
                        s_cur += s_res;
                        off = end;
                    }
                }
            }
        }

        writeln!(w, "\nLambda      K        H        a         alpha")?;
        writeln!(
            w,
            "   {:.3}    {:.3}    {:.3}    {:.3}     {:.2} \n",
            params.lambda_ungap, params.k_ungap, params.h_ungap, 0.792, 4.96
        )?;
        writeln!(w, "Gapped")?;
        writeln!(w, "Lambda      K        H        a         alpha    sigma")?;
        writeln!(
            w,
            "   {:.3}   {:.4}    {:.3}     {:.2}     {:.1}     {:.1} \n",
            params.lambda_gap,
            k_gapped,
            params.h_gap,
            params.a_gap,
            params.alpha_gap,
            params.sigma_gap
        )?;
        writeln!(w, "Effective search space used: {}\n\n", qr.eff_searchsp)?;
    }

    writeln!(w, "  Database: {}", db.title)?;
    writeln!(w, "    Posted date:  {}", db.create_time)?;
    writeln!(w, "  Number of letters in database: {}", db.total_letters)?;
    writeln!(
        w,
        "  Number of sequences in database:  {}\n\n",
        db.profiles.len()
    )?;
    writeln!(w, "Matrix: {}", db.matrix_name)?;
    writeln!(
        w,
        "Gap Penalties: Existence: {}, Extension: {}",
        db.gap_open, db.gap_extend
    )?;
    writeln!(w, "Window for multiple hits: {}", opts.window_size)?;
    Ok(())
}

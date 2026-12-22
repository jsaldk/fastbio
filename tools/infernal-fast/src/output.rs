//! Infernal 1.1.2 compatible human-readable output and `--tblout` formatters (fmt 1 & fmt 2).

use std::io::{self, Write};

use crate::cli::{CliConfig, RunMode};
use crate::cm_model::CmModel;
use crate::fasta::Sequence;
use crate::pipeline::{QueryResult, ResolvedHit};

pub fn format_evalue(ev: f64) -> String {
    if !ev.is_finite() {
        return "inf".to_string();
    }
    if ev == 0.0 {
        return "0".to_string();
    }
    // Infernal uses %9.2g formatting
    let abs = ev.abs();
    if abs >= 1e-4 && abs < 1e4 {
        let s = format!("{:.2}", ev);
        // Match C `%.2g` precision for readability
        if abs >= 10.0 {
            format!("{:.0}", ev)
        } else if abs >= 1.0 {
            let trimmed = format!("{:.1}", ev);
            trimmed.trim_end_matches(".0").to_string()
        } else {
            let _ = s;
            format_sig2(ev)
        }
    } else {
        format!("{:.1e}", ev)
            .replace("e-0", "e-0")
            .replace("e+", "e+")
    }
}

fn format_sig2(v: f64) -> String {
    let exp = v.log10().floor() as i32;
    let decimals = (1 - exp).max(0) as usize;
    let s = format!("{:.*}", decimals, v);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

pub fn write_main_output<W: Write>(
    w: &mut W,
    cfg: &CliConfig,
    models: &[CmModel],
    seqs: &[Sequence],
    results: &[QueryResult],
) -> io::Result<()> {
    let prog = match cfg.mode {
        RunMode::CmSearch => "cmsearch",
        RunMode::CmScan => "cmscan",
    };
    let desc_line = match cfg.mode {
        RunMode::CmSearch => "search CM(s) against a sequence database",
        RunMode::CmScan => "search sequence(s) against a CM database",
    };
    writeln!(w, "# {} :: {} (infernal-fast 0.1.0)", prog, desc_line)?;
    writeln!(w, "# INFERNAL 1.1.2 compatible clean-room SIMD accelerator")?;
    writeln!(w, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")?;
    match cfg.mode {
        RunMode::CmSearch => {
            writeln!(w, "# query CM file:                         {}", cfg.cm_path.display())?;
            writeln!(w, "# target sequence database:              {}", cfg.seq_path.display())?;
        }
        RunMode::CmScan => {
            writeln!(w, "# query sequence file:                   {}", cfg.seq_path.display())?;
            writeln!(w, "# target CM database:                    {}", cfg.cm_path.display())?;
        }
    }
    if let Some(ref tbl) = cfg.tblout_path {
        writeln!(w, "# tabular output of hits:                {}", tbl.display())?;
    }
    if cfg.noali {
        writeln!(w, "# show alignments in output:             no")?;
    }
    writeln!(w, "# number of worker threads:              {} [--cpu]", cfg.cpu)?;
    writeln!(w, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")?;
    writeln!(w)?;

    for (qi, res) in results.iter().enumerate() {
        match cfg.mode {
            RunMode::CmSearch => {
                let cm = &models[qi];
                writeln!(w, "Query:       {}  [CLEN={}]", cm.name, cm.clen)?;
                if let Some(ref acc) = cm.acc {
                    writeln!(w, "Accession:   {}", acc)?;
                }
                if let Some(ref desc) = cm.desc {
                    writeln!(w, "Description: {}", desc)?;
                }
                writeln!(w, "Hit scores:")?;
                writeln!(
                    w,
                    " rank     E-value  score  bias  sequence             start     end   mdl trunc   gc  description"
                )?;
                writeln!(
                    w,
                    " ----   --------- ------ -----  ------------------- ------ -------   --- ----- ----  -----------"
                )?;
                if res.hits.is_empty() {
                    writeln!(w)?;
                    writeln!(w, "   [No hits detected that satisfy reporting thresholds]")?;
                } else {
                    for (ri, h) in res.hits.iter().enumerate() {
                        writeln!(
                            w,
                            " ({:>2}) {} {:>9} {:>6.1} {:>5.1}  {:<19} {:>6} {:>7} {}  {:>3} {:>5} {:>4.2}  {}",
                            ri + 1,
                            h.inc,
                            format_evalue(h.evalue),
                            h.score,
                            h.bias,
                            h.target_name,
                            h.seq_from,
                            h.seq_to,
                            h.strand,
                            if h.is_cm { "cm" } else { "hmm" },
                            h.trunc.as_str(),
                            h.gc,
                            h.desc
                        )?;
                    }
                }
            }
            RunMode::CmScan => {
                let seq = &seqs[qi];
                writeln!(w, "Query:       {}  [L={}]", seq.name, seq.len())?;
                if !seq.desc.is_empty() {
                    writeln!(w, "Description: {}", seq.desc)?;
                }
                writeln!(w, "Hit scores:")?;
                writeln!(
                    w,
                    " rank     E-value  score  bias  modelname            start     end   mdl trunc   gc  description"
                )?;
                writeln!(
                    w,
                    " ----   --------- ------ -----  ------------------- ------ -------   --- ----- ----  -----------"
                )?;
                if res.hits.is_empty() {
                    writeln!(w)?;
                    writeln!(w, "   [No hits detected that satisfy reporting thresholds]")?;
                } else {
                    for (ri, h) in res.hits.iter().enumerate() {
                        writeln!(
                            w,
                            " ({:>2}) {} {:>9} {:>6.1} {:>5.1}  {:<19} {:>6} {:>7} {}  {:>3} {:>5} {:>4.2}  {}",
                            ri + 1,
                            h.inc,
                            format_evalue(h.evalue),
                            h.score,
                            h.bias,
                            h.target_name,
                            h.seq_from,
                            h.seq_to,
                            h.strand,
                            if h.is_cm { "cm" } else { "hmm" },
                            h.trunc.as_str(),
                            h.gc,
                            h.desc
                        )?;
                    }
                }
            }
        }

        writeln!(w)?;
        writeln!(w, "Internal CM pipeline statistics summary:")?;
        writeln!(w, "----------------------------------------")?;
        writeln!(
            w,
            "Windows   passing  local HMM SSV           filter: {:>15}",
            res.stats.ssv_windows
        )?;
        writeln!(
            w,
            "Windows   passing  local HMM Forward       filter: {:>15}",
            res.stats.lfwd_windows
        )?;
        writeln!(
            w,
            "Windows   passing glocal HMM Forward       filter: {:>15}",
            res.stats.gfwd_windows
        )?;
        writeln!(
            w,
            "Envelopes passing glocal HMM envelope defn filter: {:>15}",
            res.stats.envelopes
        )?;
        writeln!(
            w,
            "Envelopes passing  local CM  CYK           filter: {:>15}",
            res.stats.cyk_passed
        )?;
        writeln!(
            w,
            "Total CM hits reported:                            {:>15}  (includes {} truncated hit(s))",
            res.stats.hits_reported, res.stats.trunc_hits
        )?;
        writeln!(w)?;
        writeln!(w, "# Elapsed: {:.2}s", res.elapsed_secs)?;
        writeln!(w, "//")?;
    }

    writeln!(w, "[ok]")?;
    Ok(())
}

pub fn write_tblout<W: Write>(
    w: &mut W,
    cfg: &CliConfig,
    results: &[QueryResult],
) -> io::Result<()> {
    if cfg.tbl_fmt == 2 {
        writeln!(
            w,
            "#idx target name          accession query name           accession clan name mdl mdl from   mdl to seq from   seq to strand trunc pass   gc  bias  score   E-value inc olp anyidx afrct1 afrct2 winidx wfrct1 wfrct2 description of target"
        )?;
        writeln!(
            w,
            "#--- -------------------- --------- -------------------- --------- --------- --- -------- -------- -------- -------- ------ ----- ---- ---- ----- ------ --------- --- --- ------ ------ ------ ------ ------ ------ ---------------------"
        )?;
        for res in results {
            for (i, h) in res.hits.iter().enumerate() {
                write_tbl_row_fmt2(w, i + 1, h)?;
            }
        }
    } else {
        writeln!(
            w,
            "#target name         accession query name           accession mdl mdl from   mdl to seq from   seq to strand trunc pass   gc  bias  score   E-value inc description of target"
        )?;
        writeln!(
            w,
            "#------------------- --------- -------------------- --------- --- -------- -------- -------- -------- ------ ----- ---- ---- ----- ------ --------- --- ---------------------"
        )?;
        for res in results {
            for h in &res.hits {
                write_tbl_row_fmt1(w, h)?;
            }
        }
    }

    let prog = match cfg.mode {
        RunMode::CmSearch => "cmsearch",
        RunMode::CmScan => "cmscan",
    };
    let pmode = match cfg.mode {
        RunMode::CmSearch => "SEARCH",
        RunMode::CmScan => "SCAN",
    };
    writeln!(w, "#")?;
    writeln!(w, "# Program:         {} (infernal-fast 0.1.0)", prog)?;
    writeln!(w, "# Version:         1.1.2-compatible")?;
    writeln!(w, "# Pipeline mode:   {}", pmode)?;
    match cfg.mode {
        RunMode::CmSearch => {
            writeln!(w, "# Query file:      {}", cfg.cm_path.display())?;
            writeln!(w, "# Target file:     {}", cfg.seq_path.display())?;
        }
        RunMode::CmScan => {
            writeln!(w, "# Query file:      {}", cfg.seq_path.display())?;
            writeln!(w, "# Target file:     {}", cfg.cm_path.display())?;
        }
    }
    writeln!(w, "# [ok]")?;
    Ok(())
}

fn write_tbl_row_fmt1<W: Write>(w: &mut W, h: &ResolvedHit) -> io::Result<()> {
    writeln!(
        w,
        "{:<20} {:<9} {:<20} {:<9} {:>3} {:>8} {:>8} {:>8} {:>8} {:>6} {:>5} {:>4} {:>4.2} {:>5.1} {:>6.1} {:>9} {:<3} {}",
        h.target_name,
        h.target_acc,
        h.query_name,
        h.query_acc,
        if h.is_cm { "cm" } else { "hmm" },
        h.mdl_from,
        h.mdl_to,
        h.seq_from,
        h.seq_to,
        h.strand,
        h.trunc.as_str(),
        h.pass,
        h.gc,
        h.bias,
        h.score,
        format_evalue(h.evalue),
        h.inc,
        h.desc
    )
}

fn write_tbl_row_fmt2<W: Write>(w: &mut W, idx: usize, h: &ResolvedHit) -> io::Result<()> {
    writeln!(
        w,
        "{:<4} {:<20} {:<9} {:<20} {:<9} {:<9} {:>3} {:>8} {:>8} {:>8} {:>8} {:>6} {:>5} {:>4} {:>4.2} {:>5.1} {:>6.1} {:>9}  {}   {}       -      -      -      -      -      - {}",
        idx,
        h.target_name,
        h.target_acc,
        h.query_name,
        h.query_acc,
        "-",
        if h.is_cm { "cm" } else { "hmm" },
        h.mdl_from,
        h.mdl_to,
        h.seq_from,
        h.seq_to,
        h.strand,
        h.trunc.as_str(),
        h.pass,
        h.gc,
        h.bias,
        h.score,
        format_evalue(h.evalue),
        h.inc,
        h.olp,
        h.desc
    )
}

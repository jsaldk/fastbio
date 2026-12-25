//! Exact drop-in tRNAscan-SE output formatters:
//! - Tabular results (`-o`, `-b`, `-H`, `-N`, `-y`)
//! - ACeDB format (`-a`)
//! - Secondary structure cloverleaf (`-f`)
//! - Run summary & isotype/anticodon table (`-m`)
//! - Missed sequences FASTA (`-M`)

use crate::cli::CliConfig;
use crate::engine::RunSummary;
use crate::genetic_code::anticodon_to_codon;
use std::collections::HashMap;
use std::fmt::Write as FmtWrite;

pub fn format_tabular(cfg: &CliConfig, summary: &RunSummary) -> String {
    let total_hits: usize = summary.results.iter().map(|r| r.hits.len()).sum();
    let mut out = String::with_capacity(256 + total_hits * 72);
    let max_name = summary
        .results
        .iter()
        .filter(|r| !r.hits.is_empty())
        .map(|r| r.name.len())
        .max()
        .unwrap_or(8)
        .max(8);

    if !cfg.brief {
        let codon_hdr = "Codon";
        let anti_hdr = if cfg.show_codons { "mRNA" } else { "Anti" };
        if cfg.show_hmm_2str {
            let _ = writeln!(
                out,
                "{:<w$}\t\ttRNA   \tBounds \ttRNA\t{}\tIntron Bounds\tCove\tHMM\t2'Str",
                "Sequence",
                anti_hdr,
                w = max_name
            );
            let _ = writeln!(
                out,
                "{:<w$}\ttRNA #\tBegin  \tEnd    \tType\t{}\tBegin\tEnd\tScore\tScore\tScore",
                "Name",
                codon_hdr,
                w = max_name
            );
            let _ = writeln!(
                out,
                "{:<w$}\t------\t----   \t------ \t----\t-----\t-----\t----\t------\t-----\t-----",
                "--------",
                w = max_name
            );
        } else if cfg.show_origin {
            let _ = writeln!(
                out,
                "{:<w$}\t\ttRNA   \tBounds \ttRNA\t{}\tIntron Bounds\tCove\tHit",
                "Sequence",
                anti_hdr,
                w = max_name
            );
            let _ = writeln!(
                out,
                "{:<w$}\ttRNA #\tBegin  \tEnd    \tType\t{}\tBegin\tEnd\tScore\tOrigin",
                "Name",
                codon_hdr,
                w = max_name
            );
            let _ = writeln!(
                out,
                "{:<w$}\t------\t----   \t------ \t----\t-----\t-----\t----\t------\t------",
                "--------",
                w = max_name
            );
        } else {
            let _ = writeln!(
                out,
                "{:<w$}\t\ttRNA   \tBounds \ttRNA\t{}\tIntron Bounds\tCove",
                "Sequence",
                anti_hdr,
                w = max_name
            );
            let _ = writeln!(
                out,
                "{:<w$}\ttRNA #\tBegin  \tEnd    \tType\t{}\tBegin\tEnd\tScore",
                "Name",
                codon_hdr,
                w = max_name
            );
            let _ = writeln!(
                out,
                "{:<w$}\t------\t----   \t------ \t----\t-----\t-----\t----\t------",
                "--------",
                w = max_name
            );
        }
    }

    for res in &summary.results {
        for (idx, h) in res.hits.iter().enumerate() {
            let ac_col = if cfg.show_codons {
                anticodon_to_codon(&h.anticodon)
            } else {
                h.anticodon.clone()
            };
            if cfg.show_hmm_2str {
                let _ = writeln!(
                    out,
                    "{:<w$}\t{}\t{:<7}\t{:<7}\t{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}",
                    res.name,
                    idx + 1,
                    h.begin,
                    h.end,
                    h.trna_type,
                    ac_col,
                    h.intron_begin,
                    h.intron_end,
                    h.total_score,
                    h.primary_score,
                    h.secondary_score,
                    w = max_name
                );
            } else if cfg.show_origin {
                let _ = writeln!(
                    out,
                    "{:<w$}\t{}\t{:<7}\t{:<7}\t{}\t{}\t{}\t{}\t{:.2}\tBo",
                    res.name,
                    idx + 1,
                    h.begin,
                    h.end,
                    h.trna_type,
                    ac_col,
                    h.intron_begin,
                    h.intron_end,
                    h.total_score,
                    w = max_name
                );
            } else {
                let _ = writeln!(
                    out,
                    "{:<w$}\t{}\t{:<7}\t{:<7}\t{}\t{}\t{}\t{}\t{:.2}",
                    res.name,
                    idx + 1,
                    h.begin,
                    h.end,
                    h.trna_type,
                    ac_col,
                    h.intron_begin,
                    h.intron_end,
                    h.total_score,
                    w = max_name
                );
            }
        }
    }
    out
}

pub fn format_acedb(summary: &RunSummary) -> String {
    let mut out = String::new();
    for res in &summary.results {
        for (idx, h) in res.hits.iter().enumerate() {
            let trna_id = format!("{}.trna{}", res.name, idx + 1);
            let _ = writeln!(out, "Sequence\t{}", res.name);
            let _ = writeln!(out, "Subsequence\t{} {} {}", trna_id, h.begin, h.end);
            let _ = writeln!(out);
            let _ = writeln!(out, "Sequence\t{}", trna_id);
            let _ = writeln!(out, "Source\t{}", res.name);
            if h.is_pseudo {
                let _ = writeln!(out, "Brief_identification \"tRNA-Pseudo\"");
            } else {
                let _ = writeln!(out, "Brief_identification \"tRNA-{}\"", h.trna_type);
                let _ = writeln!(
                    out,
                    "Transcript tRNA \"{} tRNA anticodon {}\"",
                    h.trna_type, h.anticodon
                );
            }
            let _ = writeln!(out, "Score {:.2}", h.total_score);
            let _ = writeln!(out);
        }
    }
    out
}

pub fn format_structures(summary: &RunSummary) -> String {
    let total_hits: usize = summary.results.iter().map(|r| r.hits.len()).sum();
    let mut out = String::with_capacity(total_hits * 360);
    for res in &summary.results {
        for (idx, h) in res.hits.iter().enumerate() {
            let len = h.seq_display.len();
            let _ = writeln!(
                out,
                "{}.trna{} ({}-{})\tLength: {} bp",
                res.name,
                idx + 1,
                h.begin,
                h.end,
                len
            );
            let _ = writeln!(
                out,
                "Type: {}\tAnticodon: {} at {}-{} ({}-{})\tScore: {:.2}",
                h.trna_type,
                h.anticodon,
                h.ac_local_start,
                h.ac_local_end,
                h.ac_genomic_begin,
                h.ac_genomic_end,
                h.total_score
            );
            if h.intron_begin > 0 {
                let _ = writeln!(
                    out,
                    "Possible intron: {}-{} ({}-{})",
                    h.intron_local_start, h.intron_local_end, h.intron_begin, h.intron_end
                );
            }
            // Ruler matching tRNAscan-SE (* every 10bp, | at 5bp)
            let mut ruler = String::with_capacity(len + 5);
            ruler.push_str("     ");
            for pos in 1..=len {
                if pos % 10 == 0 {
                    ruler.push('|');
                } else if pos % 5 == 0 {
                    ruler.push('*');
                } else {
                    ruler.push(' ');
                }
            }
            let _ = writeln!(out, "{ruler}");
            let _ = writeln!(out, "Seq: {}", h.seq_display);
            let _ = writeln!(out, "Str: {}", h.struct_str);
            let _ = writeln!(out);
        }
    }
    out
}

const ISOTYPE_TABLE: &[(&str, &[&str])] = &[
    ("Ala", &["AGC", "GGC", "CGC", "TGC"]),
    ("Gly", &["ACC", "GCC", "CCC", "TCC"]),
    ("Pro", &["AGG", "GGG", "CGG", "TGG"]),
    ("Thr", &["AGT", "GGT", "CGT", "TGT"]),
    ("Val", &["AAC", "GAC", "CAC", "TAC"]),
    ("Ser", &["AGA", "GGA", "CGA", "TGA", "ACT", "GCT"]),
    ("Arg", &["ACG", "GCG", "CCG", "TCG", "CCT", "TCT"]),
    ("Leu", &["AAG", "GAG", "CAG", "TAG", "CAA", "TAA"]),
    ("Phe", &["AAA", "GAA"]),
    ("Asn", &["ATT", "GTT"]),
    ("Lys", &["CTT", "TTT"]),
    ("Asp", &["ATC", "GTC"]),
    ("Glu", &["CTC", "TTC"]),
    ("His", &["ATG", "GTG"]),
    ("Gln", &["CTG", "TTG"]),
    ("Ile", &["AAT", "GAT", "TAT"]),
    ("Met", &["CAT"]),
    ("Tyr", &["ATA", "GTA"]),
    ("Sup", &["CTA", "TTA"]),
    ("Cys", &["ACA", "GCA"]),
    ("Trp", &["CCA"]),
    ("SeC", &["TCA"]),
];

pub fn format_stats(cfg: &CliConfig, summary: &RunSummary) -> String {
    let mut out = String::new();
    let total_seqs = summary.results.len();
    let seqs_with_hits = summary.results.iter().filter(|r| !r.hits.is_empty()).count();
    let total_trnas: usize = summary.results.iter().map(|r| r.hits.len()).sum();

    let mut std_aa = 0usize;
    let mut sec_cnt = 0usize;
    let mut sup_cnt = 0usize;
    let mut undet_cnt = 0usize;
    let mut pseudo_cnt = 0usize;
    let mut intron_cnt = 0usize;
    let mut ac_counts: HashMap<String, usize> = HashMap::new();
    let mut intron_by_key: HashMap<String, usize> = HashMap::new();

    for res in &summary.results {
        for h in &res.hits {
            if h.intron_begin > 0 {
                intron_cnt += 1;
                let key = format!("{}-{}", h.trna_type, h.anticodon);
                *intron_by_key.entry(key).or_insert(0) += 1;
            }
            if h.is_pseudo || h.trna_type == "Pseudo" {
                pseudo_cnt += 1;
            } else if h.trna_type.starts_with("SeC") {
                sec_cnt += 1;
                *ac_counts.entry(h.anticodon.clone()).or_insert(0) += 1;
            } else if h.trna_type == "Sup" {
                sup_cnt += 1;
                *ac_counts.entry(h.anticodon.clone()).or_insert(0) += 1;
            } else if h.trna_type == "Undet" {
                undet_cnt += 1;
            } else {
                std_aa += 1;
                *ac_counts.entry(h.anticodon.clone()).or_insert(0) += 1;
            }
        }
    }

    let _ = writeln!(out, "\ntrnascan-fast v0.2.0 scan results");
    let _ = writeln!(
        out,
        "------------------------------------------------------------"
    );
    let _ = writeln!(out, "Sequence file(s) to search:  {}", cfg.input_files.join(", "));
    let _ = writeln!(out, "Search Mode:                 {}", cfg.domain.label());
    let _ = writeln!(out, "Backend:                     {}", summary.backend_label);
    let _ = writeln!(
        out,
        "Results written to:          {}",
        cfg.out_file.as_deref().unwrap_or("stdout")
    );
    let _ = writeln!(
        out,
        "Output format:               {}",
        if cfg.acedb_format { "ACeDB" } else { "Tabular" }
    );
    let _ = writeln!(out, "Covariance model:            {}", cfg.domain.model_name());
    let _ = writeln!(out, "Score cutoff:                {:.2}", cfg.score_cutoff);
    let _ = writeln!(
        out,
        "------------------------------------------------------------\n"
    );

    let speed_bp = if summary.total_secs > 0.0 {
        (summary.total_bases as f64 * 2.0) / summary.total_secs
    } else {
        0.0
    };

    let _ = writeln!(out, "Scan Stats:");
    let _ = writeln!(out, "-----------");
    let _ = writeln!(out, "Sequences read:         {total_seqs}");
    let _ = writeln!(out, "Seqs w/at least 1 hit:  {seqs_with_hits}");
    let _ = writeln!(
        out,
        "Bases read:             {} (x2 for both strands)",
        summary.total_bases
    );
    let _ = writeln!(out, "Stage 1 candidates:     {}", summary.total_candidates);
    let _ = writeln!(out, "Confirmed tRNAs:        {total_trnas}");
    let _ = writeln!(out, "Stage 1 wall time:      {:.4} s", summary.stage1_secs);
    let _ = writeln!(out, "Stage 2 wall time:      {:.4} s", summary.stage2_secs);
    let _ = writeln!(out, "Total wall time:        {:.4} s", summary.total_secs);
    let _ = writeln!(out, "Overall scan speed:     {:.1} bp/sec\n", speed_bp);

    let _ = writeln!(out, "Summary");
    let _ = writeln!(out, "--------");
    let _ = writeln!(out, "tRNAs decoding Standard 20 AA:              {std_aa}");
    let _ = writeln!(out, "Selenocysteine tRNAs (TCA):                 {sec_cnt}");
    let _ = writeln!(out, "Possible suppressor tRNAs (CTA,TTA):        {sup_cnt}");
    let _ = writeln!(out, "tRNAs with undetermined/unknown isotypes:   {undet_cnt}");
    let _ = writeln!(out, "Predicted pseudogenes:                      {pseudo_cnt}");
    let _ = writeln!(out, "                                            -------");
    let _ = writeln!(out, "Total tRNAs:                                {total_trnas}\n");
    let _ = writeln!(out, "tRNAs with introns:     \t{intron_cnt}\n");

    if !intron_by_key.is_empty() {
        let mut keys: Vec<(&String, &usize)> = intron_by_key.iter().collect();
        keys.sort_by(|a, b| a.0.cmp(b.0));
        let mut line = String::from("| ");
        for (k, v) in keys {
            let _ = write!(line, "{k}: {v} | ");
        }
        let _ = writeln!(out, "{}\n", line.trim_end());
    }

    let _ = writeln!(out, "Isotype / Anticodon Counts:\n");
    for &(iso, acs) in ISOTYPE_TABLE {
        let iso_sum: usize = acs
            .iter()
            .map(|ac| *ac_counts.get(*ac).unwrap_or(&0))
            .sum();
        let label = match iso {
            "Sup" => "Supres",
            "SeC" => "SelCys",
            _ => iso,
        };
        let _ = write!(out, "{:<6}: {}\t", label, iso_sum);
        for ac in acs {
            let c = *ac_counts.get(*ac).unwrap_or(&0);
            if c > 0 {
                let _ = write!(out, "  {ac}: {:<8}", c);
            } else {
                let _ = write!(out, "  {ac}: {:<8}", "");
            }
        }
        let _ = writeln!(out);
    }

    out
}

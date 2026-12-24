//! Byte-exact MinCED 0.4.2 formatters for `.txt`, `-gff`, `-gffFull`, and `-spacers`.

use std::fmt::Write;
use std::path::{Path, PathBuf};

use crate::cli::VERSION;
use crate::crt::CrisprArray;

pub struct SeqCrisprResult {
    pub seq_id: String,
    pub seq_len: usize,
    pub arrays: Vec<CrisprArray>,
    pub elapsed_ms: u128,
}

/// Format MinCED 0.4.2 human-readable `.txt` report for all sequences with >= 1 CRISPR.
pub fn format_txt(
    results: &[SeqCrisprResult],
    seqs: &[&[u8]],
    out: &mut String,
) {
    let mut global_idx = 0usize;
    for (r, seq) in results.iter().zip(seqs.iter()) {
        if r.arrays.is_empty() {
            continue;
        }
        let _ = writeln!(out, "Sequence '{}' ({} bp)", r.seq_id, r.seq_len);
        out.push('\n');

        for arr in &r.arrays {
            global_idx += 1;
            let rl = arr.repeat_len;
            let avg_sp = arr.avg_spacer_len();
            let _ = writeln!(
                out,
                "CRISPR {}   Range: {} - {}",
                global_idx,
                arr.start_1based(),
                arr.end_1based()
            );
            out.push_str("POSITION\tREPEAT\t\t\t\tSPACER\n");
            out.push_str("--------\t");
            for _ in 0..rl {
                out.push('-');
            }
            out.push('\t');
            for _ in 0..avg_sp {
                out.push('-');
            }
            out.push('\n');

            let n_rep = arr.num_repeats();
            for i in 0..n_rep {
                let p0 = arr.repeat_starts[i];
                let rep = std::str::from_utf8(&seq[p0..p0 + rl]).unwrap_or("");
                if i + 1 < n_rep {
                    let (s0, s1) = arr.spacer_range(i);
                    let sp = std::str::from_utf8(&seq[s0..s1]).unwrap_or("");
                    let _ = writeln!(
                        out,
                        "{}\t\t{}\t{}\t[ {}, {} ]",
                        p0 + 1,
                        rep,
                        sp,
                        rl,
                        s1 - s0
                    );
                } else {
                    let _ = writeln!(out, "{}\t\t{}\t", p0 + 1, rep);
                }
            }

            out.push_str("--------\t");
            for _ in 0..rl {
                out.push('-');
            }
            out.push('\t');
            for _ in 0..avg_sp {
                out.push('-');
            }
            out.push('\n');
            let _ = writeln!(
                out,
                "Repeats: {}\tAverage Length: {}\t\tAverage Length: {}",
                n_rep, rl, avg_sp
            );
            out.push('\n');
        }

        let _ = writeln!(out, "Time to find repeats: {} ms", r.elapsed_ms);
        out.push_str("\n\n");
    }
}

/// Format MinCED 0.4.2 GFF3 (`-gff`, `-gffFull`, or 3-arg outputFile.gff).
/// In 3-arg mode (`header_per_seq = true`), MinCED writes `##gff-version 3` once per
/// input sequence (matching stock 0.4.2); in `-gff`/`-gffFull` mode (`header_per_seq = false`),
/// it writes `##gff-version 3` once at the top only when >= 1 CRISPR is found.
pub fn format_gff(
    results: &[SeqCrisprResult],
    seqs: &[&[u8]],
    gff_full: bool,
    header_per_seq: bool,
    out: &mut String,
) {
    if !header_per_seq {
        let any = results.iter().any(|r| !r.arrays.is_empty());
        if !any {
            return;
        }
        out.push_str("##gff-version 3\n");
    }
    let mut global_idx = 0usize;
    for (r, seq) in results.iter().zip(seqs.iter()) {
        if header_per_seq {
            out.push_str("##gff-version 3\n");
        }
        for arr in &r.arrays {
            global_idx += 1;
            let rl = arr.repeat_len;
            // MinCED selects the 2nd repeat (index 1) as rpt_unit_seq when >= 2 repeats exist.
            let unit_start = if arr.repeat_starts.len() >= 2 {
                arr.repeat_starts[1]
            } else {
                arr.repeat_starts[0]
            };
            let unit_seq = std::str::from_utf8(&seq[unit_start..unit_start + rl]).unwrap_or("");
            let _ = writeln!(
                out,
                "{}\tminced:{}\trepeat_region\t{}\t{}\t{}\t.\t.\tID=CRISPR{};rpt_type=direct;rpt_family=CRISPR;rpt_unit_seq={}",
                r.seq_id,
                VERSION,
                arr.start_1based(),
                arr.end_1based(),
                arr.num_repeats(),
                global_idx,
                unit_seq
            );
            if gff_full {
                for (u_idx, &p0) in arr.repeat_starts.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "{}\tminced:{}\trepeat_unit\t{}\t{}\t1\t.\t.\tParent=CRISPR{};ID=DR.CRISPR{}.{}",
                        r.seq_id,
                        VERSION,
                        p0 + 1,
                        p0 + rl,
                        global_idx,
                        global_idx,
                        u_idx + 1
                    );
                }
            }
        }
    }
}

/// Format MinCED 0.4.2 `-spacers` FASTA output.
pub fn format_spacers(
    results: &[SeqCrisprResult],
    seqs: &[&[u8]],
    out: &mut String,
) {
    let mut global_idx = 0usize;
    for (r, seq) in results.iter().zip(seqs.iter()) {
        for arr in &r.arrays {
            global_idx += 1;
            let n_sp = arr.num_repeats().saturating_sub(1);
            for i in 0..n_sp {
                let (s0, s1) = arr.spacer_range(i);
                let sp = std::str::from_utf8(&seq[s0..s1]).unwrap_or("");
                let _ = writeln!(
                    out,
                    ">{}_CRISPR_{}_spacer_{}\n{}",
                    r.seq_id,
                    global_idx,
                    i + 1,
                    sp
                );
            }
        }
    }
}

/// Derive `-spacers` FASTA output path following MinCED 0.4.2 convention:
/// strip extension from base output file (or input file if stdout) and append `_spacers.fa`.
pub fn derive_spacers_path(base: &Path) -> PathBuf {
    let s = base.to_string_lossy();
    if let Some(dot) = s.rfind('.') {
        let slash = s.rfind('/');
        if slash.map_or(true, |sl| dot > sl) {
            return PathBuf::from(format!("{}_spacers.fa", &s[..dot]));
        }
    }
    PathBuf::from(format!("{s}_spacers.fa"))
}

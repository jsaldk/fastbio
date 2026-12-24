//! PILER-CR v1.06 compatible report generator:
//! Detail Report, Summary by Similarity (with +/- strand consensus MSA),
//! Summary by Position, and optional -seq / -trimseqs consensus FASTA.

use crate::align::{build_msa_ascii, global_align_ascii, revcomp_ascii};
use crate::cli::Config;
use crate::crispr::CrisprArray;
use crate::fasta::ContigMeta;
use std::fmt::Write as FmtWrite;

const HELP_HEADER: &str = "\
Help on reading this report\n\
===========================\n\
\n\
This report has three sections: Detailed, Summary by Similarity\n\
and Summary by Position.\n\
\n\
The detailed section shows each repeat in each putative\n\
CRISPR array.\n\
\n\
The summary sections give one line for each array.\n\
\n\
An 'array' is a contiguous sequence of CRISPR repeats\n\
looking like this:\n\
\n\
    REPEAT Spacer REPEAT Spacer REPEAT ... Spacer REPEAT\n\
\n\
Within one array, repeats have high similarity and spacers\n\
are, roughly speaking, unique within a window around the array.\n\
In a given array, each repeat has a similar length, and each\n\
spacer has a similar length.\n\
\n\
Columns in the detailed section are:\n\
\n\
  Pos               Sequence position, starting at 1 for the first base.\n\
  Repeat            Length of the repeat.\n\
  %id               Identity with the consensus sequence.\n\
  Spacer            Length of spacer to the right of this repeat.\n\
  Left flank        10 bases to the left of this repeat.\n\
  Repeat            Sequence of this repeat.\n\
                      Dots indicate positions where this repeat\n\
                      agrees with the consensus sequence below.\n\
  Spacer            Sequence of spacer to the right of this repeat,\n\
                      or 10 bases if this is the last repeat.\n\
\n\
Columns in the summary sections are:\n\
\n\
  Array             Number 1, 2 ... referring back to the detailed report.\n\
  Sequence          FASTA label of the sequence. May be truncated.\n\
  Position          Start position of array.\n\
  Length            Length of array.\n\
  # Copies          Number of repeats in the array.\n\
  Repeat            Average repeat length.\n\
  Spacer            Average spacer length.\n\
  +                 +/-, indicating orientation relative to first array in group.\n\
  Distance          Distance from previous array.\n\
  Consensus         Consensus sequence.\n\
\n\
Use the -noinfo option to turn off this help.\n\
Use the -options option to get a list of command line options.\n\
\n";

#[derive(Clone, Debug)]
struct SimGroupMember {
    array_idx: usize,
    strand: char,
    oriented_cons: Vec<u8>,
}

fn cluster_by_similarity(arrays: &[CrisprArray]) -> Vec<Vec<SimGroupMember>> {
    let n = arrays.len();
    let mut visited = vec![false; n];
    let mut groups: Vec<Vec<SimGroupMember>> = Vec::new();

    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let rep = &arrays[i].consensus_ungapped;
        let mut grp = vec![SimGroupMember {
            array_idx: i,
            strand: '+',
            oriented_cons: rep.clone(),
        }];

        for j in (i + 1)..n {
            if visited[j] {
                continue;
            }
            let cand_fwd = &arrays[j].consensus_ungapped;
            let cand_rc = revcomp_ascii(cand_fwd);
            let (_, _, mf, lf) = global_align_ascii(rep, cand_fwd);
            let (_, _, mr, lr) = global_align_ascii(rep, &cand_rc);
            let id_f = if lf > 0 { mf as f64 / lf as f64 } else { 0.0 };
            let id_r = if lr > 0 { mr as f64 / lr as f64 } else { 0.0 };
            if id_f >= id_r && id_f >= 0.70 {
                visited[j] = true;
                grp.push(SimGroupMember {
                    array_idx: j,
                    strand: '+',
                    oriented_cons: cand_fwd.clone(),
                });
            } else if id_r > id_f && id_r >= 0.70 {
                visited[j] = true;
                grp.push(SimGroupMember {
                    array_idx: j,
                    strand: '-',
                    oriented_cons: cand_rc,
                });
            }
        }
        groups.push(grp);
    }
    groups
}

fn trunc_seq_label(header: &str) -> String {
    let mut s = String::with_capacity(16);
    for ch in header.chars().take(16) {
        s.push(ch);
    }
    s
}

pub fn format_report(
    arrays: &[CrisprArray],
    contigs: &[ContigMeta],
    cfg: &Config,
) -> (String, String) {
    let mut out = String::with_capacity(4096 + arrays.len() * 1024);

    if !cfg.no_info {
        out.push_str(HELP_HEADER);
    }

    let _ = writeln!(out, "pilercr v1.06 (pilercr-fast v{})", env!("CARGO_PKG_VERSION"));
    let _ = writeln!(out, "By Robert C. Edgar (clean-room native acceleration)\n");
    let _ = writeln!(
        out,
        "{}: {} putative CRISPR arrays found.",
        cfg.in_path.display(),
        arrays.len()
    );

    let groups = cluster_by_similarity(arrays);

    if arrays.is_empty() {
        return (out, String::new());
    }

    // DETAIL REPORT
    out.push_str("\n\n\nDETAIL REPORT\n\n");

    for (idx, arr) in arrays.iter().enumerate() {
        let hdr = &contigs[arr.contig_idx].header;
        let aln_w = arr.consensus_aligned.len();
        let rep_col_w = aln_w.max(6);
        let rep_dashes = "=".repeat(rep_col_w);
        let rep_hdr_pad = " ".repeat(rep_col_w.saturating_sub(6));

        let _ = writeln!(out, "\n\nArray {}", idx + 1);
        let _ = writeln!(out, ">{hdr}\n");
        let _ = writeln!(
            out,
            "{:>10}  {:>6}  {:>6}  {:>6}  {:>10}    Repeat{}    Spacer",
            "Pos", "Repeat", "%id", "Spacer", "Left flank", rep_hdr_pad
        );
        let _ = writeln!(
            out,
            "==========  ======  ======  ======  ==========    {rep_dashes}    ======"
        );

        for cp in &arr.copies {
            let mut dot_rep = String::with_capacity(aln_w);
            for k in 0..aln_w {
                let c = cp.aligned[k];
                if c == arr.consensus_aligned[k] {
                    dot_rep.push('.');
                } else {
                    dot_rep.push(c as char);
                }
            }
            let pos_1 = cp.pos + 1;
            let sp_str = match cp.spacer_len {
                Some(sl) => format!("{sl:>6}"),
                None => "      ".to_string(),
            };
            let _ = writeln!(
                out,
                "{:>10}  {:>6}  {:>6.1}  {}  {:>10}    {:<width$}    {}",
                pos_1,
                aln_w,
                cp.pct_id,
                sp_str,
                cp.left_flank,
                dot_rep,
                cp.spacer_or_right_flank,
                width = rep_col_w
            );
        }

        let cons_str = String::from_utf8_lossy(&arr.consensus_aligned);
        let _ = writeln!(
            out,
            "==========  ======  ======  ======  ==========    {rep_dashes}"
        );
        let _ = writeln!(
            out,
            "{:>10}  {:>6}          {:>6}                {}",
            arr.copies.len(),
            arr.avg_repeat_len,
            arr.avg_spacer_len,
            cons_str
        );
    }

    // SUMMARY BY SIMILARITY
    out.push_str("\n\nSUMMARY BY SIMILARITY\n\n\n\n");
    let _ = writeln!(
        out,
        "{:>5}  {:>16}  {:>10}  {:>10}  {:>8}  {:>6}  {:>6}  {}  Consensus",
        "Array", "Sequence", "Position", "Length", "# Copies", "Repeat", "Spacer", "+"
    );
    let _ = writeln!(
        out,
        "=====  ================  ==========  ==========  ========  ======  ======  =  ========="
    );

    for (gi, grp) in groups.iter().enumerate() {
        if gi > 0 {
            out.push('\n');
        }
        let seqs: Vec<Vec<u8>> = grp.iter().map(|m| m.oriented_cons.clone()).collect();
        let (aligned_cons, _) = build_msa_ascii(&seqs);

        for (mi, mem) in grp.iter().enumerate() {
            let arr = &arrays[mem.array_idx];
            let label = trunc_seq_label(&contigs[arr.contig_idx].header);
            let arr_len = arr.end.saturating_sub(arr.start);
            let cstr = String::from_utf8_lossy(&aligned_cons[mi]);
            let _ = writeln!(
                out,
                "{:>5}  {:>16}  {:>10}  {:>10}  {:>8}  {:>6}  {:>6}  {}  {}",
                mem.array_idx + 1,
                label,
                arr.start + 1,
                arr_len,
                arr.copies.len(),
                arr.avg_repeat_len,
                arr.avg_spacer_len,
                mem.strand,
                cstr
            );
        }

        if grp.len() >= 2 && !aligned_cons.is_empty() {
            let w = aligned_cons[0].len();
            let mut stars = String::with_capacity(w);
            for col in 0..w {
                let first = aligned_cons[0][col];
                let all_eq = first != b'-' && aligned_cons.iter().all(|r| r[col] == first);
                stars.push(if all_eq { '*' } else { ' ' });
            }
            let _ = writeln!(
                out,
                "{:>78}{}",
                "", stars
            );
        }
    }

    // SUMMARY BY POSITION
    out.push_str("\n\n\nSUMMARY BY POSITION\n\n");

    let mut cur_contig = usize::MAX;
    let mut prev_end_plus_sp: Option<usize> = None;

    for (idx, arr) in arrays.iter().enumerate() {
        if arr.contig_idx != cur_contig {
            cur_contig = arr.contig_idx;
            prev_end_plus_sp = None;
            let hdr = &contigs[cur_contig].header;
            let _ = writeln!(out, "\n\n>{hdr}\n");
            let _ = writeln!(
                out,
                "{:>5}  {:>16}  {:>10}  {:>10}  {:>8}  {:>6}  {:>6}  {:>10}  Consensus",
                "Array", "Sequence", "Position", "Length", "# Copies", "Repeat", "Spacer", "Distance"
            );
            let _ = writeln!(
                out,
                "=====  ================  ==========  ==========  ========  ======  ======  ==========  ========="
            );
        }

        let label = trunc_seq_label(&contigs[arr.contig_idx].header);
        let pos_1 = arr.start + 1;
        let arr_len = arr.end.saturating_sub(arr.start);
        let dist_str = match prev_end_plus_sp {
            Some(prev_edge) => format!("{:>10}", pos_1.saturating_sub(prev_edge)),
            None => "          ".to_string(),
        };
        let cons_str = String::from_utf8_lossy(&arr.consensus_ungapped);
        let _ = writeln!(
            out,
            "{:>5}  {:>16}  {:>10}  {:>10}  {:>8}  {:>6}  {:>6}  {}  {}",
            idx + 1,
            label,
            pos_1,
            arr_len,
            arr.copies.len(),
            arr.avg_repeat_len,
            arr.avg_spacer_len,
            dist_str,
            cons_str
        );
        prev_end_plus_sp = Some(pos_1 + arr_len + arr.avg_spacer_len);
    }

    // Optional -seq FASTA output
    let mut seq_out = String::new();
    if cfg.seq_path.is_some() {
        if cfg.trim_seqs {
            for grp in &groups {
                if let Some(first) = grp.first() {
                    let arr = &arrays[first.array_idx];
                    let hdr = &contigs[arr.contig_idx].header;
                    let cons_str = String::from_utf8_lossy(&arr.consensus_ungapped);
                    let _ = writeln!(
                        seq_out,
                        ">{hdr}[Array{};Pos={}]\n{cons_str}",
                        first.array_idx + 1,
                        arr.start + 1
                    );
                }
            }
        } else {
            for (idx, arr) in arrays.iter().enumerate() {
                let hdr = &contigs[arr.contig_idx].header;
                let cons_str = String::from_utf8_lossy(&arr.consensus_ungapped);
                let _ = writeln!(
                    seq_out,
                    ">{hdr}[Array{};Pos={}]\n{cons_str}",
                    idx + 1,
                    arr.start + 1
                );
            }
        }
    }

    (out, seq_out)
}

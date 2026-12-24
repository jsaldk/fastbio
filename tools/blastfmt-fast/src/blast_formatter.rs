use crate::asn1::{parse_blast4_archives, ArchiveAlign, ArchiveQuery, BlastArchive};
use crate::blastdb_read::{BlastDb, DbSeqInfo};
use crate::mmap::InputBuf;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::thread;

pub struct FormatOpts {
    pub archive: String,
    pub output: String,
    pub outfmt: String,
    pub show_gis: bool,
    pub num_descriptions: usize,
    pub num_alignments: usize,
    pub max_target_seqs: Option<usize>,
    pub line_length: usize,
    pub sort_hits: usize,
    pub sort_hsps: usize,
    pub threads: usize,
}

#[derive(Clone, Debug)]
struct OutFmtSpec {
    fmt_num: i32,
    delim: String,
    cols: Vec<String>,
}

const DEFAULT_COLS: &[&str] = &[
    "qaccver", "saccver", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart",
    "send", "evalue", "bitscore",
];

fn parse_outfmt_spec(raw: &str) -> Result<OutFmtSpec, String> {
    let toks: Vec<&str> = raw.split_ascii_whitespace().collect();
    if toks.is_empty() {
        return Err("empty -outfmt value".to_string());
    }
    let fmt_num = toks[0]
        .parse::<i32>()
        .map_err(|_| format!("invalid -outfmt format number '{}'", toks[0]))?;
    let mut delim = if fmt_num == 10 {
        ",".to_string()
    } else {
        "\t".to_string()
    };
    let mut cols: Vec<String> = Vec::new();
    for t in &toks[1..] {
        if let Some(d) = t.strip_prefix("delim=") {
            delim = d.to_string();
        } else if *t == "std" {
            cols.extend(DEFAULT_COLS.iter().map(|s| s.to_string()));
        } else {
            cols.push((*t).to_string());
        }
    }
    if matches!(fmt_num, 6 | 7 | 10) && cols.is_empty() {
        cols.extend(DEFAULT_COLS.iter().map(|s| s.to_string()));
    }
    match fmt_num {
        0 | 6 | 7 | 10 | 11 => Ok(OutFmtSpec {
            fmt_num,
            delim,
            cols,
        }),
        other => Err(format!(
            "unsupported -outfmt {other} in blastfmt-fast (supported: 0, 6, 7, 10, 11)"
        )),
    }
}

fn field_label(col: &str) -> &str {
    match col {
        "qseqid" => "query id",
        "qgi" => "query gi",
        "qacc" => "query acc.",
        "qaccver" => "query acc.ver",
        "qlen" => "query length",
        "sseqid" => "subject id",
        "sallseqid" => "subject ids",
        "sgi" => "subject gi",
        "sallgi" => "subject gis",
        "sacc" => "subject acc.",
        "saccver" => "subject acc.ver",
        "sallacc" => "subject accs.",
        "slen" => "subject length",
        "qstart" => "q. start",
        "qend" => "q. end",
        "sstart" => "s. start",
        "send" => "s. end",
        "qseq" => "query seq",
        "sseq" => "subject seq",
        "evalue" => "evalue",
        "bitscore" => "bit score",
        "score" => "score",
        "length" => "alignment length",
        "pident" => "% identity",
        "nident" => "identical",
        "mismatch" => "mismatches",
        "positive" => "positives",
        "gapopen" => "gap opens",
        "gaps" => "gaps",
        "ppos" => "% positives",
        "frames" => "query/sbjct frames",
        "qframe" => "query frame",
        "sframe" => "sbjct frame",
        "btop" => "BTOP",
        "stitle" => "subject title",
        "salltitles" => "subject titles",
        "sstrand" => "subject strand",
        "qcovs" => "% query coverage per subject",
        "qcovhsp" => "% query coverage per hsp",
        other => other,
    }
}

fn format_evalue(e: f64) -> String {
    if e <= 0.0 || e < 1.0e-180 {
        return "0.0".to_string();
    }
    if e < 1.0e-3 {
        let s = format!("{e:.2e}");
        if let Some(ep) = s.find('e') {
            let mant = &s[..ep];
            let exp_s = &s[ep + 1..];
            if let Ok(exp_i) = exp_s.parse::<i32>() {
                return format!("{mant}e{exp_i:+03}");
            }
        }
        s
    } else if e < 0.01 {
        // NCBI BLAST+ uses %.3f for [0.001, 0.01) (keeping trailing zero on 0.010).
        let s = format!("{e:.3}");
        if s == "0.010" || e >= 0.0095 {
            s
        } else {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    } else if e < 1.0 {
        // Two significant digits with trailing zero kept (matching NCBI BLAST+ %.2g/# for [0.01, 1.0)).
        let log10 = e.log10().floor() as i32;
        let dec = (1 - log10).max(0) as usize;
        format!("{e:.dec$}")
    } else if e < 10.0 {
        format!("{e:.1}")
    } else {
        format!("{e:.0}")
    }
}

fn format_evalue_pairwise(e: f64) -> String {
    if e <= 0.0 || e < 1.0e-180 {
        return "0.0".to_string();
    }
    if e < 1.0e-4 {
        let s = format!("{e:.0e}");
        if let Some(ep) = s.find('e') {
            let mant = &s[..ep];
            let exp_s = &s[ep + 1..];
            if let Ok(exp_i) = exp_s.parse::<i32>() {
                return format!("{mant}e{exp_i:+03}");
            }
        }
        s
    } else if e < 10.0 {
        format!("{e:.2}")
    } else {
        format!("{e:.0}")
    }
}

fn format_bitscore(b: f64) -> String {
    if b >= 100.0 {
        // NCBI truncates bit scores >= 100 or formats with 0 decimals using C printf %.3g/trunc.
        format!("{:.0}", b.floor())
    } else {
        format!("{b:.1}")
    }
}

fn format_bitscore_pairwise(b: f64) -> String {
    if b >= 100.0 {
        format!("{:.0}", b.floor())
    } else {
        format!("{b:.1}")
    }
}

#[derive(Clone, Debug)]
struct ComputedHsp {
    qstart: usize,
    qend: usize,
    sstart: usize,
    send: usize,
    align_len: usize,
    nident: usize,
    mismatch: usize,
    gapopen: usize,
    gaps: usize,
    positive: usize,
    pident: f64,
    ppos: f64,
    qcovhsp: f64,
    qseq: Vec<u8>,
    sseq: Vec<u8>,
    midline: Vec<u8>,
    btop: String,
    qstrand: &'static str,
    sstrand: &'static str,
    qframe: i32,
    sframe: i32,
}

const BLOSUM62_ORDER: &[u8; 24] = b"ARNDCQEGHILKMFPSTWYVBZX*";
const BLOSUM62: [[i8; 24]; 24] = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-4],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-4],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-4],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-4],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-4],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-4],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-4],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-4],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-4],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-4],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-4],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-4],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-4],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-4],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-4],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-4],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-4],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-4],
    [-2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-4],
    [-1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4],
    [ 0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-4],
    [-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1],
];

const BLOSUM62_LUT: [u8; 256] = {
    let mut lut = [255u8; 256];
    let mut i = 0usize;
    while i < BLOSUM62_ORDER.len() {
        let c = BLOSUM62_ORDER[i];
        lut[c as usize] = i as u8;
        if c >= b'A' && c <= b'Z' {
            lut[(c + 32) as usize] = i as u8;
        }
        i += 1;
    }
    lut
};

#[inline]
fn blosum62_positive(a: u8, b: u8) -> bool {
    let i = BLOSUM62_LUT[a as usize] as usize;
    let j = BLOSUM62_LUT[b as usize] as usize;
    i < 24 && j < 24 && BLOSUM62[i][j] > 0
}

fn revcomp_byte(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        b'a' => b't',
        b't' => b'a',
        b'c' => b'g',
        b'g' => b'c',
        b'R' => b'Y',
        b'Y' => b'R',
        b'S' => b'S',
        b'W' => b'W',
        b'K' => b'M',
        b'M' => b'K',
        b'B' => b'V',
        b'V' => b'B',
        b'D' => b'H',
        b'H' => b'D',
        _ => b,
    }
}

fn build_hsp_sliced(
    al: &ArchiveAlign,
    q: &ArchiveQuery,
    sseq_slice: &[u8],
    s_slice_base: usize,
    is_prot: bool,
    need_seq: bool,
) -> ComputedHsp {
    let nseg = al.lens.len();
    let mut align_len = 0usize;
    let mut gapopen = 0usize;
    let mut gaps = 0usize;

    let mut q_min = usize::MAX;
    let mut q_max = 0usize;
    let mut s_min = usize::MAX;
    let mut s_max = 0usize;

    // BLAST+ displays the query on the plus strand; flip subject when strands differ.
    let q_minus_raw = al.strands.first().map(|s| s == "minus").unwrap_or(false);
    let s_minus_raw = al.strands.get(1).map(|s| s == "minus").unwrap_or(false);
    let s_minus = q_minus_raw != s_minus_raw;
    let q_minus = false;

    let mut qseq = Vec::new();
    let mut sseq = Vec::new();

    for seg in 0..nseg {
        let len = al.lens[seg];
        let qs = al.starts.get(seg * 2).copied().unwrap_or(-1);
        let ss = al.starts.get(seg * 2 + 1).copied().unwrap_or(-1);
        align_len += len;

        if qs < 0 {
            gapopen += 1;
            gaps += len;
            if need_seq {
                qseq.resize(qseq.len() + len, b'-');
            }
        } else {
            let q0 = qs as usize;
            let q1 = q0 + len;
            q_min = q_min.min(q0);
            q_max = q_max.max(q1);
            if need_seq {
                if q0 < q.seq.len() {
                    qseq.extend_from_slice(&q.seq[q0..q1.min(q.seq.len())]);
                }
                if qseq.len() < align_len {
                    qseq.resize(align_len, b'X');
                }
            }
        }

        if ss < 0 {
            gapopen += 1;
            gaps += len;
            if need_seq {
                sseq.resize(sseq.len() + len, b'-');
            }
        } else {
            let s0 = ss as usize;
            let s1 = s0 + len;
            s_min = s_min.min(s0);
            s_max = s_max.max(s1);
            if need_seq {
                let rel0 = s0.saturating_sub(s_slice_base);
                let rel1 = s1.saturating_sub(s_slice_base).min(sseq_slice.len());
                if s_minus && rel1 > rel0 {
                    for pos in (rel0..rel1).rev() {
                        sseq.push(revcomp_byte(sseq_slice[pos]));
                    }
                } else if rel1 > rel0 {
                    sseq.extend_from_slice(&sseq_slice[rel0..rel1]);
                }
                if sseq.len() < align_len {
                    sseq.resize(align_len, b'X');
                }
            }
        }
    }

    let (qstart, qend) = if q_min <= q_max {
        if q_minus {
            (q_max, q_min + 1)
        } else {
            (q_min + 1, q_max)
        }
    } else {
        (0, 0)
    };
    let (sstart, send) = if s_min <= s_max {
        if s_minus {
            (s_max, s_min + 1)
        } else {
            (s_min + 1, s_max)
        }
    } else {
        (0, 0)
    };

    let mut midline = Vec::new();
    let mut calc_ident = 0usize;
    let mut btop = String::new();
    if need_seq {
        midline.reserve(align_len);
        let mut run_match = 0usize;
        for i in 0..align_len {
            let qc = qseq.get(i).copied().unwrap_or(b' ');
            let sc = sseq.get(i).copied().unwrap_or(b' ');
            if qc == sc && qc != b'-' {
                calc_ident += 1;
                midline.push(if is_prot { qc } else { b'|' });
                run_match += 1;
            } else {
                if run_match > 0 {
                    btop.push_str(&run_match.to_string());
                    run_match = 0;
                }
                btop.push(qc as char);
                btop.push(sc as char);
                midline.push(if is_prot && qc != b'-' && sc != b'-' && blosum62_positive(qc, sc) {
                    b'+'
                } else {
                    b' '
                });
            }
        }
        if run_match > 0 {
            btop.push_str(&run_match.to_string());
        }
    }

    let nident = if al.num_ident > 0 {
        al.num_ident
    } else {
        calc_ident
    };
    let positive = if al.num_positives > 0 {
        al.num_positives
    } else {
        nident
    };
    let mismatch = align_len.saturating_sub(nident).saturating_sub(gaps);
    let pident = if align_len > 0 {
        (nident as f64) * 100.0 / (align_len as f64)
    } else {
        0.0
    };
    let ppos = if align_len > 0 {
        (positive as f64) * 100.0 / (align_len as f64)
    } else {
        0.0
    };
    let q_aligned = q_max.saturating_sub(q_min);
    let qcovhsp = if q.length > 0 {
        (q_aligned as f64) * 100.0 / (q.length as f64)
    } else {
        0.0
    };

    let qframe = if is_prot {
        0
    } else if q_minus {
        -1
    } else {
        1
    };
    let sframe = if is_prot {
        0
    } else if s_minus {
        -1
    } else {
        1
    };

    ComputedHsp {
        qstart,
        qend,
        sstart,
        send,
        align_len,
        nident,
        mismatch,
        gapopen,
        gaps,
        positive,
        pident,
        ppos,
        qcovhsp,
        qseq,
        sseq,
        midline,
        btop,
        qstrand: if q_minus { "minus" } else { "plus" },
        sstrand: if s_minus { "minus" } else { "plus" },
        qframe,
        sframe,
    }
}

fn write_col(
    out: &mut String,
    col: &str,
    q: &ArchiveQuery,
    al: &ArchiveAlign,
    dbi: &DbSeqInfo,
    hsp: &ComputedHsp,
) {
    use std::fmt::Write as _;
    match col {
        "qseqid" => out.push_str(&q.seqid),
        "qgi" => {
            let _ = write!(out, "{}", q.gi);
        }
        "qacc" => out.push_str(&q.acc),
        "qaccver" => out.push_str(&q.accver),
        "qlen" => {
            let _ = write!(out, "{}", q.length);
        }
        "sseqid" => out.push_str(&dbi.seqid),
        "sallseqid" => out.push_str(&dbi.all_seqids),
        "sgi" | "sallgi" => {
            let _ = write!(out, "{}", dbi.gi);
        }
        "sacc" => out.push_str(&dbi.acc),
        "saccver" => out.push_str(&dbi.accver),
        "sallacc" => out.push_str(&dbi.all_accs),
        "slen" => {
            let _ = write!(out, "{}", dbi.length);
        }
        "qstart" => {
            let _ = write!(out, "{}", hsp.qstart);
        }
        "qend" => {
            let _ = write!(out, "{}", hsp.qend);
        }
        "sstart" => {
            let _ = write!(out, "{}", hsp.sstart);
        }
        "send" => {
            let _ = write!(out, "{}", hsp.send);
        }
        "qseq" => out.push_str(&String::from_utf8_lossy(&hsp.qseq)),
        "sseq" => out.push_str(&String::from_utf8_lossy(&hsp.sseq)),
        "evalue" => out.push_str(&format_evalue(al.evalue)),
        "bitscore" => out.push_str(&format_bitscore(al.bit_score)),
        "score" => {
            let _ = write!(out, "{}", al.score);
        }
        "length" => {
            let _ = write!(out, "{}", hsp.align_len);
        }
        "pident" => {
            let _ = write!(out, "{:.3}", hsp.pident);
        }
        "nident" => {
            let _ = write!(out, "{}", hsp.nident);
        }
        "mismatch" => {
            let _ = write!(out, "{}", hsp.mismatch);
        }
        "positive" => {
            let _ = write!(out, "{}", hsp.positive);
        }
        "gapopen" => {
            let _ = write!(out, "{}", hsp.gapopen);
        }
        "gaps" => {
            let _ = write!(out, "{}", hsp.gaps);
        }
        "ppos" => {
            let _ = write!(out, "{:.2}", hsp.ppos);
        }
        "qframe" => {
            let _ = write!(out, "{}", hsp.qframe);
        }
        "sframe" => {
            let _ = write!(out, "{}", hsp.sframe);
        }
        "frames" => {
            let _ = write!(out, "{}/{}", hsp.qframe, hsp.sframe);
        }
        "btop" => out.push_str(&hsp.btop),
        "stitle" => out.push_str(&dbi.title),
        "salltitles" => out.push_str(&dbi.all_titles),
        "sstrand" => out.push_str(hsp.sstrand),
        "qcovhsp" | "qcovs" => {
            let _ = write!(out, "{:.0}", hsp.qcovhsp);
        }
        _ => out.push_str("N/A"),
    }
}

fn format_tabular_row(
    spec: &OutFmtSpec,
    q: &ArchiveQuery,
    al: &ArchiveAlign,
    dbi: &DbSeqInfo,
    hsp: &ComputedHsp,
    out: &mut String,
) {
    for (ci, col) in spec.cols.iter().enumerate() {
        if ci > 0 {
            out.push_str(&spec.delim);
        }
        write_col(out, col, q, al, dbi, hsp);
    }
    out.push('\n');
}

fn subject_span(al: &ArchiveAlign) -> (usize, usize) {
    let mut s_min = usize::MAX;
    let mut s_max = 0usize;
    for (seg, &len) in al.lens.iter().enumerate() {
        let ss = al.starts.get(seg * 2 + 1).copied().unwrap_or(-1);
        if ss >= 0 {
            let s0 = ss as usize;
            s_min = s_min.min(s0);
            s_max = s_max.max(s0 + len);
        }
    }
    if s_min <= s_max {
        (s_min, s_max - s_min)
    } else {
        (0, 0)
    }
}

fn format_pairwise_query(
    archive: &BlastArchive,
    db: Option<&BlastDb>,
    q: &ArchiveQuery,
    hits: &[&ArchiveAlign],
    opts: &FormatOpts,
    is_prot: bool,
) -> String {
    let mut out = String::with_capacity(4096);
    let prog_upper = archive.program.to_ascii_uppercase();

    out.push_str(&format!("{prog_upper} {}\n\n\n", archive.version));
    out.push_str("Reference: Stephen F. Altschul, Thomas L. Madden, Alejandro A.\n");
    out.push_str("Schaffer, Jinghui Zhang, Zheng Zhang, Webb Miller, and David J.\n");
    out.push_str("Lipman (1997), \"Gapped BLAST and PSI-BLAST: a new generation of\n");
    out.push_str("protein database search programs\", Nucleic Acids Res. 25:3389-3402.\n\n\n");

    if is_prot {
        out.push_str("Reference for composition-based statistics: Alejandro A. Schaffer,\n");
        out.push_str("L. Aravind, Thomas L. Madden, Sergei Shavirin, John L. Spouge, Yuri\n");
        out.push_str("I. Wolf, Eugene V. Koonin, and Stephen F. Altschul (2001),\n");
        out.push_str("\"Improving the accuracy of PSI-BLAST protein database searches with\n");
        out.push_str("composition-based statistics and other refinements\", Nucleic Acids\n");
        out.push_str("Res. 29:2994-3005.\n\n\n\n");
    }

    if let Some(d) = db {
        out.push_str(&format!(
            "Database: {}\n           {} sequences; {} total letters\n\n\n\n",
            d.title, d.num_oids, d.total_length
        ));
    } else if !archive.database.is_empty() {
        out.push_str(&format!("Database: {}\n\n\n\n", archive.database));
    }

    out.push_str(&format!("Query= {}\n\nLength={}\n", q.title, q.length));

    if hits.is_empty() {
        out.push_str("\n\n***** No hits found *****\n\n");
        return out;
    }

    let max_desc = opts.max_target_seqs.unwrap_or(opts.num_descriptions);
    let max_aln = opts.max_target_seqs.unwrap_or(opts.num_alignments);

    out.push_str("                                                                      Score        E\n");
    out.push_str("Sequences producing significant alignments:                          (Bits)     Value\n\n");

    let mut resolved: Vec<(DbSeqInfo, Vec<u8>)> = Vec::with_capacity(hits.len());
    for al in hits {
        let info = match (db, al.subject_oid) {
            (Some(d), Some(oid)) => d.fetch_info(oid),
            _ => DbSeqInfo {
                accver: al.subject_id.clone(),
                seqid: al.subject_id.clone(),
                acc: al.subject_id.clone(),
                gi: 0,
                title: String::new(),
                all_titles: String::new(),
                all_seqids: al.subject_id.clone(),
                all_accs: al.subject_id.clone(),
                length: 0,
            },
        };
        let (s_base, s_len) = subject_span(al);
        let sseq = match (db, al.subject_oid) {
            (Some(d), Some(oid)) => d.fetch_seq_range(oid, s_base, s_len),
            _ => Vec::new(),
        };
        resolved.push((info, sseq));
    }

    for (i, al) in hits.iter().enumerate().take(max_desc) {
        let info = &resolved[i].0;
        let line_hdr = if info.title.is_empty() {
            info.seqid.clone()
        } else {
            format!("{} {}", info.seqid, info.title)
        };
        let truncated = if line_hdr.len() > 67 {
            format!("{}...", &line_hdr[..64])
        } else {
            line_hdr
        };
        let bs = format_bitscore_pairwise(al.bit_score);
        let ev = format_evalue_pairwise(al.evalue);
        out.push_str(&format!("{truncated:<70}{bs:<11}{ev}\n"));
    }

    out.push_str("\n\n");

    let ll = opts.line_length.max(1);
    for (i, al) in hits.iter().enumerate().take(max_aln) {
        let (info, sseq) = &resolved[i];
        let (s_base, _) = subject_span(al);
        let hsp = build_hsp_sliced(al, q, sseq, s_base, is_prot, true);
        let title_str = if info.title.is_empty() {
            info.seqid.clone()
        } else {
            format!("{} {}", info.seqid, info.title)
        };
        out.push_str(&format!(">{title_str}\nLength={}\n\n", info.length));
        let bs = format_bitscore_pairwise(al.bit_score);
        let ev = format_evalue_pairwise(al.evalue);
        out.push_str(&format!(" Score = {bs} bits ({}),  Expect = {ev}", al.score));
        if is_prot && al.comp_adj > 0 {
            out.push_str(", Method: Compositional matrix adjust.");
        }
        out.push('\n');
        let pid_pct = (hsp.nident as f64 * 100.0 / hsp.align_len.max(1) as f64).round() as usize;
        let gap_pct = (hsp.gaps as f64 * 100.0 / hsp.align_len.max(1) as f64).round() as usize;
        if is_prot {
            let pos_pct =
                (hsp.positive as f64 * 100.0 / hsp.align_len.max(1) as f64).round() as usize;
            out.push_str(&format!(
                " Identities = {}/{} ({}%), Positives = {}/{} ({}%), Gaps = {}/{} ({}%)\n\n",
                hsp.nident, hsp.align_len, pid_pct,
                hsp.positive, hsp.align_len, pos_pct,
                hsp.gaps, hsp.align_len, gap_pct
            ));
        } else {
            out.push_str(&format!(
                " Identities = {}/{} ({}%), Gaps = {}/{} ({}%)\n Strand={}/{}\n\n",
                hsp.nident, hsp.align_len, pid_pct,
                hsp.gaps, hsp.align_len, gap_pct,
                hsp.qstrand, hsp.sstrand
            ));
        }

        let mut qp = hsp.qstart;
        let mut sp = hsp.sstart;
        let mut off = 0usize;
        while off < hsp.align_len {
            let end = (off + ll).min(hsp.align_len);
            let qslice = &hsp.qseq[off..end];
            let mslice = &hsp.midline[off..end];
            let sslice = &hsp.sseq[off..end];
            let q_res = qslice.iter().filter(|&&b| b != b'-').count();
            let s_res = sslice.iter().filter(|&&b| b != b'-').count();
            let qe = if hsp.qstrand == "minus" {
                qp.saturating_sub(q_res.saturating_sub(1))
            } else {
                qp + q_res.saturating_sub(1)
            };
            let se = if hsp.sstrand == "minus" {
                sp.saturating_sub(s_res.saturating_sub(1))
            } else {
                sp + s_res.saturating_sub(1)
            };
            out.push_str(&format!(
                "Query  {qp:<5}{}  {qe}\n",
                String::from_utf8_lossy(qslice)
            ));
            out.push_str(&format!(
                "            {}\n",
                String::from_utf8_lossy(mslice)
            ));
            out.push_str(&format!(
                "Sbjct  {sp:<5}{}  {se}\n\n",
                String::from_utf8_lossy(sslice)
            ));
            qp = if hsp.qstrand == "minus" {
                qe.saturating_sub(1)
            } else {
                qe + 1
            };
            sp = if hsp.sstrand == "minus" {
                se.saturating_sub(1)
            } else {
                se + 1
            };
            off = end;
        }
        out.push('\n');
    }

    // Exact BLAST+ 2.9.0 pairwise footer (KA stats, effective search space, DB metadata, matrix).
    if !archive.ka_blocks.is_empty() {
        let fmt_k = |k: f64| -> String {
            if k < 0.1 && k > 0.0 {
                format!("{k:.4}")
            } else {
                format!("{k:.3}")
            }
        };
        for kb in &archive.ka_blocks {
            if kb.gapped {
                out.push_str("\nGapped\nLambda      K        H\n");
            } else {
                out.push_str("\nLambda      K        H\n");
            }
            out.push_str(&format!(
                "   {:.3}  {:>7}    {:.3} \n",
                kb.lambda,
                fmt_k(kb.k),
                kb.h
            ));
        }
    }
    if archive.effective_search_space > 0 {
        out.push_str(&format!(
            "\nEffective search space used: {}\n",
            archive.effective_search_space
        ));
    }
    if let Some(d) = db {
        out.push_str(&format!("\n\n  Database: {}\n", d.title));
        if !d.date.is_empty() {
            out.push_str(&format!("    Posted date:  {}\n", d.date));
        }
        out.push_str(&format!(
            "  Number of letters in database: {}\n  Number of sequences in database:  {}\n",
            d.total_length, d.num_oids
        ));
    }
    if is_prot {
        out.push_str(&format!(
            "\n\n\nMatrix: {}\nGap Penalties: Existence: {}, Extension: {}\nNeighboring words threshold: {}\nWindow for multiple hits: {}\n",
            archive.matrix, archive.gap_open, archive.gap_extend, archive.word_threshold, archive.window_size
        ));
    }
    out
}

pub fn run(opts: &FormatOpts) -> Result<(), String> {
    let spec = parse_outfmt_spec(&opts.outfmt)?;
    let input = InputBuf::open(&opts.archive)
        .map_err(|e| format!("cannot open archive '{}': {e}", opts.archive))?;
    let data = input.as_bytes();

    let mut out_writer: Box<dyn Write> = if opts.output == "-" {
        Box::new(BufWriter::with_capacity(1 << 20, io::stdout()))
    } else {
        let f = File::create(&opts.output)
            .map_err(|e| format!("cannot create output '{}': {e}", opts.output))?;
        Box::new(BufWriter::with_capacity(1 << 20, f))
    };

    if spec.fmt_num == 11 {
        out_writer.write_all(data).map_err(|e| e.to_string())?;
        out_writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    let archives = parse_blast4_archives(data)?;
    let mut cached_db: Option<(String, BlastDb)> = None;

    for archive in &archives {
        let is_prot = matches!(
            archive.program.to_ascii_lowercase().as_str(),
            "blastp" | "blastx" | "psiblast" | "rpsblast" | "deltablast"
        );

        let need_db = !archive.database.is_empty()
            && archive.alignments.iter().any(|a| a.subject_oid.is_some());
        if need_db {
            let same = cached_db
                .as_ref()
                .map(|(p, _)| p == &archive.database)
                .unwrap_or(false);
            if !same {
                cached_db = BlastDb::open(&archive.database, is_prot)
                    .ok()
                    .map(|d| (archive.database.clone(), d));
            }
        }
        let db_ref: Option<&BlastDb> = if need_db {
            cached_db.as_ref().map(|(_, d)| d)
        } else {
            None
        };

        let mut by_q: HashMap<&str, Vec<&ArchiveAlign>> = HashMap::new();
        for al in &archive.alignments {
            by_q.entry(al.query_id.as_str()).or_default().push(al);
        }

        let queries = &archive.queries;
        let n_q = queries.len();
        let max_targets = opts.max_target_seqs.unwrap_or(opts.num_alignments);

        let n_threads = opts.threads.max(1).min(n_q.max(1));
        let archive_ref = archive;
        let spec_ref = &spec;
        let need_seq = spec.fmt_num == 0
            || spec
                .cols
                .iter()
                .any(|c| matches!(c.as_str(), "qseq" | "sseq" | "btop" | "mismatch"));

        let format_one_query = |q: &ArchiveQuery| -> String {
            let hits_all = by_q
                .get(q.local_id.as_str())
                .or_else(|| by_q.get(q.seqid.as_str()))
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let hits = &hits_all[..hits_all.len().min(max_targets)];

            if spec_ref.fmt_num == 0 {
                return format_pairwise_query(archive_ref, db_ref, q, hits, opts, is_prot);
            }

            let mut buf = String::with_capacity(hits.len() * 128 + 256);
            if spec_ref.fmt_num == 7 {
                let prog_upper = archive_ref.program.to_ascii_uppercase();
                buf.push_str(&format!("# {prog_upper} {}\n", archive_ref.version));
                buf.push_str(&format!("# Query: {}\n", q.title));
                if !archive_ref.database.is_empty() {
                    buf.push_str(&format!("# Database: {}\n", archive_ref.database));
                }
                if !hits.is_empty() {
                    buf.push_str("# Fields: ");
                    for (ci, c) in spec_ref.cols.iter().enumerate() {
                        if ci > 0 {
                            buf.push_str(", ");
                        }
                        buf.push_str(field_label(c));
                    }
                    buf.push('\n');
                }
                buf.push_str(&format!("# {} hits found\n", hits.len()));
            }

            for al in hits {
                let dbi = match (db_ref, al.subject_oid) {
                    (Some(d), Some(oid)) => d.fetch_info(oid),
                    _ => DbSeqInfo {
                        accver: al.subject_id.clone(),
                        seqid: al.subject_id.clone(),
                        acc: al.subject_id.clone(),
                        gi: 0,
                        title: String::new(),
                        all_titles: String::new(),
                        all_seqids: al.subject_id.clone(),
                        all_accs: al.subject_id.clone(),
                        length: 0,
                    },
                };
                let (s_base, s_len) = subject_span(al);
                let sseq = if need_seq {
                    match (db_ref, al.subject_oid) {
                        (Some(d), Some(oid)) => d.fetch_seq_range(oid, s_base, s_len),
                        _ => Vec::new(),
                    }
                } else {
                    Vec::new()
                };
                let hsp = build_hsp_sliced(al, q, &sseq, s_base, is_prot, need_seq);
                format_tabular_row(spec_ref, q, al, &dbi, &hsp, &mut buf);
            }
            buf
        };

        let chunks: Vec<String> = if n_threads == 1 || n_q < 4 {
            queries.iter().map(format_one_query).collect()
        } else {
            let chunk_sz = n_q.div_ceil(n_threads);
            thread::scope(|scope| {
                let handles: Vec<_> = queries
                    .chunks(chunk_sz)
                    .map(|slice| {
                        scope.spawn(move || {
                            let mut combined = String::new();
                            for q in slice {
                                combined.push_str(&format_one_query(q));
                            }
                            combined
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };

        for ch in chunks {
            out_writer
                .write_all(ch.as_bytes())
                .map_err(|e| e.to_string())?;
        }
        if spec.fmt_num == 7 {
            let footer = format!("# BLAST processed {} queries\n", queries.len());
            out_writer
                .write_all(footer.as_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    out_writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

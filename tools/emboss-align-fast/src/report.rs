//! EMBOSS alignment report writers (ajalign.c): srspair, pair and markx0,
//! plus the statistics of `alignConsStats` and `embAlignCalcSimilarity`.

use crate::align::Aln;
use crate::cfmt::{emboss_real, fmt_f};
use crate::matrix::Matrix;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    SrsPair,
    Pair,
    MarkX0,
}

impl Format {
    pub fn parse(s: &str) -> Result<Format, String> {
        match s.to_ascii_lowercase().as_str() {
            "srspair" => Ok(Format::SrsPair),
            "pair" => Ok(Format::Pair),
            "markx0" => Ok(Format::MarkX0),
            other => Err(format!(
                "alignment format '{}' is not supported by emboss-align-fast (srspair, pair, markx0)",
                other
            )),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Format::SrsPair => "srspair",
            Format::Pair => "pair",
            Format::MarkX0 => "markx0",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Program {
    Needle,
    Water,
}

impl Program {
    pub fn name(&self) -> &'static str {
        match self {
            Program::Needle => "needle",
            Program::Water => "water",
        }
    }
}

/// Settings shared by every alignment of one run.
pub struct ReportCtx<'a> {
    pub program: Program,
    pub matrix: &'a Matrix,
    pub gap_penalty: String,
    pub extend_penalty: String,
    pub brief: bool,
    pub format: Format,
    pub width: usize,
}

pub fn global_header(program: Program, cmdline: &[String], format: Format, report_file: &str, rundate: &str) -> String {
    let mut s = String::new();
    s.push_str("########################################\n");
    s.push_str(&format!("# Program: {}\n", program.name()));
    s.push_str(&format!("# Rundate: {}\n", rundate));
    s.push_str(&format!("# Commandline: {}\n", program.name()));
    for l in cmdline {
        s.push_str("#    ");
        s.push_str(l);
        s.push('\n');
    }
    s.push_str(&format!("# Align_format: {}\n", format.name()));
    s.push_str(&format!("# Report_file: {}\n", report_file));
    s.push_str("########################################\n");
    s
}

pub fn global_tail() -> &'static str {
    "\n#---------------------------------------\n#---------------------------------------\n"
}

struct Stats {
    len: usize,
    ident: usize,
    sim: usize,
    gaps: usize,
}

/// `alignConsStats` specialised to two sequences of weight 1, followed by
/// `alignSim`. Returns the stats and the markup line.
fn cons_stats(sa: &[u8], sb: &[u8], mat: &Matrix, format: Format) -> (Stats, Vec<u8>) {
    let n = sa.len().min(sb.len());
    let mut mark = Vec::with_capacity(n);
    let (mut ident, mut sim, mut gaps) = (0usize, 0usize, 0usize);
    let pos = |a: u8, b: u8| -> u32 { (mat.score_codes(a, b) > 0.0) as u32 };
    for k in 0..n {
        let (ch_a, ch_b) = (sa[k], sb[k]);
        let ca = mat.code(ch_a);
        let cb = mat.code(ch_b);
        let mcount = |c: u8| -> u32 {
            if c == 0 {
                return 0;
            }
            (if ca != 0 { pos(c, ca) } else { 0 }) + (if cb != 0 { pos(c, cb) } else { 0 })
        };
        let ma = mcount(ca);
        let mb = mcount(cb);
        let isident = ca != 0 && ca == cb;
        let issim = ma.max(mb) >= 2;
        let isgap = ch_a == b'-' || ch_a == b' ' || ch_b == b'-' || ch_b == b' ';
        let numres = (ch_a != b' ' && ch_a != b'-') as u32 + (ch_b != b' ' && ch_b != b'-') as u32;
        let mut res = b'-';
        if ma >= 2 && ch_a != b'-' {
            res = ch_a.to_ascii_uppercase();
        }
        if ma == 1 {
            res = if numres > 1 { b'#' } else { b'-' };
        }
        if issim && !isident {
            res = res.to_ascii_lowercase();
        }
        ident += isident as usize;
        sim += issim as usize;
        gaps += isgap as usize;
        let (idch, simch, misch, gapch) = match format {
            Format::MarkX0 => (b':', b'.', b' ', b' '),
            _ => (b'|', b':', b'.', b' '),
        };
        let m = if res.to_ascii_lowercase() == b'#' {
            misch
        } else if res.is_ascii_uppercase() {
            idch
        } else if res.is_ascii_lowercase() {
            simch
        } else {
            gapch
        };
        mark.push(m);
    }
    (Stats { len: n, ident, sim, gaps }, mark)
}

/// `embAlignCalcSimilarity` on the walk strings (with '.' gaps).
fn calc_similarity(m: &[u8], n: &[u8], mat: &Matrix, lenm: usize, lenn: usize) -> (f32, f32, f32, f32) {
    let olen = m.len();
    let mut gaps = 0i32;
    let mut id: f32 = 0.0;
    let mut sim: f32 = 0.0;
    for i in 0..olen {
        let p = m[i].to_ascii_uppercase();
        let q = n[i].to_ascii_uppercase();
        if p == b'.' || q == b'.' {
            gaps += 1;
            continue;
        }
        let mt = mat.score_codes(mat.code(p), mat.code(q));
        if p == q {
            id += 1.0;
            sim += 1.0;
            continue;
        }
        if mt > 0.0 {
            sim += 1.0;
        }
    }
    let max = lenm.max(lenn) as i32;
    let idx = id / (max as f32) * 100f32;
    let simx = sim / (max as f32) * 100f32;
    let d = (olen as i32 - gaps) as f32;
    let id = id * (100f32 / d);
    let sim = sim * (100f32 / d);
    (id, sim, idx, simx)
}

fn pct(n: usize, len: usize) -> f64 {
    (100f32 * n as f32 / len as f32) as f64
}

fn push_name(out: &mut Vec<u8>, name: &str, width: usize, left: bool) {
    let nb = name.as_bytes();
    let nb = &nb[..nb.len().min(width)];
    if left {
        out.extend_from_slice(nb);
        out.extend(std::iter::repeat(b' ').take(width - nb.len()));
    } else {
        out.extend(std::iter::repeat(b' ').take(width - nb.len()));
        out.extend_from_slice(nb);
    }
}

fn push_int(out: &mut Vec<u8>, v: i64, width: usize) {
    let s = v.to_string();
    if s.len() < width {
        out.extend(std::iter::repeat(b' ').take(width - s.len()));
    }
    out.extend_from_slice(s.as_bytes());
}

/// Length / identity / similarity / gaps exactly as the report prints them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlnStats {
    pub length: usize,
    pub identity: usize,
    pub similarity: usize,
    pub gaps: usize,
}

/// Gapped strings ('-' for gaps, EMBOSS display form) and their statistics.
pub fn alignment_stats(a: &[u8], b: &[u8], aln: &Aln, mat: &Matrix) -> (Vec<u8>, Vec<u8>, AlnStats) {
    let (m, n) = aln.walk_strings(a, b);
    let sa: Vec<u8> = m.iter().map(|&c| if c == b'.' { b'-' } else { c }).collect();
    let sb: Vec<u8> = n.iter().map(|&c| if c == b'.' { b'-' } else { c }).collect();
    let (st, _) = cons_stats(&sa, &sb, mat, Format::SrsPair);
    let s = AlnStats { length: st.len, identity: st.ident, similarity: st.sim, gaps: st.gaps };
    (sa, sb, s)
}

/// Writes one alignment block (header + body) in the selected format.
pub fn write_alignment(
    out: &mut Vec<u8>,
    ctx: &ReportCtx,
    name_a: &str,
    name_b: &str,
    a: &[u8],
    b: &[u8],
    aln: &Aln,
) {
    let (m, n) = aln.walk_strings(a, b);
    let sa: Vec<u8> = m.iter().map(|&c| if c == b'.' { b'-' } else { c }).collect();
    let sb: Vec<u8> = n.iter().map(|&c| if c == b'.' { b'-' } else { c }).collect();
    let begin_a = aln.start1 as i64 + 1;
    let begin_b = aln.start2 as i64 + 1;

    let (st, mark) = cons_stats(&sa, &sb, ctx.matrix, ctx.format);

    // Sub-header: standard stats (+ Longest/Shortest when -nobrief).
    let mut sub = String::new();
    sub.push_str(&format!("Length: {}\n", st.len));
    if st.len > 0 {
        sub.push_str(&format!("Identity:   {:>5}/{} ({}%)\n", st.ident, st.len, fmt_f("%4.1f", pct(st.ident, st.len))));
        sub.push_str(&format!("Similarity: {:>5}/{} ({}%)\n", st.sim, st.len, fmt_f("%4.1f", pct(st.sim, st.len))));
        sub.push_str(&format!("Gaps:       {:>5}/{} ({}%)\n", st.gaps, st.len, fmt_f("%4.1f", pct(st.gaps, st.len))));
    }
    sub.push_str(&format!("Score: {}\n", emboss_real(aln.score)));
    if !ctx.brief {
        let (id, sim, idx, simx) = calc_similarity(&m, &n, ctx.matrix, a.len(), b.len());
        sub.push_str(&format!("Longest_Identity = {}%\n", fmt_f("%5.2f", id as f64)));
        sub.push_str(&format!("Longest_Similarity = {}%\n", fmt_f("%5.2f", sim as f64)));
        sub.push_str(&format!("Shortest_Identity = {}%\n", fmt_f("%5.2f", idx as f64)));
        sub.push_str(&format!("Shortest_Similarity = {}%", fmt_f("%5.2f", simx as f64)));
    }

    out.extend_from_slice(b"\n#=======================================\n#\n");
    out.extend_from_slice(b"# Aligned_sequences: 2\n");
    out.extend_from_slice(format!("# 1: {}\n# 2: {}\n", name_a, name_b).as_bytes());
    out.extend_from_slice(format!("# Matrix: {}\n", ctx.matrix.name).as_bytes());
    out.extend_from_slice(format!("# Gap_penalty: {}\n", ctx.gap_penalty).as_bytes());
    out.extend_from_slice(format!("# Extend_penalty: {}\n", ctx.extend_penalty).as_bytes());
    out.extend_from_slice(b"#\n# ");
    out.extend_from_slice(sub.replace('\n', "\n# ").as_bytes());
    out.extend_from_slice(b"\n#\n#=======================================\n\n");

    let ilen = st.len;
    let width = ctx.width.max(1);
    let names = [name_a, name_b];
    let seqs = [&sa, &sb];
    let begins = [begin_a, begin_b];

    match ctx.format {
        Format::SrsPair | Format::Pair => {
            let mut ipos = [begin_a - 1, begin_b - 1];
            let mut i = 0;
            while i < ilen {
                let iend = (i + width).min(ilen);
                for iseq in 0..2 {
                    let t = &seqs[iseq][i..iend];
                    let icnt = t.iter().filter(|&&c| c != b'-' && c != b' ').count() as i64;
                    if iseq == 1 {
                        out.extend_from_slice(b"                     ");
                        out.extend_from_slice(&mark[i..iend]);
                        out.push(b'\n');
                    }
                    push_name(out, names[iseq], 13, true);
                    if !t.is_empty() {
                        let (s0, s1) = if icnt != 0 || ctx.format == Format::Pair {
                            (ipos[iseq] + 1, ipos[iseq] + icnt)
                        } else {
                            (ipos[iseq], ipos[iseq])
                        };
                        out.push(b' ');
                        push_int(out, s0, 6);
                        out.push(b' ');
                        out.extend_from_slice(t);
                        out.push(b' ');
                        push_int(out, s1, 6);
                    }
                    out.push(b'\n');
                    ipos[iseq] += icnt;
                }
                out.push(b'\n');
                i += width;
            }
        }
        Format::MarkX0 => {
            let mut ipos = [begins[0] - 1, begins[1] - 1];
            let mut num = [false, false];
            let mut lastline = false;
            let mut i = 0;
            while i < ilen {
                for iseq in 0..2 {
                    let mut iend = i + width - 1;
                    if iend >= ilen - 1 {
                        iend = ilen - 1;
                        lastline = true;
                    }
                    let t = &seqs[iseq][i..=iend];
                    let mk = &mark[i..=iend];
                    let icnt = t.iter().filter(|&&c| c != b'-' && c != b' ').count() as i64;
                    if iseq == 0 {
                        let mut jpos = ipos[0];
                        let mut tmp: Vec<u8> = Vec::new();
                        let mut jj: usize = 7;
                        for &c in t {
                            jj += 1;
                            if c != b'-' && c != b' ' {
                                jpos += 1;
                                if jpos % 10 == 0 {
                                    push_int(&mut tmp, jpos, jj);
                                    jj = 0;
                                    num[0] = true;
                                }
                            }
                        }
                        if lastline && !num[0] {
                            push_int(&mut tmp, jpos, jj);
                            jj = 0;
                        }
                        tmp.extend(std::iter::repeat(b' ').take(jj));
                        out.extend_from_slice(&tmp);
                        out.push(b'\n');
                    }
                    if iseq == 1 {
                        out.extend_from_slice(b"       ");
                        out.extend_from_slice(mk);
                        out.push(b'\n');
                    }
                    push_name(out, names[iseq], 6, false);
                    if !t.is_empty() {
                        out.push(b' ');
                        out.extend_from_slice(t);
                    }
                    out.push(b'\n');
                    if iseq == 1 {
                        let mut jpos = ipos[1];
                        let mut tmp: Vec<u8> = Vec::new();
                        let mut jj: usize = 7;
                        let mut kk: usize = 7;
                        for &c in t {
                            jj += 1;
                            if c != b'-' && c != b' ' {
                                kk = jj;
                                jpos += 1;
                                if jpos % 10 == 0 {
                                    push_int(&mut tmp, jpos, jj);
                                    jj = 0;
                                    kk = 0;
                                    num[1] = true;
                                }
                            }
                        }
                        if lastline && !num[1] {
                            push_int(&mut tmp, jpos, kk);
                            jj -= kk;
                        }
                        tmp.extend(std::iter::repeat(b' ').take(jj));
                        out.extend_from_slice(&tmp);
                        out.push(b'\n');
                    }
                    ipos[iseq] += icnt;
                }
                out.push(b'\n');
                i += width;
            }
        }
    }
}

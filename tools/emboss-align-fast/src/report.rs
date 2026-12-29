//! EMBOSS alignment report writers (ajalign.c): srspair, pair and markx0,
//! plus the statistics of `alignConsStats` and `embAlignCalcSimilarity`.

use crate::align::Aln;
use crate::cfmt::{push_emboss_real, push_fmt_4_1, push_fmt_5_2};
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
    dash_id: u32,
    dash_sim: u32,
    dash_gaps: i32,
}

#[inline]
fn push_usize_w(out: &mut Vec<u8>, n: usize, width: usize) {
    let mut tmp = [0u8; 20];
    let mut k = 20usize;
    let mut v = n;
    if v == 0 {
        k -= 1;
        tmp[k] = b'0';
    } else {
        while v > 0 {
            k -= 1;
            tmp[k] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    let digits = 20 - k;
    for _ in digits..width {
        out.push(b' ');
    }
    out.extend_from_slice(&tmp[k..]);
}

/// Reusable buffers for `write_alignment_into` to avoid per-alignment allocations.
#[derive(Default)]
pub struct ReportScratch {
    sa: Vec<u8>,
    sb: Vec<u8>,
    mark: Vec<u8>,
    tmp: Vec<u8>,
}

/// `alignConsStats` specialised to two sequences of weight 1, followed by
/// `alignSim` (and optionally fused `embAlignCalcSimilarity` counts when `!brief`).
/// Writes the markup line into `mark`.
fn cons_stats_into(sa: &[u8], sb: &[u8], mat: &Matrix, format: Format, need_dash: bool, mark: &mut Vec<u8>) -> Stats {
    let n = sa.len().min(sb.len());
    mark.clear();
    mark.reserve(n);
    let (mut ident, mut sim, mut gaps) = (0usize, 0usize, 0usize);
    let (mut dash_id, mut dash_sim, mut dash_gaps) = (0u32, 0u32, 0i32);
    let (idch, simch, misch, gapch) = match format {
        Format::MarkX0 => (b':', b'.', b' ', b' '),
        _ => (b'|', b':', b'.', b' '),
    };
    for k in 0..n {
        let (ch_a, ch_b) = (sa[k], sb[k]);
        let ca = mat.code(ch_a);
        let cb = mat.code(ch_b);
        let sc_ab = if ca != 0 && cb != 0 { mat.score_codes(ca, cb) } else { 0.0 };
        let pos_ab = (sc_ab > 0.0) as u32;
        let ma = if ca == 0 {
            0
        } else {
            (mat.score_codes(ca, ca) > 0.0) as u32 + pos_ab
        };
        let mb = if cb == 0 {
            0
        } else {
            (if ca != 0 { (mat.score_codes(cb, ca) > 0.0) as u32 } else { 0 }) + (mat.score_codes(cb, cb) > 0.0) as u32
        };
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
        let m = if res.eq_ignore_ascii_case(&b'#') {
            misch
        } else if res.is_ascii_uppercase() {
            idch
        } else if res.is_ascii_lowercase() {
            simch
        } else {
            gapch
        };
        mark.push(m);
        if need_dash {
            let p = ch_a.to_ascii_uppercase();
            let q = ch_b.to_ascii_uppercase();
            if p == b'-' || q == b'-' || p == b'.' || q == b'.' {
                dash_gaps += 1;
            } else if p == q {
                dash_id += 1;
                dash_sim += 1;
            } else if mat.score_codes(ca, cb) > 0.0 {
                dash_sim += 1;
            }
        }
    }
    Stats { len: n, ident, sim, gaps, dash_id, dash_sim, dash_gaps }
}

fn cons_stats(sa: &[u8], sb: &[u8], mat: &Matrix, format: Format) -> (Stats, Vec<u8>) {
    let mut mark = Vec::with_capacity(sa.len().min(sb.len()));
    let st = cons_stats_into(sa, sb, mat, format, false, &mut mark);
    (st, mark)
}

#[inline]
fn finish_similarity_dash(st: &Stats, lenm: usize, lenn: usize) -> (f32, f32, f32, f32) {
    let id_c = st.dash_id as f32;
    let sim_c = st.dash_sim as f32;
    let max = lenm.max(lenn) as i32;
    let idx = id_c / (max as f32) * 100f32;
    let simx = sim_c / (max as f32) * 100f32;
    let d = (st.len as i32 - st.dash_gaps) as f32;
    let id = id_c * (100f32 / d);
    let sim = sim_c * (100f32 / d);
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
        out.extend(std::iter::repeat_n(b' ', width - nb.len()));
    } else {
        out.extend(std::iter::repeat_n(b' ', width - nb.len()));
        out.extend_from_slice(nb);
    }
}

fn push_int(out: &mut Vec<u8>, v: i64, width: usize) {
    let mut buf = [0u8; 24];
    let s = if v == 0 {
        buf[23] = b'0';
        &buf[23..24]
    } else {
        let neg = v < 0;
        let mut n = v.unsigned_abs();
        let mut idx = 24usize;
        while n > 0 {
            idx -= 1;
            buf[idx] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        if neg {
            idx -= 1;
            buf[idx] = b'-';
        }
        &buf[idx..24]
    };
    if s.len() < width {
        out.extend(std::iter::repeat_n(b' ', width - s.len()));
    }
    out.extend_from_slice(s);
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

/// Writes one alignment block (header + body) in the selected format using reusable scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn write_alignment_into(
    out: &mut Vec<u8>,
    ctx: &ReportCtx,
    name_a: &str,
    name_b: &str,
    a: &[u8],
    b: &[u8],
    aln: &Aln,
    sc: &mut ReportScratch,
) {
    write_alignment_parts_into(out, ctx, name_a, name_b, a, b, aln.score, aln.start1, aln.start2, &aln.ops, sc);
}

/// Writes one alignment block from unpacked alignment fields so streaming callers
/// can reuse their traceback `ops` buffer without cloning `Aln`.
#[allow(clippy::too_many_arguments)]
pub fn write_alignment_parts_into(
    out: &mut Vec<u8>,
    ctx: &ReportCtx,
    name_a: &str,
    name_b: &str,
    a: &[u8],
    b: &[u8],
    score: f32,
    start1: usize,
    start2: usize,
    ops: &[crate::align::Op],
    sc: &mut ReportScratch,
) {
    sc.sa.clear();
    sc.sb.clear();
    sc.sa.reserve(ops.len());
    sc.sb.reserve(ops.len());
    let mut i = start1;
    let mut j = start2;
    for op in ops {
        match op {
            crate::align::Op::Match => {
                sc.sa.push(a[i]);
                sc.sb.push(b[j]);
                i += 1;
                j += 1;
            }
            crate::align::Op::GapA => {
                sc.sa.push(b'-');
                sc.sb.push(b[j]);
                j += 1;
            }
            crate::align::Op::GapB => {
                sc.sa.push(a[i]);
                sc.sb.push(b'-');
                i += 1;
            }
        }
    }
    let sa = &sc.sa;
    let sb = &sc.sb;
    let begin_a = start1 as i64 + 1;
    let begin_b = start2 as i64 + 1;

    let st = cons_stats_into(sa, sb, ctx.matrix, ctx.format, !ctx.brief, &mut sc.mark);
    let mark = &sc.mark;

    out.extend_from_slice(b"\n#=======================================\n#\n# Aligned_sequences: 2\n# 1: ");
    out.extend_from_slice(name_a.as_bytes());
    out.extend_from_slice(b"\n# 2: ");
    out.extend_from_slice(name_b.as_bytes());
    out.extend_from_slice(b"\n# Matrix: ");
    out.extend_from_slice(ctx.matrix.name.as_bytes());
    out.extend_from_slice(b"\n# Gap_penalty: ");
    out.extend_from_slice(ctx.gap_penalty.as_bytes());
    out.extend_from_slice(b"\n# Extend_penalty: ");
    out.extend_from_slice(ctx.extend_penalty.as_bytes());
    out.extend_from_slice(b"\n#\n# Length: ");
    push_usize_w(out, st.len, 0);
    out.push(b'\n');
    if st.len > 0 {
        out.extend_from_slice(b"# Identity:   ");
        push_usize_w(out, st.ident, 5);
        out.push(b'/');
        push_usize_w(out, st.len, 0);
        out.extend_from_slice(b" (");
        push_fmt_4_1(out, pct(st.ident, st.len));
        out.extend_from_slice(b"%)\n# Similarity: ");
        push_usize_w(out, st.sim, 5);
        out.push(b'/');
        push_usize_w(out, st.len, 0);
        out.extend_from_slice(b" (");
        push_fmt_4_1(out, pct(st.sim, st.len));
        out.extend_from_slice(b"%)\n# Gaps:       ");
        push_usize_w(out, st.gaps, 5);
        out.push(b'/');
        push_usize_w(out, st.len, 0);
        out.extend_from_slice(b" (");
        push_fmt_4_1(out, pct(st.gaps, st.len));
        out.extend_from_slice(b"%)\n");
    }
    out.extend_from_slice(b"# Score: ");
    push_emboss_real(out, score);
    out.push(b'\n');
    if ctx.brief {
        out.extend_from_slice(b"# \n");
    } else {
        let (id, sim, idx, simx) = finish_similarity_dash(&st, a.len(), b.len());
        out.extend_from_slice(b"# Longest_Identity = ");
        push_fmt_5_2(out, id as f64);
        out.extend_from_slice(b"%\n# Longest_Similarity = ");
        push_fmt_5_2(out, sim as f64);
        out.extend_from_slice(b"%\n# Shortest_Identity = ");
        push_fmt_5_2(out, idx as f64);
        out.extend_from_slice(b"%\n# Shortest_Similarity = ");
        push_fmt_5_2(out, simx as f64);
        out.extend_from_slice(b"%\n");
    }
    out.extend_from_slice(b"#\n#=======================================\n\n");

    let ilen = st.len;
    let width = ctx.width.max(1);
    let names = [name_a, name_b];
    let seqs = [sa, sb];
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
                        sc.tmp.clear();
                        let mut jj: usize = 7;
                        for &c in t {
                            jj += 1;
                            if c != b'-' && c != b' ' {
                                jpos += 1;
                                if jpos % 10 == 0 {
                                    push_int(&mut sc.tmp, jpos, jj);
                                    jj = 0;
                                    num[0] = true;
                                }
                            }
                        }
                        if lastline && !num[0] {
                            push_int(&mut sc.tmp, jpos, jj);
                            jj = 0;
                        }
                        sc.tmp.extend(std::iter::repeat_n(b' ', jj));
                        out.extend_from_slice(&sc.tmp);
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
                        sc.tmp.clear();
                        let mut jj: usize = 7;
                        let mut kk: usize = 7;
                        for &c in t {
                            jj += 1;
                            if c != b'-' && c != b' ' {
                                kk = jj;
                                jpos += 1;
                                if jpos % 10 == 0 {
                                    push_int(&mut sc.tmp, jpos, jj);
                                    jj = 0;
                                    kk = 0;
                                    num[1] = true;
                                }
                            }
                        }
                        if lastline && !num[1] {
                            push_int(&mut sc.tmp, jpos, kk);
                            jj -= kk;
                        }
                        sc.tmp.extend(std::iter::repeat_n(b' ', jj));
                        out.extend_from_slice(&sc.tmp);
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
    let mut sc = ReportScratch::default();
    write_alignment_into(out, ctx, name_a, name_b, a, b, aln, &mut sc);
}

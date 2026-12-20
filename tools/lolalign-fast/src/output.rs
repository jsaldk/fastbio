//! BLAST-tab (m8) output with the reference converter's formatting and rounding rules.

use crate::prep::Prepared;
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Col {
    Query,
    Target,
    Fident,
    Pident,
    Nident,
    Alnlen,
    Mismatch,
    Gapopen,
    Qstart,
    Qend,
    Qlen,
    Tstart,
    Tend,
    Tlen,
    Evalue,
    Bits,
    Prob,
    Cigar,
    Qcov,
    Tcov,
    Qseq,
    Tseq,
    Qheader,
    Theader,
    Q3di,
    T3di,
    Qaln,
    Taln,
    Empty,
    RawEval,
}

pub const DEFAULT_FORMAT: &str = "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits";

pub fn parse_format(s: &str) -> Result<Vec<Col>, String> {
    s.split(',')
        .map(|c| {
            Ok(match c.trim() {
                "query" => Col::Query,
                "target" => Col::Target,
                "fident" => Col::Fident,
                "pident" => Col::Pident,
                "nident" => Col::Nident,
                "alnlen" => Col::Alnlen,
                "mismatch" => Col::Mismatch,
                "gapopen" => Col::Gapopen,
                "qstart" => Col::Qstart,
                "qend" => Col::Qend,
                "qlen" => Col::Qlen,
                "tstart" => Col::Tstart,
                "tend" => Col::Tend,
                "tlen" => Col::Tlen,
                "evalue" => Col::Evalue,
                "bits" => Col::Bits,
                "raw" | "prob" => Col::Prob,
                "cigar" => Col::Cigar,
                "qcov" => Col::Qcov,
                "tcov" => Col::Tcov,
                "qseq" => Col::Qseq,
                "tseq" => Col::Tseq,
                "qheader" => Col::Qheader,
                "theader" => Col::Theader,
                "q3di" => Col::Q3di,
                "t3di" => Col::T3di,
                "qaln" => Col::Qaln,
                "taln" => Col::Taln,
                "empty" => Col::Empty,
                "raweval" => Col::RawEval,
                other => return Err(format!("unsupported --format-output column '{}'", other)),
            })
        })
        .collect()
}

pub fn needs_cigar(cols: &[Col]) -> bool {
    cols.iter().any(|c| matches!(c, Col::Cigar | Col::Qaln | Col::Taln))
}

/// One alignment as stored between pipeline stages.
#[derive(Clone)]
pub struct Hit {
    pub target: u32,
    pub eval: f32,
    pub score: i32,
    pub seqid: f32,
    pub qstart: i32,
    pub qend: i32,
    pub tstart: i32,
    pub tend: i32,
    pub cigar: Vec<u8>, // uncompressed M/I/D ops (empty when not requested)
}

/// Reference ranking within a query: evalue (LoLscore) desc, score desc, target length asc, target key asc.
pub fn sort_hits(hits: &mut [Hit], targets: &[Prepared]) {
    hits.sort_by(|a, b| {
        b.eval
            .partial_cmp(&a.eval)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.score.cmp(&a.score))
            .then(targets[a.target as usize].len.cmp(&targets[b.target as usize].len))
            .then(a.target.cmp(&b.target))
    });
}

/// printf("%.<p>E") for a double.
pub fn fmt_e(v: f64, p: usize) -> String {
    if !v.is_finite() {
        return if v.is_nan() { "NAN".into() } else if v > 0.0 { "INF".into() } else { "-INF".into() };
    }
    let s = format!("{:.*e}", p, v);
    let (m, e) = s.split_once('e').unwrap();
    let ev: i32 = e.parse().unwrap();
    format!("{}E{}{:02}", m, if ev < 0 { '-' } else { '+' }, ev.abs())
}

/// Three-decimal truncation used when sequence identity is stored, re-read as float.
pub fn stored_seqid(s: f32) -> f32 {
    let txt = if s == 1.0 {
        "1.000".to_string()
    } else {
        let mut t = String::from("0.");
        // the thresholds are double constants in the reference, so compare in f64
        if (s as f64) < 0.10 {
            t.push('0');
        }
        if (s as f64) < 0.01 {
            t.push('0');
        }
        let _ = write!(t, "{}", (s * 1000.0f32) as i32);
        t
    };
    txt.parse::<f64>().unwrap_or(0.0) as f32
}

pub fn compress_cigar(ops: &[u8], out: &mut String) {
    let mut i = 0;
    while i < ops.len() {
        let mut j = i;
        while j < ops.len() && ops[j] == ops[i] {
            j += 1;
        }
        let _ = write!(out, "{}{}", j - i, ops[i] as char);
        i = j;
    }
}

fn cov(start: i32, end: i32, len: usize) -> f32 {
    (end - start + 1) as f32 / len as f32
}

pub fn write_hit(out: &mut String, cols: &[Col], q: &Prepared, t: &Prepared, h: &Hit) {
    let sid = stored_seqid(h.seqid);
    let mut gapopen = 0u32;
    let mismatch;
    let mut identical = 0u32;
    let alnlen: u32;
    if !h.cigar.is_empty() {
        let mut matches = 0usize;
        let mut prev = 0u8;
        for &op in &h.cigar {
            if op == b'M' {
                matches += 1;
            } else if op != prev {
                gapopen += 1;
            }
            prev = op;
        }
        alnlen = h.cigar.len() as u32;
        identical = ((sid * alnlen as f32) as f64 + 0.5) as u32;
        mismatch = (matches as u32).wrapping_sub(identical);
    } else {
        alnlen = ((h.qend - h.qstart).abs().max((h.tend - h.tstart).abs()) + 1) as u32;
        let best = (h.qend - h.qstart).abs().min((h.tend - h.tstart).abs()) as f32;
        mismatch = ((best * (1.0f32 - sid)) as f64 + 0.5) as u32;
    }
    for (k, c) in cols.iter().enumerate() {
        if k > 0 {
            out.push('\t');
        }
        match c {
            Col::Query => out.push_str(&q.name),
            Col::Target => out.push_str(&t.name),
            Col::Fident => {
                let _ = write!(out, "{:.3}", sid);
            }
            Col::Pident => {
                let _ = write!(out, "{:.3}", sid * 100.0f32);
            }
            Col::Nident => {
                let _ = write!(out, "{}", identical);
            }
            Col::Alnlen => {
                let _ = write!(out, "{}", alnlen);
            }
            Col::Mismatch => {
                let _ = write!(out, "{}", mismatch);
            }
            Col::Gapopen => {
                let _ = write!(out, "{}", gapopen);
            }
            Col::Qstart => {
                let _ = write!(out, "{}", h.qstart + 1);
            }
            Col::Qend => {
                let _ = write!(out, "{}", h.qend + 1);
            }
            Col::Qlen => {
                let _ = write!(out, "{}", q.len);
            }
            Col::Tstart => {
                let _ = write!(out, "{}", h.tstart + 1);
            }
            Col::Tend => {
                let _ = write!(out, "{}", h.tend + 1);
            }
            Col::Tlen => {
                let _ = write!(out, "{}", t.len);
            }
            Col::Evalue => {
                // stored with %.3E between stages, re-read and printed with %.3E again
                let stored: f64 = fmt_e(h.eval as f64, 3).parse().unwrap_or(f64::NAN);
                out.push_str(&fmt_e(stored, 3));
            }
            Col::Bits | Col::Prob => {
                let _ = write!(out, "{:.4}", (h.score as f32 / 10000.0f32) as f64);
            }
            Col::Cigar => compress_cigar(&h.cigar, out),
            Col::Qcov => {
                let _ = write!(out, "{:.3}", cov(h.qstart, h.qend, q.len));
            }
            Col::Tcov => {
                let _ = write!(out, "{:.3}", cov(h.tstart, h.tend, t.len));
            }
            Col::Qseq => out.push_str(std::str::from_utf8(&q.seq[..q.len]).unwrap_or("")),
            Col::Tseq => out.push_str(std::str::from_utf8(&t.seq[..t.len]).unwrap_or("")),
            Col::Qheader => out.push_str(&q.name),
            Col::Theader => out.push_str(&t.name),
            Col::Q3di => q.ss.iter().for_each(|&s| out.push(crate::prep::THREEDI_LETTERS[s as usize] as char)),
            Col::T3di => t.ss.iter().for_each(|&s| out.push(crate::prep::THREEDI_LETTERS[s as usize] as char)),
            Col::Qaln | Col::Taln => {
                let is_q = *c == Col::Qaln;
                let (mut qp, mut tp) = (h.qstart as usize, h.tstart as usize);
                for &op in &h.cigar {
                    match op {
                        b'M' => {
                            out.push(if is_q { q.seq[qp] } else { t.seq[tp] } as char);
                            qp += 1;
                            tp += 1;
                        }
                        b'I' => {
                            out.push(if is_q { q.seq[qp] as char } else { '-' });
                            qp += 1;
                        }
                        _ => {
                            out.push(if is_q { '-' } else { t.seq[tp] as char });
                            tp += 1;
                        }
                    }
                }
            }
            Col::Empty => out.push('-'),
            Col::RawEval => {
                let _ = write!(out, "{:?}", h.eval);
            }
        }
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn e_format_matches_printf() {
        assert_eq!(fmt_e(0.6758, 3), "6.758E-01");
        assert_eq!(fmt_e(1.0, 3), "1.000E+00");
        assert_eq!(fmt_e(0.0, 3), "0.000E+00");
    }
    #[test]
    fn seqid_truncates() {
        assert_eq!(format!("{:.3}", stored_seqid(0.16599)), "0.165");
        assert_eq!(format!("{:.3}", stored_seqid(1.0)), "1.000");
        assert_eq!(format!("{:.3}", stored_seqid(0.0049)), "0.004");
        // 0.01f32 lies below the double 0.01: an extra zero is inserted before "10"
        assert_eq!(format!("{:.3}", stored_seqid(0.01f32)), "0.001");
        assert_eq!(format!("{:.3}", stored_seqid(0.1f32)), "0.100");
    }
    #[test]
    fn cigar_compress() {
        let mut s = String::new();
        compress_cigar(b"MDMMMMI", &mut s);
        assert_eq!(s, "1M1D4M1I");
    }
}

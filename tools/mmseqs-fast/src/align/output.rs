//! Alignment output: upstream result DB records (`Matcher::resultToBuffer` /
//! `parseAlignmentRecord`) and `convertalis --format-mode 0/4` (BLAST tab).

use super::evalue::Evaluer;
use super::sw::compute_cov;
use super::{compute_aln_length, uncompress_alignment, AlnHit};
use crate::params::Params;
use crate::seqdb::SeqDb;
use std::io::Write;

pub const DEFAULT_FORMAT: &str = "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits";

/// `Util::fastSeqIdToBuffer`.
pub fn fast_seq_id(seq_id: f32) -> Vec<u8> {
    if seq_id == 1.0 {
        return b"1.000".to_vec();
    }
    let mut s = b"0.".to_vec();
    if seq_id < 0.10 {
        s.push(b'0');
    }
    if seq_id < 0.01 {
        s.push(b'0');
    }
    s.extend_from_slice(((seq_id * 1000.0) as i32).to_string().as_bytes());
    s
}

/// printf `%.3E` / fmt `{:.3E}`.
pub fn fmt_e3(x: f64) -> String {
    if x.is_nan() {
        return "NAN".into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-INF".into() } else { "INF".into() };
    }
    let s = format!("{:.3e}", x);
    let (mant, exp) = s.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    format!("{}E{}{:02}", mant, if e < 0 { '-' } else { '+' }, e.abs())
}

/// `SSTR(float)` = fmt `{:.3f}`.
#[inline]
pub fn fmt_f3(x: f32) -> String {
    format!("{:.3}", x as f64)
}

/// Append one alignment DB record (`Matcher::resultToBuffer`, compressed backtrace).
pub fn write_result_line(buf: &mut Vec<u8>, h: &AlnHit, target_key: u32) {
    let _ = write!(
        buf,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        target_key,
        h.score,
        // fastSeqIdToBuffer returns a pointer to its '\0' for 1.0, so the tab overwrites a '0'
        if h.seq_id == 1.0 { "1.00".to_string() } else { fmt_f3(h.seq_id) },
        fmt_e3(h.evalue),
        h.qstart,
        h.qend,
        h.qlen,
        h.tstart,
        h.tend,
        h.tlen
    );
    if let Some(bt) = &h.backtrace {
        buf.push(b'\t');
        buf.extend_from_slice(bt);
    }
    buf.push(b'\n');
}

fn parse_num<T: std::str::FromStr>(s: &str, what: &str) -> Result<T, String> {
    s.parse::<T>().map_err(|_| format!("invalid {what} '{s}' in alignment record"))
}

/// `Matcher::parseAlignmentRecord` for one line (no ORF columns).
pub fn parse_result_line(line: &str, target: u32, ev: &Evaluer) -> Result<AlnHit, String> {
    let cols: Vec<&str> = line.split(|c| c == '\t' || c == ' ').filter(|s| !s.is_empty()).collect();
    if cols.len() != 10 && cols.len() != 11 {
        return Err(format!("unsupported alignment record with {} columns: {line}", cols.len()));
    }
    let score: i32 = parse_num(cols[1], "score")?;
    let seq_id = parse_num::<f64>(cols[2], "seqid")? as f32;
    let evalue: f64 = parse_num(cols[3], "evalue")?;
    let qstart: i32 = parse_num(cols[4], "qstart")?;
    let qend: i32 = parse_num(cols[5], "qend")?;
    let qlen: u32 = parse_num(cols[6], "qlen")?;
    let tstart: i32 = parse_num(cols[7], "tstart")?;
    let tend: i32 = parse_num(cols[8], "tend")?;
    let tlen: u32 = parse_num(cols[9], "tlen")?;
    let aq = if qstart == -1 { 0 } else { qstart };
    let at = if tstart == -1 { 0 } else { tstart };
    Ok(AlnHit {
        target,
        score,
        raw: (ev.raw_from_bits(score as f64) + 0.5) as i32,
        seq_id,
        evalue,
        qstart,
        qend,
        qlen,
        tstart,
        tend,
        tlen,
        aln_len: compute_aln_length(aq, qend, at, tend),
        qcov: compute_cov(aq as u32, qend as u32, qlen),
        tcov: compute_cov(at as u32, tend as u32, tlen),
        backtrace: cols.get(10).map(|s| s.as_bytes().to_vec()),
    })
}

/// Read an upstream alignment DB into hits per query position. `qkeys[i]`/`tkeys[i]` are
/// the DB keys of `SeqDb` index `i`. `raw` is derived from the bit score (BLOSUM62 11/1).
pub fn read_result_db(path: &str, qkeys: &[u32], tkeys: &[u32]) -> Result<Vec<Vec<AlnHit>>, String> {
    fn inverse(keys: &[u32]) -> Vec<u32> {
        let max = keys.iter().copied().max().map(|m| m as usize + 1).unwrap_or(0);
        let mut inv = vec![u32::MAX; max];
        for (i, &k) in keys.iter().enumerate() {
            inv[k as usize] = i as u32;
        }
        inv
    }
    let qinv = inverse(qkeys);
    let tinv = inverse(tkeys);
    let ev = Evaluer::new("blosum62.out", 11, 1, 1);
    let db = crate::mmdb::read_raw(path)?;
    let mut out: Vec<Vec<AlnHit>> = vec![Vec::new(); qkeys.len()];
    for i in 0..db.index.len() {
        let qkey = db.index[i].0;
        let qi = *qinv.get(qkey as usize).filter(|&&v| v != u32::MAX).ok_or_else(|| format!("{path}: query key {qkey} not in query DB"))?;
        let text = std::str::from_utf8(db.entry(i)).map_err(|_| format!("{path}: entry {qkey} is not UTF-8"))?;
        for line in text.split('\n').filter(|l| !l.is_empty()) {
            let tkey: u32 = parse_num(line.split(['\t', ' ']).next().unwrap(), "target key")?;
            let ti = *tinv.get(tkey as usize).filter(|&&v| v != u32::MAX).ok_or_else(|| format!("{path}: target key {tkey} not in target DB"))?;
            out[qi as usize].push(parse_result_line(line, ti, &ev)?);
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Col {
    Query,
    Target,
    Evalue,
    Gapopen,
    Pident,
    Fident,
    Nident,
    Qstart,
    Qend,
    Qlen,
    Tstart,
    Tend,
    Tlen,
    Alnlen,
    Raw,
    Bits,
    Cigar,
    Qseq,
    Tseq,
    Qheader,
    Theader,
    Qaln,
    Taln,
    Qframe,
    Tframe,
    Mismatch,
    Qcov,
    Tcov,
    QorfStart,
    QorfEnd,
    TorfStart,
    TorfEnd,
    Ppos,
    Empty,
}

/// `Parameters::getOutputFormat` (columns without taxonomy / set lookups): the columns and
/// whether any of them needs the alignment backtrace (`cigar`, `qaln`, `taln`, `ppos`).
fn parse_format(s: &str) -> Result<(Vec<Col>, bool), String> {
    let mut need_bt = false;
    let cols = s
        .split(',')
        .filter(|c| !c.is_empty())
        .map(|c| {
            Ok(match c {
            "query" => Col::Query,
            "target" => Col::Target,
            "evalue" => Col::Evalue,
            "gapopen" => Col::Gapopen,
            "pident" => Col::Pident,
            "fident" => Col::Fident,
            "nident" => Col::Nident,
            "qstart" => Col::Qstart,
            "qend" => Col::Qend,
            "qlen" => Col::Qlen,
            "tstart" => Col::Tstart,
            "tend" => Col::Tend,
            "tlen" => Col::Tlen,
            "alnlen" => Col::Alnlen,
            "raw" => Col::Raw,
            "bits" => Col::Bits,
            "cigar" => {
                need_bt = true;
                Col::Cigar
            }
            "qseq" => Col::Qseq,
            "tseq" => Col::Tseq,
            "qheader" => Col::Qheader,
            "theader" => Col::Theader,
            "qaln" => {
                need_bt = true;
                Col::Qaln
            }
            "taln" => {
                need_bt = true;
                Col::Taln
            }
            "qframe" => Col::Qframe,
            "tframe" => Col::Tframe,
            "mismatch" => Col::Mismatch,
            "qcov" => Col::Qcov,
            "tcov" => Col::Tcov,
            "qorfstart" => Col::QorfStart,
            "qorfend" => Col::QorfEnd,
            "torfstart" => Col::TorfStart,
            "torfend" => Col::TorfEnd,
            "ppos" => {
                need_bt = true;
                Col::Ppos
            }
            "empty" => Col::Empty,
            "qset" | "qsetid" | "tset" | "tsetid" | "taxid" | "taxname" | "taxlineage" => {
                return Err(format!("--format-output column '{c}' is not supported"))
            }
            _ => return Err(format!("Format code {c} does not exist.")),
            })
        })
        .collect::<Result<Vec<Col>, String>>()?;
    Ok((cols, need_bt))
}

/// Validate `--format-mode` / `--format-output`; true if the columns need the backtrace
/// (easy-search then turns on `-a`, as upstream EasySearch.cpp does).
pub fn check_format(p: &Params) -> Result<bool, String> {
    format_header(p.format_mode)?;
    Ok(parse_format(p.format_output.as_deref().unwrap_or(DEFAULT_FORMAT))?.1)
}

/// `--format-mode` -> whether a header line is written (only 0 and 4 are supported).
fn format_header(format_mode: u8) -> Result<bool, String> {
    match format_mode {
        0 => Ok(false),
        4 => Ok(true),
        m => Err(format!("--format-mode {m} is not supported (only 0 and 4)")),
    }
}

/// `printSeqBasedOnAln` for amino acids (forward strand, untranslated).
fn seq_based_on_aln(out: &mut Vec<u8>, seq: &[u8], offset: usize, bt: &[u8], reverse: bool) {
    let mut pos = 0usize;
    for &c in bt {
        let ch = seq.get(offset + pos).copied().unwrap_or(0);
        match c {
            b'M' => {
                out.push(ch);
                pos += 1;
            }
            b'I' => {
                if reverse {
                    out.push(b'-');
                } else {
                    out.push(ch);
                    pos += 1;
                }
            }
            b'D' => {
                if reverse {
                    out.push(ch);
                    pos += 1;
                } else {
                    out.push(b'-');
                }
            }
            _ => {}
        }
    }
}

/// `convertalis` with `--format-mode 0` (or 4: with header line). Queries are written in
/// index (= key) order; hits in the given order.
pub fn write_m8<W: Write>(w: &mut W, q: &SeqDb, t: &SeqDb, res: &[Vec<AlnHit>], p: &Params) -> std::io::Result<()> {
    let header = format_header(p.format_mode).map_err(std::io::Error::other)?;
    let fmt = p.format_output.as_deref().unwrap_or(DEFAULT_FORMAT);
    let (cols, need_bt) = parse_format(fmt).map_err(std::io::Error::other)?;
    if header && !cols.is_empty() {
        let names: Vec<&str> = fmt.split(',').filter(|c| !c.is_empty()).collect();
        writeln!(w, "{}", names.join("\t"))?;
    }
    let ev = Evaluer::new("blosum62.out", p.gap_open, p.gap_extend, t.total_residues().max(1) as u64);
    let sm = crate::matrix::SubMatrix::blosum62(2.0, 0.0);
    let mut line: Vec<u8> = Vec::with_capacity(1 << 16);
    for (qi, hits) in res.iter().enumerate() {
        let qid = q.id_bytes(qi);
        for h in hits {
            line.clear();
            let ti = h.target as usize;
            let tid = t.id_bytes(ti);
            let bt: &[u8] = h.backtrace.as_deref().unwrap_or(b"");
            if bt.is_empty() && need_bt {
                return Err(std::io::Error::other(
                    "Backtrace cigar is missing in the alignment result. Please recompute the alignment with the -a flag.",
                ));
            }
            let mut gap_open = 0u32;
            let mut aln_len = h.aln_len;
            let mismatch: u32;
            let mut identical = 0u32;
            if !bt.is_empty() {
                let mut match_count = 0usize;
                aln_len = 0;
                let mut pos = 0usize;
                while pos < bt.len() {
                    let mut cnt = 0u32;
                    if bt[pos].is_ascii_digit() {
                        while pos < bt.len() && bt[pos].is_ascii_digit() {
                            cnt = cnt.wrapping_mul(10).wrapping_add((bt[pos] - b'0') as u32);
                            pos += 1;
                        }
                    }
                    aln_len = aln_len.wrapping_add(cnt);
                    match bt.get(pos) {
                        Some(b'M') => match_count += cnt as usize,
                        Some(b'D') | Some(b'I') => gap_open += 1,
                        _ => {}
                    }
                    pos += 1;
                }
                identical = ((h.seq_id * aln_len as f32) as f64 + 0.5) as u32;
                mismatch = match_count.wrapping_sub(identical as usize) as u32;
            } else {
                let aq = if h.qstart == -1 { 0 } else { h.qstart };
                let at = if h.tstart == -1 { 0 } else { h.tstart };
                let best = (h.qend - aq).abs().min((h.tend - at).abs()) as f32;
                mismatch = ((best * (1.0f32 - h.seq_id)) as f64 + 0.5) as u32;
            }
            for (ci, c) in cols.iter().enumerate() {
                match c {
                    Col::Query => line.extend_from_slice(qid),
                    Col::Target => line.extend_from_slice(tid),
                    Col::Evalue => line.extend_from_slice(fmt_e3(h.evalue).as_bytes()),
                    Col::Gapopen => line.extend_from_slice(gap_open.to_string().as_bytes()),
                    Col::Fident => line.extend_from_slice(fmt_f3(h.seq_id).as_bytes()),
                    Col::Pident => line.extend_from_slice(fmt_f3(h.seq_id * 100.0).as_bytes()),
                    Col::Nident => line.extend_from_slice(identical.to_string().as_bytes()),
                    Col::Qstart => line.extend_from_slice((h.qstart + 1).to_string().as_bytes()),
                    Col::Qend => line.extend_from_slice((h.qend + 1).to_string().as_bytes()),
                    Col::Qlen => line.extend_from_slice(h.qlen.to_string().as_bytes()),
                    Col::Tstart => line.extend_from_slice((h.tstart + 1).to_string().as_bytes()),
                    Col::Tend => line.extend_from_slice((h.tend + 1).to_string().as_bytes()),
                    Col::Tlen => line.extend_from_slice(h.tlen.to_string().as_bytes()),
                    Col::Alnlen => line.extend_from_slice(aln_len.to_string().as_bytes()),
                    Col::Raw => line.extend_from_slice(((ev.raw_from_bits(h.score as f64) + 0.5) as i32).to_string().as_bytes()),
                    Col::Bits => line.extend_from_slice(h.score.to_string().as_bytes()),
                    Col::Cigar => line.extend_from_slice(bt),
                    Col::Qseq => line.extend_from_slice(&q.raw_seq(qi)[..h.qlen as usize]),
                    Col::Tseq => line.extend_from_slice(&t.raw_seq(ti)[..h.tlen as usize]),
                    Col::Qheader => line.extend_from_slice(q.header_bytes(qi)),
                    Col::Theader => line.extend_from_slice(t.header_bytes(ti)),
                    Col::Qaln => seq_based_on_aln(&mut line, q.raw_seq(qi), h.qstart.max(0) as usize, &uncompress_alignment(bt), false),
                    Col::Taln => seq_based_on_aln(&mut line, t.raw_seq(ti), h.tstart.max(0) as usize, &uncompress_alignment(bt), true),
                    Col::Qframe => {
                        let f = if h.qstart <= h.qend { (h.qstart - 1) % 3 + 1 } else { -((h.qlen as i32 - h.qstart) % 3 + 1) };
                        line.extend_from_slice(f.to_string().as_bytes())
                    }
                    Col::Tframe => {
                        let f = if h.tstart <= h.tend { (h.tstart - 1) % 3 + 1 } else { -((h.tlen as i32 - h.tstart) % 3 + 1) };
                        line.extend_from_slice(f.to_string().as_bytes())
                    }
                    Col::Mismatch => line.extend_from_slice(mismatch.to_string().as_bytes()),
                    Col::Qcov => line.extend_from_slice(fmt_f3(h.qcov).as_bytes()),
                    Col::Tcov => line.extend_from_slice(fmt_f3(h.tcov).as_bytes()),
                    Col::QorfStart | Col::QorfEnd | Col::TorfStart | Col::TorfEnd => line.extend_from_slice(b"-1"),
                    Col::Ppos => {
                        let mut pos_cnt = 0f32;
                        let mut mc = 0i32;
                        let (mut qp, mut tp) = (h.qstart.max(0) as usize, h.tstart.max(0) as usize);
                        let (qs, ts) = (q.raw_seq(qi), t.raw_seq(ti));
                        for &c in &uncompress_alignment(bt) {
                            match c {
                                b'M' => {
                                    let a = sm.aa2num[qs[qp] as usize] as usize;
                                    let b = sm.aa2num[ts[tp] as usize] as usize;
                                    pos_cnt += (sm.sub[a][b] > 0) as i32 as f32;
                                    mc += 1;
                                    qp += 1;
                                    tp += 1;
                                }
                                b'D' => tp += 1,
                                b'I' => qp += 1,
                                _ => {}
                            }
                        }
                        pos_cnt /= mc as f32;
                        line.extend_from_slice(fmt_f3(pos_cnt).as_bytes())
                    }
                    Col::Empty => line.push(b'-'),
                }
                if ci + 1 < cols.len() {
                    line.push(b'\t');
                }
            }
            line.push(b'\n');
            w.write_all(&line)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats() {
        assert_eq!(fmt_e3(7.11e-4), "7.110E-04");
        assert_eq!(fmt_e3(9.054e-58), "9.054E-58");
        assert_eq!(fmt_e3(1.0e-180), "1.000E-180");
        assert_eq!(fmt_e3(0.0), "0.000E+00");
        assert_eq!(fmt_e3(12.5), "1.250E+01");
        assert_eq!(fast_seq_id(0.31), b"0.310");
        assert_eq!(fast_seq_id(0.031), b"0.031");
        assert_eq!(fast_seq_id(1.0), b"1.000");
        assert_eq!(fast_seq_id(0.005), b"0.005");
        assert_eq!(fmt_f3(0.0625), "0.062");
    }

    #[test]
    fn backtrace_columns_request_backtrace() {
        let p = |fmt: &str| Params { format_output: Some(fmt.into()), ..Params::easy_search() };
        assert!(!check_format(&Params::easy_search()).unwrap());
        for c in ["cigar", "qaln", "taln", "ppos"] {
            assert!(check_format(&p(&format!("query,target,{c}"))).unwrap(), "{c}");
        }
        assert!(check_format(&p("query,nosuchcol")).is_err());
        assert!(check_format(&Params { format_mode: 1, ..Params::easy_search() }).is_err());
    }
}

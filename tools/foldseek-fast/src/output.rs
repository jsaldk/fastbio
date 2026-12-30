//! Alignment output formatting (BLAST-tab --format-mode 0/4 with full --format-output support)
//! and native Foldseek alignment DB (dbtype 5) reader/writer for `search` and `convertalis`.

use crate::align::{compute_cov, compute_query_cb, score_to_stats, AlnHit};
use crate::fsdb::{read_raw, DbWriter, StructDb, DBTYPE_ALIGNMENT_RES};
use crate::matrix::SubMatrix;
use crate::tmscore::{compute_lddt, compute_tm_metrics};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const DEFAULT_FORMAT_OUTPUT: &str =
    "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutCol {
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
    Tstart,
    Tend,
    Evalue,
    Raw,
    Bits,
    AlnTmScore,
    QTmScore,
    TTmScore,
    Lddt,
    Rmsd,
    Qcov,
    Tcov,
    Qlen,
    Tlen,
    Cigar,
    Qaln,
    Taln,
    Qseq,
    Tseq,
    Q3di,
    T3di,
    Q3diAln,
    T3diAln,
    Qheader,
    Theader,
    Prob,
}

impl OutCol {
    pub fn name(self) -> &'static str {
        match self {
            OutCol::Query => "query",
            OutCol::Target => "target",
            OutCol::Fident => "fident",
            OutCol::Pident => "pident",
            OutCol::Nident => "nident",
            OutCol::Alnlen => "alnlen",
            OutCol::Mismatch => "mismatch",
            OutCol::Gapopen => "gapopen",
            OutCol::Qstart => "qstart",
            OutCol::Qend => "qend",
            OutCol::Tstart => "tstart",
            OutCol::Tend => "tend",
            OutCol::Evalue => "evalue",
            OutCol::Raw => "raw",
            OutCol::Bits => "bits",
            OutCol::AlnTmScore => "alntmscore",
            OutCol::QTmScore => "qtmscore",
            OutCol::TTmScore => "ttmscore",
            OutCol::Lddt => "lddt",
            OutCol::Rmsd => "rmsd",
            OutCol::Qcov => "qcov",
            OutCol::Tcov => "tcov",
            OutCol::Qlen => "qlen",
            OutCol::Tlen => "tlen",
            OutCol::Cigar => "cigar",
            OutCol::Qaln => "qaln",
            OutCol::Taln => "taln",
            OutCol::Qseq => "qseq",
            OutCol::Tseq => "tseq",
            OutCol::Q3di => "q3di",
            OutCol::T3di => "t3di",
            OutCol::Q3diAln => "q3dialn",
            OutCol::T3diAln => "t3dialn",
            OutCol::Qheader => "qheader",
            OutCol::Theader => "theader",
            OutCol::Prob => "prob",
        }
    }

    pub fn needs_cigar(self) -> bool {
        matches!(
            self,
            OutCol::Cigar | OutCol::Qaln | OutCol::Taln | OutCol::Q3diAln | OutCol::T3diAln
        )
    }

    pub fn needs_tm(self) -> bool {
        matches!(self, OutCol::AlnTmScore | OutCol::QTmScore | OutCol::TTmScore | OutCol::Rmsd)
    }

    pub fn needs_tm_full(self) -> bool {
        matches!(self, OutCol::QTmScore | OutCol::TTmScore | OutCol::Rmsd)
    }

    pub fn needs_lddt(self) -> bool {
        matches!(self, OutCol::Lddt)
    }

    pub fn needs_struct_metrics(self) -> bool {
        self.needs_tm() || self.needs_lddt()
    }
}

pub fn parse_format_output(spec: &str) -> Result<Vec<OutCol>, String> {
    let mut cols = Vec::new();
    for raw in spec.split(',') {
        let c = raw.trim();
        if c.is_empty() {
            continue;
        }
        let col = match c {
            "query" => OutCol::Query,
            "target" => OutCol::Target,
            "fident" => OutCol::Fident,
            "pident" => OutCol::Pident,
            "nident" => OutCol::Nident,
            "alnlen" => OutCol::Alnlen,
            "mismatch" => OutCol::Mismatch,
            "gapopen" => OutCol::Gapopen,
            "qstart" => OutCol::Qstart,
            "qend" => OutCol::Qend,
            "tstart" => OutCol::Tstart,
            "tend" => OutCol::Tend,
            "evalue" => OutCol::Evalue,
            "raw" => OutCol::Raw,
            "bits" => OutCol::Bits,
            "alntmscore" => OutCol::AlnTmScore,
            "qtmscore" => OutCol::QTmScore,
            "ttmscore" => OutCol::TTmScore,
            "lddt" => OutCol::Lddt,
            "rmsd" => OutCol::Rmsd,
            "qcov" => OutCol::Qcov,
            "tcov" => OutCol::Tcov,
            "qlen" => OutCol::Qlen,
            "tlen" => OutCol::Tlen,
            "cigar" => OutCol::Cigar,
            "qaln" => OutCol::Qaln,
            "taln" => OutCol::Taln,
            "qseq" => OutCol::Qseq,
            "tseq" => OutCol::Tseq,
            "q3di" => OutCol::Q3di,
            "t3di" => OutCol::T3di,
            "q3dialn" => OutCol::Q3diAln,
            "t3dialn" => OutCol::T3diAln,
            "qheader" => OutCol::Qheader,
            "theader" => OutCol::Theader,
            "prob" => OutCol::Prob,
            other => return Err(format!("unsupported --format-output column '{other}'")),
        };
        cols.push(col);
    }
    if cols.is_empty() {
        return Err("--format-output cannot be empty".into());
    }
    Ok(cols)
}

fn parse_cigar_runs(cigar: &str) -> Vec<(u32, u8)> {
    let mut runs = Vec::new();
    let mut num = 0u32;
    for &b in cigar.as_bytes() {
        if b.is_ascii_digit() {
            num = num * 10 + (b - b'0') as u32;
        } else {
            runs.push((num.max(1), b));
            num = 0;
        }
    }
    runs
}

fn build_gapped_seq(seq: &[u8], start: usize, cigar: &str, is_query: bool) -> String {
    let mut out = String::with_capacity(seq.len() + 16);
    let mut pos = start;
    for (len, op) in parse_cigar_runs(cigar) {
        match op {
            b'M' => {
                for _ in 0..len {
                    out.push(seq.get(pos).copied().unwrap_or(b'X') as char);
                    pos += 1;
                }
            }
            b'I' => {
                for _ in 0..len {
                    if is_query {
                        out.push(seq.get(pos).copied().unwrap_or(b'X') as char);
                        pos += 1;
                    } else {
                        out.push('-');
                    }
                }
            }
            _ => {
                for _ in 0..len {
                    if is_query {
                        out.push('-');
                    } else {
                        out.push(seq.get(pos).copied().unwrap_or(b'X') as char);
                        pos += 1;
                    }
                }
            }
        }
    }
    out
}

pub fn write_m8(
    path: &str,
    q: &StructDb,
    t: &StructDb,
    results: &[Vec<AlnHit>],
    format_mode: u8,
    cols: &[OutCol],
) -> Result<(), String> {
    if format_mode != 0 && format_mode != 4 {
        return Err(format!("unsupported --format-mode {format_mode} (supported: 0, 4)"));
    }
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let f = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    if format_mode == 4 {
        for (i, c) in cols.iter().enumerate() {
            if i > 0 {
                w.write_all(b"\t").map_err(|e| format!("{path}: {e}"))?;
            }
            w.write_all(c.name().as_bytes()).map_err(|e| format!("{path}: {e}"))?;
        }
        w.write_all(b"\n").map_err(|e| format!("{path}: {e}"))?;
    }
    let mut line = String::with_capacity(256);
    use std::fmt::Write as _;
    for hits in results {
        for h in hits {
            line.clear();
            let qi = h.q_idx as usize;
            let ti = h.t_idx as usize;
            for (ci, &col) in cols.iter().enumerate() {
                if ci > 0 {
                    line.push('\t');
                }
                match col {
                    OutCol::Query => line.push_str(&q.names[qi]),
                    OutCol::Target => line.push_str(&t.names[ti]),
                    OutCol::Fident => {
                        let _ = write!(line, "{:.3}", h.fident);
                    }
                    OutCol::Pident => {
                        let _ = write!(line, "{:.3}", h.fident * 100.0);
                    }
                    OutCol::Nident => {
                        let _ = write!(line, "{}", h.nident);
                    }
                    OutCol::Alnlen => {
                        let _ = write!(line, "{}", h.alnlen);
                    }
                    OutCol::Mismatch => {
                        let _ = write!(line, "{}", h.mismatch);
                    }
                    OutCol::Gapopen => {
                        let _ = write!(line, "{}", h.gapopen);
                    }
                    OutCol::Qstart => {
                        let _ = write!(line, "{}", h.qstart + 1);
                    }
                    OutCol::Qend => {
                        let _ = write!(line, "{}", h.qend + 1);
                    }
                    OutCol::Tstart => {
                        let _ = write!(line, "{}", h.tstart + 1);
                    }
                    OutCol::Tend => {
                        let _ = write!(line, "{}", h.tend + 1);
                    }
                    OutCol::Evalue => {
                        let _ = write!(line, "{:.3E}", h.evalue);
                    }
                    OutCol::Raw => {
                        let _ = write!(line, "{}", h.raw_score);
                    }
                    OutCol::Bits => {
                        let _ = write!(line, "{}", h.bits);
                    }
                    OutCol::AlnTmScore => {
                        let _ = write!(line, "{:.3E}", h.alntmscore);
                    }
                    OutCol::QTmScore => {
                        let _ = write!(line, "{:.3E}", h.qtmscore);
                    }
                    OutCol::TTmScore => {
                        let _ = write!(line, "{:.3E}", h.ttmscore);
                    }
                    OutCol::Lddt => {
                        let _ = write!(line, "{:.3E}", h.lddt);
                    }
                    OutCol::Rmsd => {
                        let _ = write!(line, "{:.3}", h.rmsd);
                    }
                    OutCol::Qcov => {
                        let _ = write!(line, "{:.3}", h.qcov);
                    }
                    OutCol::Tcov => {
                        let _ = write!(line, "{:.3}", h.tcov);
                    }
                    OutCol::Qlen => {
                        let _ = write!(line, "{}", q.len[qi]);
                    }
                    OutCol::Tlen => {
                        let _ = write!(line, "{}", t.len[ti]);
                    }
                    OutCol::Cigar => line.push_str(&h.cigar),
                    OutCol::Qaln => line.push_str(&build_gapped_seq(q.aa_ascii(qi), h.qstart as usize, &h.cigar, true)),
                    OutCol::Taln => line.push_str(&build_gapped_seq(t.aa_ascii(ti), h.tstart as usize, &h.cigar, false)),
                    OutCol::Qseq => line.push_str(&String::from_utf8_lossy(q.aa_ascii(qi))),
                    OutCol::Tseq => line.push_str(&String::from_utf8_lossy(t.aa_ascii(ti))),
                    OutCol::Q3di => line.push_str(&String::from_utf8_lossy(q.ss_ascii(qi))),
                    OutCol::T3di => line.push_str(&String::from_utf8_lossy(t.ss_ascii(ti))),
                    OutCol::Q3diAln => line.push_str(&build_gapped_seq(q.ss_ascii(qi), h.qstart as usize, &h.cigar, true)),
                    OutCol::T3diAln => line.push_str(&build_gapped_seq(t.ss_ascii(ti), h.tstart as usize, &h.cigar, false)),
                    OutCol::Qheader => line.push_str(&q.headers[qi]),
                    OutCol::Theader => line.push_str(&t.headers[ti]),
                    OutCol::Prob => {
                        let _ = write!(line, "{:.3}", h.prob);
                    }
                }
            }
            line.push('\n');
            w.write_all(line.as_bytes()).map_err(|e| format!("{path}: {e}"))?;
        }
    }
    w.flush().map_err(|e| format!("{path}: {e}"))
}

/// Write native Foldseek alignment DB (`<alnDB>`, `<alnDB>.index`, `<alnDB>.dbtype` = 5).
pub fn write_aln_db(path: &str, q: &StructDb, t: &StructDb, results: &[Vec<AlnHit>], write_cigar: bool) -> Result<(), String> {
    let mut w = DbWriter::create(path, DBTYPE_ALIGNMENT_RES)?;
    let mut buf = String::new();
    use std::fmt::Write as _;
    for (qi, hits) in results.iter().enumerate() {
        buf.clear();
        let qkey = q.keys[qi];
        let qlen = q.len[qi];
        for h in hits {
            let ti = h.t_idx as usize;
            let tkey = t.keys[ti];
            let tlen = t.len[ti];
            if write_cigar && !h.cigar.is_empty() {
                let _ = writeln!(
                    buf,
                    "{tkey}\t{}\t{:.3}\t{:.3E}\t{}\t{}\t{qlen}\t{}\t{}\t{tlen}\t{}",
                    h.bits, h.fident, h.evalue, h.qstart, h.qend, h.tstart, h.tend, h.cigar
                );
            } else {
                let _ = writeln!(
                    buf,
                    "{tkey}\t{}\t{:.3}\t{:.3E}\t{}\t{}\t{qlen}\t{}\t{}\t{tlen}",
                    h.bits, h.fident, h.evalue, h.qstart, h.qend, h.tstart, h.tend
                );
            }
        }
        w.write(qkey, buf.as_bytes())?;
    }
    w.close()
}

/// Score a CIGAR string from `(qstart, tstart)` using exact foldseek-fast affine-gap rules.
#[allow(clippy::too_many_arguments)]
fn score_cigar_raw(
    runs: &[(u32, u8)],
    qstart: usize,
    tstart: usize,
    q_ss: &[u8],
    q_aa: &[u8],
    q_cb: &[i16],
    t_ss: &[u8],
    t_aa: &[u8],
    mat_ss: &SubMatrix,
    mat_aa: &SubMatrix,
    dual: bool,
    go: i32,
    ge: i32,
) -> i32 {
    let mut score = 0i32;
    let mut qp = qstart;
    let mut tp = tstart;
    for &(len, op) in runs {
        if len == 0 {
            continue;
        }
        match op {
            b'M' => {
                for _ in 0..len {
                    if qp < q_ss.len() && tp < t_ss.len() {
                        let mut s = mat_ss.sub[q_ss[qp] as usize][t_ss[tp] as usize] as i32 + q_cb[qp] as i32;
                        if dual && qp < q_aa.len() && tp < t_aa.len() {
                            s += mat_aa.sub[q_aa[qp] as usize][t_aa[tp] as usize] as i32;
                        }
                        score += s;
                    }
                    qp += 1;
                    tp += 1;
                }
            }
            b'I' => {
                score -= go + (len as i32 - 1) * ge;
                qp += len as usize;
            }
            _ => {
                score -= go + (len as i32 - 1) * ge;
                tp += len as usize;
            }
        }
    }
    score
}

/// Read native Foldseek alignment DB (written by `foldseek search` or `foldseek-fast search`) for `convertalis`.
pub fn read_aln_db(path: &str, q: &StructDb, t: &StructDb, need_struct_metrics: bool) -> Result<Vec<Vec<AlnHit>>, String> {
    let raw = read_raw(path)?;
    let qmap: HashMap<u32, usize> = q.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let tmap: HashMap<u32, usize> = t.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let mut results = vec![Vec::new(); q.n()];
    let mat_ss_dual = SubMatrix::mat3di(2.1);
    let mat_ss_3di = SubMatrix::mat3di(1.0);
    let mat_aa = SubMatrix::blosum62(1.4);
    let nt = t.n();

    for i in 0..raw.index.len() {
        let qkey = raw.index[i].0;
        let Some(&qi) = qmap.get(&qkey) else {
            continue;
        };
        let mut q_cb_dual: Option<Vec<i16>> = None;
        let mut q_cb_3di: Option<Vec<i16>> = None;
        let payload = String::from_utf8_lossy(raw.entry(i));
        for line in payload.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 10 {
                continue;
            }
            let tkey: u32 = f[0].parse().unwrap_or(u32::MAX);
            let Some(&ti) = tmap.get(&tkey) else {
                continue;
            };
            let bits: i32 = f[1].parse().unwrap_or(0);
            let fident: f32 = f[2].parse().unwrap_or(0.0);
            let evalue: f64 = f[3].parse().unwrap_or(1.0);
            let qstart: u32 = f[4].parse().unwrap_or(0);
            let qend: u32 = f[5].parse().unwrap_or(0);
            let tstart: u32 = f[7].parse().unwrap_or(0);
            let tend: u32 = f[8].parse().unwrap_or(0);
            let cigar = f.get(10).copied().unwrap_or("").to_string();

            let mut alnlen = 0u32;
            let mut nident = 0u32;
            let mut mismatch = 0u32;
            let mut gapopen = 0u32;
            let mut pairs = Vec::new();
            let raw_score = if !cigar.is_empty() {
                let runs = parse_cigar_runs(&cigar);
                let mut qp = qstart as usize;
                let mut tp = tstart as usize;
                let qaa = q.aa(qi);
                let taa = t.aa(ti);
                for &(len, op) in &runs {
                    alnlen += len;
                    match op {
                        b'M' => {
                            for _ in 0..len {
                                if qp < qaa.len() && tp < taa.len() {
                                    if qaa[qp] == taa[tp] && qaa[qp] < 20 {
                                        nident += 1;
                                    } else {
                                        mismatch += 1;
                                    }
                                    if need_struct_metrics {
                                        pairs.push((qp, tp));
                                    }
                                }
                                qp += 1;
                                tp += 1;
                            }
                        }
                        b'I' => {
                            gapopen += 1;
                            qp += len as usize;
                        }
                        _ => {
                            gapopen += 1;
                            tp += len as usize;
                        }
                    }
                }
                let cb_dual = q_cb_dual.get_or_insert_with(|| {
                    compute_query_cb(q.ss(qi), q.aa(qi), &mat_ss_dual, &mat_aa, true, true, 1.0)
                });
                let raw_dual = score_cigar_raw(
                    &runs, qstart as usize, tstart as usize,
                    q.ss(qi), q.aa(qi), cb_dual, t.ss(ti), t.aa(ti),
                    &mat_ss_dual, &mat_aa, true, 20, 2,
                );
                let bits_dual = score_to_stats(raw_dual, 2, q.len[qi] as usize, t.len[ti] as usize, nt).0;
                if bits_dual == bits {
                    raw_dual
                } else {
                    let cb_3di = q_cb_3di.get_or_insert_with(|| {
                        compute_query_cb(q.ss(qi), q.aa(qi), &mat_ss_3di, &mat_aa, false, true, 1.0)
                    });
                    let raw_3di = score_cigar_raw(
                        &runs, qstart as usize, tstart as usize,
                        q.ss(qi), q.aa(qi), cb_3di, t.ss(ti), t.aa(ti),
                        &mat_ss_3di, &mat_aa, false, 10, 1,
                    );
                    let bits_3di = score_to_stats(raw_3di, 0, q.len[qi] as usize, t.len[ti] as usize, nt).0;
                    if bits_3di == bits || (bits_3di - bits).abs() < (bits_dual - bits).abs() {
                        raw_3di
                    } else {
                        raw_dual
                    }
                }
            } else {
                alnlen = (qend.saturating_sub(qstart) + 1).max(tend.saturating_sub(tstart) + 1);
                nident = (fident * alnlen as f32).round() as u32;
                mismatch = alnlen.saturating_sub(nident);
                if need_struct_metrics {
                    let span = (qend.saturating_sub(qstart) + 1).min(tend.saturating_sub(tstart) + 1) as usize;
                    for k in 0..span {
                        pairs.push((qstart as usize + k, tstart as usize + k));
                    }
                }
                let area_ln = ((q.len[qi].max(10) as f64) * (t.len[ti].max(10) as f64)).ln();
                let mu = (7.2 * area_ln + 16.0).clamp(30.0, 115.0);
                ((bits as f64 + mu) * 2.0).round() as i32
            };

            let (alntm, qtm, ttm, rmsd, lddt) = if need_struct_metrics && q.has_ca && t.has_ca && pairs.len() >= 3 {
                let mut qca_buf = Vec::new();
                let mut tca_buf = Vec::new();
                q.decode_ca_into(qi, &mut qca_buf);
                t.decode_ca_into(ti, &mut tca_buf);
                let tm = compute_tm_metrics(&qca_buf, &tca_buf, &pairs);
                let ld = compute_lddt(&qca_buf, &tca_buf, &pairs);
                (tm.alntmscore, tm.qtmscore, tm.ttmscore, tm.rmsd, ld)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };

            let logit = 0.1295 * bits as f64 - 6.32;
            let prob = if logit > 20.0 {
                1.0
            } else if logit < -20.0 {
                0.0
            } else {
                1.0 / (1.0 + (-logit).exp())
            };

            results[qi].push(AlnHit {
                q_idx: qi as u32,
                t_idx: ti as u32,
                raw_score,
                bits,
                evalue,
                prob,
                fident,
                nident,
                alnlen,
                mismatch,
                gapopen,
                qstart,
                qend,
                tstart,
                tend,
                qcov: compute_cov(qstart, qend, q.len[qi]),
                tcov: compute_cov(tstart, tend, t.len[ti]),
                alntmscore: alntm,
                qtmscore: qtm,
                ttmscore: ttm,
                lddt,
                rmsd,
                cigar,
            });
        }
    }
    Ok(results)
}

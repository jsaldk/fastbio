//! Alignment output formatting (BLAST-tab --format-mode 0/4 with full --format-output support)
//! and native Foldseek alignment DB (dbtype 5) reader/writer for `search` and `convertalis`.

use crate::align::{compute_cov, AlnHit};
use crate::fsdb::{read_raw, DbWriter, StructDb, DBTYPE_ALIGNMENT_RES};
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

const RAW_SIDECAR_MAGIC: &[u8; 8] = b"FSRAW002";

fn raw_sidecar_path(aln_db: &str) -> String {
    format!("{aln_db}.fsfast_raw")
}

/// Deterministic 128-bit integrity digest (two independent 64-bit keyed FNV/splitmix lanes)
/// used to bind `<alnDB>.fsfast_raw` to both the native `<alnDB>` + `<alnDB>.index` bytes
/// and its own payload so any single-bit flip or stale replacement DB fails closed.
fn digest128(parts: &[&[u8]]) -> [u8; 16] {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    for part in parts {
        let len_le = (part.len() as u64).to_le_bytes();
        for &b in len_le.iter().chain(part.iter()) {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 = h2.wrapping_add((b as u64).wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15));
            h2 = (h2 ^ (h2 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            h2 = (h2 ^ (h2 >> 27)).wrapping_mul(0x94d049bb133111eb);
            h2 ^= h2 >> 31;
        }
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h1.to_le_bytes());
    out[8..].copy_from_slice(&h2.to_le_bytes());
    out
}

/// Write native Foldseek alignment DB (`<alnDB>`, `<alnDB>.index`, `<alnDB>.dbtype` = 5),
/// plus an integrity-checked raw-score sidecar (`<alnDB>.fsfast_raw`) bound to the native
/// `<alnDB>` data + `.index` content hash so `convertalis --format-output raw` preserves
/// exact forward raw scores across all alignment types, `--comp-bias-corr`, and `-a` settings
/// and fails closed on any stale, truncated, or single-bit corrupted sidecar.
pub fn write_aln_db(path: &str, q: &StructDb, t: &StructDb, results: &[Vec<AlnHit>], write_cigar: bool) -> Result<(), String> {
    let mut w = DbWriter::create(path, DBTYPE_ALIGNMENT_RES)?;
    let mut buf = String::new();
    let mut raw_records: Vec<(u32, u32, i32, i32)> = Vec::new();
    use std::fmt::Write as _;
    for (qi, hits) in results.iter().enumerate() {
        buf.clear();
        let qkey = q.keys[qi];
        let qlen = q.len[qi];
        for h in hits {
            let ti = h.t_idx as usize;
            let tkey = t.keys[ti];
            let tlen = t.len[ti];
            raw_records.push((qkey, tkey, h.bits, h.raw_score));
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
    w.close()?;

    let aln_bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let idx_path = format!("{path}.index");
    let idx_bytes = std::fs::read(&idx_path).map_err(|e| format!("{idx_path}: {e}"))?;
    let aln_digest = digest128(&[&aln_bytes, &idx_bytes]);

    let mut payload = Vec::with_capacity(48 + raw_records.len() * 16 + 16);
    payload.extend_from_slice(RAW_SIDECAR_MAGIC);
    payload.extend_from_slice(&(aln_bytes.len() as u64).to_le_bytes());
    payload.extend_from_slice(&(idx_bytes.len() as u64).to_le_bytes());
    payload.extend_from_slice(&aln_digest);
    payload.extend_from_slice(&(raw_records.len() as u64).to_le_bytes());
    for (qk, tk, bits, raw_sc) in raw_records {
        payload.extend_from_slice(&qk.to_le_bytes());
        payload.extend_from_slice(&tk.to_le_bytes());
        payload.extend_from_slice(&bits.to_le_bytes());
        payload.extend_from_slice(&raw_sc.to_le_bytes());
    }
    let payload_digest = digest128(&[&payload]);
    payload.extend_from_slice(&payload_digest);

    let spath = raw_sidecar_path(path);
    let sf = File::create(&spath).map_err(|e| format!("{spath}: {e}"))?;
    let mut sw = BufWriter::new(sf);
    sw.write_all(&payload).map_err(|e| format!("{spath}: {e}"))?;
    sw.flush().map_err(|e| format!("{spath}: {e}"))
}

fn load_raw_sidecar(path: &str, aln_data: &[u8]) -> Option<Vec<(u32, u32, i32, i32)>> {
    let spath = raw_sidecar_path(path);
    let bytes = std::fs::read(&spath).ok()?;
    // Header (48B): magic(8) + aln_len(8) + idx_len(8) + aln_digest(16) + count(8); trailer: payload_digest(16)
    if bytes.len() < 64 || &bytes[..8] != RAW_SIDECAR_MAGIC {
        return None;
    }
    let (body, trailer) = bytes.split_at(bytes.len() - 16);
    if digest128(&[body]) != trailer {
        return None;
    }
    let aln_len = u64::from_le_bytes(body[8..16].try_into().ok()?);
    if aln_len != aln_data.len() as u64 {
        return None;
    }
    let idx_path = format!("{path}.index");
    let idx_bytes = std::fs::read(&idx_path).ok()?;
    let idx_len = u64::from_le_bytes(body[16..24].try_into().ok()?);
    if idx_len != idx_bytes.len() as u64 {
        return None;
    }
    if digest128(&[aln_data, &idx_bytes]) != body[24..40] {
        return None;
    }
    let count = u64::from_le_bytes(body[40..48].try_into().ok()?) as usize;
    let need = 48usize.checked_add(count.checked_mul(16)?)?;
    if body.len() != need {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for chunk in body[48..].chunks_exact(16) {
        let qk = u32::from_le_bytes(chunk[0..4].try_into().ok()?);
        let tk = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
        let bits = i32::from_le_bytes(chunk[8..12].try_into().ok()?);
        let raw_sc = i32::from_le_bytes(chunk[12..16].try_into().ok()?);
        out.push((qk, tk, bits, raw_sc));
    }
    Some(out)
}

/// Read native Foldseek alignment DB (written by `foldseek search` or `foldseek-fast search`) for `convertalis`.
pub fn read_aln_db(path: &str, q: &StructDb, t: &StructDb, need_struct_metrics: bool) -> Result<Vec<Vec<AlnHit>>, String> {
    read_aln_db_opts(path, q, t, need_struct_metrics, false)
}

/// Read native Foldseek alignment DB with explicit `need_raw` validation.
/// Fails closed if `need_raw` is requested on an external or stale `alnDB` lacking exact raw-score metadata.
pub fn read_aln_db_opts(
    path: &str,
    q: &StructDb,
    t: &StructDb,
    need_struct_metrics: bool,
    need_raw: bool,
) -> Result<Vec<Vec<AlnHit>>, String> {
    let raw = read_raw(path)?;
    let sidecar = load_raw_sidecar(path, &raw.data);
    if need_raw && sidecar.is_none() {
        return Err(format!(
            "convertalis: --format-output raw requires exact raw-score metadata ('{}'), which is missing or stale for '{path}'; re-run search with foldseek-fast or use easy-search",
            raw_sidecar_path(path)
        ));
    }
    let mut sidecar_idx = 0usize;
    let qmap: HashMap<u32, usize> = q.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let tmap: HashMap<u32, usize> = t.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let mut results = vec![Vec::new(); q.n()];

    for i in 0..raw.index.len() {
        let qkey = raw.index[i].0;
        let Some(&qi) = qmap.get(&qkey) else {
            continue;
        };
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

            let raw_score = if let Some(ref sc) = sidecar {
                let matched = sc
                    .get(sidecar_idx)
                    .filter(|&&(sqk, stk, sbits, _)| sqk == qkey && stk == tkey && sbits == bits)
                    .map(|&(_, _, _, sraw)| sraw);
                sidecar_idx += 1;
                match matched {
                    Some(v) => v,
                    None if need_raw => {
                        return Err(format!(
                            "convertalis: raw-score sidecar '{}' does not match alignment DB '{path}' at row {}",
                            raw_sidecar_path(path),
                            sidecar_idx - 1
                        ));
                    }
                    None => 0,
                }
            } else {
                0
            };

            let mut alnlen = 0u32;
            let mut nident = 0u32;
            let mut mismatch = 0u32;
            let mut gapopen = 0u32;
            let mut pairs = Vec::new();
            if !cigar.is_empty() {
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
            }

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
    if need_raw {
        if let Some(ref sc) = sidecar {
            if sidecar_idx != sc.len() {
                return Err(format!(
                    "convertalis: raw-score sidecar '{}' row count ({}) does not match alignment DB '{path}' ({})",
                    raw_sidecar_path(path),
                    sc.len(),
                    sidecar_idx
                ));
            }
        }
    }
    Ok(results)
}

//! Fast SIMD-accelerated GFF3 / GTF2 parser producing exact transcript models.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io;
use std::os::raw::c_int;

use crate::fast_hash::FxHashMap;
use crate::simd;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Strand {
    Plus,
    Minus,
    Unstranded,
}

impl Strand {
    #[inline]
    pub fn from_byte(b: u8) -> Self {
        match b {
            b'+' => Strand::Plus,
            b'-' => Strand::Minus,
            _ => Strand::Unstranded,
        }
    }

    #[inline]
    pub fn as_char(self) -> char {
        match self {
            Strand::Plus => '+',
            Strand::Minus => '-',
            Strand::Unstranded => '.',
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub start: u32, // 1-based inclusive
    pub end: u32,   // 1-based inclusive
    pub phase: u8,  // 0, 1, 2, or 255 for '.'
}

impl Segment {
    #[inline]
    pub fn len(self) -> u32 {
        self.end.saturating_sub(self.start) + 1
    }
}

#[derive(Clone, Debug)]
pub struct Transcript {
    pub seqid: String,
    pub seqid_idx: usize,
    pub source: String,
    pub ftype: String,
    pub start: u32,
    pub end: u32,
    pub score: String,
    pub strand: Strand,
    pub id: String,
    pub gene_id: Option<String>,
    pub gene_name: Option<String>,
    pub exons: Vec<Segment>,
    pub cds: Vec<Segment>,
    pub attrs: Vec<(String, String)>,
    pub is_pseudo: bool,
    pub fpkm: f64,
    pub cov: f64,
    pub conf_lo: f64,
    pub conf_hi: f64,
    pub fmi: i64,
    pub has_parent_tx_line: bool,
}

impl Transcript {
    #[inline]
    pub fn exon_len(&self) -> u32 {
        self.exons.iter().map(|e| e.len()).sum()
    }

    #[inline]
    pub fn cds_len(&self) -> u32 {
        self.cds.iter().map(|c| c.len()).sum()
    }

    #[inline]
    pub fn display_gene(&self) -> Option<&str> {
        self.gene_name.as_deref().or(self.gene_id.as_deref())
    }
}

pub struct GffOptions {
    pub decode_url: bool,
    pub keep_full_attrs: bool,
    pub track_override: Option<String>,
    pub chr_map: Option<HashMap<String, String>>,
    pub warn_dups: bool,
    pub simd_level: c_int,
    pub keep_non_transcript: bool,
    pub first_exon_attrs_only: bool,
    pub seq_desc: Option<HashMap<String, (u64, String)>>,
    pub merge_close_exons: bool,
    pub force_exons: bool,
}

pub struct GffDataset {
    pub transcripts: Vec<Transcript>,
    pub seq_names: Vec<String>,
    pub seq_map: HashMap<String, usize>,
    pub non_transcript_lines: Vec<String>,
}

fn url_decode_owned(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn decode_cow<'a>(raw: &'a [u8], decode_url: bool) -> Cow<'a, str> {
    if decode_url && raw.contains(&b'%') {
        Cow::Owned(url_decode_owned(raw))
    } else {
        String::from_utf8_lossy(raw)
    }
}

#[inline]
fn parse_u32_fast(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut v: u32 = 0;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        v = v.checked_mul(10)?.checked_add(d as u32)?;
    }
    Some(v)
}

#[inline]
fn parse_phase(bytes: &[u8]) -> u8 {
    match bytes {
        b"0" => 0,
        b"1" => 1,
        b"2" => 2,
        _ => 255,
    }
}

#[inline]
fn trim_ws(mut b: &[u8]) -> &[u8] {
    while let Some(&f) = b.first() {
        if f == b' ' || f == b'\t' || f == b'\r' {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&l) = b.last() {
        if l == b' ' || l == b'\t' || l == b'\r' {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

/// Zero-copy attribute tokenizer: pushes `(key, val, is_gff3)` byte slices into `out`.
#[inline]
fn scan_attrs_into<'a>(raw: &'a [u8], out: &mut Vec<(&'a [u8], &'a [u8])>) -> bool {
    out.clear();
    let mut is_gff3 = false;
    let mut i = 0usize;
    let n = raw.len();
    while i < n {
        while i < n && (raw[i] == b' ' || raw[i] == b'\t' || raw[i] == b';') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let kstart = i;
        while i < n && raw[i] != b'=' && raw[i] != b' ' && raw[i] != b'\t' && raw[i] != b';' {
            i += 1;
        }
        let key = &raw[kstart..i];
        if i >= n || raw[i] == b';' {
            i += 1;
            continue;
        }
        if raw[i] == b'=' {
            is_gff3 = true;
            i += 1;
            let vstart = i;
            while i < n && raw[i] != b';' {
                i += 1;
            }
            out.push((key, trim_ws(&raw[vstart..i])));
            if i < n && raw[i] == b';' {
                i += 1;
            }
        } else {
            while i < n && (raw[i] == b' ' || raw[i] == b'\t') {
                i += 1;
            }
            let val = if i < n && raw[i] == b'"' {
                i += 1;
                let vstart = i;
                while i < n && raw[i] != b'"' {
                    i += 1;
                }
                let v = &raw[vstart..i];
                if i < n && raw[i] == b'"' {
                    i += 1;
                }
                while i < n && raw[i] != b';' {
                    i += 1;
                }
                v
            } else {
                let vstart = i;
                while i < n && raw[i] != b';' && raw[i] != b' ' && raw[i] != b'\t' {
                    i += 1;
                }
                &raw[vstart..i]
            };
            out.push((key, val));
            if i < n && raw[i] == b';' {
                i += 1;
            }
        }
    }
    is_gff3
}

#[inline]
fn is_tx_parent_type(ft: &[u8]) -> bool {
    matches!(
        ft,
        b"mRNA" | b"transcript" | b"lnc_RNA" | b"ncRNA" | b"rRNA" | b"tRNA"
            | b"snRNA" | b"snoRNA" | b"miRNA" | b"pre_miRNA" | b"primary_transcript"
            | b"antisense_RNA" | b"pseudogenic_transcript" | b"V_gene_segment"
            | b"D_gene_segment" | b"J_gene_segment" | b"C_gene_segment"
    )
}

#[inline]
fn is_gene_type(ft: &[u8]) -> bool {
    matches!(ft, b"gene" | b"pseudogene" | b"ncRNA_gene" | b"lncRNA_gene")
}

#[inline]
fn is_exon_type(ft: &[u8]) -> bool {
    ft == b"exon" || ft == b"pseudogenic_exon"
}

#[inline]
fn is_cds_type(ft: &[u8]) -> bool {
    ft == b"CDS" || ft == b"cds"
}

#[inline]
fn is_pseudo_bytes(b: &[u8]) -> bool {
    if b.len() < 6 {
        return false;
    }
    let end = b.len() - 5;
    let mut i = 0;
    while i < end {
        let c = b[i];
        if (c == b'p' || c == b'P') && b[i..i + 6].eq_ignore_ascii_case(b"pseudo") {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn parse_f64_bytes(b: &[u8]) -> f64 {
    std::str::from_utf8(b).ok().and_then(|s| s.parse().ok()).unwrap_or(0.0)
}

#[inline]
fn parse_i64_bytes(b: &[u8]) -> i64 {
    std::str::from_utf8(b).ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

#[inline]
fn first_csv_token(b: &[u8]) -> &[u8] {
    match b.iter().position(|&c| c == b',') {
        Some(idx) => &b[..idx],
        None => b,
    }
}

pub fn parse_gff(data: &[u8], opts: &GffOptions) -> io::Result<GffDataset> {
    let est_txs = (data.len() / 600).max(64);
    let mut seq_names: Vec<String> = Vec::new();
    let mut seq_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut gene_names: FxHashMap<String, String> = FxHashMap::default();
    let mut tx_by_id: FxHashMap<String, usize> =
        FxHashMap::with_capacity_and_hasher(est_txs, Default::default());
    let mut transcripts: Vec<Transcript> = Vec::with_capacity(est_txs);
    let mut non_tx_lines: Vec<String> = Vec::new();

    // Reusable per-line scratch buffers (zero heap churn across lines).
    let mut attr_buf: Vec<(&[u8], &[u8])> = Vec::with_capacity(12);
    let mut parent_buf: Vec<&[u8]> = Vec::with_capacity(4);

    // Single-entry caches for highly repetitive fields (seqid, source, score).
    let mut last_seq_raw: &[u8] = &[];
    let mut last_seq_idx: usize = usize::MAX;
    let mut last_src_raw: &[u8] = &[];
    let mut last_src_str: String = String::new();
    let mut last_score_raw: &[u8] = &[];
    let mut last_score_str: String = String::new();

    let track_override = opts.track_override.as_deref();
    let decode_url = opts.decode_url;
    let keep_full = opts.keep_full_attrs;

    let mut pos = 0usize;
    let mut starts = [0usize; 10];
    let mut lens = [0usize; 10];

    while pos < data.len() {
        let rel_nl = simd::find_newline(&data[pos..], opts.simd_level);
        let mut line = &data[pos..pos + rel_nl];
        pos += if pos + rel_nl < data.len() { rel_nl + 1 } else { rel_nl };
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        if line.is_empty() || line[0] == b'#' {
            if line == b"##FASTA" {
                break;
            }
            continue;
        }

        let nf = simd::split_tabs(line, &mut starts, &mut lens, opts.simd_level);
        if nf < 9 {
            continue;
        }

        let raw_ft = &line[starts[2]..starts[2] + lens[2]];
        let is_exon = is_exon_type(raw_ft);
        let is_cds = !is_exon && is_cds_type(raw_ft);
        let is_tx = !is_exon && !is_cds && is_tx_parent_type(raw_ft);
        let is_gene = !is_exon && !is_cds && !is_tx && is_gene_type(raw_ft);

        if !(is_exon || is_cds || is_tx || is_gene) {
            if opts.keep_non_transcript {
                non_tx_lines.push(String::from_utf8_lossy(line).into_owned());
            }
            continue;
        }

        let raw_seqid = &line[starts[0]..starts[0] + lens[0]];
        let seqid_idx = if !is_gene && raw_seqid == last_seq_raw && last_seq_idx != usize::MAX {
            last_seq_idx
        } else {
            let seqid_cow = String::from_utf8_lossy(raw_seqid);
            let mapped: Cow<'_, str> = if let Some(ref cmap) = opts.chr_map {
                match cmap.get(seqid_cow.as_ref()) {
                    Some(m) => Cow::Borrowed(m.as_str()),
                    None => continue,
                }
            } else {
                seqid_cow
            };
            if is_gene {
                // Still respect chr_map filtering for gene lines; only insert seqid if needed later.
                usize::MAX
            } else {
                let id = if let Some(&id) = seq_map.get(mapped.as_ref()) {
                    id
                } else {
                    let id = seq_names.len();
                    let owned = mapped.into_owned();
                    seq_map.insert(owned.clone(), id);
                    seq_names.push(owned);
                    id
                };
                last_seq_raw = raw_seqid;
                last_seq_idx = id;
                id
            }
        };

        let raw_attrs = &line[starts[8]..];
        let is_gff3 = scan_attrs_into(raw_attrs, &mut attr_buf);

        if is_gene {
            let mut gid: Option<&[u8]> = None;
            let mut gname: Option<&[u8]> = None;
            for &(k, v) in &attr_buf {
                match k {
                    b"ID" | b"gene_id" => gid = Some(v),
                    b"Name" | b"gene_name" | b"gene" => gname = Some(v),
                    _ => {}
                }
            }
            if let (Some(id), Some(name)) = (gid, gname) {
                gene_names.insert(
                    decode_cow(id, decode_url).into_owned(),
                    decode_cow(name, decode_url).into_owned(),
                );
            }
            if opts.keep_non_transcript {
                non_tx_lines.push(String::from_utf8_lossy(line).into_owned());
            }
            continue;
        }

        let Some(fstart) = parse_u32_fast(&line[starts[3]..starts[3] + lens[3]]) else {
            continue;
        };
        let Some(fend) = parse_u32_fast(&line[starts[4]..starts[4] + lens[4]]) else {
            continue;
        };
        let (fstart, fend) = if fstart <= fend { (fstart, fend) } else { (fend, fstart) };
        let raw_strand = &line[starts[6]..starts[6] + lens[6]];
        let strand = raw_strand.first().map(|&b| Strand::from_byte(b)).unwrap_or(Strand::Unstranded);
        let pseudo_line = is_pseudo_bytes(raw_ft) || is_pseudo_bytes(raw_attrs);

        if is_tx {
            let mut tid_raw: Option<&[u8]> = None;
            let mut gid_raw: Option<&[u8]> = None;
            let mut gname_raw: Option<&[u8]> = None;
            let mut gname_is_exact = false;
            let mut fpkm = 0.0f64;
            let mut cov = 0.0f64;
            let mut conf_lo = 0.0f64;
            let mut conf_hi = 0.0f64;
            let mut fmi = 0i64;
            for &(k, v) in &attr_buf {
                match k {
                    b"ID" | b"transcript_id" => tid_raw = Some(v),
                    b"Parent" | b"geneID" | b"gene_id" => {
                        if gid_raw.is_none() {
                            gid_raw = Some(first_csv_token(v));
                        }
                    }
                    b"gene_name" => {
                        gname_raw = Some(v);
                        gname_is_exact = true;
                    }
                    b"Name" => {
                        if !gname_is_exact && gname_raw.is_none() {
                            gname_raw = Some(v);
                        }
                    }
                    b"FPKM" => fpkm = parse_f64_bytes(v),
                    b"cov" => cov = parse_f64_bytes(v),
                    b"conf_lo" => conf_lo = parse_f64_bytes(v),
                    b"conf_hi" => conf_hi = parse_f64_bytes(v),
                    b"FMI" => fmi = parse_i64_bytes(v),
                    _ => {}
                }
            }
            let Some(tid_raw) = tid_raw else { continue };
            let tid_cow = decode_cow(tid_raw, decode_url);
            if let Some(&idx) = tx_by_id.get(tid_cow.as_ref()) {
                if opts.warn_dups {
                    eprintln!("Warning: duplicate transcript ID '{tid_cow}'");
                }
                let t = &mut transcripts[idx];
                t.start = t.start.min(fstart);
                t.end = t.end.max(fend);
                t.has_parent_tx_line = true;
                continue;
            }

            let raw_src = &line[starts[1]..starts[1] + lens[1]];
            let src = if let Some(ov) = track_override {
                ov.to_string()
            } else {
                if raw_src != last_src_raw {
                    last_src_raw = raw_src;
                    last_src_str = String::from_utf8_lossy(raw_src).into_owned();
                }
                last_src_str.clone()
            };
            let raw_score = &line[starts[5]..starts[5] + lens[5]];
            if raw_score != last_score_raw {
                last_score_raw = raw_score;
                last_score_str = String::from_utf8_lossy(raw_score).into_owned();
            }

            let gid = gid_raw.map(|b| decode_cow(b, decode_url).into_owned());
            let mut gname = gname_raw.map(|b| decode_cow(b, decode_url).into_owned());
            if gname.is_none() {
                if let Some(ref g) = gid {
                    if let Some(gn) = gene_names.get(g) {
                        gname = Some(gn.clone());
                    }
                }
            }
            let mut kept_attrs = if keep_full {
                attr_buf
                    .iter()
                    .map(|&(k, v)| {
                        (
                            String::from_utf8_lossy(k).into_owned(),
                            decode_cow(v, decode_url).into_owned(),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if let Some(ref sd) = opts.seq_desc {
                let sname = &seq_names[seqid_idx];
                if let Some((_, desc)) = sd.get(sname) {
                    kept_attrs.push(("descr".into(), desc.clone()));
                }
            }
            let tid_owned = tid_cow.into_owned();
            let idx = transcripts.len();
            tx_by_id.insert(tid_owned.clone(), idx);
            transcripts.push(Transcript {
                seqid: seq_names[seqid_idx].clone(),
                seqid_idx,
                source: src,
                ftype: String::from_utf8_lossy(raw_ft).into_owned(),
                start: fstart,
                end: fend,
                score: last_score_str.clone(),
                strand,
                id: tid_owned,
                gene_id: gid,
                gene_name: gname,
                exons: Vec::with_capacity(4),
                cds: Vec::with_capacity(4),
                attrs: kept_attrs,
                is_pseudo: pseudo_line,
                fpkm,
                cov,
                conf_lo,
                conf_hi,
                fmi,
                has_parent_tx_line: true,
            });
            continue;
        }

        // Exon or CDS line — fast path with zero String allocations on cache hit!
        let phase = if is_cds {
            parse_phase(&line[starts[7]..starts[7] + lens[7]])
        } else {
            255
        };

        parent_buf.clear();
        let mut gid_raw: Option<&[u8]> = None;
        let mut gname_raw: Option<&[u8]> = None;
        let mut fpkm = 0.0f64;
        let mut cov = 0.0f64;
        let mut conf_lo = 0.0f64;
        let mut conf_hi = 0.0f64;
        let mut fmi = 0i64;
        for &(k, v) in &attr_buf {
            match k {
                b"Parent" if is_gff3 => {
                    for p in v.split(|&b| b == b',') {
                        let p = trim_ws(p);
                        if !p.is_empty() {
                            parent_buf.push(p);
                        }
                    }
                }
                b"transcript_id" => parent_buf.push(v),
                b"gene_id" | b"geneID" => gid_raw = Some(v),
                b"gene_name" => gname_raw = Some(v),
                b"FPKM" => fpkm = parse_f64_bytes(v),
                b"cov" => cov = parse_f64_bytes(v),
                b"conf_lo" => conf_lo = parse_f64_bytes(v),
                b"conf_hi" => conf_hi = parse_f64_bytes(v),
                b"FMI" => fmi = parse_i64_bytes(v),
                _ => {}
            }
        }
        if parent_buf.is_empty() {
            continue;
        }

        for &pid_raw in &parent_buf {
            let pid_cow = decode_cow(pid_raw, decode_url);
            let idx = if let Some(&i) = tx_by_id.get(pid_cow.as_ref()) {
                i
            } else {
                let raw_src = &line[starts[1]..starts[1] + lens[1]];
                let src = if let Some(ov) = track_override {
                    ov.to_string()
                } else {
                    if raw_src != last_src_raw {
                        last_src_raw = raw_src;
                        last_src_str = String::from_utf8_lossy(raw_src).into_owned();
                    }
                    last_src_str.clone()
                };
                let raw_score = &line[starts[5]..starts[5] + lens[5]];
                if raw_score != last_score_raw {
                    last_score_raw = raw_score;
                    last_score_str = String::from_utf8_lossy(raw_score).into_owned();
                }
                let gid = gid_raw.map(|b| decode_cow(b, decode_url).into_owned());
                let gn = gname_raw
                    .map(|b| decode_cow(b, decode_url).into_owned())
                    .or_else(|| gid.as_ref().and_then(|g| gene_names.get(g).cloned()));
                let kept_attrs = if keep_full {
                    attr_buf
                        .iter()
                        .map(|&(k, v)| {
                            (
                                String::from_utf8_lossy(k).into_owned(),
                                decode_cow(v, decode_url).into_owned(),
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let pid_owned = pid_cow.into_owned();
                let i = transcripts.len();
                tx_by_id.insert(pid_owned.clone(), i);
                transcripts.push(Transcript {
                    seqid: seq_names[seqid_idx].clone(),
                    seqid_idx,
                    source: src,
                    ftype: "mRNA".into(),
                    start: fstart,
                    end: fend,
                    score: last_score_str.clone(),
                    strand,
                    id: pid_owned,
                    gene_id: gid,
                    gene_name: gn,
                    exons: Vec::with_capacity(4),
                    cds: Vec::with_capacity(4),
                    attrs: kept_attrs,
                    is_pseudo: pseudo_line,
                    fpkm,
                    cov,
                    conf_lo,
                    conf_hi,
                    fmi,
                    has_parent_tx_line: false,
                });
                i
            };
            let t = &mut transcripts[idx];
            if pseudo_line {
                t.is_pseudo = true;
            }
            if fstart < t.start {
                t.start = fstart;
            }
            if fend > t.end {
                t.end = fend;
            }
            if t.gene_id.is_none() {
                if let Some(gb) = gid_raw {
                    t.gene_id = Some(decode_cow(gb, decode_url).into_owned());
                }
            }
            if t.gene_name.is_none() {
                if let Some(gnb) = gname_raw {
                    t.gene_name = Some(decode_cow(gnb, decode_url).into_owned());
                } else if let Some(ref g) = t.gene_id {
                    if let Some(gn) = gene_names.get(g) {
                        t.gene_name = Some(gn.clone());
                    }
                }
            }
            if is_exon {
                t.exons.push(Segment { start: fstart, end: fend, phase: 255 });
            } else {
                t.cds.push(Segment { start: fstart, end: fend, phase });
            }
        }
    }

    // Finalize every transcript: sort exons/CDS, synthesize exons from CDS if missing, merge close exons (-Z)
    for t in &mut transcripts {
        t.exons.sort_unstable_by_key(|s| (s.start, s.end));
        t.cds.sort_unstable_by_key(|s| (s.start, s.end));
        if opts.merge_close_exons && t.exons.len() > 1 {
            let mut merged = Vec::with_capacity(t.exons.len());
            let mut cur = t.exons[0];
            for &nx in &t.exons[1..] {
                let intron = nx.start.saturating_sub(cur.end + 1);
                if intron < 4 {
                    cur.end = cur.end.max(nx.end);
                } else {
                    merged.push(cur);
                    cur = nx;
                }
            }
            merged.push(cur);
            t.exons = merged;
        }
        if t.exons.is_empty() && !t.cds.is_empty() {
            t.exons = t.cds.clone();
            for e in &mut t.exons {
                e.phase = 255;
            }
        }
        if !t.exons.is_empty() {
            t.start = t.exons[0].start;
            t.end = t.exons[t.exons.len() - 1].end;
        }
    }

    transcripts.retain(|t| !t.exons.is_empty());

    // Precompute alphabetical rank per seqid_idx so sort compares integers instead of strings.
    let mut seq_order: Vec<usize> = (0..seq_names.len()).collect();
    seq_order.sort_by(|&a, &b| seq_names[a].cmp(&seq_names[b]));
    let mut seq_rank = vec![0usize; seq_names.len()];
    for (rank, &idx) in seq_order.iter().enumerate() {
        seq_rank[idx] = rank;
    }

    transcripts.sort_unstable_by(|a, b| {
        seq_rank[a.seqid_idx]
            .cmp(&seq_rank[b.seqid_idx])
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.id.cmp(&b.id))
    });

    let std_seq_map: HashMap<String, usize> = seq_map.into_iter().collect();
    Ok(GffDataset {
        transcripts,
        seq_names,
        seq_map: std_seq_map,
        non_transcript_lines: non_tx_lines,
    })
}

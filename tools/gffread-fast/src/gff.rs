//! Fast SIMD-accelerated GFF3 / GTF2 parser producing exact transcript models.

use std::collections::HashMap;
use std::io;
use std::os::raw::c_int;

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

fn url_decode(bytes: &[u8]) -> String {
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

fn decode_val(raw: &[u8], decode_url: bool) -> String {
    if decode_url && raw.contains(&b'%') {
        url_decode(raw)
    } else {
        String::from_utf8_lossy(raw).into_owned()
    }
}

fn parse_u32_fast(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut v: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(v)
}

fn parse_phase(bytes: &[u8]) -> u8 {
    match bytes {
        b"0" => 0,
        b"1" => 1,
        b"2" => 2,
        _ => 255,
    }
}

fn parse_attrs(raw: &[u8], decode_url: bool) -> (Vec<(String, String)>, bool) {
    let mut attrs = Vec::new();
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
        // find key end ('=', ' ', or ';')
        let kstart = i;
        while i < n && raw[i] != b'=' && raw[i] != b' ' && raw[i] != b'\t' && raw[i] != b';' {
            i += 1;
        }
        let key = String::from_utf8_lossy(&raw[kstart..i]).into_owned();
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
            let val = decode_val(trim_ws(&raw[vstart..i]), decode_url);
            attrs.push((key, val));
            if i < n && raw[i] == b';' {
                i += 1;
            }
        } else {
            // GTF: key "value" or key value
            while i < n && (raw[i] == b' ' || raw[i] == b'\t') {
                i += 1;
            }
            let val = if i < n && raw[i] == b'"' {
                i += 1;
                let vstart = i;
                while i < n && raw[i] != b'"' {
                    i += 1;
                }
                let v = decode_val(&raw[vstart..i], decode_url);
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
                decode_val(&raw[vstart..i], decode_url)
            };
            attrs.push((key, val));
            if i < n && raw[i] == b';' {
                i += 1;
            }
        }
    }
    (attrs, is_gff3)
}

#[inline]
fn trim_ws(mut b: &[u8]) -> &[u8] {
    while let Some(&f) = b.first() {
        if f == b' ' || f == b'\t' || f == b'\r' { b = &b[1..]; } else { break; }
    }
    while let Some(&l) = b.last() {
        if l == b' ' || l == b'\t' || l == b'\r' { b = &b[..b.len() - 1]; } else { break; }
    }
    b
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
    b.windows(6).any(|w| w.eq_ignore_ascii_case(b"pseudo"))
}

pub fn parse_gff(data: &[u8], opts: &GffOptions) -> io::Result<GffDataset> {
    let mut seq_names: Vec<String> = Vec::new();
    let mut seq_map: HashMap<String, usize> = HashMap::new();
    let mut gene_names: HashMap<String, String> = HashMap::new();
    let mut tx_by_id: HashMap<String, usize> = HashMap::new();
    let mut transcripts: Vec<Transcript> = Vec::new();
    let mut non_tx_lines: Vec<String> = Vec::new();

    let mut pos = 0usize;
    let mut starts = [0usize; 10];
    let mut lens = [0usize; 10];

    let get_seq_idx = |name: &str, seq_names: &mut Vec<String>, seq_map: &mut HashMap<String, usize>| -> usize {
        if let Some(&id) = seq_map.get(name) {
            id
        } else {
            let id = seq_names.len();
            seq_map.insert(name.to_string(), id);
            seq_names.push(name.to_string());
            id
        }
    };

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

        let raw_seqid = &line[starts[0]..starts[0] + lens[0]];
        let seqid_s = String::from_utf8_lossy(raw_seqid).into_owned();
        let seqid = if let Some(ref cmap) = opts.chr_map {
            match cmap.get(&seqid_s) {
                Some(mapped) => mapped.clone(),
                None => continue,
            }
        } else {
            seqid_s
        };

        let raw_src = &line[starts[1]..starts[1] + lens[1]];
        let raw_ft = &line[starts[2]..starts[2] + lens[2]];
        let Some(fstart) = parse_u32_fast(&line[starts[3]..starts[3] + lens[3]]) else {
            continue;
        };
        let Some(fend) = parse_u32_fast(&line[starts[4]..starts[4] + lens[4]]) else {
            continue;
        };
        let (fstart, fend) = if fstart <= fend { (fstart, fend) } else { (fend, fstart) };
        let raw_score = &line[starts[5]..starts[5] + lens[5]];
        let raw_strand = &line[starts[6]..starts[6] + lens[6]];
        let strand = raw_strand.first().map(|&b| Strand::from_byte(b)).unwrap_or(Strand::Unstranded);
        let phase = parse_phase(&line[starts[7]..starts[7] + lens[7]]);
        let raw_attrs = &line[starts[8]..];
        let pseudo_line = is_pseudo_bytes(raw_ft) || is_pseudo_bytes(raw_attrs);

        let (attrs, is_gff3) = parse_attrs(raw_attrs, opts.decode_url);

        if is_gene_type(raw_ft) {
            let mut gid = None;
            let mut gname = None;
            for (k, v) in &attrs {
                match k.as_str() {
                    "ID" | "gene_id" => gid = Some(v.clone()),
                    "Name" | "gene_name" | "gene" => gname = Some(v.clone()),
                    _ => {}
                }
            }
            if let (Some(id), Some(name)) = (gid, gname) {
                gene_names.insert(id, name);
            }
            if opts.keep_non_transcript {
                non_tx_lines.push(String::from_utf8_lossy(line).into_owned());
            }
            continue;
        }

        let seqid_idx = get_seq_idx(&seqid, &mut seq_names, &mut seq_map);
        let src = opts
            .track_override
            .clone()
            .unwrap_or_else(|| String::from_utf8_lossy(raw_src).into_owned());

        if is_tx_parent_type(raw_ft) {
            let mut tid = None;
            let mut gid = None;
            let mut gname = None;
            let mut fpkm = 0.0f64;
            let mut cov = 0.0f64;
            let mut conf_lo = 0.0f64;
            let mut conf_hi = 0.0f64;
            let mut fmi = 0i64;
            for (k, v) in &attrs {
                match k.as_str() {
                    "ID" | "transcript_id" => tid = Some(v.clone()),
                    "Parent" | "geneID" | "gene_id" => {
                        if gid.is_none() {
                            gid = Some(v.split(',').next().unwrap_or(v).to_string());
                        }
                    }
                    "gene_name" | "Name" => {
                        if k == "gene_name" || gname.is_none() {
                            gname = Some(v.clone());
                        }
                    }
                    "FPKM" => fpkm = v.parse().unwrap_or(0.0),
                    "cov" => cov = v.parse().unwrap_or(0.0),
                    "conf_lo" => conf_lo = v.parse().unwrap_or(0.0),
                    "conf_hi" => conf_hi = v.parse().unwrap_or(0.0),
                    "FMI" => fmi = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
            let Some(tid) = tid else { continue };
            if gname.is_none() {
                if let Some(ref g) = gid {
                    if let Some(gn) = gene_names.get(g) {
                        gname = Some(gn.clone());
                    }
                }
            }
            if let Some(&idx) = tx_by_id.get(&tid) {
                if opts.warn_dups {
                    eprintln!("Warning: duplicate transcript ID '{tid}'");
                }
                let t = &mut transcripts[idx];
                t.start = t.start.min(fstart);
                t.end = t.end.max(fend);
                t.has_parent_tx_line = true;
            } else {
                let idx = transcripts.len();
                tx_by_id.insert(tid.clone(), idx);
                let mut kept_attrs = if opts.keep_full_attrs { attrs } else { Vec::new() };
                if let Some(ref sd) = opts.seq_desc {
                    if let Some((_, desc)) = sd.get(&seqid) {
                        kept_attrs.push(("descr".into(), desc.clone()));
                    }
                }
                transcripts.push(Transcript {
                    seqid,
                    seqid_idx,
                    source: src,
                    ftype: String::from_utf8_lossy(raw_ft).into_owned(),
                    start: fstart,
                    end: fend,
                    score: String::from_utf8_lossy(raw_score).into_owned(),
                    strand,
                    id: tid,
                    gene_id: gid,
                    gene_name: gname,
                    exons: Vec::new(),
                    cds: Vec::new(),
                    attrs: kept_attrs,
                    is_pseudo: pseudo_line,
                    fpkm,
                    cov,
                    conf_lo,
                    conf_hi,
                    fmi,
                    has_parent_tx_line: true,
                });
            }
            continue;
        }

        let is_exon = is_exon_type(raw_ft);
        let is_cds = is_cds_type(raw_ft);
        if is_exon || is_cds {
            let mut parents: Vec<String> = Vec::new();
            let mut gid = None;
            let mut gname = None;
            let mut fpkm = 0.0f64;
            let mut cov = 0.0f64;
            let mut conf_lo = 0.0f64;
            let mut conf_hi = 0.0f64;
            let mut fmi = 0i64;
            for (k, v) in &attrs {
                match k.as_str() {
                    "Parent" if is_gff3 => {
                        for p in v.split(',') {
                            let p = p.trim();
                            if !p.is_empty() {
                                parents.push(p.to_string());
                            }
                        }
                    }
                    "transcript_id" => parents.push(v.clone()),
                    "gene_id" | "geneID" => gid = Some(v.clone()),
                    "gene_name" => gname = Some(v.clone()),
                    "FPKM" => fpkm = v.parse().unwrap_or(0.0),
                    "cov" => cov = v.parse().unwrap_or(0.0),
                    "conf_lo" => conf_lo = v.parse().unwrap_or(0.0),
                    "conf_hi" => conf_hi = v.parse().unwrap_or(0.0),
                    "FMI" => fmi = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
            if parents.is_empty() {
                continue;
            }
            for pid in parents {
                let idx = if let Some(&i) = tx_by_id.get(&pid) {
                    i
                } else {
                    let gn = gname.clone().or_else(|| {
                        gid.as_ref().and_then(|g| gene_names.get(g).cloned())
                    });
                    let i = transcripts.len();
                    tx_by_id.insert(pid.clone(), i);
                    let kept_attrs = if opts.keep_full_attrs && !opts.first_exon_attrs_only {
                        attrs.clone()
                    } else if opts.keep_full_attrs && opts.first_exon_attrs_only {
                        attrs.clone()
                    } else {
                        Vec::new()
                    };
                    transcripts.push(Transcript {
                        seqid: seqid.clone(),
                        seqid_idx,
                        source: src.clone(),
                        ftype: "mRNA".into(),
                        start: fstart,
                        end: fend,
                        score: String::from_utf8_lossy(raw_score).into_owned(),
                        strand,
                        id: pid,
                        gene_id: gid.clone(),
                        gene_name: gn,
                        exons: Vec::new(),
                        cds: Vec::new(),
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
                t.start = t.start.min(fstart);
                t.end = t.end.max(fend);
                if t.gene_id.is_none() && gid.is_some() {
                    t.gene_id = gid.clone();
                }
                if t.gene_name.is_none() {
                    if let Some(ref gn) = gname {
                        t.gene_name = Some(gn.clone());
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
            continue;
        }

        if opts.keep_non_transcript {
            non_tx_lines.push(String::from_utf8_lossy(line).into_owned());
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

    // Drop completely empty transcripts (no exons and no CDS)
    transcripts.retain(|t| !t.exons.is_empty());

    // Deterministic genomic ordering matching Cufflinks v2.2.1 (alphabetical seqid, start, end, strand, id)
    transcripts.sort_by(|a, b| {
        a.seqid
            .cmp(&b.seqid)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(GffDataset {
        transcripts,
        seq_names,
        seq_map,
        non_transcript_lines: non_tx_lines,
    })
}

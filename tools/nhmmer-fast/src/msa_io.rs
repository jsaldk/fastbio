//! Multiple sequence alignment I/O:
//!   - Readers: Stockholm 1.0 (single/multi-MSA, interleaved & non-interleaved) & Aligned FASTA (AFA), plain or .gz
//!   - Writers: Stockholm 1.0, Pfam (non-interleaved Stockholm), AFA, A2M, PSI-BLAST

use crate::alphabet::{detect_alphabet_from_bytes, Alphabet};
use crate::gzip::GzipReader;
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};

#[derive(Clone, Debug)]
pub struct MsaSeq {
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub weight: f64,
    pub aseq: Vec<u8>,
    pub pp: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct Msa {
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub alen: usize,
    pub seqs: Vec<MsaSeq>,
    pub rf: Option<Vec<u8>>,
    pub cs: Option<Vec<u8>>,
    pub mm: Option<Vec<u8>>,
    pub pp_cons: Option<Vec<u8>>,
}

impl Msa {
    pub fn detect_alphabet(&self) -> Alphabet {
        detect_alphabet_from_bytes(self.seqs.iter().map(|s| s.aseq.as_slice()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsaFormat {
    Auto,
    Stockholm,
    Pfam,
    Afa,
    A2m,
    PsiBlast,
}

impl MsaFormat {
    pub fn parse_in(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "stockholm" | "sto" => Ok(MsaFormat::Stockholm),
            "pfam" => Ok(MsaFormat::Pfam),
            "afa" | "fasta" | "a2m" => Ok(MsaFormat::Afa),
            other => Err(format!("Unsupported MSA input format '{other}' (supported: stockholm, pfam, afa)")),
        }
    }
    pub fn parse_out(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "stockholm" | "sto" => Ok(MsaFormat::Stockholm),
            "pfam" => Ok(MsaFormat::Pfam),
            "afa" => Ok(MsaFormat::Afa),
            "a2m" => Ok(MsaFormat::A2m),
            "psiblast" => Ok(MsaFormat::PsiBlast),
            other => Err(format!("Unsupported output alignment format '{other}' (supported: Stockholm, Pfam, AFA, A2M, PSIBLAST)")),
        }
    }
}

fn open_maybe_gz(path: &str) -> Result<Box<dyn Read + Send>, String> {
    let mut raw: Box<dyn Read + Send> = if path == "-" {
        Box::new(io::stdin())
    } else {
        let f = std::fs::File::open(path).map_err(|e| format!("Failed to open {path}: {e}"))?;
        Box::new(f)
    };
    let mut magic = [0u8; 2];
    let mut got = 0usize;
    while got < 2 {
        match raw.read(&mut magic[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("{path}: read error: {e}")),
        }
    }
    let prefix = Cursor::new(magic[..got].to_vec());
    let chained = Read::chain(prefix, raw);
    let is_gz = (got == 2 && magic == [0x1f, 0x8b]) || path.ends_with(".gz");
    if is_gz {
        Ok(Box::new(GzipReader::new(chained)))
    } else {
        Ok(Box::new(chained))
    }
}

/// Peek the first non-empty line to distinguish HMM, Stockholm, or FASTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Hmm,
    Stockholm,
    Fasta,
    Unknown,
}

pub fn sniff_file_kind(path: &str) -> Result<FileKind, String> {
    let rdr = open_maybe_gz(path)?;
    let mut br = BufReader::new(rdr);
    let mut line = String::new();
    loop {
        line.clear();
        let n = br.read_line(&mut line).map_err(|e| format!("{path}: {e}"))?;
        if n == 0 {
            return Ok(FileKind::Unknown);
        }
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("HMMER3/") {
            return Ok(FileKind::Hmm);
        } else if t.starts_with("# STOCKHOLM") {
            return Ok(FileKind::Stockholm);
        } else if t.starts_with('>') {
            return Ok(FileKind::Fasta);
        } else {
            return Ok(FileKind::Unknown);
        }
    }
}

fn stem_name(path: &str) -> String {
    let p = std::path::Path::new(path);
    let base = p.file_name().and_then(|s| s.to_str()).unwrap_or("unnamed");
    let base = base.strip_suffix(".gz").unwrap_or(base);
    for ext in [".sto", ".stk", ".stockholm", ".afa", ".fa", ".fasta", ".fna", ".faa", ".aln"] {
        if let Some(s) = base.strip_suffix(ext) {
            if !s.is_empty() {
                return s.to_string();
            }
        }
    }
    base.to_string()
}

/// Read all MSAs from a Stockholm or Aligned FASTA file (plain or .gz).
pub fn read_msas(path: &str, format: MsaFormat) -> Result<Vec<Msa>, String> {
    let kind = match format {
        MsaFormat::Stockholm | MsaFormat::Pfam => FileKind::Stockholm,
        MsaFormat::Afa | MsaFormat::A2m => FileKind::Fasta,
        MsaFormat::Auto => sniff_file_kind(path)?,
        MsaFormat::PsiBlast => return Err("PSIBLAST input format is not supported".into()),
    };
    let rdr = open_maybe_gz(path)?;
    let br = BufReader::with_capacity(1 << 20, rdr);
    let def_name = stem_name(path);
    match kind {
        FileKind::Stockholm => read_stockholm(br, path, &def_name),
        FileKind::Fasta => read_afa(br, path, &def_name),
        _ => Err(format!("Unrecognized alignment file format in {path} (expected Stockholm 1.0 or aligned FASTA)")),
    }
}

fn read_stockholm<R: BufRead>(mut br: R, path: &str, def_name: &str) -> Result<Vec<Msa>, String> {
    let mut msas = Vec::new();
    let mut line = String::new();
    let mut lineno = 0usize;

    loop {
        // Find next "# STOCKHOLM" header
        let mut found_hdr = false;
        loop {
            line.clear();
            let n = br.read_line(&mut line).map_err(|e| format!("{path}: {e}"))?;
            if n == 0 { break; }
            lineno += 1;
            let t = line.trim();
            if t.is_empty() { continue; }
            if t.starts_with("# STOCKHOLM") {
                found_hdr = true;
                break;
            }
            return Err(format!("{path} line {lineno}: expected '# STOCKHOLM 1.0', found '{t}'"));
        }
        if !found_hdr {
            break;
        }

        let mut name: Option<String> = None;
        let mut acc: Option<String> = None;
        let mut desc: Option<String> = None;
        let mut seqs: Vec<MsaSeq> = Vec::new();
        let mut idx_map: HashMap<String, usize> = HashMap::new();
        let mut gs_de: HashMap<String, String> = HashMap::new();
        let mut gs_ac: HashMap<String, String> = HashMap::new();
        let mut gs_wt: HashMap<String, f64> = HashMap::new();
        let mut rf: Option<Vec<u8>> = None;
        let mut cs: Option<Vec<u8>> = None;
        let mut mm: Option<Vec<u8>> = None;
        let mut pp_cons: Option<Vec<u8>> = None;
        let mut closed = false;

        loop {
            line.clear();
            let n = br.read_line(&mut line).map_err(|e| format!("{path}: {e}"))?;
            if n == 0 { break; }
            lineno += 1;
            let raw = line.trim_end_matches(['\r', '\n']);
            let t = raw.trim();
            if t.is_empty() {
                continue;
            }
            if t == "//" {
                closed = true;
                break;
            }
            if let Some(rest) = raw.strip_prefix("#=GF ") {
                let mut it = rest.split_whitespace();
                let tag = it.next().unwrap_or("");
                let val_start = rest.find(tag).map(|p| p + tag.len()).unwrap_or(rest.len());
                let val = rest[val_start..].trim();
                match tag {
                    "ID" if !val.is_empty() => name = Some(val.split_whitespace().next().unwrap_or(val).to_string()),
                    "AC" if !val.is_empty() => acc = Some(val.split_whitespace().next().unwrap_or(val).to_string()),
                    "DE" if !val.is_empty() => desc = Some(val.to_string()),
                    _ => {}
                }
            } else if let Some(rest) = raw.strip_prefix("#=GS ") {
                let mut it = rest.split_whitespace();
                let sname = it.next().unwrap_or("");
                let tag = it.next().unwrap_or("");
                if !sname.is_empty() && !tag.is_empty() {
                    let after_tag = rest
                        .find(sname)
                        .and_then(|p1| rest[p1 + sname.len()..].find(tag).map(|p2| p1 + sname.len() + p2 + tag.len()))
                        .unwrap_or(rest.len());
                    let val = rest[after_tag..].trim();
                    match tag {
                        "DE" => { gs_de.insert(sname.to_string(), val.to_string()); }
                        "AC" => { gs_ac.insert(sname.to_string(), val.to_string()); }
                        "WT" => {
                            if let Ok(w) = val.parse::<f64>() {
                                gs_wt.insert(sname.to_string(), w);
                            }
                        }
                        _ => {}
                    }
                }
            } else if let Some(rest) = raw.strip_prefix("#=GC ") {
                let mut it = rest.split_whitespace();
                let tag = it.next().unwrap_or("");
                let val = it.next().unwrap_or("");
                match tag {
                    "RF" => rf.get_or_insert_with(Vec::new).extend_from_slice(val.as_bytes()),
                    "SS_cons" => cs.get_or_insert_with(Vec::new).extend_from_slice(val.as_bytes()),
                    "MM" => mm.get_or_insert_with(Vec::new).extend_from_slice(val.as_bytes()),
                    "PP_cons" => pp_cons.get_or_insert_with(Vec::new).extend_from_slice(val.as_bytes()),
                    _ => {}
                }
            } else if let Some(rest) = raw.strip_prefix("#=GR ") {
                let mut it = rest.split_whitespace();
                let sname = it.next().unwrap_or("");
                let tag = it.next().unwrap_or("");
                let val = it.next().unwrap_or("");
                if tag == "PP" {
                    if let Some(&idx) = idx_map.get(sname) {
                        seqs[idx].pp.get_or_insert_with(Vec::new).extend_from_slice(val.as_bytes());
                    }
                }
            } else if raw.starts_with('#') {
                continue;
            } else {
                let mut it = raw.split_whitespace();
                let sname = it.next().unwrap_or("");
                let aseq = it.next().unwrap_or("");
                if sname.is_empty() || aseq.is_empty() {
                    return Err(format!("{path} line {lineno}: malformed Stockholm sequence line"));
                }
                if let Some(&idx) = idx_map.get(sname) {
                    seqs[idx].aseq.extend_from_slice(aseq.as_bytes());
                } else {
                    let idx = seqs.len();
                    idx_map.insert(sname.to_string(), idx);
                    seqs.push(MsaSeq {
                        name: sname.to_string(),
                        acc: None,
                        desc: None,
                        weight: 1.0,
                        aseq: aseq.as_bytes().to_vec(),
                        pp: None,
                    });
                }
            }
        }

        if !closed {
            return Err(format!("{path}: missing '//' terminator after Stockholm MSA"));
        }
        if seqs.is_empty() {
            return Err(format!("{path}: empty Stockholm MSA"));
        }
        let alen = seqs[0].aseq.len();
        if alen == 0 {
            return Err(format!("{path}: zero-length alignment"));
        }
        for s in &mut seqs {
            if s.aseq.len() != alen {
                return Err(format!(
                    "{path}: sequence '{}' has length {}, expected {}",
                    s.name, s.aseq.len(), alen
                ));
            }
            if let Some(d) = gs_de.remove(&s.name) { s.desc = Some(d); }
            if let Some(a) = gs_ac.remove(&s.name) { s.acc = Some(a); }
            if let Some(w) = gs_wt.remove(&s.name) { s.weight = w; }
        }
        if let Some(ref v) = rf {
            if v.len() != alen {
                return Err(format!("{path}: #=GC RF length {} != alignment length {}", v.len(), alen));
            }
        }
        let msa_name = name.unwrap_or_else(|| {
            if msas.is_empty() { def_name.to_string() } else { format!("{def_name}_{}", msas.len() + 1) }
        });
        msas.push(Msa { name: msa_name, acc, desc, alen, seqs, rf, cs, mm, pp_cons });
    }

    if msas.is_empty() {
        return Err(format!("{path}: no Stockholm alignments found"));
    }
    Ok(msas)
}

fn read_afa<R: BufRead>(mut br: R, path: &str, def_name: &str) -> Result<Vec<Msa>, String> {
    let mut seqs: Vec<MsaSeq> = Vec::new();
    let mut line = String::new();
    let mut lineno = 0usize;
    let mut cur_idx: Option<usize> = None;

    loop {
        line.clear();
        let n = br.read_line(&mut line).map_err(|e| format!("{path}: {e}"))?;
        if n == 0 { break; }
        lineno += 1;
        let t = line.trim();
        if t.is_empty() { continue; }
        if let Some(hdr) = t.strip_prefix('>') {
            let mut it = hdr.trim().splitn(2, |c: char| c.is_ascii_whitespace());
            let name = it.next().unwrap_or("").to_string();
            let desc = it.next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            if name.is_empty() {
                return Err(format!("{path} line {lineno}: empty FASTA sequence name"));
            }
            cur_idx = Some(seqs.len());
            seqs.push(MsaSeq { name, acc: None, desc, weight: 1.0, aseq: Vec::new(), pp: None });
        } else {
            let idx = match cur_idx {
                Some(i) => i,
                None => return Err(format!("{path} line {lineno}: sequence data before '>' header")),
            };
            for &b in t.as_bytes() {
                if !b.is_ascii_whitespace() {
                    seqs[idx].aseq.push(b);
                }
            }
        }
    }

    if seqs.is_empty() {
        return Err(format!("{path}: no aligned FASTA sequences found"));
    }
    let alen = seqs[0].aseq.len();
    if alen == 0 {
        return Err(format!("{path}: zero-length alignment"));
    }
    for s in &seqs {
        if s.aseq.len() != alen {
            return Err(format!(
                "{path}: sequence '{}' has length {}, expected {} (input must be aligned)",
                s.name, s.aseq.len(), alen
            ));
        }
    }
    Ok(vec![Msa {
        name: def_name.to_string(),
        acc: None,
        desc: None,
        alen,
        seqs,
        rf: None,
        cs: None,
        mm: None,
        pp_cons: None,
    }])
}

/// Write an MSA in the requested format (Stockholm, Pfam, AFA, A2M, PSIBLAST).
pub fn write_msa<W: Write + ?Sized>(w: &mut W, msa: &Msa, fmt: MsaFormat, prog: Option<&str>) -> io::Result<()> {
    match fmt {
        MsaFormat::Stockholm | MsaFormat::Pfam | MsaFormat::Auto => write_stockholm(w, msa, prog),
        MsaFormat::Afa | MsaFormat::A2m => write_afa(w, msa),
        MsaFormat::PsiBlast => write_psiblast(w, msa),
    }
}

pub fn write_stockholm<W: Write + ?Sized>(w: &mut W, msa: &Msa, prog: Option<&str>) -> io::Result<()> {
    writeln!(w, "# STOCKHOLM 1.0")?;
    if !msa.name.is_empty() {
        writeln!(w, "#=GF ID {}", msa.name)?;
    }
    if let Some(a) = &msa.acc {
        writeln!(w, "#=GF AC {a}")?;
    }
    if let Some(d) = &msa.desc {
        writeln!(w, "#=GF DE {d}")?;
    }
    if let Some(p) = prog {
        writeln!(w, "#=GF AU {p} (HMMER 3.4)")?;
    }
    writeln!(w)?;

    let mut max_name = 8usize;
    for s in &msa.seqs {
        if s.name.len() > max_name {
            max_name = s.name.len();
        }
    }
    let mut wrote_gs = false;
    for s in &msa.seqs {
        if let Some(d) = &s.desc {
            if !d.is_empty() {
                writeln!(w, "#=GS {:<max_name$} DE {d}", s.name)?;
                wrote_gs = true;
            }
        }
    }
    if wrote_gs {
        writeln!(w)?;
    }

    let col_w = (max_name + 8).max(12);
    for s in &msa.seqs {
        writeln!(w, "{:<col_w$} {}", s.name, std::str::from_utf8(&s.aseq).unwrap_or(""))?;
        if let Some(pp) = &s.pp {
            let tag = format!("#=GR {} PP", s.name);
            writeln!(w, "{:<col_w$} {}", tag, std::str::from_utf8(pp).unwrap_or(""))?;
        }
    }
    if let Some(pc) = &msa.pp_cons {
        writeln!(w, "{:<col_w$} {}", "#=GC PP_cons", std::str::from_utf8(pc).unwrap_or(""))?;
    }
    if let Some(rf) = &msa.rf {
        writeln!(w, "{:<col_w$} {}", "#=GC RF", std::str::from_utf8(rf).unwrap_or(""))?;
    }
    writeln!(w, "//")?;
    Ok(())
}

pub fn write_afa<W: Write + ?Sized>(w: &mut W, msa: &Msa) -> io::Result<()> {
    for s in &msa.seqs {
        match &s.desc {
            Some(d) if !d.is_empty() => writeln!(w, ">{} {}", s.name, d)?,
            _ => writeln!(w, ">{}", s.name)?,
        }
        for chunk in s.aseq.chunks(60) {
            w.write_all(chunk)?;
            writeln!(w)?;
        }
    }
    Ok(())
}

pub fn write_psiblast<W: Write + ?Sized>(w: &mut W, msa: &Msa) -> io::Result<()> {
    let mut max_name = 10usize;
    for s in &msa.seqs {
        if s.name.len() > max_name { max_name = s.name.len(); }
    }
    for s in &msa.seqs {
        writeln!(w, "{:<max_name$} {}", s.name, std::str::from_utf8(&s.aseq).unwrap_or(""))?;
    }
    Ok(())
}

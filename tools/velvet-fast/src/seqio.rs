//! Streaming FASTA / FASTQ / .gz read loader using SIMD DNA encoding.

use crate::gzip;
use crate::simd;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::os::raw::c_int;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFormat {
    Auto,
    Fasta,
    Fastq,
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadCategory {
    Short,
    ShortPaired,
    Short2,
    ShortPaired2,
    Long,
    LongPaired,
    Reference,
}

impl ReadCategory {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Short => 0,
            Self::ShortPaired => 1,
            Self::Short2 => 2,
            Self::ShortPaired2 => 3,
            Self::Long => 4,
            Self::LongPaired => 5,
            Self::Reference => 6,
        }
    }

    pub fn is_paired(self) -> bool {
        matches!(self, Self::ShortPaired | Self::ShortPaired2 | Self::LongPaired)
    }

    pub fn is_short_paired1(self) -> bool {
        matches!(self, Self::ShortPaired)
    }

    pub fn is_short_paired2(self) -> bool {
        matches!(self, Self::ShortPaired2)
    }
}

#[derive(Debug, Clone)]
pub struct InputSpec {
    pub format: FileFormat,
    pub category: ReadCategory,
    pub separate: bool,
    pub paths: Vec<String>,
}

/// Flat encoded read collection: `codes[offsets[i]..offsets[i+1]]` holds base codes 0..3 or 4.
#[derive(Debug, Default)]
pub struct ReadSet {
    pub codes: Vec<u8>,
    pub offsets: Vec<u64>,
    pub categories: Vec<u8>,
    /// True if read `i` is mate 2 of a pair (mate 1 is `i-1`).
    pub is_mate2: Vec<bool>,
    pub valid_bases: u64,
}

impl ReadSet {
    pub fn new() -> Self {
        Self {
            codes: Vec::new(),
            offsets: vec![0],
            categories: Vec::new(),
            is_mate2: Vec::new(),
            valid_bases: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.categories.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.categories.is_empty()
    }

    #[inline]
    pub fn read_codes(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.codes[s..e]
    }

    #[inline]
    fn push_encoded_ascii(&mut self, ascii: &[u8], cat: u8, mate2: bool, simd_mode: c_int) {
        let start = self.codes.len();
        self.codes.resize(start + ascii.len(), 4);
        let valid = simd::encode_dna(ascii, &mut self.codes[start..start + ascii.len()], simd_mode);
        self.valid_bases += valid as u64;
        self.offsets.push(self.codes.len() as u64);
        self.categories.push(cat);
        self.is_mate2.push(mate2);
    }
}

fn is_plain_file(path: &str) -> Result<bool, String> {
    if path == "-" {
        return Ok(false);
    }
    // Stat before opening so FIFOs and process substitutions (<(gzip -dc ...)) are never opened twice.
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot open '{path}': {e}"))?;
    if !meta.is_file() {
        return Ok(false);
    }
    let mut f = File::open(path).map_err(|e| format!("cannot open '{path}': {e}"))?;
    let mut magic = [0u8; 2];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("failed reading '{path}': {e}"))?;
    let is_gz = n == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
    if !is_gz && path.ends_with(".gz") {
        return Err(format!("file '{path}' ends with .gz but is not valid gzip"));
    }
    Ok(!is_gz)
}

#[inline]
fn trim_eol(buf: &mut Vec<u8>) {
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
}

struct StreamReader {
    br: BufReader<File>,
    fmt: FileFormat,
    line: Vec<u8>,
    pending_header: Option<Vec<u8>>,
}

impl StreamReader {
    fn open(path: &str, hint: FileFormat) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("cannot open '{path}': {e}"))?;
        let mut br = BufReader::with_capacity(1 << 18, f);
        let mut line = Vec::with_capacity(512);
        let mut first_line: Option<Vec<u8>> = None;
        loop {
            line.clear();
            let n = br
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("failed reading '{path}': {e}"))?;
            if n == 0 {
                break;
            }
            trim_eol(&mut line);
            if !line.is_empty() {
                first_line = Some(std::mem::take(&mut line));
                break;
            }
        }
        let fmt = if hint != FileFormat::Auto {
            hint
        } else if let Some(ref fl) = first_line {
            match fl[0] {
                b'@' => FileFormat::Fastq,
                b'>' => FileFormat::Fasta,
                _ => FileFormat::Raw,
            }
        } else {
            FileFormat::Fasta
        };
        Ok(Self {
            br,
            fmt,
            line: Vec::with_capacity(512),
            pending_header: first_line,
        })
    }

    fn next_seq(&mut self, out: &mut Vec<u8>) -> Result<bool, String> {
        out.clear();
        match self.fmt {
            FileFormat::Fastq => {
                let hdr = if let Some(h) = self.pending_header.take() {
                    h
                } else {
                    loop {
                        self.line.clear();
                        let n = self
                            .br
                            .read_until(b'\n', &mut self.line)
                            .map_err(|e| format!("read error: {e}"))?;
                        if n == 0 {
                            return Ok(false);
                        }
                        trim_eol(&mut self.line);
                        if !self.line.is_empty() {
                            break std::mem::take(&mut self.line);
                        }
                    }
                };
                if hdr[0] != b'@' {
                    return Err("malformed FASTQ: expected '@' header line".into());
                }
                if self
                    .br
                    .read_until(b'\n', out)
                    .map_err(|e| format!("read error: {e}"))?
                    == 0
                {
                    return Err("malformed FASTQ: truncated sequence line".into());
                }
                trim_eol(out);
                self.line.clear();
                if self
                    .br
                    .read_until(b'\n', &mut self.line)
                    .map_err(|e| format!("read error: {e}"))?
                    == 0
                {
                    return Err("malformed FASTQ: truncated '+' line".into());
                }
                self.line.clear();
                if self
                    .br
                    .read_until(b'\n', &mut self.line)
                    .map_err(|e| format!("read error: {e}"))?
                    == 0
                {
                    return Err("malformed FASTQ: truncated quality line".into());
                }
                Ok(true)
            }
            FileFormat::Fasta => {
                if let Some(h) = self.pending_header.take() {
                    if h[0] != b'>' {
                        out.extend_from_slice(&h);
                    }
                } else {
                    // Already consumed next '>' into pending_header unless EOF.
                    return Ok(false);
                }
                loop {
                    self.line.clear();
                    let n = self
                        .br
                        .read_until(b'\n', &mut self.line)
                        .map_err(|e| format!("read error: {e}"))?;
                    if n == 0 {
                        break;
                    }
                    trim_eol(&mut self.line);
                    if self.line.is_empty() {
                        continue;
                    }
                    if self.line[0] == b'>' {
                        self.pending_header = Some(std::mem::take(&mut self.line));
                        break;
                    }
                    out.extend_from_slice(&self.line);
                }
                Ok(true)
            }
            FileFormat::Raw => {
                if let Some(h) = self.pending_header.take() {
                    out.extend_from_slice(&h);
                    return Ok(true);
                }
                loop {
                    self.line.clear();
                    let n = self
                        .br
                        .read_until(b'\n', &mut self.line)
                        .map_err(|e| format!("read error: {e}"))?;
                    if n == 0 {
                        return Ok(false);
                    }
                    trim_eol(&mut self.line);
                    if !self.line.is_empty() {
                        out.extend_from_slice(&self.line);
                        return Ok(true);
                    }
                }
            }
            FileFormat::Auto => unreachable!(),
        }
    }
}

fn read_all_bytes(path: &str) -> Result<Vec<u8>, String> {
    let raw = if path == "-" {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed reading stdin: {e}"))?;
        buf
    } else {
        let mut f = File::open(path).map_err(|e| format!("cannot open '{path}': {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("failed reading '{path}': {e}"))?;
        buf
    };
    if gzip::is_gzip(&raw) || path.ends_with(".gz") {
        if gzip::is_gzip(&raw) {
            gzip::decompress_gzip(&raw).map_err(|e| format!("gzip error in '{path}': {e}"))
        } else {
            Err(format!("file '{path}' ends with .gz but is not valid gzip"))
        }
    } else {
        Ok(raw)
    }
}

fn detect_format(data: &[u8], hint: FileFormat) -> FileFormat {
    if hint != FileFormat::Auto {
        return hint;
    }
    for &b in data {
        if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
            continue;
        }
        return match b {
            b'@' => FileFormat::Fastq,
            b'>' => FileFormat::Fasta,
            _ => FileFormat::Raw,
        };
    }
    FileFormat::Fasta
}

fn parse_into_slices<'a>(data: &'a [u8], fmt: FileFormat) -> Result<Vec<Vec<u8>>, String> {
    let mut seqs = Vec::new();
    match detect_format(data, fmt) {
        FileFormat::Fastq => {
            let mut lines = data.split(|&b| b == b'\n');
            while let Some(hdr) = lines.next() {
                let hdr = strip_cr(hdr);
                if hdr.is_empty() {
                    continue;
                }
                if hdr[0] != b'@' {
                    return Err("malformed FASTQ: expected '@' header line".into());
                }
                let seq = strip_cr(
                    lines
                        .next()
                        .ok_or_else(|| "malformed FASTQ: truncated sequence line".to_string())?,
                );
                let _plus = lines
                    .next()
                    .ok_or_else(|| "malformed FASTQ: truncated '+' line".to_string())?;
                let _qual = lines
                    .next()
                    .ok_or_else(|| "malformed FASTQ: truncated quality line".to_string())?;
                seqs.push(seq.to_vec());
            }
        }
        FileFormat::Fasta => {
            let mut cur = Vec::new();
            let mut in_rec = false;
            for line in data.split(|&b| b == b'\n') {
                let line = strip_cr(line);
                if line.is_empty() {
                    continue;
                }
                if line[0] == b'>' {
                    if in_rec {
                        seqs.push(std::mem::take(&mut cur));
                    }
                    in_rec = true;
                } else {
                    cur.extend_from_slice(line);
                }
            }
            if in_rec {
                seqs.push(cur);
            }
        }
        FileFormat::Raw => {
            for line in data.split(|&b| b == b'\n') {
                let line = strip_cr(line);
                if !line.is_empty() {
                    seqs.push(line.to_vec());
                }
            }
        }
        FileFormat::Auto => unreachable!(),
    }
    Ok(seqs)
}

#[inline]
fn strip_cr(s: &[u8]) -> &[u8] {
    if let Some(&b'\r') = s.last() {
        &s[..s.len() - 1]
    } else {
        s
    }
}

pub fn load_inputs(specs: &[InputSpec], simd_mode: c_int) -> Result<ReadSet, String> {
    let mut rs = ReadSet::new();
    for spec in specs {
        if spec.paths.is_empty() {
            return Err("input specification has no filenames".into());
        }
        let cat = spec.category.as_u8();
        if spec.category.is_paired() && spec.separate {
            if spec.paths.len() % 2 != 0 {
                return Err("-separate paired input requires an even number of files".into());
            }
            for pair in spec.paths.chunks_exact(2) {
                if is_plain_file(&pair[0])? && is_plain_file(&pair[1])? {
                    let est_bytes = std::fs::metadata(&pair[0])
                        .map(|m| m.len() as usize)
                        .unwrap_or(0)
                        + std::fs::metadata(&pair[1])
                            .map(|m| m.len() as usize)
                            .unwrap_or(0);
                    rs.codes.reserve(est_bytes / 2);
                    let mut sr1 = StreamReader::open(&pair[0], spec.format)?;
                    let mut sr2 = StreamReader::open(&pair[1], spec.format)?;
                    let mut s1 = Vec::with_capacity(256);
                    let mut s2 = Vec::with_capacity(256);
                    let mut n1 = 0usize;
                    let mut n2 = 0usize;
                    loop {
                        let has1 = sr1.next_seq(&mut s1)?;
                        let has2 = sr2.next_seq(&mut s2)?;
                        match (has1, has2) {
                            (true, true) => {
                                n1 += 1;
                                n2 += 1;
                                rs.push_encoded_ascii(&s1, cat, false, simd_mode);
                                rs.push_encoded_ascii(&s2, cat, true, simd_mode);
                            }
                            (false, false) => break,
                            (true, false) => {
                                n1 += 1;
                                return Err(format!(
                                    "paired file read count mismatch: '{}' has at least {}, '{}' has {}",
                                    pair[0], n1, pair[1], n2
                                ));
                            }
                            (false, true) => {
                                n2 += 1;
                                return Err(format!(
                                    "paired file read count mismatch: '{}' has {}, '{}' has at least {}",
                                    pair[0], n1, pair[1], n2
                                ));
                            }
                        }
                    }
                } else {
                    let b1 = read_all_bytes(&pair[0])?;
                    let b2 = read_all_bytes(&pair[1])?;
                    let s1 = parse_into_slices(&b1, spec.format)?;
                    let s2 = parse_into_slices(&b2, spec.format)?;
                    drop(b1);
                    drop(b2);
                    if s1.len() != s2.len() {
                        return Err(format!(
                            "paired file read count mismatch: '{}' has {}, '{}' has {}",
                            pair[0],
                            s1.len(),
                            pair[1],
                            s2.len()
                        ));
                    }
                    let est: usize = s1.iter().chain(s2.iter()).map(|v| v.len()).sum();
                    rs.codes.reserve(est);
                    rs.offsets.reserve(s1.len() * 2);
                    rs.categories.reserve(s1.len() * 2);
                    rs.is_mate2.reserve(s1.len() * 2);
                    for (r1, r2) in s1.iter().zip(s2.iter()) {
                        rs.push_encoded_ascii(r1, cat, false, simd_mode);
                        rs.push_encoded_ascii(r2, cat, true, simd_mode);
                    }
                }
            }
        } else {
            for p in &spec.paths {
                if is_plain_file(p)? {
                    let est_bytes = std::fs::metadata(p).map(|m| m.len() as usize).unwrap_or(0);
                    rs.codes.reserve(est_bytes / 2);
                    let mut sr = StreamReader::open(p, spec.format)?;
                    let mut seq = Vec::with_capacity(256);
                    let mut i = 0usize;
                    while sr.next_seq(&mut seq)? {
                        let mate2 = spec.category.is_paired() && (i & 1) == 1;
                        rs.push_encoded_ascii(&seq, cat, mate2, simd_mode);
                        i += 1;
                    }
                } else {
                    let b = read_all_bytes(p)?;
                    let seqs = parse_into_slices(&b, spec.format)?;
                    drop(b);
                    let est: usize = seqs.iter().map(|v| v.len()).sum();
                    rs.codes.reserve(est);
                    rs.offsets.reserve(seqs.len());
                    rs.categories.reserve(seqs.len());
                    rs.is_mate2.reserve(seqs.len());
                    for (i, s) in seqs.iter().enumerate() {
                        let mate2 = spec.category.is_paired() && (i & 1) == 1;
                        rs.push_encoded_ascii(s, cat, mate2, simd_mode);
                    }
                }
            }
        }
    }
    Ok(rs)
}

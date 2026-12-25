//! Fast FASTA/FASTQ/raw/cmdline/paired-end sequence I/O with transparent .gz support.

use crate::cli::{InputFormat, QualEncoding};
use crate::gzip::AutoReader;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};

#[derive(Clone, Debug)]
pub struct ReadRecord {
    pub id: u64,
    pub name: Vec<u8>,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>, // Always normalized to ASCII Phred+33 for output
    pub phred: Vec<u8>, // Raw integer Phred quality (0..=93)
}

#[derive(Clone, Debug)]
pub struct ReadPair {
    pub id: u64,
    pub m1: ReadRecord,
    pub m2: Option<ReadRecord>,
}

fn open_auto(path: &str) -> io::Result<BufReader<Box<dyn Read>>> {
    let reader: Box<dyn Read> = if path == "-" {
        Box::new(io::stdin())
    } else {
        Box::new(File::open(path)?)
    };
    let auto = AutoReader::new(reader)?;
    Ok(BufReader::with_capacity(256 * 1024, Box::new(auto)))
}

#[inline]
fn decode_quals(raw: &[u8], enc: QualEncoding, seq_len: usize) -> (Vec<u8>, Vec<u8>) {
    let mut phred = Vec::with_capacity(seq_len);
    let mut ascii33 = Vec::with_capacity(seq_len);
    match enc {
        QualEncoding::Phred33 => {
            for &b in raw.iter().take(seq_len) {
                let q = b.saturating_sub(33);
                phred.push(q);
                ascii33.push(b.max(33));
            }
        }
        QualEncoding::Phred64 => {
            for &b in raw.iter().take(seq_len) {
                let q = b.saturating_sub(64);
                phred.push(q);
                ascii33.push(q.saturating_add(33).min(126));
            }
        }
        QualEncoding::Solexa => {
            for &b in raw.iter().take(seq_len) {
                let sq = (b as i32) - 64;
                let pq = (10.0 * (1.0 + 10f64.powf(sq as f64 / 10.0)).log10()).round();
                let q = pq.clamp(0.0, 93.0) as u8;
                phred.push(q);
                ascii33.push(q + 33);
            }
        }
        QualEncoding::Integer => {
            if let Ok(s) = std::str::from_utf8(raw) {
                for tok in s.split_whitespace().take(seq_len) {
                    let q = tok.parse::<i32>().unwrap_or(40).clamp(0, 93) as u8;
                    phred.push(q);
                    ascii33.push(q + 33);
                }
            }
        }
    }
    while phred.len() < seq_len {
        phred.push(40);
        ascii33.push(b'I');
    }
    (ascii33, phred)
}

#[inline]
fn trim_read(rec: &mut ReadRecord, trim5: usize, trim3: usize) {
    if trim5 == 0 && trim3 == 0 {
        return;
    }
    let len = rec.seq.len();
    if trim5 + trim3 >= len {
        rec.seq.clear();
        rec.qual.clear();
        rec.phred.clear();
        return;
    }
    let end = len - trim3;
    if trim5 > 0 {
        rec.seq.drain(0..trim5);
        rec.qual.drain(0..trim5);
        rec.phred.drain(0..trim5);
        let new_len = end - trim5;
        rec.seq.truncate(new_len);
        rec.qual.truncate(new_len);
        rec.phred.truncate(new_len);
    } else {
        rec.seq.truncate(end);
        rec.qual.truncate(end);
        rec.phred.truncate(end);
    }
}

pub struct SingleStream {
    sources: Vec<String>,
    src_idx: usize,
    fmt: InputFormat,
    qual_enc: QualEncoding,
    trim5: usize,
    trim3: usize,
    reader: Option<BufReader<Box<dyn Read>>>,
    line_buf: Vec<u8>,
    pending_header: Option<Vec<u8>>,
    next_id: u64,
}

impl SingleStream {
    pub fn new(
        sources: Vec<String>,
        fmt: InputFormat,
        qual_enc: QualEncoding,
        trim5: usize,
        trim3: usize,
    ) -> io::Result<Self> {
        let mut s = Self {
            sources,
            src_idx: 0,
            fmt,
            qual_enc,
            trim5,
            trim3,
            reader: None,
            line_buf: Vec::with_capacity(512),
            pending_header: None,
            next_id: 0,
        };
        if s.fmt != InputFormat::Cmdline && !s.sources.is_empty() {
            s.reader = Some(open_auto(&s.sources[0])?);
        }
        Ok(s)
    }

    fn advance_file(&mut self) -> io::Result<bool> {
        self.src_idx += 1;
        if self.src_idx >= self.sources.len() {
            self.reader = None;
            return Ok(false);
        }
        self.reader = Some(open_auto(&self.sources[self.src_idx])?);
        self.pending_header = None;
        Ok(true)
    }

    fn read_trimmed_line(&mut self) -> io::Result<Option<Vec<u8>>> {
        loop {
            let Some(r) = self.reader.as_mut() else {
                return Ok(None);
            };
            self.line_buf.clear();
            let n = r.read_until(b'\n', &mut self.line_buf)?;
            if n == 0 {
                if !self.advance_file()? {
                    return Ok(None);
                }
                continue;
            }
            while matches!(self.line_buf.last(), Some(b'\n' | b'\r')) {
                self.line_buf.pop();
            }
            return Ok(Some(self.line_buf.clone()));
        }
    }

    pub fn next_record(&mut self) -> io::Result<Option<ReadRecord>> {
        if self.fmt == InputFormat::Cmdline {
            if self.src_idx >= self.sources.len() {
                return Ok(None);
            }
            let seq = self.sources[self.src_idx].as_bytes().to_vec();
            let id = self.next_id;
            self.next_id += 1;
            self.src_idx += 1;
            let name = id.to_string().into_bytes();
            let qual = vec![b'I'; seq.len()];
            let phred = vec![40u8; seq.len()];
            let mut rec = ReadRecord {
                id,
                name,
                seq,
                qual,
                phred,
            };
            trim_read(&mut rec, self.trim5, self.trim3);
            return Ok(Some(rec));
        }

        match self.fmt {
            InputFormat::Fastq => {
                let header = loop {
                    match self.read_trimmed_line()? {
                        None => return Ok(None),
                        Some(l) if l.is_empty() => continue,
                        Some(l) => break l,
                    }
                };
                if header[0] != b'@' {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("expected '@' in FASTQ header, got {:?}", String::from_utf8_lossy(&header)),
                    ));
                }
                let seq = self.read_trimmed_line()?.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "truncated FASTQ sequence")
                })?;
                let _plus = self.read_trimmed_line()?.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "truncated FASTQ '+' line")
                })?;
                let raw_qual = self.read_trimmed_line()?.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::UnexpectedEof, "truncated FASTQ quality line")
                })?;
                let id = self.next_id;
                self.next_id += 1;
                let (qual, phred) = decode_quals(&raw_qual, self.qual_enc, seq.len());
                let mut rec = ReadRecord {
                    id,
                    name: header[1..].to_vec(),
                    seq,
                    qual,
                    phred,
                };
                trim_read(&mut rec, self.trim5, self.trim3);
                Ok(Some(rec))
            }
            InputFormat::Fasta => {
                let header = if let Some(h) = self.pending_header.take() {
                    h
                } else {
                    loop {
                        match self.read_trimmed_line()? {
                            None => return Ok(None),
                            Some(l) if l.is_empty() => continue,
                            Some(l) => break l,
                        }
                    }
                };
                if header[0] != b'>' {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "expected '>' in FASTA header",
                    ));
                }
                let mut seq = Vec::new();
                while let Some(line) = self.read_trimmed_line()? {
                    if line.is_empty() {
                        continue;
                    }
                    if line[0] == b'>' {
                        self.pending_header = Some(line);
                        break;
                    }
                    seq.extend_from_slice(&line);
                }
                let id = self.next_id;
                self.next_id += 1;
                let qual = vec![b'I'; seq.len()];
                let phred = vec![40u8; seq.len()];
                let mut rec = ReadRecord {
                    id,
                    name: header[1..].to_vec(),
                    seq,
                    qual,
                    phred,
                };
                trim_read(&mut rec, self.trim5, self.trim3);
                Ok(Some(rec))
            }
            InputFormat::Raw => {
                let seq = loop {
                    match self.read_trimmed_line()? {
                        None => return Ok(None),
                        Some(l) if l.is_empty() => continue,
                        Some(l) => break l,
                    }
                };
                let id = self.next_id;
                self.next_id += 1;
                let qual = vec![b'I'; seq.len()];
                let phred = vec![40u8; seq.len()];
                let mut rec = ReadRecord {
                    id,
                    name: id.to_string().into_bytes(),
                    seq,
                    qual,
                    phred,
                };
                trim_read(&mut rec, self.trim5, self.trim3);
                Ok(Some(rec))
            }
            InputFormat::Cmdline => unreachable!(),
        }
    }
}

/// Fast zero-allocation single-end FASTQ chunk reader (for Phred33/64 uncompressed/gz streams).
/// Reads raw bytes into a contiguous buffer and indexes 4-line FASTQ records without per-read Vec allocations.
pub struct FlatFastqChunk {
    pub raw: Vec<u8>,
    /// (name_start, name_end, seq_start, seq_end, qual_start, qual_end)
    pub spans: Vec<(u32, u32, u32, u32, u32, u32)>,
    pub first_id: u64,
}

impl Default for FlatFastqChunk {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatFastqChunk {
    pub fn new() -> Self {
        Self {
            raw: Vec::with_capacity(16 * 1024 * 1024),
            spans: Vec::with_capacity(131_072),
            first_id: 0,
        }
    }
}

pub struct FastFastqReader {
    sources: Vec<String>,
    src_idx: usize,
    reader: Option<BufReader<Box<dyn Read>>>,
    carry: Vec<u8>,
    next_id: u64,
}

#[inline]
fn find_nl(buf: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let len = buf.len();
    const NL_MASK: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    while i + 8 <= len {
        let mut w_bytes = [0u8; 8];
        w_bytes.copy_from_slice(&buf[i..i + 8]);
        let w = u64::from_le_bytes(w_bytes) ^ NL_MASK;
        let has_zero = w.wrapping_sub(LO) & !w & HI;
        if has_zero != 0 {
            return Some(i + (has_zero.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < len {
        if buf[i] == b'\n' {
            return Some(i);
        }
        i += 1;
    }
    None
}

impl FastFastqReader {
    pub fn open(sources: Vec<String>) -> io::Result<Self> {
        let reader = if !sources.is_empty() {
            Some(open_auto(&sources[0])?)
        } else {
            None
        };
        Ok(Self {
            sources,
            src_idx: 0,
            reader,
            carry: Vec::with_capacity(65536),
            next_id: 0,
        })
    }

    /// Read up to `max_reads` (or ~12 MB raw bytes) of 4-line FASTQ records into `chunk` with zero per-read heap allocations.
    pub fn read_chunk(&mut self, max_reads: usize, chunk: &mut FlatFastqChunk) -> io::Result<usize> {
        chunk.raw.clear();
        chunk.spans.clear();
        chunk.first_id = self.next_id;
        if max_reads == 0 {
            return Ok(0);
        }
        let target_bytes: usize = 12 * 1024 * 1024;
        loop {
            if !self.carry.is_empty() {
                chunk.raw.extend_from_slice(&self.carry);
                self.carry.clear();
            }
            if let Some(r) = self.reader.as_mut() {
                let old_len = chunk.raw.len();
                let want = target_bytes.saturating_sub(old_len).max(65536);
                chunk.raw.resize(old_len + want, 0);
                let mut filled = 0usize;
                while filled < want {
                    match r.read(&mut chunk.raw[old_len + filled..old_len + want]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                chunk.raw.truncate(old_len + filled);
                if filled == 0 {
                    self.src_idx += 1;
                    if self.src_idx < self.sources.len() {
                        self.reader = Some(open_auto(&self.sources[self.src_idx])?);
                        if chunk.raw.is_empty() {
                            continue;
                        }
                    } else {
                        self.reader = None;
                    }
                }
            }

            if chunk.raw.is_empty() {
                return Ok(0);
            }

            // Parse complete 4-line FASTQ records from chunk.raw
            let buf = &chunk.raw;
            let blen = buf.len();
            let mut pos = 0usize;
            let at_eof = self.reader.is_none();

            while pos < blen && chunk.spans.len() < max_reads {
                // Skip leading blank lines
                while pos < blen && (buf[pos] == b'\n' || buf[pos] == b'\r') {
                    pos += 1;
                }
                if pos >= blen {
                    break;
                }
                let rec_start = pos;
                // Find 4 lines
                let l1_nl = match find_nl(buf, pos) {
                    Some(d) => d,
                    None => {
                        pos = rec_start;
                        break;
                    }
                };
                let l2_s = l1_nl + 1;
                let l2_nl = match find_nl(buf, l2_s) {
                    Some(d) => d,
                    None => {
                        pos = rec_start;
                        break;
                    }
                };
                let l3_s = l2_nl + 1;
                let l3_nl = match find_nl(buf, l3_s) {
                    Some(d) => d,
                    None => {
                        pos = rec_start;
                        break;
                    }
                };
                let l4_s = l3_nl + 1;
                let l4_nl = match find_nl(buf, l4_s) {
                    Some(d) => d,
                    None => {
                        if at_eof {
                            blen
                        } else {
                            pos = rec_start;
                            break;
                        }
                    }
                };

                if buf[rec_start] != b'@' {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "expected '@' at start of FASTQ record",
                    ));
                }
                let strip_cr = |e: usize| if e > 0 && buf[e - 1] == b'\r' { e - 1 } else { e };
                let n_s = rec_start + 1;
                let n_e = strip_cr(l1_nl);
                let s_s = l2_s;
                let s_e = strip_cr(l2_nl);
                let q_s = l4_s;
                let q_e = strip_cr(l4_nl);
                chunk.spans.push((
                    n_s as u32,
                    n_e as u32,
                    s_s as u32,
                    s_e as u32,
                    q_s as u32,
                    q_e as u32,
                ));
                pos = if l4_nl < blen { l4_nl + 1 } else { blen };
            }

            if pos < blen {
                self.carry.extend_from_slice(&chunk.raw[pos..]);
            }
            if !chunk.spans.is_empty() || self.reader.is_none() {
                self.next_id += chunk.spans.len() as u64;
                return Ok(chunk.spans.len());
            }
        }
    }
}

pub enum ReadStream {
    Single(SingleStream),
    Paired(SingleStream, SingleStream),
    Tab12 {
        sources: Vec<String>,
        src_idx: usize,
        qual_enc: QualEncoding,
        trim5: usize,
        trim3: usize,
        reader: Option<BufReader<Box<dyn Read>>>,
        line_buf: Vec<u8>,
        next_id: u64,
    },
}

impl ReadStream {
    pub fn open_single(
        sources: Vec<String>,
        fmt: InputFormat,
        qual_enc: QualEncoding,
        trim5: usize,
        trim3: usize,
    ) -> io::Result<Self> {
        Ok(Self::Single(SingleStream::new(
            sources, fmt, qual_enc, trim5, trim3,
        )?))
    }

    pub fn open_paired(
        m1: Vec<String>,
        m2: Vec<String>,
        fmt: InputFormat,
        qual_enc: QualEncoding,
        trim5: usize,
        trim3: usize,
    ) -> io::Result<Self> {
        Ok(Self::Paired(
            SingleStream::new(m1, fmt, qual_enc, trim5, trim3)?,
            SingleStream::new(m2, fmt, qual_enc, trim5, trim3)?,
        ))
    }

    pub fn open_tab12(
        sources: Vec<String>,
        qual_enc: QualEncoding,
        trim5: usize,
        trim3: usize,
    ) -> io::Result<Self> {
        let reader = if !sources.is_empty() {
            Some(open_auto(&sources[0])?)
        } else {
            None
        };
        Ok(Self::Tab12 {
            sources,
            src_idx: 0,
            qual_enc,
            trim5,
            trim3,
            reader,
            line_buf: Vec::with_capacity(512),
            next_id: 0,
        })
    }

    pub fn next_pair(&mut self) -> io::Result<Option<ReadPair>> {
        match self {
            ReadStream::Single(s) => Ok(s.next_record()?.map(|r| ReadPair {
                id: r.id,
                m1: r,
                m2: None,
            })),
            ReadStream::Paired(s1, s2) => {
                let r1 = s1.next_record()?;
                let r2 = s2.next_record()?;
                match (r1, r2) {
                    (Some(m1), Some(m2)) => Ok(Some(ReadPair {
                        id: m1.id,
                        m1,
                        m2: Some(m2),
                    })),
                    (None, None) => Ok(None),
                    _ => Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "paired mate files have different numbers of reads",
                    )),
                }
            }
            ReadStream::Tab12 {
                sources,
                src_idx,
                qual_enc,
                trim5,
                trim3,
                reader,
                line_buf,
                next_id,
            } => loop {
                let Some(r) = reader.as_mut() else {
                    return Ok(None);
                };
                line_buf.clear();
                let n = r.read_until(b'\n', line_buf)?;
                if n == 0 {
                    *src_idx += 1;
                    if *src_idx >= sources.len() {
                        *reader = None;
                        return Ok(None);
                    }
                    *reader = Some(open_auto(&sources[*src_idx])?);
                    continue;
                }
                while matches!(line_buf.last(), Some(b'\n' | b'\r')) {
                    line_buf.pop();
                }
                if line_buf.is_empty() {
                    continue;
                }
                let cols: Vec<&[u8]> = line_buf.split(|&b| b == b'\t').collect();
                if cols.len() < 3 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid --12 line (expected 3 or 5 tab-separated fields)",
                    ));
                }
                let id = *next_id;
                *next_id += 1;
                let (q1, p1) = decode_quals(cols[2], *qual_enc, cols[1].len());
                let mut m1 = ReadRecord {
                    id,
                    name: cols[0].to_vec(),
                    seq: cols[1].to_vec(),
                    qual: q1,
                    phred: p1,
                };
                trim_read(&mut m1, *trim5, *trim3);
                let m2 = if cols.len() >= 5 {
                    let (q2, p2) = decode_quals(cols[4], *qual_enc, cols[3].len());
                    let mut r2 = ReadRecord {
                        id,
                        name: cols[0].to_vec(),
                        seq: cols[3].to_vec(),
                        qual: q2,
                        phred: p2,
                    };
                    trim_read(&mut r2, *trim5, *trim3);
                    Some(r2)
                } else {
                    None
                };
                return Ok(Some(ReadPair { id, m1, m2 }));
            },
        }
    }

    pub fn read_batch(&mut self, max_batch: usize, out: &mut Vec<ReadPair>) -> io::Result<usize> {
        out.clear();
        while out.len() < max_batch {
            match self.next_pair()? {
                Some(p) => out.push(p),
                None => break,
            }
        }
        Ok(out.len())
    }
}

/// Read FASTA reference sequences (or `-c` command-line sequences) for `bowtie-build`.
pub fn read_reference_sequences(
    inputs: &[String],
    cmdline_seqs: bool,
) -> io::Result<Vec<(String, Vec<u8>)>> {
    let mut seqs = Vec::new();
    if cmdline_seqs {
        for (idx, s) in inputs.iter().enumerate() {
            seqs.push((idx.to_string(), s.as_bytes().to_vec()));
        }
        return Ok(seqs);
    }
    for path in inputs {
        let mut r = open_auto(path)?;
        let mut line = Vec::with_capacity(256);
        let mut cur_name: Option<String> = None;
        let mut cur_seq: Vec<u8> = Vec::new();
        loop {
            line.clear();
            let n = r.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            while matches!(line.last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
            if line.is_empty() {
                continue;
            }
            if line[0] == b'>' {
                if let Some(name) = cur_name.take() {
                    seqs.push((name, std::mem::take(&mut cur_seq)));
                }
                let hdr = String::from_utf8_lossy(&line[1..]).trim().to_string();
                cur_name = Some(hdr);
            } else {
                cur_seq.extend_from_slice(&line);
            }
        }
        if let Some(name) = cur_name.take() {
            seqs.push((name, cur_seq));
        }
    }
    if seqs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no reference sequences found",
        ));
    }
    Ok(seqs)
}

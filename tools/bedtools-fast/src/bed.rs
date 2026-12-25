use crate::io::InputBuf;
use crate::simd::{self, RawBedRec};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::io;

pub const STRAND_NONE: u8 = 0;
pub const STRAND_PLUS: u8 = 1;
pub const STRAND_MINUS: u8 = 2;
pub const STRAND_OTHER: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileFormat {
    Bed,
    Gff,
    Vcf,
}

/// Compact 32-byte genomic interval record pointing directly into InputBuf.
/// Top 2 bits of `len_and_strand` hold strand (0=none, 1='+', 2='-', 3=other).
#[derive(Clone, Copy, Debug)]
pub struct Record {
    pub start: u64,
    pub end: u64,
    pub line_off: u64,
    pub len_and_strand: u32,
    pub chrom: u32,
}

impl Record {
    #[inline]
    pub fn new(chrom: u32, start: u64, end: u64, line_off: u64, line_len: u32, strand: u8) -> Self {
        Self {
            start,
            end,
            line_off,
            len_and_strand: (line_len & 0x3FFF_FFFF) | (((strand & 0x3) as u32) << 30),
            chrom,
        }
    }

    #[inline]
    pub fn line_len(&self) -> usize {
        (self.len_and_strand & 0x3FFF_FFFF) as usize
    }

    #[inline]
    pub fn strand(&self) -> u8 {
        (self.len_and_strand >> 30) as u8
    }

    #[inline]
    pub fn line_bytes<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        let off = self.line_off as usize;
        &buf[off..off + self.line_len()]
    }

    #[inline]
    pub fn is_zero_len(&self) -> bool {
        self.start == self.end
    }

    /// Effective interval length matching BEDTools (0-len intervals span [p-1, p+1) => len 2 in coverage, 0 in overlap).
    #[inline]
    pub fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// BEDTools effective bounds for overlap/distance tests on 0-length intervals.
    #[inline]
    pub fn eff_bounds(&self) -> (u64, u64) {
        if self.start == self.end {
            (self.start.saturating_sub(1), self.end + 1)
        } else {
            (self.start, self.end)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChromTable {
    map: FxHashMap<Vec<u8>, u32>,
    names: Vec<Vec<u8>>,
}

impl ChromTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn intern(&mut self, name: &[u8]) -> u32 {
        if let Some(&id) = self.map.get(name) {
            return id;
        }
        let id = self.names.len() as u32;
        let owned = name.to_vec();
        self.names.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    #[inline]
    pub fn name(&self, id: u32) -> &[u8] {
        &self.names[id as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.names.len()
    }
}

pub struct ParsedFile {
    pub buf: InputBuf,
    pub headers: Vec<(u64, u32)>,
    pub records: Vec<Record>,
    pub ncols: u8,
    pub format: FileFormat,
}

impl ParsedFile {
    pub fn load(path: &str, chroms: &mut ChromTable) -> io::Result<Self> {
        let buf = InputBuf::open(path)?;
        let bytes = buf.as_bytes();
        let mut headers = Vec::new();
        let mut records = Vec::new();
        let mut ncols: u8 = 3;

        if bytes.is_empty() {
            return Ok(Self {
                buf,
                headers,
                records,
                ncols,
                format: FileFormat::Bed,
            });
        }

        // Scan leading headers and detect format
        let mut pos = 0usize;
        let mut format = FileFormat::Bed;
        while pos < bytes.len() {
            let rel_nl = simd::find_byte(&bytes[pos..], b'\n');
            let line_end = pos + rel_nl;
            let next_pos = if line_end < bytes.len() { line_end + 1 } else { bytes.len() };
            let mut trimmed_end = line_end;
            if trimmed_end > pos && bytes[trimmed_end - 1] == b'\r' {
                trimmed_end -= 1;
            }
            let line = &bytes[pos..trimmed_end];
            if line.is_empty() {
                pos = next_pos;
                continue;
            }
            if is_header(line) {
                if line.starts_with(b"##fileformat=VCF") || line.starts_with(b"#CHROM\tPOS") {
                    format = FileFormat::Vcf;
                } else if line.starts_with(b"##gff-version") {
                    format = FileFormat::Gff;
                }
                headers.push((pos as u64, line.len() as u32));
                pos = next_pos;
                continue;
            }
            // Detect GFF vs BED from first data line if not already VCF/GFF
            if format == FileFormat::Bed && looks_like_gff(line) {
                format = FileFormat::Gff;
            }
            break;
        }

        if format == FileFormat::Bed {
            let remaining = bytes.len() - pos;
            let nthreads = rayon::current_num_threads();

            if remaining >= 512 * 1024 && nthreads > 1 {
                // Parallel chunked C SIMD BED parsing!
                let n_chunks = nthreads.min(16);
                let mut bounds = Vec::with_capacity(n_chunks + 1);
                bounds.push(pos);
                for ci in 1..n_chunks {
                    let approx = pos + (remaining * ci) / n_chunks;
                    let rel = simd::find_byte(&bytes[approx..], b'\n');
                    let next = (approx + rel + 1).min(bytes.len());
                    if next > *bounds.last().unwrap() && next < bytes.len() {
                        bounds.push(next);
                    }
                }
                bounds.push(bytes.len());

                let ranges: Vec<(usize, usize)> = bounds.windows(2).map(|w| (w[0], w[1])).collect();

                struct ChunkOut {
                    ok: bool,
                    chroms: ChromTable,
                    recs: Vec<Record>,
                    ncols: u8,
                }

                let parsed_chunks: Vec<ChunkOut> = ranges
                    .par_iter()
                    .map(|&(c_start, c_end)| {
                        const BATCH: usize = 1024; // 40 KB: stays 100% in L1/L2 cache!
                        let mut raw = [RawBedRec::default(); BATCH];
                        let mut local_chroms = ChromTable::new();
                        let mut recs = Vec::with_capacity(((c_end - c_start) / 36).max(64));
                        let mut last_chrom_off: usize = 0;
                        let mut last_chrom_len: usize = 0;
                        let mut last_chrom_id: u32 = u32::MAX;
                        let mut local_ncols: u8 = 0;
                        let mut p = c_start;
                        let mut ok = true;

                        while p < c_end {
                            let (n, consumed) = simd::parse_bed_chunk(&bytes[p..c_end], &mut raw, true);
                            if n < 0 {
                                ok = false;
                                break;
                            }
                            let n = n as usize;
                            for r in &raw[..n] {
                                let line_off = p as u64 + r.line_off;
                                let cs = line_off as usize;
                                let clen = r.chrom_len as usize;
                                let c_bytes = &bytes[cs..cs + clen];
                                let cid = if last_chrom_id != u32::MAX
                                    && clen == last_chrom_len
                                    && c_bytes == &bytes[last_chrom_off..last_chrom_off + last_chrom_len]
                                {
                                    last_chrom_id
                                } else {
                                    let id = local_chroms.intern(c_bytes);
                                    last_chrom_off = cs;
                                    last_chrom_len = clen;
                                    last_chrom_id = id;
                                    id
                                };
                                if local_ncols == 0 {
                                    local_ncols = r.ncols;
                                }
                                recs.push(Record::new(cid, r.start, r.end, line_off, r.line_len, r.strand));
                            }
                            p += consumed;
                            if n == 0 && consumed == 0 {
                                break;
                            }
                        }

                        ChunkOut {
                            ok,
                            chroms: local_chroms,
                            recs,
                            ncols: local_ncols,
                        }
                    })
                    .collect();

                if parsed_chunks.iter().all(|c| c.ok) {
                    let mut parsed_chunks = parsed_chunks;
                    let total_recs: usize = parsed_chunks.iter().map(|c| c.recs.len()).sum();
                    let mut got_ncols = false;
                    let mut remaps: Vec<Vec<u32>> = Vec::with_capacity(parsed_chunks.len());
                    for ch in &parsed_chunks {
                        if !got_ncols && ch.ncols > 0 {
                            ncols = ch.ncols;
                            got_ncols = true;
                        }
                        let mut rm = Vec::with_capacity(ch.chroms.len());
                        for lid in 0..ch.chroms.len() {
                            rm.push(chroms.intern(ch.chroms.name(lid as u32)));
                        }
                        remaps.push(rm);
                    }
                    parsed_chunks
                        .par_iter_mut()
                        .zip(remaps.par_iter())
                        .for_each(|(ch, rm)| {
                            let is_identity = rm.iter().enumerate().all(|(i, &g)| g as usize == i);
                            if !is_identity {
                                for r in &mut ch.recs {
                                    r.chrom = rm[r.chrom as usize];
                                }
                            }
                        });
                    // Reuse first chunk's allocation if possible, reserve remaining, and drop each chunk immediately
                    let mut it = parsed_chunks.into_iter();
                    records = if let Some(mut first) = it.next() {
                        first.recs.reserve(total_recs.saturating_sub(first.recs.len()));
                        for ch in it {
                            first.recs.extend_from_slice(&ch.recs);
                        }
                        first.recs
                    } else {
                        Vec::new()
                    };
                    return Ok(Self {
                        buf,
                        headers,
                        records,
                        ncols,
                        format,
                    });
                }
            }

            // Single-threaded / fallback C SIMD chunked BED parser
            let est = ((bytes.len() - pos) / 36).max(64);
            records.reserve(est);
            const CHUNK: usize = 1024;
            let mut raw = [RawBedRec::default(); CHUNK];
            let mut last_chrom_off: usize = 0;
            let mut last_chrom_len: usize = 0;
            let mut last_chrom_id: u32 = u32::MAX;
            let mut first_rec = true;
            let mut simd_ok = true;

            while pos < bytes.len() {
                let (n, consumed) = simd::parse_bed_chunk(&bytes[pos..], &mut raw, true);
                if n < 0 {
                    pos += consumed;
                    simd_ok = false;
                    break;
                }
                let n = n as usize;
                for r in &raw[..n] {
                    let line_off = pos as u64 + r.line_off;
                    let c_start = line_off as usize;
                    let clen = r.chrom_len as usize;
                    let c_bytes = &bytes[c_start..c_start + clen];
                    let cid = if last_chrom_id != u32::MAX
                        && clen == last_chrom_len
                        && c_bytes == &bytes[last_chrom_off..last_chrom_off + last_chrom_len]
                    {
                        last_chrom_id
                    } else {
                        let id = chroms.intern(c_bytes);
                        last_chrom_off = c_start;
                        last_chrom_len = clen;
                        last_chrom_id = id;
                        id
                    };
                    if first_rec {
                        ncols = r.ncols;
                        first_rec = false;
                    }
                    records.push(Record::new(cid, r.start, r.end, line_off, r.line_len, r.strand));
                }
                pos += consumed;
                if n == 0 && consumed == 0 {
                    break;
                }
            }

            if !simd_ok {
                parse_fallback(bytes, pos, format, chroms, &mut records, &mut ncols, &mut headers)?;
            }
        } else {
            parse_fallback(bytes, pos, format, chroms, &mut records, &mut ncols, &mut headers)?;
        }

        Ok(Self {
            buf,
            headers,
            records,
            ncols,
            format,
        })
    }

    /// Load two input files in parallel when neither is stdin and multiple threads are enabled.
    pub fn load_pair(path_a: &str, path_b: &str, chroms: &mut ChromTable) -> io::Result<(Self, Self)> {
        let is_stdin = |p: &str| p == "-" || p == "stdin";
        if is_stdin(path_a) || is_stdin(path_b) || rayon::current_num_threads() <= 1 {
            let a = Self::load(path_a, chroms)?;
            let b = Self::load(path_b, chroms)?;
            return Ok((a, b));
        }
        let mut chroms_b = ChromTable::new();
        let (res_a, res_b) = rayon::join(
            || Self::load(path_a, chroms),
            || Self::load(path_b, &mut chroms_b),
        );
        let a = res_a?;
        let mut b = res_b?;
        let mut remap = Vec::with_capacity(chroms_b.len());
        for lid in 0..chroms_b.len() {
            remap.push(chroms.intern(chroms_b.name(lid as u32)));
        }
        if !remap.iter().enumerate().all(|(i, &g)| g as usize == i) {
            b.records.par_iter_mut().for_each(|r| {
                r.chrom = remap[r.chrom as usize];
            });
        }
        Ok((a, b))
    }

    pub fn write_headers(&self, out: &mut Vec<u8>) {
        let b = self.buf.as_bytes();
        for &(off, len) in &self.headers {
            let s = off as usize;
            out.extend_from_slice(&b[s..s + len as usize]);
            out.push(b'\n');
        }
    }
}

#[inline]
pub fn is_header(line: &[u8]) -> bool {
    if line.is_empty() {
        return false;
    }
    line[0] == b'#'
        || line.starts_with(b"track ")
        || line.starts_with(b"track\t")
        || line.starts_with(b"browser ")
        || line.starts_with(b"browser\t")
}

fn looks_like_gff(line: &[u8]) -> bool {
    let mut cols = line.split(|&b| b == b'\t');
    let _c0 = cols.next();
    let c1 = match cols.next() {
        Some(v) => v,
        None => return false,
    };
    let c2 = match cols.next() {
        Some(v) => v,
        None => return false,
    };
    // If col 1 & col 2 are NOT integers, check col 3 & col 4
    if parse_u64_bytes(c1).is_some() && parse_u64_bytes(c2).is_some() {
        return false;
    }
    let c3 = match cols.next() {
        Some(v) => v,
        None => return false,
    };
    let c4 = match cols.next() {
        Some(v) => v,
        None => return false,
    };
    parse_u64_bytes(c3).is_some() && parse_u64_bytes(c4).is_some()
}

#[inline]
pub fn parse_u64_bytes(b: &[u8]) -> Option<u64> {
    if b.is_empty() {
        return None;
    }
    let mut v: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((c - b'0') as u64)?;
    }
    Some(v)
}

fn parse_fallback(
    bytes: &[u8],
    mut pos: usize,
    format: FileFormat,
    chroms: &mut ChromTable,
    records: &mut Vec<Record>,
    ncols: &mut u8,
    _headers: &mut Vec<(u64, u32)>,
) -> io::Result<()> {
    let mut first = records.is_empty();
    while pos < bytes.len() {
        let rel_nl = simd::find_byte(&bytes[pos..], b'\n');
        let line_end = pos + rel_nl;
        let next_pos = if line_end < bytes.len() { line_end + 1 } else { bytes.len() };
        let mut trimmed_end = line_end;
        if trimmed_end > pos && bytes[trimmed_end - 1] == b'\r' {
            trimmed_end -= 1;
        }
        let line = &bytes[pos..trimmed_end];
        if line.is_empty() || is_header(line) {
            pos = next_pos;
            continue;
        }

        let cols: Vec<&[u8]> = if line.contains(&b'\t') {
            line.split(|&b| b == b'\t').collect()
        } else {
            line.split(|&b| b == b' ' || b == b'\t')
                .filter(|s| !s.is_empty())
                .collect()
        };

        let (cid, start, end, strand) = match format {
            FileFormat::Bed => {
                if cols.len() < 3 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Malformed BED line: {}", String::from_utf8_lossy(line)),
                    ));
                }
                let s = parse_u64_bytes(cols[1]).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid BED start")
                })?;
                let e = parse_u64_bytes(cols[2]).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid BED end")
                })?;
                let st = if cols.len() >= 6 { parse_strand(cols[5]) } else { STRAND_NONE };
                (chroms.intern(cols[0]), s, e, st)
            }
            FileFormat::Gff => {
                if cols.len() < 5 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "Malformed GFF line"));
                }
                let s1 = parse_u64_bytes(cols[3]).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid GFF start")
                })?;
                let e = parse_u64_bytes(cols[4]).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid GFF end")
                })?;
                let st = if cols.len() >= 7 { parse_strand(cols[6]) } else { STRAND_NONE };
                (chroms.intern(cols[0]), s1.saturating_sub(1), e, st)
            }
            FileFormat::Vcf => {
                if cols.len() < 5 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "Malformed VCF line"));
                }
                let pos1 = parse_u64_bytes(cols[1]).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Invalid VCF POS")
                })?;
                let s = pos1.saturating_sub(1);
                let e = s + cols[3].len() as u64;
                (chroms.intern(cols[0]), s, e, STRAND_NONE)
            }
        };

        if first {
            *ncols = cols.len().min(255) as u8;
            first = false;
        }
        records.push(Record::new(cid, start, end, pos as u64, line.len() as u32, strand));
        pos = next_pos;
    }
    Ok(())
}

#[inline]
pub fn parse_strand(s: &[u8]) -> u8 {
    match s {
        b"+" => STRAND_PLUS,
        b"-" => STRAND_MINUS,
        b"" => STRAND_NONE,
        _ => STRAND_OTHER,
    }
}

/// Extract 1-based column `col_1based` from a tab-delimited line.
#[inline]
pub fn get_col(line: &[u8], col_1based: usize) -> Option<&[u8]> {
    if col_1based == 0 {
        return None;
    }
    let target = col_1based - 1;
    let mut start = 0usize;
    let mut idx = 0usize;
    while idx < target {
        let rel = memchr::memchr(b'\t', &line[start..])?;
        start += rel + 1;
        idx += 1;
    }
    let end = match memchr::memchr(b'\t', &line[start..]) {
        Some(rel) => start + rel,
        None => line.len(),
    };
    Some(&line[start..end])
}

/// Write BED record with replaced start/end (keeping chrom and extra columns verbatim).
#[inline]
pub fn write_record_with_coords(
    out: &mut Vec<u8>,
    line: &[u8],
    format: FileFormat,
    new_start: u64,
    new_end: u64,
) {
    match format {
        FileFormat::Bed => {
            let t1 = memchr::memchr(b'\t', line).unwrap_or(line.len());
            out.extend_from_slice(&line[..t1]);
            out.push(b'\t');
            crate::io::push_u64(out, new_start);
            out.push(b'\t');
            crate::io::push_u64(out, new_end);
            // Find 3rd tab starting after t1 (only 2 memchr calls instead of 4!)
            if t1 + 1 < line.len() {
                if let Some(r2) = memchr::memchr(b'\t', &line[t1 + 1..]) {
                    let p2 = t1 + 1 + r2 + 1;
                    if p2 < line.len() {
                        if let Some(r3) = memchr::memchr(b'\t', &line[p2..]) {
                            out.extend_from_slice(&line[p2 + r3..]);
                        }
                    }
                }
            }
        }
        FileFormat::Gff => {
            let mut cols: Vec<&[u8]> = line.split(|&b| b == b'\t').collect();
            if cols.len() >= 5 {
                let mut sbuf = itoa::Buffer::new();
                let mut ebuf = itoa::Buffer::new();
                let s_str = sbuf.format(new_start + 1).as_bytes();
                let e_str = ebuf.format(new_end).as_bytes();
                cols[3] = s_str;
                cols[4] = e_str;
                for (i, c) in cols.iter().enumerate() {
                    if i > 0 {
                        out.push(b'\t');
                    }
                    out.extend_from_slice(c);
                }
            } else {
                out.extend_from_slice(line);
            }
        }
        FileFormat::Vcf => {
            out.extend_from_slice(line);
        }
    }
}

/// Write BEDTools-exact NULL B record for `-loj`, `-wao`, `closest`.
pub fn format_null_record(ncols: u8, format: FileFormat) -> Vec<u8> {
    let mut v = Vec::new();
    match format {
        FileFormat::Gff => {
            let n = ncols.max(9);
            for i in 0..n {
                if i > 0 {
                    v.push(b'\t');
                }
                if i == 3 || i == 4 {
                    v.extend_from_slice(b"-1");
                } else {
                    v.push(b'.');
                }
            }
        }
        _ => {
            let n = ncols.max(3);
            for i in 0..n {
                if i > 0 {
                    v.push(b'\t');
                }
                match i {
                    1 | 2 => v.extend_from_slice(b"-1"),
                    4 if n == 5 || n == 6 => v.extend_from_slice(b"-1"),
                    _ => v.push(b'.'),
                }
            }
        }
    }
    v
}

/// Extract BED12 blocks `(abs_start, abs_end)` if `-split` is enabled and line has >= 12 cols.
pub fn extract_bed12_blocks(rec: &Record, buf: &[u8], out: &mut Vec<(u64, u64)>) {
    out.clear();
    let line = rec.line_bytes(buf);
    let bcount_b = match get_col(line, 10) {
        Some(v) => v,
        None => {
            out.push((rec.start, rec.end));
            return;
        }
    };
    let bsizes_b = match get_col(line, 11) {
        Some(v) => v,
        None => {
            out.push((rec.start, rec.end));
            return;
        }
    };
    let bstarts_b = match get_col(line, 12) {
        Some(v) => v,
        None => {
            out.push((rec.start, rec.end));
            return;
        }
    };
    let n = match parse_u64_bytes(bcount_b) {
        Some(v) if v > 0 => v as usize,
        _ => {
            out.push((rec.start, rec.end));
            return;
        }
    };
    let mut sizes = bsizes_b.split(|&b| b == b',').filter(|s| !s.is_empty());
    let mut starts = bstarts_b.split(|&b| b == b',').filter(|s| !s.is_empty());
    for _ in 0..n {
        if let (Some(sz_b), Some(st_b)) = (sizes.next(), starts.next()) {
            if let (Some(sz), Some(st)) = (parse_u64_bytes(sz_b), parse_u64_bytes(st_b)) {
                let s = rec.start + st;
                out.push((s, s + sz));
            }
        }
    }
    if out.is_empty() {
        out.push((rec.start, rec.end));
    }
}

#[derive(Clone, Debug)]
pub struct GenomeFile {
    pub order: Vec<(Vec<u8>, u64)>,
    pub sizes: FxHashMap<Vec<u8>, u64>,
    pub rank: FxHashMap<Vec<u8>, usize>,
}

impl GenomeFile {
    pub fn load(path: &str) -> io::Result<Self> {
        let buf = InputBuf::open(path)?;
        let bytes = buf.as_bytes();
        let mut order = Vec::new();
        let mut sizes = FxHashMap::default();
        let mut rank = FxHashMap::default();
        let mut pos = 0;
        while pos < bytes.len() {
            let rel_nl = simd::find_byte(&bytes[pos..], b'\n');
            let line_end = pos + rel_nl;
            let next_pos = if line_end < bytes.len() { line_end + 1 } else { bytes.len() };
            let mut trimmed_end = line_end;
            if trimmed_end > pos && bytes[trimmed_end - 1] == b'\r' {
                trimmed_end -= 1;
            }
            let line = &bytes[pos..trimmed_end];
            if !line.is_empty() && line[0] != b'#' {
                let mut it = line.split(|&b| b == b'\t' || b == b' ').filter(|s| !s.is_empty());
                if let (Some(name), Some(len_b)) = (it.next(), it.next()) {
                    if let Some(len) = parse_u64_bytes(len_b) {
                        let k = name.to_vec();
                        let idx = order.len();
                        order.push((k.clone(), len));
                        sizes.insert(k.clone(), len);
                        rank.insert(k, idx);
                    }
                }
            }
            pos = next_pos;
        }
        Ok(Self { order, sizes, rank })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OverlapOpts {
    pub same_strand: bool,
    pub diff_strand: bool,
    pub min_f: f64,
    pub has_f: bool,
    pub min_cap_f: f64,
    pub has_cap_f: bool,
    pub reciprocal: bool,
    pub either: bool,
}

impl Default for OverlapOpts {
    fn default() -> Self {
        Self {
            same_strand: false,
            diff_strand: false,
            min_f: 1e-9,
            has_f: false,
            min_cap_f: 1e-9,
            has_cap_f: false,
            reciprocal: false,
            either: false,
        }
    }
}

impl OverlapOpts {
    #[inline]
    pub fn is_simple(&self) -> bool {
        !self.same_strand && !self.diff_strand && !self.has_f && !self.has_cap_f
    }

    #[inline]
    pub fn strand_ok(&self, sa: u8, sb: u8) -> bool {
        if self.same_strand {
            sa == sb && (sa == STRAND_PLUS || sa == STRAND_MINUS)
        } else if self.diff_strand {
            (sa == STRAND_PLUS && sb == STRAND_MINUS) || (sa == STRAND_MINUS && sb == STRAND_PLUS)
        } else {
            true
        }
    }

    /// Exact BEDTools overlap test (handles 0-length intervals and -f/-F/-r/-e).
    #[inline]
    pub fn matches(&self, a: &Record, b: &Record) -> Option<u64> {
        if !self.strand_ok(a.strand(), b.strand()) {
            return None;
        }
        let (as0, ae0) = a.eff_bounds();
        let (bs0, be0) = b.eff_bounds();
        if as0 >= be0 || bs0 >= ae0 {
            return None;
        }
        let ov_eff = ae0.min(be0) - as0.max(bs0);
        let ov_raw = if a.is_zero_len() || b.is_zero_len() {
            0
        } else {
            a.end.min(b.end).saturating_sub(a.start.max(b.start))
        };

        if !self.has_f && !self.has_cap_f {
            return Some(ov_raw);
        }

        let a_len = (ae0 - as0) as f64;
        let b_len = (be0 - bs0) as f64;
        let ov_f = ov_eff as f64;

        let req_a = if self.has_f { self.min_f } else { 1e-9 };
        let req_b = if self.reciprocal {
            req_a
        } else if self.has_cap_f {
            self.min_cap_f
        } else {
            1e-9
        };

        let ok_a = (ov_f / a_len) >= req_a;
        let ok_b = (ov_f / b_len) >= req_b;

        let pass = if self.either {
            ok_a || ok_b
        } else {
            ok_a && ok_b
        };
        if pass { Some(ov_raw) } else { None }
    }
}

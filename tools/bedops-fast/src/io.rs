use std::cmp::Ordering;
use std::env;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};

use memchr::memchr;
use memmap2::Mmap;

#[derive(Debug)]
pub enum BedError {
    Io(String),
    Parse(String),
    Order(String),
    Usage(String),
    BrokenPipe,
}

impl fmt::Display for BedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BedError::Io(s) | BedError::Parse(s) | BedError::Order(s) | BedError::Usage(s) => {
                f.write_str(s)
            }
            BedError::BrokenPipe => f.write_str("broken pipe"),
        }
    }
}

impl From<io::Error> for BedError {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::BrokenPipe {
            BedError::BrokenPipe
        } else {
            BedError::Io(e.to_string())
        }
    }
}

pub fn default_threads() -> usize {
    if let Ok(v) = env::var("RAYON_NUM_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1)
}

pub enum InputData {
    Mmap(Mmap),
    Owned(Vec<u8>),
    Empty,
}

impl InputData {
    pub fn open(path: &str) -> Result<Self, BedError> {
        if path == "-" {
            let mut buf = Vec::with_capacity(1 << 20);
            io::stdin().lock().read_to_end(&mut buf)?;
            if buf.is_empty() {
                return Ok(InputData::Empty);
            }
            return Ok(InputData::Owned(buf));
        }

        let file = File::open(path).map_err(|e| BedError::Io(format!("cannot open '{path}': {e}")))?;
        let meta = file
            .metadata()
            .map_err(|e| BedError::Io(format!("cannot stat '{path}': {e}")))?;

        if meta.is_file() {
            let len = meta.len();
            if len == 0 {
                return Ok(InputData::Empty);
            }
            // SAFETY: File is read-only for the lifetime of the mapping; fallback to read on failure.
            if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                return Ok(InputData::Mmap(mmap));
            }
        }

        let mut buf = Vec::with_capacity(1 << 20);
        let mut f = file;
        f.read_to_end(&mut buf)?;
        if buf.is_empty() {
            Ok(InputData::Empty)
        } else {
            Ok(InputData::Owned(buf))
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            InputData::Mmap(m) => m.as_ref(),
            InputData::Owned(v) => v.as_slice(),
            InputData::Empty => &[],
        }
    }
}

enum OutSink<'a> {
    Stdout(io::StdoutLock<'a>),
    Vec(&'a mut Vec<u8>),
}

pub struct OutBuf<'a> {
    sink: OutSink<'a>,
    buf: Vec<u8>,
    itoa_buf: itoa::Buffer,
}

impl<'a> OutBuf<'a> {
    pub fn new(lock: io::StdoutLock<'a>) -> Self {
        Self {
            sink: OutSink::Stdout(lock),
            buf: Vec::with_capacity(256 * 1024),
            itoa_buf: itoa::Buffer::new(),
        }
    }

    pub fn from_vec(dst: &'a mut Vec<u8>) -> Self {
        Self {
            sink: OutSink::Vec(dst),
            buf: Vec::new(),
            itoa_buf: itoa::Buffer::new(),
        }
    }

    #[inline]
    fn target_buf(&mut self) -> &mut Vec<u8> {
        match &mut self.sink {
            OutSink::Stdout(_) => &mut self.buf,
            OutSink::Vec(v) => v,
        }
    }

    #[inline]
    pub fn maybe_flush(&mut self) -> Result<(), BedError> {
        if let OutSink::Stdout(_) = &self.sink {
            if self.buf.len() >= 224 * 1024 {
                self.flush()?;
            }
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), BedError> {
        if let OutSink::Stdout(lock) = &mut self.sink {
            if !self.buf.is_empty() {
                lock.write_all(&self.buf)?;
                self.buf.clear();
            }
        }
        Ok(())
    }

    #[inline]
    pub fn push_byte(&mut self, b: u8) {
        self.target_buf().push(b);
    }

    #[inline]
    pub fn push_bytes(&mut self, s: &[u8]) {
        self.target_buf().extend_from_slice(s);
    }

    #[inline]
    pub fn push_u64(&mut self, v: u64) {
        let s = self.itoa_buf.format(v);
        let bytes = s.as_bytes();
        match &mut self.sink {
            OutSink::Stdout(_) => self.buf.extend_from_slice(bytes),
            OutSink::Vec(vec) => vec.extend_from_slice(bytes),
        }
    }

    #[inline]
    pub fn push_i64(&mut self, v: i64) {
        let s = self.itoa_buf.format(v);
        let bytes = s.as_bytes();
        match &mut self.sink {
            OutSink::Stdout(_) => self.buf.extend_from_slice(bytes),
            OutSink::Vec(vec) => vec.extend_from_slice(bytes),
        }
    }

    #[inline]
    pub fn write_bed3(&mut self, chrom: &[u8], start: u64, end: u64) -> Result<(), BedError> {
        self.push_bytes(chrom);
        self.push_byte(b'\t');
        self.push_u64(start);
        self.push_byte(b'\t');
        self.push_u64(end);
        self.push_byte(b'\n');
        self.maybe_flush()
    }

    #[inline]
    pub fn write_line(&mut self, line: &[u8]) -> Result<(), BedError> {
        self.push_bytes(line);
        self.push_byte(b'\n');
        self.maybe_flush()
    }

    pub fn write_raw_slice(&mut self, data: &[u8]) -> Result<(), BedError> {
        match &mut self.sink {
            OutSink::Stdout(lock) => {
                if !self.buf.is_empty() {
                    lock.write_all(&self.buf)?;
                    self.buf.clear();
                }
                lock.write_all(data)?;
            }
            OutSink::Vec(vec) => vec.extend_from_slice(data),
        }
        Ok(())
    }
}

impl Drop for OutBuf<'_> {
    fn drop(&mut self) {
        if let OutSink::Stdout(lock) = &mut self.sink {
            if !self.buf.is_empty() {
                let _ = lock.write_all(&self.buf);
                self.buf.clear();
            }
        }
    }
}

#[inline]
pub fn strip_cr(line: &[u8]) -> &[u8] {
    if let Some(&b'\r') = line.last() {
        &line[..line.len() - 1]
    } else {
        line
    }
}

#[inline]
pub fn is_header_line(line: &[u8]) -> bool {
    if line.is_empty() {
        return true;
    }
    match line[0] {
        b'#' | b'@' => true,
        b't' => line.starts_with(b"track") && (line.len() == 5 || line[5] == b' ' || line[5] == b'\t'),
        b'b' => line.starts_with(b"browser") && (line.len() == 7 || line[7] == b' ' || line[7] == b'\t'),
        b'f' => line.starts_with(b"fixedStep") && (line.len() == 9 || line[9] == b' ' || line[9] == b'\t'),
        b'v' => line.starts_with(b"variableStep") && (line.len() == 12 || line[12] == b' ' || line[12] == b'\t'),
        _ => false,
    }
}

#[inline]
pub fn parse_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut val: u64 = 0;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(val)
}

#[derive(Clone, Copy, Debug)]
pub struct BedRec<'a> {
    pub chrom: &'a [u8],
    pub start: u64,
    pub end: u64,
    pub line: &'a [u8],
    pub rest_start: usize,
}

impl<'a> BedRec<'a> {
    #[inline]
    pub fn col4(&self) -> Option<&'a [u8]> {
        if self.rest_start >= self.line.len() {
            return None;
        }
        let s = &self.line[self.rest_start + 1..];
        match memchr(b'\t', s) {
            Some(t) => Some(&s[..t]),
            None => Some(s),
        }
    }

    #[inline]
    pub fn col5_range(&self) -> Option<(usize, usize)> {
        if self.rest_start >= self.line.len() {
            return None;
        }
        let after3 = self.rest_start + 1;
        let t4 = memchr(b'\t', &self.line[after3..])?;
        let start5 = after3 + t4 + 1;
        let end5 = match memchr(b'\t', &self.line[start5..]) {
            Some(t5) => start5 + t5,
            None => self.line.len(),
        };
        Some((start5, end5))
    }
}

#[inline]
pub fn parse_bed_line<'a>(line: &'a [u8], path: &str, line_no: usize) -> Result<BedRec<'a>, BedError> {
    let t1 = memchr(b'\t', line).ok_or_else(|| {
        BedError::Parse(format!(
            "in {path}: expected at least 3 tab-separated columns at row {line_no}"
        ))
    })?;
    let chrom = &line[..t1];
    if chrom.is_empty() {
        return Err(BedError::Parse(format!(
            "in {path}: empty chromosome name at row {line_no}"
        )));
    }
    let after1 = &line[t1 + 1..];
    let t2_rel = memchr(b'\t', after1).ok_or_else(|| {
        BedError::Parse(format!(
            "in {path}: expected at least 3 tab-separated columns at row {line_no}"
        ))
    })?;
    let start_b = &after1[..t2_rel];
    let after2 = &after1[t2_rel + 1..];
    let (end_b, rest_start) = match memchr(b'\t', after2) {
        Some(t3_rel) => (&after2[..t3_rel], t1 + 1 + t2_rel + 1 + t3_rel),
        None => (after2, line.len()),
    };

    let start = parse_u64(start_b).ok_or_else(|| {
        BedError::Parse(format!(
            "in {path}: invalid start coordinate at row {line_no}"
        ))
    })?;
    let end = parse_u64(end_b).ok_or_else(|| {
        BedError::Parse(format!(
            "in {path}: invalid end coordinate at row {line_no}"
        ))
    })?;
    if end <= start {
        return Err(BedError::Parse(format!(
            "in {path}: end coordinate must be greater than start coordinate at row {line_no}"
        )));
    }

    Ok(BedRec {
        chrom,
        start,
        end,
        line,
        rest_start,
    })
}

pub fn skip_leading_headers(buf: &[u8], skip_headers: bool) -> usize {
    if !skip_headers {
        return 0;
    }
    let mut pos = 0;
    while pos < buf.len() {
        let nl = memchr(b'\n', &buf[pos..]).map(|i| pos + i).unwrap_or(buf.len());
        let line = strip_cr(&buf[pos..nl]);
        if is_header_line(line) {
            pos = if nl < buf.len() { nl + 1 } else { buf.len() };
        } else {
            break;
        }
    }
    pos
}

#[inline]
pub fn chrom_at_offset(buf: &[u8], line_start: usize) -> &[u8] {
    let rest = &buf[line_start..];
    let line_end = memchr(b'\n', rest).unwrap_or(rest.len());
    let line = strip_cr(&rest[..line_end]);
    match memchr(b'\t', line) {
        Some(t) => &line[..t],
        None => line,
    }
}

#[inline]
fn next_line_start(buf: &[u8], base: usize, pos: usize) -> usize {
    if pos <= base {
        return base;
    }
    match memchr(b'\n', &buf[pos..]) {
        Some(rel) => pos + rel + 1,
        None => buf.len(),
    }
}

pub fn binary_search_chrom_start(buf: &[u8], base: usize, target: &[u8]) -> usize {
    let mut lo = base;
    let mut hi = buf.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let ls = next_line_start(buf, base, mid);
        if ls >= hi {
            break;
        }
        let ch = chrom_at_offset(buf, ls);
        if ch < target {
            lo = ls;
        } else {
            hi = ls;
        }
    }
    let mut cur = lo;
    while cur < buf.len() {
        let nl = memchr(b'\n', &buf[cur..]).map(|i| cur + i).unwrap_or(buf.len());
        let line = strip_cr(&buf[cur..nl]);
        if !line.is_empty() {
            let ch = match memchr(b'\t', line) {
                Some(t) => &line[..t],
                None => line,
            };
            if ch >= target {
                return cur;
            }
        }
        cur = if nl < buf.len() { nl + 1 } else { buf.len() };
    }
    buf.len()
}

pub fn binary_search_chrom_end(buf: &[u8], base: usize, target: &[u8]) -> usize {
    let mut lo = base;
    let mut hi = buf.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let ls = next_line_start(buf, base, mid);
        if ls >= hi {
            break;
        }
        let ch = chrom_at_offset(buf, ls);
        if ch <= target {
            lo = ls;
        } else {
            hi = ls;
        }
    }
    let mut cur = lo;
    while cur < buf.len() {
        let nl = memchr(b'\n', &buf[cur..]).map(|i| cur + i).unwrap_or(buf.len());
        let line = strip_cr(&buf[cur..nl]);
        if !line.is_empty() {
            let ch = match memchr(b'\t', line) {
                Some(t) => &line[..t],
                None => line,
            };
            if ch > target {
                return cur;
            }
        }
        cur = if nl < buf.len() { nl + 1 } else { buf.len() };
    }
    buf.len()
}

/// Index all chromosomes in a sorted BED buffer in O(C log N) time.
pub fn index_chroms<'a>(buf: &'a [u8], skip_headers: bool) -> Vec<(&'a [u8], usize, usize)> {
    let mut res = Vec::with_capacity(32);
    let mut pos = skip_leading_headers(buf, skip_headers);
    while pos < buf.len() {
        let nl = memchr(b'\n', &buf[pos..]).map(|i| pos + i).unwrap_or(buf.len());
        let line = strip_cr(&buf[pos..nl]);
        if line.is_empty() || (skip_headers && is_header_line(line)) {
            pos = if nl < buf.len() { nl + 1 } else { buf.len() };
            continue;
        }
        let ch = chrom_at_offset(buf, pos);
        let end = binary_search_chrom_end(buf, pos, ch);
        res.push((ch, pos, end));
        if end <= pos {
            break;
        }
        pos = end;
    }
    res
}

pub fn lookup_chrom_slice<'a>(idx: &[(&'a [u8], usize, usize)], target: &[u8]) -> (usize, usize) {
    match idx.binary_search_by(|(c, _, _)| c.cmp(&target)) {
        Ok(i) => (idx[i].1, idx[i].2),
        Err(_) => (0, 0),
    }
}

pub fn union_chrom_names<'a>(indices: &[Vec<(&'a [u8], usize, usize)>]) -> Vec<&'a [u8]> {
    let mut names: Vec<&'a [u8]> = Vec::new();
    for idx in indices {
        for &(ch, _, _) in idx {
            names.push(ch);
        }
    }
    names.sort_unstable();
    names.dedup();
    names
}

pub struct BedStream<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
    path: String,
    line_no: usize,
    skip_headers: bool,
    check_order: bool,
    prev_chrom: Option<&'a [u8]>,
    prev_start: u64,
    prev_end: u64,
    peeked: Option<BedRec<'a>>,
}

impl<'a> BedStream<'a> {
    pub fn new(
        buf: &'a [u8],
        path: &str,
        skip_headers: bool,
        check_order: bool,
        chrom_filter: Option<&[u8]>,
    ) -> Self {
        let base = skip_leading_headers(buf, skip_headers);
        let (pos, end) = match chrom_filter {
            Some(target) => {
                let s = binary_search_chrom_start(buf, base, target);
                let e = if s < buf.len() {
                    binary_search_chrom_end(buf, s, target)
                } else {
                    s
                };
                (s, e)
            }
            None => (base, buf.len()),
        };

        Self {
            buf,
            pos,
            end,
            path: path.to_string(),
            line_no: 0,
            skip_headers,
            check_order,
            prev_chrom: None,
            prev_start: 0,
            prev_end: 0,
            peeked: None,
        }
    }

    pub fn from_range(
        buf: &'a [u8],
        start: usize,
        end: usize,
        path: &str,
        skip_headers: bool,
    ) -> Self {
        Self {
            buf,
            pos: start,
            end,
            path: path.to_string(),
            line_no: 0,
            skip_headers,
            check_order: false,
            prev_chrom: None,
            prev_start: 0,
            prev_end: 0,
            peeked: None,
        }
    }

    #[inline]
    pub fn next_rec(&mut self) -> Result<Option<BedRec<'a>>, BedError> {
        if let Some(rec) = self.peeked.take() {
            return Ok(Some(rec));
        }
        while self.pos < self.end {
            let nl = memchr(b'\n', &self.buf[self.pos..self.end])
                .map(|i| self.pos + i)
                .unwrap_or(self.end);
            let line = strip_cr(&self.buf[self.pos..nl]);
            self.pos = if nl < self.end { nl + 1 } else { self.end };
            self.line_no += 1;

            if line.is_empty() {
                continue;
            }
            if self.skip_headers && is_header_line(line) {
                continue;
            }

            let rec = parse_bed_line(line, &self.path, self.line_no)?;

            if self.check_order {
                if let Some(pc) = self.prev_chrom {
                    match rec.chrom.cmp(pc) {
                        Ordering::Less => {
                            return Err(BedError::Order(format!(
                                "in {}: input not sorted by chromosome at row {}",
                                self.path, self.line_no
                            )));
                        }
                        Ordering::Equal => {
                            if rec.start < self.prev_start
                                || (rec.start == self.prev_start && rec.end < self.prev_end)
                            {
                                return Err(BedError::Order(format!(
                                    "in {}: input not sorted by coordinates at row {}",
                                    self.path, self.line_no
                                )));
                            }
                        }
                        Ordering::Greater => {}
                    }
                }
                self.prev_chrom = Some(rec.chrom);
                self.prev_start = rec.start;
                self.prev_end = rec.end;
            }

            return Ok(Some(rec));
        }
        Ok(None)
    }

    #[inline]
    pub fn peek(&mut self) -> Result<Option<BedRec<'a>>, BedError> {
        if self.peeked.is_none() {
            self.peeked = self.next_rec()?;
        }
        Ok(self.peeked)
    }
}

pub fn unescape_delim(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b't' => {
                    out.push(b'\t');
                    i += 2;
                    continue;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                    continue;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

const POW10_F64: [f64; 10] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    100_000_000.0,
    1_000_000_000.0,
];

const POW10_U64: [u64; 10] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

/// Fast glibc-compatible float formatter with zero-alloc fixed-point fast path.
#[inline]
pub fn format_score(out: &mut Vec<u8>, mut val: f64, prec: usize, sci: bool) {
    if val.is_nan() {
        out.extend_from_slice(b"NAN");
        return;
    }
    if val == 0.0 {
        val = 0.0;
    }
    if !sci && prec <= 9 && val.is_finite() {
        let neg = val.is_sign_negative();
        let abs_v = val.abs();
        if abs_v < 1e9 {
            let scaled = abs_v * POW10_F64[prec];
            let frac = scaled - scaled.floor();
            // Fast path when safely away from exact halfway rounding ties.
            if (frac - 0.5).abs() > 1e-4 {
                let rounded = scaled.round() as u64;
                if neg && rounded > 0 {
                    out.push(b'-');
                }
                let mut ib = itoa::Buffer::new();
                if prec == 0 {
                    out.extend_from_slice(ib.format(rounded).as_bytes());
                } else {
                    let div = POW10_U64[prec];
                    let ip = rounded / div;
                    let fp = rounded % div;
                    out.extend_from_slice(ib.format(ip).as_bytes());
                    out.push(b'.');
                    let mut digits = [b'0'; 9];
                    let mut x = fp;
                    for d in (0..prec).rev() {
                        digits[d] = b'0' + (x % 10) as u8;
                        x /= 10;
                    }
                    out.extend_from_slice(&digits[..prec]);
                }
                return;
            }
        }
    }

    format_score_slow(out, val, prec, sci);
}

#[cold]
fn format_score_slow(out: &mut Vec<u8>, val: f64, prec: usize, sci: bool) {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(32);
    if !sci {
        let _ = write!(&mut s, "{val:.prec$}");
        out.extend_from_slice(s.as_bytes());
    } else {
        let _ = write!(&mut s, "{val:.prec$e}");
        if let Some(epos) = s.find('e') {
            out.extend_from_slice(&s.as_bytes()[..=epos]);
            let exp_str = &s[epos + 1..];
            let (sign, digits) = if let Some(d) = exp_str.strip_prefix('-') {
                (b'-', d)
            } else if let Some(d) = exp_str.strip_prefix('+') {
                (b'+', d)
            } else {
                (b'+', exp_str)
            };
            out.push(sign);
            if digits.len() < 2 {
                out.push(b'0');
            }
            out.extend_from_slice(digits.as_bytes());
        } else {
            out.extend_from_slice(s.as_bytes());
        }
    }
}

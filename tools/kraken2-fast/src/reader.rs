//! Sequence input, ported from Kraken 2.0.9-beta `seqreader.cc` with the exact
//! `std::istream` state semantics (eofbit/failbit, sentry, getline, peek) so
//! block boundaries and record parsing match the C++ original byte for byte,
//! including its corner cases (empty headers end a block, paired FASTA batches
//! repeat the final line, ...).

use crate::util::{c_isspace, die_code, die_tool, EX_DATAERR};
use std::io::Read;
use std::sync::Arc;

/// Whole-input bytes shared between the reader and the workers: an mmap of a
/// regular uncompressed file (or a plain buffer in tests).
pub trait InputBytes: Send + Sync {
    fn bytes(&self) -> &[u8];
    /// The range has been consumed; drop its pages from this process.
    fn release(&self, _start: usize, _end: usize) {}
}

impl InputBytes for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

impl InputBytes for crate::util::MappedFile {
    fn bytes(&self) -> &[u8] {
        crate::util::MappedFile::bytes(self)
    }
    fn release(&self, start: usize, end: usize) {
        self.release_range(start, end)
    }
}

pub type SharedBytes = Arc<dyn InputBytes>;

/// One loaded block/batch: a span of the shared input (mapped inputs only)
/// followed by owned bytes. Streamed inputs carry everything in `text`.
pub struct Block {
    pub span: Option<(SharedBytes, usize, usize)>,
    pub text: Vec<u8>,
}

impl Block {
    fn owned(text: Vec<u8>) -> Block {
        Block { span: None, text }
    }

    pub fn empty() -> Block {
        Block::owned(Vec::new())
    }

    pub fn is_mapped(&self) -> bool {
        self.span.is_some()
    }

    /// Copy a mapped block into `buf` (reused); owned blocks are unchanged.
    pub fn into_owned(self, buf: Vec<u8>) -> Block {
        if self.is_mapped() {
            Block::owned(self.into_text(buf))
        } else {
            self
        }
    }

    /// The block's bytes, materialised into `buf` (reused) for mapped blocks.
    pub fn into_text(self, mut buf: Vec<u8>) -> Vec<u8> {
        match self.span {
            None => self.text,
            Some((data, a, b)) => {
                buf.clear();
                buf.reserve(b - a + self.text.len());
                buf.extend_from_slice(&data.bytes()[a..b]);
                buf.extend_from_slice(&self.text);
                data.release(a, b);
                buf
            }
        }
    }
}

#[inline]
fn view<'a>(map: &'a Option<SharedBytes>, buf: &'a [u8]) -> &'a [u8] {
    match map {
        Some(m) => m.bytes(),
        None => buf,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Fasta,
    Fastq,
}

/// Minimal `std::istream` emulation over a byte source.
pub struct InStream {
    src: Box<dyn Read + Send>,
    buf: Vec<u8>,
    /// whole input in memory: `pos`/`end` index into it, `buf` is unused
    map: Option<SharedBytes>,
    /// "gzip: <file>" for decompressed inputs: read errors are reported like
    /// the decompression pipe upstream reads from (then end of input)
    pipe_label: Option<String>,
    pos: usize,
    end: usize,
    src_done: bool,
    eofbit: bool,
    failbit: bool,
}

const IN_BUF: usize = 8 << 20;
const DIRECT_READ: usize = 64 << 10;

impl InStream {
    pub fn new(src: Box<dyn Read + Send>) -> InStream {
        InStream {
            src,
            buf: vec![0u8; IN_BUF],
            map: None,
            pipe_label: None,
            pos: 0,
            end: 0,
            src_done: false,
            eofbit: false,
            failbit: false,
        }
    }

    /// Stream over bytes that are already in memory (an mmap): blocks are
    /// handed out as spans and copied by the workers, not by the reader.
    pub fn mapped(data: SharedBytes) -> InStream {
        let end = data.bytes().len();
        InStream {
            src: Box::new(std::io::empty()),
            buf: Vec::new(),
            map: Some(data),
            pipe_label: None,
            pos: 0,
            end,
            src_done: true,
            eofbit: false,
            failbit: false,
        }
    }

    pub fn is_mapped(&self) -> bool {
        self.map.is_some()
    }

    /// `istream::read(n)` without copying (mapped streams); returns gcount.
    fn skip(&mut self, n: usize) -> usize {
        if !self.good() {
            self.failbit = true;
            return 0;
        }
        let got = (self.end - self.pos).min(n);
        self.pos += got;
        if got < n {
            self.eofbit = true;
            self.failbit = true;
        }
        got
    }

    /// Make at least one byte available; false at end of input.
    fn fill(&mut self) -> bool {
        if self.pos < self.end {
            return true;
        }
        if self.src_done {
            return false;
        }
        self.pos = 0;
        self.end = 0;
        loop {
            match self.src.read(&mut self.buf) {
                Ok(0) => {
                    self.src_done = true;
                    return false;
                }
                Ok(n) => {
                    self.end = n;
                    return true;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.read_error(&e);
                    return false;
                }
            }
        }
    }

    /// Upstream reads through `std::ifstream` (a failed read is end of input,
    /// silently) or a `gzip -dc`/`bzip2 -dc` pipe (the tool reports, the
    /// stream ends); either way classification goes on with what was read.
    fn read_error(&mut self, e: &std::io::Error) {
        if let Some(l) = &self.pipe_label {
            if l.starts_with("gzip:") && e.to_string().contains("invalid gzip header") {
                eprintln!("\n{}: not in gzip format", l); // gzip's own wording
            } else {
                eprintln!("{}: {}", l, e);
            }
        }
        self.src_done = true;
    }

    #[inline]
    pub fn good(&self) -> bool {
        !self.eofbit && !self.failbit
    }

    /// `operator bool` == `!fail()`
    #[inline]
    pub fn ok(&self) -> bool {
        !self.failbit
    }

    /// `istream::read(buf, n)`, appending to `out`; returns gcount.
    pub fn read_into(&mut self, n: usize, out: &mut Vec<u8>) -> usize {
        if !self.good() {
            self.failbit = true;
            return 0;
        }
        let mut got = 0;
        while got < n {
            if self.pos == self.end && !self.src_done && n - got >= DIRECT_READ {
                // Large reads bypass the internal buffer: read straight into `out`.
                out.reserve(n - got);
                let spare = out.spare_capacity_mut();
                let dst = unsafe { std::slice::from_raw_parts_mut(spare.as_mut_ptr() as *mut u8, n - got) };
                match self.src.read(dst) {
                    Ok(0) => {
                        self.src_done = true;
                        break;
                    }
                    Ok(r) => {
                        unsafe { out.set_len(out.len() + r) };
                        got += r;
                        continue;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        self.read_error(&e);
                        break;
                    }
                }
            }
            if !self.fill() {
                break;
            }
            let take = (self.end - self.pos).min(n - got);
            out.extend_from_slice(&view(&self.map, &self.buf)[self.pos..self.pos + take]);
            self.pos += take;
            got += take;
        }
        if got < n {
            self.eofbit = true;
            self.failbit = true;
        }
        got
    }

    /// `std::getline(is, s)`; `s` is untouched when the sentry fails.
    pub fn getline(&mut self, s: &mut Vec<u8>) -> bool {
        if !self.good() {
            self.failbit = true;
            return false;
        }
        s.clear();
        let mut extracted = 0usize;
        loop {
            if !self.fill() {
                self.eofbit = true;
                if extracted == 0 {
                    self.failbit = true;
                }
                return !self.failbit;
            }
            let avail = &view(&self.map, &self.buf)[self.pos..self.end];
            match memchr::memchr(b'\n', avail) {
                Some(i) => {
                    s.extend_from_slice(&avail[..i]);
                    self.pos += i + 1;
                    return true;
                }
                None => {
                    s.extend_from_slice(avail);
                    extracted += avail.len();
                    self.pos = self.end;
                }
            }
        }
    }

    /// `istream::peek()`; None == EOF.
    pub fn peek(&mut self) -> Option<u8> {
        if !self.good() {
            self.failbit = true;
            return None;
        }
        if !self.fill() {
            self.eofbit = true;
            return None;
        }
        Some(view(&self.map, &self.buf)[self.pos])
    }
}

fn first_byte(s: &[u8]) -> u8 {
    s.first().copied().unwrap_or(0)
}

fn detect(c: u8) -> Format {
    match c {
        b'@' => Format::Fastq,
        b'>' => Format::Fasta,
        _ => die_code(EX_DATAERR, "sequence reader - unrecognized file format"),
    }
}

/// `BatchSequenceReader` input side: block/batch loading.
pub struct BatchLoader {
    pub format: Option<Format>,
    line: Vec<u8>,
}

impl Default for BatchLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchLoader {
    pub fn new() -> BatchLoader {
        BatchLoader { format: None, line: Vec::new() }
    }

    fn push_line(out: &mut Vec<u8>, line: &[u8]) {
        out.extend_from_slice(line);
        out.push(b'\n');
    }

    /// Record one successful `getline` of the boundary search. Streamed
    /// inputs copy `line + '\n'`; mapped inputs already cover the line in the
    /// span and only owe the '\n' an unterminated final line lacks.
    #[inline]
    fn emit(out: &mut Vec<u8>, line: &[u8], ins: &InStream) {
        if !ins.is_mapped() {
            Self::push_line(out, line);
        } else if ins.eofbit {
            out.push(b'\n');
        }
    }

    /// `LoadBlock`: `block_size` raw bytes, then extend to a record boundary.
    /// `out` is a (possibly recycled) buffer; its contents are discarded.
    pub fn load_block(&mut self, ins: &mut InStream, block_size: usize, mut out: Vec<u8>) -> Option<Block> {
        out.clear();
        let start = ins.pos;
        let gcount = if ins.is_mapped() {
            ins.skip(block_size)
        } else {
            out.reserve(block_size + 4096);
            ins.read_into(block_size, &mut out)
        };
        if !ins.ok() && gcount == 0 {
            return None;
        }
        let first = if ins.is_mapped() { first_byte(&view(&ins.map, &ins.buf)[start..start + gcount]) } else { first_byte(&out) };
        let fmt = *self.format.get_or_insert_with(|| detect(first));
        let line = &mut self.line;
        if ins.getline(line) {
            Self::emit(&mut out, line, ins);
        }
        if fmt == Format::Fastq {
            while ins.getline(line) {
                Self::emit(&mut out, line, ins);
                if first_byte(line) == b'@' {
                    break;
                }
            }
            if ins.getline(line) {
                Self::emit(&mut out, line, ins);
                let mut lines_to_read = if first_byte(line) == b'@' { 3 } else { 2 };
                while lines_to_read > 0 {
                    lines_to_read -= 1;
                    if !ins.getline(line) {
                        break;
                    }
                    Self::emit(&mut out, line, ins);
                }
            }
        } else {
            while ins.ok() {
                if ins.peek() == Some(b'>') {
                    break;
                }
                if ins.getline(line) {
                    Self::emit(&mut out, line, ins);
                }
            }
        }
        Some(match &ins.map {
            Some(m) => Block { span: Some((m.clone(), start, ins.pos)), text: out },
            None => Block::owned(out),
        })
    }

    /// Fast path of the `LoadBatch` loop: consume every complete line already in
    /// the stream buffer whose iteration needs no refill (FASTA's `peek` must see
    /// the next byte). Complete lines re-emitted as `line + '\n'` equal the input
    /// bytes, so the span is copied in one go. Returns false if nothing was
    /// consumed; the caller then runs one exact `getline` iteration.
    fn bulk_lines(
        ins: &mut InStream,
        fmt: Format,
        record_count: &mut usize,
        line_count: &mut usize,
        out: &mut Vec<u8>,
        line: &mut Vec<u8>,
    ) -> bool {
        if !ins.good() || ins.pos >= ins.end {
            return false;
        }
        let avail = &view(&ins.map, &ins.buf)[ins.pos..ins.end];
        let mut p = 0usize;
        let mut last = (0usize, 0usize);
        for nl in memchr::memchr_iter(b'\n', avail) {
            let next = nl + 1;
            if fmt == Format::Fasta && next == avail.len() {
                break;
            }
            *line_count += 1;
            last = (p, nl);
            p = next;
            let done = match fmt {
                Format::Fastq => (*line_count).is_multiple_of(4),
                Format::Fasta => avail[next] == b'>',
            };
            if done {
                *record_count -= 1;
                if *record_count == 0 {
                    break;
                }
            }
        }
        if p == 0 {
            return false;
        }
        if ins.is_mapped() {
            // a mapped batch is span + tail: generic (tail) iterations only
            // happen at end of input, after the last bulk step
            assert!(out.is_empty(), "mapped batch: bulk lines after the tail");
        } else {
            out.extend_from_slice(&avail[..p]);
        }
        line.clear();
        line.extend_from_slice(&avail[last.0..last.1]);
        ins.pos += p;
        true
    }

    /// `LoadBatch`: `record_count` records counted the upstream way.
    pub fn load_batch(&mut self, ins: &mut InStream, mut record_count: usize, mut out: Vec<u8>) -> Option<Block> {
        out.clear();
        let start = ins.pos;
        let mut span_end = start;
        let mut valid = false;
        if self.format.is_none() {
            if !ins.ok() {
                return None;
            }
            match ins.peek() {
                None => return None,
                Some(c) => self.format = Some(detect(c)),
            }
            valid = true;
        }
        let fmt = self.format.unwrap();
        let mut line_count = 0usize;
        let line = &mut self.line;
        while record_count > 0 && ins.ok() {
            if Self::bulk_lines(ins, fmt, &mut record_count, &mut line_count, &mut out, line) {
                valid = true;
                span_end = ins.pos;
                continue;
            }
            if ins.getline(line) {
                line_count += 1;
            }
            valid = true;
            if fmt == Format::Fastq {
                if line_count.is_multiple_of(4) {
                    record_count -= 1;
                }
            } else if ins.peek() == Some(b'>') {
                record_count -= 1;
            }
            Self::push_line(&mut out, line);
        }
        if !valid {
            return None;
        }
        Some(match &ins.map {
            Some(m) => Block { span: Some((m.clone(), start, span_end)), text: out },
            None => Block::owned(out),
        })
    }
}

/// In-memory `std::stringstream` read side.
struct MemStream<'a> {
    d: &'a [u8],
    pos: usize,
    eof: bool,
    fail: bool,
}

impl<'a> MemStream<'a> {
    fn good(&self) -> bool {
        !self.eof && !self.fail
    }
    fn getline(&mut self) -> Option<(usize, usize)> {
        if !self.good() {
            self.fail = true;
            return None;
        }
        if self.pos >= self.d.len() {
            self.eof = true;
            self.fail = true;
            return None;
        }
        let start = self.pos;
        match memchr::memchr(b'\n', &self.d[start..]) {
            Some(i) => {
                self.pos = start + i + 1;
                Some((start, start + i))
            }
            None => {
                self.pos = self.d.len();
                self.eof = true;
                Some((start, self.d.len()))
            }
        }
    }
    fn peek(&mut self) -> Option<u8> {
        if !self.good() {
            self.fail = true;
            return None;
        }
        if self.pos >= self.d.len() {
            self.eof = true;
            return None;
        }
        Some(self.d[self.pos])
    }
}

#[inline(always)]
fn strip_end(d: &[u8], s: usize, mut e: usize) -> usize {
    if e > s && d[e - 1] > b' ' {
        return e;
    }
    while e > s && c_isspace(d[e - 1]) {
        e -= 1;
    }
    e
}

/// One parsed record. Ranges index the block text, except `seq`, which
/// indexes the block's sequence arena (FASTA lines are concatenated there).
#[derive(Clone, Copy, Debug, Default)]
pub struct Record {
    pub header: (u32, u32),
    pub id: (u32, u32),
    pub seq: (u32, u32),
    pub qual: (u32, u32),
}

/// A loaded block: text, its records, and the concatenated sequences.
pub struct ParsedBlock {
    pub text: Vec<u8>,
    pub format: Format,
    pub records: Vec<Record>,
    pub arena: Vec<u8>,
}

impl ParsedBlock {
    #[inline]
    pub fn header(&self, r: &Record) -> &[u8] {
        &self.text[r.header.0 as usize..r.header.1 as usize]
    }
    #[inline]
    pub fn id(&self, r: &Record) -> &[u8] {
        &self.text[r.id.0 as usize..r.id.1 as usize]
    }
    #[inline]
    pub fn seq(&self, r: &Record) -> &[u8] {
        &self.arena[r.seq.0 as usize..r.seq.1 as usize]
    }
    #[inline]
    pub fn qual(&self, r: &Record) -> &[u8] {
        &self.text[r.qual.0 as usize..r.qual.1 as usize]
    }
}

/// Parse every record of a block (`ReadNextSequence` until it fails).
/// `max_records` bounds the number parsed (`usize::MAX` = all).
pub fn parse_block(text: Vec<u8>, format: Format, max_records: usize) -> ParsedBlock {
    if text.len() > u32::MAX as usize {
        die_tool(EX_DATAERR, "input block exceeds 4 GiB");
    }
    let mut records = Vec::new();
    let arena_cap = if format == Format::Fastq { text.len() / 2 } else { text.len() };
    let mut arena = Vec::with_capacity(arena_cap);
    {
        let d = &text[..];
        let mut is = MemStream { d, pos: 0, eof: false, fail: false };
        while records.len() < max_records {
            let Some((hs, he)) = is.getline() else { break };
            let he = strip_end(d, hs, he);
            match format {
                Format::Fastq => {
                    if he == hs {
                        break;
                    }
                    if d[hs] != b'@' {
                        die_code(
                            EX_DATAERR,
                            &format!("malformed FASTQ file (exp. '@', saw \"{}\"), aborting", String::from_utf8_lossy(&d[hs..he])),
                        );
                    }
                }
                Format::Fasta => {
                    if he == hs || d[hs] != b'>' {
                        die_code(
                            EX_DATAERR,
                            &format!("malformed FASTA file (exp. '>', saw \"{}\"), aborting", String::from_utf8_lossy(&d[hs..he])),
                        );
                    }
                }
            }
            if he - hs <= 1 {
                break;
            }
            let id_end = memchr::memchr3(b' ', b'\t', b'\r', &d[hs + 1..he])
                .map(|p| hs + 1 + p)
                .unwrap_or(he);
            let mut rec = Record {
                header: (hs as u32, he as u32),
                id: ((hs + 1) as u32, id_end as u32),
                ..Default::default()
            };
            let seq_start = arena.len();
            match format {
                Format::Fastq => {
                    let Some((ss, se)) = is.getline() else { break };
                    let se = strip_end(d, ss, se);
                    arena.extend_from_slice(&d[ss..se]);
                    if is.getline().is_none() {
                        break;
                    }
                    let Some((qs, qe)) = is.getline() else { break };
                    let qe = strip_end(d, qs, qe);
                    rec.qual = (qs as u32, qe as u32);
                }
                Format::Fasta => {
                    let mut ok = true;
                    while !is.fail && is.peek() != Some(b'>') {
                        match is.getline() {
                            None => {
                                ok = arena.len() > seq_start;
                                break;
                            }
                            Some((ls, le)) => {
                                let le = strip_end(d, ls, le);
                                arena.extend_from_slice(&d[ls..le]);
                            }
                        }
                    }
                    if !ok {
                        arena.truncate(seq_start);
                        break;
                    }
                }
            }
            rec.seq = (seq_start as u32, arena.len() as u32);
            records.push(rec);
        }
    }
    ParsedBlock { text, format, records, arena }
}

/// Open an input (path or stdin), optionally decompressing.
pub fn open_input(path: Option<&str>, compression: Compression) -> InStream {
    let raw: Box<dyn Read + Send> = match path {
        None => Box::new(std::io::stdin()),
        Some(p) => {
            let f = std::fs::File::open(p).unwrap_or_else(|e| die_tool(66, &format!("unable to open {}: {}", p, e)));
            let regular = f.metadata().map(|m| m.is_file() && m.len() > 0).unwrap_or(false);
            if compression == Compression::None && regular && std::env::var_os("KRAKEN2_FAST_NO_MMAP_INPUT").is_none() {
                return InStream::mapped(Arc::new(crate::util::MappedFile::from_file(&f, p)));
            }
            Box::new(f)
        }
    };
    let (src, tool): (Box<dyn Read + Send>, Option<&str>) = match compression {
        Compression::None => (raw, None),
        Compression::Gzip => {
            (Box::new(flate2::read::MultiGzDecoder::new(std::io::BufReader::with_capacity(1 << 20, raw))), Some("gzip"))
        }
        Compression::Bzip2 => {
            (Box::new(bzip2::read::MultiBzDecoder::new(std::io::BufReader::with_capacity(1 << 20, raw))), Some("bzip2"))
        }
    };
    let mut ins = InStream::new(src);
    ins.pipe_label = tool.map(|t| format!("{}: {}", t, path.unwrap_or("-")));
    ins
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    None,
    Gzip,
    Bzip2,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every scenario runs on a streamed input with a tiny buffer (refills at
    /// every byte boundary), the default streamed input, and a mapped input.
    fn streams(s: &[u8]) -> Vec<InStream> {
        let tiny = |cap| {
            let mut ins = InStream::new(Box::new(std::io::Cursor::new(s.to_vec())));
            ins.buf = vec![0u8; cap];
            ins
        };
        let data: SharedBytes = Arc::new(s.to_vec());
        vec![tiny(1), tiny(7), InStream::new(Box::new(std::io::Cursor::new(s.to_vec()))), InStream::mapped(data)]
    }

    fn text(b: Option<Block>) -> Option<Vec<u8>> {
        b.map(|b| b.into_text(Vec::new()))
    }

    #[test]
    fn paired_fasta_batch_repeats_last_line() {
        // Upstream LoadBatch appends the stale getline buffer once more when
        // peek() hits EOF on a newline-terminated FASTA file.
        for mut ins in streams(b">a\nACGT\n>b\nGGCC\n") {
            let mut l = BatchLoader::new();
            let b = text(l.load_batch(&mut ins, 10000, Vec::new())).unwrap();
            assert_eq!(b, b">a\nACGT\n>b\nGGCC\nGGCC\n");
            let p = parse_block(b, Format::Fasta, usize::MAX);
            assert_eq!(p.records.len(), 2);
            assert_eq!(p.seq(&p.records[1]), b"GGCCGGCC");
            assert!(l.load_batch(&mut ins, 10000, Vec::new()).is_none());
        }
    }

    #[test]
    fn fasta_without_trailing_newline_is_not_repeated() {
        for mut ins in streams(b">a\nACGT\n>b\nGGCC") {
            let mut l = BatchLoader::new();
            let b = text(l.load_batch(&mut ins, 10000, Vec::new())).unwrap();
            assert_eq!(b, b">a\nACGT\n>b\nGGCC\n");
        }
    }

    #[test]
    fn block_extends_to_fastq_record_boundary() {
        // r1's quality line starts with '@': the loader takes it as a header
        // candidate, sees the real header next and reads three more lines.
        let t = b"@r1\nACGT\n+\n@III\n@r2\nGGGG\n+\nIIII\n@r3\nTTTT\n+\nIIII\n";
        for mut ins in streams(t) {
            let mut l = BatchLoader::new();
            let b = text(l.load_block(&mut ins, 5, Vec::new())).unwrap();
            assert_eq!(b, b"@r1\nACGT\n+\n@III\n@r2\nGGGG\n+\nIIII\n");
            let b2 = text(l.load_block(&mut ins, 3, Vec::new())).unwrap();
            assert_eq!(b2, b"@r3\nTTTT\n+\nIIII\n");
            assert!(l.load_block(&mut ins, 3, Vec::new()).is_none());
        }
    }

    fn random_reads(seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let fastq = rnd(2) == 0;
        let mut t = Vec::new();
        for r in 0..rnd(12) + 1 {
            let lead = [b'@', b'>', b'+', b'A'];
            t.push(if fastq { b'@' } else { b'>' });
            t.extend_from_slice(format!("r{}", r).as_bytes());
            t.push(b'\n');
            let lines = if fastq { 3 } else { rnd(3) };
            for _ in 0..lines {
                // random line content, sometimes empty or with a header-like lead
                let n = rnd(6);
                if n > 0 {
                    t.push(lead[rnd(4) as usize]);
                }
                for _ in 1..n {
                    t.push(b"ACGTN"[rnd(5) as usize]);
                }
                t.push(b'\n');
            }
        }
        if rnd(3) == 0 {
            t.pop();
        }
        if rnd(5) == 0 {
            t.extend_from_slice(b"\n\n");
        }
        t
    }

    #[test]
    fn mapped_and_streamed_loaders_agree() {
        for seed in 1..4000u64 {
            let input = random_reads(seed);
            let batch = seed % 2 == 0;
            let size = (seed as usize * 7) % 40 + 1;
            let mut want: Option<Vec<Vec<u8>>> = None;
            for mut ins in streams(&input) {
                let mut l = BatchLoader::new();
                let mut got = Vec::new();
                loop {
                    let b = if batch {
                        l.load_batch(&mut ins, size % 5 + 1, Vec::new())
                    } else {
                        l.load_block(&mut ins, size, Vec::new())
                    };
                    match text(b) {
                        Some(t) => got.push(t),
                        None => break,
                    }
                    assert!(got.len() < 10_000);
                }
                match &want {
                    None => want = Some(got),
                    Some(w) => assert_eq!(w, &got, "seed {} input {:?}", seed, String::from_utf8_lossy(&input)),
                }
            }
        }
    }

    #[test]
    fn parse_ids_and_empty_header_stops_block() {
        let p = parse_block(b">x y\nAC\nGT \n>\nAAAA\n>z\nCC\n".to_vec(), Format::Fasta, usize::MAX);
        assert_eq!(p.records.len(), 1);
        assert_eq!(p.id(&p.records[0]), b"x");
        assert_eq!(p.seq(&p.records[0]), b"ACGT");
        let q = parse_block(b"@ab\tc\nAC\n+\nII\n".to_vec(), Format::Fastq, usize::MAX);
        assert_eq!(q.id(&q.records[0]), b"ab");
        assert_eq!(q.header(&q.records[0]), b"@ab\tc");
    }
}

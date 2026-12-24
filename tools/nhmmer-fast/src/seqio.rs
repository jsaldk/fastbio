//! Streaming FASTA reader supporting plain & gzipped files across Amino, DNA, and RNA alphabets.

use crate::alphabet::{Alphabet, IGNORED, ILLEGAL, SENTINEL};
use crate::gzip::GzipReader;
use std::io::{Cursor, Read};

#[derive(Default, Clone, Debug)]
pub struct SeqBatch {
    pub alph: Alphabet,
    pub names: Vec<String>,
    pub descs: Vec<String>,
    pub off: Vec<usize>,
    pub len: Vec<usize>,
    pub dsq: Vec<u8>,
    pub first_index: usize,
}

impl SeqBatch {
    pub fn n(&self) -> usize {
        self.names.len()
    }

    /// 1-indexed digital sequence with sentinels at 0 and L+1.
    #[inline]
    pub fn dsq(&self, i: usize) -> &[u8] {
        &self.dsq[self.off[i]..self.off[i] + self.len[i] + 2]
    }

    pub fn residues(&self) -> usize {
        self.len.iter().sum()
    }

    fn clear(&mut self, alph: Alphabet) {
        self.alph = alph;
        self.names.clear();
        self.descs.clear();
        self.off.clear();
        self.len.clear();
        self.dsq.clear();
        self.dsq.push(SENTINEL);
    }
}

pub struct FastaReader {
    src: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    eof: bool,
    pub path: String,
    pub alph: Alphabet,
    line: usize,
    nread: usize,
    started: bool,
}

#[derive(Debug)]
pub struct SeqError(pub String);
impl std::fmt::Display for SeqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl FastaReader {
    pub fn open(path: &str, alph: Alphabet) -> Result<Self, SeqError> {
        let mut raw: Box<dyn Read + Send> = if path == "-" {
            Box::new(std::io::stdin())
        } else {
            let f = std::fs::File::open(path)
                .map_err(|e| SeqError(format!("Failed to open sequence file {path}: {e}")))?;
            Box::new(f)
        };
        let mut magic = [0u8; 2];
        let mut got = 0usize;
        while got < 2 {
            match raw.read(&mut magic[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(SeqError(format!("{path}: read error: {e}"))),
            }
        }
        let prefix = Cursor::new(magic[..got].to_vec());
        let chained = Read::chain(prefix, raw);
        let is_gz = (got == 2 && magic == [0x1f, 0x8b]) || path.ends_with(".gz");
        let src: Box<dyn Read + Send> = if is_gz {
            Box::new(GzipReader::new(chained))
        } else {
            Box::new(chained)
        };
        Ok(FastaReader {
            src,
            buf: vec![0; 1 << 22],
            pos: 0,
            end: 0,
            eof: false,
            path: path.to_string(),
            alph,
            line: 1,
            nread: 0,
            started: false,
        })
    }

    #[inline]
    fn fill(&mut self) -> Result<bool, SeqError> {
        if self.pos < self.end {
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        self.pos = 0;
        self.end = 0;
        loop {
            match self.src.read(&mut self.buf[..]) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(false);
                }
                Ok(n) => {
                    self.end = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(SeqError(format!("{}: read error: {}", self.path, e))),
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Result<Option<u8>, SeqError> {
        if self.fill()? { Ok(Some(self.buf[self.pos])) } else { Ok(None) }
    }

    pub fn read_batch(&mut self, batch: &mut SeqBatch, max_res: usize, max_seqs: usize) -> Result<bool, SeqError> {
        batch.clear(self.alph);
        batch.first_index = self.nread;
        let inmap = self.alph.seq_inmap();
        let mut nres = 0usize;
        loop {
            if batch.n() >= max_seqs || nres >= max_res {
                break;
            }
            loop {
                match self.peek()? {
                    None => {
                        if !self.started {
                            return Err(SeqError(format!("Sequence file {} is empty?", self.path)));
                        }
                        return Ok(batch.n() > 0);
                    }
                    Some(c) if c.is_ascii_whitespace() => {
                        if c == b'\n' { self.line += 1; }
                        self.pos += 1;
                    }
                    Some(b'>') => {
                        self.pos += 1;
                        break;
                    }
                    Some(c) => {
                        return Err(SeqError(format!(
                            "Parse failed (sequence file {}):\nLine {}: unexpected char '{}'; expected FASTA '>'",
                            self.path, self.line, c as char
                        )));
                    }
                }
            }
            self.started = true;
            let mut hdr: Vec<u8> = Vec::with_capacity(128);
            loop {
                match self.peek()? {
                    None => break,
                    Some(b'\n') => {
                        self.pos += 1;
                        self.line += 1;
                        break;
                    }
                    Some(_) => {
                        let s = self.pos;
                        let e = self.end;
                        match self.buf[s..e].iter().position(|&c| c == b'\n') {
                            Some(p) => {
                                hdr.extend_from_slice(&self.buf[s..s + p]);
                                self.pos = s + p;
                            }
                            None => {
                                hdr.extend_from_slice(&self.buf[s..e]);
                                self.pos = e;
                            }
                        }
                    }
                }
            }
            let (name, desc) = parse_header(&hdr);
            if name.is_empty() {
                return Err(SeqError(format!(
                    "Parse failed (sequence file {}):\nLine {}: no FASTA name found",
                    self.path, self.line - 1
                )));
            }
            let start = batch.dsq.len();
            let mut at_line_start = true;
            loop {
                if !self.fill()? {
                    break;
                }
                let mut i = self.pos;
                let e = self.end;
                let mut stop = false;
                while i < e {
                    let c = self.buf[i];
                    if c == b'>' && at_line_start {
                        stop = true;
                        break;
                    }
                    let x = inmap[c as usize];
                    if x < 128 {
                        batch.dsq.push(x);
                        at_line_start = false;
                    } else if x == IGNORED {
                        if c == b'\n' {
                            self.line += 1;
                            at_line_start = true;
                        }
                    } else {
                        debug_assert!(x == ILLEGAL);
                        return Err(SeqError(format!(
                            "Parse failed (sequence file {}):\nLine {}: illegal character '{}' (0x{:02x}) for {} alphabet",
                            self.path, self.line, c as char, c, self.alph.hmm_label()
                        )));
                    }
                    i += 1;
                }
                self.pos = i;
                if stop {
                    break;
                }
            }
            let l = batch.dsq.len() - start;
            batch.dsq.push(SENTINEL);
            batch.off.push(start - 1);
            batch.len.push(l);
            batch.names.push(name);
            batch.descs.push(desc);
            nres += l;
            self.nread += 1;
        }
        Ok(batch.n() > 0)
    }
}

fn parse_header(h: &[u8]) -> (String, String) {
    let mut i = 0;
    while i < h.len() && (h[i] == b' ' || h[i] == b'\t') { i += 1; }
    let ns = i;
    while i < h.len() && !h[i].is_ascii_whitespace() { i += 1; }
    let name = String::from_utf8_lossy(&h[ns..i]).into_owned();
    while i < h.len() && (h[i] == b' ' || h[i] == b'\t') { i += 1; }
    let ds = i;
    while i < h.len() && h[i] != b'\r' && h[i] != 1 && h[i] != b'\n' { i += 1; }
    let desc = String::from_utf8_lossy(&h[ds..i]).into_owned();
    (name, desc)
}

pub fn read_all(path: &str, alph: Alphabet) -> Result<SeqBatch, SeqError> {
    let mut r = FastaReader::open(path, alph)?;
    let mut b = SeqBatch::default();
    r.read_batch(&mut b, usize::MAX, usize::MAX)?;
    Ok(b)
}

/// Fast multi-threaded FASTA reader for uncompressed regular files (<= 512 MB).
/// Falls back cleanly to streaming `FastaReader` for `.gz`, stdin `-`, or huge files.
pub fn read_all_fast(path: &str, alph: Alphabet, nthreads: usize) -> Result<SeqBatch, SeqError> {
    if path == "-" || path.ends_with(".gz") {
        return read_all(path, alph);
    }
    let meta = std::fs::metadata(path)
        .map_err(|e| SeqError(format!("Failed to open sequence file {path}: {e}")))?;
    if !meta.is_file() || meta.len() > 512 * 1024 * 1024 || meta.len() < 1024 * 1024 || nthreads <= 1 {
        return read_all(path, alph);
    }
    let data = std::fs::read(path)
        .map_err(|e| SeqError(format!("Failed to read sequence file {path}: {e}")))?;
    if data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b {
        return read_all(path, alph);
    }
    // Locate all '>' record starts (either byte 0 or immediately after '\n')
    let mut rec_starts: Vec<usize> = Vec::new();
    let mut p = 0usize;
    while p < data.len() && data[p].is_ascii_whitespace() { p += 1; }
    if p >= data.len() {
        return Err(SeqError(format!("Sequence file {path} is empty?")));
    }
    if data[p] != b'>' {
        return Err(SeqError(format!("Parse failed (sequence file {path}): expected FASTA '>'")));
    }
    rec_starts.push(p);
    let mut i = p + 1;
    while i < data.len() {
        if data[i] == b'\n' && i + 1 < data.len() && data[i + 1] == b'>' {
            rec_starts.push(i + 1);
        }
        i += 1;
    }

    let nrec = rec_starts.len();
    let inmap = alph.seq_inmap();
    // Parse headers & digitize each sequence slice in parallel (splitting huge contigs across threads too!)
    let mut names = Vec::with_capacity(nrec);
    let mut descs = Vec::with_capacity(nrec);
    let mut body_spans: Vec<(usize, usize)> = Vec::with_capacity(nrec);
    for r in 0..nrec {
        let s = rec_starts[r] + 1;
        let e = if r + 1 < nrec { rec_starts[r + 1] } else { data.len() };
        let nl = data[s..e].iter().position(|&c| c == b'\n').map(|o| s + o).unwrap_or(e);
        let (nm, ds) = parse_header(&data[s..nl]);
        if nm.is_empty() {
            return Err(SeqError(format!("Parse failed (sequence file {path}): empty FASTA name")));
        }
        names.push(nm);
        descs.push(ds);
        let body_s = (nl + 1).min(e);
        body_spans.push((body_s, e));
    }

    // Parallel digitize of each body span into per-record Vec<u8>
    let workers = nthreads.min(16).max(1);
    let mut chunks: Vec<Result<Vec<u8>, SeqError>> = Vec::with_capacity(nrec);
    if nrec >= workers {
        let next_r = std::sync::atomic::AtomicUsize::new(0);
        let mut slots: Vec<Option<Result<Vec<u8>, SeqError>>> = (0..nrec).map(|_| None).collect();
        let mu = std::sync::Mutex::new(&mut slots);
        let data_r = &data;
        let spans_r = &body_spans;
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let r = next_r.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if r >= nrec { break; }
                        let (bs, be) = spans_r[r];
                        let mut out = Vec::with_capacity(be - bs);
                        let mut err = None;
                        for &c in &data_r[bs..be] {
                            let x = inmap[c as usize];
                            if x < 128 {
                                out.push(x);
                            } else if x != IGNORED {
                                err = Some(SeqError(format!(
                                    "Parse failed (sequence file {path}): illegal character '{}' (0x{:02x}) for {} alphabet",
                                    c as char, c, alph.hmm_label()
                                )));
                                break;
                            }
                        }
                        mu.lock().unwrap()[r] = Some(match err { Some(e) => Err(e), None => Ok(out) });
                    }
                });
            }
        });
        for s in slots { chunks.push(s.unwrap()); }
    } else {
        // Few huge contigs (e.g. 8 chromosomes of A. oryzae): parallelize within each contig!
        for &(bs, be) in &body_spans {
            let slice = &data[bs..be];
            let csz = slice.len().div_ceil(workers).max(65536);
            let parts: Vec<Result<Vec<u8>, SeqError>> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for sub in slice.chunks(csz) {
                    hs.push(sc.spawn(move || {
                        let mut out = Vec::with_capacity(sub.len());
                        for &c in sub {
                            let x = inmap[c as usize];
                            if x < 128 {
                                out.push(x);
                            } else if x != IGNORED {
                                return Err(SeqError(format!(
                                    "Parse failed (sequence file {path}): illegal character '{}' (0x{:02x}) for {} alphabet",
                                    c as char, c, alph.hmm_label()
                                )));
                            }
                        }
                        Ok(out)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut merged = Vec::with_capacity(slice.len());
            for pr in parts {
                merged.extend_from_slice(&pr?);
            }
            chunks.push(Ok(merged));
        }
    }

    let mut total_res = 0usize;
    let mut seqs_ok = Vec::with_capacity(nrec);
    for r in chunks {
        let v = r?;
        total_res += v.len();
        seqs_ok.push(v);
    }

    let mut dsq = Vec::with_capacity(total_res + nrec + 2);
    let mut off = Vec::with_capacity(nrec);
    let mut len = Vec::with_capacity(nrec);
    dsq.push(SENTINEL);
    for v in seqs_ok {
        off.push(dsq.len() - 1);
        len.push(v.len());
        dsq.extend_from_slice(&v);
        dsq.push(SENTINEL);
    }
    Ok(SeqBatch { alph, names, descs, off, len, dsq, first_index: 0 })
}

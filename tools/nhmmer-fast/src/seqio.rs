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
    hdr: Vec<u8>,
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
            hdr: Vec::with_capacity(256),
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
            self.hdr.clear();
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
                                self.hdr.extend_from_slice(&self.buf[s..s + p]);
                                self.pos = s + p;
                            }
                            None => {
                                self.hdr.extend_from_slice(&self.buf[s..e]);
                                self.pos = e;
                            }
                        }
                    }
                }
            }
            let (name, desc) = parse_header(&self.hdr);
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

#[cfg(unix)]
fn pread_exact_at(f: &std::fs::File, mut buf: &mut [u8], mut offset: u64, path: &str) -> Result<(), SeqError> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match f.read_at(buf, offset) {
            Ok(0) => {
                return Err(SeqError(format!(
                    "Unexpected EOF reading sequence file {path} at offset {offset} (file truncated during read)"
                )));
            }
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(SeqError(format!("{path}: read error at offset {offset}: {e}"))),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn find_next_record_start(f: &std::fs::File, file_len: u64, start: u64, path: &str) -> Result<u64, SeqError> {
    let mut cursor = start;
    let mut buf = [0u8; 65536];
    while cursor < file_len {
        let want = (file_len - cursor).min(buf.len() as u64) as usize;
        pread_exact_at(f, &mut buf[..want], cursor, path)?;
        let mut i = 0usize;
        while i + 1 < want {
            if buf[i] == b'\n' && buf[i + 1] == b'>' {
                return Ok(cursor + i as u64 + 1);
            }
            i += 1;
        }
        if cursor + (want as u64) >= file_len {
            return Ok(file_len);
        }
        // Keep last byte for cross-chunk "\n>" boundary detection.
        cursor += (want - 1) as u64;
    }
    Ok(file_len)
}

#[cfg(unix)]
struct ChunkPart {
    names: Vec<String>,
    descs: Vec<String>,
    len: Vec<usize>,
    /// Digitized residues concatenated with trailing SENTINEL after each record (no leading SENTINEL).
    dsq_tail: Vec<u8>,
}

#[cfg(unix)]
fn parse_fasta_pread_slice(
    f: &std::fs::File,
    start: u64,
    end: u64,
    alph: Alphabet,
    path: &str,
) -> Result<ChunkPart, SeqError> {
    let inmap = alph.seq_inmap();
    let span = (end - start) as usize;
    let mut names = Vec::new();
    let mut descs = Vec::new();
    let mut len = Vec::new();
    let mut dsq_tail = Vec::with_capacity(span);
    let mut io_buf = vec![0u8; 256 * 1024];
    let mut hdr = Vec::with_capacity(256);

    let mut cursor = start;
    let mut in_header = false;
    let mut have_rec = false;
    let mut cur_len = 0usize;
    let mut at_line_start = true;

    while cursor < end {
        let want = (end - cursor).min(io_buf.len() as u64) as usize;
        pread_exact_at(f, &mut io_buf[..want], cursor, path)?;
        cursor += want as u64;
        let mut i = 0usize;
        while i < want {
            if in_header {
                match io_buf[i..want].iter().position(|&c| c == b'\n') {
                    Some(p) => {
                        hdr.extend_from_slice(&io_buf[i..i + p]);
                        let (nm, ds) = parse_header(&hdr);
                        if nm.is_empty() {
                            return Err(SeqError(format!(
                                "Parse failed (sequence file {path}): empty FASTA name"
                            )));
                        }
                        names.push(nm);
                        descs.push(ds);
                        hdr.clear();
                        in_header = false;
                        have_rec = true;
                        cur_len = 0;
                        at_line_start = true;
                        i += p + 1;
                    }
                    None => {
                        hdr.extend_from_slice(&io_buf[i..want]);
                        i = want;
                    }
                }
                continue;
            }
            if !have_rec {
                while i < want && io_buf[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= want {
                    break;
                }
                if io_buf[i] != b'>' {
                    return Err(SeqError(format!(
                        "Parse failed (sequence file {path}): expected FASTA '>'"
                    )));
                }
                i += 1;
                in_header = true;
                continue;
            }
            while i < want {
                let c = io_buf[i];
                if c == b'>' && at_line_start {
                    len.push(cur_len);
                    dsq_tail.push(SENTINEL);
                    have_rec = false;
                    in_header = true;
                    i += 1;
                    break;
                }
                let x = inmap[c as usize];
                if x < 128 {
                    dsq_tail.push(x);
                    cur_len += 1;
                    at_line_start = false;
                } else if x == IGNORED {
                    if c == b'\n' {
                        at_line_start = true;
                    }
                } else {
                    debug_assert!(x == ILLEGAL);
                    return Err(SeqError(format!(
                        "Parse failed (sequence file {path}): illegal character '{}' (0x{:02x}) for {} alphabet",
                        c as char, c, alph.hmm_label()
                    )));
                }
                i += 1;
            }
        }
    }

    if in_header {
        let (nm, ds) = parse_header(&hdr);
        if nm.is_empty() {
            return Err(SeqError(format!(
                "Parse failed (sequence file {path}): empty FASTA name"
            )));
        }
        names.push(nm);
        descs.push(ds);
        len.push(0);
        dsq_tail.push(SENTINEL);
    } else if have_rec {
        len.push(cur_len);
        dsq_tail.push(SENTINEL);
    }

    Ok(ChunkPart { names, descs, len, dsq_tail })
}

/// Fast multi-threaded `pread` FASTA reader for uncompressed regular files (<= 512 MB).
/// Streams directly from disk in 256 KiB per-worker chunks (zero full-file buffer copy),
/// fails closed on truncation, and falls back cleanly to streaming `FastaReader` for `.gz`,
/// FIFOs, stdin `-`, or huge files.
pub fn read_all_fast(path: &str, alph: Alphabet, nthreads: usize) -> Result<SeqBatch, SeqError> {
    if path == "-" || path.ends_with(".gz") {
        return read_all(path, alph);
    }
    #[cfg(not(unix))]
    {
        let _ = nthreads;
        return read_all(path, alph);
    }
    #[cfg(unix)]
    {
        let f = std::fs::File::open(path)
            .map_err(|e| SeqError(format!("Failed to open sequence file {path}: {e}")))?;
        let meta = f
            .metadata()
            .map_err(|e| SeqError(format!("Failed to stat sequence file {path}: {e}")))?;
        let file_len = meta.len();
        if !meta.is_file() || file_len > 512 * 1024 * 1024 || file_len < 1024 * 1024 || nthreads <= 1 {
            return read_all(path, alph);
        }
        // Check gzip magic on the already-opened descriptor (no double-open on regular file).
        let mut magic = [0u8; 2];
        pread_exact_at(&f, &mut magic, 0, path)?;
        if magic == [0x1f, 0x8b] {
            return read_all(path, alph);
        }

        // Skip leading whitespace and verify first '>' record marker.
        let mut first_pos = 0u64;
        let mut head_buf = [0u8; 4096];
        let mut found_gt = false;
        while first_pos < file_len {
            let want = (file_len - first_pos).min(head_buf.len() as u64) as usize;
            pread_exact_at(&f, &mut head_buf[..want], first_pos, path)?;
            let mut idx = 0usize;
            while idx < want && head_buf[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx < want {
                if head_buf[idx] != b'>' {
                    return Err(SeqError(format!(
                        "Parse failed (sequence file {path}): expected FASTA '>'"
                    )));
                }
                first_pos += idx as u64;
                found_gt = true;
                break;
            }
            first_pos += want as u64;
        }
        if !found_gt {
            return Err(SeqError(format!("Sequence file {path} is empty?")));
        }

        let workers = nthreads.min(16).max(1);
        let span = file_len - first_pos;
        let mut bounds: Vec<u64> = Vec::with_capacity(workers + 1);
        bounds.push(first_pos);
        for w in 1..workers {
            let target = first_pos + (span * w as u64) / (workers as u64);
            let b = find_next_record_start(&f, file_len, target, path)?;
            if b > *bounds.last().unwrap() && b < file_len {
                bounds.push(b);
            }
        }
        bounds.push(file_len);

        // Single huge contig (e.g. single chromosome): parallelize digitization across pread chunks!
        if bounds.len() == 2 {
            // Locate end of the single header line
            let mut h_cur = first_pos + 1;
            let mut hdr = Vec::with_capacity(256);
            let mut body_start = file_len;
            'hdr: while h_cur < file_len {
                let want = (file_len - h_cur).min(head_buf.len() as u64) as usize;
                pread_exact_at(&f, &mut head_buf[..want], h_cur, path)?;
                if let Some(nl) = head_buf[..want].iter().position(|&c| c == b'\n') {
                    hdr.extend_from_slice(&head_buf[..nl]);
                    body_start = h_cur + nl as u64 + 1;
                    break 'hdr;
                }
                hdr.extend_from_slice(&head_buf[..want]);
                h_cur += want as u64;
            }
            let (nm, ds) = parse_header(&hdr);
            if nm.is_empty() {
                return Err(SeqError(format!(
                    "Parse failed (sequence file {path}): empty FASTA name"
                )));
            }
            let body_len = file_len.saturating_sub(body_start);
            let inmap = alph.seq_inmap();
            let f_ref = &f;
            let parts: Vec<Result<Vec<u8>, SeqError>> = std::thread::scope(|sc| {
                let mut hs = Vec::with_capacity(workers);
                for w in 0..workers {
                    let s0 = body_start + (body_len * w as u64) / (workers as u64);
                    let s1 = body_start + (body_len * (w + 1) as u64) / (workers as u64);
                    if s0 >= s1 {
                        continue;
                    }
                    hs.push(sc.spawn(move || {
                        let mut out = Vec::with_capacity((s1 - s0) as usize);
                        let mut buf = vec![0u8; 256 * 1024];
                        let mut cur = s0;
                        while cur < s1 {
                            let want = (s1 - cur).min(buf.len() as u64) as usize;
                            pread_exact_at(f_ref, &mut buf[..want], cur, path)?;
                            cur += want as u64;
                            for &c in &buf[..want] {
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
                        }
                        Ok(out)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut ok_parts = Vec::with_capacity(parts.len());
            let mut total_res = 0usize;
            for p in parts {
                let v = p?;
                total_res += v.len();
                ok_parts.push(v);
            }
            let mut dsq = Vec::with_capacity(total_res + 2);
            dsq.push(SENTINEL);
            for v in ok_parts {
                dsq.extend_from_slice(&v);
            }
            dsq.push(SENTINEL);
            return Ok(SeqBatch {
                alph,
                names: vec![nm],
                descs: vec![ds],
                off: vec![0],
                len: vec![total_res],
                dsq,
                first_index: 0,
            });
        }

        // Multi-record parallel pread across aligned spans
        let f_ref = &f;
        let parts_res: Vec<Result<ChunkPart, SeqError>> = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(bounds.len() - 1);
            for w in 0..(bounds.len() - 1) {
                let s0 = bounds[w];
                let s1 = bounds[w + 1];
                hs.push(sc.spawn(move || parse_fasta_pread_slice(f_ref, s0, s1, alph, path)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut parts = Vec::with_capacity(parts_res.len());
        let mut total_nrec = 0usize;
        let mut total_dsq = 1usize; // leading SENTINEL
        for pr in parts_res {
            let p = pr?;
            total_nrec += p.len.len();
            total_dsq += p.dsq_tail.len();
            parts.push(p);
        }

        let mut names = Vec::with_capacity(total_nrec);
        let mut descs = Vec::with_capacity(total_nrec);
        let mut off = Vec::with_capacity(total_nrec);
        let mut len = Vec::with_capacity(total_nrec);
        let mut dsq = Vec::with_capacity(total_dsq);
        dsq.push(SENTINEL);

        for mut p in parts {
            let base = dsq.len() - 1;
            let mut rel = 0usize;
            for &l in &p.len {
                off.push(base + rel);
                len.push(l);
                rel += l + 1;
            }
            names.append(&mut p.names);
            descs.append(&mut p.descs);
            dsq.extend_from_slice(&p.dsq_tail);
            // `p.dsq_tail` is dropped immediately here before moving to the next chunk.
        }

        Ok(SeqBatch { alph, names, descs, off, len, dsq, first_index: 0 })
    }
}

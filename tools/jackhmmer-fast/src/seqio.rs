//! Streaming FASTA reader producing digitized sequence batches with Easel-compatible parsing.
//! Supports plain FASTA, gzip-compressed FASTA (.gz or gzip magic bytes), and '-' (stdin).
//!
//! A batch stores residues contiguously with shared sentinels:
//! `S r1..rL S r1..rL S ...`, so sequence i occupies `dsq[off[i] ..= off[i]+len[i]+1]`
//! and is directly usable as a 1-indexed HMMER `dsq`.

use crate::alphabet::{IGNORED, ILLEGAL, SENTINEL, SEQ_INMAP};
use crate::gzip::GzipReader;
use std::io::{Cursor, Read};
#[cfg(unix)]
use std::os::unix::fs::FileExt;

#[derive(Default, Clone, Debug)]
pub struct SeqBatch {
    pub names: Vec<String>,
    pub descs: Vec<String>,
    pub off: Vec<usize>,
    pub len: Vec<usize>,
    pub dsq: Vec<u8>,
    /// index of the first sequence of this batch within the whole file
    pub first_index: usize,
    /// Optional flat UTF-8 arenas populated by `read_batch_compact` / parallel `pread` DB reader
    /// (avoids ~1.15M `String` heap allocations on Swiss-Prot while keeping `pub names`/`descs` intact).
    pub(crate) flat_names: Vec<u8>,
    pub(crate) flat_names_off: Vec<usize>,
    pub(crate) flat_descs: Vec<u8>,
    pub(crate) flat_descs_off: Vec<usize>,
}

impl SeqBatch {
    pub fn n(&self) -> usize {
        self.len.len()
    }
    /// Sequence name slice (works for both standard `Vec<String>` and compact flat-arena batches).
    #[inline]
    pub(crate) fn name_str(&self, i: usize) -> &str {
        if !self.flat_names_off.is_empty() {
            let s = self.flat_names_off[i];
            let e = self.flat_names_off[i + 1];
            // SAFETY: only valid UTF-8 (via from_utf8_lossy or ASCII slice) is pushed into `flat_names`.
            unsafe { std::str::from_utf8_unchecked(&self.flat_names[s..e]) }
        } else {
            self.names[i].as_str()
        }
    }
    /// Sequence description slice (works for both standard `Vec<String>` and compact flat-arena batches).
    #[inline]
    pub(crate) fn desc_str(&self, i: usize) -> &str {
        if !self.flat_descs_off.is_empty() {
            let s = self.flat_descs_off[i];
            let e = self.flat_descs_off[i + 1];
            // SAFETY: only valid UTF-8 (via from_utf8_lossy or ASCII slice) is pushed into `flat_descs`.
            unsafe { std::str::from_utf8_unchecked(&self.flat_descs[s..e]) }
        } else {
            self.descs[i].as_str()
        }
    }
    /// 1-indexed digital sequence with sentinels at 0 and L+1.
    #[inline]
    pub fn dsq(&self, i: usize) -> &[u8] {
        &self.dsq[self.off[i]..self.off[i] + self.len[i] + 2]
    }
    pub fn residues(&self) -> usize {
        self.len.iter().sum()
    }
    fn clear(&mut self) {
        self.names.clear();
        self.descs.clear();
        self.off.clear();
        self.len.clear();
        self.dsq.clear();
        self.dsq.push(SENTINEL);
        self.flat_names.clear();
        self.flat_names_off.clear();
        self.flat_descs.clear();
        self.flat_descs_off.clear();
    }
    fn clear_compact(&mut self) {
        self.clear();
        self.flat_names_off.push(0);
        self.flat_descs_off.push(0);
    }
}

pub struct FastaReader {
    src: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    eof: bool,
    pub path: String,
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
    pub fn open(path: &str) -> Result<Self, SeqError> {
        let raw: Box<dyn Read + Send> = if path == "-" {
            Box::new(std::io::stdin())
        } else {
            let f = std::fs::File::open(path)
                .map_err(|e| SeqError(format!("Failed to open sequence file {path}: {e}")))?;
            Box::new(f)
        };
        Self::from_reader(raw, path)
    }

    pub(crate) fn from_file(file: std::fs::File, path: &str) -> Result<Self, SeqError> {
        Self::from_reader(Box::new(file), path)
    }

    fn from_reader(mut raw: Box<dyn Read + Send>, path: &str) -> Result<Self, SeqError> {
        // Peek first 2 bytes to auto-detect gzip magic (0x1f 0x8b)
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
        if self.fill()? {
            Ok(Some(self.buf[self.pos]))
        } else {
            Ok(None)
        }
    }

    /// Read sequences into `batch` until at least `max_res` residues or `max_seqs` sequences.
    /// Returns false when the file is exhausted and nothing was read.
    pub fn read_batch(&mut self, batch: &mut SeqBatch, max_res: usize, max_seqs: usize) -> Result<bool, SeqError> {
        self.read_batch_inner(batch, max_res, max_seqs, false)
    }

    /// Compact variant for internal `SeqDb` streaming: stores names & descriptions in flat UTF-8
    /// byte arenas (0 per-sequence `String` heap allocations).
    pub(crate) fn read_batch_compact(
        &mut self,
        batch: &mut SeqBatch,
        max_res: usize,
        max_seqs: usize,
    ) -> Result<bool, SeqError> {
        self.read_batch_inner(batch, max_res, max_seqs, true)
    }

    fn read_batch_inner(
        &mut self,
        batch: &mut SeqBatch,
        max_res: usize,
        max_seqs: usize,
        compact: bool,
    ) -> Result<bool, SeqError> {
        if compact {
            batch.clear_compact();
        } else {
            batch.clear();
        }
        batch.first_index = self.nread;
        let mut nres = 0usize;
        let mut hdr: Vec<u8> = Vec::with_capacity(128);
        const MAX_COMPACT_META_BYTES: usize = 64 * 1024 * 1024;
        loop {
            if batch.n() >= max_seqs
                || nres >= max_res
                || (compact
                    && batch.n() > 0
                    && batch.flat_names.len() + batch.flat_descs.len() >= MAX_COMPACT_META_BYTES)
            {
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
                        if c == b'\n' {
                            self.line += 1;
                        }
                        self.pos += 1;
                    }
                    Some(b'>') => {
                        self.pos += 1;
                        break;
                    }
                    Some(c) => {
                        return Err(SeqError(format!(
                            "Parse failed (sequence file {}):\nLine {}: unexpected char {}; expected FASTA to start with >",
                            self.path, self.line, c as char
                        )))
                    }
                }
            }
            self.started = true;
            hdr.clear();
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
                        let nl = self.buf[s..e].iter().position(|&c| c == b'\n');
                        match nl {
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
            let (name_b, desc_b) = parse_header_slices(&hdr);
            if name_b.is_empty() {
                return Err(SeqError(format!("Parse failed (sequence file {}):\nLine {}: no FASTA name found", self.path, self.line - 1)));
            }
            let start = batch.dsq.len();
            let mut at_line_start = true;
            loop {
                if !self.fill()? {
                    break;
                }
                let mut i = self.pos;
                let e = self.end;
                let avail = e - i;
                batch.dsq.reserve(avail);
                let mut stop = false;
                let buf = &self.buf[..e];
                while i < e {
                    let c = buf[i];
                    if c == b'>' && at_line_start {
                        stop = true;
                        break;
                    }
                    let x = SEQ_INMAP[c as usize];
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
                        let msg = if c >= 128 {
                            format!("Line {}: non-ASCII character {} in sequence", self.line, c as char)
                        } else {
                            format!("Line {}: illegal character {}", self.line, c as char)
                        };
                        return Err(SeqError(format!("Parse failed (sequence file {}):\n{}", self.path, msg)));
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
            if compact {
                push_utf8_lossy(&mut batch.flat_names, name_b);
                batch.flat_names_off.push(batch.flat_names.len());
                push_utf8_lossy(&mut batch.flat_descs, desc_b);
                batch.flat_descs_off.push(batch.flat_descs.len());
            } else {
                batch.names.push(String::from_utf8_lossy(name_b).into_owned());
                batch.descs.push(String::from_utf8_lossy(desc_b).into_owned());
            }
            nres += l;
            self.nread += 1;
        }
        Ok(batch.n() > 0)
    }
}

#[inline]
fn push_utf8_lossy(dst: &mut Vec<u8>, src: &[u8]) {
    if src.is_ascii() {
        dst.extend_from_slice(src);
    } else {
        dst.extend_from_slice(String::from_utf8_lossy(src).as_bytes());
    }
}

/// Easel header_fasta(): name = up to first whitespace; desc = rest of line after
/// spaces/tabs, cut at CR or ctrl-A.
#[inline]
fn parse_header_slices(h: &[u8]) -> (&[u8], &[u8]) {
    let mut i = 0;
    while i < h.len() && (h[i] == b' ' || h[i] == b'\t') {
        i += 1;
    }
    let ns = i;
    while i < h.len() && !h[i].is_ascii_whitespace() {
        i += 1;
    }
    let name = &h[ns..i];
    while i < h.len() && (h[i] == b' ' || h[i] == b'\t') {
        i += 1;
    }
    let ds = i;
    while i < h.len() && h[i] != b'\r' && h[i] != 1 && h[i] != b'\n' {
        i += 1;
    }
    (name, &h[ds..i])
}

#[cfg(unix)]
#[inline]
fn read_at_retry(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    loop {
        match file.read_at(buf, offset) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

#[cfg(unix)]
fn find_next_fasta_header(file: &std::fs::File, start_pos: u64, file_len: u64, path: &str) -> Result<u64, SeqError> {
    if start_pos >= file_len {
        return Ok(file_len);
    }
    let mut cursor = start_pos.saturating_sub(1);
    let mut buf = [0u8; 64 * 1024];
    let mut prev_nl = false;
    while cursor < file_len {
        let want = ((file_len - cursor) as usize).min(buf.len());
        let n = read_at_retry(file, &mut buf[..want], cursor)
            .map_err(|e| SeqError(format!("{path}: read error: {e}")))?;
        if n == 0 {
            return Err(SeqError(format!("{path}: unexpected EOF during parallel FASTA scan")));
        }
        for i in 0..n {
            let b = buf[i];
            if prev_nl && b == b'>' {
                return Ok(cursor + i as u64);
            }
            prev_nl = b == b'\n';
        }
        cursor += n as u64;
    }
    Ok(file_len)
}

#[cfg(unix)]
fn parse_fasta_range_compact(
    file: &std::fs::File,
    start: u64,
    end: u64,
    path: &str,
) -> Result<SeqBatch, SeqError> {
    let mut batch = SeqBatch::default();
    batch.clear_compact();
    let span = (end - start) as usize;
    batch.dsq.reserve((span * 4 / 5).max(1024));
    let mut raw = vec![0u8; 256 * 1024];
    let mut hdr = Vec::with_capacity(128);
    let mut cursor = start;
    let mut pos = 0usize;
    let mut filled = 0usize;

    let refill = |cursor: &mut u64, pos: &mut usize, filled: &mut usize, raw: &mut [u8]| -> Result<bool, SeqError> {
        if *pos < *filled {
            return Ok(true);
        }
        if *cursor >= end {
            return Ok(false);
        }
        let want = ((end - *cursor) as usize).min(raw.len());
        let n = read_at_retry(file, &mut raw[..want], *cursor)
            .map_err(|e| SeqError(format!("{path}: read error: {e}")))?;
        if n == 0 {
            return Err(SeqError(format!("{path}: unexpected EOF during parallel FASTA parse")));
        }
        *cursor += n as u64;
        *pos = 0;
        *filled = n;
        Ok(true)
    };

    loop {
        // Skip leading whitespace before '>'
        let mut found_hdr = false;
        while refill(&mut cursor, &mut pos, &mut filled, &mut raw)? {
            let c = raw[pos];
            if c.is_ascii_whitespace() {
                pos += 1;
            } else if c == b'>' {
                pos += 1;
                found_hdr = true;
                break;
            } else {
                return Err(SeqError(format!(
                    "Parse failed (sequence file {path}): unexpected char {}; expected FASTA to start with >",
                    c as char
                )));
            }
        }
        if !found_hdr {
            break;
        }
        hdr.clear();
        while refill(&mut cursor, &mut pos, &mut filled, &mut raw)? {
            if let Some(rel) = raw[pos..filled].iter().position(|&b| b == b'\n') {
                hdr.extend_from_slice(&raw[pos..pos + rel]);
                pos += rel + 1;
                break;
            } else {
                hdr.extend_from_slice(&raw[pos..filled]);
                pos = filled;
            }
        }
        let (name_b, desc_b) = parse_header_slices(&hdr);
        if name_b.is_empty() {
            return Err(SeqError(format!("Parse failed (sequence file {path}): no FASTA name found")));
        }
        let seq_start = batch.dsq.len();
        let mut at_line_start = true;
        while refill(&mut cursor, &mut pos, &mut filled, &mut raw)? {
            let mut i = pos;
            let e = filled;
            batch.dsq.reserve(e - i);
            let mut stop = false;
            while i < e {
                let c = raw[i];
                if c == b'>' && at_line_start {
                    stop = true;
                    break;
                }
                let x = SEQ_INMAP[c as usize];
                if x < 128 {
                    batch.dsq.push(x);
                    at_line_start = false;
                } else if x == IGNORED {
                    if c == b'\n' {
                        at_line_start = true;
                    }
                } else {
                    let msg = if c >= 128 {
                        format!("non-ASCII character {} in sequence", c as char)
                    } else {
                        format!("illegal character {}", c as char)
                    };
                    return Err(SeqError(format!("Parse failed (sequence file {path}): {msg}")));
                }
                i += 1;
            }
            pos = i;
            if stop {
                break;
            }
        }
        let l = batch.dsq.len() - seq_start;
        batch.dsq.push(SENTINEL);
        batch.off.push(seq_start - 1);
        batch.len.push(l);
        push_utf8_lossy(&mut batch.flat_names, name_b);
        batch.flat_names_off.push(batch.flat_names.len());
        push_utf8_lossy(&mut batch.flat_descs, desc_b);
        batch.flat_descs_off.push(batch.flat_descs.len());
    }
    Ok(batch)
}

/// Parallel `pread` plain-FASTA database reader operating on an already-opened `File` whose
/// `file_len` comes strictly from `fstat` (`file.metadata()?.len()`) on that open descriptor.
/// Because `pread` never moves the file offset, returning `Ok(false)` leaves `file` at offset 0
/// ready for `FastaReader::from_file` with zero path re-stat or re-open TOCTOU.
pub(crate) fn try_read_plain_fasta_parallel_file(
    file: &std::fs::File,
    path: &str,
    batch_res: usize,
    threads: usize,
    mut on_batch: impl FnMut(SeqBatch),
) -> Result<bool, SeqError> {
    #[cfg(not(unix))]
    {
        let _ = (file, path, batch_res, threads, &mut on_batch);
        return Ok(false);
    }
    #[cfg(unix)]
    {
        if threads <= 1 || path.ends_with(".gz") {
            return Ok(false);
        }
        let meta = file
            .metadata()
            .map_err(|e| SeqError(format!("Failed to stat open sequence file {path}: {e}")))?;
        let file_len = meta.len();
        if !meta.is_file() || file_len < 2 * 1024 * 1024 {
            return Ok(false);
        }
        let mut probe = [0u8; 4096];
        let pn = read_at_retry(file, &mut probe, 0)
            .map_err(|e| SeqError(format!("{path}: read error: {e}")))?;
        if pn == 0 || (pn >= 2 && probe[0] == 0x1f && probe[1] == 0x8b) {
            return Ok(false);
        }
        if probe[..pn].iter().copied().find(|b| !b.is_ascii_whitespace()) != Some(b'>') {
            return Ok(false);
        }

        // Partition file into ~batch_res byte windows to bound transient merge memory.
        let win_bytes = batch_res.clamp(4 * 1024 * 1024, 64 * 1024 * 1024) as u64;
        let mut win_start = 0u64;
        let mut seq_index = 0usize;
        let n_workers = threads.min(16);

        while win_start < file_len {
            let raw_end = (win_start + win_bytes).min(file_len);
            let win_end = if raw_end >= file_len {
                file_len
            } else {
                find_next_fasta_header(file, raw_end, file_len, path)?
            };
            let span = win_end - win_start;
            if span == 0 {
                break;
            }
            let n_parts = n_workers.min(((span / (512 * 1024)) as usize).max(1));
            let mut bounds = Vec::with_capacity(n_parts + 1);
            bounds.push(win_start);
            for p in 1..n_parts {
                let target = win_start + (span * p as u64) / n_parts as u64;
                let prev = *bounds.last().unwrap();
                let b = if target <= prev {
                    prev
                } else {
                    find_next_fasta_header(file, target, win_end, path)?
                };
                if b > prev && b < win_end {
                    bounds.push(b);
                }
            }
            if *bounds.last().unwrap() < win_end {
                bounds.push(win_end);
            }
            let ranges: Vec<(u64, u64)> = bounds
                .windows(2)
                .filter(|w| w[1] > w[0])
                .map(|w| (w[0], w[1]))
                .collect();

            let parts: Vec<Result<SeqBatch, SeqError>> = std::thread::scope(|sc| {
                let mut hs = Vec::with_capacity(ranges.len());
                for (s, e) in ranges {
                    hs.push(sc.spawn(move || parse_fasta_range_compact(file, s, e, path)));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });

            // Merge sub-batches into one contiguous compact SeqBatch preserving exact sequence order
            let mut sub_batches: Vec<SeqBatch> = Vec::with_capacity(parts.len());
            for r in parts {
                sub_batches.push(r?);
            }
            if sub_batches.len() == 1 {
                let mut b = sub_batches.pop().unwrap();
                if b.n() > 0 {
                    b.first_index = seq_index;
                    seq_index += b.n();
                    on_batch(b);
                }
            } else {
                let tot_n: usize = sub_batches.iter().map(|b| b.n()).sum();
                if tot_n > 0 {
                    let tot_dsq: usize = sub_batches.iter().map(|b| b.dsq.len().saturating_sub(1)).sum::<usize>() + 1;
                    let tot_fn: usize = sub_batches.iter().map(|b| b.flat_names.len()).sum();
                    let tot_fd: usize = sub_batches.iter().map(|b| b.flat_descs.len()).sum();
                    let mut merged = SeqBatch {
                        names: Vec::new(),
                        descs: Vec::new(),
                        off: Vec::with_capacity(tot_n),
                        len: Vec::with_capacity(tot_n),
                        dsq: Vec::with_capacity(tot_dsq),
                        first_index: seq_index,
                        flat_names: Vec::with_capacity(tot_fn),
                        flat_names_off: Vec::with_capacity(tot_n + 1),
                        flat_descs: Vec::with_capacity(tot_fd),
                        flat_descs_off: Vec::with_capacity(tot_n + 1),
                    };
                    merged.dsq.push(SENTINEL);
                    merged.flat_names_off.push(0);
                    merged.flat_descs_off.push(0);
                    for sb in sub_batches {
                        if sb.n() == 0 {
                            continue;
                        }
                        let dsq_base = merged.dsq.len() - 1;
                        let fn_base = merged.flat_names.len();
                        let fd_base = merged.flat_descs.len();
                        merged.dsq.extend_from_slice(&sb.dsq[1..]);
                        for &o in &sb.off {
                            merged.off.push(dsq_base + o);
                        }
                        merged.len.extend_from_slice(&sb.len);
                        merged.flat_names.extend_from_slice(&sb.flat_names);
                        for &o in &sb.flat_names_off[1..] {
                            merged.flat_names_off.push(fn_base + o);
                        }
                        merged.flat_descs.extend_from_slice(&sb.flat_descs);
                        for &o in &sb.flat_descs_off[1..] {
                            merged.flat_descs_off.push(fd_base + o);
                        }
                    }
                    seq_index += merged.n();
                    on_batch(merged);
                }
            }
            win_start = win_end;
        }
        if seq_index == 0 {
            return Err(SeqError(format!("Sequence file {path} is empty?")));
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_arena_offsets_do_not_wrap_past_4gib() {
        // Verify compact arena offset storage is 64-bit (`usize`) on 64-bit targets and
        // preserves monotonic endpoints past `u32::MAX` without allocating 4 GiB.
        assert!(std::mem::size_of::<usize>() >= 8);
        let base: usize = (u32::MAX as usize) - 512;
        let next_end: usize = base.checked_add(1024).expect("usize addition across 4 GiB");
        assert!(next_end > u32::MAX as usize);

        let mut b = SeqBatch::default();
        b.clear_compact();
        b.flat_names_off.push(next_end);
        b.flat_descs_off.push(next_end);
        assert_eq!(b.flat_names_off[1], (u32::MAX as usize) + 512);
        assert_eq!(b.flat_descs_off[1], (u32::MAX as usize) + 512);
        assert!(b.flat_descs_off[1] > b.flat_descs_off[0]);
    }

    #[test]
    fn compact_batch_flushes_before_huge_metadata_accumulates() {
        // Construct an in-memory FASTA with tiny 9-residue sequences and large descriptions,
        // verifying every record is recovered cleanly across compact batches.
        let desc = "D".repeat(4096);
        let mut fasta = Vec::with_capacity(400 * 4120);
        for i in 0..400usize {
            fasta.extend_from_slice(format!(">p{i:04} {desc}\nACDEFGHIK\n").as_bytes());
        }
        let mut rdr = FastaReader::from_reader(Box::new(Cursor::new(fasta)), "mem.fa").unwrap();
        let mut total = 0usize;
        let mut batch = SeqBatch::default();
        while rdr.read_batch_compact(&mut batch, 40_000_000, usize::MAX).unwrap() {
            for i in 0..batch.n() {
                assert_eq!(batch.name_str(i), format!("p{:04}", total + i));
                assert_eq!(batch.desc_str(i).len(), 4096);
                assert_eq!(batch.len[i], 9);
            }
            total += batch.n();
        }
        assert_eq!(total, 400);
    }

    #[cfg(unix)]
    #[test]
    fn parallel_reader_uses_open_fd_fstat_not_replaced_path() {
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!(
            "jackhmmer_fstat_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("db.fa");
        let tmp_path = dir.join("db.fa.new");

        // Build >2 MiB file A (3000 records) and larger file B (3600 records)
        let seq = "ACDEFGHIKLMNPQRSTVWY".repeat(38); // 760 aa
        let write_fa = |p: &std::path::Path, n: usize| {
            let mut f = std::fs::File::create(p).unwrap();
            for i in 0..n {
                writeln!(f, ">seq_{i:05} test record {i}\n{seq}").unwrap();
            }
            f.flush().unwrap();
        };
        write_fa(&db_path, 3000);
        write_fa(&tmp_path, 3600);

        // Open file B (3600 records, >2 MiB), then atomically replace `db_path` via rename with
        // a smaller inode (100 records) while `open_b` stays open, proving
        // `try_read_plain_fasta_parallel_file` reads the opened fd (3600 records) via fstat
        // rather than re-statting or re-opening `db_path`.
        let open_b = std::fs::File::open(&tmp_path).unwrap();
        std::fs::rename(&tmp_path, &db_path).unwrap();
        let small_tmp = dir.join("db.fa.small");
        write_fa(&small_tmp, 100);
        std::fs::rename(&small_tmp, &db_path).unwrap();

        let mut seen = 0usize;
        let mut last_name = String::new();
        let used = try_read_plain_fasta_parallel_file(
            &open_b,
            db_path.to_str().unwrap(),
            1_000_000,
            4,
            |b| {
                if b.n() > 0 {
                    last_name = b.name_str(b.n() - 1).to_string();
                }
                seen += b.n();
            },
        )
        .unwrap();
        assert!(used, "expected parallel pread path on >2 MiB regular file");
        assert_eq!(seen, 3600, "must read all 3600 records of the open fd, not path size");
        assert_eq!(last_name, "seq_03599");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Read a whole FASTA file into one batch (used for query sets).
pub fn read_all(path: &str) -> Result<SeqBatch, SeqError> {
    let mut r = FastaReader::open(path)?;
    let mut b = SeqBatch::default();
    r.read_batch(&mut b, usize::MAX, usize::MAX)?;
    Ok(b)
}

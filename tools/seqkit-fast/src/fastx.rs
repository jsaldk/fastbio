use memchr::{memchr, memmem};
use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::io::Read;
use std::ops::Deref;
use std::sync::Arc;

pub const DEFAULT_CHUNK_BYTES: usize = 1024 * 1024;
const READ_BUF_BYTES: usize = 512 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Fasta,
    Fastq,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct Record {
    pub name: Vec<u8>,
    pub seq: Vec<u8>,
    pub qual: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug)]
pub struct RecordRef<'a> {
    pub name: &'a [u8],
    pub seq: &'a [u8],
    pub qual: Option<&'a [u8]>,
}

pub enum ChunkData {
    Owned(Vec<u8>),
    Mmap {
        map: Arc<Mmap>,
        start: usize,
        end: usize,
    },
}

impl ChunkData {
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            ChunkData::Owned(v) => v.as_slice(),
            ChunkData::Mmap { map, start, end } => &map[*start..*end],
        }
    }

    #[inline(always)]
    pub fn into_owned_vec(self) -> Option<Vec<u8>> {
        match self {
            ChunkData::Owned(v) => Some(v),
            ChunkData::Mmap { .. } => None,
        }
    }
}

impl Deref for ChunkData {
    type Target = [u8];

    #[inline(always)]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

pub struct RawChunk {
    pub id: u64,
    pub format: Format,
    pub data: ChunkData,
}

#[inline(always)]
fn strip_cr(s: &[u8]) -> &[u8] {
    if let Some(&b'\r') = s.last() {
        &s[..s.len() - 1]
    } else {
        s
    }
}

pub type MmapChunks = (Arc<Mmap>, Format, Vec<(usize, usize)>);

/// Try to memory-map a plain regular non-gzip file and precompute safe chunk ranges.
/// Returns Ok(None) for stdin, gzip files, small files, non-regular files, or ambiguous boundaries
/// so callers seamlessly fall back to streaming `FastxChunkReader`.
pub fn open_mmap_chunks(
    path: &str,
    target_chunk_bytes: usize,
) -> Result<Option<MmapChunks>, String> {
    if path == "-" {
        return Ok(None);
    }
    let meta = std::fs::metadata(path).map_err(|e| format!("open {}: {}", path, e))?;
    if !meta.is_file() || meta.len() < 64 * 1024 {
        return Ok(None);
    }
    let f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    // SAFETY: read-only mapping of an immutable regular input file for the duration of the command.
    let map = match unsafe { MmapOptions::new().map(&f) } {
        Ok(m) => m,
        Err(_) => return Ok(None),
    };
    let buf: &[u8] = &map;
    if buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b {
        return Ok(None);
    }
    let mut pos = 0usize;
    while pos < buf.len() && matches!(buf[pos], b'\n' | b'\r' | b' ' | b'\t') {
        pos += 1;
    }
    if pos >= buf.len() {
        return Ok(None);
    }
    let format = match buf[pos] {
        b'>' => Format::Fasta,
        b'@' => Format::Fastq,
        _ => return Ok(None),
    };

    let mut ranges = Vec::with_capacity(buf.len() / target_chunk_bytes + 2);
    match format {
        Format::Fastq => {
            while pos < buf.len() {
                while pos < buf.len() && (buf[pos] == b'\n' || buf[pos] == b'\r') {
                    pos += 1;
                }
                if pos >= buf.len() {
                    break;
                }
                if buf[pos] != b'@' {
                    return Ok(None);
                }
                let cut = match FastxChunkReader::<&[u8]>::fast_fastq_cut(
                    buf,
                    pos,
                    target_chunk_bytes,
                    true,
                ) {
                    Some(c) if c > pos => c,
                    _ => return Ok(None),
                };
                ranges.push((pos, cut));
                pos = cut;
            }
        }
        Format::Fasta => {
            while pos < buf.len() {
                while pos < buf.len() && (buf[pos] == b'\n' || buf[pos] == b'\r') {
                    pos += 1;
                }
                if pos >= buf.len() {
                    break;
                }
                if buf[pos] != b'>' {
                    return Ok(None);
                }
                let cut = if buf.len() - pos <= target_chunk_bytes {
                    buf.len()
                } else {
                    let search_from = pos + target_chunk_bytes;
                    match memmem::find(&buf[search_from..], b"\n>") {
                        Some(rel) => search_from + rel + 1,
                        None => buf.len(),
                    }
                };
                ranges.push((pos, cut));
                pos = cut;
            }
        }
        Format::Unknown => return Ok(None),
    }

    if ranges.is_empty() {
        return Ok(None);
    }
    Ok(Some((Arc::new(map), format, ranges)))
}

/// Unconditional memchr(b'\n') streaming chunk reader for FASTA and FASTQ.
/// Never performs speculative fixed-length skipping; validates FASTQ record
/// framing strictly at record boundaries so truncated or mismatched reads
/// always fail immediately.
pub struct FastxChunkReader<R: Read> {
    reader: R,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    pub format: Format,
    next_id: u64,
    target_chunk_bytes: usize,
}

impl<R: Read> FastxChunkReader<R> {
    pub fn new(reader: R) -> Self {
        Self::with_chunk_size(reader, DEFAULT_CHUNK_BYTES)
    }

    pub fn with_chunk_size(reader: R, target_chunk_bytes: usize) -> Self {
        Self {
            reader,
            buf: Vec::with_capacity(target_chunk_bytes + READ_BUF_BYTES),
            pos: 0,
            eof: false,
            format: Format::Unknown,
            next_id: 0,
            target_chunk_bytes,
        }
    }

    fn fill_until(&mut self, min_avail: usize) -> Result<(), String> {
        if self.pos > 0 {
            let rem = self.buf.len() - self.pos;
            if rem > 0 {
                self.buf.copy_within(self.pos.., 0);
            }
            self.buf.truncate(rem);
            self.pos = 0;
        }
        while !self.eof && (self.buf.len() - self.pos) < min_avail {
            let old_len = self.buf.len();
            self.buf.resize(old_len + READ_BUF_BYTES, 0);
            match self.reader.read(&mut self.buf[old_len..]) {
                Ok(0) => {
                    self.buf.truncate(old_len);
                    self.eof = true;
                    break;
                }
                Ok(n) => {
                    self.buf.truncate(old_len + n);
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                    self.buf.truncate(old_len);
                    continue;
                }
                Err(e) => {
                    self.buf.truncate(old_len);
                    return Err(format!("read error: {}", e));
                }
            }
        }
        Ok(())
    }

    fn detect_format(&mut self) -> Result<Format, String> {
        if self.format != Format::Unknown {
            return Ok(self.format);
        }
        loop {
            while self.pos < self.buf.len()
                && matches!(self.buf[self.pos], b'\n' | b'\r' | b' ' | b'\t')
            {
                self.pos += 1;
            }
            if self.pos < self.buf.len() {
                let b = self.buf[self.pos];
                self.format = match b {
                    b'>' => Format::Fasta,
                    b'@' => Format::Fastq,
                    _ => return Err(format!("invalid FASTA/FASTQ format: unexpected byte '{}'", b as char)),
                };
                return Ok(self.format);
            }
            if self.eof {
                return Ok(Format::Unknown);
            }
            self.fill_until(READ_BUF_BYTES)?;
        }
    }

    pub fn next_chunk(&mut self) -> Result<Option<RawChunk>, String> {
        self.next_chunk_reuse(Vec::new())
    }

    pub fn next_chunk_reuse(&mut self, reuse: Vec<u8>) -> Result<Option<RawChunk>, String> {
        let fmt = self.detect_format()?;
        if fmt == Format::Unknown {
            return Ok(None);
        }

        match fmt {
            Format::Fastq => self.next_fastq_chunk(reuse),
            Format::Fasta => self.next_fasta_chunk(reuse),
            Format::Unknown => Ok(None),
        }
    }

    /// Try to validate one FASTQ record starting at `pos` inside `buf`.
    /// Returns Some(next_pos) if strictly valid (@, seq, +, qual, seq.len()==qual.len()).
    #[inline]
    fn try_one_fastq_record(buf: &[u8], mut pos: usize, eof: bool) -> Option<usize> {
        while pos < buf.len() && (buf[pos] == b'\n' || buf[pos] == b'\r') {
            pos += 1;
        }
        if pos >= buf.len() {
            return None;
        }
        if buf[pos] != b'@' {
            return None;
        }
        let nl1 = memchr(b'\n', &buf[pos..])?;
        let l2 = pos + nl1 + 1;
        let nl2 = memchr(b'\n', &buf[l2..])?;
        let seq = strip_cr(&buf[l2..l2 + nl2]);
        let l3 = l2 + nl2 + 1;
        if l3 >= buf.len() || buf[l3] != b'+' {
            return None;
        }
        let nl3 = memchr(b'\n', &buf[l3..])?;
        let l4 = l3 + nl3 + 1;
        let (qual, end) = match memchr(b'\n', &buf[l4..]) {
            Some(nl4) => (strip_cr(&buf[l4..l4 + nl4]), l4 + nl4 + 1),
            None => {
                if eof {
                    if l4 == buf.len() && !seq.is_empty() {
                        return None;
                    }
                    (strip_cr(&buf[l4..]), buf.len())
                } else {
                    return None;
                }
            }
        };
        if qual.len() != seq.len() {
            return None;
        }
        Some(end)
    }

    /// Fast O(1) boundary search near `start + target_chunk_bytes` for well-formed FASTQ.
    /// Avoids scanning every record on the single reader thread while workers still
    /// strictly validate every single record. Falls back to sequential scan on any ambiguity.
    #[inline]
    pub(crate) fn fast_fastq_cut(buf: &[u8], start: usize, target_chunk_bytes: usize, eof: bool) -> Option<usize> {
        let avail = buf.len() - start;
        if avail < target_chunk_bytes {
            if eof && avail > 0 {
                return Some(buf.len());
            }
            return None;
        }
        let search_from = start + target_chunk_bytes - 1;
        let mut cursor = search_from;
        while let Some(rel) = memmem::find(&buf[cursor..], b"\n@") {
            let nl_pos = cursor + rel;
            let cand = nl_pos + 1;
            // Reject candidate if the immediately preceding line starts with '+'
            // (a quality line of a record whose header line wasn't checked).
            let mut prev_nl = nl_pos;
            while prev_nl > start && buf[prev_nl - 1] != b'\n' {
                prev_nl -= 1;
            }
            if buf[prev_nl] == b'+' {
                cursor = cand;
                continue;
            }
            if let Some(end1) = Self::try_one_fastq_record(buf, cand, eof) {
                if end1 == buf.len() && eof {
                    return Some(cand);
                }
                if let Some(_end2) = Self::try_one_fastq_record(buf, end1, eof) {
                    return Some(cand);
                }
            }
            cursor = cand;
        }
        if eof {
            return Some(buf.len());
        }
        None
    }

    fn next_fastq_chunk(&mut self, mut reuse: Vec<u8>) -> Result<Option<RawChunk>, String> {
        // Ensure enough bytes in buffer for a full chunk if available.
        if (self.buf.len() - self.pos) < self.target_chunk_bytes && !self.eof {
            self.fill_until(self.target_chunk_bytes + READ_BUF_BYTES)?;
        }
        // Skip blank lines between records
        loop {
            while self.pos < self.buf.len() && (self.buf[self.pos] == b'\n' || self.buf[self.pos] == b'\r') {
                self.pos += 1;
            }
            if self.pos < self.buf.len() || self.eof {
                break;
            }
            self.fill_until(self.target_chunk_bytes)?;
        }
        if self.pos >= self.buf.len() {
            return Ok(None);
        }

        let mut start = self.pos;

        // Fast path: jump directly to target_chunk_bytes and verify 2 consecutive FASTQ records.
        // Workers still validate every single record strictly and fail fast on any malformed record.
        if self.buf[start] == b'@' {
            if let Some(cut) = Self::fast_fastq_cut(&self.buf, start, self.target_chunk_bytes, self.eof) {
                if cut > start {
                    reuse.clear();
                    reuse.extend_from_slice(&self.buf[start..cut]);
                    self.pos = cut;
                    let id = self.next_id;
                    self.next_id += 1;
                    return Ok(Some(RawChunk {
                        id,
                        format: Format::Fastq,
                        data: ChunkData::Owned(reuse),
                    }));
                }
            }
        }

        // Exact sequential fallback (handles records longer than READ_BUF_BYTES, malformed headers, etc.)
        let mut cur = start;
        let mut last_complete_end = start;

        loop {
            // Skip blank lines between records
            let mut rec_start = cur;
            while rec_start < self.buf.len() && (self.buf[rec_start] == b'\n' || self.buf[rec_start] == b'\r') {
                rec_start += 1;
            }
            if rec_start >= self.buf.len() {
                if self.eof {
                    cur = rec_start;
                    break;
                }
                if last_complete_end > start {
                    break;
                }
                self.fill_until(self.buf.len() - self.pos + READ_BUF_BYTES)?;
                start = self.pos;
                cur = start;
                last_complete_end = start;
                continue;
            }

            if self.buf[rec_start] != b'@' {
                return Err(format!(
                    "malformed FASTQ: expected '@' at record start, found '{}'",
                    self.buf[rec_start] as char
                ));
            }

            // Locate 4 newlines unconditionally via SIMD memchr(b'\n')
            let Some(nl1_rel) = memchr(b'\n', &self.buf[rec_start..]) else {
                if self.eof {
                    return Err("malformed FASTQ: truncated record (missing sequence line)".into());
                }
                if last_complete_end > start {
                    break;
                }
                let prev_pos = self.pos;
                self.fill_until((self.buf.len() - self.pos) + READ_BUF_BYTES)?;
                start -= prev_pos;
                last_complete_end -= prev_pos;
                cur -= prev_pos;
                continue;
            };
            let l2_start = rec_start + nl1_rel + 1;

            let Some(nl2_rel) = memchr(b'\n', &self.buf[l2_start..]) else {
                if self.eof {
                    return Err("malformed FASTQ: truncated record (missing '+' line)".into());
                }
                if last_complete_end > start {
                    break;
                }
                let prev_pos = self.pos;
                self.fill_until((self.buf.len() - self.pos) + READ_BUF_BYTES)?;
                start -= prev_pos;
                last_complete_end -= prev_pos;
                cur -= prev_pos;
                continue;
            };
            let seq_line = strip_cr(&self.buf[l2_start..l2_start + nl2_rel]);
            let l3_start = l2_start + nl2_rel + 1;

            let Some(nl3_rel) = memchr(b'\n', &self.buf[l3_start..]) else {
                if self.eof {
                    return Err("malformed FASTQ: truncated record (missing quality line)".into());
                }
                if last_complete_end > start {
                    break;
                }
                let prev_pos = self.pos;
                self.fill_until((self.buf.len() - self.pos) + READ_BUF_BYTES)?;
                start -= prev_pos;
                last_complete_end -= prev_pos;
                cur -= prev_pos;
                continue;
            };
            if l3_start >= self.buf.len() || self.buf[l3_start] != b'+' {
                return Err("malformed FASTQ: expected '+' separator line".into());
            }
            let l4_start = l3_start + nl3_rel + 1;

            let (qual_line, rec_end) = match memchr(b'\n', &self.buf[l4_start..]) {
                Some(nl4_rel) => (
                    strip_cr(&self.buf[l4_start..l4_start + nl4_rel]),
                    l4_start + nl4_rel + 1,
                ),
                None => {
                    if self.eof {
                        if l4_start == self.buf.len() && !seq_line.is_empty() {
                            return Err("malformed FASTQ: truncated quality line at EOF".into());
                        }
                        (strip_cr(&self.buf[l4_start..]), self.buf.len())
                    } else {
                        if last_complete_end > start {
                            break;
                        }
                        let prev_pos = self.pos;
                        self.fill_until((self.buf.len() - self.pos) + READ_BUF_BYTES)?;
                        start -= prev_pos;
                        last_complete_end -= prev_pos;
                        cur -= prev_pos;
                        continue;
                    }
                }
            };

            if qual_line.len() != seq_line.len() {
                return Err(format!(
                    "malformed FASTQ: sequence length ({}) != quality length ({})",
                    seq_line.len(),
                    qual_line.len()
                ));
            }

            cur = rec_end;
            last_complete_end = rec_end;

            if last_complete_end - start >= self.target_chunk_bytes {
                break;
            }
        }

        if last_complete_end == start {
            self.pos = cur;
            return Ok(None);
        }

        reuse.clear();
        reuse.extend_from_slice(&self.buf[start..last_complete_end]);
        self.pos = last_complete_end;
        let id = self.next_id;
        self.next_id += 1;
        Ok(Some(RawChunk {
            id,
            format: Format::Fastq,
            data: ChunkData::Owned(reuse),
        }))
    }

    fn next_fasta_chunk(&mut self, mut reuse: Vec<u8>) -> Result<Option<RawChunk>, String> {
        if (self.buf.len() - self.pos) < self.target_chunk_bytes && !self.eof {
            self.fill_until(self.target_chunk_bytes + READ_BUF_BYTES)?;
        }
        loop {
            while self.pos < self.buf.len() && (self.buf[self.pos] == b'\n' || self.buf[self.pos] == b'\r') {
                self.pos += 1;
            }
            if self.pos < self.buf.len() || self.eof {
                break;
            }
            self.fill_until(self.target_chunk_bytes)?;
        }
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        if self.buf[self.pos] != b'>' {
            return Err(format!(
                "malformed FASTA: expected '>', found '{}'",
                self.buf[self.pos] as char
            ));
        }

        let mut start = self.pos;
        let mut search_from = if self.buf.len() - start > self.target_chunk_bytes {
            start + self.target_chunk_bytes
        } else {
            start + 1
        };

        let cut = loop {
            if let Some(rel) = memmem::find(&self.buf[search_from..], b"\n>") {
                break search_from + rel + 1;
            }
            if self.eof {
                break self.buf.len();
            }
            let prev_pos = self.pos;
            let prev_len = self.buf.len();
            self.fill_until((self.buf.len() - self.pos) + READ_BUF_BYTES)?;
            start -= prev_pos;
            // Overlap by 1 byte in case '\n' was the last byte of previous buffer
            search_from = (prev_len - prev_pos).saturating_sub(1);
        };

        if cut <= start {
            return Ok(None);
        }

        reuse.clear();
        reuse.extend_from_slice(&self.buf[start..cut]);
        self.pos = cut;
        let id = self.next_id;
        self.next_id += 1;
        Ok(Some(RawChunk {
            id,
            format: Format::Fasta,
            data: ChunkData::Owned(reuse),
        }))
    }
}

/// Iterate records within a validated RawChunk, also yielding byte spans (start, end)
/// in `chunk.data` for zero-reparse slice copying.
pub fn for_each_record_span_in_chunk<F>(
    chunk: &RawChunk,
    seq_scratch: &mut Vec<u8>,
    mut f: F,
) -> Result<(), String>
where
    F: FnMut(usize, usize, RecordRef<'_>) -> Result<(), String>,
{
    let data = chunk.data.as_slice();
    match chunk.format {
        Format::Fastq => {
            let mut pos = 0;
            while pos < data.len() {
                while pos < data.len() && (data[pos] == b'\n' || data[pos] == b'\r') {
                    pos += 1;
                }
                if pos >= data.len() {
                    break;
                }
                let rec_start = pos;
                if data[pos] != b'@' {
                    return Err("malformed FASTQ chunk: missing '@'".into());
                }
                let nl1 = memchr(b'\n', &data[pos..])
                    .ok_or_else(|| "malformed FASTQ chunk: truncated header".to_string())?;
                let name = strip_cr(&data[pos + 1..pos + nl1]);
                let l2 = pos + nl1 + 1;
                let nl2 = memchr(b'\n', &data[l2..])
                    .ok_or_else(|| "malformed FASTQ chunk: truncated seq".to_string())?;
                let seq = strip_cr(&data[l2..l2 + nl2]);
                let l3 = l2 + nl2 + 1;
                if l3 >= data.len() || data[l3] != b'+' {
                    return Err("malformed FASTQ chunk: missing '+'".into());
                }
                let nl3 = memchr(b'\n', &data[l3..])
                    .ok_or_else(|| "malformed FASTQ chunk: truncated '+' line".to_string())?;
                let l4 = l3 + nl3 + 1;
                let (qual, next_pos) = match memchr(b'\n', &data[l4..]) {
                    Some(nl4) => (strip_cr(&data[l4..l4 + nl4]), l4 + nl4 + 1),
                    None => (strip_cr(&data[l4..]), data.len()),
                };
                if qual.len() != seq.len() {
                    return Err(format!(
                        "malformed FASTQ: sequence length ({}) != quality length ({})",
                        seq.len(),
                        qual.len()
                    ));
                }
                f(
                    rec_start,
                    next_pos,
                    RecordRef {
                        name,
                        seq,
                        qual: Some(qual),
                    },
                )?;
                pos = next_pos;
            }
            Ok(())
        }
        Format::Fasta => {
            for_each_record_in_chunk(chunk, seq_scratch, |rec| f(0, 0, rec))
        }
        Format::Unknown => Ok(()),
    }
}

/// Iterate records within a validated RawChunk without per-record allocations.
pub fn for_each_record_in_chunk<F>(
    chunk: &RawChunk,
    seq_scratch: &mut Vec<u8>,
    mut f: F,
) -> Result<(), String>
where
    F: FnMut(RecordRef<'_>) -> Result<(), String>,
{
    let data = chunk.data.as_slice();
    match chunk.format {
        Format::Fastq => {
            let mut pos = 0;
            while pos < data.len() {
                while pos < data.len() && (data[pos] == b'\n' || data[pos] == b'\r') {
                    pos += 1;
                }
                if pos >= data.len() {
                    break;
                }
                if data[pos] != b'@' {
                    return Err("malformed FASTQ chunk: missing '@'".into());
                }
                let nl1 = memchr(b'\n', &data[pos..])
                    .ok_or_else(|| "malformed FASTQ chunk: truncated header".to_string())?;
                let name = strip_cr(&data[pos + 1..pos + nl1]);
                let l2 = pos + nl1 + 1;
                let nl2 = memchr(b'\n', &data[l2..])
                    .ok_or_else(|| "malformed FASTQ chunk: truncated seq".to_string())?;
                let seq = strip_cr(&data[l2..l2 + nl2]);
                let l3 = l2 + nl2 + 1;
                if l3 >= data.len() || data[l3] != b'+' {
                    return Err("malformed FASTQ chunk: missing '+'".into());
                }
                let nl3 = memchr(b'\n', &data[l3..])
                    .ok_or_else(|| "malformed FASTQ chunk: truncated '+' line".to_string())?;
                let l4 = l3 + nl3 + 1;
                let (qual, next_pos) = match memchr(b'\n', &data[l4..]) {
                    Some(nl4) => (strip_cr(&data[l4..l4 + nl4]), l4 + nl4 + 1),
                    None => (strip_cr(&data[l4..]), data.len()),
                };
                if qual.len() != seq.len() {
                    return Err(format!(
                        "malformed FASTQ: sequence length ({}) != quality length ({})",
                        seq.len(),
                        qual.len()
                    ));
                }
                f(RecordRef {
                    name,
                    seq,
                    qual: Some(qual),
                })?;
                pos = next_pos;
            }
        }
        Format::Fasta => {
            let mut pos = 0;
            while pos < data.len() {
                while pos < data.len() && (data[pos] == b'\n' || data[pos] == b'\r') {
                    pos += 1;
                }
                if pos >= data.len() {
                    break;
                }
                if data[pos] != b'>' {
                    return Err("malformed FASTA chunk: missing '>'".into());
                }
                let (name, mut cur) = match memchr(b'\n', &data[pos..]) {
                    Some(nl) => (strip_cr(&data[pos + 1..pos + nl]), pos + nl + 1),
                    None => (strip_cr(&data[pos + 1..]), data.len()),
                };

                // Fast path: check if single-line sequence (no allocation / copy)
                let first_line_start = cur;
                let first_line_end;
                if cur < data.len() && data[cur] != b'>' {
                    match memchr(b'\n', &data[cur..]) {
                        Some(nl) => {
                            first_line_end = cur + nl;
                            cur = first_line_end + 1;
                        }
                        None => {
                            first_line_end = data.len();
                            cur = data.len();
                        }
                    }
                    // Check if immediately followed by '>' or EOF
                    if cur >= data.len() || data[cur] == b'>' {
                        let seq = strip_cr(&data[first_line_start..first_line_end]);
                        f(RecordRef {
                            name,
                            seq,
                            qual: None,
                        })?;
                        pos = cur;
                        continue;
                    }
                    // Multi-line FASTA: assemble in seq_scratch
                    seq_scratch.clear();
                    seq_scratch.extend_from_slice(strip_cr(&data[first_line_start..first_line_end]));
                    while cur < data.len() && data[cur] != b'>' {
                        let ls = cur;
                        let le = match memchr(b'\n', &data[cur..]) {
                            Some(nl) => {
                                cur = ls + nl + 1;
                                ls + nl
                            }
                            None => {
                                cur = data.len();
                                data.len()
                            }
                        };
                        let line = strip_cr(&data[ls..le]);
                        if !line.is_empty() {
                            seq_scratch.extend_from_slice(line);
                        }
                    }
                    f(RecordRef {
                        name,
                        seq: seq_scratch.as_slice(),
                        qual: None,
                    })?;
                    pos = cur;
                } else {
                    // Empty sequence
                    f(RecordRef {
                        name,
                        seq: &[],
                        qual: None,
                    })?;
                    pos = cur;
                }
            }
        }
        Format::Unknown => {}
    }
    Ok(())
}

/// Convenience streaming iterator over all records from a reader.
pub fn for_each_record<R: Read, F>(reader: R, mut f: F) -> Result<Format, String>
where
    F: FnMut(RecordRef<'_>) -> Result<(), String>,
{
    let mut cr = FastxChunkReader::new(reader);
    let mut scratch = Vec::new();
    let mut detected = Format::Unknown;
    while let Some(chunk) = cr.next_chunk()? {
        detected = chunk.format;
        for_each_record_in_chunk(&chunk, &mut scratch, &mut f)?;
    }
    Ok(detected)
}

#[inline]
pub fn write_fasta_seq(out: &mut Vec<u8>, seq: &[u8], line_width: usize) {
    if line_width == 0 || seq.len() <= line_width {
        out.extend_from_slice(seq);
        out.push(b'\n');
    } else {
        let mut i = 0;
        while i < seq.len() {
            let end = (i + line_width).min(seq.len());
            out.extend_from_slice(&seq[i..end]);
            out.push(b'\n');
            i = end;
        }
    }
}

#[inline]
pub fn write_fasta_record(out: &mut Vec<u8>, name: &[u8], seq: &[u8], line_width: usize) {
    out.push(b'>');
    out.extend_from_slice(name);
    out.push(b'\n');
    write_fasta_seq(out, seq, line_width);
}

#[inline]
pub fn write_fastq_record(out: &mut Vec<u8>, name: &[u8], seq: &[u8], qual: &[u8]) {
    out.push(b'@');
    out.extend_from_slice(name);
    out.push(b'\n');
    out.extend_from_slice(seq);
    out.extend_from_slice(b"\n+\n");
    out.extend_from_slice(qual);
    out.push(b'\n');
}

#[inline]
pub fn write_record(out: &mut Vec<u8>, name: &[u8], seq: &[u8], qual: Option<&[u8]>, line_width: usize) {
    if let Some(q) = qual {
        write_fastq_record(out, name, seq, q);
    } else {
        write_fasta_record(out, name, seq, line_width);
    }
}

use flate2::read::MultiGzDecoder;
use memchr::memchr;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::sync::{Condvar, Mutex};

/// Open a file with transparent gzip detection (magic bytes `0x1f 0x8b`).
pub fn open_maybe_gz(path: &Path) -> io::Result<Box<dyn Read + Send>> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic)?;
    drop(file);
    let file = File::open(path)?;
    let buffered = BufReader::with_capacity(256 * 1024, file);
    if n == 2 && magic == [0x1f, 0x8b] {
        Ok(Box::new(MultiGzDecoder::new(buffered)))
    } else {
        Ok(Box::new(buffered))
    }
}

/// Read all FASTA records `(name, sequence_bytes)` from a plain or gzipped FASTA file.
pub fn read_fasta_file(path: &Path, out: &mut Vec<(String, Vec<u8>)>) -> io::Result<()> {
    let mut reader = open_maybe_gz(path)?;
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw)?;

    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    let len = raw.len();

    while pos < len {
        let end = match memchr(b'\n', &raw[pos..]) {
            Some(off) => pos + off,
            None => len,
        };
        let mut line = &raw[pos..end];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        pos = if end < len { end + 1 } else { len };

        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(name) = cur_name.take() {
                out.push((name, std::mem::take(&mut cur_seq)));
            }
            let header = &line[1..];
            let id_end = header
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .unwrap_or(header.len());
            let name = String::from_utf8_lossy(&header[..id_end]).into_owned();
            cur_name = Some(name);
            cur_seq.clear();
        } else if cur_name.is_some() {
            cur_seq.extend_from_slice(line);
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Malformed FASTA {}: sequence before header", path.display()),
            ));
        }
    }
    if let Some(name) = cur_name.take() {
        out.push((name, cur_seq));
    }
    Ok(())
}

/// Safe, fast, zero-copy SIMD-memchr-based streaming FASTQ reader.
/// Never performs speculative fixed-length skips; handles arbitrary variable-length
/// reads (including L -> L-2 transitions), CRLF, missing trailing newline, and
/// validates record framing + seq/qual length equality.
pub struct FastqReader {
    inner: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
    eof: bool,
    line_num: u64,
}

impl FastqReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let inner = open_maybe_gz(path)?;
        Ok(Self {
            inner,
            buf: vec![0u8; 512 * 1024],
            pos: 0,
            filled: 0,
            eof: false,
            line_num: 0,
        })
    }

    fn refill(&mut self) -> io::Result<usize> {
        if self.pos > 0 {
            let rem = self.filled - self.pos;
            if rem > 0 {
                self.buf.copy_within(self.pos..self.filled, 0);
            }
            self.filled = rem;
            self.pos = 0;
        }
        if self.filled == self.buf.len() {
            let new_len = self.buf.len().saturating_mul(2);
            self.buf.resize(new_len, 0);
        }
        let n = self.inner.read(&mut self.buf[self.filled..])?;
        if n == 0 {
            self.eof = true;
        } else {
            self.filled += n;
        }
        Ok(n)
    }

    fn read_line_into(&mut self, dst: &mut Vec<u8>, keep: bool) -> io::Result<bool> {
        if keep {
            dst.clear();
        }
        let mut got_any = false;
        loop {
            if self.pos < self.filled {
                let avail = &self.buf[self.pos..self.filled];
                if let Some(nl) = memchr(b'\n', avail) {
                    let mut seg = &avail[..nl];
                    if seg.ends_with(b"\r") {
                        seg = &seg[..seg.len() - 1];
                    }
                    if keep {
                        dst.extend_from_slice(seg);
                    }
                    self.pos += nl + 1;
                    self.line_num += 1;
                    return Ok(true);
                } else {
                    if keep {
                        dst.extend_from_slice(avail);
                    }
                    self.pos = self.filled;
                    got_any = true;
                }
            }
            if self.eof {
                if got_any {
                    if keep && dst.ends_with(b"\r") {
                        dst.pop();
                    }
                    self.line_num += 1;
                    return Ok(true);
                }
                return Ok(false);
            }
            self.refill()?;
        }
    }

    fn next_seq_slow(&mut self, seq_out: &mut Vec<u8>, scratch: &mut Vec<u8>) -> io::Result<bool> {
        loop {
            if !self.read_line_into(scratch, true)? {
                return Ok(false);
            }
            if scratch.is_empty() {
                continue;
            }
            break;
        }
        if scratch[0] != b'@' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Malformed FASTQ at line {}: expected '@' header, got byte 0x{:02x}",
                    self.line_num, scratch[0]
                ),
            ));
        }

        if !self.read_line_into(seq_out, true)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Truncated FASTQ at line {}: missing sequence line",
                    self.line_num
                ),
            ));
        }

        if !self.read_line_into(scratch, true)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Truncated FASTQ at line {}: missing '+' separator line",
                    self.line_num
                ),
            ));
        }
        if scratch.is_empty() || scratch[0] != b'+' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Malformed FASTQ at line {}: expected '+' separator",
                    self.line_num
                ),
            ));
        }

        if !self.read_line_into(scratch, true)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Truncated FASTQ at line {}: missing quality line",
                    self.line_num
                ),
            ));
        }
        if scratch.len() != seq_out.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Malformed FASTQ at line {}: sequence length ({}) != quality length ({})",
                    self.line_num,
                    seq_out.len(),
                    scratch.len()
                ),
            ));
        }
        Ok(true)
    }

    /// Read up to `max_reads` sequences into a compact flat batch `(data, offsets)`.
    /// Fast path parses all 4 lines in-place using SIMD `memchr` with zero copying of
    /// header/separator/quality lines, falling back seamlessly at buffer boundaries.
    pub fn read_batch(
        &mut self,
        max_reads: usize,
        batch: &mut ReadBatch,
        scratch: &mut Vec<u8>,
        tmp_seq: &mut Vec<u8>,
    ) -> io::Result<usize> {
        batch.clear();
        let mut n = 0usize;

        while n < max_reads {
            if self.pos == self.filled {
                if self.eof {
                    break;
                }
                self.refill()?;
                if self.pos == self.filled {
                    break;
                }
            }

            // Fast in-buffer parse using SIMD memchr (always newline-delimited, never speculative!)
            let avail = &self.buf[self.pos..self.filled];
            let mut p = 0usize;
            let alen = avail.len();

            while n < max_reads && p < alen {
                // Skip leading blank lines if any
                if avail[p] == b'\n' {
                    p += 1;
                    self.line_num += 1;
                    continue;
                }
                if avail[p] == b'\r' && p + 1 < alen && avail[p + 1] == b'\n' {
                    p += 2;
                    self.line_num += 1;
                    continue;
                }

                // Line 1: header
                let Some(nl1) = memchr(b'\n', &avail[p..]) else {
                    break;
                };
                if avail[p] != b'@' {
                    self.pos += p;
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Malformed FASTQ at line {}: expected '@' header, got byte 0x{:02x}",
                            self.line_num + 1,
                            avail[p]
                        ),
                    ));
                }
                let p2 = p + nl1 + 1;

                // Line 2: sequence
                let Some(nl2) = memchr(b'\n', &avail[p2..]) else {
                    break;
                };
                let mut seq_end = p2 + nl2;
                if seq_end > p2 && avail[seq_end - 1] == b'\r' {
                    seq_end -= 1;
                }
                let seq_len = seq_end - p2;
                let p3 = p2 + nl2 + 1;

                // Line 3: '+' separator
                let Some(nl3) = memchr(b'\n', &avail[p3..]) else {
                    break;
                };
                if nl3 == 0 || avail[p3] != b'+' {
                    self.pos += p;
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Malformed FASTQ at line {}: expected '+' separator",
                            self.line_num + 3
                        ),
                    ));
                }
                let p4 = p3 + nl3 + 1;

                // Line 4: quality
                let Some(nl4) = memchr(b'\n', &avail[p4..]) else {
                    break;
                };
                let mut qual_end = p4 + nl4;
                if qual_end > p4 && avail[qual_end - 1] == b'\r' {
                    qual_end -= 1;
                }
                let qual_len = qual_end - p4;
                if qual_len != seq_len {
                    self.pos += p;
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Malformed FASTQ at line {}: sequence length ({}) != quality length ({})",
                            self.line_num + 4,
                            seq_len,
                            qual_len
                        ),
                    ));
                }

                batch.push_seq(&avail[p2..seq_end]);
                p = p4 + nl4 + 1;
                self.line_num += 4;
                n += 1;
            }

            self.pos += p;
            if n == max_reads {
                break;
            }
            if self.pos < self.filled {
                // Record straddles end of current buffer -> refill and parse 1 record via slow path
                if !self.eof {
                    self.refill()?;
                    // If refill brought the complete record into buffer, loop back to fast path!
                    continue;
                }
                if !self.next_seq_slow(tmp_seq, scratch)? {
                    break;
                }
                batch.push_seq(tmp_seq);
                n += 1;
            }
        }
        Ok(n)
    }
}

/// Compact contiguous batch of sequences (1 allocation for all reads in the batch).
#[derive(Default)]
pub struct ReadBatch {
    pub data: Vec<u8>,
    pub offsets: Vec<u32>,
}

impl ReadBatch {
    pub fn with_capacity(est_reads: usize, est_bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(est_reads + 1);
        offsets.push(0);
        Self {
            data: Vec::with_capacity(est_bytes),
            offsets,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.data.clear();
        self.offsets.clear();
        self.offsets.push(0);
    }

    #[inline]
    pub fn push_seq(&mut self, seq: &[u8]) {
        self.data.extend_from_slice(seq);
        self.offsets.push(self.data.len() as u32);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = unsafe { *self.offsets.get_unchecked(idx) } as usize;
        let e = unsafe { *self.offsets.get_unchecked(idx + 1) } as usize;
        unsafe { self.data.get_unchecked(s..e) }
    }
}

/// Deadlock-free bounded MPMC queue with unconditional close-on-drop/error.
pub struct BoundedQueue<T> {
    state: Mutex<QueueInner<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

struct QueueInner<T> {
    deque: VecDeque<T>,
    closed: bool,
}

impl<T> BoundedQueue<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new(QueueInner {
                deque: VecDeque::with_capacity(cap.max(1)),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap: cap.max(1),
        }
    }

    pub fn push(&self, item: T) -> Result<(), T> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.deque.len() >= self.cap && !guard.closed {
            guard = self.not_full.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        if guard.closed {
            return Err(item);
        }
        guard.deque.push_back(item);
        self.not_empty.notify_one();
        Ok(())
    }

    pub fn try_pop(&self) -> Option<T> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let item = guard.deque.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    pub fn pop(&self) -> Option<T> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.deque.is_empty() && !guard.closed {
            guard = self.not_empty.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        let item = guard.deque.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    pub fn close(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

/// RAII guard that unconditionally closes a `BoundedQueue` on scope exit (normal, error, or panic).
pub struct QueueCloseGuard<'a, T> {
    queue: &'a BoundedQueue<T>,
}

impl<'a, T> QueueCloseGuard<'a, T> {
    pub fn new(queue: &'a BoundedQueue<T>) -> Self {
        Self { queue }
    }
}

impl<'a, T> Drop for QueueCloseGuard<'a, T> {
    fn drop(&mut self) {
        self.queue.close();
    }
}

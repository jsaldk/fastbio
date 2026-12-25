use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use flate2::read::MultiGzDecoder;

const READ_BUF_CAP: usize = 4 * 1024 * 1024; // 4 MiB streaming chunk

/// Bounded, cancellable MPMC queue that NEVER deadlocks on producer/consumer errors.
pub struct BoundedQueue<T> {
    state: Mutex<QueueState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
    closed: AtomicBool,
}

struct QueueState<T> {
    buf: std::collections::VecDeque<T>,
    closed: bool,
}

impl<T> BoundedQueue<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new(QueueState {
                buf: std::collections::VecDeque::with_capacity(cap.max(1)),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap: cap.max(1),
            closed: AtomicBool::new(false),
        }
    }

    /// Push item; returns `Err(item)` immediately if queue is closed.
    pub fn push(&self, item: T) -> Result<(), T> {
        let mut st = self.state.lock().unwrap();
        while st.buf.len() >= self.cap && !st.closed {
            st = self.not_full.wait(st).unwrap();
        }
        if st.closed {
            return Err(item);
        }
        st.buf.push_back(item);
        self.not_empty.notify_one();
        Ok(())
    }

    /// Pop item; returns `None` once closed and empty.
    pub fn pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        while st.buf.is_empty() && !st.closed {
            st = self.not_empty.wait(st).unwrap();
        }
        let item = st.buf.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    /// Non-blocking push: drops item if queue is full or closed (never blocks).
    pub fn try_push(&self, item: T) {
        let mut st = self.state.lock().unwrap();
        if !st.closed && st.buf.len() < self.cap {
            st.buf.push_back(item);
            self.not_empty.notify_one();
        }
    }

    /// Non-blocking pop: returns `None` immediately if queue is empty.
    pub fn try_pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        let item = st.buf.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    /// Unconditionally close the queue and wake ALL blocked senders and receivers.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    #[allow(dead_code)]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
}

/// Indices into a contiguous FASTQ byte buffer for a single validated record.
/// Uses exact SIMD `memchr(b'\n')` parsing — never assumes fixed read lengths!
#[derive(Clone, Copy, Debug)]
pub struct FastqSpan {
    pub h_start: u32,
    pub h_end: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub q_start: u32,
    pub q_end: u32,
}

#[derive(Clone, Debug, Default)]
pub struct FastqChunk {
    pub data: Vec<u8>,
    pub spans: Vec<FastqSpan>,
}

impl FastqChunk {
    pub fn clear(&mut self) {
        self.data.clear();
        self.spans.clear();
    }
}

/// Detect gzip magic bytes (`1f 8b`) or `.gz` extension.
pub fn is_gz_path(path: &str) -> bool {
    path.ends_with(".gz") || path.ends_with(".bgz") || path.ends_with(".gzip")
}

/// Open a file or stdin with transparent gzip decompression (pure-Rust `zlib-rs`).
pub fn open_input_reader(path: &str, use_stdin: bool) -> io::Result<Box<dyn Read + Send>> {
    if use_stdin || path == "-" {
        let mut stdin = io::stdin();
        let mut magic = [0u8; 2];
        let n = read_up_to(&mut stdin, &mut magic)?;
        let prefix = io::Cursor::new(magic[..n].to_vec());
        let chained = prefix.chain(stdin);
        if n == 2 && magic == [0x1f, 0x8b] {
            Ok(Box::new(MultiGzDecoder::new(chained)))
        } else {
            Ok(Box::new(chained))
        }
    } else {
        let mut f = File::open(Path::new(path))?;
        let mut magic = [0u8; 2];
        let n = read_up_to(&mut f, &mut magic)?;
        let prefix = io::Cursor::new(magic[..n].to_vec());
        let chained = prefix.chain(f);
        if (n == 2 && magic == [0x1f, 0x8b]) || is_gz_path(path) {
            if n == 2 && magic != [0x1f, 0x8b] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Corrupt gzip header in '{}'", path),
                ));
            }
            Ok(Box::new(MultiGzDecoder::new(chained)))
        } else {
            Ok(Box::new(chained))
        }
    }
}

fn read_up_to<R: Read>(r: &mut R, dst: &mut [u8]) -> io::Result<usize> {
    let mut total = 0;
    while total < dst.len() {
        match r.read(&mut dst[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// Concurrent background stream reader for overlapping R1/R2 gzip decompression.
/// Recycles 4 MiB chunk buffers between consumer and producer to avoid per-chunk
/// allocation and kernel page-zeroing overhead.
pub struct AsyncByteReader {
    q: Arc<BoundedQueue<io::Result<Vec<u8>>>>,
    recycle_q: Arc<BoundedQueue<Vec<u8>>>,
    handle: Option<thread::JoinHandle<()>>,
    cur: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl AsyncByteReader {
    pub fn spawn(mut reader: Box<dyn Read + Send>) -> Self {
        let q = Arc::new(BoundedQueue::new(3));
        let recycle_q = Arc::new(BoundedQueue::new(4));
        let q_prod = Arc::clone(&q);
        let rq_prod = Arc::clone(&recycle_q);
        let handle = thread::spawn(move || {
            loop {
                let mut buf: Vec<u8> = rq_prod.try_pop().unwrap_or_default();
                if buf.capacity() < READ_BUF_CAP {
                    buf.reserve(READ_BUF_CAP - buf.capacity());
                }
                buf.resize(READ_BUF_CAP, 0);
                let mut filled = 0;
                let mut err_out: Option<io::Error> = None;
                while filled < READ_BUF_CAP {
                    match reader.read(&mut buf[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            err_out = Some(e);
                            break;
                        }
                    }
                }
                if filled > 0 {
                    buf.truncate(filled);
                    if q_prod.push(Ok(buf)).is_err() {
                        break;
                    }
                }
                if let Some(e) = err_out {
                    let _ = q_prod.push(Err(e));
                    break;
                }
                if filled == 0 {
                    break;
                }
            }
            q_prod.close();
            rq_prod.close();
        });
        Self {
            q,
            recycle_q,
            handle: Some(handle),
            cur: Vec::new(),
            pos: 0,
            eof: false,
        }
    }

    pub fn close(&mut self) {
        self.q.close();
        self.recycle_q.close();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for AsyncByteReader {
    fn drop(&mut self) {
        self.close();
    }
}

impl Read for AsyncByteReader {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.eof {
            return Ok(0);
        }
        while self.pos >= self.cur.len() {
            if self.cur.capacity() >= READ_BUF_CAP {
                let mut recycled = std::mem::take(&mut self.cur);
                recycled.clear();
                self.recycle_q.try_push(recycled);
            }
            match self.q.pop() {
                Some(Ok(buf)) => {
                    self.cur = buf;
                    self.pos = 0;
                }
                Some(Err(e)) => {
                    self.eof = true;
                    return Err(e);
                }
                None => {
                    self.eof = true;
                    return Ok(0);
                }
            }
        }
        let avail = self.cur.len() - self.pos;
        let n = avail.min(dst.len());
        dst[..n].copy_from_slice(&self.cur[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Streaming SIMD-memchr FASTQ chunk parser.
/// Guarantees every emitted `FastqChunk` contains complete, validated 4-line records,
/// supports arbitrary variable read lengths (including `L -> L-2` transitions), and
/// surfaces malformed records or truncated/corrupt streams cleanly as `Err`.
pub struct FastqReader {
    reader: Box<dyn Read + Send>,
    carry: Vec<u8>,
    read_buf: Vec<u8>,
    eof: bool,
    record_idx: u64,
}

impl FastqReader {
    pub fn new(reader: Box<dyn Read + Send>) -> Self {
        Self {
            reader,
            carry: Vec::with_capacity(64 * 1024),
            read_buf: vec![0u8; 256 * 1024],
            eof: false,
            record_idx: 0,
        }
    }

    /// Read up to `max_records` complete FASTQ records reusing `chunk`'s allocations.
    /// Returns `Ok(None)` cleanly at EOF.
    pub fn next_chunk_into(
        &mut self,
        max_records: usize,
        mut chunk: FastqChunk,
    ) -> Result<Option<FastqChunk>, String> {
        if max_records == 0 {
            return Ok(None);
        }

        let target_bytes = (max_records * 360).clamp(64 * 1024, 8 * 1024 * 1024);
        chunk.clear();
        let mut data = chunk.data;
        let need_cap = target_bytes.max(self.carry.len() + 4096);
        if data.capacity() < need_cap {
            data.reserve(need_cap - data.capacity());
        }
        if !self.carry.is_empty() {
            data.extend_from_slice(&self.carry);
            self.carry.clear();
        }

        let mut spans = chunk.spans;
        let span_cap = max_records.min(8192);
        if spans.capacity() < span_cap {
            spans.reserve(span_cap - spans.capacity());
        }
        let mut pos = 0usize;

        loop {
            // Parse as many complete records as available in `data[pos..]`
            while spans.len() < max_records {
                if pos >= data.len() {
                    break;
                }
                // Find 4 newline-delimited lines using SIMD memchr
                let l1_nl = match memchr::memchr(b'\n', &data[pos..]) {
                    Some(off) => pos + off,
                    None => {
                        if self.eof {
                            // Allow EOF without trailing newline only if there are 3 more lines (impossible here)
                            if data[pos..].iter().all(|b| b.is_ascii_whitespace()) {
                                pos = data.len();
                                break;
                            }
                            return Err(format!(
                                "Truncated FASTQ record at record #{}",
                                self.record_idx + 1
                            ));
                        }
                        break;
                    }
                };
                let l2_start = l1_nl + 1;
                let l2_nl = match memchr::memchr(b'\n', &data[l2_start..]) {
                    Some(off) => l2_start + off,
                    None => {
                        if self.eof {
                            return Err(format!(
                                "Truncated FASTQ sequence line at record #{}",
                                self.record_idx + 1
                            ));
                        }
                        break;
                    }
                };
                let l3_start = l2_nl + 1;
                let l3_nl = match memchr::memchr(b'\n', &data[l3_start..]) {
                    Some(off) => l3_start + off,
                    None => {
                        if self.eof {
                            return Err(format!(
                                "Truncated FASTQ separator line at record #{}",
                                self.record_idx + 1
                            ));
                        }
                        break;
                    }
                };
                let l4_start = l3_nl + 1;
                let (l4_end, next_pos) = match memchr::memchr(b'\n', &data[l4_start..]) {
                    Some(off) => (l4_start + off, l4_start + off + 1),
                    None => {
                        if self.eof && l4_start < data.len() {
                            (data.len(), data.len())
                        } else if self.eof {
                            return Err(format!(
                                "Truncated FASTQ quality line at record #{}",
                                self.record_idx + 1
                            ));
                        } else {
                            break;
                        }
                    }
                };

                // Strip optional CR (`\r`) for CRLF files
                let h_end = strip_cr(&data, pos, l1_nl);
                let s_end = strip_cr(&data, l2_start, l2_nl);
                let p_end = strip_cr(&data, l3_start, l3_nl);
                let q_end = strip_cr(&data, l4_start, l4_end);

                // Validate FASTQ invariants
                self.record_idx += 1;
                if pos >= h_end || data[pos] != b'@' {
                    return Err(format!(
                        "Malformed FASTQ header (expected '@') at record #{}",
                        self.record_idx
                    ));
                }
                if l3_start >= p_end || data[l3_start] != b'+' {
                    return Err(format!(
                        "Malformed FASTQ separator (expected '+') at record #{}",
                        self.record_idx
                    ));
                }
                let seq_len = s_end - l2_start;
                let qual_len = q_end - l4_start;
                if seq_len != qual_len {
                    return Err(format!(
                        "Malformed FASTQ at record #{}: sequence length ({}) != quality length ({})",
                        self.record_idx, seq_len, qual_len
                    ));
                }

                spans.push(FastqSpan {
                    h_start: pos as u32,
                    h_end: h_end as u32,
                    s_start: l2_start as u32,
                    s_end: s_end as u32,
                    q_start: l4_start as u32,
                    q_end: q_end as u32,
                });
                pos = next_pos;
            }

            if spans.len() >= max_records || self.eof {
                break;
            }

            // Refill via reusable `read_buf` (avoids zero-filling up to 3 MiB per chunk!)
            let goal = if data.len() < target_bytes {
                target_bytes
            } else {
                data.len() + self.read_buf.len()
            };
            while data.len() < goal {
                let want = (goal - data.len()).min(self.read_buf.len());
                match self.reader.read(&mut self.read_buf[..want]) {
                    Ok(0) => {
                        self.eof = true;
                        break;
                    }
                    Ok(n) => {
                        data.extend_from_slice(&self.read_buf[..n]);
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        return Err(format!("I/O or decompression error reading FASTQ: {}", e));
                    }
                }
            }
        }

        if pos < data.len() {
            self.carry.extend_from_slice(&data[pos..]);
            data.truncate(pos);
        }

        if spans.is_empty() {
            Ok(None)
        } else {
            Ok(Some(FastqChunk { data, spans }))
        }
    }
}

#[inline]
fn strip_cr(buf: &[u8], start: usize, end: usize) -> usize {
    if end > start && buf[end - 1] == b'\r' {
        end - 1
    } else {
        end
    }
}

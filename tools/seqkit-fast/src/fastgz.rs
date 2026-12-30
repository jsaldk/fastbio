//! FastGZ-compatible RFC 1952 gzip / multi-member / BGZF parallel streaming decompressor.
//!
//! - Single-member / single-thread / pipe / FIFO path: `FastGzStreamReader` using direct
//!   `flate2::Decompress` (`zlib-rs`) with explicit RFC 1952 header parsing (including strict
//!   `FHCRC` CRC-16 verification) and strict `crc32fast` CRC-32 + ISIZE trailer verification.
//! - BGZF parallel path (`threads > 1`, regular seekable file): O(1) header probe, sliding-slab
//!   `pread` block feeder (zero mmap, no 512 MiB cliff), parallel workers with bounded 64 KiB
//!   reusable buffers and strict per-block FHCRC / CRC-32 / ISIZE / length checks.
//! - Concatenated multi-member parallel path (`threads > 1`, regular seekable file): bounded
//!   16 MiB `pread` probe (no whole-file scan on single-member files), incremental sliding scanner,
//!   and priority-ordered chunked workers bounded by a strict global inflated byte budget
//!   (`AHEAD_BYTE_BUDGET`) so peak RSS stays bounded regardless of file size or compression ratio.
//! - Fails closed on any truncated member, corrupt deflate stream, FHCRC/CRC-32/ISIZE mismatch,
//!   unexpected channel disconnect, or worker panic; never turns errors into clean EOF.

use crossbeam_channel as chan;
use flate2::{Decompress, FlushDecompress, Status};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

const GZIP_HEADER_LEN: usize = 10;
const GZIP_TRAILER_LEN: usize = 8;
const BGZF_MAX_BLOCK_SIZE: usize = 65_536;
const CHUNK_BYTES: usize = 256 * 1024;
const READ_BUF_BYTES: usize = 128 * 1024;
const SCAN_SLAB_BYTES: usize = 2 * 1024 * 1024;
const SCAN_OVERLAP_BYTES: usize = 4096;
const BGZF_SLAB_BYTES: usize = 2 * 1024 * 1024;
const PROBE_LIMIT_BYTES: u64 = 16 * 1024 * 1024;
const MIN_PARALLEL_SCAN_SIZE: u64 = 128 * 1024;
const AHEAD_BYTE_BUDGET: usize = 60 * 1024 * 1024;
const FRONT_MAX_CHUNKS: usize = 8;

pub(crate) fn trace_reader(name: &str) {
    if std::env::var_os("SEQKIT_GZ_TRACE").as_deref() == Some(std::ffi::OsStr::new("1")) {
        eprintln!("seqkit-fast: fastgz_reader={}", name);
    }
}

#[derive(Clone, Copy, Debug)]
struct GzipHeader {
    payload_offset: usize,
    bsize: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeaderParseErr {
    Truncated,
    Invalid(&'static str),
}

fn parse_gzip_header(data: &[u8]) -> Result<GzipHeader, HeaderParseErr> {
    if data.len() < GZIP_HEADER_LEN {
        return Err(HeaderParseErr::Truncated);
    }
    if data[0] != 0x1f || data[1] != 0x8b || data[2] != 0x08 {
        return Err(HeaderParseErr::Invalid("not in gzip format"));
    }
    let flg = data[3];
    if (flg & 0xe0) != 0 {
        return Err(HeaderParseErr::Invalid("reserved gzip header flags set"));
    }
    let mut pos = GZIP_HEADER_LEN;
    let mut bsize = None;

    if (flg & 0x04) != 0 {
        if pos + 2 > data.len() {
            return Err(HeaderParseErr::Truncated);
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + xlen > data.len() {
            return Err(HeaderParseErr::Truncated);
        }
        let extra_end = pos + xlen;
        let mut epos = pos;
        while epos + 4 <= extra_end {
            let si1 = data[epos];
            let si2 = data[epos + 1];
            let slen = u16::from_le_bytes([data[epos + 2], data[epos + 3]]) as usize;
            epos += 4;
            if epos + slen > extra_end {
                break;
            }
            if si1 == b'B' && si2 == b'C' && slen == 2 {
                let raw = u16::from_le_bytes([data[epos], data[epos + 1]]) as usize;
                bsize = Some(raw + 1);
            }
            epos += slen;
        }
        pos = extra_end;
    }
    if (flg & 0x08) != 0 {
        let end = memchr::memchr(0, &data[pos..]).ok_or(HeaderParseErr::Truncated)?;
        pos += end + 1;
    }
    if (flg & 0x10) != 0 {
        let end = memchr::memchr(0, &data[pos..]).ok_or(HeaderParseErr::Truncated)?;
        pos += end + 1;
    }
    if (flg & 0x02) != 0 {
        if pos + 2 > data.len() {
            return Err(HeaderParseErr::Truncated);
        }
        let expected_crc16 = (crc32fast::hash(&data[..pos]) & 0xFFFF) as u16;
        let stored_crc16 = u16::from_le_bytes([data[pos], data[pos + 1]]);
        if stored_crc16 != expected_crc16 {
            return Err(HeaderParseErr::Invalid("gzip header CRC16 mismatch"));
        }
        pos += 2;
    }
    if let Some(bs) = bsize {
        if bs < pos + GZIP_TRAILER_LEN || bs > BGZF_MAX_BLOCK_SIZE {
            return Err(HeaderParseErr::Invalid("invalid BGZF block size"));
        }
    }
    Ok(GzipHeader {
        payload_offset: pos,
        bsize,
    })
}

fn header_err_to_io(e: HeaderParseErr) -> io::Error {
    match e {
        HeaderParseErr::Truncated => io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip header"),
        HeaderParseErr::Invalid(msg) => io::Error::new(io::ErrorKind::InvalidData, msg),
    }
}

fn inflate_bgzf_block_into(
    decompress: &mut Decompress,
    data: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    let hdr = parse_gzip_header(data).map_err(header_err_to_io)?;
    let bsize = hdr
        .bsize
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing BGZF BC subfield"))?;
    if bsize != data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF block length mismatch",
        ));
    }
    let payload = &data[hdr.payload_offset..];
    decompress.reset(false);
    out.clear();
    if out.capacity() < BGZF_MAX_BLOCK_SIZE {
        out.reserve(BGZF_MAX_BLOCK_SIZE - out.len());
    }

    let mut in_pos = 0usize;
    loop {
        let before_in = decompress.total_in();
        let before_out = decompress.total_out();
        if out.len() == out.capacity() {
            if out.len() >= BGZF_MAX_BLOCK_SIZE * 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BGZF inflated block exceeds specification limit",
                ));
            }
            out.reserve(BGZF_MAX_BLOCK_SIZE);
        }
        let status = decompress
            .decompress_vec(&payload[in_pos..], out, FlushDecompress::None)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let consumed = (decompress.total_in() - before_in) as usize;
        let produced = (decompress.total_out() - before_out) as usize;
        in_pos += consumed;
        match status {
            Status::StreamEnd => break,
            Status::Ok => {
                if consumed == 0 && produced == 0 {
                    if in_pos >= payload.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated BGZF deflate stream",
                        ));
                    }
                }
            }
            Status::BufError => {
                if in_pos >= payload.len() && produced == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BGZF deflate stream",
                    ));
                }
            }
        }
    }

    let trailer_pos = hdr.payload_offset + decompress.total_in() as usize;
    if trailer_pos + GZIP_TRAILER_LEN != data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF member trailer offset mismatch",
        ));
    }
    let expected_crc = u32::from_le_bytes([
        data[trailer_pos],
        data[trailer_pos + 1],
        data[trailer_pos + 2],
        data[trailer_pos + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        data[trailer_pos + 4],
        data[trailer_pos + 5],
        data[trailer_pos + 6],
        data[trailer_pos + 7],
    ]);
    let actual_crc = crc32fast::hash(out);
    let actual_isize = out.len() as u32;
    if actual_crc != expected_crc || actual_isize != expected_isize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF CRC-32 or ISIZE mismatch",
        ));
    }
    Ok(())
}

fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip header",
                ));
            }
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn skip_bytes_hashed(
    r: &mut impl Read,
    mut n: usize,
    mut hasher: Option<&mut crc32fast::Hasher>,
) -> io::Result<()> {
    let mut scratch = [0u8; 256];
    while n > 0 {
        let take = n.min(scratch.len());
        r.read_exact(&mut scratch[..take])?;
        if let Some(ref mut h) = hasher {
            h.update(&scratch[..take]);
        }
        n -= take;
    }
    Ok(())
}

fn skip_cstr_hashed(
    r: &mut impl BufRead,
    mut hasher: Option<&mut crc32fast::Hasher>,
) -> io::Result<()> {
    loop {
        let (found_pos, len) = match r.fill_buf() {
            Ok(buf) => {
                if buf.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unterminated gzip header string",
                    ));
                }
                if let Some(pos) = memchr::memchr(0, buf) {
                    if let Some(ref mut h) = hasher {
                        h.update(&buf[..=pos]);
                    }
                    (Some(pos + 1), 0)
                } else {
                    if let Some(ref mut h) = hasher {
                        h.update(buf);
                    }
                    (None, buf.len())
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if let Some(consume_n) = found_pos {
            r.consume(consume_n);
            return Ok(());
        }
        r.consume(len);
    }
}

/// Read and validate one RFC 1952 gzip header from a `BufRead` stream (including `FHCRC`).
/// Returns `Ok(false)` on clean EOF before the header begins; `Ok(true)` if a valid header was read.
fn read_stream_gzip_header(r: &mut impl BufRead) -> io::Result<bool> {
    let mut hdr_buf = [0u8; GZIP_HEADER_LEN];
    if !read_exact_or_eof(r, &mut hdr_buf)? {
        return Ok(false);
    }
    if hdr_buf[0] != 0x1f || hdr_buf[1] != 0x8b || hdr_buf[2] != 0x08 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not in gzip format",
        ));
    }
    let flg = hdr_buf[3];
    if (flg & 0xe0) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "reserved gzip header flags set",
        ));
    }
    let mut hdr_hasher = if (flg & 0x02) != 0 {
        let mut h = crc32fast::Hasher::new();
        h.update(&hdr_buf);
        Some(h)
    } else {
        None
    };

    if (flg & 0x04) != 0 {
        let mut xlen_b = [0u8; 2];
        r.read_exact(&mut xlen_b)?;
        if let Some(ref mut h) = hdr_hasher {
            h.update(&xlen_b);
        }
        skip_bytes_hashed(r, u16::from_le_bytes(xlen_b) as usize, hdr_hasher.as_mut())?;
    }
    if (flg & 0x08) != 0 {
        skip_cstr_hashed(r, hdr_hasher.as_mut())?;
    }
    if (flg & 0x10) != 0 {
        skip_cstr_hashed(r, hdr_hasher.as_mut())?;
    }
    if let Some(h) = hdr_hasher {
        let mut fhcrc_buf = [0u8; 2];
        r.read_exact(&mut fhcrc_buf)?;
        let stored_crc16 = u16::from_le_bytes(fhcrc_buf);
        let expected_crc16 = (h.finalize() & 0xFFFF) as u16;
        if stored_crc16 != expected_crc16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip header CRC16 mismatch",
            ));
        }
    }
    Ok(true)
}

/// Fast single-thread streaming RFC 1952 multi-member gzip reader using direct `zlib-rs`
/// `Decompress` + `crc32fast`, validating FHCRC, CRC-32, and ISIZE strictly with bounded memory.
pub struct FastGzStreamReader<R: BufRead> {
    br: R,
    decompress: Decompress,
    hasher: crc32fast::Hasher,
    isize_acc: u32,
    in_member: bool,
    member_count: usize,
    eof: bool,
}

impl<R: BufRead> FastGzStreamReader<R> {
    pub fn new(br: R) -> Self {
        Self {
            br,
            decompress: Decompress::new(false),
            hasher: crc32fast::Hasher::new(),
            isize_acc: 0,
            in_member: false,
            member_count: 0,
            eof: false,
        }
    }

    fn start_next_member(&mut self) -> io::Result<bool> {
        let has_more = read_stream_gzip_header(&mut self.br)?;
        if !has_more {
            if self.member_count == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "empty gzip input",
                ));
            }
            self.eof = true;
            return Ok(false);
        }
        self.member_count += 1;
        self.decompress.reset(false);
        self.hasher = crc32fast::Hasher::new();
        self.isize_acc = 0;
        self.in_member = true;
        Ok(true)
    }

    fn verify_trailer(&mut self) -> io::Result<()> {
        let mut trailer_buf = [0u8; GZIP_TRAILER_LEN];
        self.br.read_exact(&mut trailer_buf)?;
        let expected_crc = u32::from_le_bytes([
            trailer_buf[0],
            trailer_buf[1],
            trailer_buf[2],
            trailer_buf[3],
        ]);
        let expected_isize = u32::from_le_bytes([
            trailer_buf[4],
            trailer_buf[5],
            trailer_buf[6],
            trailer_buf[7],
        ]);
        let actual_crc = std::mem::replace(&mut self.hasher, crc32fast::Hasher::new()).finalize();
        if actual_crc != expected_crc || self.isize_acc != expected_isize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip CRC-32 or ISIZE mismatch",
            ));
        }
        self.in_member = false;
        Ok(())
    }
}

impl<R: BufRead> Read for FastGzStreamReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.eof || buf.is_empty() {
            return Ok(0);
        }
        loop {
            if !self.in_member {
                if !self.start_next_member()? {
                    return Ok(0);
                }
            }
            let (status, consumed, produced) = loop {
                match self.br.fill_buf() {
                    Ok(avail) => {
                        if avail.is_empty() {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated gzip stream",
                            ));
                        }
                        let before_in = self.decompress.total_in();
                        let before_out = self.decompress.total_out();
                        let status = self
                            .decompress
                            .decompress(avail, buf, FlushDecompress::None)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                        let consumed = (self.decompress.total_in() - before_in) as usize;
                        let produced = (self.decompress.total_out() - before_out) as usize;
                        break (status, consumed, produced);
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            };
            self.br.consume(consumed);
            if produced > 0 {
                self.hasher.update(&buf[..produced]);
                self.isize_acc = self.isize_acc.wrapping_add(produced as u32);
            }
            match status {
                Status::StreamEnd => {
                    self.verify_trailer()?;
                    if produced > 0 {
                        return Ok(produced);
                    }
                }
                Status::Ok | Status::BufError => {
                    if produced > 0 {
                        return Ok(produced);
                    }
                    if consumed == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupt gzip deflate stream",
                        ));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Parallel streaming primitives (Unix pread-based, zero mmap, strict error/EOF)
// ============================================================================

#[cfg(unix)]
enum StreamMsg {
    Chunk(Vec<u8>),
    Eof,
    Err(io::Error),
}

#[cfg(unix)]
fn record_worker_error(
    worker_failed: &AtomicBool,
    first_err: &Mutex<Option<io::Error>>,
    err: io::Error,
) {
    if let Ok(mut guard) = first_err.lock() {
        if guard.is_none() {
            *guard = Some(err);
        }
    }
    worker_failed.store(true, Ordering::Release);
}

#[cfg(unix)]
fn take_first_error(first_err: &Mutex<Option<io::Error>>) -> Option<io::Error> {
    first_err.lock().ok().and_then(|mut g| g.take())
}

#[cfg(unix)]
struct ParallelGzReader {
    rx: chan::Receiver<StreamMsg>,
    free_tx: chan::Sender<Vec<u8>>,
    max_recycle_cap: usize,
    consumer_closed: Arc<AtomicBool>,
    on_close: Option<Arc<dyn Fn() + Send + Sync>>,
    first_err: Arc<Mutex<Option<io::Error>>>,
    cur: Vec<u8>,
    pos: usize,
    done: bool,
    worker: Option<thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl ParallelGzReader {
    fn recycle(&self, mut buf: Vec<u8>) {
        if buf.capacity() <= self.max_recycle_cap {
            buf.clear();
            let _ = self.free_tx.try_send(buf);
        }
    }

    fn signal_close(&self) {
        self.consumer_closed.store(true, Ordering::Release);
        if let Some(ref cb) = self.on_close {
            cb();
        }
    }
}

#[cfg(unix)]
impl Read for ParallelGzReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.pos < self.cur.len() {
                let n = (self.cur.len() - self.pos).min(buf.len());
                buf[..n].copy_from_slice(&self.cur[self.pos..self.pos + n]);
                self.pos += n;
                if self.pos == self.cur.len() {
                    let old = std::mem::take(&mut self.cur);
                    self.recycle(old);
                    self.pos = 0;
                }
                return Ok(n);
            }
            match self.rx.recv() {
                Ok(StreamMsg::Chunk(next)) => {
                    if next.is_empty() {
                        self.recycle(next);
                        continue;
                    }
                    self.cur = next;
                    self.pos = 0;
                }
                Ok(StreamMsg::Eof) => {
                    self.done = true;
                    if let Some(h) = self.worker.take() {
                        if h.join().is_err() {
                            return Err(io::Error::new(
                                io::ErrorKind::Other,
                                "parallel gzip worker thread panicked",
                            ));
                        }
                    }
                    if let Some(e) = take_first_error(&self.first_err) {
                        return Err(e);
                    }
                    return Ok(0);
                }
                Ok(StreamMsg::Err(e)) => {
                    self.done = true;
                    self.signal_close();
                    return Err(e);
                }
                Err(_) => {
                    // Disconnected without explicit StreamMsg::Eof is NEVER clean EOF.
                    self.done = true;
                    self.signal_close();
                    if let Some(e) = take_first_error(&self.first_err) {
                        return Err(e);
                    }
                    if let Some(h) = self.worker.take() {
                        if h.join().is_err() {
                            return Err(io::Error::new(
                                io::ErrorKind::Other,
                                "parallel gzip worker thread panicked",
                            ));
                        }
                    }
                    if let Some(e) = take_first_error(&self.first_err) {
                        return Err(e);
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "parallel gzip stream ended unexpectedly without EOF marker",
                    ));
                }
            }
        }
    }
}

#[cfg(unix)]
impl Drop for ParallelGzReader {
    fn drop(&mut self) {
        self.signal_close();
        let (_, dummy_rx) = chan::bounded(0);
        let old_rx = std::mem::replace(&mut self.rx, dummy_rx);
        drop(old_rx);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(unix)]
fn pread_up_to(file: &File, mut offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read_at(&mut buf[filled..], offset) {
            Ok(0) => break,
            Ok(n) => {
                filled += n;
                offset += n as u64;
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

#[cfg(unix)]
struct PreadReader<'a> {
    file: &'a File,
    pos: u64,
    end: u64,
}

#[cfg(unix)]
impl<'a> Read for PreadReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.end || buf.is_empty() {
            return Ok(0);
        }
        let max_len = ((self.end - self.pos) as usize).min(buf.len());
        loop {
            match self.file.read_at(&mut buf[..max_len], self.pos) {
                Ok(n) => {
                    self.pos += n as u64;
                    return Ok(n);
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

// ============================================================================
// BGZF: O(1) probe + sliding-slab parallel decompressor (bounded ~15 MiB RSS)
// ============================================================================

#[cfg(unix)]
fn probe_is_bgzf(file: &File, file_len: u64) -> io::Result<bool> {
    let mut head = [0u8; 256];
    let n = pread_up_to(file, 0, &mut head)?;
    let hdr = match parse_gzip_header(&head[..n]) {
        Ok(h) => h,
        Err(_) => return Ok(false),
    };
    let bs = match hdr.bsize {
        Some(bs) if (bs as u64) < file_len => bs,
        _ => return Ok(false),
    };
    // Verify second block also carries a valid BGZF BC subfield.
    let mut head2 = [0u8; 256];
    let n2 = pread_up_to(file, bs as u64, &mut head2)?;
    match parse_gzip_header(&head2[..n2]) {
        Ok(h2) => Ok(h2.bsize.is_some()),
        Err(_) => Ok(false),
    }
}

#[cfg(unix)]
struct BgzfJob {
    idx: u64,
    slab: Arc<Vec<u8>>,
    start: usize,
    end: usize,
}

#[cfg(unix)]
fn spawn_parallel_bgzf(file: Arc<File>, file_len: u64, threads: usize) -> ParallelGzReader {
    let cap = (threads * 2).max(8);
    let max_ahead = (threads * 2 + 4).max(8) as u64;
    let (out_tx, out_rx) = chan::bounded::<StreamMsg>(cap);
    let (free_tx, free_rx) = chan::bounded::<Vec<u8>>(cap + threads + 4);
    let consumer_closed = Arc::new(AtomicBool::new(false));
    let consumer_closed_bg = consumer_closed.clone();
    let first_err: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));
    let first_err_bg = first_err.clone();
    let window_gate = Arc::new((Mutex::new(0u64), Condvar::new()));
    let window_gate_bg = window_gate.clone();
    let window_gate_cb = window_gate.clone();
    let on_close: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        let _g = window_gate_cb.0.lock().unwrap();
        window_gate_cb.1.notify_all();
    });

    let handle = thread::spawn(move || {
        let worker_failed = AtomicBool::new(false);
        let total_blocks = Mutex::new(None::<u64>);
        let fallback_pos = Mutex::new(None::<u64>);
        let (job_tx, job_rx) = chan::bounded::<BgzfJob>(cap);
        let (res_tx, res_rx) = chan::bounded::<Result<(u64, Vec<u8>), ()>>(cap);

        let mut expected: u64 = 0;

        thread::scope(|s| {
            // Feeder thread reads 2 MiB compressed slabs sequentially via pread and slices exact
            // BGZF blocks with strict header/FHCRC/bsize validation.
            // If a valid non-BGZF gzip member (missing BC subfield) is encountered (e.g. mixed
            // BGZF + ordinary gzip concatenation), the feeder stops cleanly at that exact byte
            // offset so the stream continues seamlessly via ordered generic gzip decoding.
            let file_f = &file;
            let cc_f = &consumer_closed_bg;
            let wf_f = &worker_failed;
            let err_f = &first_err_bg;
            let tot_f = &total_blocks;
            let fb_f = &fallback_pos;
            let wg_f = &window_gate_bg;
            let res_tx_wake = res_tx.clone();
            s.spawn(move || {
                let _jtx = job_tx;
                let mut file_pos = 0u64;
                let mut next_idx = 0u64;
                while file_pos < file_len {
                    if cc_f.load(Ordering::Acquire) || wf_f.load(Ordering::Acquire) {
                        return;
                    }
                    let want = ((file_len - file_pos) as usize).min(BGZF_SLAB_BYTES);
                    let mut slab_vec = vec![0u8; want];
                    let got = match pread_up_to(file_f, file_pos, &mut slab_vec) {
                        Ok(n) => n,
                        Err(e) => {
                            record_worker_error(wf_f, err_f, e);
                            {
                                let _g = wg_f.0.lock().unwrap();
                                wg_f.1.notify_all();
                            }
                            let _ = res_tx_wake.try_send(Err(()));
                            return;
                        }
                    };
                    if got == 0 {
                        record_worker_error(
                            wf_f,
                            err_f,
                            io::Error::new(io::ErrorKind::UnexpectedEof, "unexpected EOF reading BGZF"),
                        );
                        {
                            let _g = wg_f.0.lock().unwrap();
                            wg_f.1.notify_all();
                        }
                        let _ = res_tx_wake.try_send(Err(()));
                        return;
                    }
                    slab_vec.truncate(got);

                    let mut ranges = Vec::new();
                    let mut p = 0usize;
                    let mut hit_non_bgzf: Option<u64> = None;
                    while p < slab_vec.len() {
                        match parse_gzip_header(&slab_vec[p..]) {
                            Ok(hdr) => {
                                let bs = match hdr.bsize {
                                    Some(bs) => bs,
                                    None => {
                                        // Valid RFC 1952 gzip header without BGZF BC subfield:
                                        // hand off cleanly to ordered generic gzip stream from here.
                                        hit_non_bgzf = Some(file_pos + (p as u64));
                                        break;
                                    }
                                };
                                if p + bs <= slab_vec.len() {
                                    ranges.push((p, p + bs));
                                    p += bs;
                                } else if file_pos + (p as u64) + (bs as u64) > file_len {
                                    record_worker_error(
                                        wf_f,
                                        err_f,
                                        io::Error::new(
                                            io::ErrorKind::UnexpectedEof,
                                            "truncated BGZF block",
                                        ),
                                    );
                                    {
                                        let _g = wg_f.0.lock().unwrap();
                                        wg_f.1.notify_all();
                                    }
                                    let _ = res_tx_wake.try_send(Err(()));
                                    return;
                                } else {
                                    // Straddles slab boundary; next slab starts at file_pos + p.
                                    break;
                                }
                            }
                            Err(HeaderParseErr::Truncated) if p > 0 && file_pos + (slab_vec.len() as u64) < file_len => {
                                // Header straddles slab boundary.
                                break;
                            }
                            Err(e) => {
                                record_worker_error(wf_f, err_f, header_err_to_io(e));
                                {
                                    let _g = wg_f.0.lock().unwrap();
                                    wg_f.1.notify_all();
                                }
                                let _ = res_tx_wake.try_send(Err(()));
                                return;
                            }
                        }
                    }

                    if p == 0 && hit_non_bgzf.is_none() {
                        record_worker_error(
                            wf_f,
                            err_f,
                            io::Error::new(io::ErrorKind::InvalidData, "invalid BGZF block framing"),
                        );
                        {
                            let _g = wg_f.0.lock().unwrap();
                            wg_f.1.notify_all();
                        }
                        let _ = res_tx_wake.try_send(Err(()));
                        return;
                    }

                    if !ranges.is_empty() {
                        let slab = Arc::new(slab_vec);
                        for (start, end) in ranges {
                            // Bound in-flight + pending blocks end-to-end through ordered consumption.
                            {
                                let mut exp = wg_f.0.lock().unwrap();
                                while next_idx >= (*exp).saturating_add(max_ahead)
                                    && !cc_f.load(Ordering::Acquire)
                                    && !wf_f.load(Ordering::Acquire)
                                {
                                    exp = wg_f.1.wait(exp).unwrap();
                                }
                            }
                            if cc_f.load(Ordering::Acquire) || wf_f.load(Ordering::Acquire) {
                                return;
                            }
                            let job = BgzfJob {
                                idx: next_idx,
                                slab: slab.clone(),
                                start,
                                end,
                            };
                            next_idx += 1;
                            if _jtx.send(job).is_err() {
                                return;
                            }
                        }
                    }
                    if let Some(fb_off) = hit_non_bgzf {
                        if let Ok(mut g) = fb_f.lock() {
                            *g = Some(fb_off);
                        }
                        if let Ok(mut g) = tot_f.lock() {
                            *g = Some(next_idx);
                        }
                        return;
                    }
                    file_pos += p as u64;
                }
                if let Ok(mut g) = tot_f.lock() {
                    *g = Some(next_idx);
                }
            });

            // Worker threads inflate BGZF blocks in parallel.
            for _ in 0..threads {
                let jrx = job_rx.clone();
                let rtx = res_tx.clone();
                let frx = free_rx.clone();
                let cc_w = &consumer_closed_bg;
                let wf_w = &worker_failed;
                let err_w = &first_err_bg;
                let wg_w = &window_gate_bg;
                s.spawn(move || {
                    let mut dec = Decompress::new(false);
                    while let Ok(job) = jrx.recv() {
                        if cc_w.load(Ordering::Acquire) || wf_w.load(Ordering::Acquire) {
                            break;
                        }
                        let mut out_buf = frx
                            .try_recv()
                            .unwrap_or_else(|_| Vec::with_capacity(BGZF_MAX_BLOCK_SIZE));
                        out_buf.clear();
                        match inflate_bgzf_block_into(&mut dec, &job.slab[job.start..job.end], &mut out_buf) {
                            Ok(()) => {
                                if rtx.send(Ok((job.idx, out_buf))).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                record_worker_error(wf_w, err_w, e);
                                {
                                    let _g = wg_w.0.lock().unwrap();
                                    wg_w.1.notify_all();
                                }
                                let _ = rtx.try_send(Err(()));
                                break;
                            }
                        }
                    }
                });
            }
            drop(job_rx);
            drop(res_tx);

            // Ordered collector: stops immediately on consumer_closed or worker_failed,
            // drops res_rx BEFORE scope joins so blocked workers unblock cleanly,
            // notifies window_gate on every ordered consumption, and NEVER swallows a worker error.
            let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
            while let Ok(msg) = res_rx.recv() {
                if consumer_closed_bg.load(Ordering::Acquire) || worker_failed.load(Ordering::Acquire) {
                    break;
                }
                match msg {
                    Ok((idx, buf)) => {
                        pending.insert(idx, buf);
                        let mut advanced = false;
                        while let Some(ready) = pending.remove(&expected) {
                            if worker_failed.load(Ordering::Acquire) {
                                break;
                            }
                            if out_tx.send(StreamMsg::Chunk(ready)).is_err() {
                                consumer_closed_bg.store(true, Ordering::Release);
                                break;
                            }
                            expected += 1;
                            advanced = true;
                        }
                        if advanced {
                            let mut exp = window_gate_bg.0.lock().unwrap();
                            *exp = expected;
                            window_gate_bg.1.notify_all();
                        }
                    }
                    Err(()) => {
                        break;
                    }
                }
            }
            drop(pending);
            drop(res_rx);
            {
                let _g = window_gate_bg.0.lock().unwrap();
                window_gate_bg.1.notify_all();
            }
        });

        // All feeder and worker threads have now joined.
        if consumer_closed_bg.load(Ordering::Acquire) {
            return;
        }
        if let Some(err) = take_first_error(&first_err_bg) {
            let _ = out_tx.send(StreamMsg::Err(err));
            return;
        }
        let all_done = total_blocks
            .into_inner()
            .ok()
            .flatten()
            .map(|tot| tot == expected)
            .unwrap_or(false);
        if !all_done {
            let _ = out_tx.send(StreamMsg::Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "BGZF parallel stream ended before all blocks were decoded",
            )));
            return;
        }

        // If a valid non-BGZF gzip member appeared mid-stream, decode the remainder sequentially
        // via FastGzStreamReader so mixed BGZF + ordinary gzip concatenations work transparently.
        if let Some(fb_off) = fallback_pos.into_inner().ok().flatten() {
            if fb_off < file_len {
                let pread = PreadReader {
                    file: &file,
                    pos: fb_off,
                    end: file_len,
                };
                let mut stream = FastGzStreamReader::new(BufReader::with_capacity(READ_BUF_BYTES, pread));
                loop {
                    if consumer_closed_bg.load(Ordering::Acquire) {
                        return;
                    }
                    let mut buf = vec![0u8; CHUNK_BYTES];
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.truncate(n);
                            if out_tx.send(StreamMsg::Chunk(buf)).is_err() {
                                consumer_closed_bg.store(true, Ordering::Release);
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = out_tx.send(StreamMsg::Err(e));
                            return;
                        }
                    }
                }
            }
        }
        let _ = out_tx.send(StreamMsg::Eof);
    });

    ParallelGzReader {
        rx: out_rx,
        free_tx,
        max_recycle_cap: BGZF_MAX_BLOCK_SIZE,
        consumer_closed,
        on_close: Some(on_close),
        first_err,
        cur: Vec::new(),
        pos: 0,
        done: false,
        worker: Some(handle),
    }
}

// ============================================================================
// Multi-member gzip: bounded 16 MiB probe + priority-budgeted streaming workers
// ============================================================================

#[cfg(unix)]
fn trial_inflate_ok(dec: &mut Decompress, payload: &[u8]) -> bool {
    let mut out = [0u8; 4096];
    dec.reset(false);
    match dec.decompress(payload, &mut out, FlushDecompress::None) {
        Ok(Status::Ok | Status::StreamEnd) => true,
        Ok(Status::BufError) => dec.total_in() > 0 || dec.total_out() > 0,
        Err(_) => false,
    }
}

/// Probe at most `PROBE_LIMIT_BYTES` (16 MiB) using a single reusable 2 MiB `pread` buffer
/// to check whether a regular gzip file has a verified second gzip member header.
/// Single-member files exit with ~2 MiB temporary RSS and ~2-3 ms latency instead of mapping 512 MiB.
#[cfg(unix)]
fn probe_has_second_member(file: &File, file_len: u64) -> io::Result<bool> {
    let limit = file_len.min(PROBE_LIMIT_BYTES);
    let mut buf = vec![0u8; SCAN_SLAB_BYTES];
    let mut dec = Decompress::new(false);

    // Validate header at offset 0 first so corrupt initial headers route cleanly to FastGzStreamReader.
    let first_want = (limit as usize).min(buf.len());
    let first_n = pread_up_to(file, 0, &mut buf[..first_want])?;
    if parse_gzip_header(&buf[..first_n]).is_err() {
        return Ok(false);
    }

    let mut slice_len = first_n;
    let mut offset = first_n as u64;
    let mut start_search = 1usize;

    loop {
        if slice_len > start_search + GZIP_HEADER_LEN + GZIP_TRAILER_LEN {
            for rel in memchr::memchr_iter(0x1f, &buf[start_search..slice_len]) {
                let p = start_search + rel;
                if p + GZIP_HEADER_LEN + GZIP_TRAILER_LEN > slice_len {
                    break;
                }
                if buf[p + 1] == 0x8b && buf[p + 2] == 0x08 {
                    let flg = buf[p + 3];
                    let xfl = buf[p + 8];
                    if (flg & 0xe0) == 0 && (xfl == 0 || xfl == 2 || xfl == 4) {
                        if let Ok(hdr) = parse_gzip_header(&buf[p..slice_len]) {
                            let pay_start = p + hdr.payload_offset;
                            if pay_start < slice_len {
                                let pay_end = (pay_start + 8192).min(slice_len);
                                if trial_inflate_ok(&mut dec, &buf[pay_start..pay_end]) {
                                    return Ok(true);
                                }
                            }
                        }
                    }
                }
            }
        }
        if offset >= limit {
            return Ok(false);
        }
        let carry = slice_len.min(SCAN_OVERLAP_BYTES);
        buf.copy_within(slice_len - carry..slice_len, 0);
        let want = ((limit - offset) as usize).min(buf.len() - carry);
        let n = pread_up_to(file, offset, &mut buf[carry..carry + want])?;
        if n == 0 {
            return Ok(false);
        }
        offset += n as u64;
        slice_len = carry + n;
        start_search = 0;
    }
}

#[cfg(unix)]
struct BudgetGuard {
    budget: Arc<ByteBudget>,
    bytes: usize,
}

#[cfg(unix)]
impl BudgetGuard {
    fn front(budget: Arc<ByteBudget>) -> Self {
        Self { budget, bytes: 0 }
    }

    fn budgeted(budget: Arc<ByteBudget>, bytes: usize) -> Self {
        Self { budget, bytes }
    }

    fn is_front(&self) -> bool {
        self.bytes == 0
    }
}

#[cfg(unix)]
impl Drop for BudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget.release_bytes(self.bytes);
            self.bytes = 0;
        }
    }
}

#[cfg(unix)]
struct BudgetState {
    used_bytes: usize,
    front_id: u64,
    waiters: usize,
    closed: bool,
}

#[cfg(unix)]
struct ByteBudget {
    max_bytes: usize,
    mu: Mutex<BudgetState>,
    cvar: Condvar,
}

#[cfg(unix)]
impl ByteBudget {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            mu: Mutex::new(BudgetState {
                used_bytes: 0,
                front_id: 0,
                waiters: 0,
                closed: false,
            }),
            cvar: Condvar::new(),
        }
    }

    fn close(&self) {
        let mut st = self.mu.lock().unwrap();
        st.closed = true;
        self.cvar.notify_all();
    }

    fn set_front_id(&self, front_id: u64) {
        let mut st = self.mu.lock().unwrap();
        st.front_id = front_id;
        if st.waiters > 0 {
            self.cvar.notify_all();
        }
    }

    /// Hard RAII byte budget acquisition:
    /// - `member_id <= front_id` ALWAYS returns a front guard immediately (zero deadlock).
    /// - Ahead-of-order members acquire `bytes` from `max_bytes`.
    /// - Dropping `BudgetGuard` unconditionally returns `bytes` so errors/cancellations can NEVER leak budget.
    fn acquire(
        self: &Arc<Self>,
        member_id: u64,
        bytes: usize,
        slot_cancelled: &AtomicBool,
    ) -> Option<BudgetGuard> {
        let mut st = self.mu.lock().unwrap();
        loop {
            if st.closed || slot_cancelled.load(Ordering::Acquire) {
                return None;
            }
            if member_id <= st.front_id {
                return Some(BudgetGuard::front(self.clone()));
            }
            if st.used_bytes + bytes <= self.max_bytes {
                st.used_bytes += bytes;
                return Some(BudgetGuard::budgeted(self.clone(), bytes));
            }
            st.waiters += 1;
            st = self.cvar.wait(st).unwrap();
            st.waiters -= 1;
        }
    }

    fn release_bytes(&self, bytes: usize) {
        let mut st = self.mu.lock().unwrap();
        st.used_bytes = st.used_bytes.saturating_sub(bytes);
        if st.waiters > 0 {
            self.cvar.notify_all();
        }
    }
}

#[cfg(unix)]
enum SlotOutcome {
    Running,
    Done(u64), // exact compressed bytes consumed
    Err(io::Error),
}

#[cfg(unix)]
struct SlotInner {
    chunks: VecDeque<(Vec<u8>, BudgetGuard)>,
    outcome: SlotOutcome,
}

#[cfg(unix)]
struct MemberSlot {
    pos: u64,
    cancelled: AtomicBool,
    mu: Mutex<SlotInner>,
    cvar: Condvar,
}

#[cfg(unix)]
impl MemberSlot {
    fn new(pos: u64) -> Self {
        Self {
            pos,
            cancelled: AtomicBool::new(false),
            mu: Mutex::new(SlotInner {
                chunks: VecDeque::new(),
                outcome: SlotOutcome::Running,
            }),
            cvar: Condvar::new(),
        }
    }

    fn cancel_and_drain(&self, budget: &ByteBudget, free_tx: &chan::Sender<Vec<u8>>) {
        self.cancelled.store(true, Ordering::Release);
        let mut inner = self.mu.lock().unwrap();
        while let Some((mut buf, guard)) = inner.chunks.pop_front() {
            drop(guard);
            if buf.capacity() <= CHUNK_BYTES {
                buf.clear();
                let _ = free_tx.try_send(buf);
            }
        }
        self.cvar.notify_all();
        drop(inner);
        {
            let _bg = budget.mu.lock().unwrap();
            budget.cvar.notify_all();
        }
    }

    fn push_chunk(
        &self,
        buf: Vec<u8>,
        guard: BudgetGuard,
        consumer_closed: &AtomicBool,
    ) -> bool {
        let mut inner = self.mu.lock().unwrap();
        if guard.is_front() {
            while inner.chunks.len() >= FRONT_MAX_CHUNKS
                && !self.cancelled.load(Ordering::Acquire)
                && !consumer_closed.load(Ordering::Acquire)
            {
                inner = self.cvar.wait(inner).unwrap();
            }
        }
        if self.cancelled.load(Ordering::Acquire) || consumer_closed.load(Ordering::Acquire) {
            drop(inner);
            drop(guard);
            return false;
        }
        inner.chunks.push_back((buf, guard));
        self.cvar.notify_all();
        true
    }

    fn finish_ok(&self, consumed: u64) {
        let mut inner = self.mu.lock().unwrap();
        inner.outcome = SlotOutcome::Done(consumed);
        self.cvar.notify_all();
    }

    fn finish_err(&self, err: io::Error, free_tx: &chan::Sender<Vec<u8>>) {
        let mut inner = self.mu.lock().unwrap();
        while let Some((mut buf, guard)) = inner.chunks.pop_front() {
            drop(guard);
            if buf.capacity() <= CHUNK_BYTES {
                buf.clear();
                let _ = free_tx.try_send(buf);
            }
        }
        inner.outcome = SlotOutcome::Err(err);
        self.cvar.notify_all();
    }
}

#[cfg(unix)]
struct IncrementalScanner {
    file: Arc<File>,
    file_len: u64,
    buf: Vec<u8>,
    dec: Decompress,
    file_offset: u64, // file offset of buf[0]
    valid_len: usize,
    cursor: usize,
    emitted_zero: bool,
    eof: bool,
    pending_offsets: VecDeque<u64>,
}

#[cfg(unix)]
impl IncrementalScanner {
    fn new(file: Arc<File>, file_len: u64) -> Self {
        Self {
            file,
            file_len,
            buf: vec![0u8; SCAN_SLAB_BYTES],
            dec: Decompress::new(false),
            file_offset: 0,
            valid_len: 0,
            cursor: 0,
            emitted_zero: false,
            eof: false,
            pending_offsets: VecDeque::new(),
        }
    }

    fn next_candidate(&mut self) -> io::Result<Option<u64>> {
        if !self.emitted_zero {
            self.emitted_zero = true;
            if self.file_len > 0 {
                return Ok(Some(0));
            }
            self.eof = true;
            return Ok(None);
        }
        loop {
            if let Some(off) = self.pending_offsets.pop_front() {
                return Ok(Some(off));
            }
            if self.eof {
                return Ok(None);
            }
            self.fill_and_scan()?;
        }
    }

    fn fill_and_scan(&mut self) -> io::Result<()> {
        let next_read_pos = self.file_offset + self.valid_len as u64;
        if next_read_pos >= self.file_len {
            self.eof = true;
            return Ok(());
        }
        let carry = if self.valid_len > 0 {
            let c = self.valid_len.min(SCAN_OVERLAP_BYTES);
            self.buf.copy_within(self.valid_len - c..self.valid_len, 0);
            self.file_offset += (self.valid_len - c) as u64;
            c
        } else {
            0
        };
        let want = ((self.file_len - next_read_pos) as usize).min(self.buf.len() - carry);
        let n = pread_up_to(&self.file, next_read_pos, &mut self.buf[carry..carry + want])?;
        if n == 0 {
            self.eof = true;
            return Ok(());
        }
        self.valid_len = carry + n;
        let reached_eof = self.file_offset + (self.valid_len as u64) >= self.file_len;
        let scan_end = if reached_eof {
            self.valid_len
        } else {
            self.valid_len.saturating_sub(SCAN_OVERLAP_BYTES)
        };
        let scan_start = if self.file_offset == 0 { 1 } else { self.cursor.max(0) };
        if scan_start < scan_end {
            for rel in memchr::memchr_iter(0x1f, &self.buf[scan_start..scan_end]) {
                let p = scan_start + rel;
                if p + GZIP_HEADER_LEN + GZIP_TRAILER_LEN > self.valid_len {
                    break;
                }
                if self.buf[p + 1] == 0x8b && self.buf[p + 2] == 0x08 {
                    let flg = self.buf[p + 3];
                    let xfl = self.buf[p + 8];
                    if (flg & 0xe0) == 0 && (xfl == 0 || xfl == 2 || xfl == 4) {
                        if let Ok(hdr) = parse_gzip_header(&self.buf[p..self.valid_len]) {
                            let pay_start = p + hdr.payload_offset;
                            if pay_start < self.valid_len {
                                let pay_end = (pay_start + 4096).min(self.valid_len);
                                if trial_inflate_ok(&mut self.dec, &self.buf[pay_start..pay_end]) {
                                    self.pending_offsets.push_back(self.file_offset + p as u64);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.cursor = 0;
        if reached_eof {
            self.eof = true;
        }
        Ok(())
    }
}

#[cfg(unix)]
struct QueueInner {
    scanner: IncrementalScanner,
    slots: BTreeMap<u64, Arc<MemberSlot>>,
    next_id: u64,
    front_id: u64,
    max_inflight: u64,
    scan_eof: bool,
    closed: bool,
}

#[cfg(unix)]
struct CandidateQueue {
    max_threads: u64,
    mu: Mutex<QueueInner>,
    cvar: Condvar,
}

#[cfg(unix)]
impl CandidateQueue {
    fn new(file: Arc<File>, file_len: u64, threads: usize) -> Self {
        let max_threads = threads.max(2) as u64;
        // Start with a conservative window of min(5, threads) until member 0's inflated size
        // is observed, then adapt `max_inflight` to fit cleanly inside AHEAD_BYTE_BUDGET.
        let initial_window = max_threads.min(5).max(2);
        Self {
            max_threads,
            mu: Mutex::new(QueueInner {
                scanner: IncrementalScanner::new(file, file_len),
                slots: BTreeMap::new(),
                next_id: 0,
                front_id: 0,
                max_inflight: initial_window,
                scan_eof: false,
                closed: false,
            }),
            cvar: Condvar::new(),
        }
    }

    fn update_inflight_from_member_bytes(&self, inflated_bytes: usize) {
        let est = inflated_bytes.max(CHUNK_BYTES);
        // Fit as many full ahead members into AHEAD_BYTE_BUDGET as possible + 1 front streaming
        // member + 1 partial lead member so there is zero pipeline bubble between members.
        let fit = (AHEAD_BYTE_BUDGET / est) as u64;
        let target = (fit + 2).clamp(2, self.max_threads.saturating_mul(2).min(32));
        let mut q = self.mu.lock().unwrap();
        if q.max_inflight != target {
            q.max_inflight = target;
            self.cvar.notify_all();
        }
    }

    fn close(&self) {
        let mut q = self.mu.lock().unwrap();
        q.closed = true;
        self.cvar.notify_all();
    }

    fn next_job(&self) -> io::Result<Option<(u64, Arc<MemberSlot>)>> {
        let mut q = self.mu.lock().unwrap();
        loop {
            if q.closed || q.scan_eof {
                return Ok(None);
            }
            if q.next_id < q.front_id + q.max_inflight {
                match q.scanner.next_candidate()? {
                    Some(pos) => {
                        let id = q.next_id;
                        q.next_id += 1;
                        let slot = Arc::new(MemberSlot::new(pos));
                        q.slots.insert(id, slot.clone());
                        self.cvar.notify_all();
                        return Ok(Some((id, slot)));
                    }
                    None => {
                        q.scan_eof = true;
                        self.cvar.notify_all();
                        return Ok(None);
                    }
                }
            }
            q = self.cvar.wait(q).unwrap();
        }
    }

    fn take_front_slot(&self, front_id: u64) -> Option<Arc<MemberSlot>> {
        let mut q = self.mu.lock().unwrap();
        q.front_id = front_id;
        self.cvar.notify_all();
        loop {
            if q.closed {
                return None;
            }
            if let Some(slot) = q.slots.remove(&front_id) {
                return Some(slot);
            }
            if q.scan_eof {
                return None;
            }
            q = self.cvar.wait(q).unwrap();
        }
    }

    fn cancel_below(&self, expected_pos: u64, budget: &ByteBudget, free_tx: &chan::Sender<Vec<u8>>) {
        let to_cancel: Vec<Arc<MemberSlot>> = {
            let q = self.mu.lock().unwrap();
            q.slots
                .values()
                .filter(|s| s.pos < expected_pos && !s.cancelled.load(Ordering::Relaxed))
                .cloned()
                .collect()
        };
        for slot in to_cancel {
            slot.cancel_and_drain(budget, free_tx);
        }
    }

    fn cancel_all(&self, budget: &ByteBudget, free_tx: &chan::Sender<Vec<u8>>) {
        let slots: Vec<Arc<MemberSlot>> = {
            let mut q = self.mu.lock().unwrap();
            q.closed = true;
            let v: Vec<_> = q.slots.values().cloned().collect();
            q.slots.clear();
            self.cvar.notify_all();
            v
        };
        for slot in slots {
            slot.cancel_and_drain(budget, free_tx);
        }
    }
}

#[cfg(unix)]
enum InflateAbort {
    Cancelled,
    Io(io::Error),
}

#[cfg(unix)]
fn inflate_member_streaming<FAlloc, FEmit>(
    file: &File,
    start_offset: u64,
    file_len: u64,
    dec: &mut Decompress,
    mut alloc_chunk: FAlloc,
    mut emit_chunk: FEmit,
    is_cancelled: &impl Fn() -> bool,
) -> Result<u64, InflateAbort>
where
    FAlloc: FnMut() -> Result<(Vec<u8>, BudgetGuard), InflateAbort>,
    FEmit: FnMut(Vec<u8>, BudgetGuard) -> Result<(), InflateAbort>,
{
    let pread = PreadReader {
        file,
        pos: start_offset,
        end: file_len,
    };
    let mut br = BufReader::with_capacity(READ_BUF_BYTES, pread);
    match read_stream_gzip_header(&mut br) {
        Ok(true) => {}
        Ok(false) => {
            return Err(InflateAbort::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading gzip member header",
            )));
        }
        Err(e) => return Err(InflateAbort::Io(e)),
    }

    dec.reset(false);
    let mut hasher = crc32fast::Hasher::new();
    let mut isize_acc: u32 = 0;
    let mut cur: Option<(Vec<u8>, BudgetGuard)> = None;

    loop {
        if is_cancelled() {
            return Err(InflateAbort::Cancelled);
        }
        if cur.is_none() {
            cur = Some(alloc_chunk()?);
        }
        let (status, consumed, produced) = loop {
            match br.fill_buf() {
                Ok(avail) => {
                    if avail.is_empty() {
                        return Err(InflateAbort::Io(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated gzip stream",
                        )));
                    }
                    let (out_buf, _) = cur.as_mut().unwrap();
                    let before_in = dec.total_in();
                    let before_out = dec.total_out();
                    let status = dec
                        .decompress_vec(avail, out_buf, FlushDecompress::None)
                        .map_err(|e| {
                            InflateAbort::Io(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
                        })?;
                    let consumed = (dec.total_in() - before_in) as usize;
                    let produced = (dec.total_out() - before_out) as usize;
                    break (status, consumed, produced);
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(InflateAbort::Io(e)),
            }
        };
        let (out_buf, _) = cur.as_mut().unwrap();
        br.consume(consumed);
        if produced > 0 {
            let start_p = out_buf.len() - produced;
            hasher.update(&out_buf[start_p..]);
            isize_acc = isize_acc.wrapping_add(produced as u32);
        }
        match status {
            Status::StreamEnd => {
                if let Some((buf, permit)) = cur.take() {
                    if !buf.is_empty() {
                        emit_chunk(buf, permit)?;
                    } else {
                        // Return unused chunk via emit_chunk? No: caller releases empty permit via drop
                        // only if we pass it through; emit_chunk handles empty cleanly!
                        emit_chunk(buf, permit)?;
                    }
                }
                break;
            }
            Status::Ok | Status::BufError => {
                if out_buf.len() == out_buf.capacity() {
                    let (buf, permit) = cur.take().unwrap();
                    emit_chunk(buf, permit)?;
                } else if consumed == 0 && produced == 0 {
                    return Err(InflateAbort::Io(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt gzip deflate stream",
                    )));
                }
            }
        }
    }

    let mut trailer_buf = [0u8; GZIP_TRAILER_LEN];
    br.read_exact(&mut trailer_buf).map_err(InflateAbort::Io)?;
    let expected_crc = u32::from_le_bytes([
        trailer_buf[0],
        trailer_buf[1],
        trailer_buf[2],
        trailer_buf[3],
    ]);
    let expected_isize = u32::from_le_bytes([
        trailer_buf[4],
        trailer_buf[5],
        trailer_buf[6],
        trailer_buf[7],
    ]);
    let actual_crc = hasher.finalize();
    if actual_crc != expected_crc || isize_acc != expected_isize {
        return Err(InflateAbort::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            "gzip CRC-32 or ISIZE mismatch",
        )));
    }
    let exact_end = br.get_ref().pos - (br.buffer().len() as u64);
    Ok(exact_end - start_offset)
}

#[cfg(unix)]
fn spawn_parallel_multimember(file: Arc<File>, file_len: u64, threads: usize) -> ParallelGzReader {
    let out_cap = 8;
    // Scale per-reader ahead budget with thread count so low-thread (-j 2/-j 4) and multi-file
    // parallel `stats` stay tightly bounded while -j 16 retains full 60 MiB throughput ceiling.
    let per_reader_budget = threads
        .saturating_mul(4 * 1024 * 1024)
        .clamp(8 * 1024 * 1024, AHEAD_BYTE_BUDGET);
    let free_cap = (per_reader_budget / CHUNK_BYTES) + FRONT_MAX_CHUNKS + 8;
    let (out_tx, out_rx) = chan::bounded::<StreamMsg>(out_cap);
    let (free_tx, free_rx) = chan::bounded::<Vec<u8>>(free_cap);
    let consumer_closed = Arc::new(AtomicBool::new(false));
    let consumer_closed_bg = consumer_closed.clone();
    let first_err: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));
    let first_err_bg = first_err.clone();
    let budget = Arc::new(ByteBudget::new(per_reader_budget));
    let budget_bg = budget.clone();
    let queue = Arc::new(CandidateQueue::new(file.clone(), file_len, threads));
    let queue_bg = queue.clone();
    let active_front: Arc<Mutex<Option<Arc<MemberSlot>>>> = Arc::new(Mutex::new(None));
    let active_front_bg = active_front.clone();

    let budget_cb = budget.clone();
    let queue_cb = queue.clone();
    let active_front_cb = active_front.clone();
    let on_close: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        budget_cb.close();
        queue_cb.close();
        if let Ok(g) = active_front_cb.lock() {
            if let Some(slot) = g.as_ref() {
                let _s = slot.mu.lock().unwrap();
                slot.cvar.notify_all();
            }
        }
    });

    let free_tx_bg = free_tx.clone();
    let handle = thread::spawn(move || {
        let worker_failed = AtomicBool::new(false);
        let front_atomic = AtomicU64::new(0);
        let mut expected_pos: u64 = 0;

        thread::scope(|s| {
            // Spawn parallel speculative member workers.
            for _ in 0..threads {
                let file_w = &file;
                let queue_w = &queue_bg;
                let budget_w = &budget_bg;
                let active_front_w = &active_front_bg;
                let frx = free_rx.clone();
                let ftx = free_tx_bg.clone();
                let cc_w = &consumer_closed_bg;
                let wf_w = &worker_failed;
                let err_w = &first_err_bg;
                s.spawn(move || {
                    let mut dec = Decompress::new(false);
                    loop {
                        if cc_w.load(Ordering::Acquire) || wf_w.load(Ordering::Acquire) {
                            break;
                        }
                        let (id, slot) = match queue_w.next_job() {
                            Ok(Some(job)) => job,
                            Ok(None) => break,
                            Err(e) => {
                                record_worker_error(wf_w, err_w, e);
                                budget_w.close();
                                queue_w.close();
                                if let Ok(g) = active_front_w.lock() {
                                    if let Some(front_slot) = g.as_ref() {
                                        let _s = front_slot.mu.lock().unwrap();
                                        front_slot.cvar.notify_all();
                                    }
                                }
                                break;
                            }
                        };
                        if slot.cancelled.load(Ordering::Acquire) {
                            continue;
                        }
                        let is_cancelled = || {
                            slot.cancelled.load(Ordering::Acquire)
                                || cc_w.load(Ordering::Acquire)
                                || wf_w.load(Ordering::Acquire)
                        };
                        let res = inflate_member_streaming(
                            file_w,
                            slot.pos,
                            file_len,
                            &mut dec,
                            || {
                                let guard = budget_w
                                    .acquire(id, CHUNK_BYTES, &slot.cancelled)
                                    .ok_or(InflateAbort::Cancelled)?;
                                let mut buf = frx
                                    .try_recv()
                                    .unwrap_or_else(|_| Vec::with_capacity(CHUNK_BYTES));
                                buf.clear();
                                Ok((buf, guard))
                            },
                            |mut buf, guard| {
                                if buf.is_empty() {
                                    drop(guard);
                                    if buf.capacity() <= CHUNK_BYTES {
                                        buf.clear();
                                        let _ = ftx.try_send(buf);
                                    }
                                    return Ok(());
                                }
                                if !slot.push_chunk(buf, guard, cc_w) {
                                    return Err(InflateAbort::Cancelled);
                                }
                                Ok(())
                            },
                            &is_cancelled,
                        );
                        match res {
                            Ok(consumed) => slot.finish_ok(consumed),
                            Err(InflateAbort::Cancelled) => {
                                slot.cancel_and_drain(budget_w, &ftx);
                            }
                            Err(InflateAbort::Io(e)) => {
                                // Record error on the slot only; coordinator decides whether this
                                // candidate was a real member (pos == expected_pos) or a false positive.
                                slot.finish_err(e, &ftx);
                            }
                        }
                    }
                });
            }

            // Coordinator: consumes verified members in exact byte order, releasing ahead budget
            // chunk-by-chunk as soon as each chunk is handed off to `out_tx`.
            let mut front_id: u64 = 0;
            let mut fallback_dec = Decompress::new(false);

            let send_direct_member = |start: u64,
                                      file_ref: &File,
                                      dec: &mut Decompress,
                                      frx: &chan::Receiver<Vec<u8>>,
                                      ftx: &chan::Sender<Vec<u8>>|
             -> Result<u64, InflateAbort> {
                let is_cancelled = || consumer_closed_bg.load(Ordering::Acquire);
                inflate_member_streaming(
                    file_ref,
                    start,
                    file_len,
                    dec,
                    || {
                        if consumer_closed_bg.load(Ordering::Acquire) {
                            return Err(InflateAbort::Cancelled);
                        }
                        let mut buf = frx
                            .try_recv()
                            .unwrap_or_else(|_| Vec::with_capacity(CHUNK_BYTES));
                        buf.clear();
                        Ok((buf, BudgetGuard::front(budget_bg.clone())))
                    },
                    |mut buf, _guard| {
                        if buf.is_empty() {
                            if buf.capacity() <= CHUNK_BYTES {
                                buf.clear();
                                let _ = ftx.try_send(buf);
                            }
                            return Ok(());
                        }
                        if out_tx.send(StreamMsg::Chunk(buf)).is_err() {
                            consumer_closed_bg.store(true, Ordering::Release);
                            budget_bg.close();
                            queue_bg.close();
                            return Err(InflateAbort::Cancelled);
                        }
                        Ok(())
                    },
                    &is_cancelled,
                )
            };

            while !consumer_closed_bg.load(Ordering::Acquire) && !worker_failed.load(Ordering::Acquire) {
                front_atomic.store(front_id, Ordering::Release);
                budget_bg.set_front_id(front_id);

                let Some(slot) = queue_bg.take_front_slot(front_id) else {
                    break;
                };

                if slot.pos < expected_pos {
                    slot.cancel_and_drain(&budget_bg, &free_tx_bg);
                    front_id += 1;
                    continue;
                }

                // If there are members between expected_pos and slot.pos that weren't scanned as
                // candidates, stream them directly with bounded 256 KiB chunks.
                while expected_pos < slot.pos && expected_pos < file_len {
                    match send_direct_member(expected_pos, &file, &mut fallback_dec, &free_rx, &free_tx_bg) {
                        Ok(consumed) => {
                            expected_pos += consumed;
                            queue_bg.cancel_below(expected_pos, &budget_bg, &free_tx_bg);
                        }
                        Err(InflateAbort::Cancelled) => {
                            break;
                        }
                        Err(InflateAbort::Io(e)) => {
                            record_worker_error(&worker_failed, &first_err_bg, e);
                            break;
                        }
                    }
                }
                if consumer_closed_bg.load(Ordering::Acquire) || worker_failed.load(Ordering::Acquire) {
                    slot.cancel_and_drain(&budget_bg, &free_tx_bg);
                    break;
                }
                if slot.pos < expected_pos {
                    slot.cancel_and_drain(&budget_bg, &free_tx_bg);
                    front_id += 1;
                    continue;
                }

                // Exact match: slot.pos == expected_pos. Stream chunks from slot directly to out_tx!
                if let Ok(mut g) = active_front_bg.lock() {
                    *g = Some(slot.clone());
                }
                let mut slot_consumed: Option<u64> = None;
                let mut slot_inflated: usize = 0;
                loop {
                    let item = {
                        let mut inner = slot.mu.lock().unwrap();
                        loop {
                            if consumer_closed_bg.load(Ordering::Acquire) || worker_failed.load(Ordering::Acquire) {
                                break None;
                            }
                            if let Some(chunk) = inner.chunks.pop_front() {
                                slot.cvar.notify_all();
                                break Some(Ok(chunk));
                            }
                            match &inner.outcome {
                                SlotOutcome::Running => {
                                    inner = slot.cvar.wait(inner).unwrap();
                                }
                                SlotOutcome::Done(consumed) => {
                                    slot_consumed = Some(*consumed);
                                    break None;
                                }
                                SlotOutcome::Err(_) => {
                                    let prev = std::mem::replace(&mut inner.outcome, SlotOutcome::Running);
                                    if let SlotOutcome::Err(e) = prev {
                                        break Some(Err(e));
                                    }
                                    break None;
                                }
                            }
                        }
                    };
                    match item {
                        Some(Ok((buf, guard))) => {
                            slot_inflated += buf.len();
                            drop(guard);
                            if out_tx.send(StreamMsg::Chunk(buf)).is_err() {
                                consumer_closed_bg.store(true, Ordering::Release);
                                budget_bg.close();
                                queue_bg.close();
                                slot.cancel_and_drain(&budget_bg, &free_tx_bg);
                                break;
                            }
                        }
                        Some(Err(e)) => {
                            record_worker_error(&worker_failed, &first_err_bg, e);
                            slot.cancel_and_drain(&budget_bg, &free_tx_bg);
                            break;
                        }
                        None => break,
                    }
                }
                if let Ok(mut g) = active_front_bg.lock() {
                    *g = None;
                }

                if let Some(consumed) = slot_consumed {
                    expected_pos += consumed;
                    queue_bg.cancel_below(expected_pos, &budget_bg, &free_tx_bg);
                    if slot_inflated > 0 {
                        queue_bg.update_inflight_from_member_bytes(slot_inflated);
                    }
                } else {
                    // Always cancel and wake the active front slot (already removed from queue_bg)
                    // so a front worker parked on FRONT_MAX_CHUNKS can never deadlock at scope join.
                    slot.cancel_and_drain(&budget_bg, &free_tx_bg);
                    if !consumer_closed_bg.load(Ordering::Acquire) && !worker_failed.load(Ordering::Acquire) {
                        record_worker_error(
                            &worker_failed,
                            &first_err_bg,
                            io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "parallel multi-member slot terminated unexpectedly",
                            ),
                        );
                    }
                    break;
                }

                front_id += 1;
            }

            // Drain any remaining tail bytes after the last candidate.
            while expected_pos < file_len
                && !consumer_closed_bg.load(Ordering::Acquire)
                && !worker_failed.load(Ordering::Acquire)
            {
                match send_direct_member(expected_pos, &file, &mut fallback_dec, &free_rx, &free_tx_bg) {
                    Ok(consumed) => expected_pos += consumed,
                    Err(InflateAbort::Cancelled) => break,
                    Err(InflateAbort::Io(e)) => {
                        record_worker_error(&worker_failed, &first_err_bg, e);
                        break;
                    }
                }
            }

            // Ensure all workers exit promptly before thread::scope joins them.
            budget_bg.close();
            queue_bg.cancel_all(&budget_bg, &free_tx_bg);
        });

        if consumer_closed_bg.load(Ordering::Acquire) {
            return;
        }
        if let Some(err) = take_first_error(&first_err_bg) {
            let _ = out_tx.send(StreamMsg::Err(err));
            return;
        }
        if expected_pos == file_len {
            let _ = out_tx.send(StreamMsg::Eof);
        } else {
            let _ = out_tx.send(StreamMsg::Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "parallel multi-member stream ended before file EOF",
            )));
        }
    });

    ParallelGzReader {
        rx: out_rx,
        free_tx,
        max_recycle_cap: CHUNK_BYTES,
        consumer_closed,
        on_close: Some(on_close),
        first_err,
        cur: Vec::new(),
        pos: 0,
        done: false,
        worker: Some(handle),
    }
}

/// Open a regular seekable gzip file (positioned at offset 0) with FastGZ acceleration:
/// - When `threads > 1` and `len >= 128 KiB`:
///   - O(1) BGZF header check -> bounded sliding-slab parallel BGZF (no size cliff, ~15 MiB RSS).
///   - Bounded 16 MiB `pread` multi-member probe -> priority-budgeted streaming parallel
///     multi-member (no 512 MiB cliff, <= 56 MiB ahead budget).
/// - Otherwise uses `FastGzStreamReader` (direct `zlib-rs` + `crc32fast`, bounded 512 KiB buffer).
pub fn open_fastgz_file(file: File, threads: usize) -> Result<Box<dyn Read + Send>, String> {
    #[cfg(unix)]
    {
        let meta = file.metadata().map_err(|e| format!("stat gzip: {}", e))?;
        let file_len = meta.len();
        if threads > 1 && meta.is_file() && file_len >= MIN_PARALLEL_SCAN_SIZE {
            if probe_is_bgzf(&file, file_len).unwrap_or(false) {
                trace_reader("parallel_bgzf");
                return Ok(Box::new(spawn_parallel_bgzf(Arc::new(file), file_len, threads)));
            }
            if probe_has_second_member(&file, file_len).unwrap_or(false) {
                trace_reader("parallel_multimember");
                return Ok(Box::new(spawn_parallel_multimember(
                    Arc::new(file),
                    file_len,
                    threads,
                )));
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = threads;
    }
    trace_reader("stream_fastgz");
    let br = BufReader::with_capacity(512 * 1024, file);
    Ok(Box::new(FastGzStreamReader::new(br)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::DeflateEncoder;
    use flate2::Compression;
    use std::io::{Cursor, Write};

    fn make_bgzf_block(payload: &[u8]) -> Vec<u8> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(payload).unwrap();
        let cdata = enc.finish().unwrap();
        let bsize = 18 + cdata.len() + 8;
        assert!(bsize <= BGZF_MAX_BLOCK_SIZE);
        let mut out = Vec::with_capacity(bsize);
        out.extend_from_slice(&[
            0x1f, 0x8b, 0x08, 0x04, // ID1 ID2 CM FLG=FEXTRA
            0, 0, 0, 0, 0, 255, // MTIME XFL OS
            6, 0, // XLEN = 6
            b'B', b'C', 2, 0, // SI1 SI2 SLEN=2
        ]);
        out.extend_from_slice(&((bsize - 1) as u16).to_le_bytes());
        out.extend_from_slice(&cdata);
        out.extend_from_slice(&crc32fast::hash(payload).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        assert_eq!(out.len(), bsize);
        out
    }

    fn make_fhcrc_member(payload: &[u8], corrupt_fhcrc: bool) -> Vec<u8> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(payload).unwrap();
        let cdata = enc.finish().unwrap();
        let mut hdr = vec![
            0x1f, 0x8b, 0x08, 0x02 | 0x08, // FLG = FHCRC | FNAME
            0, 0, 0, 0, 0, 255,
        ];
        hdr.extend_from_slice(b"test.fa\0");
        let mut crc16 = (crc32fast::hash(&hdr) & 0xFFFF) as u16;
        if corrupt_fhcrc {
            crc16 ^= 0x0001;
        }
        let mut out = hdr;
        out.extend_from_slice(&crc16.to_le_bytes());
        out.extend_from_slice(&cdata);
        out.extend_from_slice(&crc32fast::hash(payload).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out
    }

    #[test]
    fn fhcrc_valid_and_corrupt_in_parser_and_stream_reader() {
        let payload = b">s1\nACGTACGT\n";
        let good = make_fhcrc_member(payload, false);
        let bad = make_fhcrc_member(payload, true);

        assert!(parse_gzip_header(&good).is_ok());
        assert_eq!(
            parse_gzip_header(&bad).unwrap_err(),
            HeaderParseErr::Invalid("gzip header CRC16 mismatch")
        );

        let mut r_good = FastGzStreamReader::new(BufReader::new(Cursor::new(good)));
        let mut out = Vec::new();
        r_good.read_to_end(&mut out).unwrap();
        assert_eq!(out, payload);

        let mut r_bad = FastGzStreamReader::new(BufReader::new(Cursor::new(bad)));
        let mut out2 = Vec::new();
        let err = r_bad.read_to_end(&mut out2).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[test]
    fn bgzf_queued_ok_and_worker_error_never_becomes_clean_eof() {
        // Deterministically exercise queued Ok results interleaved with a failing worker across
        // corrupt first, middle, and final BGZF blocks under parallel load.
        let dir = std::env::temp_dir().join(format!("fastgz_bgzf_race_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let n_blocks = 32usize;
        let blocks: Vec<Vec<u8>> = (0..n_blocks)
            .map(|i| {
                let mut payload = Vec::with_capacity(12_000);
                for j in 0..200 {
                    payload.extend_from_slice(format!(">blk{}_rec{}\nACGTACGTACGTACGTACGTACGTACGTACGT\n", i, j).as_bytes());
                }
                make_bgzf_block(&payload)
            })
            .collect();
        let eof_block = make_bgzf_block(&[]);

        // First verify clean parallel BGZF round-trip.
        let good_path = dir.join("good.bgz");
        {
            let mut f = File::create(&good_path).unwrap();
            for b in &blocks {
                f.write_all(b).unwrap();
            }
            f.write_all(&eof_block).unwrap();
        }
        {
            let f = File::open(&good_path).unwrap();
            let len = f.metadata().unwrap().len();
            assert!(probe_is_bgzf(&f, len).unwrap());
            let mut r = spawn_parallel_bgzf(Arc::new(f), len, 8);
            let mut out = Vec::new();
            r.read_to_end(&mut out).unwrap();
            assert!(out.len() > 200_000);
        }

        // Now corrupt block 0 (first), block 1 (immediately after queued Ok block 0),
        // block 16 (middle), and block 31 (final) — run 20 iterations each to hit every timing.
        for &bad_idx in &[0usize, 1, 16, n_blocks - 1] {
            let bad_path = dir.join(format!("bad_{}.bgz", bad_idx));
            let mut f = File::create(&bad_path).unwrap();
            for (i, b) in blocks.iter().enumerate() {
                if i == bad_idx {
                    let mut corrupted = b.clone();
                    let crc_off = corrupted.len() - 6;
                    corrupted[crc_off] ^= 0xFF;
                    f.write_all(&corrupted).unwrap();
                } else {
                    f.write_all(b).unwrap();
                }
            }
            f.write_all(&eof_block).unwrap();

            for iter in 0..20 {
                let f = File::open(&bad_path).unwrap();
                let len = f.metadata().unwrap().len();
                let mut r = spawn_parallel_bgzf(Arc::new(f), len, 8);
                let mut out = Vec::new();
                let res = r.read_to_end(&mut out);
                assert!(
                    res.is_err(),
                    "corrupt BGZF block {} iter {} silently returned Ok(EOF)!",
                    bad_idx,
                    iter
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn parallel_reader_unexpected_disconnect_and_panic_return_err_not_eof() {
        // 1. Unexpected disconnect without StreamMsg::Eof MUST return Err, never Ok(0).
        let (tx, rx) = chan::bounded::<StreamMsg>(4);
        let (free_tx, _free_rx) = chan::bounded::<Vec<u8>>(4);
        tx.send(StreamMsg::Chunk(b"hello".to_vec())).unwrap();
        drop(tx); // Close without StreamMsg::Eof!
        let mut r = ParallelGzReader {
            rx,
            free_tx,
            max_recycle_cap: CHUNK_BYTES,
            consumer_closed: Arc::new(AtomicBool::new(false)),
            on_close: None,
            first_err: Arc::new(Mutex::new(None)),
            cur: Vec::new(),
            pos: 0,
            done: false,
            worker: None,
        };
        let mut out = Vec::new();
        let err = r.read_to_end(&mut out).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // 2. Worker panic MUST surface as io::Error, never Ok(0).
        let (tx2, rx2) = chan::bounded::<StreamMsg>(4);
        let (free_tx2, _free_rx2) = chan::bounded::<Vec<u8>>(4);
        let h = thread::spawn(move || {
            let _keep = tx2;
            panic!("simulated worker panic");
        });
        let mut r2 = ParallelGzReader {
            rx: rx2,
            free_tx: free_tx2,
            max_recycle_cap: CHUNK_BYTES,
            consumer_closed: Arc::new(AtomicBool::new(false)),
            on_close: None,
            first_err: Arc::new(Mutex::new(None)),
            cur: Vec::new(),
            pos: 0,
            done: false,
            worker: Some(h),
        };
        let mut out2 = Vec::new();
        let err2 = r2.read_to_end(&mut out2).unwrap_err();
        assert_eq!(err2.kind(), io::ErrorKind::Other);
    }

    #[test]
    fn eintr_during_header_and_stream_does_not_corrupt() {
        struct EintrEveryByte {
            data: Vec<u8>,
            pos: usize,
            inject_next: bool,
        }
        impl Read for EintrEveryByte {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                if self.inject_next {
                    self.inject_next = false;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "simulated EINTR"));
                }
                self.inject_next = true;
                buf[0] = self.data[self.pos];
                self.pos += 1;
                Ok(1)
            }
        }

        let payload = b">eintr_rec\nACGTACGTACGT\n";
        let gz = make_fhcrc_member(payload, false);
        let mock = EintrEveryByte {
            data: gz,
            pos: 0,
            inject_next: true,
        };
        let mut r = FastGzStreamReader::new(BufReader::with_capacity(4, mock));
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        assert_eq!(out, payload);
    }

    #[cfg(unix)]
    #[test]
    fn bgzf_collector_queued_ok_with_worker_error_surfaces_error() {
        // Deterministically force the exact P0 interleaving:
        // res_rx already has a queued Ok((0, buf)) while worker_failed + first_err are set.
        let (out_tx, out_rx) = chan::bounded::<StreamMsg>(4);
        let (free_tx, _free_rx) = chan::bounded::<Vec<u8>>(4);
        let consumer_closed = Arc::new(AtomicBool::new(false));
        let first_err: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));
        let first_err_bg = first_err.clone();
        let cc_bg = consumer_closed.clone();

        let h = thread::spawn(move || {
            let worker_failed = AtomicBool::new(false);
            let (res_tx, res_rx) = chan::bounded::<Result<(u64, Vec<u8>), ()>>(4);
            // Queue valid block 0 first, then record failing block 1 BEFORE collector reads.
            res_tx.send(Ok((0, b">ok\nACGT\n".to_vec()))).unwrap();
            record_worker_error(
                &worker_failed,
                &first_err_bg,
                io::Error::new(io::ErrorKind::InvalidData, "simulated BGZF block 1 CRC error"),
            );
            let _ = res_tx.try_send(Err(()));
            drop(res_tx);

            while let Ok(_msg) = res_rx.recv() {
                if cc_bg.load(Ordering::Acquire) || worker_failed.load(Ordering::Acquire) {
                    break;
                }
            }
            drop(res_rx);
            if let Some(err) = take_first_error(&first_err_bg) {
                let _ = out_tx.send(StreamMsg::Err(err));
            }
        });

        let mut r = ParallelGzReader {
            rx: out_rx,
            free_tx,
            max_recycle_cap: BGZF_MAX_BLOCK_SIZE,
            consumer_closed,
            on_close: None,
            first_err,
            cur: Vec::new(),
            pos: 0,
            done: false,
            worker: Some(h),
        };
        let mut out = Vec::new();
        let err = r.read_to_end(&mut out).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[test]
    fn multimember_partial_read_early_drop_with_parked_front_worker_never_deadlocks() {
        // Real partial-read + early in-process drop regression:
        // Front member inflates > 5.5 MiB (> 16 chunks = 4 MiB, exceeding FRONT_MAX_CHUNKS)
        // so the front worker parks in slot.cvar.wait; consumer reads only 1 KiB, waits 40ms,
        // and drops reader under 5s watchdog.
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write;
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let mut big = Vec::with_capacity(6 * 1024 * 1024);
        for i in 0..70_000 {
            let _ = write!(&mut big, ">r{i}\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n");
        }
        assert!(big.len() > 5 * 1024 * 1024);
        let mut mm = Vec::new();
        for _ in 0..3 {
            let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&big).unwrap();
            mm.extend_from_slice(&enc.finish().unwrap());
        }
        assert!(mm.len() > 128 * 1024);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("seqkit_fastgz_early_drop_{nanos}.fa.gz"));
        std::fs::write(&path, &mm).unwrap();

        let (done_tx, done_rx) = chan::bounded::<()>(1);
        let path_t = path.clone();
        let h = thread::spawn(move || {
            for _ in 0..3 {
                let f = File::open(&path_t).unwrap();
                let mut r = open_fastgz_file(f, 4).unwrap();
                let mut first = [0u8; 1024];
                let n = r.read(&mut first).unwrap();
                assert!(n > 0);
                // Allow front worker to fill FRONT_MAX_CHUNKS and park on slot.cvar.wait.
                thread::sleep(Duration::from_millis(40));
                drop(r);
            }
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "ParallelGzReader early partial-read drop deadlocked!"
        );
        h.join().unwrap();
        let _ = std::fs::remove_file(&path);
    }
}

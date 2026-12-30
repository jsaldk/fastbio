//! FastGZ-compatible RFC 1952 gzip / multi-member / BGZF parallel streaming decompressor.
//!
//! Ported from FastBio's verified `tools/fastgz/src/gzip.rs`:
//! - Single-member / single-thread path: direct `BufReader` + raw `flate2::Decompress` (`zlib-rs`)
//!   with explicit RFC 1952 header parsing and strict `crc32fast` CRC-32 + ISIZE trailer verification.
//! - Multi-member / BGZF parallel path (`threads > 1`): SIMD `memchr` scan for RFC 1952 member
//!   boundaries (`0x1f 0x8b 0x08`) or exact BGZF `BC` subfield sizes, parallel worker inflation with
//!   strict per-member CRC-32 + ISIZE verification, and exact ordered stream delivery.
//! - Fails closed on any truncated member, corrupt deflate stream, or CRC-32/ISIZE mismatch;
//!   never silently drops trailing bytes or returns partial success.

use crossbeam_channel as chan;
use flate2::{Decompress, FlushDecompress, Status};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

const GZIP_HEADER_LEN: usize = 10;
const GZIP_TRAILER_LEN: usize = 8;
const BGZF_MAX_BLOCK_SIZE: usize = 65_280;
const DEFAULT_MEMBER_BLOCK_SIZE: usize = 1 << 20;
const PARALLEL_MMAP_READ_LIMIT: u64 = 512 * 1024 * 1024;
const MIN_PARALLEL_SCAN_SIZE: usize = 128 * 1024;

#[derive(Clone, Copy, Debug)]
struct GzipHeader {
    payload_offset: usize,
    bsize: Option<usize>,
}

fn parse_gzip_header(data: &[u8]) -> Option<GzipHeader> {
    if data.len() < GZIP_HEADER_LEN {
        return None;
    }
    if data[0] != 0x1f || data[1] != 0x8b || data[2] != 0x08 {
        return None;
    }
    let flg = data[3];
    if (flg & 0xe0) != 0 {
        return None;
    }
    let mut pos = GZIP_HEADER_LEN;
    let mut bsize = None;

    if (flg & 0x04) != 0 {
        if pos + 2 > data.len() {
            return None;
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + xlen > data.len() {
            return None;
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
        let end = memchr::memchr(0, &data[pos..])?;
        pos += end + 1;
    }
    if (flg & 0x10) != 0 {
        let end = memchr::memchr(0, &data[pos..])?;
        pos += end + 1;
    }
    if (flg & 0x02) != 0 {
        if pos + 2 > data.len() {
            return None;
        }
        pos += 2;
    }
    if let Some(bs) = bsize {
        if bs < pos + GZIP_TRAILER_LEN {
            return None;
        }
    }
    Some(GzipHeader {
        payload_offset: pos,
        bsize,
    })
}

fn inflate_member_into(
    decompress: &mut Decompress,
    data: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<usize> {
    let hdr = parse_gzip_header(data)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"))?;
    let payload = &data[hdr.payload_offset..];
    decompress.reset(false);

    let out_start = out.len();
    let est = data.len().saturating_mul(4).min(4 * 1024 * 1024).max(65_536);
    if out.capacity() - out.len() < est {
        out.reserve(est);
    }

    let mut in_pos = 0usize;
    loop {
        let before_in = decompress.total_in();
        let before_out = decompress.total_out();
        if out.len() == out.capacity() {
            out.reserve(out.capacity().max(65_536));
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
                            "truncated gzip stream",
                        ));
                    }
                    out.reserve(out.capacity().max(65_536));
                }
            }
            Status::BufError => {
                if in_pos >= payload.len() && produced == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated gzip stream",
                    ));
                }
                if produced == 0 {
                    out.reserve(out.capacity().max(65_536));
                }
            }
        }
    }

    let trailer_pos = hdr.payload_offset + decompress.total_in() as usize;
    if trailer_pos + GZIP_TRAILER_LEN > data.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated gzip trailer",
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
    let inflated = &out[out_start..];
    let actual_crc = crc32fast::hash(inflated);
    let actual_isize = inflated.len() as u32;
    if actual_crc != expected_crc || actual_isize != expected_isize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "gzip CRC-32 or ISIZE mismatch",
        ));
    }
    Ok(trailer_pos + GZIP_TRAILER_LEN)
}

fn scan_bgzf_members(data: &[u8]) -> Option<Vec<(usize, usize)>> {
    let mut ranges = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let hdr = parse_gzip_header(&data[pos..])?;
        let bsize = hdr.bsize?;
        if pos + bsize > data.len() {
            return None;
        }
        ranges.push((pos, pos + bsize));
        pos += bsize;
    }
    Some(ranges)
}

fn scan_candidate_offsets(data: &[u8]) -> Vec<usize> {
    let mut cands = Vec::new();
    if parse_gzip_header(data).is_none() {
        return cands;
    }
    cands.push(0);
    for pos in memchr::memchr_iter(0x1f, &data[1..]) {
        let abs = pos + 1;
        if abs + GZIP_HEADER_LEN + GZIP_TRAILER_LEN > data.len() {
            break;
        }
        if data[abs + 1] == 0x8b && data[abs + 2] == 0x08 {
            let flg = data[abs + 3];
            let xfl = data[abs + 8];
            if (flg & 0xe0) == 0
                && (xfl == 0 || xfl == 2 || xfl == 4)
                && parse_gzip_header(&data[abs..]).is_some()
            {
                cands.push(abs);
            }
        }
    }
    cands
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

fn skip_bytes(r: &mut impl Read, mut n: usize) -> io::Result<()> {
    let mut scratch = [0u8; 256];
    while n > 0 {
        let take = n.min(scratch.len());
        r.read_exact(&mut scratch[..take])?;
        n -= take;
    }
    Ok(())
}

fn skip_cstr(r: &mut impl BufRead) -> io::Result<()> {
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unterminated gzip header string",
            ));
        }
        if let Some(pos) = memchr::memchr(0, buf) {
            r.consume(pos + 1);
            return Ok(());
        }
        let len = buf.len();
        r.consume(len);
    }
}

/// Fast single-thread streaming RFC 1952 multi-member gzip reader using direct `zlib-rs`
/// `Decompress` + `crc32fast`, avoiding double buffering and verifying CRC-32 + ISIZE strictly.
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
        let mut hdr_buf = [0u8; GZIP_HEADER_LEN];
        let has_more = read_exact_or_eof(&mut self.br, &mut hdr_buf)?;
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
        if (flg & 0x04) != 0 {
            let mut xlen_b = [0u8; 2];
            self.br.read_exact(&mut xlen_b)?;
            skip_bytes(&mut self.br, u16::from_le_bytes(xlen_b) as usize)?;
        }
        if (flg & 0x08) != 0 {
            skip_cstr(&mut self.br)?;
        }
        if (flg & 0x10) != 0 {
            skip_cstr(&mut self.br)?;
        }
        if (flg & 0x02) != 0 {
            skip_bytes(&mut self.br, 2)?;
        }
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
            let avail = self.br.fill_buf()?;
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

/// Ordered parallel decompressor reader for BGZF and concatenated multi-member gzip files.
/// Spawns a bounded background thread pool returning inflated blocks in exact member order.
struct ParallelGzReader {
    rx: chan::Receiver<io::Result<Vec<u8>>>,
    free_tx: chan::Sender<Vec<u8>>,
    cancel: Arc<AtomicBool>,
    cur: Vec<u8>,
    pos: usize,
    done: bool,
    worker: Option<thread::JoinHandle<()>>,
}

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
                    let _ = self.free_tx.try_send(old);
                    self.pos = 0;
                }
                return Ok(n);
            }
            match self.rx.recv() {
                Ok(Ok(next)) => {
                    if next.is_empty() {
                        let _ = self.free_tx.try_send(next);
                        continue;
                    }
                    self.cur = next;
                    self.pos = 0;
                }
                Ok(Err(e)) => {
                    self.done = true;
                    self.cancel.store(true, Ordering::SeqCst);
                    return Err(e);
                }
                Err(_) => {
                    self.done = true;
                    return Ok(0);
                }
            }
        }
    }
}

impl Drop for ParallelGzReader {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        // Drain/drop receiver before joining worker so producer unblocks immediately.
        let (_, dummy_rx) = chan::bounded(0);
        let old_rx = std::mem::replace(&mut self.rx, dummy_rx);
        drop(old_rx);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn spawn_parallel_bgzf(
    map: Arc<memmap2::Mmap>,
    ranges: Vec<(usize, usize)>,
    threads: usize,
) -> ParallelGzReader {
    let cap = (threads * 2).max(4);
    let (out_tx, out_rx) = chan::bounded::<io::Result<Vec<u8>>>(cap);
    let (free_tx, free_rx) = chan::bounded::<Vec<u8>>(cap + threads + 2);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = cancel.clone();

    let handle = thread::spawn(move || {
        let data: &[u8] = &map;
        let total = ranges.len();
        let next_idx = AtomicUsize::new(0);
        let expected_idx = AtomicUsize::new(0);
        let window = threads * 4;
        let (res_tx, res_rx) = chan::bounded::<io::Result<(usize, Vec<u8>)>>(cap);

        thread::scope(|s| {
            for _ in 0..threads {
                let res_tx = res_tx.clone();
                let free_rx = free_rx.clone();
                let next_ref = &next_idx;
                let exp_ref = &expected_idx;
                let ranges_ref = &ranges;
                let cancel_w = &cancel_bg;
                s.spawn(move || {
                    let mut dec = Decompress::new(false);
                    loop {
                        if cancel_w.load(Ordering::Relaxed) {
                            break;
                        }
                        let cur = next_ref.load(Ordering::Relaxed);
                        if cur >= total {
                            break;
                        }
                        if cur >= exp_ref.load(Ordering::Acquire).saturating_add(window) {
                            thread::yield_now();
                            continue;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        let (start, end) = ranges_ref[idx];
                        let mut out_buf = free_rx
                            .try_recv()
                            .unwrap_or_else(|_| Vec::with_capacity(BGZF_MAX_BLOCK_SIZE));
                        out_buf.clear();
                        let res = inflate_member_into(&mut dec, &data[start..end], &mut out_buf)
                            .and_then(|consumed| {
                                if consumed != end - start {
                                    Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "BGZF member length mismatch",
                                    ))
                                } else {
                                    Ok(())
                                }
                            });
                        match res {
                            Ok(()) => {
                                if res_tx.send(Ok((idx, out_buf))).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                cancel_w.store(true, Ordering::SeqCst);
                                let _ = res_tx.send(Err(e));
                                break;
                            }
                        }
                    }
                });
            }
            drop(res_tx);

            let mut expected = 0usize;
            let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
            while let Ok(msg) = res_rx.recv() {
                if cancel_bg.load(Ordering::Relaxed) {
                    if let Err(e) = msg {
                        let _ = out_tx.send(Err(e));
                    }
                    break;
                }
                match msg {
                    Ok((idx, buf)) => {
                        pending.insert(idx, buf);
                        while let Some(ready) = pending.remove(&expected) {
                            if out_tx.send(Ok(ready)).is_err() {
                                cancel_bg.store(true, Ordering::SeqCst);
                                break;
                            }
                            expected += 1;
                            expected_idx.store(expected, Ordering::Release);
                        }
                    }
                    Err(e) => {
                        cancel_bg.store(true, Ordering::SeqCst);
                        let _ = out_tx.send(Err(e));
                        break;
                    }
                }
            }
            drop(res_rx);
            expected_idx.store(total, Ordering::Release);
        });
    });

    ParallelGzReader {
        rx: out_rx,
        free_tx,
        cancel,
        cur: Vec::new(),
        pos: 0,
        done: false,
        worker: Some(handle),
    }
}

struct CandResult {
    idx: usize,
    pos: usize,
    outcome: Option<(usize, Vec<u8>)>,
}

fn spawn_parallel_multimember(
    map: Arc<memmap2::Mmap>,
    cands: Vec<usize>,
    threads: usize,
) -> ParallelGzReader {
    let cap = (threads * 2).max(4);
    let (out_tx, out_rx) = chan::bounded::<io::Result<Vec<u8>>>(cap);
    let (free_tx, free_rx) = chan::bounded::<Vec<u8>>(cap + threads + 2);
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = cancel.clone();

    let handle = thread::spawn(move || {
        let data: &[u8] = &map;
        let total = cands.len();
        let next_idx = AtomicUsize::new(0);
        let expected_cand = AtomicUsize::new(0);
        let window = threads * 4;
        let (res_tx, res_rx) = chan::bounded::<CandResult>(cap);

        thread::scope(|s| {
            for _ in 0..threads {
                let res_tx = res_tx.clone();
                let free_rx = free_rx.clone();
                let next_ref = &next_idx;
                let exp_ref = &expected_cand;
                let cands_ref = &cands;
                let cancel_w = &cancel_bg;
                s.spawn(move || {
                    let mut dec = Decompress::new(false);
                    loop {
                        if cancel_w.load(Ordering::Relaxed) {
                            break;
                        }
                        let cur = next_ref.load(Ordering::Relaxed);
                        if cur >= total {
                            break;
                        }
                        if cur >= exp_ref.load(Ordering::Acquire).saturating_add(window) {
                            thread::yield_now();
                            continue;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        let pos = cands_ref[idx];
                        let mut out_buf = free_rx
                            .try_recv()
                            .unwrap_or_else(|_| Vec::with_capacity(DEFAULT_MEMBER_BLOCK_SIZE));
                        out_buf.clear();
                        let outcome = match inflate_member_into(&mut dec, &data[pos..], &mut out_buf) {
                            Ok(consumed) => Some((consumed, out_buf)),
                            Err(_) => None,
                        };
                        if res_tx.send(CandResult { idx, pos, outcome }).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(res_tx);

            let mut next_cand_idx = 0usize;
            let mut expected_pos = 0usize;
            let mut pending: BTreeMap<usize, CandResult> = BTreeMap::new();
            let mut fallback_dec = Decompress::new(false);
            let mut had_err = false;

            while let Ok(msg) = res_rx.recv() {
                if cancel_bg.load(Ordering::Relaxed) {
                    break;
                }
                pending.insert(msg.idx, msg);
                while let Some(item) = pending.remove(&next_cand_idx) {
                    next_cand_idx += 1;
                    expected_cand.store(next_cand_idx, Ordering::Release);
                    if item.pos < expected_pos {
                        continue;
                    }
                    if item.pos > expected_pos {
                        while expected_pos < item.pos && expected_pos < data.len() {
                            let mut fb = free_rx
                                .try_recv()
                                .unwrap_or_else(|_| Vec::with_capacity(DEFAULT_MEMBER_BLOCK_SIZE));
                            fb.clear();
                            match inflate_member_into(&mut fallback_dec, &data[expected_pos..], &mut fb) {
                                Ok(consumed) => {
                                    expected_pos += consumed;
                                    if out_tx.send(Ok(fb)).is_err() {
                                        cancel_bg.store(true, Ordering::SeqCst);
                                        had_err = true;
                                        break;
                                    }
                                }
                                Err(e) => {
                                    cancel_bg.store(true, Ordering::SeqCst);
                                    let _ = out_tx.send(Err(e));
                                    had_err = true;
                                    break;
                                }
                            }
                        }
                        if had_err || item.pos < expected_pos {
                            continue;
                        }
                    }

                    match item.outcome {
                        Some((consumed, buf)) => {
                            expected_pos += consumed;
                            if out_tx.send(Ok(buf)).is_err() {
                                cancel_bg.store(true, Ordering::SeqCst);
                                had_err = true;
                                break;
                            }
                        }
                        None => {
                            let mut fb = free_rx
                                .try_recv()
                                .unwrap_or_else(|_| Vec::with_capacity(DEFAULT_MEMBER_BLOCK_SIZE));
                            fb.clear();
                            match inflate_member_into(&mut fallback_dec, &data[expected_pos..], &mut fb) {
                                Ok(consumed) => {
                                    expected_pos += consumed;
                                    if out_tx.send(Ok(fb)).is_err() {
                                        cancel_bg.store(true, Ordering::SeqCst);
                                        had_err = true;
                                        break;
                                    }
                                }
                                Err(e) => {
                                    cancel_bg.store(true, Ordering::SeqCst);
                                    let _ = out_tx.send(Err(e));
                                    had_err = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if had_err {
                    break;
                }
            }
            drop(res_rx);
            expected_cand.store(total, Ordering::Release);

            if !had_err && !cancel_bg.load(Ordering::Relaxed) {
                while expected_pos < data.len() {
                    let mut fb = free_rx
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(DEFAULT_MEMBER_BLOCK_SIZE));
                    fb.clear();
                    match inflate_member_into(&mut fallback_dec, &data[expected_pos..], &mut fb) {
                        Ok(consumed) => {
                            expected_pos += consumed;
                            if out_tx.send(Ok(fb)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = out_tx.send(Err(e));
                            break;
                        }
                    }
                }
            }
        });
    });

    ParallelGzReader {
        rx: out_rx,
        free_tx,
        cancel,
        cur: Vec::new(),
        pos: 0,
        done: false,
        worker: Some(handle),
    }
}

/// Open a regular gzip file with FastGZ acceleration:
/// - When `threads > 1` and the file is multi-member gzip or BGZF (<=512 MiB), inflates members
///   in parallel across `threads` workers with strict CRC-32 + ISIZE verification.
/// - Otherwise uses `FastGzStreamReader` (direct `zlib-rs` + `crc32fast`, bounded 512 KiB buffer).
pub fn open_fastgz_file(file: File, threads: usize) -> Result<Box<dyn Read + Send>, String> {
    let meta = file.metadata().map_err(|e| format!("stat gzip: {}", e))?;
    if threads > 1
        && meta.is_file()
        && meta.len() >= MIN_PARALLEL_SCAN_SIZE as u64
        && meta.len() <= PARALLEL_MMAP_READ_LIMIT
    {
        // SAFETY: read-only mapping of an immutable regular gzip input file for decompression.
        if let Ok(map) = unsafe { memmap2::MmapOptions::new().map(&file) } {
            let arc = Arc::new(map);
            if let Some(ranges) = scan_bgzf_members(&arc) {
                if ranges.len() > 1 {
                    return Ok(Box::new(spawn_parallel_bgzf(arc, ranges, threads)));
                }
            } else {
                let cands = scan_candidate_offsets(&arc);
                if cands.len() > 1 {
                    return Ok(Box::new(spawn_parallel_multimember(arc, cands, threads)));
                }
            }
        }
    }
    let br = BufReader::with_capacity(512 * 1024, file);
    Ok(Box::new(FastGzStreamReader::new(br)))
}

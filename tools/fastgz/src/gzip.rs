use crossbeam_channel as chan;
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

pub const MAX_THREADS: usize = 24;
pub const TINY_INPUT: u64 = 256 * 1024;

/// A return value of one selects the inline codec (no auxiliary threads).
/// The caller writes results. Streaming pipelines also spawn a reader.
fn workers(budget: usize, streaming: bool) -> usize {
    let overhead = if streaming { 2 } else { 1 };
    budget.min(MAX_THREADS).saturating_sub(overhead).max(1)
}

pub const DEFAULT_BLOCK_SIZE: usize = 1 << 20; // 1 MiB uncompressed per member
pub const BGZF_MAX_BLOCK_SIZE: usize = 65_280; // safely below 65,536 byte compressed limit
const IO_BUF_SIZE: usize = 256 * 1024;
const BGZF_HEADER_LEN: usize = 18;
const GZIP_HEADER_LEN: usize = 10;
const GZIP_TRAILER_LEN: usize = 8;
const BGZF_MAX_MEMBER_SIZE: usize = 65_536;
const PARALLEL_MMAP_READ_LIMIT: u64 = 512 * 1024 * 1024; // 512 MiB
const MIN_PARALLEL_SCAN_SIZE: usize = 128 * 1024; // 128 KiB
const MAX_SPECULATIVE_MEMBER_OUT: usize = 16 * 1024 * 1024; // 16 MiB cap before streaming fallback

/// Standard 28-byte BGZF empty EOF marker block (RFC 1952 + SAM/BAM spec).
pub const BGZF_EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43, 0x02,
    0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Standard 20-byte empty RFC 1952 gzip member.
const EMPTY_GZIP_MEMBER: [u8; 20] = [
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x03, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00,
];

#[derive(Clone, Copy, Debug)]
pub struct CompressConfig {
    pub level: u32,
    pub threads: usize,
    pub block_size: usize,
    pub bgzf: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct DecompressConfig {
    pub threads: usize,
}

#[derive(Clone, Copy, Debug)]
struct GzipHeader {
    payload_offset: usize,
    bsize: Option<usize>,
}

fn xfl_for_level(level: u32) -> u8 {
    if level >= 9 {
        2
    } else if level <= 1 {
        4
    } else {
        0
    }
}

/// Parse an RFC 1952 gzip member header starting at `data[0]`.
/// Returns `payload_offset` and optional BGZF `bsize` (total member length).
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
        // FEXTRA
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
        // FNAME
        let end = memchr::memchr(0, &data[pos..])?;
        pos += end + 1;
    }
    if (flg & 0x10) != 0 {
        // FCOMMENT
        let end = memchr::memchr(0, &data[pos..])?;
        pos += end + 1;
    }
    if (flg & 0x02) != 0 {
        // FHCRC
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

fn block_alloc_error(_: std::collections::TryReserveError) -> io::Error {
    io::ErrorKind::OutOfMemory.into()
}

fn block_buffer(capacity: usize) -> io::Result<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(capacity).map_err(block_alloc_error)?;
    Ok(buffer)
}

/// Compress `input` as one RFC 1952 gzip member appended to `out`.
/// Reuses `compressor` and `out` buffer to avoid per-chunk heap churn.
fn compress_gzip_member(
    compressor: &mut Compress,
    level: u32,
    input: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    out.try_reserve(BGZF_HEADER_LEN).map_err(block_alloc_error)?;
    let xfl = xfl_for_level(level);
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, xfl, 0xff]);
    deflate_raw_into(compressor, input, out)?;
    let crc = crc32fast::hash(input);
    let isize = input.len() as u32;
    out.try_reserve(GZIP_TRAILER_LEN).map_err(block_alloc_error)?;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&isize.to_le_bytes());
    Ok(())
}

/// Compress `input` into one or more valid BGZF members appended to `out`.
/// Automatically splits the chunk if compressed output would exceed 65,536 bytes.
fn compress_bgzf_members(
    compressor: &mut Compress,
    level: u32,
    input: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    let start = out.len();
    out.try_reserve(BGZF_HEADER_LEN).map_err(block_alloc_error)?;
    let xfl = xfl_for_level(level);
    out.extend_from_slice(&[
        0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, xfl, 0xff, 0x06, 0x00, b'B', b'C', 0x02,
        0x00, 0x00, 0x00,
    ]);
    deflate_raw_into(compressor, input, out)?;
    let crc = crc32fast::hash(input);
    let isize = input.len() as u32;
    out.try_reserve(GZIP_TRAILER_LEN).map_err(block_alloc_error)?;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&isize.to_le_bytes());

    let member_len = out.len() - start;
    if member_len > BGZF_MAX_MEMBER_SIZE {
        // Rare incompressible chunk: roll back and split in half.
        out.truncate(start);
        if input.len() <= 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot fit single byte into BGZF member",
            ));
        }
        let mid = input.len() / 2;
        compress_bgzf_members(compressor, level, &input[..mid], out)?;
        compress_bgzf_members(compressor, level, &input[mid..], out)?;
        return Ok(());
    }

    let bsize_minus_1 = (member_len - 1) as u16;
    let bytes = bsize_minus_1.to_le_bytes();
    out[start + 16] = bytes[0];
    out[start + 17] = bytes[1];
    Ok(())
}

fn deflate_raw_into(compressor: &mut Compress, input: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    compressor.reset();
    let needed = input.len() + 64;
    if out.capacity() - out.len() < needed {
        out.try_reserve(needed).map_err(block_alloc_error)?;
    }
    let mut in_pos = 0;
    loop {
        let before_in = compressor.total_in();
        let before_out = compressor.total_out();
        if out.len() == out.capacity() {
            out.try_reserve((input.len() / 2).max(4096)).map_err(block_alloc_error)?;
        }
        let status = compressor
            .compress_vec(&input[in_pos..], out, FlushCompress::Finish)
            .map_err(|e| io::Error::other(e.to_string()))?;
        let consumed = (compressor.total_in() - before_in) as usize;
        let produced = (compressor.total_out() - before_out) as usize;
        in_pos += consumed;
        match status {
            Status::StreamEnd => return Ok(()),
            Status::Ok => continue,
            Status::BufError => {
                if consumed == 0 && produced == 0 {
                    out.try_reserve(out.capacity().max(4096)).map_err(block_alloc_error)?;
                }
            }
        }
    }
}

fn read_chunk(reader: &mut impl Read, buf: &mut Vec<u8>, target: usize) -> io::Result<usize> {
    if buf.len() < target {
        buf.try_reserve_exact(target - buf.len()).map_err(block_alloc_error)?;
        buf.resize(target, 0);
    }
    let mut total = 0;
    while total < target {
        match reader.read(&mut buf[total..target]) {
            Ok(0) => break,
            Ok(got) => total += got,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => {
                buf.truncate(total);
                return Err(e);
            }
        }
    }
    buf.truncate(total);
    Ok(total)
}

/// Process complete small blocks inline without waiting for a full probe.
/// Hand the first crossing block to the pool. The CLI normalizes block sizes.
pub fn compress_pipe<R: Read + Send, W: Write>(
    mut reader: R,
    mut writer: W,
    cfg: CompressConfig,
    auto: bool,
) -> io::Result<()> {
    if !auto || workers(cfg.threads, true) == 1 {
        return compress_stream(reader, writer, cfg);
    }
    let probe = cfg.block_size.min(TINY_INPUT as usize + 1);
    let mut input = Vec::new();
    let mut out = Vec::new();
    let mut compressor = None;
    let mut seen = 0u64;
    loop {
        let n = read_chunk(&mut reader, &mut input, probe)?;
        if n == 0 {
            if cfg.bgzf {
                writer.write_all(&BGZF_EOF_BLOCK)?;
            } else if seen == 0 {
                writer.write_all(&EMPTY_GZIP_MEMBER)?;
            }
            return writer.flush();
        }
        seen += n as u64;
        if seen > TINY_INPUT {
            return compress_stream(io::Cursor::new(input).chain(reader), writer, cfg);
        }
        let codec = compressor.get_or_insert_with(|| Compress::new(Compression::new(cfg.level), false));
        out.clear();
        if cfg.bgzf {
            compress_bgzf_members(codec, cfg.level, &input, &mut out)?;
        } else {
            compress_gzip_member(codec, cfg.level, &input, &mut out)?;
        }
        writer.write_all(&out)?;
    }
}

pub fn compress_stream<R: Read + Send, W: Write>(
    mut reader: R,
    writer: W,
    cfg: CompressConfig,
) -> io::Result<()> {
    let mut bw = BufWriter::with_capacity(IO_BUF_SIZE, writer);
    let block_size = if cfg.bgzf {
        cfg.block_size.clamp(1, BGZF_MAX_BLOCK_SIZE)
    } else {
        cfg.block_size.max(1024)
    };
    let output_size = block_size
        .checked_add(BGZF_HEADER_LEN + GZIP_TRAILER_LEN + 64)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "block size too large"))?;
    let threads = workers(cfg.threads, true);

    if threads == 1 {
        let mut compressor = Compress::new(Compression::new(cfg.level), false);
        let mut in_buf = block_buffer(block_size)?;
        let mut out_buf = block_buffer(output_size)?;
        let mut any = false;
        loop {
            let n = read_chunk(&mut reader, &mut in_buf, block_size)?;
            if n == 0 {
                break;
            }
            any = true;
            out_buf.clear();
            if cfg.bgzf {
                compress_bgzf_members(&mut compressor, cfg.level, &in_buf, &mut out_buf)?;
            } else {
                compress_gzip_member(&mut compressor, cfg.level, &in_buf, &mut out_buf)?;
            }
            bw.write_all(&out_buf)?;
        }
        if cfg.bgzf {
            bw.write_all(&BGZF_EOF_BLOCK)?;
        } else if !any {
            bw.write_all(&EMPTY_GZIP_MEMBER)?;
        }
        return bw.flush();
    }

    let pool_size = threads * 2 + 2;
    let (in_free_tx, in_free_rx) = chan::bounded::<Vec<u8>>(pool_size);
    let (out_free_tx, out_free_rx) = chan::bounded::<Vec<u8>>(pool_size);
    let (slot_tx, slot_rx) = chan::bounded::<()>(pool_size);
    let (work_tx, work_rx) = chan::bounded::<(u64, Vec<u8>)>(threads * 2);
    let (res_tx, res_rx) = chan::bounded::<io::Result<(u64, Vec<u8>)>>(threads * 2);

    for _ in 0..pool_size {
        let _ = in_free_tx.send(block_buffer(block_size)?);
        let _ = out_free_tx.send(block_buffer(output_size)?);
        let _ = slot_tx.send(());
    }

    let cancelled = AtomicBool::new(false);
    let mut read_err: Option<io::Error> = None;
    let mut write_err: Option<io::Error> = None;
    let mut wrote_any = false;

    thread::scope(|s| {
        for _ in 0..threads {
            let work_rx = work_rx.clone();
            let res_tx = res_tx.clone();
            let in_free_tx = in_free_tx.clone();
            let out_free_rx = out_free_rx.clone();
            let cancelled = &cancelled;
            s.spawn(move || {
                let mut compressor = Compress::new(Compression::new(cfg.level), false);
                while let Ok((seq, in_buf)) = work_rx.recv() {
                    if cancelled.load(Ordering::Acquire) {
                        let _ = in_free_tx.try_send(in_buf);
                        break;
                    }
                    let mut out_buf = match out_free_rx.try_recv() {
                        Ok(buf) => buf,
                        Err(_) => match block_buffer(output_size) {
                            Ok(buf) => buf,
                            Err(e) => {
                                cancelled.store(true, Ordering::Release);
                                let _ = res_tx.send(Err(e));
                                break;
                            }
                        },
                    };
                    out_buf.clear();
                    let res = if cfg.bgzf {
                        compress_bgzf_members(&mut compressor, cfg.level, &in_buf, &mut out_buf)
                    } else {
                        compress_gzip_member(&mut compressor, cfg.level, &in_buf, &mut out_buf)
                    };
                    let _ = in_free_tx.try_send(in_buf);
                    match res {
                        Ok(()) => {
                            if cancelled.load(Ordering::Acquire)
                                || res_tx.send(Ok((seq, out_buf))).is_err()
                            {
                                break;
                            }
                        }
                        Err(e) => {
                            cancelled.store(true, Ordering::Release);
                            let _ = res_tx.send(Err(e));
                            break;
                        }
                    }
                }
            });
        }
        drop(work_rx);
        drop(res_tx);
        drop(in_free_tx);
        drop(out_free_rx);

        // Reader thread: gated by slot_rx so pending + in-flight chunks <= pool_size.
        let cancelled_r = &cancelled;
        let reader_handle = s.spawn(move || -> io::Result<u64> {
            let mut seq = 0u64;
            loop {
                if cancelled_r.load(Ordering::Acquire) || slot_rx.recv().is_err() {
                    break;
                }
                if cancelled_r.load(Ordering::Acquire) {
                    break;
                }
                let mut in_buf = match in_free_rx.try_recv() {
                    Ok(buf) => buf,
                    Err(_) => block_buffer(block_size)?,
                };
                let n = read_chunk(&mut reader, &mut in_buf, block_size)?;
                if n == 0 {
                    break;
                }
                if cancelled_r.load(Ordering::Acquire) || work_tx.send((seq, in_buf)).is_err() {
                    break;
                }
                seq += 1;
            }
            drop(work_tx);
            Ok(seq)
        });

        // Writer loop on current thread: releases a slot only after bytes are written.
        let mut next_seq = 0u64;
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        while let Ok(msg) = res_rx.recv() {
            match msg {
                Ok((seq, out_buf)) => {
                    pending.insert(seq, out_buf);
                    while let Some(buf) = pending.remove(&next_seq) {
                        wrote_any = true;
                        if let Err(e) = bw.write_all(&buf) {
                            cancelled.store(true, Ordering::Release);
                            write_err = Some(e);
                            break;
                        }
                        let _ = out_free_tx.try_send(buf);
                        let _ = slot_tx.try_send(());
                        next_seq += 1;
                    }
                    if write_err.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    cancelled.store(true, Ordering::Release);
                    write_err = Some(e);
                    break;
                }
            }
        }
        cancelled.store(true, Ordering::Release);
        drop(slot_tx);
        drop(out_free_tx);
        drop(res_rx);

        match reader_handle.join() {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => read_err = Some(e),
            Err(_) => read_err = Some(io::Error::other("reader thread panicked")),
        }
    });

    if let Some(e) = write_err {
        return Err(e);
    }
    if let Some(e) = read_err {
        return Err(e);
    }
    if cfg.bgzf {
        bw.write_all(&BGZF_EOF_BLOCK)?;
    } else if !wrote_any {
        bw.write_all(&EMPTY_GZIP_MEMBER)?;
    }
    bw.flush()
}

/// Inflate a single RFC 1952 gzip member from the start of `data` into `out` (appended).
/// Verifies CRC-32 and ISIZE trailer. Returns total bytes consumed from `data`.
/// `max_out` bounds per-member output growth (used by speculative parallel decoding).
fn inflate_member_into(
    decompress: &mut Decompress,
    data: &[u8],
    out: &mut Vec<u8>,
    max_out: Option<usize>,
) -> io::Result<usize> {
    let hdr = parse_gzip_header(data)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"))?;
    let payload = &data[hdr.payload_offset..];
    decompress.reset(false);

    let out_start = out.len();
    // T9: cap initial reservation instead of multiplying entire remaining file by 4.
    let init_cap = if hdr.bsize.is_some() {
        BGZF_MAX_BLOCK_SIZE
    } else {
        data.len().saturating_mul(2).clamp(65_536, DEFAULT_BLOCK_SIZE)
    };
    if out.capacity() - out.len() < init_cap {
        out.try_reserve(init_cap).map_err(block_alloc_error)?;
    }

    let mut in_pos = 0usize;
    loop {
        let before_in = decompress.total_in();
        let before_out = decompress.total_out();
        if out.len() == out.capacity() {
            let grow = (out.capacity() - out_start).clamp(65_536, 4 * 1024 * 1024);
            let grow = match max_out {
                Some(limit) => grow.min(limit.saturating_add(65_536).saturating_sub(out.len() - out_start)),
                None => grow,
            };
            if grow == 0 {
                return Err(io::Error::other("member exceeds speculative output cap"));
            }
            out.try_reserve(grow).map_err(block_alloc_error)?;
        }
        let status = decompress
            .decompress_vec(&payload[in_pos..], out, FlushDecompress::None)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        // A final inflate can cross the cap and return StreamEnd together (#35).
        if let Some(limit) = max_out {
            if out.len() - out_start > limit {
                return Err(io::Error::other("member exceeds speculative output cap"));
            }
        }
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
                    let grow = (out.capacity() - out_start).clamp(65_536, 4 * 1024 * 1024);
                    out.try_reserve(grow).map_err(block_alloc_error)?;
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
                    let grow = (out.capacity() - out_start).clamp(65_536, 4 * 1024 * 1024);
                    out.try_reserve(grow).map_err(block_alloc_error)?;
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

/// Exact BGZF member range scan. Returns `None` if stream is not pure valid BGZF.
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

/// Scan candidate RFC 1952 member start offsets using SIMD `memchr`.
/// False positives are strictly rejected by full deflate + CRC-32 + ISIZE verification.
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

/// Fast single-stream streaming inflate via `zlib-rs` (handles concatenated members).
/// Reuses one `Decompress` state and bounded I/O buffers.
pub fn decompress_stream_single<R: Read, W: Write>(reader: R, writer: W) -> io::Result<()> {
    let mut br = BufReader::with_capacity(IO_BUF_SIZE, reader);
    let mut bw = BufWriter::with_capacity(IO_BUF_SIZE, writer);
    let mut decompress = Decompress::new(false);
    let mut out_buf = vec![0u8; IO_BUF_SIZE];
    let mut hdr_buf = [0u8; GZIP_HEADER_LEN];
    let mut trailer_buf = [0u8; GZIP_TRAILER_LEN];
    let mut member_count = 0usize;

    loop {
        // Read 10-byte header (or detect clean EOF between members).
        let first = read_exact_or_eof(&mut br, &mut hdr_buf)?;
        if !first {
            if member_count == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "empty gzip input",
                ));
            }
            return bw.flush();
        }
        member_count += 1;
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
            br.read_exact(&mut xlen_b)?;
            let xlen = u16::from_le_bytes(xlen_b) as usize;
            skip_bytes(&mut br, xlen)?;
        }
        if (flg & 0x08) != 0 {
            skip_cstr(&mut br)?;
        }
        if (flg & 0x10) != 0 {
            skip_cstr(&mut br)?;
        }
        if (flg & 0x02) != 0 {
            skip_bytes(&mut br, 2)?;
        }

        decompress.reset(false);
        let mut hasher = crc32fast::Hasher::new();
        let mut isize_acc: u32 = 0;

        loop {
            let avail = br.fill_buf()?;
            if avail.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip stream",
                ));
            }
            let before_in = decompress.total_in();
            let before_out = decompress.total_out();
            let status = decompress
                .decompress(avail, &mut out_buf, FlushDecompress::None)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let consumed = (decompress.total_in() - before_in) as usize;
            let produced = (decompress.total_out() - before_out) as usize;
            br.consume(consumed);
            if produced > 0 {
                let slice = &out_buf[..produced];
                hasher.update(slice);
                isize_acc = isize_acc.wrapping_add(produced as u32);
                bw.write_all(slice)?;
            }
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {
                    if consumed == 0 && produced == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupt gzip deflate stream",
                        ));
                    }
                }
            }
        }

        br.read_exact(&mut trailer_buf)?;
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
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip CRC-32 or ISIZE mismatch",
            ));
        }
    }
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

/// Decompress an in-memory buffer of gzip bytes in parallel when multi-member/BGZF.
pub fn decompress_bytes<W: Write>(data: &[u8], writer: W, cfg: DecompressConfig) -> io::Result<()> {
    let threads = workers(cfg.threads, false);
    if data.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty gzip input",
        ));
    }
    if threads == 1 || data.len() < MIN_PARALLEL_SCAN_SIZE {
        return decompress_stream_single(io::Cursor::new(data), writer);
    }

    // 1. Fast exact path for BGZF streams.
    if let Some(ranges) = scan_bgzf_members(data) {
        if ranges.len() > 1 {
            return decompress_bgzf_parallel(data, &ranges, writer, threads);
        }
        return decompress_stream_single(io::Cursor::new(data), writer);
    }

    // 2. Verified speculative parallel path for concatenated multi-member gzip streams.
    let cands = scan_candidate_offsets(data);
    if cands.len() <= 1 {
        return decompress_stream_single(io::Cursor::new(data), writer);
    }
    decompress_multimember_parallel(data, &cands, writer, threads)
}

fn decompress_bgzf_parallel<W: Write>(
    data: &[u8],
    ranges: &[(usize, usize)],
    writer: W,
    threads: usize,
) -> io::Result<()> {
    let mut bw = BufWriter::with_capacity(IO_BUF_SIZE, writer);
    let total = ranges.len();
    let pool_size = threads * 2 + 2;
    let (out_free_tx, out_free_rx) = chan::bounded::<Vec<u8>>(pool_size);
    let (res_tx, res_rx) = chan::bounded::<io::Result<(usize, Vec<u8>)>>(threads * 2);
    for _ in 0..pool_size {
        let _ = out_free_tx.send(Vec::with_capacity(BGZF_MAX_BLOCK_SIZE));
    }

    let next_idx = AtomicUsize::new(0);
    let expected_idx = AtomicUsize::new(0);
    let window = threads * 4;
    let mut write_err: Option<io::Error> = None;

    thread::scope(|s| {
        for _ in 0..threads {
            let res_tx = res_tx.clone();
            let out_free_rx = out_free_rx.clone();
            let next_idx_ref = &next_idx;
            let expected_ref = &expected_idx;
            s.spawn(move || {
                let mut decompress = Decompress::new(false);
                loop {
                    let cur = next_idx_ref.load(Ordering::Relaxed);
                    if cur >= total {
                        break;
                    }
                    if cur >= expected_ref.load(Ordering::Acquire).saturating_add(window) {
                        thread::yield_now();
                        continue;
                    }
                    let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let (start, end) = ranges[idx];
                    let mut out_buf = out_free_rx
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(BGZF_MAX_BLOCK_SIZE));
                    out_buf.clear();
                    let res = inflate_bgzf(&mut decompress, &data[start..end], &mut out_buf);
                    match res {
                        Ok(()) => {
                            if res_tx.send(Ok((idx, out_buf))).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = res_tx.send(Err(e));
                            break;
                        }
                    }
                }
            });
        }
        drop(res_tx);
        drop(out_free_rx);

        let mut expected = 0usize;
        let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        while let Ok(msg) = res_rx.recv() {
            match msg {
                Ok((idx, out_buf)) => {
                    pending.insert(idx, out_buf);
                    while let Some(buf) = pending.remove(&expected) {
                        if let Err(e) = bw.write_all(&buf) {
                            write_err = Some(e);
                            break;
                        }
                        let _ = out_free_tx.try_send(buf);
                        expected += 1;
                        expected_idx.store(expected, Ordering::Release);
                    }
                    if write_err.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    write_err = Some(e);
                    break;
                }
            }
        }
        drop(out_free_tx);
        drop(res_rx);
        expected_idx.store(total, Ordering::Release);
    });

    if let Some(e) = write_err {
        return Err(e);
    }
    bw.flush()
}

struct CandResult {
    idx: usize,
    pos: usize,
    outcome: Option<(usize, Vec<u8>)>,
}

fn decompress_multimember_parallel<W: Write>(
    data: &[u8],
    cands: &[usize],
    writer: W,
    threads: usize,
) -> io::Result<()> {
    let mut bw = BufWriter::with_capacity(IO_BUF_SIZE, writer);
    let total = cands.len();
    let pool_size = threads * 2 + 2;
    let (out_free_tx, out_free_rx) = chan::bounded::<Vec<u8>>(pool_size);
    let (res_tx, res_rx) = chan::bounded::<CandResult>(threads * 2);
    for _ in 0..pool_size {
        let _ = out_free_tx.send(Vec::with_capacity(DEFAULT_BLOCK_SIZE));
    }

    let next_idx = AtomicUsize::new(0);
    let expected_cand = AtomicUsize::new(0);
    let window = threads * 4;
    let mut expected_pos = 0usize;
    let mut write_err: Option<io::Error> = None;

    thread::scope(|s| {
        for _ in 0..threads {
            let res_tx = res_tx.clone();
            let out_free_rx = out_free_rx.clone();
            let next_idx_ref = &next_idx;
            let expected_ref = &expected_cand;
            s.spawn(move || {
                let mut decompress = Decompress::new(false);
                loop {
                    let cur = next_idx_ref.load(Ordering::Relaxed);
                    if cur >= total {
                        break;
                    }
                    if cur >= expected_ref.load(Ordering::Acquire).saturating_add(window) {
                        thread::yield_now();
                        continue;
                    }
                    let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let pos = cands[idx];
                    let mut out_buf = out_free_rx
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(DEFAULT_BLOCK_SIZE));
                    out_buf.clear();
                    // T9: cap per-member speculative inflate; oversized members fall back to streaming.
                    let outcome = match inflate_member_into(
                        &mut decompress,
                        &data[pos..],
                        &mut out_buf,
                        Some(MAX_SPECULATIVE_MEMBER_OUT),
                    ) {
                        Ok(consumed) => Some((consumed, out_buf)),
                        Err(_) => {
                            out_buf.clear();
                            None
                        }
                    };
                    if res_tx
                        .send(CandResult { idx, pos, outcome })
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
        drop(res_tx);
        drop(out_free_rx);

        let mut next_cand_idx = 0usize;
        let mut pending: BTreeMap<usize, CandResult> = BTreeMap::new();
        let mut fallback_dec = Decompress::new(false);
        let mut fallback_buf = Vec::new();

        while let Ok(msg) = res_rx.recv() {
            pending.insert(msg.idx, msg);
            while let Some(item) = pending.remove(&next_cand_idx) {
                next_cand_idx += 1;
                expected_cand.store(next_cand_idx, Ordering::Release);
                if item.pos < expected_pos {
                    // False positive inside an already-verified member.
                    if let Some((_, buf)) = item.outcome {
                        let _ = out_free_tx.try_send(buf);
                    }
                    continue;
                }
                if item.pos > expected_pos {
                    // A real boundary was missed; inflate synchronously from expected_pos.
                    while expected_pos < item.pos && expected_pos < data.len() {
                        fallback_buf.clear();
                        match inflate_member_into(
                            &mut fallback_dec,
                            &data[expected_pos..],
                            &mut fallback_buf,
                            None,
                        ) {
                            Ok(consumed) => {
                                if let Err(e) = bw.write_all(&fallback_buf) {
                                    write_err = Some(e);
                                    break;
                                }
                                expected_pos += consumed;
                            }
                            Err(e) => {
                                write_err = Some(e);
                                break;
                            }
                        }
                    }
                    if write_err.is_some() {
                        break;
                    }
                    if item.pos < expected_pos {
                        if let Some((_, buf)) = item.outcome {
                            let _ = out_free_tx.try_send(buf);
                        }
                        continue;
                    }
                }

                // Now item.pos == expected_pos.
                match item.outcome {
                    Some((consumed, buf)) => {
                        if let Err(e) = bw.write_all(&buf) {
                            write_err = Some(e);
                            break;
                        }
                        expected_pos += consumed;
                        let _ = out_free_tx.try_send(buf);
                    }
                    None => {
                        // Oversized member (> MAX_SPECULATIVE_MEMBER_OUT) or missed boundary:
                        // stream directly from expected_pos with bounded memory.
                        if let Err(e) =
                            decompress_single_member_streaming(data, &mut expected_pos, &mut bw, &mut fallback_dec)
                        {
                            write_err = Some(e);
                            break;
                        }
                    }
                }
            }
            if write_err.is_some() {
                break;
            }
        }
        drop(out_free_tx);
        drop(res_rx);
        expected_cand.store(total, Ordering::Release);

        if write_err.is_none() {
            while expected_pos < data.len() {
                if let Err(e) =
                    decompress_single_member_streaming(data, &mut expected_pos, &mut bw, &mut fallback_dec)
                {
                    write_err = Some(e);
                    break;
                }
            }
        }
    });

    if let Some(e) = write_err {
        return Err(e);
    }
    bw.flush()
}

/// Stream a single RFC 1952 gzip member from `data[*pos..]` with bounded 256 KiB output buffer.
fn decompress_single_member_streaming<W: Write>(
    data: &[u8],
    pos: &mut usize,
    writer: &mut W,
    decompress: &mut Decompress,
) -> io::Result<()> {
    let slice = &data[*pos..];
    let hdr = parse_gzip_header(slice)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"))?;
    let payload = &slice[hdr.payload_offset..];
    decompress.reset(false);
    let mut out_buf = [0u8; IO_BUF_SIZE];
    let mut hasher = crc32fast::Hasher::new();
    let mut isize_acc: u32 = 0;
    let mut in_pos = 0usize;

    loop {
        let before_in = decompress.total_in();
        let before_out = decompress.total_out();
        let status = decompress
            .decompress(&payload[in_pos..], &mut out_buf, FlushDecompress::None)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let consumed = (decompress.total_in() - before_in) as usize;
        let produced = (decompress.total_out() - before_out) as usize;
        in_pos += consumed;
        if produced > 0 {
            let chunk = &out_buf[..produced];
            hasher.update(chunk);
            isize_acc = isize_acc.wrapping_add(produced as u32);
            writer.write_all(chunk)?;
        }
        match status {
            Status::StreamEnd => break,
            Status::Ok | Status::BufError => {
                if consumed == 0 && produced == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated gzip stream",
                    ));
                }
            }
        }
    }

    let trailer_pos = hdr.payload_offset + in_pos;
    if trailer_pos + GZIP_TRAILER_LEN > slice.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated gzip trailer",
        ));
    }
    let expected_crc = u32::from_le_bytes([
        slice[trailer_pos],
        slice[trailer_pos + 1],
        slice[trailer_pos + 2],
        slice[trailer_pos + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        slice[trailer_pos + 4],
        slice[trailer_pos + 5],
        slice[trailer_pos + 6],
        slice[trailer_pos + 7],
    ]);
    if hasher.finalize() != expected_crc || isize_acc != expected_isize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "gzip CRC-32 or ISIZE mismatch",
        ));
    }
    *pos += trailer_pos + GZIP_TRAILER_LEN;
    Ok(())
}

/// Read an exact BGZF header (if present) and return `(bsize, header_bytes)`.
/// If the stream is valid EOF before any bytes, returns `Ok(None)`.
/// If bytes are not a valid BGZF BC-header, returns `Ok(Some((None, prefix)))` so caller can fall back.
fn try_read_bgzf_block(
    r: &mut impl Read,
    buf: &mut Vec<u8>,
) -> io::Result<Option<(bool, usize)>> {
    let mut hdr = [0u8; GZIP_HEADER_LEN];
    if !read_exact_or_eof(r, &mut hdr)? {
        return Ok(None);
    }
    buf.clear();
    buf.extend_from_slice(&hdr);
    if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 || (hdr[3] & 0xe0) != 0 {
        return Ok(Some((false, buf.len())));
    }
    if (hdr[3] & 0x04) == 0 {
        // No FEXTRA -> ordinary gzip stream.
        return Ok(Some((false, buf.len())));
    }
    // Peek FEXTRA header: need XLEN (2) + SI1/SI2/SLEN/BSIZE-1 (6) for standard 18-byte BGZF.
    let mut extra_hdr = [0u8; 8];
    let got = read_up_to(r, &mut extra_hdr)?;
    buf.extend_from_slice(&extra_hdr[..got]);
    if got < 8 {
        return Ok(Some((false, buf.len())));
    }
    let xlen = u16::from_le_bytes([extra_hdr[0], extra_hdr[1]]);
    if xlen != 6 || extra_hdr[2] != b'B' || extra_hdr[3] != b'C' || extra_hdr[4] != 2 || extra_hdr[5] != 0 {
        return Ok(Some((false, buf.len())));
    }
    let bsize = (u16::from_le_bytes([extra_hdr[6], extra_hdr[7]]) as usize) + 1;
    if !(BGZF_HEADER_LEN + GZIP_TRAILER_LEN..=BGZF_MAX_MEMBER_SIZE).contains(&bsize) {
        return Ok(Some((false, buf.len())));
    }
    let rem = bsize - BGZF_HEADER_LEN;
    let start = buf.len();
    buf.resize(start + rem, 0);
    if let Err(e) = r.read_exact(&mut buf[start..start + rem]) {
        buf.truncate(start);
        return Err(e);
    }
    Ok(Some((true, bsize)))
}

fn read_up_to(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Auto stdin starts inline so a short pipe never starts a pool. Decode BGZF
/// blocks as they arrive, without holding up output to wait for a size probe.
/// An ordinary gzip member (also a mixed tail) switches to streaming inflate.
pub fn decompress_pipe<R: Read + Send, W: Write>(
    reader: R,
    mut writer: W,
    cfg: DecompressConfig,
    auto: bool,
) -> io::Result<()> {
    if !auto || workers(cfg.threads, true) == 1 {
        return decompress_stream_auto(reader, writer, cfg);
    }
    let mut br = BufReader::with_capacity(IO_BUF_SIZE, reader);
    let mut block = Vec::new();
    let mut out = Vec::new();
    let mut decoder = Decompress::new(false);
    let mut seen = 0u64;
    loop {
        match try_read_bgzf_block(&mut br, &mut block)? {
            None if seen > 0 => return writer.flush(),
            None => return Err(io::Error::new(io::ErrorKind::InvalidData, "empty gzip input")),
            Some((false, _)) => {
                return decompress_stream_single(io::Cursor::new(block).chain(br), writer);
            }
            Some((true, size)) => seen += size as u64,
        }
        if seen > TINY_INPUT {
            return decompress_stream_auto(io::Cursor::new(block).chain(br), writer, cfg);
        }
        out.clear();
        inflate_bgzf(&mut decoder, &block, &mut out)?;
        writer.write_all(&out)?;
    }
}

fn inflate_bgzf(decoder: &mut Decompress, block: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    let consumed = inflate_member_into(decoder, block, out, Some(BGZF_MAX_MEMBER_SIZE))?;
    if consumed != block.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF member length mismatch",
        ));
    }
    Ok(())
}

/// T10: Bounded parallel BGZF streaming decoder for pipes and files >512 MiB.
/// Handles concatenated BGZF streams (multiple EOF marker blocks), ordered writes,
/// strict backpressure, immediate error propagation, and clean fallback for non-BGZF gzip.
pub fn decompress_stream_auto<R: Read + Send, W: Write>(
    reader: R,
    writer: W,
    cfg: DecompressConfig,
) -> io::Result<()> {
    let threads = workers(cfg.threads, true);
    if threads == 1 {
        return decompress_stream_single(reader, writer);
    }

    let mut br = BufReader::with_capacity(IO_BUF_SIZE, reader);
    let mut first_buf = Vec::with_capacity(BGZF_MAX_MEMBER_SIZE);
    match try_read_bgzf_block(&mut br, &mut first_buf)? {
        None => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty gzip input",
            ));
        }
        Some((false, _)) => {
            // Not BGZF: seamlessly chain the prefix bytes into single-stream inflate.
            let chained = io::Cursor::new(first_buf).chain(br);
            return decompress_stream_single(chained, writer);
        }
        Some((true, _)) => {}
    }

    let mut bw = BufWriter::with_capacity(IO_BUF_SIZE, writer);
    let pool_size = threads * 2 + 2;
    let (in_free_tx, in_free_rx) = chan::bounded::<Vec<u8>>(pool_size);
    let (out_free_tx, out_free_rx) = chan::bounded::<Vec<u8>>(pool_size);
    let (slot_tx, slot_rx) = chan::bounded::<()>(pool_size);
    let (work_tx, work_rx) = chan::bounded::<(u64, Vec<u8>)>(threads * 2);
    let (res_tx, res_rx) = chan::bounded::<io::Result<(u64, Vec<u8>)>>(threads * 2);

    for _ in 0..pool_size {
        let _ = in_free_tx.send(Vec::with_capacity(BGZF_MAX_MEMBER_SIZE));
        let _ = out_free_tx.send(Vec::with_capacity(BGZF_MAX_BLOCK_SIZE));
        let _ = slot_tx.send(());
    }

    // Consume one slot for block 0 already read.
    let _ = slot_rx.recv();
    let cancelled = AtomicBool::new(false);
    let mut read_err: Option<io::Error> = None;
    let mut write_err: Option<io::Error> = None;
    type MixedTail<T> = (BufReader<T>, u64, Vec<u8>);
    let mut fallback_tail: Option<MixedTail<R>> = None;

    thread::scope(|s| {
        for _ in 0..threads {
            let work_rx = work_rx.clone();
            let res_tx = res_tx.clone();
            let in_free_tx = in_free_tx.clone();
            let out_free_rx = out_free_rx.clone();
            let cancelled = &cancelled;
            s.spawn(move || {
                let mut decompress = Decompress::new(false);
                while let Ok((seq, in_buf)) = work_rx.recv() {
                    if cancelled.load(Ordering::Acquire) {
                        let _ = in_free_tx.try_send(in_buf);
                        break;
                    }
                    let mut out_buf = out_free_rx
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(BGZF_MAX_BLOCK_SIZE));
                    out_buf.clear();
                    let res = inflate_bgzf(&mut decompress, &in_buf, &mut out_buf);
                    let _ = in_free_tx.try_send(in_buf);
                    match res {
                        Ok(()) => {
                            if cancelled.load(Ordering::Acquire)
                                || res_tx.send(Ok((seq, out_buf))).is_err()
                            {
                                break;
                            }
                        }
                        Err(e) => {
                            cancelled.store(true, Ordering::Release);
                            let _ = res_tx.send(Err(e));
                            break;
                        }
                    }
                }
            });
        }
        drop(work_rx);
        drop(res_tx);
        drop(in_free_tx);
        drop(out_free_rx);

        // Dispatch block 0 first, then stream subsequent blocks.
        let cancelled_r = &cancelled;
        let reader_handle = s.spawn(move || -> io::Result<Option<MixedTail<R>>> {
            if work_tx.send((0, first_buf)).is_err() {
                return Ok(None);
            }
            let mut seq = 1u64;
            loop {
                if cancelled_r.load(Ordering::Acquire) || slot_rx.recv().is_err() {
                    break;
                }
                if cancelled_r.load(Ordering::Acquire) {
                    break;
                }
                let mut in_buf = in_free_rx
                    .try_recv()
                    .unwrap_or_else(|_| Vec::with_capacity(BGZF_MAX_MEMBER_SIZE));
                match try_read_bgzf_block(&mut br, &mut in_buf)? {
                    None => break,
                    Some((false, _)) => {
                        // Mid-stream non-BGZF concatenated member: drain workers then stream tail.
                        drop(work_tx);
                        return Ok(Some((br, seq, in_buf)));
                    }
                    Some((true, _)) => {
                        if cancelled_r.load(Ordering::Acquire)
                            || work_tx.send((seq, in_buf)).is_err()
                        {
                            break;
                        }
                        seq += 1;
                    }
                }
            }
            drop(work_tx);
            Ok(None)
        });

        let mut next_seq = 0u64;
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        while let Ok(msg) = res_rx.recv() {
            match msg {
                Ok((seq, out_buf)) => {
                    pending.insert(seq, out_buf);
                    while let Some(buf) = pending.remove(&next_seq) {
                        if let Err(e) = bw.write_all(&buf) {
                            cancelled.store(true, Ordering::Release);
                            write_err = Some(e);
                            break;
                        }
                        let _ = out_free_tx.try_send(buf);
                        let _ = slot_tx.try_send(());
                        next_seq += 1;
                    }
                    if write_err.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    cancelled.store(true, Ordering::Release);
                    write_err = Some(e);
                    break;
                }
            }
        }
        cancelled.store(true, Ordering::Release);
        drop(slot_tx);
        drop(out_free_tx);
        drop(res_rx);

        match reader_handle.join() {
            Ok(Ok(tail)) => fallback_tail = tail,
            Ok(Err(e)) => read_err = Some(e),
            Err(_) => read_err = Some(io::Error::other("BGZF reader thread panicked")),
        }
    });

    if let Some(e) = write_err {
        return Err(e);
    }
    if let Some(e) = read_err {
        return Err(e);
    }
    if let Some((br, _tail_seq, prefix)) = fallback_tail {
        // Mixed BGZF prefix + ordinary gzip tail: flush ordered BGZF output and stream remainder.
        bw.flush()?;
        let chained = io::Cursor::new(prefix).chain(br);
        return decompress_stream_single(chained, bw);
    }
    bw.flush()
}

// The window is a compressed-input budget, independent of file size.
// Each speculative result is limited to 2 MiB of decoded data (the allocator
// and codec can use additional space). Workers are joined before the next
// batch, so speculative results cannot grow with file length.
const LARGE_MEMBER_WINDOW: usize = 8 * 1024 * 1024;
const LARGE_MEMBER_OUTPUT_LIMIT: usize = 2 * 1024 * 1024;
const LARGE_CANDIDATE_LIMIT: usize = 4096;

fn plain_member_header(data: &[u8]) -> bool {
    data.starts_with(&[0x1f, 0x8b, 0x08, 0x00])
}

/// Probe candidate members in a bounded window. Only the contiguous prefix
/// beginning at a trusted member boundary may be written. A candidate inside
/// compressed payload is never committed, even if it happens to inflate.
/// Optional headers, BGZF, incomplete/oversized members and malformed input
/// are delegated back to the existing streaming decoder at that boundary.
fn verified_large_prefix<W: Write>(
    data: &[u8],
    writer: &mut W,
    threads: usize,
) -> io::Result<usize> {
    if !plain_member_header(data) {
        return Ok(0);
    }
    let mut candidates = vec![0usize];
    for off in memchr::memchr_iter(0x1f, &data[1..]) {
        let pos = off + 1;
        if plain_member_header(&data[pos..]) {
            if candidates.len() >= LARGE_CANDIDATE_LIMIT {
                // Very dense false positives or tiny members: preserve the
                // known boundary and use the streaming reader.
                return Ok(0);
            }
            candidates.push(pos);
        }
    }

    let mut expected = 0usize;
    let mut i = 0usize;
    while i < candidates.len() && expected < data.len() {
        while i < candidates.len() && candidates[i] < expected {
            i += 1;
        }
        if candidates.get(i).copied() != Some(expected) {
            break;
        }
        let end = (i + threads).min(candidates.len());
        let batch = &candidates[i..end];
        let results = thread::scope(|scope| -> io::Result<Vec<_>> {
            let mut handles = Vec::with_capacity(batch.len());
            for &pos in batch {
                handles.push(thread::Builder::new().spawn_scoped(scope, move || {
                    let mut decoder = Decompress::new(false);
                    let mut out = Vec::new();
                    inflate_member_into(
                        &mut decoder,
                        &data[pos..],
                        &mut out,
                        Some(LARGE_MEMBER_OUTPUT_LIMIT),
                    )
                    .map(|consumed| (consumed, out))
                })?);
            }
            handles.into_iter().map(|h| {
                h.join().map_err(|_| io::Error::other("gzip worker panicked"))
            }).collect()
        })?;
        for (&pos, result) in batch.iter().zip(results) {
            if pos < expected {
                continue;
            }
            if pos != expected {
                return Ok(expected);
            }
            let Ok((consumed, out)) = result else {
                return Ok(expected);
            };
            // inflate_member_into verifies CRC32, ISIZE, stream end and
            // trailer. Only a chain of verified extents is authoritative.
            if consumed == 0 || consumed > data.len() - expected {
                return Ok(expected);
            }
            writer.write_all(&out)?;
            expected += consumed;
        }
        i = end;
    }
    Ok(expected)
}

fn decode_large_windows<W: Write>(
    file: &mut std::fs::File,
    writer: W,
    threads: usize,
    window: usize,
    cfg: DecompressConfig,
) -> io::Result<()> {
    let mut buffer = block_buffer(window)?;
    buffer.resize(window, 0);
    let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, writer);
    let mut pos = file.stream_position()?;
    loop {
        file.seek(SeekFrom::Start(pos))?;
        let n = read_up_to(file, &mut buffer)?;
        if n == 0 {
            return writer.flush();
        }
        let used = verified_large_prefix(&buffer[..n], &mut writer, threads)?;
        if used == 0 {
            // No speculative output has been written for this window. Start
            // at the exact trusted boundary (e.g. a large single deflate
            // member) and preserve the existing format/error behavior.
            file.seek(SeekFrom::Start(pos))?;
            return decompress_stream_auto(file, writer, cfg);
        }
        pos = pos.checked_add(used as u64).ok_or_else(||
            io::Error::new(io::ErrorKind::InvalidData, "gzip offset overflow"))?;
        // Reread only the uncommitted tail of the window. This avoids
        // stitching together a guessed or partially verified member.
    }
}

/// Opt-in accelerated large ordinary multi-member gzip. It is not a
/// general single-member DEFLATE checkpoint decoder.
pub fn decompress_file_large_members<W: Write>(
    file: &mut std::fs::File,
    writer: W,
    cfg: DecompressConfig,
) -> io::Result<()> {
    let threads = workers(cfg.threads, false);
    let meta = file.metadata()?;
    if threads < 2 || !meta.is_file() || meta.len() <= PARALLEL_MMAP_READ_LIMIT {
        return decompress_file(file, writer, cfg);
    }
    // Preserve the established BGZF streaming path and avoid loading any
    // extra window for an optional-header file.
    let pos = file.stream_position()?;
    let mut header = [0u8; 4];
    let n = read_up_to(file, &mut header)?;
    file.seek(SeekFrom::Start(pos))?;
    if n != header.len() || !plain_member_header(&header) {
        return decompress_file(file, writer, cfg);
    }
    decode_large_windows(file, writer, threads, LARGE_MEMBER_WINDOW, cfg)
}

pub fn decompress_file<W: Write>(
    file: &mut std::fs::File,
    writer: W,
    cfg: DecompressConfig,
) -> io::Result<()> {
    // Avoid reading an entire file into memory when decoding will be inline.
    if workers(cfg.threads, false) == 1 {
        return decompress_stream_single(file, writer);
    }
    let meta = file.metadata()?;
    if meta.is_file() && meta.len() <= PARALLEL_MMAP_READ_LIMIT && meta.len() >= MIN_PARALLEL_SCAN_SIZE as u64 {
        let mut data = Vec::with_capacity(meta.len() as usize);
        file.read_to_end(&mut data)?;
        decompress_bytes(&data, writer, cfg)
    } else {
        decompress_stream_auto(file, writer, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_window_commits_verified_prefix_only() {
        let parts = [vec![b'A'; 70_000], vec![b'B'; 80_000], vec![b'C'; 90_000]];
        let mut encoded = Vec::new();
        let mut compressor = Compress::new(Compression::new(4), false);
        let mut ends = Vec::new();
        for part in &parts {
            compress_gzip_member(&mut compressor, 4, part, &mut encoded).unwrap();
            ends.push(encoded.len());
        }
        let mut out = Vec::new();
        assert_eq!(verified_large_prefix(&encoded[..ends[1] + 5], &mut out, 3).unwrap(), ends[1]);
        assert_eq!(out, parts[..2].concat());
        let mut out = Vec::new();
        assert_eq!(verified_large_prefix(&encoded, &mut out, 3).unwrap(), encoded.len());
        assert_eq!(out, parts.concat());

        // Corrupt second member's CRC. The first is accepted, but no bytes
        // from the corrupted candidate or later member may be committed.
        encoded[ends[1] - 8] ^= 1;
        let mut out = Vec::new();
        assert_eq!(verified_large_prefix(&encoded, &mut out, 3).unwrap(), ends[0]);
        assert_eq!(out, parts[0]);
        assert!(decompress_stream_single(&encoded[..], io::sink()).is_err());
    }

    #[test]
    fn large_window_oversized_member_is_not_accepted() {
        let raw = vec![b'Z'; LARGE_MEMBER_OUTPUT_LIMIT + 1];
        let mut encoded = Vec::new();
        let mut compressor = Compress::new(Compression::new(4), false);
        compress_gzip_member(&mut compressor, 4, &raw, &mut encoded).unwrap();
        let mut out = Vec::new();
        assert_eq!(verified_large_prefix(&encoded, &mut out, 4).unwrap(), 0);
        assert!(out.is_empty());
        decompress_stream_single(&encoded[..], &mut out).unwrap();
        assert_eq!(out, raw);
    }


    #[test]
    fn mt24_counts_the_writer_and_optional_reader() {
        for budget in 1..=64 {
            for streaming in [false, true] {
                let count = workers(budget, streaming);
                let live = if count == 1 { 1 } else { count + 1 + usize::from(streaming) };
                assert!(live <= budget.min(24));
            }
        }
        assert_eq!(workers(24, true), 22);
        assert_eq!(workers(64, false), 23);
        assert_eq!(workers(4, true), 2);
    }

    #[test]
    fn auto_pipe_encodes_each_block_once() {
        for bgzf in [false, true] {
            for block_size in [65_000, if bgzf { BGZF_MAX_BLOCK_SIZE } else { DEFAULT_BLOCK_SIZE }] {
                let cfg = CompressConfig { level: 1, threads: 4, block_size, bgzf };
                for len in [0, 100, 262_144, 262_145, 600_000] {
                    let raw = vec![b'Q'; len];
                    let mut encoded = Vec::new();
                    let mut expected = Vec::new();
                    compress_pipe(&raw[..], &mut encoded, cfg, true).unwrap();
                    compress_stream(&raw[..], &mut expected, CompressConfig { threads: 1, ..cfg }).unwrap();
                    assert_eq!(encoded, expected);
                }
            }
        }
    }

    #[test]
    fn auto_pipe_replays_transition_block_and_mixed_tail() {
        let mut state = 17u32;
        let raw: Vec<u8> = (0..400_000)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect();
        let cfg = DecompressConfig { threads: 4 };
        assert!(decompress_pipe(io::empty(), io::sink(), cfg, true).is_err());
        for len in [100, raw.len()] {
            let mut encoded = Vec::new();
            let mut compressor = Compress::new(Compression::new(1), false);
            for chunk in raw[..len].chunks(BGZF_MAX_BLOCK_SIZE) {
                compress_bgzf_members(&mut compressor, 1, chunk, &mut encoded).unwrap();
            }
            assert_eq!(encoded.len() as u64 > TINY_INPUT, len == raw.len());
            encoded.extend_from_slice(&BGZF_EOF_BLOCK);
            compress_gzip_member(&mut compressor, 1, b"tail", &mut encoded).unwrap();
            let mut decoded = Vec::new();
            decompress_pipe(&encoded[..], &mut decoded, cfg, true).unwrap();
            assert_eq!(&decoded[..len], &raw[..len]);
            assert_eq!(&decoded[len..], b"tail");
            encoded.pop();
            assert!(decompress_pipe(&encoded[..], io::sink(), cfg, true).is_err());
        }
    }

    fn sample_fastq(n_records: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_records * 220);
        let bases = b"ACGTACGTACGTNNACGTACGT";
        for i in 0..n_records {
            out.extend_from_slice(format!("@READ_{i:07} length=100\n").as_bytes());
            for j in 0..100 {
                out.push(bases[(i + j) % bases.len()]);
            }
            out.extend_from_slice(b"\n+\n");
            for j in 0..100 {
                out.push(b'!' + ((i + j) % 40) as u8);
            }
            out.push(b'\n');
        }
        out
    }

    #[test]
    fn oversized_blocks_are_rejected_before_output() {
        for threads in [1, 4, 24] {
            for block_size in [usize::MAX, isize::MAX as usize] {
                let mut out = Vec::new();
                let cfg = CompressConfig { level: 1, threads, block_size, bgzf: false };
                let error = compress_stream(io::empty(), &mut out, cfg).unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
                assert!(out.is_empty());
            }
        }
    }

    #[test]
    fn roundtrip_multimember_1t_and_4t() {
        let raw = sample_fastq(15_000); // ~3.4 MiB -> multiple 1 MiB blocks
        let mut gz1 = Vec::new();
        compress_stream(
            io::Cursor::new(&raw),
            &mut gz1,
            CompressConfig {
                level: 6,
                threads: 1,
                block_size: 256 * 1024,
                bgzf: false,
            },
        )
        .unwrap();

        let mut gz4 = Vec::new();
        compress_stream(
            io::Cursor::new(&raw),
            &mut gz4,
            CompressConfig {
                level: 6,
                threads: 4,
                block_size: 256 * 1024,
                bgzf: false,
            },
        )
        .unwrap();
        assert_eq!(gz1, gz4, "1t and 4t output must be byte-identical");

        let mut dec1 = Vec::new();
        decompress_stream_single(io::Cursor::new(&gz4), &mut dec1).unwrap();
        assert_eq!(dec1, raw);

        let mut dec4 = Vec::new();
        decompress_bytes(&gz4, &mut dec4, DecompressConfig { threads: 4 }).unwrap();
        assert_eq!(dec4, raw);
    }

    #[test]
    fn roundtrip_bgzf_1t_and_4t() {
        let raw = sample_fastq(3_000); // ~680 KiB -> >10 BGZF blocks
        let mut bgzf = Vec::new();
        compress_stream(
            io::Cursor::new(&raw),
            &mut bgzf,
            CompressConfig {
                level: 6,
                threads: 4,
                block_size: BGZF_MAX_BLOCK_SIZE,
                bgzf: true,
            },
        )
        .unwrap();
        assert!(bgzf.ends_with(&BGZF_EOF_BLOCK));
        let ranges = scan_bgzf_members(&bgzf).expect("valid BGZF");
        assert!(ranges.len() > 10);

        let mut dec4 = Vec::new();
        decompress_bytes(&bgzf, &mut dec4, DecompressConfig { threads: 4 }).unwrap();
        assert_eq!(dec4, raw);

        let mut dec1 = Vec::new();
        decompress_stream_single(io::Cursor::new(&bgzf), &mut dec1).unwrap();
        assert_eq!(dec1, raw);
    }

    #[test]
    fn roundtrip_empty_inputs() {
        let mut gz = Vec::new();
        compress_stream(
            io::Cursor::new(b""),
            &mut gz,
            CompressConfig {
                level: 6,
                threads: 2,
                block_size: DEFAULT_BLOCK_SIZE,
                bgzf: false,
            },
        )
        .unwrap();
        let mut dec = Vec::new();
        decompress_bytes(&gz, &mut dec, DecompressConfig { threads: 2 }).unwrap();
        assert!(dec.is_empty());

        let mut bgzf = Vec::new();
        compress_stream(
            io::Cursor::new(b""),
            &mut bgzf,
            CompressConfig {
                level: 6,
                threads: 2,
                block_size: BGZF_MAX_BLOCK_SIZE,
                bgzf: true,
            },
        )
        .unwrap();
        assert_eq!(bgzf, BGZF_EOF_BLOCK);
        let mut dec_b = Vec::new();
        decompress_bytes(&bgzf, &mut dec_b, DecompressConfig { threads: 2 }).unwrap();
        assert!(dec_b.is_empty());
    }

    #[test]
    fn detects_corrupt_crc() {
        let raw = sample_fastq(200);
        let mut gz = Vec::new();
        compress_stream(
            io::Cursor::new(&raw),
            &mut gz,
            CompressConfig {
                level: 1,
                threads: 1,
                block_size: DEFAULT_BLOCK_SIZE,
                bgzf: false,
            },
        )
        .unwrap();
        let len = gz.len();
        gz[len - 5] ^= 0xff; // flip CRC byte
        let mut dec = Vec::new();
        assert!(decompress_stream_single(io::Cursor::new(&gz), &mut dec).is_err());
    }

    #[test]
    fn bgzf_and_multimember_high_concurrency_no_deadlock() {
        // Enough blocks (> 40) with 8 threads to exceed any small buffer pool.
        let raw = sample_fastq(14_000); // ~3.1 MiB -> ~50 BGZF blocks
        let mut bgzf = Vec::new();
        compress_stream(
            io::Cursor::new(&raw),
            &mut bgzf,
            CompressConfig {
                level: 1,
                threads: 8,
                block_size: BGZF_MAX_BLOCK_SIZE,
                bgzf: true,
            },
        )
        .unwrap();
        let mut dec = Vec::new();
        decompress_bytes(&bgzf, &mut dec, DecompressConfig { threads: 8 }).unwrap();
        assert_eq!(dec, raw);

        let mut gz = Vec::new();
        compress_stream(
            io::Cursor::new(&raw),
            &mut gz,
            CompressConfig {
                level: 1,
                threads: 8,
                block_size: 64 * 1024,
                bgzf: false,
            },
        )
        .unwrap();
        let mut dec2 = Vec::new();
        decompress_bytes(&gz, &mut dec2, DecompressConfig { threads: 8 }).unwrap();
        assert_eq!(dec2, raw);
    }

    struct FragmentedReader<'a> {
        data: &'a [u8],
        pos: usize,
        max_frag: usize,
    }
    impl<'a> Read for FragmentedReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let rem = self.data.len() - self.pos;
            if rem == 0 {
                return Ok(0);
            }
            let take = rem.min(buf.len()).min(self.max_frag);
            buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
            self.pos += take;
            Ok(take)
        }
    }

    #[test]
    fn t5_read_chunk_fragmented_and_partial_eof() {
        let data: Vec<u8> = (0..(1024 * 1024 + 333)).map(|i| (i * 31) as u8).collect();
        let mut r = FragmentedReader {
            data: &data,
            pos: 0,
            max_frag: 128,
        };
        let mut buf = Vec::new();
        let mut out = Vec::new();
        loop {
            let n = read_chunk(&mut r, &mut buf, 256 * 1024).unwrap();
            if n == 0 {
                break;
            }
            assert_eq!(buf.len(), n);
            out.extend_from_slice(&buf);
        }
        assert_eq!(out, data);
    }

    struct FailAfterOneWrite(usize);
    impl Write for FailAfterOneWrite {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.0 == 0 {
                self.0 = 1;
                Ok(buf.len().min(64))
            } else {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed stdout"))
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn t6_broken_pipe_exits_cleanly() {
        let raw = sample_fastq(20_000);
        let res = compress_stream(
            io::Cursor::new(&raw),
            FailAfterOneWrite(0),
            CompressConfig {
                level: 6,
                threads: 4,
                block_size: 64 * 1024,
                bgzf: false,
            },
        );
        assert!(res.is_err());
    }

    #[test]
    fn t9_oversized_member_and_false_positive_magic() {
        // Member 1: payload contains false-positive gzip magic bytes (1f 8b 08 00 ...).
        let mut m1 = sample_fastq(1_000);
        m1.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff]);
        m1.extend_from_slice(&sample_fastq(1_000));
        // Member 2: > 16 MiB uncompressed (exceeds MAX_SPECULATIVE_MEMBER_OUT) -> streaming fallback.
        let m2 = vec![b'A'; 18 * 1024 * 1024];

        let mut gz = Vec::new();
        let mut c = Compress::new(Compression::new(1), false);
        compress_gzip_member(&mut c, 1, &m1, &mut gz).unwrap();
        compress_gzip_member(&mut c, 1, &m2, &mut gz).unwrap();

        let mut dec = Vec::new();
        decompress_bytes(&gz, &mut dec, DecompressConfig { threads: 4 }).unwrap();
        assert_eq!(dec.len(), m1.len() + m2.len());
        assert_eq!(&dec[..m1.len()], &m1[..]);
        assert_eq!(&dec[m1.len()..], &m2[..]);
    }

    #[test]
    fn t10_bgzf_streaming_concat_and_non_bgzf_fallback() {
        let a = sample_fastq(2_000);
        let b = sample_fastq(1_500);
        let mut concat_bgzf = Vec::new();
        compress_stream(
            io::Cursor::new(&a),
            &mut concat_bgzf,
            CompressConfig {
                level: 6,
                threads: 4,
                block_size: BGZF_MAX_BLOCK_SIZE,
                bgzf: true,
            },
        )
        .unwrap();
        compress_stream(
            io::Cursor::new(&b),
            &mut concat_bgzf,
            CompressConfig {
                level: 6,
                threads: 4,
                block_size: BGZF_MAX_BLOCK_SIZE,
                bgzf: true,
            },
        )
        .unwrap();

        let mut dec_bgzf = Vec::new();
        decompress_stream_auto(
            io::Cursor::new(&concat_bgzf),
            &mut dec_bgzf,
            DecompressConfig { threads: 4 },
        )
        .unwrap();
        assert_eq!(dec_bgzf.len(), a.len() + b.len());
        assert_eq!(&dec_bgzf[..a.len()], &a[..]);
        assert_eq!(&dec_bgzf[a.len()..], &b[..]);

        // Ordinary gzip fallback through decompress_stream_auto.
        let mut plain_gz = Vec::new();
        compress_stream(
            io::Cursor::new(&a),
            &mut plain_gz,
            CompressConfig {
                level: 6,
                threads: 2,
                block_size: 128 * 1024,
                bgzf: false,
            },
        )
        .unwrap();
        let mut dec_gz = Vec::new();
        decompress_stream_auto(
            io::Cursor::new(&plain_gz),
            &mut dec_gz,
            DecompressConfig { threads: 4 },
        )
        .unwrap();
        assert_eq!(dec_gz, a);

        // Mixed BGZF prefix followed immediately by ordinary gzip tail.
        let mut mixed = Vec::new();
        compress_stream(
            io::Cursor::new(&a),
            &mut mixed,
            CompressConfig {
                level: 6,
                threads: 2,
                block_size: BGZF_MAX_BLOCK_SIZE,
                bgzf: true,
            },
        )
        .unwrap();
        mixed.extend_from_slice(&plain_gz);
        let mut dec_mixed = Vec::new();
        decompress_stream_auto(
            io::Cursor::new(&mixed),
            &mut dec_mixed,
            DecompressConfig { threads: 4 },
        )
        .unwrap();
        assert_eq!(dec_mixed.len(), a.len() * 2);
        assert_eq!(&dec_mixed[..a.len()], &a[..]);
        assert_eq!(&dec_mixed[a.len()..], &a[..]);
    }
}

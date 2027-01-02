use crossbeam_channel as chan;
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

pub const DEFAULT_BLOCK_SIZE: usize = 1 << 20; // 1 MiB uncompressed per member
pub const BGZF_MAX_BLOCK_SIZE: usize = 65_280; // safely below 65,536 byte compressed limit
const IO_BUF_SIZE: usize = 256 * 1024;
const BGZF_HEADER_LEN: usize = 18;
const GZIP_HEADER_LEN: usize = 10;
const GZIP_TRAILER_LEN: usize = 8;
const BGZF_MAX_MEMBER_SIZE: usize = 65_536;
const PARALLEL_MMAP_READ_LIMIT: u64 = 512 * 1024 * 1024; // 512 MiB
const MIN_PARALLEL_SCAN_SIZE: usize = 128 * 1024; // 128 KiB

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

/// Compress `input` as one RFC 1952 gzip member appended to `out`.
/// Reuses `compressor` and `out` buffer to avoid per-chunk heap churn.
fn compress_gzip_member(
    compressor: &mut Compress,
    level: u32,
    input: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    let xfl = xfl_for_level(level);
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, xfl, 0xff]);
    deflate_raw_into(compressor, input, out)?;
    let crc = crc32fast::hash(input);
    let isize = input.len() as u32;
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
    let xfl = xfl_for_level(level);
    out.extend_from_slice(&[
        0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, xfl, 0xff, 0x06, 0x00, b'B', b'C', 0x02,
        0x00, 0x00, 0x00,
    ]);
    deflate_raw_into(compressor, input, out)?;
    let crc = crc32fast::hash(input);
    let isize = input.len() as u32;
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
        out.reserve(needed);
    }
    let mut in_pos = 0;
    loop {
        let before_in = compressor.total_in();
        let before_out = compressor.total_out();
        if out.len() == out.capacity() {
            out.reserve((input.len() / 2).max(4096));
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
                    out.reserve(out.capacity().max(4096));
                }
            }
        }
    }
}

// Reuse initialized bytes from the previous full block. Short reads only
// advance the cursor. Never return stale bytes from the unused suffix.
#[cfg(feature = "reuse-input")]
fn read_chunk(reader: &mut impl Read, buf: &mut Vec<u8>, target: usize) -> io::Result<usize> {
    buf.resize(target, 0);
    let mut filled = 0;
    while filled < target {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                buf.truncate(filled);
                return Err(e);
            }
        }
    }
    buf.truncate(filled);
    Ok(filled)
}

#[cfg(not(feature = "reuse-input"))]
fn read_chunk(reader: &mut impl Read, buf: &mut Vec<u8>, target: usize) -> io::Result<usize> {
    buf.clear();
    if buf.capacity() < target {
        buf.reserve(target - buf.capacity());
    }
    let mut total = 0;
    while total < target {
        let spare = buf.spare_capacity_mut();
        let n = (target - total).min(spare.len());
        // Safety: we only pass initialized slice via read into a temporary resized region.
        let prev = buf.len();
        buf.resize(prev + n, 0);
        match reader.read(&mut buf[prev..prev + n]) {
            Ok(0) => {
                buf.truncate(prev);
                break;
            }
            Ok(got) => {
                buf.truncate(prev + got);
                total += got;
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {
                buf.truncate(prev);
            }
            Err(e) => {
                buf.truncate(prev);
                return Err(e);
            }
        }
    }
    Ok(total)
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
    let threads = cfg.threads.max(1);

    if threads == 1 {
        let mut compressor = Compress::new(Compression::new(cfg.level), false);
        let mut in_buf = Vec::with_capacity(block_size);
        let mut out_buf = Vec::with_capacity(block_size + BGZF_HEADER_LEN + GZIP_TRAILER_LEN + 64);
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
    let (work_tx, work_rx) = chan::bounded::<(u64, Vec<u8>)>(threads * 2);
    let (res_tx, res_rx) = chan::bounded::<io::Result<(u64, Vec<u8>)>>(threads * 2);

    for _ in 0..pool_size {
        let _ = in_free_tx.send(Vec::with_capacity(block_size));
        let _ = out_free_tx.send(Vec::with_capacity(
            block_size + BGZF_HEADER_LEN + GZIP_TRAILER_LEN + 64,
        ));
    }

    let mut read_err: Option<io::Error> = None;
    let mut write_err: Option<io::Error> = None;
    let mut wrote_any = false;

    thread::scope(|s| {
        for _ in 0..threads {
            let work_rx = work_rx.clone();
            let res_tx = res_tx.clone();
            let in_free_tx = in_free_tx.clone();
            let out_free_rx = out_free_rx.clone();
            s.spawn(move || {
                let mut compressor = Compress::new(Compression::new(cfg.level), false);
                while let Ok((seq, in_buf)) = work_rx.recv() {
                    let mut out_buf = out_free_rx.try_recv().unwrap_or_else(|_| {
                        Vec::with_capacity(block_size + BGZF_HEADER_LEN + GZIP_TRAILER_LEN + 64)
                    });
                    out_buf.clear();
                    let res = if cfg.bgzf {
                        compress_bgzf_members(&mut compressor, cfg.level, &in_buf, &mut out_buf)
                    } else {
                        compress_gzip_member(&mut compressor, cfg.level, &in_buf, &mut out_buf)
                    };
                    let _ = in_free_tx.try_send(in_buf);
                    match res {
                        Ok(()) => {
                            if res_tx.send(Ok((seq, out_buf))).is_err() {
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
        drop(work_rx);
        drop(res_tx);
        drop(in_free_tx);
        drop(out_free_rx);

        // Reader thread
        let reader_handle = s.spawn(move || -> io::Result<u64> {
            let mut seq = 0u64;
            loop {
                let mut in_buf = in_free_rx
                    .recv()
                    .unwrap_or_else(|_| Vec::with_capacity(block_size));
                let n = read_chunk(&mut reader, &mut in_buf, block_size)?;
                if n == 0 {
                    break;
                }
                if work_tx.send((seq, in_buf)).is_err() {
                    break;
                }
                seq += 1;
            }
            drop(work_tx);
            Ok(seq)
        });

        // Writer loop on current thread
        let mut next_seq = 0u64;
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        while let Ok(msg) = res_rx.recv() {
            match msg {
                Ok((seq, out_buf)) => {
                    pending.insert(seq, out_buf);
                    while let Some(buf) = pending.remove(&next_seq) {
                        wrote_any = true;
                        if let Err(e) = bw.write_all(&buf) {
                            write_err = Some(e);
                            break;
                        }
                        let _ = out_free_tx.try_send(buf);
                        next_seq += 1;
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
    let est = data.len().saturating_mul(4).max(65_536);
    if out.capacity() - out.len() < est {
        out.reserve(est);
    }

    let mut in_pos = 0usize;
    loop {
        let before_in = decompress.total_in();
        let before_out = decompress.total_out();
        if out.len() == out.capacity() {
            out.reserve((out.capacity()).max(65_536));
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
    let threads = cfg.threads.max(1);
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
                    let res = inflate_member_into(&mut decompress, &data[start..end], &mut out_buf)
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
                    // Only attempt speculative inflate up to end of buffer; false positives fail fast.
                    let outcome = match inflate_member_into(&mut decompress, &data[pos..], &mut out_buf)
                    {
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
                        // Should not happen on a valid member at expected_pos.
                        fallback_buf.clear();
                        match inflate_member_into(
                            &mut fallback_dec,
                            &data[expected_pos..],
                            &mut fallback_buf,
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
                fallback_buf.clear();
                match inflate_member_into(
                    &mut fallback_dec,
                    &data[expected_pos..],
                    &mut fallback_buf,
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
        }
    });

    if let Some(e) = write_err {
        return Err(e);
    }
    bw.flush()
}

pub fn decompress_file<W: Write>(
    file: &mut std::fs::File,
    writer: W,
    cfg: DecompressConfig,
) -> io::Result<()> {
    let meta = file.metadata()?;
    if cfg.threads > 1 && meta.len() <= PARALLEL_MMAP_READ_LIMIT && meta.len() >= MIN_PARALLEL_SCAN_SIZE as u64 {
        let mut data = Vec::with_capacity(meta.len() as usize);
        file.read_to_end(&mut data)?;
        decompress_bytes(&data, writer, cfg)
    } else {
        decompress_stream_single(file, writer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_handles_short_reads_interrupt_and_stale_tail() {
        struct Fragments {
            rest: &'static [u8],
            calls: usize,
        }
        impl Read for Fragments {
            fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
                self.calls += 1;
                if self.calls == 2 {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                let n = dst.len().min(3);
                self.rest.read(&mut dst[..n])
            }
        }
        let mut reader = Fragments { rest: b"abcdefghij", calls: 0 };
        let mut buf = vec![0xff; 8];
        for expected in [b"abcdefgh".as_slice(), b"ij", b""] {
            assert_eq!(read_chunk(&mut reader, &mut buf, 8).unwrap(), expected.len());
            assert_eq!(buf, expected);
        }
    }

    #[test]
    fn chunk_retains_only_read_prefix_after_error() {
        struct Fails;
        impl Read for Fails {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        let mut reader = b"abc".as_slice().chain(Fails);
        let mut buf = vec![0xff; 16];
        let error = read_chunk(&mut reader, &mut buf, 16).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(buf, b"abc");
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
}

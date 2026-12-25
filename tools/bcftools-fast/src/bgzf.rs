use std::cell::RefCell;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::read::MultiGzDecoder;
use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
use rayon::prelude::*;

pub const BGZF_MAX_BLOCK_SIZE: usize = 65536;
pub const BGZF_BLOCK_SIZE: usize = 65280; // 0xff00, standard BGZF block size

pub const BGZF_EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00,
    0x00, 0xff, 0x06, 0x00, 0x42, 0x43, 0x02, 0x00,
    0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

thread_local! {
    static TL_DECOMPRESS: RefCell<Decompress> = RefCell::new(Decompress::new(false));
    static TL_COMPRESS: RefCell<(u32, Compress)> = RefCell::new((6, Compress::new(Compression::new(6), false)));
    static TL_COMP_BUF: RefCell<Vec<u8>> = RefCell::new(vec![0u8; BGZF_MAX_BLOCK_SIZE + 128]);
}

#[derive(Clone, Copy, Debug)]
pub struct BgzfBlockMeta {
    pub coffset: u64,
    pub buf_offset: usize,
    pub block_size: usize,
    pub cdata_start: usize,
    pub isize: usize,
    pub crc32: u32,
}

#[inline]
pub fn parse_bgzf_header(buf: &[u8], coffset: u64, buf_offset: usize) -> io::Result<BgzfBlockMeta> {
    if buf.len() < 18 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated BGZF block header",
        ));
    }
    if buf[0] != 0x1f || buf[1] != 0x8b || buf[2] != 0x08 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid BGZF/gzip magic",
        ));
    }
    let flg = buf[3];
    if (flg & 0x04) == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF block missing FEXTRA flag",
        ));
    }
    let xlen = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    let extra_end = 12 + xlen;
    if extra_end > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated BGZF extra field",
        ));
    }

    let block_size = if flg == 0x04
        && xlen == 6
        && buf[12] == b'B'
        && buf[13] == b'C'
        && buf[14] == 2
        && buf[15] == 0
    {
        u16::from_le_bytes([buf[16], buf[17]]) as usize + 1
    } else {
        let mut pos = 12;
        let mut bsize_opt: Option<usize> = None;
        while pos + 4 <= extra_end {
            let si1 = buf[pos];
            let si2 = buf[pos + 1];
            let slen = u16::from_le_bytes([buf[pos + 2], buf[pos + 3]]) as usize;
            pos += 4;
            if pos + slen > extra_end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt BGZF extra subfield length",
                ));
            }
            if si1 == b'B' && si2 == b'C' && slen == 2 {
                let bsize = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as usize;
                bsize_opt = Some(bsize + 1);
            }
            pos += slen;
        }
        bsize_opt.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "BGZF block missing BC subfield")
        })?
    };

    if block_size > buf.len() || block_size < extra_end + 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated or invalid BGZF block size",
        ));
    }

    let mut cdata_start = extra_end;
    if flg != 0x04 {
        if (flg & 0x08) != 0 {
            match memchr::memchr(0, &buf[cdata_start..block_size - 8]) {
                Some(off) => cdata_start += off + 1,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unterminated FNAME in BGZF header",
                    ));
                }
            }
        }
        if (flg & 0x10) != 0 {
            match memchr::memchr(0, &buf[cdata_start..block_size - 8]) {
                Some(off) => cdata_start += off + 1,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unterminated FCOMMENT in BGZF header",
                    ));
                }
            }
        }
        if (flg & 0x02) != 0 {
            cdata_start += 2;
        }
        if cdata_start > block_size - 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BGZF header length",
            ));
        }
    }

    let crc32 = u32::from_le_bytes([
        buf[block_size - 8],
        buf[block_size - 7],
        buf[block_size - 6],
        buf[block_size - 5],
    ]);
    let isize = u32::from_le_bytes([
        buf[block_size - 4],
        buf[block_size - 3],
        buf[block_size - 2],
        buf[block_size - 1],
    ]) as usize;
    if isize > BGZF_MAX_BLOCK_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF uncompressed block exceeds 64 KiB",
        ));
    }

    Ok(BgzfBlockMeta {
        coffset,
        buf_offset,
        block_size,
        cdata_start,
        isize,
        crc32,
    })
}

#[inline]
pub fn decompress_bgzf_into(block: &[u8], meta: BgzfBlockMeta, dst: &mut [u8]) -> io::Result<()> {
    debug_assert_eq!(dst.len(), meta.isize);
    let cdata = &block[meta.cdata_start..meta.block_size - 8];

    if meta.isize == 0 {
        if meta.crc32 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BGZF empty block has non-zero CRC32",
            ));
        }
        if cdata == [0x03, 0x00] {
            return Ok(());
        }
    }

    if cdata.len() == 5 + meta.isize && cdata[0] == 0x01 {
        let len = u16::from_le_bytes([cdata[1], cdata[2]]) as usize;
        let nlen = u16::from_le_bytes([cdata[3], cdata[4]]);
        if len == meta.isize && (len as u16) == !nlen {
            dst.copy_from_slice(&cdata[5..]);
            let actual_crc = crc32fast::hash(dst);
            if actual_crc != meta.crc32 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BGZF stored block CRC32 mismatch",
                ));
            }
            return Ok(());
        }
    }

    TL_DECOMPRESS.with(|cell| -> io::Result<()> {
        let mut dec = cell.borrow_mut();
        dec.reset(false);
        let st = dec
            .decompress(cdata, dst, FlushDecompress::Finish)
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("BGZF inflate error: {}", e),
                )
            })?;
        if st != Status::StreamEnd {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BGZF inflate did not reach stream end",
            ));
        }
        if dec.total_out() as usize != meta.isize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BGZF uncompressed length mismatch",
            ));
        }
        Ok(())
    })?;

    let actual_crc = crc32fast::hash(dst);
    if actual_crc != meta.crc32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "BGZF CRC32 mismatch (expected {:#010x}, got {:#010x})",
                meta.crc32, actual_crc
            ),
        ));
    }
    Ok(())
}

pub fn compress_bgzf_block_into(data: &[u8], level: u32, dst: &mut Vec<u8>) -> io::Result<usize> {
    debug_assert!(data.len() <= BGZF_BLOCK_SIZE);
    let crc = crc32fast::hash(data);
    let isize_u32 = data.len() as u32;

    if level == 0 {
        return Ok(encode_stored_bgzf_block_into(data, crc, isize_u32, dst));
    }

    let max_payload = BGZF_MAX_BLOCK_SIZE - 26;
    if dst.len() < BGZF_MAX_BLOCK_SIZE {
        dst.resize(BGZF_MAX_BLOCK_SIZE, 0);
    }
    let compressed_len = TL_COMPRESS.with(|cell| -> io::Result<Option<usize>> {
        let mut guard = cell.borrow_mut();
        if guard.0 != level {
            *guard = (level, Compress::new(Compression::new(level), false));
        } else {
            guard.1.reset();
        }
        let comp = &mut guard.1;
        let out_slice = &mut dst[18..18 + max_payload];
        let st = comp.compress(data, out_slice, FlushCompress::Finish).map_err(|e| {
            io::Error::other(format!("BGZF deflate error: {}", e))
        })?;
        if st == Status::StreamEnd && comp.total_in() as usize == data.len() {
            Ok(Some(comp.total_out() as usize))
        } else {
            Ok(None)
        }
    })?;

    let clen = match compressed_len {
        Some(n) if 18 + n + 8 <= BGZF_MAX_BLOCK_SIZE => n,
        _ => return Ok(encode_stored_bgzf_block_into(data, crc, isize_u32, dst)),
    };

    let total_size = 18 + clen + 8;
    write_bgzf_header_and_trailer(dst, total_size, crc, isize_u32);
    Ok(total_size)
}

pub fn compress_bgzf_block(data: &[u8], level: u32) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let n = compress_bgzf_block_into(data, level, &mut out)?;
    out.truncate(n);
    Ok(out)
}

fn encode_stored_bgzf_block_into(data: &[u8], crc: u32, isize_u32: u32, out: &mut Vec<u8>) -> usize {
    let len = data.len() as u16;
    let nlen = !len;
    let clen = 5 + data.len();
    let total_size = 18 + clen + 8;
    if out.len() < total_size {
        out.resize(total_size, 0);
    }
    out[18] = 0x01;
    out[19..21].copy_from_slice(&len.to_le_bytes());
    out[21..23].copy_from_slice(&nlen.to_le_bytes());
    out[23..23 + data.len()].copy_from_slice(data);
    write_bgzf_header_and_trailer(out, total_size, crc, isize_u32);
    total_size
}

#[inline]
fn write_bgzf_header_and_trailer(out: &mut [u8], total_size: usize, crc: u32, isize_u32: u32) {
    let bsize = (total_size - 1) as u16;
    out[0] = 0x1f;
    out[1] = 0x8b;
    out[2] = 0x08;
    out[3] = 0x04;
    out[4] = 0;
    out[5] = 0;
    out[6] = 0;
    out[7] = 0;
    out[8] = 0;
    out[9] = 0xff;
    out[10] = 0x06;
    out[11] = 0x00;
    out[12] = b'B';
    out[13] = b'C';
    out[14] = 0x02;
    out[15] = 0x00;
    out[16..18].copy_from_slice(&bsize.to_le_bytes());
    out[total_size - 8..total_size - 4].copy_from_slice(&crc.to_le_bytes());
    out[total_size - 4..total_size].copy_from_slice(&isize_u32.to_le_bytes());
}

#[derive(Clone, Copy, Debug)]
pub struct BlockSpan {
    pub coffset: u64,
    pub next_coffset: u64,
    pub start: usize,
    pub end: usize,
}

pub struct FlatBatch {
    pub slab: Vec<u8>,
    pub spans: Vec<BlockSpan>,
}

impl FlatBatch {
    pub fn new() -> Self {
        Self {
            slab: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Map a byte index inside `self.slab` to a BGZF virtual offset `(coffset << 16) | uoffset`.
    #[inline]
    pub fn voffset_at(&self, slab_pos: usize) -> u64 {
        if self.spans.is_empty() {
            return 0;
        }
        // Binary search on span.start
        let idx = match self.spans.binary_search_by_key(&slab_pos, |s| s.start) {
            Ok(i) => {
                // Skip any zero-length spans at exact boundary if next span starts here too
                let mut j = i;
                while j + 1 < self.spans.len() && self.spans[j].start == self.spans[j].end {
                    j += 1;
                }
                j
            }
            Err(i) => {
                if i == 0 {
                    0
                } else {
                    i - 1
                }
            }
        };
        let sp = self.spans[idx];
        if slab_pos >= sp.end {
            // Exactly at end of this block -> start of next block
            sp.next_coffset << 16
        } else {
            (sp.coffset << 16) | ((slab_pos - sp.start) as u64)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamCompression {
    Plain,
    Bgzf,
    PlainGzip,
}

enum SourceKind {
    SeekableFile(File),
    Stream(Box<dyn Read + Send>),
    PlainGz(Box<MultiGzDecoder<Box<dyn Read + Send>>>),
}

impl SourceKind {
    fn read_more(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            SourceKind::SeekableFile(f) => f.read(buf),
            SourceKind::Stream(r) => r.read(buf),
            SourceKind::PlainGz(gz) => gz.read(buf),
        }
    }
}

struct PrefixedReader<R: Read> {
    prefix: Vec<u8>,
    pos: usize,
    inner: R,
}

impl<R: Read> Read for PrefixedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.prefix.len() {
            let n = (self.prefix.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

/// Parallel block-level BGZF / plain-gzip / raw stream reader with virtual offset tracking.
pub struct BgzfReader {
    source: SourceKind,
    compression: StreamCompression,
    threads: usize,
    batch_blocks: usize,
    comp_buf: Vec<u8>,
    comp_pos: usize,
    comp_len: usize,
    coffset: u64,
    eof_reached: bool,
}

impl BgzfReader {
    pub fn open_path<P: AsRef<Path>>(path: P, threads: usize) -> io::Result<Self> {
        let path_ref = path.as_ref();
        if path_ref == Path::new("-") {
            return Self::from_reader(Box::new(io::stdin()), threads);
        }
        let file = File::open(path_ref)?;
        let meta = file.metadata()?;
        if meta.is_file() {
            if meta.len() == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "empty input file",
                ));
            }
            Self::init(SourceKind::SeekableFile(file), threads)
        } else {
            Self::from_reader(Box::new(file), threads)
        }
    }

    pub fn from_reader(reader: Box<dyn Read + Send>, threads: usize) -> io::Result<Self> {
        Self::init(SourceKind::Stream(reader), threads)
    }

    fn init(mut source: SourceKind, threads: usize) -> io::Result<Self> {
        let cap = if threads > 1 { 4 * 1024 * 1024 } else { 1024 * 1024 };
        let mut comp_buf = vec![0u8; cap];
        let mut comp_len = 0usize;
        let mut eof_reached = false;
        while comp_len < 18 {
            let n = source.read_more(&mut comp_buf[comp_len..4096.min(cap)])?;
            if n == 0 {
                eof_reached = true;
                break;
            }
            comp_len += n;
        }
        if comp_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty input stream",
            ));
        }

        let compression = if comp_len >= 4 && comp_buf[0] == 0x1f && comp_buf[1] == 0x8b && comp_buf[2] == 0x08 {
            // Check if BGZF (FEXTRA with BC subfield)
            if (comp_buf[3] & 0x04) != 0 && comp_len >= 18 {
                let xlen = u16::from_le_bytes([comp_buf[10], comp_buf[11]]) as usize;
                let extra_end = 12 + xlen;
                while comp_len < extra_end && !eof_reached {
                    let n = source.read_more(&mut comp_buf[comp_len..(extra_end + 64).min(cap)])?;
                    if n == 0 {
                        eof_reached = true;
                        break;
                    }
                    comp_len += n;
                }
                let mut is_bgzf = false;
                if extra_end <= comp_len {
                    let mut p = 12;
                    while p + 4 <= extra_end {
                        let slen = u16::from_le_bytes([comp_buf[p + 2], comp_buf[p + 3]]) as usize;
                        if comp_buf[p] == b'B' && comp_buf[p + 1] == b'C' && slen == 2 && p + 6 <= extra_end {
                            is_bgzf = true;
                            break;
                        }
                        p += 4 + slen;
                    }
                }
                if is_bgzf {
                    StreamCompression::Bgzf
                } else {
                    StreamCompression::PlainGzip
                }
            } else {
                StreamCompression::PlainGzip
            }
        } else {
            StreamCompression::Plain
        };

        let (final_source, final_comp_len, final_eof) = if compression == StreamCompression::PlainGzip {
            let prefix = comp_buf[..comp_len].to_vec();
            let boxed: Box<dyn Read + Send> = match source {
                SourceKind::SeekableFile(f) => Box::new(PrefixedReader { prefix, pos: 0, inner: f }),
                SourceKind::Stream(r) => Box::new(PrefixedReader { prefix, pos: 0, inner: r }),
                SourceKind::PlainGz(_) => unreachable!(),
            };
            (SourceKind::PlainGz(Box::new(MultiGzDecoder::new(boxed))), 0, false)
        } else {
            (source, comp_len, eof_reached)
        };

        let batch_blocks = if threads > 1 {
            (threads * 8).clamp(64, 160)
        } else {
            16
        };

        Ok(Self {
            source: final_source,
            compression,
            threads,
            batch_blocks,
            comp_buf,
            comp_pos: 0,
            comp_len: final_comp_len,
            coffset: 0,
            eof_reached: final_eof,
        })
    }

    pub fn compression(&self) -> StreamCompression {
        self.compression
    }

    pub fn is_bgzf(&self) -> bool {
        self.compression == StreamCompression::Bgzf
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn seek_coffset(&mut self, coffset: u64) -> io::Result<()> {
        match &mut self.source {
            SourceKind::SeekableFile(f) => {
                f.seek(SeekFrom::Start(coffset))?;
                self.comp_pos = 0;
                self.comp_len = 0;
                self.coffset = coffset;
                self.eof_reached = false;
                Ok(())
            }
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "cannot seek non-seekable or non-BGZF stream",
            )),
        }
    }

    pub fn current_coffset(&self) -> u64 {
        self.coffset
    }

    fn refill_comp_buf(&mut self, min_bytes: usize) -> io::Result<()> {
        if self.eof_reached {
            return Ok(());
        }
        let avail = self.comp_len - self.comp_pos;
        if avail >= min_bytes {
            return Ok(());
        }
        if self.comp_pos > 0 && avail > 0 {
            self.comp_buf.copy_within(self.comp_pos..self.comp_len, 0);
        }
        self.comp_pos = 0;
        self.comp_len = avail;
        if self.comp_buf.len() < min_bytes {
            let new_cap = min_bytes.next_power_of_two().max(512 * 1024);
            self.comp_buf.resize(new_cap, 0);
        }
        while self.comp_len < self.comp_buf.len() {
            let n = self.source.read_more(&mut self.comp_buf[self.comp_len..])?;
            if n == 0 {
                self.eof_reached = true;
                break;
            }
            self.comp_len += n;
            if self.comp_len >= min_bytes && min_bytes <= 65536 {
                break;
            }
        }
        Ok(())
    }

    pub fn fill_flat_batch(
        &mut self,
        batch: &mut FlatBatch,
        prefix_len: usize,
        max_blocks: Option<usize>,
    ) -> io::Result<bool> {
        batch.spans.clear();
        let limit = max_blocks.unwrap_or(self.batch_blocks).max(1);

        if self.compression != StreamCompression::Bgzf {
            let chunk_want = if limit <= 4 {
                64 * 1024
            } else {
                self.comp_buf.len()
            };
            self.refill_comp_buf(chunk_want)?;
            let avail = self.comp_len - self.comp_pos;
            if avail == 0 {
                batch.slab.truncate(prefix_len);
                return Ok(false);
            }
            let coff = self.coffset;
            let new_len = prefix_len + avail;
            batch.slab.resize(new_len, 0);
            batch.slab[prefix_len..new_len]
                .copy_from_slice(&self.comp_buf[self.comp_pos..self.comp_len]);
            self.coffset += avail as u64;
            self.comp_pos = self.comp_len;
            batch.spans.push(BlockSpan {
                coffset: coff,
                next_coffset: self.coffset,
                start: prefix_len,
                end: new_len,
            });
            return Ok(true);
        }

        let want_bytes = if limit <= 4 {
            (limit * 32 * 1024).min(BGZF_MAX_BLOCK_SIZE * 2)
        } else {
            self.comp_buf.len()
        };
        self.refill_comp_buf(want_bytes)?;
        if self.comp_pos >= self.comp_len {
            batch.slab.truncate(prefix_len);
            return Ok(false);
        }

        let mut metas: Vec<BgzfBlockMeta> = Vec::with_capacity(limit);
        let mut total_uncomp: usize = 0;

        while metas.len() < limit {
            let avail = self.comp_len - self.comp_pos;
            if avail == 0 {
                break;
            }
            if avail < 18 {
                if !self.eof_reached && metas.is_empty() {
                    self.refill_comp_buf(BGZF_MAX_BLOCK_SIZE)?;
                    if self.comp_len - self.comp_pos < 18 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated BGZF block header",
                        ));
                    }
                } else if !self.eof_reached {
                    break;
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BGZF block header at EOF",
                    ));
                }
            }

            let slice = &self.comp_buf[self.comp_pos..self.comp_len];
            if slice[0] != 0x1f || slice[1] != 0x8b || slice[2] != 0x08 || (slice[3] & 0x04) == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid BGZF header",
                ));
            }
            let xlen = u16::from_le_bytes([slice[10], slice[11]]) as usize;
            if 12 + xlen > slice.len() {
                if !self.eof_reached && metas.is_empty() {
                    self.refill_comp_buf(BGZF_MAX_BLOCK_SIZE)?;
                    continue;
                }
                if !self.eof_reached {
                    break;
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated BGZF extra field",
                ));
            }
            let bsize = if slice[3] == 0x04 && xlen == 6 && slice[12] == b'B' && slice[13] == b'C' {
                u16::from_le_bytes([slice[16], slice[17]]) as usize + 1
            } else {
                let mut p = 12;
                let extra_end = 12 + xlen;
                let mut found = None;
                while p + 4 <= extra_end {
                    let slen = u16::from_le_bytes([slice[p + 2], slice[p + 3]]) as usize;
                    if slice[p] == b'B' && slice[p + 1] == b'C' && slen == 2 && p + 6 <= extra_end {
                        found = Some(u16::from_le_bytes([slice[p + 4], slice[p + 5]]) as usize + 1);
                        break;
                    }
                    p += 4 + slen;
                }
                found.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "BGZF block missing BC subfield")
                })?
            };

            if bsize > slice.len() {
                if !self.eof_reached && metas.is_empty() {
                    self.refill_comp_buf(bsize.max(BGZF_MAX_BLOCK_SIZE))?;
                    if self.comp_len - self.comp_pos < bsize {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated BGZF block",
                        ));
                    }
                    continue;
                }
                if !self.eof_reached {
                    break;
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated BGZF block at EOF",
                ));
            }

            let meta = parse_bgzf_header(
                &self.comp_buf[self.comp_pos..self.comp_pos + bsize],
                self.coffset,
                self.comp_pos,
            )?;
            let next_coff = self.coffset + meta.block_size as u64;
            batch.spans.push(BlockSpan {
                coffset: meta.coffset,
                next_coffset: next_coff,
                start: prefix_len + total_uncomp,
                end: prefix_len + total_uncomp + meta.isize,
            });
            total_uncomp += meta.isize;
            self.comp_pos += meta.block_size;
            self.coffset = next_coff;
            metas.push(meta);
        }

        if metas.is_empty() {
            batch.slab.truncate(prefix_len);
            return Ok(false);
        }

        let new_len = prefix_len + total_uncomp;
        batch.slab.resize(new_len, 0);

        let cbuf: &[u8] = &self.comp_buf;
        if self.threads > 1 && metas.len() >= 4 {
            let mut out_slices: Vec<&mut [u8]> = Vec::with_capacity(metas.len());
            let mut rem = &mut batch.slab[prefix_len..];
            for meta in &metas {
                let (head, tail) = rem.split_at_mut(meta.isize);
                out_slices.push(head);
                rem = tail;
            }
            metas
                .par_iter()
                .zip(out_slices.into_par_iter())
                .try_for_each(|(&meta, dst)| {
                    decompress_bgzf_into(
                        &cbuf[meta.buf_offset..meta.buf_offset + meta.block_size],
                        meta,
                        dst,
                    )
                })?;
        } else {
            let mut off = prefix_len;
            for meta in &metas {
                decompress_bgzf_into(
                    &cbuf[meta.buf_offset..meta.buf_offset + meta.block_size],
                    *meta,
                    &mut batch.slab[off..off + meta.isize],
                )?;
                off += meta.isize;
            }
        }
        Ok(true)
    }

    /// Read the entire remaining stream into a `Vec<u8>` (useful for small files like indices or headers).
    pub fn read_all(&mut self) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut batch = FlatBatch::new();
        loop {
            let ok = self.fill_flat_batch(&mut batch, 0, None)?;
            if !ok {
                break;
            }
            out.extend_from_slice(&batch.slab);
        }
        Ok(out)
    }
}

/// Parallel block-level BGZF writer with deterministic block boundaries and EOF marker.
pub struct BgzfWriter<W: Write> {
    inner: BufWriter<W>,
    level: u32,
    threads: usize,
    stage: Vec<u8>,
    stage_limit: usize,
    comp_bufs: Vec<Vec<u8>>,
    finished: bool,
}

impl<W: Write> BgzfWriter<W> {
    pub fn new(writer: W, level: u32, threads: usize) -> Self {
        let batch_blocks = if threads > 1 {
            (threads * 16).clamp(64, 512)
        } else {
            4
        };
        let stage_limit = batch_blocks * BGZF_BLOCK_SIZE;
        Self {
            inner: BufWriter::with_capacity(2 * 1024 * 1024, writer),
            level: level.min(9),
            threads,
            stage: Vec::with_capacity(stage_limit + BGZF_BLOCK_SIZE),
            stage_limit,
            comp_bufs: Vec::new(),
            finished: false,
        }
    }

    #[inline]
    pub fn write_all_bytes(&mut self, data: &[u8]) -> io::Result<()> {
        self.stage.extend_from_slice(data);
        if self.stage.len() >= self.stage_limit {
            self.flush_full_blocks()?;
        }
        Ok(())
    }

    fn flush_full_blocks(&mut self) -> io::Result<()> {
        let full_len = (self.stage.len() / BGZF_BLOCK_SIZE) * BGZF_BLOCK_SIZE;
        if full_len == 0 {
            return Ok(());
        }
        compress_and_write_slice_to(
            &mut self.inner,
            &self.stage[..full_len],
            self.level,
            self.threads,
            &mut self.comp_bufs,
        )?;
        let rem = self.stage.len() - full_len;
        if rem > 0 {
            self.stage.copy_within(full_len.., 0);
        }
        self.stage.truncate(rem);
        Ok(())
    }

    /// Flush all buffered bytes as BGZF blocks (does NOT write EOF block).
    pub fn flush_blocks(&mut self) -> io::Result<()> {
        if !self.stage.is_empty() {
            compress_and_write_slice_to(
                &mut self.inner,
                &self.stage,
                self.level,
                self.threads,
                &mut self.comp_bufs,
            )?;
            self.stage.clear();
        }
        Ok(())
    }

    /// Write raw pre-compressed BGZF bytes directly after flushing pending blocks.
    pub fn write_raw_bgzf(&mut self, raw: &[u8]) -> io::Result<()> {
        self.flush_blocks()?;
        self.inner.write_all(raw)
    }

    pub fn finish(mut self) -> io::Result<W> {
        if !self.finished {
            self.flush_blocks()?;
            self.inner.write_all(&BGZF_EOF_BLOCK)?;
            self.inner.flush()?;
            self.finished = true;
        }
        self.inner.into_inner().map_err(|e| e.into_error())
    }
}

impl<W: Write> Write for BgzfWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_all_bytes(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_blocks()?;
        self.inner.flush()
    }
}

fn compress_and_write_slice_to<W: Write>(
    inner: &mut BufWriter<W>,
    data: &[u8],
    level: u32,
    threads: usize,
    comp_bufs: &mut Vec<Vec<u8>>,
) -> io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let n_blocks = data.len().div_ceil(BGZF_BLOCK_SIZE);
    if comp_bufs.len() < n_blocks {
        comp_bufs.resize_with(n_blocks, Vec::new);
    }
    if threads > 1 && n_blocks > 1 {
        let lens: io::Result<Vec<usize>> = comp_bufs[..n_blocks]
            .par_iter_mut()
            .zip(data.par_chunks(BGZF_BLOCK_SIZE))
            .map(|(dst, chunk)| compress_bgzf_block_into(chunk, level, dst))
            .collect();
        for (blk, len) in comp_bufs[..n_blocks].iter().zip(lens?) {
            inner.write_all(&blk[..len])?;
        }
    } else {
        let dst = &mut comp_bufs[0];
        for chunk in data.chunks(BGZF_BLOCK_SIZE) {
            let len = compress_bgzf_block_into(chunk, level, dst)?;
            inner.write_all(&dst[..len])?;
        }
    }
    Ok(())
}

/// Compress an entire in-memory buffer into BGZF (including EOF block).
pub fn compress_bgzf_all(data: &[u8], level: u32) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    for chunk in data.chunks(BGZF_BLOCK_SIZE) {
        let blk = compress_bgzf_block(chunk, level)?;
        out.extend_from_slice(&blk);
    }
    out.extend_from_slice(&BGZF_EOF_BLOCK);
    Ok(out)
}

/// Decompress an entire BGZF or gzip byte slice into a `Vec<u8>`.
pub fn decompress_bgzf_or_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut reader = BgzfReader::from_reader(Box::new(io::Cursor::new(data.to_vec())), 1)?;
    reader.read_all()
}

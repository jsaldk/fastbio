//! Optional in-process RFC 1952 multi-member gzip + fast single-chain PDB CA parser C-ABI
//! built on pure-Rust `zlib-rs` for `nextlib.pdb_batch`:
//! - Zero subprocess overhead, GIL-free multi-threaded execution via `ctypes`.
//! - Thread-local reusable `Decompress` + scratch buffers (eliminates per-file heap/zero-init).
//! - Strict RFC 1952 multi-member validation: magic, reserved flags, FHCRC, CRC32, ISIZE,
//!   trailing non-gzip garbage rejection, and immediate abort past `max_bytes`.
//! - Optional fused `fastgz_load_pdb_ca_file_bounded` parses single-chain CA atoms directly
//!   from plain `.pdb` or `.pdb.gz` without copying raw bytes into Python, signaling
//!   `FASTGZ_ERR_FALLBACK` on multi-model, multi-chain, altloc, noncanonical AA, or non-meta rows.

pub mod gzip;

use crc32fast::Hasher;
use flate2::{Decompress, FlushDecompress, Status};
use std::cell::RefCell;
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::slice;

const READ_BUF_LEN: usize = 32 * 1024;
const OUT_CHUNK_LEN: usize = 32 * 1024;

pub const FASTGZ_OK: i32 = 0;
pub const FASTGZ_ERR_IO: i32 = -1;
pub const FASTGZ_ERR_TOO_LARGE: i32 = -2;
pub const FASTGZ_ERR_CORRUPT: i32 = -3;
pub const FASTGZ_ERR_ARG: i32 = -4;
pub const FASTGZ_ERR_FALLBACK: i32 = -5;

struct TlScratch {
    read_buf: Vec<u8>,
    out_chunk: Vec<u8>,
    dec: Decompress,
    reuse_raw: Vec<u8>,
}

impl TlScratch {
    fn new() -> Self {
        Self {
            read_buf: vec![0u8; READ_BUF_LEN],
            out_chunk: vec![0u8; OUT_CHUNK_LEN],
            dec: Decompress::new(false),
            reuse_raw: Vec::new(),
        }
    }
}

thread_local! {
    static TL_SCRATCH: RefCell<TlScratch> = RefCell::new(TlScratch::new());
    static TL_STREAM_POOL: RefCell<Option<(Vec<u8>, Decompress)>> = const { RefCell::new(None) };
}

pub struct FastGzStream {
    file: File,
    read_buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
    dec: Decompress,
    crc: Hasher,
    member_out: u64,
    total_out: usize,
    max_bytes: usize,
    members: usize,
    in_member: bool,
    done: bool,
    failed: bool,
}

impl FastGzStream {
    pub fn open(path: &Path, max_bytes: usize) -> Result<Self, (i32, &'static str)> {
        let file = File::open(path).map_err(|_| (FASTGZ_ERR_IO, "cannot open gzip file"))?;
        let (read_buf, dec) = TL_STREAM_POOL
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(|| (vec![0u8; READ_BUF_LEN], Decompress::new(false)));
        Ok(Self {
            file,
            read_buf,
            pos: 0,
            len: 0,
            eof: false,
            dec,
            crc: Hasher::new(),
            member_out: 0,
            total_out: 0,
            max_bytes,
            members: 0,
            in_member: false,
            done: false,
            failed: false,
        })
    }

    #[inline]
    fn available(&self) -> &[u8] {
        &self.read_buf[self.pos..self.len]
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
        if self.pos >= self.len {
            self.pos = 0;
            self.len = 0;
        }
    }

    fn refill(&mut self) -> Result<usize, i32> {
        if self.eof {
            return Ok(self.len - self.pos);
        }
        if self.pos > 0 && self.pos < self.len {
            self.read_buf.copy_within(self.pos..self.len, 0);
            self.len -= self.pos;
            self.pos = 0;
        } else if self.pos >= self.len {
            self.pos = 0;
            self.len = 0;
        }
        if self.len == self.read_buf.len() {
            return Ok(self.len);
        }
        loop {
            match self.file.read(&mut self.read_buf[self.len..]) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(self.len - self.pos);
                }
                Ok(n) => {
                    self.len += n;
                    return Ok(self.len - self.pos);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(FASTGZ_ERR_IO),
            }
        }
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8], mut hcrc: Option<&mut Hasher>) -> Result<(), i32> {
        let mut off = 0usize;
        while off < dst.len() {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(FASTGZ_ERR_CORRUPT);
            }
            let take = (dst.len() - off).min(self.len - self.pos);
            let s = &self.read_buf[self.pos..self.pos + take];
            dst[off..off + take].copy_from_slice(s);
            if let Some(ref mut h) = hcrc {
                h.update(s);
            }
            self.consume(take);
            off += take;
        }
        Ok(())
    }

    fn skip_cstr(&mut self, hcrc: &mut Hasher) -> Result<(), i32> {
        loop {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(FASTGZ_ERR_CORRUPT);
            }
            let avail = &self.read_buf[self.pos..self.len];
            if let Some(z) = memchr::memchr(0, avail) {
                hcrc.update(&avail[..=z]);
                self.consume(z + 1);
                return Ok(());
            }
            hcrc.update(avail);
            let n = avail.len();
            self.consume(n);
        }
    }

    fn finish_member_trailer(&mut self) -> Result<(), (i32, &'static str)> {
        let mut trailer = [0u8; 8];
        self.read_exact_bytes(&mut trailer, None)
            .map_err(|c| (c, "truncated gzip trailer"))?;
        let expect_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let expect_isize = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
        let actual_crc = std::mem::take(&mut self.crc).finalize();
        if actual_crc != expect_crc {
            return Err((FASTGZ_ERR_CORRUPT, "gzip CRC32 mismatch"));
        }
        if (self.member_out as u32) != expect_isize {
            return Err((FASTGZ_ERR_CORRUPT, "gzip ISIZE mismatch"));
        }
        self.members += 1;
        self.in_member = false;
        Ok(())
    }

    pub fn read_chunk(&mut self, dst: &mut [u8]) -> Result<usize, (i32, &'static str)> {
        if self.failed {
            return Err((FASTGZ_ERR_CORRUPT, "gzip stream already failed"));
        }
        if self.done {
            return Ok(0);
        }
        if dst.is_empty() {
            return Err((FASTGZ_ERR_ARG, "empty output buffer"));
        }
        let res = self.read_chunk_inner(dst);
        if res.is_err() {
            self.failed = true;
        }
        res
    }

    fn read_chunk_inner(&mut self, dst: &mut [u8]) -> Result<usize, (i32, &'static str)> {
        let mut written = 0usize;
        while written < dst.len() {
            if !self.in_member {
                if self.available().is_empty() {
                    let n = self.refill().map_err(|c| (c, "read error"))?;
                    if n == 0 {
                        if self.members == 0 {
                            return Err((FASTGZ_ERR_CORRUPT, "empty gzip file"));
                        }
                        self.done = true;
                        return Ok(written);
                    }
                }
                let mut hdr = [0u8; 10];
                let mut hcrc = Hasher::new();
                self.read_exact_bytes(&mut hdr, Some(&mut hcrc))
                    .map_err(|c| (c, "truncated gzip header or trailing garbage"))?;
                if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 {
                    return Err((FASTGZ_ERR_CORRUPT, "invalid gzip magic or method"));
                }
                let flg = hdr[3];
                if (flg & 0xe0) != 0 {
                    return Err((FASTGZ_ERR_CORRUPT, "reserved gzip header flag bits set"));
                }
                if (flg & 0x04) != 0 {
                    let mut xl = [0u8; 2];
                    self.read_exact_bytes(&mut xl, Some(&mut hcrc))
                        .map_err(|c| (c, "truncated FEXTRA length"))?;
                    let mut rem = u16::from_le_bytes(xl) as usize;
                    let mut tmp = [0u8; 256];
                    while rem > 0 {
                        let take = rem.min(tmp.len());
                        self.read_exact_bytes(&mut tmp[..take], Some(&mut hcrc))
                            .map_err(|c| (c, "truncated FEXTRA payload"))?;
                        rem -= take;
                    }
                }
                if (flg & 0x08) != 0 {
                    self.skip_cstr(&mut hcrc)
                        .map_err(|c| (c, "unterminated FNAME"))?;
                }
                if (flg & 0x10) != 0 {
                    self.skip_cstr(&mut hcrc)
                        .map_err(|c| (c, "unterminated FCOMMENT"))?;
                }
                if (flg & 0x02) != 0 {
                    let mut crc16_bytes = [0u8; 2];
                    let expected_crc16 = (hcrc.finalize() & 0xffff) as u16;
                    self.read_exact_bytes(&mut crc16_bytes, None)
                        .map_err(|c| (c, "truncated FHCRC"))?;
                    if u16::from_le_bytes(crc16_bytes) != expected_crc16 {
                        return Err((FASTGZ_ERR_CORRUPT, "FHCRC mismatch"));
                    }
                }
                self.dec.reset(false);
                self.crc = Hasher::new();
                self.member_out = 0;
                self.in_member = true;
            }

            if self.available().is_empty() {
                let n = self.refill().map_err(|c| (c, "read error during inflate"))?;
                if n == 0 {
                    return Err((FASTGZ_ERR_CORRUPT, "truncated deflate stream"));
                }
            }

            let rem_budget = self.max_bytes.saturating_sub(self.total_out);
            let in_before = self.dec.total_in();
            let out_before = self.dec.total_out();
            let (status, in_used, out_used) = if rem_budget == 0 {
                let mut probe = [0u8; 1];
                let st = self
                    .dec
                    .decompress(&self.read_buf[self.pos..self.len], &mut probe, FlushDecompress::None)
                    .map_err(|_| (FASTGZ_ERR_CORRUPT, "corrupt deflate payload"))?;
                let iu = (self.dec.total_in() - in_before) as usize;
                let ou = (self.dec.total_out() - out_before) as usize;
                self.consume(iu);
                if ou > 0 {
                    return Err((FASTGZ_ERR_TOO_LARGE, "decompressed gzip exceeds max_file_bytes"));
                }
                (st, iu, 0usize)
            } else {
                let take = (dst.len() - written).min(rem_budget);
                let st = self
                    .dec
                    .decompress(
                        &self.read_buf[self.pos..self.len],
                        &mut dst[written..written + take],
                        FlushDecompress::None,
                    )
                    .map_err(|_| (FASTGZ_ERR_CORRUPT, "corrupt deflate payload"))?;
                let iu = (self.dec.total_in() - in_before) as usize;
                let ou = (self.dec.total_out() - out_before) as usize;
                self.consume(iu);
                if ou > 0 {
                    self.crc.update(&dst[written..written + ou]);
                    self.member_out = self.member_out.wrapping_add(ou as u64);
                    self.total_out += ou;
                    written += ou;
                }
                (st, iu, ou)
            };

            match status {
                Status::StreamEnd => {
                    self.finish_member_trailer()?;
                }
                Status::Ok | Status::BufError => {
                    if in_used == 0 && out_used == 0 {
                        if written == dst.len() {
                            break;
                        }
                        if self.total_out == self.max_bytes && rem_budget > 0 {
                            continue;
                        }
                        let n = self.refill().map_err(|c| (c, "read error"))?;
                        if n == 0 {
                            return Err((FASTGZ_ERR_CORRUPT, "unexpected EOF in deflate stream"));
                        }
                    }
                }
            }
        }
        Ok(written)
    }

    fn recycle(self) {
        let Self { mut read_buf, mut dec, .. } = self;
        dec.reset(false);
        if read_buf.len() == READ_BUF_LEN {
            let _ = TL_STREAM_POOL.try_with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    read_buf.fill(0);
                    *slot = Some((read_buf, dec));
                }
            });
        }
    }
}

struct SliceReader<'a> {
    file: File,
    buf: &'a mut [u8],
    pos: usize,
    len: usize,
    eof: bool,
}

impl<'a> SliceReader<'a> {
    fn new(file: File, buf: &'a mut [u8]) -> Self {
        Self {
            file,
            buf,
            pos: 0,
            len: 0,
            eof: false,
        }
    }

    #[inline]
    fn available(&self) -> &[u8] {
        &self.buf[self.pos..self.len]
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
        if self.pos >= self.len {
            self.pos = 0;
            self.len = 0;
        }
    }

    fn refill(&mut self) -> Result<usize, i32> {
        if self.eof {
            return Ok(self.len - self.pos);
        }
        if self.pos > 0 && self.pos < self.len {
            self.buf.copy_within(self.pos..self.len, 0);
            self.len -= self.pos;
            self.pos = 0;
        } else if self.pos >= self.len {
            self.pos = 0;
            self.len = 0;
        }
        if self.len == self.buf.len() {
            return Ok(self.len);
        }
        loop {
            match self.file.read(&mut self.buf[self.len..]) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(self.len - self.pos);
                }
                Ok(n) => {
                    self.len += n;
                    return Ok(self.len - self.pos);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(FASTGZ_ERR_IO),
            }
        }
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8], hcrc: Option<&mut Hasher>) -> Result<(), i32> {
        let mut off = 0usize;
        let mut hcrc = hcrc;
        while off < dst.len() {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(FASTGZ_ERR_CORRUPT);
            }
            let take = (dst.len() - off).min(self.len - self.pos);
            let s = &self.buf[self.pos..self.pos + take];
            dst[off..off + take].copy_from_slice(s);
            if let Some(ref mut h) = hcrc {
                h.update(s);
            }
            self.consume(take);
            off += take;
        }
        Ok(())
    }

    fn skip_cstr(&mut self, hcrc: &mut Hasher) -> Result<(), i32> {
        loop {
            if self.pos == self.len && self.refill()? == 0 {
                return Err(FASTGZ_ERR_CORRUPT);
            }
            let avail = &self.buf[self.pos..self.len];
            if let Some(z) = memchr::memchr(0, avail) {
                hcrc.update(&avail[..=z]);
                self.consume(z + 1);
                return Ok(());
            }
            hcrc.update(avail);
            let n = avail.len();
            self.consume(n);
        }
    }
}

fn decompress_into(
    path: &Path,
    max_bytes: usize,
    tl: &mut TlScratch,
    out: &mut Vec<u8>,
) -> Result<(), (i32, &'static str)> {
    let file = File::open(path).map_err(|_| (FASTGZ_ERR_IO, "cannot open gzip file"))?;
    let hint = file
        .metadata()
        .map(|m| ((m.len() as usize).saturating_mul(4)).min(max_bytes).max(4096))
        .unwrap_or(16384);
    out.clear();
    if out.capacity() < hint {
        out.reserve(hint - out.capacity());
    }

    let mut rd = SliceReader::new(file, &mut tl.read_buf);
    let scratch = &mut tl.out_chunk;
    let dec = &mut tl.dec;
    let mut members: usize = 0;

    loop {
        if rd.available().is_empty() {
            let n = rd.refill().map_err(|c| (c, "read error"))?;
            if n == 0 {
                if members == 0 {
                    return Err((FASTGZ_ERR_CORRUPT, "empty gzip file"));
                }
                return Ok(());
            }
        }

        let mut hdr = [0u8; 10];
        let mut hcrc = Hasher::new();
        rd.read_exact_bytes(&mut hdr, Some(&mut hcrc))
            .map_err(|c| (c, "truncated gzip header or trailing garbage"))?;
        if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 {
            return Err((FASTGZ_ERR_CORRUPT, "invalid gzip magic or method"));
        }
        let flg = hdr[3];
        if (flg & 0xe0) != 0 {
            return Err((FASTGZ_ERR_CORRUPT, "reserved gzip header flag bits set"));
        }
        if (flg & 0x04) != 0 {
            let mut xl = [0u8; 2];
            rd.read_exact_bytes(&mut xl, Some(&mut hcrc))
                .map_err(|c| (c, "truncated FEXTRA length"))?;
            let mut rem = u16::from_le_bytes(xl) as usize;
            let mut tmp = [0u8; 256];
            while rem > 0 {
                let take = rem.min(tmp.len());
                rd.read_exact_bytes(&mut tmp[..take], Some(&mut hcrc))
                    .map_err(|c| (c, "truncated FEXTRA payload"))?;
                rem -= take;
            }
        }
        if (flg & 0x08) != 0 {
            rd.skip_cstr(&mut hcrc)
                .map_err(|c| (c, "unterminated FNAME"))?;
        }
        if (flg & 0x10) != 0 {
            rd.skip_cstr(&mut hcrc)
                .map_err(|c| (c, "unterminated FCOMMENT"))?;
        }
        if (flg & 0x02) != 0 {
            let mut crc16_bytes = [0u8; 2];
            let expected_crc16 = (hcrc.finalize() & 0xffff) as u16;
            rd.read_exact_bytes(&mut crc16_bytes, None)
                .map_err(|c| (c, "truncated FHCRC"))?;
            if u16::from_le_bytes(crc16_bytes) != expected_crc16 {
                return Err((FASTGZ_ERR_CORRUPT, "FHCRC mismatch"));
            }
        }

        dec.reset(false);
        let mut crc = Hasher::new();
        let mut member_out: u64 = 0;

        loop {
            if rd.available().is_empty() {
                let n = rd.refill().map_err(|c| (c, "read error during inflate"))?;
                if n == 0 {
                    return Err((FASTGZ_ERR_CORRUPT, "truncated deflate stream"));
                }
            }
            let in_before = dec.total_in();
            let out_before = dec.total_out();
            let status = dec
                .decompress(rd.available(), scratch, FlushDecompress::None)
                .map_err(|_| (FASTGZ_ERR_CORRUPT, "corrupt deflate payload"))?;
            let in_used = (dec.total_in() - in_before) as usize;
            let out_used = (dec.total_out() - out_before) as usize;
            rd.consume(in_used);

            if out_used > 0 {
                let new_len = out
                    .len()
                    .checked_add(out_used)
                    .ok_or((FASTGZ_ERR_TOO_LARGE, "decompressed size overflow"))?;
                if new_len > max_bytes {
                    return Err((FASTGZ_ERR_TOO_LARGE, "decompressed gzip exceeds max_file_bytes"));
                }
                crc.update(&scratch[..out_used]);
                out.extend_from_slice(&scratch[..out_used]);
                member_out = member_out.wrapping_add(out_used as u64);
            }

            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {
                    if in_used == 0 && out_used == 0 {
                        let n = rd.refill().map_err(|c| (c, "read error"))?;
                        if n == 0 {
                            return Err((FASTGZ_ERR_CORRUPT, "unexpected EOF in deflate stream"));
                        }
                    }
                }
            }
        }

        let mut trailer = [0u8; 8];
        rd.read_exact_bytes(&mut trailer, None)
            .map_err(|c| (c, "truncated gzip trailer"))?;
        let expect_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let expect_isize = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
        if crc.finalize() != expect_crc {
            return Err((FASTGZ_ERR_CORRUPT, "gzip CRC32 mismatch"));
        }
        if (member_out as u32) != expect_isize {
            return Err((FASTGZ_ERR_CORRUPT, "gzip ISIZE mismatch"));
        }
        members += 1;
    }
}

pub fn decompress_file_bounded<P: AsRef<Path>>(
    path: P,
    max_bytes: usize,
) -> Result<Vec<u8>, (i32, &'static str)> {
    let p = path.as_ref();
    TL_SCRATCH.with(|cell| {
        let mut tl = cell.borrow_mut();
        let mut out = Vec::new();
        decompress_into(p, max_bytes, &mut tl, &mut out)?;
        Ok(out)
    })
}

fn read_plain_into(path: &Path, max_bytes: usize, out: &mut Vec<u8>) -> Result<(), (i32, &'static str)> {
    let mut file = File::open(path).map_err(|_| (FASTGZ_ERR_IO, "cannot open pdb file"))?;
    let sz = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    if sz > max_bytes {
        return Err((FASTGZ_ERR_TOO_LARGE, "pdb exceeds max_file_bytes"));
    }
    out.clear();
    if out.capacity() < sz.max(4096) {
        out.reserve(sz.max(4096) - out.capacity());
    }
    let mut chunk = [0u8; 32768];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len().saturating_add(n) > max_bytes {
                    return Err((FASTGZ_ERR_TOO_LARGE, "pdb grew past max_file_bytes"));
                }
                out.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err((FASTGZ_ERR_IO, "read error")),
        }
    }
    if out.is_empty() {
        return Err((FASTGZ_ERR_CORRUPT, "empty pdb file"));
    }
    Ok(())
}

#[inline]
fn aa3_to_aa1(r: &[u8]) -> Option<u8> {
    match r {
        b"ALA" => Some(b'A'),
        b"ARG" => Some(b'R'),
        b"ASN" => Some(b'N'),
        b"ASP" => Some(b'D'),
        b"CYS" => Some(b'C'),
        b"GLN" => Some(b'Q'),
        b"GLU" => Some(b'E'),
        b"GLY" => Some(b'G'),
        b"HIS" => Some(b'H'),
        b"ILE" => Some(b'I'),
        b"LEU" => Some(b'L'),
        b"LYS" => Some(b'K'),
        b"MET" => Some(b'M'),
        b"PHE" => Some(b'F'),
        b"PRO" => Some(b'P'),
        b"SER" => Some(b'S'),
        b"THR" => Some(b'T'),
        b"TRP" => Some(b'W'),
        b"TYR" => Some(b'Y'),
        b"VAL" => Some(b'V'),
        _ => None,
    }
}

#[inline]
fn is_ignorable_meta4(t: &[u8]) -> bool {
    matches!(
        t,
        b"HEAD"
            | b"TITL"
            | b"REMA"
            | b"COMP"
            | b"SOUR"
            | b"KEYW"
            | b"EXPD"
            | b"AUTH"
            | b"REVD"
            | b"JRNL"
            | b"DBRE"
            | b"SEQR"
            | b"HELI"
            | b"SHEE"
            | b"SSBO"
            | b"CRYS"
            | b"ORIG"
            | b"SCAL"
            | b"ANIS"
            | b"CONE"
            | b"MAST"
            | b"OBSL"
            | b"SPLI"
            | b"CAVE"
            | b"NUMM"
            | b"MDLT"
            | b"LINK"
            | b"CISP"
            | b"SITE"
            | b"MTRI"
            | b"FORM"
            | b"HET "
            | b"HETN"
            | b"HETS"
    )
}

#[inline]
fn parse_f64_field(b: &[u8]) -> Result<f64, (i32, &'static str)> {
    let s = std::str::from_utf8(b)
        .map_err(|_| (FASTGZ_ERR_CORRUPT, "non-ascii coordinate"))?
        .trim();
    let v: f64 = s
        .parse()
        .map_err(|_| (FASTGZ_ERR_CORRUPT, "malformed CA coordinate"))?;
    if !v.is_finite() {
        return Err((FASTGZ_ERR_CORRUPT, "nonfinite CA coordinate"));
    }
    Ok(v)
}

fn parse_single_chain_ca_bytes(data: &[u8]) -> Result<(Vec<u8>, Vec<f64>), (i32, &'static str)> {
    let mut seq: Vec<u8> = Vec::with_capacity(256);
    let mut coords: Vec<f64> = Vec::with_capacity(768);
    let mut seen: HashSet<[u8; 5]> = HashSet::with_capacity(256);
    let mut chain_id: Option<u8> = None;
    let mut models: u32 = 0;

    let mut pos = 0usize;
    let n = data.len();
    while pos < n {
        let nl = memchr::memchr(b'\n', &data[pos..]).map(|o| pos + o);
        let mut end = nl.unwrap_or(n);
        if end > pos && data[end - 1] == b'\r' {
            end -= 1;
        }
        let line = &data[pos..end];
        if line.len() >= 4 {
            if line.len() >= 6 && &line[0..6] == b"ATOM  " {
                if line.len() < 54 {
                    return Err((FASTGZ_ERR_CORRUPT, "truncated ATOM record"));
                }
                if line[16] != b' ' {
                    return Err((FASTGZ_ERR_FALLBACK, "altloc requires full parser"));
                }
                let ch = line[21];
                match chain_id {
                    None => chain_id = Some(ch),
                    Some(prev) if prev != ch => {
                        return Err((FASTGZ_ERR_FALLBACK, "multiple chains require full parser"));
                    }
                    _ => {}
                }
                if &line[12..16] == b" CA " {
                    let aa = aa3_to_aa1(&line[17..20])
                        .ok_or((FASTGZ_ERR_FALLBACK, "noncanonical residue requires full parser"))?;
                    let key: [u8; 5] = [line[22], line[23], line[24], line[25], line[26]];
                    if !seen.insert(key) {
                        return Err((FASTGZ_ERR_FALLBACK, "duplicate CA residue key"));
                    }
                    let x = parse_f64_field(&line[30..38])?;
                    let y = parse_f64_field(&line[38..46])?;
                    let z = parse_f64_field(&line[46..54])?;
                    seq.push(aa);
                    coords.push(x);
                    coords.push(y);
                    coords.push(z);
                }
            } else if line.len() >= 6 && &line[0..6] == b"HETATM" {
                return Err((FASTGZ_ERR_FALLBACK, "HETATM record requires full parser"));
            } else if line.starts_with(b"MODEL") {
                models += 1;
                if models > 1 {
                    return Err((FASTGZ_ERR_FALLBACK, "multi-model PDB requires full parser"));
                }
            } else if line.starts_with(b"END") || line.starts_with(b"TER") {
                // ok
            } else if !is_ignorable_meta4(&line[0..4]) {
                return Err((FASTGZ_ERR_FALLBACK, "unsupported record requires full parser"));
            }
        }
        match nl {
            Some(idx) => pos = idx + 1,
            None => break,
        }
    }
    if seq.is_empty() {
        return Err((FASTGZ_ERR_CORRUPT, "empty structure (no CA atoms)"));
    }
    Ok((seq, coords))
}

#[cfg(unix)]
fn path_from_raw_bytes(bytes: &[u8]) -> Result<&Path, (i32, &'static str)> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    if bytes.is_empty() || bytes.contains(&0) {
        return Err((FASTGZ_ERR_ARG, "invalid path"));
    }
    Ok(Path::new(OsStr::from_bytes(bytes)))
}

#[cfg(not(unix))]
fn path_from_raw_bytes(bytes: &[u8]) -> Result<&Path, (i32, &'static str)> {
    let s = std::str::from_utf8(bytes).map_err(|_| (FASTGZ_ERR_ARG, "non-utf8 path"))?;
    if s.is_empty() || s.as_bytes().contains(&0) {
        return Err((FASTGZ_ERR_ARG, "invalid path"));
    }
    Ok(Path::new(s))
}

fn write_err(err_ptr: *mut u8, err_cap: usize, msg: &str) {
    if err_ptr.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_ptr, n);
        *err_ptr.add(n) = 0;
    }
}

/// C ABI: decompress gzip file at `path_ptr[..path_len]` up to `max_bytes`.
/// On `FASTGZ_OK`, caller frees `*out_ptr` with `fastgz_free_vec(*out_ptr, *out_len, *out_cap)`.
#[no_mangle]
pub unsafe extern "C" fn fastgz_decompress_file_bounded(
    path_ptr: *const u8,
    path_len: usize,
    max_bytes: u64,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
    err_ptr: *mut u8,
    err_cap: usize,
) -> i32 {
    if path_ptr.is_null() || out_ptr.is_null() || out_len.is_null() || out_cap.is_null() {
        write_err(err_ptr, err_cap, "null pointer argument");
        return FASTGZ_ERR_ARG;
    }
    *out_ptr = std::ptr::null_mut();
    *out_len = 0;
    *out_cap = 0;
    let path = match path_from_raw_bytes(slice::from_raw_parts(path_ptr, path_len)) {
        Ok(p) => p,
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            return code;
        }
    };
    let max_b = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    match decompress_file_bounded(path, max_b) {
        Ok(mut v) => {
            let ptr = v.as_mut_ptr();
            let len = v.len();
            let cap = v.capacity();
            std::mem::forget(v);
            *out_ptr = ptr;
            *out_len = len;
            *out_cap = cap;
            FASTGZ_OK
        }
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn fastgz_free_vec(ptr: *mut u8, len: usize, cap: usize) {
    if ptr.is_null() || cap == 0 {
        return;
    }
    drop(Vec::from_raw_parts(ptr, len, cap));
}

/// C ABI: open a bounded RFC 1952 streaming gzip reader that inflates directly into
/// caller-owned chunk buffers (0 bytes of decoded payload retained in Rust).
#[no_mangle]
pub unsafe extern "C" fn fastgz_stream_open(
    path_ptr: *const u8,
    path_len: usize,
    max_bytes: u64,
    out_stream: *mut *mut FastGzStream,
    err_ptr: *mut u8,
    err_cap: usize,
) -> i32 {
    if path_ptr.is_null() || out_stream.is_null() {
        write_err(err_ptr, err_cap, "null pointer argument");
        return FASTGZ_ERR_ARG;
    }
    *out_stream = std::ptr::null_mut();
    let path = match path_from_raw_bytes(slice::from_raw_parts(path_ptr, path_len)) {
        Ok(p) => p,
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            return code;
        }
    };
    let max_b = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    match FastGzStream::open(path, max_b) {
        Ok(st) => {
            *out_stream = Box::into_raw(Box::new(st));
            FASTGZ_OK
        }
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            code
        }
    }
}

/// C ABI: read the next chunk of validated decompressed bytes directly into `dst_ptr[..dst_cap]`.
/// Returns `FASTGZ_OK` with `*out_written == 0` at validated EOF.
#[no_mangle]
pub unsafe extern "C" fn fastgz_stream_read(
    stream: *mut FastGzStream,
    dst_ptr: *mut u8,
    dst_cap: usize,
    out_written: *mut usize,
    err_ptr: *mut u8,
    err_cap: usize,
) -> i32 {
    if stream.is_null() || dst_ptr.is_null() || out_written.is_null() || dst_cap == 0 {
        write_err(err_ptr, err_cap, "null or empty stream read argument");
        return FASTGZ_ERR_ARG;
    }
    *out_written = 0;
    let st = &mut *stream;
    let dst = slice::from_raw_parts_mut(dst_ptr, dst_cap);
    match st.read_chunk(dst) {
        Ok(n) => {
            *out_written = n;
            FASTGZ_OK
        }
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            code
        }
    }
}

/// C ABI: close a `FastGzStream` handle and recycle its fixed read/inflate scratch.
#[no_mangle]
pub unsafe extern "C" fn fastgz_stream_close(stream: *mut FastGzStream) {
    if stream.is_null() {
        return;
    }
    let st = Box::from_raw(stream);
    st.recycle();
}

/// Fused C ABI: read plain `.pdb` (`is_gz == 0`) or `.pdb.gz` (`is_gz != 0`) into a reusable
/// thread-local buffer, validate gzip + `max_bytes`, and parse canonical single-chain CA atoms
/// in pure Rust with zero Python GIL contention and zero raw-bytes copy into Python.
/// Returns `FASTGZ_OK` (seq + coords populated), `FASTGZ_ERR_FALLBACK` (caller should fall back),
/// or negative error code (`FASTGZ_ERR_IO` / `FASTGZ_ERR_TOO_LARGE` / `FASTGZ_ERR_CORRUPT`).
#[no_mangle]
pub unsafe extern "C" fn fastgz_load_pdb_ca_file_bounded(
    path_ptr: *const u8,
    path_len: usize,
    is_gz: i32,
    max_bytes: u64,
    out_raw_len: *mut usize,
    out_seq_ptr: *mut *mut u8,
    out_seq_len: *mut usize,
    out_seq_cap: *mut usize,
    out_xyz_ptr: *mut *mut f64,
    out_xyz_cap: *mut usize,
    err_ptr: *mut u8,
    err_cap: usize,
) -> i32 {
    if path_ptr.is_null()
        || out_raw_len.is_null()
        || out_seq_ptr.is_null()
        || out_seq_len.is_null()
        || out_seq_cap.is_null()
        || out_xyz_ptr.is_null()
        || out_xyz_cap.is_null()
    {
        write_err(err_ptr, err_cap, "null pointer argument");
        return FASTGZ_ERR_ARG;
    }
    *out_raw_len = 0;
    *out_seq_ptr = std::ptr::null_mut();
    *out_seq_len = 0;
    *out_seq_cap = 0;
    *out_xyz_ptr = std::ptr::null_mut();
    *out_xyz_cap = 0;
    let path = match path_from_raw_bytes(slice::from_raw_parts(path_ptr, path_len)) {
        Ok(p) => p,
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            return code;
        }
    };
    let max_b = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    let res = TL_SCRATCH.with(|cell| {
        let mut tl = cell.borrow_mut();
        let mut raw = std::mem::take(&mut tl.reuse_raw);
        let load_res = if is_gz != 0 {
            decompress_into(path, max_b, &mut tl, &mut raw)
        } else {
            read_plain_into(path, max_b, &mut raw)
        };
        let raw_len = raw.len();
        let parsed = match load_res {
            Ok(()) if raw.is_empty() => Err((FASTGZ_ERR_CORRUPT, "empty decompressed gzip")),
            Ok(()) => parse_single_chain_ca_bytes(&raw),
            Err(e) => Err(e),
        };
        // Keep thread-local reuse buffer bounded (<= 4 MiB) so peak RSS stays flat.
        if raw.capacity() > 4 * 1024 * 1024 {
            raw = Vec::new();
        } else {
            raw.clear();
        }
        tl.reuse_raw = raw;
        (raw_len, parsed)
    });
    *out_raw_len = res.0;
    match res.1 {
        Ok((mut seq, mut xyz)) => {
            let sp = seq.as_mut_ptr();
            let sl = seq.len();
            let sc = seq.capacity();
            std::mem::forget(seq);
            let xp = xyz.as_mut_ptr();
            let xc = xyz.capacity();
            std::mem::forget(xyz);
            *out_seq_ptr = sp;
            *out_seq_len = sl;
            *out_seq_cap = sc;
            *out_xyz_ptr = xp;
            *out_xyz_cap = xc;
            FASTGZ_OK
        }
        Err((code, msg)) => {
            write_err(err_ptr, err_cap, msg);
            code
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn fastgz_free_f64_vec(ptr: *mut f64, len: usize, cap: usize) {
    if ptr.is_null() || cap == 0 {
        return;
    }
    drop(Vec::from_raw_parts(ptr, len, cap));
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn gz_bytes(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn test_stream_multimember_exact_cap_and_corruption() {
        let dir = std::env::temp_dir().join(format!("fastgz_stream_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = b"ATOM      1  CA  ALA A   1       1.000   2.000   3.000\n".repeat(400);
        let p2 = b"ATOM      2  CA  GLY A   2       4.000   5.000   6.000\n".repeat(300);
        let mut combined = gz_bytes(&p1);
        combined.extend_from_slice(&gz_bytes(&[]));
        combined.extend_from_slice(&gz_bytes(&p2));
        let expected_len = p1.len() + p2.len();

        let f_ok = dir.join("multi.gz");
        std::fs::write(&f_ok, &combined).unwrap();

        // Exact cap succeeds in small 4 KiB chunks.
        let mut st = FastGzStream::open(&f_ok, expected_len).unwrap();
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = st.read_chunk(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        st.recycle();
        assert_eq!(out.len(), expected_len);
        assert_eq!(&out[..p1.len()], &p1[..]);
        assert_eq!(&out[p1.len()..], &p2[..]);

        // Cap of expected_len - 1 fails closed with FASTGZ_ERR_TOO_LARGE.
        let mut st_small = FastGzStream::open(&f_ok, expected_len - 1).unwrap();
        let mut got_err = None;
        loop {
            match st_small.read_chunk(&mut buf) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(e) => {
                    got_err = Some(e);
                    break;
                }
            }
        }
        st_small.recycle();
        assert_eq!(got_err.map(|e| e.0), Some(FASTGZ_ERR_TOO_LARGE));

        // Corrupt CRC fails closed with FASTGZ_ERR_CORRUPT.
        let mut bad = combined.clone();
        let n = bad.len();
        bad[n - 8] ^= 0x01;
        let f_bad = dir.join("bad_crc.gz");
        std::fs::write(&f_bad, &bad).unwrap();
        let mut st_bad = FastGzStream::open(&f_bad, expected_len).unwrap();
        let mut bad_err = None;
        loop {
            match st_bad.read_chunk(&mut buf) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(e) => {
                    bad_err = Some(e);
                    break;
                }
            }
        }
        st_bad.recycle();
        assert_eq!(bad_err.map(|e| e.0), Some(FASTGZ_ERR_CORRUPT));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

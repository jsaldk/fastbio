//! Zero-dependency pure-Rust RFC 1952 (gzip) + RFC 1951 (DEFLATE) streaming reader.
//! Supports stored, fixed-Huffman, and dynamic-Huffman blocks, concatenated gzip members,
//! and verifies CRC32 + ISIZE on every member (fail-closed on corrupt streams).

use std::io::{self, Read};

const WIN_SIZE: usize = 32768;
const WIN_MASK: usize = WIN_SIZE - 1;

fn crc32_table() -> &'static [u32; 256] {
    static TBL: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    TBL.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            t[i] = c;
        }
        t
    })
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    let t = crc32_table();
    crc = !crc;
    for &b in data {
        crc = t[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

#[derive(Clone)]
struct HuffTable {
    count: [u16; 16],
    sym: Vec<u16>,
    /// Fast lookup table for codes up to 9 bits: (sym << 4) | len, 0 = slow path.
    fast: [u32; 512],
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: Huffman code length > 15"));
            }
            if l > 0 {
                count[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        let mut left: i32 = 1;
        for bits in 1..=15 {
            offs[bits] = total;
            total += count[bits];
            left <<= 1;
            left -= count[bits] as i32;
            if left < 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: oversubscribed Huffman tree"));
            }
        }
        let mut sym = vec![0u16; total as usize];
        let mut next = offs;
        for (i, &l) in lengths.iter().enumerate() {
            if l > 0 {
                sym[next[l as usize] as usize] = i as u16;
                next[l as usize] += 1;
            }
        }
        // Build 9-bit reversed-bit fast lookup table
        let mut fast = [0u32; 512];
        let mut code = 0u32;
        let mut idx = 0usize;
        for bits in 1..=9 {
            code <<= 1;
            for _ in 0..count[bits] {
                let s = sym[idx] as u32;
                idx += 1;
                let rev = reverse_bits(code, bits);
                let step = 1usize << bits;
                let entry = (s << 4) | (bits as u32);
                let mut k = rev as usize;
                while k < 512 {
                    fast[k] = entry;
                    k += step;
                }
                code += 1;
            }
        }
        Ok(HuffTable { count, sym, fast })
    }
}

#[inline]
fn reverse_bits(mut v: u32, n: usize) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn fixed_tables() -> &'static (HuffTable, HuffTable) {
    static FT: std::sync::OnceLock<(HuffTable, HuffTable)> = std::sync::OnceLock::new();
    FT.get_or_init(|| {
        let mut ll = [0u8; 288];
        for v in &mut ll[0..144] { *v = 8; }
        for v in &mut ll[144..256] { *v = 9; }
        for v in &mut ll[256..280] { *v = 7; }
        for v in &mut ll[280..288] { *v = 8; }
        let dist = [5u8; 32];
        (HuffTable::build(&ll).unwrap(), HuffTable::build(&dist).unwrap())
    })
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

enum State {
    MemberHeader,
    BlockHeader,
    Stored { rem: usize },
    Huff { ll: HuffTable, dist: HuffTable, pending_copy: Option<(usize, usize)> },
    MemberTrailer,
    Done,
}

pub struct GzipReader<R: Read> {
    src: R,
    inbuf: Vec<u8>,
    inpos: usize,
    inend: usize,
    bitbuf: u64,
    bitcnt: u32,
    win: Vec<u8>,
    wpos: usize,
    outbuf: Vec<u8>,
    outpos: usize,
    outend: usize,
    crc: u32,
    isize: u32,
    bfinal: bool,
    started: bool,
    state: State,
}

impl<R: Read> GzipReader<R> {
    pub fn new(src: R) -> Self {
        GzipReader {
            src,
            inbuf: vec![0u8; 1 << 16],
            inpos: 0,
            inend: 0,
            bitbuf: 0,
            bitcnt: 0,
            win: vec![0u8; WIN_SIZE],
            wpos: 0,
            outbuf: vec![0u8; 1 << 16],
            outpos: 0,
            outend: 0,
            crc: 0,
            isize: 0,
            bfinal: false,
            started: false,
            state: State::MemberHeader,
        }
    }

    fn fill_in(&mut self) -> io::Result<bool> {
        if self.inpos < self.inend {
            return Ok(true);
        }
        self.inpos = 0;
        self.inend = 0;
        loop {
            match self.src.read(&mut self.inbuf) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    self.inend = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn read_byte_aligned(&mut self) -> io::Result<Option<u8>> {
        if self.bitcnt >= 8 {
            let b = (self.bitbuf & 0xff) as u8;
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
            return Ok(Some(b));
        }
        self.bitbuf = 0;
        self.bitcnt = 0;
        if !self.fill_in()? {
            return Ok(None);
        }
        let b = self.inbuf[self.inpos];
        self.inpos += 1;
        Ok(Some(b))
    }

    fn read_exact_aligned(&mut self, dst: &mut [u8]) -> io::Result<()> {
        for slot in dst.iter_mut() {
            *slot = self.read_byte_aligned()?.ok_or_else(|| {
                io::Error::new(io::ErrorKind::UnexpectedEof, "gzip: unexpected EOF")
            })?;
        }
        Ok(())
    }

    #[inline]
    fn align_bits(&mut self) {
        let drop = self.bitcnt & 7;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> io::Result<()> {
        while self.bitcnt < n {
            if self.inpos == self.inend && !self.fill_in()? {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gzip: truncated deflate stream"));
            }
            let b = self.inbuf[self.inpos] as u64;
            self.inpos += 1;
            self.bitbuf |= b << self.bitcnt;
            self.bitcnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let v = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }

    #[inline]
    fn decode_sym(&mut self, tbl: &HuffTable) -> io::Result<u16> {
        if self.bitcnt < 9 {
            while self.bitcnt < 15 && (self.inpos < self.inend || self.fill_in()?) {
                let b = self.inbuf[self.inpos] as u64;
                self.inpos += 1;
                self.bitbuf |= b << self.bitcnt;
                self.bitcnt += 8;
            }
        }
        let f = tbl.fast[(self.bitbuf & 511) as usize];
        if f != 0 {
            let len = f & 15;
            if self.bitcnt >= len {
                self.bitbuf >>= len;
                self.bitcnt -= len;
                return Ok((f >> 4) as u16);
            }
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0i32;
        for bits in 1..=15 {
            code |= self.read_bits(1)? as i32;
            let cnt = tbl.count[bits] as i32;
            if code - cnt < first {
                return Ok(tbl.sym[(idx + (code - first)) as usize]);
            }
            idx += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: invalid Huffman code"))
    }

    #[inline]
    fn emit_byte(&mut self, b: u8) {
        self.win[self.wpos] = b;
        self.wpos = (self.wpos + 1) & WIN_MASK;
        self.outbuf[self.outend] = b;
        self.outend += 1;
    }

    fn read_member_header(&mut self) -> io::Result<bool> {
        self.align_bits();
        let b0 = match self.read_byte_aligned()? {
            Some(b) => b,
            None => {
                if !self.started {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gzip: empty file"));
                }
                return Ok(false);
            }
        };
        let mut hdr = [0u8; 9];
        self.read_exact_aligned(&mut hdr)?;
        if b0 != 0x1f || hdr[0] != 0x8b {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: invalid magic header"));
        }
        if hdr[1] != 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: unsupported compression method"));
        }
        let flg = hdr[2];
        if (flg & 0xe0) != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: reserved header flags set"));
        }
        if (flg & 0x04) != 0 {
            let mut xlen_b = [0u8; 2];
            self.read_exact_aligned(&mut xlen_b)?;
            let xlen = u16::from_le_bytes(xlen_b) as usize;
            for _ in 0..xlen {
                let mut d = [0u8; 1];
                self.read_exact_aligned(&mut d)?;
            }
        }
        if (flg & 0x08) != 0 {
            loop {
                let mut d = [0u8; 1];
                self.read_exact_aligned(&mut d)?;
                if d[0] == 0 { break; }
            }
        }
        if (flg & 0x10) != 0 {
            loop {
                let mut d = [0u8; 1];
                self.read_exact_aligned(&mut d)?;
                if d[0] == 0 { break; }
            }
        }
        if (flg & 0x02) != 0 {
            let mut d = [0u8; 2];
            self.read_exact_aligned(&mut d)?;
        }
        self.started = true;
        self.crc = 0;
        self.isize = 0;
        self.bfinal = false;
        Ok(true)
    }

    fn read_dynamic_tables(&mut self) -> io::Result<(HuffTable, HuffTable)> {
        let hlit = self.read_bits(5)? as usize + 257;
        let hdist = self.read_bits(5)? as usize + 1;
        let hclen = self.read_bits(4)? as usize + 4;
        if hlit > 286 || hdist > 30 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: invalid dynamic Huffman counts"));
        }
        let mut cl = [0u8; 19];
        for i in 0..hclen {
            cl[CL_ORDER[i]] = self.read_bits(3)? as u8;
        }
        let cl_tbl = HuffTable::build(&cl)?;
        let total = hlit + hdist;
        let mut lens = vec![0u8; total];
        let mut i = 0usize;
        while i < total {
            let sym = self.decode_sym(&cl_tbl)?;
            match sym {
                0..=15 => {
                    lens[i] = sym as u8;
                    i += 1;
                }
                16 => {
                    if i == 0 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: repeat code at index 0"));
                    }
                    let rep = self.read_bits(2)? as usize + 3;
                    let prev = lens[i - 1];
                    if i + rep > total {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: repeat overflows lengths"));
                    }
                    for v in &mut lens[i..i + rep] { *v = prev; }
                    i += rep;
                }
                17 => {
                    let rep = self.read_bits(3)? as usize + 3;
                    if i + rep > total {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: zero-repeat overflows lengths"));
                    }
                    i += rep;
                }
                18 => {
                    let rep = self.read_bits(7)? as usize + 11;
                    if i + rep > total {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: long zero-repeat overflows lengths"));
                    }
                    i += rep;
                }
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: bad code-length symbol")),
            }
        }
        Ok((HuffTable::build(&lens[..hlit])?, HuffTable::build(&lens[hlit..])?))
    }

    fn fill_out(&mut self) -> io::Result<bool> {
        self.outpos = 0;
        self.outend = 0;
        let cap = self.outbuf.len();
        while self.outend < cap {
            match std::mem::replace(&mut self.state, State::Done) {
                State::Done => {
                    self.state = State::Done;
                    break;
                }
                State::MemberHeader => {
                    if self.read_member_header()? {
                        self.state = State::BlockHeader;
                    } else {
                        self.state = State::Done;
                        break;
                    }
                }
                State::BlockHeader => {
                    let bf = self.read_bits(1)?;
                    self.bfinal = bf != 0;
                    let btype = self.read_bits(2)?;
                    match btype {
                        0 => {
                            self.align_bits();
                            let mut lh = [0u8; 4];
                            self.read_exact_aligned(&mut lh)?;
                            let len = u16::from_le_bytes([lh[0], lh[1]]);
                            let nlen = u16::from_le_bytes([lh[2], lh[3]]);
                            if len != !nlen {
                                return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: stored block length mismatch"));
                            }
                            self.state = State::Stored { rem: len as usize };
                        }
                        1 => {
                            let (ll, dist) = fixed_tables().clone();
                            self.state = State::Huff { ll, dist, pending_copy: None };
                        }
                        2 => {
                            let (ll, dist) = self.read_dynamic_tables()?;
                            self.state = State::Huff { ll, dist, pending_copy: None };
                        }
                        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: reserved block type 3")),
                    }
                }
                State::Stored { mut rem } => {
                    let start = self.outend;
                    while rem > 0 && self.outend < cap {
                        let b = self.read_byte_aligned()?.ok_or_else(|| {
                            io::Error::new(io::ErrorKind::UnexpectedEof, "gzip: truncated stored block")
                        })?;
                        self.emit_byte(b);
                        rem -= 1;
                    }
                    let produced = &self.outbuf[start..self.outend];
                    self.crc = crc32_update(self.crc, produced);
                    self.isize = self.isize.wrapping_add(produced.len() as u32);
                    if rem == 0 {
                        self.state = if self.bfinal { State::MemberTrailer } else { State::BlockHeader };
                    } else {
                        self.state = State::Stored { rem };
                    }
                }
                State::Huff { ll, dist, mut pending_copy } => {
                    let start = self.outend;
                    let mut block_done = false;
                    while self.outend < cap {
                        if let Some((mut len, d)) = pending_copy.take() {
                            while len > 0 && self.outend < cap {
                                let b = self.win[self.wpos.wrapping_sub(d) & WIN_MASK];
                                self.emit_byte(b);
                                len -= 1;
                            }
                            if len > 0 {
                                pending_copy = Some((len, d));
                                break;
                            }
                            continue;
                        }
                        let sym = self.decode_sym(&ll)?;
                        if sym < 256 {
                            self.emit_byte(sym as u8);
                        } else if sym == 256 {
                            block_done = true;
                            break;
                        } else if sym <= 285 {
                            let li = (sym - 257) as usize;
                            let len = LEN_BASE[li] as usize + self.read_bits(LEN_EXTRA[li] as u32)? as usize;
                            let dsym = self.decode_sym(&dist)? as usize;
                            if dsym >= 30 {
                                return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: invalid distance symbol"));
                            }
                            let d = DIST_BASE[dsym] as usize + self.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                            let mut rem = len;
                            while rem > 0 && self.outend < cap {
                                let b = self.win[self.wpos.wrapping_sub(d) & WIN_MASK];
                                self.emit_byte(b);
                                rem -= 1;
                            }
                            if rem > 0 {
                                pending_copy = Some((rem, d));
                                break;
                            }
                        } else {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "gzip: invalid literal/length symbol"));
                        }
                    }
                    let produced = &self.outbuf[start..self.outend];
                    self.crc = crc32_update(self.crc, produced);
                    self.isize = self.isize.wrapping_add(produced.len() as u32);
                    if block_done {
                        self.state = if self.bfinal { State::MemberTrailer } else { State::BlockHeader };
                    } else {
                        self.state = State::Huff { ll, dist, pending_copy };
                    }
                }
                State::MemberTrailer => {
                    self.align_bits();
                    let mut tr = [0u8; 8];
                    self.read_exact_aligned(&mut tr)?;
                    let want_crc = u32::from_le_bytes([tr[0], tr[1], tr[2], tr[3]]);
                    let want_isize = u32::from_le_bytes([tr[4], tr[5], tr[6], tr[7]]);
                    if want_crc != self.crc {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("gzip: CRC32 mismatch (got {:#010x}, expected {:#010x})", self.crc, want_crc),
                        ));
                    }
                    if want_isize != self.isize {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("gzip: ISIZE mismatch (got {}, expected {})", self.isize, want_isize),
                        ));
                    }
                    self.state = State::MemberHeader;
                }
            }
        }
        Ok(self.outend > 0)
    }
}

impl<R: Read> Read for GzipReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.outpos == self.outend && !self.fill_out()? {
            return Ok(0);
        }
        let n = (self.outend - self.outpos).min(buf.len());
        buf[..n].copy_from_slice(&self.outbuf[self.outpos..self.outpos + n]);
        self.outpos += n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    #[test]
    fn roundtrip_system_gzip() {
        let mut payload = Vec::new();
        for i in 0..4000 {
            payload.extend_from_slice(format!(">seq_{i}\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG\n").as_bytes());
        }
        let mut child = Command::new("gzip")
            .arg("-c")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("gzip command");
        std::io::Write::write_all(child.stdin.as_mut().unwrap(), &payload).unwrap();
        drop(child.stdin.take());
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let mut r = GzipReader::new(io::Cursor::new(out.stdout));
        let mut dec = Vec::new();
        r.read_to_end(&mut dec).unwrap();
        assert_eq!(dec, payload);
    }

    #[test]
    fn rejects_corrupt_gzip() {
        let bad = [0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0, 0xff, 0xff];
        let mut r = GzipReader::new(io::Cursor::new(bad));
        let mut out = Vec::new();
        assert!(r.read_to_end(&mut out).is_err());
    }
}

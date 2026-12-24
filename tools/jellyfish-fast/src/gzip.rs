//! Pure-Rust, std-only RFC 1952 (gzip) + RFC 1951 (DEFLATE) streaming decoder.
//! Supports stored, fixed-Huffman, dynamic-Huffman blocks and multi-member gzip/BGZF streams.

use std::io::{self, Read};

const MAX_BITS: usize = 15;
const WINDOW_SIZE: usize = 32768;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    for i in 0..256 {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        table[i] = c;
    }
    table
}

struct HuffTable {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
    // Fast 9-bit lookup: low 12 bits = symbol, high 4 bits = code length (0 = slow path)
    fast: [u16; 512],
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &l in lengths {
            if l as usize > MAX_BITS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid Huffman code length",
                ));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }

        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for bits in 1..=MAX_BITS {
            offsets[bits] = total;
            total += counts[bits];
        }

        let mut symbols = vec![0u16; total as usize];
        let mut next_off = offsets;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = next_off[len as usize] as usize;
                next_off[len as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }

        let mut fast = [0u16; 512];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for bits in 1..=MAX_BITS {
            code <<= 1;
            let cnt = counts[bits] as usize;
            if bits <= 9 {
                let step = 1usize << bits;
                for _ in 0..cnt {
                    let sym = symbols[sym_idx];
                    sym_idx += 1;
                    // Reverse `bits` bits of `code`
                    let rev = reverse_bits(code, bits) as usize;
                    let entry = ((bits as u16) << 12) | (sym & 0x0FFF);
                    let mut idx = rev;
                    while idx < 512 {
                        fast[idx] = entry;
                        idx += step;
                    }
                    code += 1;
                }
            } else {
                sym_idx += cnt;
                code += cnt as u32;
            }
        }

        Ok(Self {
            counts,
            symbols,
            fast,
        })
    }

    #[inline(always)]
    fn decode<R: Read>(&self, br: &mut BitReader<R>) -> io::Result<u16> {
        br.fill_bits(MAX_BITS)?;
        let entry = self.fast[(br.bitbuf & 0x1FF) as usize];
        if entry != 0 {
            let len = (entry >> 12) as u32;
            if br.bitcnt >= len {
                br.bitbuf >>= len;
                br.bitcnt -= len;
                return Ok(entry & 0x0FFF);
            }
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=MAX_BITS {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Huffman code in DEFLATE stream",
        ))
    }
}

#[inline(always)]
fn reverse_bits(mut v: u32, bits: usize) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

struct BitReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    bitbuf: u64,
    bitcnt: u32,
    eof: bool,
}

impl<R: Read> BitReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buf: vec![0u8; 65536],
            pos: 0,
            len: 0,
            bitbuf: 0,
            bitcnt: 0,
            eof: false,
        }
    }

    #[inline(always)]
    fn refill_bytes(&mut self) -> io::Result<()> {
        if self.pos < self.len || self.eof {
            return Ok(());
        }
        let n = self.inner.read(&mut self.buf)?;
        self.pos = 0;
        self.len = n;
        if n == 0 {
            self.eof = true;
        }
        Ok(())
    }

    #[inline(always)]
    fn fill_bits(&mut self, n: usize) -> io::Result<()> {
        while (self.bitcnt as usize) < n {
            if self.pos >= self.len {
                self.refill_bytes()?;
                if self.pos >= self.len {
                    break;
                }
            }
            let b = self.buf[self.pos] as u64;
            self.pos += 1;
            self.bitbuf |= b << self.bitcnt;
            self.bitcnt += 8;
        }
        Ok(())
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill_bits(n as usize)?;
        if self.bitcnt < n {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF in DEFLATE bit stream",
            ));
        }
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bitcnt & 7;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }

    fn read_u8_aligned(&mut self) -> io::Result<u8> {
        if self.bitcnt >= 8 {
            let b = (self.bitbuf & 0xFF) as u8;
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
            return Ok(b);
        }
        self.align_byte();
        if self.pos >= self.len {
            self.refill_bytes()?;
            if self.pos >= self.len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in gzip stream",
                ));
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn try_read_u8_aligned(&mut self) -> io::Result<Option<u8>> {
        if self.bitcnt >= 8 {
            let b = (self.bitbuf & 0xFF) as u8;
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
            return Ok(Some(b));
        }
        self.align_byte();
        if self.pos >= self.len {
            self.refill_bytes()?;
            if self.pos >= self.len {
                return Ok(None);
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_u16_le_aligned(&mut self) -> io::Result<u16> {
        let b0 = self.read_u8_aligned()? as u16;
        let b1 = self.read_u8_aligned()? as u16;
        Ok(b0 | (b1 << 8))
    }

    fn read_u32_le_aligned(&mut self) -> io::Result<u32> {
        let b0 = self.read_u8_aligned()? as u32;
        let b1 = self.read_u8_aligned()? as u32;
        let b2 = self.read_u8_aligned()? as u32;
        let b3 = self.read_u8_aligned()? as u32;
        Ok(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }
}

enum BlockState {
    NeedHeader,
    Stored { remaining: usize },
    Huffman { litlen: HuffTable, dist: HuffTable },
    MemberTrailer,
    Done,
}

pub struct GzipReader<R: Read> {
    br: BitReader<R>,
    window: Vec<u8>,
    win_pos: usize,
    out_buf: Vec<u8>,
    out_pos: usize,
    final_block: bool,
    state: BlockState,
    crc: u32,
    isize: u32,
    crc_table: [u32; 256],
}

impl<R: Read> GzipReader<R> {
    pub fn new(inner: R) -> io::Result<Self> {
        let mut r = Self {
            br: BitReader::new(inner),
            window: vec![0u8; WINDOW_SIZE],
            win_pos: 0,
            out_buf: Vec::with_capacity(65536),
            out_pos: 0,
            final_block: false,
            state: BlockState::NeedHeader,
            crc: 0xFFFF_FFFF,
            isize: 0,
            crc_table: make_crc32_table(),
        };
        if !r.read_gzip_header(false)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty gzip file",
            ));
        }
        Ok(r)
    }

    fn read_gzip_header(&mut self, allow_eof: bool) -> io::Result<bool> {
        let id1 = match self.br.try_read_u8_aligned()? {
            Some(b) => b,
            None if allow_eof => {
                self.state = BlockState::Done;
                return Ok(false);
            }
            None => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip header",
                ));
            }
        };
        let id2 = self.br.read_u8_aligned()?;
        if id1 != 0x1F || id2 != 0x8B {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip magic bytes",
            ));
        }
        let cm = self.br.read_u8_aligned()?;
        if cm != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported gzip compression method",
            ));
        }
        let flg = self.br.read_u8_aligned()?;
        // Skip MTIME(4), XFL(1), OS(1)
        for _ in 0..6 {
            let _ = self.br.read_u8_aligned()?;
        }
        if (flg & 0x04) != 0 {
            let xlen = self.br.read_u16_le_aligned()? as usize;
            for _ in 0..xlen {
                let _ = self.br.read_u8_aligned()?;
            }
        }
        if (flg & 0x08) != 0 {
            while self.br.read_u8_aligned()? != 0 {}
        }
        if (flg & 0x10) != 0 {
            while self.br.read_u8_aligned()? != 0 {}
        }
        if (flg & 0x02) != 0 {
            let _ = self.br.read_u16_le_aligned()?;
        }
        self.crc = 0xFFFF_FFFF;
        self.isize = 0;
        self.final_block = false;
        self.state = BlockState::NeedHeader;
        Ok(true)
    }

    #[inline(always)]
    fn emit_byte(&mut self, b: u8) {
        self.window[self.win_pos] = b;
        self.win_pos = (self.win_pos + 1) & WINDOW_MASK;
        self.out_buf.push(b);
        self.crc = self.crc_table[((self.crc ^ (b as u32)) & 0xFF) as usize] ^ (self.crc >> 8);
        self.isize = self.isize.wrapping_add(1);
    }

    fn build_fixed_tables() -> io::Result<(HuffTable, HuffTable)> {
        let mut lit_lens = [0u8; 288];
        for l in &mut lit_lens[0..144] {
            *l = 8;
        }
        for l in &mut lit_lens[144..256] {
            *l = 9;
        }
        for l in &mut lit_lens[256..280] {
            *l = 7;
        }
        for l in &mut lit_lens[280..288] {
            *l = 8;
        }
        let dist_lens = [5u8; 32];
        Ok((HuffTable::build(&lit_lens)?, HuffTable::build(&dist_lens)?))
    }

    fn read_dynamic_tables(&mut self) -> io::Result<(HuffTable, HuffTable)> {
        let hlit = self.br.read_bits(5)? as usize + 257;
        let hdist = self.br.read_bits(5)? as usize + 1;
        let hclen = self.br.read_bits(4)? as usize + 4;
        if hlit > 286 || hdist > 30 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid dynamic Huffman header",
            ));
        }
        let mut cl_lens = [0u8; 19];
        for i in 0..hclen {
            cl_lens[CL_ORDER[i]] = self.br.read_bits(3)? as u8;
        }
        let cl_table = HuffTable::build(&cl_lens)?;
        let total = hlit + hdist;
        let mut lengths = vec![0u8; total];
        let mut i = 0usize;
        while i < total {
            let sym = cl_table.decode(&mut self.br)?;
            match sym {
                0..=15 => {
                    lengths[i] = sym as u8;
                    i += 1;
                }
                16 => {
                    if i == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "repeat code at start of Huffman table",
                        ));
                    }
                    let rep = self.br.read_bits(2)? as usize + 3;
                    let prev = lengths[i - 1];
                    if i + rep > total {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Huffman length repeat overflow",
                        ));
                    }
                    for _ in 0..rep {
                        lengths[i] = prev;
                        i += 1;
                    }
                }
                17 => {
                    let rep = self.br.read_bits(3)? as usize + 3;
                    if i + rep > total {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Huffman zero repeat overflow",
                        ));
                    }
                    i += rep;
                }
                18 => {
                    let rep = self.br.read_bits(7)? as usize + 11;
                    if i + rep > total {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Huffman long zero repeat overflow",
                        ));
                    }
                    i += rep;
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid code length symbol",
                    ));
                }
            }
        }
        let litlen = HuffTable::build(&lengths[..hlit])?;
        let dist = HuffTable::build(&lengths[hlit..])?;
        Ok((litlen, dist))
    }

    fn produce_chunk(&mut self) -> io::Result<()> {
        self.out_buf.clear();
        self.out_pos = 0;

        while self.out_buf.len() < 32768 {
            match std::mem::replace(&mut self.state, BlockState::Done) {
                BlockState::Done => {
                    self.state = BlockState::Done;
                    break;
                }
                BlockState::MemberTrailer => {
                    self.br.align_byte();
                    let expect_crc = self.br.read_u32_le_aligned()?;
                    let expect_isize = self.br.read_u32_le_aligned()?;
                    let got_crc = !self.crc;
                    if got_crc != expect_crc || self.isize != expect_isize {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "gzip checksum mismatch (crc {:08x}!={:08x}, isize {}!={})",
                                got_crc, expect_crc, self.isize, expect_isize
                            ),
                        ));
                    }
                    if !self.read_gzip_header(true)? {
                        break;
                    }
                }
                BlockState::NeedHeader => {
                    self.final_block = self.br.read_bits(1)? != 0;
                    let btype = self.br.read_bits(2)?;
                    match btype {
                        0 => {
                            self.br.align_byte();
                            let len = self.br.read_u16_le_aligned()?;
                            let nlen = self.br.read_u16_le_aligned()?;
                            if len != !nlen {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid DEFLATE stored block length",
                                ));
                            }
                            self.state = BlockState::Stored {
                                remaining: len as usize,
                            };
                        }
                        1 => {
                            let (litlen, dist) = Self::build_fixed_tables()?;
                            self.state = BlockState::Huffman { litlen, dist };
                        }
                        2 => {
                            let (litlen, dist) = self.read_dynamic_tables()?;
                            self.state = BlockState::Huffman { litlen, dist };
                        }
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "reserved DEFLATE block type 3",
                            ));
                        }
                    }
                }
                BlockState::Stored { mut remaining } => {
                    while remaining > 0 && self.out_buf.len() < 32768 {
                        let b = self.br.read_u8_aligned()?;
                        self.emit_byte(b);
                        remaining -= 1;
                    }
                    if remaining == 0 {
                        self.state = if self.final_block {
                            BlockState::MemberTrailer
                        } else {
                            BlockState::NeedHeader
                        };
                    } else {
                        self.state = BlockState::Stored { remaining };
                    }
                }
                BlockState::Huffman { litlen, dist } => {
                    let mut ended = false;
                    while self.out_buf.len() < 32768 {
                        let sym = litlen.decode(&mut self.br)?;
                        if sym < 256 {
                            self.emit_byte(sym as u8);
                        } else if sym == 256 {
                            ended = true;
                            break;
                        } else {
                            let li = (sym - 257) as usize;
                            if li >= 29 {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid DEFLATE length symbol",
                                ));
                            }
                            let extra_l = self.br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                            let length = LEN_BASE[li] as usize + extra_l;
                            let dsym = dist.decode(&mut self.br)? as usize;
                            if dsym >= 30 {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid DEFLATE distance symbol",
                                ));
                            }
                            let extra_d = self.br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                            let distance = DIST_BASE[dsym] as usize + extra_d;
                            if distance == 0 || distance > WINDOW_SIZE {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid DEFLATE match distance",
                                ));
                            }
                            for _ in 0..length {
                                let b = self.window[(self.win_pos.wrapping_sub(distance)) & WINDOW_MASK];
                                self.emit_byte(b);
                            }
                        }
                    }
                    if ended {
                        self.state = if self.final_block {
                            BlockState::MemberTrailer
                        } else {
                            BlockState::NeedHeader
                        };
                    } else {
                        self.state = BlockState::Huffman { litlen, dist };
                    }
                }
            }
        }
        Ok(())
    }
}

impl<R: Read> Read for GzipReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.out_pos >= self.out_buf.len() {
            self.produce_chunk()?;
            if self.out_pos >= self.out_buf.len() {
                return Ok(0);
            }
        }
        let avail = self.out_buf.len() - self.out_pos;
        let n = avail.min(buf.len());
        buf[..n].copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + n]);
        self.out_pos += n;
        Ok(n)
    }
}

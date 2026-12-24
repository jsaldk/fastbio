//! Clean-room zero-dependency RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor.

use std::io;

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1F && data[1] == 0x8B
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, need: u32) -> io::Result<()> {
        while self.bit_cnt < need {
            if self.pos >= self.data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated deflate stream",
                ));
            }
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n)?;
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn rewind_unused_bytes(&mut self) {
        let whole_bytes = (self.bit_cnt / 8) as usize;
        self.pos = self.pos.saturating_sub(whole_bytes);
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }

    fn read_u16_aligned(&mut self) -> io::Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes_aligned(&mut self, n: usize, out: &mut Vec<u8>) -> io::Result<()> {
        self.align_byte();
        let mut rem = n;
        while rem > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            rem -= 1;
        }
        if self.pos + rem > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated stored deflate block",
            ));
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }
}

struct HuffTable {
    max_bits: u32,
    counts: [u16; 16],
    symbols: Vec<u16>,
    first_code: [u32; 16],
    first_sym: [u32; 16],
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid huffman code length",
                ));
            }
            if l > 0 {
                counts[l as usize] += 1;
                if (l as u32) > max_bits {
                    max_bits = l as u32;
                }
            }
        }
        let mut first_code = [0u32; 16];
        let mut first_sym = [0u32; 16];
        let mut code = 0u32;
        let mut sym_idx = 0u32;
        for bits in 1..=15 {
            first_code[bits] = code;
            first_sym[bits] = sym_idx;
            code = (code + counts[bits] as u32) << 1;
            sym_idx += counts[bits] as u32;
        }
        let mut offsets = first_sym;
        let mut symbols = vec![0u16; sym_idx as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self {
            max_bits,
            counts,
            symbols,
            first_code,
            first_sym,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let mut code = 0u32;
        for bits in 1..=self.max_bits as usize {
            code = (code << 1) | br.read_bits(1)?;
            let cnt = self.counts[bits] as u32;
            if cnt > 0 && code >= self.first_code[bits] && code - self.first_code[bits] < cnt {
                let idx = (self.first_sym[bits] + (code - self.first_code[bits])) as usize;
                return Ok(self.symbols[idx]);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid huffman code in deflate stream",
        ))
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn inflate_member(data: &[u8], start_pos: usize, out: &mut Vec<u8>) -> io::Result<usize> {
    let mut br = BitReader::new(data, start_pos);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt stored deflate block length",
                    ));
                }
                br.read_bytes_aligned(len as usize, out)?;
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    for b in &mut lit_lens[0..144] {
                        *b = 8;
                    }
                    for b in &mut lit_lens[144..256] {
                        *b = 9;
                    }
                    for b in &mut lit_lens[256..280] {
                        *b = 7;
                    }
                    for b in &mut lit_lens[280..288] {
                        *b = 8;
                    }
                    let dist_lens = [5u8; 32];
                    (HuffTable::build(&lit_lens)?, HuffTable::build(&dist_lens)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid dynamic huffman header",
                        ));
                    }
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = vec![0u8; total];
                    let mut idx = 0usize;
                    while idx < total {
                        let sym = cl_tbl.decode(&mut br)?;
                        match sym {
                            0..=15 => {
                                lens[idx] = sym as u8;
                                idx += 1;
                            }
                            16 => {
                                if idx == 0 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "invalid repeat code in deflate",
                                    ));
                                }
                                let rep = br.read_bits(2)? as usize + 3;
                                let prev = lens[idx - 1];
                                if idx + rep > total {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "repeat overflow in deflate",
                                    ));
                                }
                                for _ in 0..rep {
                                    lens[idx] = prev;
                                    idx += 1;
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                if idx + rep > total {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "zero repeat overflow in deflate",
                                    ));
                                }
                                idx += rep;
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                if idx + rep > total {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "zero repeat overflow in deflate",
                                    ));
                                }
                                idx += rep;
                            }
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid code-length symbol",
                                ));
                            }
                        }
                    }
                    (
                        HuffTable::build(&lens[..hlit])?,
                        HuffTable::build(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tbl.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let l_idx = (sym as usize).saturating_sub(257);
                        if l_idx >= LEN_BASE.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid length symbol",
                            ));
                        }
                        let length = LEN_BASE[l_idx] + br.read_bits(LEN_EXTRA[l_idx])? as usize;
                        let d_sym = dist_tbl.decode(&mut br)? as usize;
                        if d_sym >= DIST_BASE.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid distance symbol",
                            ));
                        }
                        let dist = DIST_BASE[d_sym] + br.read_bits(DIST_EXTRA[d_sym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid back-reference distance",
                            ));
                        }
                        out.reserve(length);
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "reserved deflate block type",
                ));
            }
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    br.rewind_unused_bytes();
    Ok(br.pos)
}

pub fn decompress_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    if data.len() < 18 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "gzip stream too short",
        ));
    }
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1F || data[pos + 1] != 0x8B {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip magic",
            ));
        }
        if data[pos + 2] != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported gzip compression method",
            ));
        }
        let flg = data[pos + 3];
        pos += 10;
        if (flg & 0x04) != 0 {
            if pos + 2 > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip FEXTRA",
                ));
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if (flg & 0x08) != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if (flg & 0x10) != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if (flg & 0x02) != 0 {
            pos += 2;
        }
        if pos > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated gzip header",
            ));
        }

        let member_start = out.len();
        pos = inflate_member(data, pos, &mut out)?;
        if pos + 8 > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated gzip trailer",
            ));
        }
        let expected_crc =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expected_isize =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;

        let member_slice = &out[member_start..];
        let actual_crc = crc32(member_slice);
        let actual_isize = (member_slice.len() as u64 & 0xFFFF_FFFF) as u32;
        if actual_crc != expected_crc || actual_isize != expected_isize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip CRC32/ISIZE mismatch",
            ));
        }
    }
    Ok(out)
}

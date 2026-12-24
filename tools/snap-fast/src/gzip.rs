//! Minimal pure-std RFC 1951 / RFC 1952 (DEFLATE + gzip) decoder.
//! Zero external crates, zero libz dependency.

use std::io::{self, Read};

const FIXED_LIT_LEN: [u8; 288] = {
    let mut t = [0u8; 288];
    let mut i = 0;
    while i < 144 { t[i] = 8; i += 1; }
    while i < 256 { t[i] = 9; i += 1; }
    while i < 280 { t[i] = 7; i += 1; }
    while i < 288 { t[i] = 8; i += 1; }
    t
};

const FIXED_DIST_LEN: [u8; 32] = [5u8; 32];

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

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self { data, pos: start, bit_buf: 0, bit_cnt: 0 }
    }

    #[inline(always)]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.pos < self.data.len() {
            self.bit_buf |= (unsafe { *self.data.get_unchecked(self.pos) } as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline(always)]
    fn ensure(&mut self, n: u32) {
        if self.bit_cnt < n {
            self.fill();
        }
    }

    #[inline(always)]
    fn peek_bits(&mut self, n: u32) -> u32 {
        self.ensure(n);
        (self.bit_buf & ((1u64 << n) - 1)) as u32
    }

    #[inline(always)]
    fn consume(&mut self, n: u32) -> io::Result<()> {
        if self.bit_cnt < n {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "deflate bitstream truncated"));
        }
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(())
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 { return Ok(0); }
        if self.bit_cnt < n { self.fill(); }
        if self.bit_cnt < n {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "deflate bitstream truncated"));
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_bytes_aligned(&mut self, out: &mut [u8]) -> io::Result<()> {
        self.align_byte();
        let mut i = 0;
        while i < out.len() && self.bit_cnt >= 8 {
            out[i] = (self.bit_buf & 0xff) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            i += 1;
        }
        let rem = out.len() - i;
        if self.pos + rem > self.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "deflate stored block truncated"));
        }
        out[i..].copy_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }

    fn bytes_consumed(&self) -> usize {
        self.pos - (self.bit_cnt as usize / 8)
    }
}

const PRIMARY_BITS: u32 = 10;
const PRIMARY_SIZE: usize = 1 << PRIMARY_BITS;
const PRIMARY_MASK: usize = PRIMARY_SIZE - 1;
const SUB_FLAG: u32 = 0x8000_0000;

/// Two-level 10-bit canonical Huffman LUT (RFC 1951 LSB-first bit order).
/// Entry format:
///   - 0 => invalid code
///   - (sym << 8) | len  (when bit 31 == 0)
///   - SUB_FLAG | (sub_offset << 4) | sub_bits  (when bit 31 == 1)
struct HuffTable {
    primary: [u32; PRIMARY_SIZE],
    secondary: Vec<u32>,
    max_len: u32,
}

#[inline]
fn reverse_bits(mut code: u32, len: u32) -> u32 {
    let mut rev = 0u32;
    for _ in 0..len {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
    }
    rev
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u32; 16];
        let mut max_len = 0u32;
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "huffman code length > 15"));
            }
            if l > 0 {
                counts[l as usize] += 1;
                if (l as u32) > max_len { max_len = l as u32; }
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut primary = [0u32; PRIMARY_SIZE];
        let mut secondary = Vec::new();
        let mut sub_max = [0u8; PRIMARY_SIZE];

        // First pass: assign canonical codes and find max length per primary prefix for long codes.
        let mut codes: Vec<(u16, u8, u32)> = Vec::with_capacity(lengths.len());
        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 { continue; }
            let c = next_code[l as usize];
            next_code[l as usize] += 1;
            let rev = reverse_bits(c, l as u32);
            if (l as u32) <= PRIMARY_BITS {
                let entry = ((sym as u32) << 8) | (l as u32);
                let step = 1usize << l;
                let mut idx = rev as usize;
                while idx < PRIMARY_SIZE {
                    primary[idx] = entry;
                    idx += step;
                }
            } else {
                let p = (rev as usize) & PRIMARY_MASK;
                if l > sub_max[p] {
                    sub_max[p] = l;
                }
                codes.push((sym as u16, l, rev));
            }
        }

        // Allocate secondary sub-tables for prefixes that have codes > PRIMARY_BITS.
        for p in 0..PRIMARY_SIZE {
            if sub_max[p] > 0 {
                let sub_bits = (sub_max[p] as u32) - PRIMARY_BITS;
                let sub_size = 1usize << sub_bits;
                let off = secondary.len();
                secondary.resize(off + sub_size, 0);
                primary[p] = SUB_FLAG | ((off as u32) << 4) | sub_bits;
            }
        }

        // Fill secondary sub-tables.
        for (sym, l, rev) in codes {
            let p = (rev as usize) & PRIMARY_MASK;
            let meta = primary[p];
            let off = ((meta & !SUB_FLAG) >> 4) as usize;
            let sub_bits = meta & 0xF;
            let sub_size = 1usize << sub_bits;
            let rel_len = (l as u32) - PRIMARY_BITS;
            let entry = ((sym as u32) << 8) | (l as u32);
            let step = 1usize << rel_len;
            let mut idx = (rev >> PRIMARY_BITS) as usize;
            while idx < sub_size {
                secondary[off + idx] = entry;
                idx += step;
            }
        }

        Ok(Self { primary, secondary, max_len })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let bits = br.peek_bits(self.max_len.min(15)) as usize;
        let entry = self.primary[bits & PRIMARY_MASK];
        if entry == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman symbol"));
        }
        if entry & SUB_FLAG == 0 {
            let len = entry & 0xFF;
            br.consume(len)?;
            Ok((entry >> 8) as u16)
        } else {
            let off = ((entry & !SUB_FLAG) >> 4) as usize;
            let sub_bits = entry & 0xF;
            let sub_idx = (bits >> PRIMARY_BITS) & ((1usize << sub_bits) - 1);
            let sub = self.secondary[off + sub_idx];
            if sub == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman symbol"));
            }
            let len = sub & 0xFF;
            br.consume(len)?;
            Ok((sub >> 8) as u16)
        }
    }
}

fn inflate_stream(br: &mut BitReader<'_>, out: &mut Vec<u8>) -> io::Result<()> {
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let mut hdr = [0u8; 4];
                br.read_bytes_aligned(&mut hdr)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ 0xffff) != nlen {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "bad stored block length"));
                }
                let start = out.len();
                out.resize(start + len, 0);
                br.read_bytes_aligned(&mut out[start..start + len])?;
            }
            1 | 2 => {
                let (lit_tab, dist_tab) = if btype == 1 {
                    (HuffTable::build(&FIXED_LIT_LEN)?, HuffTable::build(&FIXED_DIST_LEN)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tab.decode(br)? as usize;
                        if sym < 16 {
                            lens.push(sym as u8);
                        } else if sym == 16 {
                            if lens.is_empty() {
                                return Err(io::Error::new(io::ErrorKind::InvalidData, "repeat with empty lengths"));
                            }
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *lens.last().unwrap();
                            for _ in 0..rep { lens.push(prev); }
                        } else if sym == 17 {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep { lens.push(0); }
                        } else if sym == 18 {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep { lens.push(0); }
                        } else {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad code-length symbol"));
                        }
                    }
                    if lens.len() != total {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "huffman length overflow"));
                    }
                    (HuffTable::build(&lens[..hlit])?, HuffTable::build(&lens[hlit..])?)
                };

                loop {
                    let sym = lit_tab.decode(br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let dsym = dist_tab.decode(br)? as usize;
                        if dsym >= 30 {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid distance symbol"));
                        }
                        let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid back-reference distance"));
                        }
                        let start = out.len() - dist;
                        if dist >= length {
                            let new_len = out.len() + length;
                            out.reserve(length);
                            unsafe {
                                let p = out.as_mut_ptr();
                                std::ptr::copy_nonoverlapping(p.add(start), p.add(out.len()), length);
                                out.set_len(new_len);
                            }
                        } else {
                            out.reserve(length);
                            for k in 0..length {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                    } else {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid literal/length symbol"));
                    }
                }
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "reserved deflate block type")),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(())
}

/// Decompress a (possibly concatenated multi-member) gzip stream into memory.
pub fn decompress_gzip_reader<R: Read>(mut reader: R) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    reader.read_to_end(&mut data)?;
    decompress_gzip_bytes(&data)
}

pub fn decompress_gzip_bytes(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b || data[pos + 2] != 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"));
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if pos + 2 > data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip FEXTRA"));
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if flg & 0x08 != 0 {
            while pos < data.len() && data[pos] != 0 { pos += 1; }
            pos += 1;
        }
        if flg & 0x10 != 0 {
            while pos < data.len() && data[pos] != 0 { pos += 1; }
            pos += 1;
        }
        if flg & 0x02 != 0 {
            pos += 2;
        }
        if pos >= data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip member"));
        }
        let mut br = BitReader::new(data, pos);
        inflate_stream(&mut br, &mut out)?;
        br.align_byte();
        pos = br.bytes_consumed();
        if pos + 8 > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip trailer"));
        }
        pos += 8; // skip CRC32 + ISIZE
    }
    Ok(out)
}

pub fn is_gzip_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b
}

//! Pure-Rust std-only RFC 1952 (gzip) + RFC 1951 (DEFLATE) decoder.
//! Allows seamless reading of `.fa.gz` query files with zero external crate or libz links.

use std::io::{self, Read};

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b
}

pub fn read_maybe_gzip<R: Read>(mut reader: R) -> io::Result<Vec<u8>> {
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw)?;
    if is_gzip(&raw) {
        decompress_gzip(&raw)
    } else {
        Ok(raw)
    }
}

pub fn decompress_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid gzip magic"));
        }
        if data[pos + 2] != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported gzip compression method",
            ));
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 4 != 0 {
            if pos + 2 > data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated FEXTRA"));
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if flg & 8 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 16 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 2 != 0 {
            pos += 2;
        }
        if pos > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip header"));
        }
        let consumed = inflate_deflate(&data[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip trailer"));
        }
        pos += 8; // skip CRC32 + ISIZE
    }
    Ok(out)
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, n: u32) -> io::Result<()> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "deflate eof"));
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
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
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u16_aligned(&mut self) -> io::Result<u16> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt as usize / 8)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad huff len"));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..=15 {
            offsets[bits] = sum;
            sum += counts[bits];
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[bits] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman code"))
    }
}

fn inflate_deflate(data: &[u8], out: &mut Vec<u8>) -> io::Result<usize> {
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
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(data);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let len = br.read_u16_aligned()? as usize;
            let nlen = br.read_u16_aligned()?;
            if (len as u16) != !nlen {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "stored block len mismatch"));
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut lit_lens = vec![0u8; 288];
                for x in &mut lit_lens[0..=143] {
                    *x = 8;
                }
                for x in &mut lit_lens[144..=255] {
                    *x = 9;
                }
                for x in &mut lit_lens[256..=279] {
                    *x = 7;
                }
                for x in &mut lit_lens[280..=287] {
                    *x = 8;
                }
                let dist_lens = vec![5u8; 32];
                (HuffTable::build(&lit_lens)?, HuffTable::build(&dist_lens)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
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
                                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad rle"));
                            }
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = lens[idx - 1];
                            for _ in 0..rep {
                                if idx < total {
                                    lens[idx] = prev;
                                    idx += 1;
                                }
                            }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            idx = (idx + rep).min(total);
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            idx = (idx + rep).min(total);
                        }
                        _ => {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad cl sym"));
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
                    let li = (sym - 257) as usize;
                    if li >= 29 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad len sym"));
                    }
                    let length =
                        LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                    let di = dist_tbl.decode(&mut br)? as usize;
                    if di >= 30 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad dist sym"));
                    }
                    let dist =
                        DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad dist"));
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate btype"));
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(br.bytes_consumed())
}

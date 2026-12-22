//! Pure-Rust RFC 1951 (DEFLATE) + RFC 1952 (GZIP) streaming decompressor.
//! Zero external crates and zero libz linkage.

use std::io::{self, Read};

const MAX_BITS: usize = 15;
const WINDOW_SIZE: usize = 32768;

struct BitReader<R: Read> {
    inner: R,
    buf: [u8; 16384],
    pos: usize,
    len: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<R: Read> BitReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buf: [0u8; 16384],
            pos: 0,
            len: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill_byte(&mut self) -> io::Result<Option<u8>> {
        if self.pos >= self.len {
            self.len = self.inner.read(&mut self.buf)?;
            self.pos = 0;
            if self.len == 0 {
                return Ok(None);
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> io::Result<()> {
        while self.bit_cnt < n {
            let b = self.fill_byte()?.ok_or_else(|| {
                io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip stream")
            })?;
            self.bit_buf |= (b as u64) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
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

    fn read_u8_aligned(&mut self) -> io::Result<u8> {
        self.read_bits(8).map(|v| v as u8)
    }

    fn read_u16_le_aligned(&mut self) -> io::Result<u16> {
        let lo = self.read_u8_aligned()? as u16;
        let hi = self.read_u8_aligned()? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_u32_le_aligned(&mut self) -> io::Result<u32> {
        let lo = self.read_u16_le_aligned()? as u32;
        let hi = self.read_u16_le_aligned()? as u32;
        Ok(lo | (hi << 16))
    }

    fn has_more_bytes(&mut self) -> io::Result<bool> {
        if self.bit_cnt >= 8 || self.pos < self.len {
            return Ok(true);
        }
        self.len = self.inner.read(&mut self.buf)?;
        self.pos = 0;
        Ok(self.len > 0)
    }
}

struct Huffman {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Huffman {
    fn from_lengths(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            if (len as usize) > MAX_BITS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid huffman code length",
                ));
            }
            counts[len as usize] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for bits in 1..=MAX_BITS {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode<R: Read>(&self, br: &mut BitReader<R>) -> io::Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for bits in 1..=MAX_BITS {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[bits] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid huffman code",
        ))
    }
}

fn fixed_huffman() -> (Huffman, Huffman) {
    let mut lit = [0u8; 288];
    for x in &mut lit[0..=143] {
        *x = 8;
    }
    for x in &mut lit[144..=255] {
        *x = 9;
    }
    for x in &mut lit[256..=279] {
        *x = 7;
    }
    for x in &mut lit[280..=287] {
        *x = 8;
    }
    let dist = [5u8; 32];
    (
        Huffman::from_lengths(&lit).unwrap(),
        Huffman::from_lengths(&dist).unwrap(),
    )
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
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

/// Decompress a complete gzip stream (including concatenated gzip members) into a `Vec<u8>`.
pub fn decompress_gzip<R: Read>(reader: R) -> io::Result<Vec<u8>> {
    let mut br = BitReader::new(reader);
    let mut out = Vec::new();
    let mut window = [0u8; WINDOW_SIZE];
    let mut wpos = 0usize;

    while br.has_more_bytes()? {
        let id1 = br.read_u8_aligned()?;
        let id2 = br.read_u8_aligned()?;
        let cm = br.read_u8_aligned()?;
        if id1 != 0x1f || id2 != 0x8b || cm != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip header",
            ));
        }
        let flg = br.read_u8_aligned()?;
        let _mtime = br.read_u32_le_aligned()?;
        let _xfl = br.read_u8_aligned()?;
        let _os = br.read_u8_aligned()?;

        if flg & 0x04 != 0 {
            let xlen = br.read_u16_le_aligned()?;
            for _ in 0..xlen {
                let _ = br.read_u8_aligned()?;
            }
        }
        if flg & 0x08 != 0 {
            while br.read_u8_aligned()? != 0 {}
        }
        if flg & 0x10 != 0 {
            while br.read_u8_aligned()? != 0 {}
        }
        if flg & 0x02 != 0 {
            let _ = br.read_u16_le_aligned()?;
        }

        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    br.align_byte();
                    let len = br.read_u16_le_aligned()?;
                    let nlen = br.read_u16_le_aligned()?;
                    if len != !nlen {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "stored block length mismatch",
                        ));
                    }
                    for _ in 0..len {
                        let b = br.read_u8_aligned()?;
                        out.push(b);
                        window[wpos] = b;
                        wpos = (wpos + 1) & (WINDOW_SIZE - 1);
                    }
                }
                1 | 2 => {
                    let (lit_tree, dist_tree) = if btype == 1 {
                        fixed_huffman()
                    } else {
                        let hlit = br.read_bits(5)? as usize + 257;
                        let hdist = br.read_bits(5)? as usize + 1;
                        let hclen = br.read_bits(4)? as usize + 4;
                        let mut cl_lens = [0u8; 19];
                        for i in 0..hclen {
                            cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                        }
                        let cl_tree = Huffman::from_lengths(&cl_lens)?;
                        let mut lens = Vec::with_capacity(hlit + hdist);
                        while lens.len() < hlit + hdist {
                            let sym = cl_tree.decode(&mut br)?;
                            match sym {
                                0..=15 => lens.push(sym as u8),
                                16 => {
                                    let prev = *lens.last().ok_or_else(|| {
                                        io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            "repeat code with empty history",
                                        )
                                    })?;
                                    let rep = br.read_bits(2)? as usize + 3;
                                    for _ in 0..rep {
                                        lens.push(prev);
                                    }
                                }
                                17 => {
                                    let rep = br.read_bits(3)? as usize + 3;
                                    for _ in 0..rep {
                                        lens.push(0);
                                    }
                                }
                                18 => {
                                    let rep = br.read_bits(7)? as usize + 11;
                                    for _ in 0..rep {
                                        lens.push(0);
                                    }
                                }
                                _ => {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "invalid code length symbol",
                                    ));
                                }
                            }
                        }
                        (
                            Huffman::from_lengths(&lens[..hlit])?,
                            Huffman::from_lengths(&lens[hlit..hlit + hdist])?,
                        )
                    };

                    loop {
                        let sym = lit_tree.decode(&mut br)?;
                        if sym < 256 {
                            let b = sym as u8;
                            out.push(b);
                            window[wpos] = b;
                            wpos = (wpos + 1) & (WINDOW_SIZE - 1);
                        } else if sym == 256 {
                            break;
                        } else {
                            let lidx = (sym - 257) as usize;
                            if lidx >= 29 {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid length symbol",
                                ));
                            }
                            let length = LEN_BASE[lidx] as usize
                                + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                            let dsym = dist_tree.decode(&mut br)? as usize;
                            if dsym >= 30 {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid distance symbol",
                                ));
                            }
                            let dist = DIST_BASE[dsym] as usize
                                + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                            for _ in 0..length {
                                let src = (wpos + WINDOW_SIZE - dist) & (WINDOW_SIZE - 1);
                                let b = window[src];
                                out.push(b);
                                window[wpos] = b;
                                wpos = (wpos + 1) & (WINDOW_SIZE - 1);
                            }
                        }
                    }
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid deflate block type",
                    ));
                }
            }
            if bfinal != 0 {
                break;
            }
        }

        br.align_byte();
        let _crc32 = br.read_u32_le_aligned()?;
        let _isize = br.read_u32_le_aligned()?;
    }

    Ok(out)
}

// Pure-Rust RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor.

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn ensure(&mut self, n: u32) {
        while self.bits < n && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n);
        if self.bits < n {
            return Err("unexpected EOF in deflate stream".to_string());
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        if drop > 0 {
            self.buf >>= drop;
            self.bits -= drop;
        }
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes_aligned(&mut self, n: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let mut rem = n;
        while self.bits >= 8 && rem > 0 {
            out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            rem -= 1;
        }
        if self.pos + rem > self.data.len() {
            return Err("unexpected EOF in stored deflate block".to_string());
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }

    fn bytes_consumed(&self) -> usize {
        self.pos - (self.bits as usize / 8)
    }
}

const MAX_BITS: usize = 15;

struct HuffmanTable {
    fast: Vec<u32>, // (sym << 4) | len
    fast_bits: u32,
    counts: [u32; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u32; MAX_BITS + 1];
        let mut max_len = 0usize;
        for &l in lengths {
            let lu = l as usize;
            if lu > MAX_BITS {
                return Err("huffman code length exceeds 15".to_string());
            }
            if lu > 0 {
                counts[lu] += 1;
                if lu > max_len {
                    max_len = lu;
                }
            }
        }
        if max_len == 0 {
            return Ok(Self {
                fast: vec![0; 1],
                fast_bits: 1,
                counts,
                symbols: Vec::new(),
            });
        }
        let mut offsets = [0u32; MAX_BITS + 1];
        let mut sum = 0u32;
        for bits in 1..=MAX_BITS {
            offsets[bits] = sum;
            sum += counts[bits];
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            let lu = l as usize;
            if lu > 0 {
                let idx = offsets[lu] as usize;
                symbols[idx] = sym as u16;
                offsets[lu] += 1;
            }
        }

        let fast_bits = (max_len.min(9)) as u32;
        let fast_size = 1usize << fast_bits;
        let mut fast = vec![0u32; fast_size];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for (bits, &cnt) in counts.iter().enumerate().take(max_len + 1).skip(1) {
            for _ in 0..cnt {
                let sym = symbols[sym_idx];
                sym_idx += 1;
                if bits as u32 <= fast_bits {
                    let rev = reverse_bits(code, bits as u32) as usize;
                    let step = 1usize << bits;
                    let entry = ((sym as u32) << 4) | (bits as u32);
                    let mut idx = rev;
                    while idx < fast_size {
                        fast[idx] = entry;
                        idx += step;
                    }
                }
                code += 1;
            }
            code <<= 1;
        }

        Ok(Self {
            fast,
            fast_bits,
            counts,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        br.ensure(self.fast_bits);
        let mask = (1u64 << self.fast_bits) - 1;
        let entry = self.fast[(br.buf & mask) as usize];
        let len = entry & 0x0f;
        if len != 0 && br.bits >= len {
            br.buf >>= len;
            br.bits -= len;
            return Ok((entry >> 4) as u16);
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for l in 1..=MAX_BITS {
            let bit = br.read_bits(1)? as i32;
            code |= bit;
            let count = self.counts[l] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid huffman code in deflate stream".to_string())
    }
}

#[inline]
fn reverse_bits(mut code: u32, len: u32) -> u32 {
    let mut res = 0u32;
    for _ in 0..len {
        res = (res << 1) | (code & 1);
        code >>= 1;
    }
    res
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn inflate_deflate(data: &[u8], out: &mut Vec<u8>) -> Result<usize, String> {
    let mut br = BitReader::new(data);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err("invalid stored block length in deflate".to_string());
                }
                br.read_bytes_aligned(len as usize, out)?;
            }
            1 | 2 => {
                let (lit_tab, dist_tab) = if btype == 1 {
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
                    (
                        HuffmanTable::build(&lit_lens)?,
                        HuffmanTable::build(&dist_lens)?,
                    )
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("invalid dynamic huffman header counts".to_string());
                    }
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffmanTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = vec![0u8; total];
                    let mut i = 0usize;
                    while i < total {
                        let sym = cl_tab.decode(&mut br)? as usize;
                        if sym < 16 {
                            lens[i] = sym as u8;
                            i += 1;
                        } else if sym == 16 {
                            if i == 0 {
                                return Err("invalid repeat code 16 at start".to_string());
                            }
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = lens[i - 1];
                            if i + rep > total {
                                return Err("huffman length repeat overflows".to_string());
                            }
                            for _ in 0..rep {
                                lens[i] = prev;
                                i += 1;
                            }
                        } else if sym == 17 {
                            let rep = br.read_bits(3)? as usize + 3;
                            if i + rep > total {
                                return Err("huffman zero repeat overflows".to_string());
                            }
                            i += rep;
                        } else if sym == 18 {
                            let rep = br.read_bits(7)? as usize + 11;
                            if i + rep > total {
                                return Err("huffman zero repeat overflows".to_string());
                            }
                            i += rep;
                        } else {
                            return Err("invalid code length symbol".to_string());
                        }
                    }
                    (
                        HuffmanTable::build(&lens[..hlit])?,
                        HuffmanTable::build(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tab.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let dsym = dist_tab.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err("invalid distance symbol in deflate".to_string());
                        }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("invalid back-reference distance in deflate".to_string());
                        }
                        let start = out.len() - dist;
                        if dist >= length {
                            out.extend_from_within(start..start + length);
                        } else {
                            for j in 0..length {
                                let b = out[start + j];
                                out.push(b);
                            }
                        }
                    } else {
                        return Err("invalid literal/length symbol in deflate".to_string());
                    }
                }
            }
            _ => return Err("reserved deflate block type 3".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    Ok(br.bytes_consumed())
}

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 10 && data[0] == 0x1f && data[1] == 0x8b && data[2] == 0x08
}

pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err("invalid gzip member header".to_string());
        }
        let cm = data[pos + 2];
        if cm != 8 {
            return Err(format!("unsupported gzip compression method {cm}"));
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if pos + 2 > data.len() {
                return Err("truncated gzip FEXTRA".to_string());
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if flg & 0x08 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 0x10 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 0x02 != 0 {
            pos += 2;
        }
        if pos > data.len() {
            return Err("truncated gzip header".to_string());
        }
        let consumed = inflate_deflate(&data[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > data.len() {
            return Err("truncated gzip trailer".to_string());
        }
        pos += 8; // skip CRC32 + ISIZE
    }
    Ok(out)
}

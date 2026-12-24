//! Clean-room pure-Rust RFC 1952 (gzip) and RFC 1951 (DEFLATE) reader.

const FIXED_LIT_CODES: usize = 288;
const FIXED_DIST_CODES: usize = 32;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn ensure(&mut self, n: u32) {
        while self.nbits < n && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n);
        if self.nbits < n {
            return Err("unexpected EOF in deflate stream".into());
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.nbits -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.nbits & 7;
        self.buf >>= drop;
        self.nbits -= drop;
    }

    fn read_bytes(&mut self, out: &mut [u8]) -> Result<(), String> {
        self.align_byte();
        let mut i = 0;
        while i < out.len() && self.nbits >= 8 {
            out[i] = (self.buf & 0xFF) as u8;
            self.buf >>= 8;
            self.nbits -= 8;
            i += 1;
        }
        let rem = out.len() - i;
        if self.pos + rem > self.data.len() {
            return Err("unexpected EOF in stored deflate block".into());
        }
        out[i..].copy_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }

    #[inline]
    fn byte_pos_aligned(&mut self) -> usize {
        self.align_byte();
        let back = (self.nbits / 8) as usize;
        self.nbits = 0;
        self.buf = 0;
        self.pos.saturating_sub(back)
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_len: u32,
}

impl Huffman {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_len = 0u32;
        for &l in lengths {
            if l > 15 {
                return Err("huffman code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
                if (l as u32) > max_len {
                    max_len = l as u32;
                }
            }
        }
        if max_len == 0 {
            return Ok(Self {
                counts,
                symbols: Vec::new(),
                max_len: 0,
            });
        }
        let mut left = 1i32;
        for len in 1..=15 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                return Err("oversubscribed huffman tree".into());
            }
        }
        let mut offsets = [0usize; 16];
        let mut sum = 0usize;
        for len in 1..=15 {
            offsets[len] = sum;
            sum += counts[len] as usize;
        }
        let mut symbols = vec![0u16; sum];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize];
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_len,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        br.ensure(self.max_len);
        for len in 1..=15u32 {
            if br.nbits == 0 {
                br.ensure(1);
                if br.nbits == 0 {
                    return Err("unexpected EOF decoding huffman symbol".into());
                }
            }
            code |= (br.buf & 1) as i32;
            br.buf >>= 1;
            br.nbits -= 1;
            let count = self.counts[len as usize] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid huffman code".into())
    }
}

fn fixed_tables() -> (Huffman, Huffman) {
    let mut lit = [0u8; FIXED_LIT_CODES];
    for b in lit.iter_mut().take(144) {
        *b = 8;
    }
    for b in lit.iter_mut().take(256).skip(144) {
        *b = 9;
    }
    for b in lit.iter_mut().take(280).skip(256) {
        *b = 7;
    }
    for b in lit.iter_mut().take(288).skip(280) {
        *b = 8;
    }
    let dist = [5u8; FIXED_DIST_CODES];
    (
        Huffman::build(&lit).expect("fixed lit"),
        Huffman::build(&dist).expect("fixed dist"),
    )
}

fn decode_dynamic_tables(br: &mut BitReader<'_>) -> Result<(Huffman, Huffman), String> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("invalid dynamic huffman header counts".into());
    }
    let mut clen = [0u8; 19];
    for i in 0..hclen {
        clen[CLEN_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let ct = Huffman::build(&clen)?;
    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = ct.decode(br)? as usize;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                if lengths.is_empty() {
                    return Err("repeat code 16 with no previous length".into());
                }
                let rep = br.read_bits(2)? as usize + 3;
                let prev = *lengths.last().unwrap();
                for _ in 0..rep {
                    if lengths.len() >= total {
                        return Err("huffman length overflow".into());
                    }
                    lengths.push(prev);
                }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                for _ in 0..rep {
                    if lengths.len() >= total {
                        return Err("huffman length overflow".into());
                    }
                    lengths.push(0);
                }
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                for _ in 0..rep {
                    if lengths.len() >= total {
                        return Err("huffman length overflow".into());
                    }
                    lengths.push(0);
                }
            }
            _ => return Err("invalid code length symbol".into()),
        }
    }
    let lit = Huffman::build(&lengths[..hlit])?;
    let dist = Huffman::build(&lengths[hlit..])?;
    Ok((lit, dist))
}

fn inflate_stream(br: &mut BitReader<'_>, out: &mut Vec<u8>) -> Result<(), String> {
    let mut fixed_cache: Option<(Huffman, Huffman)> = None;
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let mut hdr = [0u8; 4];
                br.read_bytes(&mut hdr)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err("stored deflate block length mismatch".into());
                }
                let start = out.len();
                out.resize(start + len, 0);
                br.read_bytes(&mut out[start..start + len])?;
            }
            1 | 2 => {
                let (dyn_lit, dyn_dist);
                let (lit, dist) = if btype == 1 {
                    let pair = fixed_cache.get_or_insert_with(fixed_tables);
                    (&pair.0, &pair.1)
                } else {
                    let pair = decode_dynamic_tables(br)?;
                    dyn_lit = pair.0;
                    dyn_dist = pair.1;
                    (&dyn_lit, &dyn_dist)
                };
                loop {
                    let sym = lit.decode(br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= LEN_BASE.len() {
                            return Err("invalid deflate length symbol".into());
                        }
                        let length = LEN_BASE[lidx] as usize
                            + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                        let dsym = dist.decode(br)? as usize;
                        if dsym >= DIST_BASE.len() {
                            return Err("invalid deflate distance symbol".into());
                        }
                        let distance = DIST_BASE[dsym] as usize
                            + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if distance == 0 || distance > out.len() {
                            return Err("deflate back-reference out of range".into());
                        }
                        if distance >= length {
                            let start = out.len() - distance;
                            out.reserve(length);
                            for i in 0..length {
                                let b = out[start + i];
                                out.push(b);
                            }
                        } else {
                            out.reserve(length);
                            for _ in 0..length {
                                let b = out[out.len() - distance];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err("reserved deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(())
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1F && data[1] == 0x8B
}

/// Decompresses a single- or multi-member RFC 1952 gzip buffer.
pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));

    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1F || data[pos + 1] != 0x8B {
            return Err("invalid gzip magic header".into());
        }
        if data[pos + 2] != 8 {
            return Err("unsupported gzip compression method".into());
        }
        let flg = data[pos + 3];
        pos += 10;

        if (flg & 0x04) != 0 {
            if pos + 2 > data.len() {
                return Err("truncated gzip FEXTRA".into());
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
            return Err("truncated gzip header".into());
        }

        let member_start = out.len();
        let mut br = BitReader::new(data, pos);
        inflate_stream(&mut br, &mut out)?;
        pos = br.byte_pos_aligned();

        if pos + 8 > data.len() {
            return Err("truncated gzip trailer".into());
        }
        let expected_crc =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expected_isize =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;

        let member_bytes = &out[member_start..];
        let actual_isize = member_bytes.len() as u32;
        if actual_isize != expected_isize {
            return Err(format!(
                "gzip ISIZE mismatch: expected {expected_isize}, got {actual_isize}"
            ));
        }
        let actual_crc = crc32_ieee(member_bytes);
        if actual_crc != expected_crc {
            return Err(format!(
                "gzip CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ));
        }
    }

    Ok(out)
}

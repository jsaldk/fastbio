//! Zero-dependency RFC 1952 (gzip) + RFC 1951 (DEFLATE) streaming decoder.

use std::io::Read;

pub fn read_maybe_gzip(mut reader: impl Read) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .map_err(|e| format!("I/O read error: {e}"))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        decompress_gzip(&raw)
    } else {
        Ok(raw)
    }
}

pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err("invalid gzip header".into());
        }
        if data[pos + 2] != 8 {
            return Err(format!("unsupported gzip compression method {}", data[pos + 2]));
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if pos + 2 > data.len() {
                return Err("truncated gzip FEXTRA".into());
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
            return Err("truncated gzip header fields".into());
        }
        let consumed = inflate(&data[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > data.len() {
            return Err("truncated gzip trailer".into());
        }
        pos += 8;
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
        Self { data, byte_pos: 0, bit_buf: 0, bit_cnt: 0 }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if self.bit_cnt < n {
            self.fill();
            if self.bit_cnt < n {
                return Err("unexpected EOF in deflate stream".into());
            }
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - ((self.bit_cnt as usize) / 8)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len as usize >= 16 {
                return Err("invalid Huffman code length".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total = total.checked_add(counts[bits]).ok_or("Huffman symbol overflow")?;
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in deflate stream".into())
    }
}

fn inflate(data: &[u8], out: &mut Vec<u8>) -> Result<usize, String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(data);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_aligned_u16()? as usize;
                let nlen = br.read_aligned_u16()?;
                if (len as u16) != !nlen {
                    return Err("corrupt stored deflate block".into());
                }
                let start = br.bytes_consumed();
                if start + len > data.len() {
                    return Err("truncated stored deflate block".into());
                }
                out.extend_from_slice(&data[start..start + len]);
                br.byte_pos = start + len;
                br.bit_buf = 0;
                br.bit_cnt = 0;
            }
            1 | 2 => {
                let (lit_tab, dist_tab) = if btype == 1 {
                    let mut lit_lens = vec![0u8; 288];
                    for x in &mut lit_lens[0..144] { *x = 8; }
                    for x in &mut lit_lens[144..256] { *x = 9; }
                    for x in &mut lit_lens[256..280] { *x = 7; }
                    for x in &mut lit_lens[280..288] { *x = 8; }
                    let dist_lens = vec![5u8; 32];
                    (HuffTable::from_lengths(&lit_lens)?, HuffTable::from_lengths(&dist_lens)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total);
                    while lengths.len() < total {
                        let sym = cl_tab.decode(&mut br)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last().ok_or("invalid RLE repeat in deflate")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep { lengths.push(prev); }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lengths.extend(std::iter::repeat_n(0, rep));
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lengths.extend(std::iter::repeat_n(0, rep));
                            }
                            _ => return Err("invalid code length symbol".into()),
                        }
                    }
                    if lengths.len() != total {
                        return Err("code length table overflow in deflate".into());
                    }
                    (
                        HuffTable::from_lengths(&lengths[..hlit])?,
                        HuffTable::from_lengths(&lengths[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tab.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= 29 {
                            return Err("invalid length symbol in deflate".into());
                        }
                        let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let didx = dist_tab.decode(&mut br)? as usize;
                        if didx >= 30 {
                            return Err("invalid distance symbol in deflate".into());
                        }
                        let dist = DIST_BASE[didx] + br.read_bits(DIST_EXTRA[didx])? as usize;
                        if dist > out.len() {
                            return Err("invalid back-reference distance in deflate".into());
                        }
                        let start = out.len() - dist;
                        for k in 0..length {
                            let b = out[start + k];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("invalid deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    Ok(br.bytes_consumed())
}

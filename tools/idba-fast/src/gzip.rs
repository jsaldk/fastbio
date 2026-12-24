use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub fn read_file_maybe_gzip(path: &Path) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        inflate_gzip(&raw)
    } else {
        Ok(raw)
    }
}

pub fn inflate_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(data.len().saturating_mul(4));
    while pos < data.len() {
        if data.len() - pos < 10 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip header"));
        }
        if data[pos] != 0x1f || data[pos + 1] != 0x8b || data[pos + 2] != 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"));
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if data.len() - pos < 2 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip fextra"));
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2;
            if data.len() - pos < xlen {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip xlen"));
            }
            pos += xlen;
        }
        if flg & 0x08 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            if pos >= data.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unterminated gzip fname"));
            }
            pos += 1;
        }
        if flg & 0x10 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            if pos >= data.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unterminated gzip fcomment"));
            }
            pos += 1;
        }
        if flg & 0x02 != 0 {
            if data.len() - pos < 2 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip fhcrc"));
            }
            pos += 2;
        }

        let consumed = inflate_deflate(&data[pos..], &mut out)?;
        pos += consumed;
        if data.len() - pos < 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip trailer"));
        }
        pos += 8;
    }
    Ok(out)
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.fill();
            if self.bits < n {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "deflate eof"));
            }
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    fn consumed_bytes(&self) -> usize {
        self.pos - (self.bits as usize / 8)
    }
}

struct HuffTable {
    max_bits: usize,
    counts: [u16; 16],
    symbols: Vec<u16>,
    fast: Vec<u32>,
}

const FAST_BITS: usize = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &l in lengths {
            let l = l as usize;
            if l > 15 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman length"));
            }
            if l > 0 {
                counts[l] += 1;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for b in 1..=15 {
            offsets[b] = total;
            total += counts[b] as usize;
        }
        let mut symbols = vec![0u16; total];
        let mut next_off = offsets;
        for (sym, &l) in lengths.iter().enumerate() {
            let l = l as usize;
            if l > 0 {
                symbols[next_off[l]] = sym as u16;
                next_off[l] += 1;
            }
        }

        let mut fast = vec![0u32; FAST_SIZE];
        let mut code = 0u32;
        for len in 1..=FAST_BITS {
            code <<= 1;
            let count = counts[len] as usize;
            let start = offsets[len];
            for i in 0..count {
                let sym = symbols[start + i] as u32;
                let rev = reverse_bits(code, len as u32) as usize;
                let entry = (sym << 8) | (len as u32);
                let step = 1usize << len;
                let mut idx = rev;
                while idx < FAST_SIZE {
                    fast[idx] = entry;
                    idx += step;
                }
                code += 1;
            }
        }

        Ok(Self { max_bits, counts, symbols, fast })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        if br.bits < 15 {
            br.fill();
        }
        if br.bits >= 1 {
            let entry = self.fast[(br.buf as usize) & (FAST_SIZE - 1)];
            let len = entry & 0xff;
            if len != 0 && br.bits >= len {
                br.buf >>= len;
                br.bits -= len;
                return Ok((entry >> 8) as u16);
            }
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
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

#[inline]
fn reverse_bits(mut x: u32, bits: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    r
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

fn inflate_deflate(data: &[u8], out: &mut Vec<u8>) -> io::Result<usize> {
    let mut br = BitReader::new(data);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let cur = br.consumed_bytes();
                if data.len() - cur < 4 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated stored block"));
                }
                let len = u16::from_le_bytes([data[cur], data[cur + 1]]) as usize;
                let nlen = u16::from_le_bytes([data[cur + 2], data[cur + 3]]);
                if len as u16 != !nlen {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "stored block len mismatch"));
                }
                let start = cur + 4;
                if data.len() - start < len {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated stored payload"));
                }
                out.extend_from_slice(&data[start..start + len]);
                let base_consumed = start + len;
                if bfinal == 1 {
                    return Ok(base_consumed);
                }
                // Adjust by recursing for remaining blocks cleanly
                let rest = inflate_deflate(&data[base_consumed..], out)?;
                return Ok(base_consumed + rest);
            }
            1 => {
                let mut lit_len = [0u8; 288];
                lit_len[..144].fill(8);
                lit_len[144..256].fill(9);
                lit_len[256..280].fill(7);
                lit_len[280..288].fill(8);
                let dist_len = [5u8; 32];
                let lit_tbl = HuffTable::build(&lit_len)?;
                let dist_tbl = HuffTable::build(&dist_len)?;
                decode_block(&mut br, &lit_tbl, &dist_tbl, out)?;
            }
            2 => {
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
                    if sym < 16 {
                        lens[idx] = sym as u8;
                        idx += 1;
                    } else if sym == 16 {
                        if idx == 0 {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "repeat at start"));
                        }
                        let rep = br.read_bits(2)? as usize + 3;
                        let val = lens[idx - 1];
                        if idx + rep > total {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "repeat overflow"));
                        }
                        lens[idx..idx + rep].fill(val);
                        idx += rep;
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        if idx + rep > total {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "zero repeat overflow"));
                        }
                        idx += rep;
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        if idx + rep > total {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "zero repeat overflow"));
                        }
                        idx += rep;
                    } else {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad cl sym"));
                    }
                }
                let lit_tbl = HuffTable::build(&lens[..hlit])?;
                let dist_tbl = HuffTable::build(&lens[hlit..])?;
                decode_block(&mut br, &lit_tbl, &dist_tbl, out)?;
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate btype")),
        }
        if bfinal == 1 {
            br.align_byte();
            return Ok(br.consumed_bytes());
        }
    }
}

fn decode_block(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffTable,
    dist_tbl: &HuffTable,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    loop {
        let sym = lit_tbl.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = (sym - 257) as usize;
            if li >= 29 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad length sym"));
            }
            let len = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
            let di = dist_tbl.decode(br)? as usize;
            if di >= 30 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad dist sym"));
            }
            let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
            if dist == 0 || dist > out.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid backreference"));
            }
            let start = out.len() - dist;
            if dist >= len {
                out.extend_from_within(start..start + len);
            } else {
                for i in 0..len {
                    let b = out[start + i];
                    out.push(b);
                }
            }
        }
    }
}

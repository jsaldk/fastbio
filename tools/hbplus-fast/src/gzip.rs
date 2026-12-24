//! Pure-Rust std-only RFC 1951 (DEFLATE) / RFC 1952 (gzip) decompressor.
//! Zero external crate or libz dependencies.

use std::fs;
use std::path::Path;

pub fn read_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        gunzip(&raw).map_err(|e| format!("failed to decompress {}: {}", path.display(), e))
    } else {
        Ok(raw)
    }
}

pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err("invalid gzip header".into());
        }
        if data[pos + 2] != 8 {
            return Err("unsupported gzip compression method".into());
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if pos + 2 > data.len() {
                return Err("truncated gzip extra field".into());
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
            return Err("truncated gzip header".into());
        }
        let consumed = inflate(&data[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > data.len() {
            return Err("truncated gzip trailer".into());
        }
        pos += 8; // CRC32 + ISIZE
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
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected EOF in deflate stream".into());
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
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

    fn read_aligned_u16(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let mut rem = len;
        while rem > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            rem -= 1;
        }
        if self.byte_pos + rem > self.data.len() {
            return Err("truncated stored deflate block".into());
        }
        out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + rem]);
        self.byte_pos += rem;
        Ok(())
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
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err("invalid huffman code length".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        for b in 1..16 {
            offs[b] = total;
            total += counts[b];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                symbols[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let cnt = self.counts[len] as i32;
            if code - cnt < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err("invalid huffman code in deflate stream".into())
    }
}

fn inflate(data: &[u8], out: &mut Vec<u8>) -> Result<usize, String> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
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

    let mut br = BitReader::new(data);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_aligned_u16()?;
            let nlen = br.read_aligned_u16()?;
            if len != !nlen {
                return Err("corrupt stored deflate block length".into());
            }
            br.read_aligned_bytes(len as usize, out)?;
        } else if btype == 1 || btype == 2 {
            let (lit_tab, dist_tab) = if btype == 1 {
                let mut lit_len = [0u8; 288];
                for i in 0..144 {
                    lit_len[i] = 8;
                }
                for i in 144..256 {
                    lit_len[i] = 9;
                }
                for i in 256..280 {
                    lit_len[i] = 7;
                }
                for i in 280..288 {
                    lit_len[i] = 8;
                }
                let dist_len = [5u8; 32];
                (HuffTable::build(&lit_len)?, HuffTable::build(&dist_len)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_len = [0u8; 19];
                for i in 0..hclen {
                    cl_len[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tab = HuffTable::build(&cl_len)?;
                let mut lens = vec![0u8; hlit + hdist];
                let mut idx = 0usize;
                while idx < lens.len() {
                    let sym = cl_tab.decode(&mut br)?;
                    if sym < 16 {
                        lens[idx] = sym as u8;
                        idx += 1;
                    } else if sym == 16 {
                        if idx == 0 {
                            return Err("invalid repeat code in deflate".into());
                        }
                        let rep = br.read_bits(2)? as usize + 3;
                        let prev = lens[idx - 1];
                        for _ in 0..rep {
                            if idx >= lens.len() {
                                return Err("deflate code length overflow".into());
                            }
                            lens[idx] = prev;
                            idx += 1;
                        }
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        idx += rep;
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        idx += rep;
                    } else {
                        return Err("invalid code length symbol".into());
                    }
                }
                (
                    HuffTable::build(&lens[..hlit])?,
                    HuffTable::build(&lens[hlit..])?,
                )
            };

            loop {
                let sym = lit_tab.decode(&mut br)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = (sym - 257) as usize;
                    let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li])? as usize;
                    let dsym = dist_tab.decode(&mut br)? as usize;
                    if dsym >= 30 {
                        return Err("invalid distance symbol".into());
                    }
                    let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym])? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("invalid back-reference distance".into());
                    }
                    let start = out.len() - dist;
                    for k in 0..length {
                        let b = out[start + k];
                        out.push(b);
                    }
                } else {
                    return Err("invalid literal/length symbol".into());
                }
            }
        } else {
            return Err("invalid deflate block type".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(br.bytes_consumed())
}

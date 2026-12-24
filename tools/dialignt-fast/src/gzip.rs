//! Pure-Rust std-only RFC 1952 (gzip) / RFC 1951 (DEFLATE) reader for `.fa.gz` support.

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub fn read_file_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)
        .map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        decompress_gzip(&raw).map_err(|e| format!("gzip error in '{}': {e}", path.display()))
    } else {
        Ok(raw)
    }
}

pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err("invalid gzip header magic".into());
        }
        if data[pos + 2] != 8 {
            return Err("unsupported gzip compression method".into());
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
            return Err("truncated gzip header".into());
        }
        let member_start = out.len();
        let consumed = inflate_raw(&data[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > data.len() {
            return Err("truncated gzip trailer".into());
        }
        let expect_crc = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expect_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;
        let got_crc = crc32(&out[member_start..]);
        let got_size = (out.len() - member_start) as u32;
        if got_crc != expect_crc {
            return Err(format!("gzip CRC32 mismatch ({got_crc:#010x} != {expect_crc:#010x})"));
        }
        if got_size != expect_size {
            return Err(format!("gzip ISIZE mismatch ({got_size} != {expect_size})"));
        }
    }
    Ok(out)
}

fn crc32(buf: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in buf {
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
    fn fill(&mut self, n: u32) {
        while self.bit_cnt < n && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        self.fill(n);
        if self.bit_cnt < n {
            return Err("unexpected EOF in deflate stream".into());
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

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt as usize / 8)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: u32,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &l in lengths {
            if l as usize >= 16 {
                return Err("Huffman code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
                if l as u32 > max_bits {
                    max_bits = l as u32;
                }
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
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
            max_bits,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_bits as usize {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code".into())
    }
}

fn inflate_raw(data: &[u8], out: &mut Vec<u8>) -> Result<usize, String> {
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
            let len = br.read_u16_aligned()?;
            let nlen = br.read_u16_aligned()?;
            if len != !nlen {
                return Err("corrupt stored deflate block".into());
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut ll = [0u8; 288];
                for x in ll[0..=143].iter_mut() {
                    *x = 8;
                }
                for x in ll[144..=255].iter_mut() {
                    *x = 9;
                }
                for x in ll[256..=279].iter_mut() {
                    *x = 7;
                }
                for x in ll[280..=287].iter_mut() {
                    *x = 8;
                }
                let dl = [5u8; 32];
                (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for j in 0..hclen {
                    cl_lens[CL_ORDER[j]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::build(&cl_lens)?;
                let mut all_lens = vec![0u8; hlit + hdist];
                let mut idx = 0usize;
                while idx < all_lens.len() {
                    let sym = cl_tbl.decode(&mut br)?;
                    match sym {
                        0..=15 => {
                            all_lens[idx] = sym as u8;
                            idx += 1;
                        }
                        16 => {
                            if idx == 0 {
                                return Err("invalid repeat in deflate code lengths".into());
                            }
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = all_lens[idx - 1];
                            for _ in 0..rep {
                                if idx >= all_lens.len() {
                                    return Err("overflow in deflate code lengths".into());
                                }
                                all_lens[idx] = prev;
                                idx += 1;
                            }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            idx += rep;
                            if idx > all_lens.len() {
                                return Err("overflow in deflate zero run".into());
                            }
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            idx += rep;
                            if idx > all_lens.len() {
                                return Err("overflow in deflate long zero run".into());
                            }
                        }
                        _ => return Err("invalid code length symbol".into()),
                    }
                }
                (
                    HuffTable::build(&all_lens[..hlit])?,
                    HuffTable::build(&all_lens[hlit..])?,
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
                    if li >= LEN_BASE.len() {
                        return Err("invalid deflate length symbol".into());
                    }
                    let length = LEN_BASE[li] as usize
                        + if LEN_EXTRA[li] > 0 {
                            br.read_bits(LEN_EXTRA[li] as u32)? as usize
                        } else {
                            0
                        };
                    let di = dist_tbl.decode(&mut br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("invalid deflate distance symbol".into());
                    }
                    let dist = DIST_BASE[di] as usize
                        + if DIST_EXTRA[di] > 0 {
                            br.read_bits(DIST_EXTRA[di] as u32)? as usize
                        } else {
                            0
                        };
                    if dist == 0 || dist > out.len() {
                        return Err("invalid deflate back-reference distance".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("invalid deflate block type 3".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    Ok(br.bytes_consumed())
}

//! Zero-dependency RFC 1951 (DEFLATE) + RFC 1952 (GZIP) reader with plain-file and stdin passthrough.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub fn read_file_or_stdin(path: &str) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    if path == "-" {
        io::stdin()
            .read_to_end(&mut raw)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
    } else {
        let mut f = File::open(Path::new(path))
            .map_err(|e| format!("failed to open '{path}': {e}"))?;
        f.read_to_end(&mut raw)
            .map_err(|e| format!("failed to read '{path}': {e}"))?;
    }
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        decompress_gzip(&raw).map_err(|e| format!("gzip decompression failed for '{path}': {e}"))
    } else {
        Ok(raw)
    }
}

pub fn decompress_gzip(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(src.len().saturating_mul(3));
    let mut pos = 0usize;
    while pos < src.len() {
        if src.len() - pos < 10 || src[pos] != 0x1f || src[pos + 1] != 0x8b {
            return Err("invalid gzip magic header".into());
        }
        if src[pos + 2] != 8 {
            return Err(format!("unsupported gzip method {}", src[pos + 2]));
        }
        let flg = src[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if pos + 2 > src.len() {
                return Err("truncated gzip FEXTRA".into());
            }
            let xlen = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if flg & 0x08 != 0 {
            while pos < src.len() && src[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 0x10 != 0 {
            while pos < src.len() && src[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 0x02 != 0 {
            pos += 2;
        }
        if pos > src.len() {
            return Err("truncated gzip header".into());
        }

        let start_out = out.len();
        let consumed = inflate_deflate(&src[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > src.len() {
            return Err("truncated gzip trailer".into());
        }
        let expected_crc = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        let expected_isize =
            u32::from_le_bytes([src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]]);
        pos += 8;

        let got_isize = (out.len() - start_out) as u32;
        if got_isize != expected_isize {
            return Err(format!(
                "gzip ISIZE mismatch: expected {expected_isize}, got {got_isize}"
            ));
        }
        let got_crc = crc32(&out[start_out..]);
        if got_crc != expected_crc {
            return Err(format!(
                "gzip CRC32 mismatch: expected {expected_crc:#010x}, got {got_crc:#010x}"
            ));
        }
    }
    Ok(out)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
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
    fn fill(&mut self, need: u32) {
        while self.bit_cnt < need && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            return Err("unexpected EOF in deflate stream".into());
        }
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

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt as usize / 8)
    }
}

struct HuffTable {
    max_bits: u32,
    table: Vec<(u16, u8)>, // (symbol, bit_len)
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut bl_count = [0u32; 16];
        let mut max_bits = 0u32;
        for &l in lengths {
            if l > 15 {
                return Err("huffman code length > 15".into());
            }
            if l > 0 {
                bl_count[l as usize] += 1;
                if l as u32 > max_bits {
                    max_bits = l as u32;
                }
            }
        }
        if max_bits == 0 {
            return Ok(Self {
                max_bits: 1,
                table: vec![(0, 0); 2],
            });
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        let size = 1usize << max_bits;
        let mut table = vec![(0u16, 0u8); size];
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            // Reverse bits of c (len bits)
            let mut rev = 0usize;
            for i in 0..len {
                if (c >> (len - 1 - i)) & 1 != 0 {
                    rev |= 1usize << i;
                }
            }
            let step = 1usize << len;
            let mut idx = rev;
            while idx < size {
                table[idx] = (sym as u16, len);
                idx += step;
            }
        }
        Ok(Self { max_bits, table })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        br.fill(self.max_bits);
        let mask = (1u64 << self.max_bits) - 1;
        let idx = (br.bit_buf & mask) as usize;
        let (sym, len) = self.table[idx];
        if len == 0 || br.bit_cnt < len as u32 {
            return Err("invalid huffman code in deflate stream".into());
        }
        br.bit_buf >>= len;
        br.bit_cnt -= len as u32;
        Ok(sym)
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

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut ll = [0u8; 288];
    for x in &mut ll[0..=143] {
        *x = 8;
    }
    for x in &mut ll[144..=255] {
        *x = 9;
    }
    for x in &mut ll[256..=279] {
        *x = 7;
    }
    for x in &mut ll[280..=287] {
        *x = 8;
    }
    let dl = [5u8; 32];
    (
        HuffTable::build(&ll).unwrap(),
        HuffTable::build(&dl).unwrap(),
    )
}

fn inflate_deflate(src: &[u8], out: &mut Vec<u8>) -> Result<usize, String> {
    let mut br = BitReader::new(src);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err("stored block LEN/NLEN mismatch".into());
                }
                let start = br.bytes_consumed();
                let end = start + len as usize;
                if end > src.len() {
                    return Err("truncated stored deflate block".into());
                }
                out.extend_from_slice(&src[start..end]);
                br.byte_pos = end;
                br.bit_buf = 0;
                br.bit_cnt = 0;
            }
            1 | 2 => {
                let (ll_tab, d_tab) = if btype == 1 {
                    fixed_tables()
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::build(&cl)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tab.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens
                                    .last()
                                    .ok_or_else(|| "repeat code 16 at start".to_string())?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => return Err("invalid code length symbol".into()),
                        }
                    }
                    if lens.len() != total {
                        return Err("dynamic huffman code length overflow".into());
                    }
                    (
                        HuffTable::build(&lens[..hlit])?,
                        HuffTable::build(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = ll_tab.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= LEN_BASE.len() {
                            return Err("invalid deflate length symbol".into());
                        }
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = d_tab.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            return Err("invalid deflate distance symbol".into());
                        }
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("deflate back-reference out of range".into());
                        }
                        let mut rem = length;
                        while rem > 0 {
                            let start = out.len() - dist;
                            let chunk = rem.min(dist);
                            out.reserve(chunk);
                            for k in 0..chunk {
                                let b = out[start + k];
                                out.push(b);
                            }
                            rem -= chunk;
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

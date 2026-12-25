//! Zero-dependency RFC 1952 (GZIP) + RFC 1951 (DEFLATE) decompressor.
//! Supports concatenated multi-member gzip streams (including BGZF).

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub fn read_file_maybe_gzip(path: &Path) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    if raw.len() >= 2 && raw[0] == 0x1F && raw[1] == 0x8B {
        decompress_gzip(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    } else {
        Ok(raw)
    }
}

pub fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 18 > data.len() {
            return Err("Truncated gzip member".to_string());
        }
        if data[pos] != 0x1F || data[pos + 1] != 0x8B {
            return Err("Invalid gzip magic".to_string());
        }
        if data[pos + 2] != 8 {
            return Err(format!("Unsupported gzip compression method: {}", data[pos + 2]));
        }
        let flg = data[pos + 3];
        pos += 10;
        if flg & 0x04 != 0 {
            if pos + 2 > data.len() {
                return Err("Truncated gzip FEXTRA length".to_string());
            }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
            if pos > data.len() {
                return Err("Truncated gzip FEXTRA payload".to_string());
            }
        }
        if flg & 0x08 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
            if pos > data.len() {
                return Err("Truncated gzip FNAME".to_string());
            }
        }
        if flg & 0x10 != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
            if pos > data.len() {
                return Err("Truncated gzip FCOMMENT".to_string());
            }
        }
        if flg & 0x02 != 0 {
            pos += 2;
            if pos > data.len() {
                return Err("Truncated gzip FHCRC".to_string());
            }
        }

        let out_start = out.len();
        let consumed = inflate_deflate(&data[pos..], &mut out)?;
        pos += consumed;
        if pos + 8 > data.len() {
            return Err("Truncated gzip trailer".to_string());
        }
        let expected_crc = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expected_isize = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;

        let actual_crc = crc32(&out[out_start..]);
        let actual_isize = ((out.len() - out_start) & 0xFFFF_FFFF) as u32;
        if actual_crc != expected_crc {
            return Err(format!(
                "Gzip CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ));
        }
        if actual_isize != expected_isize {
            return Err(format!(
                "Gzip ISIZE mismatch: expected {expected_isize}, got {actual_isize}"
            ));
        }
    }
    Ok(out)
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

struct BitReader<'a> {
    src: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, need: u32) -> Result<(), String> {
        while self.bit_cnt < need {
            if self.byte_pos >= self.src.len() {
                return Err("Unexpected EOF in deflate stream".to_string());
            }
            self.bit_buf |= (self.src[self.byte_pos] as u64) << self.bit_cnt;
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
        self.fill(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt / 8) as usize
    }
}

const HUFF_FAST_BITS: usize = 9;
const HUFF_FAST_SIZE: usize = 1 << HUFF_FAST_BITS;

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
    /// Primary LSB-first lookup table: `(len << 16) | sym` when `len > 0`.
    fast: [u32; HUFF_FAST_SIZE],
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            if len as usize > 15 {
                return Err("Invalid Huffman code length > 15".to_string());
            }
            if len > 0 {
                counts[len as usize] += 1;
                if len as usize > max_bits {
                    max_bits = len as usize;
                }
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total = total.checked_add(counts[bits]).ok_or("Huffman symbol overflow")?;
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }
        let mut symbols = vec![0u16; total as usize];
        let mut fast = [0u32; HUFF_FAST_SIZE];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let len_u = len as usize;
                let idx = offsets[len_u] as usize;
                offsets[len_u] += 1;
                symbols[idx] = sym as u16;

                let c = next_code[len_u];
                next_code[len_u] = c + 1;
                if len_u <= HUFF_FAST_BITS {
                    let rev = (c.reverse_bits()) >> (32 - len_u);
                    let entry = ((len as u32) << 16) | (sym as u32);
                    let step = 1usize << len_u;
                    let mut p = rev as usize;
                    while p < HUFF_FAST_SIZE {
                        fast[p] = entry;
                        p += step;
                    }
                }
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_bits,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if br.bit_cnt < HUFF_FAST_BITS as u32 {
            while br.bit_cnt < 15 && br.byte_pos < br.src.len() {
                br.bit_buf |= (br.src[br.byte_pos] as u64) << br.bit_cnt;
                br.byte_pos += 1;
                br.bit_cnt += 8;
            }
        }
        let entry = self.fast[(br.bit_buf as usize) & (HUFF_FAST_SIZE - 1)];
        let fast_len = entry >> 16;
        if fast_len != 0 && fast_len <= br.bit_cnt {
            br.bit_buf >>= fast_len;
            br.bit_cnt -= fast_len;
            return Ok((entry & 0xFFFF) as u16);
        }

        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("Invalid Huffman code in deflate stream".to_string())
    }
}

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
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit_lens = [0u8; 288];
    for x in &mut lit_lens[0..144] {
        *x = 8;
    }
    for x in &mut lit_lens[144..256] {
        *x = 9;
    }
    for x in &mut lit_lens[256..280] {
        *x = 7;
    }
    for x in &mut lit_lens[280..288] {
        *x = 8;
    }
    let dist_lens = [5u8; 32];
    (
        HuffTable::build(&lit_lens).unwrap(),
        HuffTable::build(&dist_lens).unwrap(),
    )
}

fn inflate_deflate(src: &[u8], out: &mut Vec<u8>) -> Result<usize, String> {
    let mut br = BitReader::new(src);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err("Stored deflate block LEN/NLEN mismatch".to_string());
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    fixed_tables()
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for idx in 0..hclen {
                        cl_lens[CL_ORDER[idx]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::build(&cl_lens)?;
                    let mut lens = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let sym = cl_tbl.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or("Repeat with no previous length")?;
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
                            _ => return Err("Invalid code-length symbol".to_string()),
                        }
                    }
                    if lens.len() != hlit + hdist {
                        return Err("Dynamic Huffman length overshoot".to_string());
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
                        let lidx = (sym - 257) as usize;
                        if lidx >= LEN_BASE.len() {
                            return Err(format!("Invalid length symbol: {sym}"));
                        }
                        let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                        let dsym = dist_tbl.decode(&mut br)? as usize;
                        if dsym >= DIST_BASE.len() {
                            return Err(format!("Invalid distance symbol: {dsym}"));
                        }
                        let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("Deflate back-reference out of bounds".to_string());
                        }
                        let start = out.len() - dist;
                        if dist >= length {
                            out.extend_from_within(start..start + length);
                        } else {
                            out.reserve(length);
                            for k in 0..length {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err("Invalid deflate block type 3".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    Ok(br.bytes_consumed())
}

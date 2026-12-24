//! Clean-room pure-Rust RFC 1952/1951 GZIP/DEFLATE decompressor and
//! RFC 1952 / SAMtools BGZF writer (zero external crates, zero libz link).

use std::io::{self, Write};

/// Compute standard IEEE 802.3 CRC-32 (used by GZIP & BGZF).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Returns true if bytes begin with the GZIP magic header (0x1f 0x8b).
pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.fill();
            if self.bit_cnt < n {
                return Err("truncated deflate bitstream".into());
            }
        }
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        self.align_byte();
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if self.pos + n > self.data.len() {
            return Err("truncated stored deflate block".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn byte_pos(&self) -> usize {
        self.pos - (self.bit_cnt / 8) as usize
    }
}

struct HuffTable {
    max_bits: u32,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &len in lengths {
            if len > 15 {
                return Err("invalid huffman code length > 15".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
                if (len as u32) > max_bits {
                    max_bits = len as u32;
                }
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for b in 1..=15 {
            offsets[b] = total;
            total += counts[b];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                offsets[len as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self {
            max_bits,
            counts,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_bits as usize {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid huffman code in deflate stream".into())
    }
}

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit_len = [0u8; 288];
    for i in 0..=143 {
        lit_len[i] = 8;
    }
    for i in 144..=255 {
        lit_len[i] = 9;
    }
    for i in 256..=279 {
        lit_len[i] = 7;
    }
    for i in 280..=287 {
        lit_len[i] = 8;
    }
    let dist_len = [5u8; 32];
    (
        HuffTable::build(&lit_len).unwrap(),
        HuffTable::build(&dist_len).unwrap(),
    )
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn decode_huffman_block(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffTable,
    dist_tbl: &HuffTable,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let sym = lit_tbl.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= LEN_BASE.len() {
                return Err("invalid length symbol in deflate".into());
            }
            let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx])? as usize;
            let dsym = dist_tbl.decode(br)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err("invalid distance symbol in deflate".into());
            }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym])? as usize;
            if dist == 0 || dist > out.len() {
                return Err("invalid back-reference distance in deflate".into());
            }
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
}

/// Decompresses single-member or multi-member (including BGZF) GZIP byte stream.
pub fn decompress_gzip(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len().saturating_mul(3));
    let mut pos = 0usize;

    while pos < input.len() {
        if pos + 18 > input.len() {
            return Err("truncated gzip header".into());
        }
        if input[pos] != 0x1f || input[pos + 1] != 0x8b || input[pos + 2] != 8 {
            return Err("invalid gzip magic/method".into());
        }
        let flg = input[pos + 3];
        pos += 10;
        if (flg & 0x04) != 0 {
            if pos + 2 > input.len() {
                return Err("truncated gzip FEXTRA".into());
            }
            let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if (flg & 0x08) != 0 {
            while pos < input.len() && input[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if (flg & 0x10) != 0 {
            while pos < input.len() && input[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if (flg & 0x02) != 0 {
            pos += 2;
        }
        if pos > input.len() {
            return Err("truncated gzip header fields".into());
        }

        let member_start = out.len();
        let mut br = BitReader::new(input, pos);
        let (fixed_lit, fixed_dist) = fixed_tables();

        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    let hdr = br.read_aligned_bytes(4)?;
                    let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                    let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                    if (len as u16) != !nlen {
                        return Err("corrupt stored deflate block length".into());
                    }
                    let raw = br.read_aligned_bytes(len)?;
                    out.extend_from_slice(raw);
                }
                1 => {
                    decode_huffman_block(&mut br, &fixed_lit, &fixed_dist, &mut out)?;
                }
                2 => {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CODE_LEN_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::build(&cl_lens)?;
                    let mut lengths = Vec::with_capacity(hlit + hdist);
                    while lengths.len() < hlit + hdist {
                        let s = cl_tbl.decode(&mut br)?;
                        match s {
                            0..=15 => lengths.push(s as u8),
                            16 => {
                                let rep = br.read_bits(2)? as usize + 3;
                                let prev = *lengths
                                    .last()
                                    .ok_or_else(|| "invalid repeat in deflate code lengths".to_string())?;
                                for _ in 0..rep {
                                    lengths.push(prev);
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            _ => return Err("invalid code length symbol".into()),
                        }
                    }
                    let lit_tbl = HuffTable::build(&lengths[..hlit])?;
                    let dist_tbl = HuffTable::build(&lengths[hlit..hlit + hdist])?;
                    decode_huffman_block(&mut br, &lit_tbl, &dist_tbl, &mut out)?;
                }
                _ => return Err("invalid deflate block type".into()),
            }
            if bfinal != 0 {
                break;
            }
        }
        br.align_byte();
        pos = br.byte_pos();
        if pos + 8 > input.len() {
            return Err("truncated gzip trailer".into());
        }
        let expected_crc = u32::from_le_bytes([
            input[pos],
            input[pos + 1],
            input[pos + 2],
            input[pos + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            input[pos + 4],
            input[pos + 5],
            input[pos + 6],
            input[pos + 7],
        ]);
        let actual_crc = crc32(&out[member_start..]);
        let actual_isize = (out.len() - member_start) as u32;
        if actual_crc != expected_crc || actual_isize != expected_isize {
            return Err("gzip CRC32/ISIZE checksum mismatch".into());
        }
        pos += 8;
    }

    Ok(out)
}

/// Write a valid SAMtools BGZF block (RFC 1952 + BC subfield) using stored deflate blocks.
/// Completely spec-compliant for BAM output with zero external zlib dependency.
pub struct BgzfWriter<W: Write> {
    inner: W,
    buf: Vec<u8>,
}

impl<W: Write> BgzfWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            buf: Vec::with_capacity(65280),
        }
    }

    pub fn write_all_raw(&mut self, mut data: &[u8]) -> io::Result<()> {
        const MAX_BLOCK: usize = 65000;
        while !data.is_empty() {
            let space = MAX_BLOCK - self.buf.len();
            let take = space.min(data.len());
            self.buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.buf.len() >= MAX_BLOCK {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        write_bgzf_block(&mut self.inner, &self.buf)?;
        self.buf.clear();
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<W> {
        self.flush_block()?;
        // Standard 28-byte empty BGZF EOF marker
        const BGZF_EOF: [u8; 28] = [
            0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43,
            0x02, 0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        self.inner.write_all(&BGZF_EOF)?;
        self.inner.flush()?;
        Ok(self.inner)
    }
}

fn write_bgzf_block<W: Write>(w: &mut W, payload: &[u8]) -> io::Result<()> {
    // BGZF header (18 bytes) + stored deflate (5 + payload.len()) + trailer (8 bytes)
    let len = payload.len() as u16;
    let nlen = !len;
    let bsize = (18 + 5 + payload.len() + 8 - 1) as u16;
    let mut hdr = [0u8; 23];
    hdr[0] = 0x1f;
    hdr[1] = 0x8b;
    hdr[2] = 0x08;
    hdr[3] = 0x04; // FEXTRA
    hdr[9] = 0xff; // OS unknown
    hdr[10] = 0x06; // XLEN = 6
    hdr[11] = 0x00;
    hdr[12] = b'B';
    hdr[13] = b'C';
    hdr[14] = 0x02; // SLEN = 2
    hdr[15] = 0x00;
    hdr[16..18].copy_from_slice(&bsize.to_le_bytes());
    // Stored deflate block header (BFINAL=1, BTYPE=00)
    hdr[18] = 0x01;
    hdr[19..21].copy_from_slice(&len.to_le_bytes());
    hdr[21..23].copy_from_slice(&nlen.to_le_bytes());
    w.write_all(&hdr)?;
    w.write_all(payload)?;
    let crc = crc32(payload);
    let isize = payload.len() as u32;
    w.write_all(&crc.to_le_bytes())?;
    w.write_all(&isize.to_le_bytes())?;
    Ok(())
}

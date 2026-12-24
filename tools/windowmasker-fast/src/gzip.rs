//! Zero-dependency RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor.

use std::io;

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

    #[inline(always)]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if self.bit_cnt < n {
            self.fill();
            if self.bit_cnt < n {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated DEFLATE stream",
                ));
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

    fn read_u16_aligned(&mut self) -> io::Result<u16> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn byte_pos(&self) -> usize {
        self.pos - (self.bit_cnt as usize / 8)
    }
}

const MAX_BITS: usize = 15;

struct HuffTable {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &l in lengths {
            if (l as usize) > MAX_BITS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid Huffman length",
                ));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for bits in 1..=MAX_BITS {
            offsets[bits] = total;
            total = total.wrapping_add(counts[bits]);
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for bits in 1..=MAX_BITS {
            code |= br.read_bits(1)? as i32;
            let cnt = self.counts[bits] as i32;
            if code - cnt < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Huffman code in DEFLATE stream",
        ))
    }
}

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
    let dist = [5u8; 32];
    (
        HuffTable::build(&ll).unwrap(),
        HuffTable::build(&dist).unwrap(),
    )
}

fn read_dynamic_tables(br: &mut BitReader<'_>) -> io::Result<(HuffTable, HuffTable)> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid dynamic header",
        ));
    }
    let mut cl_lens = [0u8; 19];
    for &idx in ORDER.iter().take(hclen) {
        cl_lens[idx] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::build(&cl_lens)?;
    let mut lens = Vec::with_capacity(hlit + hdist);
    while lens.len() < hlit + hdist {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let prev = *lens.last().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "repeat length without previous")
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
    if lens.len() != hlit + hdist {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "overlong code length table",
        ));
    }
    Ok((
        HuffTable::build(&lens[..hlit])?,
        HuffTable::build(&lens[hlit..])?,
    ))
}

fn inflate_stream(data: &[u8], start: usize, out: &mut Vec<u8>) -> io::Result<usize> {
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

    let mut br = BitReader::new(data, start);
    let mut fixed_cache: Option<(HuffTable, HuffTable)> = None;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "stored block len mismatch",
                    ));
                }
                let p = br.byte_pos();
                if p + len > data.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated stored block",
                    ));
                }
                out.extend_from_slice(&data[p..p + len]);
                br = BitReader::new(data, p + len);
            }
            1 | 2 => {
                let (ll_ref, dist_ref);
                let dyn_pair;
                if btype == 1 {
                    if fixed_cache.is_none() {
                        fixed_cache = Some(fixed_tables());
                    }
                    let pair = fixed_cache.as_ref().unwrap();
                    ll_ref = &pair.0;
                    dist_ref = &pair.1;
                } else {
                    dyn_pair = read_dynamic_tables(&mut br)?;
                    ll_ref = &dyn_pair.0;
                    dist_ref = &dyn_pair.1;
                }
                loop {
                    let sym = ll_ref.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= 29 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid length code",
                            ));
                        }
                        let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let didx = dist_ref.decode(&mut br)? as usize;
                        if didx >= 30 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid dist code",
                            ));
                        }
                        let dist = DIST_BASE[didx] + br.read_bits(DIST_EXTRA[didx])? as usize;
                        if dist > out.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "distance before start",
                            ));
                        }
                        let src_start = out.len() - dist;
                        if dist >= length {
                            out.reserve(length);
                            for j in 0..length {
                                let b = out[src_start + j];
                                out.push(b);
                            }
                        } else {
                            for j in 0..length {
                                let b = out[src_start + (j % dist)];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "reserved DEFLATE block type",
                ));
            }
        }
        if bfinal != 0 {
            break;
        }
    }

    br.align_byte();
    Ok(br.byte_pos())
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b
}

pub fn decompress_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 18 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip magic",
            ));
        }
        if data[pos + 2] != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported gzip compression method",
            ));
        }
        let flg = data[pos + 3];
        pos += 10;
        if (flg & 0x04) != 0 {
            if pos + 2 > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated FEXTRA",
                ));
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
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated gzip header",
            ));
        }
        let member_start = out.len();
        pos = inflate_stream(data, pos, &mut out)?;
        if pos + 8 > data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated gzip trailer",
            ));
        }
        let expected_crc =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let expected_isize =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;
        let member = &out[member_start..];
        if (member.len() as u32) != expected_isize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip ISIZE mismatch",
            ));
        }
        if crc32(member) != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip CRC32 mismatch",
            ));
        }
    }
    Ok(out)
}

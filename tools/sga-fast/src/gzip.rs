use std::io;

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

#[inline]
pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1F && data[1] == 0x8B
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
        }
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
        if self.bits < n {
            self.fill();
            if self.bits < n {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip stream"));
            }
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        let val = (self.buf as u32) & mask;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    #[inline]
    fn read_aligned_bytes(&mut self, n: usize) -> io::Result<Vec<u8>> {
        self.align_byte();
        let mut out = Vec::with_capacity(n);
        while self.bits >= 8 && out.len() < n {
            out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
        let rem = n - out.len();
        if rem > 0 {
            if self.pos + rem > self.data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip block"));
            }
            out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
            self.pos += rem;
        }
        Ok(out)
    }

    #[inline]
    fn byte_pos(&self) -> usize {
        self.pos - (self.bits as usize / 8)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Huffman code length"));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..=15 {
            offsets[bits] = sum;
            sum = sum.wrapping_add(counts[bits]);
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15usize {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let si = (index + (code - first)) as usize;
                if si >= self.symbols.len() {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt Huffman symbol"));
                }
                return Ok(self.symbols[si]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Huffman code"))
    }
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
const CODE_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit = [0u8; 288];
    for b in &mut lit[0..144] {
        *b = 8;
    }
    for b in &mut lit[144..256] {
        *b = 9;
    }
    for b in &mut lit[256..280] {
        *b = 7;
    }
    for b in &mut lit[280..288] {
        *b = 8;
    }
    let dist = [5u8; 32];
    (
        HuffTable::from_lengths(&lit).unwrap(),
        HuffTable::from_lengths(&dist).unwrap(),
    )
}

fn inflate_codes(
    br: &mut BitReader<'_>,
    lit_tab: &HuffTable,
    dist_tab: &HuffTable,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    loop {
        let sym = lit_tab.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= 29 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid length symbol"));
            }
            let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
            let dsym = dist_tab.decode(br)? as usize;
            if dsym >= 30 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid distance symbol"));
            }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
            if dist == 0 || dist > out.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid back-reference distance"));
            }
            let start = out.len() - dist;
            for i in 0..length {
                let b = out[start + i];
                out.push(b);
            }
        }
    }
    Ok(())
}

pub fn decompress_gzip(input: &[u8]) -> io::Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(input.len().saturating_mul(3));

    while pos < input.len() {
        if pos + 18 > input.len() || input[pos] != 0x1F || input[pos + 1] != 0x8B {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"));
        }
        if input[pos + 2] != 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported gzip compression method"));
        }
        let flg = input[pos + 3];
        pos += 10;
        if flg & 4 != 0 {
            if pos + 2 > input.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip extra field"));
            }
            let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if flg & 8 != 0 {
            while pos < input.len() && input[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 16 != 0 {
            while pos < input.len() && input[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        if flg & 2 != 0 {
            pos += 2;
        }
        if pos > input.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip header"));
        }

        let mut br = BitReader::new(input, pos);
        let (fix_lit, fix_dist) = fixed_tables();
        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    let hdr = br.read_aligned_bytes(4)?;
                    let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                    let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                    if (len ^ 0xFFFF) != nlen {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt stored block length"));
                    }
                    let blk = br.read_aligned_bytes(len)?;
                    out.extend_from_slice(&blk);
                }
                1 => {
                    inflate_codes(&mut br, &fix_lit, &fix_dist, &mut out)?;
                }
                2 => {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut clen = [0u8; 19];
                    for i in 0..hclen {
                        clen[CODE_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&clen)?;
                    let mut lengths = vec![0u8; hlit + hdist];
                    let mut idx = 0usize;
                    while idx < lengths.len() {
                        let sym = cl_tab.decode(&mut br)? as usize;
                        if sym < 16 {
                            lengths[idx] = sym as u8;
                            idx += 1;
                        } else if sym == 16 {
                            if idx == 0 {
                                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid repeat code"));
                            }
                            let rep = br.read_bits(2)? as usize + 3;
                            let val = lengths[idx - 1];
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    break;
                                }
                                lengths[idx] = val;
                                idx += 1;
                            }
                        } else if sym == 17 {
                            let rep = br.read_bits(3)? as usize + 3;
                            idx += rep;
                        } else if sym == 18 {
                            let rep = br.read_bits(7)? as usize + 11;
                            idx += rep;
                        } else {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid code length symbol"));
                        }
                    }
                    let lit_tab = HuffTable::from_lengths(&lengths[..hlit])?;
                    let dist_tab = HuffTable::from_lengths(&lengths[hlit..])?;
                    inflate_codes(&mut br, &lit_tab, &dist_tab, &mut out)?;
                }
                _ => {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate block type"));
                }
            }
            if bfinal != 0 {
                break;
            }
        }
        br.align_byte();
        pos = br.byte_pos();
        if pos + 8 > input.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip trailer"));
        }
        pos += 8;
    }

    Ok(out)
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits_lsb(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn write_bits_msb(&mut self, val: u32, n: u32) {
        let mut rev = 0u32;
        for i in 0..n {
            if (val >> (n - 1 - i)) & 1 != 0 {
                rev |= 1 << i;
            }
        }
        self.write_bits_lsb(rev, n);
    }

    fn flush_byte(&mut self) {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
    }
}

#[inline]
fn write_fixed_lit(bw: &mut BitWriter, sym: u16) {
    if sym < 144 {
        bw.write_bits_msb(0x30 + sym as u32, 8);
    } else if sym < 256 {
        bw.write_bits_msb(0x190 + (sym as u32 - 144), 9);
    } else if sym < 280 {
        bw.write_bits_msb(sym as u32 - 256, 7);
    } else {
        bw.write_bits_msb(0xC0 + (sym as u32 - 280), 8);
    }
}

#[inline]
fn write_match(bw: &mut BitWriter, length: usize, dist: usize) {
    let mut lcode = 28usize;
    for i in 0..28 {
        if length < LEN_BASE[i + 1] as usize {
            lcode = i;
            break;
        }
    }
    write_fixed_lit(bw, 257 + lcode as u16);
    if LEN_EXTRA[lcode] > 0 {
        bw.write_bits_lsb((length - LEN_BASE[lcode] as usize) as u32, LEN_EXTRA[lcode] as u32);
    }

    let mut dcode = 29usize;
    for i in 0..29 {
        if dist < DIST_BASE[i + 1] as usize {
            dcode = i;
            break;
        }
    }
    bw.write_bits_msb(dcode as u32, 5);
    if DIST_EXTRA[dcode] > 0 {
        bw.write_bits_lsb((dist - DIST_BASE[dcode] as usize) as u32, DIST_EXTRA[dcode] as u32);
    }
}

pub fn compress_gzip(input: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(input.len() / 2 + 64);
    bw.out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03]);

    bw.write_bits_lsb(1, 1); // BFINAL
    bw.write_bits_lsb(1, 2); // BTYPE = fixed Huffman

    const HASH_BITS: usize = 15;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut head = vec![u32::MAX; HASH_SIZE];
    let n = input.len();
    let mut i = 0usize;

    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 4 <= n {
            let v = u32::from_le_bytes([input[i], input[i + 1], input[i + 2], input[i + 3]]);
            let h = ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS)) as usize;
            let cand = head[h];
            head[h] = i as u32;
            if cand != u32::MAX {
                let dist = i - cand as usize;
                if dist > 0 && dist <= 32768 {
                    let max_l = (n - i).min(258);
                    let s = cand as usize;
                    let mut l = 0usize;
                    while l + 8 <= max_l
                        && input[s + l..s + l + 8] == input[i + l..i + l + 8]
                    {
                        l += 8;
                    }
                    while l < max_l && input[s + l] == input[i + l] {
                        l += 1;
                    }
                    if l >= 4 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 4 {
            write_match(&mut bw, best_len, best_dist);
            let end = (i + best_len).min(n.saturating_sub(4));
            for j in (i + 1)..=end {
                let v = u32::from_le_bytes([input[j], input[j + 1], input[j + 2], input[j + 3]]);
                let h = ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS)) as usize;
                head[h] = j as u32;
            }
            i += best_len;
        } else {
            write_fixed_lit(&mut bw, input[i] as u16);
            i += 1;
        }
    }
    write_fixed_lit(&mut bw, 256);
    bw.flush_byte();

    let crc = crc32(input);
    let isize = (input.len() as u32).to_le_bytes();
    bw.out.extend_from_slice(&crc.to_le_bytes());
    bw.out.extend_from_slice(&isize);
    bw.out
}

pub fn read_maybe_gzip(path: &str) -> io::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if is_gzip(&raw) {
        decompress_gzip(&raw)
    } else {
        Ok(raw)
    }
}

pub fn write_maybe_gzip(path: &str, data: &[u8]) -> io::Result<()> {
    if path.ends_with(".gz") {
        let gz = compress_gzip(data);
        std::fs::write(path, gz)
    } else {
        std::fs::write(path, data)
    }
}

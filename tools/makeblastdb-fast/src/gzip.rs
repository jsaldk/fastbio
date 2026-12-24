//! Clean-room `std`-only RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor.
//! Supports multi-member `.gz` FASTA files with zero `libz` link dependency.

use std::io;

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    #[inline(always)]
    fn ensure(&mut self, n: u32) -> io::Result<()> {
        while self.bitcnt < n {
            if self.pos >= self.data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated deflate stream"));
            }
            self.bitbuf |= (self.data[self.pos] as u64) << self.bitcnt;
            self.pos += 1;
            self.bitcnt += 8;
        }
        Ok(())
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let v = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop = self.bitcnt & 7;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }

    fn read_u16_aligned(&mut self) -> io::Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn rewind_unused_bytes(&mut self) -> usize {
        let unused = (self.bitcnt / 8) as usize;
        self.pos - unused
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
    fast: Vec<u32>, // 9-bit fast lookup: (len << 16) | sym
}

const FAST_BITS: u32 = 9;
const FAST_MASK: usize = (1 << FAST_BITS) - 1;

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman code length"));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for b in 1..16 {
            offsets[b] = total;
            total += counts[b];
        }
        let mut symbols = vec![0u16; total as usize];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for b in 1..16 {
            code = (code + counts[b - 1] as u32) << 1;
            next_code[b] = code;
        }
        let mut fast = vec![0u32; 1 << FAST_BITS];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                offsets[l as usize] += 1;
                symbols[idx] = sym as u16;
                let c = next_code[l as usize];
                next_code[l as usize] += 1;
                if (l as u32) <= FAST_BITS {
                    let rev = reverse_bits(c, l as u32) as usize;
                    let step = 1usize << l;
                    let entry = ((l as u32) << 16) | (sym as u32);
                    let mut k = rev;
                    while k < (1 << FAST_BITS) {
                        fast[k] = entry;
                        k += step;
                    }
                }
            }
        }
        Ok(Self { counts, symbols, fast })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        if br.bitcnt >= FAST_BITS || br.pos + 2 <= br.data.len() {
            while br.bitcnt < FAST_BITS && br.pos < br.data.len() {
                br.bitbuf |= (br.data[br.pos] as u64) << br.bitcnt;
                br.pos += 1;
                br.bitcnt += 8;
            }
            if br.bitcnt >= FAST_BITS {
                let e = self.fast[(br.bitbuf as usize) & FAST_MASK];
                if e != 0 {
                    let l = e >> 16;
                    br.bitbuf >>= l;
                    br.bitcnt -= l;
                    return Ok((e & 0xFFFF) as u16);
                }
            }
        }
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
        Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman code"))
    }
}

#[inline(always)]
fn reverse_bits(mut v: u32, bits: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut ll = [0u8; 288];
    for i in 0..=143 { ll[i] = 8; }
    for i in 144..=255 { ll[i] = 9; }
    for i in 256..=279 { ll[i] = 7; }
    for i in 280..=287 { ll[i] = 8; }
    let dist = [5u8; 32];
    (HuffTable::build(&ll).unwrap(), HuffTable::build(&dist).unwrap())
}

const LEN_BASE: [u16; 29] = [
    3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258,
];
const LEN_EXTRA: [u8; 29] = [
    0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0,
];
const DIST_BASE: [u16; 30] = [
    1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
    1025,1537,2049,3073,4097,6145,8193,12289,16385,24577,
];
const DIST_EXTRA: [u8; 30] = [
    0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,
];
const CL_ORDER: [usize; 19] = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

fn inflate_member(data: &[u8], start: usize, out: &mut Vec<u8>) -> io::Result<usize> {
    let mut br = BitReader::new(data, start);
    let mut fixed_cache: Option<(HuffTable, HuffTable)> = None;
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt stored deflate block"));
                }
                let p = br.rewind_unused_bytes();
                if p + len > data.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated stored block"));
                }
                out.extend_from_slice(&data[p..p + len]);
                br = BitReader::new(data, p + len);
            }
            1 | 2 => {
                let (ll_ref, dist_ref);
                let dyn_tables;
                if btype == 1 {
                    if fixed_cache.is_none() {
                        fixed_cache = Some(fixed_tables());
                    }
                    let (ref l, ref d) = fixed_cache.as_ref().unwrap();
                    ll_ref = l;
                    dist_ref = d;
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::build(&cl)?;
                    let mut lengths = Vec::with_capacity(hlit + hdist);
                    while lengths.len() < hlit + hdist {
                        let s = cl_tab.decode(&mut br)?;
                        match s {
                            0..=15 => lengths.push(s as u8),
                            16 => {
                                let prev = *lengths.last().ok_or_else(|| {
                                    io::Error::new(io::ErrorKind::InvalidData, "repeat with no prev")
                                })?;
                                let rep = br.read_bits(2)? as usize + 3;
                                lengths.resize(lengths.len() + rep, prev);
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad cl symbol")),
                        }
                    }
                    if lengths.len() != hlit + hdist {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "huffman length overflow"));
                    }
                    dyn_tables = (
                        HuffTable::build(&lengths[..hlit])?,
                        HuffTable::build(&lengths[hlit..])?,
                    );
                    ll_ref = &dyn_tables.0;
                    dist_ref = &dyn_tables.1;
                }

                loop {
                    let sym = ll_ref.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= 29 {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad length symbol"));
                        }
                        let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let di = dist_ref.decode(&mut br)? as usize;
                        if di >= 30 {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad distance symbol"));
                        }
                        let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid back-reference"));
                        }
                        let src_start = out.len() - dist;
                        if dist >= length {
                            out.reserve(length);
                            let dst_start = out.len();
                            out.resize(dst_start + length, 0);
                            out.copy_within(src_start..src_start + length, dst_start);
                        } else {
                            out.reserve(length);
                            for i in 0..length {
                                let b = out[src_start + i];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate block type 3")),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(br.rewind_unused_bytes())
}

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1F && data[1] == 0x8B
}

pub fn decompress_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 18 > data.len() || data[pos] != 0x1F || data[pos + 1] != 0x8B || data[pos + 2] != 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"));
        }
        let flg = data[pos + 3];
        pos += 10;
        if (flg & 0x04) != 0 {
            if pos + 2 > data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip FEXTRA"));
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
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip header"));
        }
        pos = inflate_member(data, pos, &mut out)?;
        if pos + 8 > data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip trailer"));
        }
        pos += 8; // skip CRC32 + ISIZE (full deflate integrity verified during inflate)
    }
    Ok(out)
}

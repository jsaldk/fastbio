use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::OnceLock;

const fn make_crc_tables() -> [[u32; 256]; 4] {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320u32 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1usize;
    while k < 4 {
        let mut i = 0usize;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}

static CRC_TABLES: [[u32; 256]; 4] = make_crc_tables();

#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    let n = data.len();
    while i + 4 <= n {
        let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        crc ^= word;
        crc = CRC_TABLES[3][(crc & 0xFF) as usize]
            ^ CRC_TABLES[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC_TABLES[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC_TABLES[0][(crc >> 24) as usize];
        i += 4;
    }
    while i < n {
        crc = CRC_TABLES[0][((crc ^ data[i] as u32) & 0xFF) as usize] ^ (crc >> 8);
        i += 1;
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
    #[inline]
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn fill(&mut self) {
        if self.bits < 56 && self.pos + 8 <= self.data.len() {
            let b = &self.data[self.pos..self.pos + 8];
            let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            self.buf |= word << self.bits;
            let consumed = (63 - self.bits) >> 3;
            self.pos += consumed as usize;
            self.bits += consumed * 8;
        } else {
            while self.bits <= 56 && self.pos < self.data.len() {
                self.buf |= (self.data[self.pos] as u64) << self.bits;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if self.bits < n {
            self.fill();
            if self.bits < n {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip stream",
                ));
            }
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        let val = (self.buf as u32) & mask;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline(always)]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    #[inline]
    fn read_aligned_slice_into(&mut self, n: usize, dst: &mut Vec<u8>) -> io::Result<()> {
        self.align_byte();
        let mut remaining = n;
        while self.bits >= 8 && remaining > 0 {
            dst.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            if self.pos + remaining > self.data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip block",
                ));
            }
            dst.extend_from_slice(&self.data[self.pos..self.pos + remaining]);
            self.pos += remaining;
        }
        Ok(())
    }

    #[inline]
    fn byte_pos(&self) -> usize {
        self.pos - (self.bits as usize / 8)
    }
}

const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: usize = FAST_SIZE - 1;

#[inline]
const fn rev_bits(mut code: u32, len: u8) -> u32 {
    let mut rev = 0u32;
    let mut i = 0;
    while i < len {
        rev = (rev << 1) | (code & 1);
        code >>= 1;
        i += 1;
    }
    rev
}

struct HuffTable {
    fast: [u32; FAST_SIZE],
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid Huffman code length",
                ));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut next_code = [0u32; 16];
        let mut sum = 0u16;
        let mut code = 0u32;
        for bits in 1..=15usize {
            offsets[bits] = sum;
            sum = sum.wrapping_add(counts[bits]);
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }

        let mut fast = [0u32; FAST_SIZE];
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let lu = l as usize;
                let idx = offsets[lu] as usize;
                symbols[idx] = sym as u16;
                offsets[lu] += 1;

                let c = next_code[lu];
                next_code[lu] = c + 1;
                if l <= FAST_BITS as u8 {
                    let rev = rev_bits(c, l) as usize;
                    let step = 1usize << lu;
                    let entry = (sym as u32) | ((l as u32) << 16);
                    let mut p = rev;
                    while p < FAST_SIZE {
                        fast[p] = entry;
                        p += step;
                    }
                }
            }
        }
        Ok(Self {
            fast,
            counts,
            symbols,
        })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        if br.bits < FAST_BITS {
            br.fill();
        }
        let entry = self.fast[(br.buf as usize) & FAST_MASK];
        if entry != 0 {
            let len = entry >> 16;
            if len <= br.bits {
                br.buf >>= len;
                br.bits -= len;
                return Ok((entry & 0xFFFF) as u16);
            }
        }
        self.decode_slow(br)
    }

    #[cold]
    fn decode_slow(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15usize {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let si = (index + (code - first)) as usize;
                if si >= self.symbols.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt Huffman symbol",
                    ));
                }
                return Ok(self.symbols[si]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Huffman code",
        ))
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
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
const CODE_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

static FIXED_TABLES: OnceLock<(HuffTable, HuffTable)> = OnceLock::new();

fn fixed_tables() -> &'static (HuffTable, HuffTable) {
    FIXED_TABLES.get_or_init(|| {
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
    })
}

fn inflate_codes(
    br: &mut BitReader<'_>,
    lit_tab: &HuffTable,
    dist_tab: &HuffTable,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    let data = br.data;
    let data_len = data.len();
    let mut pos = br.pos;
    let mut buf = br.buf;
    let mut bits = br.bits;
    let lit_fast = &lit_tab.fast;
    let dist_fast = &dist_tab.fast;

    macro_rules! refill {
        () => {
            if bits < 56 && pos + 8 <= data_len {
                let b = &data[pos..pos + 8];
                let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                buf |= word << bits;
                let consumed = (63 - bits) >> 3;
                pos += consumed as usize;
                bits += consumed * 8;
            } else {
                while bits <= 56 && pos < data_len {
                    buf |= (data[pos] as u64) << bits;
                    pos += 1;
                    bits += 8;
                }
            }
        };
    }

    loop {
        if bits < 24 {
            refill!();
        }
        let lentry = lit_fast[(buf as usize) & FAST_MASK];
        let sym = if lentry != 0 && (lentry >> 16) <= bits {
            let len = lentry >> 16;
            buf >>= len;
            bits -= len;
            (lentry & 0xFFFF) as u16
        } else {
            br.pos = pos;
            br.buf = buf;
            br.bits = bits;
            let s = lit_tab.decode_slow(br)?;
            pos = br.pos;
            buf = br.buf;
            bits = br.bits;
            s
        };
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= 29 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid length symbol",
                ));
            }
            let lextra = LEN_EXTRA[lidx] as u32;
            let mut length = LEN_BASE[lidx] as usize;
            if lextra > 0 {
                if bits < lextra {
                    refill!();
                    if bits < lextra {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated gzip stream",
                        ));
                    }
                }
                length += (buf as usize) & ((1usize << lextra) - 1);
                buf >>= lextra;
                bits -= lextra;
            }

            if bits < 28 {
                refill!();
            }
            let dentry = dist_fast[(buf as usize) & FAST_MASK];
            let dsym = if dentry != 0 && (dentry >> 16) <= bits {
                let len = dentry >> 16;
                buf >>= len;
                bits -= len;
                (dentry & 0xFFFF) as usize
            } else {
                br.pos = pos;
                br.buf = buf;
                br.bits = bits;
                let s = dist_tab.decode_slow(br)? as usize;
                pos = br.pos;
                buf = br.buf;
                bits = br.bits;
                s
            };
            if dsym >= 30 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid distance symbol",
                ));
            }
            let dextra = DIST_EXTRA[dsym] as u32;
            let mut dist = DIST_BASE[dsym] as usize;
            if dextra > 0 {
                if bits < dextra {
                    refill!();
                    if bits < dextra {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated gzip stream",
                        ));
                    }
                }
                dist += (buf as usize) & ((1usize << dextra) - 1);
                buf >>= dextra;
                bits -= dextra;
            }
            let out_len = out.len();
            if dist == 0 || dist > out_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid back-reference distance",
                ));
            }
            if dist >= length {
                let start = out_len - dist;
                out.extend_from_within(start..start + length);
            } else {
                out.reserve(length);
                let mut remaining = length;
                while remaining > 0 {
                    let step = remaining.min(dist);
                    let start = out.len() - dist;
                    out.extend_from_within(start..start + step);
                    remaining -= step;
                }
            }
        }
    }
    br.pos = pos;
    br.buf = buf;
    br.bits = bits;
    Ok(())
}

/// Parse one gzip member header starting at `pos`.
/// Returns `(payload_offset, optional_sg_member_total_len)`.
fn parse_gzip_header(input: &[u8], mut pos: usize) -> io::Result<(usize, Option<usize>)> {
    if pos + 18 > input.len() || input[pos] != 0x1F || input[pos + 1] != 0x8B {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid gzip header",
        ));
    }
    if input[pos + 2] != 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported gzip compression method",
        ));
    }
    let flg = input[pos + 3];
    pos += 10;
    let mut sg_len = None;
    if flg & 4 != 0 {
        if pos + 2 > input.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated gzip extra field",
            ));
        }
        let xlen = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
        pos += 2;
        if pos + xlen > input.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated gzip extra field body",
            ));
        }
        let end_extra = pos + xlen;
        let mut ep = pos;
        while ep + 4 <= end_extra {
            let si1 = input[ep];
            let si2 = input[ep + 1];
            let slen = u16::from_le_bytes([input[ep + 2], input[ep + 3]]) as usize;
            ep += 4;
            if ep + slen > end_extra {
                break;
            }
            if si1 == b'S' && si2 == b'G' && slen == 4 {
                let mlen = u32::from_le_bytes([
                    input[ep],
                    input[ep + 1],
                    input[ep + 2],
                    input[ep + 3],
                ]) as usize;
                if mlen >= 28 {
                    sg_len = Some(mlen);
                }
            }
            ep += slen;
        }
        pos = end_extra;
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
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated gzip header",
        ));
    }
    Ok((pos, sg_len))
}

fn inflate_member_into(input: &[u8], payload_pos: usize, out: &mut Vec<u8>) -> io::Result<usize> {
    let mut br = BitReader::new(input, payload_pos);
    let (fix_lit, fix_dist) = fixed_tables();
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let mut hdr = [0u8; 4];
                br.align_byte();
                let mut tmp = Vec::with_capacity(4);
                br.read_aligned_slice_into(4, &mut tmp)?;
                hdr.copy_from_slice(&tmp);
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt stored block length",
                    ));
                }
                br.read_aligned_slice_into(len, out)?;
            }
            1 => {
                inflate_codes(&mut br, fix_lit, fix_dist, out)?;
            }
            2 => {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut clen = [0u8; 19];
                for &co in &CODE_ORDER[..hclen] {
                    clen[co] = br.read_bits(3)? as u8;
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
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid repeat code",
                            ));
                        }
                        let rep = br.read_bits(2)? as usize + 3;
                        let val = lengths[idx - 1];
                        let end = (idx + rep).min(lengths.len());
                        lengths[idx..end].fill(val);
                        idx = end;
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        idx = (idx + rep).min(lengths.len());
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        idx = (idx + rep).min(lengths.len());
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid code length symbol",
                        ));
                    }
                }
                let lit_tab = HuffTable::from_lengths(&lengths[..hlit])?;
                let dist_tab = HuffTable::from_lengths(&lengths[hlit..])?;
                inflate_codes(&mut br, &lit_tab, &dist_tab, out)?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid deflate block type",
                ));
            }
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    let end_pos = br.byte_pos();
    if end_pos + 8 > input.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated gzip trailer",
        ));
    }
    Ok(end_pos + 8)
}

/// If the input consists entirely of RFC 1952 gzip members carrying our `SG` length subfield,
/// return `(member_slice, payload_offset_within_member, isize_hint)` for each member.
fn scan_sg_members(input: &[u8]) -> Option<Vec<(&[u8], usize, usize)>> {
    let mut members = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let (payload_abs, sg_len) = parse_gzip_header(input, pos).ok()?;
        let mlen = sg_len?;
        if pos + mlen > input.len() {
            return None;
        }
        let m = &input[pos..pos + mlen];
        let isize_hint = u32::from_le_bytes([
            m[mlen - 4],
            m[mlen - 3],
            m[mlen - 2],
            m[mlen - 1],
        ]) as usize;
        members.push((m, payload_abs - pos, isize_hint));
        pos += mlen;
    }
    if pos == input.len() && !members.is_empty() {
        Some(members)
    } else {
        None
    }
}

pub fn decompress_gzip(input: &[u8]) -> io::Result<Vec<u8>> {
    if let Some(members) = scan_sg_members(input) {
        let total_hint: usize = members.iter().map(|(_, _, sz)| *sz).sum();
        let mut out = Vec::with_capacity(total_hint);
        for (m, payload_off, _) in members {
            inflate_member_into(m, payload_off, &mut out)?;
        }
        return Ok(out);
    }

    let mut pos = 0usize;
    let mut out = Vec::with_capacity(input.len().saturating_mul(4));
    while pos < input.len() {
        let (payload_pos, _) = parse_gzip_header(input, pos)?;
        pos = inflate_member_into(input, payload_pos, &mut out)?;
    }
    Ok(out)
}

pub fn decompress_gzip_parallel(input: &[u8], threads: usize) -> io::Result<Vec<u8>> {
    if threads <= 1 {
        return decompress_gzip(input);
    }
    let Some(members) = scan_sg_members(input) else {
        return decompress_gzip(input);
    };
    if members.len() <= 1 {
        return decompress_gzip(input);
    }

    let n_threads = threads.min(members.len());
    let chunk = (members.len() + n_threads - 1) / n_threads;
    let mut parts: Vec<io::Result<Vec<u8>>> = Vec::with_capacity(n_threads);

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for slice in members.chunks(chunk) {
            handles.push(s.spawn(move || -> io::Result<Vec<u8>> {
                let cap: usize = slice.iter().map(|(_, _, sz)| *sz).sum();
                let mut local = Vec::with_capacity(cap);
                for &(m, payload_off, _) in slice {
                    inflate_member_into(m, payload_off, &mut local)?;
                }
                Ok(local)
            }));
        }
        for h in handles {
            parts.push(h.join().unwrap());
        }
    });

    let mut total = 0usize;
    let mut bufs = Vec::with_capacity(parts.len());
    for p in parts {
        let b = p?;
        total += b.len();
        bufs.push(b);
    }
    if bufs.len() == 1 {
        return Ok(bufs.pop().unwrap());
    }
    let mut out = Vec::with_capacity(total);
    for b in bufs {
        out.extend_from_slice(&b);
    }
    Ok(out)
}

const fn make_fixed_lit_codes() -> [(u16, u8); 288] {
    let mut tab = [(0u16, 0u8); 288];
    let mut sym = 0usize;
    while sym < 288 {
        let (code, len) = if sym < 144 {
            (0x30u32 + sym as u32, 8u8)
        } else if sym < 256 {
            (0x190u32 + (sym as u32 - 144), 9u8)
        } else if sym < 280 {
            (sym as u32 - 256, 7u8)
        } else {
            (0xC0u32 + (sym as u32 - 280), 8u8)
        };
        tab[sym] = (rev_bits(code, len) as u16, len);
        sym += 1;
    }
    tab
}

const fn make_fixed_dist_codes() -> [(u8, u8); 30] {
    let mut tab = [(0u8, 0u8); 30];
    let mut d = 0usize;
    while d < 30 {
        tab[d] = (rev_bits(d as u32, 5) as u8, 5u8);
        d += 1;
    }
    tab
}

const fn make_len_code_lut() -> [u8; 259] {
    let mut lut = [28u8; 259];
    let mut l = 3usize;
    while l <= 258 {
        let mut c = 28usize;
        let mut i = 0usize;
        while i < 28 {
            if l < LEN_BASE[i + 1] as usize {
                c = i;
                break;
            }
            i += 1;
        }
        lut[l] = c as u8;
        l += 1;
    }
    lut
}

const fn make_dist_code_low() -> [u8; 257] {
    let mut lut = [0u8; 257];
    let mut d = 1usize;
    while d <= 256 {
        let mut c = 29usize;
        let mut i = 0usize;
        while i < 29 {
            if d < DIST_BASE[i + 1] as usize {
                c = i;
                break;
            }
            i += 1;
        }
        lut[d] = c as u8;
        d += 1;
    }
    lut
}

const fn make_dist_code_high() -> [u8; 256] {
    let mut lut = [29u8; 256];
    let mut idx = 0usize;
    while idx < 256 {
        let d = (idx << 7) + 1;
        let mut c = 29usize;
        let mut i = 0usize;
        while i < 29 {
            if d < DIST_BASE[i + 1] as usize {
                c = i;
                break;
            }
            i += 1;
        }
        lut[idx] = c as u8;
        idx += 1;
    }
    lut
}

static FIXED_LIT_CODES: [(u16, u8); 288] = make_fixed_lit_codes();
static FIXED_DIST_CODES: [(u8, u8); 30] = make_fixed_dist_codes();
static LEN_CODE_LUT: [u8; 259] = make_len_code_lut();
static DIST_CODE_LOW: [u8; 257] = make_dist_code_low();
static DIST_CODE_HIGH: [u8; 256] = make_dist_code_high();

#[inline(always)]
fn dist_to_code(dist: usize) -> usize {
    if dist <= 256 {
        DIST_CODE_LOW[dist] as usize
    } else {
        DIST_CODE_HIGH[(dist - 1) >> 7] as usize
    }
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    #[inline]
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u64, n: u32) {
        self.buf |= val << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.bits -= 32;
        }
    }

    fn flush_byte(&mut self) {
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
    }
}

#[inline(always)]
fn write_fixed_lit(bw: &mut BitWriter, sym: usize) {
    let (code, len) = FIXED_LIT_CODES[sym];
    bw.write_bits_lsb(code as u64, len as u32);
}

#[inline(always)]
fn write_match(bw: &mut BitWriter, length: usize, dist: usize) {
    let lcode = LEN_CODE_LUT[length] as usize;
    let (lc, ll) = FIXED_LIT_CODES[257 + lcode];
    let lextra = LEN_EXTRA[lcode] as u32;
    let mut packed = lc as u64;
    let mut pbits = ll as u32;
    if lextra > 0 {
        packed |= ((length - LEN_BASE[lcode] as usize) as u64) << pbits;
        pbits += lextra;
    }
    let dcode = dist_to_code(dist);
    let (dc, dl) = FIXED_DIST_CODES[dcode];
    packed |= (dc as u64) << pbits;
    pbits += dl as u32;
    let dextra = DIST_EXTRA[dcode] as u32;
    if dextra > 0 {
        packed |= ((dist - DIST_BASE[dcode] as usize) as u64) << pbits;
        pbits += dextra;
    }
    bw.write_bits_lsb(packed, pbits);
}

/// Compress a single buffer into a valid RFC 1952 gzip member carrying an `SG` FEXTRA length subfield.
pub fn compress_gzip_member(input: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(input.len() / 2 + 64);
    // 10-byte RFC 1952 header with FEXTRA=1, plus 10-byte extra field (XLEN=8, "SG", len=4, total_member_len).
    bw.out.extend_from_slice(&[
        0x1F, 0x8B, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, // base header
        0x08, 0x00, // XLEN = 8
        b'S', b'G', // SI1, SI2
        0x04, 0x00, // LEN = 4
        0x00, 0x00, 0x00, 0x00, // member total size (patched below)
    ]);

    bw.write_bits_lsb(1, 1); // BFINAL
    bw.write_bits_lsb(1, 2); // BTYPE = fixed Huffman

    const HASH_BITS: usize = 14;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut head = [u32::MAX; HASH_SIZE];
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
                    if input[s..s + 4] == input[i..i + 4] {
                        let mut l = 4usize;
                        while l + 8 <= max_l
                            && input[s + l..s + l + 8] == input[i + l..i + l + 8]
                        {
                            l += 8;
                        }
                        while l < max_l && input[s + l] == input[i + l] {
                            l += 1;
                        }
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 4 {
            write_match(&mut bw, best_len, best_dist);
            if i + best_len + 3 < n {
                let j = i + best_len - 1;
                let v = u32::from_le_bytes([input[j], input[j + 1], input[j + 2], input[j + 3]]);
                let h = ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS)) as usize;
                head[h] = j as u32;
            }
            i += best_len;
        } else {
            write_fixed_lit(&mut bw, input[i] as usize);
            i += 1;
        }
    }
    write_fixed_lit(&mut bw, 256);
    bw.flush_byte();

    let crc = crc32(input);
    let isize = (input.len() as u32).to_le_bytes();
    bw.out.extend_from_slice(&crc.to_le_bytes());
    bw.out.extend_from_slice(&isize);

    let total_len = bw.out.len() as u32;
    bw.out[16..20].copy_from_slice(&total_len.to_le_bytes());
    bw.out
}

pub fn compress_gzip(input: &[u8]) -> Vec<u8> {
    compress_gzip_member(input)
}

pub fn write_chunks(path: &str, chunks: &[Vec<u8>]) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    for c in chunks {
        w.write_all(c)?;
    }
    w.flush()
}

pub fn read_maybe_gzip(path: &str) -> io::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if is_gzip(&raw) {
        decompress_gzip(&raw)
    } else {
        Ok(raw)
    }
}

pub fn read_maybe_gzip_parallel(path: &str, threads: usize) -> io::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if is_gzip(&raw) {
        decompress_gzip_parallel(&raw, threads)
    } else {
        Ok(raw)
    }
}

/// Read a file into raw bytes or parallel-decompressed `SG` gzip member slices.
/// Returns `None` for the fast multi-member path when the file is uncompressed or not `SG`-tagged.
pub fn try_read_sg_members(path: &str, threads: usize) -> io::Result<Option<Vec<Vec<u8>>>> {
    let raw = std::fs::read(path)?;
    if !is_gzip(&raw) {
        return Ok(None);
    }
    let Some(members) = scan_sg_members(&raw) else {
        return Ok(None);
    };
    if members.len() < 2 {
        return Ok(None);
    }
    let n_threads = threads.max(1).min(members.len());
    if n_threads <= 1 {
        let mut out = Vec::with_capacity(members.len());
        for (m, payload_off, isize_hint) in members {
            let mut buf = Vec::with_capacity(isize_hint);
            inflate_member_into(m, payload_off, &mut buf)?;
            out.push(buf);
        }
        return Ok(Some(out));
    }

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<io::Result<Vec<u8>>>>> =
        (0..members.len()).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|s| {
        let members_ref = &members;
        let next_ref = &next_idx;
        let slots_ref = &slots;
        for _ in 0..n_threads {
            s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= members_ref.len() {
                    break;
                }
                let (m, payload_off, isize_hint) = members_ref[idx];
                let mut buf = Vec::with_capacity(isize_hint);
                let res = inflate_member_into(m, payload_off, &mut buf).map(|_| buf);
                *slots_ref[idx].lock().unwrap() = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(members.len());
    for slot in slots {
        let res = slot.into_inner().unwrap().unwrap()?;
        out.push(res);
    }
    Ok(Some(out))
}

/// Expose raw `SG` gzip member slices for streaming parallel decompress+parse.
pub fn read_raw_and_scan_sg<'a>(raw: &'a [u8]) -> Option<Vec<(&'a [u8], usize, usize)>> {
    if !is_gzip(raw) {
        return None;
    }
    let m = scan_sg_members(raw)?;
    if m.len() >= 2 {
        Some(m)
    } else {
        None
    }
}

pub fn inflate_sg_member(member: &[u8], payload_off: usize, isize_hint: usize) -> io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(isize_hint);
    inflate_member_into(member, payload_off, &mut buf)?;
    Ok(buf)
}

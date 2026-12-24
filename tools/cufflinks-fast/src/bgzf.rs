// Pure-Rust RFC 1952 (gzip/BGZF) + RFC 1951 (DEFLATE) decompressor.
// Zero external dependencies (no libz/htslib).

use std::io::{self, Read};

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn fill(&mut self, n: u32) {
        while self.bit_count < n && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_count;
            self.pos += 1;
            self.bit_count += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_count < n {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated deflate bitstream",
            ));
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bit_count & 7;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    #[inline]
    fn read_bytes_aligned(&mut self, out: &mut Vec<u8>, len: usize) -> io::Result<()> {
        let mut rem = len;
        while rem > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            rem -= 1;
        }
        if self.pos + rem > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated stored deflate block",
            ));
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }

    #[inline]
    fn bytes_consumed(&self) -> usize {
        self.pos - ((self.bit_count / 8) as usize)
    }
}

const MAX_BITS: usize = 15;

struct HuffTable {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
    min_len: usize,
    max_len: usize,
    // Fast lookup table for codes up to 9 bits: (sym << 4) | len
    fast: [u32; 512],
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        let mut max_len = 0usize;
        let mut min_len = MAX_BITS + 1;
        for &l in lengths {
            let l = l as usize;
            if l > MAX_BITS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "huffman code length exceeds 15",
                ));
            }
            if l > 0 {
                counts[l] += 1;
                if l > max_len {
                    max_len = l;
                }
                if l < min_len {
                    min_len = l;
                }
            }
        }
        if max_len == 0 {
            return Ok(Self {
                counts,
                symbols: Vec::new(),
                min_len: 0,
                max_len: 0,
                fast: [0; 512],
            });
        }

        let mut offsets = [0usize; MAX_BITS + 1];
        let mut sum = 0usize;
        for bits in 1..=MAX_BITS {
            offsets[bits] = sum;
            sum += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; sum];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize];
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }

        // Build 9-bit reversed lookup table for fast decoding.
        let mut fast = [0u32; 512];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for bits in 1..=MAX_BITS {
            code <<= 1;
            let n = counts[bits] as usize;
            for _ in 0..n {
                if bits <= 9 {
                    let rev = reverse_bits(code, bits as u32) as usize;
                    let entry = ((symbols[sym_idx] as u32) << 4) | (bits as u32);
                    let step = 1usize << bits;
                    let mut p = rev;
                    while p < 512 {
                        fast[p] = entry;
                        p += step;
                    }
                }
                code += 1;
                sym_idx += 1;
            }
        }

        Ok(Self {
            counts,
            symbols,
            min_len,
            max_len,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        if self.max_len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty huffman table",
            ));
        }
        br.fill(9);
        if br.bit_count >= 1 {
            let entry = self.fast[(br.bit_buf & 0x1ff) as usize];
            if entry != 0 {
                let len = entry & 0xf;
                if br.bit_count >= len {
                    br.bit_buf >>= len;
                    br.bit_count -= len;
                    return Ok((entry >> 4) as u16);
                }
            }
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_len {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if len >= self.min_len && code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid huffman code",
        ))
    }
}

#[inline]
fn reverse_bits(mut v: u32, n: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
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
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_tables() -> io::Result<(HuffTable, HuffTable)> {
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
    Ok((HuffTable::from_lengths(&lit)?, HuffTable::from_lengths(&dist)?))
}

fn inflate_block(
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
        } else if sym <= 285 {
            let lidx = (sym - 257) as usize;
            let extra = LEN_EXTRA[lidx] as u32;
            let len = LEN_BASE[lidx] as usize + br.read_bits(extra)? as usize;

            let dsym = dist_tbl.decode(br)? as usize;
            if dsym >= 30 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid deflate distance symbol",
                ));
            }
            let dextra = DIST_EXTRA[dsym] as u32;
            let dist = DIST_BASE[dsym] as usize + br.read_bits(dextra)? as usize;
            if dist == 0 || dist > out.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "deflate distance out of range",
                ));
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
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid deflate literal/length symbol",
            ));
        }
    }
}

fn inflate_member(data: &[u8], out: &mut Vec<u8>) -> io::Result<usize> {
    let mut br = BitReader::new(data);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_bits(16)? as u16;
                let nlen = br.read_bits(16)? as u16;
                if len != !nlen {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "stored block len/nlen mismatch",
                    ));
                }
                br.read_bytes_aligned(out, len as usize)?;
            }
            1 => {
                let (lt, dt) = fixed_tables()?;
                inflate_block(&mut br, &lt, &dt, out)?;
            }
            2 => {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid dynamic huffman header",
                    ));
                }
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::from_lengths(&cl_lens)?;
                let mut all_lens = vec![0u8; hlit + hdist];
                let mut i = 0usize;
                while i < hlit + hdist {
                    let sym = cl_tbl.decode(&mut br)? as usize;
                    if sym < 16 {
                        all_lens[i] = sym as u8;
                        i += 1;
                    } else if sym == 16 {
                        if i == 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "repeat code with no previous length",
                            ));
                        }
                        let rep = br.read_bits(2)? as usize + 3;
                        let prev = all_lens[i - 1];
                        if i + rep > all_lens.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "huffman length overflow",
                            ));
                        }
                        for _ in 0..rep {
                            all_lens[i] = prev;
                            i += 1;
                        }
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        if i + rep > all_lens.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "huffman zero-repeat overflow",
                            ));
                        }
                        i += rep;
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        if i + rep > all_lens.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "huffman zero-repeat overflow",
                            ));
                        }
                        i += rep;
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid code length symbol",
                        ));
                    }
                }
                let lt = HuffTable::from_lengths(&all_lens[..hlit])?;
                let dt = HuffTable::from_lengths(&all_lens[hlit..])?;
                inflate_block(&mut br, &lt, &dt, out)?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "reserved deflate block type",
                ));
            }
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(br.bytes_consumed())
}

/// Streaming BGZF/gzip decompressor implementing `std::io::Read`.
pub struct BgzfReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    hdr: [u8; 10],
    comp: Vec<u8>,
}

impl<R: Read> BgzfReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            buf: Vec::with_capacity(65536),
            pos: 0,
            eof: false,
            hdr: [0u8; 10],
            comp: Vec::with_capacity(65536),
        }
    }

    fn next_block(&mut self) -> io::Result<bool> {
        self.buf.clear();
        self.pos = 0;

        let mut got = 0usize;
        while got < 10 {
            let n = self.inner.read(&mut self.hdr[got..])?;
            if n == 0 {
                if got == 0 {
                    self.eof = true;
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated gzip header",
                ));
            }
            got += n;
        }
        if self.hdr[0] != 0x1f || self.hdr[1] != 0x8b || self.hdr[2] != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip/BGZF magic header",
            ));
        }
        let flg = self.hdr[3];
        let mut bsize: Option<usize> = None;
        let mut header_len = 10usize;

        if flg & 0x04 != 0 {
            let mut xl = [0u8; 2];
            self.inner.read_exact(&mut xl)?;
            let xlen = u16::from_le_bytes(xl) as usize;
            let mut extra = vec![0u8; xlen];
            self.inner.read_exact(&mut extra)?;
            header_len += 2 + xlen;
            let mut ep = 0usize;
            while ep + 4 <= extra.len() {
                let si1 = extra[ep];
                let si2 = extra[ep + 1];
                let slen = u16::from_le_bytes([extra[ep + 2], extra[ep + 3]]) as usize;
                ep += 4;
                if si1 == b'B' && si2 == b'C' && slen == 2 && ep + 2 <= extra.len() {
                    bsize = Some(u16::from_le_bytes([extra[ep], extra[ep + 1]]) as usize + 1);
                }
                ep += slen;
            }
        }
        if flg & 0x08 != 0 {
            let mut b = [0u8; 1];
            loop {
                self.inner.read_exact(&mut b)?;
                header_len += 1;
                if b[0] == 0 {
                    break;
                }
            }
        }
        if flg & 0x10 != 0 {
            let mut b = [0u8; 1];
            loop {
                self.inner.read_exact(&mut b)?;
                header_len += 1;
                if b[0] == 0 {
                    break;
                }
            }
        }
        if flg & 0x02 != 0 {
            let mut hc = [0u8; 2];
            self.inner.read_exact(&mut hc)?;
            header_len += 2;
        }

        if let Some(total_block) = bsize {
            if total_block < header_len + 8 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid BGZF BSIZE",
                ));
            }
            let payload_len = total_block - header_len - 8;
            self.comp.resize(payload_len, 0);
            self.inner.read_exact(&mut self.comp)?;
            let mut trailer = [0u8; 8];
            self.inner.read_exact(&mut trailer)?;
            let isize_expected =
                u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]) as usize;
            if payload_len > 0 && isize_expected > 0 {
                self.buf.reserve(isize_expected);
                inflate_member(&self.comp, &mut self.buf)?;
            } else if payload_len > 0 {
                inflate_member(&self.comp, &mut self.buf)?;
            }
            Ok(true)
        } else {
            // Non-BGZF single/multi-member gzip stream fallback.
            self.comp.clear();
            self.inner.read_to_end(&mut self.comp)?;
            let mut off = 0usize;
            while off < self.comp.len() {
                let used = inflate_member(&self.comp[off..], &mut self.buf)?;
                off += used;
                if off + 8 > self.comp.len() {
                    break;
                }
                off += 8; // skip CRC32 + ISIZE
                if off >= self.comp.len() {
                    break;
                }
                if off + 10 <= self.comp.len()
                    && self.comp[off] == 0x1f
                    && self.comp[off + 1] == 0x8b
                {
                    let nflg = self.comp[off + 3];
                    off += 10;
                    if nflg & 0x04 != 0 && off + 2 <= self.comp.len() {
                        let xlen = u16::from_le_bytes([self.comp[off], self.comp[off + 1]]) as usize;
                        off += 2 + xlen;
                    }
                    if nflg & 0x08 != 0 {
                        while off < self.comp.len() && self.comp[off] != 0 {
                            off += 1;
                        }
                        off += 1;
                    }
                    if nflg & 0x10 != 0 {
                        while off < self.comp.len() && self.comp[off] != 0 {
                            off += 1;
                        }
                        off += 1;
                    }
                    if nflg & 0x02 != 0 {
                        off += 2;
                    }
                } else {
                    break;
                }
            }
            self.eof = true;
            Ok(!self.buf.is_empty())
        }
    }
}

impl<R: Read> Read for BgzfReader<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        while self.pos >= self.buf.len() {
            if self.eof {
                return Ok(0);
            }
            if !self.next_block()? {
                return Ok(0);
            }
        }
        let avail = self.buf.len() - self.pos;
        let n = avail.min(dst.len());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

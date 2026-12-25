//! Clean-room zero-dependency RFC 1952 (gzip) + RFC 1951 (DEFLATE) reader.

use std::io::{self, Read};

struct BitReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    bit_buf: u64,
    bit_cnt: u32,
    eof: bool,
}

impl<R: Read> BitReader<R> {
    fn new(inner: R, prefix: &[u8]) -> Self {
        let mut buf = vec![0u8; 65536];
        let n = prefix.len().min(buf.len());
        buf[..n].copy_from_slice(&prefix[..n]);
        Self {
            inner,
            buf,
            pos: 0,
            len: n,
            bit_buf: 0,
            bit_cnt: 0,
            eof: false,
        }
    }

    fn refill_bytes(&mut self) -> io::Result<usize> {
        if self.pos < self.len {
            return Ok(self.len - self.pos);
        }
        self.pos = 0;
        self.len = 0;
        loop {
            match self.inner.read(&mut self.buf) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(0);
                }
                Ok(n) => {
                    self.len = n;
                    return Ok(n);
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u32) -> io::Result<()> {
        while self.bit_cnt < n {
            if self.pos >= self.len && self.refill_bytes()? == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in deflate stream",
                ));
            }
            self.bit_buf |= (self.buf[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        if self.bit_cnt >= 8 {
            let b = (self.bit_buf & 0xff) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            return Ok(b);
        }
        self.align_byte();
        if self.pos >= self.len && self.refill_bytes()? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading byte",
            ));
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_u16_le(&mut self) -> io::Result<u16> {
        let lo = self.read_u8()? as u16;
        let hi = self.read_u8()? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_exact_bytes(&mut self, out: &mut [u8]) -> io::Result<()> {
        for slot in out.iter_mut() {
            *slot = self.read_u8()?;
        }
        Ok(())
    }

    fn peek_has_more(&mut self) -> io::Result<bool> {
        self.align_byte();
        if self.bit_cnt >= 8 || self.pos < self.len {
            return Ok(true);
        }
        Ok(self.refill_bytes()? > 0)
    }
}

const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: u64 = (FAST_SIZE as u64) - 1;

struct HuffTable {
    max_bits: u32,
    counts: [u16; 16],
    symbols: Vec<u16>,
    /// Packed primary lookup table for codes of length <= FAST_BITS:
    /// entry = (len << 16) | sym, or 0 if invalid / longer than FAST_BITS.
    fast: [u32; FAST_SIZE],
}

#[inline(always)]
fn reverse_bits(mut x: u32, bits: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    r
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "huffman len > 15"));
            }
            if l > 0 {
                counts[l as usize] += 1;
                if (l as u32) > max_bits {
                    max_bits = l as u32;
                }
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for b in 1..16 {
            offsets[b] = total;
            total = total.saturating_add(counts[b]);
        }
        let mut symbols = vec![0u16; total as usize];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for b in 1..16 {
            code = (code + counts[b - 1] as u32) << 1;
            next_code[b] = code;
        }
        let mut fast = [0u32; FAST_SIZE];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let len = l as usize;
                let idx = offsets[len] as usize;
                offsets[len] += 1;
                symbols[idx] = sym as u16;
                let c = next_code[len];
                next_code[len] += 1;
                if (len as u32) <= FAST_BITS {
                    let rev = reverse_bits(c, len as u32) as usize;
                    let step = 1usize << len;
                    let packed = ((len as u32) << 16) | (sym as u32);
                    let mut fill = rev;
                    while fill < FAST_SIZE {
                        fast[fill] = packed;
                        fill += step;
                    }
                }
            }
        }
        Ok(Self {
            max_bits,
            counts,
            symbols,
            fast,
        })
    }

    #[inline(always)]
    fn try_fill_bits<R: Read>(br: &mut BitReader<R>) {
        while br.bit_cnt <= 56 && br.pos < br.len {
            br.bit_buf |= (unsafe { *br.buf.get_unchecked(br.pos) } as u64) << br.bit_cnt;
            br.pos += 1;
            br.bit_cnt += 8;
        }
    }

    #[inline]
    fn decode<R: Read>(&self, br: &mut BitReader<R>) -> io::Result<u16> {
        if br.bit_cnt < FAST_BITS {
            Self::try_fill_bits(br);
            if br.bit_cnt < FAST_BITS && br.pos >= br.len {
                let _ = br.refill_bytes()?;
                Self::try_fill_bits(br);
            }
        }
        if br.bit_cnt >= FAST_BITS {
            let entry = self.fast[(br.bit_buf & FAST_MASK) as usize];
            if entry != 0 {
                let len = entry >> 16;
                br.bit_buf >>= len;
                br.bit_cnt -= len;
                return Ok((entry & 0xFFFF) as u16);
            }
        } else {
            let entry = self.fast[(br.bit_buf & FAST_MASK) as usize];
            if entry != 0 {
                let len = entry >> 16;
                if len <= br.bit_cnt {
                    br.bit_buf >>= len;
                    br.bit_cnt -= len;
                    return Ok((entry & 0xFFFF) as u16);
                }
            }
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=(self.max_bits as usize) {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid huffman code in deflate stream",
        ))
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
    let mut lit = [0u8; 288];
    lit[..=143].fill(8);
    lit[144..=255].fill(9);
    lit[256..=279].fill(7);
    lit[280..=287].fill(8);
    let dist = [5u8; 32];
    (
        HuffTable::build(&lit).unwrap(),
        HuffTable::build(&dist).unwrap(),
    )
}

fn read_gzip_header<R: Read>(br: &mut BitReader<R>) -> io::Result<()> {
    let id1 = br.read_u8()?;
    let id2 = br.read_u8()?;
    let cm = br.read_u8()?;
    let flg = br.read_u8()?;
    if id1 != 0x1f || id2 != 0x8b || cm != 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid gzip header",
        ));
    }
    let mut skip6 = [0u8; 6];
    br.read_exact_bytes(&mut skip6)?; // MTIME(4) + XFL(1) + OS(1)
    if (flg & 0x04) != 0 {
        let xlen = br.read_u16_le()? as usize;
        for _ in 0..xlen {
            let _ = br.read_u8()?;
        }
    }
    if (flg & 0x08) != 0 {
        while br.read_u8()? != 0 {}
    }
    if (flg & 0x10) != 0 {
        while br.read_u8()? != 0 {}
    }
    if (flg & 0x02) != 0 {
        let _ = br.read_u16_le()?;
    }
    Ok(())
}

/// Transparent reader that auto-detects gzip (RFC 1952) or passes through raw bytes.
pub struct AutoReader<R: Read> {
    inner: AutoReaderInner<R>,
}

#[allow(clippy::large_enum_variant)]
enum AutoReaderInner<R: Read> {
    Plain {
        reader: R,
        prefix: [u8; 2],
        prefix_pos: usize,
        prefix_len: usize,
    },
    Gzip {
        br: BitReader<R>,
        out: Vec<u8>,
        out_pos: usize,
        window: Vec<u8>,
        win_pos: usize,
        in_member: bool,
        done: bool,
        in_block: bool,
        block_final: bool,
        lit_tbl: Option<HuffTable>,
        dist_tbl: Option<HuffTable>,
        stored_rem: usize,
    },
}

impl<R: Read> AutoReader<R> {
    pub fn new(mut reader: R) -> io::Result<Self> {
        let mut magic = [0u8; 2];
        let mut n = 0usize;
        while n < 2 {
            match reader.read(&mut magic[n..]) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        if n == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
            let br = BitReader::new(reader, &magic);
            Ok(Self {
                inner: AutoReaderInner::Gzip {
                    br,
                    out: Vec::with_capacity(65536),
                    out_pos: 0,
                    window: vec![0u8; 32768],
                    win_pos: 0,
                    in_member: false,
                    done: false,
                    in_block: false,
                    block_final: false,
                    lit_tbl: None,
                    dist_tbl: None,
                    stored_rem: 0,
                },
            })
        } else {
            Ok(Self {
                inner: AutoReaderInner::Plain {
                    reader,
                    prefix: magic,
                    prefix_pos: 0,
                    prefix_len: n,
                },
            })
        }
    }
}

impl<R: Read> Read for AutoReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        match &mut self.inner {
            AutoReaderInner::Plain {
                reader,
                prefix,
                prefix_pos,
                prefix_len,
            } => {
                if *prefix_pos < *prefix_len {
                    let avail = *prefix_len - *prefix_pos;
                    let take = avail.min(buf.len());
                    buf[..take].copy_from_slice(&prefix[*prefix_pos..*prefix_pos + take]);
                    *prefix_pos += take;
                    return Ok(take);
                }
                reader.read(buf)
            }
            AutoReaderInner::Gzip {
                br,
                out,
                out_pos,
                window,
                win_pos,
                in_member,
                done,
                in_block,
                block_final,
                lit_tbl,
                dist_tbl,
                stored_rem,
            } => {
                loop {
                    if *out_pos < out.len() {
                        let avail = out.len() - *out_pos;
                        let take = avail.min(buf.len());
                        buf[..take].copy_from_slice(&out[*out_pos..*out_pos + take]);
                        *out_pos += take;
                        if *out_pos == out.len() {
                            out.clear();
                            *out_pos = 0;
                        }
                        return Ok(take);
                    }
                    if *done {
                        return Ok(0);
                    }
                    if !*in_member {
                        if !br.peek_has_more()? {
                            *done = true;
                            return Ok(0);
                        }
                        read_gzip_header(br)?;
                        *in_member = true;
                        *in_block = false;
                        *block_final = false;
                        *win_pos = 0;
                    }
                    if !*in_block {
                        let bfinal = br.read_bits(1)? != 0;
                        let btype = br.read_bits(2)?;
                        *block_final = bfinal;
                        *in_block = true;
                        match btype {
                            0 => {
                                br.align_byte();
                                let len = br.read_u16_le()?;
                                let nlen = br.read_u16_le()?;
                                if len != !nlen {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "corrupt stored deflate block",
                                    ));
                                }
                                *lit_tbl = None;
                                *dist_tbl = None;
                                *stored_rem = len as usize;
                            }
                            1 => {
                                let (lt, dt) = fixed_tables();
                                *lit_tbl = Some(lt);
                                *dist_tbl = Some(dt);
                                *stored_rem = 0;
                            }
                            2 => {
                                let hlit = br.read_bits(5)? as usize + 257;
                                let hdist = br.read_bits(5)? as usize + 1;
                                let hclen = br.read_bits(4)? as usize + 4;
                                let mut cl_lens = [0u8; 19];
                                for i in 0..hclen {
                                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                                }
                                let cl_tbl = HuffTable::build(&cl_lens)?;
                                let mut lens = vec![0u8; hlit + hdist];
                                let mut idx = 0usize;
                                while idx < hlit + hdist {
                                    let sym = cl_tbl.decode(br)?;
                                    if sym < 16 {
                                        lens[idx] = sym as u8;
                                        idx += 1;
                                    } else if sym == 16 {
                                        if idx == 0 {
                                            return Err(io::Error::new(
                                                io::ErrorKind::InvalidData,
                                                "invalid repeat code 16",
                                            ));
                                        }
                                        let rep = br.read_bits(2)? as usize + 3;
                                        let prev = lens[idx - 1];
                                        for _ in 0..rep {
                                            if idx >= lens.len() {
                                                return Err(io::Error::new(
                                                    io::ErrorKind::InvalidData,
                                                    "overflow code 16",
                                                ));
                                            }
                                            lens[idx] = prev;
                                            idx += 1;
                                        }
                                    } else if sym == 17 {
                                        let rep = br.read_bits(3)? as usize + 3;
                                        for _ in 0..rep {
                                            if idx >= lens.len() {
                                                return Err(io::Error::new(
                                                    io::ErrorKind::InvalidData,
                                                    "overflow code 17",
                                                ));
                                            }
                                            lens[idx] = 0;
                                            idx += 1;
                                        }
                                    } else if sym == 18 {
                                        let rep = br.read_bits(7)? as usize + 11;
                                        for _ in 0..rep {
                                            if idx >= lens.len() {
                                                return Err(io::Error::new(
                                                    io::ErrorKind::InvalidData,
                                                    "overflow code 18",
                                                ));
                                            }
                                            lens[idx] = 0;
                                            idx += 1;
                                        }
                                    } else {
                                        return Err(io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            "invalid code-length symbol",
                                        ));
                                    }
                                }
                                *lit_tbl = Some(HuffTable::build(&lens[..hlit])?);
                                *dist_tbl = Some(HuffTable::build(&lens[hlit..])?);
                                *stored_rem = 0;
                            }
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "invalid deflate block type 3",
                                ));
                            }
                        }
                    }

                    // Decode chunk into `out` (up to ~32 KiB per call)
                    if lit_tbl.is_none() {
                        // Stored block
                        let take = (*stored_rem).min(32768);
                        for _ in 0..take {
                            let b = br.read_u8()?;
                            out.push(b);
                            window[*win_pos] = b;
                            *win_pos = (*win_pos + 1) & 32767;
                        }
                        *stored_rem -= take;
                        if *stored_rem == 0 {
                            *in_block = false;
                            if *block_final {
                                let mut trailer = [0u8; 8];
                                br.align_byte();
                                br.read_exact_bytes(&mut trailer)?;
                                *in_member = false;
                            }
                        }
                    } else {
                        let lt = lit_tbl.as_ref().unwrap();
                        let dt = dist_tbl.as_ref().unwrap();
                        let mut ended = false;
                        while out.len() < 32768 {
                            let sym = lt.decode(br)?;
                            if sym < 256 {
                                let b = sym as u8;
                                out.push(b);
                                window[*win_pos] = b;
                                *win_pos = (*win_pos + 1) & 32767;
                            } else if sym == 256 {
                                ended = true;
                                break;
                            } else {
                                let lidx = (sym - 257) as usize;
                                if lidx >= LEN_BASE.len() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "invalid length symbol",
                                    ));
                                }
                                let length = LEN_BASE[lidx] as usize
                                    + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                                let dsym = dt.decode(br)? as usize;
                                if dsym >= DIST_BASE.len() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "invalid distance symbol",
                                    ));
                                }
                                let dist = DIST_BASE[dsym] as usize
                                    + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                                if dist <= *win_pos && dist >= length && *win_pos + length <= 32768 {
                                    let src = *win_pos - dist;
                                    out.extend_from_slice(&window[src..src + length]);
                                    window.copy_within(src..src + length, *win_pos);
                                    *win_pos = (*win_pos + length) & 32767;
                                } else {
                                    for _ in 0..length {
                                        let b = window[(*win_pos + 32768 - dist) & 32767];
                                        out.push(b);
                                        window[*win_pos] = b;
                                        *win_pos = (*win_pos + 1) & 32767;
                                    }
                                }
                            }
                        }
                        if ended {
                            *in_block = false;
                            if *block_final {
                                let mut trailer = [0u8; 8];
                                br.align_byte();
                                br.read_exact_bytes(&mut trailer)?;
                                *in_member = false;
                            }
                        }
                    }
                }
            }
        }
    }
}

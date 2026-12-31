//! Zero-dependency RFC 1952 (gzip) + RFC 1951 (DEFLATE) streaming & buffer decompressor
//! with 9-bit fast Huffman lookup and 256-entry CRC32 table.

use std::io::{self, Read};

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320u32 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

#[inline]
fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ (b as u32)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn crc32(bytes: &[u8]) -> u32 {
    crc32_update(0, bytes)
}

const MAX_BITS: usize = 15;
const FAST_BITS: usize = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: usize = FAST_SIZE - 1;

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

struct HuffTable {
    fast: [u32; FAST_SIZE], // (sym << 8) | bits; 0 => slow path (> FAST_BITS or invalid)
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

        // Populate 9-bit fast lookup table (LSB-first bit-reversed canonical codes).
        let mut fast = [0u32; FAST_SIZE];
        let mut code = 0u32;
        let mut sym_idx = 0usize;
        for bits in 1..=MAX_BITS {
            let cnt = counts[bits] as usize;
            if bits <= FAST_BITS {
                let step = 1usize << bits;
                for k in 0..cnt {
                    let sym = symbols[sym_idx + k] as u32;
                    let c = code + k as u32;
                    // Reverse lowest `bits` bits of `c`.
                    let rev = (c.reverse_bits() >> (32 - bits)) as usize;
                    let entry = (sym << 8) | (bits as u32);
                    let mut idx = rev;
                    while idx < FAST_SIZE {
                        fast[idx] = entry;
                        idx += step;
                    }
                }
            }
            sym_idx += cnt;
            code = (code + cnt as u32) << 1;
        }

        Ok(Self {
            fast,
            counts,
            symbols,
        })
    }

    #[inline(always)]
    fn decode_stream<R: Read>(&self, br: &mut StreamBitReader<R>) -> io::Result<u16> {
        if br.bit_cnt < FAST_BITS as u32 {
            br.fill()?;
        }
        if br.bit_cnt > 0 {
            let entry = self.fast[(br.bit_buf as usize) & FAST_MASK];
            let nbits = entry & 0xFF;
            if nbits != 0 && br.bit_cnt >= nbits {
                br.bit_buf >>= nbits;
                br.bit_cnt -= nbits;
                return Ok((entry >> 8) as u16);
            }
        }
        self.decode_slow_stream(br)
    }

    fn decode_slow_stream<R: Read>(&self, br: &mut StreamBitReader<R>) -> io::Result<u16> {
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

struct StreamBitReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<R: Read> StreamBitReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buf: vec![0u8; 64 * 1024],
            pos: 0,
            len: 0,
            eof: false,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn refill_buf(&mut self) -> io::Result<()> {
        if self.pos < self.len || self.eof {
            return Ok(());
        }
        loop {
            match self.inner.read(&mut self.buf) {
                Ok(0) => {
                    self.eof = true;
                    self.pos = 0;
                    self.len = 0;
                    return Ok(());
                }
                Ok(n) => {
                    self.pos = 0;
                    self.len = n;
                    return Ok(());
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    #[inline(always)]
    fn fill(&mut self) -> io::Result<()> {
        while self.bit_cnt <= 56 {
            if self.pos >= self.len {
                self.refill_buf()?;
                if self.pos >= self.len {
                    break;
                }
            }
            self.bit_buf |= (self.buf[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.fill()?;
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

    fn read_aligned_byte(&mut self) -> io::Result<Option<u8>> {
        debug_assert_eq!(self.bit_cnt & 7, 0);
        if self.bit_cnt >= 8 {
            let b = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            return Ok(Some(b));
        }
        if self.pos >= self.len {
            self.refill_buf()?;
            if self.pos >= self.len {
                return Ok(None);
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_exact_aligned(&mut self, dst: &mut [u8]) -> io::Result<()> {
        debug_assert_eq!(self.bit_cnt & 7, 0);
        let mut written = 0usize;
        while written < dst.len() && self.bit_cnt >= 8 {
            dst[written] = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            written += 1;
        }
        while written < dst.len() {
            if self.pos >= self.len {
                self.refill_buf()?;
                if self.pos >= self.len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated gzip stream",
                    ));
                }
            }
            let take = (dst.len() - written).min(self.len - self.pos);
            dst[written..written + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            written += take;
        }
        Ok(())
    }

    fn read_u16_aligned(&mut self) -> io::Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact_aligned(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32_aligned(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_aligned(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn skip_aligned(&mut self, mut n: usize) -> io::Result<()> {
        let mut scratch = [0u8; 256];
        while n > 0 {
            let take = n.min(scratch.len());
            self.read_exact_aligned(&mut scratch[..take])?;
            n -= take;
        }
        Ok(())
    }

    fn skip_cstr_aligned(&mut self) -> io::Result<()> {
        loop {
            match self.read_aligned_byte()? {
                Some(0) => return Ok(()),
                Some(_) => continue,
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated gzip header string",
                    ));
                }
            }
        }
    }
}

fn read_dynamic_tables_stream<R: Read>(
    br: &mut StreamBitReader<R>,
) -> io::Result<(HuffTable, HuffTable)> {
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
        let sym = cl_table.decode_stream(br)?;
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
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                lens.resize(lens.len() + rep, 0);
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

enum BlockState {
    NeedMember,
    NeedBlockHeader,
    Stored { remaining: usize, bfinal: bool },
    Huffman { bfinal: bool, use_fixed: bool },
    Done,
}

/// Bounded-memory streaming RFC 1952 (multi-member gzip) reader.
pub struct GzipReader<R: Read> {
    br: StreamBitReader<R>,
    state: BlockState,
    fixed_cache: Option<(HuffTable, HuffTable)>,
    dyn_tables: Option<(HuffTable, HuffTable)>,
    out: Vec<u8>,
    out_read: usize,
    member_crc: u32,
    member_isize: u32,
    has_seen_member: bool,
}

impl<R: Read> GzipReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            br: StreamBitReader::new(inner),
            state: BlockState::NeedMember,
            fixed_cache: None,
            dyn_tables: None,
            out: Vec::with_capacity(128 * 1024),
            out_read: 0,
            member_crc: 0,
            member_isize: 0,
            has_seen_member: false,
        }
    }

    fn compact_history(&mut self) {
        if self.out_read == self.out.len() && self.out.len() > 65536 {
            let keep = 32768usize;
            let start = self.out.len() - keep;
            self.out.copy_within(start.., 0);
            self.out.truncate(keep);
            self.out_read = keep;
        }
    }

    fn parse_member_header(&mut self) -> io::Result<bool> {
        let first = match self.br.read_aligned_byte()? {
            Some(b) => b,
            None => {
                if !self.has_seen_member {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "empty gzip stream",
                    ));
                }
                return Ok(false);
            }
        };
        let mut rest = [0u8; 9];
        self.br.read_exact_aligned(&mut rest)?;
        if first != 0x1f || rest[0] != 0x8b {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip magic",
            ));
        }
        if rest[1] != 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported gzip compression method",
            ));
        }
        let flg = rest[2];
        if (flg & 0x04) != 0 {
            let xlen = self.br.read_u16_aligned()? as usize;
            self.br.skip_aligned(xlen)?;
        }
        if (flg & 0x08) != 0 {
            self.br.skip_cstr_aligned()?;
        }
        if (flg & 0x10) != 0 {
            self.br.skip_cstr_aligned()?;
        }
        if (flg & 0x02) != 0 {
            self.br.skip_aligned(2)?;
        }
        self.out.clear();
        self.out_read = 0;
        self.member_crc = 0;
        self.member_isize = 0;
        self.has_seen_member = true;
        Ok(true)
    }

    fn verify_trailer(&mut self) -> io::Result<()> {
        self.br.align_byte();
        let expected_crc = self.br.read_u32_aligned()?;
        let expected_isize = self.br.read_u32_aligned()?;
        if self.member_isize != expected_isize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip ISIZE mismatch",
            ));
        }
        if self.member_crc != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "gzip CRC32 mismatch",
            ));
        }
        Ok(())
    }

    fn produce_some(&mut self) -> io::Result<()> {
        self.compact_history();
        const TARGET_BATCH: usize = 32 * 1024;
        while self.out.len() - self.out_read < TARGET_BATCH {
            match self.state {
                BlockState::Done => break,
                BlockState::NeedMember => {
                    if self.out_read < self.out.len() {
                        break;
                    }
                    if self.parse_member_header()? {
                        self.state = BlockState::NeedBlockHeader;
                    } else {
                        self.state = BlockState::Done;
                        break;
                    }
                }
                BlockState::NeedBlockHeader => {
                    let bfinal = self.br.read_bits(1)? != 0;
                    let btype = self.br.read_bits(2)?;
                    match btype {
                        0 => {
                            self.br.align_byte();
                            let len = self.br.read_u16_aligned()?;
                            let nlen = self.br.read_u16_aligned()?;
                            if len != !nlen {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "stored block len mismatch",
                                ));
                            }
                            self.state = BlockState::Stored {
                                remaining: len as usize,
                                bfinal,
                            };
                        }
                        1 => {
                            if self.fixed_cache.is_none() {
                                self.fixed_cache = Some(fixed_tables());
                            }
                            self.state = BlockState::Huffman {
                                bfinal,
                                use_fixed: true,
                            };
                        }
                        2 => {
                            self.dyn_tables = Some(read_dynamic_tables_stream(&mut self.br)?);
                            self.state = BlockState::Huffman {
                                bfinal,
                                use_fixed: false,
                            };
                        }
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "reserved DEFLATE block type",
                            ));
                        }
                    }
                }
                BlockState::Stored { remaining, bfinal } => {
                    if remaining == 0 {
                        if bfinal {
                            self.verify_trailer()?;
                            self.state = BlockState::NeedMember;
                        } else {
                            self.state = BlockState::NeedBlockHeader;
                        }
                        continue;
                    }
                    let take = remaining.min(TARGET_BATCH);
                    let old_len = self.out.len();
                    self.out.resize(old_len + take, 0);
                    self.br.read_exact_aligned(&mut self.out[old_len..])?;
                    self.member_crc = crc32_update(self.member_crc, &self.out[old_len..]);
                    self.member_isize = self.member_isize.wrapping_add(take as u32);
                    let new_rem = remaining - take;
                    if new_rem == 0 {
                        if bfinal {
                            self.verify_trailer()?;
                            self.state = BlockState::NeedMember;
                        } else {
                            self.state = BlockState::NeedBlockHeader;
                        }
                    } else {
                        self.state = BlockState::Stored {
                            remaining: new_rem,
                            bfinal,
                        };
                    }
                }
                BlockState::Huffman { bfinal, use_fixed } => {
                    let start_len = self.out.len();
                    let limit = self.out_read + TARGET_BATCH;
                    let mut block_ended = false;
                    {
                        let (ll_ref, dist_ref) = if use_fixed {
                            let pair = self.fixed_cache.as_ref().unwrap();
                            (&pair.0, &pair.1)
                        } else {
                            let pair = self.dyn_tables.as_ref().unwrap();
                            (&pair.0, &pair.1)
                        };
                        while self.out.len() < limit {
                            let sym = ll_ref.decode_stream(&mut self.br)? as usize;
                            if sym < 256 {
                                self.out.push(sym as u8);
                            } else if sym == 256 {
                                block_ended = true;
                                break;
                            } else {
                                let lidx = sym - 257;
                                if lidx >= 29 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "invalid length code",
                                    ));
                                }
                                let length =
                                    LEN_BASE[lidx] + self.br.read_bits(LEN_EXTRA[lidx])? as usize;
                                let didx = dist_ref.decode_stream(&mut self.br)? as usize;
                                if didx >= 30 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "invalid dist code",
                                    ));
                                }
                                let dist =
                                    DIST_BASE[didx] + self.br.read_bits(DIST_EXTRA[didx])? as usize;
                                if dist > self.out.len() {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "distance before start",
                                    ));
                                }
                                let src_start = self.out.len() - dist;
                                self.out.reserve(length);
                                if dist >= length {
                                    let dst_start = self.out.len();
                                    self.out.resize(dst_start + length, 0);
                                    self.out
                                        .copy_within(src_start..src_start + length, dst_start);
                                } else {
                                    for j in 0..length {
                                        let b = self.out[src_start + j];
                                        self.out.push(b);
                                    }
                                }
                            }
                        }
                    }
                    let produced = self.out.len() - start_len;
                    if produced > 0 {
                        self.member_crc = crc32_update(self.member_crc, &self.out[start_len..]);
                        self.member_isize = self.member_isize.wrapping_add(produced as u32);
                    }
                    if block_ended {
                        if bfinal {
                            self.verify_trailer()?;
                            self.state = BlockState::NeedMember;
                        } else {
                            self.state = BlockState::NeedBlockHeader;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl<R: Read> Read for GzipReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.out_read >= self.out.len() {
            self.produce_some()?;
            if self.out_read >= self.out.len() {
                return Ok(0);
            }
        }
        let avail = self.out.len() - self.out_read;
        let take = avail.min(buf.len());
        buf[..take].copy_from_slice(&self.out[self.out_read..self.out_read + take]);
        self.out_read += take;
        Ok(take)
    }
}

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b
}

pub fn decompress_gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let mut reader = GzipReader::new(data);
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    reader.read_to_end(&mut out)?;
    let _ = crc32(&[]);
    Ok(out)
}

//! Pure-Rust, zero-dependency streaming RFC 1952 (gzip) + RFC 1951 (deflate)
//! decompressor with multi-member support (including BGZF), slicing-by-8 CRC32,
//! fast Huffman lookup, bulk back-reference copies, and CRC32/ISIZE checks.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

const MAX_BITS: usize = 15;
const FAST_BITS: usize = 10;
const FAST_MASK: usize = (1 << FAST_BITS) - 1;
const WINDOW_SIZE: usize = 32768;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;
const OUT_CHUNK: usize = 131_072;

static CRC32_SLICE8: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();

fn crc32_tables() -> &'static [[u32; 256]; 8] {
    CRC32_SLICE8.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                if (c & 1) != 0 {
                    c = 0xEDB8_8320u32 ^ (c >> 1);
                } else {
                    c >>= 1;
                }
            }
            t[0][i as usize] = c;
        }
        for s in 1..8 {
            for i in 0..256 {
                let prev = t[s - 1][i];
                t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            }
        }
        t
    })
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    let t = crc32_tables();
    crc = !crc;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[derive(Clone)]
struct HuffTable {
    fast: [u32; 1 << FAST_BITS], // (bits << 16) | sym; 0 if slow/invalid
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
    first_code: [u32; MAX_BITS + 1],
    first_sym: [u32; MAX_BITS + 1],
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            if len as usize > MAX_BITS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid deflate Huffman code length",
                ));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }

        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for b in 1..=MAX_BITS {
            offsets[b] = total;
            total += counts[b];
        }

        let mut symbols = vec![0u16; total as usize];
        let mut cur = offsets;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = cur[len as usize] as usize;
                symbols[idx] = sym as u16;
                cur[len as usize] += 1;
            }
        }

        let mut first_code = [0u32; MAX_BITS + 1];
        let mut first_sym = [0u32; MAX_BITS + 1];
        let mut fast = [0u32; 1 << FAST_BITS];

        let mut code = 0u32;
        let mut sym_idx = 0u32;
        for b in 1..=MAX_BITS {
            code <<= 1;
            first_code[b] = code;
            first_sym[b] = sym_idx;
            let cnt = counts[b] as u32;
            if b <= FAST_BITS {
                for j in 0..cnt {
                    let sym = symbols[(sym_idx + j) as usize] as u32;
                    let c = code + j;
                    let rev = reverse_bits(c, b);
                    let entry = ((b as u32) << 16) | sym;
                    let step = 1usize << b;
                    let mut pos = rev as usize;
                    while pos < (1 << FAST_BITS) {
                        fast[pos] = entry;
                        pos += step;
                    }
                }
            }
            code += cnt;
            sym_idx += cnt;
        }

        Ok(Self {
            fast,
            counts,
            symbols,
            first_code,
            first_sym,
        })
    }
}

#[inline(always)]
fn reverse_bits(mut v: u32, bits: usize) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

struct BitReader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<R: Read> BitReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            buf: vec![0u8; 262_144],
            pos: 0,
            len: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) -> io::Result<()> {
        if self.pos + 8 <= self.len {
            let chunk = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
            let bytes = ((63 - self.bit_cnt) >> 3) as usize;
            self.bit_buf |= chunk << self.bit_cnt;
            self.pos += bytes;
            self.bit_cnt += (bytes as u32) << 3;
            return Ok(());
        }
        while self.bit_cnt <= 56 {
            if self.pos >= self.len {
                self.pos = 0;
                self.len = self.inner.read(&mut self.buf)?;
                if self.len == 0 {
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
            self.refill()?;
            if self.bit_cnt < n {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in deflate stream",
                ));
            }
        }
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    #[inline(always)]
    fn decode_huff(&mut self, tbl: &HuffTable) -> io::Result<u16> {
        if self.bit_cnt < 15 {
            self.refill()?;
        }
        if self.bit_cnt >= FAST_BITS as u32 {
            let entry = tbl.fast[(self.bit_buf as usize) & FAST_MASK];
            if entry != 0 {
                let bits = entry >> 16;
                self.bit_buf >>= bits;
                self.bit_cnt -= bits;
                return Ok((entry & 0xFFFF) as u16);
            }
        }
        let mut code = 0u32;
        for b in 1..=MAX_BITS {
            let bit = self.read_bits(1)?;
            code = (code << 1) | bit;
            let cnt = tbl.counts[b] as u32;
            let first = tbl.first_code[b];
            if code >= first && code - first < cnt {
                let idx = (tbl.first_sym[b] + (code - first)) as usize;
                return Ok(tbl.symbols[idx]);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Huffman symbol in deflate stream",
        ))
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u8_aligned(&mut self) -> io::Result<Option<u8>> {
        self.align_byte();
        if self.bit_cnt >= 8 {
            let b = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            return Ok(Some(b));
        }
        if self.pos >= self.len {
            self.pos = 0;
            self.len = self.inner.read(&mut self.buf)?;
            if self.len == 0 {
                return Ok(None);
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_exact_aligned(&mut self, out: &mut [u8]) -> io::Result<()> {
        self.align_byte();
        let mut idx = 0usize;
        while idx < out.len() && self.bit_cnt >= 8 {
            out[idx] = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            idx += 1;
        }
        while idx < out.len() {
            let avail = self.len - self.pos;
            if avail > 0 {
                let take = avail.min(out.len() - idx);
                out[idx..idx + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                idx += take;
            } else {
                self.pos = 0;
                self.len = self.inner.read(&mut self.buf)?;
                if self.len == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF in gzip stream",
                    ));
                }
            }
        }
        Ok(())
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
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
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit_len = [0u8; 288];
    lit_len[..144].fill(8);
    lit_len[144..256].fill(9);
    lit_len[256..280].fill(7);
    lit_len[280..288].fill(8);
    let dist = [5u8; 32];
    (
        HuffTable::build(&lit_len).unwrap(),
        HuffTable::build(&dist).unwrap(),
    )
}

enum State {
    NeedHeader,
    NeedBlock,
    Stored { remaining: usize },
    HuffmanFixed,
    HuffmanDynamic,
    CheckTrailer,
    Eof,
}

pub struct GzipDecoder<R: Read> {
    br: BitReader<R>,
    state: State,
    is_final_block: bool,
    window: [u8; WINDOW_SIZE],
    win_pos: usize,
    out_buf: Vec<u8>,
    out_pos: usize,
    crc: u32,
    isize_mod: u32,
    fixed_lit: HuffTable,
    fixed_dist: HuffTable,
    dyn_lit: Option<HuffTable>,
    dyn_dist: Option<HuffTable>,
    lens_scratch: Vec<u8>,
}

impl<R: Read> GzipDecoder<R> {
    pub fn new(reader: R) -> Self {
        let (fixed_lit, fixed_dist) = fixed_tables();
        Self {
            br: BitReader::new(reader),
            state: State::NeedHeader,
            is_final_block: false,
            window: [0u8; WINDOW_SIZE],
            win_pos: 0,
            out_buf: Vec::with_capacity(OUT_CHUNK + 512),
            out_pos: 0,
            crc: 0,
            isize_mod: 0,
            fixed_lit,
            fixed_dist,
            dyn_lit: None,
            dyn_dist: None,
            lens_scratch: Vec::with_capacity(320),
        }
    }

    #[inline(always)]
    fn emit_byte(&mut self, b: u8) {
        self.window[self.win_pos] = b;
        self.win_pos = (self.win_pos + 1) & WINDOW_MASK;
        self.out_buf.push(b);
    }

    #[inline(always)]
    fn emit_match(&mut self, distance: usize, length: usize) {
        let out_start = self.out_buf.len();
        if distance <= out_start {
            // Fast path: match lies completely inside current out_buf chunk!
            self.out_buf.reserve(length);
            if distance >= length {
                let src = out_start - distance;
                self.out_buf.extend_from_within(src..src + length);
            } else {
                for _ in 0..length {
                    let b = self.out_buf[self.out_buf.len() - distance];
                    self.out_buf.push(b);
                }
            }
            // Mirror emitted bytes into sliding window
            let slice = &self.out_buf[out_start..];
            let first = (WINDOW_SIZE - self.win_pos).min(slice.len());
            self.window[self.win_pos..self.win_pos + first].copy_from_slice(&slice[..first]);
            if first < slice.len() {
                let rem = slice.len() - first;
                self.window[..rem].copy_from_slice(&slice[first..]);
                self.win_pos = rem;
            } else {
                self.win_pos = (self.win_pos + first) & WINDOW_MASK;
            }
            return;
        }
        // General sliding-window fallback
        for _ in 0..length {
            let src = self.win_pos.wrapping_sub(distance) & WINDOW_MASK;
            let b = self.window[src];
            self.emit_byte(b);
        }
    }

    fn read_gzip_header(&mut self) -> io::Result<bool> {
        let b0 = match self.br.read_u8_aligned()? {
            Some(b) => b,
            None => return Ok(false),
        };
        let mut hdr = [0u8; 9];
        self.br.read_exact_aligned(&mut hdr)?;
        if b0 != 0x1F || hdr[0] != 0x8B || hdr[1] != 0x08 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid gzip header",
            ));
        }
        let flg = hdr[2];
        if (flg & 0x04) != 0 {
            let mut xlen_b = [0u8; 2];
            self.br.read_exact_aligned(&mut xlen_b)?;
            let xlen = u16::from_le_bytes(xlen_b) as usize;
            let mut skip = [0u8; 64];
            let mut rem = xlen;
            while rem > 0 {
                let take = rem.min(skip.len());
                self.br.read_exact_aligned(&mut skip[..take])?;
                rem -= take;
            }
        }
        if (flg & 0x08) != 0 {
            loop {
                let mut b = [0u8; 1];
                self.br.read_exact_aligned(&mut b)?;
                if b[0] == 0 {
                    break;
                }
            }
        }
        if (flg & 0x10) != 0 {
            loop {
                let mut b = [0u8; 1];
                self.br.read_exact_aligned(&mut b)?;
                if b[0] == 0 {
                    break;
                }
            }
        }
        if (flg & 0x02) != 0 {
            let mut fhcrc = [0u8; 2];
            self.br.read_exact_aligned(&mut fhcrc)?;
        }
        self.crc = 0;
        self.isize_mod = 0;
        self.win_pos = 0;
        self.is_final_block = false;
        Ok(true)
    }

    fn read_dynamic_tables(&mut self) -> io::Result<()> {
        let hlit = self.br.read_bits(5)? as usize + 257;
        let hdist = self.br.read_bits(5)? as usize + 1;
        let hclen = self.br.read_bits(4)? as usize + 4;
        if hlit > 286 || hdist > 30 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid dynamic Huffman header",
            ));
        }
        let mut cl_lens = [0u8; 19];
        for i in 0..hclen {
            cl_lens[CL_ORDER[i]] = self.br.read_bits(3)? as u8;
        }
        let cl_tbl = HuffTable::build(&cl_lens)?;
        let total = hlit + hdist;
        self.lens_scratch.clear();
        self.lens_scratch.resize(total, 0);
        let mut idx = 0usize;
        while idx < total {
            let sym = self.br.decode_huff(&cl_tbl)?;
            match sym {
                0..=15 => {
                    self.lens_scratch[idx] = sym as u8;
                    idx += 1;
                }
                16 => {
                    if idx == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "repeat code with no previous length",
                        ));
                    }
                    let rep = self.br.read_bits(2)? as usize + 3;
                    let prev = self.lens_scratch[idx - 1];
                    if idx + rep > total {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Huffman length overflow",
                        ));
                    }
                    self.lens_scratch[idx..idx + rep].fill(prev);
                    idx += rep;
                }
                17 => {
                    let rep = self.br.read_bits(3)? as usize + 3;
                    if idx + rep > total {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Huffman length overflow",
                        ));
                    }
                    self.lens_scratch[idx..idx + rep].fill(0);
                    idx += rep;
                }
                18 => {
                    let rep = self.br.read_bits(7)? as usize + 11;
                    if idx + rep > total {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Huffman length overflow",
                        ));
                    }
                    self.lens_scratch[idx..idx + rep].fill(0);
                    idx += rep;
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid code-length symbol",
                    ))
                }
            }
        }
        self.dyn_lit = Some(HuffTable::build(&self.lens_scratch[..hlit])?);
        self.dyn_dist = Some(HuffTable::build(&self.lens_scratch[hlit..])?);
        Ok(())
    }

    fn decode_huffman_loop(&mut self, use_fixed: bool) -> io::Result<bool> {
        let mut block_done = false;
        while self.out_buf.len() < OUT_CHUNK {
            let sym = if use_fixed {
                self.br.decode_huff(&self.fixed_lit)?
            } else {
                self.br.decode_huff(self.dyn_lit.as_ref().unwrap())?
            };
            if sym < 256 {
                self.emit_byte(sym as u8);
            } else if sym == 256 {
                block_done = true;
                break;
            } else if sym <= 285 {
                let li = (sym - 257) as usize;
                let length = LEN_BASE[li] as usize + self.br.read_bits(LEN_EXTRA[li])? as usize;
                let dsym = if use_fixed {
                    self.br.decode_huff(&self.fixed_dist)? as usize
                } else {
                    self.br.decode_huff(self.dyn_dist.as_ref().unwrap())? as usize
                };
                if dsym >= 30 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid deflate distance symbol",
                    ));
                }
                let distance =
                    DIST_BASE[dsym] as usize + self.br.read_bits(DIST_EXTRA[dsym])? as usize;
                if distance == 0 || distance > WINDOW_SIZE {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid deflate match distance",
                    ));
                }
                self.emit_match(distance, length);
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid deflate length symbol",
                ));
            }
        }
        Ok(block_done)
    }

    fn fill_output(&mut self) -> io::Result<()> {
        self.out_buf.clear();
        self.out_pos = 0;

        while self.out_buf.len() < OUT_CHUNK {
            let start_len = self.out_buf.len();
            match self.state {
                State::Eof => break,
                State::NeedHeader => {
                    if self.read_gzip_header()? {
                        self.state = State::NeedBlock;
                    } else {
                        self.state = State::Eof;
                        break;
                    }
                }
                State::NeedBlock => {
                    self.is_final_block = self.br.read_bits(1)? != 0;
                    let btype = self.br.read_bits(2)?;
                    match btype {
                        0 => {
                            let mut hdr = [0u8; 4];
                            self.br.read_exact_aligned(&mut hdr)?;
                            let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                            let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                            if len != !nlen {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "corrupt stored deflate block",
                                ));
                            }
                            self.state = State::Stored {
                                remaining: len as usize,
                            };
                        }
                        1 => {
                            self.state = State::HuffmanFixed;
                        }
                        2 => {
                            self.read_dynamic_tables()?;
                            self.state = State::HuffmanDynamic;
                        }
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "reserved deflate block type 3",
                            ));
                        }
                    }
                }
                State::Stored { mut remaining } => {
                    let take = remaining.min(OUT_CHUNK - self.out_buf.len());
                    let out_start = self.out_buf.len();
                    self.out_buf.resize(out_start + take, 0);
                    self.br
                        .read_exact_aligned(&mut self.out_buf[out_start..out_start + take])?;
                    let slice = &self.out_buf[out_start..out_start + take];
                    let first = (WINDOW_SIZE - self.win_pos).min(slice.len());
                    self.window[self.win_pos..self.win_pos + first].copy_from_slice(&slice[..first]);
                    if first < slice.len() {
                        let rem = slice.len() - first;
                        self.window[..rem].copy_from_slice(&slice[first..]);
                        self.win_pos = rem;
                    } else {
                        self.win_pos = (self.win_pos + first) & WINDOW_MASK;
                    }
                    remaining -= take;
                    if remaining == 0 {
                        self.state = if self.is_final_block {
                            State::CheckTrailer
                        } else {
                            State::NeedBlock
                        };
                    } else {
                        self.state = State::Stored { remaining };
                    }
                }
                State::HuffmanFixed => {
                    if self.decode_huffman_loop(true)? {
                        self.state = if self.is_final_block {
                            State::CheckTrailer
                        } else {
                            State::NeedBlock
                        };
                    }
                }
                State::HuffmanDynamic => {
                    if self.decode_huffman_loop(false)? {
                        self.state = if self.is_final_block {
                            State::CheckTrailer
                        } else {
                            State::NeedBlock
                        };
                    }
                }
                State::CheckTrailer => {
                    let mut tr = [0u8; 8];
                    self.br.read_exact_aligned(&mut tr)?;
                    let expected_crc = u32::from_le_bytes([tr[0], tr[1], tr[2], tr[3]]);
                    let expected_isize = u32::from_le_bytes([tr[4], tr[5], tr[6], tr[7]]);
                    if self.crc != expected_crc || self.isize_mod != expected_isize {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "gzip trailer mismatch (crc {:08x} vs {:08x}, isize {} vs {})",
                                self.crc, expected_crc, self.isize_mod, expected_isize
                            ),
                        ));
                    }
                    self.state = State::NeedHeader;
                }
            }
            if self.out_buf.len() > start_len {
                let slice = &self.out_buf[start_len..];
                self.crc = crc32_update(self.crc, slice);
                self.isize_mod = self.isize_mod.wrapping_add(slice.len() as u32);
            }
        }
        Ok(())
    }
}

impl<R: Read> Read for GzipDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.out_pos >= self.out_buf.len() {
            self.fill_output()?;
            if self.out_buf.is_empty() {
                return Ok(0);
            }
        }
        let take = (self.out_buf.len() - self.out_pos).min(buf.len());
        buf[..take].copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + take]);
        self.out_pos += take;
        Ok(take)
    }
}

pub enum MaybeGzipReader {
    Plain(File),
    Gzip(Box<GzipDecoder<File>>),
}

impl MaybeGzipReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 2];
        let n = f.read(&mut magic)?;
        let f2 = File::open(path)?;
        if n == 2 && magic == [0x1F, 0x8B] {
            Ok(Self::Gzip(Box::new(GzipDecoder::new(f2))))
        } else {
            Ok(Self::Plain(f2))
        }
    }
}

impl Read for MaybeGzipReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(r) => r.read(buf),
            Self::Gzip(r) => r.read(buf),
        }
    }
}

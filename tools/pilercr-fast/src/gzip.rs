//! Clean-room pure-Rust RFC 1952/1951 GZIP/DEFLATE decompressor
//! (zero external crates, zero libz link).

const CRC32_TABLE: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320u32 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1usize;
    while s < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = t[s - 1][j];
            t[s][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            j += 1;
        }
        s += 1;
    }
    t
};

#[inline]
pub fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for c in chunks.by_ref() {
        let d0 = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let d1 = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = CRC32_TABLE[7][(d0 & 0xFF) as usize]
            ^ CRC32_TABLE[6][((d0 >> 8) & 0xFF) as usize]
            ^ CRC32_TABLE[5][((d0 >> 16) & 0xFF) as usize]
            ^ CRC32_TABLE[4][(d0 >> 24) as usize]
            ^ CRC32_TABLE[3][(d1 & 0xFF) as usize]
            ^ CRC32_TABLE[2][((d1 >> 8) & 0xFF) as usize]
            ^ CRC32_TABLE[1][((d1 >> 16) & 0xFF) as usize]
            ^ CRC32_TABLE[0][(d1 >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC32_TABLE[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

pub fn crc32(data: &[u8]) -> u32 {
    !crc32_update(0xFFFF_FFFFu32, data)
}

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

    #[inline(always)]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline(always)]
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
    fast: [u32; 512], // 9-bit lookup: (len << 16) | sym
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
        let mut next_code = [0u32; 16];
        let mut total = 0u16;
        let mut code = 0u32;
        for b in 1..=15 {
            offsets[b] = total;
            total += counts[b];
            code = (code + counts[b - 1] as u32) << 1;
            next_code[b] = code;
        }
        let mut symbols = vec![0u16; total as usize];
        let mut fast = [0u32; 512];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                let idx = offsets[l] as usize;
                offsets[l] += 1;
                symbols[idx] = sym as u16;
                let c = next_code[l];
                next_code[l] += 1;
                if l <= 9 {
                    let mut rev = 0usize;
                    for bit in 0..l {
                        if ((c >> (l - 1 - bit)) & 1) != 0 {
                            rev |= 1 << bit;
                        }
                    }
                    let step = 1usize << l;
                    let entry = ((l as u32) << 16) | (sym as u32);
                    let mut k = rev;
                    while k < 512 {
                        fast[k] = entry;
                        k += step;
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
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if br.bit_cnt < 9 {
            br.fill();
        }
        if br.bit_cnt > 0 {
            let entry = self.fast[(br.bit_buf & 511) as usize];
            let l = entry >> 16;
            if l != 0 && l <= br.bit_cnt {
                br.bit_buf >>= l;
                br.bit_cnt -= l;
                return Ok((entry & 0xFFFF) as u16);
            }
        }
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
    for item in lit_len.iter_mut().take(144) {
        *item = 8;
    }
    for item in lit_len.iter_mut().take(256).skip(144) {
        *item = 9;
    }
    for item in lit_len.iter_mut().take(280).skip(256) {
        *item = 7;
    }
    for item in lit_len.iter_mut().take(288).skip(280) {
        *item = 8;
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

/// Sliding-window output sink for streaming DEFLATE decompression.
/// Retains the most recent 32 KiB for LZ77 back-references and flushes
/// completed chunks to the caller callback to avoid doubling peak RAM.
struct StreamSink<'a, F: FnMut(&[u8]) -> Result<(), String>> {
    buf: Vec<u8>,
    flushed_pos: usize,
    total_len: u64,
    crc: u32,
    on_chunk: &'a mut F,
}

const SLIDE_WINDOW: usize = 32 * 1024;
const FLUSH_THRESHOLD: usize = 128 * 1024;

impl<'a, F: FnMut(&[u8]) -> Result<(), String>> StreamSink<'a, F> {
    fn new(on_chunk: &'a mut F) -> Self {
        Self {
            buf: Vec::with_capacity(FLUSH_THRESHOLD + SLIDE_WINDOW + 1024),
            flushed_pos: 0,
            total_len: 0,
            crc: 0xFFFF_FFFFu32,
            on_chunk,
        }
    }

    #[inline(always)]
    fn maybe_flush(&mut self) -> Result<(), String> {
        if self.buf.len() - self.flushed_pos >= FLUSH_THRESHOLD {
            self.flush_pending()?;
        }
        Ok(())
    }

    fn flush_pending(&mut self) -> Result<(), String> {
        if self.flushed_pos < self.buf.len() {
            let chunk = &self.buf[self.flushed_pos..];
            self.crc = crc32_update(self.crc, chunk);
            self.total_len += chunk.len() as u64;
            (self.on_chunk)(chunk)?;
            self.flushed_pos = self.buf.len();
        }
        if self.buf.len() > SLIDE_WINDOW * 2 {
            let keep_from = self.buf.len() - SLIDE_WINDOW;
            self.buf.copy_within(keep_from.., 0);
            self.buf.truncate(SLIDE_WINDOW);
            self.flushed_pos = SLIDE_WINDOW;
        }
        Ok(())
    }

    fn finish_member(&mut self) -> Result<(u32, u32), String> {
        self.flush_pending()?;
        let final_crc = !self.crc;
        let final_isize = self.total_len as u32;
        self.crc = 0xFFFF_FFFFu32;
        self.total_len = 0;
        self.buf.clear();
        self.flushed_pos = 0;
        Ok((final_crc, final_isize))
    }
}

fn decode_huffman_block<F: FnMut(&[u8]) -> Result<(), String>>(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffTable,
    dist_tbl: &HuffTable,
    sink: &mut StreamSink<'_, F>,
) -> Result<(), String> {
    loop {
        if sink.buf.len() - sink.flushed_pos >= FLUSH_THRESHOLD {
            sink.flush_pending()?;
        }
        let sym = lit_tbl.decode(br)?;
        if sym < 256 {
            sink.buf.push(sym as u8);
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
            if dist == 0 || dist > sink.buf.len() {
                return Err("invalid back-reference distance in deflate".into());
            }
            let start = sink.buf.len() - dist;
            if dist >= length {
                sink.buf.extend_from_within(start..start + length);
            } else {
                sink.buf.reserve(length);
                for _ in 0..length {
                    let b = sink.buf[sink.buf.len() - dist];
                    sink.buf.push(b);
                }
            }
        }
    }
}

pub fn decompress_gzip_streaming<F: FnMut(&[u8]) -> Result<(), String>>(
    input: &[u8],
    mut on_chunk: F,
) -> Result<(), String> {
    let mut pos = 0usize;
    let mut sink = StreamSink::new(&mut on_chunk);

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
                    sink.buf.extend_from_slice(raw);
                    sink.maybe_flush()?;
                }
                1 => {
                    decode_huffman_block(&mut br, &fixed_lit, &fixed_dist, &mut sink)?;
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
                                let prev = *lengths.last().ok_or_else(|| {
                                    "invalid repeat in deflate code lengths".to_string()
                                })?;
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
                    decode_huffman_block(&mut br, &lit_tbl, &dist_tbl, &mut sink)?;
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
        let (actual_crc, actual_isize) = sink.finish_member()?;
        if actual_crc != expected_crc || actual_isize != expected_isize {
            return Err("gzip CRC32/ISIZE checksum mismatch".into());
        }
        pos += 8;
    }

    Ok(())
}

pub fn decompress_gzip(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len().saturating_mul(3));
    decompress_gzip_streaming(input, |chunk| {
        out.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok(out)
}

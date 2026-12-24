//! Minimal, zero-dependency RFC 1952 (gzip) + RFC 1951 (DEFLATE) decompressor.
//! Enables direct in-process reading of `.aln.gz`, `.a3m.gz`, and `.fa.gz`
//! without spawning subprocesses or linking `libz`.

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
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
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.fill();
            if self.bits < n {
                return Err("truncated gzip stream".to_string());
            }
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes_aligned(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let mut rem = len;
        while rem > 0 && self.bits >= 8 {
            out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            rem -= 1;
        }
        if self.pos + rem > self.data.len() {
            return Err("truncated gzip stored block".to_string());
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(())
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err("invalid Huffman code length".to_string());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total += counts[bits];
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

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in gzip stream".to_string())
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit = [0u8; 288];
    for x in &mut lit[0..144] { *x = 8; }
    for x in &mut lit[144..256] { *x = 9; }
    for x in &mut lit[256..280] { *x = 7; }
    for x in &mut lit[280..288] { *x = 8; }
    let dist = [5u8; 32];
    (HuffTable::build(&lit).unwrap(), HuffTable::build(&dist).unwrap())
}

fn inflate_huff(
    br: &mut BitReader<'_>,
    lit: &HuffTable,
    dist: &HuffTable,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let sym = lit.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = (sym - 257) as usize;
            if li >= 29 {
                return Err("invalid DEFLATE length symbol".to_string());
            }
            let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li])? as usize;
            let ds = dist.decode(br)? as usize;
            if ds >= 30 {
                return Err("invalid DEFLATE distance symbol".to_string());
            }
            let distance = DIST_BASE[ds] as usize + br.read_bits(DIST_EXTRA[ds])? as usize;
            if distance == 0 || distance > out.len() {
                return Err("invalid DEFLATE lookback distance".to_string());
            }
            let start = out.len() - distance;
            for k in 0..length {
                let b = out[start + (k % distance)];
                out.push(b);
            }
        }
    }
}

fn inflate_dynamic(br: &mut BitReader<'_>, out: &mut Vec<u8>) -> Result<(), String> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_tab = HuffTable::build(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_tab.decode(br)?;
        if sym < 16 {
            lens.push(sym as u8);
        } else if sym == 16 {
            let prev = *lens.last().ok_or_else(|| "invalid repeat in DEFLATE header".to_string())?;
            let rep = br.read_bits(2)? as usize + 3;
            for _ in 0..rep { lens.push(prev); }
        } else if sym == 17 {
            let rep = br.read_bits(3)? as usize + 3;
            for _ in 0..rep { lens.push(0); }
        } else if sym == 18 {
            let rep = br.read_bits(7)? as usize + 11;
            for _ in 0..rep { lens.push(0); }
        } else {
            return Err("invalid code-length symbol".to_string());
        }
    }
    if lens.len() > total {
        return Err("DEFLATE code-length overflow".to_string());
    }
    let lit_tab = HuffTable::build(&lens[..hlit])?;
    let dist_tab = HuffTable::build(&lens[hlit..total])?;
    inflate_huff(br, &lit_tab, &dist_tab, out)
}

/// Decompress a gzip buffer (handles multi-member gzip streams).
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err("invalid gzip magic header".to_string());
        }
        if data[pos + 2] != 8 {
            return Err("unsupported gzip compression method".to_string());
        }
        let flg = data[pos + 3];
        pos += 10;
        if (flg & 0x04) != 0 {
            if pos + 2 > data.len() { return Err("truncated gzip FEXTRA".to_string()); }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if (flg & 0x08) != 0 {
            while pos < data.len() && data[pos] != 0 { pos += 1; }
            pos += 1;
        }
        if (flg & 0x10) != 0 {
            while pos < data.len() && data[pos] != 0 { pos += 1; }
            pos += 1;
        }
        if (flg & 0x02) != 0 {
            pos += 2;
        }
        if pos > data.len() {
            return Err("truncated gzip header".to_string());
        }
        let mut br = BitReader::new(&data[pos..]);
        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    let len = br.read_u16_aligned()?;
                    let nlen = br.read_u16_aligned()?;
                    if len != !nlen {
                        return Err("corrupt gzip stored block length".to_string());
                    }
                    br.read_bytes_aligned(len as usize, &mut out)?;
                }
                1 => {
                    let (lt, dt) = fixed_tables();
                    inflate_huff(&mut br, &lt, &dt, &mut out)?;
                }
                2 => {
                    inflate_dynamic(&mut br, &mut out)?;
                }
                _ => return Err("invalid DEFLATE block type".to_string()),
            }
            if bfinal != 0 {
                break;
            }
        }
        br.align_byte();
        let consumed = br.pos - (br.bits as usize / 8);
        pos += consumed;
        if pos + 8 > data.len() {
            return Err("truncated gzip trailer".to_string());
        }
        pos += 8; // CRC32 + ISIZE
    }
    Ok(out)
}

/// Read a file, automatically gunzipping if magic bytes `0x1f 0x8b` are present.
pub fn read_maybe_gz(path: &str) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("Cannot open file '{}': {}", path, e))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        gunzip(&raw).map_err(|e| format!("Failed to decompress gzip file '{}': {}", path, e))
    } else {
        Ok(raw)
    }
}

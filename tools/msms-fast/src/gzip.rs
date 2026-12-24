//! Clean-room std-only RFC 1952 (GZIP) + RFC 1951 (DEFLATE) reader.
//! Allows native reading of .xyzr.gz, .xyzrn.gz, .pdb.gz, and .cif.gz with
//! zero external crates and zero libz shared-library linkage.

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub fn read_file_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("cannot open '{}': {}", path.display(), e))?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)
        .map_err(|e| format!("cannot read '{}': {}", path.display(), e))?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        inflate_gzip(&raw).map_err(|e| format!("gzip error in '{}': {}", path.display(), e))
    } else {
        Ok(raw)
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, buf: 0, bits: 0 }
    }

    #[inline]
    fn fill(&mut self, n: u32) -> Result<(), String> {
        while self.bits < n {
            if self.pos >= self.data.len() {
                return Err("unexpected end of deflate stream".to_string());
            }
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n)?;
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

    fn read_aligned_bytes(&mut self, n: usize, out: &mut Vec<u8>) -> Result<(), String> {
        self.align_byte();
        let mut left = n;
        while left > 0 && self.bits >= 8 {
            out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            left -= 1;
        }
        if self.pos + left > self.data.len() {
            return Err("truncated stored deflate block".to_string());
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + left]);
        self.pos += left;
        Ok(())
    }

    fn byte_pos(&self) -> usize {
        self.pos - (self.bits as usize / 8)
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
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offs[bits] = total;
            total = total.checked_add(counts[bits]).ok_or("Huffman overflow")?;
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                symbols[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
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
        Err("invalid Huffman code".to_string())
    }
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

fn read_dynamic_tables(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable), String> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("invalid dynamic Huffman header".to_string());
    }
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_tab = HuffTable::build(&cl_lens)?;
    let mut lens = Vec::with_capacity(hlit + hdist);
    while lens.len() < hlit + hdist {
        let sym = cl_tab.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let rep = br.read_bits(2)? as usize + 3;
                let prev = *lens.last().ok_or("repeat without previous code length")?;
                for _ in 0..rep { lens.push(prev); }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                for _ in 0..rep { lens.push(0); }
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                for _ in 0..rep { lens.push(0); }
            }
            _ => return Err("bad code-length symbol".to_string()),
        }
    }
    if lens.len() != hlit + hdist {
        return Err("code-length table size mismatch".to_string());
    }
    let ll = HuffTable::build(&lens[..hlit])?;
    let dd = HuffTable::build(&lens[hlit..])?;
    Ok((ll, dd))
}

fn inflate_block_huff(
    br: &mut BitReader<'_>,
    ll: &HuffTable,
    dd: &HuffTable,
    out: &mut Vec<u8>,
) -> Result<(), String> {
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
    loop {
        let sym = ll.decode(br)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= 29 {
                return Err("invalid length symbol".to_string());
            }
            let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
            let dsym = dd.decode(br)? as usize;
            if dsym >= 30 {
                return Err("invalid distance symbol".to_string());
            }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
            if dist == 0 || dist > out.len() {
                return Err("distance exceeds output buffer".to_string());
            }
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    Ok(())
}

pub fn inflate_gzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < data.len() {
        if off + 18 > data.len() || data[off] != 0x1f || data[off + 1] != 0x8b {
            return Err("invalid gzip magic".to_string());
        }
        if data[off + 2] != 8 {
            return Err("unsupported gzip compression method".to_string());
        }
        let flg = data[off + 3];
        off += 10;
        if flg & 0x04 != 0 {
            if off + 2 > data.len() { return Err("truncated FEXTRA".to_string()); }
            let xlen = u16::from_le_bytes([data[off], data[off + 1]]) as usize;
            off += 2 + xlen;
        }
        if flg & 0x08 != 0 {
            while off < data.len() && data[off] != 0 { off += 1; }
            off += 1;
        }
        if flg & 0x10 != 0 {
            while off < data.len() && data[off] != 0 { off += 1; }
            off += 1;
        }
        if flg & 0x02 != 0 {
            off += 2;
        }
        if off > data.len() {
            return Err("truncated gzip header".to_string());
        }

        let mut br = BitReader::new(data, off);
        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    br.align_byte();
                    let len = br.read_bits(16)? as u16;
                    let nlen = br.read_bits(16)? as u16;
                    if len != !nlen {
                        return Err("corrupt stored deflate block".to_string());
                    }
                    br.read_aligned_bytes(len as usize, &mut out)?;
                }
                1 => {
                    let (ll, dd) = fixed_tables();
                    inflate_block_huff(&mut br, &ll, &dd, &mut out)?;
                }
                2 => {
                    let (ll, dd) = read_dynamic_tables(&mut br)?;
                    inflate_block_huff(&mut br, &ll, &dd, &mut out)?;
                }
                _ => return Err("reserved deflate block type".to_string()),
            }
            if bfinal != 0 {
                break;
            }
        }
        br.align_byte();
        let next = br.byte_pos();
        if next + 8 > data.len() {
            return Err("truncated gzip trailer".to_string());
        }
        off = next + 8;
    }
    Ok(out)
}

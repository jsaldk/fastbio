use crate::simd::crc32;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::thread;

pub const BGZF_MAX_BLOCK_SIZE: usize = 65536;
pub const BGZF_EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43,
    0x02, 0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

// RFC 1951 lookup tables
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
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const HUFF_FAST_BITS: usize = 9;
const HUFF_FAST_MASK: usize = (1 << HUFF_FAST_BITS) - 1;

#[derive(Clone)]
struct HuffTable {
    fast: [u32; 1 << HUFF_FAST_BITS], // (sym << 5) | len
    slow_syms: Vec<u16>,
    slow_lens: Vec<u8>,
    max_bits: u8,
    counts: [u16; 16],
    offsets: [u16; 16],
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        for &l in lengths {
            if l > 15 {
                return Err("Huffman code length > 15".to_string());
            }
            if l > 0 {
                counts[l as usize] += 1;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        let mut offsets = [0u16; 16];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        let mut total = 0u16;
        for bits in 1..=15 {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }

        let mut fast = [0u32; 1 << HUFF_FAST_BITS];
        let mut slow_syms = vec![0u16; total as usize];
        let mut slow_lens = vec![0u8; total as usize];
        let mut cur_off = offsets;

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as usize;
            let idx = cur_off[l] as usize;
            cur_off[l] += 1;
            slow_syms[idx] = sym as u16;
            slow_lens[idx] = len;

            let c = next_code[l];
            next_code[l] += 1;
            if l <= HUFF_FAST_BITS {
                // Reverse bits for LSB-first stream
                let mut rev = 0usize;
                for b in 0..l {
                    rev |= (((c >> (l - 1 - b)) & 1) as usize) << b;
                }
                let entry = ((sym as u32) << 5) | (len as u32);
                let step = 1usize << l;
                let mut slot = rev;
                while slot < (1 << HUFF_FAST_BITS) {
                    fast[slot] = entry;
                    slot += step;
                }
            }
        }

        Ok(Self {
            fast,
            slow_syms,
            slow_lens,
            max_bits,
            counts,
            offsets,
        })
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    #[inline]
    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err("unexpected end of deflate stream".to_string());
            }
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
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
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let mut bytes = [0u8; 2];
        for b in &mut bytes {
            *b = self.read_bits(8)? as u8;
        }
        Ok(u16::from_le_bytes(bytes))
    }

    #[inline]
    fn decode_huff(&mut self, tbl: &HuffTable) -> Result<u16, String> {
        self.refill();
        let entry = tbl.fast[(self.buf as usize) & HUFF_FAST_MASK];
        if entry != 0 {
            let len = entry & 31;
            if len <= self.bits {
                self.buf >>= len;
                self.bits -= len;
                return Ok((entry >> 5) as u16);
            }
        }
        // Slow path for codes > HUFF_FAST_BITS
        let mut code = 0u32;
        let mut first = 0u32;
        let mut idx = 0u32;
        for len in 1..=tbl.max_bits as usize {
            if self.bits == 0 {
                self.refill();
                if self.bits == 0 {
                    return Err("truncated Huffman code".to_string());
                }
            }
            code = (code << 1) | ((self.buf & 1) as u32);
            self.buf >>= 1;
            self.bits -= 1;
            let count = tbl.counts[len] as u32;
            if code < first + count {
                let off = tbl.offsets[len] as u32 + (code - first);
                return Ok(tbl.slow_syms[off as usize]);
            }
            idx += count;
            let _ = idx;
            first = (first + count) << 1;
        }
        Err("invalid Huffman code".to_string())
    }
}

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit_lens = [0u8; 288];
    for i in 0..=143 {
        lit_lens[i] = 8;
    }
    for i in 144..=255 {
        lit_lens[i] = 9;
    }
    for i in 256..=279 {
        lit_lens[i] = 7;
    }
    for i in 280..=287 {
        lit_lens[i] = 8;
    }
    let dist_lens = [5u8; 32];
    (
        HuffTable::build(&lit_lens).unwrap(),
        HuffTable::build(&dist_lens).unwrap(),
    )
}

pub fn inflate_raw(input: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let mut br = BitReader::new(input);
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored block
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err("invalid stored block length".to_string());
                }
                // Consume buffered bytes first
                let mut rem = len;
                while rem > 0 && br.bits >= 8 {
                    out.push((br.buf & 0xff) as u8);
                    br.buf >>= 8;
                    br.bits -= 8;
                    rem -= 1;
                }
                if br.pos + rem > br.data.len() {
                    return Err("truncated stored block".to_string());
                }
                out.extend_from_slice(&br.data[br.pos..br.pos + rem]);
                br.pos += rem;
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    fixed_tables()
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lengths = vec![0u8; total];
                    let mut i = 0;
                    while i < total {
                        let sym = br.decode_huff(&cl_tbl)? as usize;
                        match sym {
                            0..=15 => {
                                lengths[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("repeat code at start".to_string());
                                }
                                let rep = br.read_bits(2)? as usize + 3;
                                let val = lengths[i - 1];
                                if i + rep > total {
                                    return Err("repeat overflow".to_string());
                                }
                                for _ in 0..rep {
                                    lengths[i] = val;
                                    i += 1;
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                if i + rep > total {
                                    return Err("repeat zero overflow".to_string());
                                }
                                i += rep;
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                if i + rep > total {
                                    return Err("repeat zero overflow".to_string());
                                }
                                i += rep;
                            }
                            _ => return Err("invalid code-length symbol".to_string()),
                        }
                    }
                    (
                        HuffTable::build(&lengths[..hlit])?,
                        HuffTable::build(&lengths[hlit..])?,
                    )
                };

                loop {
                    let sym = br.decode_huff(&lit_tbl)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = (sym - 257) as usize;
                        if lidx >= 29 {
                            return Err("invalid length symbol".to_string());
                        }
                        let extra = LEN_EXTRA[lidx] as u32;
                        let len = LEN_BASE[lidx] as usize
                            + if extra > 0 { br.read_bits(extra)? as usize } else { 0 };
                        let dsym = br.decode_huff(&dist_tbl)? as usize;
                        if dsym >= 30 {
                            return Err("invalid distance symbol".to_string());
                        }
                        let dextra = DIST_EXTRA[dsym] as u32;
                        let dist = DIST_BASE[dsym] as usize
                            + if dextra > 0 { br.read_bits(dextra)? as usize } else { 0 };
                        if dist == 0 || dist > out.len() {
                            return Err("invalid back-reference distance".to_string());
                        }
                        if dist >= len {
                            let start = out.len() - dist;
                            let end = start + len;
                            let cur = out.len();
                            out.reserve(len);
                            unsafe {
                                let ptr = out.as_mut_ptr();
                                std::ptr::copy_nonoverlapping(ptr.add(start), ptr.add(cur), len);
                                out.set_len(cur + len);
                            }
                            let _ = end;
                        } else {
                            let start = out.len() - dist;
                            for j in 0..len {
                                let b = out[start + j];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => return Err("invalid deflate block type 3".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(())
}

// Fast RFC 1951 BitWriter for fixed-Huffman LZ77 compression
struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self { out: Vec::with_capacity(cap), buf: 0, bits: 0 }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn write_fixed_lit(&mut self, sym: u32) {
        // Fixed Huffman codes (bit-reversed for LSB-first stream)
        let (code, len) = if sym <= 143 {
            (0x30u32 + sym, 8u32)
        } else if sym <= 255 {
            (0x190u32 + (sym - 144), 9u32)
        } else if sym <= 279 {
            (sym - 256, 7u32)
        } else {
            (0xC0u32 + (sym - 280), 8u32)
        };
        let rev = reverse_bits(code, len);
        self.write_bits(rev, len);
    }

    #[inline]
    fn write_match(&mut self, len: usize, dist: usize) {
        // Length code
        let mut lidx = 28usize;
        for i in 0..28 {
            if len < LEN_BASE[i + 1] as usize {
                lidx = i;
                break;
            }
        }
        self.write_fixed_lit(257 + lidx as u32);
        let lex = LEN_EXTRA[lidx] as u32;
        if lex > 0 {
            self.write_bits((len - LEN_BASE[lidx] as usize) as u32, lex);
        }

        // Distance code (5-bit fixed reversed)
        let mut didx = 29usize;
        for i in 0..29 {
            if dist < DIST_BASE[i + 1] as usize {
                didx = i;
                break;
            }
        }
        self.write_bits(reverse_bits(didx as u32, 5), 5);
        let dex = DIST_EXTRA[didx] as u32;
        if dex > 0 {
            self.write_bits((dist - DIST_BASE[didx] as usize) as u32, dex);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xff) as u8);
        }
        self.out
    }
}

#[inline]
fn reverse_bits(mut code: u32, len: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..len {
        r = (r << 1) | (code & 1);
        code >>= 1;
    }
    r
}

pub fn deflate_fixed_lz77(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        // Empty fixed block: BFINAL=1, BTYPE=01, EOB=0 (7 zero bits)
        return vec![0x03, 0x00];
    }
    let mut bw = BitWriter::with_capacity(input.len() / 2 + 16);
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(1, 2); // BTYPE = 01 (fixed Huffman)

    let mut head = [u32::MAX; 16384];
    let n = input.len();
    let mut i = 0usize;
    while i < n {
        if i + 4 <= n {
            let h = hash4(&input[i..i + 4]);
            let prev = head[h];
            head[h] = i as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist > 0 && dist <= 32768 && input[p..p + 4] == input[i..i + 4] {
                    let max_len = (n - i).min(258);
                    let mut mlen = 4usize;
                    while mlen < max_len && input[p + mlen] == input[i + mlen] {
                        mlen += 1;
                    }
                    bw.write_match(mlen, dist);
                    // Update hash for a couple positions inside the match
                    if mlen > 2 {
                        let limit = (i + mlen).min(n.saturating_sub(4));
                        let mut k = i + 1;
                        while k < limit {
                            head[hash4(&input[k..k + 4])] = k as u32;
                            k += 2;
                        }
                    }
                    i += mlen;
                    continue;
                }
            }
        }
        bw.write_fixed_lit(input[i] as u32);
        i += 1;
    }
    bw.write_fixed_lit(256); // EOB
    let comp = bw.finish();
    // If fixed Huffman expanded incompressible data, emit a stored block instead
    if comp.len() > input.len() + 5 {
        let mut s = Vec::with_capacity(input.len() + 5);
        s.push(0x01); // BFINAL=1, BTYPE=00
        let l = input.len() as u16;
        s.extend_from_slice(&l.to_le_bytes());
        s.extend_from_slice(&(!l).to_le_bytes());
        s.extend_from_slice(input);
        return s;
    }
    comp
}

#[inline]
fn hash4(b: &[u8]) -> usize {
    let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    ((v.wrapping_mul(0x9E3779B1)) >> 18) as usize & 0x3FFF
}

pub fn compress_bgzf_block(uncomp: &[u8]) -> Vec<u8> {
    debug_assert!(uncomp.len() <= BGZF_MAX_BLOCK_SIZE);
    let cdata = deflate_fixed_lz77(uncomp);
    let crc = crc32(uncomp);
    let bsize = (18 + cdata.len() + 8 - 1) as u16;
    let mut blk = Vec::with_capacity(18 + cdata.len() + 8);
    blk.extend_from_slice(&[
        0x1f, 0x8b, 0x08, 0x04, // ID1, ID2, CM=deflate, FLG=FEXTRA
        0x00, 0x00, 0x00, 0x00, // MTIME
        0x00, 0xff, // XFL, OS
        0x06, 0x00, // XLEN = 6
        b'B', b'C', // SI1, SI2
        0x02, 0x00, // SLEN = 2
    ]);
    blk.extend_from_slice(&bsize.to_le_bytes());
    blk.extend_from_slice(&cdata);
    blk.extend_from_slice(&crc.to_le_bytes());
    blk.extend_from_slice(&(uncomp.len() as u32).to_le_bytes());
    blk
}

#[derive(Copy, Clone, Debug)]
struct BgzfSpan {
    payload_start: usize,
    payload_end: usize,
    expected_crc: u32,
    expected_isize: u32,
}

fn scan_bgzf_blocks(data: &[u8]) -> Result<Vec<BgzfSpan>, String> {
    let mut spans = Vec::with_capacity(data.len() / 16384 + 16);
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 18 > data.len() {
            return Err("truncated BGZF block header".to_string());
        }
        if data[pos] != 0x1f || data[pos + 1] != 0x8b || data[pos + 2] != 0x08 {
            return Err("invalid BGZF gzip header".to_string());
        }
        let flg = data[pos + 3];
        if (flg & 0x04) == 0 {
            return Err("gzip stream is missing BGZF FEXTRA flag".to_string());
        }
        let xlen = u16::from_le_bytes([data[pos + 10], data[pos + 11]]) as usize;
        let extra_start = pos + 12;
        let extra_end = extra_start + xlen;
        if extra_end > data.len() {
            return Err("truncated BGZF extra field".to_string());
        }
        let mut p = extra_start;
        let mut bsize = None;
        while p + 4 <= extra_end {
            let si1 = data[p];
            let si2 = data[p + 1];
            let slen = u16::from_le_bytes([data[p + 2], data[p + 3]]) as usize;
            p += 4;
            if p + slen > extra_end {
                return Err("truncated BGZF subfield".to_string());
            }
            if si1 == b'B' && si2 == b'C' && slen == 2 {
                bsize = Some(u16::from_le_bytes([data[p], data[p + 1]]) as usize);
            }
            p += slen;
        }
        let block_len = match bsize {
            Some(bs) => bs + 1,
            None => return Err("gzip stream missing BGZF BC subfield".to_string()),
        };
        if pos + block_len > data.len() || block_len < extra_end - pos + 8 {
            return Err("corrupt BGZF block length".to_string());
        }
        let trailer = pos + block_len - 8;
        let crc = u32::from_le_bytes([
            data[trailer],
            data[trailer + 1],
            data[trailer + 2],
            data[trailer + 3],
        ]);
        let isize = u32::from_le_bytes([
            data[trailer + 4],
            data[trailer + 5],
            data[trailer + 6],
            data[trailer + 7],
        ]);
        spans.push(BgzfSpan {
            payload_start: extra_end,
            payload_end: trailer,
            expected_crc: crc,
            expected_isize: isize,
        });
        pos += block_len;
    }
    Ok(spans)
}

pub fn is_bgzf_header(data: &[u8]) -> bool {
    data.len() >= 18 && data[0] == 0x1f && data[1] == 0x8b && data[2] == 0x08 && (data[3] & 0x04) != 0
}

pub fn is_raw_bam(data: &[u8]) -> bool {
    data.len() >= 4 && &data[..4] == b"BAM\x01"
}

fn inflate_span(data: &[u8], sp: BgzfSpan) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(sp.expected_isize as usize);
    if sp.expected_isize == 0 && sp.payload_end - sp.payload_start == 2 {
        return Ok(out);
    }
    inflate_raw(&data[sp.payload_start..sp.payload_end], &mut out)?;
    if out.len() as u32 != sp.expected_isize {
        return Err(format!(
            "BGZF ISIZE mismatch: got {}, expected {}",
            out.len(),
            sp.expected_isize
        ));
    }
    let c = crc32(&out);
    if c != sp.expected_crc {
        return Err(format!(
            "BGZF CRC32 mismatch: got 0x{:08x}, expected 0x{:08x}",
            c, sp.expected_crc
        ));
    }
    Ok(out)
}

pub fn read_bam_bytes_from_slice(raw: &[u8], threads: usize) -> Result<Vec<u8>, String> {
    if is_raw_bam(raw) {
        return Ok(raw.to_vec());
    }
    if !is_bgzf_header(raw) {
        return Err("input is not a valid BGZF or uncompressed BAM file".to_string());
    }
    let spans = scan_bgzf_blocks(raw)?;
    if spans.is_empty() {
        return Err("empty BGZF stream".to_string());
    }
    let n_threads = threads.max(1).min(spans.len());
    if n_threads == 1 || spans.len() < 4 {
        let total_est: usize = spans.iter().map(|s| s.expected_isize as usize).sum();
        let mut out = Vec::with_capacity(total_est);
        for sp in spans {
            let chunk = inflate_span(raw, sp)?;
            out.extend_from_slice(&chunk);
        }
        return Ok(out);
    }

    let chunk_size = (spans.len() + n_threads - 1) / n_threads;
    let results: Vec<Result<Vec<u8>, String>> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for sp_chunk in spans.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<Vec<u8>, String> {
                let est: usize = sp_chunk.iter().map(|s| s.expected_isize as usize).sum();
                let mut local = Vec::with_capacity(est);
                for &sp in sp_chunk {
                    let mut tmp = Vec::with_capacity(sp.expected_isize as usize);
                    if !(sp.expected_isize == 0 && sp.payload_end - sp.payload_start == 2) {
                        inflate_raw(&raw[sp.payload_start..sp.payload_end], &mut tmp)?;
                        if tmp.len() as u32 != sp.expected_isize {
                            return Err("BGZF ISIZE mismatch".to_string());
                        }
                        if crc32(&tmp) != sp.expected_crc {
                            return Err("BGZF CRC32 mismatch".to_string());
                        }
                    }
                    local.extend_from_slice(&tmp);
                }
                Ok(local)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total = 0usize;
    for r in &results {
        total += r.as_ref().map(|v| v.len()).unwrap_or(0);
    }
    let mut out = Vec::with_capacity(total);
    for r in results {
        out.extend_from_slice(&r?);
    }
    Ok(out)
}

pub fn read_bam_file(path: &Path, threads: usize) -> Result<Vec<u8>, String> {
    let mut f = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    read_bam_bytes_from_slice(&raw, threads)
}

pub fn read_bam_stdin(threads: usize) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    io::stdin()
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read stdin: {}", e))?;
    read_bam_bytes_from_slice(&raw, threads)
}

pub fn write_bam_bytes<W: Write>(
    writer: &mut W,
    uncompressed: &[u8],
    compress: bool,
    threads: usize,
) -> Result<(), String> {
    if !compress {
        writer
            .write_all(uncompressed)
            .map_err(|e| format!("write error: {}", e))?;
        return Ok(());
    }
    let block_count = (uncompressed.len() + BGZF_MAX_BLOCK_SIZE - 1) / BGZF_MAX_BLOCK_SIZE;
    let n_threads = threads.max(1).min(block_count.max(1));
    if n_threads == 1 || block_count < 4 {
        for chunk in uncompressed.chunks(BGZF_MAX_BLOCK_SIZE) {
            let blk = compress_bgzf_block(chunk);
            writer.write_all(&blk).map_err(|e| format!("write error: {}", e))?;
        }
    } else {
        let chunks: Vec<&[u8]> = uncompressed.chunks(BGZF_MAX_BLOCK_SIZE).collect();
        let per_worker = (chunks.len() + n_threads - 1) / n_threads;
        let parts: Vec<Vec<u8>> = thread::scope(|scope| {
            let mut handles = Vec::new();
            for group in chunks.chunks(per_worker) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    for &c in group {
                        let blk = compress_bgzf_block(c);
                        local.extend_from_slice(&blk);
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for p in parts {
            writer.write_all(&p).map_err(|e| format!("write error: {}", e))?;
        }
    }
    writer
        .write_all(&BGZF_EOF_BLOCK)
        .map_err(|e| format!("write error: {}", e))?;
    Ok(())
}

pub fn write_bam_file(path: &Path, uncompressed: &[u8], threads: usize) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut bw = io::BufWriter::with_capacity(256 * 1024, &mut f);
    write_bam_bytes(&mut bw, uncompressed, true, threads)?;
    bw.flush().map_err(|e| format!("flush error: {}", e))
}

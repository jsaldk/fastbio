use crate::simd::crc32;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

pub const BGZF_MAX_BLOCK_SIZE: usize = 65536;
pub const BGZF_EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43,
    0x02, 0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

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

const HUFF_FAST_BITS: usize = 10;
const HUFF_FAST_SIZE: usize = 1 << HUFF_FAST_BITS;
const HUFF_FAST_MASK: usize = HUFF_FAST_SIZE - 1;
// Upper bound for RFC 1951 288-symbol Huffman subtable entries with a 10-bit root fits well under 1024.
const HUFF_SUB_SIZE: usize = 1024;
const HUFF_LINK_BIT: u32 = 1 << 31;

/// Stack-allocated two-level LSB-first Huffman lookup table (zero heap allocations).
/// Primary entries:
/// - `0`: invalid/unused
/// - bit 31 == 0: direct hit `(sym << 5) | len`
/// - bit 31 == 1: subtable link `HUFF_LINK_BIT | (sub_offset << 5) | sub_bits`
#[derive(Clone)]
struct HuffTable {
    fast: [u32; HUFF_FAST_SIZE],
    sub: [u32; HUFF_SUB_SIZE],
    sub_used: usize,
}

impl HuffTable {
    const fn empty() -> Self {
        Self {
            fast: [0; HUFF_FAST_SIZE],
            sub: [0; HUFF_SUB_SIZE],
            sub_used: 0,
        }
    }

    fn build(&mut self, lengths: &[u8]) -> Result<(), String> {
        self.fast.fill(0);
        self.sub_used = 0;

        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &l in lengths {
            let lu = l as usize;
            if lu > 15 {
                return Err("Huffman code length > 15".to_string());
            }
            if lu > 0 {
                counts[lu] += 1;
                if lu > max_bits {
                    max_bits = lu;
                }
            }
        }
        if max_bits == 0 {
            return Ok(());
        }

        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }

        // Fast path: all codes fit in the 9-bit primary table.
        if max_bits <= HUFF_FAST_BITS {
            for (sym, &len) in lengths.iter().enumerate() {
                let l = len as usize;
                if l == 0 {
                    continue;
                }
                let c = next_code[l];
                next_code[l] += 1;
                let rev = rev_bits(c, l);
                let entry = ((sym as u32) << 5) | (l as u32);
                let step = 1usize << l;
                let mut slot = rev;
                while slot < HUFF_FAST_SIZE {
                    self.fast[slot] = entry;
                    slot += step;
                }
            }
            return Ok(());
        }

        // Two-level table: first find max code length per 9-bit root bucket.
        let mut save_code = next_code;
        let mut bucket_max = [0u8; HUFF_FAST_SIZE];
        for &len in lengths {
            let l = len as usize;
            if l == 0 {
                continue;
            }
            let c = save_code[l];
            save_code[l] += 1;
            if l > HUFF_FAST_BITS {
                let rev = rev_bits(c, l);
                let root = rev & HUFF_FAST_MASK;
                if len > bucket_max[root] {
                    bucket_max[root] = len;
                }
            }
        }

        // Allocate subtables for overflowing buckets.
        for root in 0..HUFF_FAST_SIZE {
            let bm = bucket_max[root] as usize;
            if bm > HUFF_FAST_BITS {
                let sub_bits = bm - HUFF_FAST_BITS;
                let sub_len = 1usize << sub_bits;
                let off = self.sub_used;
                if off + sub_len > HUFF_SUB_SIZE {
                    return Err("Huffman subtable overflow".to_string());
                }
                self.sub[off..off + sub_len].fill(0);
                self.sub_used = off + sub_len;
                self.fast[root] = HUFF_LINK_BIT | ((off as u32) << 5) | (sub_bits as u32);
            }
        }

        // Fill primary and secondary entries.
        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l == 0 {
                continue;
            }
            let c = next_code[l];
            next_code[l] += 1;
            let rev = rev_bits(c, l);
            let entry = ((sym as u32) << 5) | (l as u32);
            if l <= HUFF_FAST_BITS {
                let step = 1usize << l;
                let mut slot = rev;
                while slot < HUFF_FAST_SIZE {
                    self.fast[slot] = entry;
                    slot += step;
                }
            } else {
                let root = rev & HUFF_FAST_MASK;
                let link = self.fast[root];
                let sub_bits = (link & 31) as usize;
                let sub_off = ((link & !HUFF_LINK_BIT) >> 5) as usize;
                let sub_size = 1usize << sub_bits;
                let sub_start = rev >> HUFF_FAST_BITS;
                let step = 1usize << (l - HUFF_FAST_BITS);
                let mut idx = sub_start;
                while idx < sub_size {
                    self.sub[sub_off + idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn rev_bits(mut code: u32, len: usize) -> usize {
    // 16-bit reverse via intrinsic, shifted down to `len`.
    let r = (code as u16).reverse_bits() as usize;
    let _ = &mut code;
    r >> (16 - len)
}

fn fixed_tables() -> &'static (HuffTable, HuffTable) {
    static FIXED: OnceLock<(HuffTable, HuffTable)> = OnceLock::new();
    FIXED.get_or_init(|| {
        let mut lit_lens = [0u8; 288];
        for b in &mut lit_lens[0..=143] {
            *b = 8;
        }
        for b in &mut lit_lens[144..=255] {
            *b = 9;
        }
        for b in &mut lit_lens[256..=279] {
            *b = 7;
        }
        for b in &mut lit_lens[280..=287] {
            *b = 8;
        }
        let dist_lens = [5u8; 32];
        let mut lt = HuffTable::empty();
        let mut dt = HuffTable::empty();
        lt.build(&lit_lens).unwrap();
        dt.build(&dist_lens).unwrap();
        (lt, dt)
    })
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            let v = unsafe {
                u64::from_le_bytes(
                    (self.data.as_ptr().add(self.pos) as *const [u8; 8]).read_unaligned(),
                )
            };
            let consumed = (63 - self.bits) >> 3;
            self.buf |= v << self.bits;
            self.pos += consumed as usize;
            self.bits += consumed * 8;
        } else {
            self.refill_slow();
        }
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline(always)]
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

    #[inline(always)]
    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    #[inline(always)]
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    #[inline(always)]
    fn decode_huff(&mut self, tbl: &HuffTable) -> Result<u16, String> {
        if self.bits < 15 {
            self.refill();
        }
        let entry = tbl.fast[(self.buf as usize) & HUFF_FAST_MASK];
        if (entry & HUFF_LINK_BIT) == 0 {
            let len = entry & 31;
            if len == 0 || len > self.bits {
                return Err("invalid or truncated Huffman code".to_string());
            }
            self.buf >>= len;
            self.bits -= len;
            Ok((entry >> 5) as u16)
        } else {
            let sub_bits = entry & 31;
            let sub_off = ((entry & !HUFF_LINK_BIT) >> 5) as usize;
            let idx = ((self.buf >> HUFF_FAST_BITS) as usize) & ((1usize << sub_bits) - 1);
            let e2 = tbl.sub[sub_off + idx];
            let len = e2 & 31;
            if len == 0 || len > self.bits {
                return Err("invalid or truncated Huffman code".to_string());
            }
            self.buf >>= len;
            self.bits -= len;
            Ok((e2 >> 5) as u16)
        }
    }
}

/// Reusable scratch state for zero-allocation BGZF inflation.
pub struct InflateCtx {
    lit: HuffTable,
    dist: HuffTable,
    cl: HuffTable,
}

impl InflateCtx {
    pub fn new() -> Self {
        Self {
            lit: HuffTable::empty(),
            dist: HuffTable::empty(),
            cl: HuffTable::empty(),
        }
    }

    pub fn inflate_raw(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
        let mut br = BitReader::new(input);
        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    let len = br.read_u16_aligned()? as usize;
                    let nlen = br.read_u16_aligned()?;
                    if (len as u16) != !nlen {
                        return Err("invalid stored block length".to_string());
                    }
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
                        let f = fixed_tables();
                        (&f.0, &f.1)
                    } else {
                        let hlit = br.read_bits(5)? as usize + 257;
                        let hdist = br.read_bits(5)? as usize + 1;
                        let hclen = br.read_bits(4)? as usize + 4;
                        if hlit > 286 || hdist > 30 {
                            return Err("invalid dynamic Huffman counts".to_string());
                        }
                        let mut cl_lens = [0u8; 19];
                        for i in 0..hclen {
                            cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                        }
                        self.cl.build(&cl_lens)?;
                        let total = hlit + hdist;
                        let mut lengths = [0u8; 320];
                        let mut i = 0;
                        while i < total {
                            let sym = br.decode_huff(&self.cl)? as usize;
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
                                    lengths[i..i + rep].fill(val);
                                    i += rep;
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
                        self.lit.build(&lengths[..hlit])?;
                        self.dist.build(&lengths[hlit..total])?;
                        (&self.lit, &self.dist)
                    };

                    inflate_block_loop(&mut br, lit_tbl, dist_tbl, out)?;
                }
                _ => return Err("invalid deflate block type 3".to_string()),
            }
            if bfinal != 0 {
                break;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn copy_backref(out: &mut Vec<u8>, dist: usize, len: usize) -> Result<(), String> {
    let cur = out.len();
    if dist == 0 || dist > cur {
        return Err("invalid back-reference distance".to_string());
    }
    if cur + len + 16 > out.capacity() {
        out.reserve(len.max(4096) + 16);
    }
    unsafe {
        let ptr = out.as_mut_ptr();
        if dist >= 8 {
            let src = ptr.add(cur - dist);
            let dst = ptr.add(cur);
            if len <= 8 {
                let w = (src as *const u64).read_unaligned();
                (dst as *mut u64).write_unaligned(w);
            } else {
                let mut off = 0usize;
                while off < len {
                    let w = (src.add(off) as *const u64).read_unaligned();
                    (dst.add(off) as *mut u64).write_unaligned(w);
                    off += 8;
                }
            }
        } else if dist == 1 {
            let b = *ptr.add(cur - 1);
            std::ptr::write_bytes(ptr.add(cur), b, len);
        } else {
            let start = cur - dist;
            let mut done = 0usize;
            let mut step = dist;
            while done < len {
                let n = step.min(len - done);
                std::ptr::copy_nonoverlapping(ptr.add(start), ptr.add(cur + done), n);
                done += n;
                step <<= 1;
            }
        }
        out.set_len(cur + len);
    }
    Ok(())
}

fn inflate_block_loop(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffTable,
    dist_tbl: &HuffTable,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let data = br.data;
    let in_len = data.len();
    if in_len >= 8 {
        let in_ptr = data.as_ptr();
        let in_fast_end = in_len - 8;
        let lit_fast = lit_tbl.fast.as_ptr();
        let lit_sub = lit_tbl.sub.as_ptr();
        let dist_fast = dist_tbl.fast.as_ptr();
        let dist_sub = dist_tbl.sub.as_ptr();

        let mut pos = br.pos;
        let mut buf = br.buf;
        let mut bits = br.bits;
        let mut out_len = out.len();
        let out_cap = out.capacity();
        let out_ptr = out.as_mut_ptr();

        let mut eob = false;
        let mut err: Option<&'static str> = None;

        while pos <= in_fast_end && out_len + 272 <= out_cap {
            if bits < 48 {
                let v = unsafe {
                    u64::from_le_bytes((in_ptr.add(pos) as *const [u8; 8]).read_unaligned())
                };
                let consumed = (63 - bits) >> 3;
                buf |= v << bits;
                pos += consumed as usize;
                bits += consumed * 8;
            }

            let mut entry = unsafe { *lit_fast.add((buf as usize) & HUFF_FAST_MASK) };
            if (entry & HUFF_LINK_BIT) != 0 {
                let sub_bits = entry & 31;
                let sub_off = ((entry & !HUFF_LINK_BIT) >> 5) as usize;
                let idx = ((buf >> HUFF_FAST_BITS) as usize) & ((1usize << sub_bits) - 1);
                entry = unsafe { *lit_sub.add(sub_off + idx) };
            }
            let l1 = entry & 31;
            if l1 == 0 {
                err = Some("invalid Huffman code");
                break;
            }
            buf >>= l1;
            bits -= l1;
            let sym = entry >> 5;

            if sym < 256 {
                unsafe { *out_ptr.add(out_len) = sym as u8 };
                out_len += 1;
                continue;
            }
            if sym == 256 {
                eob = true;
                break;
            }
            let lidx = (sym - 257) as usize;
            if lidx >= 29 {
                err = Some("invalid length symbol");
                break;
            }
            let lex = unsafe { *LEN_EXTRA.get_unchecked(lidx) } as u32;
            let len = unsafe { *LEN_BASE.get_unchecked(lidx) } as usize
                + (buf & ((1u64 << lex) - 1)) as usize;
            buf >>= lex;
            bits -= lex;

            let mut dentry = unsafe { *dist_fast.add((buf as usize) & HUFF_FAST_MASK) };
            if (dentry & HUFF_LINK_BIT) != 0 {
                let sub_bits = dentry & 31;
                let sub_off = ((dentry & !HUFF_LINK_BIT) >> 5) as usize;
                let idx = ((buf >> HUFF_FAST_BITS) as usize) & ((1usize << sub_bits) - 1);
                dentry = unsafe { *dist_sub.add(sub_off + idx) };
            }
            let dlen = dentry & 31;
            if dlen == 0 {
                err = Some("invalid distance Huffman code");
                break;
            }
            buf >>= dlen;
            bits -= dlen;
            let dsym = (dentry >> 5) as usize;
            if dsym >= 30 {
                err = Some("invalid distance symbol");
                break;
            }
            let dex = unsafe { *DIST_EXTRA.get_unchecked(dsym) } as u32;
            let dist = unsafe { *DIST_BASE.get_unchecked(dsym) } as usize
                + (buf & ((1u64 << dex) - 1)) as usize;
            buf >>= dex;
            bits -= dex;

            if dist == 0 || dist > out_len {
                err = Some("invalid back-reference distance");
                break;
            }
            unsafe {
                if dist >= 8 {
                    let src = out_ptr.add(out_len - dist);
                    let dst = out_ptr.add(out_len);
                    let mut off = 0usize;
                    while off < len {
                        let w = (src.add(off) as *const u64).read_unaligned();
                        (dst.add(off) as *mut u64).write_unaligned(w);
                        off += 8;
                    }
                } else if dist == 1 {
                    let b = *out_ptr.add(out_len - 1);
                    std::ptr::write_bytes(out_ptr.add(out_len), b, len);
                } else {
                    let start = out_len - dist;
                    let mut done = 0usize;
                    let mut step = dist;
                    while done < len {
                        let n = step.min(len - done);
                        std::ptr::copy_nonoverlapping(out_ptr.add(start), out_ptr.add(out_len + done), n);
                        done += n;
                        step <<= 1;
                    }
                }
            }
            out_len += len;
        }

        br.pos = pos;
        br.buf = buf;
        br.bits = bits;
        unsafe { out.set_len(out_len) };

        if let Some(msg) = err {
            return Err(msg.to_string());
        }
        if eob {
            return Ok(());
        }
    }

    // Tail loop when fewer than 8 bytes remain in the input slice.
    loop {
        let sym = br.decode_huff(lit_tbl)?;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= 29 {
                return Err("invalid length symbol".to_string());
            }
            let lex = LEN_EXTRA[lidx] as u32;
            let len = LEN_BASE[lidx] as usize
                + if lex > 0 { br.read_bits(lex)? as usize } else { 0 };
            let dsym = br.decode_huff(dist_tbl)? as usize;
            if dsym >= 30 {
                return Err("invalid distance symbol".to_string());
            }
            let dex = DIST_EXTRA[dsym] as u32;
            let dist = DIST_BASE[dsym] as usize
                + if dex > 0 { br.read_bits(dex)? as usize } else { 0 };
            copy_backref(out, dist, len)?;
        }
    }
}

#[allow(dead_code)]
pub fn inflate_raw(input: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let mut ctx = InflateCtx::new();
    ctx.inflate_raw(input, out)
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
        let (code, len) = if sym <= 143 {
            (0x30u32 + sym, 8usize)
        } else if sym <= 255 {
            (0x190u32 + (sym - 144), 9usize)
        } else if sym <= 279 {
            (sym - 256, 7usize)
        } else {
            (0xC0u32 + (sym - 280), 8usize)
        };
        let rev = rev_bits(code, len) as u32;
        self.write_bits(rev, len as u32);
    }

    #[inline]
    fn write_match(&mut self, len: usize, dist: usize) {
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

        let mut didx = 29usize;
        for i in 0..29 {
            if dist < DIST_BASE[i + 1] as usize {
                didx = i;
                break;
            }
        }
        self.write_bits(rev_bits(didx as u32, 5) as u32, 5);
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

pub fn deflate_fixed_lz77(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return vec![0x03, 0x00];
    }
    let mut bw = BitWriter::with_capacity(input.len() / 2 + 16);
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);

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
    bw.write_fixed_lit(256);
    let comp = bw.finish();
    if comp.len() > input.len() + 5 {
        let mut s = Vec::with_capacity(input.len() + 5);
        s.push(0x01);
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
        0x1f, 0x8b, 0x08, 0x04,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0xff,
        0x06, 0x00,
        b'B', b'C',
        0x02, 0x00,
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

fn inflate_span_into(
    ctx: &mut InflateCtx,
    data: &[u8],
    sp: BgzfSpan,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let start = out.len();
    let expected = sp.expected_isize as usize;
    if expected == 0 && sp.payload_end - sp.payload_start == 2 {
        return Ok(());
    }
    out.reserve(expected + 272);
    ctx.inflate_raw(&data[sp.payload_start..sp.payload_end], out)?;
    let decoded = &out[start..];
    if decoded.len() as u32 != sp.expected_isize {
        return Err(format!(
            "BGZF ISIZE mismatch: got {}, expected {}",
            decoded.len(),
            sp.expected_isize
        ));
    }
    let c = crc32(decoded);
    if c != sp.expected_crc {
        return Err(format!(
            "BGZF CRC32 mismatch: got 0x{:08x}, expected 0x{:08x}",
            c, sp.expected_crc
        ));
    }
    Ok(())
}

fn parse_bgzf_block_header(hdr12: &[u8; 12], extra: &[u8]) -> Result<usize, String> {
    if hdr12[0] != 0x1f || hdr12[1] != 0x8b || hdr12[2] != 0x08 {
        return Err("invalid BGZF gzip header".to_string());
    }
    if (hdr12[3] & 0x04) == 0 {
        return Err("gzip stream is missing BGZF FEXTRA flag".to_string());
    }
    let mut p = 0usize;
    let mut bsize = None;
    while p + 4 <= extra.len() {
        let si1 = extra[p];
        let si2 = extra[p + 1];
        let slen = u16::from_le_bytes([extra[p + 2], extra[p + 3]]) as usize;
        p += 4;
        if p + slen > extra.len() {
            return Err("truncated BGZF subfield".to_string());
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            bsize = Some(u16::from_le_bytes([extra[p], extra[p + 1]]) as usize);
        }
        p += slen;
    }
    match bsize {
        Some(bs) => Ok(bs + 1),
        None => Err("gzip stream missing BGZF BC subfield".to_string()),
    }
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut read = 0usize;
    while read < buf.len() {
        match r.read(&mut buf[read..]) {
            Ok(0) => {
                if read == 0 {
                    return Ok(false);
                }
                return Err("truncated BGZF block header".to_string());
            }
            Ok(n) => read += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read error: {}", e)),
        }
    }
    Ok(true)
}

/// Read one BGZF block payload + trailer from `reader` into `buf` (replacing contents),
/// returning `Ok(Some(BgzfSpan))` or `Ok(None)` at EOF.
fn read_next_bgzf_into<R: Read>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    first_hdr: &mut Option<[u8; 12]>,
) -> Result<Option<BgzfSpan>, String> {
    let hdr12 = if let Some(h) = first_hdr.take() {
        h
    } else {
        let mut h = [0u8; 12];
        if !read_exact_or_eof(reader, &mut h)? {
            return Ok(None);
        }
        h
    };
    let xlen = u16::from_le_bytes([hdr12[10], hdr12[11]]) as usize;
    let base = buf.len();
    buf.resize(base + xlen, 0);
    reader
        .read_exact(&mut buf[base..base + xlen])
        .map_err(|e| format!("truncated BGZF extra field: {}", e))?;
    let block_len = parse_bgzf_block_header(&hdr12, &buf[base..base + xlen])?;
    let hdr_len = 12 + xlen;
    if block_len < hdr_len + 8 {
        return Err("corrupt BGZF block length".to_string());
    }
    let rem = block_len - hdr_len;
    buf.truncate(base);
    buf.resize(base + rem, 0);
    reader
        .read_exact(&mut buf[base..base + rem])
        .map_err(|e| format!("truncated BGZF block payload: {}", e))?;
    let payload_end = base + rem - 8;
    let expected_crc = u32::from_le_bytes([
        buf[payload_end],
        buf[payload_end + 1],
        buf[payload_end + 2],
        buf[payload_end + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        buf[payload_end + 4],
        buf[payload_end + 5],
        buf[payload_end + 6],
        buf[payload_end + 7],
    ]);
    Ok(Some(BgzfSpan {
        payload_start: base,
        payload_end,
        expected_crc,
        expected_isize,
    }))
}

struct BatchState {
    epoch: usize,
    done: bool,
    n_blocks: usize,
    raw_ptr: usize,
    raw_len: usize,
    spans_ptr: usize,
    decoded_ptr: usize,
    first_err: Option<String>,
}

/// Stream uncompressed BAM chunks from a `Read` source with bounded memory.
/// Uses a single-block buffer for `threads == 1` and a persistent worker pool
/// over a sliding batch of blocks for `threads > 1`.
pub fn stream_bam_reader<R: Read, F>(
    mut reader: R,
    threads: usize,
    mut on_chunk: F,
) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let mut head = [0u8; 12];
    let mut got = 0usize;
    while got < head.len() {
        match reader.read(&mut head[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read error: {}", e)),
        }
    }
    if got >= 4 && &head[..4] == b"BAM\x01" {
        on_chunk(&head[..got])?;
        let mut buf = vec![0u8; BGZF_MAX_BLOCK_SIZE];
        loop {
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("read error: {}", e)),
            };
            on_chunk(&buf[..n])?;
        }
        return Ok(());
    }
    if got < 12 || !is_bgzf_header_12(&head) {
        return Err("input is not a valid BGZF or uncompressed BAM file".to_string());
    }

    let n_threads = threads.max(1);
    let mut first_hdr = Some(head);

    if n_threads == 1 {
        let mut ctx = InflateCtx::new();
        let mut comp = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
        let mut uncomp = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
        while let Some(sp) = {
            comp.clear();
            read_next_bgzf_into(&mut reader, &mut comp, &mut first_hdr)?
        } {
            uncomp.clear();
            inflate_span_into(&mut ctx, &comp, sp, &mut uncomp)?;
            if !uncomp.is_empty() {
                on_chunk(&uncomp)?;
            }
        }
        return Ok(());
    }

    // Parallel bounded-window streaming with a single persistent thread pool.
    let batch_blocks = (n_threads * 8).clamp(32, 128);
    let mut raw_batch = Vec::with_capacity(batch_blocks * 36 * 1024);
    let mut spans = Vec::with_capacity(batch_blocks);
    let mut decoded: Vec<Vec<u8>> = (0..batch_blocks)
        .map(|_| Vec::with_capacity(BGZF_MAX_BLOCK_SIZE))
        .collect();

    let lock = Mutex::new(BatchState {
        epoch: 0,
        done: false,
        n_blocks: 0,
        raw_ptr: 0,
        raw_len: 0,
        spans_ptr: 0,
        decoded_ptr: 0,
        first_err: None,
    });
    let next_idx = AtomicUsize::new(0);
    let finished = AtomicUsize::new(0);
    let cv_work = Condvar::new();
    let cv_done = Condvar::new();

    let stream_res = thread::scope(|scope| -> Result<(), String> {
        let mut workers = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let lock_ref = &lock;
            let next_ref = &next_idx;
            let fin_ref = &finished;
            let cv_w = &cv_work;
            let cv_d = &cv_done;
            workers.push(scope.spawn(move || {
                let mut ctx = InflateCtx::new();
                let mut seen_epoch = 0usize;
                loop {
                    let (n_blocks, raw_ptr, raw_len, spans_ptr, decoded_ptr) = {
                        let mut st = lock_ref.lock().unwrap();
                        while !st.done && st.epoch == seen_epoch {
                            st = cv_w.wait(st).unwrap();
                        }
                        if st.done {
                            return;
                        }
                        seen_epoch = st.epoch;
                        (st.n_blocks, st.raw_ptr, st.raw_len, st.spans_ptr, st.decoded_ptr)
                    };
                    let raw = unsafe { std::slice::from_raw_parts(raw_ptr as *const u8, raw_len) };
                    let spans_sl =
                        unsafe { std::slice::from_raw_parts(spans_ptr as *const BgzfSpan, n_blocks) };
                    let decoded_base = decoded_ptr as *mut Vec<u8>;
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_blocks {
                            break;
                        }
                        let out_vec = unsafe { &mut *decoded_base.add(idx) };
                        out_vec.clear();
                        if let Err(e) = inflate_span_into(&mut ctx, raw, spans_sl[idx], out_vec) {
                            let mut st = lock_ref.lock().unwrap();
                            if st.first_err.is_none() {
                                st.first_err = Some(e);
                            }
                        }
                        if fin_ref.fetch_add(1, Ordering::AcqRel) + 1 == n_blocks {
                            let _g = lock_ref.lock().unwrap();
                            cv_d.notify_one();
                        }
                    }
                }
            }));
        }

        let mut eof = false;
        let mut loop_res: Result<(), String> = Ok(());
        while !eof {
            raw_batch.clear();
            spans.clear();
            while spans.len() < batch_blocks {
                match read_next_bgzf_into(&mut reader, &mut raw_batch, &mut first_hdr) {
                    Ok(Some(sp)) => spans.push(sp),
                    Ok(None) => {
                        eof = true;
                        break;
                    }
                    Err(e) => {
                        loop_res = Err(e);
                        eof = true;
                        break;
                    }
                }
            }
            if loop_res.is_err() || spans.is_empty() {
                break;
            }
            let n_blocks = spans.len();
            {
                let mut st = lock.lock().unwrap();
                st.n_blocks = n_blocks;
                st.raw_ptr = raw_batch.as_ptr() as usize;
                st.raw_len = raw_batch.len();
                st.spans_ptr = spans.as_ptr() as usize;
                st.decoded_ptr = decoded.as_mut_ptr() as usize;
                next_idx.store(0, Ordering::Relaxed);
                finished.store(0, Ordering::Release);
                st.epoch += 1;
                cv_work.notify_all();
            }
            let batch_err = {
                let mut st = lock.lock().unwrap();
                while finished.load(Ordering::Acquire) < n_blocks {
                    st = cv_done.wait(st).unwrap();
                }
                st.first_err.take()
            };
            if let Some(e) = batch_err {
                loop_res = Err(e);
                break;
            }
            for buf in decoded.iter().take(n_blocks) {
                if !buf.is_empty() {
                    if let Err(e) = on_chunk(buf) {
                        loop_res = Err(e);
                        break;
                    }
                }
            }
            if loop_res.is_err() {
                break;
            }
        }

        {
            let mut st = lock.lock().unwrap();
            st.done = true;
            cv_work.notify_all();
        }
        for w in workers {
            let _ = w.join();
        }
        loop_res
    });

    stream_res
}

pub fn stream_bam_file<F>(path: &Path, threads: usize, on_chunk: F) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let f = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
    let br = io::BufReader::with_capacity(1024 * 1024, f);
    stream_bam_reader(br, threads, on_chunk)
}

pub fn stream_bam_stdin<F>(threads: usize, on_chunk: F) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let stdin = io::stdin();
    let br = io::BufReader::with_capacity(256 * 1024, stdin.lock());
    stream_bam_reader(br, threads, on_chunk)
}

fn is_bgzf_header_12(data: &[u8; 12]) -> bool {
    data[0] == 0x1f && data[1] == 0x8b && data[2] == 0x08 && (data[3] & 0x04) != 0
}

fn scan_bgzf_blocks(data: &[u8]) -> Result<Vec<BgzfSpan>, String> {
    let mut spans = Vec::with_capacity(data.len() / 16384 + 16);
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 18 > data.len() {
            return Err("truncated BGZF block header".to_string());
        }
        let hdr12: [u8; 12] = data[pos..pos + 12].try_into().unwrap();
        let xlen = u16::from_le_bytes([hdr12[10], hdr12[11]]) as usize;
        let extra_start = pos + 12;
        let extra_end = extra_start + xlen;
        if extra_end > data.len() {
            return Err("truncated BGZF extra field".to_string());
        }
        let block_len = parse_bgzf_block_header(&hdr12, &data[extra_start..extra_end])?;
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
        let mut ctx = InflateCtx::new();
        for sp in spans {
            inflate_span_into(&mut ctx, raw, sp, &mut out)?;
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
                let mut ctx = InflateCtx::new();
                for &sp in sp_chunk {
                    inflate_span_into(&mut ctx, raw, sp, &mut local)?;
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

/// Bounded-memory streaming BGZF writer (flushes full 64 KiB blocks as data arrives).
pub struct BgzfStreamWriter<W: Write> {
    writer: W,
    buf: Vec<u8>,
    compress: bool,
    threads: usize,
}

impl<W: Write> BgzfStreamWriter<W> {
    pub fn new(writer: W, compress: bool, threads: usize) -> Self {
        let cap = if compress {
            threads.max(1).min(16) * BGZF_MAX_BLOCK_SIZE
        } else {
            BGZF_MAX_BLOCK_SIZE
        };
        Self {
            writer,
            buf: Vec::with_capacity(cap),
            compress,
            threads: threads.max(1),
        }
    }

    pub fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        if !self.compress {
            return self.writer.write_all(data).map_err(|e| format!("write error: {}", e));
        }
        let flush_thresh = self.threads.min(16) * BGZF_MAX_BLOCK_SIZE;
        let mut off = 0usize;
        while off < data.len() {
            let take = (flush_thresh - self.buf.len()).min(data.len() - off);
            self.buf.extend_from_slice(&data[off..off + take]);
            off += take;
            if self.buf.len() >= flush_thresh {
                self.flush_buf()?;
            }
        }
        Ok(())
    }

    fn flush_buf(&mut self) -> Result<(), String> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let block_count = (self.buf.len() + BGZF_MAX_BLOCK_SIZE - 1) / BGZF_MAX_BLOCK_SIZE;
        let n_threads = self.threads.min(block_count.max(1));
        if n_threads == 1 || block_count < 4 {
            for chunk in self.buf.chunks(BGZF_MAX_BLOCK_SIZE) {
                let blk = compress_bgzf_block(chunk);
                self.writer.write_all(&blk).map_err(|e| format!("write error: {}", e))?;
            }
        } else {
            let chunks: Vec<&[u8]> = self.buf.chunks(BGZF_MAX_BLOCK_SIZE).collect();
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
                self.writer.write_all(&p).map_err(|e| format!("write error: {}", e))?;
            }
        }
        self.buf.clear();
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), String> {
        if self.compress {
            self.flush_buf()?;
            self.writer
                .write_all(&BGZF_EOF_BLOCK)
                .map_err(|e| format!("write error: {}", e))?;
        }
        self.writer.flush().map_err(|e| format!("flush error: {}", e))
    }
}

pub fn write_bam_bytes<W: Write>(
    writer: &mut W,
    uncompressed: &[u8],
    compress: bool,
    threads: usize,
) -> Result<(), String> {
    let mut sw = BgzfStreamWriter::new(writer, compress, threads);
    sw.write_all(uncompressed)?;
    sw.finish()
}

pub fn write_bam_file(path: &Path, uncompressed: &[u8], threads: usize) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let bw = io::BufWriter::with_capacity(256 * 1024, f);
    let mut sw = BgzfStreamWriter::new(bw, true, threads);
    sw.write_all(uncompressed)?;
    sw.finish()
}

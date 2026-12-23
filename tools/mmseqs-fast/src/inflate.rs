//! Minimal dependency-free gzip/DEFLATE decoder (RFC 1951/1952) so `.fasta.gz`
//! inputs work without linking libz. Handles multi-member gzip files.

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u64,
    nbits: u32,
}

impl<'a> Bits<'a> {
    #[inline]
    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.nbits < n {
            if self.pos >= self.d.len() {
                return Err("truncated deflate stream".into());
            }
            self.bit |= (self.d[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
        Ok(())
    }
    #[inline]
    fn get(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        let r = self.nbits % 8;
        self.bit >>= r;
        self.nbits -= r;
    }
}

/// Canonical Huffman decoder using a 9-bit fast table plus slow path.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
    fast: Vec<(u16, u8)>, // (symbol, length) ; length 0 = slow path
}

const FAST_BITS: u32 = 9;

impl Huff {
    fn new(lengths: &[u8]) -> Result<Huff, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        let mut fast = vec![(0u16, 0u8); 1 << FAST_BITS];
        // assign canonical codes
        let mut code = 0u32;
        let mut next = [0u32; 16];
        for l in 1..16 {
            code = (code + counts[l - 1] as u32) << 1;
            next[l] = code;
        }
        for (s, &l) in lengths.iter().enumerate() {
            if l == 0 || l as u32 > FAST_BITS {
                if l != 0 {
                    next[l as usize] += 1;
                }
                continue;
            }
            let c = next[l as usize];
            next[l as usize] += 1;
            // reverse bits
            let mut r = 0u32;
            for i in 0..l {
                r |= ((c >> i) & 1) << (l as u32 - 1 - i as u32);
            }
            let step = 1u32 << l;
            let mut idx = r;
            while idx < (1 << FAST_BITS) {
                fast[idx as usize] = (s as u16, l);
                idx += step;
            }
        }
        Ok(Huff { counts, symbols, fast })
    }

    #[inline]
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let _ = b.need(FAST_BITS);
        let avail = b.nbits.min(FAST_BITS);
        let peek = (b.bit & ((1u64 << FAST_BITS) - 1)) as usize;
        let (sym, len) = self.fast[peek];
        if len != 0 && len as u32 <= avail {
            b.bit >>= len;
            b.nbits -= len as u32;
            return Ok(sym);
        }
        // slow canonical decode
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for l in 1..16 {
            code |= b.get(1)? as i32;
            let count = self.counts[l] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn inflate_into(b: &mut Bits, out: &mut Vec<u8>) -> Result<(), String> {
    loop {
        let last = b.get(1)?;
        let ty = b.get(2)?;
        match ty {
            0 => {
                b.align_byte();
                let len = b.get(16)? as usize;
                let _nlen = b.get(16)?;
                // drain remaining bit buffer bytes first
                for _ in 0..len {
                    out.push(b.get(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit, dist) = if ty == 1 {
                    let mut l = [0u8; 288];
                    for (i, v) in l.iter_mut().enumerate() {
                        *v = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                    }
                    (Huff::new(&l)?, Huff::new(&[5u8; 30])?)
                } else {
                    let hlit = b.get(5)? as usize + 257;
                    let hdist = b.get(5)? as usize + 1;
                    let hclen = b.get(4)? as usize + 4;
                    const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORD.iter().take(hclen) {
                        cl[o] = b.get(3)? as u8;
                    }
                    let ch = Huff::new(&cl)?;
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let s = ch.decode(b)?;
                        match s {
                            0..=15 => {
                                lens[i] = s as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("repeat without previous length".into());
                                }
                                let p = lens[i - 1];
                                for _ in 0..3 + b.get(2)? {
                                    lens[i] = p;
                                    i += 1;
                                }
                            }
                            17 => i += 3 + b.get(3)? as usize,
                            _ => i += 11 + b.get(7)? as usize,
                        }
                    }
                    if i > hlit + hdist {
                        return Err("code length overflow".into());
                    }
                    (Huff::new(&lens[..hlit])?, Huff::new(&lens[hlit..])?)
                };
                loop {
                    let s = lit.decode(b)?;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let si = (s - 257) as usize;
                        if si >= 29 {
                            return Err("bad length symbol".into());
                        }
                        let len = LBASE[si] as usize + b.get(LEXT[si] as u32)? as usize;
                        let ds = dist.decode(b)? as usize;
                        if ds >= 30 {
                            return Err("bad distance symbol".into());
                        }
                        let d = DBASE[ds] as usize + b.get(DEXT[ds] as u32)? as usize;
                        if d > out.len() {
                            return Err("distance too far back".into());
                        }
                        let start = out.len() - d;
                        for k in 0..len {
                            let c = out[start + k];
                            out.push(c);
                        }
                    }
                }
            }
            _ => return Err("invalid deflate block type".into()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len() * 4);
    let mut p = 0usize;
    while p + 10 <= data.len() && data[p] == 0x1f && data[p + 1] == 0x8b {
        if data[p + 2] != 8 {
            return Err("unsupported gzip compression method".into());
        }
        let flg = data[p + 3];
        let mut q = p + 10;
        if flg & 4 != 0 {
            let xlen = data[q] as usize | (data[q + 1] as usize) << 8;
            q += 2 + xlen;
        }
        if flg & 8 != 0 {
            while data[q] != 0 {
                q += 1;
            }
            q += 1;
        }
        if flg & 16 != 0 {
            while data[q] != 0 {
                q += 1;
            }
            q += 1;
        }
        if flg & 2 != 0 {
            q += 2;
        }
        let mut b = Bits { d: data, pos: q, bit: 0, nbits: 0 };
        inflate_into(&mut b, &mut out)?;
        // return unread whole bytes
        let unread = (b.nbits / 8) as usize;
        p = b.pos - unread + 8; // skip CRC32 + ISIZE
    }
    Ok(out)
}

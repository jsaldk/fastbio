//! Minimal gzip support without external crates: a straightforward RFC 1951
//! inflater (for `.gz` inputs, as upstream mkdssp accepts) and a "stored
//! blocks" gzip writer (valid gzip, no compression) for `.gz` outputs.

use crate::util::{err, Result};

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u64,
    cnt: u32,
}

impl<'a> Bits<'a> {
    #[inline]
    fn need(&mut self, n: u32) -> Result<()> {
        while self.cnt < n {
            if self.pos >= self.d.len() {
                return err("gzip: unexpected end of data");
            }
            self.bit |= (self.d[self.pos] as u64) << self.cnt;
            self.pos += 1;
            self.cnt += 8;
        }
        Ok(())
    }
    #[inline]
    fn get(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.cnt -= n;
        Ok(v)
    }
    fn align(&mut self) {
        let r = self.cnt % 8;
        self.bit >>= r;
        self.cnt -= r;
    }
}

struct Huff {
    count: [u16; 16],
    sym: Vec<u16>,
}

impl Huff {
    fn new(lens: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for l in 1..16 {
            offs[l] = offs[l - 1] + count[l - 1];
        }
        let mut sym = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                sym[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { count, sym }
    }
    fn decode(&self, b: &mut Bits) -> Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let count = self.count[len] as i32;
            if code - count < first {
                return Ok(self.sym[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        err("gzip: bad huffman code")
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289,
    16385, 24577,
];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn codes(b: &mut Bits, out: &mut Vec<u8>, lit: &Huff, dst: &Huff) -> Result<()> {
    loop {
        let s = lit.decode(b)? as usize;
        if s < 256 {
            out.push(s as u8);
        } else if s == 256 {
            return Ok(());
        } else {
            let s = s - 257;
            if s >= 29 {
                return err("gzip: bad length symbol");
            }
            let len = LBASE[s] as usize + b.get(LEXT[s] as u32)? as usize;
            let ds = dst.decode(b)? as usize;
            if ds >= 30 {
                return err("gzip: bad distance symbol");
            }
            let d = DBASE[ds] as usize + b.get(DEXT[ds] as u32)? as usize;
            if d > out.len() {
                return err("gzip: distance too far back");
            }
            let start = out.len() - d;
            for k in 0..len {
                let c = out[start + k];
                out.push(c);
            }
        }
    }
}

fn inflate(b: &mut Bits, out: &mut Vec<u8>) -> Result<()> {
    loop {
        let last = b.get(1)?;
        match b.get(2)? {
            0 => {
                b.align();
                let len = b.get(16)? as usize;
                let nlen = b.get(16)? as usize;
                if len != (!nlen & 0xffff) {
                    return err("gzip: stored length mismatch");
                }
                // remaining buffered bits are byte aligned
                for _ in 0..len {
                    out.push(b.get(8)? as u8);
                }
            }
            1 => {
                let mut l = [0u8; 288];
                l[..144].fill(8);
                l[144..256].fill(9);
                l[256..280].fill(7);
                l[280..].fill(8);
                let lit = Huff::new(&l);
                let dst = Huff::new(&[5u8; 30]);
                codes(b, out, &lit, &dst)?;
            }
            2 => {
                let nlen = b.get(5)? as usize + 257;
                let ndist = b.get(5)? as usize + 1;
                let ncode = b.get(4)? as usize + 4;
                const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl = [0u8; 19];
                for &o in ORD.iter().take(ncode) {
                    cl[o] = b.get(3)? as u8;
                }
                let ch = Huff::new(&cl);
                let mut lens = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < nlen + ndist {
                    let s = ch.decode(b)?;
                    if s < 16 {
                        lens[i] = s as u8;
                        i += 1;
                    } else {
                        let (v, rep) = match s {
                            16 => {
                                if i == 0 {
                                    return err("gzip: repeat with no previous length");
                                }
                                (lens[i - 1], 3 + b.get(2)? as usize)
                            }
                            17 => (0, 3 + b.get(3)? as usize),
                            _ => (0, 11 + b.get(7)? as usize),
                        };
                        if i + rep > nlen + ndist {
                            return err("gzip: too many lengths");
                        }
                        lens[i..i + rep].fill(v);
                        i += rep;
                    }
                }
                let lit = Huff::new(&lens[..nlen]);
                let dst = Huff::new(&lens[nlen..]);
                codes(b, out, &lit, &dst)?;
            }
            _ => return err("gzip: invalid block type"),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

pub fn is_gzip(d: &[u8]) -> bool {
    d.len() >= 2 && d[0] == 0x1f && d[1] == 0x8b
}

/// decompress all gzip members in `d`
pub fn gunzip(d: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(d.len() * 4);
    let mut pos = 0usize;
    while pos + 10 <= d.len() && d[pos] == 0x1f && d[pos + 1] == 0x8b {
        if d[pos + 2] != 8 {
            return err("gzip: unknown compression method");
        }
        let flg = d[pos + 3];
        let mut p = pos + 10;
        if flg & 4 != 0 {
            if p + 2 > d.len() {
                return err("gzip: truncated header");
            }
            p += 2 + (d[p] as usize | (d[p + 1] as usize) << 8);
        }
        for bit in [8u8, 16] {
            if flg & bit != 0 {
                while p < d.len() && d[p] != 0 {
                    p += 1;
                }
                p += 1;
            }
        }
        if flg & 2 != 0 {
            p += 2;
        }
        if p > d.len() {
            return err("gzip: truncated header");
        }
        let mut b = Bits { d, pos: p, bit: 0, cnt: 0 };
        inflate(&mut b, &mut out)?;
        b.align();
        // unread whole bytes still buffered
        let consumed = b.pos - (b.cnt / 8) as usize;
        pos = consumed + 8; // crc32 + isize
    }
    if pos == 0 {
        return err("gzip: not a gzip file");
    }
    Ok(out)
}

fn crc32(d: &[u8]) -> u32 {
    static T: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for &b in d {
        c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// gzip container with stored (uncompressed) deflate blocks
pub fn gzip_stored(d: &[u8]) -> Vec<u8> {
    let mut o = Vec::with_capacity(d.len() + d.len() / 65535 * 5 + 32);
    o.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255]);
    let mut chunks = d.chunks(65535).peekable();
    if chunks.peek().is_none() {
        o.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    }
    while let Some(c) = chunks.next() {
        o.push(if chunks.peek().is_none() { 1 } else { 0 });
        let l = c.len() as u16;
        o.extend_from_slice(&l.to_le_bytes());
        o.extend_from_slice(&(!l).to_le_bytes());
        o.extend_from_slice(c);
    }
    o.extend_from_slice(&crc32(d).to_le_bytes());
    o.extend_from_slice(&(d.len() as u32).to_le_bytes());
    o
}

#[cfg(test)]
mod tests {
    #[test]
    fn stored_roundtrip() {
        let data: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let z = super::gzip_stored(&data);
        assert_eq!(super::gunzip(&z).unwrap(), data);
    }
}

//! Minimal gzip (RFC 1952) / DEFLATE (RFC 1951) decoder so `.gz` inputs work without zlib.
//! Supports concatenated gzip members.

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u64,
    nbits: u32,
}

impl<'a> Bits<'a> {
    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.nbits < n {
            if self.pos >= self.d.len() {
                return Err("unexpected end of deflate stream".into());
            }
            self.bit |= (self.d[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
        Ok(())
    }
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
    fn align(&mut self) {
        let r = self.nbits % 8;
        self.bit >>= r;
        self.nbits -= r;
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
        for i in 1..16 {
            offs[i] = offs[i - 1] + count[i - 1];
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
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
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
        Err("invalid huffman code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn codes(b: &mut Bits, out: &mut Vec<u8>, lit: &Huff, dist: &Huff) -> Result<(), String> {
    loop {
        let s = lit.decode(b)?;
        if s < 256 {
            out.push(s as u8);
        } else if s == 256 {
            return Ok(());
        } else {
            let s = (s - 257) as usize;
            if s >= 29 {
                return Err("bad length symbol".into());
            }
            let len = LBASE[s] as usize + b.get(LEXT[s] as u32)? as usize;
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

fn inflate(b: &mut Bits, out: &mut Vec<u8>) -> Result<(), String> {
    loop {
        let last = b.get(1)?;
        let typ = b.get(2)?;
        match typ {
            0 => {
                b.align();
                let len = b.get(16)? as usize;
                let _nlen = b.get(16)?;
                // remaining buffered whole bytes
                for _ in 0..len {
                    out.push(b.get(8)? as u8);
                }
            }
            1 => {
                let mut l = [0u8; 288];
                for (i, v) in l.iter_mut().enumerate() {
                    *v = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                }
                let lit = Huff::new(&l);
                let dist = Huff::new(&[5u8; 30]);
                codes(b, out, &lit, &dist)?;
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
                                    return Err("repeat with no previous length".into());
                                }
                                (lens[i - 1], 3 + b.get(2)? as usize)
                            }
                            17 => (0, 3 + b.get(3)? as usize),
                            _ => (0, 11 + b.get(7)? as usize),
                        };
                        if i + rep > nlen + ndist {
                            return Err("too many lengths".into());
                        }
                        for _ in 0..rep {
                            lens[i] = v;
                            i += 1;
                        }
                    }
                }
                let lit = Huff::new(&lens[..nlen]);
                let dist = Huff::new(&lens[nlen..]);
                codes(b, out, &lit, &dist)?;
            }
            _ => return Err("invalid block type".into()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

pub fn gunzip(d: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(d.len() * 4);
    let mut p = 0usize;
    while p + 18 <= d.len() {
        if d[p] != 0x1f || d[p + 1] != 0x8b || d[p + 2] != 8 {
            if out.is_empty() {
                return Err("not a gzip file".into());
            }
            break;
        }
        let flg = d[p + 3];
        let mut q = p + 10;
        if flg & 4 != 0 {
            let xlen = d[q] as usize | (d[q + 1] as usize) << 8;
            q += 2 + xlen;
        }
        if flg & 8 != 0 {
            while d[q] != 0 {
                q += 1;
            }
            q += 1;
        }
        if flg & 16 != 0 {
            while d[q] != 0 {
                q += 1;
            }
            q += 1;
        }
        if flg & 2 != 0 {
            q += 2;
        }
        let mut b = Bits { d, pos: q, bit: 0, nbits: 0 };
        inflate(&mut b, &mut out)?;
        // unread whole bytes in the bit buffer belong to the trailer
        let used = b.pos - (b.nbits / 8) as usize;
        p = used + 8;
    }
    Ok(out)
}

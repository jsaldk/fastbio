//! Zero-dependency RFC 1951/1952 DEFLATE / gzip decoder for FASTA `.gz` inputs.

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u64,
    n: u32,
}

impl<'a> Bits<'a> {
    #[inline]
    fn need(&mut self, k: u32) -> Result<(), String> {
        while self.n < k {
            if self.pos >= self.d.len() {
                return Err("truncated deflate stream".into());
            }
            self.bit |= (self.d[self.pos] as u64) << self.n;
            self.pos += 1;
            self.n += 8;
        }
        Ok(())
    }

    #[inline]
    fn get(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        self.need(k)?;
        let v = (self.bit & ((1u64 << k) - 1)) as u32;
        self.bit >>= k;
        self.n -= k;
        Ok(v)
    }

    #[inline]
    fn align(&mut self) {
        let r = self.n % 8;
        self.bit >>= r;
        self.n -= r;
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

    #[inline]
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let c = self.count[len] as i32;
            if code - c < first {
                return Ok(self.sym[(index + (code - first)) as usize]);
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        Err("bad huffman code".into())
    }
}

const LBASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn codes(b: &mut Bits, out: &mut Vec<u8>, lit: &Huff, dist: &Huff) -> Result<(), String> {
    loop {
        let s = lit.decode(b)? as usize;
        if s < 256 {
            out.push(s as u8);
        } else if s == 256 {
            return Ok(());
        } else {
            let s = s - 257;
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
                return Err("distance too far".into());
            }
            let start = out.len() - d;
            for k in 0..len {
                let c = out[start + k];
                out.push(c);
            }
        }
    }
}

fn inflate_raw(b: &mut Bits, out: &mut Vec<u8>) -> Result<(), String> {
    loop {
        let last = b.get(1)?;
        let typ = b.get(2)?;
        match typ {
            0 => {
                b.align();
                let len = b.get(16)? as usize;
                let nlen = b.get(16)? as usize;
                if (len ^ 0xffff) != nlen {
                    return Err("corrupt stored deflate block".into());
                }
                for _ in 0..len {
                    out.push(b.get(8)? as u8);
                }
            }
            1 => {
                let mut l = [0u8; 288];
                for (i, v) in l.iter_mut().enumerate() {
                    *v = if i < 144 {
                        8
                    } else if i < 256 {
                        9
                    } else if i < 280 {
                        7
                    } else {
                        8
                    };
                }
                let lit = Huff::new(&l);
                let dist = Huff::new(&[5u8; 30]);
                codes(b, out, &lit, &dist)?;
            }
            2 => {
                let nlen = b.get(5)? as usize + 257;
                let ndist = b.get(5)? as usize + 1;
                let ncode = b.get(4)? as usize + 4;
                const ORD: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut cl = [0u8; 19];
                for &o in ORD.iter().take(ncode) {
                    cl[o] = b.get(3)? as u8;
                }
                let ch = Huff::new(&cl);
                let mut lens = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < nlen + ndist {
                    let s = ch.decode(b)?;
                    match s {
                        0..=15 => {
                            lens[i] = s as u8;
                            i += 1;
                        }
                        16 => {
                            if i == 0 {
                                return Err("repeat without length".into());
                            }
                            let p = lens[i - 1];
                            let r = 3 + b.get(2)? as usize;
                            for _ in 0..r {
                                if i < lens.len() {
                                    lens[i] = p;
                                    i += 1;
                                }
                            }
                        }
                        17 => i += 3 + b.get(3)? as usize,
                        _ => i += 11 + b.get(7)? as usize,
                    }
                }
                lens.truncate(nlen + ndist);
                let lit = Huff::new(&lens[..nlen]);
                let dist = Huff::new(&lens[nlen..]);
                codes(b, out, &lit, &dist)?;
            }
            _ => return Err("bad block type".into()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

pub fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    (c >> 1) ^ 0xEDB8_8320
                } else {
                    c >> 1
                };
            }
            t[i as usize] = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in bytes {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// Decompress a (possibly multi-member) gzip stream, verifying RFC 1952 CRC32 and ISIZE per member.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(3));
    let mut pos = 0usize;
    let mut members = 0usize;
    while pos + 18 <= data.len() && data[pos] == 0x1f && data[pos + 1] == 0x8b {
        if data[pos + 2] != 8 {
            return Err("unsupported gzip compression method".into());
        }
        let flg = data[pos + 3];
        let mut p = pos + 10;
        if flg & 4 != 0 {
            if p + 2 > data.len() {
                return Err("truncated gzip extra field".into());
            }
            let xl = data[p] as usize | ((data[p + 1] as usize) << 8);
            p += 2 + xl;
        }
        if flg & 8 != 0 {
            while p < data.len() && data[p] != 0 {
                p += 1;
            }
            p += 1;
        }
        if flg & 16 != 0 {
            while p < data.len() && data[p] != 0 {
                p += 1;
            }
            p += 1;
        }
        if flg & 2 != 0 {
            p += 2;
        }
        if p > data.len() {
            return Err("truncated gzip header".into());
        }
        let member_start = out.len();
        let mut b = Bits { d: data, pos: p, bit: 0, n: 0 };
        inflate_raw(&mut b, &mut out)?;
        b.align();
        let consumed = b.pos - (b.n / 8) as usize;
        if consumed + 8 > data.len() {
            return Err("truncated gzip trailer".into());
        }
        let expected_crc = u32::from_le_bytes([
            data[consumed],
            data[consumed + 1],
            data[consumed + 2],
            data[consumed + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            data[consumed + 4],
            data[consumed + 5],
            data[consumed + 6],
            data[consumed + 7],
        ]);
        let actual_crc = crc32_ieee(&out[member_start..]);
        if actual_crc != expected_crc {
            return Err(format!(
                "gzip CRC32 mismatch in member {}: expected {expected_crc:#010x}, got {actual_crc:#010x}",
                members + 1
            ));
        }
        let actual_isize = (out.len() - member_start) as u32;
        if actual_isize != expected_isize {
            return Err(format!(
                "gzip ISIZE mismatch in member {}: expected {expected_isize}, got {actual_isize}",
                members + 1
            ));
        }
        pos = consumed + 8;
        members += 1;
    }
    if members == 0 && !data.is_empty() {
        return Err("not a valid gzip stream".into());
    }
    if pos < data.len() {
        return Err(format!(
            "truncated or invalid trailing gzip member at byte offset {pos} ({} trailing bytes)",
            data.len() - pos
        ));
    }
    Ok(out)
}

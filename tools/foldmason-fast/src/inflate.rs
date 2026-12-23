//! Minimal RFC 1951/1952 gzip/DEFLATE decoder and POSIX ustar tar archive reader.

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
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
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
                let _nlen = b.get(16)?;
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

/// Decompress a (possibly multi-member) gzip stream.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4));
    let mut pos = 0usize;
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
        let mut b = Bits { d: data, pos: p, bit: 0, n: 0 };
        inflate_raw(&mut b, &mut out)?;
        b.align();
        let consumed = b.pos - (b.n / 8) as usize;
        pos = consumed + 8;
    }
    if out.is_empty() && !data.is_empty() {
        return Err("not a valid gzip stream".into());
    }
    Ok(out)
}

/// Read regular files from an uncompressed POSIX ustar tar buffer.
pub fn read_tar_entries(tar: &[u8]) -> Vec<(String, &[u8])> {
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut long_name: Option<String> = None;
    while off + 512 <= tar.len() {
        let hdr = &tar[off..off + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = hdr[0..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = String::from_utf8_lossy(&hdr[0..name_end]).to_string();
        let prefix_end = hdr[345..500].iter().position(|&b| b == 0).unwrap_or(155);
        let prefix = String::from_utf8_lossy(&hdr[345..345 + prefix_end]).to_string();
        let full_name = if let Some(ln) = long_name.take() {
            ln
        } else if !prefix.is_empty() {
            format!("{prefix}/{name}")
        } else {
            name
        };
        let size_str = std::str::from_utf8(&hdr[124..136])
            .unwrap_or("")
            .trim_matches(|c: char| c == '\0' || c == ' ');
        let size = usize::from_str_radix(size_str, 8).unwrap_or(0);
        let typeflag = hdr[156];
        let data_start = off + 512;
        let data_end = (data_start + size).min(tar.len());
        if typeflag == b'L' {
            let raw = &tar[data_start..data_end];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            long_name = Some(String::from_utf8_lossy(&raw[..end]).to_string());
        } else if (typeflag == 0 || typeflag == b'0') && size > 0 {
            out.push((full_name, &tar[data_start..data_end]));
        }
        let blocks = size.div_ceil(512);
        off = data_start + blocks * 512;
    }
    out
}

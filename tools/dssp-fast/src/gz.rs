//! Fast RFC 1951/1952 gzip support without external crates: 9-bit table-driven
//! Huffman inflater with full CRC32, ISIZE, FHCRC, and trailing-member validation,
//! plus a "stored blocks" gzip writer for `.gz` outputs.

use crate::util::{err, Result};

const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: u64 = (FAST_SIZE as u64) - 1;

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u64,
    cnt: u32,
}

impl<'a> Bits<'a> {
    #[inline(always)]
    fn refill(&mut self) {
        if self.pos + 8 <= self.d.len() {
            let w = u64::from_le_bytes(self.d[self.pos..self.pos + 8].try_into().unwrap());
            self.bit |= w << self.cnt;
            let bytes = (63 - self.cnt) >> 3;
            self.pos += bytes as usize;
            self.cnt += bytes << 3;
        } else {
            while self.cnt <= 56 && self.pos < self.d.len() {
                self.bit |= (self.d[self.pos] as u64) << self.cnt;
                self.pos += 1;
                self.cnt += 8;
            }
        }
    }
    #[inline(always)]
    fn need(&mut self, n: u32) -> Result<()> {
        if self.cnt < n {
            self.refill();
            if self.cnt < n {
                return err("gzip: unexpected end of data");
            }
        }
        Ok(())
    }
    #[inline(always)]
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
    #[inline(always)]
    fn align(&mut self) {
        let r = self.cnt & 7;
        self.bit >>= r;
        self.cnt -= r;
    }
}

struct Huff {
    /// Primary 9-bit lookup table: low 4 bits = code length (1..=9), high 12 bits = symbol.
    /// Zero means code is longer than FAST_BITS (or invalid).
    fast: [u16; FAST_SIZE],
    /// Slow path for 10..=15-bit codes (canonical bit-reversed order).
    count: [u16; 16],
    sym: Vec<u16>,
}

#[inline]
fn reverse_bits(mut v: u32, len: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..len {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

impl Huff {
    fn new(lens: &[u8]) -> Result<Huff> {
        let mut count = [0u16; 16];
        for &l in lens {
            if l > 15 {
                return err("gzip: bad huffman code length");
            }
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for l in 1..16 {
            offs[l] = offs[l - 1] + count[l - 1];
            code = (code + count[l - 1] as u32) << 1;
            if code + count[l] as u32 > (1u32 << l) {
                return err("gzip: oversubscribed huffman tree");
            }
            next_code[l] = code;
        }
        let mut sym = vec![0u16; lens.len()];
        let mut fast = [0u16; FAST_SIZE];
        for (s, &l) in lens.iter().enumerate() {
            let lu = l as usize;
            if lu != 0 {
                sym[offs[lu] as usize] = s as u16;
                offs[lu] += 1;
                let c = next_code[lu];
                next_code[lu] += 1;
                if lu <= FAST_BITS as usize {
                    let rev = reverse_bits(c, lu as u32) as usize;
                    let step = 1usize << lu;
                    let entry = ((s as u16) << 4) | (lu as u16);
                    let mut idx = rev;
                    while idx < FAST_SIZE {
                        fast[idx] = entry;
                        idx += step;
                    }
                }
            }
        }
        Ok(Huff { fast, count, sym })
    }

    #[inline(always)]
    fn decode(&self, b: &mut Bits) -> Result<u16> {
        if b.cnt < 15 {
            b.refill();
        }
        let entry = self.fast[(b.bit & FAST_MASK) as usize];
        let len = (entry & 0xf) as u32;
        if len != 0 && len <= b.cnt {
            b.bit >>= len;
            b.cnt -= len;
            return Ok(entry >> 4);
        }
        self.decode_slow(b)
    }

    #[cold]
    fn decode_slow(&self, b: &mut Bits) -> Result<u16> {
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

fn fixed_tables() -> &'static (Huff, Huff) {
    static FT: std::sync::OnceLock<(Huff, Huff)> = std::sync::OnceLock::new();
    FT.get_or_init(|| {
        let mut l = [0u8; 288];
        l[..144].fill(8);
        l[144..256].fill(9);
        l[256..280].fill(7);
        l[280..].fill(8);
        (Huff::new(&l).unwrap(), Huff::new(&[5u8; 30]).unwrap())
    })
}

fn codes(b: &mut Bits, out: &mut Vec<u8>, out_start: usize, lit: &Huff, dst: &Huff) -> Result<()> {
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
            if d > out.len() - out_start {
                return err("gzip: distance too far back");
            }
            let start = out.len() - d;
            if d >= len {
                out.extend_from_within(start..start + len);
            } else {
                out.reserve(len);
                let mut rem = len;
                let cur = start;
                while rem > 0 {
                    let take = rem.min(out.len() - cur);
                    out.extend_from_within(cur..cur + take);
                    rem -= take;
                }
            }
        }
    }
}

fn inflate(b: &mut Bits, out: &mut Vec<u8>, out_start: usize) -> Result<()> {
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
                let consumed = b.pos - (b.cnt / 8) as usize;
                if consumed + len > b.d.len() {
                    return err("gzip: unexpected end of data");
                }
                out.extend_from_slice(&b.d[consumed..consumed + len]);
                b.pos = consumed + len;
                b.bit = 0;
                b.cnt = 0;
            }
            1 => {
                let (lit, dst) = fixed_tables();
                codes(b, out, out_start, lit, dst)?;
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
                let ch = Huff::new(&cl)?;
                let mut lens = [0u8; 320];
                let total = nlen + ndist;
                if total > lens.len() {
                    return err("gzip: too many lengths");
                }
                let mut i = 0;
                while i < total {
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
                        if i + rep > total {
                            return err("gzip: too many lengths");
                        }
                        lens[i..i + rep].fill(v);
                        i += rep;
                    }
                }
                let lit = Huff::new(&lens[..nlen])?;
                let dst = Huff::new(&lens[nlen..total])?;
                codes(b, out, out_start, &lit, &dst)?;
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

/// Decompress all concatenated RFC 1952 gzip members in `d`, validating FHCRC,
/// CRC32, ISIZE, and rejecting trailing truncated/corrupt bytes.
pub fn gunzip(d: &[u8]) -> Result<Vec<u8>> {
    if d.len() < 18 || !is_gzip(d) {
        return err("gzip: not a valid gzip file");
    }
    let mut out = Vec::with_capacity(d.len().saturating_mul(4));
    let mut pos = 0usize;
    while pos < d.len() {
        if pos + 18 > d.len() || d[pos] != 0x1f || d[pos + 1] != 0x8b {
            return err("gzip: truncated or corrupt trailing member");
        }
        if d[pos + 2] != 8 {
            return err("gzip: unknown compression method");
        }
        let flg = d[pos + 3];
        if flg & 0xe0 != 0 {
            return err("gzip: reserved header flags set");
        }
        let mut p = pos + 10;
        if flg & 4 != 0 {
            if p + 2 > d.len() {
                return err("gzip: truncated header");
            }
            p += 2 + (d[p] as usize | (d[p + 1] as usize) << 8);
            if p > d.len() {
                return err("gzip: truncated header");
            }
        }
        for bit in [8u8, 16] {
            if flg & bit != 0 {
                while p < d.len() && d[p] != 0 {
                    p += 1;
                }
                if p >= d.len() {
                    return err("gzip: truncated header");
                }
                p += 1;
            }
        }
        if flg & 2 != 0 {
            if p + 2 > d.len() {
                return err("gzip: truncated header");
            }
            let expected_hcrc = u16::from_le_bytes([d[p], d[p + 1]]);
            let actual_hcrc = (crc32(&d[pos..p]) & 0xffff) as u16;
            if actual_hcrc != expected_hcrc {
                return err("gzip: header CRC mismatch");
            }
            p += 2;
        }
        let out_start = out.len();
        let mut b = Bits { d, pos: p, bit: 0, cnt: 0 };
        inflate(&mut b, &mut out, out_start)?;
        b.align();
        let consumed = b.pos - (b.cnt / 8) as usize;
        if consumed + 8 > d.len() {
            return err("gzip: truncated trailer");
        }
        let expected_crc = u32::from_le_bytes(d[consumed..consumed + 4].try_into().unwrap());
        let expected_isize = u32::from_le_bytes(d[consumed + 4..consumed + 8].try_into().unwrap());
        let member_out = &out[out_start..];
        if (member_out.len() as u32) != expected_isize {
            return err("gzip: ISIZE mismatch");
        }
        if crc32(member_out) != expected_crc {
            return err("gzip: CRC32 mismatch");
        }
        pos = consumed + 8;
    }
    Ok(out)
}

fn crc32(d: &[u8]) -> u32 {
    static T: std::sync::OnceLock<[[u32; 256]; 4]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let mut t = [[0u32; 256]; 4];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
            }
            t[0][i] = c;
        }
        for i in 0..256 {
            let c0 = t[0][i];
            let c1 = t[0][(c0 & 0xff) as usize] ^ (c0 >> 8);
            let c2 = t[0][(c1 & 0xff) as usize] ^ (c1 >> 8);
            let c3 = t[0][(c2 & 0xff) as usize] ^ (c2 >> 8);
            t[1][i] = c1;
            t[2][i] = c2;
            t[3][i] = c3;
        }
        t
    });
    let mut c = !0u32;
    let mut chunks = d.chunks_exact(4);
    for ch in &mut chunks {
        c ^= u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        c = t[3][(c & 0xff) as usize]
            ^ t[2][((c >> 8) & 0xff) as usize]
            ^ t[1][((c >> 16) & 0xff) as usize]
            ^ t[0][((c >> 24) & 0xff) as usize];
    }
    for &b in chunks.remainder() {
        c = t[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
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

    #[test]
    fn multimember_and_corruption_rejected() {
        let a = b"ATOM      1  N   ALA A   1      11.104  13.207   2.100\n";
        let b = b"ATOM      2  CA  ALA A   1      12.560  13.207   2.100\n";
        let za = super::gzip_stored(a);
        let zb = super::gzip_stored(b);
        let mut both = za.clone();
        both.extend_from_slice(&zb);
        let mut expected = a.to_vec();
        expected.extend_from_slice(b);
        assert_eq!(super::gunzip(&both).unwrap(), expected);

        // Bad CRC32
        let mut bad_crc = za.clone();
        let n = bad_crc.len();
        bad_crc[n - 8] ^= 0x01;
        assert!(super::gunzip(&bad_crc).is_err());

        // Bad ISIZE
        let mut bad_isize = za.clone();
        bad_isize[n - 4] ^= 0x01;
        assert!(super::gunzip(&bad_isize).is_err());

        // Truncated second member (must not silently drop!)
        let mut trunc_second = za.clone();
        trunc_second.extend_from_slice(&zb[..10]);
        assert!(super::gunzip(&trunc_second).is_err());

        // Corrupted FHCRC
        let mut hcrc = vec![0x1f, 0x8b, 8, 2, 0, 0, 0, 0, 0, 255];
        let hc = (super::crc32(&hcrc) & 0xffff) as u16;
        hcrc.extend_from_slice(&(hc ^ 1).to_le_bytes());
        hcrc.extend_from_slice(&za[10..]);
        assert!(super::gunzip(&hcrc).is_err());

        // Cross-member back-reference must be rejected even when CRC32 & ISIZE match:
        // Member 1 ends in space (0x20); member 2 emits one literal space + length-3 match.
        // Distance 1 (valid) decodes to four spaces; flipping 1 bit to distance 2 reaches into
        // member 1 and must fail closed with distance-too-far-back.
        let m1_payload = b"ATOM      1  N   ALA A ";
        let m2_payload = b"    ";
        let m1 = super::gzip_stored(m1_payload);
        // Fixed-Huffman deflate block: BFINAL=1, BTYPE=01, lit 0x20 (0b01010000),
        // len 3 sym 257 (0b0000001), dist 1 sym 0 (0b00000), EOB sym 256 (0b0000000).
        let bits_dist1: u32 = 0b011 | (0b0000_1010 << 3) | (0b100_0000 << 11) | (0b00000 << 18);
        let mut m2_valid = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
        m2_valid.extend_from_slice(&bits_dist1.to_le_bytes());
        m2_valid.extend_from_slice(&super::crc32(m2_payload).to_le_bytes());
        m2_valid.extend_from_slice(&(m2_payload.len() as u32).to_le_bytes());

        let mut concat_valid = m1.clone();
        concat_valid.extend_from_slice(&m2_valid);
        let mut want = m1_payload.to_vec();
        want.extend_from_slice(m2_payload);
        assert_eq!(super::gunzip(&concat_valid).unwrap(), want);

        // Single-bit flip in the 5-bit distance code (sym 0 -> sym 1, distance 1 -> distance 2).
        let mut m2_cross = m2_valid.clone();
        m2_cross[10 + 2] ^= 1 << 6;
        let mut concat_cross = m1;
        concat_cross.extend_from_slice(&m2_cross);
        assert!(super::gunzip(&concat_cross).is_err());
    }
}

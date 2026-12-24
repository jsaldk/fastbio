//! Zero-copy read-only mmap wrapper plus pure-Rust RFC 1952 gzip decompression.

use std::fs::File;
use std::io;
use std::os::raw::{c_int, c_void};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::slice;

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

pub enum MappedBytes {
    Mmap { ptr: *mut u8, len: usize },
    Owned(Vec<u8>),
    Empty,
}

unsafe impl Send for MappedBytes {}
unsafe impl Sync for MappedBytes {}

impl Drop for MappedBytes {
    fn drop(&mut self) {
        if let MappedBytes::Mmap { ptr, len } = *self {
            if len > 0 && !ptr.is_null() {
                unsafe {
                    munmap(ptr as *mut c_void, len);
                }
            }
        }
    }
}

impl MappedBytes {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path.as_ref())?;
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(MappedBytes::Empty);
        }
        let ptr = unsafe {
            mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0)
        };
        if ptr == MAP_FAILED {
            let data = std::fs::read(path.as_ref())?;
            return Ok(MappedBytes::Owned(data));
        }
        Ok(MappedBytes::Mmap {
            ptr: ptr as *mut u8,
            len,
        })
    }

    pub fn open_auto_gz<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mb = Self::open(path)?;
        let s = mb.as_slice();
        if s.len() >= 2 && s[0] == 0x1f && s[1] == 0x8b {
            let raw = gunzip(s)?;
            Ok(MappedBytes::Owned(raw))
        } else {
            Ok(mb)
        }
    }

    pub fn from_vec(v: Vec<u8>) -> Self {
        if v.is_empty() {
            MappedBytes::Empty
        } else {
            MappedBytes::Owned(v)
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            MappedBytes::Mmap { ptr, len } => unsafe { slice::from_raw_parts(*ptr, *len) },
            MappedBytes::Owned(v) => v.as_slice(),
            MappedBytes::Empty => &[],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/* Pure-Rust RFC 1952 + RFC 1951 inflate (no libz dependency). */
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
    fn read_bits(&mut self, n: u32) -> io::Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill();
        if self.bits < n {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip stream"));
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let drop_bits = self.bits & 7;
        self.buf >>= drop_bits;
        self.bits -= drop_bits;
    }

    #[inline]
    fn read_bytes(&mut self, out: &mut [u8]) -> io::Result<()> {
        self.align_byte();
        for b in out.iter_mut() {
            if self.bits >= 8 {
                *b = (self.buf & 0xff) as u8;
                self.buf >>= 8;
                self.bits -= 8;
            } else if self.pos < self.data.len() {
                *b = self.data[self.pos];
                self.pos += 1;
            } else {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated gzip stream"));
            }
        }
        Ok(())
    }

    fn byte_pos(&self) -> usize {
        self.pos - (self.bits as usize / 8)
    }
}

struct HuffTable {
    counts: [i32; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0i32; 16];
        for &l in lengths {
            if l > 15 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman code length"));
            }
            counts[l as usize] += 1;
        }
        if counts[0] == lengths.len() as i32 {
            return Ok(Self { counts, symbols: Vec::new() });
        }
        let mut left = 1i32;
        for len in 1..=15 {
            left <<= 1;
            left -= counts[len];
            if left < 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "over-subscribed huffman tree"));
            }
        }
        let mut offs = [0usize; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + counts[len] as usize;
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let idx = offs[l as usize];
                symbols[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> io::Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len];
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, "invalid huffman code"))
    }
}

const LEN_BASE: [usize; 29] = [
    3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258,
];
const LEN_EXT: [u32; 29] = [
    0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0,
];
const DIST_BASE: [usize; 30] = [
    1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,
    8193,12289,16385,24577,
];
const DIST_EXT: [u32; 30] = [
    0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,
];
const CL_ORDER: [usize; 19] = [
    16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15,
];

fn inflate_codes(
    br: &mut BitReader<'_>,
    ll: &HuffTable,
    dt: &HuffTable,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    loop {
        let sym = ll.decode(br)? as usize;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = sym - 257;
            if li >= 29 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate length"));
            }
            let len = LEN_BASE[li] + br.read_bits(LEN_EXT[li])? as usize;
            let di = dt.decode(br)? as usize;
            if di >= 30 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate distance"));
            }
            let dist = DIST_BASE[di] + br.read_bits(DIST_EXT[di])? as usize;
            if dist == 0 || dist > out.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "deflate distance out of range"));
            }
            let start = out.len() - dist;
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
}

pub fn gunzip(input: &[u8]) -> io::Result<Vec<u8>> {
    let mut off = 0usize;
    let mut out = Vec::with_capacity(input.len().saturating_mul(3));
    while off < input.len() {
        let s = &input[off..];
        if s.len() < 10 || s[0] != 0x1f || s[1] != 0x8b || s[2] != 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid gzip header"));
        }
        let flg = s[3];
        let mut p = 10usize;
        if flg & 0x04 != 0 {
            if p + 2 > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gzip xlen")); }
            let xlen = u16::from_le_bytes([s[p], s[p + 1]]) as usize;
            p += 2 + xlen;
        }
        if flg & 0x08 != 0 {
            while p < s.len() && s[p] != 0 { p += 1; }
            p += 1;
        }
        if flg & 0x10 != 0 {
            while p < s.len() && s[p] != 0 { p += 1; }
            p += 1;
        }
        if flg & 0x02 != 0 {
            p += 2;
        }
        if p >= s.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gzip header truncated"));
        }
        let mut br = BitReader::new(&s[p..]);
        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    let mut hdr = [0u8; 4];
                    br.read_bytes(&mut hdr)?;
                    let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                    let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                    if len != !nlen {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid stored block length"));
                    }
                    let start = out.len();
                    out.resize(start + len as usize, 0);
                    br.read_bytes(&mut out[start..])?;
                }
                1 => {
                    let mut ll_lens = [0u8; 288];
                    for v in &mut ll_lens[0..=143] { *v = 8; }
                    for v in &mut ll_lens[144..=255] { *v = 9; }
                    for v in &mut ll_lens[256..=279] { *v = 7; }
                    for v in &mut ll_lens[280..=287] { *v = 8; }
                    let dt_lens = [5u8; 32];
                    let ll = HuffTable::build(&ll_lens)?;
                    let dt = HuffTable::build(&dt_lens)?;
                    inflate_codes(&mut br, &ll, &dt, &mut out)?;
                }
                2 => {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = vec![0u8; total];
                    let mut i = 0usize;
                    while i < total {
                        let sym = cl_tab.decode(&mut br)? as usize;
                        if sym < 16 {
                            lens[i] = sym as u8;
                            i += 1;
                        } else if sym == 16 {
                            if i == 0 { return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid rle")); }
                            let rep = 3 + br.read_bits(2)? as usize;
                            let prev = lens[i - 1];
                            for _ in 0..rep {
                                if i >= total { return Err(io::Error::new(io::ErrorKind::InvalidData, "rle overflow")); }
                                lens[i] = prev;
                                i += 1;
                            }
                        } else if sym == 17 {
                            let rep = 3 + br.read_bits(3)? as usize;
                            for _ in 0..rep {
                                if i >= total { return Err(io::Error::new(io::ErrorKind::InvalidData, "rle overflow")); }
                                lens[i] = 0;
                                i += 1;
                            }
                        } else if sym == 18 {
                            let rep = 11 + br.read_bits(7)? as usize;
                            for _ in 0..rep {
                                if i >= total { return Err(io::Error::new(io::ErrorKind::InvalidData, "rle overflow")); }
                                lens[i] = 0;
                                i += 1;
                            }
                        } else {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid code length symbol"));
                        }
                    }
                    let ll = HuffTable::build(&lens[..hlit])?;
                    let dt = HuffTable::build(&lens[hlit..])?;
                    inflate_codes(&mut br, &ll, &dt, &mut out)?;
                }
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid deflate block type")),
            }
            if bfinal != 0 {
                break;
            }
        }
        br.align_byte();
        let consumed = br.byte_pos();
        off += p + consumed + 8; // skip CRC32 + ISIZE
    }
    Ok(out)
}

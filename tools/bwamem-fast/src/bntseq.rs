//! Reference metadata (`.ann`, `.amb`, `.alt`) and the 2-bit packed reference (`.pac`).

use std::fs;
use std::io;

pub struct Ann {
    pub offset: i64,
    pub len: i32,
    pub is_alt: bool,
    pub name: String,
    pub anno: String,
}

pub struct Bns {
    pub l_pac: i64,
    pub n_seqs: i32,
    pub anns: Vec<Ann>,
}

pub static NST_NT4: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'-' as usize] = 5;
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b'a' as usize] = 0;
    t[b'c' as usize] = 1;
    t[b'g' as usize] = 2;
    t[b't' as usize] = 3;
    t
};

/// Minimal fscanf-like tokenizer over a byte buffer.
struct Scan<'a> {
    b: &'a [u8],
    p: usize,
}

#[inline]
fn is_space(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\n' || c == 0x0b || c == 0x0c || c == b'\r'
}

impl<'a> Scan<'a> {
    fn token(&mut self) -> Option<&'a [u8]> {
        while self.p < self.b.len() && is_space(self.b[self.p]) {
            self.p += 1;
        }
        if self.p >= self.b.len() {
            return None;
        }
        let s = self.p;
        while self.p < self.b.len() && !is_space(self.b[self.p]) {
            self.p += 1;
        }
        Some(&self.b[s..self.p])
    }
    fn int<T: std::str::FromStr>(&mut self) -> Option<T> {
        let t = self.token()?;
        std::str::from_utf8(t).ok()?.parse().ok()
    }
    fn rest_of_line(&mut self) -> Option<&'a [u8]> {
        let s = self.p;
        while self.p < self.b.len() && self.b[self.p] != b'\n' {
            self.p += 1;
        }
        if self.p >= self.b.len() {
            return None; // EOF before newline: upstream treats as a read error
        }
        let r = &self.b[s..self.p];
        self.p += 1;
        Some(r)
    }
}

fn bad(f: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("parse error reading {}", f))
}

impl Bns {
    pub fn restore(prefix: &str) -> io::Result<Bns> {
        let ann_fn = format!("{}.ann", prefix);
        let amb_fn = format!("{}.amb", prefix);
        let ann = fs::read(&ann_fn)?;
        let mut sc = Scan { b: &ann, p: 0 };
        let l_pac: i64 = sc.int().ok_or_else(|| bad(&ann_fn))?;
        let n_seqs: i32 = sc.int().ok_or_else(|| bad(&ann_fn))?;
        let _seed: u32 = sc.int().ok_or_else(|| bad(&ann_fn))?;
        let mut anns = Vec::with_capacity(n_seqs as usize);
        for _ in 0..n_seqs {
            let _gi: u32 = sc.int().ok_or_else(|| bad(&ann_fn))?;
            let name = String::from_utf8_lossy(sc.token().ok_or_else(|| bad(&ann_fn))?).into_owned();
            let mut com = sc.rest_of_line().ok_or_else(|| bad(&ann_fn))?;
            if com.len() > 8191 - 1 {
                com = &com[..8191 - 1];
            }
            let anno = if com.len() > 1 && com != b" (null)" {
                String::from_utf8_lossy(&com[1..]).into_owned()
            } else {
                String::new()
            };
            let offset: i64 = sc.int().ok_or_else(|| bad(&ann_fn))?;
            let len: i32 = sc.int().ok_or_else(|| bad(&ann_fn))?;
            let _n_ambs: i32 = sc.int().ok_or_else(|| bad(&ann_fn))?;
            anns.push(Ann { offset, len, is_alt: false, name, anno });
        }
        let amb = fs::read(&amb_fn)?;
        let mut sc = Scan { b: &amb, p: 0 };
        let l2: i64 = sc.int().ok_or_else(|| bad(&amb_fn))?;
        let n2: i32 = sc.int().ok_or_else(|| bad(&amb_fn))?;
        let n_holes: i32 = sc.int().ok_or_else(|| bad(&amb_fn))?;
        if l2 != l_pac || n2 != n_seqs {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "inconsistent .ann and .amb files."));
        }
        // holes are validated but unused: .pac already carries the random bases
        for _ in 0..n_holes {
            sc.int::<i64>().ok_or_else(|| bad(&amb_fn))?;
            sc.int::<i32>().ok_or_else(|| bad(&amb_fn))?;
            sc.token().ok_or_else(|| bad(&amb_fn))?;
        }
        let mut bns = Bns { l_pac, n_seqs, anns };
        if let Ok(alt) = fs::read(format!("{}.alt", prefix)) {
            let mut names = std::collections::HashMap::new();
            for (i, a) in bns.anns.iter().enumerate() {
                names.insert(a.name.as_bytes().to_vec(), i);
            }
            let mut cur: Vec<u8> = Vec::new();
            let mut i = 0usize;
            while i < alt.len() {
                let c = alt[i];
                if c == b'\t' || c == b'\n' || c == b'\r' {
                    if cur.first() != Some(&b'@') {
                        if let Some(&k) = names.get(&cur) {
                            bns.anns[k].is_alt = true;
                        }
                    }
                    while i < alt.len() && alt[i] != b'\n' {
                        i += 1;
                    }
                    cur.clear();
                } else {
                    cur.push(c);
                }
                i += 1;
            }
        }
        Ok(bns)
    }

    pub fn load_pac(prefix: &str, l_pac: i64) -> io::Result<Vec<u8>> {
        let mut pac = fs::read(format!("{}.pac", prefix))?;
        let need = (l_pac / 4 + 1) as usize;
        if pac.len() < need {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated .pac file"));
        }
        pac.truncate(need);
        Ok(pac)
    }

    #[inline]
    pub fn depos(&self, pos: i64) -> (i64, bool) {
        if pos >= self.l_pac {
            ((self.l_pac << 1) - 1 - pos, true)
        } else {
            (pos, false)
        }
    }

    pub fn pos2rid(&self, pos_f: i64) -> i32 {
        if pos_f >= self.l_pac {
            return -1;
        }
        let (mut left, mut mid, mut right) = (0i32, 0i32, self.n_seqs);
        while left < right {
            mid = (left + right) >> 1;
            if pos_f >= self.anns[mid as usize].offset {
                if mid == self.n_seqs - 1 {
                    break;
                }
                if pos_f < self.anns[mid as usize + 1].offset {
                    break;
                }
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        mid
    }

    pub fn intv2rid(&self, rb: i64, re: i64) -> i32 {
        if rb < self.l_pac && re > self.l_pac {
            return -2;
        }
        let rid_b = self.pos2rid(self.depos(rb).0);
        let rid_e = if rb < re { self.pos2rid(self.depos(re - 1).0) } else { rid_b };
        if rid_b == rid_e {
            rid_b
        } else {
            -1
        }
    }
}

#[inline(always)]
pub fn get_pac(pac: &[u8], l: i64) -> u8 {
    (pac[(l >> 2) as usize] >> ((((!l) & 3) as u32) << 1)) & 3
}

/// bns_get_seq: fills `out` and returns its length (0 if bridging strands).
pub fn get_seq(l_pac: i64, pac: &[u8], mut beg: i64, mut end: i64, out: &mut Vec<u8>) -> i64 {
    out.clear();
    if end < beg {
        std::mem::swap(&mut beg, &mut end);
    }
    if end > l_pac << 1 {
        end = l_pac << 1;
    }
    if beg < 0 {
        beg = 0;
    }
    if beg >= l_pac || end <= l_pac {
        let len = end - beg;
        if len <= 0 {
            return len.max(0);
        }
        out.reserve(len as usize);
        if beg >= l_pac {
            let beg_f = (l_pac << 1) - 1 - end;
            let end_f = (l_pac << 1) - 1 - beg;
            let mut k = end_f;
            while k > beg_f {
                out.push(3 - get_pac(pac, k));
                k -= 1;
            }
        } else {
            // forward strand: unpack, byte-at-a-time where aligned
            let mut k = beg;
            while k < end && (k & 3) != 0 {
                out.push(get_pac(pac, k));
                k += 1;
            }
            while k + 4 <= end {
                let b = pac[(k >> 2) as usize];
                out.extend_from_slice(&[b >> 6, (b >> 4) & 3, (b >> 2) & 3, b & 3]);
                k += 4;
            }
            while k < end {
                out.push(get_pac(pac, k));
                k += 1;
            }
        }
        len
    } else {
        0
    }
}

/// bns_fetch_seq
pub fn fetch_seq(bns: &Bns, pac: &[u8], beg: &mut i64, mid: i64, end: &mut i64, out: &mut Vec<u8>) -> i32 {
    if *end < *beg {
        std::mem::swap(beg, end);
    }
    debug_assert!(*beg <= mid && mid < *end);
    let (pf, is_rev) = bns.depos(mid);
    let rid = bns.pos2rid(pf);
    let mut far_beg = bns.anns[rid as usize].offset;
    let mut far_end = far_beg + bns.anns[rid as usize].len as i64;
    if is_rev {
        let tmp = far_beg;
        far_beg = (bns.l_pac << 1) - far_end;
        far_end = (bns.l_pac << 1) - tmp;
    }
    *beg = (*beg).max(far_beg);
    *end = (*end).min(far_end);
    let len = get_seq(bns.l_pac, pac, *beg, *end, out);
    if *end - *beg != len {
        eprintln!(
            "[E::bns_fetch_seq] begin={}, mid={}, end={}, len={}, rid={}, far_beg={}, far_end={}",
            *beg, mid, *end, len, rid, far_beg, far_end
        );
        std::process::abort();
    }
    rid
}

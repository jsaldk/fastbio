/// Fixed 256-bit packed k-mer supporting k up to 128 (4 x u64 little-endian words).
/// Base len-1 (rightmost/newest) lives at bit offset 0..2 of w[0].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub struct Kmer {
    pub w: [u64; 4],
}

impl std::hash::Hash for Kmer {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.fast_hash());
    }
}

/// Fixed 192-bit packed k-mer supporting k up to 96 (3 x u64 little-endian words).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Kmer3 {
    pub w: [u64; 3],
}

/// Width-specialized compact k-mer key trait (u64 <= 32, u128 <= 64, Kmer3 <= 96, Kmer <= 128).
pub trait KmerKey: Copy + Default + Eq + Send + Sync + 'static {
    fn zero() -> Self;
    fn push_right_masked(self, base: u8, len: usize) -> Self;
    fn push_left_masked(self, base: u8, len: usize) -> Self;
    fn revcomp(self, len: usize) -> Self;
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering;
    fn edge_prefix(self) -> Self;
    fn edge_suffix(self, k: usize) -> Self;
    fn last_base(self) -> u8;
    fn first_base(self, len: usize) -> u8;
    fn to_2bit_vec(self, len: usize) -> Vec<u8>;
    fn fast_hash(self) -> u64;
    fn to_kmer(self) -> Kmer;
    fn from_kmer(km: Kmer) -> Self;

    #[inline(always)]
    fn canonical_with_rc(self, rc: Self) -> (Self, bool) {
        if self.cmp_key(&rc) != std::cmp::Ordering::Greater {
            (self, true)
        } else {
            (rc, false)
        }
    }

    #[inline(always)]
    fn canonical(self, len: usize) -> (Self, bool) {
        let rc = self.revcomp(len);
        self.canonical_with_rc(rc)
    }
}

impl KmerKey for u64 {
    #[inline(always)]
    fn zero() -> Self {
        0
    }

    #[inline(always)]
    fn push_right_masked(self, base: u8, len: usize) -> Self {
        let mask = if len >= 32 { u64::MAX } else { (1u64 << (len << 1)) - 1 };
        ((self << 2) | (base as u64 & 3)) & mask
    }

    #[inline(always)]
    fn push_left_masked(self, base: u8, len: usize) -> Self {
        let shift = (len - 1) << 1;
        let mask = if len >= 32 { u64::MAX } else { (1u64 << (len << 1)) - 1 };
        ((self >> 2) | ((base as u64 & 3) << shift)) & mask
    }

    #[inline(always)]
    fn revcomp(self, len: usize) -> Self {
        let shift = 64 - (len << 1);
        revcomp_word(self) >> shift
    }

    #[inline(always)]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }

    #[inline(always)]
    fn edge_prefix(self) -> Self {
        self >> 2
    }

    #[inline(always)]
    fn edge_suffix(self, k: usize) -> Self {
        let mask = if k >= 32 { u64::MAX } else { (1u64 << (k << 1)) - 1 };
        self & mask
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        (self & 3) as u8
    }

    #[inline(always)]
    fn first_base(self, len: usize) -> u8 {
        ((self >> ((len - 1) << 1)) & 3) as u8
    }

    #[inline]
    fn to_2bit_vec(self, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in (0..len).rev() {
            v.push(((self >> (i << 1)) & 3) as u8);
        }
        v
    }

    #[inline(always)]
    fn fast_hash(self) -> u64 {
        mix64(self)
    }

    #[inline(always)]
    fn to_kmer(self) -> Kmer {
        Kmer { w: [self, 0, 0, 0] }
    }

    #[inline(always)]
    fn from_kmer(km: Kmer) -> Self {
        km.w[0]
    }
}

impl KmerKey for u128 {
    #[inline(always)]
    fn zero() -> Self {
        0
    }

    #[inline(always)]
    fn push_right_masked(self, base: u8, len: usize) -> Self {
        let mask = if len >= 64 { u128::MAX } else { (1u128 << (len << 1)) - 1 };
        ((self << 2) | (base as u128 & 3)) & mask
    }

    #[inline(always)]
    fn push_left_masked(self, base: u8, len: usize) -> Self {
        let shift = (len - 1) << 1;
        let mask = if len >= 64 { u128::MAX } else { (1u128 << (len << 1)) - 1 };
        ((self >> 2) | ((base as u128 & 3) << shift)) & mask
    }

    #[inline(always)]
    fn revcomp(self, len: usize) -> Self {
        let r0 = revcomp_word(self as u64) as u128;
        let r1 = revcomp_word((self >> 64) as u64) as u128;
        let full = (r0 << 64) | r1;
        full >> (128 - (len << 1))
    }

    #[inline(always)]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }

    #[inline(always)]
    fn edge_prefix(self) -> Self {
        self >> 2
    }

    #[inline(always)]
    fn edge_suffix(self, k: usize) -> Self {
        let mask = if k >= 64 { u128::MAX } else { (1u128 << (k << 1)) - 1 };
        self & mask
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        (self as u64 & 3) as u8
    }

    #[inline(always)]
    fn first_base(self, len: usize) -> u8 {
        ((self >> ((len - 1) << 1)) & 3) as u8
    }

    #[inline]
    fn to_2bit_vec(self, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in (0..len).rev() {
            v.push(((self >> (i << 1)) & 3) as u8);
        }
        v
    }

    #[inline(always)]
    fn fast_hash(self) -> u64 {
        let h = mix64(self as u64);
        let hi = (self >> 64) as u64;
        h.rotate_left(17) ^ mix64(hi.wrapping_add(0x9E3779B97F4A7C15))
    }

    #[inline(always)]
    fn to_kmer(self) -> Kmer {
        Kmer {
            w: [self as u64, (self >> 64) as u64, 0, 0],
        }
    }

    #[inline(always)]
    fn from_kmer(km: Kmer) -> Self {
        (km.w[0] as u128) | ((km.w[1] as u128) << 64)
    }
}

#[inline(always)]
fn mask_in_place_3(w: &mut [u64; 3], len: usize) {
    if len == 0 {
        *w = [0; 3];
        return;
    }
    let full = len >> 5;
    let rem = len & 31;
    if full < 3 {
        if rem == 0 {
            w[full] = 0;
        } else {
            w[full] &= (1u64 << (rem << 1)) - 1;
        }
        for slot in w.iter_mut().skip(full + 1) {
            *slot = 0;
        }
    }
}

impl KmerKey for Kmer3 {
    #[inline(always)]
    fn zero() -> Self {
        Self { w: [0; 3] }
    }

    #[inline(always)]
    fn push_right_masked(self, base: u8, len: usize) -> Self {
        let mut w = self.w;
        w[2] = (w[2] << 2) | (w[1] >> 62);
        w[1] = (w[1] << 2) | (w[0] >> 62);
        w[0] = (w[0] << 2) | (base as u64 & 3);
        mask_in_place_3(&mut w, len);
        Self { w }
    }

    #[inline(always)]
    fn push_left_masked(self, base: u8, len: usize) -> Self {
        let mut w = self.w;
        w[0] = (w[0] >> 2) | (w[1] << 62);
        w[1] = (w[1] >> 2) | (w[2] << 62);
        w[2] >>= 2;
        let pos = len - 1;
        w[pos >> 5] |= ((base as u64) & 3) << ((pos & 31) << 1);
        mask_in_place_3(&mut w, len);
        Self { w }
    }

    #[inline(always)]
    fn revcomp(self, len: usize) -> Self {
        let r0 = revcomp_word(self.w[0]);
        let r1 = revcomp_word(self.w[1]);
        let r2 = revcomp_word(self.w[2]);
        let bit_shift = 192 - (len << 1);
        let ws = bit_shift >> 6;
        let bs = bit_shift & 63;
        let src = [r2, r1, r0];
        let mut out = [0u64; 3];
        for i in 0..3 {
            let idx = i + ws;
            if idx < 3 {
                let mut v = src[idx] >> bs;
                if bs > 0 && idx + 1 < 3 {
                    v |= src[idx + 1] << (64 - bs);
                }
                out[i] = v;
            }
        }
        Self { w: out }
    }

    #[inline(always)]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.w[2]
            .cmp(&other.w[2])
            .then_with(|| self.w[1].cmp(&other.w[1]))
            .then_with(|| self.w[0].cmp(&other.w[0]))
    }

    #[inline(always)]
    fn edge_prefix(self) -> Self {
        let mut w = self.w;
        w[0] = (w[0] >> 2) | (w[1] << 62);
        w[1] = (w[1] >> 2) | (w[2] << 62);
        w[2] >>= 2;
        Self { w }
    }

    #[inline(always)]
    fn edge_suffix(self, k: usize) -> Self {
        let mut w = self.w;
        mask_in_place_3(&mut w, k);
        Self { w }
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        (self.w[0] & 3) as u8
    }

    #[inline(always)]
    fn first_base(self, len: usize) -> u8 {
        let pos = len - 1;
        ((self.w[pos >> 5] >> ((pos & 31) << 1)) & 3) as u8
    }

    #[inline]
    fn to_2bit_vec(self, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in (0..len).rev() {
            v.push(((self.w[i >> 5] >> ((i & 31) << 1)) & 3) as u8);
        }
        v
    }

    #[inline(always)]
    fn fast_hash(self) -> u64 {
        let mut h = mix64(self.w[0]);
        h = h.rotate_left(17) ^ mix64(self.w[1].wrapping_add(0x9E3779B97F4A7C15));
        h = h.rotate_left(17) ^ mix64(self.w[2].wrapping_add(0xBF58476D1CE4E5B9));
        h ^ (h >> 32)
    }

    #[inline(always)]
    fn to_kmer(self) -> Kmer {
        Kmer {
            w: [self.w[0], self.w[1], self.w[2], 0],
        }
    }

    #[inline(always)]
    fn from_kmer(km: Kmer) -> Self {
        Self {
            w: [km.w[0], km.w[1], km.w[2]],
        }
    }
}

impl KmerKey for Kmer {
    #[inline(always)]
    fn zero() -> Self {
        Kmer::zero()
    }

    #[inline(always)]
    fn push_right_masked(self, base: u8, len: usize) -> Self {
        Kmer::push_right_masked(&self, base, len)
    }

    #[inline(always)]
    fn push_left_masked(self, base: u8, len: usize) -> Self {
        Kmer::push_left_masked(&self, base, len)
    }

    #[inline(always)]
    fn revcomp(self, len: usize) -> Self {
        Kmer::revcomp(&self, len)
    }

    #[inline(always)]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp_words(other)
    }

    #[inline(always)]
    fn edge_prefix(self) -> Self {
        Kmer::edge_prefix(&self)
    }

    #[inline(always)]
    fn edge_suffix(self, k: usize) -> Self {
        Kmer::edge_suffix(&self, k)
    }

    #[inline(always)]
    fn last_base(self) -> u8 {
        Kmer::last_base(&self)
    }

    #[inline(always)]
    fn first_base(self, len: usize) -> u8 {
        Kmer::first_base(&self, len)
    }

    #[inline]
    fn to_2bit_vec(self, len: usize) -> Vec<u8> {
        Kmer::to_2bit_vec(&self, len)
    }

    #[inline(always)]
    fn fast_hash(self) -> u64 {
        Kmer::fast_hash(&self)
    }

    #[inline(always)]
    fn to_kmer(self) -> Kmer {
        self
    }

    #[inline(always)]
    fn from_kmer(km: Kmer) -> Self {
        km
    }
}

impl Kmer {
    #[inline]
    pub const fn zero() -> Self {
        Self { w: [0; 4] }
    }

    #[inline]
    pub fn from_2bit(seq: &[u8]) -> Option<Self> {
        let len = seq.len();
        debug_assert!(len <= 128);
        let mut w = [0u64; 4];
        for (i, &b) in seq.iter().enumerate() {
            if b >= 4 {
                return None;
            }
            let word = i >> 5;
            let shift = (i & 31) << 1;
            w[word] |= (b as u64) << shift;
        }
        Some(Self { w })
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u8 {
        ((self.w[idx >> 5] >> ((idx & 31) << 1)) & 3) as u8
    }

    #[inline]
    pub fn push_right_masked(&self, base: u8, len: usize) -> Self {
        let mut w = self.w;
        let b = (base as u64) & 3;
        w[3] = (w[3] << 2) | (w[2] >> 62);
        w[2] = (w[2] << 2) | (w[1] >> 62);
        w[1] = (w[1] << 2) | (w[0] >> 62);
        w[0] = (w[0] << 2) | b;
        mask_in_place(&mut w, len);
        Self { w }
    }

    #[inline]
    pub fn push_left_masked(&self, base: u8, len: usize) -> Self {
        let mut w = self.w;
        w[0] = (w[0] >> 2) | (w[1] << 62);
        w[1] = (w[1] >> 2) | (w[2] << 62);
        w[2] = (w[2] >> 2) | (w[3] << 62);
        w[3] >>= 2;
        let pos = len - 1;
        w[pos >> 5] |= ((base as u64) & 3) << ((pos & 31) << 1);
        mask_in_place(&mut w, len);
        Self { w }
    }

    #[inline]
    pub fn from_2bit_msb_first(seq: &[u8]) -> Option<Self> {
        let mut w = [0u64; 4];
        let len = seq.len();
        for (i, &b) in seq.iter().enumerate() {
            if b >= 4 {
                return None;
            }
            let pos = len - 1 - i;
            w[pos >> 5] |= (b as u64) << ((pos & 31) << 1);
        }
        Some(Self { w })
    }

    #[inline]
    pub fn revcomp(&self, len: usize) -> Self {
        let full = revcomp_word(self.w[0]);
        if len <= 32 {
            let shift = 64 - (len << 1);
            return Self {
                w: [full >> shift, 0, 0, 0],
            };
        }
        let r0 = full;
        let r1 = revcomp_word(self.w[1]);
        if len <= 64 {
            let shift = 128 - (len << 1);
            let lo = if shift == 0 {
                r1
            } else {
                (r1 >> shift) | (r0 << (64 - shift))
            };
            let hi = if shift == 0 { r0 } else { r0 >> shift };
            return Self {
                w: [lo, hi, 0, 0],
            };
        }
        let r2 = revcomp_word(self.w[2]);
        let r3 = revcomp_word(self.w[3]);
        let bit_shift = 256 - (len << 1);
        let ws = bit_shift >> 6;
        let bs = bit_shift & 63;
        let src = [r3, r2, r1, r0];
        let mut out = [0u64; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = i + ws;
            if idx < 4 {
                let mut v = src[idx] >> bs;
                if bs > 0 && idx + 1 < 4 {
                    v |= src[idx + 1] << (64 - bs);
                }
                *slot = v;
            }
        }
        Self { w: out }
    }

    #[inline]
    pub fn canonical_with_rc(&self, rc: &Self) -> (Self, bool) {
        if self.cmp_words(rc) <= std::cmp::Ordering::Equal {
            (*self, false)
        } else {
            (*rc, true)
        }
    }

    #[inline]
    pub fn canonical(&self, len: usize) -> Self {
        let rc = self.revcomp(len);
        if self.cmp_words(&rc) <= std::cmp::Ordering::Equal {
            *self
        } else {
            rc
        }
    }

    #[inline]
    pub fn cmp_words(&self, other: &Self) -> std::cmp::Ordering {
        self.w[3]
            .cmp(&other.w[3])
            .then_with(|| self.w[2].cmp(&other.w[2]))
            .then_with(|| self.w[1].cmp(&other.w[1]))
            .then_with(|| self.w[0].cmp(&other.w[0]))
    }

    #[inline]
    pub fn edge_prefix(&self) -> Self {
        let mut w = self.w;
        w[0] = (w[0] >> 2) | (w[1] << 62);
        w[1] = (w[1] >> 2) | (w[2] << 62);
        w[2] = (w[2] >> 2) | (w[3] << 62);
        w[3] >>= 2;
        Self { w }
    }

    #[inline]
    pub fn edge_suffix(&self, k: usize) -> Self {
        let mut w = self.w;
        mask_in_place(&mut w, k);
        Self { w }
    }

    #[inline]
    pub fn last_base(&self) -> u8 {
        (self.w[0] & 3) as u8
    }

    #[inline]
    pub fn first_base(&self, len: usize) -> u8 {
        let pos = len - 1;
        ((self.w[pos >> 5] >> ((pos & 31) << 1)) & 3) as u8
    }

    #[inline]
    pub fn to_2bit_vec(&self, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len);
        for i in (0..len).rev() {
            v.push(((self.w[i >> 5] >> ((i & 31) << 1)) & 3) as u8);
        }
        v
    }

    #[inline]
    pub fn fast_hash(&self) -> u64 {
        let mut h = 0x517CC1B727220A95u64;
        h ^= mix64(self.w[0]);
        if (self.w[1] | self.w[2] | self.w[3]) != 0 {
            h = h.rotate_left(17) ^ mix64(self.w[1].wrapping_add(0x9E3779B97F4A7C15));
            h = h.rotate_left(17) ^ mix64(self.w[2].wrapping_add(0xBF58476D1CE4E5B9));
            h = h.rotate_left(17) ^ mix64(self.w[3].wrapping_add(0x94D049BB133111EB));
        }
        h ^ (h >> 32)
    }

    #[inline]
    pub fn is_valid_bases(b: u8) -> bool {
        b < 4
    }
}

#[inline]
pub fn mask_in_place(w: &mut [u64; 4], len: usize) {
    if len == 0 {
        *w = [0; 4];
        return;
    }
    let full = len >> 5;
    let rem = len & 31;
    if full < 4 {
        if rem == 0 {
            w[full] = 0;
        } else {
            w[full] &= (1u64 << (rem << 1)) - 1;
        }
        for slot in w.iter_mut().skip(full + 1) {
            *slot = 0;
        }
    }
}

/// Reverse-complement all 32 packed 2-bit bases in a single 64-bit word.
#[inline(always)]
pub fn revcomp_word(mut x: u64) -> u64 {
    x = !x;
    x = ((x & 0x3333_3333_3333_3333) << 2) | ((x >> 2) & 0x3333_3333_3333_3333);
    x = ((x & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((x >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    x.swap_bytes()
}

#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

#[inline(always)]
pub fn revcomp_base(b: u8) -> u8 {
    3u8 - b
}

#[inline(always)]
pub fn base_to_ascii(b: u8) -> u8 {
    match b {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

#[inline]
pub fn cmp_kmer_desc_order(a: &Kmer, b: &Kmer) -> std::cmp::Ordering {
    a.cmp_words(b)
}

/// Deterministic Hasher using splitmix64.
#[derive(Default)]
pub struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x100000001b3) ^ (b as u64);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = mix64(self.0 ^ i);
    }
    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 = mix64(self.0 ^ (i as u64)) ^ mix64((i >> 64) as u64);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = mix64(self.0 ^ (i as u64));
    }
}

#[derive(Default, Clone, Copy)]
pub struct FastBuildHasher;

impl std::hash::BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;
    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0x517CC1B727220A95)
    }
}

pub type FastMap<K, V> = std::collections::HashMap<K, V, FastBuildHasher>;

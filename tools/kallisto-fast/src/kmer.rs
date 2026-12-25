/// Fast 64-bit SplitMix64 bijective hash matching `kfast_hash64` in C.
#[inline(always)]
pub const fn hash64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Secondary independent 64-bit mixer for 128-bit equivalence-class color signatures.
#[inline(always)]
pub const fn hash64_alt(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

/// Lemire fast range reduction: maps uniform u64 hash to `[0, cap)`.
#[inline(always)]
pub const fn fast_range(h: u64, cap: u64) -> usize {
    (((h as u128).wrapping_mul(cap as u128)) >> 64) as usize
}

/// Reverse-complement a k-mer packed in the lowest `2*k` bits of `fwd`.
/// Bit order: base 0 is in the highest 2 bits `(2*(k-1) .. 2*k)`, base `k-1` in bits `0..2`.
#[inline(always)]
pub fn revcomp_kmer(mut fwd: u64, k: u32) -> u64 {
    // Complement all bits first, then reverse 2-bit pairs.
    fwd = !fwd;
    // Swap adjacent 2-bit pairs -> 4-bit -> 8-bit -> 16-bit -> 32-bit
    fwd = ((fwd & 0x3333_3333_3333_3333) << 2) | ((fwd >> 2) & 0x3333_3333_3333_3333);
    fwd = ((fwd & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((fwd >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    fwd = fwd.swap_bytes();
    fwd >> (64 - 2 * k)
}

/// Compute forward k-mer from a slice of `k` already-2bit-encoded valid bytes (`0..4`).
#[inline(always)]
pub fn kmer_from_enc_clean(enc: &[u8]) -> u64 {
    let mut fwd = 0u64;
    for &b in enc {
        fwd = (fwd << 2) | (b as u64);
    }
    fwd
}

/// Compute forward k-mer from a slice of `k` already-2bit-encoded bytes (`0..4`).
/// Returns `None` if any byte is `>= 4`.
#[inline(always)]
pub fn kmer_from_enc(enc: &[u8]) -> Option<u64> {
    let mut fwd = 0u64;
    for &b in enc {
        if b >= 4 {
            return None;
        }
        fwd = (fwd << 2) | (b as u64);
    }
    Some(fwd)
}

/// Compute `(canon, sense)` from a slice of `k` 2-bit encoded bytes (`0..4`).
#[inline(always)]
pub fn canon_from_enc(enc: &[u8], k: u32) -> Option<(u64, bool)> {
    let fwd = kmer_from_enc(enc)?;
    let rev = revcomp_kmer(fwd, k);
    if fwd <= rev {
        Some((fwd, true))
    } else {
        Some((rev, false))
    }
}

/// Compact 2-bit packed DNA buffer stored in `Vec<u64>` (32 bases per word, MSB-first within each word).
/// Storing MSB-first lets us extract any `k <= 31` contiguous bases in 2 shifts + 1 mask!
#[derive(Clone, Debug, Default)]
pub struct PackedDna {
    pub words: Vec<u64>,
    pub n_bases: u64,
}

impl PackedDna {
    pub fn with_capacity_bases(bases: usize) -> Self {
        let n_words = bases.div_ceil(32) + 2;
        Self {
            words: Vec::with_capacity(n_words),
            n_bases: 0,
        }
    }

    /// Append a slice of 2-bit bases (`0..4`). Returns the starting base offset.
    pub fn append_enc(&mut self, enc: &[u8]) -> u64 {
        let start = self.n_bases;
        let new_total = start + enc.len() as u64;
        let need_words = new_total.div_ceil(32) as usize + 1; // +1 sentinel word for branchless read
        if self.words.len() < need_words {
            self.words.resize(need_words, 0);
        }
        let mut idx = start;
        let mut i = 0usize;
        let n = enc.len();

        // Unaligned prefix until 32-base word boundary
        let prefix = ((32 - (idx & 31)) & 31) as usize;
        if prefix > 0 {
            let take = prefix.min(n);
            let w = (idx >> 5) as usize;
            let mut acc = self.words[w];
            let mut shift = 62 - ((idx & 31) << 1);
            for &b in &enc[..take] {
                acc |= ((b & 3) as u64) << shift;
                shift = shift.saturating_sub(2);
            }
            self.words[w] = acc;
            idx += take as u64;
            i += take;
        }

        // Full 32-base words: accumulate in register, single store per word
        let mut w = (idx >> 5) as usize;
        while i + 32 <= n {
            let chunk = &enc[i..i + 32];
            let mut word = 0u64;
            for &b in chunk {
                word = (word << 2) | ((b & 3) as u64);
            }
            self.words[w] = word;
            w += 1;
            i += 32;
        }

        // Trailing partial word
        if i < n {
            let rem = n - i;
            let mut word = 0u64;
            for &b in &enc[i..n] {
                word = (word << 2) | ((b & 3) as u64);
            }
            self.words[w] |= word << (64 - 2 * rem);
        }

        self.n_bases = new_total;
        start
    }

    /// Extract a forward k-mer (`k <= 31`) starting at base offset `pos` in O(1).
    /// Requires `words` to have at least 1 padding word at the end (guaranteed by `append_enc` / loader).
    #[inline(always)]
    pub fn get_kmer_fwd(&self, pos: u64, k: u32) -> u64 {
        let w = (pos >> 5) as usize;
        let bit_off = ((pos & 31) << 1) as u32;
        let bits = if bit_off == 0 {
            self.words[w]
        } else {
            (self.words[w] << bit_off) | (self.words[w + 1] >> (64 - bit_off))
        };
        bits >> (64 - 2 * k)
    }
}

//! Deterministic SplitMix64 PRNG keyed by `(seed, iter, tree)` so multi-threaded
//! execution produces bit-identical results to single-threaded execution.

#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn for_tree(seed: u64, iter: usize, tree: usize) -> Self {
        let mut s = seed;
        s = mix64(s ^ 0x9E37_79B9_7F4A_7C15);
        s = mix64(s ^ (iter as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        s = mix64(s ^ (tree as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        Self { state: s }
    }

    #[inline]
    pub fn for_bin(seed: u64, bin: usize) -> Self {
        let s = mix64(
            seed ^ 0xD1B5_4A32_D192_ED03
                ^ (bin as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    /// Unbiased uniform integer in `0..bound` (Lemire's method).
    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = (self.next_u64() as u128) * (b as u128);
            let lo = r as u64;
            if lo >= threshold {
                return (r >> 64) as usize;
            }
        }
    }

    /// Deterministic partial Fisher-Yates selection of `k` unique items from `slice`
    /// without allocating (modifies `slice` in place; selected items are `slice[..k]`).
    pub fn partial_shuffle<T>(&mut self, slice: &mut [T], k: usize) {
        let n = slice.len();
        let take = k.min(n);
        for i in 0..take {
            let j = i + self.next_usize(n - i);
            slice.swap(i, j);
        }
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

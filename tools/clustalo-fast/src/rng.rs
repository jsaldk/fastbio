//! Bit-exact replica of glibc `rand()` (TYPE_3 additive feedback generator, default seed 1).
//! Clustal Omega's bundled k-means++ draws from the process-global `rand()` stream.

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GlibcRand {
    r: [i32; 34],
    idx: usize,
}

impl GlibcRand {
    pub fn new(seed: u32) -> Self {
        let seed = if seed == 0 { 1 } else { seed };
        let mut init = [0i32; 344];
        init[0] = seed as i32;
        for i in 1..31 {
            let v = (16807i64 * init[i - 1] as i64) % 2147483647;
            init[i] = if v < 0 {
                (v + 2147483647) as i32
            } else {
                v as i32
            };
        }
        for i in 31..34 {
            init[i] = init[i - 31];
        }
        for i in 34..344 {
            init[i] = init[i - 31].wrapping_add(init[i - 3]);
        }
        let mut r = [0i32; 34];
        r.copy_from_slice(&init[310..344]);
        GlibcRand { r, idx: 0 }
    }

    /// Returns a value in [0, RAND_MAX] exactly as glibc's `rand()`.
    pub fn rand(&mut self) -> i32 {
        // ring buffer holding the last 34 states; r[idx] is the oldest (i-34)
        let i31 = (self.idx + 3) % 34; // i-31
        let i3 = (self.idx + 31) % 34; // i-3
        let v = self.r[i31].wrapping_add(self.r[i3]);
        self.r[self.idx] = v;
        self.idx = (self.idx + 1) % 34;
        ((v as u32) >> 1) as i32
    }

    /// Advance the stream by `n` draws.
    pub fn skip(&mut self, n: usize) {
        for _ in 0..n {
            self.rand();
        }
    }
}

pub const RAND_MAX: i32 = 2147483647;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_glibc_seed1() {
        let mut g = GlibcRand::new(1);
        // first values of glibc rand() with default seed
        assert_eq!(g.rand(), 1804289383);
        assert_eq!(g.rand(), 846930886);
        assert_eq!(g.rand(), 1681692777);
        assert_eq!(g.rand(), 1714636915);
    }
}

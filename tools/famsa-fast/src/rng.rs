/// Clean-room standard Mersenne Twister MT19937 (Matsumoto & Nishimura, 1998),
/// bit-for-bit identical to C++11 std::mt19937 with default seed 5489.
#[derive(Clone)]
pub struct Mt19937 {
    mt: [u32; 624],
    index: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            let prev = mt[i - 1];
            mt[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, index: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u32;
        y ^= (y << 15) & 0xefc60000u32;
        y ^= y >> 18;
        y
    }

    fn twist(&mut self) {
        const LOWER_MASK: u32 = 0x7fffffff;
        const UPPER_MASK: u32 = 0x80000000;
        const MATRIX_A: u32 = 0x9908b0df;
        for i in 0..624 {
            let x = (self.mt[i] & UPPER_MASK) | (self.mt[(i + 1) % 624] & LOWER_MASK);
            let mut x_a = x >> 1;
            if (x & 1) != 0 {
                x_a ^= MATRIX_A;
            }
            self.mt[i] = self.mt[(i + 397) % 624] ^ x_a;
        }
        self.index = 0;
    }

    /// Deterministic uniform integer in [low, high] inclusive (rejection sampling matching FAMSA2 det_uniform_int_distribution).
    pub fn uniform_inclusive(&mut self, low: usize, high: usize) -> usize {
        if low >= high {
            return low;
        }
        let range = (high - low) as u32;
        if range == u32::MAX {
            return low + self.next_u32() as usize;
        }
        let span = range + 1;
        let limit = u32::MAX - (u32::MAX % span);
        loop {
            let r = self.next_u32();
            if r < limit {
                return low + (r % span) as usize;
            }
        }
    }
}

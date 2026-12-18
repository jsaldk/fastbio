//! Exact `n % d` for a fixed 64-bit divisor without a hardware divide
//! (libdivide-style unsigned 64-bit magic numbers).

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FastMod {
    pub d: u64,
    pub magic: u64,
    pub shift: u32,
    /// 0 = power of two, 1 = mulhi + shift, 2 = mulhi + add + shift
    pub kind: u32,
}

const KIND_POW2: u32 = 0;
const KIND_MUL: u32 = 1;
const KIND_ADD: u32 = 2;

impl FastMod {
    pub fn new(d: u64) -> FastMod {
        assert!(d > 0, "divisor must be nonzero");
        let floor_log2 = 63 - d.leading_zeros();
        if d.is_power_of_two() {
            return FastMod { d, magic: 0, shift: floor_log2, kind: KIND_POW2 };
        }
        let num = 1u128 << (64 + floor_log2);
        let mut proposed = (num / d as u128) as u64;
        let rem = (num % d as u128) as u64;
        let e = d - rem;
        if e < (1u64 << floor_log2) {
            FastMod { d, magic: proposed.wrapping_add(1), shift: floor_log2, kind: KIND_MUL }
        } else {
            proposed = proposed.wrapping_add(proposed);
            let twice_rem = rem.wrapping_add(rem);
            if twice_rem >= d || twice_rem < rem {
                proposed = proposed.wrapping_add(1);
            }
            FastMod { d, magic: proposed.wrapping_add(1), shift: floor_log2, kind: KIND_ADD }
        }
    }

    #[inline(always)]
    pub fn div(&self, n: u64) -> u64 {
        match self.kind {
            KIND_POW2 => n >> self.shift,
            KIND_MUL => (((self.magic as u128 * n as u128) >> 64) as u64) >> self.shift,
            _ => {
                let q = ((self.magic as u128 * n as u128) >> 64) as u64;
                let t = ((n - q) >> 1) + q;
                t >> self.shift
            }
        }
    }

    #[inline(always)]
    pub fn rem(&self, n: u64) -> u64 {
        n - self.div(n) * self.d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_hardware_mod() {
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut divisors = vec![1u64, 2, 3, 5, 7, 10, 1 << 20, (1 << 20) + 1, 54314065, 2147483647, 2147483648,
            4294967295, 4294967296, 4294967297, 17_500_000_011, u64::MAX, u64::MAX - 1, (1u64 << 63) + 1];
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            divisors.push((x >> (x % 60)) | 1);
            divisors.push(x >> (x % 64));
        }
        divisors.retain(|&d| d > 0);
        for &d in &divisors {
            let fm = FastMod::new(d);
            for n in [0u64, 1, d - 1, d, d.wrapping_add(1), u64::MAX, u64::MAX - 1, x, x.rotate_left(17)] {
                assert_eq!(fm.rem(n), n % d, "n={} d={}", n, d);
            }
            for _ in 0..50 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                assert_eq!(fm.rem(x), x % d, "n={} d={}", x, d);
            }
        }
    }
}

//! Alignment result types and the EMBOSS gap-penalty conventions.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    /// a[i] aligned to b[j]
    Match = 0,
    /// gap in a ('.' in the first walk string), b[j] consumed (EMBOSS LEFT)
    GapA = 1,
    /// gap in b, a[i] consumed (EMBOSS DOWN)
    GapB = 2,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Aln {
    /// Score exactly as EMBOSS reports it (single precision).
    pub score: f32,
    /// 0-based start of the walk in a and b.
    pub start1: usize,
    pub start2: usize,
    pub ops: Vec<Op>,
}

impl Aln {
    /// Walk strings `m`/`n` (EMBOSS uses '.' for gaps).
    pub fn walk_strings(&self, a: &[u8], b: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let mut m = Vec::with_capacity(self.ops.len());
        let mut n = Vec::with_capacity(self.ops.len());
        let mut i = self.start1;
        let mut j = self.start2;
        for op in &self.ops {
            match op {
                Op::Match => {
                    m.push(a[i]);
                    n.push(b[j]);
                    i += 1;
                    j += 1;
                }
                Op::GapA => {
                    m.push(b'.');
                    n.push(b[j]);
                    j += 1;
                }
                Op::GapB => {
                    m.push(a[i]);
                    n.push(b'.');
                    i += 1;
                }
            }
        }
        (m, n)
    }
}

/// `ajRoundFloat(a, 8)`: keep 16 mantissa bits so gap penalties add up
/// without accumulating error.
pub fn aj_round_float(a: f32, nbits: u32) -> f32 {
    let mut bitsused = 24i32 - nbits as i32;
    if bitsused < 8 {
        bitsused = 8;
    }
    let (x, i) = frexp(a as f64);
    let y = ldexp(x, bitsused);
    let mut w = y.trunc();
    let z = y - w;
    if z > 0.5 {
        w += 1.0;
    }
    if z < -0.5 {
        w -= 1.0;
    }
    let b = ldexp(w, -bitsused);
    let c = ldexp(b, i);
    c as f32
}

fn frexp(v: f64) -> (f64, i32) {
    if v == 0.0 || !v.is_finite() {
        return (v, 0);
    }
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // subnormal
        let (m, e) = frexp(v * 2f64.powi(64));
        return (m, e - 64);
    }
    let e = exp - 1022;
    let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52));
    (m, e)
}

fn ldexp(x: f64, e: i32) -> f64 {
    x * 2f64.powi(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_float() {
        assert_eq!(aj_round_float(9.0, 8), 9.0);
        assert_eq!(aj_round_float(0.5, 8), 0.5);
        assert_eq!(aj_round_float(10.0, 8), 10.0);
        assert_eq!(aj_round_float(9.25, 8), 9.25);
        assert_eq!(aj_round_float(0.3, 8), (39322.0f64 / 65536.0 / 2.0) as f32);
    }
}

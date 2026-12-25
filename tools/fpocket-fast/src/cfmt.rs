//! Small C-compatibility helpers: NUL-terminated fixed strings, `atoi`/`atof`
//! semantics and glibc-compatible `printf` float formatting.

use std::fmt::Write;

/// Fixed-size NUL-terminated byte string (mirrors a C `char[N]`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Fix<const N: usize> {
    pub b: [u8; N],
}

impl<const N: usize> Default for Fix<N> {
    fn default() -> Self {
        Fix { b: [0u8; N] }
    }
}

impl<const N: usize> Fix<N> {
    pub fn from_bytes(s: &[u8]) -> Self {
        let mut f = Self::default();
        let n = s.len().min(N - 1);
        f.b[..n].copy_from_slice(&s[..n]);
        f
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.b.iter().position(|&c| c == 0).unwrap_or(N)
    }
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.b[..self.len()]
    }
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(self.as_bytes()).unwrap_or("?")
    }
    /// C `strncpy(dst, src, n)` into this buffer starting at 0.
    pub fn strncpy(&mut self, src: &[u8], n: usize) {
        let mut copying = true;
        for i in 0..n.min(N) {
            let c = if copying && i < src.len() { src[i] } else { 0 };
            if c == 0 {
                copying = false;
            }
            self.b[i] = c;
        }
    }
    /// fpocket `str_trim`: strip spaces (only ' ') at both ends, shifting in place.
    pub fn str_trim(&mut self) {
        let mut len = self.len();
        while len > 0 && self.b[len - 1] == b' ' {
            self.b[len - 1] = 0;
            len -= 1;
        }
        while len > 0 && self.b[0] == b' ' {
            for i in 0..len {
                self.b[i] = if i + 1 < N { self.b[i + 1] } else { 0 };
            }
            len -= 1;
        }
    }
    /// C `strncmp(self, other, n) == 0`.
    pub fn strncmp_eq(&self, other: &[u8], n: usize) -> bool {
        for i in 0..n {
            let a = if i < N { self.b[i] } else { 0 };
            let b = if i < other.len() { other[i] } else { 0 };
            if a != b {
                return false;
            }
            if a == 0 {
                return true;
            }
        }
        true
    }
}

impl<const N: usize> std::fmt::Debug for Fix<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

#[inline]
pub fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
}

/// C `atoi` on a NUL-terminated view.
pub fn atoi(s: &[u8]) -> i32 {
    let mut i = 0;
    while i < s.len() && c_isspace(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add((s[i] - b'0') as i64);
        i += 1;
    }
    let v = if neg { -v } else { v };
    v as i32
}

/// C `atof` (strtod subset: decimal floats with optional exponent, inf/nan).
/// Zero-allocation fast path for standard fixed-point decimals up to 15 digits
/// (single IEEE-754 division by an exact power of 10 matches strtod rounding).
pub fn atof(s: &[u8]) -> f64 {
    let mut i = 0;
    while i < s.len() && c_isspace(s[i]) {
        i += 1;
    }
    let start = i;
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    if i >= s.len() {
        return 0.0;
    }
    let c0 = s[i];
    if !c0.is_ascii_digit() && c0 != b'.' {
        let rest = &s[i..];
        let mut lb = [0u8; 3];
        if rest.len() >= 3 {
            lb[0] = rest[0].to_ascii_lowercase();
            lb[1] = rest[1].to_ascii_lowercase();
            lb[2] = rest[2].to_ascii_lowercase();
            if &lb == b"inf" {
                return if neg { f64::NEG_INFINITY } else { f64::INFINITY };
            }
            if &lb == b"nan" {
                return if neg { -f64::NAN } else { f64::NAN };
            }
        }
        return 0.0;
    }
    let mut mant: u64 = 0;
    let mut digits = 0usize;
    let mut frac = 0usize;
    let mut overflow = false;
    while i < s.len() && s[i].is_ascii_digit() {
        let d = (s[i] - b'0') as u64;
        if mant < 1_000_000_000_000_000 {
            mant = mant * 10 + d;
            if digits > 0 || d != 0 {
                digits += 1;
            }
        } else {
            overflow = true;
        }
        i += 1;
    }
    let has_int = i > start + (if s[start] == b'+' || s[start] == b'-' { 1 } else { 0 });
    if i < s.len() && s[i] == b'.' {
        i += 1;
        let fstart = i;
        while i < s.len() && s[i].is_ascii_digit() {
            let d = (s[i] - b'0') as u64;
            if mant < 1_000_000_000_000_000 {
                mant = mant * 10 + d;
                if digits > 0 || d != 0 {
                    digits += 1;
                }
                frac += 1;
            } else {
                overflow = true;
            }
            i += 1;
        }
        if !has_int && i == fstart {
            return 0.0;
        }
    }
    let mant_end = i;
    let mut has_exp = false;
    if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < s.len() && (s[j] == b'+' || s[j] == b'-') {
            j += 1;
        }
        let ds = j;
        while j < s.len() && s[j].is_ascii_digit() {
            j += 1;
        }
        if j > ds {
            i = j;
            has_exp = true;
        }
    }
    if !overflow && !has_exp && digits <= 15 && frac <= 22 {
        static POW10: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
            1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
        ];
        let v = if frac == 0 {
            mant as f64
        } else {
            (mant as f64) / POW10[frac]
        };
        return if neg { -v } else { v };
    }
    let end = if i > mant_end { i } else { mant_end };
    let txt = std::str::from_utf8(&s[start..end]).unwrap_or("0");
    let txt = txt.strip_suffix('.').unwrap_or(txt);
    let txt = txt.strip_prefix('+').unwrap_or(txt);
    if let Some(stripped) = txt.strip_prefix('-') {
        if stripped.starts_with('.') {
            return -format!("0{}", stripped).parse::<f64>().unwrap_or(0.0);
        }
    }
    if txt.starts_with('.') {
        return format!("0{}", txt).parse::<f64>().unwrap_or(0.0);
    }
    txt.parse::<f64>().unwrap_or(0.0)
}

/// glibc `%.{prec}f` (with optional width, right aligned).
pub fn fmt_f(out: &mut String, x: f64, width: usize, prec: usize) {
    if x.is_nan() {
        let s = if x.is_sign_negative() { "-nan" } else { "nan" };
        let _ = write!(out, "{:>w$}", s, w = width);
        return;
    }
    if x.is_infinite() {
        let s = if x < 0.0 { "-inf" } else { "inf" };
        let _ = write!(out, "{:>w$}", s, w = width);
        return;
    }
    // Rust formats with exact round-half-to-even like glibc; "-0.000" is kept.
    let _ = write!(out, "{:>w$.p$}", x, w = width, p = prec);
}

pub fn ff(x: f64, prec: usize) -> String {
    let mut s = String::new();
    fmt_f(&mut s, x, 0, prec);
    s
}

/// Round a double to `sig` significant digits and parse back as f32 (emulates
/// printing with `%.{sig}g` and reading with `%f`).
pub fn via_sig_digits_f32(x: f64, sig: usize) -> f32 {
    if !x.is_finite() {
        return x as f32;
    }
    let s = format!("{:.*e}", sig - 1, x);
    s.parse::<f32>().unwrap_or(x as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn printf_compat() {
        assert_eq!(ff(0.0625, 3), "0.062");
        assert_eq!(ff(0.1875, 3), "0.188");
        assert_eq!(ff(-0.0001, 3), "-0.000");
        assert_eq!(ff(2.5, 0), "2");
        assert_eq!(ff(3.5, 0), "4");
        let mut s = String::new();
        fmt_f(&mut s, 1.5, 8, 3);
        assert_eq!(s, "   1.500");
    }
    #[test]
    fn atof_atoi() {
        assert_eq!(atof(b"  12.345"), 12.345);
        assert_eq!(atof(b" -0.5"), -0.5);
        assert_eq!(atof(b"-.5"), -0.5);
        assert_eq!(atof(b"   "), 0.0);
        assert_eq!(atof(b"1e3x"), 1000.0);
        assert_eq!(atoi(b"  -12AB"), -12);
        assert_eq!(atoi(b"*****"), 0);
    }
    #[test]
    fn trim() {
        let mut f: Fix<5> = Fix::default();
        f.strncpy(b"  A ", 4);
        f.str_trim();
        assert_eq!(f.as_bytes(), b"A");
        assert_eq!(f.b, [b'A', 0, 0, 0, 0]);
    }
}

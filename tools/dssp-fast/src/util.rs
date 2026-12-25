//! Small helpers that reproduce the exact semantics of the C++/Boost
//! primitives DSSP 2.0.4 relies on (trim, lexical_cast, its own float
//! parser, std::string::substr bounds checks) plus direct libm bindings so
//! every transcendental comes from the same system libm as upstream.

use std::fmt;

extern "C" {
    fn asin(x: f64) -> f64;
    fn sin(x: f64) -> f64;
    fn cos(x: f64) -> f64;
    fn atan(x: f64) -> f64;
    fn atan2(y: f64, x: f64) -> f64;
    fn fmod(x: f64, y: f64) -> f64;
    fn floor(x: f64) -> f64;
}

pub mod m {
    #[inline]
    pub fn asin(x: f64) -> f64 {
        unsafe { super::asin(x) }
    }
    #[inline]
    pub fn sin(x: f64) -> f64 {
        unsafe { super::sin(x) }
    }
    #[inline]
    pub fn cos(x: f64) -> f64 {
        unsafe { super::cos(x) }
    }
    #[inline]
    pub fn atan(x: f64) -> f64 {
        unsafe { super::atan(x) }
    }
    #[inline]
    pub fn atan2(y: f64, x: f64) -> f64 {
        unsafe { super::atan2(y, x) }
    }
    #[inline]
    pub fn fmod(x: f64, y: f64) -> f64 {
        unsafe { super::fmod(x, y) }
    }
    #[inline]
    pub fn floor(x: f64) -> f64 {
        unsafe { super::floor(x) }
    }
}

/// kPI = 4 * atan(1.0), exactly as upstream computes it.
pub fn k_pi() -> f64 {
    4.0 * m::atan(1.0)
}

#[derive(Debug, Clone)]
pub struct DsspError(pub String);

impl fmt::Display for DsspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DsspError {}

pub type Result<T> = std::result::Result<T, DsspError>;

pub fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(DsspError(msg.into()))
}

/// std::isspace in the "C" locale.
#[inline]
pub fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// boost::algorithm::trim
pub fn trim(s: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut b = s.len();
    while a < b && is_space(s[a]) {
        a += 1;
    }
    while b > a && is_space(s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

/// std::string::substr(pos, n): throws std::out_of_range when pos > size().
#[inline]
pub fn substr(s: &[u8], pos: usize, n: usize) -> Result<&[u8]> {
    if pos > s.len() {
        return err("basic_string::substr: __pos > this->size()");
    }
    let end = pos.saturating_add(n).min(s.len());
    Ok(&s[pos..end])
}

/// line[i] on a std::string; positions at or past the end read as NUL.
#[inline]
pub fn at(s: &[u8], i: usize) -> u8 {
    if i < s.len() {
        s[i]
    } else {
        0
    }
}

fn lex_digits(s: &[u8]) -> Option<(bool, u64)> {
    let (neg, body) = match s.first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() {
        return None;
    }
    let mut v: u64 = 0;
    for &c in body {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((c - b'0') as u64)?;
        if v > u32::MAX as u64 * 2 {
            return None;
        }
    }
    Some((neg, v))
}

const BAD_CAST: &str = "bad lexical cast: source type value could not be interpreted as target";

/// boost::lexical_cast<uint32>(s)
pub fn lex_u32(s: &[u8]) -> Result<u32> {
    match lex_digits(s) {
        Some((neg, v)) if v <= u32::MAX as u64 => Ok(if neg { (v as u32).wrapping_neg() } else { v as u32 }),
        _ => err(BAD_CAST),
    }
}

/// boost::lexical_cast<uint16>(s)
pub fn lex_u16(s: &[u8]) -> Result<u16> {
    match lex_digits(s) {
        Some((neg, v)) if v <= u16::MAX as u64 => Ok(if neg { (v as u16).wrapping_neg() } else { v as u16 }),
        _ => err(BAD_CAST),
    }
}

/// boost::lexical_cast<int16>(s)
pub fn lex_i16(s: &[u8]) -> Result<i16> {
    match lex_digits(s) {
        Some((false, v)) if v <= i16::MAX as u64 => Ok(v as i16),
        Some((true, v)) if v <= 32768 => Ok((-(v as i64)) as i16),
        _ => err(BAD_CAST),
    }
}

/// FRAC[k][d] = d / div_k with div_k = 10 multiplied up k-1 times by 10, the
/// exact divisor sequence of `ParseFloat` (IEEE division is deterministic,
/// so the table returns the very quotients the loop would compute).
const FRAC_N: usize = 32;
static FRAC: [[f64; 10]; FRAC_N] = {
    let mut t = [[0.0f64; 10]; FRAC_N];
    let mut div = 10.0f64;
    let mut k = 0;
    while k < FRAC_N {
        let mut d = 0;
        while d < 10 {
            t[k][d] = d as f64 / div;
            d += 1;
        }
        div *= 10.0;
        k += 1;
    }
    t
};

/// DSSP 2.0.4's own `ParseFloat` (digit accumulation, NOT strtod): the
/// resulting doubles differ from correctly rounded parsing, so it must be
/// reproduced operation for operation.
#[inline]
pub fn parse_float(s: &[u8]) -> Result<f64> {
    // Fast path for the usual "[spaces][-]digits.digits" field; it performs
    // the same floating point operations in the same order as the state
    // machine below, which handles everything else.
    let n = s.len();
    let mut i = 0;
    while i < n && s[i] == b' ' {
        i += 1;
    }
    let neg = i < n && s[i] == b'-';
    if neg {
        i += 1;
    }
    let st = i;
    let mut r = 0.0f64;
    while i < n && s[i].is_ascii_digit() {
        r = 10.0 * r + (s[i] - b'0') as f64;
        i += 1;
    }
    if i > st && i < n && s[i] == b'.' {
        i += 1;
        let mut k = 0;
        while i < n && k < FRAC_N && s[i].is_ascii_digit() {
            r += FRAC[k][(s[i] - b'0') as usize];
            k += 1;
            i += 1;
        }
        if i == n {
            return Ok(if neg { -r } else { r });
        }
    }
    parse_float_slow(s)
}

fn parse_float_slow(s: &[u8]) -> Result<f64> {
    let mut result = 0.0f64;
    let mut negate = false;
    let mut div = 10.0f64;
    let mut k = 0usize;
    #[derive(PartialEq)]
    enum St {
        Start,
        Sign,
        First,
        Second,
    }
    let mut st = St::Start;
    for &ch in s {
        match st {
            St::Start => {
                if is_space(ch) {
                    continue;
                }
                if ch == b'-' {
                    negate = true;
                    st = St::Sign;
                } else if ch == b'+' {
                    st = St::Sign;
                } else if ch == b'.' {
                    st = St::Second;
                } else if ch.is_ascii_digit() {
                    result = (ch - b'0') as f64;
                    st = St::First;
                } else {
                    return bad_float(s);
                }
            }
            St::Sign => {
                if ch == b'.' {
                    st = St::Second;
                } else if ch.is_ascii_digit() {
                    st = St::First;
                    result = (ch - b'0') as f64;
                } else {
                    return bad_float(s);
                }
            }
            St::First => {
                if ch == b'.' {
                    st = St::Second;
                } else if ch.is_ascii_digit() {
                    result = 10.0 * result + (ch - b'0') as f64;
                } else {
                    return bad_float(s);
                }
            }
            St::Second => {
                if ch.is_ascii_digit() {
                    let d = (ch - b'0') as usize;
                    result += if k < FRAC_N { FRAC[k][d] } else { d as f64 / div };
                    div *= 10.0;
                    k += 1;
                } else {
                    return bad_float(s);
                }
            }
        }
    }
    if negate {
        result = -result;
    }
    Ok(result)
}

fn bad_float(s: &[u8]) -> Result<f64> {
    err(format!("invalid formatted floating point number '{}'", String::from_utf8_lossy(s)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frac_table_matches_division() {
        let mut div = 10.0f64;
        for (k, row) in FRAC.iter().enumerate() {
            for (d, &val) in row.iter().enumerate() {
                let q = d as f64 / div;
                assert_eq!(val.to_bits(), q.to_bits());
            }
            div *= 10.0;
            let _ = k;
        }
        assert_eq!(parse_float(b" -12.3456789012345678901234567890123456789").unwrap().to_bits(), {
            let mut r = 12.0f64;
            let mut div = 10.0f64;
            for ch in b"3456789012345678901234567890123456789" {
                r += (ch - b'0') as f64 / div;
                div *= 10.0;
            }
            (-r).to_bits()
        });
    }

    #[test]
    fn lexical_casts() {
        assert_eq!(lex_u32(b"12").unwrap(), 12);
        assert_eq!(lex_u32(b"+7").unwrap(), 7);
        assert!(lex_u32(b"").is_err());
        assert!(lex_u32(b"A0000").is_err());
        assert!(lex_u32(b"4294967296").is_err());
        assert_eq!(lex_i16(b"-32768").unwrap(), -32768);
        assert!(lex_i16(b"32768").is_err());
        assert_eq!(lex_u16(b"-5").unwrap(), 65531);
    }

    #[test]
    fn float_parser_matches_upstream_accumulation() {
        let v = parse_float(b"  12.345").unwrap();
        let want = ((12.0f64 + 3.0 / 10.0) + 4.0 / 100.0) + 5.0 / 1000.0;
        assert_eq!(v.to_bits(), want.to_bits());
        assert_eq!(parse_float(b"").unwrap(), 0.0);
        assert!(parse_float(b"1.0 ").is_err());
        assert!(parse_float(b"1e5").is_err());
        assert_eq!(parse_float(b"-0.000").unwrap().to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn float_fast_path_equals_state_machine() {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let alphabet = b" -+.0123456789\tx";
        let mut buf = Vec::new();
        for i in 0..3_000_000u32 {
            buf.clear();
            if i % 2 == 0 {
                // random characters
                let len = (next() % 12) as usize;
                for _ in 0..len {
                    buf.push(alphabet[(next() % alphabet.len() as u64) as usize]);
                }
            } else {
                // realistic "%8.3f"-like fields
                let v = ((next() % 2_000_000) as f64 - 1_000_000.0) / 1000.0;
                let p = (next() % 5) as usize;
                buf.extend_from_slice(format!("{:>8.p$}", v, p = p).as_bytes());
            }
            let a = parse_float(&buf).map(f64::to_bits).map_err(|e| e.0);
            let b = parse_float_slow(&buf).map(f64::to_bits).map_err(|e| e.0);
            assert_eq!(a, b, "{:?}", String::from_utf8_lossy(&buf));
        }
    }

    #[test]
    fn trim_and_substr() {
        assert_eq!(trim(b" \tab \r"), b"ab");
        assert_eq!(substr(b"abc", 3, 2).unwrap(), b"");
        assert!(substr(b"abc", 4, 2).is_err());
        // std::string::npos (usize::MAX) must not overflow/wrap pos + n
        assert_eq!(substr(b"COMPND    MOL_ID: 1;", 10, usize::MAX).unwrap(), b"MOL_ID: 1;");
        assert_eq!(substr(b"AUTHOR    A.B.TEST", 10, usize::MAX).unwrap(), b"A.B.TEST");
        assert_eq!(substr(b"SOURCE    MOL_ID: 1;", 10, usize::MAX).unwrap(), b"MOL_ID: 1;");
        assert_eq!(substr(b"0123456789", 10, usize::MAX).unwrap(), b"");
        assert!(substr(b"SHORT", 10, usize::MAX).is_err());
        assert_eq!(at(b"abc", 5), 0);
    }
}

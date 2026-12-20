//! Fortran edit descriptors as produced by the reference runtime
//! (libgfortran of GCC 4.4): Fw.d rounds the exact decimal expansion of the
//! binary value half-up; overflow fills the field with '*'.

/// Fw.d
pub fn f(v: f64, w: usize, d: usize) -> String {
    if v.is_nan() {
        return pad("NaN", w);
    }
    if v.is_infinite() {
        let s = if v < 0.0 { "-Inf" } else { "Inf" };
        return pad(s, w);
    }
    let neg = v.is_sign_negative();
    let exact = format!("{:.80}", v.abs());
    let (ip, fp) = exact.split_once('.').unwrap();
    let mut digits: Vec<u8> = ip.bytes().chain(fp.bytes().take(d)).map(|c| c - b'0').collect();
    let round_up = fp.as_bytes().get(d).map(|&c| c >= b'5').unwrap_or(false);
    if round_up {
        let mut k = digits.len();
        loop {
            if k == 0 {
                digits.insert(0, 1);
                break;
            }
            k -= 1;
            if digits[k] == 9 {
                digits[k] = 0;
            } else {
                digits[k] += 1;
                break;
            }
        }
    }
    let nint = digits.len() - d;
    let mut int_part: String = digits[..nint].iter().map(|&c| (c + b'0') as char).collect();
    let frac: String = digits[nint..].iter().map(|&c| (c + b'0') as char).collect();
    let int_trim = int_part.trim_start_matches('0');
    int_part = if int_trim.is_empty() { "0".to_string() } else { int_trim.to_string() };
    let mut body = if d > 0 { format!("{}.{}", int_part, frac) } else { format!("{}.", int_part) };
    if neg {
        body.insert(0, '-');
    }
    if body.len() > w {
        // drop an optional leading zero before giving up
        let alt = if neg { body.replacen("-0.", "-.", 1) } else if body.starts_with("0.") { body[1..].to_string() } else { body.clone() };
        if alt.len() <= w {
            return pad(&alt, w);
        }
        return "*".repeat(w);
    }
    pad(&body, w)
}

/// Iw
pub fn i(v: i64, w: usize) -> String {
    let s = v.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        pad(&s, w)
    }
}

/// Aw for a character variable: truncate or blank-pad on the right.
pub fn a(s: &str, w: usize) -> String {
    let b = s.as_bytes();
    if b.len() >= w {
        String::from_utf8_lossy(&b[..w]).into_owned()
    } else {
        let mut o = s.to_string();
        o.push_str(&" ".repeat(w - b.len()));
        o
    }
}

fn pad(s: &str, w: usize) -> String {
    if s.len() >= w {
        s.to_string()
    } else {
        format!("{}{}", " ".repeat(w - s.len()), s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rounding_half_up() {
        assert_eq!(f(4.25, 4, 1), " 4.3");
        assert_eq!(f(4.35f32 as f64, 4, 1), " 4.3");
        assert_eq!(f(0.125, 4, 1), " 0.1");
        assert_eq!(f(0.37489, 7, 5), "0.37489");
        assert_eq!(f(1.0, 7, 5), "1.00000");
        assert_eq!(f(-0.0796886051, 15, 10), "  -0.0796886051");
        assert_eq!(f(123456.0, 6, 2), "******");
        assert_eq!(i(65, 4), "  65");
        assert_eq!(i(12345, 4), "****");
        assert_eq!(a("ab", 4), "ab  ");
    }
}

use std::fmt::Write as _;

#[inline]
pub fn push_usize(out: &mut Vec<u8>, v: usize) {
    let mut buf = itoa::Buffer::new();
    out.extend_from_slice(buf.format(v).as_bytes());
}

#[inline]
pub fn push_u32(out: &mut Vec<u8>, v: u32) {
    let mut buf = itoa::Buffer::new();
    out.extend_from_slice(buf.format(v).as_bytes());
}

/// Formats an `f64` identically to C `printf("%g", val)` (6 significant digits,
/// round-half-to-even, trailing zeros stripped, scientific notation when exp < -4 or exp >= 6).
#[inline]
pub fn push_c_g(out: &mut Vec<u8>, val: f64) {
    if !val.is_finite() {
        if val.is_nan() {
            out.extend_from_slice(b"nan");
        } else if val.is_sign_negative() {
            out.extend_from_slice(b"-inf");
        } else {
            out.extend_from_slice(b"inf");
        }
        return;
    }
    if val == 0.0 {
        if val.is_sign_negative() {
            out.extend_from_slice(b"-0");
        } else {
            out.push(b'0');
        }
        return;
    }

    let neg = val.is_sign_negative();
    let abs = val.abs();

    // Fast path using ryu: extracts shortest decimal digits in ~15ns without heap allocation.
    let mut rbuf = ryu::Buffer::new();
    let s = rbuf.format_finite(abs).as_bytes();

    // Parse ryu output into (digits, exp10) where abs == 0.<digits> * 10^(exp10+1), i.e., d0.d1... * 10^exp10
    let mut digits = [0u8; 24];
    let mut ndigits = 0usize;
    let mut exp10: i32 = 0;
    let mut seen_dot = false;
    let mut seen_nonzero = false;
    let mut frac_zeros = 0i32;
    let mut int_digits = 0i32;
    let mut i = 0;

    while i < s.len() {
        let b = s[i];
        if b == b'e' || b == b'E' {
            i += 1;
            let mut esign = 1i32;
            if i < s.len() && s[i] == b'-' {
                esign = -1;
                i += 1;
            } else if i < s.len() && s[i] == b'+' {
                i += 1;
            }
            let mut e = 0i32;
            while i < s.len() {
                e = e * 10 + (s[i] - b'0') as i32;
                i += 1;
            }
            exp10 = esign * e;
            break;
        } else if b == b'.' {
            seen_dot = true;
        } else {
            let d = b - b'0';
            if !seen_nonzero {
                if d != 0 {
                    seen_nonzero = true;
                    digits[ndigits] = d;
                    ndigits += 1;
                    if !seen_dot {
                        int_digits += 1;
                    }
                } else if seen_dot {
                    frac_zeros += 1;
                }
            } else {
                if ndigits < digits.len() {
                    digits[ndigits] = d;
                    ndigits += 1;
                }
                if !seen_dot {
                    int_digits += 1;
                }
            }
        }
        i += 1;
    }

    if !s.contains(&b'e') && !s.contains(&b'E') {
        if int_digits > 0 {
            exp10 = int_digits - 1;
        } else {
            exp10 = -(frac_zeros + 1);
        }
    }

    // If >6 digits and the 7th digit is 5, fall back to Rust's exact {:.5e}
    // (which uses exact IEEE-754 round-half-to-even with zero double-rounding).
    if ndigits > 6 && digits[6] == 5 {
        push_c_g_exact(out, val);
        return;
    }

    let mut sig = [0u8; 6];
    let copy_n = ndigits.min(6);
    sig[..copy_n].copy_from_slice(&digits[..copy_n]);
    let mut len = copy_n;

    if ndigits > 6 && digits[6] > 5 {
        len = 6;
        let mut carry = 1u8;
        for k in (0..6).rev() {
            let sum = sig[k] + carry;
            if sum == 10 {
                sig[k] = 0;
                carry = 1;
            } else {
                sig[k] = sum;
                carry = 0;
                break;
            }
        }
        if carry == 1 {
            sig[0] = 1;
            len = 1;
            exp10 += 1;
        }
    }

    // Strip trailing zeros
    while len > 1 && sig[len - 1] == 0 {
        len -= 1;
    }

    if neg {
        out.push(b'-');
    }
    emit_sig_exp(out, &sig[..len], exp10);
}

fn push_c_g_exact(out: &mut Vec<u8>, val: f64) {
    let neg = val.is_sign_negative();
    let abs = val.abs();
    let mut tmp = String::with_capacity(24);
    let _ = write!(&mut tmp, "{:.5e}", abs);
    let bytes = tmp.as_bytes();
    let epos = bytes.iter().position(|&b| b == b'e').unwrap();
    let mut sig = [0u8; 6];
    let mut len = 0usize;
    for &b in &bytes[..epos] {
        if b != b'.' {
            sig[len] = b - b'0';
            len += 1;
        }
    }
    while len > 1 && sig[len - 1] == 0 {
        len -= 1;
    }
    let exp10: i32 = std::str::from_utf8(&bytes[epos + 1..]).unwrap().parse().unwrap();
    if neg {
        out.push(b'-');
    }
    emit_sig_exp(out, &sig[..len], exp10);
}

#[inline]
fn emit_sig_exp(out: &mut Vec<u8>, sig: &[u8], exp10: i32) {
    if exp10 < -4 || exp10 >= 6 {
        out.push(sig[0] + b'0');
        if sig.len() > 1 {
            out.push(b'.');
            for &d in &sig[1..] {
                out.push(d + b'0');
            }
        }
        out.push(b'e');
        if exp10 < 0 {
            out.push(b'-');
        } else {
            out.push(b'+');
        }
        let ae = exp10.unsigned_abs();
        if ae < 10 {
            out.push(b'0');
            out.push((ae as u8) + b'0');
        } else if ae < 100 {
            out.push((ae / 10) as u8 + b'0');
            out.push((ae % 10) as u8 + b'0');
        } else {
            push_u32(out, ae);
        }
    } else if exp10 < 0 {
        out.extend_from_slice(b"0.");
        for _ in 0..((-exp10) - 1) {
            out.push(b'0');
        }
        for &d in sig {
            out.push(d + b'0');
        }
    } else {
        let int_len = (exp10 + 1) as usize;
        if int_len >= sig.len() {
            for &d in sig {
                out.push(d + b'0');
            }
            for _ in 0..(int_len - sig.len()) {
                out.push(b'0');
            }
        } else {
            for &d in &sig[..int_len] {
                out.push(d + b'0');
            }
            out.push(b'.');
            for &d in &sig[int_len..] {
                out.push(d + b'0');
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(v: f64) -> String {
        let mut b = Vec::new();
        push_c_g(&mut b, v);
        String::from_utf8(b).unwrap()
    }

    #[test]
    fn test_c_g_basics() {
        assert_eq!(fmt(0.0), "0");
        assert_eq!(fmt(0.5), "0.5");
        assert_eq!(fmt(0.48), "0.48");
        assert_eq!(fmt(0.123467), "0.123467");
        assert_eq!(fmt(0.123456789), "0.123457");
        assert_eq!(fmt(3.123467), "3.12347");
        assert_eq!(fmt(-0.49999), "-0.49999");
        assert_eq!(fmt(1e-4), "0.0001");
        assert_eq!(fmt(1e-5), "1e-05");
        assert_eq!(fmt(1e-6), "1e-06");
        assert_eq!(fmt(1e5), "100000");
        assert_eq!(fmt(1e6), "1e+06");
        assert_eq!(fmt(999999.0), "999999");
        assert_eq!(fmt(999999.9), "1e+06");
        assert_eq!(fmt(0.00009999999), "0.0001");
    }
}

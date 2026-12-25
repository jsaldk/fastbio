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

// Pairs of ASCII digits for two-digits-at-a-time integer formatting.
static DIGIT_PAIRS: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

const POW10: [f64; 10] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
];

/// Fast exact 6-significant-digit `%g` path for `1e-4 <= abs < 1e6` when `abs * 10^shift`
/// is strictly away from any halfway tie boundary (`0.5 ± 1e-6`).
/// Returns `true` if formatted directly, `false` to fall back to `ryu`/exact path.
#[inline(always)]
fn try_push_c_g_fast(out: &mut Vec<u8>, neg: bool, abs: f64) -> bool {
    if !(1.0e-4..1.0e6).contains(&abs) {
        return false;
    }

    // Determine base-10 exponent `exp10` such that `1.0 <= abs / 10^exp10 < 10.0`.
    let exp10: i32 = if abs >= 1.0 {
        if abs >= 1.0e3 {
            if abs >= 1.0e5 {
                5
            } else if abs >= 1.0e4 {
                4
            } else {
                3
            }
        } else if abs >= 1.0e2 {
            2
        } else if abs >= 1.0e1 {
            1
        } else {
            0
        }
    } else if abs >= 1.0e-2 {
        if abs >= 1.0e-1 { -1 } else { -2 }
    } else if abs >= 1.0e-3 {
        -3
    } else {
        -4
    };

    let shift = (5 - exp10) as usize;
    let scaled = abs * POW10[shift];
    let fl = scaled.floor();
    let frac = scaled - fl;

    // Require wide safety margin away from 0.5 tie boundary so f64 scaling error
    // cannot ever flip the rounded digit.
    if (frac - 0.5).abs() < 1.0e-5 {
        return false;
    }

    let rounded = if frac > 0.5 { fl as u32 + 1 } else { fl as u32 };
    if !(100_000..1_000_000).contains(&rounded) {
        return false;
    }

    // Extract the 6 digits of `rounded` two at a time.
    let hi = rounded / 10_000;
    let rem = rounded % 10_000;
    let mid = rem / 100;
    let lo = rem % 100;

    let sig = [
        DIGIT_PAIRS[(hi * 2) as usize],
        DIGIT_PAIRS[(hi * 2 + 1) as usize],
        DIGIT_PAIRS[(mid * 2) as usize],
        DIGIT_PAIRS[(mid * 2 + 1) as usize],
        DIGIT_PAIRS[(lo * 2) as usize],
        DIGIT_PAIRS[(lo * 2 + 1) as usize],
    ];
    let mut len = 6usize;
    while len > 1 && sig[len - 1] == b'0' {
        len -= 1;
    }

    let mut buf = [0u8; 16];
    let mut p = 0usize;
    if neg {
        buf[p] = b'-';
        p += 1;
    }
    if exp10 < 0 {
        buf[p] = b'0';
        buf[p + 1] = b'.';
        p += 2;
        let z = ((-exp10) - 1) as usize;
        for _ in 0..z {
            buf[p] = b'0';
            p += 1;
        }
        buf[p..p + len].copy_from_slice(&sig[..len]);
        p += len;
    } else {
        let int_len = (exp10 + 1) as usize;
        if int_len >= len {
            buf[p..p + len].copy_from_slice(&sig[..len]);
            p += len;
            for _ in 0..(int_len - len) {
                buf[p] = b'0';
                p += 1;
            }
        } else {
            buf[p..p + int_len].copy_from_slice(&sig[..int_len]);
            p += int_len;
            buf[p] = b'.';
            p += 1;
            let frac_len = len - int_len;
            buf[p..p + frac_len].copy_from_slice(&sig[int_len..len]);
            p += frac_len;
        }
    }
    out.extend_from_slice(&buf[..p]);
    true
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

    if try_push_c_g_fast(out, neg, abs) {
        return;
    }

    push_c_g_slow(out, val, neg, abs);
}

#[cold]
#[inline(never)]
fn push_c_g_slow(out: &mut Vec<u8>, val: f64, neg: bool, abs: f64) {
    let mut rbuf = ryu::Buffer::new();
    let s = rbuf.format_finite(abs).as_bytes();

    let mut digits = [0u8; 24];
    let mut ndigits = 0usize;
    let mut exp10: i32 = 0;
    let mut seen_dot = false;
    let mut seen_nonzero = false;
    let mut seen_exp = false;
    let mut frac_zeros = 0i32;
    let mut int_digits = 0i32;
    let mut i = 0;

    while i < s.len() {
        let b = s[i];
        if b == b'e' || b == b'E' {
            seen_exp = true;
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

    if !seen_exp {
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
    if !(-4..6).contains(&exp10) {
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

    fn fmt_slow(v: f64) -> String {
        let mut b = Vec::new();
        if !v.is_finite() || v == 0.0 {
            push_c_g(&mut b, v);
        } else {
            push_c_g_slow(&mut b, v, v.is_sign_negative(), v.abs());
        }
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

    #[test]
    fn test_c_g_fast_matches_slow() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for exp in [-4i32, -3, -2, -1, 0, 1, 2, 3, 4, 5] {
            let scale = 10f64.powi(exp);
            for _ in 0..5000 {
                let u = (next() >> 11) as f64 / ((1u64 << 53) as f64);
                let v = (1.0 + u * 9.0) * scale;
                assert_eq!(fmt(v), fmt_slow(v), "mismatch for {v:e}");
                assert_eq!(fmt(-v), fmt_slow(-v), "mismatch for {}", -v);
            }
        }
        // Boundary / tie cases
        for v in [
            0.0001, 0.0000999999, 0.0009999995, 0.9999995, 1.0, 1.234565,
            9.999995, 10.0, 99999.5, 99999.95, 999999.5, 100000.0, 123456.5,
        ] {
            assert_eq!(fmt(v), fmt_slow(v), "tie mismatch for {v:e}");
        }
    }
}

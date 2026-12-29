//! C library formatting helpers so float rounding and dates match EMBOSS
//! (which delegates `%f` to the C library) bit for bit.

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_long};

extern "C" {
    fn snprintf(buf: *mut c_char, n: usize, fmt: *const c_char, ...) -> c_int;
    fn time(t: *mut c_long) -> c_long;
    fn localtime_r(t: *const c_long, tm: *mut Tm) -> *mut Tm;
    fn strftime(s: *mut c_char, max: usize, fmt: *const c_char, tm: *const Tm) -> usize;
}

#[repr(C)]
struct Tm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: *const c_char,
}

#[inline]
fn push_uint(out: &mut Vec<u8>, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut k = 20usize;
    if n == 0 {
        out.push(b'0');
        return;
    }
    while n > 0 {
        k -= 1;
        tmp[k] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    out.extend_from_slice(&tmp[k..]);
}

#[inline]
fn push_snprintf_f64(out: &mut Vec<u8>, cfmt: &[u8], v: f64) {
    let mut buf = [0u8; 512];
    let n = unsafe { snprintf(buf.as_mut_ptr() as *mut c_char, buf.len(), cfmt.as_ptr() as *const c_char, v) };
    let n = (n.max(0) as usize).min(buf.len() - 1);
    out.extend_from_slice(&buf[..n]);
}

/// Zero-alloc exact `%4.1f` matching glibc `snprintf` (IEEE-754 round-half-to-even).
/// Valid for all `f32`-sourced doubles: 24-bit significand * 10 (3 bits) = 27 <= 53 bits exact.
#[inline]
pub fn push_fmt_4_1(out: &mut Vec<u8>, v: f64) {
    if !(0.0..=9999.0).contains(&v) || (v == 0.0 && v.is_sign_negative()) {
        push_snprintf_f64(out, b"%4.1f\0", v);
        return;
    }
    let scaled = (v * 10.0).round_ties_even() as u64;
    let whole = scaled / 10;
    let frac = (scaled % 10) as u8;
    let mut tmp = [0u8; 4];
    if whole < 10 {
        tmp[0] = b' ';
        tmp[1] = b'0' + whole as u8;
        tmp[2] = b'.';
        tmp[3] = b'0' + frac;
    } else if whole < 100 {
        tmp[0] = b'0' + (whole / 10) as u8;
        tmp[1] = b'0' + (whole % 10) as u8;
        tmp[2] = b'.';
        tmp[3] = b'0' + frac;
    } else {
        push_uint(out, whole);
        out.push(b'.');
        out.push(b'0' + frac);
        return;
    }
    out.extend_from_slice(&tmp);
}

/// Zero-alloc exact `%5.2f` matching glibc `snprintf` (IEEE-754 round-half-to-even).
/// Valid for all `f32`-sourced doubles: 24-bit significand * 100 (5 bits) = 29 <= 53 bits exact.
#[inline]
pub fn push_fmt_5_2(out: &mut Vec<u8>, v: f64) {
    if !(0.0..=9999.0).contains(&v) || (v == 0.0 && v.is_sign_negative()) {
        push_snprintf_f64(out, b"%5.2f\0", v);
        return;
    }
    let scaled = (v * 100.0).round_ties_even() as u64;
    let whole = scaled / 100;
    let frac = (scaled % 100) as u8;
    if whole < 10 {
        out.extend_from_slice(&[b' ', b'0' + whole as u8, b'.', b'0' + frac / 10, b'0' + frac % 10]);
    } else if whole < 100 {
        out.extend_from_slice(&[
            b'0' + (whole / 10) as u8,
            b'0' + (whole % 10) as u8,
            b'.',
            b'0' + frac / 10,
            b'0' + frac % 10,
        ]);
    } else {
        push_uint(out, whole);
        out.extend_from_slice(&[b'.', b'0' + frac / 10, b'0' + frac % 10]);
    }
}

/// Zero-alloc exact `emboss_real` (`%.3f` with up to 2 trailing zeros stripped).
/// Valid for all finite `f32` with `|v| <= 1e9`: 24-bit significand * 1000 (7 bits) = 31 <= 53 bits exact.
#[inline]
pub fn push_emboss_real(out: &mut Vec<u8>, v: f32) {
    let vd = v as f64;
    if !vd.is_finite() || vd.abs() > 1e9 || (vd == 0.0 && vd.is_sign_negative()) {
        let start = out.len();
        push_snprintf_f64(out, b"%.3f\0", vd);
        for _ in 1..3 {
            if out.len() > start && out.last() == Some(&b'0') {
                out.pop();
            } else {
                break;
            }
        }
        return;
    }
    if vd < 0.0 {
        out.push(b'-');
    }
    let scaled = (vd.abs() * 1000.0).round_ties_even() as u64;
    let whole = scaled / 1000;
    let frac = (scaled % 1000) as u16;
    push_uint(out, whole);
    out.push(b'.');
    let d1 = (frac / 100) as u8;
    let d2 = ((frac / 10) % 10) as u8;
    let d3 = (frac % 10) as u8;
    out.push(b'0' + d1);
    if d3 != 0 {
        out.push(b'0' + d2);
        out.push(b'0' + d3);
    } else if d2 != 0 {
        out.push(b'0' + d2);
    }
}

/// printf-style formatting of a single double (`fmt` must contain exactly
/// one double conversion, e.g. "%4.1f").
pub fn fmt_f(fmt: &str, v: f64) -> String {
    let cfmt = CString::new(fmt).unwrap();
    let mut buf = [0u8; 512];
    let n = unsafe { snprintf(buf.as_mut_ptr() as *mut c_char, buf.len(), cfmt.as_ptr(), v) };
    let n = (n.max(0) as usize).min(buf.len() - 1);
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// EMBOSS `%.3f` with up to two trailing zeros stripped (ajAlignSetScoreR,
/// ajAlignSetGapR).
pub fn emboss_real(v: f32) -> String {
    let mut s = fmt_f("%.3f", v as f64);
    for _ in 1..3 {
        if s.ends_with('0') {
            s.pop();
        } else {
            break;
        }
    }
    s
}

/// `ajTimeRefTodayFmt("report")`: "Fri 18 Dec 2026 15:33:50" in local time.
pub fn rundate() -> String {
    unsafe {
        let mut t: c_long = 0;
        time(&mut t);
        let mut tm: Tm = std::mem::zeroed();
        localtime_r(&t, &mut tm);
        let fmt = CString::new("%a %d %b %Y %H:%M:%S").unwrap();
        let mut buf = [0u8; 128];
        let n = strftime(buf.as_mut_ptr() as *mut c_char, buf.len(), fmt.as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reals() {
        assert_eq!(emboss_real(289.0), "289.0");
        assert_eq!(emboss_real(9.25), "9.25");
        assert_eq!(emboss_real(0.5), "0.5");
        assert_eq!(emboss_real(-f32::MAX), "-340282346638528859811704183484516925440.0");
        assert_eq!(fmt_f("%4.1f", 0.25), " 0.2");
        for &x in &[
            0.0f32, -0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 9.25, 9.95, 10.0, 99.95, 100.0, 12.345, -12.345,
            289.0, 0.5, 0.125, -f32::MAX, f32::NAN, f32::INFINITY,
        ] {
            let mut b1 = Vec::new();
            push_fmt_4_1(&mut b1, x as f64);
            assert_eq!(String::from_utf8(b1).unwrap(), fmt_f("%4.1f", x as f64), "4.1f {x}");
            let mut b2 = Vec::new();
            push_fmt_5_2(&mut b2, x as f64);
            assert_eq!(String::from_utf8(b2).unwrap(), fmt_f("%5.2f", x as f64), "5.2f {x}");
            let mut b3 = Vec::new();
            push_emboss_real(&mut b3, x);
            assert_eq!(String::from_utf8(b3).unwrap(), emboss_real(x), "real {x}");
        }
    }
}

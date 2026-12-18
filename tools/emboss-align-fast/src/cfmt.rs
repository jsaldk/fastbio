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
    }
}

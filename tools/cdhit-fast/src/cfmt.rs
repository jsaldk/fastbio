//! Thin libc bindings: C-exact number parsing/formatting and a few system calls.
//! Using libc's own atoi/atof/printf keeps option parsing and `.clstr` text byte-identical
//! to the reference implementation.

use std::ffi::{c_char, c_int, c_void, CString};

extern "C" {
    fn atoi(s: *const c_char) -> c_int;
    fn atof(s: *const c_char) -> f64;
    fn atoll(s: *const c_char) -> i64;
    fn snprintf(buf: *mut c_char, n: usize, fmt: *const c_char, ...) -> c_int;
    fn sysconf(name: c_int) -> i64;
    fn sched_getaffinity(pid: c_int, size: usize, mask: *mut c_void) -> c_int;
}

fn cstr(s: &str) -> CString {
    CString::new(s.as_bytes().iter().copied().filter(|&b| b != 0).collect::<Vec<u8>>()).unwrap()
}

pub fn c_atoi(s: &str) -> i32 {
    let c = cstr(s);
    unsafe { atoi(c.as_ptr()) }
}

pub fn c_atof(s: &str) -> f64 {
    let c = cstr(s);
    unsafe { atof(c.as_ptr()) }
}

pub fn c_atoll(s: &str) -> i64 {
    let c = cstr(s);
    unsafe { atoll(c.as_ptr()) }
}

/// printf("%.2f", v) appended to `out`.
pub fn push_f2(out: &mut Vec<u8>, v: f64) {
    let mut buf = [0u8; 64];
    let n = unsafe { snprintf(buf.as_mut_ptr() as *mut c_char, buf.len(), b"%.2f\0".as_ptr() as *const c_char, v) };
    out.extend_from_slice(&buf[..n as usize]);
}

pub fn push_int(out: &mut Vec<u8>, v: i64) {
    let mut b = itoa_buf(v);
    out.append(&mut b);
}

fn itoa_buf(v: i64) -> Vec<u8> {
    if v == 0 {
        return vec![b'0'];
    }
    let neg = v < 0;
    let mut u = v.unsigned_abs();
    let mut tmp = [0u8; 24];
    let mut i = tmp.len();
    while u > 0 {
        i -= 1;
        tmp[i] = b'0' + (u % 10) as u8;
        u /= 10;
    }
    let mut r = Vec::with_capacity(25);
    if neg {
        r.push(b'-');
    }
    r.extend_from_slice(&tmp[i..]);
    r
}

/// Number of online CPUs in the system (what OpenMP's omp_get_num_procs reports, before cgroups).
pub fn num_procs_system() -> usize {
    let n = unsafe { sysconf(84 /* _SC_NPROCESSORS_ONLN */) };
    if n < 1 { 1 } else { n as usize }
}

/// CPUs this process may actually run on (affinity mask / cgroup cpuset).
pub fn num_procs_allowed() -> usize {
    let mut mask = [0u64; 64];
    let r = unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr() as *mut c_void) };
    if r != 0 {
        return num_procs_system();
    }
    let n: u32 = mask.iter().map(|w| w.count_ones()).sum();
    if n == 0 { 1 } else { n as usize }
}

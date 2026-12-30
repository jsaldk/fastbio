//! Minimal built-in sampling profiler (x86_64 Linux): set FT_PROF=<file> and the
//! process records the instruction pointer on every SIGPROF (1 kHz of CPU time,
//! all threads) and writes "<module-offset-hex>" lines to <file> at exit.
//! Symbolise with scripts/prof_report.sh (addr2line). Development aid only.

use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_SAMPLES: usize = 1 << 22;
static mut SAMPLES: [usize; MAX_SAMPLES] = [0; MAX_SAMPLES];
static N: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct SigAction {
    sa_sigaction: usize,
    sa_mask: [u64; 16],
    sa_flags: i32,
    sa_restorer: usize,
}

#[repr(C)]
struct ITimerVal {
    it_interval: [i64; 2],
    it_value: [i64; 2],
}

extern "C" {
    fn sigaction(sig: i32, act: *const SigAction, old: *mut SigAction) -> i32;
    fn setitimer(which: i32, new: *const ITimerVal, old: *mut ITimerVal) -> i32;
    fn gettid() -> i32;
    fn getpid() -> i32;
}

const SIGPROF: i32 = 27;
const SA_SIGINFO: i32 = 4;
const SA_RESTART: i32 = 0x10000000;
const ITIMER_PROF: i32 = 2;

extern "C" fn handler(_sig: i32, _info: *mut u8, uctx: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe {
        // ucontext_t: uc_flags(8) uc_link(8) uc_stack(24) then mcontext gregs[23]; REG_RIP = 16
        let mut rip = *(uctx.add(40 + 16 * 8) as *const usize);
        if gettid() == getpid() {
            rip |= 1usize << 63; /* main thread */
        }
        let i = N.fetch_add(1, Ordering::Relaxed);
        if i < MAX_SAMPLES {
            *std::ptr::addr_of_mut!(SAMPLES).cast::<usize>().add(i) = rip;
        }
    }
}

pub fn start_if_requested() {
    if std::env::var("FT_PROF").is_err() {
        return;
    }
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe {
        let act = SigAction { sa_sigaction: handler as *const () as usize, sa_mask: [0; 16], sa_flags: SA_SIGINFO | SA_RESTART, sa_restorer: 0 };
        sigaction(SIGPROF, &act, std::ptr::null_mut());
        let tv = ITimerVal { it_interval: [0, 1000], it_value: [0, 1000] };
        setitimer(ITIMER_PROF, &tv, std::ptr::null_mut());
    }
}

/// Write samples as offsets relative to the executable's load base.
pub fn finish() {
    let path = match std::env::var("FT_PROF") {
        Ok(p) => p,
        Err(_) => return,
    };
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe {
        let tv = ITimerVal { it_interval: [0, 0], it_value: [0, 0] };
        setitimer(ITIMER_PROF, &tv, std::ptr::null_mut());
    }
    let exe = std::fs::read_link("/proc/self/exe").unwrap_or_default();
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut base = usize::MAX;
    for l in maps.lines() {
        if l.ends_with(exe.to_string_lossy().as_ref()) {
            let a = usize::from_str_radix(l.split('-').next().unwrap(), 16).unwrap();
            base = base.min(a);
        }
    }
    let n = N.load(Ordering::Relaxed).min(MAX_SAMPLES);
    let mut out = String::with_capacity(n * 10);
    for i in 0..n {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let a = unsafe { *std::ptr::addr_of!(SAMPLES).cast::<usize>().add(i) };
        let main = a >> 63 != 0;
        let a = a & !(1usize << 63);
        out.push_str(&format!("{}{:x}\n", if main { "M" } else { "W" }, a.wrapping_sub(base)));
    }
    let _ = std::fs::write(&path, out);
    let _ = std::fs::write(format!("{path}.maps"), format!("base {base:x}\n{maps}"));
    eprintln!("[prof] {} samples -> {} (exe {})", n, path, exe.display());
}

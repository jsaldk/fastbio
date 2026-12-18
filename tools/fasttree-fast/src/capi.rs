//! C ABI (libfasttree_fast.so): run FastTree with an argv vector.
//!
//! ```c
//! int fasttree_main(int argc, const char *const *argv); /* returns exit code */
//! const char *fasttree_version(void);
//! ```
//! `argv[0]` is the program name, as for `main`. Output goes to stdout/stderr
//! or to the files named by `-out` / `-log`, exactly like the CLI. Options
//! and the worker pool are process-global: run one tree at a time per process.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

/// # Safety
/// `argv` must point to `argc` valid NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn fasttree_main(argc: c_int, argv: *const *const c_char) -> c_int {
    if argc < 1 || argv.is_null() {
        return 2;
    }
    let mut args = Vec::with_capacity(argc as usize);
    for i in 0..argc as usize {
        let p = *argv.add(i);
        if p.is_null() {
            return 2;
        }
        args.push(CStr::from_ptr(p).to_string_lossy().into_owned());
    }
    crate::opts::counters::reset_all();
    crate::cli::main_entry(args)
}

#[no_mangle]
pub extern "C" fn fasttree_version() -> *const c_char {
    concat!("fasttree-fast ", env!("CARGO_PKG_VERSION"), " (FastTree 2.1.8 compatible)\0").as_ptr() as *const c_char
}

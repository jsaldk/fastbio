//! C ABI of `libdssp_fast.so` (see include/dssp_fast.h).

use crate::driver::{self, Device, Format, Opts};
use crate::simd::Kernel;
use std::ffi::{c_char, c_int, CStr};
use std::path::Path;

fn set_err(err: *mut c_char, len: usize, msg: &str) {
    if err.is_null() || len == 0 {
        return;
    }
    let b = msg.as_bytes();
    let n = b.len().min(len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

fn opts(format: c_int, device: c_int, threads: c_int) -> Opts {
    Opts {
        threads: if threads > 0 { threads as usize } else { driver::default_threads() },
        device: match device {
            1 => Device::Cuda,
            2 => Device::Cpu,
            _ => Device::Auto,
        },
        format: if format == 1 { Format::Mmcif } else { Format::Dssp },
        verbose: 0,
    }
}

/// "dssp-fast <version> (DSSP 2.0.4 compatible)", static storage
#[no_mangle]
pub extern "C" fn dssp_fast_version() -> *const c_char {
    static V: std::sync::OnceLock<std::ffi::CString> = std::sync::OnceLock::new();
    V.get_or_init(|| std::ffi::CString::new(format!("dssp-fast {} (DSSP {} compatible)", crate::FAST_VERSION, crate::VERSION)).unwrap())
        .as_ptr()
}

/// Same as the command line `mkdssp-fast -i input -o output`: a single file,
/// or a directory / list file in batch mode (output is then a directory).
/// Returns 0 on success, 1 on error (message in err), 2 if some batch inputs failed.
///
/// # Safety
/// `input` and `output` must be valid, NUL-terminated C strings. If `err` is
/// non-null, it must be writable for at least `err_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn dssp_fast_run(
    input: *const c_char,
    output: *const c_char,
    format: c_int,
    device: c_int,
    threads: c_int,
    err: *mut c_char,
    err_len: usize,
) -> c_int {
    if input.is_null() || output.is_null() {
        set_err(err, err_len, "null input or output path");
        return 1;
    }
    let input = Path::new(CStr::from_ptr(input).to_str().unwrap_or(""));
    let output = Path::new(CStr::from_ptr(output).to_str().unwrap_or(""));
    let o = opts(format, device, threads);
    let kern = Kernel::detect();
    match driver::batch_inputs(input) {
        Err(e) => {
            set_err(err, err_len, &e.0);
            1
        }
        Ok(Some(files)) => {
            if std::fs::create_dir_all(output).is_err() {
                set_err(err, err_len, "could not create output directory");
                return 1;
            }
            let rep = driver::run_batch(&files, output, &o, kern);
            if rep.failed.is_empty() {
                0
            } else {
                let (f, e) = &rep.failed[0];
                set_err(err, err_len, &format!("{} of {} inputs failed; first: {}: {}", rep.failed.len(), files.len(), f.display(), e));
                2
            }
        }
        Ok(None) => {
            let r = (|| {
                let data = driver::load(input)?;
                let p = driver::parse(&data, input)?;
                let (p, a) = driver::compute_single(p, &o, kern)?;
                let out = driver::render(&p, &a, o.format, &crate::output::local_date(), &driver::entry_name(input))?;
                driver::write_out(output, &out)
            })();
            match r {
                Ok(()) => 0,
                Err(e) => {
                    set_err(err, err_len, &e.0);
                    1
                }
            }
        }
    }
}

/// In-memory: structure text (PDB or mmCIF, optionally gzip) -> DSSP or
/// mmCIF output in a buffer allocated here (release with dssp_fast_free).
/// `name` (may be NULL) is used for the format sniffing and mmCIF entry id.
///
/// # Safety
/// `data` must be readable for `len` bytes. `out` and `out_len` must be valid,
/// writable pointers. If `name` is non-null, it must be a valid NUL-terminated
/// C string. If `err` is non-null, it must be writable for `err_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn dssp_fast_compute(
    data: *const u8,
    len: usize,
    name: *const c_char,
    format: c_int,
    device: c_int,
    threads: c_int,
    out: *mut *mut u8,
    out_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> c_int {
    if data.is_null() || out.is_null() || out_len.is_null() {
        set_err(err, err_len, "null argument");
        return 1;
    }
    let name = if name.is_null() { "input".to_string() } else { CStr::from_ptr(name).to_string_lossy().into_owned() };
    let path = Path::new(&name);
    let o = opts(format, device, threads);
    let kern = Kernel::detect();
    let bytes = std::slice::from_raw_parts(data, len);
    let r = (|| {
        let raw;
        let text: &[u8] = if crate::gz::is_gzip(bytes) {
            raw = crate::gz::gunzip(bytes)?;
            &raw
        } else {
            bytes
        };
        let p = driver::parse(text, path)?;
        let (p, a) = driver::compute_single(p, &o, kern)?;
        driver::render(&p, &a, o.format, &crate::output::local_date(), &driver::entry_name(path))
    })();
    match r {
        Ok(v) => {
            let b = v.into_boxed_slice();
            *out_len = b.len();
            *out = Box::into_raw(b) as *mut u8;
            0
        }
        Err(e) => {
            set_err(err, err_len, &e.0);
            1
        }
    }
}

/// Release a buffer returned by dssp_fast_compute.
///
/// # Safety
/// If `p` is non-null, `(p, len)` must come from a prior `dssp_fast_compute`
/// call and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn dssp_fast_free(p: *mut u8, len: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)));
    }
}

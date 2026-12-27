// The CLI calls this path once. The assembly uses per-process scratch space.
fn cmd_list(show_all: bool) {
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn fb_list_asm(all: u32, vars: *const *mut u8) -> i32;
    }
    let mut vars = Vec::new();
    for key in ["PATH", "FASTBIO_ROOT", "NO_COLOR"] {
        let Some(value) = env::var_os(key) else { continue };
        if key == "FASTBIO_ROOT" && value.to_str().is_none() {
            continue;
        }
        let mut bytes = format!("{key}=").into_bytes();
        bytes.extend_from_slice(value.as_bytes());
        bytes.push(0);
        vars.push(bytes);
    }
    let mut pointers: Vec<*mut u8> = vars.iter_mut().map(|s| s.as_mut_ptr()).collect();
    pointers.push(std::ptr::null_mut());
    // Each array is NUL-terminated, privately writable and live across the call.
    let code = unsafe { fb_list_asm(show_all as u32, pointers.as_ptr()) };
    if code != 0 {
        process::exit(code);
    }
}

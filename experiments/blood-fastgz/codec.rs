// Expose only flate2's raw RFC 1951 codec to the Blood stream driver.
// All C ABI calls are internal to the experiment. No file or framing logic.
use flate2::{Compress, Compression, FlushCompress, Status};
use std::slice;

#[no_mangle]
pub extern "C" fn raw_new(level: u32) -> *mut Compress {
    Box::into_raw(Box::new(Compress::new(Compression::new(level), false)))
}

/// # Safety
/// Caller owns the pointer returned from raw_new and releases it once.
#[no_mangle]
pub unsafe extern "C" fn raw_free(p: *mut Compress) {
    drop(Box::from_raw(p));
}

/// # Safety
/// Caller passes a unique live codec and two nonempty disjoint slices with
/// lengths n and cap, for this call only.
#[no_mangle]
pub unsafe extern "C" fn raw_encode(p: *mut Compress, input: *const u8, n: usize,
                                    output: *mut u8, cap: usize) -> usize {
    let c = &mut *p;
    c.reset();
    let src = slice::from_raw_parts(input, n);
    let dst = slice::from_raw_parts_mut(output, cap);
    loop {
        let i = c.total_in() as usize;
        let j = c.total_out() as usize;
        if j == cap { return 0; }
        match c.compress(&src[i..], &mut dst[j..], FlushCompress::Finish) {
            Ok(Status::StreamEnd) if c.total_in() == n as u64 => return c.total_out() as usize,
            Ok(Status::Ok | Status::BufError)
                if c.total_in() as usize > i || c.total_out() as usize > j => continue,
            other => {
                eprintln!("deflate: {other:?}, input {i}/{n}, output {j}/{cap}");
                return 0;
            }
        }
    }
}

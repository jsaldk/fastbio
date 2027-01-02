#[link(name = "fbdec")]
unsafe extern "C" {
    fn fb_decimal(dst: *mut u8, len: usize, x: u64) -> u64;
    fn blood_last_trap_code() -> i32;
}

#[inline]
fn append_decimal(out: &mut Vec<u8>, value: u64) {
    let mut dst = [0u8; 20];
    // The exported Blood function borrows this initialized buffer exclusively
    // for the duration of one call. Check its thread-local trap before using it.
    let len = unsafe {
        let n = fb_decimal(dst.as_mut_ptr(), dst.len(), value);
        assert_eq!(blood_last_trap_code(), 0);
        n as usize
    };
    assert!((1..=dst.len()).contains(&len));
    out.extend_from_slice(&dst[..len]);
}

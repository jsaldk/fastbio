#[link(name = "fb")]
extern "C" {
    fn blood_last_trap_code() -> i32;
    fn fb_compare(a: *const u8, na: usize, b: *const u8, nb: usize) -> i32;
    fn fb_rank(a: *const u8, n: usize) -> u64;
}

#[allow(dead_code)]
pub fn blood_compare(a: &[u8], b: &[u8]) -> Ordering {
    // Both slices stay immutable and alive during the foreign call.
    unsafe {
        let c = fb_compare(a.as_ptr(), a.len(), b.as_ptr(), b.len());
        assert_eq!(blood_last_trap_code(), 0);
        c.cmp(&0)
    }
}

#[allow(dead_code)]
pub fn blood_rank(a: &[u8]) -> u64 {
    // Immutable borrow only. Reject the zero sentinel on any reported trap.
    unsafe {
        let x = fb_rank(a.as_ptr(), a.len());
        assert_eq!(blood_last_trap_code(), 0);
        x
    }
}

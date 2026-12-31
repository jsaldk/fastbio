//! Optional AOT control for the fixed-shape compiler experiment.
use crate::matrix::{ALPH, X};

const _: () = assert!(ALPH == 21 && X == 20);

extern "C" {
    fn mmsf_fixed_seeds(
        seq: *const u8, len: usize, diag: *const i8, threshold: i32,
        out: *mut u64, shape: u32,
    ) -> usize;
}

pub(super) fn extract(
    seq: &[u8], pat: &[usize], span: usize, thr: i32, diag: &[i8; ALPH], out: &mut Vec<u64>,
) -> bool {
    let shape = match (pat, span) {
        ([0, 1, 2, 3, 4], 5) => 5,
        ([0, 1, 2, 3, 4, 5], 6) => 6,
        ([0, 1, 2, 3, 4, 5, 6], 7) => 7,
        ([0, 1, 4, 9, 11], 12) => 15,
        ([0, 1, 3, 5, 8, 9], 10) => 16,
        ([0, 1, 3, 5, 6, 9, 10], 11) => 17,
        _ => return false,
    };
    out.clear();
    if seq.len() < span {
        return true;
    }
    let windows = seq.len() - span + 1;
    out.reserve(windows);
    // SAFETY: the matched shape has offsets < span. The C kernel only reads
    // diag[0..=20] and writes at most one word per window, initializing the
    // entire returned prefix. The inputs and output cannot alias.
    let count = unsafe {
        mmsf_fixed_seeds(seq.as_ptr(), seq.len(), diag.as_ptr(), thr, out.as_mut_ptr(), shape)
    };
    assert!(count <= windows);
    unsafe { out.set_len(count) };
    true
}

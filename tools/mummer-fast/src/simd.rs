use memchr::memchr;

extern "C" {
    fn mf_simd_level() -> i32;
    fn mf_lcp_extend(a: *const u8, b: *const u8, max_len: usize) -> usize;
    fn mf_lcp_extend_rev(a: *const u8, b: *const u8, max_len: usize) -> usize;
    fn mf_count_mismatches(a: *const u8, b: *const u8, len: usize) -> usize;
    fn mf_revcomp(src: *const u8, dst: *mut u8, len: usize);
    fn mf_to_lower(src: *const u8, dst: *mut u8, len: usize);
    fn mf_to_upper(src: *const u8, dst: *mut u8, len: usize);
    fn mf_banded_row(
        prev_h: *const i32,
        prev_e: *const i32,
        cur_h: *mut i32,
        cur_e: *mut i32,
        tb_row: *mut u8,
        q_slice: *const u8,
        r_base: u8,
        j_len: i32,
        match_sc: i32,
        mismatch_sc: i32,
        gap_open: i32,
        gap_ext: i32,
    );
}

pub fn simd_level_name() -> &'static str {
    match unsafe { mf_simd_level() } {
        2 => "AVX-512",
        1 => "AVX2",
        _ => "scalar",
    }
}

#[inline]
pub fn lcp_extend(a: &[u8], b: &[u8]) -> usize {
    let max_len = a.len().min(b.len());
    if max_len == 0 || unsafe { *a.get_unchecked(0) != *b.get_unchecked(0) } {
        return 0;
    }
    if max_len == 1 {
        return 1;
    }
    1 + unsafe { mf_lcp_extend(a.as_ptr().add(1), b.as_ptr().add(1), max_len - 1) }
}

/// Longest common suffix length between `a` and `b` using runtime SIMD dispatch.
#[inline]
pub fn lcp_extend_rev(a: &[u8], b: &[u8]) -> usize {
    let max_len = a.len().min(b.len());
    if max_len == 0 {
        return 0;
    }
    let a_last = a.len() - 1;
    let b_last = b.len() - 1;
    if unsafe { *a.get_unchecked(a_last) != *b.get_unchecked(b_last) } {
        return 0;
    }
    if max_len == 1 {
        return 1;
    }
    1 + unsafe {
        mf_lcp_extend_rev(
            a.as_ptr().add(a_last - 1),
            b.as_ptr().add(b_last - 1),
            max_len - 1,
        )
    }
}

#[inline]
pub fn count_mismatches(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0;
    }
    unsafe { mf_count_mismatches(a.as_ptr(), b.as_ptr(), len) }
}

pub fn revcomp(src: &[u8]) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    if !src.is_empty() {
        unsafe { mf_revcomp(src.as_ptr(), dst.as_mut_ptr(), src.len()) };
    }
    dst
}

pub fn to_lower_in_place(buf: &mut [u8]) {
    if !buf.is_empty() {
        unsafe { mf_to_lower(buf.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    }
}

pub fn to_upper_in_place(buf: &mut [u8]) {
    if !buf.is_empty() {
        unsafe { mf_to_upper(buf.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn banded_row(
    prev_h: &[i32],
    prev_e: &[i32],
    cur_h: &mut [i32],
    cur_e: &mut [i32],
    tb_row: &mut [u8],
    q_slice: &[u8],
    r_base: u8,
    match_sc: i32,
    mismatch_sc: i32,
    gap_open: i32,
    gap_ext: i32,
) {
    let j_len = q_slice.len();
    debug_assert!(prev_h.len() > j_len);
    debug_assert!(prev_e.len() > j_len);
    debug_assert!(cur_h.len() >= j_len);
    debug_assert!(cur_e.len() >= j_len);
    debug_assert!(tb_row.len() >= j_len);
    unsafe {
        mf_banded_row(
            prev_h.as_ptr(),
            prev_e.as_ptr(),
            cur_h.as_mut_ptr(),
            cur_e.as_mut_ptr(),
            tb_row.as_mut_ptr(),
            q_slice.as_ptr(),
            r_base,
            j_len as i32,
            match_sc,
            mismatch_sc,
            gap_open,
            gap_ext,
        );
    }
}

/// Unconditional SIMD newline line iterator over byte slices.
pub struct LineIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> LineIter<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl<'a> Iterator for LineIter<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.data.len() {
            return None;
        }
        let rem = &self.data[self.pos..];
        let (line, next_pos) = match memchr(b'\n', rem) {
            Some(nl) => (&rem[..nl], self.pos + nl + 1),
            None => (rem, self.data.len()),
        };
        self.pos = next_pos;
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        Some(line)
    }
}

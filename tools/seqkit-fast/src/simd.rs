use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SkFastaStatsState {
    pub num_seqs: u64,
    pub sum_len: u64,
    pub min_len: u64,
    pub max_len: u64,
    pub cur_len: u64,
    pub in_header: u32,
    pub prev_is_nl: u32,
    pub have_record: u32,
    pub _pad: u32,
}

impl SkFastaStatsState {
    #[inline]
    pub fn new() -> Self {
        Self {
            num_seqs: 0,
            sum_len: 0,
            min_len: u64::MAX,
            max_len: 0,
            cur_len: 0,
            in_header: 0,
            prev_is_nl: 1,
            have_record: 0,
            _pad: 0,
        }
    }

    #[inline]
    pub fn finish(&mut self) {
        if self.have_record != 0 {
            self.num_seqs += 1;
            self.sum_len += self.cur_len;
            if self.cur_len < self.min_len {
                self.min_len = self.cur_len;
            }
            if self.cur_len > self.max_len {
                self.max_len = self.cur_len;
            }
            self.cur_len = 0;
            self.have_record = 0;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SkFastaFx2TabState {
    pub in_header: u32,
    pub prev_is_nl: u32,
    pub have_record: u32,
    pub no_qual: u32,
}

impl SkFastaFx2TabState {
    #[inline]
    pub fn new(no_qual: bool) -> Self {
        Self {
            in_header: 0,
            prev_is_nl: 1,
            have_record: 0,
            no_qual: if no_qual { 1 } else { 0 },
        }
    }
}

extern "C" {
    fn sk_simd_name() -> *const c_char;
    fn sk_count_gc_gap_default(seq: *const u8, len: usize, gc_out: *mut u64, gap_out: *mut u64);
    fn sk_count_g_c(seq: *const u8, len: usize, g_out: *mut u64, c_out: *mut u64);
    fn sk_reverse_inplace(buf: *mut u8, len: usize);
    fn sk_complement_inplace(buf: *mut u8, len: usize, is_rna: c_int);
    fn sk_revcomp_inplace(buf: *mut u8, len: usize, is_rna: c_int);
    fn sk_to_upper_inplace(buf: *mut u8, len: usize);
    fn sk_to_lower_inplace(buf: *mut u8, len: usize);
    fn sk_dna_to_rna_inplace(buf: *mut u8, len: usize);
    fn sk_rna_to_dna_inplace(buf: *mut u8, len: usize);
    fn sk_fasta_stats_scan(data: *const u8, len: usize, st: *mut SkFastaStatsState) -> c_int;
    fn sk_fasta_fx2tab_stream(
        data: *const u8,
        len: usize,
        st: *mut SkFastaFx2TabState,
        out: *mut u8,
        out_cap: usize,
        in_consumed: *mut usize,
        out_written: *mut usize,
    ) -> c_int;
}

#[allow(dead_code)]
pub fn simd_name() -> &'static str {
    // SAFETY: sk_simd_name returns a static NUL-terminated ASCII string literal.
    unsafe { CStr::from_ptr(sk_simd_name()).to_str().unwrap_or("scalar") }
}

#[inline]
pub fn count_gc_gap_default(seq: &[u8]) -> (u64, u64) {
    let mut gc = 0u64;
    let mut gap = 0u64;
    // SAFETY: seq.as_ptr() is valid for seq.len() bytes and gc/gap are valid local mut pointers.
    unsafe {
        sk_count_gc_gap_default(seq.as_ptr(), seq.len(), &mut gc, &mut gap);
    }
    (gc, gap)
}

#[inline]
pub fn count_g_c(seq: &[u8]) -> (u64, u64) {
    let mut g = 0u64;
    let mut c = 0u64;
    // SAFETY: seq.as_ptr() is valid for seq.len() bytes and g/c are valid local mut pointers.
    unsafe {
        sk_count_g_c(seq.as_ptr(), seq.len(), &mut g, &mut c);
    }
    (g, c)
}

#[inline]
pub fn reverse_inplace(buf: &mut [u8]) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_reverse_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn complement_inplace(buf: &mut [u8], is_rna: bool) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_complement_inplace(buf.as_mut_ptr(), buf.len(), if is_rna { 1 } else { 0 });
    }
}

#[inline]
pub fn revcomp_inplace(buf: &mut [u8], is_rna: bool) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_revcomp_inplace(buf.as_mut_ptr(), buf.len(), if is_rna { 1 } else { 0 });
    }
}

#[inline]
pub fn to_upper_inplace(buf: &mut [u8]) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_to_upper_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn to_lower_inplace(buf: &mut [u8]) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_to_lower_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn dna_to_rna_inplace(buf: &mut [u8]) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_dna_to_rna_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn rna_to_dna_inplace(buf: &mut [u8]) {
    // SAFETY: buf.as_mut_ptr() is valid for buf.len() writable bytes.
    unsafe {
        sk_rna_to_dna_inplace(buf.as_mut_ptr(), buf.len());
    }
}

#[inline]
pub fn fasta_stats_scan(data: &[u8], st: &mut SkFastaStatsState) -> Result<(), String> {
    // SAFETY: data.as_ptr() is valid for data.len() bytes and st is a valid non-null pointer.
    let rc = unsafe { sk_fasta_stats_scan(data.as_ptr(), data.len(), st as *mut _) };
    if rc == 0 {
        Ok(())
    } else {
        Err("malformed FASTA chunk: missing '>'".into())
    }
}

#[inline]
pub fn fasta_fx2tab_stream(
    data: &[u8],
    st: &mut SkFastaFx2TabState,
    out: &mut [u8],
) -> Result<(usize, usize), String> {
    assert!(out.len() >= 64, "fasta_fx2tab_stream requires out.len() >= 64");
    let mut in_consumed = 0usize;
    let mut out_written = 0usize;
    // SAFETY: data and out slices are valid for their lengths; out.len() >= 64 provides AVX2 slack.
    let rc = unsafe {
        sk_fasta_fx2tab_stream(
            data.as_ptr(),
            data.len(),
            st as *mut _,
            out.as_mut_ptr(),
            out.len(),
            &mut in_consumed,
            &mut out_written,
        )
    };
    if rc == 0 {
        Ok((in_consumed, out_written))
    } else {
        Err("malformed FASTA chunk: missing '>'".into())
    }
}

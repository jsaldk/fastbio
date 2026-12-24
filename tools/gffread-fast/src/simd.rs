use std::os::raw::c_int;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl SimdLevel {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scalar" | "none" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            _ => Err(format!("invalid --simd value '{s}' (expected auto|avx512|avx2|scalar)")),
        }
    }

    pub fn to_c_int(self) -> c_int {
        match self {
            Self::Auto => -1,
            Self::Scalar => 0,
            Self::Avx2 => 1,
            Self::Avx512 => 2,
        }
    }

    pub fn resolve(self) -> c_int {
        unsafe { gff_simd_resolve(self.to_c_int()) }
    }

    pub fn name_from_int(v: c_int) -> &'static str {
        match v {
            2 => "avx512",
            1 => "avx2",
            _ => "scalar",
        }
    }
}

extern "C" {
    pub fn gff_simd_detect() -> c_int;
    pub fn gff_simd_resolve(requested: c_int) -> c_int;
    pub fn gff_find_newline(buf: *const u8, len: usize, level: c_int) -> usize;
    pub fn gff_dna_upper_copy(src: *const u8, dst: *mut u8, len: usize, level: c_int);
    pub fn gff_dna_revcomp_copy(src: *const u8, dst: *mut u8, len: usize, level: c_int);
    pub fn gff_translate_codons(dna: *const u8, dna_len: usize, prot: *mut u8, level: c_int) -> usize;
    pub fn gff_find_stop(prot: *const u8, len: usize, level: c_int) -> usize;
    pub fn gff_split_tabs(
        line: *const u8,
        len: usize,
        out_starts: *mut usize,
        out_lens: *mut usize,
        max_fields: usize,
        level: c_int,
    ) -> usize;
}

#[inline]
pub fn find_newline(buf: &[u8], level: c_int) -> usize {
    unsafe { gff_find_newline(buf.as_ptr(), buf.len(), level) }
}

#[inline]
pub fn dna_upper_copy(src: &[u8], dst: &mut [u8], level: c_int) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { gff_dna_upper_copy(src.as_ptr(), dst.as_mut_ptr(), src.len(), level) }
}

#[inline]
pub fn dna_revcomp_copy(src: &[u8], dst: &mut [u8], level: c_int) {
    debug_assert_eq!(src.len(), dst.len());
    unsafe { gff_dna_revcomp_copy(src.as_ptr(), dst.as_mut_ptr(), src.len(), level) }
}

#[inline]
pub fn translate_codons(dna: &[u8], prot: &mut Vec<u8>, level: c_int) -> usize {
    let n = dna.len() / 3;
    let start = prot.len();
    prot.resize(start + n, 0);
    unsafe { gff_translate_codons(dna.as_ptr(), dna.len(), prot[start..].as_mut_ptr(), level) }
}

#[inline]
pub fn find_stop(prot: &[u8], level: c_int) -> Option<usize> {
    let idx = unsafe { gff_find_stop(prot.as_ptr(), prot.len(), level) };
    if idx < prot.len() { Some(idx) } else { None }
}

#[inline]
pub fn split_tabs(line: &[u8], starts: &mut [usize], lens: &mut [usize], level: c_int) -> usize {
    let cap = starts.len().min(lens.len());
    unsafe {
        gff_split_tabs(
            line.as_ptr(),
            line.len(),
            starts.as_mut_ptr(),
            lens.as_mut_ptr(),
            cap,
            level,
        )
    }
}

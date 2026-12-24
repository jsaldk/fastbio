//! Safe FFI wrappers around C11 AVX-512 / AVX2 / scalar SIMD kernels.

use std::os::raw::c_int;

pub const SIMD_AUTO: i32 = 0;
pub const SIMD_SCALAR: i32 = 1;
pub const SIMD_AVX2: i32 = 2;
pub const SIMD_AVX512: i32 = 3;

extern "C" {
    fn mbdb_scan_fasta_starts(
        buf: *const u8,
        len: usize,
        check_zero: c_int,
        base_off: u64,
        out: *mut u64,
        cap: usize,
        simd_mode: c_int,
    ) -> usize;
    fn mbdb_encode_prot_strip(
        src: *const u8,
        len: usize,
        dst: *mut u8,
        invalid_char_out: *mut u8,
        simd_mode: c_int,
    ) -> usize;
    fn mbdb_pack_nucl_pure_acgt(
        src: *const u8,
        len: usize,
        dst_2na: *mut u8,
        out_nbases: *mut usize,
        invalid_char_out: *mut u8,
        simd_mode: c_int,
    ) -> c_int;
    fn mbdb_encode_nucl_4na_strip(
        src: *const u8,
        len: usize,
        dst: *mut u8,
        invalid_char_out: *mut u8,
        simd_mode: c_int,
    ) -> usize;
    fn mbdb_decode_prot_ncbistdaa(src: *const u8, len: usize, dst: *mut u8, simd_mode: c_int);
    fn mbdb_decode_nucl_2na(src_2na: *const u8, n_bases: usize, dst: *mut u8, simd_mode: c_int);
    fn mbdb_revcomp_iupac(src: *const u8, dst: *mut u8, len: usize, simd_mode: c_int);
}

pub fn parse_simd_mode(s: &str) -> Result<i32, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(SIMD_AUTO),
        "scalar" => Ok(SIMD_SCALAR),
        "avx2" => Ok(SIMD_AVX2),
        "avx512" | "avx-512" => Ok(SIMD_AVX512),
        _ => Err(format!("invalid --simd value '{s}' (expected auto|avx512|avx2|scalar)")),
    }
}

pub fn scan_fasta_starts(
    buf: &[u8],
    check_zero: bool,
    base_off: u64,
    simd_mode: i32,
) -> Vec<u64> {
    if buf.is_empty() {
        return Vec::new();
    }
    let est = (buf.len() / 256).max(64);
    let mut out = vec![0u64; est];
    let n = unsafe {
        mbdb_scan_fasta_starts(
            buf.as_ptr(),
            buf.len(),
            if check_zero { 1 } else { 0 },
            base_off,
            out.as_mut_ptr(),
            out.len(),
            simd_mode,
        )
    };
    if n <= out.len() {
        out.truncate(n);
        out
    } else {
        out.resize(n, 0);
        let n2 = unsafe {
            mbdb_scan_fasta_starts(
                buf.as_ptr(),
                buf.len(),
                if check_zero { 1 } else { 0 },
                base_off,
                out.as_mut_ptr(),
                out.len(),
                simd_mode,
            )
        };
        out.truncate(n2);
        out
    }
}

/// Strip whitespace and encode ASCII protein residues into NCBISTDAA.
/// Appends to `dst` (reserving slack for unaligned SIMD stores).
pub fn encode_prot_strip(src: &[u8], dst: &mut Vec<u8>, simd_mode: i32) -> Result<usize, u8> {
    let old_len = dst.len();
    dst.resize(old_len + src.len() + 64, 0);
    let mut bad: u8 = 0;
    let n = unsafe {
        mbdb_encode_prot_strip(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr().add(old_len),
            &mut bad as *mut u8,
            simd_mode,
        )
    };
    if n == usize::MAX {
        dst.truncate(old_len);
        return Err(bad);
    }
    dst.truncate(old_len + n);
    Ok(n)
}

/// Fast-path pure ACGTU strip + 2-bit BLAST4 pack.
/// Returns Ok(Some(nbases)) if pure ACGTU, Ok(None) if ambiguous bases exist, Err(bad_byte) on invalid char.
pub fn pack_nucl_pure_acgt(
    src: &[u8],
    dst_2na: &mut Vec<u8>,
    simd_mode: i32,
) -> Result<Option<usize>, u8> {
    let old_len = dst_2na.len();
    dst_2na.resize(old_len + (src.len() / 4) + 64, 0);
    let mut nbases: usize = 0;
    let mut bad: u8 = 0;
    let rc = unsafe {
        mbdb_pack_nucl_pure_acgt(
            src.as_ptr(),
            src.len(),
            dst_2na.as_mut_ptr().add(old_len),
            &mut nbases as *mut usize,
            &mut bad as *mut u8,
            simd_mode,
        )
    };
    if rc < 0 {
        dst_2na.truncate(old_len);
        Err(bad)
    } else if rc == 0 {
        dst_2na.truncate(old_len);
        Ok(None)
    } else {
        dst_2na.truncate(old_len + (nbases / 4) + 1);
        Ok(Some(nbases))
    }
}

/// Strip whitespace and encode ASCII nucleotide sequence into NCBI4NA (0..15).
pub fn encode_nucl_4na_strip(src: &[u8], dst: &mut Vec<u8>, simd_mode: i32) -> Result<usize, u8> {
    let old_len = dst.len();
    dst.resize(old_len + src.len() + 64, 0);
    let mut bad: u8 = 0;
    let n = unsafe {
        mbdb_encode_nucl_4na_strip(
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr().add(old_len),
            &mut bad as *mut u8,
            simd_mode,
        )
    };
    if n == usize::MAX {
        dst.truncate(old_len);
        return Err(bad);
    }
    dst.truncate(old_len + n);
    Ok(n)
}

pub fn decode_prot_ncbistdaa(src: &[u8], dst: &mut Vec<u8>, simd_mode: i32) {
    let old_len = dst.len();
    dst.resize(old_len + src.len() + 64, 0);
    unsafe {
        mbdb_decode_prot_ncbistdaa(src.as_ptr(), src.len(), dst.as_mut_ptr().add(old_len), simd_mode);
    }
    dst.truncate(old_len + src.len());
}

pub fn decode_nucl_2na(src_2na: &[u8], n_bases: usize, dst: &mut Vec<u8>, simd_mode: i32) {
    let old_len = dst.len();
    dst.resize(old_len + n_bases + 64, 0);
    unsafe {
        mbdb_decode_nucl_2na(src_2na.as_ptr(), n_bases, dst.as_mut_ptr().add(old_len), simd_mode);
    }
    dst.truncate(old_len + n_bases);
}

pub fn revcomp_iupac(src: &[u8], dst: &mut Vec<u8>, simd_mode: i32) {
    let old_len = dst.len();
    dst.resize(old_len + src.len(), 0);
    unsafe {
        mbdb_revcomp_iupac(src.as_ptr(), dst.as_mut_ptr().add(old_len), src.len(), simd_mode);
    }
}

/// Deterministic position-based 2-bit placeholder for ambiguous NCBI4NA codes.
/// Bit-identical to `na4_to_2na_det` in `cuda/makeblastdb_fast_cuda.cu`.
#[inline(always)]
pub fn na4_to_2na_det(code4: u8, pos: u32, seq_len: u32) -> u8 {
    match code4 {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => {
            let mut x = pos ^ seq_len.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
            x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
            x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
            x ^= x >> 16;
            let mut choices = [0u8; 4];
            let mut nc = 0usize;
            if (code4 & 1) != 0 { choices[nc] = 0; nc += 1; }
            if (code4 & 2) != 0 { choices[nc] = 1; nc += 1; }
            if (code4 & 4) != 0 { choices[nc] = 2; nc += 1; }
            if (code4 & 8) != 0 { choices[nc] = 3; nc += 1; }
            if nc == 0 {
                (x & 3) as u8
            } else {
                choices[(x as usize) % nc]
            }
        }
    }
}

/// NCBI BLAST sequence hash (`BLAST_ComputeSequenceHash`).
#[inline]
pub fn blast_seq_hash(codes: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &c in codes {
        h = h.wrapping_mul(1103515245).wrapping_add(12345).wrapping_add(c as u32);
    }
    h
}

/// NCBI BLAST sequence hash directly over pure 2-bit packed sequence (no ambiguities).
#[inline]
pub fn blast_seq_hash_from_2na(packed: &[u8], n_bases: usize) -> u32 {
    const MAP: [u32; 4] = [1, 2, 4, 8];
    let mut h: u32 = 0;
    let full = n_bases >> 2;
    let rem = n_bases & 3;
    for &b in &packed[..full] {
        h = h.wrapping_mul(1103515245).wrapping_add(12345).wrapping_add(MAP[((b >> 6) & 3) as usize]);
        h = h.wrapping_mul(1103515245).wrapping_add(12345).wrapping_add(MAP[((b >> 4) & 3) as usize]);
        h = h.wrapping_mul(1103515245).wrapping_add(12345).wrapping_add(MAP[((b >> 2) & 3) as usize]);
        h = h.wrapping_mul(1103515245).wrapping_add(12345).wrapping_add(MAP[(b & 3) as usize]);
    }
    if rem > 0 {
        let b = packed[full];
        for r in 0..rem {
            let code = MAP[((b >> (6 - 2 * r)) & 3) as usize];
            h = h.wrapping_mul(1103515245).wrapping_add(12345).wrapping_add(code);
        }
    }
    h
}

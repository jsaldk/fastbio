use std::ffi::CStr;
use std::os::raw::c_char;

pub const EMPTY_KEY: u64 = u64::MAX;
pub const MISS_CONTIG: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KfastSlot {
    pub key: u64,
    pub contig_id: u32,
    pub pos_and_sense: u32,
}

impl KfastSlot {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            key: EMPTY_KEY,
            contig_id: MISS_CONTIG,
            pos_and_sense: 0,
        }
    }

    #[inline]
    pub const fn pos(self) -> u32 {
        self.pos_and_sense & 0x7FFF_FFFF
    }

    #[inline]
    pub const fn sense(self) -> bool {
        (self.pos_and_sense >> 31) != 0
    }
}

extern "C" {
    fn kfast_simd_name() -> *const c_char;
    fn kfast_encode_2bit(seq: *const u8, out: *mut u8, len: usize) -> usize;
    fn kfast_probe_batch(
        table: *const KfastSlot,
        cap: u64,
        kmers: *const u64,
        n: usize,
        out_contig: *mut u32,
        out_pos_sense: *mut u32,
    );
    fn kfast_intersect_u32(
        a: *const u32,
        na: usize,
        b: *const u32,
        nb: usize,
        out: *mut u32,
    ) -> usize;
}

#[inline]
pub fn simd_name() -> &'static str {
    unsafe {
        let ptr = kfast_simd_name();
        CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
    }
}

#[inline]
pub fn encode_2bit(seq: &[u8], out: &mut [u8]) -> usize {
    assert!(out.len() >= seq.len());
    unsafe { kfast_encode_2bit(seq.as_ptr(), out.as_mut_ptr(), seq.len()) }
}

#[inline]
pub fn probe_batch(
    table: &[KfastSlot],
    kmers: &[u64],
    out_contig: &mut [u32],
    out_pos_sense: &mut [u32],
) {
    let n = kmers.len();
    assert!(out_contig.len() >= n && out_pos_sense.len() >= n);
    unsafe {
        kfast_probe_batch(
            table.as_ptr(),
            table.len() as u64,
            kmers.as_ptr(),
            n,
            out_contig.as_mut_ptr(),
            out_pos_sense.as_mut_ptr(),
        );
    }
}

#[inline]
pub fn intersect_u32(a: &[u32], b: &[u32], out: &mut [u32]) -> usize {
    assert!(out.len() >= a.len().min(b.len()));
    unsafe { kfast_intersect_u32(a.as_ptr(), a.len(), b.as_ptr(), b.len(), out.as_mut_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::{fast_range, hash64};

    #[test]
    fn test_encode_2bit_all_bytes() {
        let input: Vec<u8> = (0u8..=255u8).collect();
        let mut out = vec![0u8; 256];
        let inv = encode_2bit(&input, &mut out);
        let mut expected_inv = 0usize;
        for (i, &v) in out.iter().enumerate() {
            let exp = match i as u8 {
                b'A' | b'a' => 0,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' | b'U' | b'u' => 3,
                _ => {
                    expected_inv += 1;
                    0xFF
                }
            };
            assert_eq!(v, exp, "byte 0x{:02x} encoded wrongly", i);
        }
        assert_eq!(inv, expected_inv);
    }

    #[test]
    fn test_intersect_u32_edge_cases() {
        let a: Vec<u32> = (0..100).map(|x| x * 3).collect();
        let b: Vec<u32> = (0..2000).map(|x| x * 2).collect();
        let mut out = vec![0u32; a.len()];
        let n = intersect_u32(&a, &b, &mut out);
        let exp: Vec<u32> = (0..100).map(|x| x * 3).filter(|x| x % 2 == 0).collect();
        assert_eq!(&out[..n], &exp[..]);

        // Similar-size SIMD path
        let a2: Vec<u32> = (0..64).map(|x| x * 2 + 1).collect();
        let b2: Vec<u32> = (0..64).map(|x| x * 3).collect();
        let mut out2 = vec![0u32; 64];
        let n2 = intersect_u32(&a2, &b2, &mut out2);
        let exp2: Vec<u32> = a2.iter().copied().filter(|x| b2.binary_search(x).is_ok()).collect();
        assert_eq!(&out2[..n2], &exp2[..]);
    }

    #[test]
    fn test_probe_batch_matches_direct() {
        let cap = 257usize;
        let mut table = vec![KfastSlot::empty(); cap];
        let mut keys = Vec::new();
        for i in 0u64..100 {
            let k = (i * 123456789 + 7) & ((1u64 << 62) - 1);
            keys.push(k);
            let mut s = fast_range(hash64(k), cap as u64);
            while table[s].key != EMPTY_KEY {
                s = (s + 1) % cap;
            }
            table[s] = KfastSlot {
                key: k,
                contig_id: i as u32,
                pos_and_sense: ((i as u32) * 5) | (((i & 1) as u32) << 31),
            };
        }
        keys.push(EMPTY_KEY);
        keys.push(999999999999u64);
        let mut oc = vec![0u32; keys.len()];
        let mut ops = vec![0u32; keys.len()];
        probe_batch(&table, &keys, &mut oc, &mut ops);
        for i in 0..100 {
            assert_eq!(oc[i], i as u32);
            assert_eq!(ops[i], ((i as u32) * 5) | (((i & 1) as u32) << 31));
        }
        assert_eq!(oc[100], MISS_CONTIG);
        assert_eq!(oc[101], MISS_CONTIG);
    }
}

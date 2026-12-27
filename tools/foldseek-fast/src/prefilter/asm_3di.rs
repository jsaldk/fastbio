//! Direct calls to the two freestanding score kernels in asm/ungapped.S.
use super::{UngappedProfile, ALPH};

// Both assembly routines use the 21-state alphabet, including X.
const _: () = assert!(ALPH == 21);

extern "C" {
    fn fs_asm_score(
        lin: *const u8,
        qlen: usize,
        bias: u8,
        target: *const u8,
        tlen: usize,
        work: *mut u8,
    ) -> i32;
    fn fs_asm_diagonal(
        prof: *const i8,
        qlen: usize,
        target: *const u8,
        tlen: usize,
        diag: i32,
    ) -> i32;
}

pub(super) struct Scorer<'a> {
    p: &'a UngappedProfile,
    work: Vec<u8>,
}

impl<'a> Scorer<'a> {
    pub(super) fn new(p: &'a UngappedProfile) -> Self {
        assert!(is_x86_feature_detected!("avx2"), "asm-3di requires AVX2");
        assert_eq!(p.len.checked_mul(ALPH), Some(p.lin.len()));
        Scorer { p, work: vec![0; p.len + 1] }
    }

    #[inline]
    pub(super) fn score(&mut self, t: &[u8]) -> i32 {
        // SAFETY: new checked ISA and dimensions. Each worker owns its scratch.
        // The kernel checks each target code before looking up its profile row.
        let score = unsafe {
            fs_asm_score(
                self.p.lin.as_ptr(),
                self.p.len,
                self.p.bias,
                t.as_ptr(),
                t.len(),
                self.work.as_mut_ptr(),
            )
        };
        assert!(score >= 0, "invalid target 3Di code");
        score
    }
}

#[inline]
pub(super) fn diagonal(prof: &[i8], qlen: usize, t: &[u8], diag: i32) -> i32 {
    assert_eq!(qlen.checked_mul(ALPH), Some(prof.len()));
    // SAFETY: the profile has qlen rows and the kernel bounds both offsets
    // and rejects any out-of-alphabet symbol before indexing.
    let score = unsafe { fs_asm_diagonal(prof.as_ptr(), qlen, t.as_ptr(), t.len(), diag) };
    assert!(score >= 0, "invalid target 3Di code");
    score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::SubMatrix;
    use crate::prefilter::{diag_reference, ungapped_score_scalar, UngappedScorer};
    use crate::util::detect_isa;

    fn numbers(state: &mut u64, n: usize, modulo: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                (*state % modulo) as u8
            })
            .collect()
    }

    #[test]
    fn asm_profiles_match_scalar_and_native_simd() {
        let m = SubMatrix::mat3di(2.0);
        let mut state = 0x9135_4AB7_A751_6FB4;
        let mut h = vec![];
        for n in [0, 1, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127,
                  128, 129, 159, 160, 161, 255, 256, 257, 384, 385, 1025] {
            let q = numbers(&mut state, n, 21);
            for corr in [false, true] {
                let p = UngappedProfile::new(&q, &m, corr, 1.0);
                let mut asm = Scorer::new(&p);
                let mut simd = UngappedScorer::new(&p, detect_isa());
                for len in [0, 1, 7, 33, 98, 201] {
                    let t = numbers(&mut state, len, 21);
                    let want = ungapped_score_scalar(&p, &t, &mut h);
                    assert_eq!(asm.score(&t), want, "q={n} t={len} corr={corr}");
                    assert_eq!(simd.score(&t), want);
                }
                assert_eq!(asm.score(&q), ungapped_score_scalar(&p, &q, &mut h));
            }
        }
    }

    #[test]
    fn asm_preserves_scratch_guards_and_every_cell() {
        let mut state = 0x83a1_4352_ddaf_31c1;
        let mut h = vec![];
        assert!(is_x86_feature_detected!("avx2"));
        for n in (1..=288).chain([32769, 66180]) {
            let t = numbers(&mut state, 11, 21);
            for bias in [0, 42, 127, 255] {
                let p = UngappedProfile {
                    len: n, bias, cap: 255 - bias, lin: numbers(&mut state, n * ALPH, 256),
                };
                let expected = ungapped_score_scalar(&p, &t, &mut h);
                let mut storage = vec![0xa5; n + 1 + 70];
                let work = &mut storage[35..35 + n + 1];
                let actual = unsafe {
                    fs_asm_score(
                        p.lin.as_ptr(), n, bias, t.as_ptr(), t.len(), work.as_mut_ptr(),
                    )
                };
                assert_eq!(actual, expected, "n={n} bias={bias}");
                assert_eq!(work[0], 0);
                assert_eq!(&work[1..], h.as_slice());
                assert!(storage[..35].iter().chain(&storage[36 + n..]).all(|x| *x == 0xa5));
            }
        }
    }

    #[test]
    fn asm_signed_diagonal_matches_reference() {
        let mut state = 0x9374_b349_45b0_d5a7;
        for qlen in [0, 1, 31, 32, 129, 777, 32769] {
            let prof: Vec<i8> = numbers(&mut state, qlen * ALPH, 256)
                .into_iter().map(|x| x as i8).collect();
            for len in [0, 1, 67, 1025] {
                let t = numbers(&mut state, len, 21);
                for d in [-1025, -81, -2, -1, 0, 1, 31, 79, 128, 32768, 32769] {
                    assert_eq!(diagonal(&prof, qlen, &t, d), diag_reference(&prof, qlen, &t, d));
                }
                assert_eq!(diagonal(&prof, qlen, &t, i32::MIN), 0);
            }
        }
        let prof = vec![127i8; 1024 * ALPH];
        assert_eq!(diagonal(&prof, 1024, &[20; 1024], 0), 1024 * 127);
    }

    #[test]
    fn asm_rejects_bad_symbols_after_a_saturated_score() {
        assert!(is_x86_feature_detected!("avx2"));
        let mut work = [0; 34];
        let linear = [255; 33 * ALPH];
        let diag = [0; 33 * ALPH];
        for t in [[0u8, 21], [20u8, 255]] {
            unsafe {
                assert_eq!(fs_asm_score(linear.as_ptr(), 33, 0, t.as_ptr(), 2, work.as_mut_ptr()), -1);
                assert_eq!(fs_asm_diagonal(diag.as_ptr(), 33, t.as_ptr(), 2, 0), -1);
            }
        }
    }
}

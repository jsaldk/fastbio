//! Minimal SIMD abstraction with runtime CPUID dispatch: AVX-512BW -> AVX2 -> SSE2/portable.
//!
//! Kernels are written once, generic over the vector type, and instantiated inside
//! `#[target_feature]` entry points so the whole hot loop is compiled for that ISA.
//! No `-C target-cpu=native` is ever used: the binary runs on any x86-64 (and builds on
//! non-x86 with the portable tier).

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    Portable,
    Avx2,
    Avx512,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Portable => "sse2/portable",
            Isa::Avx2 => "avx2",
            Isa::Avx512 => "avx512bw",
        }
    }
}

pub fn detect() -> Isa {
    static D: OnceLock<Isa> = OnceLock::new();
    *D.get_or_init(|| {
        if let Ok(v) = std::env::var("HMMER_FAST_ISA") {
            let want = match v.as_str() {
                "avx512" => Isa::Avx512,
                "avx2" => Isa::Avx2,
                "portable" | "sse2" | "scalar" => Isa::Portable,
                other => panic!("HMMER_FAST_ISA={other}: expected avx512|avx2|portable"),
            };
            let have = hw();
            assert!(want <= have, "HMMER_FAST_ISA={v} requested but CPU only supports {}", have.name());
            return want;
        }
        hw()
    })
}

fn hw() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            return Isa::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Isa::Avx2;
        }
    }
    Isa::Portable
}

/// Byte vector operations needed by the SSV/MSV kernels.
pub trait VU8: Copy {
    const W: usize;
    unsafe fn splat(v: u8) -> Self;
    unsafe fn loadu(p: *const u8) -> Self;
    unsafe fn subs_i8(a: Self, b: Self) -> Self;
    unsafe fn subs_u8(a: Self, b: Self) -> Self;
    unsafe fn adds_u8(a: Self, b: Self) -> Self;
    unsafe fn max_u8(a: Self, b: Self) -> Self;
    unsafe fn hmax_u8(a: Self) -> u8;
}

/// Portable 16-lane byte vector (compiles to SSE2 on x86-64).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct P16(pub [u8; 16]);

impl VU8 for P16 {
    const W: usize = 16;
    #[inline(always)]
    unsafe fn splat(v: u8) -> Self {
        P16([v; 16])
    }
    #[inline(always)]
    unsafe fn loadu(p: *const u8) -> Self {
        P16(std::ptr::read_unaligned(p as *const [u8; 16]))
    }
    #[inline(always)]
    unsafe fn subs_i8(a: Self, b: Self) -> Self {
        let mut r = [0u8; 16];
        for i in 0..16 {
            r[i] = (a.0[i] as i8).saturating_sub(b.0[i] as i8) as u8;
        }
        P16(r)
    }
    #[inline(always)]
    unsafe fn subs_u8(a: Self, b: Self) -> Self {
        let mut r = [0u8; 16];
        for i in 0..16 {
            r[i] = a.0[i].saturating_sub(b.0[i]);
        }
        P16(r)
    }
    #[inline(always)]
    unsafe fn adds_u8(a: Self, b: Self) -> Self {
        let mut r = [0u8; 16];
        for i in 0..16 {
            r[i] = a.0[i].saturating_add(b.0[i]);
        }
        P16(r)
    }
    #[inline(always)]
    unsafe fn max_u8(a: Self, b: Self) -> Self {
        let mut r = [0u8; 16];
        for i in 0..16 {
            r[i] = a.0[i].max(b.0[i]);
        }
        P16(r)
    }
    #[inline(always)]
    unsafe fn hmax_u8(a: Self) -> u8 {
        *a.0.iter().max().unwrap()
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::VU8;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct A2(pub __m256i);
    #[derive(Clone, Copy)]
    pub struct A5(pub __m512i);

    impl VU8 for A2 {
        const W: usize = 32;
        #[inline(always)]
        unsafe fn splat(v: u8) -> Self {
            A2(_mm256_set1_epi8(v as i8))
        }
        #[inline(always)]
        unsafe fn loadu(p: *const u8) -> Self {
            A2(_mm256_loadu_si256(p as *const __m256i))
        }
        #[inline(always)]
        unsafe fn subs_i8(a: Self, b: Self) -> Self {
            A2(_mm256_subs_epi8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn subs_u8(a: Self, b: Self) -> Self {
            A2(_mm256_subs_epu8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn adds_u8(a: Self, b: Self) -> Self {
            A2(_mm256_adds_epu8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn max_u8(a: Self, b: Self) -> Self {
            A2(_mm256_max_epu8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn hmax_u8(a: Self) -> u8 {
            let x = _mm_max_epu8(_mm256_castsi256_si128(a.0), _mm256_extracti128_si256(a.0, 1));
            let x = _mm_max_epu8(x, _mm_srli_si128(x, 8));
            let x = _mm_max_epu8(x, _mm_srli_si128(x, 4));
            let x = _mm_max_epu8(x, _mm_srli_si128(x, 2));
            let x = _mm_max_epu8(x, _mm_srli_si128(x, 1));
            (_mm_cvtsi128_si32(x) & 0xff) as u8
        }
    }

    impl VU8 for A5 {
        const W: usize = 64;
        #[inline(always)]
        unsafe fn splat(v: u8) -> Self {
            A5(_mm512_set1_epi8(v as i8))
        }
        #[inline(always)]
        unsafe fn loadu(p: *const u8) -> Self {
            A5(_mm512_loadu_si512(p as *const _))
        }
        #[inline(always)]
        unsafe fn subs_i8(a: Self, b: Self) -> Self {
            A5(_mm512_subs_epi8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn subs_u8(a: Self, b: Self) -> Self {
            A5(_mm512_subs_epu8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn adds_u8(a: Self, b: Self) -> Self {
            A5(_mm512_adds_epu8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn max_u8(a: Self, b: Self) -> Self {
            A5(_mm512_max_epu8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn hmax_u8(a: Self) -> u8 {
            let lo = _mm512_castsi512_si256(a.0);
            let hi = _mm512_extracti64x4_epi64(a.0, 1);
            A2::hmax_u8(A2(_mm256_max_epu8(lo, hi)))
        }
    }
}

/// HMMER's impl_Init(): set MXCSR flush-to-zero and denormals-are-zero, so every SSE float and
/// double operation (including scalar math and libm results fed into it) flushes subnormals
/// exactly as C hmmsearch/hmmscan do. Threads created afterwards inherit MXCSR.
pub fn hmmer_fp_init() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut csr: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack));
        csr |= 0x8040; // FTZ (bit 15) | DAZ (bit 6)
        std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack, readonly));
    }
}

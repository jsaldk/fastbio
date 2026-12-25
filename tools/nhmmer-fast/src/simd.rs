//! Minimal SIMD abstraction with runtime CPUID dispatch: AVX-512BW -> AVX2 -> SSE2/portable.
//!
//! No `-C target-cpu=native` is ever used: the binary runs on any x86-64 node.

use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Isa {
    Portable = 1,
    Avx2 = 2,
    Avx512 = 3,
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

static CACHED_ISA: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
pub fn detect() -> Isa {
    match CACHED_ISA.load(Ordering::Relaxed) {
        1 => Isa::Portable,
        2 => Isa::Avx2,
        3 => Isa::Avx512,
        _ => detect_slow(),
    }
}

#[cold]
fn detect_slow() -> Isa {
    let isa = if let Ok(v) = std::env::var("NHMMER_FAST_ISA") {
        let want = match v.as_str() {
            "avx512" => Isa::Avx512,
            "avx2" => Isa::Avx2,
            "portable" | "sse2" | "scalar" => Isa::Portable,
            other => panic!("NHMMER_FAST_ISA={other}: expected avx512|avx2|portable"),
        };
        let have = hw();
        assert!(want <= have, "NHMMER_FAST_ISA={v} requested but CPU only supports {}", have.name());
        want
    } else {
        hw()
    };
    CACHED_ISA.store(isa as u8, Ordering::Relaxed);
    isa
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
    unsafe fn max_i8(a: Self, b: Self) -> Self;
    unsafe fn hmax_i8(a: Self) -> i8;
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
    #[inline(always)]
    unsafe fn max_i8(a: Self, b: Self) -> Self {
        let mut r = [0u8; 16];
        for i in 0..16 {
            r[i] = (a.0[i] as i8).max(b.0[i] as i8) as u8;
        }
        P16(r)
    }
    #[inline(always)]
    unsafe fn hmax_i8(a: Self) -> i8 {
        let mut m = -128i8;
        for i in 0..16 {
            let v = a.0[i] as i8;
            if v > m { m = v; }
        }
        m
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
        #[inline(always)]
        unsafe fn max_i8(a: Self, b: Self) -> Self {
            A2(_mm256_max_epi8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn hmax_i8(a: Self) -> i8 {
            let x = _mm_max_epi8(_mm256_castsi256_si128(a.0), _mm256_extracti128_si256(a.0, 1));
            let x = _mm_max_epi8(x, _mm_srli_si128(x, 8));
            let x = _mm_max_epi8(x, _mm_srli_si128(x, 4));
            let x = _mm_max_epi8(x, _mm_srli_si128(x, 2));
            let x = _mm_max_epi8(x, _mm_srli_si128(x, 1));
            (_mm_cvtsi128_si32(x) & 0xff) as u8 as i8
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
        #[inline(always)]
        unsafe fn max_i8(a: Self, b: Self) -> Self {
            A5(_mm512_max_epi8(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn hmax_i8(a: Self) -> i8 {
            let lo = _mm512_castsi512_si256(a.0);
            let hi = _mm512_extracti64x4_epi64(a.0, 1);
            A2::hmax_i8(A2(_mm256_max_epi8(lo, hi)))
        }
    }
}

pub fn malloc_tune() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_TRIM_THRESHOLD: i32 = -1;
        const M_MMAP_THRESHOLD: i32 = -3;
        mallopt(M_MMAP_THRESHOLD, 1 << 20);
        mallopt(M_TRIM_THRESHOLD, 8 << 20);
        if std::env::var_os("MALLOC_ARENA_MAX").is_none() {
            const M_ARENA_MAX: i32 = -8;
            mallopt(M_ARENA_MAX, 4);
        }
    }
}

pub fn hmmer_fp_init() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut csr: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack));
        csr |= 0x8040; // FTZ (bit 15) | DAZ (bit 6)
        std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack, readonly));
    }
}

pub fn fp_flush_on() -> bool {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut csr: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack));
        csr & 0x8040 == 0x8040
    }
    #[cfg(not(target_arch = "x86_64"))]
    true
}

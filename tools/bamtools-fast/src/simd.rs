#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SimdLevel {
    Scalar = 0,
    Avx2 = 1,
    Avx512 = 2,
}

extern "C" {
    fn bt_simd_detect() -> i32;
    fn bt_simd_stats_batch(
        flags: *const u16,
        mapqs: *const u8,
        n: usize,
        out: *mut u64,
        level: i32,
    );
    fn bt_simd_filter_batch(
        flags: *const u16,
        mapqs: *const u8,
        n: usize,
        req_bits: u16,
        exc_bits: u16,
        min_mapq: u8,
        max_mapq: u8,
        exact_mode: u8,
        exact_flag: u16,
        out_mask: *mut u8,
        level: i32,
    );
    fn bt_simd_decode_seq(packed: *const u8, len: usize, out: *mut u8, level: i32);
    fn bt_simd_encode_qual(qual: *const u8, len: usize, out: *mut u8, level: i32);
    fn bt_crc32(crc: u32, buf: *const u8, len: usize) -> u32;
}

impl SimdLevel {
    pub fn detect() -> Self {
        let v = unsafe { bt_simd_detect() };
        match v {
            2 => SimdLevel::Avx512,
            1 => SimdLevel::Avx2,
            _ => SimdLevel::Scalar,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::detect()),
            "avx512" | "avx-512" => {
                let det = Self::detect();
                if det == SimdLevel::Avx512 {
                    Ok(SimdLevel::Avx512)
                } else {
                    eprintln!("[bamtools-fast] warning: AVX-512 requested but unavailable on this CPU; falling back to {:?}", det);
                    Ok(det)
                }
            }
            "avx2" => {
                let det = Self::detect();
                if det == SimdLevel::Scalar {
                    eprintln!("[bamtools-fast] warning: AVX2 requested but unavailable on this CPU; falling back to Scalar");
                    Ok(SimdLevel::Scalar)
                } else {
                    Ok(SimdLevel::Avx2)
                }
            }
            "scalar" => Ok(SimdLevel::Scalar),
            other => Err(format!("invalid --simd value '{}' (expected auto|avx512|avx2|scalar)", other)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 => "avx512",
        }
    }
}

pub fn stats_batch(flags: &[u16], mapqs: &[u8], out: &mut [u64; 16], level: SimdLevel) {
    let n = flags.len().min(mapqs.len());
    if n == 0 {
        return;
    }
    unsafe {
        bt_simd_stats_batch(flags.as_ptr(), mapqs.as_ptr(), n, out.as_mut_ptr(), level as i32);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn filter_batch(
    flags: &[u16],
    mapqs: &[u8],
    req_bits: u16,
    exc_bits: u16,
    min_mapq: u8,
    max_mapq: u8,
    exact_flag: Option<u16>,
    out_mask: &mut [u8],
    level: SimdLevel,
) {
    let n = flags.len().min(mapqs.len()).min(out_mask.len());
    if n == 0 {
        return;
    }
    let (exact_mode, ef) = match exact_flag {
        Some(v) => (1u8, v),
        None => (0u8, 0u16),
    };
    unsafe {
        bt_simd_filter_batch(
            flags.as_ptr(),
            mapqs.as_ptr(),
            n,
            req_bits,
            exc_bits,
            min_mapq,
            max_mapq,
            exact_mode,
            ef,
            out_mask.as_mut_ptr(),
            level as i32,
        );
    }
}

pub fn decode_seq(packed: &[u8], len: usize, out: &mut Vec<u8>, level: SimdLevel) {
    out.resize(len, 0);
    if len == 0 {
        return;
    }
    debug_assert!(packed.len() >= (len + 1) / 2);
    unsafe {
        bt_simd_decode_seq(packed.as_ptr(), len, out.as_mut_ptr(), level as i32);
    }
}

pub fn encode_qual(qual: &[u8], out: &mut Vec<u8>, level: SimdLevel) {
    let len = qual.len();
    out.resize(len, 0);
    if len == 0 {
        return;
    }
    unsafe {
        bt_simd_encode_qual(qual.as_ptr(), len, out.as_mut_ptr(), level as i32);
    }
}

#[inline]
pub fn crc32(buf: &[u8]) -> u32 {
    unsafe { bt_crc32(0, buf.as_ptr(), buf.len()) }
}

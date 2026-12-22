//! Runtime CPU feature dispatch (AVX-512 -> AVX2 -> scalar).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Scalar,
    Avx2,
    Avx512,
}

pub fn level() -> Level {
    static L: std::sync::OnceLock<Level> = std::sync::OnceLock::new();
    *L.get_or_init(detect)
}

/// 2 = AVX-512, 1 = AVX2, 0 = scalar (C kernel argument)
pub fn c_level() -> i32 {
    match level() {
        Level::Avx512 => 2,
        Level::Avx2 => 1,
        Level::Scalar => 0,
    }
}

fn detect() -> Level {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var("CDHIT_FAST_SIMD").map(|v| v == "scalar").unwrap_or(false) {
            return Level::Scalar;
        }
        let force_avx2 = std::env::var("CDHIT_FAST_SIMD").map(|v| v == "avx2").unwrap_or(false);
        if !force_avx2 && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512dq") {
            return Level::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Level::Avx2;
        }
    }
    Level::Scalar
}

pub fn describe() -> String {
    format!("{:?}", level())
}

//! Safe Rust FFI bindings for C11 AVX-512 / AVX2 / scalar PSIPRED neural kernels.

use std::os::raw::c_int;

pub const TILE_B: usize = 16;
pub const MAX_BATCH_TILES: usize = 2;
pub const S1_EXT_IN: usize = 1475;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            _ => Err(format!(
                "Invalid --simd value '{s}' (expected auto|avx512|avx2|scalar)"
            )),
        }
    }

    pub fn resolve(self) -> Result<c_int, String> {
        let avail = detected_simd_level();
        match self {
            Self::Auto => Ok(avail),
            Self::Scalar => Ok(0),
            Self::Avx2 => {
                if avail >= 1 {
                    Ok(1)
                } else {
                    Err("AVX2 requested via --simd avx2 but CPU does not support AVX2".to_string())
                }
            }
            Self::Avx512 => {
                if avail >= 2 {
                    Ok(2)
                } else {
                    Err("AVX-512 requested via --simd avx512 but CPU does not support AVX-512"
                        .to_string())
                }
            }
        }
    }
}

extern "C" {
    fn psipred_simd_detect() -> c_int;
    fn psipred_stage1_tile(
        simd_mode: c_int,
        x_tile: *mut f32,
        w1: *const f32,
        b1: *const f32,
        w2: *const f32,
        b2: *const f32,
        w3: *const f32,
        b3: *const f32,
        h1_tile: *mut f32,
        h2_tile: *mut f32,
        out_tile: *mut f32,
    );
    fn psipred_stage1_batch(
        simd_mode: c_int,
        n_tiles: c_int,
        x_tiles: *mut f32,
        w1: *const f32,
        b1: *const f32,
        w2: *const f32,
        b2: *const f32,
        w3: *const f32,
        b3: *const f32,
        h1_tiles: *mut f32,
        h2_tile: *mut f32,
        out_tiles: *mut f32,
    );
    fn psipred_stage2_tile(
        simd_mode: c_int,
        x_tile: *const f32,
        w1: *const f32,
        b1: *const f32,
        w2: *const f32,
        b2: *const f32,
        h_tile: *mut f32,
        out_tile: *mut f32,
    );
}

pub fn detected_simd_level() -> c_int {
    unsafe { psipred_simd_detect() }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn stage1_tile(
    simd_level: c_int,
    x_tile: &mut [f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    w3: &[f32],
    b3: &[f32],
    h1_tile: &mut [f32],
    h2_tile: &mut [f32],
    out_tile: &mut [f32],
) {
    debug_assert!(x_tile.len() >= S1_EXT_IN * TILE_B);
    debug_assert!(h1_tile.len() >= 1215 * TILE_B);
    debug_assert!(h2_tile.len() >= 40 * TILE_B);
    debug_assert!(out_tile.len() >= 3 * TILE_B);
    unsafe {
        psipred_stage1_tile(
            simd_level,
            x_tile.as_mut_ptr(),
            w1.as_ptr(),
            b1.as_ptr(),
            w2.as_ptr(),
            b2.as_ptr(),
            w3.as_ptr(),
            b3.as_ptr(),
            h1_tile.as_mut_ptr(),
            h2_tile.as_mut_ptr(),
            out_tile.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn stage1_batch(
    simd_level: c_int,
    n_tiles: usize,
    x_tiles: &mut [f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    w3: &[f32],
    b3: &[f32],
    h1_tiles: &mut [f32],
    h2_tile: &mut [f32],
    out_tiles: &mut [f32],
) {
    debug_assert!((1..=MAX_BATCH_TILES).contains(&n_tiles));
    debug_assert!(x_tiles.len() >= n_tiles * S1_EXT_IN * TILE_B);
    debug_assert!(h1_tiles.len() >= n_tiles * 1215 * TILE_B);
    debug_assert!(h2_tile.len() >= 40 * TILE_B);
    debug_assert!(out_tiles.len() >= n_tiles * 3 * TILE_B);
    unsafe {
        psipred_stage1_batch(
            simd_level,
            n_tiles as c_int,
            x_tiles.as_mut_ptr(),
            w1.as_ptr(),
            b1.as_ptr(),
            w2.as_ptr(),
            b2.as_ptr(),
            w3.as_ptr(),
            b3.as_ptr(),
            h1_tiles.as_mut_ptr(),
            h2_tile.as_mut_ptr(),
            out_tiles.as_mut_ptr(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn stage2_tile(
    simd_level: c_int,
    x_tile: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    h_tile: &mut [f32],
    out_tile: &mut [f32],
) {
    debug_assert!(x_tile.len() >= 64 * TILE_B);
    debug_assert!(h_tile.len() >= 25 * TILE_B);
    debug_assert!(out_tile.len() >= 3 * TILE_B);
    unsafe {
        psipred_stage2_tile(
            simd_level,
            x_tile.as_ptr(),
            w1.as_ptr(),
            b1.as_ptr(),
            w2.as_ptr(),
            b2.as_ptr(),
            h_tile.as_mut_ptr(),
            out_tile.as_mut_ptr(),
        );
    }
}

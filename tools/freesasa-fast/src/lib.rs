//! freesasa-fast: Clean-room, zero-dependency Rust + C SIMD (AVX-512 / AVX2 / scalar)
//! native drop-in reimplementation of FreeSASA 2.2.1.

pub mod backend;
pub mod classifier;
pub mod grid;
pub mod output;
pub mod pdb;
pub mod sasa;

use crate::backend::ComputeBackend;
use crate::classifier::ClassifierKind;
use crate::pdb::{parse_pdb_file, ParseOptions};
use crate::sasa::{calc_coords, calc_structure, Algorithm, Parameters};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::slice;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// C ABI: return NUL-terminated version string.
#[no_mangle]
pub extern "C" fn freesasa_fast_version() -> *const c_char {
    static VER: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
    VER.as_ptr() as *const c_char
}

/// C ABI: return detected SIMD ISA name ("avx512f", "avx2+fma", or "scalar").
#[no_mangle]
pub extern "C" fn freesasa_fast_isa_name() -> *const c_char {
    unsafe { crate::backend::freesasa_simd_isa_name() }
}

/// C ABI: compute SASA from flat coordinate arrays.
///
/// - `xyz`: interleaved `[x0, y0, z0, x1, y1, z1, ...]` of length `3 * n_atoms`
/// - `radii`: van der Waals radii of length `n_atoms`
/// - `algorithm`: `0` = Lee & Richards, `1` = Shrake & Rupley
/// - `probe_radius`: solvent probe radius in Angstrom (default 1.4)
/// - `resolution`: `n_slices` (LR, default 20) or `n_points` (SR, default 100)
/// - `n_threads`: thread count (`<= 1` for single-threaded)
/// - `out_atom_areas`: optional caller buffer of length `n_atoms` (may be NULL)
/// - `out_total`: optional pointer to receive total SASA (may be NULL)
///
/// Returns `0` on success, non-zero on invalid arguments.
///
/// # Safety
///
/// - `xyz` must be valid for reads of `3 * n_atoms` `f64` elements when `n_atoms > 0`.
/// - `radii` must be valid for reads of `n_atoms` `f64` elements when `n_atoms > 0`.
/// - `out_atom_areas`, if non-null, must be valid for writes of `n_atoms` `f64` elements.
/// - `out_total`, if non-null, must be valid for writes of one `f64`.
#[no_mangle]
pub unsafe extern "C" fn freesasa_fast_calc_coord(
    n_atoms: usize,
    xyz: *const f64,
    radii: *const f64,
    algorithm: c_int,
    probe_radius: f64,
    resolution: c_int,
    n_threads: c_int,
    out_atom_areas: *mut f64,
    out_total: *mut f64,
) -> c_int {
    if n_atoms == 0 {
        if !out_total.is_null() {
            *out_total = 0.0;
        }
        return 0;
    }
    if xyz.is_null() || radii.is_null() || probe_radius < 0.0 || resolution <= 0 {
        return -1;
    }

    let xyz_s = slice::from_raw_parts(xyz, n_atoms * 3);
    let rad_s = slice::from_raw_parts(radii, n_atoms);

    let mut x = Vec::with_capacity(n_atoms);
    let mut y = Vec::with_capacity(n_atoms);
    let mut z = Vec::with_capacity(n_atoms);
    for i in 0..n_atoms {
        x.push(xyz_s[3 * i]);
        y.push(xyz_s[3 * i + 1]);
        z.push(xyz_s[3 * i + 2]);
    }

    let alg = if algorithm == 1 {
        Algorithm::ShrakeRupley
    } else {
        Algorithm::LeeRichards
    };

    let params = Parameters {
        algorithm: alg,
        probe_radius,
        n_slices: if alg == Algorithm::LeeRichards {
            resolution as usize
        } else {
            20
        },
        n_points: if alg == Algorithm::ShrakeRupley {
            resolution as usize
        } else {
            100
        },
        n_threads: n_threads.max(1) as usize,
        backend: ComputeBackend::default(),
    };

    let areas = calc_coords(&x, &y, &z, rad_s, &params);
    let total: f64 = areas.iter().sum();

    if !out_atom_areas.is_null() {
        let out_s = slice::from_raw_parts_mut(out_atom_areas, n_atoms);
        out_s.copy_from_slice(&areas);
    }
    if !out_total.is_null() {
        *out_total = total;
    }
    0
}

/// C ABI summary struct for `freesasa_fast_calc_pdb`.
#[repr(C)]
pub struct FreeSasaSummary {
    pub n_atoms: usize,
    pub n_residues: usize,
    pub total: f64,
    pub polar: f64,
    pub apolar: f64,
    pub unknown: f64,
    pub main_chain: f64,
    pub side_chain: f64,
}

/// C ABI: parse a PDB file and compute SASA summary (ProtOr/NACCESS/OONS).
///
/// - `classifier`: `0` = ProtOr, `1` = NACCESS, `2` = OONS
/// - `algorithm`: `0` = Lee & Richards, `1` = Shrake & Rupley
/// - `hetatm`, `hydrogen`: `0` = false, non-zero = true
///
/// # Safety
///
/// - `pdb_path` must be a valid NUL-terminated C string.
/// - `out_summary` must be a valid non-null pointer aligned for `FreeSasaSummary`.
#[no_mangle]
pub unsafe extern "C" fn freesasa_fast_calc_pdb(
    pdb_path: *const c_char,
    algorithm: c_int,
    probe_radius: f64,
    resolution: c_int,
    n_threads: c_int,
    classifier: c_int,
    hetatm: c_int,
    hydrogen: c_int,
    out_summary: *mut FreeSasaSummary,
) -> c_int {
    if pdb_path.is_null() || out_summary.is_null() || probe_radius < 0.0 || resolution <= 0 {
        return -1;
    }
    let path_str = match CStr::from_ptr(pdb_path).to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };

    let clf = match classifier {
        1 => ClassifierKind::Naccess,
        2 => ClassifierKind::Oons,
        _ => ClassifierKind::ProtOr,
    };
    let alg = if algorithm == 1 {
        Algorithm::ShrakeRupley
    } else {
        Algorithm::LeeRichards
    };

    let opts = ParseOptions {
        hetatm: hetatm != 0,
        hydrogen: hydrogen != 0,
        classifier: clf,
        ..ParseOptions::default()
    };
    let structures = match parse_pdb_file(Path::new(path_str), &opts) {
        Ok(v) if !v.is_empty() => v,
        _ => return -3,
    };

    let params = Parameters {
        algorithm: alg,
        probe_radius,
        n_slices: if alg == Algorithm::LeeRichards {
            resolution as usize
        } else {
            20
        },
        n_points: if alg == Algorithm::ShrakeRupley {
            resolution as usize
        } else {
            100
        },
        n_threads: n_threads.max(1) as usize,
        backend: ComputeBackend::default(),
    };

    let st = &structures[0];
    let res = calc_structure(st, &params, clf);
    *out_summary = FreeSasaSummary {
        n_atoms: st.n_atoms(),
        n_residues: st.residues.len(),
        total: res.classes.total,
        polar: res.classes.polar,
        apolar: res.classes.apolar,
        unknown: res.classes.unknown,
        main_chain: res.classes.main_chain,
        side_chain: res.classes.side_chain,
    };
    0
}

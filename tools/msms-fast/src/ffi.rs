//! Safe Rust FFI bindings to the C11 scalar / AVX2 / AVX-512 geometry core.

pub const MSMS_SIMD_AUTO: i32 = 0;
pub const MSMS_SIMD_SCALAR: i32 = 1;
pub const MSMS_SIMD_AVX2: i32 = 2;
pub const MSMS_SIMD_AVX512: i32 = 3;
#[allow(dead_code)]
pub const MSMS_MAX_ARCS_PER_PAIR: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MsmsExposedArc {
    pub i: i32,
    pub j: i32,
    pub k0: i32,
    pub k1: i32,
    pub theta0: f64,
    pub theta1: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MsmsArcGeom {
    pub mx: f64,
    pub my: f64,
    pub mz: f64,
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub e1x: f64,
    pub e1y: f64,
    pub e1z: f64,
    pub e2x: f64,
    pub e2y: f64,
    pub e2z: f64,
    pub rho: f64,
    pub theta0: f64,
    pub theta1: f64,
    pub atom_i: i32,
    pub atom_j: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MsmsProbeGeom {
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub a0: i32,
    pub a1: i32,
    pub a2: i32,
    pub _pad: i32,
}

#[repr(C)]
pub struct MsmsSdfContext {
    pub n_atoms: i32,
    pub ax: *const f64,
    pub ay: *const f64,
    pub az: *const f64,
    pub ar: *const f64,
    pub ar_exp: *const f64,
    pub nbr_off: *const i32,
    pub nbr_idx: *const i32,

    pub rp: f64,

    pub probes: *const MsmsProbeGeom,
    pub probe_cell_off: *const i32,
    pub probe_cell_idx: *const i32,
    pub p_ox: f64,
    pub p_oy: f64,
    pub p_oz: f64,
    pub p_inv_cell: f64,
    pub p_nx: i32,
    pub p_ny: i32,
    pub p_nz: i32,

    pub arcs: *const MsmsArcGeom,
    pub arc_cell_off: *const i32,
    pub arc_cell_idx: *const i32,
    pub a_ox: f64,
    pub a_oy: f64,
    pub a_oz: f64,
    pub a_inv_cell: f64,
    pub a_nx: i32,
    pub a_ny: i32,
    pub a_nz: i32,

    pub ea_cell_off: *const i32,
    pub ea_cell_idx: *const i32,
    pub e_ox: f64,
    pub e_oy: f64,
    pub e_oz: f64,
    pub e_inv_cell: f64,
    pub e_nx: i32,
    pub e_ny: i32,
    pub e_nz: i32,
}

#[repr(C)]
pub struct MsmsSdfSoaContext {
    pub n_atoms: i32,
    pub ax: *const f64,
    pub ay: *const f64,
    pub az: *const f64,
    pub ar: *const f64,
    pub ar_exp: *const f64,
    pub atom_xyzt: *const f64,
    pub nbr_off: *const i32,
    pub nbr_idx: *const i32,

    pub rp: f64,
    pub max_rexp_pad2: f64,

    pub p_px: *const f64,
    pub p_py: *const f64,
    pub p_pz: *const f64,
    pub p_a0: *const i32,
    pub p_a1: *const i32,
    pub p_a2: *const i32,
    pub probe_cell_off: *const i32,
    pub p_ox: f64,
    pub p_oy: f64,
    pub p_oz: f64,
    pub p_inv_cell: f64,
    pub p_nx: i32,
    pub p_ny: i32,
    pub p_nz: i32,

    pub a_mx: *const f64,
    pub a_my: *const f64,
    pub a_mz: *const f64,
    pub a_ax: *const f64,
    pub a_ay: *const f64,
    pub a_az: *const f64,
    pub a_e1x: *const f64,
    pub a_e1y: *const f64,
    pub a_e1z: *const f64,
    pub a_e2x: *const f64,
    pub a_e2y: *const f64,
    pub a_e2z: *const f64,
    pub a_rho: *const f64,
    pub a_theta0: *const f64,
    pub a_theta1: *const f64,
    pub a_bsph: *const f32,
    pub a_atom_i: *const i32,
    pub a_atom_j: *const i32,
    pub arc_cell_off: *const i32,
    pub arc_cell_idx: *const i32,
    pub a_ox: f64,
    pub a_oy: f64,
    pub a_oz: f64,
    pub a_inv_cell: f64,
    pub a_nx: i32,
    pub a_ny: i32,
    pub a_nz: i32,

    pub ea_x: *const f64,
    pub ea_y: *const f64,
    pub ea_z: *const f64,
    pub ea_rexp: *const f64,
    pub ea_rexp2: *const f64,
    pub ea_orig: *const i32,
    pub ea_cell_off: *const i32,
    pub e_ox: f64,
    pub e_oy: f64,
    pub e_oz: f64,
    pub e_inv_cell: f64,
    pub e_nx: i32,
    pub e_ny: i32,
    pub e_nz: i32,
}

unsafe impl Sync for MsmsSdfSoaContext {}

unsafe impl Sync for MsmsSdfContext {}

extern "C" {
    pub fn msms_resolve_simd(requested: i32) -> i32;

    #[allow(dead_code)]
    pub fn msms_find_neighbors_range(
        ax: *const f64,
        ay: *const f64,
        az: *const f64,
        ar_exp: *const f64,
        buried: *const u8,
        cell_off: *const i32,
        cell_idx: *const i32,
        ox: f64,
        oy: f64,
        oz: f64,
        inv_cell: f64,
        nx: i32,
        ny: i32,
        nz: i32,
        atom_lo: i32,
        atom_hi: i32,
        simd_mode: i32,
        out_counts: *mut i32,
        out_nbrs: *mut i32,
        write_off: *const i32,
    );

    pub fn msms_find_neighbors_soa_range(
        ax: *const f64,
        ay: *const f64,
        az: *const f64,
        ar_exp: *const f64,
        buried: *const u8,
        ux: *const f64,
        uy: *const f64,
        uz: *const f64,
        ur_exp: *const f64,
        uorig: *const i32,
        cell_off: *const i32,
        ox: f64,
        oy: f64,
        oz: f64,
        inv_cell: f64,
        nx: i32,
        ny: i32,
        nz: i32,
        atom_lo: i32,
        atom_hi: i32,
        simd_mode: i32,
        out_counts: *mut i32,
        out_nbrs: *mut i32,
        out_cap: i32,
    ) -> i32;

    pub fn msms_eval_pairs_compact(
        pair_i: *const i32,
        pair_j: *const i32,
        pair_lo: i32,
        pair_hi: i32,
        ax: *const f64,
        ay: *const f64,
        az: *const f64,
        ar_exp: *const f64,
        atom_xyzr: *const f64,
        nbr_off: *const i32,
        nbr_idx: *const i32,
        simd_mode: i32,
        out_arcs: *mut MsmsExposedArc,
        out_cap: i32,
    ) -> i32;

    #[allow(dead_code)]
    pub fn msms_eval_sdf_range(
        ctx: *const MsmsSdfContext,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        lo: i32,
        hi: i32,
        simd_mode: i32,
        out_phi: *mut f64,
    );

    #[allow(dead_code)]
    pub fn msms_project_vertices_range(
        ctx: *const MsmsSdfContext,
        v0x: *const f64,
        v0y: *const f64,
        v0z: *const f64,
        max_disp: f64,
        lo: i32,
        hi: i32,
        simd_mode: i32,
        out_vx: *mut f64,
        out_vy: *mut f64,
        out_vz: *mut f64,
        out_nx: *mut f64,
        out_ny: *mut f64,
        out_nz: *mut f64,
        out_type: *mut i32,
        out_atom: *mut i32,
    );

    pub fn msms_eval_sdf_soa_range(
        ctx: *const MsmsSdfSoaContext,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        lo: i32,
        hi: i32,
        simd_mode: i32,
        out_phi: *mut f64,
    );

    pub fn msms_project_vertices_soa_range(
        ctx: *const MsmsSdfSoaContext,
        v0x: *const f64,
        v0y: *const f64,
        v0z: *const f64,
        max_disp: f64,
        lo: i32,
        hi: i32,
        simd_mode: i32,
        out_vx: *mut f64,
        out_vy: *mut f64,
        out_vz: *mut f64,
        out_nx: *mut f64,
        out_ny: *mut f64,
        out_nz: *mut f64,
        out_type: *mut i32,
        out_atom: *mut i32,
    );
}

pub fn simd_name(mode: i32) -> &'static str {
    match unsafe { msms_resolve_simd(mode) } {
        MSMS_SIMD_AVX512 => "avx512",
        MSMS_SIMD_AVX2 => "avx2",
        _ => "scalar",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_arc_equal_start_tiebreak_matches_scalar_and_simd() {
        let probe = 1.5f64;
        let coords = [
            (-1.5f64, 0.0f64, 0.0f64, 1.0f64),
            (1.5, 0.0, 0.0, 1.0),
            (0.0, 3.0, -2.0, 1.5),
            (0.0, 1.5, 0.0, 1.0),
        ];
        let ax: Vec<f64> = coords.iter().map(|c| c.0).collect();
        let ay: Vec<f64> = coords.iter().map(|c| c.1).collect();
        let az: Vec<f64> = coords.iter().map(|c| c.2).collect();
        let ar_exp: Vec<f64> = coords.iter().map(|c| c.3 + probe).collect();
        let mut atom_xyzr = Vec::with_capacity(coords.len() * 4);
        for &(x, y, z, r) in &coords {
            atom_xyzr.extend_from_slice(&[x, y, z, r + probe]);
        }

        // Complete neighbor lists for all 4 atoms (each atom lists the other 3 in ascending order).
        let nbr_off: Vec<i32> = vec![0, 3, 6, 9, 12];
        let nbr_idx: Vec<i32> = vec![1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2];
        let pair_i: Vec<i32> = vec![0, 0, 0, 1, 1, 2];
        let pair_j: Vec<i32> = vec![1, 2, 3, 2, 3, 3];

        let eval = |mode: i32| -> Vec<MsmsExposedArc> {
            let mut out = vec![
                MsmsExposedArc {
                    i: 0,
                    j: 0,
                    k0: 0,
                    k1: 0,
                    theta0: 0.0,
                    theta1: 0.0,
                };
                64
            ];
            let n = unsafe {
                msms_eval_pairs_compact(
                    pair_i.as_ptr(),
                    pair_j.as_ptr(),
                    0,
                    pair_i.len() as i32,
                    ax.as_ptr(),
                    ay.as_ptr(),
                    az.as_ptr(),
                    ar_exp.as_ptr(),
                    atom_xyzr.as_ptr(),
                    nbr_off.as_ptr(),
                    nbr_idx.as_ptr(),
                    mode,
                    out.as_mut_ptr(),
                    out.len() as i32,
                )
            };
            assert!(n > 0);
            out.truncate(n as usize);
            out
        };

        let ref_arcs = eval(MSMS_SIMD_SCALAR);
        let pair01: Vec<&MsmsExposedArc> = ref_arcs.iter().filter(|a| a.i == 0 && a.j == 1).collect();
        assert!(!pair01.is_empty(), "expected exposed arc for pair (0,1)");
        assert!(
            pair01.iter().any(|a| a.k1 == 3),
            "expected wider blocker 3 selected for pair (0,1), got {:?}",
            pair01
        );

        for mode in [MSMS_SIMD_AVX2, MSMS_SIMD_AVX512, MSMS_SIMD_AUTO] {
            let got = eval(mode);
            assert_eq!(got.len(), ref_arcs.len(), "arc count mismatch for mode {mode}");
            for (a, b) in got.iter().zip(ref_arcs.iter()) {
                assert_eq!(a.i, b.i, "i mismatch mode {mode}");
                assert_eq!(a.j, b.j, "j mismatch mode {mode}");
                assert_eq!(a.k0, b.k0, "k0 mismatch mode {mode}: {:?} vs {:?}", a, b);
                assert_eq!(a.k1, b.k1, "k1 mismatch mode {mode}: {:?} vs {:?}", a, b);
                assert!((a.theta0 - b.theta0).abs() <= 1e-12, "theta0 mismatch mode {mode}");
                assert!((a.theta1 - b.theta1).abs() <= 1e-12, "theta1 mismatch mode {mode}");
            }
        }
    }
}

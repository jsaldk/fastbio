//! Lee & Richards (LR) and Shrake & Rupley (SR) SASA computation engines
//! backed by flat spatial cell grids, C AVX-512/AVX2 SIMD chunk kernels, and
//! lock-free multi-threading via `std::thread::scope`.

use crate::backend::{freesasa_lr_chunk, freesasa_sr_chunk, ComputeBackend, FreeSasaGridC};
use crate::classifier::{rsa_reference, AtomClass, ClassifierKind};
use crate::grid::SpatialGrid;
use crate::pdb::Structure;
use std::f64::consts::PI;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    LeeRichards,
    ShrakeRupley,
}

impl Algorithm {
    pub fn name(self) -> &'static str {
        match self {
            Algorithm::LeeRichards => "Lee & Richards",
            Algorithm::ShrakeRupley => "Shrake & Rupley",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Parameters {
    pub algorithm: Algorithm,
    pub probe_radius: f64,
    pub n_slices: usize,
    pub n_points: usize,
    pub n_threads: usize,
    pub backend: ComputeBackend,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            algorithm: Algorithm::LeeRichards,
            probe_radius: 1.4,
            n_slices: 20,
            n_points: 100,
            n_threads: 1,
            backend: ComputeBackend::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ClassTotals {
    pub total: f64,
    pub apolar: f64,
    pub polar: f64,
    pub unknown: f64,
    pub main_chain: f64,
    pub side_chain: f64,
}

#[derive(Debug, Clone)]
pub struct ResidueArea {
    pub res_name: [u8; 3],
    pub chain: u8,
    pub res_num: [u8; 5],
    pub total: f64,
    pub main_chain: f64,
    pub side_chain: f64,
    pub polar: f64,
    pub apolar: f64,
    pub rel_total: Option<f64>,
    pub rel_main_chain: Option<f64>,
    pub rel_side_chain: Option<f64>,
    pub rel_polar: Option<f64>,
    pub rel_apolar: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ChainArea {
    pub chain: u8,
    pub total: f64,
    pub polar: f64,
    pub apolar: f64,
}

#[derive(Debug, Clone)]
pub struct SasaResult {
    pub atom_areas: Vec<f64>,
    pub total: f64,
    pub classes: ClassTotals,
    pub residues: Vec<ResidueArea>,
    pub chains: Vec<ChainArea>,
}

struct GoldenSphere {
    n_points: usize,
    px: Vec<f64>,
    py: Vec<f64>,
    pz: Vec<f64>,
    px32: Vec<f32>,
    py32: Vec<f32>,
    pz32: Vec<f32>,
}

impl GoldenSphere {
    fn new(n_points: usize) -> Self {
        // Pad to multiple of 32 for 32-wide AVX-512 / 16-wide AVX2 loads
        let pad = (n_points + 31) & !31;
        let mut px = vec![0.0_f64; pad];
        let mut py = vec![0.0_f64; pad];
        let mut pz = vec![0.0_f64; pad];
        let mut px32 = vec![0.0_f32; pad];
        let mut py32 = vec![0.0_f32; pad];
        let mut pz32 = vec![0.0_f32; pad];

        let dlong = PI * (3.0 - 5.0_f64.sqrt());
        let dz = 2.0 / (n_points as f64);
        let mut lon = 0.0_f64;
        let mut z = 1.0 - 0.5 * dz;
        for k in 0..n_points {
            let r = (1.0 - z * z).max(0.0).sqrt();
            let x = lon.cos() * r;
            let y = lon.sin() * r;
            px[k] = x;
            py[k] = y;
            pz[k] = z;
            px32[k] = x as f32;
            py32[k] = y as f32;
            pz32[k] = z as f32;
            z -= dz;
            lon += dlong;
        }
        Self {
            n_points,
            px,
            py,
            pz,
            px32,
            py32,
            pz32,
        }
    }
}

struct SliceTable {
    n_slices: usize,
    z_unit: Vec<f64>,
    r_unit: Vec<f64>,
    z_unit32: Vec<f32>,
    r_unit32: Vec<f32>,
}

impl SliceTable {
    fn new(n_slices: usize) -> Self {
        let mut z_unit = Vec::with_capacity(n_slices);
        let mut r_unit = Vec::with_capacity(n_slices);
        let mut z_unit32 = Vec::with_capacity(n_slices);
        let mut r_unit32 = Vec::with_capacity(n_slices);
        let inv_n = 1.0 / (n_slices as f64);
        for s in 0..n_slices {
            let zu = -1.0 + (2.0 * (s as f64) + 1.0) * inv_n;
            let ru = (1.0 - zu * zu).max(0.0).sqrt();
            z_unit.push(zu);
            r_unit.push(ru);
            z_unit32.push(zu as f32);
            r_unit32.push(ru as f32);
        }
        Self {
            n_slices,
            z_unit,
            r_unit,
            z_unit32,
            r_unit32,
        }
    }
}

/// Core coordinate-based SASA computation returning per-atom areas.
pub fn calc_coords(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    radii: &[f64],
    params: &Parameters,
) -> Vec<f64> {
    let n = x.len();
    assert_eq!(y.len(), n);
    assert_eq!(z.len(), n);
    assert_eq!(radii.len(), n);

    if n == 0 {
        return Vec::new();
    }

    let probe = params.probe_radius;
    let mut r_exp = Vec::with_capacity(n);
    for &r in radii {
        if r > 0.0 {
            r_exp.push(r + probe);
        } else {
            r_exp.push(0.0);
        }
    }

    let grid = SpatialGrid::build(x, y, z, &r_exp);
    let grid_c = FreeSasaGridC {
        nx: grid.nx as c_int,
        ny: grid.ny as c_int,
        nz: grid.nz as c_int,
        n_atoms: n as c_int,
        cell_start: grid.cell_start.as_ptr(),
        cell_end: grid.cell_end.as_ptr(),
        slot_cx: grid.slot_cx.as_ptr(),
        slot_cy: grid.slot_cy.as_ptr(),
        slot_cz: grid.slot_cz.as_ptr(),
        sx: grid.sx.as_ptr(),
        sy: grid.sy.as_ptr(),
        sz: grid.sz.as_ptr(),
        sr: grid.sr.as_ptr(),
        sr2: grid.sr2.as_ptr(),
        sx32: grid.sx32.as_ptr(),
        sy32: grid.sy32.as_ptr(),
        sz32: grid.sz32.as_ptr(),
        sr32: grid.sr32.as_ptr(),
        sr2_32: grid.sr2_32.as_ptr(),
    };

    let isa_override = match params.backend {
        ComputeBackend::CpuSimd(isa) => isa.as_override_code(),
    };

    let n_threads = params.n_threads.max(1);
    let mut sorted_areas = vec![0.0_f64; n];

    match params.algorithm {
        Algorithm::ShrakeRupley => {
            let sphere = GoldenSphere::new(params.n_points.max(1));
            if n_threads == 1 || n < 64 {
                unsafe {
                    freesasa_sr_chunk(
                        &grid_c,
                        0,
                        n as c_int,
                        sphere.n_points as c_int,
                        sphere.px.as_ptr(),
                        sphere.py.as_ptr(),
                        sphere.pz.as_ptr(),
                        sphere.px32.as_ptr(),
                        sphere.py32.as_ptr(),
                        sphere.pz32.as_ptr(),
                        sorted_areas.as_mut_ptr(),
                        isa_override,
                    );
                }
            } else {
                let workers = n_threads.min(n.div_ceil(64));
                let next_idx = AtomicUsize::new(0);
                let out_ptr = sorted_areas.as_mut_ptr() as usize;
                let chunk = 64usize;
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let gc = &grid_c;
                        let sp = &sphere;
                        let counter = &next_idx;
                        scope.spawn(move || {
                            let base = out_ptr as *mut f64;
                            loop {
                                let start = counter.fetch_add(chunk, Ordering::Relaxed);
                                if start >= n {
                                    break;
                                }
                                let end = (start + chunk).min(n);
                                unsafe {
                                    freesasa_sr_chunk(
                                        gc,
                                        start as c_int,
                                        end as c_int,
                                        sp.n_points as c_int,
                                        sp.px.as_ptr(),
                                        sp.py.as_ptr(),
                                        sp.pz.as_ptr(),
                                        sp.px32.as_ptr(),
                                        sp.py32.as_ptr(),
                                        sp.pz32.as_ptr(),
                                        base,
                                        isa_override,
                                    );
                                }
                            }
                        });
                    }
                });
            }
        }
        Algorithm::LeeRichards => {
            let slices = SliceTable::new(params.n_slices.max(1));
            if n_threads == 1 || n < 64 {
                unsafe {
                    freesasa_lr_chunk(
                        &grid_c,
                        0,
                        n as c_int,
                        slices.n_slices as c_int,
                        slices.z_unit.as_ptr(),
                        slices.r_unit.as_ptr(),
                        slices.z_unit32.as_ptr(),
                        slices.r_unit32.as_ptr(),
                        sorted_areas.as_mut_ptr(),
                        isa_override,
                    );
                }
            } else {
                let workers = n_threads.min(n.div_ceil(64));
                let next_idx = AtomicUsize::new(0);
                let out_ptr = sorted_areas.as_mut_ptr() as usize;
                let chunk = 64usize;
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let gc = &grid_c;
                        let sl = &slices;
                        let counter = &next_idx;
                        scope.spawn(move || {
                            let base = out_ptr as *mut f64;
                            loop {
                                let start = counter.fetch_add(chunk, Ordering::Relaxed);
                                if start >= n {
                                    break;
                                }
                                let end = (start + chunk).min(n);
                                unsafe {
                                    freesasa_lr_chunk(
                                        gc,
                                        start as c_int,
                                        end as c_int,
                                        sl.n_slices as c_int,
                                        sl.z_unit.as_ptr(),
                                        sl.r_unit.as_ptr(),
                                        sl.z_unit32.as_ptr(),
                                        sl.r_unit32.as_ptr(),
                                        base,
                                        isa_override,
                                    );
                                }
                            }
                        });
                    }
                });
            }
        }
    }

    // Scatter from cell-sorted order back to original atom indices
    let mut atom_areas = vec![0.0_f64; n];
    for slot in 0..n {
        atom_areas[grid.orig_idx[slot] as usize] = sorted_areas[slot];
    }
    atom_areas
}

/// Full SASA calculation on a parsed `Structure`, including class, residue,
/// RSA, and per-chain aggregations.
pub fn calc_structure(
    structure: &Structure,
    params: &Parameters,
    classifier: ClassifierKind,
) -> SasaResult {
    let atom_areas = calc_coords(
        &structure.x,
        &structure.y,
        &structure.z,
        &structure.radius,
        params,
    );

    let mut classes = ClassTotals::default();
    let mut chain_totals: Vec<ChainArea> = structure
        .chains
        .iter()
        .map(|&ch| ChainArea {
            chain: ch,
            total: 0.0,
            polar: 0.0,
            apolar: 0.0,
        })
        .collect();

    for (i, &area) in atom_areas.iter().enumerate() {
        let meta = &structure.atoms[i];
        classes.total += area;
        match meta.class {
            AtomClass::Apolar => classes.apolar += area,
            AtomClass::Polar => classes.polar += area,
            AtomClass::Unknown => classes.unknown += area,
        }
        if meta.is_mainchain {
            classes.main_chain += area;
        } else {
            classes.side_chain += area;
        }
        if let Some(ca) = chain_totals.iter_mut().find(|c| c.chain == meta.chain) {
            ca.total += area;
            match meta.class {
                AtomClass::Polar => ca.polar += area,
                AtomClass::Apolar => ca.apolar += area,
                AtomClass::Unknown => {}
            }
        }
    }

    let mut residues = Vec::with_capacity(structure.residues.len());
    for r in &structure.residues {
        let mut total = 0.0;
        let mut main_chain = 0.0;
        let mut side_chain = 0.0;
        let mut polar = 0.0;
        let mut apolar = 0.0;

        for (i, &a) in atom_areas
            .iter()
            .enumerate()
            .take(r.last_atom)
            .skip(r.first_atom)
        {
            let m = &structure.atoms[i];
            total += a;
            if m.is_mainchain {
                main_chain += a;
            } else {
                side_chain += a;
            }
            match m.class {
                AtomClass::Polar => polar += a,
                AtomClass::Apolar => apolar += a,
                AtomClass::Unknown => {}
            }
        }

        let res_trimmed = r.res_name_str().trim();
        let (rel_total, rel_main, rel_side, rel_pol, rel_apol) =
            if let Some(rf) = rsa_reference(classifier, res_trimmed) {
                (
                    if rf.total > 0.0 { Some(total / rf.total) } else { None },
                    if rf.main_chain > 0.0 { Some(main_chain / rf.main_chain) } else { None },
                    if rf.side_chain > 0.0 { Some(side_chain / rf.side_chain) } else { None },
                    if rf.polar > 0.0 { Some(polar / rf.polar) } else { None },
                    if rf.apolar > 0.0 { Some(apolar / rf.apolar) } else { None },
                )
            } else {
                (None, None, None, None, None)
            };

        residues.push(ResidueArea {
            res_name: r.res_name,
            chain: r.chain,
            res_num: r.res_num,
            total,
            main_chain,
            side_chain,
            polar,
            apolar,
            rel_total,
            rel_main_chain: rel_main,
            rel_side_chain: rel_side,
            rel_polar: rel_pol,
            rel_apolar: rel_apol,
        });
    }

    SasaResult {
        total: classes.total,
        atom_areas,
        classes,
        residues,
        chains: chain_totals,
    }
}

use crate::topology::{QmChargesData, Target, Topology};
use crate::trajectory::{Frame, Trajectory};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Exact physical constants matching FieldTools.py:
/// 1 Bohr = 0.529177249 Angstrom
/// 1 a.u. electric field = 5.14 * 1000 MV/cm
/// 1 a.u. energy = 2625.5 kJ/mol
const BOHR_TO_ANG: f64 = 0.529177249;
const AU_TO_MV_CM: f64 = 5140.0;
const AU_TO_KJ_MOL: f64 = 2625.5;
const K_FIELD: f64 = AU_TO_MV_CM * BOHR_TO_ANG * BOHR_TO_ANG;
const K_ENERGY: f64 = AU_TO_KJ_MOL * BOHR_TO_ANG;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp64,
    Fp32,
}

#[derive(Debug, Clone)]
pub struct ComponentSchema {
    /// Ordered component names: ["Total", "Protein", "Solvent", <solvent...>, <resname_resid...>]
    pub names: Vec<String>,
    /// For each component index >= 3, whether it is a solvent component.
    pub is_solvent_comp: Vec<bool>,
    /// Per-atom component index into `names` (always >= 3).
    pub atom_comp: Vec<usize>,
}

/// Contiguous non-excluded slice of atoms belonging to the same component.
#[derive(Debug, Clone, Copy)]
struct AtomRun {
    comp_idx: usize,
    start: usize,
    end: usize,
}

pub struct FieldResults {
    pub target_names: Vec<String>,
    pub component_names: Vec<String>,
    /// fields[target_idx][comp_idx][frame_idx]
    pub fields: Vec<Vec<Vec<f64>>>,
    /// energies[target_idx][comp_idx][frame_idx] (Some if energy_out requested)
    pub energies: Option<Vec<Vec<Vec<f64>>>>,
}

pub fn build_component_schema(topo: &Topology, solvent_list: &[String]) -> ComponentSchema {
    let mut names: Vec<String> = Vec::new();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut is_solvent_comp: Vec<bool> = Vec::new();

    for &fixed in &["Total", "Protein", "Solvent"] {
        let idx = names.len();
        names.push(fixed.to_string());
        name_to_idx.insert(fixed.to_string(), idx);
        is_solvent_comp.push(false);
    }

    let mut solvent_set: HashMap<&str, usize> = HashMap::new();
    for s in solvent_list {
        let idx = *name_to_idx.entry(s.clone()).or_insert_with(|| {
            let i = names.len();
            names.push(s.clone());
            is_solvent_comp.push(true);
            i
        });
        solvent_set.insert(s.as_str(), idx);
    }

    let n_atoms = topo.n_atoms();
    let mut atom_comp = Vec::with_capacity(n_atoms);
    for a in 0..n_atoms {
        let rname = topo.res_names[a].as_str();
        if let Some(&sidx) = solvent_set.get(rname) {
            atom_comp.push(sidx);
        } else {
            let key = format!("{}_{}", rname, topo.res_ids[a]);
            let idx = *name_to_idx.entry(key.clone()).or_insert_with(|| {
                let i = names.len();
                names.push(key);
                is_solvent_comp.push(false);
                i
            });
            atom_comp.push(idx);
        }
    }

    ComponentSchema {
        names,
        is_solvent_comp,
        atom_comp,
    }
}

/// Pre-build branchless contiguous runs of included atoms per component for a target.
fn build_target_runs(schema: &ComponentSchema, excluded: &[bool]) -> Vec<AtomRun> {
    let n = excluded.len();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        if excluded[i] {
            i += 1;
            continue;
        }
        let comp = schema.atom_comp[i];
        let start = i;
        i += 1;
        while i < n && !excluded[i] && schema.atom_comp[i] == comp {
            i += 1;
        }
        runs.push(AtomRun {
            comp_idx: comp,
            start,
            end: i,
        });
    }
    runs
}

// ============================================================================
// Runtime-dispatched SIMD inner kernels (AVX-512 / AVX2+FMA / Scalar)
// ============================================================================

#[inline(always)]
fn point_run_scalar_fp64(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f64],
    tx: f64,
    ty: f64,
    tz: f64,
    calc_energy: bool,
    target_q: f64,
) -> (f64, f64) {
    let mut sum_f = 0.0f64;
    let mut sum_e = 0.0f64;
    let n = xs.len();
    if !calc_energy {
        for i in 0..n {
            let dx = (xs[i] as f64) - tx;
            let dy = (ys[i] as f64) - ty;
            let dz = (zs[i] as f64) - tz;
            let r2 = dx * dx + dy * dy + dz * dz;
            sum_f += qs[i] / r2;
        }
        (-K_FIELD * sum_f, 0.0)
    } else {
        for i in 0..n {
            let dx = (xs[i] as f64) - tx;
            let dy = (ys[i] as f64) - ty;
            let dz = (zs[i] as f64) - tz;
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt();
            let q = qs[i];
            sum_f += q / r2;
            sum_e += q / r;
        }
        (-K_FIELD * sum_f, K_ENERGY * target_q * sum_e)
    }
}

#[inline(always)]
fn vector_run_scalar_fp64(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f64],
    tx: f64,
    ty: f64,
    tz: f64,
    vx: f64,
    vy: f64,
    vz: f64,
) -> f64 {
    let mut sum_f = 0.0f64;
    let n = xs.len();
    for i in 0..n {
        let dx = (xs[i] as f64) - tx;
        let dy = (ys[i] as f64) - ty;
        let dz = (zs[i] as f64) - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * vx + dy * vy + dz * vz;
        sum_f += qs[i] * dot / (r2 * r);
    }
    -K_FIELD * sum_f
}

#[inline(always)]
fn point_run_scalar_fp32(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f32],
    tx: f32,
    ty: f32,
    tz: f32,
    calc_energy: bool,
    target_q: f64,
) -> (f64, f64) {
    let mut sum_f = 0.0f64;
    let mut sum_e = 0.0f64;
    let n = xs.len();
    if !calc_energy {
        for i in 0..n {
            let dx = xs[i] - tx;
            let dy = ys[i] - ty;
            let dz = zs[i] - tz;
            let r2 = dx * dx + dy * dy + dz * dz;
            sum_f += (qs[i] / r2) as f64;
        }
        (-K_FIELD * sum_f, 0.0)
    } else {
        for i in 0..n {
            let dx = xs[i] - tx;
            let dy = ys[i] - ty;
            let dz = zs[i] - tz;
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt();
            let q = qs[i];
            sum_f += (q / r2) as f64;
            sum_e += (q / r) as f64;
        }
        (-K_FIELD * sum_f, K_ENERGY * target_q * sum_e)
    }
}

#[inline(always)]
fn vector_run_scalar_fp32(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f32],
    tx: f32,
    ty: f32,
    tz: f32,
    vx: f32,
    vy: f32,
    vz: f32,
) -> f64 {
    let mut sum_f = 0.0f64;
    let n = xs.len();
    for i in 0..n {
        let dx = xs[i] - tx;
        let dy = ys[i] - ty;
        let dz = zs[i] - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * vx + dy * vy + dz * vz;
        sum_f += (qs[i] * dot / (r2 * r)) as f64;
    }
    -K_FIELD * sum_f
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn point_run_avx2_fp64(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f64],
    tx: f64,
    ty: f64,
    tz: f64,
    calc_energy: bool,
    target_q: f64,
) -> (f64, f64) {
    use std::arch::x86_64::*;
    let n = xs.len();
    let vtx = _mm256_set1_pd(tx);
    let vty = _mm256_set1_pd(ty);
    let vtz = _mm256_set1_pd(tz);
    let mut acc_f = _mm256_setzero_pd();
    let mut acc_e = _mm256_setzero_pd();

    let mut i = 0usize;
    let xp = xs.as_ptr();
    let yp = ys.as_ptr();
    let zp = zs.as_ptr();
    let qp = qs.as_ptr();

    if !calc_energy {
        while i + 4 <= n {
            let x4 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i)));
            let y4 = _mm256_cvtps_pd(_mm_loadu_ps(yp.add(i)));
            let z4 = _mm256_cvtps_pd(_mm_loadu_ps(zp.add(i)));
            let q4 = _mm256_loadu_pd(qp.add(i));

            let dx = _mm256_sub_pd(x4, vtx);
            let dy = _mm256_sub_pd(y4, vty);
            let dz = _mm256_sub_pd(z4, vtz);
            let r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
            acc_f = _mm256_add_pd(acc_f, _mm256_div_pd(q4, r2));
            i += 4;
        }
    } else {
        while i + 4 <= n {
            let x4 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i)));
            let y4 = _mm256_cvtps_pd(_mm_loadu_ps(yp.add(i)));
            let z4 = _mm256_cvtps_pd(_mm_loadu_ps(zp.add(i)));
            let q4 = _mm256_loadu_pd(qp.add(i));

            let dx = _mm256_sub_pd(x4, vtx);
            let dy = _mm256_sub_pd(y4, vty);
            let dz = _mm256_sub_pd(z4, vtz);
            let r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
            let r = _mm256_sqrt_pd(r2);
            acc_f = _mm256_add_pd(acc_f, _mm256_div_pd(q4, r2));
            acc_e = _mm256_add_pd(acc_e, _mm256_div_pd(q4, r));
            i += 4;
        }
    }

    let mut tmp_f = [0.0f64; 4];
    _mm256_storeu_pd(tmp_f.as_mut_ptr(), acc_f);
    let mut sum_f = (tmp_f[0] + tmp_f[1]) + (tmp_f[2] + tmp_f[3]);

    let mut sum_e = 0.0f64;
    if calc_energy {
        let mut tmp_e = [0.0f64; 4];
        _mm256_storeu_pd(tmp_e.as_mut_ptr(), acc_e);
        sum_e = (tmp_e[0] + tmp_e[1]) + (tmp_e[2] + tmp_e[3]);
    }

    while i < n {
        let dx = (*xp.add(i) as f64) - tx;
        let dy = (*yp.add(i) as f64) - ty;
        let dz = (*zp.add(i) as f64) - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let q = *qp.add(i);
        sum_f += q / r2;
        if calc_energy {
            sum_e += q / r2.sqrt();
        }
        i += 1;
    }

    (
        -K_FIELD * sum_f,
        if calc_energy { K_ENERGY * target_q * sum_e } else { 0.0 },
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vector_run_avx2_fp64(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f64],
    tx: f64,
    ty: f64,
    tz: f64,
    vx: f64,
    vy: f64,
    vz: f64,
) -> f64 {
    use std::arch::x86_64::*;
    let n = xs.len();
    let vtx = _mm256_set1_pd(tx);
    let vty = _mm256_set1_pd(ty);
    let vtz = _mm256_set1_pd(tz);
    let vvx = _mm256_set1_pd(vx);
    let vvy = _mm256_set1_pd(vy);
    let vvz = _mm256_set1_pd(vz);
    let mut acc_f = _mm256_setzero_pd();

    let mut i = 0usize;
    let xp = xs.as_ptr();
    let yp = ys.as_ptr();
    let zp = zs.as_ptr();
    let qp = qs.as_ptr();

    while i + 4 <= n {
        let x4 = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(i)));
        let y4 = _mm256_cvtps_pd(_mm_loadu_ps(yp.add(i)));
        let z4 = _mm256_cvtps_pd(_mm_loadu_ps(zp.add(i)));
        let q4 = _mm256_loadu_pd(qp.add(i));

        let dx = _mm256_sub_pd(x4, vtx);
        let dy = _mm256_sub_pd(y4, vty);
        let dz = _mm256_sub_pd(z4, vtz);
        let r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
        let r = _mm256_sqrt_pd(r2);
        let r3 = _mm256_mul_pd(r2, r);
        let dot = _mm256_fmadd_pd(dz, vvz, _mm256_fmadd_pd(dy, vvy, _mm256_mul_pd(dx, vvx)));
        let num = _mm256_mul_pd(q4, dot);
        acc_f = _mm256_add_pd(acc_f, _mm256_div_pd(num, r3));
        i += 4;
    }

    let mut tmp_f = [0.0f64; 4];
    _mm256_storeu_pd(tmp_f.as_mut_ptr(), acc_f);
    let mut sum_f = (tmp_f[0] + tmp_f[1]) + (tmp_f[2] + tmp_f[3]);

    while i < n {
        let dx = (*xp.add(i) as f64) - tx;
        let dy = (*yp.add(i) as f64) - ty;
        let dz = (*zp.add(i) as f64) - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * vx + dy * vy + dz * vz;
        sum_f += (*qp.add(i)) * dot / (r2 * r);
        i += 1;
    }

    -K_FIELD * sum_f
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vector_run_avx2_fp32(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f32],
    tx: f32,
    ty: f32,
    tz: f32,
    vx: f32,
    vy: f32,
    vz: f32,
) -> f64 {
    use std::arch::x86_64::*;
    let n = xs.len();
    let vtx = _mm256_set1_ps(tx);
    let vty = _mm256_set1_ps(ty);
    let vtz = _mm256_set1_ps(tz);
    let vvx = _mm256_set1_ps(vx);
    let vvy = _mm256_set1_ps(vy);
    let vvz = _mm256_set1_ps(vz);
    let mut acc_lo = _mm256_setzero_pd();
    let mut acc_hi = _mm256_setzero_pd();

    let mut i = 0usize;
    let xp = xs.as_ptr();
    let yp = ys.as_ptr();
    let zp = zs.as_ptr();
    let qp = qs.as_ptr();

    while i + 8 <= n {
        let x8 = _mm256_loadu_ps(xp.add(i));
        let y8 = _mm256_loadu_ps(yp.add(i));
        let z8 = _mm256_loadu_ps(zp.add(i));
        let q8 = _mm256_loadu_ps(qp.add(i));

        let dx = _mm256_sub_ps(x8, vtx);
        let dy = _mm256_sub_ps(y8, vty);
        let dz = _mm256_sub_ps(z8, vtz);
        let r2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
        let r = _mm256_sqrt_ps(r2);
        let r3 = _mm256_mul_ps(r2, r);
        let dot = _mm256_fmadd_ps(dz, vvz, _mm256_fmadd_ps(dy, vvy, _mm256_mul_ps(dx, vvx)));
        let term = _mm256_div_ps(_mm256_mul_ps(q8, dot), r3);
        acc_lo = _mm256_add_pd(acc_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(term)));
        acc_hi = _mm256_add_pd(acc_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(term, 1)));
        i += 8;
    }

    let acc = _mm256_add_pd(acc_lo, acc_hi);
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    let mut sum_f = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);

    while i < n {
        let dx = *xp.add(i) - tx;
        let dy = *yp.add(i) - ty;
        let dz = *zp.add(i) - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        let dot = dx * vx + dy * vy + dz * vz;
        sum_f += (*qp.add(i) * dot / (r2 * r)) as f64;
        i += 1;
    }

    -K_FIELD * sum_f
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn point_run_avx2_fp32(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qs: &[f32],
    tx: f32,
    ty: f32,
    tz: f32,
    calc_energy: bool,
    target_q: f64,
) -> (f64, f64) {
    use std::arch::x86_64::*;
    let n = xs.len();
    let vtx = _mm256_set1_ps(tx);
    let vty = _mm256_set1_ps(ty);
    let vtz = _mm256_set1_ps(tz);
    let mut acc_f_lo = _mm256_setzero_pd();
    let mut acc_f_hi = _mm256_setzero_pd();
    let mut acc_e_lo = _mm256_setzero_pd();
    let mut acc_e_hi = _mm256_setzero_pd();

    let mut i = 0usize;
    let xp = xs.as_ptr();
    let yp = ys.as_ptr();
    let zp = zs.as_ptr();
    let qp = qs.as_ptr();

    while i + 8 <= n {
        let x8 = _mm256_loadu_ps(xp.add(i));
        let y8 = _mm256_loadu_ps(yp.add(i));
        let z8 = _mm256_loadu_ps(zp.add(i));
        let q8 = _mm256_loadu_ps(qp.add(i));

        let dx = _mm256_sub_ps(x8, vtx);
        let dy = _mm256_sub_ps(y8, vty);
        let dz = _mm256_sub_ps(z8, vtz);
        let r2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
        let tf = _mm256_div_ps(q8, r2);
        acc_f_lo = _mm256_add_pd(acc_f_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(tf)));
        acc_f_hi = _mm256_add_pd(acc_f_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(tf, 1)));
        if calc_energy {
            let te = _mm256_div_ps(q8, _mm256_sqrt_ps(r2));
            acc_e_lo = _mm256_add_pd(acc_e_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(te)));
            acc_e_hi = _mm256_add_pd(acc_e_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(te, 1)));
        }
        i += 8;
    }

    let mut tmp_f = [0.0f64; 4];
    _mm256_storeu_pd(tmp_f.as_mut_ptr(), _mm256_add_pd(acc_f_lo, acc_f_hi));
    let mut sum_f = (tmp_f[0] + tmp_f[1]) + (tmp_f[2] + tmp_f[3]);

    let mut sum_e = 0.0f64;
    if calc_energy {
        let mut tmp_e = [0.0f64; 4];
        _mm256_storeu_pd(tmp_e.as_mut_ptr(), _mm256_add_pd(acc_e_lo, acc_e_hi));
        sum_e = (tmp_e[0] + tmp_e[1]) + (tmp_e[2] + tmp_e[3]);
    }

    while i < n {
        let dx = *xp.add(i) - tx;
        let dy = *yp.add(i) - ty;
        let dz = *zp.add(i) - tz;
        let r2 = dx * dx + dy * dy + dz * dz;
        let q = *qp.add(i);
        sum_f += (q / r2) as f64;
        if calc_energy {
            sum_e += (q / r2.sqrt()) as f64;
        }
        i += 1;
    }

    (
        -K_FIELD * sum_f,
        if calc_energy { K_ENERGY * target_q * sum_e } else { 0.0 },
    )
}

#[derive(Clone, Copy)]
enum SimdBackend {
    Avx2Fma,
    Scalar,
}

fn detect_simd_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return SimdBackend::Avx2Fma;
        }
    }
    SimdBackend::Scalar
}

fn compute_frame_target(
    frame: &Frame,
    charges_f64: &[f64],
    charges_f32: &[f32],
    target: &Target,
    runs: &[AtomRun],
    schema: &ComponentSchema,
    calc_energy: bool,
    precision: Precision,
    backend: SimdBackend,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let n_comp = schema.names.len();
    let mut comp_f = vec![0.0f64; n_comp];
    let mut comp_e = if calc_energy {
        Some(vec![0.0f64; n_comp])
    } else {
        None
    };

    let is_vector = target.atoms.len() == 2;
    let target_q = charges_f64[target.atoms[0]];

    if is_vector {
        let a0 = target.atoms[0];
        let a1 = target.atoms[1];
        let x0 = frame.xs[a0] as f64;
        let y0 = frame.ys[a0] as f64;
        let z0 = frame.zs[a0] as f64;
        let x1 = frame.xs[a1] as f64;
        let y1 = frame.ys[a1] as f64;
        let z1 = frame.zs[a1] as f64;
        let tx = 0.5 * (x0 + x1);
        let ty = 0.5 * (y0 + y1);
        let tz = 0.5 * (z0 + z1);
        let dvx = x1 - x0;
        let dvy = y1 - y0;
        let dvz = z1 - z0;
        let norm = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
        let vx = dvx / norm;
        let vy = dvy / norm;
        let vz = dvz / norm;

        for run in runs {
            let xs = &frame.xs[run.start..run.end];
            let ys = &frame.ys[run.start..run.end];
            let zs = &frame.zs[run.start..run.end];
            let fval = match (precision, backend) {
                (Precision::Fp64, SimdBackend::Avx2Fma) => {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        vector_run_avx2_fp64(
                            xs,
                            ys,
                            zs,
                            &charges_f64[run.start..run.end],
                            tx,
                            ty,
                            tz,
                            vx,
                            vy,
                            vz,
                        )
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    vector_run_scalar_fp64(xs, ys, zs, &charges_f64[run.start..run.end], tx, ty, tz, vx, vy, vz)
                }
                (Precision::Fp64, SimdBackend::Scalar) => {
                    vector_run_scalar_fp64(xs, ys, zs, &charges_f64[run.start..run.end], tx, ty, tz, vx, vy, vz)
                }
                (Precision::Fp32, SimdBackend::Avx2Fma) => {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        vector_run_avx2_fp32(
                            xs,
                            ys,
                            zs,
                            &charges_f32[run.start..run.end],
                            tx as f32,
                            ty as f32,
                            tz as f32,
                            vx as f32,
                            vy as f32,
                            vz as f32,
                        )
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    vector_run_scalar_fp32(xs, ys, zs, &charges_f32[run.start..run.end], tx as f32, ty as f32, tz as f32, vx as f32, vy as f32, vz as f32)
                }
                (Precision::Fp32, SimdBackend::Scalar) => {
                    vector_run_scalar_fp32(xs, ys, zs, &charges_f32[run.start..run.end], tx as f32, ty as f32, tz as f32, vx as f32, vy as f32, vz as f32)
                }
            };
            comp_f[run.comp_idx] += fval;
        }
    } else {
        let a0 = target.atoms[0];
        let tx = frame.xs[a0] as f64;
        let ty = frame.ys[a0] as f64;
        let tz = frame.zs[a0] as f64;

        for run in runs {
            let xs = &frame.xs[run.start..run.end];
            let ys = &frame.ys[run.start..run.end];
            let zs = &frame.zs[run.start..run.end];
            let (fval, eval) = match (precision, backend) {
                (Precision::Fp64, SimdBackend::Avx2Fma) => {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        point_run_avx2_fp64(
                            xs,
                            ys,
                            zs,
                            &charges_f64[run.start..run.end],
                            tx,
                            ty,
                            tz,
                            calc_energy,
                            target_q,
                        )
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    point_run_scalar_fp64(xs, ys, zs, &charges_f64[run.start..run.end], tx, ty, tz, calc_energy, target_q)
                }
                (Precision::Fp64, SimdBackend::Scalar) => {
                    point_run_scalar_fp64(xs, ys, zs, &charges_f64[run.start..run.end], tx, ty, tz, calc_energy, target_q)
                }
                (Precision::Fp32, SimdBackend::Avx2Fma) => {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        point_run_avx2_fp32(
                            xs,
                            ys,
                            zs,
                            &charges_f32[run.start..run.end],
                            tx as f32,
                            ty as f32,
                            tz as f32,
                            calc_energy,
                            target_q,
                        )
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    point_run_scalar_fp32(xs, ys, zs, &charges_f32[run.start..run.end], tx as f32, ty as f32, tz as f32, calc_energy, target_q)
                }
                (Precision::Fp32, SimdBackend::Scalar) => {
                    point_run_scalar_fp32(xs, ys, zs, &charges_f32[run.start..run.end], tx as f32, ty as f32, tz as f32, calc_energy, target_q)
                }
            };
            comp_f[run.comp_idx] += fval;
            if let Some(ref mut ce) = comp_e {
                ce[run.comp_idx] += eval;
            }
        }
    }

    // Aggregate Protein (idx 1), Solvent (idx 2), and Total (idx 0)
    let mut protein_f = 0.0f64;
    let mut solvent_f = 0.0f64;
    for c in 3..n_comp {
        if schema.is_solvent_comp[c] {
            solvent_f += comp_f[c];
        } else {
            protein_f += comp_f[c];
        }
    }
    comp_f[0] = protein_f + solvent_f;
    comp_f[1] = protein_f;
    comp_f[2] = solvent_f;

    if let Some(ref mut ce) = comp_e {
        let mut protein_e = 0.0f64;
        let mut solvent_e = 0.0f64;
        for c in 3..n_comp {
            if schema.is_solvent_comp[c] {
                solvent_e += ce[c];
            } else {
                protein_e += ce[c];
            }
        }
        ce[0] = protein_e + solvent_e;
        ce[1] = protein_e;
        ce[2] = solvent_e;
    }

    (comp_f, comp_e)
}

pub fn compute_fields(
    topo: &Topology,
    traj: &Trajectory,
    targets: &[Target],
    solvent_list: &[String],
    qm_charges: Option<&QmChargesData>,
    calc_energy: bool,
    precision: Precision,
    n_threads: usize,
) -> FieldResults {
    let schema = build_component_schema(topo, solvent_list);
    let target_runs: Vec<Vec<AtomRun>> = targets
        .iter()
        .map(|t| build_target_runs(&schema, &t.excluded_atoms))
        .collect();
    let backend = detect_simd_backend();

    let n_frames = traj.frames.len();
    let n_targets = targets.len();
    let n_comp = schema.names.len();
    let n_tasks = n_frames * n_targets;

    // Precompute per-frame charges only if QM charges are provided; otherwise share base charges.
    let base_charges_f64 = &topo.charges;
    let base_charges_f32: Vec<f32> = base_charges_f64.iter().map(|&q| q as f32).collect();

    let frame_charges_opt: Option<Vec<(Vec<f64>, Vec<f32>)>> = qm_charges.map(|qm| {
        let mut cur_f64 = base_charges_f64.clone();
        let mut out = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            if let Some(updates) = qm.frame_updates.get(f) {
                for &(idx, q) in updates {
                    cur_f64[idx] = q;
                }
            }
            let cur_f32: Vec<f32> = cur_f64.iter().map(|&q| q as f32).collect();
            out.push((cur_f64.clone(), cur_f32));
        }
        out
    });

    // Lock-free dynamic work-queue across (frame, target) pairs using std::thread::scope.
    // Zero spin-barriers: threads exit immediately when queue is empty -> safe under taskset -c 0 -t 8.
    let workers = n_threads.max(1).min(n_tasks.max(1));
    let next_task = AtomicUsize::new(0);

    // Output slots: task_idx = frame_idx * n_targets + target_idx
    let mut raw_results: Vec<Option<(Vec<f64>, Option<Vec<f64>>)>> = vec![None; n_tasks];

    if workers <= 1 {
        for task_idx in 0..n_tasks {
            let f = task_idx / n_targets;
            let t = task_idx % n_targets;
            let (qf64, qf32) = match &frame_charges_opt {
                Some(fc) => (fc[f].0.as_slice(), fc[f].1.as_slice()),
                None => (base_charges_f64.as_slice(), base_charges_f32.as_slice()),
            };
            raw_results[task_idx] = Some(compute_frame_target(
                &traj.frames[f],
                qf64,
                qf32,
                &targets[t],
                &target_runs[t],
                &schema,
                calc_energy,
                precision,
                backend,
            ));
        }
    } else {
        let mut thread_outputs: Vec<Vec<(usize, Vec<f64>, Option<Vec<f64>>)>> =
            vec![Vec::new(); workers];
        std::thread::scope(|s| {
            for out_slot in thread_outputs.iter_mut() {
                let next_task_ref = &next_task;
                let frames_ref = &traj.frames;
                let targets_ref = targets;
                let runs_ref = &target_runs;
                let schema_ref = &schema;
                let base_f64_ref = base_charges_f64.as_slice();
                let base_f32_ref = base_charges_f32.as_slice();
                let frame_q_ref = frame_charges_opt.as_ref();

                s.spawn(move || loop {
                    let task_idx = next_task_ref.fetch_add(1, Ordering::Relaxed);
                    if task_idx >= n_tasks {
                        break;
                    }
                    let f = task_idx / n_targets;
                    let t = task_idx % n_targets;
                    let (qf64, qf32) = match frame_q_ref {
                        Some(fc) => (fc[f].0.as_slice(), fc[f].1.as_slice()),
                        None => (base_f64_ref, base_f32_ref),
                    };
                    let (cf, ce) = compute_frame_target(
                        &frames_ref[f],
                        qf64,
                        qf32,
                        &targets_ref[t],
                        &runs_ref[t],
                        schema_ref,
                        calc_energy,
                        precision,
                        backend,
                    );
                    out_slot.push((task_idx, cf, ce));
                });
            }
        });
        for chunk in thread_outputs {
            for (task_idx, cf, ce) in chunk {
                raw_results[task_idx] = Some((cf, ce));
            }
        }
    }

    // Transpose into fields[target][comp][frame]
    let mut fields = vec![vec![vec![0.0f64; n_frames]; n_comp]; n_targets];
    let mut energies = if calc_energy {
        Some(vec![vec![vec![0.0f64; n_frames]; n_comp]; n_targets])
    } else {
        None
    };

    for f in 0..n_frames {
        for t in 0..n_targets {
            let task_idx = f * n_targets + t;
            let (cf, ce) = raw_results[task_idx].take().unwrap();
            for c in 0..n_comp {
                fields[t][c][f] = cf[c];
            }
            if let (Some(ref mut en), Some(ce_vec)) = (&mut energies, ce) {
                for c in 0..n_comp {
                    en[t][c][f] = ce_vec[c];
                }
            }
        }
    }

    FieldResults {
        target_names: targets.iter().map(|t| t.name.clone()).collect(),
        component_names: schema.names,
        fields,
        energies,
    }
}

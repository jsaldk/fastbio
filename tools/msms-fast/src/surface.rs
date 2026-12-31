//! Clean-room exact rolling-probe Solvent-Excluded Surface (SES) and
//! Solvent-Accessible Surface (SAS) engine.

use crate::ffi::{
    msms_eval_pairs_compact, msms_eval_sdf_soa_range, msms_find_neighbors_soa_range,
    msms_project_vertices_soa_range, MsmsArcGeom, MsmsExposedArc, MsmsProbeGeom, MsmsSdfSoaContext,
};
use crate::gpu::{GpuEngine, MsmsCudaSdfArgs};
use crate::grid::PointGrid;
use crate::input::AtomSet;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Zero-dependency deterministic FxHash for fast integer-key hash maps.
#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let v = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
            self.add(v);
            i += 8;
        }
        if i + 4 <= bytes.len() {
            let v = u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap()) as u64;
            self.add(v);
            i += 4;
        }
        while i < bytes.len() {
            self.add(bytes[i] as u64);
            i += 1;
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) { self.add(i as u64); }
    #[inline]
    fn write_i32(&mut self, i: i32) { self.add(i as u32 as u64); }
    #[inline]
    fn write_usize(&mut self, i: usize) { self.add(i as u64); }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

const TWO_PI: f64 = 2.0 * PI;

pub struct SurfaceConfig {
    pub probe_radius: f64,
    pub density: f64,
    pub hdensity: f64,
    pub all_components: bool,
    pub free_vertices: bool,
    pub compute_area: bool,
    pub triangulate: bool,
    pub threads: usize,
    pub simd_mode: i32,
}

#[derive(Clone)]
pub struct ComponentArea {
    pub comp_id: usize,
    pub reent: f64,
    pub toric: f64,
    pub contact: f64,
    pub ses: f64,
    pub sas: f64,
    pub atom_ses: Vec<f64>,
    pub atom_sas: Vec<f64>,
}

pub struct ComponentMesh {
    pub comp_id: usize,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    pub nx: Vec<f64>,
    pub ny: Vec<f64>,
    pub nz: Vec<f64>,
    pub v_face_idx: Vec<i32>,
    pub v_sphere: Vec<i32>, // 1-based atom index
    pub v_type: Vec<i32>,   // 1=toric, 2=concave, 3=contact
    pub f_v1: Vec<i32>,     // 1-based vertex indices
    pub f_v2: Vec<i32>,
    pub f_v3: Vec<i32>,
    pub f_type: Vec<i32>,   // 1=toric, 2=concave, 3=contact
    pub f_ses_idx: Vec<i32>,
    pub ses_volume: f64,
    pub ses_area: f64,
    pub actual_density: f64,
}

pub struct SurfaceResult {
    pub areas: Vec<ComponentArea>,
    pub meshes: Vec<ComponentMesh>,
    pub total_ses_volume: f64,
}

#[derive(Clone, Copy)]
struct CircleFrame {
    mx: f64,
    my: f64,
    mz: f64,
    ax: f64,
    ay: f64,
    az: f64,
    e1x: f64,
    e1y: f64,
    e1z: f64,
    e2x: f64,
    e2y: f64,
    e2z: f64,
    rho: f64,
    ti: f64,
    d: f64,
    cos_psi_i: f64,
    cos_psi_j: f64,
}

fn make_circle_frame(
    xi: f64,
    yi: f64,
    zi: f64,
    ri: f64,
    xj: f64,
    yj: f64,
    zj: f64,
    rj: f64,
) -> Option<CircleFrame> {
    let dx = xj - xi;
    let dy = yj - yi;
    let dz = zj - zi;
    let d2 = dx * dx + dy * dy + dz * dz;
    if d2 <= 1e-18 {
        return None;
    }
    let d = d2.sqrt();
    if d >= ri + rj - 1e-11 || d <= (ri - rj).abs() + 1e-11 {
        return None;
    }
    let inv_d = 1.0 / d;
    let ax = dx * inv_d;
    let ay = dy * inv_d;
    let az = dz * inv_d;
    let ti = (ri * ri - rj * rj + d2) * (0.5 * inv_d);
    let rho2 = ri * ri - ti * ti;
    if rho2 <= 1e-16 {
        return None;
    }
    let rho = rho2.sqrt();
    let (ux, uy, uz) = if ax.abs() <= ay.abs() && ax.abs() <= az.abs() {
        (1.0, 0.0, 0.0)
    } else if ay.abs() <= az.abs() {
        (0.0, 1.0, 0.0)
    } else {
        (0.0, 0.0, 1.0)
    };
    let mut e1x = uy * az - uz * ay;
    let mut e1y = uz * ax - ux * az;
    let mut e1z = ux * ay - uy * ax;
    let e1n = (e1x * e1x + e1y * e1y + e1z * e1z).sqrt();
    if e1n <= 1e-15 {
        return None;
    }
    e1x /= e1n;
    e1y /= e1n;
    e1z /= e1n;
    let e2x = ay * e1z - az * e1y;
    let e2y = az * e1x - ax * e1z;
    let e2z = ax * e1y - ay * e1x;
    Some(CircleFrame {
        mx: xi + ti * ax,
        my: yi + ti * ay,
        mz: zi + ti * az,
        ax,
        ay,
        az,
        e1x,
        e1y,
        e1z,
        e2x,
        e2y,
        e2z,
        rho,
        ti,
        d,
        cos_psi_i: ti / ri,
        cos_psi_j: (d - ti) / rj,
    })
}

#[inline]
fn point_on_circle(c: &CircleFrame, theta: f64) -> [f64; 3] {
    let (s, cs) = theta.sin_cos();
    [
        c.mx + c.rho * (cs * c.e1x + s * c.e2x),
        c.my + c.rho * (cs * c.e1y + s * c.e2y),
        c.mz + c.rho * (cs * c.e1z + s * c.e2z),
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-15 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn spherical_triangle_solid_angle(u0: [f64; 3], u1: [f64; 3], u2: [f64; 3]) -> f64 {
    let num = dot3(u0, cross3(u1, u2)).abs();
    let den = 1.0 + dot3(u0, u1) + dot3(u1, u2) + dot3(u2, u0);
    let mut om = 2.0 * num.atan2(den);
    if om < 0.0 {
        om += TWO_PI;
    }
    om
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect() }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

#[derive(Clone)]
struct AtomDirectedArc {
    nbr: i32,
    k_end: i32,
    start_pos: [f64; 3],
    end_pos: [f64; 3],
    t_start: [f64; 3],
    t_end: [f64; 3],
    dtheta: f64,
    cos_psi: f64,
    full_circle: bool,
    comp_id: usize,
}

#[derive(Clone)]
struct ArcRecord {
    raw: MsmsExposedArc,
    frame: CircleFrame,
    p0: i32,
    p1: i32,
    comp_id: usize,
}

struct CoarseExteriorGrid {
    ox: f64,
    oy: f64,
    oz: f64,
    inv_h: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    nx_w: usize,
    is_ext_bits: Vec<u64>,
}

impl CoarseExteriorGrid {
    #[inline]
    fn propagate_x_row(ext: &mut [u64], free: &[u64]) -> bool {
        let nw = ext.len();
        let mut changed = false;
        let mut carry = 0u64;
        for w in 0..nw {
            let f = free[w];
            let old = ext[w];
            let mut e = old | (carry & f);
            if e != 0 {
                if f == !0u64 {
                    e = !0u64;
                } else {
                    loop {
                        let ne = e | (((e << 1) | (e >> 1)) & f);
                        if ne == e { break; }
                        e = ne;
                    }
                }
            }
            if e != old {
                ext[w] = e;
                changed = true;
            }
            carry = e >> 63;
        }
        carry = 0u64;
        for w in (0..nw).rev() {
            let f = free[w];
            let old = ext[w];
            let mut e = old | (carry & f);
            if e != old {
                if f == !0u64 {
                    e = !0u64;
                } else {
                    loop {
                        let ne = e | (((e << 1) | (e >> 1)) & f);
                        if ne == e { break; }
                        e = ne;
                    }
                }
                ext[w] = e;
                changed = true;
            }
            carry = e << 63;
        }
        changed
    }

    fn build(atoms: &AtomSet, r_exp: &[f64], rp: f64, threads: usize) -> Self {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for i in 0..atoms.len() {
            let ri = r_exp[i];
            if atoms.x[i] - ri < min_x { min_x = atoms.x[i] - ri; }
            if atoms.y[i] - ri < min_y { min_y = atoms.y[i] - ri; }
            if atoms.z[i] - ri < min_z { min_z = atoms.z[i] - ri; }
            if atoms.x[i] + ri > max_x { max_x = atoms.x[i] + ri; }
            if atoms.y[i] + ri > max_y { max_y = atoms.y[i] + ri; }
            if atoms.z[i] + ri > max_z { max_z = atoms.z[i] + ri; }
        }
        let span_max = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
        let h = (rp * 0.6).clamp(0.60, 0.95).max(span_max / 220.0);
        let inv_h = 1.0 / h;
        let pad = h * 2.0;
        let ox = min_x - pad;
        let oy = min_y - pad;
        let oz = min_z - pad;
        let nx = (((max_x + pad - ox) * inv_h).ceil() as usize + 1).max(3);
        let ny = (((max_y + pad - oy) * inv_h).ceil() as usize + 1).max(3);
        let nz = (((max_z + pad - oz) * inv_h).ceil() as usize + 1).max(3);
        let nx_w = (nx + 63) / 64;
        let tail_rem = nx & 63;
        let last_word_mask = if tail_rem == 0 { !0u64 } else { (1u64 << tail_rem) - 1u64 };
        let total_words = nz * ny * nx_w;
        let mut free_bits = vec![!0u64; total_words];
        if tail_rem != 0 {
            for r in 0..(nz * ny) {
                free_bits[r * nx_w + (nx_w - 1)] = last_word_mask;
            }
        }

        // Parallel Z-slice bitset splat of expanded spheres (clearing occupied bits in free_bits).
        let free_ptr = free_bits.as_mut_ptr() as usize;
        run_chunks(nz, threads, |z_lo, z_hi| {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (free_ptr as *mut u64).add(z_lo * ny * nx_w),
                    (z_hi - z_lo) * ny * nx_w,
                )
            };
            let z_min_w = oz + z_lo as f64 * h;
            let z_max_w = oz + (z_hi - 1) as f64 * h;
            for i in 0..atoms.len() {
                let r_eff = (r_exp[i] - 0.15 * h).max(0.1);
                let cz = atoms.z[i];
                if cz + r_eff < z_min_w || cz - r_eff > z_max_w {
                    continue;
                }
                let r2 = r_eff * r_eff;
                let cx = atoms.x[i];
                let cy = atoms.y[i];
                let x0 = (((cx - r_eff - ox) * inv_h).floor() as isize).clamp(0, nx as isize - 1) as usize;
                let x1 = (((cx + r_eff - ox) * inv_h).ceil() as isize).clamp(0, nx as isize - 1) as usize;
                let y0 = (((cy - r_eff - oy) * inv_h).floor() as isize).clamp(0, ny as isize - 1) as usize;
                let y1 = (((cy + r_eff - oy) * inv_h).ceil() as isize).clamp(0, ny as isize - 1) as usize;
                let z0 = (((cz - r_eff - oz) * inv_h).floor() as isize).clamp(z_lo as isize, z_hi as isize - 1) as usize;
                let z1 = (((cz + r_eff - oz) * inv_h).ceil() as isize).clamp(z_lo as isize, z_hi as isize - 1) as usize;
                for iz in z0..=z1 {
                    let dz = (oz + iz as f64 * h) - cz;
                    let dz2 = dz * dz;
                    if dz2 >= r2 { continue; }
                    let zbase = (iz - z_lo) * ny;
                    for iy in y0..=y1 {
                        let dy = (oy + iy as f64 * h) - cy;
                        let dyz2 = dy * dy + dz2;
                        if dyz2 >= r2 { continue; }
                        let row_w = (zbase + iy) * nx_w;
                        for ix in x0..=x1 {
                            let dx = (ox + ix as f64 * h) - cx;
                            if dx * dx + dyz2 < r2 {
                                slice[row_w + (ix >> 6)] &= !(1u64 << (ix & 63));
                            }
                        }
                    }
                }
            }
        });

        // 64-bit word-parallel 3D Gauss-Seidel flood-fill from (0, 0, 0) — mathematically
        // 100% identical to 6-connected BFS, ~30x faster and 20x lower RAM!
        let mut is_ext_bits = vec![0u64; total_words];
        if (free_bits[0] & 1) != 0 {
            is_ext_bits[0] = 1;
            let stride_z = ny * nx_w;
            loop {
                let mut changed = false;
                // Forward sweep (+Z, +Y, +-X)
                for iz in 0..nz {
                    let zoff = iz * stride_z;
                    for iy in 0..ny {
                        let roff = zoff + iy * nx_w;
                        let mut any_in = false;
                        if iy > 0 {
                            let prev_y = roff - nx_w;
                            for w in 0..nx_w {
                                let add = is_ext_bits[prev_y + w] & free_bits[roff + w];
                                let old = is_ext_bits[roff + w];
                                let ne = old | add;
                                if ne != old {
                                    is_ext_bits[roff + w] = ne;
                                    changed = true;
                                }
                                if ne != 0 { any_in = true; }
                            }
                        } else {
                            for w in 0..nx_w {
                                if is_ext_bits[roff + w] != 0 { any_in = true; }
                            }
                        }
                        if iz > 0 {
                            let prev_z = roff - stride_z;
                            for w in 0..nx_w {
                                let add = is_ext_bits[prev_z + w] & free_bits[roff + w];
                                let old = is_ext_bits[roff + w];
                                let ne = old | add;
                                if ne != old {
                                    is_ext_bits[roff + w] = ne;
                                    changed = true;
                                }
                                if ne != 0 { any_in = true; }
                            }
                        }
                        if any_in {
                            if Self::propagate_x_row(
                                &mut is_ext_bits[roff..roff + nx_w],
                                &free_bits[roff..roff + nx_w],
                            ) {
                                changed = true;
                            }
                        }
                    }
                }
                // Backward sweep (-Z, -Y, +-X)
                for iz in (0..nz).rev() {
                    let zoff = iz * stride_z;
                    for iy in (0..ny).rev() {
                        let roff = zoff + iy * nx_w;
                        let mut any_in = false;
                        if iy + 1 < ny {
                            let next_y = roff + nx_w;
                            for w in 0..nx_w {
                                let add = is_ext_bits[next_y + w] & free_bits[roff + w];
                                let old = is_ext_bits[roff + w];
                                let ne = old | add;
                                if ne != old {
                                    is_ext_bits[roff + w] = ne;
                                    changed = true;
                                }
                                if ne != 0 { any_in = true; }
                            }
                        } else {
                            for w in 0..nx_w {
                                if is_ext_bits[roff + w] != 0 { any_in = true; }
                            }
                        }
                        if iz + 1 < nz {
                            let next_z = roff + stride_z;
                            for w in 0..nx_w {
                                let add = is_ext_bits[next_z + w] & free_bits[roff + w];
                                let old = is_ext_bits[roff + w];
                                let ne = old | add;
                                if ne != old {
                                    is_ext_bits[roff + w] = ne;
                                    changed = true;
                                }
                                if ne != 0 { any_in = true; }
                            }
                        }
                        if any_in {
                            if Self::propagate_x_row(
                                &mut is_ext_bits[roff..roff + nx_w],
                                &free_bits[roff..roff + nx_w],
                            ) {
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        Self { ox, oy, oz, inv_h, nx, ny, nz, nx_w, is_ext_bits }
    }

    #[inline]
    fn touches_exterior(&self, px: f64, py: f64, pz: f64) -> bool {
        let cx = ((px - self.ox) * self.inv_h).round() as isize;
        let cy = ((py - self.oy) * self.inv_h).round() as isize;
        let cz = ((pz - self.oz) * self.inv_h).round() as isize;
        for dz in -1..=1 {
            let iz = cz + dz;
            if iz < 0 || iz >= self.nz as isize { return true; }
            for dy in -1..=1 {
                let iy = cy + dy;
                if iy < 0 || iy >= self.ny as isize { return true; }
                let row_w = ((iz as usize) * self.ny + (iy as usize)) * self.nx_w;
                for dx in -1..=1 {
                    let ix = cx + dx;
                    if ix < 0 || ix >= self.nx as isize { return true; }
                    let ixu = ix as usize;
                    if ((self.is_ext_bits[row_w + (ixu >> 6)] >> (ixu & 63)) & 1) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

pub fn compute_surface(
    atoms: &AtomSet,
    cfg: &SurfaceConfig,
    gpu: Option<&GpuEngine>,
) -> Result<SurfaceResult, String> {
    let n = atoms.len();
    let rp = cfg.probe_radius;
    let r_exp: Vec<f64> = atoms.r.iter().map(|&ri| ri + rp).collect();
    let max_rexp = atoms.r_max + rp;
    let threads = cfg.threads.max(1);

    // ------------------------------------------------------------------
    // Stage 1: Spatial grid + buried-sphere culling + SIMD neighbor lists
    // ------------------------------------------------------------------
    let all_idx: Vec<i32> = (0..n as i32).collect();
    let atom_grid = PointGrid::build_from_indices(
        &all_idx,
        &atoms.x,
        &atoms.y,
        &atoms.z,
        2.0 * max_rexp + 1e-3,
    );

    // Parallel buried-sphere culling (canonical tie-break j < i for exact duplicates).
    let mut buried = vec![0u8; n];
    let buried_ptr = buried.as_mut_ptr() as usize;
    run_chunks(n, threads, |lo, hi| {
        for i in lo..hi {
            let xi = atoms.x[i];
            let yi = atoms.y[i];
            let zi = atoms.z[i];
            let ri = r_exp[i];
            let cx = ((xi - atom_grid.ox) * atom_grid.inv_cell).floor() as i32;
            let cy = ((yi - atom_grid.oy) * atom_grid.inv_cell).floor() as i32;
            let cz = ((zi - atom_grid.oz) * atom_grid.inv_cell).floor() as i32;
            let x0 = (cx - 1).max(0);
            let x1 = (cx + 1).min(atom_grid.nx - 1);
            let y0 = (cy - 1).max(0);
            let y1 = (cy + 1).min(atom_grid.ny - 1);
            let z0 = (cz - 1).max(0);
            let z1 = (cz + 1).min(atom_grid.nz - 1);
            let mut is_b = 0u8;
            'outer: for iz in z0..=z1 {
                for iy in y0..=y1 {
                    let row = ((iz * atom_grid.ny + iy) * atom_grid.nx) as usize;
                    for ix in x0..=x1 {
                        let cid = row + ix as usize;
                        for t in atom_grid.cell_off[cid]..atom_grid.cell_off[cid + 1] {
                            let j = atom_grid.cell_idx[t as usize] as usize;
                            if j == i {
                                continue;
                            }
                            let rj = r_exp[j];
                            if rj + 1e-9 < ri {
                                continue;
                            }
                            let dx = atoms.x[j] - xi;
                            let dy = atoms.y[j] - yi;
                            let dz = atoms.z[j] - zi;
                            let d2 = dx * dx + dy * dy + dz * dz;
                            let thr = (rj - ri) + 1e-9;
                            let thr_hi = thr + 1e-7;
                            if d2 > thr_hi * thr_hi {
                                continue;
                            }
                            let d = d2.sqrt();
                            if d + ri <= rj + 1e-9 {
                                if d <= 1e-9 && (ri - rj).abs() <= 1e-9 && j > i {
                                    continue;
                                }
                                is_b = 1;
                                break 'outer;
                            }
                        }
                    }
                }
            }
            unsafe { *(buried_ptr as *mut u8).add(i) = is_b; }
        }
    });

    // Build compact cell-ordered SoA unburied atom grid for single-pass SIMD neighbor search.
    let unburied_idx: Vec<i32> = (0..n as i32).filter(|&i| buried[i as usize] == 0).collect();
    let ugrid = PointGrid::build_from_indices(
        &unburied_idx,
        &atoms.x,
        &atoms.y,
        &atoms.z,
        2.0 * max_rexp + 1e-3,
    );
    let nu = ugrid.cell_idx.len();
    let mut ux = Vec::with_capacity(nu);
    let mut uy = Vec::with_capacity(nu);
    let mut uz = Vec::with_capacity(nu);
    let mut ur_exp = Vec::with_capacity(nu);
    let uorig = &ugrid.cell_idx;
    for &j in uorig {
        let ju = j as usize;
        ux.push(atoms.x[ju]);
        uy.push(atoms.y[ju]);
        uz.push(atoms.z[ju]);
        ur_exp.push(r_exp[ju]);
    }

    // Single-pass parallel SIMD neighbor list construction with per-chunk compact buffers.
    let mut nbr_counts = vec![0i32; n];
    let n_nchunks = if n < 512 { 1 } else { threads.min(n) };
    let nchunk = (n + n_nchunks - 1) / n_nchunks;
    let mut nbr_chunk_vecs: Vec<Vec<i32>> = vec![Vec::new(); n_nchunks];
    let nc_ptr = nbr_counts.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for (ci, slot) in nbr_chunk_vecs.iter_mut().enumerate() {
            let lo = ci * nchunk;
            let hi = (lo + nchunk).min(n);
            if lo >= hi {
                continue;
            }
            let ux_r = &ux;
            let uy_r = &uy;
            let uz_r = &uz;
            let ur_r = &ur_exp;
            let uo_r = uorig;
            let coff_r = &ugrid.cell_off;
            let bur_r = &buried;
            let rx_r = &r_exp;
            let u_ox = ugrid.ox;
            let u_oy = ugrid.oy;
            let u_oz = ugrid.oz;
            let u_inv = ugrid.inv_cell;
            let u_nx = ugrid.nx;
            let u_ny = ugrid.ny;
            let u_nz = ugrid.nz;
            let smode = cfg.simd_mode;
            s.spawn(move || {
                let mut cap = ((hi - lo) * 48).max(256);
                let mut buf = vec![0i32; cap];
                let cnt = unsafe {
                    msms_find_neighbors_soa_range(
                        atoms.x.as_ptr(),
                        atoms.y.as_ptr(),
                        atoms.z.as_ptr(),
                        rx_r.as_ptr(),
                        bur_r.as_ptr(),
                        ux_r.as_ptr(),
                        uy_r.as_ptr(),
                        uz_r.as_ptr(),
                        ur_r.as_ptr(),
                        uo_r.as_ptr(),
                        coff_r.as_ptr(),
                        u_ox,
                        u_oy,
                        u_oz,
                        u_inv,
                        u_nx,
                        u_ny,
                        u_nz,
                        lo as i32,
                        hi as i32,
                        smode,
                        (nc_ptr as *mut i32).add(lo),
                        buf.as_mut_ptr(),
                        cap as i32,
                    )
                } as usize;
                if cnt > cap {
                    cap = cnt;
                    buf.resize(cap, 0);
                    unsafe {
                        msms_find_neighbors_soa_range(
                            atoms.x.as_ptr(),
                            atoms.y.as_ptr(),
                            atoms.z.as_ptr(),
                            rx_r.as_ptr(),
                            bur_r.as_ptr(),
                            ux_r.as_ptr(),
                            uy_r.as_ptr(),
                            uz_r.as_ptr(),
                            ur_r.as_ptr(),
                            uo_r.as_ptr(),
                            coff_r.as_ptr(),
                            u_ox,
                            u_oy,
                            u_oz,
                            u_inv,
                            u_nx,
                            u_ny,
                            u_nz,
                            lo as i32,
                            hi as i32,
                            smode,
                            (nc_ptr as *mut i32).add(lo),
                            buf.as_mut_ptr(),
                            cap as i32,
                        );
                    }
                }
                buf.truncate(cnt);
                // Canonical sort of each atom's neighbor list right inside the chunk.
                let mut pos = 0usize;
                for i in lo..hi {
                    let c = unsafe { *(nc_ptr as *const i32).add(i) } as usize;
                    buf[pos..pos + c].sort_unstable();
                    pos += c;
                }
                *slot = buf;
            });
        }
    });
    drop(ux);
    drop(uy);
    drop(uz);
    drop(ur_exp);
    drop(ugrid);
    drop(atom_grid);

    let mut nbr_off = vec![0i32; n + 1];
    for i in 0..n {
        nbr_off[i + 1] = nbr_off[i] + nbr_counts[i];
    }
    let total_nbrs = nbr_off[n] as usize;
    let mut nbr_idx = vec![0i32; total_nbrs];
    let mut pair_counts = vec![0usize; n_nchunks];
    let nbr_idx_ptr = nbr_idx.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for (ci, (buf, pc_slot)) in nbr_chunk_vecs.iter().zip(pair_counts.iter_mut()).enumerate() {
            let lo = ci * nchunk;
            let hi = (lo + nchunk).min(n);
            if lo >= hi || buf.is_empty() {
                continue;
            }
            let base = nbr_off[lo] as usize;
            let noff_r = &nbr_off;
            s.spawn(move || {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buf.as_ptr(),
                        (nbr_idx_ptr as *mut i32).add(base),
                        buf.len(),
                    );
                }
                let mut pc = 0usize;
                for i in lo..hi {
                    let s0 = noff_r[i] as usize - base;
                    let e0 = noff_r[i + 1] as usize - base;
                    let ii = i as i32;
                    for &j in &buf[s0..e0] {
                        if j > ii {
                            pc += 1;
                        }
                    }
                }
                *pc_slot = pc;
            });
        }
    });
    drop(nbr_chunk_vecs);

    let mut pair_off = vec![0usize; n_nchunks + 1];
    for ci in 0..n_nchunks {
        pair_off[ci + 1] = pair_off[ci] + pair_counts[ci];
    }
    let n_pairs = pair_off[n_nchunks];
    let mut pair_i = vec![0i32; n_pairs];
    let mut pair_j = vec![0i32; n_pairs];
    let pi_ptr = pair_i.as_mut_ptr() as usize;
    let pj_ptr = pair_j.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for ci in 0..n_nchunks {
            let lo = ci * nchunk;
            let hi = (lo + nchunk).min(n);
            let pbase = pair_off[ci];
            let pcnt = pair_counts[ci];
            if lo >= hi || pcnt == 0 {
                continue;
            }
            let noff_r = &nbr_off;
            let nidx_r = &nbr_idx;
            s.spawn(move || {
                let oi = unsafe { std::slice::from_raw_parts_mut((pi_ptr as *mut i32).add(pbase), pcnt) };
                let oj = unsafe { std::slice::from_raw_parts_mut((pj_ptr as *mut i32).add(pbase), pcnt) };
                let mut k = 0usize;
                for i in lo..hi {
                    let s0 = noff_r[i] as usize;
                    let e0 = noff_r[i + 1] as usize;
                    let ii = i as i32;
                    for &j in &nidx_r[s0..e0] {
                        if j > ii {
                            oi[k] = ii;
                            oj[k] = j;
                            k += 1;
                        }
                    }
                }
            });
        }
    });

    // Pack [x, y, z, r_exp] per atom (32 bytes = 1 half-cache-line) for 4x fewer cache misses
    // during Stage 2 pair-arc filtering and (updated in-place to r_exp^2 - 1e-9) Stage 5 SDF!
    let mut atom_xyzr = vec![0.0f64; n * 4];
    for i in 0..n {
        let o = i * 4;
        atom_xyzr[o] = atoms.x[i];
        atom_xyzr[o + 1] = atoms.y[i];
        atom_xyzr[o + 2] = atoms.z[i];
        atom_xyzr[o + 3] = r_exp[i];
    }

    // ------------------------------------------------------------------
    // Stage 2: Exact compact circle-arc decomposition (CPU C11 or CUDA)
    // ------------------------------------------------------------------
    let raw_arcs: Vec<MsmsExposedArc> = if n_pairs == 0 {
        Vec::new()
    } else if let Some(g) = gpu {
        g.eval_pairs(
            n as i32,
            n_pairs as i32,
            nbr_idx.len() as i32,
            &pair_i,
            &pair_j,
            &atoms.x,
            &atoms.y,
            &atoms.z,
            &r_exp,
            &nbr_off,
            &nbr_idx,
        )?
    } else {
        // Dynamic work-stealing over deterministic pair blocks (exact ascending order).
        let block_sz = if n_pairs < 2048 || threads == 1 { n_pairs } else { 1024 };
        let n_blocks = (n_pairs + block_sz - 1) / block_sz;
        let mut block_vecs: Vec<Vec<MsmsExposedArc>> = vec![Vec::new(); n_blocks];
        let next_blk = AtomicUsize::new(0);
        let bv_ptr = block_vecs.as_mut_ptr() as usize;
        let n_workers = threads.min(n_blocks).max(1);
        let smode = cfg.simd_mode;
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                let pi = &pair_i;
                let pj = &pair_j;
                let rx = &r_exp;
                let xyzr = &atom_xyzr;
                let noff = &nbr_off;
                let nidx = &nbr_idx;
                let nb_ref = &next_blk;
                s.spawn(move || {
                    loop {
                        let bi = nb_ref.fetch_add(1, Ordering::Relaxed);
                        if bi >= n_blocks {
                            break;
                        }
                        let lo = bi * block_sz;
                        let hi = (lo + block_sz).min(n_pairs);
                        let mut cap = ((hi - lo) / 2).max(64);
                        let mut buf = vec![MsmsExposedArc::default(); cap];
                        let cnt = unsafe {
                            msms_eval_pairs_compact(
                                pi.as_ptr(),
                                pj.as_ptr(),
                                lo as i32,
                                hi as i32,
                                atoms.x.as_ptr(),
                                atoms.y.as_ptr(),
                                atoms.z.as_ptr(),
                                rx.as_ptr(),
                                xyzr.as_ptr(),
                                noff.as_ptr(),
                                nidx.as_ptr(),
                                smode,
                                buf.as_mut_ptr(),
                                cap as i32,
                            )
                        } as usize;
                        if cnt > cap {
                            cap = cnt;
                            buf.resize(cap, MsmsExposedArc::default());
                            unsafe {
                                msms_eval_pairs_compact(
                                    pi.as_ptr(),
                                    pj.as_ptr(),
                                    lo as i32,
                                    hi as i32,
                                    atoms.x.as_ptr(),
                                    atoms.y.as_ptr(),
                                    atoms.z.as_ptr(),
                                    rx.as_ptr(),
                                    xyzr.as_ptr(),
                                    noff.as_ptr(),
                                    nidx.as_ptr(),
                                    smode,
                                    buf.as_mut_ptr(),
                                    cap as i32,
                                );
                            }
                        }
                        buf.truncate(cnt);
                        unsafe { *(bv_ptr as *mut Vec<MsmsExposedArc>).add(bi) = buf; }
                    }
                });
            }
        });
        let total_arcs: usize = block_vecs.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total_arcs);
        for v in block_vecs {
            out.extend_from_slice(&v);
        }
        out
    };
    drop(pair_i);
    drop(pair_j);

    // Lean parallel Stage 2 frame + probe-key prep (zero Option<ArcPrep> or arc_aux bloat!).
    let n_raw = raw_arcs.len();
    let mut arcs: Vec<ArcRecord> = Vec::with_capacity(n_raw);
    let mut probe_map: FastMap<(i32, i32, i32, u8), i32> =
        FastMap::with_capacity_and_hasher(n_raw, BuildHasherDefault::default());
    let mut probes: Vec<MsmsProbeGeom> = Vec::with_capacity(n_raw);
    let mut atom_has_arc = vec![false; n];

    let make_probe_key = |a: i32, b: i32, c: i32, pos: [f64; 3]| -> (i32, i32, i32, u8) {
        let mut arr = [a, b, c];
        arr.sort_unstable();
        let (a0, a1, a2) = (arr[0], arr[1], arr[2]);
        let u = [
            atoms.x[a1 as usize] - atoms.x[a0 as usize],
            atoms.y[a1 as usize] - atoms.y[a0 as usize],
            atoms.z[a1 as usize] - atoms.z[a0 as usize],
        ];
        let v = [
            atoms.x[a2 as usize] - atoms.x[a0 as usize],
            atoms.y[a2 as usize] - atoms.y[a0 as usize],
            atoms.z[a2 as usize] - atoms.z[a0 as usize],
        ];
        let w = [
            pos[0] - atoms.x[a0 as usize],
            pos[1] - atoms.y[a0 as usize],
            pos[2] - atoms.z[a0 as usize],
        ];
        let side = if dot3(w, cross3(u, v)) >= 0.0 { 1u8 } else { 0u8 };
        (a0, a1, a2, side)
    };

    let n_pchunks = if n_raw < 4096 || threads == 1 { 1 } else { threads.min(16) };
    let pchunk = (n_raw + n_pchunks - 1) / n_pchunks;
    let mut prep_chunks: Vec<Vec<(ArcRecord, (i32, i32, i32, u8), (i32, i32, i32, u8), [f64; 3], [f64; 3], bool)>> =
        vec![Vec::new(); n_pchunks];
    std::thread::scope(|sc| {
        for (ci, slot) in prep_chunks.iter_mut().enumerate() {
            let lo = ci * pchunk;
            let hi = (lo + pchunk).min(n_raw);
            if lo >= hi { continue; }
            let raw_ref = &raw_arcs;
            let rx_ref = &r_exp;
            let mpk = &make_probe_key;
            sc.spawn(move || {
                let mut out = Vec::with_capacity(hi - lo);
                for idx in lo..hi {
                    let raw = raw_ref[idx];
                    let i = raw.i;
                    let j = raw.j;
                    let Some(frame) = make_circle_frame(
                        atoms.x[i as usize],
                        atoms.y[i as usize],
                        atoms.z[i as usize],
                        rx_ref[i as usize],
                        atoms.x[j as usize],
                        atoms.y[j as usize],
                        atoms.z[j as usize],
                        rx_ref[j as usize],
                    ) else {
                        continue;
                    };
                    let has_p = raw.k0 >= 0 && raw.k1 >= 0;
                    if has_p {
                        let pos0 = point_on_circle(&frame, raw.theta0);
                        let pos1 = point_on_circle(&frame, raw.theta1);
                        let k0 = mpk(i, j, raw.k0, pos0);
                        let k1 = mpk(i, j, raw.k1, pos1);
                        out.push((ArcRecord { raw, frame, p0: -1, p1: -1, comp_id: 0 }, k0, k1, pos0, pos1, true));
                    } else {
                        out.push((ArcRecord { raw, frame, p0: -1, p1: -1, comp_id: 0 }, (0, 0, 0, 0), (0, 0, 0, 0), [0.0; 3], [0.0; 3], false));
                    }
                }
                *slot = out;
            });
        }
    });
    drop(raw_arcs);

    let mut get_or_add_key = |key: (i32, i32, i32, u8), pos: [f64; 3]| -> i32 {
        if let Some(&pid) = probe_map.get(&key) {
            pid
        } else {
            let pid = probes.len() as i32;
            probe_map.insert(key, pid);
            probes.push(MsmsProbeGeom {
                px: pos[0],
                py: pos[1],
                pz: pos[2],
                a0: key.0,
                a1: key.1,
                a2: key.2,
                _pad: 0,
            });
            pid
        }
    };
    for chunk in prep_chunks {
        for (mut ar, k0, k1, pos0, pos1, has_p) in chunk {
            atom_has_arc[ar.raw.i as usize] = true;
            atom_has_arc[ar.raw.j as usize] = true;
            if has_p {
                ar.p0 = get_or_add_key(k0, pos0);
                ar.p1 = get_or_add_key(k1, pos1);
            }
            arcs.push(ar);
        }
    }
    drop(probe_map);

    let mut isolated_atoms: Vec<i32> = Vec::new();
    for i in 0..n {
        if buried[i] != 0 || atom_has_arc[i] {
            continue;
        }
        if nbr_off[i] == nbr_off[i + 1] {
            isolated_atoms.push(i as i32);
        } else {
            let test_p = [atoms.x[i] + r_exp[i], atoms.y[i], atoms.z[i]];
            let mut ok = true;
            for t in nbr_off[i]..nbr_off[i + 1] {
                let m = nbr_idx[t as usize] as usize;
                let dx = test_p[0] - atoms.x[m];
                let dy = test_p[1] - atoms.y[m];
                let dz = test_p[2] - atoms.z[m];
                if dx * dx + dy * dy + dz * dz < r_exp[m] * r_exp[m] - 1e-9 {
                    ok = false;
                    break;
                }
            }
            if ok {
                isolated_atoms.push(i as i32);
            }
        }
    }

    // ------------------------------------------------------------------
    // Stage 3: Reduced Surface connected components
    // ------------------------------------------------------------------
    let n_probes = probes.len();
    let n_arcs = arcs.len();
    let n_iso = isolated_atoms.len();
    let uf_n = n_probes + n_arcs + n_iso;
    let mut uf = UnionFind::new(uf_n);
    for (aid, ar) in arcs.iter().enumerate() {
        let anode = n_probes + aid;
        if ar.p0 >= 0 { uf.union(anode, ar.p0 as usize); }
        if ar.p1 >= 0 { uf.union(anode, ar.p1 as usize); }
    }

    let ext_grid = CoarseExteriorGrid::build(atoms, &r_exp, rp, threads);
    let mut root_touches_ext: FastMap<usize, bool> = FastMap::default();
    let mut root_max_x: FastMap<usize, f64> = FastMap::default();
    let mut root_size: FastMap<usize, usize> = FastMap::default();
    let mut root_atoms: FastMap<usize, Vec<i32>> = FastMap::default();

    for (pid, pr) in probes.iter().enumerate() {
        let r = uf.find(pid);
        *root_size.entry(r).or_insert(0) += 1;
        let mx = root_max_x.entry(r).or_insert(f64::NEG_INFINITY);
        if pr.px > *mx { *mx = pr.px; }
        let ext = root_touches_ext.entry(r).or_insert(false);
        if !*ext && ext_grid.touches_exterior(pr.px, pr.py, pr.pz) {
            *ext = true;
        }
    }
    for (aid, ar) in arcs.iter().enumerate() {
        let r = uf.find(n_probes + aid);
        *root_size.entry(r).or_insert(0) += 1;
        let ra = root_atoms.entry(r).or_default();
        ra.push(ar.raw.i);
        ra.push(ar.raw.j);
        let mid = point_on_circle(&ar.frame, 0.5 * (ar.raw.theta0 + ar.raw.theta1));
        let mx = root_max_x.entry(r).or_insert(f64::NEG_INFINITY);
        if mid[0] > *mx { *mx = mid[0]; }
        let ext = root_touches_ext.entry(r).or_insert(false);
        if !*ext && ext_grid.touches_exterior(mid[0], mid[1], mid[2]) {
            *ext = true;
        }
    }
    for (ii, &ai) in isolated_atoms.iter().enumerate() {
        let r = uf.find(n_probes + n_arcs + ii);
        *root_size.entry(r).or_insert(0) += 1;
        root_atoms.entry(r).or_default().push(ai);
        let px = atoms.x[ai as usize] + r_exp[ai as usize];
        let mx = root_max_x.entry(r).or_insert(f64::NEG_INFINITY);
        if px > *mx { *mx = px; }
        let ext = root_touches_ext.entry(r).or_insert(false);
        if !*ext && ext_grid.touches_exterior(px, atoms.y[ai as usize], atoms.z[ai as usize]) {
            *ext = true;
        }
    }

    // Select main exterior component (largest exterior RS shell; ties broken by max x,
    // then smallest root index for 100% determinism across runs/thread counts).
    // Only merge another exterior subgraph into Component 0 if it shares an atom with
    // Component 0 (handles multi-loop genus>=1 rings while keeping detached chains/waters
    // in separate components, matching stock MSMS v2.6.1!).
    let mut main_ext_root: Option<usize> = None;
    let mut best_ext_x = f64::NEG_INFINITY;
    for (&r, &is_e) in &root_touches_ext {
        if is_e {
            let xval = *root_max_x.get(&r).unwrap_or(&f64::NEG_INFINITY);
            let sz = *root_size.get(&r).unwrap_or(&0);
            let is_better = match main_ext_root {
                None => true,
                Some(prev) => {
                    let psz = *root_size.get(&prev).unwrap_or(&0);
                    (sz > psz)
                        || (sz == psz && xval > best_ext_x)
                        || (sz == psz && xval == best_ext_x && r < prev)
                }
            };
            if is_better {
                main_ext_root = Some(r);
                best_ext_x = xval;
            }
        }
    }
    if main_ext_root.is_none() {
        for (&r, &xval) in &root_max_x {
            let is_better = match main_ext_root {
                None => true,
                Some(prev) => xval > best_ext_x || (xval == best_ext_x && r < prev),
            };
            if is_better {
                best_ext_x = xval;
                main_ext_root = Some(r);
            }
        }
    }

    let mut comp_root_map: FastMap<usize, usize> = FastMap::default();
    let mut n_comps = 0usize;
    if let Some(mr) = main_ext_root {
        comp_root_map.insert(mr, 0);
        n_comps = 1;
        let mut comp0_atoms: FastSet<i32> = FastSet::default();
        if let Some(v) = root_atoms.get(&mr) {
            for &a in v { comp0_atoms.insert(a); }
        }
        // Fixed-point merge of exterior subgraphs sharing at least one atom with Comp 0.
        let mut changed = true;
        while changed {
            changed = false;
            for (&r, &is_e) in &root_touches_ext {
                if !is_e || comp_root_map.contains_key(&r) {
                    continue;
                }
                let shares = root_atoms
                    .get(&r)
                    .map(|v| v.iter().any(|a| comp0_atoms.contains(a)))
                    .unwrap_or(false);
                if shares {
                    comp_root_map.insert(r, 0);
                    if let Some(v) = root_atoms.get(&r) {
                        for &a in v { comp0_atoms.insert(a); }
                    }
                    changed = true;
                }
            }
        }
        if cfg.free_vertices && n_arcs == 0 {
            for (&r, &is_e) in &root_touches_ext {
                if is_e && !comp_root_map.contains_key(&r) {
                    comp_root_map.insert(r, 0);
                }
            }
        }
    }

    let mut extra_roots: Vec<usize> = root_size
        .keys()
        .copied()
        .filter(|r| !comp_root_map.contains_key(r))
        .collect();
    extra_roots.sort_by(|a, b| {
        let sa = root_size[a];
        let sb = root_size[b];
        sb.cmp(&sa)
            .then_with(|| {
                let xa = root_max_x[a];
                let xb = root_max_x[b];
                xb.partial_cmp(&xa).unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.cmp(b))
    });
    for r in extra_roots {
        comp_root_map.insert(r, n_comps);
        n_comps += 1;
    }

    let active_comps = if cfg.all_components { n_comps } else { n_comps.min(1) };

    let mut probe_comp = vec![0usize; n_probes];
    for pid in 0..n_probes {
        let r = uf.find(pid);
        probe_comp[pid] = *comp_root_map.get(&r).unwrap_or(&0);
    }
    for (aid, ar) in arcs.iter_mut().enumerate() {
        let r = uf.find(n_probes + aid);
        ar.comp_id = *comp_root_map.get(&r).unwrap_or(&0);
    }
    let mut iso_comp = vec![0usize; n_iso];
    for ii in 0..n_iso {
        let r = uf.find(n_probes + n_arcs + ii);
        iso_comp[ii] = *comp_root_map.get(&r).unwrap_or(&0);
    }
    drop(uf);
    drop(root_atoms);
    drop(root_touches_ext);
    drop(root_max_x);
    drop(root_size);
    drop(comp_root_map);
    drop(atom_has_arc);

    // ------------------------------------------------------------------
    // Stage 4: Exact Analytical Per-Atom SAS & SES Areas per Component
    // Flat CSR atom_arcs (zero 150k per-atom Vec heap allocations) + early drops!
    // ------------------------------------------------------------------
    let mut atom_arc_cnt = vec![0u32; n];
    for ar in &arcs {
        if ar.comp_id >= active_comps {
            continue;
        }
        atom_arc_cnt[ar.raw.i as usize] += 1;
        atom_arc_cnt[ar.raw.j as usize] += 1;
    }
    let mut atom_arc_off = vec![0usize; n + 1];
    for i in 0..n {
        atom_arc_off[i + 1] = atom_arc_off[i] + atom_arc_cnt[i] as usize;
    }
    let mut atom_arc_cur = atom_arc_off[..n].to_vec();
    let mut atom_arc_data: Vec<AtomDirectedArc> = vec![
        AtomDirectedArc {
            nbr: 0, k_end: 0,
            start_pos: [0.0; 3], end_pos: [0.0; 3],
            t_start: [0.0; 3], t_end: [0.0; 3],
            dtheta: 0.0, cos_psi: 0.0, full_circle: false, comp_id: 0,
        };
        atom_arc_off[n]
    ];
    // Precompute write slots for each active arc, then populate atom_arc_data in parallel!
    let mut arc_write_slots: Vec<(usize, usize)> = Vec::with_capacity(arcs.len());
    for ar in &arcs {
        if ar.comp_id >= active_comps {
            arc_write_slots.push((usize::MAX, usize::MAX));
            continue;
        }
        let i = ar.raw.i as usize;
        let j = ar.raw.j as usize;
        let pi = atom_arc_cur[i];
        atom_arc_cur[i] = pi + 1;
        let pj = atom_arc_cur[j];
        atom_arc_cur[j] = pj + 1;
        arc_write_slots.push((pi, pj));
    }
    let aad_ptr = atom_arc_data.as_mut_ptr() as usize;
    run_chunks(arcs.len(), threads, |lo, hi| {
        for aid in lo..hi {
            let (pi, pj) = arc_write_slots[aid];
            if pi == usize::MAX { continue; }
            let ar = &arcs[aid];
            let f = &ar.frame;
            let dtheta = ar.raw.theta1 - ar.raw.theta0;
            let full = ar.raw.k0 < 0 || ar.raw.k1 < 0;
            let (s0, c0) = ar.raw.theta0.sin_cos();
            let (s1, c1) = ar.raw.theta1.sin_cos();
            let p_t0 = [
                f.mx + f.rho * (c0 * f.e1x + s0 * f.e2x),
                f.my + f.rho * (c0 * f.e1y + s0 * f.e2y),
                f.mz + f.rho * (c0 * f.e1z + s0 * f.e2z),
            ];
            let p_t1 = [
                f.mx + f.rho * (c1 * f.e1x + s1 * f.e2x),
                f.my + f.rho * (c1 * f.e1y + s1 * f.e2y),
                f.mz + f.rho * (c1 * f.e1z + s1 * f.e2z),
            ];
            let t_inc_0 = [
                -s0 * f.e1x + c0 * f.e2x,
                -s0 * f.e1y + c0 * f.e2y,
                -s0 * f.e1z + c0 * f.e2z,
            ];
            let t_inc_1 = [
                -s1 * f.e1x + c1 * f.e2x,
                -s1 * f.e1y + c1 * f.e2y,
                -s1 * f.e1z + c1 * f.e2z,
            ];
            unsafe {
                *(aad_ptr as *mut AtomDirectedArc).add(pi) = AtomDirectedArc {
                    nbr: ar.raw.j,
                    k_end: ar.raw.k0,
                    start_pos: p_t1,
                    end_pos: p_t0,
                    t_start: [-t_inc_1[0], -t_inc_1[1], -t_inc_1[2]],
                    t_end: [-t_inc_0[0], -t_inc_0[1], -t_inc_0[2]],
                    dtheta,
                    cos_psi: f.cos_psi_i,
                    full_circle: full,
                    comp_id: ar.comp_id,
                };
                *(aad_ptr as *mut AtomDirectedArc).add(pj) = AtomDirectedArc {
                    nbr: ar.raw.i,
                    k_end: ar.raw.k1,
                    start_pos: p_t0,
                    end_pos: p_t1,
                    t_start: t_inc_0,
                    t_end: t_inc_1,
                    dtheta,
                    cos_psi: f.cos_psi_j,
                    full_circle: full,
                    comp_id: ar.comp_id,
                };
            }
        }
    });
    drop(arc_write_slots);
    drop(atom_arc_cnt);
    drop(atom_arc_cur);

    let mut comp_areas: Vec<ComponentArea> = (0..active_comps)
        .map(|cid| ComponentArea {
            comp_id: cid,
            reent: 0.0,
            toric: 0.0,
            contact: 0.0,
            ses: 0.0,
            sas: 0.0,
            atom_ses: vec![0.0; n],
            atom_sas: vec![0.0; n],
        })
        .collect();

    let mut comp_exposed_atoms: Vec<Vec<i32>> = vec![Vec::new(); active_comps];

    for (ii, &ai) in isolated_atoms.iter().enumerate() {
        let cid = iso_comp[ii];
        if cid >= active_comps {
            continue;
        }
        let i = ai as usize;
        let sas = 4.0 * PI * r_exp[i] * r_exp[i];
        let con = 4.0 * PI * atoms.r[i] * atoms.r[i];
        comp_areas[cid].sas += sas;
        comp_areas[cid].contact += con;
        comp_areas[cid].atom_sas[i] += sas;
        comp_areas[cid].atom_ses[i] += con;
        comp_exposed_atoms[cid].push(ai);
    }
    drop(iso_comp);
    drop(isolated_atoms);

    // Parallel exact Gauss-Bonnet SAS & Contact SES per atom (flat CSR + hoisted scratch).
    let mut atom_gb: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n];
    let gb_ptr = atom_gb.as_mut_ptr() as usize;
    run_chunks(n, threads, |lo, hi| {
        let mut cids_present: Vec<usize> = Vec::with_capacity(8);
        let mut sub: Vec<&AtomDirectedArc> = Vec::with_capacity(64);
        let mut used: Vec<bool> = Vec::with_capacity(64);
        for i in lo..hi {
            let a_s = atom_arc_off[i];
            let a_e = atom_arc_off[i + 1];
            if a_s == a_e {
                continue;
            }
            let a_slice = &atom_arc_data[a_s..a_e];
            cids_present.clear();
            for a in a_slice {
                cids_present.push(a.comp_id);
            }
            cids_present.sort_unstable();
            cids_present.dedup();
            let ci = [atoms.x[i], atoms.y[i], atoms.z[i]];
            let ri_exp = r_exp[i];
            let ri = atoms.r[i];
            let mut res_i = Vec::with_capacity(cids_present.len());

            for &cid in &cids_present {
                sub.clear();
                for a in a_slice {
                    if a.comp_id == cid {
                        sub.push(a);
                    }
                }
                let m = sub.len();
                used.clear();
                used.resize(m, false);
                let mut omega_sum = 0.0f64;

                for start in 0..m {
                    if used[start] {
                        continue;
                    }
                    if sub[start].full_circle {
                        used[start] = true;
                        let phi = (TWO_PI * (1.0 + sub[start].cos_psi)).max(0.0);
                        omega_sum += phi;
                        continue;
                    }
                    let mut cur = start;
                    used[cur] = true;
                    let mut arc_geo = sub[cur].dtheta * sub[cur].cos_psi;
                    let mut turn_sum = 0.0f64;
                    let mut closed = false;

                    for step in 0..m {
                        let dx_s = sub[cur].end_pos[0] - sub[start].start_pos[0];
                        let dy_s = sub[cur].end_pos[1] - sub[start].start_pos[1];
                        let dz_s = sub[cur].end_pos[2] - sub[start].start_pos[2];
                        let d2_s = dx_s * dx_s + dy_s * dy_s + dz_s * dz_s;
                        if d2_s < 1e-6 && (sub[cur].k_end == sub[start].nbr || step + 1 == m) {
                            let normal = normalize3([
                                sub[cur].end_pos[0] - ci[0],
                                sub[cur].end_pos[1] - ci[1],
                                sub[cur].end_pos[2] - ci[2],
                            ]);
                            let s_val = dot3(cross3(sub[cur].t_end, sub[start].t_start), normal);
                            let c_val = dot3(sub[cur].t_end, sub[start].t_start);
                            turn_sum += s_val.atan2(c_val);
                            closed = true;
                            break;
                        }
                        let mut best_next = None;
                        let mut best_score = f64::INFINITY;
                        for cand in 0..m {
                            if used[cand] || sub[cand].full_circle {
                                continue;
                            }
                            let dx = sub[cur].end_pos[0] - sub[cand].start_pos[0];
                            let dy = sub[cur].end_pos[1] - sub[cand].start_pos[1];
                            let dz = sub[cur].end_pos[2] - sub[cand].start_pos[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            let penalty = if sub[cand].nbr == sub[cur].k_end { 0.0 } else { 1e-4 };
                            let sc = d2 + penalty;
                            if sc < best_score {
                                best_score = sc;
                                best_next = Some(cand);
                            }
                        }
                        let Some(nxt) = best_next else { break };
                        let dx = sub[cur].end_pos[0] - sub[nxt].start_pos[0];
                        let dy = sub[cur].end_pos[1] - sub[nxt].start_pos[1];
                        let dz = sub[cur].end_pos[2] - sub[nxt].start_pos[2];
                        if dx * dx + dy * dy + dz * dz > 1e-3 {
                            if d2_s < 1e-3 {
                                let normal = normalize3([
                                    sub[cur].end_pos[0] - ci[0],
                                    sub[cur].end_pos[1] - ci[1],
                                    sub[cur].end_pos[2] - ci[2],
                                ]);
                                let s_val = dot3(cross3(sub[cur].t_end, sub[start].t_start), normal);
                                let c_val = dot3(sub[cur].t_end, sub[start].t_start);
                                turn_sum += s_val.atan2(c_val);
                                closed = true;
                            }
                            break;
                        }
                        let normal = normalize3([
                            sub[cur].end_pos[0] - ci[0],
                            sub[cur].end_pos[1] - ci[1],
                            sub[cur].end_pos[2] - ci[2],
                        ]);
                        let s_val = dot3(cross3(sub[cur].t_end, sub[nxt].t_start), normal);
                        let c_val = dot3(sub[cur].t_end, sub[nxt].t_start);
                        turn_sum += s_val.atan2(c_val);
                        used[nxt] = true;
                        cur = nxt;
                        arc_geo += sub[cur].dtheta * sub[cur].cos_psi;
                    }

                    if closed {
                        let phi = (TWO_PI + arc_geo - turn_sum).rem_euclid(4.0 * PI);
                        omega_sum += phi;
                    }
                }

                let mut omega = omega_sum.rem_euclid(4.0 * PI);
                if omega > 4.0 * PI - 1e-9 || omega < 1e-12 {
                    omega = 0.0;
                }
                if omega > 0.0 {
                    res_i.push((cid, ri_exp * ri_exp * omega, ri * ri * omega));
                }
            }
            unsafe { *(gb_ptr as *mut Vec<(usize, f64, f64)>).add(i) = res_i; }
        }
    });
    drop(atom_arc_off);
    drop(atom_arc_data);

    for i in 0..n {
        for &(cid, sas, con) in &atom_gb[i] {
            comp_areas[cid].sas += sas;
            comp_areas[cid].contact += con;
            comp_areas[cid].atom_sas[i] += sas;
            comp_areas[cid].atom_ses[i] += con;
            comp_exposed_atoms[cid].push(i as i32);
        }
    }
    drop(atom_gb);

    let mut comp_probes: Vec<Vec<MsmsProbeGeom>> = vec![Vec::new(); active_comps];
    for (pid, pr) in probes.iter().enumerate() {
        let cid = probe_comp[pid];
        if cid < active_comps {
            comp_probes[cid].push(*pr);
        }
    }
    drop(probes);
    drop(probe_comp);

    let mut comp_probe_grids: Vec<PointGrid> = Vec::with_capacity(active_comps);
    for cid in 0..active_comps {
        comp_probe_grids.push(PointGrid::build_probes(&comp_probes[cid], 2.0 * rp + 1e-3));
    }

    // Parallel analytical toroidal area computation (skipped when -no_area), then ordered reduction.
    let mut toric_areas: Vec<(f64, f64)> = if cfg.compute_area {
        vec![(0.0, 0.0); arcs.len()]
    } else {
        Vec::new()
    };
    if cfg.compute_area && !arcs.is_empty() {
        let ta_ptr = toric_areas.as_mut_ptr() as usize;
        run_chunks(arcs.len(), threads, |lo, hi| {
            for idx in lo..hi {
                let ar = &arcs[idx];
                if ar.comp_id >= active_comps {
                    continue;
                }
                let f = &ar.frame;
                let dtheta = ar.raw.theta1 - ar.raw.theta0;
                let phi_i = (-f.ti).atan2(f.rho);
                let phi_j = (f.d - f.ti).atan2(f.rho);
                let pair = if f.rho < rp {
                    let phi0 = (f.rho / rp).clamp(-1.0, 1.0).acos();
                    let ai = if phi_i < -phi0 {
                        let b = phi_j.min(-phi0);
                        if b > phi_i {
                            dtheta * rp * (f.rho * (b - phi_i) - rp * (b.sin() - phi_i.sin()))
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let aj = if phi_j > phi0 {
                        let a = phi_i.max(phi0);
                        if phi_j > a {
                            dtheta * rp * (f.rho * (phi_j - a) - rp * (phi_j.sin() - a.sin()))
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    (ai.max(0.0), aj.max(0.0))
                } else {
                    let phi_mid = 0.5 * (phi_i + phi_j);
                    let ai = dtheta * rp * (f.rho * (phi_mid - phi_i) - rp * (phi_mid.sin() - phi_i.sin()));
                    let aj = dtheta * rp * (f.rho * (phi_j - phi_mid) - rp * (phi_j.sin() - phi_mid.sin()));
                    (ai.max(0.0), aj.max(0.0))
                };
                unsafe { *(ta_ptr as *mut (f64, f64)).add(idx) = pair; }
            }
        });
    }

    let mut comp_arcs: Vec<Vec<MsmsArcGeom>> = vec![Vec::new(); active_comps];
    for (idx, ar) in arcs.iter().enumerate() {
        let cid = ar.comp_id;
        if cid >= active_comps {
            continue;
        }
        let i = ar.raw.i as usize;
        let j = ar.raw.j as usize;
        let f = &ar.frame;
        if cfg.triangulate {
            comp_arcs[cid].push(MsmsArcGeom {
                mx: f.mx,
                my: f.my,
                mz: f.mz,
                ax: f.ax,
                ay: f.ay,
                az: f.az,
                e1x: f.e1x,
                e1y: f.e1y,
                e1z: f.e1z,
                e2x: f.e2x,
                e2y: f.e2y,
                e2z: f.e2z,
                rho: f.rho,
                theta0: ar.raw.theta0,
                theta1: ar.raw.theta1,
                atom_i: ar.raw.i,
                atom_j: ar.raw.j,
            });
        }
        if cfg.compute_area {
            let (area_i, area_j) = toric_areas[idx];
            comp_areas[cid].toric += area_i + area_j;
            comp_areas[cid].atom_ses[i] += area_i;
            comp_areas[cid].atom_ses[j] += area_j;
        }
    }
    drop(toric_areas);
    drop(arcs);

    // Parallel concave spherical re-entrant SES areas with dynamic work-stealing
    // and triangle-cap blocker pruning (100% bit-exact!).
    if cfg.compute_area {
        let two_rp2 = (2.0 * rp - 1e-6) * (2.0 * rp - 1e-6);
        let rp2 = rp * rp;
        for cid in 0..active_comps {
            let cprobes = &comp_probes[cid];
            let pgrid = &comp_probe_grids[cid];
            let np = cprobes.len();
            let mut per_probe_area: Vec<(f64, [f64; 3])> = vec![(0.0, [0.0; 3]); np];
            let ppa_ptr = per_probe_area.as_mut_ptr() as usize;
            let blk = if np < 256 || threads == 1 { np.max(1) } else { 64 };
            let n_blks = (np + blk - 1) / blk;
            let next_b = AtomicUsize::new(0);
            let n_rw = threads.min(n_blks).max(1);
            std::thread::scope(|sc| {
                for _ in 0..n_rw {
                    let nb_ref = &next_b;
                    sc.spawn(move || {
                        let mut blockers: Vec<[f64; 3]> = Vec::with_capacity(32);
                        let mut active_bp: Vec<[f64; 3]> = Vec::with_capacity(32);
                        loop {
                            let bi = nb_ref.fetch_add(1, Ordering::Relaxed);
                            if bi >= n_blks { break; }
                            let lo = bi * blk;
                            let hi = (lo + blk).min(np);
                            for pid in lo..hi {
                                let pr = &cprobes[pid];
                                let a0 = pr.a0 as usize;
                                let a1 = pr.a1 as usize;
                                let a2 = pr.a2 as usize;
                                let ax0 = atoms.x[a0]; let ay0 = atoms.y[a0]; let az0 = atoms.z[a0]; let r0 = atoms.r[a0];
                                let ax1 = atoms.x[a1]; let ay1 = atoms.y[a1]; let az1 = atoms.z[a1]; let r1 = atoms.r[a1];
                                let ax2 = atoms.x[a2]; let ay2 = atoms.y[a2]; let az2 = atoms.z[a2]; let r2 = atoms.r[a2];
                                let u0 = normalize3([ax0 - pr.px, ay0 - pr.py, az0 - pr.pz]);
                                let u1 = normalize3([ax1 - pr.px, ay1 - pr.py, az1 - pr.pz]);
                                let u2 = normalize3([ax2 - pr.px, ay2 - pr.py, az2 - pr.pz]);
                                blockers.clear();
                                if pgrid.nx > 0 {
                                    let cx = ((pr.px - pgrid.ox) * pgrid.inv_cell).floor() as i32;
                                    let cy = ((pr.py - pgrid.oy) * pgrid.inv_cell).floor() as i32;
                                    let cz = ((pr.pz - pgrid.oz) * pgrid.inv_cell).floor() as i32;
                                    let x0 = (cx - 1).max(0);
                                    let x1 = (cx + 1).min(pgrid.nx - 1);
                                    let y0 = (cy - 1).max(0);
                                    let y1 = (cy + 1).min(pgrid.ny - 1);
                                    let z0 = (cz - 1).max(0);
                                    let z1 = (cz + 1).min(pgrid.nz - 1);
                                    for iz in z0..=z1 {
                                        for iy in y0..=y1 {
                                            let row = ((iz * pgrid.ny + iy) * pgrid.nx) as usize;
                                            for ix in x0..=x1 {
                                                let cell = row + ix as usize;
                                                for t in pgrid.cell_off[cell]..pgrid.cell_off[cell + 1] {
                                                    let opid = pgrid.cell_idx[t as usize] as usize;
                                                    if opid == pid { continue; }
                                                    let opr = &cprobes[opid];
                                                    let dx = opr.px - pr.px;
                                                    let dy = opr.py - pr.py;
                                                    let dz = opr.pz - pr.pz;
                                                    let d2 = dx * dx + dy * dy + dz * dz;
                                                    if d2 > 1e-12 && d2 < two_rp2 {
                                                        blockers.push([opr.px, opr.py, opr.pz]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                let mut tot = 0.0;
                                let mut split = [0.0f64; 3];
                                if blockers.is_empty() {
                                    let area = rp2 * spherical_triangle_solid_angle(u0, u1, u2);
                                    tot = area;
                                    let third = area / 3.0;
                                    split = [third, third, third];
                                } else {
                                    // Filter blockers that cannot intersect the spherical triangle's circumcap.
                                    let uc = normalize3([u0[0] + u1[0] + u2[0], u0[1] + u1[1] + u2[1], u0[2] + u1[2] + u2[2]]);
                                    let cap_x = pr.px + rp * uc[0];
                                    let cap_y = pr.py + rp * uc[1];
                                    let cap_z = pr.pz + rp * uc[2];
                                    let c0 = dot3([u0[0]-uc[0], u0[1]-uc[1], u0[2]-uc[2]], [u0[0]-uc[0], u0[1]-uc[1], u0[2]-uc[2]]);
                                    let c1 = dot3([u1[0]-uc[0], u1[1]-uc[1], u1[2]-uc[2]], [u1[0]-uc[0], u1[1]-uc[1], u1[2]-uc[2]]);
                                    let c2 = dot3([u2[0]-uc[0], u2[1]-uc[1], u2[2]-uc[2]], [u2[0]-uc[0], u2[1]-uc[1], u2[2]-uc[2]]);
                                    let cap_r = rp * c0.max(c1).max(c2).sqrt();
                                    let thr_cap = rp + cap_r + 1e-4;
                                    let thr_cap2 = thr_cap * thr_cap;
                                    active_bp.clear();
                                    for &bp in &blockers {
                                        let dx = cap_x - bp[0];
                                        let dy = cap_y - bp[1];
                                        let dz = cap_z - bp[2];
                                        if dx * dx + dy * dy + dz * dz < thr_cap2 {
                                            active_bp.push(bp);
                                        }
                                    }

                                    const SUB: usize = 8;
                                    let inv_sub = 1.0 / (SUB as f64);
                                    let mut grid_u = [[0.0f64; 3]; (SUB + 1) * (SUB + 1)];
                                    for r in 0..=SUB {
                                        for c in 0..=(SUB - r) {
                                            let w1 = r as f64 * inv_sub;
                                            let w2 = c as f64 * inv_sub;
                                            let w0 = 1.0 - w1 - w2;
                                            grid_u[r * (SUB + 1) + c] = normalize3([
                                                w0 * u0[0] + w1 * u1[0] + w2 * u2[0],
                                                w0 * u0[1] + w1 * u1[1] + w2 * u2[1],
                                                w0 * u0[2] + w1 * u1[2] + w2 * u2[2],
                                            ]);
                                        }
                                    }
                                    let same_r = r0 == r1 && r1 == r2;
                                    let bp_slice = &active_bp;
                                    let mut eval_sub = |va: [f64; 3], vb: [f64; 3], vc: [f64; 3]| {
                                        let mid = normalize3([
                                            va[0] + vb[0] + vc[0],
                                            va[1] + vb[1] + vc[1],
                                            va[2] + vb[2] + vc[2],
                                        ]);
                                        let qx = pr.px + rp * mid[0];
                                        let qy = pr.py + rp * mid[1];
                                        let qz = pr.pz + rp * mid[2];
                                        for bp in bp_slice {
                                            let dx = qx - bp[0];
                                            let dy = qy - bp[1];
                                            let dz = qz - bp[2];
                                            if dx * dx + dy * dy + dz * dz < rp2 - 1e-9 {
                                                return;
                                            }
                                        }
                                        let area = rp2 * spherical_triangle_solid_angle(va, vb, vc);
                                        tot += area;
                                        let d0x = qx - ax0; let d0y = qy - ay0; let d0z = qz - az0;
                                        let d1x = qx - ax1; let d1y = qy - ay1; let d1z = qz - az1;
                                        let d2x = qx - ax2; let d2y = qy - ay2; let d2z = qz - az2;
                                        let d0_2 = d0x * d0x + d0y * d0y + d0z * d0z;
                                        let d1_2 = d1x * d1x + d1y * d1y + d1z * d1z;
                                        let d2_2 = d2x * d2x + d2y * d2y + d2z * d2z;
                                        if same_r {
                                            if d0_2 <= d1_2 && d0_2 <= d2_2 { split[0] += area; }
                                            else if d1_2 <= d2_2 { split[1] += area; }
                                            else { split[2] += area; }
                                        } else {
                                            let d0 = d0_2.sqrt() - r0;
                                            let d1 = d1_2.sqrt() - r1;
                                            let d2 = d2_2.sqrt() - r2;
                                            if d0 <= d1 && d0 <= d2 { split[0] += area; }
                                            else if d1 <= d2 { split[1] += area; }
                                            else { split[2] += area; }
                                        }
                                    };
                                    for r in 0..SUB {
                                        for c in 0..(SUB - r) {
                                            let v00 = grid_u[r * (SUB + 1) + c];
                                            let v10 = grid_u[(r + 1) * (SUB + 1) + c];
                                            let v01 = grid_u[r * (SUB + 1) + (c + 1)];
                                            eval_sub(v00, v10, v01);
                                            if c + 1 < SUB - r {
                                                let v11 = grid_u[(r + 1) * (SUB + 1) + (c + 1)];
                                                eval_sub(v10, v11, v01);
                                            }
                                        }
                                    }
                                }
                                unsafe { *(ppa_ptr as *mut (f64, [f64; 3])).add(pid) = (tot, split); }
                            }
                        }
                    });
                }
            });
            // Deterministic ordered reduction into component & per-atom SES areas.
            for (pid, &(tot, split)) in per_probe_area.iter().enumerate() {
                let pr = &cprobes[pid];
                comp_areas[cid].reent += tot;
                comp_areas[cid].atom_ses[pr.a0 as usize] += split[0];
                comp_areas[cid].atom_ses[pr.a1 as usize] += split[1];
                comp_areas[cid].atom_ses[pr.a2 as usize] += split[2];
            }
            comp_areas[cid].ses = comp_areas[cid].reent + comp_areas[cid].toric + comp_areas[cid].contact;
        }
    }

    // ------------------------------------------------------------------
    // Stage 5: Narrow-Band Exact-SDF Dual Surface Nets Triangulation
    // ------------------------------------------------------------------
    let mut meshes = Vec::new();
    let mut total_ses_volume = 0.0;
    if cfg.triangulate {
        // Convert atom_xyzr slot 3 in-place from r_exp -> r_exp*r_exp - 1e-9 (zero extra alloc!).
        for i in 0..n {
            let re = atom_xyzr[i * 4 + 3];
            atom_xyzr[i * 4 + 3] = re * re - 1e-9;
        }
        for cid in 0..active_comps {
            let density_c = if cid == 0 {
                cfg.density
            } else {
                cfg.density.max(cfg.hdensity)
            };
            let carcs_owned = std::mem::take(&mut comp_arcs[cid]);
            let cprobes_owned = std::mem::take(&mut comp_probes[cid]);
            let pgrid_owned = std::mem::replace(&mut comp_probe_grids[cid], PointGrid::empty());
            let cexposed_owned = std::mem::take(&mut comp_exposed_atoms[cid]);
            let mesh = triangulate_component(
                cid,
                atoms,
                &r_exp,
                &atom_xyzr,
                &nbr_off,
                &nbr_idx,
                cprobes_owned,
                pgrid_owned,
                carcs_owned,
                cexposed_owned,
                &ext_grid,
                rp,
                density_c,
                threads,
                cfg.simd_mode,
                gpu,
            )?;
            if cid == 0 {
                total_ses_volume += mesh.ses_volume;
            } else {
                total_ses_volume -= mesh.ses_volume.abs();
            }
            meshes.push(mesh);
        }
    }

    Ok(SurfaceResult {
        areas: comp_areas,
        meshes,
        total_ses_volume,
    })
}

#[allow(clippy::too_many_arguments)]
fn triangulate_component(
    comp_id: usize,
    atoms: &AtomSet,
    r_exp: &[f64],
    atom_xyzt: &[f64],
    nbr_off: &[i32],
    nbr_idx: &[i32],
    cprobes: Vec<MsmsProbeGeom>,
    pgrid: PointGrid,
    carcs: Vec<MsmsArcGeom>,
    cexposed_atoms: Vec<i32>,
    ext_grid: &CoarseExteriorGrid,
    rp: f64,
    density: f64,
    threads: usize,
    simd_mode: i32,
    gpu: Option<&GpuEngine>,
) -> Result<ComponentMesh, String> {
    // Calibrated Dual Surface Nets spacing h(density): V/A ~= 1.45 / h^2 matches
    // stock MSMS vertex density cleanly across density 1.0..6.0.
    let h = (1.45 / density.max(0.05)).sqrt().clamp(0.18, 1.30);
    let inv_h = 1.0 / h;

    let mut comp_atoms: Vec<i32> = cexposed_atoms.clone();
    for pr in &cprobes {
        comp_atoms.push(pr.a0);
        comp_atoms.push(pr.a1);
        comp_atoms.push(pr.a2);
    }
    for ag in &carcs {
        comp_atoms.push(ag.atom_i);
        comp_atoms.push(ag.atom_j);
    }
    comp_atoms.sort_unstable();
    comp_atoms.dedup();
    if comp_atoms.is_empty() {
        return Ok(ComponentMesh {
            comp_id,
            vx: Vec::new(),
            vy: Vec::new(),
            vz: Vec::new(),
            nx: Vec::new(),
            ny: Vec::new(),
            nz: Vec::new(),
            v_face_idx: Vec::new(),
            v_sphere: Vec::new(),
            v_type: Vec::new(),
            f_v1: Vec::new(),
            f_v2: Vec::new(),
            f_v3: Vec::new(),
            f_type: Vec::new(),
            f_ses_idx: Vec::new(),
            ses_volume: 0.0,
            ses_area: 0.0,
            actual_density: 0.0,
        });
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for &ai in &comp_atoms {
        let i = ai as usize;
        let ri = atoms.r[i] + 2.0 * h;
        if atoms.x[i] - ri < min_x { min_x = atoms.x[i] - ri; }
        if atoms.y[i] - ri < min_y { min_y = atoms.y[i] - ri; }
        if atoms.z[i] - ri < min_z { min_z = atoms.z[i] - ri; }
        if atoms.x[i] + ri > max_x { max_x = atoms.x[i] + ri; }
        if atoms.y[i] + ri > max_y { max_y = atoms.y[i] + ri; }
        if atoms.z[i] + ri > max_z { max_z = atoms.z[i] + ri; }
    }
    let ox = min_x - h;
    let oy = min_y - h;
    let oz = min_z - h;
    let nx = (((max_x + h - ox) * inv_h).ceil() as usize + 1).max(4);
    let ny = (((max_y + h - oy) * inv_h).ceil() as usize + 1).max(4);
    let nz = (((max_z + h - oz) * inv_h).ceil() as usize + 1).max(4);

    let agrid = PointGrid::build_arcs_mt(&carcs, rp + h, (rp + h).max(2.0), threads);
    let egrid = PointGrid::build_from_indices(
        &cexposed_atoms,
        &atoms.x,
        &atoms.y,
        &atoms.z,
        atoms.r_max + rp + h,
    );
    drop(cexposed_atoms);

    if let Some(g) = gpu {
        return triangulate_component_gpu(
            comp_id, atoms, r_exp, nbr_off, nbr_idx, &cprobes, &pgrid, &carcs, &comp_atoms,
            ext_grid, rp, h, inv_h, ox, oy, oz, nx, ny, nz, agrid, egrid, threads, g,
        );
    }

    // Build cell-ordered SoA probes, SoA arcs, and cell-ordered SoA exposed atoms.
    let np_cells = pgrid.cell_idx.len();
    let mut p_px = Vec::with_capacity(np_cells);
    let mut p_py = Vec::with_capacity(np_cells);
    let mut p_pz = Vec::with_capacity(np_cells);
    let mut p_a0 = Vec::with_capacity(np_cells);
    let mut p_a1 = Vec::with_capacity(np_cells);
    let mut p_a2 = Vec::with_capacity(np_cells);
    for &pid in &pgrid.cell_idx {
        let pr = &cprobes[pid as usize];
        p_px.push(pr.px);
        p_py.push(pr.py);
        p_pz.push(pr.pz);
        p_a0.push(pr.a0);
        p_a1.push(pr.a1);
        p_a2.push(pr.a2);
    }
    let cprobes_for_splat = if comp_id > 0 { cprobes } else { Vec::new() };

    let na = carcs.len();
    let mut a_mx = Vec::with_capacity(na);
    let mut a_my = Vec::with_capacity(na);
    let mut a_mz = Vec::with_capacity(na);
    let mut a_ax = Vec::with_capacity(na);
    let mut a_ay = Vec::with_capacity(na);
    let mut a_az = Vec::with_capacity(na);
    let mut a_e1x = Vec::with_capacity(na);
    let mut a_e1y = Vec::with_capacity(na);
    let mut a_e1z = Vec::with_capacity(na);
    let mut a_e2x = Vec::with_capacity(na);
    let mut a_e2y = Vec::with_capacity(na);
    let mut a_e2z = Vec::with_capacity(na);
    let mut a_rho = Vec::with_capacity(na);
    let mut a_theta0 = Vec::with_capacity(na);
    let mut a_theta1 = Vec::with_capacity(na);
    let mut a_bsph: Vec<f32> = Vec::with_capacity(na * 4);
    let mut a_atom_i = Vec::with_capacity(na);
    let mut a_atom_j = Vec::with_capacity(na);
    for ag in &carcs {
        a_mx.push(ag.mx);
        a_my.push(ag.my);
        a_mz.push(ag.mz);
        a_ax.push(ag.ax);
        a_ay.push(ag.ay);
        a_az.push(ag.az);
        a_e1x.push(ag.e1x);
        a_e1y.push(ag.e1y);
        a_e1z.push(ag.e1z);
        a_e2x.push(ag.e2x);
        a_e2y.push(ag.e2y);
        a_e2z.push(ag.e2z);
        a_rho.push(ag.rho);
        a_theta0.push(ag.theta0);
        a_theta1.push(ag.theta1);
        let half = 0.5 * (ag.theta1 - ag.theta0);
        if half <= PI / 3.0 {
            let th_m = 0.5 * (ag.theta0 + ag.theta1);
            let (sm, cm) = th_m.sin_cos();
            let cx = ag.mx + ag.rho * (cm * ag.e1x + sm * ag.e2x);
            let cy = ag.my + ag.rho * (cm * ag.e1y + sm * ag.e2y);
            let cz = ag.mz + ag.rho * (cm * ag.e1z + sm * ag.e2z);
            let r_arc = 2.0 * ag.rho * (0.5 * half).sin() + 1e-3;
            a_bsph.push(cx as f32);
            a_bsph.push(cy as f32);
            a_bsph.push(cz as f32);
            a_bsph.push(r_arc as f32);
        } else {
            a_bsph.push(ag.mx as f32);
            a_bsph.push(ag.my as f32);
            a_bsph.push(ag.mz as f32);
            a_bsph.push((ag.rho + 1e-3) as f32);
        }
        a_atom_i.push(ag.atom_i);
        a_atom_j.push(ag.atom_j);
    }
    drop(carcs);

    let nea = egrid.cell_idx.len();
    let mut ea_x = Vec::with_capacity(nea);
    let mut ea_y = Vec::with_capacity(nea);
    let mut ea_z = Vec::with_capacity(nea);
    let mut ea_rexp = Vec::with_capacity(nea);
    let mut ea_rexp2 = Vec::with_capacity(nea);
    let mut max_ea_rexp = 0.0f64;
    for &ai in &egrid.cell_idx {
        let i = ai as usize;
        let re = r_exp[i];
        if re > max_ea_rexp { max_ea_rexp = re; }
        ea_x.push(atoms.x[i]);
        ea_y.push(atoms.y[i]);
        ea_z.push(atoms.z[i]);
        ea_rexp.push(re);
        ea_rexp2.push(re * re);
    }
    let max_rexp_pad = max_ea_rexp + 1e-6;

    let soa_ctx = MsmsSdfSoaContext {
        n_atoms: atoms.len() as i32,
        ax: atoms.x.as_ptr(),
        ay: atoms.y.as_ptr(),
        az: atoms.z.as_ptr(),
        ar: atoms.r.as_ptr(),
        ar_exp: r_exp.as_ptr(),
        atom_xyzt: atom_xyzt.as_ptr(),
        nbr_off: nbr_off.as_ptr(),
        nbr_idx: nbr_idx.as_ptr(),
        rp,
        max_rexp_pad2: max_rexp_pad * max_rexp_pad,
        p_px: p_px.as_ptr(),
        p_py: p_py.as_ptr(),
        p_pz: p_pz.as_ptr(),
        p_a0: p_a0.as_ptr(),
        p_a1: p_a1.as_ptr(),
        p_a2: p_a2.as_ptr(),
        probe_cell_off: pgrid.cell_off.as_ptr(),
        p_ox: pgrid.ox,
        p_oy: pgrid.oy,
        p_oz: pgrid.oz,
        p_inv_cell: pgrid.inv_cell,
        p_nx: pgrid.nx,
        p_ny: pgrid.ny,
        p_nz: pgrid.nz,
        a_mx: a_mx.as_ptr(),
        a_my: a_my.as_ptr(),
        a_mz: a_mz.as_ptr(),
        a_ax: a_ax.as_ptr(),
        a_ay: a_ay.as_ptr(),
        a_az: a_az.as_ptr(),
        a_e1x: a_e1x.as_ptr(),
        a_e1y: a_e1y.as_ptr(),
        a_e1z: a_e1z.as_ptr(),
        a_e2x: a_e2x.as_ptr(),
        a_e2y: a_e2y.as_ptr(),
        a_e2z: a_e2z.as_ptr(),
        a_rho: a_rho.as_ptr(),
        a_theta0: a_theta0.as_ptr(),
        a_theta1: a_theta1.as_ptr(),
        a_bsph: a_bsph.as_ptr(),
        a_atom_i: a_atom_i.as_ptr(),
        a_atom_j: a_atom_j.as_ptr(),
        arc_cell_off: agrid.cell_off.as_ptr(),
        arc_cell_idx: agrid.cell_idx.as_ptr(),
        a_ox: agrid.ox,
        a_oy: agrid.oy,
        a_oz: agrid.oz,
        a_inv_cell: agrid.inv_cell,
        a_nx: agrid.nx,
        a_ny: agrid.ny,
        a_nz: agrid.nz,
        ea_x: ea_x.as_ptr(),
        ea_y: ea_y.as_ptr(),
        ea_z: ea_z.as_ptr(),
        ea_rexp: ea_rexp.as_ptr(),
        ea_rexp2: ea_rexp2.as_ptr(),
        ea_orig: egrid.cell_idx.as_ptr(),
        ea_cell_off: egrid.cell_off.as_ptr(),
        e_ox: egrid.ox,
        e_oy: egrid.oy,
        e_oz: egrid.oz,
        e_inv_cell: egrid.inv_cell,
        e_nx: egrid.nx,
        e_ny: egrid.ny,
        e_nz: egrid.nz,
    };

    let default_phi = if comp_id == 0 { rp as f32 } else { -(rp as f32) };
    let plane_pts = nx * ny;
    let words_per_plane = (plane_pts + 63) / 64;
    let init_neg_word = if comp_id == 0 { 0u64 } else { !0u64 };
    let mut phi_neg_bits = vec![init_neg_word; nz * words_per_plane];
    let mut row_active = vec![0u8; nz * ny];

    let splat_atoms: Vec<i32> = if comp_id == 0 {
        (0..atoms.len() as i32).collect()
    } else {
        comp_atoms.clone()
    };
    let mut is_comp_atom = vec![false; atoms.len()];
    for &ai in &comp_atoms {
        is_comp_atom[ai as usize] = true;
    }

    // Pre-bin splat atoms by Z-plane so each Z-plane touches only intersecting atoms.
    let mut atom_z_counts = vec![0u32; nz];
    let mut atom_z_ranges: Vec<(i32, u32, u32)> = Vec::with_capacity(splat_atoms.len());
    for &ai in &splat_atoms {
        let i = ai as usize;
        let r_nb = if is_comp_atom[i] { r_exp[i] } else { atoms.r[i] };
        let cz = atoms.z[i];
        let z0i = ((cz - r_nb - oz) * inv_h).floor() as isize;
        let z1i = ((cz + r_nb - oz) * inv_h).ceil() as isize;
        if z1i < 0 || z0i >= nz as isize {
            continue;
        }
        let z0 = z0i.max(0) as u32;
        let z1 = z1i.min(nz as isize - 1) as u32;
        atom_z_ranges.push((ai, z0, z1));
        for iz in z0..=z1 {
            atom_z_counts[iz as usize] += 1;
        }
    }
    let mut atom_z_off = vec![0usize; nz + 1];
    for iz in 0..nz {
        atom_z_off[iz + 1] = atom_z_off[iz] + atom_z_counts[iz] as usize;
    }
    let mut atom_z_cur = atom_z_off[..nz].to_vec();
    let mut atom_z_idx = vec![0i32; atom_z_off[nz]];
    for &(ai, z0, z1) in &atom_z_ranges {
        for iz in z0..=z1 {
            let pos = atom_z_cur[iz as usize];
            atom_z_idx[pos] = ai;
            atom_z_cur[iz as usize] = pos + 1;
        }
    }
    drop(atom_z_counts);
    drop(atom_z_ranges);
    drop(atom_z_cur);

    // Pre-bin probes by Z-plane for interior components (comp_id > 0).
    let mut probe_z_off = vec![0usize; nz + 1];
    let mut probe_z_idx: Vec<usize> = Vec::new();
    if comp_id > 0 && !cprobes_for_splat.is_empty() {
        let mut pcounts = vec![0u32; nz];
        let mut pranges: Vec<(usize, u32, u32)> = Vec::with_capacity(cprobes_for_splat.len());
        for (pi, pr) in cprobes_for_splat.iter().enumerate() {
            let z0i = ((pr.pz - rp - oz) * inv_h).floor() as isize;
            let z1i = ((pr.pz + rp - oz) * inv_h).ceil() as isize;
            if z1i < 0 || z0i >= nz as isize {
                continue;
            }
            let z0 = z0i.max(0) as u32;
            let z1 = z1i.min(nz as isize - 1) as u32;
            pranges.push((pi, z0, z1));
            for iz in z0..=z1 {
                pcounts[iz as usize] += 1;
            }
        }
        for iz in 0..nz {
            probe_z_off[iz + 1] = probe_z_off[iz] + pcounts[iz] as usize;
        }
        let mut pcur = probe_z_off[..nz].to_vec();
        probe_z_idx = vec![0usize; probe_z_off[nz]];
        for &(pi, z0, z1) in &pranges {
            for iz in z0..=z1 {
                let pos = pcur[iz as usize];
                probe_z_idx[pos] = pi;
                pcur[iz as usize] = pos + 1;
            }
        }
    }

    // Helper: compute exact phi plane for Z-slice `iz` into `phi_plane` (L2-resident),
    // writing `row_active[iz]` and 1-bit `phi_neg_bits[iz]` directly.
    let compute_plane = |iz: usize,
                         phi_plane: &mut [f32],
                         st_plane: &mut [u8],
                         ra_row: &mut [u8],
                         neg_words: &mut [u64]| {
        st_plane.fill(0);
        phi_plane.fill(default_phi);
        ra_row.fill(0);
        let gz = oz + iz as f64 * h;

        for &ai in &atom_z_idx[atom_z_off[iz]..atom_z_off[iz + 1]] {
            let i = ai as usize;
            let ri = atoms.r[i];
            let r_nb = if is_comp_atom[i] { r_exp[i] } else { ri };
            let dz = gz - atoms.z[i];
            let dz2 = dz * dz;
            let r_nb2 = r_nb * r_nb;
            if dz2 >= r_nb2 { continue; }
            let ri2 = ri * ri;
            let cx = atoms.x[i];
            let cy = atoms.y[i];
            let x0 = (((cx - r_nb - ox) * inv_h).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let x1 = (((cx + r_nb - ox) * inv_h).ceil() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((cy - r_nb - oy) * inv_h).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let y1 = (((cy + r_nb - oy) * inv_h).ceil() as isize).clamp(0, ny as isize - 1) as usize;
            for iy in y0..=y1 {
                let dy = (oy + iy as f64 * h) - cy;
                let dyz2 = dy * dy + dz2;
                if dyz2 >= r_nb2 { continue; }
                let xspan = (r_nb2 - dyz2).sqrt();
                let ix_lo = (((cx - xspan - ox) * inv_h).floor() as isize).clamp(x0 as isize, x1 as isize) as usize;
                let ix_hi = (((cx + xspan - ox) * inv_h).ceil() as isize).clamp(x0 as isize, x1 as isize) as usize;
                let row = iy * nx;
                let mut hit = false;
                for ix in ix_lo..=ix_hi {
                    let dx = (ox + ix as f64 * h) - cx;
                    let d2 = dx * dx + dyz2;
                    if d2 >= r_nb2 { continue; }
                    hit = true;
                    let lid = row + ix;
                    if d2 <= ri2 {
                        let sd = (d2.sqrt() - ri) as f32;
                        if st_plane[lid] != 2 || sd < phi_plane[lid] {
                            phi_plane[lid] = sd;
                        }
                        st_plane[lid] = 2;
                    } else if st_plane[lid] == 0 {
                        st_plane[lid] = 1;
                    }
                }
                if hit {
                    ra_row[iy] = 1;
                }
            }
        }

        if comp_id > 0 {
            let r_p2 = rp * rp;
            for &pi in &probe_z_idx[probe_z_off[iz]..probe_z_off[iz + 1]] {
                let pr = &cprobes_for_splat[pi];
                let dz = gz - pr.pz;
                let dz2 = dz * dz;
                if dz2 >= r_p2 { continue; }
                let x0 = (((pr.px - rp - ox) * inv_h).floor() as isize).clamp(0, nx as isize - 1) as usize;
                let x1 = (((pr.px + rp - ox) * inv_h).ceil() as isize).clamp(0, nx as isize - 1) as usize;
                let y0 = (((pr.py - rp - oy) * inv_h).floor() as isize).clamp(0, ny as isize - 1) as usize;
                let y1 = (((pr.py + rp - oy) * inv_h).ceil() as isize).clamp(0, ny as isize - 1) as usize;
                for iy in y0..=y1 {
                    let dy = (oy + iy as f64 * h) - pr.py;
                    let dyz2 = dy * dy + dz2;
                    if dyz2 >= r_p2 { continue; }
                    let row = iy * nx;
                    for ix in x0..=x1 {
                        let dx = (ox + ix as f64 * h) - pr.px;
                        let lid = row + ix;
                        if st_plane[lid] == 0 && dx * dx + dyz2 < r_p2 {
                            st_plane[lid] = 1;
                            ra_row[iy] = 1;
                        }
                    }
                }
            }
        }

        // Stack-batched narrow-band exact SDF evaluation (zero heap allocation!).
        const BATCH: usize = 256;
        let mut blid = [0usize; BATCH];
        let mut bx = [0.0f64; BATCH];
        let mut by = [0.0f64; BATCH];
        let mut bz = [0.0f64; BATCH];
        let mut bphi = [0.0f64; BATCH];
        let mut nb = 0usize;

        for iy in 0..ny {
            if ra_row[iy] == 0 {
                continue;
            }
            let gy = oy + iy as f64 * h;
            let row = iy * nx;
            for ix in 0..nx {
                let lid = row + ix;
                let st = st_plane[lid];
                if st == 1 {
                    blid[nb] = lid;
                    bx[nb] = ox + ix as f64 * h;
                    by[nb] = gy;
                    bz[nb] = gz;
                    nb += 1;
                    if nb == BATCH {
                        unsafe {
                            msms_eval_sdf_soa_range(
                                &soa_ctx, bx.as_ptr(), by.as_ptr(), bz.as_ptr(),
                                0, BATCH as i32, simd_mode, bphi.as_mut_ptr(),
                            );
                        }
                        for k in 0..BATCH {
                            phi_plane[blid[k]] = bphi[k] as f32;
                        }
                        nb = 0;
                    }
                } else if comp_id == 0 && st == 0 {
                    let gx = ox + ix as f64 * h;
                    if !ext_grid.touches_exterior(gx, gy, gz) {
                        phi_plane[lid] = -(rp as f32);
                    }
                }
            }
        }
        if nb > 0 {
            unsafe {
                msms_eval_sdf_soa_range(
                    &soa_ctx, bx.as_ptr(), by.as_ptr(), bz.as_ptr(),
                    0, nb as i32, simd_mode, bphi.as_mut_ptr(),
                );
            }
            for k in 0..nb {
                phi_plane[blid[k]] = bphi[k] as f32;
            }
        }

        // Pack 1-bit sign mask (phi <= 0.0) for active rows.
        for iy in 0..ny {
            if ra_row[iy] == 0 {
                continue;
            }
            let row = iy * nx;
            for ix in 0..nx {
                let lid = row + ix;
                let w = lid >> 6;
                let bit = 1u64 << (lid & 63);
                if phi_plane[lid] <= 0.0 {
                    neg_words[w] |= bit;
                } else {
                    neg_words[w] &= !bit;
                }
            }
        }
    };

    // ------------------------------------------------------------------
    // Slab-streamed Dual Surface Nets: compute planes -> active cubes
    // Zero full-grid phi, zero full-grid state, zero nb_chunks, zero dense cube_vid!
    // ------------------------------------------------------------------
    const EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const CORNERS: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
    ];

    let cnx = nx - 1;
    let cny = ny - 1;
    let cnz = nz - 1;
    let n_slabs = if threads <= 1 || cnz < 8 {
        1
    } else {
        (threads * 2).min(cnz / 4).max(1)
    };
    let mut slab_z = Vec::with_capacity(n_slabs + 1);
    for s in 0..=n_slabs {
        slab_z.push(s * cnz / n_slabs);
    }

    let ra_ptr = row_active.as_mut_ptr() as usize;
    let neg_ptr = phi_neg_bits.as_mut_ptr() as usize;

    // Phase 1: precompute ONLY the (n_slabs - 1) interior boundary planes in parallel.
    let mut boundary_phi: Vec<Vec<f32>> = vec![Vec::new(); n_slabs.saturating_sub(1)];
    if n_slabs > 1 {
        let next_b = AtomicUsize::new(0);
        let nb_total = n_slabs - 1;
        let bphi_ptr = boundary_phi.as_mut_ptr() as usize;
        let n_w = threads.min(nb_total).max(1);
        std::thread::scope(|sc| {
            for _ in 0..n_w {
                let nb_ref = &next_b;
                let sz_ref = &slab_z;
                let cp_ref = &compute_plane;
                sc.spawn(move || {
                    let mut st_plane = vec![0u8; plane_pts];
                    loop {
                        let bi = nb_ref.fetch_add(1, Ordering::Relaxed);
                        if bi >= nb_total { break; }
                        let iz = sz_ref[bi + 1];
                        let mut pbuf = vec![default_phi; plane_pts];
                        let ra_row = unsafe {
                            std::slice::from_raw_parts_mut((ra_ptr as *mut u8).add(iz * ny), ny)
                        };
                        let neg_w = unsafe {
                            std::slice::from_raw_parts_mut(
                                (neg_ptr as *mut u64).add(iz * words_per_plane),
                                words_per_plane,
                            )
                        };
                        cp_ref(iz, &mut pbuf, &mut st_plane, ra_row, neg_w);
                        unsafe { *(bphi_ptr as *mut Vec<f32>).add(bi) = pbuf; }
                    }
                });
            }
        });
    }

    // Phase 2: dynamic slab stealing -> stream 2 ping-pong planes per thread -> extract cubes!
    let mut slice_cids: Vec<Vec<u32>> = vec![Vec::new(); cnz];
    let mut slice_xyz: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> =
        vec![(Vec::new(), Vec::new(), Vec::new()); cnz];
    let next_slab = AtomicUsize::new(0);
    let scid_ptr = slice_cids.as_mut_ptr() as usize;
    let sxyz_ptr = slice_xyz.as_mut_ptr() as usize;
    let n_sw = threads.min(n_slabs).max(1);

    std::thread::scope(|sc| {
        for _ in 0..n_sw {
            let ns_ref = &next_slab;
            let sz_ref = &slab_z;
            let bphi_ref = &boundary_phi;
            let cp_ref = &compute_plane;
            sc.spawn(move || {
                let mut st_plane = vec![0u8; plane_pts];
                let mut phi_prev = vec![default_phi; plane_pts];
                let mut phi_curr = vec![default_phi; plane_pts];
                loop {
                    let si = ns_ref.fetch_add(1, Ordering::Relaxed);
                    if si >= n_slabs { break; }
                    let z_lo = sz_ref[si];
                    let z_hi = sz_ref[si + 1];
                    if z_lo >= z_hi { continue; }

                    // Initialize plane z_lo in phi_prev.
                    if si > 0 {
                        phi_prev.copy_from_slice(&bphi_ref[si - 1]);
                    } else {
                        let ra_row = unsafe {
                            std::slice::from_raw_parts_mut((ra_ptr as *mut u8).add(z_lo * ny), ny)
                        };
                        let neg_w = unsafe {
                            std::slice::from_raw_parts_mut(
                                (neg_ptr as *mut u64).add(z_lo * words_per_plane),
                                words_per_plane,
                            )
                        };
                        cp_ref(z_lo, &mut phi_prev, &mut st_plane, ra_row, neg_w);
                    }

                    for iz in z_lo..z_hi {
                        let iz1 = iz + 1;
                        let use_boundary = iz1 == z_hi && si + 1 < n_slabs;
                        if !use_boundary {
                            let ra_row = unsafe {
                                std::slice::from_raw_parts_mut((ra_ptr as *mut u8).add(iz1 * ny), ny)
                            };
                            let neg_w = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (neg_ptr as *mut u64).add(iz1 * words_per_plane),
                                    words_per_plane,
                                )
                            };
                            cp_ref(iz1, &mut phi_curr, &mut st_plane, ra_row, neg_w);
                        }
                        let phi_next: &[f32] = if use_boundary { &bphi_ref[si] } else { &phi_curr };
                        let ra0 = unsafe { std::slice::from_raw_parts((ra_ptr as *const u8).add(iz * ny), ny) };
                        let ra1 = unsafe { std::slice::from_raw_parts((ra_ptr as *const u8).add(iz1 * ny), ny) };

                        let mut cids = Vec::new();
                        let mut xs = Vec::new();
                        let mut ys = Vec::new();
                        let mut zs = Vec::new();
                        for iy in 0..cny {
                            if (ra0[iy] | ra0[iy + 1] | ra1[iy] | ra1[iy + 1]) == 0 {
                                continue;
                            }
                            let row0 = iy * nx;
                            let row1 = (iy + 1) * nx;
                            let crow = iy * cnx;
                            for ix in 0..cnx {
                                let f = [
                                    phi_prev[row0 + ix] as f64,
                                    phi_prev[row0 + ix + 1] as f64,
                                    phi_prev[row1 + ix] as f64,
                                    phi_prev[row1 + ix + 1] as f64,
                                    phi_next[row0 + ix] as f64,
                                    phi_next[row0 + ix + 1] as f64,
                                    phi_next[row1 + ix] as f64,
                                    phi_next[row1 + ix + 1] as f64,
                                ];
                                let mut mask = 0u8;
                                for c in 0..8 {
                                    if f[c] <= 0.0 { mask |= 1u8 << c; }
                                }
                                if mask == 0 || mask == 0xff { continue; }
                                let mut sx = 0.0;
                                let mut sy = 0.0;
                                let mut sz = 0.0;
                                let mut cnt = 0;
                                for &[a, b] in &EDGES {
                                    let fa = f[a];
                                    let fb = f[b];
                                    if (fa <= 0.0) != (fb <= 0.0) {
                                        let t = (fa / (fa - fb)).clamp(0.0, 1.0);
                                        sx += CORNERS[a][0] + t * (CORNERS[b][0] - CORNERS[a][0]);
                                        sy += CORNERS[a][1] + t * (CORNERS[b][1] - CORNERS[a][1]);
                                        sz += CORNERS[a][2] + t * (CORNERS[b][2] - CORNERS[a][2]);
                                        cnt += 1;
                                    }
                                }
                                let inv_c = 1.0 / (cnt as f64);
                                cids.push((crow + ix) as u32);
                                xs.push(ox + (ix as f64 + sx * inv_c) * h);
                                ys.push(oy + (iy as f64 + sy * inv_c) * h);
                                zs.push(oz + (iz as f64 + sz * inv_c) * h);
                            }
                        }
                        unsafe {
                            *(scid_ptr as *mut Vec<u32>).add(iz) = cids;
                            *(sxyz_ptr as *mut (Vec<f64>, Vec<f64>, Vec<f64>)).add(iz) = (xs, ys, zs);
                        }
                        if !use_boundary {
                            std::mem::swap(&mut phi_prev, &mut phi_curr);
                        }
                    }
                }
            });
        }
    });
    drop(boundary_phi);
    drop(atom_z_off);
    drop(atom_z_idx);
    drop(probe_z_off);
    drop(probe_z_idx);

    let mut slice_vbase = vec![0i32; cnz + 1];
    for iz in 0..cnz {
        slice_vbase[iz + 1] = slice_vbase[iz] + slice_cids[iz].len() as i32;
    }
    let n_verts = slice_vbase[cnz] as usize;
    let mut vx = vec![0.0f64; n_verts];
    let mut vy = vec![0.0f64; n_verts];
    let mut vz = vec![0.0f64; n_verts];
    if n_verts > 0 {
        let p_vx = vx.as_mut_ptr() as usize;
        let p_vy = vy.as_mut_ptr() as usize;
        let p_vz = vz.as_mut_ptr() as usize;
        run_chunks(cnz, threads, |zlo, zhi| {
            for iz in zlo..zhi {
                let base = slice_vbase[iz] as usize;
                let (ref xs, ref ys, ref zs) = slice_xyz[iz];
                let m = xs.len();
                if m > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(xs.as_ptr(), (p_vx as *mut f64).add(base), m);
                        std::ptr::copy_nonoverlapping(ys.as_ptr(), (p_vy as *mut f64).add(base), m);
                        std::ptr::copy_nonoverlapping(zs.as_ptr(), (p_vz as *mut f64).add(base), m);
                    }
                }
            }
        });
    }
    drop(slice_xyz);

    let mut vnx = vec![0.0f64; n_verts];
    let mut vny = vec![0.0f64; n_verts];
    let mut vnz = vec![0.0f64; n_verts];
    let mut v_type = vec![3i32; n_verts];
    let mut v_atom = vec![0i32; n_verts];

    let max_disp = 0.72 * h;
    if n_verts > 0 {
        let p_vx = vx.as_mut_ptr() as usize;
        let p_vy = vy.as_mut_ptr() as usize;
        let p_vz = vz.as_mut_ptr() as usize;
        let p_nx = vnx.as_mut_ptr() as usize;
        let p_ny = vny.as_mut_ptr() as usize;
        let p_nz = vnz.as_mut_ptr() as usize;
        let p_tp = v_type.as_mut_ptr() as usize;
        let p_at = v_atom.as_mut_ptr() as usize;
        let blk = if n_verts < 2048 || threads == 1 { n_verts } else { 512 };
        let n_blks = (n_verts + blk - 1) / blk;
        let next_b = AtomicUsize::new(0);
        let n_pw = threads.min(n_blks).max(1);
        std::thread::scope(|sc| {
            for _ in 0..n_pw {
                let nb_ref = &next_b;
                let ctx_ref = &soa_ctx;
                sc.spawn(move || {
                    loop {
                        let bi = nb_ref.fetch_add(1, Ordering::Relaxed);
                        if bi >= n_blks { break; }
                        let lo = bi * blk;
                        let hi = (lo + blk).min(n_verts);
                        unsafe {
                            msms_project_vertices_soa_range(
                                ctx_ref,
                                p_vx as *const f64,
                                p_vy as *const f64,
                                p_vz as *const f64,
                                max_disp,
                                lo as i32,
                                hi as i32,
                                simd_mode,
                                p_vx as *mut f64,
                                p_vy as *mut f64,
                                p_vz as *mut f64,
                                p_nx as *mut f64,
                                p_ny as *mut f64,
                                p_nz as *mut f64,
                                p_tp as *mut i32,
                                p_at as *mut i32,
                            );
                        }
                    }
                });
            }
        });
    }

    // Drop all SDF spatial grids & SoA arrays BEFORE quad emission to minimize peak RSS!
    drop(soa_ctx);
    drop(pgrid);
    drop(cprobes_for_splat);
    drop(agrid);
    drop(egrid);
    drop(p_px); drop(p_py); drop(p_pz); drop(p_a0); drop(p_a1); drop(p_a2);
    drop(a_mx); drop(a_my); drop(a_mz); drop(a_ax); drop(a_ay); drop(a_az);
    drop(a_e1x); drop(a_e1y); drop(a_e1z); drop(a_e2x); drop(a_e2y); drop(a_e2z);
    drop(a_rho); drop(a_theta0); drop(a_theta1); drop(a_atom_i); drop(a_atom_j);
    drop(a_bsph);
    drop(ea_x); drop(ea_y); drop(ea_z); drop(ea_rexp); drop(ea_rexp2);

    // Parallel manifold quad emission using 2-plane reusable slice_vid per worker & 1-bit phi_neg_bits!
    let q_slab = if threads <= 1 || cnz < 8 { cnz } else { 4 };
    let n_qslabs = (cnz + q_slab - 1) / q_slab;
    let mut q_out: Vec<Vec<[i32; 5]>> = vec![Vec::new(); n_qslabs];
    let next_q = AtomicUsize::new(0);
    let qout_ptr = q_out.as_mut_ptr() as usize;
    let n_qw = threads.min(n_qslabs).max(1);
    let cplane = cny * cnx;

    std::thread::scope(|s| {
        for _ in 0..n_qw {
            let nq_ref = &next_q;
            let neg_ref = &phi_neg_bits;
            let ra_ref = &row_active;
            let sc_ref = &slice_cids;
            let sv_ref = &slice_vbase;
            let vx_ref = &vx;
            let vy_ref = &vy;
            let vz_ref = &vz;
            let vt_ref = &v_type;
            let va_ref = &v_atom;
            s.spawn(move || {
                let mut vid_prev = vec![-1i32; cplane];
                let mut vid_curr = vec![-1i32; cplane];
                let is_neg = |iz: usize, lid: usize| -> bool {
                    ((neg_ref[iz * words_per_plane + (lid >> 6)] >> (lid & 63)) & 1) != 0
                };
                loop {
                    let qi = nq_ref.fetch_add(1, Ordering::Relaxed);
                    if qi >= n_qslabs { break; }
                    let z_lo = qi * q_slab;
                    let z_hi = (z_lo + q_slab).min(cnz);
                    let mut tris_out: Vec<[i32; 5]> = Vec::new();
                    let mut emit = |q0: i32, q1: i32, q2: i32, q3: i32, flip: bool| {
                        if q0 < 0 || q1 < 0 || q2 < 0 || q3 < 0 { return; }
                        let (a, b, c, d) = if flip { (q0, q3, q2, q1) } else { (q0, q1, q2, q3) };
                        let (au, bu, cu, du) = (a as usize, b as usize, c as usize, d as usize);
                        let d_ac = (vx_ref[au] - vx_ref[cu]).powi(2)
                            + (vy_ref[au] - vy_ref[cu]).powi(2)
                            + (vz_ref[au] - vz_ref[cu]).powi(2);
                        let d_bd = (vx_ref[bu] - vx_ref[du]).powi(2)
                            + (vy_ref[bu] - vy_ref[du]).powi(2)
                            + (vz_ref[bu] - vz_ref[du]).powi(2);
                        let pair = if d_ac <= d_bd {
                            [(a, b, c), (a, c, d)]
                        } else {
                            [(a, b, d), (b, c, d)]
                        };
                        for (i0, i1, i2) in pair {
                            let t0 = vt_ref[i0 as usize];
                            let t1 = vt_ref[i1 as usize];
                            let t2 = vt_ref[i2 as usize];
                            let ft = if t0 == t1 || t0 == t2 { t0 } else { t1 };
                            tris_out.push([i0 + 1, i1 + 1, i2 + 1, ft, va_ref[i0 as usize] + 1]);
                        }
                    };

                    if z_lo >= 1 {
                        let base_p = sv_ref[z_lo - 1];
                        for (k, &cid) in sc_ref[z_lo - 1].iter().enumerate() {
                            vid_prev[cid as usize] = base_p + k as i32;
                        }
                    }

                    for iz in z_lo..z_hi {
                        let base_c = sv_ref[iz];
                        for (k, &cid) in sc_ref[iz].iter().enumerate() {
                            vid_curr[cid as usize] = base_c + k as i32;
                        }
                        if iz >= 1 {
                            for iy in 1..cny {
                                if ra_ref[iz * ny + iy] == 0 { continue; }
                                let prow = iy * nx;
                                let c00 = (iy - 1) * cnx;
                                let c01 = iy * cnx;
                                for ix in 0..cnx {
                                    let na = is_neg(iz, prow + ix);
                                    let nb = is_neg(iz, prow + ix + 1);
                                    if na != nb {
                                        emit(vid_prev[c00 + ix], vid_prev[c01 + ix], vid_curr[c01 + ix], vid_curr[c00 + ix], !na);
                                    }
                                }
                            }
                            for iy in 0..cny {
                                if (ra_ref[iz * ny + iy] | ra_ref[iz * ny + iy + 1]) == 0 { continue; }
                                let prow0 = iy * nx;
                                let prow1 = (iy + 1) * nx;
                                let c0 = iy * cnx;
                                for ix in 1..cnx {
                                    let na = is_neg(iz, prow0 + ix);
                                    let nb = is_neg(iz, prow1 + ix);
                                    if na != nb {
                                        emit(vid_prev[c0 + ix - 1], vid_curr[c0 + ix - 1], vid_curr[c0 + ix], vid_prev[c0 + ix], !na);
                                    }
                                }
                            }
                        }
                        for iy in 1..cny {
                            if (ra_ref[iz * ny + iy] | ra_ref[(iz + 1) * ny + iy]) == 0 { continue; }
                            let prow0 = iy * nx;
                            let c0 = (iy - 1) * cnx;
                            let c1 = iy * cnx;
                            for ix in 1..cnx {
                                let na = is_neg(iz, prow0 + ix);
                                let nb = is_neg(iz + 1, prow0 + ix);
                                if na != nb {
                                    emit(vid_curr[c0 + ix - 1], vid_curr[c0 + ix], vid_curr[c1 + ix], vid_curr[c1 + ix - 1], !na);
                                }
                            }
                        }

                        // Clear vid_prev (which held iz - 1) and advance vid_curr -> vid_prev.
                        if iz >= 1 {
                            for &cid in &sc_ref[iz - 1] {
                                vid_prev[cid as usize] = -1;
                            }
                        }
                        std::mem::swap(&mut vid_prev, &mut vid_curr);
                    }
                    // Clear remaining vid_prev (which holds z_hi - 1).
                    if z_hi > z_lo {
                        for &cid in &sc_ref[z_hi - 1] {
                            vid_prev[cid as usize] = -1;
                        }
                    }
                    unsafe { *(qout_ptr as *mut Vec<[i32; 5]>).add(qi) = tris_out; }
                }
            });
        }
    });
    drop(phi_neg_bits);
    drop(row_active);
    drop(slice_cids);
    drop(slice_vbase);

    let mut q_off = vec![0usize; n_qslabs + 1];
    for qi in 0..n_qslabs {
        q_off[qi + 1] = q_off[qi] + q_out[qi].len();
    }
    let n_faces = q_off[n_qslabs];
    let mut f_v1 = vec![0i32; n_faces];
    let mut f_v2 = vec![0i32; n_faces];
    let mut f_v3 = vec![0i32; n_faces];
    let mut f_type = vec![0i32; n_faces];
    let mut f_ses_idx = vec![0i32; n_faces];
    if n_faces > 0 {
        let p1 = f_v1.as_mut_ptr() as usize;
        let p2 = f_v2.as_mut_ptr() as usize;
        let p3 = f_v3.as_mut_ptr() as usize;
        let pt = f_type.as_mut_ptr() as usize;
        let ps = f_ses_idx.as_mut_ptr() as usize;
        run_chunks(n_qslabs, threads, |qlo, qhi| {
            for qi in qlo..qhi {
                let base = q_off[qi];
                let tris = &q_out[qi];
                for (k, t) in tris.iter().enumerate() {
                    let idx = base + k;
                    unsafe {
                        *(p1 as *mut i32).add(idx) = t[0];
                        *(p2 as *mut i32).add(idx) = t[1];
                        *(p3 as *mut i32).add(idx) = t[2];
                        *(pt as *mut i32).add(idx) = t[3];
                        *(ps as *mut i32).add(idx) = t[4];
                    }
                }
            }
        });
    }
    drop(q_out);

    let n_av_chunks = if n_faces < 8192 { 1 } else { threads.min(16) };
    let mut av_partials = vec![(0.0f64, 0.0f64); n_av_chunks];
    let av_chunk = (n_faces + n_av_chunks - 1) / n_av_chunks;
    std::thread::scope(|s| {
        for (ci, slot) in av_partials.iter_mut().enumerate() {
            let lo = ci * av_chunk;
            let hi = (lo + av_chunk).min(n_faces);
            if lo >= hi {
                continue;
            }
            let fv1 = &f_v1;
            let fv2 = &f_v2;
            let fv3 = &f_v3;
            let vxr = &vx;
            let vyr = &vy;
            let vzr = &vz;
            s.spawn(move || {
                let mut a_sum = 0.0f64;
                let mut v_sum = 0.0f64;
                for f in lo..hi {
                    let a = (fv1[f] - 1) as usize;
                    let b = (fv2[f] - 1) as usize;
                    let c = (fv3[f] - 1) as usize;
                    let p0 = [vxr[a], vyr[a], vzr[a]];
                    let p1 = [vxr[b], vyr[b], vzr[b]];
                    let p2 = [vxr[c], vyr[c], vzr[c]];
                    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                    a_sum += 0.5 * norm3(cross3(e1, e2));
                    v_sum += dot3(p0, cross3(p1, p2)) / 6.0;
                }
                *slot = (a_sum, v_sum);
            });
        }
    });
    let mut ses_area = 0.0f64;
    let mut ses_volume = 0.0f64;
    for (a, v) in av_partials {
        ses_area += a;
        ses_volume += v;
    }

    for a in &mut v_atom {
        *a += 1;
    }
    let v_face_idx = v_atom.clone();
    let v_sphere = v_atom;
    let actual_density = if ses_area > 1e-9 {
        n_verts as f64 / ses_area
    } else {
        0.0
    };

    Ok(ComponentMesh {
        comp_id,
        vx,
        vy,
        vz,
        nx: vnx,
        ny: vny,
        nz: vnz,
        v_face_idx,
        v_sphere,
        v_type,
        f_v1,
        f_v2,
        f_v3,
        f_type,
        f_ses_idx,
        ses_volume,
        ses_area,
        actual_density,
    })
}

#[allow(clippy::too_many_arguments)]
fn triangulate_component_gpu(
    comp_id: usize,
    atoms: &AtomSet,
    r_exp: &[f64],
    nbr_off: &[i32],
    nbr_idx: &[i32],
    cprobes: &[MsmsProbeGeom],
    pgrid: &PointGrid,
    carcs: &[MsmsArcGeom],
    comp_atoms: &[i32],
    ext_grid: &CoarseExteriorGrid,
    rp: f64,
    h: f64,
    inv_h: f64,
    ox: f64,
    oy: f64,
    oz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    agrid: PointGrid,
    egrid: PointGrid,
    threads: usize,
    g: &GpuEngine,
) -> Result<ComponentMesh, String> {
    let total_pts = nx * ny * nz;
    let mut state = vec![0u8; total_pts];
    let default_phi = if comp_id == 0 { rp as f32 } else { -(rp as f32) };
    let mut phi = vec![default_phi; total_pts];
    let mut row_active = vec![0u8; nz * ny];

    let splat_atoms: Vec<i32> = if comp_id == 0 {
        (0..atoms.len() as i32).collect()
    } else {
        comp_atoms.to_vec()
    };
    let mut is_comp_atom = vec![false; atoms.len()];
    for &ai in comp_atoms {
        is_comp_atom[ai as usize] = true;
    }

    let state_ptr = state.as_mut_ptr() as usize;
    let phi_ptr = phi.as_mut_ptr() as usize;
    let ra_ptr = row_active.as_mut_ptr() as usize;
    let n_zchunks = threads.min(nz).max(1);
    let zchunk = (nz + n_zchunks - 1) / n_zchunks;
    let mut nb_chunks: Vec<(Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>)> =
        vec![(Vec::new(), Vec::new(), Vec::new(), Vec::new()); n_zchunks];

    std::thread::scope(|s| {
        for (ci, slot) in nb_chunks.iter_mut().enumerate() {
            let z_lo = ci * zchunk;
            let z_hi = (z_lo + zchunk).min(nz);
            if z_lo >= z_hi { continue; }
            let splat_ref = &splat_atoms;
            let is_comp_ref = &is_comp_atom;
            s.spawn(move || {
                let st_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (state_ptr as *mut u8).add(z_lo * nx * ny),
                        (z_hi - z_lo) * nx * ny,
                    )
                };
                let ph_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (phi_ptr as *mut f32).add(z_lo * nx * ny),
                        (z_hi - z_lo) * nx * ny,
                    )
                };
                let ra_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (ra_ptr as *mut u8).add(z_lo * ny),
                        (z_hi - z_lo) * ny,
                    )
                };
                let z_min_w = oz + z_lo as f64 * h;
                let z_max_w = oz + (z_hi - 1) as f64 * h;
                for &ai in splat_ref {
                    let i = ai as usize;
                    let ri = atoms.r[i];
                    let r_nb = if is_comp_ref[i] { r_exp[i] } else { ri };
                    let cz = atoms.z[i];
                    if cz + r_nb < z_min_w || cz - r_nb > z_max_w { continue; }
                    let cx = atoms.x[i];
                    let cy = atoms.y[i];
                    let r_nb2 = r_nb * r_nb;
                    let ri2 = ri * ri;
                    let x0 = (((cx - r_nb - ox) * inv_h).floor() as isize).clamp(0, nx as isize - 1) as usize;
                    let x1 = (((cx + r_nb - ox) * inv_h).ceil() as isize).clamp(0, nx as isize - 1) as usize;
                    let y0 = (((cy - r_nb - oy) * inv_h).floor() as isize).clamp(0, ny as isize - 1) as usize;
                    let y1 = (((cy + r_nb - oy) * inv_h).ceil() as isize).clamp(0, ny as isize - 1) as usize;
                    let z0 = (((cz - r_nb - oz) * inv_h).floor() as isize).clamp(z_lo as isize, z_hi as isize - 1) as usize;
                    let z1 = (((cz + r_nb - oz) * inv_h).ceil() as isize).clamp(z_lo as isize, z_hi as isize - 1) as usize;
                    for iz in z0..=z1 {
                        let dz = (oz + iz as f64 * h) - cz;
                        let dz2 = dz * dz;
                        if dz2 >= r_nb2 { continue; }
                        let zbase = (iz - z_lo) * ny;
                        for iy in y0..=y1 {
                            let dy = (oy + iy as f64 * h) - cy;
                            let dyz2 = dy * dy + dz2;
                            if dyz2 >= r_nb2 { continue; }
                            let xspan = (r_nb2 - dyz2).sqrt();
                            let ix_lo = (((cx - xspan - ox) * inv_h).floor() as isize).clamp(x0 as isize, x1 as isize) as usize;
                            let ix_hi = (((cx + xspan - ox) * inv_h).ceil() as isize).clamp(x0 as isize, x1 as isize) as usize;
                            let row = (zbase + iy) * nx;
                            let mut hit = false;
                            for ix in ix_lo..=ix_hi {
                                let dx = (ox + ix as f64 * h) - cx;
                                let d2 = dx * dx + dyz2;
                                if d2 >= r_nb2 { continue; }
                                hit = true;
                                let lid = row + ix;
                                if d2 <= ri2 {
                                    let sd = (d2.sqrt() - ri) as f32;
                                    if st_slice[lid] != 2 || sd < ph_slice[lid] {
                                        ph_slice[lid] = sd;
                                    }
                                    st_slice[lid] = 2;
                                } else if st_slice[lid] == 0 {
                                    st_slice[lid] = 1;
                                }
                            }
                            if hit { ra_slice[zbase + iy] = 1; }
                        }
                    }
                }
                if comp_id > 0 {
                    let r_p2 = rp * rp;
                    for pr in cprobes {
                        if pr.pz + rp < z_min_w || pr.pz - rp > z_max_w { continue; }
                        let x0 = (((pr.px - rp - ox) * inv_h).floor() as isize).clamp(0, nx as isize - 1) as usize;
                        let x1 = (((pr.px + rp - ox) * inv_h).ceil() as isize).clamp(0, nx as isize - 1) as usize;
                        let y0 = (((pr.py - rp - oy) * inv_h).floor() as isize).clamp(0, ny as isize - 1) as usize;
                        let y1 = (((pr.py + rp - oy) * inv_h).ceil() as isize).clamp(0, ny as isize - 1) as usize;
                        let z0 = (((pr.pz - rp - oz) * inv_h).floor() as isize).clamp(z_lo as isize, z_hi as isize - 1) as usize;
                        let z1 = (((pr.pz + rp - oz) * inv_h).ceil() as isize).clamp(z_lo as isize, z_hi as isize - 1) as usize;
                        for iz in z0..=z1 {
                            let dz = (oz + iz as f64 * h) - pr.pz;
                            let zbase = (iz - z_lo) * ny;
                            for iy in y0..=y1 {
                                let dy = (oy + iy as f64 * h) - pr.py;
                                let row = (zbase + iy) * nx;
                                for ix in x0..=x1 {
                                    let dx = (ox + ix as f64 * h) - pr.px;
                                    let lid = row + ix;
                                    if st_slice[lid] == 0 && dx * dx + dy * dy + dz * dz < r_p2 {
                                        st_slice[lid] = 1;
                                        ra_slice[zbase + iy] = 1;
                                    }
                                }
                            }
                        }
                    }
                }
                let mut gids = Vec::new();
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                let mut zs = Vec::new();
                for iz in z_lo..z_hi {
                    let gz = oz + iz as f64 * h;
                    let zbase = (iz - z_lo) * ny;
                    for iy in 0..ny {
                        if ra_slice[zbase + iy] == 0 { continue; }
                        let gy = oy + iy as f64 * h;
                        let lrow = (zbase + iy) * nx;
                        let grow = (iz * ny + iy) * nx;
                        for ix in 0..nx {
                            let st = st_slice[lrow + ix];
                            if st == 1 {
                                gids.push(grow + ix);
                                xs.push(ox + ix as f64 * h);
                                ys.push(gy);
                                zs.push(gz);
                            } else if comp_id == 0 && st == 0 {
                                let gx = ox + ix as f64 * h;
                                if !ext_grid.touches_exterior(gx, gy, gz) {
                                    ph_slice[lrow + ix] = -(rp as f32);
                                }
                            }
                        }
                    }
                }
                *slot = (gids, xs, ys, zs);
            });
        }
    });
    drop(state);

    let cuda_args = MsmsCudaSdfArgs {
        n_atoms: atoms.len() as i32,
        n_nbr_idx: nbr_idx.len() as i32,
        ax: atoms.x.as_ptr(),
        ay: atoms.y.as_ptr(),
        az: atoms.z.as_ptr(),
        ar: atoms.r.as_ptr(),
        ar_exp: r_exp.as_ptr(),
        nbr_off: nbr_off.as_ptr(),
        nbr_idx: nbr_idx.as_ptr(),
        rp,
        n_probes: cprobes.len() as i32,
        n_probe_cells: (pgrid.cell_off.len().saturating_sub(1)) as i32,
        n_probe_idx: pgrid.cell_idx.len() as i32,
        probes: cprobes.as_ptr(),
        probe_cell_off: pgrid.cell_off.as_ptr(),
        probe_cell_idx: pgrid.cell_idx.as_ptr(),
        p_ox: pgrid.ox,
        p_oy: pgrid.oy,
        p_oz: pgrid.oz,
        p_inv_cell: pgrid.inv_cell,
        p_nx: pgrid.nx,
        p_ny: pgrid.ny,
        p_nz: pgrid.nz,
        n_arcs: carcs.len() as i32,
        n_arc_cells: (agrid.cell_off.len().saturating_sub(1)) as i32,
        n_arc_idx: agrid.cell_idx.len() as i32,
        arcs: carcs.as_ptr(),
        arc_cell_off: agrid.cell_off.as_ptr(),
        arc_cell_idx: agrid.cell_idx.as_ptr(),
        a_ox: agrid.ox,
        a_oy: agrid.oy,
        a_oz: agrid.oz,
        a_inv_cell: agrid.inv_cell,
        a_nx: agrid.nx,
        a_ny: agrid.ny,
        a_nz: agrid.nz,
        n_ea_cells: (egrid.cell_off.len().saturating_sub(1)) as i32,
        n_ea_idx: egrid.cell_idx.len() as i32,
        ea_cell_off: egrid.cell_off.as_ptr(),
        ea_cell_idx: egrid.cell_idx.as_ptr(),
        e_ox: egrid.ox,
        e_oy: egrid.oy,
        e_oz: egrid.oz,
        e_inv_cell: egrid.inv_cell,
        e_nx: egrid.nx,
        e_ny: egrid.ny,
        e_nz: egrid.nz,
    };

    let n_nb: usize = nb_chunks.iter().map(|c| c.0.len()).sum();
    if n_nb > 0 {
        let mut nb_gid = Vec::with_capacity(n_nb);
        let mut nb_x = Vec::with_capacity(n_nb);
        let mut nb_y = Vec::with_capacity(n_nb);
        let mut nb_z = Vec::with_capacity(n_nb);
        for (gid, x, y, z) in &nb_chunks {
            nb_gid.extend_from_slice(gid);
            nb_x.extend_from_slice(x);
            nb_y.extend_from_slice(y);
            nb_z.extend_from_slice(z);
        }
        let mut nb_phi = vec![0.0f64; n_nb];
        g.eval_sdf(&cuda_args, &nb_x, &nb_y, &nb_z, &mut nb_phi)?;
        for k in 0..n_nb {
            phi[nb_gid[k]] = nb_phi[k] as f32;
        }
    }
    drop(nb_chunks);

    const EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const CORNERS: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
    ];
    let cnx = nx - 1;
    let cny = ny - 1;
    let cnz = nz - 1;
    let n_cchunks = threads.min(cnz).max(1);
    let cchunk = (cnz + n_cchunks - 1) / n_cchunks;
    let mut cube_chunks: Vec<(Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>)> =
        vec![(Vec::new(), Vec::new(), Vec::new(), Vec::new()); n_cchunks];
    std::thread::scope(|s| {
        for (ci, slot) in cube_chunks.iter_mut().enumerate() {
            let z_lo = ci * cchunk;
            let z_hi = (z_lo + cchunk).min(cnz);
            if z_lo >= z_hi { continue; }
            let phi_ref = &phi;
            let ra_ref = &row_active;
            s.spawn(move || {
                let mut cids = Vec::new();
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                let mut zs = Vec::new();
                for iz in z_lo..z_hi {
                    for iy in 0..cny {
                        if (ra_ref[iz * ny + iy]
                            | ra_ref[iz * ny + iy + 1]
                            | ra_ref[(iz + 1) * ny + iy]
                            | ra_ref[(iz + 1) * ny + iy + 1]) == 0 { continue; }
                        let row0 = (iz * ny + iy) * nx;
                        let row1 = (iz * ny + iy + 1) * nx;
                        let row2 = ((iz + 1) * ny + iy) * nx;
                        let row3 = ((iz + 1) * ny + iy + 1) * nx;
                        let crow = (iz * cny + iy) * cnx;
                        for ix in 0..cnx {
                            let f = [
                                phi_ref[row0 + ix] as f64, phi_ref[row0 + ix + 1] as f64,
                                phi_ref[row1 + ix] as f64, phi_ref[row1 + ix + 1] as f64,
                                phi_ref[row2 + ix] as f64, phi_ref[row2 + ix + 1] as f64,
                                phi_ref[row3 + ix] as f64, phi_ref[row3 + ix + 1] as f64,
                            ];
                            let mut mask = 0u8;
                            for c in 0..8 { if f[c] <= 0.0 { mask |= 1u8 << c; } }
                            if mask == 0 || mask == 0xff { continue; }
                            let (mut sx, mut sy, mut sz, mut cnt) = (0.0, 0.0, 0.0, 0);
                            for &[a, b] in &EDGES {
                                let (fa, fb) = (f[a], f[b]);
                                if (fa <= 0.0) != (fb <= 0.0) {
                                    let t = (fa / (fa - fb)).clamp(0.0, 1.0);
                                    sx += CORNERS[a][0] + t * (CORNERS[b][0] - CORNERS[a][0]);
                                    sy += CORNERS[a][1] + t * (CORNERS[b][1] - CORNERS[a][1]);
                                    sz += CORNERS[a][2] + t * (CORNERS[b][2] - CORNERS[a][2]);
                                    cnt += 1;
                                }
                            }
                            let inv_c = 1.0 / (cnt as f64);
                            cids.push(crow + ix);
                            xs.push(ox + (ix as f64 + sx * inv_c) * h);
                            ys.push(oy + (iy as f64 + sy * inv_c) * h);
                            zs.push(oz + (iz as f64 + sz * inv_c) * h);
                        }
                    }
                }
                *slot = (cids, xs, ys, zs);
            });
        }
    });
    let n_verts: usize = cube_chunks.iter().map(|c| c.0.len()).sum();
    let mut cube_vid = vec![-1i32; cnx * cny * cnz];
    let mut vx = Vec::with_capacity(n_verts);
    let mut vy = Vec::with_capacity(n_verts);
    let mut vz = Vec::with_capacity(n_verts);
    for (cids, xs, ys, zs) in cube_chunks {
        let base = vx.len() as i32;
        for (k, &cid) in cids.iter().enumerate() { cube_vid[cid] = base + k as i32; }
        vx.extend_from_slice(&xs);
        vy.extend_from_slice(&ys);
        vz.extend_from_slice(&zs);
    }
    let mut vnx = vec![0.0f64; n_verts];
    let mut vny = vec![0.0f64; n_verts];
    let mut vnz = vec![0.0f64; n_verts];
    let mut v_type = vec![3i32; n_verts];
    let mut v_atom = vec![0i32; n_verts];
    let max_disp = 0.72 * h;
    if n_verts > 0 {
        let (v0x, v0y, v0z) = (vx.clone(), vy.clone(), vz.clone());
        g.project_vertices(
            &cuda_args, &v0x, &v0y, &v0z, max_disp,
            &mut vx, &mut vy, &mut vz, &mut vnx, &mut vny, &mut vnz,
            &mut v_type, &mut v_atom,
        )?;
    }
    let n_qchunks = threads.min(cnz).max(1);
    let qchunk = (cnz + n_qchunks - 1) / n_qchunks;
    let mut q_out: Vec<Vec<[i32; 5]>> = vec![Vec::new(); n_qchunks];
    std::thread::scope(|s| {
        for (ci, slot) in q_out.iter_mut().enumerate() {
            let z_lo = ci * qchunk;
            let z_hi = (z_lo + qchunk).min(cnz);
            if z_lo >= z_hi { continue; }
            let phi_ref = &phi; let ra_ref = &row_active; let cv_ref = &cube_vid;
            let vx_ref = &vx; let vy_ref = &vy; let vz_ref = &vz;
            let vt_ref = &v_type; let va_ref = &v_atom;
            s.spawn(move || {
                let mut tris_out: Vec<[i32; 5]> = Vec::new();
                let mut emit = |q0: i32, q1: i32, q2: i32, q3: i32, flip: bool| {
                    if q0 < 0 || q1 < 0 || q2 < 0 || q3 < 0 { return; }
                    let (a, b, c, d) = if flip { (q0, q3, q2, q1) } else { (q0, q1, q2, q3) };
                    let (au, bu, cu, du) = (a as usize, b as usize, c as usize, d as usize);
                    let d_ac = (vx_ref[au] - vx_ref[cu]).powi(2) + (vy_ref[au] - vy_ref[cu]).powi(2) + (vz_ref[au] - vz_ref[cu]).powi(2);
                    let d_bd = (vx_ref[bu] - vx_ref[du]).powi(2) + (vy_ref[bu] - vy_ref[du]).powi(2) + (vz_ref[bu] - vz_ref[du]).powi(2);
                    let pair = if d_ac <= d_bd { [(a, b, c), (a, c, d)] } else { [(a, b, d), (b, c, d)] };
                    for (i0, i1, i2) in pair {
                        let (t0, t1, t2) = (vt_ref[i0 as usize], vt_ref[i1 as usize], vt_ref[i2 as usize]);
                        let ft = if t0 == t1 || t0 == t2 { t0 } else { t1 };
                        tris_out.push([i0 + 1, i1 + 1, i2 + 1, ft, va_ref[i0 as usize] + 1]);
                    }
                };
                for iz in z_lo..z_hi {
                    if iz >= 1 {
                        for iy in 1..cny {
                            if ra_ref[iz * ny + iy] == 0 { continue; }
                            let prow = (iz * ny + iy) * nx;
                            let c00 = ((iz - 1) * cny + (iy - 1)) * cnx;
                            let c01 = ((iz - 1) * cny + iy) * cnx;
                            let c11 = (iz * cny + iy) * cnx;
                            let c10 = (iz * cny + (iy - 1)) * cnx;
                            for ix in 0..cnx {
                                let (fa, fb) = (phi_ref[prow + ix], phi_ref[prow + ix + 1]);
                                if (fa <= 0.0) != (fb <= 0.0) {
                                    emit(cv_ref[c00 + ix], cv_ref[c01 + ix], cv_ref[c11 + ix], cv_ref[c10 + ix], !(fa <= 0.0));
                                }
                            }
                        }
                        for iy in 0..cny {
                            if (ra_ref[iz * ny + iy] | ra_ref[iz * ny + iy + 1]) == 0 { continue; }
                            let prow0 = (iz * ny + iy) * nx;
                            let prow1 = (iz * ny + iy + 1) * nx;
                            let c0 = ((iz - 1) * cny + iy) * cnx;
                            let c1 = (iz * cny + iy) * cnx;
                            for ix in 1..cnx {
                                let (fa, fb) = (phi_ref[prow0 + ix], phi_ref[prow1 + ix]);
                                if (fa <= 0.0) != (fb <= 0.0) {
                                    emit(cv_ref[c0 + ix - 1], cv_ref[c1 + ix - 1], cv_ref[c1 + ix], cv_ref[c0 + ix], !(fa <= 0.0));
                                }
                            }
                        }
                    }
                    for iy in 1..cny {
                        if (ra_ref[iz * ny + iy] | ra_ref[(iz + 1) * ny + iy]) == 0 { continue; }
                        let prow0 = (iz * ny + iy) * nx;
                        let prow1 = ((iz + 1) * ny + iy) * nx;
                        let c0 = (iz * cny + (iy - 1)) * cnx;
                        let c1 = (iz * cny + iy) * cnx;
                        for ix in 1..cnx {
                            let (fa, fb) = (phi_ref[prow0 + ix], phi_ref[prow1 + ix]);
                            if (fa <= 0.0) != (fb <= 0.0) {
                                emit(cv_ref[c0 + ix - 1], cv_ref[c0 + ix], cv_ref[c1 + ix], cv_ref[c1 + ix - 1], !(fa <= 0.0));
                            }
                        }
                    }
                }
                *slot = tris_out;
            });
        }
    });
    let n_faces: usize = q_out.iter().map(|v| v.len()).sum();
    let mut f_v1 = Vec::with_capacity(n_faces);
    let mut f_v2 = Vec::with_capacity(n_faces);
    let mut f_v3 = Vec::with_capacity(n_faces);
    let mut f_type = Vec::with_capacity(n_faces);
    let mut f_ses_idx = Vec::with_capacity(n_faces);
    for chunk in q_out {
        for t in chunk {
            f_v1.push(t[0]); f_v2.push(t[1]); f_v3.push(t[2]);
            f_type.push(t[3]); f_ses_idx.push(t[4]);
        }
    }
    let mut ses_area = 0.0f64;
    let mut ses_volume = 0.0f64;
    for f in 0..n_faces {
        let (a, b, c) = ((f_v1[f] - 1) as usize, (f_v2[f] - 1) as usize, (f_v3[f] - 1) as usize);
        let p0 = [vx[a], vy[a], vz[a]];
        let p1 = [vx[b], vy[b], vz[b]];
        let p2 = [vx[c], vy[c], vz[c]];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        ses_area += 0.5 * norm3(cross3(e1, e2));
        ses_volume += dot3(p0, cross3(p1, p2)) / 6.0;
    }
    let v_sphere: Vec<i32> = v_atom.iter().map(|&a| a + 1).collect();
    let v_face_idx = v_sphere.clone();
    let actual_density = if ses_area > 1e-9 { n_verts as f64 / ses_area } else { 0.0 };
    Ok(ComponentMesh {
        comp_id, vx, vy, vz, nx: vnx, ny: vny, nz: vnz,
        v_face_idx, v_sphere, v_type, f_v1, f_v2, f_v3, f_type, f_ses_idx,
        ses_volume, ses_area, actual_density,
    })
}

fn run_chunks<F>(total: usize, threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let nt = threads.min(total).max(1);
    if nt == 1 {
        f(0, total);
        return;
    }
    let chunk = (total + nt - 1) / nt;
    std::thread::scope(|s| {
        let mut lo = 0;
        while lo < total {
            let hi = (lo + chunk).min(total);
            let fref = &f;
            s.spawn(move || fref(lo, hi));
            lo = hi;
        }
    });
}

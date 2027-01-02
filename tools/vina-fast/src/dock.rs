use std::f64::consts::PI;

use crate::grid::ReceptorGrid;
use crate::pdbqt::Ligand;
use crate::scoring::ScoreBreakdown;

/// Search box definition (center + full dimensions in Angstroms).
#[derive(Debug, Clone, Copy)]
pub struct SearchBox {
    pub center: [f64; 3],
    pub size: [f64; 3],
}

impl SearchBox {
    pub fn half_size(&self) -> [f64; 3] {
        [self.size[0] * 0.5, self.size[1] * 0.5, self.size[2] * 0.5]
    }

    pub fn clamp(&self, p: [f64; 3]) -> [f64; 3] {
        let h = self.half_size();
        [
            p[0].clamp(self.center[0] - h[0], self.center[0] + h[0]),
            p[1].clamp(self.center[1] - h[1], self.center[1] + h[1]),
            p[2].clamp(self.center[2] - h[2], self.center[2] + h[2]),
        ]
    }
}

/// Deterministic `SplitMix64` PRNG (zero dependencies).
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derive an independent deterministic stream seed for `(base_seed, ligand_idx, run_idx)`.
    pub fn derive(base_seed: u64, ligand_idx: usize, run_idx: usize) -> Self {
        let mut r = Self::new(base_seed ^ 0x9E37_79B9_7F4A_7C15);
        r.state = r.next_u64() ^ ((ligand_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        r.state = r.next_u64() ^ ((run_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        let _ = r.next_u64();
        r
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    /// Uniform random unit quaternion via Shoemake's method.
    pub fn random_unit_quat(&mut self) -> [f64; 4] {
        let u1 = self.next_f64();
        let u2 = self.next_f64() * 2.0 * PI;
        let u3 = self.next_f64() * 2.0 * PI;
        let s1 = (1.0 - u1).sqrt();
        let s2 = u1.sqrt();
        [s1 * u2.sin(), s1 * u2.cos(), s2 * u3.sin(), s2 * u3.cos()]
    }

    /// Box-Muller standard normal sample.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64() * 2.0 * PI;
        (-2.0 * u1.ln()).sqrt() * u2.cos()
    }
}

/// Ligand conformation in rigid-body + internal torsion coordinates.
#[derive(Debug, Clone)]
pub struct PoseState {
    pub translation: [f64; 3],
    pub quat: [f64; 4], // [w, x, y, z] unit quaternion
    pub torsions: Vec<f64>,
}

/// A docked output mode.
#[derive(Debug, Clone)]
pub struct DockedPose {
    pub mode: usize,
    pub score: ScoreBreakdown,
    pub rmsd_lb: f64,
    pub coords: Vec<[f64; 3]>,
}

#[inline]
fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if norm < 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let inv = 1.0 / norm;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    }
}

#[inline]
fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Rotate point `p` around axis passing through `origin` with unit direction `axis` by `angle`.
#[inline]
fn rodrigues_rotate(p: [f64; 3], origin: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let vx = p[0] - origin[0];
    let vy = p[1] - origin[1];
    let vz = p[2] - origin[2];
    let c = angle.cos();
    let s = angle.sin();
    let dot = axis[0] * vx + axis[1] * vy + axis[2] * vz;
    let cx = axis[1] * vz - axis[2] * vy;
    let cy = axis[2] * vx - axis[0] * vz;
    let cz = axis[0] * vy - axis[1] * vx;
    let k = (1.0 - c) * dot;
    [
        origin[0] + vx * c + cx * s + axis[0] * k,
        origin[1] + vy * c + cy * s + axis[1] * k,
        origin[2] + vz * c + cz * s + axis[2] * k,
    ]
}

/// Materialize Cartesian heavy-atom coordinates from `state` relative to `ref_center`.
pub fn apply_pose(
    ligand: &Ligand,
    ref_center: [f64; 3],
    state: &PoseState,
    out: &mut [[f64; 3]],
) {
    // 1. Copy input coordinates.
    for (i, a) in ligand.atoms.iter().enumerate() {
        out[i] = a.pos;
    }
    // 2. Apply internal torsion rotations in parent-before-child order.
    for (bi, branch) in ligand.branches.iter().enumerate() {
        let angle = state.torsions[bi];
        if angle.abs() < 1e-12 {
            continue;
        }
        let origin = out[branch.parent_idx];
        let child = out[branch.child_idx];
        let ax = child[0] - origin[0];
        let ay = child[1] - origin[1];
        let az = child[2] - origin[2];
        let len = (ax * ax + ay * ay + az * az).sqrt();
        if len < 1e-9 {
            continue;
        }
        let inv = 1.0 / len;
        let axis = [ax * inv, ay * inv, az * inv];
        for &ai in &branch.rotating_atoms {
            out[ai] = rodrigues_rotate(out[ai], origin, axis, angle);
        }
    }
    // 3. Apply rigid-body rotation around `ref_center` + translation.
    let q = quat_normalize(state.quat);
    for p in out.iter_mut() {
        let rel = [
            p[0] - ref_center[0],
            p[1] - ref_center[1],
            p[2] - ref_center[2],
        ];
        let rot = quat_rotate(q, rel);
        p[0] = rot[0] + state.translation[0];
        p[1] = rot[1] + state.translation[1];
        p[2] = rot[2] + state.translation[2];
    }
}

/// Project Cartesian atomic gradients onto rigid-body translation (3),
/// angular velocity/rotation (3), and torsion angles (`n_branches`).
fn project_gradients(
    ligand: &Ligand,
    coords: &[[f64; 3]],
    atom_grads: &[[f64; 3]],
    center: [f64; 3],
    out_grad: &mut [f64],
) {
    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut fz = 0.0;
    let mut tx = 0.0;
    let mut ty = 0.0;
    let mut tz = 0.0;

    for (p, g) in coords.iter().zip(atom_grads.iter()) {
        fx += g[0];
        fy += g[1];
        fz += g[2];
        let rx = p[0] - center[0];
        let ry = p[1] - center[1];
        let rz = p[2] - center[2];
        tx += ry * g[2] - rz * g[1];
        ty += rz * g[0] - rx * g[2];
        tz += rx * g[1] - ry * g[0];
    }

    out_grad[0] = fx;
    out_grad[1] = fy;
    out_grad[2] = fz;
    out_grad[3] = tx;
    out_grad[4] = ty;
    out_grad[5] = tz;

    for (bi, branch) in ligand.branches.iter().enumerate() {
        let o = coords[branch.parent_idx];
        let c = coords[branch.child_idx];
        let ax = c[0] - o[0];
        let ay = c[1] - o[1];
        let az = c[2] - o[2];
        let len = (ax * ax + ay * ay + az * az).sqrt();
        if len < 1e-9 {
            out_grad[6 + bi] = 0.0;
            continue;
        }
        let inv = 1.0 / len;
        let axis = [ax * inv, ay * inv, az * inv];
        let mut dtau = 0.0;
        for &ai in &branch.rotating_atoms {
            let rx = coords[ai][0] - o[0];
            let ry = coords[ai][1] - o[1];
            let rz = coords[ai][2] - o[2];
            let g = atom_grads[ai];
            // dE/dtheta = axis . (r x g)
            let crx = ry * g[2] - rz * g[1];
            let cry = rz * g[0] - rx * g[2];
            let crz = rx * g[1] - ry * g[0];
            dtau += axis[0] * crx + axis[1] * cry + axis[2] * crz;
        }
        out_grad[6 + bi] = dtau;
    }
}

/// Apply a small step `alpha * dir` in generalized coordinates onto `state`.
fn step_state(base: &PoseState, dir: &[f64], alpha: f64, sbox: &SearchBox, out: &mut PoseState) {
    out.translation = sbox.clamp([
        base.translation[0] + alpha * dir[0],
        base.translation[1] + alpha * dir[1],
        base.translation[2] + alpha * dir[2],
    ]);

    let wx = alpha * dir[3];
    let wy = alpha * dir[4];
    let wz = alpha * dir[5];
    let angle = (wx * wx + wy * wy + wz * wz).sqrt();
    if angle > 1e-12 {
        let half = 0.5 * angle;
        let s = half.sin() / angle;
        let dq = [half.cos(), wx * s, wy * s, wz * s];
        out.quat = quat_normalize(quat_mul(dq, base.quat));
    } else {
        out.quat = base.quat;
    }

    for (i, t) in out.torsions.iter_mut().enumerate() {
        *t = base.torsions[i] + alpha * dir[6 + i];
    }
}

struct RefineBuf {
    coords: Vec<[f64; 3]>,
    atom_grads: Vec<[f64; 3]>,
}

/// BFGS-lite local refinement using projected analytical gradients and Barzilai-Borwein
/// step scaling with backtracking Armijo line search.
fn local_refine_bfgs_lite(
    grid: &ReceptorGrid,
    ligand: &Ligand,
    ref_center: [f64; 3],
    sbox: &SearchBox,
    state: &mut PoseState,
    buf: &mut RefineBuf,
    max_iters: usize,
) -> f64 {
    let dof = 6 + ligand.branches.len();
    let mut g = vec![0.0; dof];
    let mut prev_g = vec![0.0; dof];
    let mut prev_step = vec![0.0; dof];
    let mut dir = vec![0.0; dof];
    let mut trial = state.clone();

    apply_pose(ligand, ref_center, state, &mut buf.coords);
    let mut cur_e = grid.energy_and_grad(ligand, &buf.coords, &mut buf.atom_grads);
    project_gradients(ligand, &buf.coords, &buf.atom_grads, state.translation, &mut g);

    let mut step_scale = 0.05_f64;

    for iter in 0..max_iters {
        let gnorm2: f64 = g.iter().map(|v| v * v).sum();
        if gnorm2 < 1e-6 || !gnorm2.is_finite() {
            break;
        }
        let gnorm = gnorm2.sqrt();
        // Clamp initial step displacement so early clashes don't explode.
        let max_dir = 0.5_f64;
        for i in 0..dof {
            dir[i] = -g[i];
        }
        let alpha0 = if iter > 0 {
            let mut sy = 0.0;
            let mut ss = 0.0;
            for i in 0..dof {
                let y = g[i] - prev_g[i];
                sy += prev_step[i] * y;
                ss += prev_step[i] * prev_step[i];
            }
            if sy > 1e-12 && ss > 1e-12 {
                (ss / sy).clamp(1e-4, 0.25)
            } else {
                step_scale.min(max_dir / gnorm)
            }
        } else {
            (0.1 / gnorm).min(0.08)
        };

        let mut alpha = alpha0;
        let mut accepted = false;
        let mut best_e = cur_e;

        for _ in 0..6 {
            step_state(state, &dir, alpha, sbox, &mut trial);
            apply_pose(ligand, ref_center, &trial, &mut buf.coords);
            let e_try = grid.energy_and_grad(ligand, &buf.coords, &mut buf.atom_grads);
            if e_try.is_finite() && e_try < cur_e - 1e-6 {
                best_e = e_try;
                accepted = true;
                break;
            }
            alpha *= 0.4;
        }

        if !accepted {
            break;
        }

        for i in 0..dof {
            prev_g[i] = g[i];
            prev_step[i] = alpha * dir[i];
        }
        state.clone_from(&trial);
        cur_e = best_e;
        step_scale = (alpha * 1.2).clamp(1e-4, 0.15);
        project_gradients(ligand, &buf.coords, &buf.atom_grads, state.translation, &mut g);
    }

    cur_e
}

/// Heavy-atom RMSD between two coordinate sets of equal length.
pub fn rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut sum = 0.0;
    for (pa, pb) in a.iter().zip(b.iter()) {
        let dx = pa[0] - pb[0];
        let dy = pa[1] - pb[1];
        let dz = pa[2] - pb[2];
        sum += dx * dx + dy * dy + dz * dz;
    }
    (sum / a.len() as f64).sqrt()
}

/// Run deterministic Monte-Carlo + BFGS-lite docking for one ligand.
pub fn dock_ligand(
    grid: &ReceptorGrid,
    ligand: &Ligand,
    sbox: &SearchBox,
    exhaustiveness: usize,
    num_modes: usize,
    base_seed: u64,
    ligand_idx: usize,
) -> Vec<DockedPose> {
    let n_atoms = ligand.atoms.len();
    let ref_center = ligand.center();
    let n_runs = exhaustiveness.max(1);
    let mc_steps = 20usize;
    let refine_iters = 20usize;

    let mut buf = RefineBuf {
        coords: vec![[0.0; 3]; n_atoms],
        atom_grads: vec![[0.0; 3]; n_atoms],
    };
    let mut candidates: Vec<(ScoreBreakdown, Vec<[f64; 3]>)> = Vec::with_capacity(n_runs);
    let h = sbox.half_size();

    for run_idx in 0..n_runs {
        let mut rng = Rng::derive(base_seed, ligand_idx, run_idx);
        let mut cur = PoseState {
            translation: [
                rng.uniform(sbox.center[0] - h[0], sbox.center[0] + h[0]),
                rng.uniform(sbox.center[1] - h[1], sbox.center[1] + h[1]),
                rng.uniform(sbox.center[2] - h[2], sbox.center[2] + h[2]),
            ],
            quat: rng.random_unit_quat(),
            torsions: (0..ligand.branches.len())
                .map(|_| rng.uniform(-PI, PI))
                .collect(),
        };

        let mut cur_e = local_refine_bfgs_lite(
            grid,
            ligand,
            ref_center,
            sbox,
            &mut cur,
            &mut buf,
            refine_iters,
        );
        let mut best_state = cur.clone();
        let mut best_e = cur_e;

        let mut trial = cur.clone();
        for _ in 0..mc_steps {
            // Mutate translation, orientation, or a torsion angle.
            trial.clone_from(&cur);
            let move_kind = rng.next_u64() % 3;
            match move_kind {
                0 => {
                    trial.translation = sbox.clamp([
                        cur.translation[0] + rng.normal() * 1.5,
                        cur.translation[1] + rng.normal() * 1.5,
                        cur.translation[2] + rng.normal() * 1.5,
                    ]);
                }
                1 => {
                    let rx = rng.normal() * 0.35;
                    let ry = rng.normal() * 0.35;
                    let rz = rng.normal() * 0.35;
                    let ang = (rx * rx + ry * ry + rz * rz).sqrt();
                    if ang > 1e-9 {
                        let s = (0.5 * ang).sin() / ang;
                        let dq = [(0.5 * ang).cos(), rx * s, ry * s, rz * s];
                        trial.quat = quat_normalize(quat_mul(dq, cur.quat));
                    }
                }
                _ => {
                    if !trial.torsions.is_empty() {
                        let ti = (rng.next_u64() as usize) % trial.torsions.len();
                        trial.torsions[ti] = rng.uniform(-PI, PI);
                    } else {
                        trial.translation = sbox.clamp([
                            cur.translation[0] + rng.normal() * 1.0,
                            cur.translation[1] + rng.normal() * 1.0,
                            cur.translation[2] + rng.normal() * 1.0,
                        ]);
                    }
                }
            }

            let e_try = local_refine_bfgs_lite(
                grid,
                ligand,
                ref_center,
                sbox,
                &mut trial,
                &mut buf,
                refine_iters / 2,
            );

            // Metropolis accept at kT ~ 1.2 kcal/mol
            let de = e_try - cur_e;
            if de <= 0.0 || rng.next_f64() < (-de / 1.2).exp() {
                cur.clone_from(&trial);
                cur_e = e_try;
                if e_try < best_e {
                    best_e = e_try;
                    best_state.clone_from(&trial);
                }
            }
        }

        // Final polish on best state from this run.
        let _ = local_refine_bfgs_lite(
            grid,
            ligand,
            ref_center,
            sbox,
            &mut best_state,
            &mut buf,
            refine_iters,
        );
        apply_pose(ligand, ref_center, &best_state, &mut buf.coords);
        let score = grid.score_pose(ligand, &buf.coords);
        candidates.push((score, buf.coords.clone()));
    }

    // Deterministic sort by affinity, then inter, then raw total.
    candidates.sort_by(|a, b| {
        a.0.affinity
            .total_cmp(&b.0.affinity)
            .then_with(|| a.0.inter.total_cmp(&b.0.inter))
            .then_with(|| a.0.total_raw.total_cmp(&b.0.total_raw))
    });

    // Cluster poses keeping distinct representatives (RMSD >= 1.5 A) up to `num_modes`.
    let mut modes: Vec<DockedPose> = Vec::with_capacity(num_modes.max(1));
    for (score, c) in candidates {
        if modes.len() >= num_modes.max(1) {
            break;
        }
        let distinct = modes.iter().all(|m| rmsd(&m.coords, &c) >= 1.5);
        if distinct || modes.is_empty() {
            let rmsd_lb = modes
                .first()
                .map(|m| rmsd(&m.coords, &c))
                .unwrap_or(0.0);
            modes.push(DockedPose {
                mode: modes.len() + 1,
                score,
                rmsd_lb,
                coords: c,
            });
        }
    }

    modes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdbqt::{parse_ligands_str, parse_receptor_str};

    #[test]
    fn docking_is_deterministic_across_repeats() {
        let rec_txt = "\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C
ATOM      2  O   ALA A   1       3.500   0.000   0.000  1.00  0.00    -0.400 OA
ATOM      3  N   ALA A   1       0.000   3.800   0.000  1.00  0.00    -0.300 NA
ATOM      4  C   ALA A   1       3.200   3.400   1.200  1.00  0.00     0.000 C
";
        let lig_txt = "\
ROOT
ATOM      1  C1  UNL     1       1.500   1.500   1.000  1.00  0.00     0.000 C
ATOM      2  O1  UNL     1       2.700   1.500   1.000  1.00  0.00    -0.300 OA
ENDROOT
BRANCH   1   3
ATOM      3  C2  UNL     1       1.500   0.200   1.000  1.00  0.00     0.000 C
ENDBRANCH   1   3
TORSDOF 1
";
        let rec = parse_receptor_str("r", rec_txt).unwrap();
        let lig = parse_ligands_str("l", lig_txt).unwrap().pop().unwrap();
        let grid = ReceptorGrid::build(&rec);
        let sbox = SearchBox {
            center: [1.5, 1.5, 0.5],
            size: [10.0, 10.0, 10.0],
        };
        let p1 = dock_ligand(&grid, &lig, &sbox, 4, 3, 42, 0);
        let p2 = dock_ligand(&grid, &lig, &sbox, 4, 3, 42, 0);
        assert_eq!(p1.len(), p2.len());
        for (a, b) in p1.iter().zip(p2.iter()) {
            assert_eq!(a.score.affinity.to_bits(), b.score.affinity.to_bits());
            assert_eq!(a.score.inter.to_bits(), b.score.inter.to_bits());
        }
    }
}

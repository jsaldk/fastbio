//! Alpha-complex filtration, alpha=0 boundary mesh, 17-channel vertex features,
//! cotangent Laplace-Beltrami operator, and atomic-free CSR edge-gradient topology.
//!
//! Matches `alphasurf.surface.{alpha_complex, sas, features, spectral}` numerically.

use crate::pdb::{residue_charge, residue_hydropathy, Atoms};
use crate::rt::regular_triangulation;
use anyhow::{bail, Result};

const DEGENERACY_RTOL: f64 = 1e-10;
const TRI_OF_TET: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
const APEX_OF_TET: [usize; 4] = [0, 1, 2, 3];

#[inline(always)]
fn pt(coords: &[f64], i: i32) -> [f64; 3] {
    let o = 3 * (i as usize);
    [coords[o], coords[o + 1], coords[o + 2]]
}

#[inline(always)]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline(always)]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[inline(always)]
fn tiny_max(x: f64) -> f64 {
    if x.is_nan() || x > f64::MIN_POSITIVE {
        x
    } else {
        f64::MIN_POSITIVE
    }
}

/// Minimum-norm least-squares solve for a symmetric positive semi-definite 2x2 system
/// (used only for rare degenerate triangles with `det <= 1e-10 * scale`).
fn sym_lstsq_2x2(g00: f64, g01: f64, g11: f64, r0: f64, r1: f64) -> [f64; 2] {
    let tr = g00 + g11;
    let diff = g00 - g11;
    let disc = (diff * diff + 4.0 * g01 * g01).sqrt();
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);
    let tol = (l1.abs().max(l2.abs())) * 1e-13;
    let (v0, v1) = if g01.abs() > 0.0 || diff.abs() > 0.0 {
        let theta = 0.5 * (2.0 * g01).atan2(diff);
        let (s, c) = theta.sin_cos();
        ([c, s], [-s, c])
    } else {
        ([1.0, 0.0], [0.0, 1.0])
    };
    let mut t = [0.0f64; 2];
    for (lam, v) in [(l1, v0), (l2, v1)] {
        if lam.abs() > tol {
            let proj = (v[0] * r0 + v[1] * r1) / lam;
            t[0] += proj * v[0];
            t[1] += proj * v[1];
        }
    }
    t
}

/// Minimum-norm least-squares solve for a symmetric 3x3 system via cyclic Jacobi
/// (used only for rare degenerate tetrahedra with `det <= 1e-10 * scale`).
fn sym_lstsq_3x3(mut a: [[f64; 3]; 3], r: [f64; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        for &(p, q) in &[(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= 1e-18 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for k in 0..3 {
                if k != p && k != q {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[p][k] = a[k][p];
                    a[k][q] = s * akp + c * akq;
                    a[q][k] = a[k][q];
                }
            }
            for k in 0..3 {
                let vkp = v[k][p];
                let vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let max_ev = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs());
    let tol = max_ev * 1e-13;
    let mut out = [0.0f64; 3];
    for j in 0..3 {
        let lam = a[j][j];
        if lam.abs() > tol {
            let proj = (v[0][j] * r[0] + v[1][j] * r[1] + v[2][j] * r[2]) / lam;
            out[0] += proj * v[0][j];
            out[1] += proj * v[1][j];
            out[2] += proj * v[2][j];
        }
    }
    out
}

fn orth_tet(p: &[f64], w: &[f64], s: [i32; 4]) -> (f64, bool) {
    let x0 = pt(p, s[0]);
    let w0 = w[s[0] as usize];
    let d0 = sub(pt(p, s[1]), x0);
    let d1 = sub(pt(p, s[2]), x0);
    let d2 = sub(pt(p, s[3]), x0);
    let a = dot(d0, d0);
    let e = dot(d1, d1);
    let i = dot(d2, d2);
    let r0 = 0.5 * ((a + w0) - w[s[1] as usize]);
    let r1 = 0.5 * ((e + w0) - w[s[2] as usize]);
    let r2 = 0.5 * ((i + w0) - w[s[3] as usize]);
    let b = dot(d0, d1);
    let c = dot(d0, d2);
    let f = dot(d1, d2);
    let a00 = e * i - f * f;
    let a01 = c * f - b * i;
    let a02 = b * f - c * e;
    let a10 = a01;
    let a11 = a * i - c * c;
    let a12 = b * c - a * f;
    let a20 = a02;
    let a21 = a12;
    let a22 = a * e - b * b;
    let det = (a * a00 + b * a10) + c * a20;
    let scale = (a * e) * i;
    let degenerate = det <= DEGENERACY_RTOL * tiny_max(scale);
    let [t0, t1, t2] = if !degenerate {
        let safe = if det != 0.0 { det } else { 1.0 };
        [
            ((a00 * r0 + a01 * r1) + a02 * r2) / safe,
            ((a10 * r0 + a11 * r1) + a12 * r2) / safe,
            ((a20 * r0 + a21 * r1) + a22 * r2) / safe,
        ]
    } else {
        sym_lstsq_3x3([[a, b, c], [b, e, f], [c, f, i]], [r0, r1, r2])
    };
    let mut sq = [0.0f64; 3];
    for k in 0..3 {
        let ck = ((x0[k] + t0 * d0[k]) + t1 * d1[k]) + t2 * d2[k];
        let dd = ck - x0[k];
        sq[k] = dd * dd;
    }
    ((sq[0] + sq[1]) + sq[2] - w0, degenerate)
}

fn orth_tri(p: &[f64], w: &[f64], s: [i32; 3]) -> ([f64; 3], f64, bool) {
    let x0 = pt(p, s[0]);
    let w0 = w[s[0] as usize];
    let d0 = sub(pt(p, s[1]), x0);
    let d1 = sub(pt(p, s[2]), x0);
    let g00 = dot(d0, d0);
    let g11 = dot(d1, d1);
    let g01 = dot(d0, d1);
    let r0 = 0.5 * ((g00 + w0) - w[s[1] as usize]);
    let r1 = 0.5 * ((g11 + w0) - w[s[2] as usize]);
    let det = g00 * g11 - g01 * g01;
    let scale = g00 * g11;
    let degenerate = det <= DEGENERACY_RTOL * tiny_max(scale);
    let [t0, t1] = if !degenerate {
        let safe = if det != 0.0 { det } else { 1.0 };
        [(g11 * r0 - g01 * r1) / safe, (g00 * r1 - g01 * r0) / safe]
    } else {
        sym_lstsq_2x2(g00, g01, g11, r0, r1)
    };
    let mut ctr = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    for k in 0..3 {
        ctr[k] = (x0[k] + t0 * d0[k]) + t1 * d1[k];
        let dd = ctr[k] - x0[k];
        sq[k] = dd * dd;
    }
    (ctr, (sq[0] + sq[1]) + sq[2] - w0, degenerate)
}

#[inline(always)]
fn sort3_i32(mut a: i32, mut b: i32, mut c: i32) -> [i32; 3] {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    [a, b, c]
}

/// Stable LSD radix sort of `(key, index)` pairs by key; returns sorted permutation.
fn radix_order(keys: &[u64], key_bits: u32) -> Vec<u32> {
    let n = keys.len();
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let mut tmp: Vec<u32> = vec![0; n];
    let digit_bits = 11u32;
    let radix = 1usize << digit_bits;
    let passes = (key_bits + digit_bits - 1) / digit_bits;
    let mut count = vec![0usize; radix];
    for pass in 0..passes {
        let shift = pass * digit_bits;
        count.fill(0);
        for &i in &idx {
            count[((keys[i as usize] >> shift) as usize) & (radix - 1)] += 1;
        }
        let mut sum = 0usize;
        for c in count.iter_mut() {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &i in &idx {
            let d = ((keys[i as usize] >> shift) as usize) & (radix - 1);
            tmp[count[d]] = i;
            count[d] += 1;
        }
        std::mem::swap(&mut idx, &mut tmp);
    }
    idx
}

/// Symmetric CSC sparse matrix (storing full matrix or lower triangle).
#[derive(Debug, Clone)]
pub struct SparseCsc {
    pub n: usize,
    pub col_ptr: Vec<i32>,
    pub row_idx: Vec<i32>,
    pub values: Vec<f64>,
}

/// Complete prepared surface geometry, 17 features, Laplacian, and encoder topology for one protein.
#[derive(Debug, Clone)]
pub struct PreparedSurface {
    pub n_vertices: usize,
    pub n_faces: usize,
    pub n_degenerate: usize,
    /// Surface vertex coordinates `[n_vertices * 3]` (f64).
    pub vertices: Vec<f64>,
    /// Outward-oriented boundary faces `[n_faces][3]` (i32, compacted 0..n_vertices).
    pub faces: Vec<[i32; 3]>,
    /// Area-weighted unit vertex normals `[n_vertices * 3]` (f64).
    pub normals: Vec<f64>,
    /// Original atom index per surface vertex `[n_vertices]` (i32, ascending).
    pub vertex_atom: Vec<i32>,
    /// Residue index per surface vertex `[n_vertices]` (i32, into `Atoms`).
    pub vertex_residue: Vec<i32>,
    /// Barycentric vertex area `[n_vertices]` (f64, `sum = total_area`).
    pub vertex_area: Vec<f64>,
    /// Lumped mass `max(vertex_area, 1e-9)` `[n_vertices]` (f64).
    pub mass: Vec<f64>,
    /// Full 17-channel vertex features `[n_vertices * 17]` (f64).
    pub features_17: Vec<f64>,
    /// Encoder stem input features = `features_17[:, 3:]` `[n_vertices * 14]` (f32).
    pub encoder_inputs: Vec<f32>,
    /// Symmetric cotangent stiffness matrix `L = diag(rowsum W) - W` (lower triangle + diag, CSC).
    pub laplacian_lower: SparseCsc,
    /// Atomic-free CSR edge-gradient neighbor table built from `faces` (exact multiplicity).
    /// Matches `encoders.cleanroom._edge_gradient_from_topology` identically with zero atomics.
    pub grad_ptr: Vec<i32>,
    pub grad_nbr: Vec<i32>,
    pub grad_inv_deg: Vec<f32>,
}

/// Build the complete alpha=0 surface, 17 features, cotangent Laplacian, and edge-gradient CSR.
pub fn build_surface(atoms: &Atoms, alpha: f64, probe_radius: f64) -> Result<PreparedSurface> {
    let prof = std::env::var("ALPHASURF_PROFILE").is_ok();
    let ts0 = std::time::Instant::now();
    let sas_r = atoms.sas_radii(probe_radius);
    let rt = regular_triangulation(&atoms.coords, &sas_r)?;
    let ts1 = std::time::Instant::now();
    let pts = &rt.points;
    let w = &rt.weights;
    let tets = &rt.tetrahedra;
    let m = tets.len();
    let n_pts = atoms.n_atoms();

    // --- Stage 1: Deduplicate triangles (lexicographic sorted triples) ---
    let m4 = m * 4;
    let mut flat_tri: Vec<[i32; 3]> = Vec::with_capacity(m4);
    let mut tri_apex: Vec<i32> = Vec::with_capacity(m4);
    for t in tets {
        for lf in 0..4 {
            let tri = sort3_i32(
                t[TRI_OF_TET[lf][0]],
                t[TRI_OF_TET[lf][1]],
                t[TRI_OF_TET[lf][2]],
            );
            flat_tri.push(tri);
            tri_apex.push(t[APEX_OF_TET[lf]]);
        }
    }

    let bits = if n_pts <= 1 {
        1u32
    } else {
        (usize::BITS - (n_pts - 1).leading_zeros()).max(1)
    };

    let (triangles, tri_inv): (Vec<[i32; 3]>, Vec<usize>) = if bits * 3 <= 62 {
        let mut keys = Vec::with_capacity(m4);
        for t in &flat_tri {
            let k = ((t[0] as u64) << (2 * bits)) | ((t[1] as u64) << bits) | (t[2] as u64);
            keys.push(k);
        }
        let order = radix_order(&keys, bits * 3);
        let mut uniq = Vec::with_capacity(m * 2 + 16);
        let mut inv = vec![0usize; m4];
        let mut prev_k = u64::MAX;
        for &pos in &order {
            let k = keys[pos as usize];
            if k != prev_k {
                uniq.push(flat_tri[pos as usize]);
                prev_k = k;
            }
            inv[pos as usize] = uniq.len() - 1;
        }
        (uniq, inv)
    } else {
        let mut order: Vec<usize> = (0..m4).collect();
        order.sort_by_key(|&i| flat_tri[i]);
        let mut uniq = Vec::with_capacity(m * 2 + 16);
        let mut inv = vec![0usize; m4];
        for (idx, &pos) in order.iter().enumerate() {
            if idx == 0 || flat_tri[pos] != flat_tri[order[idx - 1]] {
                uniq.push(flat_tri[pos]);
            }
            inv[pos] = uniq.len() - 1;
        }
        (uniq, inv)
    };

    let n_tri = triangles.len();

    // --- Stage 2: Orthocenters, squared orthoradii, attachment, filtration ---
    let mut alpha_tet = Vec::with_capacity(m);
    let mut n_degenerate = 0usize;
    for t in tets {
        let (a, deg) = orth_tet(pts, w, *t);
        alpha_tet.push(a);
        if deg {
            n_degenerate += 1;
        }
    }

    let mut tri_centres = Vec::with_capacity(n_tri);
    let mut alpha_tri_s = Vec::with_capacity(n_tri);
    for t in &triangles {
        let (c, a, deg) = orth_tri(pts, w, *t);
        tri_centres.push(c);
        alpha_tri_s.push(a);
        if deg {
            n_degenerate += 1;
        }
    }

    let mut att_tri = vec![false; n_tri];
    for inc in 0..m4 {
        let ti = tri_inv[inc];
        if att_tri[ti] {
            continue;
        }
        let apex = tri_apex[inc];
        let c = tri_centres[ti];
        let ap = pt(pts, apex);
        let d = sub(c, ap);
        let power = dot(d, d) - w[apex as usize];
        if power < alpha_tri_s[ti] {
            att_tri[ti] = true;
        }
    }

    let mut alpha_tri = vec![f64::INFINITY; n_tri];
    for ti in 0..n_tri {
        if !att_tri[ti] {
            alpha_tri[ti] = alpha_tri_s[ti];
        }
    }
    for inc in 0..m4 {
        let ti = tri_inv[inc];
        let parent_a = alpha_tet[inc >> 2];
        if parent_a < alpha_tri[ti] {
            alpha_tri[ti] = parent_a;
        }
    }

    // --- Stage 3: Boundary extraction at `alpha` with `manifold_only = false` ---
    let mut n_inc = vec![0i32; n_tri];
    let mut reg_apex = vec![-1i32; n_tri];
    for inc in 0..m4 {
        let parent = inc >> 2;
        if alpha_tet[parent] <= alpha {
            let ti = tri_inv[inc];
            n_inc[ti] += 1;
            reg_apex[ti] = tri_apex[inc];
        }
    }

    let mut bnd_faces_global: Vec<[i32; 3]> = Vec::with_capacity(n_tri / 4);
    for ti in 0..n_tri {
        if alpha_tri[ti] <= alpha && n_inc[ti] <= 1 {
            let mut f = triangles[ti];
            if n_inc[ti] == 1 {
                let v0 = pt(pts, f[0]);
                let v1 = pt(pts, f[1]);
                let v2 = pt(pts, f[2]);
                let nrm = cross(sub(v1, v0), sub(v2, v0));
                let to_apex = sub(pt(pts, reg_apex[ti]), v0);
                if dot(nrm, to_apex) > 0.0 {
                    f.swap(0, 2);
                }
            }
            bnd_faces_global.push(f);
        }
    }

    if bnd_faces_global.is_empty() {
        bail!("empty surface at alpha={alpha}: the alpha complex has no boundary");
    }

    // Compact vertex indices in strictly ascending global atom index order (`np.unique`).
    let mut used_mask = vec![false; n_pts];
    for f in &bnd_faces_global {
        used_mask[f[0] as usize] = true;
        used_mask[f[1] as usize] = true;
        used_mask[f[2] as usize] = true;
    }
    let mut remap = vec![-1i32; n_pts];
    let mut vertex_atom = Vec::with_capacity(n_pts);
    for a in 0..n_pts {
        if used_mask[a] {
            remap[a] = vertex_atom.len() as i32;
            vertex_atom.push(a as i32);
        }
    }

    let nv = vertex_atom.len();
    let nf = bnd_faces_global.len();
    let mut faces = Vec::with_capacity(nf);
    for f in &bnd_faces_global {
        faces.push([
            remap[f[0] as usize],
            remap[f[1] as usize],
            remap[f[2] as usize],
        ]);
    }

    let mut vertices = Vec::with_capacity(nv * 3);
    let mut vertex_residue = Vec::with_capacity(nv);
    for &a in &vertex_atom {
        let p = pt(pts, a);
        vertices.extend_from_slice(&p);
        vertex_residue.push(atoms.residue_index[a as usize]);
    }

    // --- Stage 4: Area-weighted vertex normals & barycentric vertex areas ---
    let mut normals = vec![0.0f64; nv * 3];
    let mut vertex_area = vec![0.0f64; nv];
    for f in &faces {
        let v0 = pt(&vertices, f[0]);
        let v1 = pt(&vertices, f[1]);
        let v2 = pt(&vertices, f[2]);
        let fnrm = cross(sub(v1, v0), sub(v2, v0));
        let area2 = norm(fnrm);
        let a_share = area2 / 6.0;
        for &vi in f {
            let u = vi as usize;
            normals[3 * u] += fnrm[0];
            normals[3 * u + 1] += fnrm[1];
            normals[3 * u + 2] += fnrm[2];
            vertex_area[u] += a_share;
        }
    }
    for u in 0..nv {
        let nrm = [normals[3 * u], normals[3 * u + 1], normals[3 * u + 2]];
        let l = norm(nrm);
        if l > 0.0 {
            normals[3 * u] /= l;
            normals[3 * u + 1] /= l;
            normals[3 * u + 2] /= l;
        }
    }

    let mass: Vec<f64> = vertex_area.iter().map(|&a| a.max(1e-9)).collect();

    // --- Stage 5: Cotangent Laplacian, multiscale curvatures, 17 vertex features ---
    // Linear-time O(nv + nf) counting-bucket CSR assembly (zero O(E log E) sort!).
    let mut raw_deg = vec![0usize; nv];
    for f in &faces {
        raw_deg[f[0] as usize] += 2;
        raw_deg[f[1] as usize] += 2;
        raw_deg[f[2] as usize] += 2;
    }
    let mut raw_ptr = vec![0usize; nv + 1];
    for r in 0..nv {
        raw_ptr[r + 1] = raw_ptr[r] + raw_deg[r];
    }
    let total_raw = raw_ptr[nv];
    let mut raw_col = vec![0i32; total_raw];
    let mut raw_val = vec![0.0f64; total_raw];
    let mut raw_cur = raw_ptr[..nv].to_vec();
    let mut ang_sum = vec![0.0f64; nv];

    for f in &faces {
        let i = f[0];
        let j = f[1];
        let k = f[2];
        let vi = pt(&vertices, i);
        let vj = pt(&vertices, j);
        let vk = pt(&vertices, k);

        for &(a, b, c, ea, eb, ec) in &[
            (i, j, k, vi, vj, vk),
            (j, k, i, vj, vk, vi),
            (k, i, j, vk, vi, vj),
        ] {
            let u = sub(ea, ec);
            let v = sub(eb, ec);
            let cr = norm(cross(u, v));
            let d = dot(u, v);
            let cot_half = 0.5 * (d / cr.max(1e-12));

            let pa = raw_cur[a as usize];
            raw_col[pa] = b;
            raw_val[pa] = cot_half;
            raw_cur[a as usize] = pa + 1;

            let pb = raw_cur[b as usize];
            raw_col[pb] = a;
            raw_val[pb] = cot_half;
            raw_cur[b as usize] = pb + 1;

            let nu = norm(u);
            let nv_len = norm(v);
            let cosang = (d / (nu * nv_len).max(1e-12)).clamp(-1.0, 1.0);
            ang_sum[c as usize] += cosang.acos();
        }
    }

    // Deduplicate each tiny row (~12 entries) in-place with insertion sort
    let mut w_ptr = vec![0usize; nv + 1];
    let mut w_col: Vec<i32> = Vec::with_capacity(total_raw / 2 + nv);
    let mut w_val: Vec<f64> = Vec::with_capacity(total_raw / 2 + nv);
    let mut w_deg = vec![0.0f64; nv];

    for r in 0..nv {
        w_ptr[r] = w_col.len();
        let s = raw_ptr[r];
        let e = raw_ptr[r + 1];
        // Insertion sort row slice [s..e] by column index
        for p in (s + 1)..e {
            let kc = raw_col[p];
            let kv = raw_val[p];
            let mut q = p;
            while q > s && raw_col[q - 1] > kc {
                raw_col[q] = raw_col[q - 1];
                raw_val[q] = raw_val[q - 1];
                q -= 1;
            }
            raw_col[q] = kc;
            raw_val[q] = kv;
        }
        let mut p = s;
        while p < e {
            let col = raw_col[p];
            let mut val = raw_val[p];
            p += 1;
            while p < e && raw_col[p] == col {
                val += raw_val[p];
                p += 1;
            }
            w_col.push(col);
            w_val.push(val);
            w_deg[r] += val;
        }
    }
    w_ptr[nv] = w_col.len();

    // Mean curvature: H n = (1 / 2A) * (W v - deg v); mean_curv = -(hn . normal)
    // Gaussian curvature: (2*pi - ang_sum) / A
    let mut mean_curv = vec![0.0f64; nv];
    let mut gauss_curv = vec![0.0f64; nv];
    for r in 0..nv {
        let vr = pt(&vertices, r as i32);
        let mut wx = 0.0f64;
        let mut wy = 0.0f64;
        let mut wz = 0.0f64;
        for p in w_ptr[r]..w_ptr[r + 1] {
            let c = w_col[p] as usize;
            let wt = w_val[p];
            wx += wt * vertices[3 * c];
            wy += wt * vertices[3 * c + 1];
            wz += wt * vertices[3 * c + 2];
        }
        let deg = w_deg[r];
        let inv_2a = 1.0 / (2.0 * mass[r]);
        let hnx = (wx - deg * vr[0]) * inv_2a;
        let hny = (wy - deg * vr[1]) * inv_2a;
        let hnz = (wz - deg * vr[2]) * inv_2a;
        mean_curv[r] = -(hnx * normals[3 * r] + hny * normals[3 * r + 1] + hnz * normals[3 * r + 2]);
        gauss_curv[r] = (2.0 * std::f64::consts::PI - ang_sum[r]) / mass[r];
    }

    // Uniform row-normalized smoothing passes at scales (1, 4, 16) matching `features.py`.
    // Note: in features.py, `A = coo_matrix((ones, (rows, cols))).tocsr(); A.data[:] = 1.0`.
    // `w_col` already holds the exact deduplicated nonzero positions of `(rows, cols)`!
    let mut row_inv = vec![1.0f64; nv];
    for r in 0..nv {
        let deg = (w_ptr[r + 1] - w_ptr[r]) as f64;
        row_inv[r] = 1.0 / deg.max(1.0);
    }

    let smooth_field = |src: &[f64]| -> [Vec<f64>; 3] {
        let mut cur = src.to_vec();
        let mut nxt = vec![0.0f64; nv];
        let mut s1 = Vec::new();
        let mut s4 = Vec::new();
        let mut s16 = Vec::new();
        for step in 1..=16 {
            for r in 0..nv {
                let mut acc = 0.0f64;
                for p in w_ptr[r]..w_ptr[r + 1] {
                    acc += cur[w_col[p] as usize];
                }
                nxt[r] = acc * row_inv[r];
            }
            std::mem::swap(&mut cur, &mut nxt);
            match step {
                1 => s1 = cur.clone(),
                4 => s4 = cur.clone(),
                16 => s16 = cur.clone(),
                _ => {}
            }
        }
        [s1, s4, s16]
    };

    let [mc1, mc4, mc16] = smooth_field(&mean_curv);
    let [gc1, gc4, gc16] = smooth_field(&gauss_curv);

    // Assemble 17-channel feature matrix and 14-channel encoder input (`features[:, 3:]` as f32).
    let mut features_17 = vec![0.0f64; nv * 17];
    let mut encoder_inputs = vec![0.0f32; nv * 14];
    let slog = |x: f64| -> f64 { x.signum() * x.abs().ln_1p() };

    for r in 0..nv {
        let a_idx = vertex_atom[r] as usize;
        let ec = atoms.elem_classes[a_idx] as usize;
        let res_name = &atoms.residue_names[vertex_residue[r] as usize];
        let base = r * 17;
        features_17[base] = normals[3 * r];
        features_17[base + 1] = normals[3 * r + 1];
        features_17[base + 2] = normals[3 * r + 2];
        features_17[base + 3] = slog(mc1[r]);
        features_17[base + 4] = slog(mc4[r]);
        features_17[base + 5] = slog(mc16[r]);
        features_17[base + 6] = slog(gc1[r]);
        features_17[base + 7] = slog(gc4[r]);
        features_17[base + 8] = slog(gc16[r]);
        features_17[base + 9 + ec.min(5)] = 1.0;
        features_17[base + 15] = residue_hydropathy(res_name);
        features_17[base + 16] = residue_charge(res_name);

        let ebase = r * 14;
        for c in 0..14 {
            encoder_inputs[ebase + c] = features_17[base + 3 + c] as f32;
        }
    }

    // --- Stage 6: Symmetric lower-triangle CSC of stiffness matrix L = diag(w_deg) - W ---
    // Since W is symmetric, lower triangle of column j consists of diagonal (j, j) with value `w_deg[j]`
    // and rows i > j with value `-W[i, j]`.
    let mut l_col_ptr = vec![0i32; nv + 1];
    let mut l_row_idx: Vec<i32> = Vec::with_capacity(w_col.len() / 2 + nv);
    let mut l_val: Vec<f64> = Vec::with_capacity(w_col.len() / 2 + nv);
    for j in 0..nv {
        l_col_ptr[j] = l_row_idx.len() as i32;
        // Diagonal entry (j, j) first (note: self-loops don't occur in triangle faces, but guard anyway)
        let mut diag_val = w_deg[j];
        for p in w_ptr[j]..w_ptr[j + 1] {
            if w_col[p] as usize == j {
                diag_val -= w_val[p];
            }
        }
        l_row_idx.push(j as i32);
        l_val.push(diag_val);
        for p in w_ptr[j]..w_ptr[j + 1] {
            let row = w_col[p] as usize;
            if row > j {
                l_row_idx.push(row as i32);
                l_val.push(-w_val[p]);
            }
        }
    }
    l_col_ptr[nv] = l_row_idx.len() as i32;

    // --- Stage 7: Atomic-free CSR edge-gradient neighbor table ---
    // For each face (a, b, c), cleanroom.py adds edges (a, b), (b, c), (a, c) undirected
    // (updating both endpoints with multiplicity preserved!).
    let mut grad_deg = vec![0i32; nv];
    for f in &faces {
        grad_deg[f[0] as usize] += 2;
        grad_deg[f[1] as usize] += 2;
        grad_deg[f[2] as usize] += 2;
    }
    let mut grad_ptr = vec![0i32; nv + 1];
    for v in 0..nv {
        grad_ptr[v + 1] = grad_ptr[v] + grad_deg[v];
    }
    let mut grad_nbr = vec![0i32; grad_ptr[nv] as usize];
    let mut cursor = grad_ptr[..nv].to_vec();
    for f in &faces {
        let (a, b, c) = (f[0], f[1], f[2]);
        for &(u, v) in &[(a, b), (b, c), (a, c)] {
            let pu = cursor[u as usize] as usize;
            grad_nbr[pu] = v;
            cursor[u as usize] += 1;
            let pv = cursor[v as usize] as usize;
            grad_nbr[pv] = u;
            cursor[v as usize] += 1;
        }
    }
    let grad_inv_deg: Vec<f32> = grad_deg
        .iter()
        .map(|&d| 1.0f32 / (d.max(1) as f32))
        .collect();

    if prof {
        let ts2 = std::time::Instant::now();
        eprintln!(
            "  [SURF] atoms={} tets={} tris={} v={} f={} rt={:.2}ms alpha+feat={:.2}ms",
            atoms.n_atoms(),
            m,
            n_tri,
            nv,
            nf,
            (ts1 - ts0).as_secs_f64() * 1e3,
            (ts2 - ts1).as_secs_f64() * 1e3
        );
    }

    Ok(PreparedSurface {
        n_vertices: nv,
        n_faces: nf,
        n_degenerate,
        vertices,
        faces,
        normals,
        vertex_atom,
        vertex_residue,
        vertex_area,
        mass,
        features_17,
        encoder_inputs,
        laplacian_lower: SparseCsc {
            n: nv,
            col_ptr: l_col_ptr,
            row_idx: l_row_idx,
            values: l_val,
        },
        grad_ptr,
        grad_nbr,
        grad_inv_deg,
    })
}

//! Canonical O(N) 3D spatial-hash grids for atoms, probes, and exposed toric arcs.
//! All index lists within each cell are deterministically ordered so CPU
//! (1t/Nt, scalar/AVX2/AVX-512) and GPU (CU13/CU12) produce identical results.

use crate::ffi::{MsmsArcGeom, MsmsProbeGeom};

pub struct PointGrid {
    pub ox: f64,
    pub oy: f64,
    pub oz: f64,
    pub inv_cell: f64,
    pub nx: i32,
    pub ny: i32,
    pub nz: i32,
    pub cell_off: Vec<i32>,
    pub cell_idx: Vec<i32>,
}

impl PointGrid {
    pub fn empty() -> Self {
        Self {
            ox: 0.0,
            oy: 0.0,
            oz: 0.0,
            inv_cell: 1.0,
            nx: 0,
            ny: 0,
            nz: 0,
            cell_off: vec![0],
            cell_idx: Vec::new(),
        }
    }

    pub fn build_from_indices(
        indices: &[i32],
        x: &[f64],
        y: &[f64],
        z: &[f64],
        cell_size: f64,
    ) -> Self {
        if indices.is_empty() {
            return Self::empty();
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for &idx in indices {
            let i = idx as usize;
            if x[i] < min_x { min_x = x[i]; }
            if y[i] < min_y { min_y = y[i]; }
            if z[i] < min_z { min_z = z[i]; }
            if x[i] > max_x { max_x = x[i]; }
            if y[i] > max_y { max_y = y[i]; }
            if z[i] > max_z { max_z = z[i]; }
        }
        let cs = cell_size.max(0.5);
        let inv_cell = 1.0 / cs;
        let ox = min_x - 1e-4;
        let oy = min_y - 1e-4;
        let oz = min_z - 1e-4;
        let nx = (((max_x - ox) * inv_cell).floor() as i32 + 1).max(1);
        let ny = (((max_y - oy) * inv_cell).floor() as i32 + 1).max(1);
        let nz = (((max_z - oz) * inv_cell).floor() as i32 + 1).max(1);
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);

        let mut counts = vec![0i32; n_cells];
        let mut cids = Vec::with_capacity(indices.len());
        for &idx in indices {
            let i = idx as usize;
            let cx = (((x[i] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1);
            let cy = (((y[i] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1);
            let cz = (((z[i] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1);
            let cid = ((cz * ny + cy) * nx + cx) as usize;
            counts[cid] += 1;
            cids.push(cid);
        }
        let mut cell_off = vec![0i32; n_cells + 1];
        for c in 0..n_cells {
            cell_off[c + 1] = cell_off[c] + counts[c];
        }
        let mut cursor = cell_off[..n_cells].to_vec();
        let mut cell_idx = vec![0i32; indices.len()];
        for (&idx, &cid) in indices.iter().zip(cids.iter()) {
            let pos = cursor[cid] as usize;
            cell_idx[pos] = idx;
            cursor[cid] += 1;
        }
        Self { ox, oy, oz, inv_cell, nx, ny, nz, cell_off, cell_idx }
    }

    pub fn build_probes(probes: &[MsmsProbeGeom], cell_size: f64) -> Self {
        if probes.is_empty() {
            return Self::empty();
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for p in probes {
            if p.px < min_x { min_x = p.px; }
            if p.py < min_y { min_y = p.py; }
            if p.pz < min_z { min_z = p.pz; }
            if p.px > max_x { max_x = p.px; }
            if p.py > max_y { max_y = p.py; }
            if p.pz > max_z { max_z = p.pz; }
        }
        let cs = cell_size.max(0.5);
        let inv_cell = 1.0 / cs;
        let ox = min_x - 1e-4;
        let oy = min_y - 1e-4;
        let oz = min_z - 1e-4;
        let nx = (((max_x - ox) * inv_cell).floor() as i32 + 1).max(1);
        let ny = (((max_y - oy) * inv_cell).floor() as i32 + 1).max(1);
        let nz = (((max_z - oz) * inv_cell).floor() as i32 + 1).max(1);
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);

        let mut counts = vec![0i32; n_cells];
        let mut cids = Vec::with_capacity(probes.len());
        for p in probes {
            let cx = (((p.px - ox) * inv_cell).floor() as i32).clamp(0, nx - 1);
            let cy = (((p.py - oy) * inv_cell).floor() as i32).clamp(0, ny - 1);
            let cz = (((p.pz - oz) * inv_cell).floor() as i32).clamp(0, nz - 1);
            let cid = ((cz * ny + cy) * nx + cx) as usize;
            counts[cid] += 1;
            cids.push(cid);
        }
        let mut cell_off = vec![0i32; n_cells + 1];
        for c in 0..n_cells {
            cell_off[c + 1] = cell_off[c] + counts[c];
        }
        let mut cursor = cell_off[..n_cells].to_vec();
        let mut cell_idx = vec![0i32; probes.len()];
        for (pid, &cid) in cids.iter().enumerate() {
            let pos = cursor[cid] as usize;
            cell_idx[pos] = pid as i32;
            cursor[cid] += 1;
        }
        Self { ox, oy, oz, inv_cell, nx, ny, nz, cell_off, cell_idx }
    }

    /// Registers each toric arc into every cell whose bounding box comes within
    /// `pad` (typically R_p + 2*h) of the arc's 3D bounding box. This allows
    /// single-cell O(1) lookup during exact SDF evaluation.
    pub fn build_arcs(arcs: &[MsmsArcGeom], pad: f64, cell_size: f64) -> Self {
        if arcs.is_empty() {
            return Self::empty();
        }
        // Compute tight bounding box per arc by sampling endpoints + axis extrema.
        let mut abox: Vec<[f64; 6]> = Vec::with_capacity(arcs.len());
        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [f64::NEG_INFINITY; 3];
        for ag in arcs {
            let mut bmin = [f64::INFINITY; 3];
            let mut bmax = [f64::NEG_INFINITY; 3];
            let span = ag.theta1 - ag.theta0;
            let n_samp = ((span / 0.5).ceil() as usize).clamp(2, 16);
            for s in 0..=n_samp {
                let th = ag.theta0 + span * (s as f64) / (n_samp as f64);
                let (st, ct) = th.sin_cos();
                let px = ag.mx + ag.rho * (ct * ag.e1x + st * ag.e2x);
                let py = ag.my + ag.rho * (ct * ag.e1y + st * ag.e2y);
                let pz = ag.mz + ag.rho * (ct * ag.e1z + st * ag.e2z);
                if px < bmin[0] { bmin[0] = px; }
                if py < bmin[1] { bmin[1] = py; }
                if pz < bmin[2] { bmin[2] = pz; }
                if px > bmax[0] { bmax[0] = px; }
                if py > bmax[1] { bmax[1] = py; }
                if pz > bmax[2] { bmax[2] = pz; }
            }
            // Extra conservative margin for chord sagitta on sampled points.
            let sag = ag.rho * 0.05 + pad;
            let b = [
                bmin[0] - sag,
                bmin[1] - sag,
                bmin[2] - sag,
                bmax[0] + sag,
                bmax[1] + sag,
                bmax[2] + sag,
            ];
            for d in 0..3 {
                if b[d] < g_min[d] { g_min[d] = b[d]; }
                if b[d + 3] > g_max[d] { g_max[d] = b[d + 3]; }
            }
            abox.push(b);
        }

        let cs = cell_size.max(1.0);
        let inv_cell = 1.0 / cs;
        let ox = g_min[0] - 1e-4;
        let oy = g_min[1] - 1e-4;
        let oz = g_min[2] - 1e-4;
        let nx = (((g_max[0] - ox) * inv_cell).floor() as i32 + 1).max(1);
        let ny = (((g_max[1] - oy) * inv_cell).floor() as i32 + 1).max(1);
        let nz = (((g_max[2] - oz) * inv_cell).floor() as i32 + 1).max(1);
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);

        let mut counts = vec![0i32; n_cells];
        for b in &abox {
            let x0 = (((b[0] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1);
            let y0 = (((b[1] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1);
            let z0 = (((b[2] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1);
            let x1 = (((b[3] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1);
            let y1 = (((b[4] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1);
            let z1 = (((b[5] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1);
            for iz in z0..=z1 {
                for iy in y0..=y1 {
                    let row = ((iz * ny + iy) * nx) as usize;
                    for ix in x0..=x1 {
                        counts[row + ix as usize] += 1;
                    }
                }
            }
        }
        let mut cell_off = vec![0i32; n_cells + 1];
        for c in 0..n_cells {
            cell_off[c + 1] = cell_off[c] + counts[c];
        }
        let total = cell_off[n_cells] as usize;
        let mut cursor = cell_off[..n_cells].to_vec();
        let mut cell_idx = vec![0i32; total];
        for (aid, b) in abox.iter().enumerate() {
            let x0 = (((b[0] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1);
            let y0 = (((b[1] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1);
            let z0 = (((b[2] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1);
            let x1 = (((b[3] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1);
            let y1 = (((b[4] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1);
            let z1 = (((b[5] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1);
            for iz in z0..=z1 {
                for iy in y0..=y1 {
                    let row = ((iz * ny + iy) * nx) as usize;
                    for ix in x0..=x1 {
                        let cid = row + ix as usize;
                        let pos = cursor[cid] as usize;
                        cell_idx[pos] = aid as i32;
                        cursor[cid] += 1;
                    }
                }
            }
        }
        Self { ox, oy, oz, inv_cell, nx, ny, nz, cell_off, cell_idx }
    }
}

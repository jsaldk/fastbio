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
    #[allow(dead_code)]
    pub fn build_arcs(arcs: &[MsmsArcGeom], pad: f64, cell_size: f64) -> Self {
        Self::build_arcs_mt(arcs, pad, cell_size, 1)
    }

    /// Parallel deterministic version of `build_arcs` producing identical cell_off / cell_idx.
    pub fn build_arcs_mt(arcs: &[MsmsArcGeom], pad: f64, cell_size: f64, threads: usize) -> Self {
        if arcs.is_empty() {
            return Self::empty();
        }
        let n_arcs = arcs.len();
        let nt = threads.max(1).min(n_arcs);
        // Compute tight bounding box per arc in parallel.
        let mut abox: Vec<[f64; 6]> = vec![[0.0; 6]; n_arcs];
        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [f64::NEG_INFINITY; 3];
        if nt == 1 || n_arcs < 2048 {
            for (aid, ag) in arcs.iter().enumerate() {
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                let span = ag.theta1 - ag.theta0;
                let n_samp = ((span / 0.5).ceil() as usize).clamp(2, 16);
                let inv_ns = 1.0 / (n_samp as f64);
                for s in 0..=n_samp {
                    let th = ag.theta0 + span * (s as f64) * inv_ns;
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
                abox[aid] = b;
            }
        } else {
            let chunk = (n_arcs + nt - 1) / nt;
            let mut partials = vec![([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]); nt];
            let abox_ptr = abox.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for (ti, pslot) in partials.iter_mut().enumerate() {
                    let lo = ti * chunk;
                    let hi = (lo + chunk).min(n_arcs);
                    if lo >= hi { continue; }
                    sc.spawn(move || {
                        let out = unsafe {
                            std::slice::from_raw_parts_mut((abox_ptr as *mut [f64; 6]).add(lo), hi - lo)
                        };
                        let mut lmin = [f64::INFINITY; 3];
                        let mut lmax = [f64::NEG_INFINITY; 3];
                        for (k, ag) in arcs[lo..hi].iter().enumerate() {
                            let mut bmin = [f64::INFINITY; 3];
                            let mut bmax = [f64::NEG_INFINITY; 3];
                            let span = ag.theta1 - ag.theta0;
                            let n_samp = ((span / 0.5).ceil() as usize).clamp(2, 16);
                            let inv_ns = 1.0 / (n_samp as f64);
                            for s in 0..=n_samp {
                                let th = ag.theta0 + span * (s as f64) * inv_ns;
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
                                if b[d] < lmin[d] { lmin[d] = b[d]; }
                                if b[d + 3] > lmax[d] { lmax[d] = b[d + 3]; }
                            }
                            out[k] = b;
                        }
                        *pslot = (lmin, lmax);
                    });
                }
            });
            for (lmin, lmax) in partials {
                for d in 0..3 {
                    if lmin[d] < g_min[d] { g_min[d] = lmin[d]; }
                    if lmax[d] > g_max[d] { g_max[d] = lmax[d]; }
                }
            }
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

        let mut cboxes: Vec<[i32; 6]> = vec![[0; 6]; n_arcs];
        if nt == 1 || n_arcs < 4096 {
            for (aid, b) in abox.iter().enumerate() {
                cboxes[aid] = [
                    (((b[0] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1),
                    (((b[1] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1),
                    (((b[2] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1),
                    (((b[3] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1),
                    (((b[4] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1),
                    (((b[5] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1),
                ];
            }
        } else {
            let chunk = (n_arcs + nt - 1) / nt;
            let cb_ptr = cboxes.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ti in 0..nt {
                    let lo = ti * chunk;
                    let hi = (lo + chunk).min(n_arcs);
                    if lo >= hi { continue; }
                    let ab_ref = &abox;
                    sc.spawn(move || {
                        let out = unsafe {
                            std::slice::from_raw_parts_mut((cb_ptr as *mut [i32; 6]).add(lo), hi - lo)
                        };
                        for k in 0..(hi - lo) {
                            let b = &ab_ref[lo + k];
                            out[k] = [
                                (((b[0] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1),
                                (((b[1] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1),
                                (((b[2] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1),
                                (((b[3] - ox) * inv_cell).floor() as i32).clamp(0, nx - 1),
                                (((b[4] - oy) * inv_cell).floor() as i32).clamp(0, ny - 1),
                                (((b[5] - oz) * inv_cell).floor() as i32).clamp(0, nz - 1),
                            ];
                        }
                    });
                }
            });
        }
        drop(abox);

        let nzu = nz as usize;
        let nyu = ny as usize;
        let nxu = nx as usize;
        let plane_cells = nxu * nyu;
        let n_zthreads = threads.max(1).min(nzu);

        if n_zthreads == 1 || n_arcs < 4096 {
            let mut counts = vec![0i32; n_cells];
            for &[x0, y0, z0, x1, y1, z1] in &cboxes {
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
            for (aid, &[x0, y0, z0, x1, y1, z1]) in cboxes.iter().enumerate() {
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
            return Self { ox, oy, oz, inv_cell, nx, ny, nz, cell_off, cell_idx };
        }

        // Parallel Z-partitioned count + scatter preserving exact ascending aid order per cell.
        let zchunk = (nzu + n_zthreads - 1) / n_zthreads;
        let mut counts = vec![0i32; n_cells];
        let counts_ptr = counts.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for ti in 0..n_zthreads {
                let zlo = (ti * zchunk) as i32;
                let zhi = ((ti + 1) * zchunk).min(nzu) as i32;
                if zlo >= zhi { continue; }
                let cb_ref = &cboxes;
                sc.spawn(move || {
                    let cslice = unsafe {
                        std::slice::from_raw_parts_mut(
                            (counts_ptr as *mut i32).add(zlo as usize * plane_cells),
                            (zhi - zlo) as usize * plane_cells,
                        )
                    };
                    for &[x0, y0, z0, x1, y1, z1] in cb_ref {
                        if z1 < zlo || z0 >= zhi { continue; }
                        let zs = z0.max(zlo);
                        let ze = z1.min(zhi - 1);
                        for iz in zs..=ze {
                            let zbase = ((iz - zlo) as usize) * nyu;
                            for iy in y0..=y1 {
                                let row = (zbase + iy as usize) * nxu;
                                for ix in x0..=x1 {
                                    cslice[row + ix as usize] += 1;
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut cell_off = vec![0i32; n_cells + 1];
        for c in 0..n_cells {
            cell_off[c + 1] = cell_off[c] + counts[c];
        }
        let total = cell_off[n_cells] as usize;
        drop(counts);
        let mut cell_idx = vec![0i32; total];
        let ci_ptr = cell_idx.as_mut_ptr() as usize;
        let coff_ref = &cell_off;
        std::thread::scope(|sc| {
            for ti in 0..n_zthreads {
                let zlo = (ti * zchunk) as i32;
                let zhi = ((ti + 1) * zchunk).min(nzu) as i32;
                if zlo >= zhi { continue; }
                let cb_ref = &cboxes;
                sc.spawn(move || {
                    let base_cell = zlo as usize * plane_cells;
                    let n_local = (zhi - zlo) as usize * plane_cells;
                    let mut cursor = coff_ref[base_cell..base_cell + n_local].to_vec();
                    let ci_raw = ci_ptr as *mut i32;
                    for (aid, &[x0, y0, z0, x1, y1, z1]) in cb_ref.iter().enumerate() {
                        if z1 < zlo || z0 >= zhi { continue; }
                        let zs = z0.max(zlo);
                        let ze = z1.min(zhi - 1);
                        let aid_i32 = aid as i32;
                        for iz in zs..=ze {
                            let zbase = ((iz - zlo) as usize) * nyu;
                            for iy in y0..=y1 {
                                let row = (zbase + iy as usize) * nxu;
                                for ix in x0..=x1 {
                                    let lcid = row + ix as usize;
                                    let pos = cursor[lcid] as usize;
                                    unsafe { *ci_raw.add(pos) = aid_i32; }
                                    cursor[lcid] += 1;
                                }
                            }
                        }
                    }
                });
            }
        });
        Self { ox, oy, oz, inv_cell, nx, ny, nz, cell_off, cell_idx }
    }
}

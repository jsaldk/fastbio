use crate::pdb::Protein;
use std::thread;

pub const BOX_N: usize = 32;
pub const BOX_VOXELS: usize = BOX_N * BOX_N * BOX_N; // 32768
pub const N_CHANNELS: usize = 8;
pub const BOX_FLOATS: usize = N_CHANNELS * BOX_VOXELS; // 262144
pub const VOXEL_SIZE: f64 = 0.5;
pub const BOX_HALF: f64 = 8.0; // 16.0 / 2.0
const CUTOFF_DIST: f64 = 5.0;
const CUTOFF_D2: f64 = CUTOFF_DIST * CUTOFF_DIST;

/// Voxelize a single 32x32x32 8-channel box centered at `center` (exact moleculekit formula).
/// Output layout: [8, 32, 32, 32] (ch, ix, iy, iz) row-major f32.
pub fn voxelize_box(prot: &Protein, center: [f32; 3], out: &mut [f32]) {
    debug_assert_eq!(out.len(), BOX_FLOATS);
    out.fill(0.0);

    let bx = center[0] as f64 - BOX_HALF;
    let by = center[1] as f64 - BOX_HALF;
    let bz = center[2] as f64 - BOX_HALF;

    let inv_step = 1.0 / VOXEL_SIZE; // 2.0
    let box_min_x = bx - CUTOFF_DIST;
    let box_max_x = bx + (BOX_N as f64 - 1.0) * VOXEL_SIZE + CUTOFF_DIST;
    let box_min_y = by - CUTOFF_DIST;
    let box_max_y = by + (BOX_N as f64 - 1.0) * VOXEL_SIZE + CUTOFF_DIST;
    let box_min_z = bz - CUTOFF_DIST;
    let box_max_z = bz + (BOX_N as f64 - 1.0) * VOXEL_SIZE + CUTOFF_DIST;

    for atom in &prot.atoms {
        let ax = atom.x as f64;
        let ay = atom.y as f64;
        let az = atom.z as f64;
        if ax < box_min_x || ax > box_max_x
            || ay < box_min_y || ay > box_max_y
            || az < box_min_z || az > box_max_z
        {
            continue;
        }
        let mask = atom.chan_mask;
        if mask == 0 {
            continue;
        }
        let r2 = atom.vdw_radius * atom.vdw_radius;

        let ix0 = (((ax - CUTOFF_DIST - bx) * inv_step).floor() as isize).max(0) as usize;
        let ix1 = (((ax + CUTOFF_DIST - bx) * inv_step).ceil() as isize).min((BOX_N - 1) as isize) as usize;
        let iy0 = (((ay - CUTOFF_DIST - by) * inv_step).floor() as isize).max(0) as usize;
        let iy1 = (((ay + CUTOFF_DIST - by) * inv_step).ceil() as isize).min((BOX_N - 1) as isize) as usize;
        let iz0 = (((az - CUTOFF_DIST - bz) * inv_step).floor() as isize).max(0) as usize;
        let iz1 = (((az + CUTOFF_DIST - bz) * inv_step).ceil() as isize).min((BOX_N - 1) as isize) as usize;

        for ix in ix0..=ix1 {
            let dx = (bx + (ix as f64) * VOXEL_SIZE) - ax;
            let dx2 = dx * dx;
            if dx2 >= CUTOFF_D2 {
                continue;
            }
            for iy in iy0..=iy1 {
                let dy = (by + (iy as f64) * VOXEL_SIZE) - ay;
                let dxy2 = dx2 + dy * dy;
                if dxy2 >= CUTOFF_D2 {
                    continue;
                }
                let base_xy = (ix * BOX_N + iy) * BOX_N;
                for iz in iz0..=iz1 {
                    let dz = (bz + (iz as f64) * VOXEL_SIZE) - az;
                    let d2 = dxy2 + dz * dz;
                    if d2 >= CUTOFF_D2 {
                        continue;
                    }
                    let occ = if d2 == 0.0 {
                        1.0f32
                    } else {
                        let q = r2 / d2;
                        let q2 = q * q;
                        let q6 = q2 * q2 * q2; // (r/d)^12
                        (1.0 - (-q6).exp()) as f32
                    };
                    let vidx = base_xy + iz;
                    let mut m = mask;
                    while m != 0 {
                        let ch = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let slot = &mut out[ch * BOX_VOXELS + vidx];
                        if occ > *slot {
                            *slot = occ;
                        }
                    }
                }
            }
        }
    }
}

/// Parallel batch voxelization of `centers` into flat Vec<f32> of shape [N, 8, 32, 32, 32].
pub fn voxelize_boxes_parallel(prot: &Protein, centers: &[[f32; 3]], num_threads: usize) -> Vec<f32> {
    let n = centers.len();
    let mut all_voxels = vec![0.0f32; n * BOX_FLOATS];
    if n == 0 {
        return all_voxels;
    }
    let nt = num_threads.max(1).min(n);
    if nt == 1 {
        for (i, &c) in centers.iter().enumerate() {
            voxelize_box(prot, c, &mut all_voxels[i * BOX_FLOATS..(i + 1) * BOX_FLOATS]);
        }
        return all_voxels;
    }

    let chunk_boxes = (n + nt - 1) / nt;
    thread::scope(|s| {
        for (t, slice) in all_voxels.chunks_mut(chunk_boxes * BOX_FLOATS).enumerate() {
            let start = t * chunk_boxes;
            let count = slice.len() / BOX_FLOATS;
            s.spawn(move || {
                for j in 0..count {
                    voxelize_box(
                        prot,
                        centers[start + j],
                        &mut slice[j * BOX_FLOATS..(j + 1) * BOX_FLOATS],
                    );
                }
            });
        }
    });
    all_voxels
}

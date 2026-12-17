use anyhow::{bail, Result};
use std::collections::HashMap;

pub const DEFAULT_MAX_NUM_NEIGHBORS: usize = 1000;
const MAX_FLAT_GRID_CELLS: usize = 2_000_000;

/// CSR radius graph grouped strictly by center atom `c` (`row_ptr[c]..row_ptr[c+1]`).
#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub n_atoms: usize,
    pub row_ptr: Vec<u32>,     // len = n_atoms + 1
    pub col_idx: Vec<u32>,     // len = n_edges (neighbor atom index)
    pub edge_center: Vec<u32>, // len = n_edges (center atom index)
    pub node_norm: Vec<f32>,   // len = n_atoms: 1 / sqrt(avg_neighbors) per structure
    pub avg_neighbors: f32,
}

#[inline]
fn cell_coord(x: f32, inv_r: f32) -> i32 {
    (x * inv_r).floor() as i32
}

/// O(N) 3D spatial cell-list radius graph with strict `dist_sq < radius * radius`, `i != j`.
/// Uses a zero-allocation flat counting-sort 3D grid when bounding box fits in 2M cells,
/// falling back to a HashMap only for sparse outlier coordinates.
pub fn build_radius_graph(
    pos: &[[f32; 3]],
    radius: f32,
    max_num_neighbors: usize,
) -> Result<CsrGraph> {
    let n = pos.len();
    if n == 0 {
        bail!("cannot build radius graph for empty structure");
    }
    if !(radius > 0.0 && radius.is_finite()) {
        bail!("invalid radius: {radius}");
    }
    let r2 = radius * radius;
    let inv_r = 1.0 / radius;

    let mut min_c = [i32::MAX; 3];
    let mut max_c = [i32::MIN; 3];
    let mut atom_c = Vec::with_capacity(n);
    for p in pos {
        let cx = cell_coord(p[0], inv_r);
        let cy = cell_coord(p[1], inv_r);
        let cz = cell_coord(p[2], inv_r);
        min_c[0] = min_c[0].min(cx);
        min_c[1] = min_c[1].min(cy);
        min_c[2] = min_c[2].min(cz);
        max_c[0] = max_c[0].max(cx);
        max_c[1] = max_c[1].max(cy);
        max_c[2] = max_c[2].max(cz);
        atom_c.push([cx, cy, cz]);
    }

    let nx = (max_c[0] as i64 - min_c[0] as i64 + 1) as usize;
    let ny = (max_c[1] as i64 - min_c[1] as i64 + 1) as usize;
    let nz = (max_c[2] as i64 - min_c[2] as i64 + 1) as usize;
    let total_cells = nx.saturating_mul(ny).saturating_mul(nz);

    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n * 42);
    let mut edge_center = Vec::with_capacity(n * 42);
    let mut scratch: Vec<(f32, u32)> = Vec::with_capacity(128);
    row_ptr.push(0);

    if total_cells <= MAX_FLAT_GRID_CELLS {
        let mut cell_start = vec![0u32; total_cells + 1];
        let mut atom_cell_idx = Vec::with_capacity(n);
        for c in &atom_c {
            let ix = (c[0] - min_c[0]) as usize;
            let iy = (c[1] - min_c[1]) as usize;
            let iz = (c[2] - min_c[2]) as usize;
            let cid = (ix * ny + iy) * nz + iz;
            atom_cell_idx.push(cid as u32);
            cell_start[cid + 1] += 1;
        }
        for i in 0..total_cells {
            cell_start[i + 1] += cell_start[i];
        }
        let mut cursor = cell_start[..total_cells].to_vec();
        let mut sorted_atoms = vec![0u32; n];
        let mut sorted_pos = vec![[0.0f32; 3]; n];
        for i in 0..n {
            let cid = atom_cell_idx[i] as usize;
            let dst = cursor[cid] as usize;
            cursor[cid] += 1;
            sorted_atoms[dst] = i as u32;
            sorted_pos[dst] = pos[i];
        }

        for i in 0..n {
            let pi = pos[i];
            let ix = (atom_c[i][0] - min_c[0]) as isize;
            let iy = (atom_c[i][1] - min_c[1]) as isize;
            let iz = (atom_c[i][2] - min_c[2]) as isize;

            let x0 = (ix - 1).max(0) as usize;
            let x1 = (ix + 1).min(nx as isize - 1) as usize;
            let y0 = (iy - 1).max(0) as usize;
            let y1 = (iy + 1).min(ny as isize - 1) as usize;
            let z0 = (iz - 1).max(0) as usize;
            let z1 = (iz + 1).min(nz as isize - 1) as usize;

            let start_e = col_idx.len();
            let mut overflow = false;

            for gx in x0..=x1 {
                let x_off = gx * ny;
                for gy in y0..=y1 {
                    let base = (x_off + gy) * nz;
                    let s = cell_start[base + z0] as usize;
                    let e = cell_start[base + z1 + 1] as usize;
                    for slot in s..e {
                        let j_u32 = sorted_atoms[slot];
                        if j_u32 as usize == i {
                            continue;
                        }
                        let pj = sorted_pos[slot];
                        let vx = pi[0] - pj[0];
                        let vy = pi[1] - pj[1];
                        let vz = pi[2] - pj[2];
                        let d2 = vx * vx + vy * vy + vz * vz;
                        if d2 < r2 {
                            col_idx.push(j_u32);
                            if col_idx.len() - start_e > max_num_neighbors {
                                overflow = true;
                            }
                        }
                    }
                }
            }

            if overflow {
                // Rare clashing atom > max_num_neighbors: keep nearest max_num_neighbors
                scratch.clear();
                for &j_u32 in &col_idx[start_e..] {
                    let pj = pos[j_u32 as usize];
                    let vx = pi[0] - pj[0];
                    let vy = pi[1] - pj[1];
                    let vz = pi[2] - pj[2];
                    scratch.push((vx * vx + vy * vy + vz * vz, j_u32));
                }
                scratch.select_nth_unstable_by(max_num_neighbors, |a, b| a.0.total_cmp(&b.0));
                scratch.truncate(max_num_neighbors);
                col_idx.truncate(start_e);
                for &(_, j) in &scratch {
                    col_idx.push(j);
                }
            }
            let deg = col_idx.len() - start_e;
            edge_center.resize(edge_center.len() + deg, i as u32);
            row_ptr.push(col_idx.len() as u32);
        }
    } else {
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::with_capacity(n / 4 + 16);
        for (i, c) in atom_c.iter().enumerate() {
            cells.entry((c[0], c[1], c[2])).or_default().push(i as u32);
        }
        for i in 0..n {
            let pi = pos[i];
            let [cx, cy, cz] = atom_c[i];
            scratch.clear();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &j_u32 in bucket {
                                if j_u32 as usize == i {
                                    continue;
                                }
                                let pj = pos[j_u32 as usize];
                                let vx = pi[0] - pj[0];
                                let vy = pi[1] - pj[1];
                                let vz = pi[2] - pj[2];
                                let d2 = vx * vx + vy * vy + vz * vz;
                                if d2 < r2 {
                                    scratch.push((d2, j_u32));
                                }
                            }
                        }
                    }
                }
            }
            if scratch.len() > max_num_neighbors {
                scratch.select_nth_unstable_by(max_num_neighbors, |a, b| a.0.total_cmp(&b.0));
                scratch.truncate(max_num_neighbors);
            }
            for &(_, j) in &scratch {
                col_idx.push(j);
                edge_center.push(i as u32);
            }
            row_ptr.push(col_idx.len() as u32);
        }
    }

    let n_edges = col_idx.len();
    if n_edges == 0 {
        bail!("structure has zero radius-graph edges at r={radius}");
    }
    let avg_neighbors = (n_edges as f32) / (n as f32);
    let norm = 1.0 / avg_neighbors.sqrt();
    let node_norm = vec![norm; n];

    Ok(CsrGraph {
        n_atoms: n,
        row_ptr,
        col_idx,
        edge_center,
        node_norm,
        avg_neighbors,
    })
}

/// Build a CSR graph from caller-supplied `(src=center, dst=neighbor)` edge arrays
/// (local 0..n_atoms indices, matching `edge_index[0]` = center, `edge_index[1]` = neighbor).
pub fn csr_from_edge_list(n_atoms: usize, src: &[u32], dst: &[u32]) -> Result<CsrGraph> {
    if n_atoms == 0 {
        bail!("cannot build CSR graph for 0 atoms");
    }
    if src.len() != dst.len() {
        bail!("edge_src and edge_dst length mismatch");
    }
    let n_edges = src.len();
    if n_edges == 0 {
        bail!("structure has zero edges");
    }
    let mut counts = vec![0u32; n_atoms];
    for &c in src {
        if (c as usize) >= n_atoms {
            bail!("edge_src {c} out of range for n_atoms={n_atoms}");
        }
        counts[c as usize] += 1;
    }
    let mut row_ptr = vec![0u32; n_atoms + 1];
    for i in 0..n_atoms {
        row_ptr[i + 1] = row_ptr[i] + counts[i];
    }
    let mut col_idx = vec![0u32; n_edges];
    let mut edge_center = vec![0u32; n_edges];
    let mut cursor = row_ptr[..n_atoms].to_vec();
    for (&c, &n) in src.iter().zip(dst.iter()) {
        if (n as usize) >= n_atoms {
            bail!("edge_dst {n} out of range for n_atoms={n_atoms}");
        }
        let pos = cursor[c as usize] as usize;
        cursor[c as usize] += 1;
        col_idx[pos] = n;
        edge_center[pos] = c;
    }
    let avg_neighbors = (n_edges as f32) / (n_atoms as f32);
    let norm = 1.0 / avg_neighbors.sqrt();
    Ok(CsrGraph {
        n_atoms,
        row_ptr,
        col_idx,
        edge_center,
        node_norm: vec![norm; n_atoms],
        avg_neighbors,
    })
}

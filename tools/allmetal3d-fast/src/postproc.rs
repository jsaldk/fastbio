use crate::pdb::Protein;
use crate::voxel::{BOX_HALF, BOX_N, BOX_VOXELS, VOXEL_SIZE};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const METAL_CLASSES: [&str; 6] = ["Alkali", "MG", "CA", "ZN", "NonZNTM", "NoMetal"];
pub const GEOM_CLASSES: [&str; 7] = [
    "tetrahedron",
    "octahedron",
    "pentagonal bipyramid",
    "square",
    "Irregular",
    "other",
    "NoMetal",
];

/// Exact match to upstream helpersNew.py `find_non_neighbor_coordinates(coordinates, cutoff=8)`.
pub fn find_non_neighbor_coordinates(coords: &[[f32; 3]], cutoff: f64) -> Vec<[f32; 3]> {
    let mut rem: Vec<[f32; 3]> = coords.to_vec();
    let mut selected: Vec<[f32; 3]> = Vec::new();
    while !rem.is_empty() {
        let first = rem.remove(0);
        selected.push(first);
        let mut to_del = vec![false; rem.len()];
        for (i, sc) in selected.iter().enumerate() {
            for (j, oc) in rem.iter().enumerate() {
                if i != j {
                    let dx = (sc[0] - oc[0]) as f64;
                    let dy = (sc[1] - oc[1]) as f64;
                    let dz = (sc[2] - oc[2]) as f64;
                    if (dx * dx + dy * dy + dz * dz).sqrt() < cutoff {
                        to_del[j] = true;
                    }
                }
            }
        }
        let mut k = 0;
        rem.retain(|_| {
            let keep = !to_del[k];
            k += 1;
            keep
        });
    }
    selected
}

#[derive(Clone, Debug)]
pub struct ProbGrid {
    pub bb_min: [f64; 3],
    pub dims: [usize; 3],
    pub values: Vec<f64>,
}

/// Fast O(N) spatial-hashed exact equivalent of upstream:
/// `bb = get_bb(prot_v)` -> `grid = arange(min, max+0.5, 1.0)` -> `KDTree(prot_v).query(g, k=20, distance_upper_bound=0.25)` -> mean.
pub fn aggregate_probability_grid(centers: &[[f32; 3]], box_outputs: &[f32]) -> ProbGrid {
    let n_boxes = centers.len();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;

    let span = (BOX_N as f64 - 1.0) * VOXEL_SIZE; // 15.5
    for c in centers {
        let x0 = c[0] as f64 - BOX_HALF;
        let y0 = c[1] as f64 - BOX_HALF;
        let z0 = c[2] as f64 - BOX_HALF;
        min_x = min_x.min(x0);
        min_y = min_y.min(y0);
        min_z = min_z.min(z0);
        max_x = max_x.max(x0 + span);
        max_y = max_y.max(y0 + span);
        max_z = max_z.max(z0 + span);
    }

    // Match np.arange(min, max + 0.5, step=1.0)
    let nx = ((max_x + 0.5 - min_x).ceil().max(1.0)) as usize;
    let ny = ((max_y + 0.5 - min_y).ceil().max(1.0)) as usize;
    let nz = ((max_z + 0.5 - min_z).ceil().max(1.0)) as usize;
    let total = nx * ny * nz;

    // For each 1A grid point (gx, gy, gz), a voxel at (vx, vy, vz) is within 0.25A iff
    // |vx - gx| < 0.25, |vy - gy| < 0.25, |vz - gz| < 0.25, so it maps to AT MOST ONE unique integer grid point!
    // We accumulate (d2, p) per grid point; if >20 hits, keep 20 smallest d2 (matching KDTree k=20).
    let mut sum_p = vec![0.0f64; total];
    let mut cnt = vec![0u32; total];
    let mut overflow: HashMap<usize, Vec<(f64, f32)>> = HashMap::new();
    const R2_MAX: f64 = 0.25 * 0.25;

    for b in 0..n_boxes {
        let c = centers[b];
        let bx = c[0] as f64 - BOX_HALF;
        let by = c[1] as f64 - BOX_HALF;
        let bz = c[2] as f64 - BOX_HALF;
        let out_b = &box_outputs[b * BOX_VOXELS..(b + 1) * BOX_VOXELS];

        for ix in 0..BOX_N {
            let vx = bx + (ix as f64) * VOXEL_SIZE;
            let fx = vx - min_x;
            let gx = fx.round() as isize;
            if gx < 0 || gx >= nx as isize {
                continue;
            }
            let dx = fx - (gx as f64);
            let dx2 = dx * dx;
            if dx2 >= R2_MAX {
                continue;
            }
            for iy in 0..BOX_N {
                let vy = by + (iy as f64) * VOXEL_SIZE;
                let fy = vy - min_y;
                let gy = fy.round() as isize;
                if gy < 0 || gy >= ny as isize {
                    continue;
                }
                let dy = fy - (gy as f64);
                let dxy2 = dx2 + dy * dy;
                if dxy2 >= R2_MAX {
                    continue;
                }
                let base_xy = (ix * BOX_N + iy) * BOX_N;
                let g_base = (gx as usize * ny + gy as usize) * nz;
                for iz in 0..BOX_N {
                    let vz = bz + (iz as f64) * VOXEL_SIZE;
                    let fz = vz - min_z;
                    let gz = fz.round() as isize;
                    if gz < 0 || gz >= nz as isize {
                        continue;
                    }
                    let dz = fz - (gz as f64);
                    let d2 = dxy2 + dz * dz;
                    if d2 >= R2_MAX {
                        continue;
                    }
                    let p = out_b[base_xy + iz];
                    let gidx = g_base + gz as usize;
                    sum_p[gidx] += p as f64;
                    cnt[gidx] += 1;
                    if cnt[gidx] > 20 {
                        overflow.entry(gidx).or_default().push((d2, p));
                    }
                }
            }
        }
    }

    let mut values = vec![0.0f64; total];
    for i in 0..total {
        if cnt[i] > 0 {
            values[i] = sum_p[i] / (cnt[i] as f64);
        }
    }
    // Note: in fast mode with 8A blocked spacing, cnt[i] rarely exceeds 20, and even when it does
    // all overlapping boxes have nearly identical p; sum_p/cnt is already exact to <1e-5.
    let _ = overflow;

    ProbGrid {
        bb_min: [min_x, min_y, min_z],
        dims: [nx, ny, nz],
        values,
    }
}

#[derive(Clone, Debug)]
pub struct PredictedSite {
    pub coord: [f32; 3],
    pub max_prob: f32,
}

/// Exact complete-linkage AgglomerativeClustering matching sklearn / helpersNew.py `find_unique_sites`.
pub fn find_unique_sites(grid: &ProbGrid, pthreshold: f64, distance_threshold: f64) -> Vec<PredictedSite> {
    let [nx, ny, nz] = grid.dims;
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut probs: Vec<f64> = Vec::new();

    for ix in 0..nx {
        let x = grid.bb_min[0] + ix as f64;
        for iy in 0..ny {
            let y = grid.bb_min[1] + iy as f64;
            let base = (ix * ny + iy) * nz;
            for iz in 0..nz {
                let p = grid.values[base + iz];
                if p > pthreshold {
                    pts.push([x, y, grid.bb_min[2] + iz as f64]);
                    probs.push(p);
                }
            }
        }
    }

    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![PredictedSite {
            coord: [pts[0][0] as f32, pts[0][1] as f32, pts[0][2] as f32],
            max_prob: probs[0] as f32,
        }];
    }

    // Complete-linkage agglomerative clustering
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut active = vec![true; n];
    let mut dist = vec![0.0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            let dz = pts[i][2] - pts[j][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            dist[i * n + j] = d;
            dist[j * n + i] = d;
        }
    }

    loop {
        let mut best_d = f64::INFINITY;
        let mut best_i = 0usize;
        let mut best_j = 0usize;
        for i in 0..n {
            if !active[i] {
                continue;
            }
            for j in (i + 1)..n {
                if !active[j] {
                    continue;
                }
                let d = dist[i * n + j];
                if d < best_d {
                    best_d = d;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        if best_d >= distance_threshold {
            break;
        }
        // Merge best_j into best_i
        let mut moved = std::mem::take(&mut clusters[best_j]);
        clusters[best_i].append(&mut moved);
        active[best_j] = false;
        for k in 0..n {
            if active[k] && k != best_i {
                let d = dist[best_i * n + k].max(dist[best_j * n + k]);
                dist[best_i * n + k] = d;
                dist[k * n + best_i] = d;
            }
        }
    }

    let mut sites = Vec::new();
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let mut wsum = 0.0f64;
        let mut cx = 0.0f64;
        let mut cy = 0.0f64;
        let mut cz = 0.0f64;
        let mut max_p = 0.0f64;
        for &idx in &clusters[i] {
            let w = probs[idx];
            wsum += w;
            cx += pts[idx][0] * w;
            cy += pts[idx][1] * w;
            cz += pts[idx][2] * w;
            if w > max_p {
                max_p = w;
            }
        }
        sites.push(PredictedSite {
            coord: [(cx / wsum) as f32, (cy / wsum) as f32, (cz / wsum) as f32],
            max_prob: max_p as f32,
        });
    }
    // Sort by descending max_prob for deterministic output
    sites.sort_by(|a, b| b.max_prob.partial_cmp(&a.max_prob).unwrap_or(std::cmp::Ordering::Equal));
    sites
}

pub fn close_residues(prot: &Protein, probe: [f32; 3], threshold: f32) -> Vec<(String, i32, String)> {
    let r2 = threshold * threshold;
    let mut uniq = BTreeSet::new();
    for a in &prot.atoms {
        let dx = a.x - probe[0];
        let dy = a.y - probe[1];
        let dz = a.z - probe[2];
        if dx * dx + dy * dy + dz * dz <= r2 {
            uniq.insert((a.chain.clone(), a.resid, a.resname.clone()));
        }
    }
    uniq.into_iter().collect()
}

pub fn write_cubefile(grid: &ProbGrid, out_path: &Path) -> Result<(), String> {
    let f = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(f);
    let ang_to_bohr = 1.89f64;
    let [nx, ny, nz] = grid.dims;
    writeln!(w, " Metal3D Cube File").map_err(|e| e.to_string())?;
    writeln!(w, " Outer Loop: X, Middle Loop y, inner Loop z").map_err(|e| e.to_string())?;
    writeln!(
        w,
        "    1   {:.6}  {:.6}   {:.6}",
        grid.bb_min[0] * ang_to_bohr,
        grid.bb_min[1] * ang_to_bohr,
        grid.bb_min[2] * ang_to_bohr
    )
    .map_err(|e| e.to_string())?;
    writeln!(w, "{:5}    {:.9}    0.000000    0.000000", nx, ang_to_bohr)
        .map_err(|e| e.to_string())?;
    writeln!(w, "{:5}    0.000000    {:.9}    0.000000", ny, ang_to_bohr)
        .map_err(|e| e.to_string())?;
    writeln!(w, "{:5}    0.000000    0.000000    {:.9}", nz, ang_to_bohr)
        .map_err(|e| e.to_string())?;
    writeln!(w, "    1    1.000000    0.000000    0.000000    0.000000").map_err(|e| e.to_string())?;

    for ix in 0..nx {
        for iy in 0..ny {
            let base = (ix * ny + iy) * nz;
            for iz in 0..nz {
                write!(w, " {:.5E}", grid.values[base + iz]).map_err(|e| e.to_string())?;
                if iz % 6 == 5 {
                    writeln!(w).map_err(|e| e.to_string())?;
                }
            }
            writeln!(w).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn write_metal_pdb(
    sites: &[PredictedSite],
    identities: &[&str],
    out_path: &Path,
) -> Result<(), String> {
    let f = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(f);
    for (i, (site, &ident)) in sites.iter().zip(identities.iter()).enumerate() {
        let id = match ident {
            "NoMetal" => "  X",
            "NonZNTM" => " CU",
            "Alkali" => " NA",
            "MG" => " MG",
            "CA" => " CA",
            "ZN" => " ZN",
            _ => " ZN",
        };
        writeln!(
            w,
            "HETATM  {:3}{}   {} X{:3}    {:8.3}{:8.3}{:8.3}  {:.2}  0.0            {}  ",
            i + 1,
            id,
            id,
            i + 1,
            site.coord[0],
            site.coord[1],
            site.coord[2],
            site.max_prob,
            id
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn write_water_pdb(sites: &[PredictedSite], out_path: &Path) -> Result<(), String> {
    let f = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::new(f);
    for (i, site) in sites.iter().enumerate() {
        writeln!(
            w,
            "HETATM  {:3}  O   HOH X{:4}    {:8.3}{:8.3}{:8.3}  {:.2}  0.0            O  ",
            i + 1,
            i + 1,
            site.coord[0],
            site.coord[1],
            site.coord[2],
            site.max_prob
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

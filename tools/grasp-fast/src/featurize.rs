use crate::chem_tables::{
    atom_chem_features, element_mass, intra_residue_bond, residue_28_features, ChemFeat,
};
use crate::graph::{AtomMeta, GraspGraph};
use crate::pdb::PdbAtom;
use std::f32::consts::PI;

/// United-atom Shrake-Rupley atomic radii in Angstroms.
/// Upstream GrASP adds hydrogens via OpenBabel (r_H = 0.12 nm), runs mdtraj Shrake-Rupley
/// (C=0.17, N=0.155, O=0.152, S=0.18 nm, probe=0.14 nm, n_sphere_points=960), then sums
/// bonded-H SASA onto the parent heavy atom. Adding +0.25 A to H-bearing heavy atoms
/// reproduces upstream explicit-H SASA to r > 0.994 and matches surface atom counts within ~1%.
fn united_atom_radius_angstrom(elem: u8, heavy_deg: f32, is_sp2: bool) -> f32 {
    let base = match elem {
        b'C' => 1.70,
        b'N' => 1.55,
        b'O' => 1.52,
        b'S' => 1.80,
        _ => 1.70,
    };
    let max_val = match elem {
        b'C' | b'N' => if is_sp2 { 3.0 } else { 4.0 },
        b'O' => if is_sp2 { 1.0 } else { 2.0 },
        b'S' => 2.0,
        _ => 4.0,
    };
    if max_val > heavy_deg {
        base + 0.25
    } else {
        base
    }
}

/// Generate unit sphere points using exact mdtraj Golden Section Spiral algorithm.
fn golden_section_spiral(n: usize) -> Vec<[f32; 3]> {
    let mut pts = Vec::with_capacity(n);
    let inc = PI * (3.0 - 5.0f32.sqrt());
    let off = 2.0 / (n as f32);
    for k in 0..n {
        let y = (k as f32) * off - 1.0 + (off * 0.5);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let phi = (k as f32) * inc;
        pts.push([phi.cos() * r, y, phi.sin() * r]);
    }
    pts
}

#[inline]
fn cell_hash(cx: i32, cy: i32, cz: i32) -> usize {
    let h = (cx as u32).wrapping_mul(73_856_093)
        ^ (cy as u32).wrapping_mul(19_349_663)
        ^ (cz as u32).wrapping_mul(83_492_791);
    h as usize
}

/// Flat CSR spatial cell grid backed by a power-of-two open-addressed hash table.
/// Eliminates SipHash and per-cell Vec heap allocations while preserving exact neighbor sets.
struct CellGrid {
    inv_cell: f32,
    mask: usize,
    keys: Vec<(i32, i32, i32)>,
    starts: Vec<u32>,
    counts: Vec<u32>,
    atoms: Vec<u32>,
}

impl CellGrid {
    fn new(coords: &[[f32; 3]], cell_size: f32) -> Self {
        let n = coords.len();
        let inv_cell = 1.0 / cell_size;
        let cap = (n.max(16) * 2).next_power_of_two();
        let mask = cap - 1;
        let mut keys = vec![(i32::MIN, i32::MIN, i32::MIN); cap];
        let mut counts = vec![0u32; cap];
        let mut atom_slot = vec![0u32; n];

        for (i, c) in coords.iter().enumerate() {
            let key = (
                (c[0] * inv_cell).floor() as i32,
                (c[1] * inv_cell).floor() as i32,
                (c[2] * inv_cell).floor() as i32,
            );
            let mut slot = cell_hash(key.0, key.1, key.2) & mask;
            loop {
                if counts[slot] == 0 {
                    keys[slot] = key;
                    counts[slot] = 1;
                    break;
                } else if keys[slot] == key {
                    counts[slot] += 1;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            atom_slot[i] = slot as u32;
        }

        let mut starts = vec![0u32; cap];
        let mut acc = 0u32;
        for s in 0..cap {
            starts[s] = acc;
            acc += counts[s];
        }

        let mut cursor = starts.clone();
        let mut atoms = vec![0u32; n];
        for (i, &slot) in atom_slot.iter().enumerate() {
            let pos = cursor[slot as usize] as usize;
            cursor[slot as usize] += 1;
            atoms[pos] = i as u32;
        }

        Self {
            inv_cell,
            mask,
            keys,
            starts,
            counts,
            atoms,
        }
    }

    #[inline]
    fn for_each_neighbor<F: FnMut(usize)>(&self, coord: [f32; 3], mut f: F) {
        let cx = (coord[0] * self.inv_cell).floor() as i32;
        let cy = (coord[1] * self.inv_cell).floor() as i32;
        let cz = (coord[2] * self.inv_cell).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = (cx + dx, cy + dy, cz + dz);
                    let mut slot = cell_hash(key.0, key.1, key.2) & self.mask;
                    loop {
                        let cnt = self.counts[slot];
                        if cnt == 0 {
                            break;
                        }
                        if self.keys[slot] == key {
                            let st = self.starts[slot] as usize;
                            let end = st + cnt as usize;
                            for &j in &self.atoms[st..end] {
                                f(j as usize);
                            }
                            break;
                        }
                        slot = (slot + 1) & self.mask;
                    }
                }
            }
        }
    }
}

fn compute_sasa_from_radii(
    coords: &[[f32; 3]],
    radii: &[f32],
    n_sphere_points: usize,
    threads: usize,
) -> Vec<f32> {
    let n = coords.len();
    let probe = 1.40f32; // 0.14 nm in Angstroms
    let max_r = 2.05f32 + probe; // 3.45 A -> max neighbor dist = 6.90 A
    let grid = CellGrid::new(coords, 2.0 * max_r);
    let sphere = golden_section_spiral(n_sphere_points);
    let inv_pts = 1.0 / (n_sphere_points as f32);

    let mut sasa = vec![0.0f32; n];
    let compute_chunk = |start: usize, out: &mut [f32]| {
        // Inline neighbor coordinates + r^2 to avoid indirect coords[j] gathers per sphere point
        let mut nbrs: Vec<[f32; 4]> = Vec::with_capacity(64);
        for (local_i, slot) in out.iter_mut().enumerate() {
            let i = start + local_i;
            let ci = coords[i];
            let ri = radii[i];
            nbrs.clear();

            grid.for_each_neighbor(ci, |j| {
                if j == i {
                    return;
                }
                let cj = coords[j];
                let dx = ci[0] - cj[0];
                let dy = ci[1] - cj[1];
                let dz = ci[2] - cj[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let r_sum = ri + radii[j];
                if d2 < r_sum * r_sum {
                    nbrs.push([cj[0], cj[1], cj[2], radii[j] * radii[j]]);
                }
            });

            let mut exposed = 0u32;
            let mut last_occluder = 0usize;
            if nbrs.is_empty() {
                exposed = n_sphere_points as u32;
            } else {
                for sp in &sphere {
                    let px = ci[0] + ri * sp[0];
                    let py = ci[1] + ri * sp[1];
                    let pz = ci[2] + ri * sp[2];

                    let lc = nbrs[last_occluder];
                    let dx = px - lc[0];
                    let dy = py - lc[1];
                    let dz = pz - lc[2];
                    let mut buried = dx * dx + dy * dy + dz * dz < lc[3];
                    if !buried {
                        for (idx, &nb) in nbrs.iter().enumerate() {
                            let dx = px - nb[0];
                            let dy = py - nb[1];
                            let dz = pz - nb[2];
                            if dx * dx + dy * dy + dz * dz < nb[3] {
                                buried = true;
                                last_occluder = idx;
                                break;
                            }
                        }
                    }
                    if !buried {
                        exposed += 1;
                    }
                }
            }

            // Area in Angstrom^2 converted to nm^2 (* 0.01) to match mdtraj!
            let r_nm = ri * 0.1;
            *slot = 4.0 * PI * r_nm * r_nm * (exposed as f32) * inv_pts;
        }
    };

    let nt = threads.max(1);
    if nt <= 1 || n < 512 {
        compute_chunk(0, &mut sasa);
    } else {
        let chunk = n.div_ceil(nt);
        std::thread::scope(|s| {
            let mut offset = 0usize;
            for out_slice in sasa.chunks_mut(chunk) {
                let st = offset;
                offset += out_slice.len();
                s.spawn(move || compute_chunk(st, out_slice));
            }
        });
    }
    sasa
}

/// Shrake-Rupley SASA matching mdtraj (`probe_radius=0.14 nm`, `n_sphere_points=960`, output in nm^2).
pub fn compute_sasa_nm2(atoms: &[PdbAtom], n_sphere_points: usize) -> Vec<f32> {
    let probe = 1.40f32;
    let radii: Vec<f32> = atoms
        .iter()
        .map(|a| {
            let res_str = std::str::from_utf8(&a.resname).unwrap_or("ALA");
            let cf = atom_chem_features(res_str, &a.atom_name, a.element);
            united_atom_radius_angstrom(a.element, cf.heavy_deg, cf.is_sp2) + probe
        })
        .collect();
    let coords: Vec<[f32; 3]> = atoms.iter().map(|a| a.coord).collect();
    compute_sasa_from_radii(&coords, &radii, n_sphere_points, 1)
}

/// Build the full GrASP PyG-equivalent surface-subgraph (cutoff=5.0 A, hops=1, sasa_threshold=1e-4).
pub fn featurize_protein(
    atoms: &[PdbAtom],
    sasa_threshold: f32,
    cutoff: f32,
    hops: usize,
) -> GraspGraph {
    featurize_protein_mt(atoms, sasa_threshold, cutoff, hops, 1)
}

/// Multithreaded variant of `featurize_protein` with exact bit-for-bit parity.
pub fn featurize_protein_mt(
    atoms: &[PdbAtom],
    sasa_threshold: f32,
    cutoff: f32,
    hops: usize,
    threads: usize,
) -> GraspGraph {
    let n = atoms.len();
    let probe = 1.40f32;
    let coords: Vec<[f32; 3]> = atoms.iter().map(|a| a.coord).collect();

    // Compute per-atom chemical features once (reused for both SASA radii and node features)
    let chem: Vec<ChemFeat> = atoms
        .iter()
        .map(|a| {
            let res_str = std::str::from_utf8(&a.resname).unwrap_or("ALA");
            atom_chem_features(res_str, &a.atom_name, a.element)
        })
        .collect();
    let radii: Vec<f32> = atoms
        .iter()
        .zip(chem.iter())
        .map(|(a, cf)| united_atom_radius_angstrom(a.element, cf.heavy_deg, cf.is_sp2) + probe)
        .collect();

    let sasa = compute_sasa_from_radii(&coords, &radii, 960, threads);

    // 10 A spatial cell grid for both RDF (r_max=10) and 5 A graph edges
    let grid10 = CellGrid::new(&coords, 10.0);

    let mut rdf = vec![[0.0f32; 9]; n];
    let mut full_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    let mut full_deg = vec![0u32; n];

    // Precompute shell volumes for r = 2..10 (bins 0..11, skip bin 0->1)
    let mut inv_vol = [0.0f32; 9];
    for (b, slot) in inv_vol.iter_mut().enumerate() {
        let r = (b + 2) as f32;
        *slot = 1.0 / ((4.0 / 3.0) * PI * r * r * r);
    }

    let c2 = cutoff * cutoff;
    let build_rdf_adj = |start: usize,
                         rdf_slice: &mut [[f32; 9]],
                         adj_slice: &mut [Vec<(usize, f32)>],
                         deg_slice: &mut [u32]| {
        for local_i in 0..rdf_slice.len() {
            let i = start + local_i;
            let ci = coords[i];
            let mut hist = [0u32; 10]; // bins [0,1), [1,2), ..., [9,10]
            let adj_i = &mut adj_slice[local_i];
            grid10.for_each_neighbor(ci, |j| {
                if j == i {
                    return;
                }
                let cj = coords[j];
                let dx = ci[0] - cj[0];
                let dy = ci[1] - cj[1];
                let dz = ci[2] - cj[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > 0.0 && d2 <= 100.0 {
                    let d = d2.sqrt();
                    // numpy.histogram(d, bins=np.arange(0, 11)): bin 9 is [9, 10] inclusive
                    let bin = if d >= 10.0 {
                        9
                    } else {
                        (d.floor() as usize).min(9)
                    };
                    hist[bin] += 1;
                    if d2 <= c2 {
                        adj_i.push((j, d));
                    }
                }
            });
            deg_slice[local_i] = adj_i.len() as u32;
            let mut cum = hist[0];
            for b in 0..9 {
                cum += hist[b + 1];
                rdf_slice[local_i][b] = (cum as f32) * inv_vol[b];
            }
        }
    };

    let nt = threads.max(1);
    if nt <= 1 || n < 512 {
        build_rdf_adj(0, &mut rdf, &mut full_adj, &mut full_deg);
    } else {
        let chunk = n.div_ceil(nt);
        std::thread::scope(|s| {
            let mut offset = 0usize;
            for ((rdf_s, adj_s), deg_s) in rdf
                .chunks_mut(chunk)
                .zip(full_adj.chunks_mut(chunk))
                .zip(full_deg.chunks_mut(chunk))
            {
                let st = offset;
                offset += rdf_s.len();
                s.spawn(move || build_rdf_adj(st, rdf_s, adj_s, deg_s));
            }
        });
    }

    // 1-hop surface subgraph induction matching PyG `k_hop_subgraph(surf_nodes, hops=1)`
    let surf_full: Vec<bool> = sasa.iter().map(|&s| s > sasa_threshold).collect();
    let mut in_sub = surf_full.clone();
    for _ in 0..hops {
        let prev = in_sub.clone();
        for i in 0..n {
            if prev[i] {
                for &(j, _) in &full_adj[i] {
                    in_sub[j] = true;
                }
            }
        }
    }

    // Map full atom index -> subgraph node index (sorted order, matching PyG `subgraph`)
    let mut old_to_new = vec![u32::MAX; n];
    let mut sub_atoms: Vec<usize> = Vec::with_capacity(n);
    for (i, &keep) in in_sub.iter().enumerate() {
        if keep {
            old_to_new[i] = sub_atoms.len() as u32;
            sub_atoms.push(i);
        }
    }

    let n_sub = sub_atoms.len();
    let mut x = vec![0.0f32; n_sub * 60];
    let mut surf_mask = Vec::with_capacity(n_sub);
    let mut atom_index = Vec::with_capacity(n_sub);
    let mut sub_coords = Vec::with_capacity(n_sub);
    let mut meta = Vec::with_capacity(n_sub);

    for (new_i, &old_i) in sub_atoms.iter().enumerate() {
        let a = &atoms[old_i];
        let cf = &chem[old_i];
        let row = &mut x[new_i * 60..(new_i + 1) * 60];

        // 0..28: residue features
        let r28 = residue_28_features(a.aa_idx);
        row[0..28].copy_from_slice(&r28);

        // 28..32: atom element one-hot [C, N, O, S]
        match a.element {
            b'C' => row[28] = 1.0,
            b'N' => row[29] = 1.0,
            b'O' => row[30] = 1.0,
            b'S' => row[31] = 1.0,
            _ => row[28] = 1.0,
        }

        // 32..41: 9-dim RDF
        row[32..41].copy_from_slice(&rdf[old_i]);

        // 41: SASA (nm^2)
        row[41] = sasa[old_i];

        // 42..59: RDKit chemical features
        row[42] = cf.formal_charge;
        row[43] = cf.heavy_deg;
        row[44] = if cf.is_in_ring { 1.0 } else { 0.0 };
        row[45] = if cf.is_in_ring { 0.0 } else { 1.0 };
        row[46] = if cf.is_aromatic { 1.0 } else { 0.0 };
        row[47] = if cf.is_aromatic { 0.0 } else { 1.0 };
        row[48] = element_mass(a.element);
        row[49] = if cf.is_sp2 { 1.0 } else { 0.0 };
        row[50] = if cf.is_sp2 { 0.0 } else { 1.0 };
        row[51] = if cf.acceptor { 1.0 } else { 0.0 };
        row[52] = if cf.acceptor { 0.0 } else { 1.0 };
        row[53] = if cf.donor { 1.0 } else { 0.0 };
        row[54] = if cf.donor { 0.0 } else { 1.0 };
        row[55] = if cf.hydrophobe { 1.0 } else { 0.0 };
        row[56] = if cf.hydrophobe { 0.0 } else { 1.0 };
        row[57] = if cf.lumped_hydrophobe { 1.0 } else { 0.0 };
        row[58] = if cf.lumped_hydrophobe { 0.0 } else { 1.0 };

        // 59: full-graph degree at cutoff=5.0 A
        row[59] = full_deg[old_i] as f32;

        surf_mask.push(surf_full[old_i]);
        atom_index.push(old_i as u32);
        sub_coords.push(a.coord);
        meta.push(AtomMeta {
            chain: a.chain,
            resseq: a.resseq,
            icode: a.icode,
            resname: a.resname,
            atom_name: a.atom_name.clone(),
            element: a.element,
        });
    }

    // Build induced subgraph edges + 7-dim edge_attr
    let mut src = Vec::with_capacity(n_sub * 24);
    let mut dst = Vec::with_capacity(n_sub * 24);
    let mut edge_attr = Vec::with_capacity(n_sub * 24 * 7);

    for (new_u, &old_u) in sub_atoms.iter().enumerate() {
        let au = &atoms[old_u];
        let res_u = std::str::from_utf8(&au.resname).unwrap_or("ALA");
        for &(old_v, dist) in &full_adj[old_u] {
            let new_v = old_to_new[old_v];
            if new_v == u32::MAX {
                continue;
            }
            let av = &atoms[old_v];
            let bt: usize = if au.residue_uid == av.residue_uid {
                intra_residue_bond(res_u, &au.atom_name, &av.atom_name)
                    .map(|b| b as usize)
                    .unwrap_or(4) // 4 = 'un'
            } else if ((au.atom_name == "C" && av.atom_name == "N")
                || (au.atom_name == "N" && av.atom_name == "C"))
                && dist < 1.65
            {
                3 // 'am' peptide bond
            } else if au.atom_name == "SG" && av.atom_name == "SG" && dist < 2.25 {
                0 // '1' disulfide bond
            } else {
                4 // 'un' non-bonded spatial neighbor
            };

            src.push(new_u as u32);
            dst.push(new_v);
            edge_attr.push((cutoff - dist) / cutoff);
            for k in 0..6 {
                edge_attr.push(if k == bt { 1.0 } else { 0.0 });
            }
        }
    }

    let n_edges = src.len();
    GraspGraph {
        n_nodes: n_sub,
        n_edges,
        x,
        src,
        dst,
        edge_attr,
        surf_mask,
        atom_index,
        coords: sub_coords,
        meta,
    }
}

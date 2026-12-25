use crate::atom::XsType;
use crate::pdbqt::{Ligand, Receptor};
use crate::scoring::{
    apply_rot_penalty, is_hbond_pair, is_hydrophobic_pair, vina_pair_energy_and_deriv, vina_terms,
    PairTerms, ScoreBreakdown, VINA_CUTOFF, VINA_CUTOFF_SQ,
};

/// Cell edge length in Angstroms. At 4.0 A, any atom within the 8.0 A cutoff lies
/// inside the `[-2, +2]^3` neighbor window around the query cell.
const CELL_SIZE: f64 = 4.0;
const INV_CELL_SIZE: f64 = 1.0 / CELL_SIZE;
const SEARCH_SPAN: isize = 2;

/// Compact atom record stored in contiguous cell order for cache locality.
#[derive(Debug, Clone, Copy)]
struct GridAtom {
    pos: [f64; 3],
    xs: XsType,
    radius: f64,
}

/// Spatial uniform grid + bounding-box culler over a receptor's heavy atoms.
/// Built once per receptor and shared immutably across worker threads.
pub struct ReceptorGrid {
    origin: [f64; 3],
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    dims: [usize; 3],
    cell_offsets: Vec<usize>,
    atoms: Vec<GridAtom>,
}

impl ReceptorGrid {
    pub fn build(receptor: &Receptor) -> Self {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for a in &receptor.atoms {
            for k in 0..3 {
                if a.pos[k] < bmin[k] {
                    bmin[k] = a.pos[k];
                }
                if a.pos[k] > bmax[k] {
                    bmax[k] = a.pos[k];
                }
            }
        }
        let origin = [bmin[0] - CELL_SIZE, bmin[1] - CELL_SIZE, bmin[2] - CELL_SIZE];
        let dims = [
            (((bmax[0] - origin[0]) * INV_CELL_SIZE).floor() as usize) + 2,
            (((bmax[1] - origin[1]) * INV_CELL_SIZE).floor() as usize) + 2,
            (((bmax[2] - origin[2]) * INV_CELL_SIZE).floor() as usize) + 2,
        ];
        let n_cells = dims[0] * dims[1] * dims[2];

        let cell_of = |pos: [f64; 3]| -> usize {
            let ix = ((pos[0] - origin[0]) * INV_CELL_SIZE).floor() as usize;
            let iy = ((pos[1] - origin[1]) * INV_CELL_SIZE).floor() as usize;
            let iz = ((pos[2] - origin[2]) * INV_CELL_SIZE).floor() as usize;
            (ix * dims[1] + iy) * dims[2] + iz
        };

        let mut counts = vec![0usize; n_cells];
        for a in &receptor.atoms {
            counts[cell_of(a.pos)] += 1;
        }

        let mut cell_offsets = vec![0usize; n_cells + 1];
        for i in 0..n_cells {
            cell_offsets[i + 1] = cell_offsets[i] + counts[i];
        }

        let mut atoms = vec![
            GridAtom {
                pos: [0.0; 3],
                xs: XsType::Skip,
                radius: 0.0,
            };
            receptor.atoms.len()
        ];
        let mut cursor = cell_offsets[..n_cells].to_vec();
        for a in &receptor.atoms {
            let c = cell_of(a.pos);
            let dst = cursor[c];
            atoms[dst] = GridAtom {
                pos: a.pos,
                xs: a.xs,
                radius: a.xs.vdw_radius(),
            };
            cursor[c] += 1;
        }

        Self {
            origin,
            bbox_min: [
                bmin[0] - VINA_CUTOFF,
                bmin[1] - VINA_CUTOFF,
                bmin[2] - VINA_CUTOFF,
            ],
            bbox_max: [
                bmax[0] + VINA_CUTOFF,
                bmax[1] + VINA_CUTOFF,
                bmax[2] + VINA_CUTOFF,
            ],
            dims,
            cell_offsets,
            atoms,
        }
    }

    /// Bounding box of the raw receptor atoms (without cutoff padding).
    pub fn receptor_bounds(&self) -> ([f64; 3], [f64; 3]) {
        (
            [
                self.bbox_min[0] + VINA_CUTOFF,
                self.bbox_min[1] + VINA_CUTOFF,
                self.bbox_min[2] + VINA_CUTOFF,
            ],
            [
                self.bbox_max[0] - VINA_CUTOFF,
                self.bbox_max[1] - VINA_CUTOFF,
                self.bbox_max[2] - VINA_CUTOFF,
            ],
        )
    }

    #[inline]
    fn outside_bbox(&self, pos: [f64; 3]) -> bool {
        pos[0] < self.bbox_min[0]
            || pos[0] > self.bbox_max[0]
            || pos[1] < self.bbox_min[1]
            || pos[1] > self.bbox_max[1]
            || pos[2] < self.bbox_min[2]
            || pos[2] > self.bbox_max[2]
    }

    /// Evaluate intermolecular energy and Cartesian gradient `(dE/dx, dE/dy, dE/dz)`
    /// for a single ligand atom at `pos`.
    #[inline]
    pub fn atom_energy_grad(&self, pos: [f64; 3], xs: XsType) -> (f64, [f64; 3]) {
        if self.outside_bbox(pos) {
            return (0.0, [0.0, 0.0, 0.0]);
        }
        let cx = ((pos[0] - self.origin[0]) * INV_CELL_SIZE).floor() as isize;
        let cy = ((pos[1] - self.origin[1]) * INV_CELL_SIZE).floor() as isize;
        let cz = ((pos[2] - self.origin[2]) * INV_CELL_SIZE).floor() as isize;

        let x0 = (cx - SEARCH_SPAN).max(0) as usize;
        let x1 = (cx + SEARCH_SPAN).min(self.dims[0] as isize - 1) as usize;
        let y0 = (cy - SEARCH_SPAN).max(0) as usize;
        let y1 = (cy + SEARCH_SPAN).min(self.dims[1] as isize - 1) as usize;
        let z0 = (cz - SEARCH_SPAN).max(0) as usize;
        let z1 = (cz + SEARCH_SPAN).min(self.dims[2] as isize - 1) as usize;

        let lr = xs.vdw_radius();
        let dy_stride = self.dims[2];
        let dx_stride = self.dims[1] * self.dims[2];

        let mut e = 0.0;
        let mut gx = 0.0;
        let mut gy = 0.0;
        let mut gz = 0.0;

        for ix in x0..=x1 {
            let bx = ix * dx_stride;
            for iy in y0..=y1 {
                let bxy = bx + iy * dy_stride;
                let start = self.cell_offsets[bxy + z0];
                let end = self.cell_offsets[bxy + z1 + 1];
                for ra in &self.atoms[start..end] {
                    let dx = pos[0] - ra.pos[0];
                    let dy = pos[1] - ra.pos[1];
                    let dz = pos[2] - ra.pos[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 >= VINA_CUTOFF_SQ {
                        continue;
                    }
                    let r = r2.sqrt().max(0.01);
                    let d = r - (lr + ra.radius);
                    let (pe, de_dd) = vina_pair_energy_and_deriv(
                        d,
                        is_hydrophobic_pair(xs, ra.xs),
                        is_hbond_pair(xs, ra.xs),
                    );
                    let scale = de_dd / r;
                    e += pe;
                    gx += dx * scale;
                    gy += dy * scale;
                    gz += dz * scale;
                }
            }
        }
        (e, [gx, gy, gz])
    }

    /// Evaluate full intermolecular score breakdown + intramolecular energy for `coords`.
    pub fn score_pose(&self, ligand: &Ligand, coords: &[[f64; 3]]) -> ScoreBreakdown {
        let mut inter = 0.0;
        let mut inter_terms = PairTerms::default();
        let dy_stride = self.dims[2];
        let dx_stride = self.dims[1] * self.dims[2];

        for (li, latom) in ligand.atoms.iter().enumerate() {
            let pos = coords[li];
            if self.outside_bbox(pos) {
                continue;
            }
            let cx = ((pos[0] - self.origin[0]) * INV_CELL_SIZE).floor() as isize;
            let cy = ((pos[1] - self.origin[1]) * INV_CELL_SIZE).floor() as isize;
            let cz = ((pos[2] - self.origin[2]) * INV_CELL_SIZE).floor() as isize;

            let x0 = (cx - SEARCH_SPAN).max(0) as usize;
            let x1 = (cx + SEARCH_SPAN).min(self.dims[0] as isize - 1) as usize;
            let y0 = (cy - SEARCH_SPAN).max(0) as usize;
            let y1 = (cy + SEARCH_SPAN).min(self.dims[1] as isize - 1) as usize;
            let z0 = (cz - SEARCH_SPAN).max(0) as usize;
            let z1 = (cz + SEARCH_SPAN).min(self.dims[2] as isize - 1) as usize;

            let xs = latom.xs;
            let lr = xs.vdw_radius();

            for ix in x0..=x1 {
                let bx = ix * dx_stride;
                for iy in y0..=y1 {
                    let bxy = bx + iy * dy_stride;
                    let start = self.cell_offsets[bxy + z0];
                    let end = self.cell_offsets[bxy + z1 + 1];
                    for ra in &self.atoms[start..end] {
                        let dx = pos[0] - ra.pos[0];
                        let dy = pos[1] - ra.pos[1];
                        let dz = pos[2] - ra.pos[2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 >= VINA_CUTOFF_SQ {
                            continue;
                        }
                        let r = r2.sqrt().max(0.01);
                        let d = r - (lr + ra.radius);
                        let pt = vina_terms(
                            d,
                            is_hydrophobic_pair(xs, ra.xs),
                            is_hbond_pair(xs, ra.xs),
                        );
                        inter += pt.weighted_energy();
                        inter_terms.add_assign(&pt);
                    }
                }
            }
        }

        let (intra, _) = ligand.intra_energy_and_terms(coords, None);
        let total_raw = inter + intra;
        let affinity = apply_rot_penalty(inter, ligand.num_rot);
        ScoreBreakdown {
            inter,
            intra,
            total_raw,
            affinity,
            num_rot: ligand.num_rot,
            terms: inter_terms,
        }
    }

    /// Evaluate total raw energy (inter + intra) and Cartesian gradient on every ligand atom.
    pub fn energy_and_grad(
        &self,
        ligand: &Ligand,
        coords: &[[f64; 3]],
        grads: &mut [[f64; 3]],
    ) -> f64 {
        let mut inter = 0.0;
        for (li, latom) in ligand.atoms.iter().enumerate() {
            let (e, g) = self.atom_energy_grad(coords[li], latom.xs);
            inter += e;
            grads[li] = g;
        }
        let (intra, _) = ligand.intra_energy_and_terms(coords, Some(grads));
        inter + intra
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdbqt::{brute_force_score, parse_ligands_str, parse_receptor_str};

    #[test]
    fn spatial_grid_matches_brute_force_exact() {
        let mut rec_lines = String::new();
        let types = ["C", "OA", "NA", "S", "F"];
        for i in 0..80 {
            let x = (i % 5) as f64 * 2.1 - 4.0;
            let y = ((i / 5) % 4) as f64 * 2.3 - 3.0;
            let z = (i / 20) as f64 * 2.5 - 3.0;
            let t = types[i % types.len()];
            rec_lines.push_str(&format!(
                "ATOM  {:5}  CA  ALA A{:4}    {:8.3}{:8.3}{:8.3}  1.00  0.00     0.000 {}\n",
                i + 1,
                i + 1,
                x,
                y,
                z,
                t
            ));
        }
        let lig_txt = "\
ROOT
ATOM      1  C1  UNL     1       0.200   0.300   0.400  1.00  0.00     0.000 C
ATOM      2  O1  UNL     1       1.500   0.500   0.200  1.00  0.00    -0.300 OA
ATOM      3  N1  UNL     1      -0.800   1.200   0.800  1.00  0.00    -0.200 NA
ENDROOT
BRANCH   1   4
ATOM      4  C2  UNL     1       0.000  -1.100   0.600  1.00  0.00     0.000 C
ATOM      5  F1  UNL     1       1.000  -1.800   1.200  1.00  0.00     0.000 F
ENDBRANCH   1   4
TORSDOF 1
";
        let rec = parse_receptor_str("r", &rec_lines).unwrap();
        let lig = parse_ligands_str("l", lig_txt).unwrap().pop().unwrap();
        let coords = lig.coords();
        let bf = brute_force_score(&rec, &lig, &coords);
        let grid = ReceptorGrid::build(&rec);
        let gs = grid.score_pose(&lig, &coords);

        assert!((bf.inter - gs.inter).abs() < 1e-12);
        assert!((bf.intra - gs.intra).abs() < 1e-12);
        assert!((bf.affinity - gs.affinity).abs() < 1e-12);
        assert!((bf.terms.gauss1 - gs.terms.gauss1).abs() < 1e-12);
        assert!((bf.terms.hydrogen - gs.terms.hydrogen).abs() < 1e-12);
    }
}

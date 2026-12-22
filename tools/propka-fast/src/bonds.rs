use crate::group::{Atom, Conformation};
use crate::math::{squared_distance, Vec3};
use crate::spatial::SpatialGrid;

const DISULFIDE_DIST_SQ: f64 = 2.5 * 2.5;
const FLUORIDE_DIST_SQ: f64 = 1.7 * 1.7;
const HYDROGEN_DIST_SQ: f64 = 1.5 * 1.5;
const DEFAULT_DIST_SQ: f64 = 2.0 * 2.0;
const MAX_SQ_DIST: f64 = 2.5 * 2.5;
const BOX_SIZE: f64 = 2.51;

const HALF_NEIGHBORS: [(i32, i32, i32); 13] = [
    (-1, -1, -1),
    (-1, -1, 0),
    (-1, -1, 1),
    (-1, 0, -1),
    (-1, 0, 0),
    (-1, 0, 1),
    (-1, 1, -1),
    (-1, 1, 0),
    (-1, 1, 1),
    (0, -1, -1),
    (0, -1, 0),
    (0, -1, 1),
    (0, 0, -1),
];

#[inline]
fn check_bond_distance(a1: &Atom, a2: &Atom) -> bool {
    let sq_dist = squared_distance(a1.pos, a2.pos);
    if sq_dist > MAX_SQ_DIST {
        return false;
    }
    let h1 = a1.element == "H";
    let h2 = a2.element == "H";
    let h_count = (h1 as u8) + (h2 as u8);
    if sq_dist < HYDROGEN_DIST_SQ && h_count == 1 {
        return true;
    }
    if sq_dist < DEFAULT_DIST_SQ && h_count == 0 {
        return true;
    }
    if a1.element == "S" && a2.element == "S" && sq_dist < DISULFIDE_DIST_SQ {
        return true;
    }
    if a1.element == "F" && a2.element == "F" && sq_dist < FLUORIDE_DIST_SQ {
        return true;
    }
    false
}

#[inline]
fn try_make_bond(atoms: &mut [Atom], i: usize, j: usize) {
    if i == j {
        return;
    }
    if atoms[j].bonded.contains(&i) {
        return;
    }
    if check_bond_distance(&atoms[i], &atoms[j]) {
        if !atoms[i].bonded.contains(&j) {
            atoms[i].bonded.push(j);
        }
        if !atoms[j].bonded.contains(&i) {
            atoms[j].bonded.push(i);
        }
        if atoms[i].element == "S" && atoms[j].element == "S" {
            atoms[i].cysteine_bridge = true;
            atoms[j].cysteine_bridge = true;
        }
    }
}

pub fn find_bonds(conf: &mut Conformation) {
    let pts: Vec<Vec3> = conf.atoms.iter().map(|a| a.pos).collect();
    let grid = SpatialGrid::build(&pts, BOX_SIZE);

    for &(cx, cy, cz, start, len) in grid.cells() {
        let cell = grid.span(start, len);
        for a in 0..cell.len() {
            let i = cell[a] as usize;
            for b in (a + 1)..cell.len() {
                let j = cell[b] as usize;
                try_make_bond(&mut conf.atoms, i, j);
            }
        }
        for &(dx, dy, dz) in &HALF_NEIGHBORS {
            let nbr = grid.cell_items(cx + dx, cy + dy, cz + dz);
            if nbr.is_empty() {
                continue;
            }
            for &ia in cell {
                let i = ia as usize;
                for &jb in nbr {
                    let j = jb as usize;
                    try_make_bond(&mut conf.atoms, i, j);
                }
            }
        }
    }
}

pub fn add_pi_electron_info(atoms: &mut [Atom]) {
    for atom in atoms.iter_mut() {
        if atom.is_hetatm {
            atom.num_pi_elec_2_3_bonds = match atom.sybyl_type.as_str() {
                "C.ar" | "C.2" | "O.2" | "O.co2" | "N.ar" => 1,
                "C.1" | "N.1" => 2,
                "N.pl3" => 0,
                _ => atom.num_pi_elec_2_3_bonds,
            };
            atom.num_pi_elec_conj_2_3_bonds = match atom.sybyl_type.as_str() {
                "N.am" | "N.pl3" => 1,
                _ => atom.num_pi_elec_conj_2_3_bonds,
            };
        } else {
            let sidechain_pi = match (atom.res_name.as_str(), atom.name.as_str()) {
                ("ARG", "CZ" | "NH1")
                | ("ASN", "OD1" | "CG")
                | ("ASP", "OD1" | "CG")
                | ("GLU", "OE1" | "CD")
                | ("GLN", "OE1" | "CD")
                | ("HIS", "CG" | "CD2" | "ND1" | "CE1")
                | ("PHE", "CG" | "CD1" | "CE1" | "CZ" | "CE2" | "CD2")
                | ("TRP", "CG" | "CD1" | "CE2" | "CD2" | "CE3" | "CZ3" | "CH2" | "CZ2")
                | ("TYR", "CG" | "CD1" | "CE1" | "CZ" | "CE2" | "CD2") => Some(1),
                _ => None,
            };
            if let Some(v) = sidechain_pi {
                atom.num_pi_elec_2_3_bonds = v;
            }
            let sidechain_conj = match (atom.res_name.as_str(), atom.name.as_str()) {
                ("ARG", "NE" | "NH2")
                | ("ASN", "ND2")
                | ("GLN", "NE2")
                | ("HIS", "NE2")
                | ("TRP", "NE1") => Some(1),
                _ => None,
            };
            if let Some(v) = sidechain_conj {
                atom.num_pi_elec_conj_2_3_bonds = v;
            }
            if atom.name == "C" || atom.name == "O" {
                atom.num_pi_elec_2_3_bonds = 1;
            }
            if atom.name == "N" && atom.bonded.len() > 1 {
                atom.num_pi_elec_conj_2_3_bonds = 1;
            }
        }
    }
}

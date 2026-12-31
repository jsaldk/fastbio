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

const ELEM_OTHER: u8 = 0;
const ELEM_H: u8 = 1;
const ELEM_S: u8 = 2;
const ELEM_F: u8 = 3;

#[inline(always)]
fn elem_code(e: &str) -> u8 {
    match e.as_bytes() {
        b"H" => ELEM_H,
        b"S" => ELEM_S,
        b"F" => ELEM_F,
        _ => ELEM_OTHER,
    }
}

#[inline(always)]
fn check_bond_sq(sq_dist: f64, e1: u8, e2: u8) -> bool {
    if sq_dist > MAX_SQ_DIST {
        return false;
    }
    let h_count = (e1 == ELEM_H) as u8 + (e2 == ELEM_H) as u8;
    if sq_dist < HYDROGEN_DIST_SQ && h_count == 1 {
        return true;
    }
    if sq_dist < DEFAULT_DIST_SQ && h_count == 0 {
        return true;
    }
    if e1 == ELEM_S && e2 == ELEM_S && sq_dist < DISULFIDE_DIST_SQ {
        return true;
    }
    if e1 == ELEM_F && e2 == ELEM_F && sq_dist < FLUORIDE_DIST_SQ {
        return true;
    }
    false
}

#[inline]
fn check_bond_distance(a1: &Atom, a2: &Atom) -> bool {
    let sq_dist = squared_distance(a1.pos, a2.pos);
    check_bond_sq(sq_dist, elem_code(a1.element.as_str()), elem_code(a2.element.as_str()))
}

#[inline]
fn try_make_bond(atoms: &mut [Atom], i: usize, j: usize) {
    debug_assert_ne!(i, j);
    if check_bond_distance(&atoms[i], &atoms[j]) {
        atoms[i].bonded.push(j);
        atoms[j].bonded.push(i);
        if atoms[i].element == "S" && atoms[j].element == "S" {
            atoms[i].cysteine_bridge = true;
            atoms[j].cysteine_bridge = true;
        }
    }
}

#[inline(always)]
fn record_bond(atoms: &mut [Atom], i: usize, j: usize, e1: u8, e2: u8) {
    atoms[i].bonded.push(j);
    atoms[j].bonded.push(i);
    if e1 == ELEM_S && e2 == ELEM_S {
        atoms[i].cysteine_bridge = true;
        atoms[j].cysteine_bridge = true;
    }
}

pub fn find_bonds(conf: &mut Conformation) {
    let n = conf.atoms.len();
    if n < 2 {
        return;
    }
    let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut finite = true;
    for a in &conf.atoms {
        let p = a.pos;
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            finite = false;
            break;
        }
        if p.x < lo.x { lo.x = p.x; }
        if p.y < lo.y { lo.y = p.y; }
        if p.z < lo.z { lo.z = p.z; }
        if p.x > hi.x { hi.x = p.x; }
        if p.y > hi.y { hi.y = p.y; }
        if p.z > hi.z { hi.z = p.z; }
    }
    let inv = 1.0 / BOX_SIZE;
    let min_cx = (lo.x * inv).floor();
    let min_cy = (lo.y * inv).floor();
    let min_cz = (lo.z * inv).floor();
    let max_cx = (hi.x * inv).floor();
    let max_cy = (hi.y * inv).floor();
    let max_cz = (hi.z * inv).floor();
    let dx_f = max_cx - min_cx + 1.0;
    let dy_f = max_cy - min_cy + 1.0;
    let dz_f = max_cz - min_cz + 1.0;
    let limit = (n * 16).max(8192).min(2_000_000) as f64;

    if finite
        && dx_f * dy_f * dz_f <= limit
        && min_cx >= (i32::MIN as f64)
        && max_cx <= (i32::MAX as f64)
        && min_cy >= (i32::MIN as f64)
        && max_cy <= (i32::MAX as f64)
        && min_cz >= (i32::MIN as f64)
        && max_cz <= (i32::MAX as f64)
    {
        let mcx = min_cx as i32;
        let mcy = min_cy as i32;
        let mcz = min_cz as i32;
        let dx = dx_f as i32;
        let dy = dy_f as i32;
        let dz = dz_f as i32;
        let d0 = dx as usize;
        let d1 = dy as usize;
        let d01 = d0 * d1;
        let ncell = d01 * (dz as usize);

        // O(N) counting sort that records non-empty cells directly in first-atom
        // appearance order (zero empty-cell scan, zero sorting, exact SpatialGrid order).
        let mut counts = vec![0u32; ncell];
        let mut active: Vec<(i32, i32, i32, usize)> = Vec::with_capacity(n);
        let mut cell_of = Vec::with_capacity(n);
        for a in &conf.atoms {
            let ix = ((a.pos.x * inv).floor() as i32 - mcx).clamp(0, dx - 1);
            let iy = ((a.pos.y * inv).floor() as i32 - mcy).clamp(0, dy - 1);
            let iz = ((a.pos.z * inv).floor() as i32 - mcz).clamp(0, dz - 1);
            let c = (iz as usize) * d01 + (iy as usize) * d0 + (ix as usize);
            if counts[c] == 0 {
                active.push((ix, iy, iz, c));
            }
            counts[c] += 1;
            cell_of.push(c as u32);
        }
        // Pack only active cells into contiguous SoA arrays: start[c] = begin, counts[c] = end.
        let mut start = vec![0u32; ncell];
        let mut off = 0u32;
        for &(_, _, _, c) in &active {
            let cnt = counts[c];
            start[c] = off;
            counts[c] = off + cnt;
            off += cnt;
        }
        let mut px = vec![0.0f64; n];
        let mut py = vec![0.0f64; n];
        let mut pz = vec![0.0f64; n];
        let mut ec = vec![0u8; n];
        let mut orig = vec![0u32; n];
        let mut cursor = start.clone();
        for (i, a) in conf.atoms.iter().enumerate() {
            let c = cell_of[i] as usize;
            let dst = cursor[c] as usize;
            cursor[c] = (dst + 1) as u32;
            px[dst] = a.pos.x;
            py[dst] = a.pos.y;
            pz[dst] = a.pos.z;
            ec[dst] = elem_code(a.element.as_str());
            orig[dst] = i as u32;
        }

        for &(cx, cy, cz, c) in &active {
            let s0 = start[c] as usize;
            let e0 = counts[c] as usize;
            // Intra-cell pairs
            for a in s0..e0 {
                let (ax, ay, az, ea, ia) = (px[a], py[a], pz[a], ec[a], orig[a] as usize);
                for b in (a + 1)..e0 {
                    let ddx = ax - px[b];
                    let ddy = ay - py[b];
                    let ddz = az - pz[b];
                    let sq = ddx * ddx + ddy * ddy + ddz * ddz;
                    if sq <= MAX_SQ_DIST && check_bond_sq(sq, ea, ec[b]) {
                        record_bond(&mut conf.atoms, ia, orig[b] as usize, ea, ec[b]);
                    }
                }
            }
            // Half-shell neighbor cells (exact 13-neighbor half-space)
            for &(ox, oy, oz) in &HALF_NEIGHBORS {
                let nx = cx + ox;
                let ny = cy + oy;
                let nz = cz + oz;
                if nx < 0 || nx >= dx || ny < 0 || ny >= dy || nz < 0 || nz >= dz {
                    continue;
                }
                let nc = (nz as usize) * d01 + (ny as usize) * d0 + (nx as usize);
                let ne = counts[nc] as usize;
                if ne == 0 {
                    continue;
                }
                let ns = start[nc] as usize;
                for a in s0..e0 {
                    let (ax, ay, az, ea, ia) = (px[a], py[a], pz[a], ec[a], orig[a] as usize);
                    for b in ns..ne {
                        let ddx = ax - px[b];
                        let ddy = ay - py[b];
                        let ddz = az - pz[b];
                        let sq = ddx * ddx + ddy * ddy + ddz * ddz;
                        if sq <= MAX_SQ_DIST && check_bond_sq(sq, ea, ec[b]) {
                            record_bond(&mut conf.atoms, ia, orig[b] as usize, ea, ec[b]);
                        }
                    }
                }
            }
        }
        return;
    }

    let pts: Vec<Vec3> = conf.atoms.iter().map(|a| a.pos).collect();
    let grid = SpatialGrid::build(&pts, BOX_SIZE);

    for &(cx, cy, cz, start, len) in grid.cells() {
        let cell = grid.span(start, len);
        for (a, &ia) in cell.iter().enumerate() {
            let i = ia as usize;
            for &jb in &cell[a + 1..] {
                let j = jb as usize;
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

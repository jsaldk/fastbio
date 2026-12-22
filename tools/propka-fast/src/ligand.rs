use crate::group::Atom;
use crate::math::squared_distance;

const MAX_C_DOUBLE_BOND_SQ: f64 = 1.3 * 1.3;
const MAX_C_TRIPLE_BOND_SQ: f64 = 1.2 * 1.2;
const PLANARITY_MARGIN: f64 = 0.20;

pub fn is_ring_member(atoms: &[Atom], start: usize) -> Vec<usize> {
    let mut path = Vec::with_capacity(11);
    identify_ring(atoms, start, start, 0, &mut path)
}

fn identify_ring(
    atoms: &[Atom],
    this: usize,
    orig: usize,
    mut depth: usize,
    path: &mut Vec<usize>,
) -> Vec<usize> {
    depth += 1;
    path.push(this);
    let mut best: Vec<usize> = Vec::new();
    if depth <= 10 {
        for &nb in atoms[this].bonded.as_slice() {
            if atoms[nb].element == "H" {
                continue;
            }
            if nb == orig && depth > 2 {
                best = path.clone();
                break;
            }
            if !path.contains(&nb) {
                let candidate = identify_ring(atoms, nb, orig, depth, path);
                if !candidate.is_empty() && (best.is_empty() || candidate.len() < best.len()) {
                    best = candidate;
                }
            }
        }
    }
    path.pop();
    best
}

pub fn are_atoms_planar(atoms: &[Atom], indices: &[usize]) -> bool {
    if indices.len() < 4 {
        return false;
    }
    let p0 = atoms[indices[0]].pos;
    let v1 = atoms[indices[1]].pos.sub(p0);
    let v2 = atoms[indices[2]].pos.sub(p0);
    let norm = v1.cross(v2).rescale(1.0);
    for &idx in &indices[3..] {
        let v = atoms[idx].pos.sub(p0).rescale(1.0);
        if v.dot(norm).abs() > PLANARITY_MARGIN {
            return false;
        }
    }
    true
}

pub fn is_planar(atoms: &[Atom], idx: usize) -> bool {
    let mut list = Vec::with_capacity(1 + atoms[idx].bonded.len());
    list.push(idx);
    list.extend_from_slice(atoms[idx].bonded.as_slice());
    are_atoms_planar(atoms, &list)
}

pub fn is_aromatic_ring(atoms: &[Atom], ring: &[usize]) -> bool {
    if ring.len() < 5 {
        return false;
    }
    let mut rotated = Vec::with_capacity(ring.len());
    for i in 0..ring.len() {
        rotated.clear();
        rotated.extend_from_slice(&ring[i..]);
        rotated.extend_from_slice(&ring[..i]);
        if !are_atoms_planar(atoms, &rotated) {
            return false;
        }
    }
    true
}

#[inline]
fn set_type(atoms: &mut [Atom], idx: usize, ty: &str) {
    atoms[idx].sybyl_type.set(ty);
    atoms[idx].sybyl_assigned = true;
}

pub fn assign_all_ligand_sybyl_types(atoms: &mut [Atom]) {
    for idx in 0..atoms.len() {
        if atoms[idx].is_hetatm {
            assign_sybyl_type(atoms, idx);
        }
    }
}

pub fn assign_sybyl_type(atoms: &mut [Atom], idx: usize) {
    if atoms[idx].sybyl_assigned {
        return;
    }
    let ring = is_ring_member(atoms, idx);
    let aromatic = is_aromatic_ring(atoms, &ring);
    let planar = is_planar(atoms, idx);
    let elem = atoms[idx].element;
    let bonded: Vec<usize> = atoms[idx].bonded.as_slice().to_vec();

    if aromatic {
        for &r in &ring {
            let re = atoms[r].element.as_str();
            if re == "C" {
                set_type(atoms, r, "C.ar");
            } else if re == "N" {
                set_type(atoms, r, "N.ar");
            }
        }
        return;
    }

    if elem == "O" || elem == "N" || elem == "C" {
        let mut o_atom = None;
        let mut n_atom = None;
        let mut c_atom = None;
        if elem == "O" || elem == "N" {
            for &b in &bonded {
                if atoms[b].element == "C" {
                    for &bb in atoms[b].bonded.as_slice() {
                        if atoms[bb].element == "N" && elem == "O" {
                            o_atom = Some(idx);
                            c_atom = Some(b);
                            n_atom = Some(bb);
                        } else if atoms[bb].element == "O" && elem == "N" {
                            n_atom = Some(idx);
                            c_atom = Some(b);
                            o_atom = Some(bb);
                        }
                    }
                }
            }
        }
        if elem == "C" {
            let ns: Vec<usize> = bonded
                .iter()
                .copied()
                .filter(|&b| atoms[b].element == "N")
                .collect();
            let os: Vec<usize> = bonded
                .iter()
                .copied()
                .filter(|&b| atoms[b].element == "O")
                .collect();
            if ns.len() == 1 && os.len() == 1 {
                c_atom = Some(idx);
                n_atom = Some(ns[0]);
                o_atom = Some(os[0]);
            }
        }
        if let (Some(c), Some(n), Some(o)) = (c_atom, n_atom, o_atom) {
            let n_ring = is_ring_member(atoms, n);
            let n_heavy = atoms[n]
                .bonded
                .iter()
                .filter(|&&b| atoms[b].element != "H")
                .count();
            if !is_aromatic_ring(atoms, &n_ring) && n_heavy == 2 {
                set_type(atoms, n, "N.am");
                set_type(atoms, c, "C.2");
                set_type(atoms, o, "O.2");
                return;
            }
        }
    }

    if elem == "C" {
        let oxy_indices: Vec<usize> = bonded
            .iter()
            .copied()
            .filter(|&b| atoms[b].element == "O")
            .collect();
        if bonded.len() == 3 && oxy_indices.len() == 2 {
            let o1 = oxy_indices[0];
            let o2 = oxy_indices[1];
            if atoms[o1].bonded.len() == 1 && atoms[o2].bonded.len() == 1 {
                set_type(atoms, o1, "O.co2-");
                set_type(atoms, o2, "O.co2");
                set_type(atoms, idx, "C.2");
                return;
            }
        }
        if bonded.len() <= 2 {
            for &b in &bonded {
                if squared_distance(atoms[idx].pos, atoms[b].pos) < MAX_C_TRIPLE_BOND_SQ {
                    set_type(atoms, idx, "C.1");
                    let ty = format!("{}.1", atoms[b].element.as_str());
                    set_type(atoms, b, &ty);
                }
            }
            if atoms[idx].sybyl_assigned {
                return;
            }
        }
        if planar {
            set_type(atoms, idx, "C.2");
            for &b in &bonded {
                if atoms[b].element == "N"
                    && (atoms[b].bonded.len() < 3 || is_planar(atoms, b))
                {
                    set_type(atoms, b, "N.pl3");
                }
            }
            return;
        }
        set_type(atoms, idx, "C.3");
        return;
    }

    if elem == "N" {
        if bonded.len() == 1 && is_planar(atoms, bonded[0]) {
            set_type(atoms, idx, "N.pl3");
            return;
        }
        if planar {
            set_type(atoms, idx, "N.pl3");
            return;
        }
        set_type(atoms, idx, "N.3");
        return;
    }

    if elem == "O" {
        set_type(atoms, idx, "O.3");
        if bonded.len() == 1 {
            let b = bonded[0];
            if atoms[b].element == "C" {
                let c_oxy: Vec<usize> = atoms[b]
                    .bonded
                    .iter()
                    .copied()
                    .filter(|&nb| atoms[nb].element == "O")
                    .collect();
                if atoms[b].bonded.len() == 3 && c_oxy.len() == 2 {
                    let o1 = c_oxy[0];
                    let o2 = c_oxy[1];
                    if atoms[o1].bonded.len() == 1 && atoms[o2].bonded.len() == 1 {
                        set_type(atoms, o1, "O.co2-");
                        set_type(atoms, o2, "O.co2");
                        set_type(atoms, b, "C.2");
                        return;
                    }
                }
            }
            if squared_distance(atoms[idx].pos, atoms[b].pos) < MAX_C_DOUBLE_BOND_SQ {
                set_type(atoms, idx, "O.2");
                if atoms[b].element == "C" {
                    set_type(atoms, b, "C.2");
                }
            }
        }
        return;
    }

    if elem == "S" {
        let oxy_indices: Vec<usize> = bonded
            .iter()
            .copied()
            .filter(|&b| atoms[b].element == "O")
            .collect();
        if oxy_indices.len() == 2 {
            set_type(atoms, oxy_indices[0], "O.2");
            set_type(atoms, oxy_indices[1], "O.2");
            set_type(atoms, idx, "S.o2");
            return;
        }
        if oxy_indices.len() == 4 {
            let mut no_o2 = 0;
            for &b in &bonded {
                if atoms[b].bonded.len() == 1 && no_o2 < 2 {
                    set_type(atoms, b, "O.2");
                    no_o2 += 1;
                } else {
                    set_type(atoms, b, "O.3");
                }
            }
        }
        set_type(atoms, idx, "S.3");
        return;
    }

    if elem == "P" {
        set_type(atoms, idx, "P.3");
        for &b in &bonded {
            if atoms[b].element == "O" {
                set_type(atoms, b, "O.3");
            }
        }
        return;
    }

    let es = elem.as_str();
    let mut chars = es.chars();
    let cap = match chars.next() {
        Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str().to_ascii_lowercase()),
        None => String::new(),
    };
    set_type(atoms, idx, &cap);
}

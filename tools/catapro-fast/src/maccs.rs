//! Pure-Rust SMILES parser + ring/aromaticity perception + RDKit-compatible MACCS-167 key generator.
//! Zero Python/RDKit runtime dependency. Used for unseen SMILES not in the precomputed .catasub cache.

use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
}

#[derive(Debug, Clone)]
pub struct Atom {
    pub atomic_num: u8,
    pub aromatic: bool,
    pub charge: i8,
    pub total_h: u8,
    pub in_ring: bool,
    pub degree: u8, // heavy-atom degree
}

#[derive(Debug, Clone)]
pub struct Bond {
    pub u: usize,
    pub v: usize,
    pub order: BondOrder,
    pub aromatic: bool,
    pub in_ring: bool,
}

#[derive(Debug, Clone)]
pub struct Mol {
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    pub adj: Vec<Vec<(usize, usize)>>, // atom -> [(neighbor_atom, bond_idx)]
    pub n_frags: usize,
    pub n_arom_rings: usize,
}

fn symbol_to_z(sym: &str) -> u8 {
    match sym {
        "H" => 1, "He" => 2, "Li" => 3, "Be" => 4, "B" => 5, "C" => 6, "N" => 7, "O" => 8, "F" => 9, "Ne" => 10,
        "Na" => 11, "Mg" => 12, "Al" => 13, "Si" => 14, "P" => 15, "S" => 16, "Cl" => 17, "Ar" => 18,
        "K" => 19, "Ca" => 20, "Sc" => 21, "Ti" => 22, "V" => 23, "Cr" => 24, "Mn" => 25, "Fe" => 26,
        "Co" => 27, "Ni" => 28, "Cu" => 29, "Zn" => 30, "Ga" => 31, "Ge" => 32, "As" => 33, "Se" => 34,
        "Br" => 35, "Kr" => 36, "Rb" => 37, "Sr" => 38, "Y" => 39, "Zr" => 40, "Nb" => 41, "Mo" => 42,
        "Tc" => 43, "Ru" => 44, "Rh" => 45, "Pd" => 46, "Ag" => 47, "Cd" => 48, "In" => 49, "Sn" => 50,
        "Sb" => 51, "Te" => 52, "I" => 53, "Xe" => 54, "Cs" => 55, "Ba" => 56, "La" => 57, "Ce" => 58,
        "Pr" => 59, "Nd" => 60, "Pm" => 61, "Sm" => 62, "Eu" => 63, "Gd" => 64, "Tb" => 65, "Dy" => 66,
        "Ho" => 67, "Er" => 68, "Tm" => 69, "Yb" => 70, "Lu" => 71, "Hf" => 72, "Ta" => 73, "W" => 74,
        "Re" => 75, "Os" => 76, "Ir" => 77, "Pt" => 78, "Au" => 79, "Hg" => 80, "Tl" => 81, "Pb" => 82,
        "Bi" => 83, "Po" => 84, "At" => 85, "Rn" => 86, "Fr" => 87, "Ra" => 88, "Ac" => 89, "Th" => 90,
        "Pa" => 91, "U" => 92, "Np" => 93, "Pu" => 94, "Am" => 95, "Cm" => 96, "Bk" => 97, "Cf" => 98,
        "Es" => 99, "Fm" => 100, "Md" => 101, "No" => 102, "Lr" => 103, "Rf" => 104,
        _ => 0,
    }
}

fn default_implicit_h(z: u8, aromatic: bool, bond_order_sum_x2: u32, deg: usize) -> u8 {
    if aromatic {
        return match z {
            6 => if deg <= 2 && bond_order_sum_x2 <= 6 { 1 } else { 0 },
            5 => if deg <= 2 { 1 } else { 0 },
            _ => 0,
        };
    }
    let val = bond_order_sum_x2.div_ceil(2);
    let target = match z {
        5 => 3,
        6 => 4,
        7 => if val <= 3 { 3 } else { 5 },
        8 => 2,
        9 | 17 | 35 | 53 => 1,
        15 => if val <= 3 { 3 } else { 5 },
        16 => if val <= 2 { 2 } else if val <= 4 { 4 } else { 6 },
        _ => val,
    };
    target.saturating_sub(val) as u8
}

#[derive(Clone)]
struct RawAtom {
    z: u8,
    aromatic: bool,
    charge: i8,
    explicit_h: Option<u8>,
}

pub fn parse_smiles(smiles: &str) -> Option<Mol> {
    let bytes = smiles.trim().as_bytes();
    let n = bytes.len();
    if n == 0 {
        return None;
    }
    let mut raw_atoms: Vec<RawAtom> = Vec::new();
    let mut raw_bonds: Vec<(usize, usize, Option<BondOrder>)> = Vec::new();
    let mut stack: Vec<Option<usize>> = Vec::new();
    let mut ring_open: [Option<(usize, Option<BondOrder>)>; 100] = [None; 100];

    let mut cur_atom: Option<usize> = None;
    let mut pending_bond: Option<BondOrder> = None;
    let mut i = 0usize;

    while i < n {
        let c = bytes[i];
        match c {
            b'(' => {
                stack.push(cur_atom);
                i += 1;
            }
            b')' => {
                cur_atom = stack.pop().unwrap_or(None);
                pending_bond = None;
                i += 1;
            }
            b'.' => {
                cur_atom = None;
                pending_bond = None;
                i += 1;
            }
            b'-' => { pending_bond = Some(BondOrder::Single); i += 1; }
            b'=' => { pending_bond = Some(BondOrder::Double); i += 1; }
            b'#' => { pending_bond = Some(BondOrder::Triple); i += 1; }
            b':' => { pending_bond = Some(BondOrder::Aromatic); i += 1; }
            b'/' | b'\\' => { pending_bond = Some(BondOrder::Single); i += 1; }
            b'0'..=b'9' | b'%' => {
                let rnum = if c == b'%' {
                    if i + 2 >= n { return None; }
                    let d1 = bytes[i + 1].checked_sub(b'0')? as usize;
                    let d2 = bytes[i + 2].checked_sub(b'0')? as usize;
                    i += 3;
                    d1 * 10 + d2
                } else {
                    i += 1;
                    (c - b'0') as usize
                };
                if rnum >= 100 { return None; }
                let a = cur_atom?;
                if let Some((other, b1)) = ring_open[rnum].take() {
                    let ord = pending_bond.or(b1);
                    raw_bonds.push((other, a, ord));
                } else {
                    ring_open[rnum] = Some((a, pending_bond));
                }
                pending_bond = None;
            }
            b'[' => {
                let start = i + 1;
                let mut end = start;
                while end < n && bytes[end] != b']' {
                    end += 1;
                }
                if end >= n { return None; }
                let inner = &bytes[start..end];
                i = end + 1;

                let mut p = 0usize;
                // Skip isotope digits
                while p < inner.len() && inner[p].is_ascii_digit() {
                    p += 1;
                }
                if p >= inner.len() { return None; }
                let (z, aromatic) = if inner[p].is_ascii_lowercase() {
                    if p + 1 < inner.len() && inner[p + 1].is_ascii_lowercase() {
                        let s2 = [inner[p].to_ascii_uppercase(), inner[p + 1]];
                        let z2 = symbol_to_z(std::str::from_utf8(&s2).ok()?);
                        if z2 != 0 && matches!(z2, 33 | 34 | 52) {
                            p += 2;
                            (z2, true)
                        } else {
                            let s1 = [inner[p].to_ascii_uppercase()];
                            p += 1;
                            (symbol_to_z(std::str::from_utf8(&s1).ok()?), true)
                        }
                    } else {
                        let s1 = [inner[p].to_ascii_uppercase()];
                        p += 1;
                        (symbol_to_z(std::str::from_utf8(&s1).ok()?), true)
                    }
                } else if inner[p] == b'*' {
                    p += 1;
                    (0, false)
                } else {
                    if p + 1 < inner.len() && inner[p + 1].is_ascii_lowercase() {
                        let s2 = std::str::from_utf8(&inner[p..p + 2]).ok()?;
                        let z2 = symbol_to_z(s2);
                        if z2 != 0 {
                            p += 2;
                            (z2, false)
                        } else {
                            let s1 = std::str::from_utf8(&inner[p..p + 1]).ok()?;
                            p += 1;
                            (symbol_to_z(s1), false)
                        }
                    } else {
                        let s1 = std::str::from_utf8(&inner[p..p + 1]).ok()?;
                        p += 1;
                        (symbol_to_z(s1), false)
                    }
                };

                // Skip chirality @ / @@
                while p < inner.len() && inner[p] == b'@' {
                    p += 1;
                }
                // Explicit H count
                let mut h_cnt = 0u8;
                if p < inner.len() && inner[p] == b'H' {
                    p += 1;
                    if p < inner.len() && inner[p].is_ascii_digit() {
                        h_cnt = inner[p] - b'0';
                        p += 1;
                    } else {
                        h_cnt = 1;
                    }
                }
                // Charge
                let mut charge = 0i8;
                while p < inner.len() && (inner[p] == b'+' || inner[p] == b'-') {
                    let sign = if inner[p] == b'+' { 1i8 } else { -1i8 };
                    p += 1;
                    if p < inner.len() && inner[p].is_ascii_digit() {
                        let mut mag = 0i8;
                        while p < inner.len() && inner[p].is_ascii_digit() {
                            mag = mag * 10 + (inner[p] - b'0') as i8;
                            p += 1;
                        }
                        charge += sign * mag;
                    } else {
                        charge += sign;
                    }
                }

                let idx = raw_atoms.len();
                raw_atoms.push(RawAtom { z, aromatic, charge, explicit_h: Some(h_cnt) });
                if let Some(prev) = cur_atom {
                    raw_bonds.push((prev, idx, pending_bond));
                }
                cur_atom = Some(idx);
                pending_bond = None;
            }
            _ => {
                // Organic subset atom
                let (z, aromatic) = if c == b'C' && i + 1 < n && bytes[i + 1] == b'l' {
                    i += 2; (17, false)
                } else if c == b'B' && i + 1 < n && bytes[i + 1] == b'r' {
                    i += 2; (35, false)
                } else {
                    i += 1;
                    match c {
                        b'B' => (5, false), b'C' => (6, false), b'N' => (7, false), b'O' => (8, false),
                        b'P' => (15, false), b'S' => (16, false), b'F' => (9, false), b'I' => (53, false),
                        b'b' => (5, true), b'c' => (6, true), b'n' => (7, true), b'o' => (8, true),
                        b'p' => (15, true), b's' => (16, true),
                        b'*' => (0, false),
                        _ => return None,
                    }
                };
                let idx = raw_atoms.len();
                raw_atoms.push(RawAtom { z, aromatic, charge: 0, explicit_h: None });
                if let Some(prev) = cur_atom {
                    raw_bonds.push((prev, idx, pending_bond));
                }
                cur_atom = Some(idx);
                pending_bond = None;
            }
        }
    }

    if raw_atoms.is_empty() {
        return None;
    }

    // Fold explicit single-bonded [H] atoms onto their heavy neighbor (matches RDKit removeHs=True)
    let mut raw_adj: Vec<Vec<(usize, BondOrder)>> = vec![Vec::new(); raw_atoms.len()];
    let mut resolved_bonds: Vec<(usize, usize, BondOrder)> = Vec::with_capacity(raw_bonds.len());
    for &(u, v, opt_ord) in &raw_bonds {
        let ord = opt_ord.unwrap_or_else(|| {
            if raw_atoms[u].aromatic && raw_atoms[v].aromatic {
                BondOrder::Aromatic
            } else {
                BondOrder::Single
            }
        });
        raw_adj[u].push((v, ord));
        raw_adj[v].push((u, ord));
        resolved_bonds.push((u, v, ord));
    }

    let mut is_removed_h = vec![false; raw_atoms.len()];
    let mut extra_h = vec![0u8; raw_atoms.len()];
    for (idx, a) in raw_atoms.iter().enumerate() {
        if a.z == 1 && a.charge == 0 && raw_adj[idx].len() == 1 {
            let (nb, ord) = raw_adj[idx][0];
            if ord == BondOrder::Single && raw_atoms[nb].z != 1 {
                is_removed_h[idx] = true;
                extra_h[nb] = extra_h[nb].saturating_add(1);
            }
        }
    }

    let mut remap = vec![usize::MAX; raw_atoms.len()];
    let mut atoms: Vec<Atom> = Vec::with_capacity(raw_atoms.len());
    for (idx, ra) in raw_atoms.iter().enumerate() {
        if is_removed_h[idx] { continue; }
        remap[idx] = atoms.len();
        let mut bo_x2 = 0u32;
        let mut deg = 0usize;
        for &(nb, ord) in &raw_adj[idx] {
            if is_removed_h[nb] {
                bo_x2 += 2;
            } else {
                deg += 1;
                bo_x2 += match ord {
                    BondOrder::Single => 2,
                    BondOrder::Double => 4,
                    BondOrder::Triple => 6,
                    BondOrder::Aromatic => 3,
                };
            }
        }
        let impl_h = match ra.explicit_h {
            Some(eh) => eh,
            None => default_implicit_h(ra.z, ra.aromatic, bo_x2, deg),
        };
        atoms.push(Atom {
            atomic_num: ra.z,
            aromatic: ra.aromatic,
            charge: ra.charge,
            total_h: impl_h.saturating_add(extra_h[idx]),
            in_ring: false,
            degree: deg as u8,
        });
    }

    let na = atoms.len();
    let mut bonds: Vec<Bond> = Vec::with_capacity(resolved_bonds.len());
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); na];
    for &(u, v, ord) in &resolved_bonds {
        if is_removed_h[u] || is_removed_h[v] { continue; }
        let nu = remap[u];
        let nv = remap[v];
        if nu == nv { continue; }
        let bidx = bonds.len();
        bonds.push(Bond {
            u: nu,
            v: nv,
            order: ord,
            aromatic: ord == BondOrder::Aromatic,
            in_ring: false,
        });
        adj[nu].push((nv, bidx));
        adj[nv].push((nu, bidx));
    }

    // 1. Connected components (n_frags)
    let mut comp = vec![usize::MAX; na];
    let mut n_frags = 0usize;
    let mut q = Vec::with_capacity(na);
    for s in 0..na {
        if comp[s] != usize::MAX { continue; }
        comp[s] = n_frags;
        q.clear();
        q.push(s);
        let mut head = 0;
        while head < q.len() {
            let u = q[head];
            head += 1;
            for &(v, _) in &adj[u] {
                if comp[v] == usize::MAX {
                    comp[v] = n_frags;
                    q.push(v);
                }
            }
        }
        n_frags += 1;
    }

    // 2. Ring perception via Tarjan bridge-finding (exact O(V+E): non-bridge <=> ring bond)
    let mut disc = vec![0u32; na];
    let mut low = vec![0u32; na];
    let mut timer = 0u32;
    let mut is_bridge = vec![false; bonds.len()];

    fn tarjan_dfs(
        u: usize,
        parent_bond: usize,
        adj: &[Vec<(usize, usize)>],
        disc: &mut [u32],
        low: &mut [u32],
        timer: &mut u32,
        is_bridge: &mut [bool],
    ) {
        *timer += 1;
        disc[u] = *timer;
        low[u] = *timer;
        for &(v, bidx) in &adj[u] {
            if bidx == parent_bond { continue; }
            if disc[v] == 0 {
                tarjan_dfs(v, bidx, adj, disc, low, timer, is_bridge);
                low[u] = low[u].min(low[v]);
                if low[v] > disc[u] {
                    is_bridge[bidx] = true;
                }
            } else {
                low[u] = low[u].min(disc[v]);
            }
        }
    }
    for s in 0..na {
        if disc[s] == 0 {
            tarjan_dfs(s, usize::MAX, &adj, &mut disc, &mut low, &mut timer, &mut is_bridge);
        }
    }
    for (bidx, b) in bonds.iter_mut().enumerate() {
        if !is_bridge[bidx] {
            b.in_ring = true;
            atoms[b.u].in_ring = true;
            atoms[b.v].in_ring = true;
        }
    }

    // 3. Perceive Kekule aromatic 5- & 6-membered rings (Huckel 4n+2 = 6 pi electrons)
    let mut sssr_rings: Vec<Vec<usize>> = Vec::new();
    // Find chordless / shortest rings through each ring bond via BFS (small rings <= 7)
    let mut seen_rings: HashSet<Vec<usize>> = HashSet::new();
    let mut parent = vec![usize::MAX; na];
    let mut dist = vec![u32::MAX; na];
    for (bidx, b) in bonds.iter().enumerate() {
        if !b.in_ring { continue; }
        dist.fill(u32::MAX);
        parent.fill(usize::MAX);
        dist[b.u] = 0;
        q.clear();
        q.push(b.u);
        let mut head = 0;
        while head < q.len() {
            let x = q[head];
            head += 1;
            if dist[x] >= 6 { continue; }
            if x == b.v { break; }
            for &(y, eb) in &adj[x] {
                if eb == bidx || !bonds[eb].in_ring { continue; }
                if dist[y] == u32::MAX {
                    dist[y] = dist[x] + 1;
                    parent[y] = x;
                    q.push(y);
                }
            }
        }
        if dist[b.v] != u32::MAX {
            let mut ring = Vec::new();
            let mut cur = b.v;
            while cur != usize::MAX {
                ring.push(cur);
                cur = parent[cur];
            }
            if ring.len() >= 3 && ring.len() <= 7 {
                let mut key = ring.clone();
                key.sort_unstable();
                if seen_rings.insert(key) {
                    sssr_rings.push(ring);
                }
            }
        }
    }

    // Check Huckel aromaticity for 5- and 6-membered rings (including fused indole/purine/naphthalene/flavin!)
    // Precompute which atoms have a ring double bond BEFORE mutating bond orders.
    let has_ring_double: Vec<bool> = (0..na)
        .map(|a| adj[a].iter().any(|&(_, bidx)| bonds[bidx].in_ring && bonds[bidx].order == BondOrder::Double))
        .collect();
    let has_exo_double_het: Vec<bool> = (0..na)
        .map(|a| {
            adj[a].iter().any(|&(nb, bidx)| {
                !bonds[bidx].in_ring
                    && bonds[bidx].order == BondOrder::Double
                    && matches!(atoms[nb].atomic_num, 7 | 8 | 16)
            })
        })
        .collect();

    let mut ring_is_arom = vec![false; sssr_rings.len()];
    for (ri, ring) in sssr_rings.iter().enumerate() {
        let rlen = ring.len();
        if rlen != 5 && rlen != 6 { continue; }
        let mut already_arom = true;
        for &a in ring {
            if !atoms[a].aromatic { already_arom = false; break; }
        }
        if already_arom {
            ring_is_arom[ri] = true;
            continue;
        }
        let mut pi_e = 0u32;
        let mut ok = true;
        for &a in ring {
            let z = atoms[a].atomic_num;
            let q = atoms[a].charge;
            let r_dbl = has_ring_double[a];
            let exo_het = has_exo_double_het[a];
            let contrib = match z {
                6 => {
                    if r_dbl { 1 }
                    else if exo_het { 0 }
                    else if q == -1 { 2 }
                    else if q == 1 { 0 }
                    else { ok = false; 0 }
                }
                7 => {
                    if r_dbl {
                        if q == 0 || q == 1 { 1 } else { ok = false; 0 }
                    } else if q == 0 {
                        // sp3-like pyrrole/indole/purine N with lone pair (only when degree + total_h <= 3)
                        if atoms[a].degree + atoms[a].total_h <= 3 { 2 } else { ok = false; 0 }
                    } else if q == -1 {
                        2
                    } else {
                        ok = false; 0
                    }
                }
                8 | 16 | 34 => {
                    if r_dbl && q == 1 { 1 }
                    else if !r_dbl && q == 0 { 2 }
                    else { ok = false; 0 }
                }
                15 | 33 => {
                    if r_dbl { 1 } else if q == 0 { 2 } else { ok = false; 0 }
                }
                5 => 0,
                _ => { ok = false; 0 }
            };
            if !ok { break; }
            pi_e += contrib;
        }
        if ok && (pi_e == 6 || pi_e == 2) {
            ring_is_arom[ri] = true;
        }
    }
    for (ri, ring) in sssr_rings.iter().enumerate() {
        if !ring_is_arom[ri] { continue; }
        let rlen = ring.len();
        for &a in ring {
            atoms[a].aromatic = true;
        }
        for k in 0..rlen {
            let u = ring[k];
            let v = ring[(k + 1) % rlen];
            for &(nb, bidx) in &adj[u] {
                if nb == v {
                    bonds[bidx].aromatic = true;
                    bonds[bidx].order = BondOrder::Aromatic;
                }
            }
        }
    }

    // Count aromatic rings (for Key 125)
    let mut n_arom_rings = 0usize;
    for ring in &sssr_rings {
        let rlen = ring.len();
        let mut is_arom = true;
        for k in 0..rlen {
            let u = ring[k];
            let v = ring[(k + 1) % rlen];
            let mut found_arom = false;
            for &(nb, bidx) in &adj[u] {
                if nb == v && bonds[bidx].aromatic {
                    found_arom = true;
                    break;
                }
            }
            if !found_arom {
                is_arom = false;
                break;
            }
        }
        if is_arom {
            n_arom_rings += 1;
        }
    }

    Some(Mol { atoms, bonds, adj, n_frags, n_arom_rings })
}

/* -------------------------------------------------------------------------- */
/* Compact SMARTS Subgraph Matcher for all 163 SMARTS MACCS keys              */
/* -------------------------------------------------------------------------- */

#[derive(Clone, Copy)]
enum APred {
    Any,
    Z(u8),
    Q,          // [!#6;!#1]
    QH,         // [!#6;!#1;!H0]
    #[allow(clippy::upper_case_acronyms)]
    QHR,        // [!#6;!#1;!H0;R]
    QR,         // [!#6;R] (also covers [!C;!c;R] since H is folded)
    Ring,       // [R]
    Arom,       // a
    CH2,        // [#6;H2] (note: SMARTS [CH2] means aliphatic C with 2 H)
    CH2R,       // [CH2;R]
    CH3,        // [CH3]
    CH23,       // [C;H2,H3]
    CH34,       // [C;H3,H4]
    NH2,        // [NH2]
    OH,         // [O;!H0]
    NH,         // [#7;!H0]
    SR,         // [#16;R]
    OR,         // [#8;R]
    NR,         // [#7;R]
    Hal,        // [F,Cl,Br,I]
    Charged,    // [!+0]
    ZSet(&'static [u8]),
    OtherElem,  // [!#1;!#6;!#7;!#8;!#9;!#14;!#15;!#16;!#17;!#35;!#53]
}

#[derive(Clone, Copy)]
enum BPred {
    Any,         // ~
    Single,      // -
    Double,      // =
    Triple,      // #
    Arom,        // :
    NotArom,     // !:
    Ring,        // @
    NotRing,     // !@
    DoubleRing,  // =;@
    SingleOrArom, // default SMARTS bond when omitted (e.g. [C;H2,H3][!#6;!#1])
}

#[inline]
fn atom_matches(a: &Atom, p: APred) -> bool {
    match p {
        APred::Any => true,
        APred::Z(z) => a.atomic_num == z,
        APred::Q => a.atomic_num != 6 && a.atomic_num != 1,
        APred::QH => a.atomic_num != 6 && a.atomic_num != 1 && a.total_h > 0,
        APred::QHR => a.atomic_num != 6 && a.atomic_num != 1 && a.total_h > 0 && a.in_ring,
        APred::QR => a.atomic_num != 6 && a.in_ring,
        APred::Ring => a.in_ring,
        APred::Arom => a.aromatic,
        APred::CH2 => a.atomic_num == 6 && !a.aromatic && a.total_h == 2,
        APred::CH2R => a.atomic_num == 6 && !a.aromatic && a.total_h == 2 && a.in_ring,
        APred::CH3 => a.atomic_num == 6 && !a.aromatic && a.total_h == 3,
        APred::CH23 => a.atomic_num == 6 && !a.aromatic && (a.total_h == 2 || a.total_h == 3),
        APred::CH34 => a.atomic_num == 6 && !a.aromatic && (a.total_h == 3 || a.total_h == 4),
        APred::NH2 => a.atomic_num == 7 && !a.aromatic && a.total_h == 2,
        APred::OH => a.atomic_num == 8 && !a.aromatic && a.total_h > 0,
        APred::NH => a.atomic_num == 7 && a.total_h > 0,
        APred::SR => a.atomic_num == 16 && a.in_ring,
        APred::OR => a.atomic_num == 8 && a.in_ring,
        APred::NR => a.atomic_num == 7 && a.in_ring,
        APred::Hal => matches!(a.atomic_num, 9 | 17 | 35 | 53),
        APred::Charged => a.charge != 0,
        APred::ZSet(s) => s.contains(&a.atomic_num),
        APred::OtherElem => !matches!(a.atomic_num, 1 | 6 | 7 | 8 | 9 | 14 | 15 | 16 | 17 | 35 | 53),
    }
}

#[inline]
fn bond_matches(b: &Bond, p: BPred) -> bool {
    match p {
        BPred::Any => true,
        BPred::Single => b.order == BondOrder::Single && !b.aromatic,
        BPred::Double => b.order == BondOrder::Double && !b.aromatic,
        BPred::Triple => b.order == BondOrder::Triple,
        BPred::Arom => b.aromatic,
        BPred::NotArom => !b.aromatic,
        BPred::Ring => b.in_ring,
        BPred::NotRing => !b.in_ring,
        BPred::DoubleRing => b.order == BondOrder::Double && !b.aromatic && b.in_ring,
        BPred::SingleOrArom => b.order == BondOrder::Single || b.aromatic,
    }
}

struct Query<'a> {
    atoms: &'a [APred],
    edges: &'a [(usize, usize, BPred)],
}

/// Count unique atom-set matches (RDKit uniquify=True) up to `limit` (pass 1 for HasSubstructMatch).
fn count_matches(mol: &Mol, q: &Query<'_>, limit: usize) -> usize {
    let qn = q.atoms.len();
    let mn = mol.atoms.len();
    if qn == 0 || mn < qn {
        return 0;
    }
    if qn == 1 && q.edges.is_empty() {
        let mut cnt = 0;
        for a in &mol.atoms {
            if atom_matches(a, q.atoms[0]) {
                cnt += 1;
                if cnt >= limit { return cnt; }
            }
        }
        return cnt;
    }

    // Precompute backward edges for each query vertex `v` (edges to vertices `< v`)
    let mut back_edges: [Vec<(usize, BPred)>; 16] = Default::default();
    for &(u, v, bp) in q.edges {
        if u < v {
            back_edges[v].push((u, bp));
        } else {
            back_edges[u].push((v, bp));
        }
    }

    let mut mapping = [usize::MAX; 16];
    let mut used = vec![false; mn];
    let mut unique_sets: Vec<Vec<usize>> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn bt(
        depth: usize,
        qn: usize,
        mol: &Mol,
        q: &Query,
        back_edges: &[Vec<(usize, BPred)>; 16],
        mapping: &mut [usize; 16],
        used: &mut [bool],
        unique_sets: &mut Vec<Vec<usize>>,
        limit: usize,
    ) {
        if unique_sets.len() >= limit {
            return;
        }
        if depth == qn {
            let mut s: Vec<usize> = mapping[..qn].to_vec();
            s.sort_unstable();
            if !unique_sets.contains(&s) {
                unique_sets.push(s);
            }
            return;
        }
        let pred = q.atoms[depth];
        let be = &back_edges[depth];
        if be.is_empty() {
            for cand in 0..mol.atoms.len() {
                if used[cand] || !atom_matches(&mol.atoms[cand], pred) {
                    continue;
                }
                used[cand] = true;
                mapping[depth] = cand;
                bt(depth + 1, qn, mol, q, back_edges, mapping, used, unique_sets, limit);
                used[cand] = false;
                if unique_sets.len() >= limit { return; }
            }
        } else {
            // Pick first backward neighbor to iterate only its adjacency list
            let (prev_q, first_bp) = be[0];
            let prev_m = mapping[prev_q];
            for &(cand, bidx) in &mol.adj[prev_m] {
                if used[cand] || !atom_matches(&mol.atoms[cand], pred) || !bond_matches(&mol.bonds[bidx], first_bp) {
                    continue;
                }
                let mut ok = true;
                for &(other_q, other_bp) in &be[1..] {
                    let other_m = mapping[other_q];
                    let mut edge_ok = false;
                    for &(nb, eb) in &mol.adj[cand] {
                        if nb == other_m && bond_matches(&mol.bonds[eb], other_bp) {
                            edge_ok = true;
                            break;
                        }
                    }
                    if !edge_ok {
                        ok = false;
                        break;
                    }
                }
                if !ok { continue; }
                used[cand] = true;
                mapping[depth] = cand;
                bt(depth + 1, qn, mol, q, back_edges, mapping, used, unique_sets, limit);
                used[cand] = false;
                if unique_sets.len() >= limit { return; }
            }
        }
    }

    bt(0, qn, mol, q, &back_edges, &mut mapping, &mut used, &mut unique_sets, limit);
    unique_sets.len()
}

/// Check if molecule has a simple ring of exact length `rlen` (3..=14) with optional ring-bond & atom predicates.
fn has_ring_of_size(mol: &Mol, rlen: usize, need_hetero: bool, min_rings: usize, ring_bonds_only: bool) -> bool {
    let na = mol.atoms.len();
    if na < rlen { return false; }
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut path = Vec::with_capacity(rlen);
    let mut in_path = vec![false; na];

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        start: usize,
        cur: usize,
        target_len: usize,
        need_hetero: bool,
        ring_bonds_only: bool,
        min_rings: usize,
        mol: &Mol,
        path: &mut Vec<usize>,
        in_path: &mut [bool],
        found: &mut Vec<Vec<usize>>,
    ) {
        if found.len() >= min_rings { return; }
        if path.len() == target_len {
            for &(nb, bidx) in &mol.adj[cur] {
                if nb == start && (!ring_bonds_only || mol.bonds[bidx].in_ring) {
                    if !need_hetero || path.iter().any(|&a| mol.atoms[a].atomic_num != 6 && mol.atoms[a].atomic_num != 1) {
                        let mut key = path.clone();
                        key.sort_unstable();
                        if !found.contains(&key) {
                            found.push(key);
                        }
                    }
                    return;
                }
            }
            return;
        }
        for &(nb, bidx) in &mol.adj[cur] {
            if nb <= start || in_path[nb] { continue; }
            if !mol.bonds[bidx].in_ring { continue; }
            in_path[nb] = true;
            path.push(nb);
            dfs(start, nb, target_len, need_hetero, ring_bonds_only, min_rings, mol, path, in_path, found);
            path.pop();
            in_path[nb] = false;
            if found.len() >= min_rings { return; }
        }
    }

    for s in 0..na {
        if !mol.atoms[s].in_ring { continue; }
        in_path[s] = true;
        path.push(s);
        dfs(s, s, rlen, need_hetero, ring_bonds_only, min_rings, mol, &mut path, &mut in_path, &mut found);
        path.pop();
        in_path[s] = false;
        if found.len() >= min_rings { return true; }
    }
    false
}

/// Count distinct root atoms (atom 0) matching any of a list of recursive SMARTS patterns.
fn count_recursive_roots(mol: &Mol, queries: &[Query<'_>], limit: usize) -> usize {
    let mn = mol.atoms.len();
    let mut matched_roots = vec![false; mn];
    let mut total = 0usize;
    for q in queries {
        let qn = q.atoms.len();
        if mn < qn { continue; }
        let mut back_edges: [Vec<(usize, BPred)>; 16] = Default::default();
        for &(u, v, bp) in q.edges {
            if u < v { back_edges[v].push((u, bp)); } else { back_edges[u].push((v, bp)); }
        }
        let mut mapping = [usize::MAX; 16];
        let mut used = vec![false; mn];

        fn bt_root(
            depth: usize, qn: usize, mol: &Mol, q: &Query,
            be: &[Vec<(usize, BPred)>; 16], mapping: &mut [usize; 16], used: &mut [bool],
        ) -> bool {
            if depth == qn { return true; }
            let pred = q.atoms[depth];
            let (prev_q, first_bp) = be[depth][0];
            let prev_m = mapping[prev_q];
            for &(cand, bidx) in &mol.adj[prev_m] {
                if used[cand] || !atom_matches(&mol.atoms[cand], pred) || !bond_matches(&mol.bonds[bidx], first_bp) {
                    continue;
                }
                let mut ok = true;
                for &(oq, obp) in &be[depth][1..] {
                    let om = mapping[oq];
                    if !mol.adj[cand].iter().any(|&(nb, eb)| nb == om && bond_matches(&mol.bonds[eb], obp)) {
                        ok = false; break;
                    }
                }
                if !ok { continue; }
                used[cand] = true;
                mapping[depth] = cand;
                if bt_root(depth + 1, qn, mol, q, be, mapping, used) {
                    used[cand] = false;
                    return true;
                }
                used[cand] = false;
            }
            false
        }

        for root in 0..mn {
            if matched_roots[root] || !atom_matches(&mol.atoms[root], q.atoms[0]) { continue; }
            used[root] = true;
            mapping[0] = root;
            if bt_root(1, qn, mol, q, &back_edges, &mut mapping, &mut used) {
                matched_roots[root] = true;
                total += 1;
                if total >= limit { return total; }
            }
            used[root] = false;
        }
    }
    total
}

/// Compute the 167-bit RDKit-compatible MACCS fingerprint as `[f32; 167]` (0.0 or 1.0).
pub fn compute_maccs_167(smiles: &str) -> [f32; 167] {
    let mut bits = [0.0f32; 167];
    let Some(mol) = parse_smiles(smiles) else {
        return bits;
    };

    use APred::*;
    use BPred::*;

    let has = |atoms: &[APred], edges: &[(usize, usize, BPred)]| -> bool {
        count_matches(&mol, &Query { atoms, edges }, 1) > 0
    };
    let gt = |atoms: &[APred], edges: &[(usize, usize, BPred)], thresh: usize| -> bool {
        count_matches(&mol, &Query { atoms, edges }, thresh + 1) > thresh
    };
    let mut set = |k: usize, val: bool| {
        if val { bits[k] = 1.0; }
    };

    // Static element sets
    static G3: &[u8] = &[32, 33, 34, 50, 51, 52, 82, 83, 84];
    static G4: &[u8] = &[89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103];
    static G5: &[u8] = &[21, 22, 39, 40, 72];
    static G6: &[u8] = &[57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71];
    static G7: &[u8] = &[23, 24, 25, 41, 42, 43, 73, 74, 75];
    static G9: &[u8] = &[26, 27, 28, 44, 45, 46, 76, 77, 78];
    static G10: &[u8] = &[4, 12, 20, 38, 56, 88];
    static G12: &[u8] = &[29, 30, 47, 48, 79, 80];
    static G18: &[u8] = &[5, 13, 31, 49, 81];
    static G35: &[u8] = &[3, 11, 19, 37, 55, 87];

    // Key 1: ISOTOPE (always 0 in RDKit)
    set(2, has(&[Z(104)], &[]));
    set(3, has(&[ZSet(G3)], &[]));
    set(4, has(&[ZSet(G4)], &[]));
    set(5, has(&[ZSet(G5)], &[]));
    set(6, has(&[ZSet(G6)], &[]));
    set(7, has(&[ZSet(G7)], &[]));
    set(8, has_ring_of_size(&mol, 4, true, 1, false));
    set(9, has(&[ZSet(G9)], &[]));
    set(10, has(&[ZSet(G10)], &[]));
    set(11, has_ring_of_size(&mol, 4, false, 1, false));
    set(12, has(&[ZSet(G12)], &[]));
    set(13, has(&[Z(7), Z(8), Z(6), Z(6)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(14, has(&[Z(16), Z(16)], &[(0, 1, Single)]));
    set(15, has(&[Z(6), Z(8), Z(8), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(16, has_ring_of_size(&mol, 3, true, 1, false));
    set(17, has(&[Z(6), Z(6)], &[(0, 1, Triple)]));
    set(18, has(&[ZSet(G18)], &[]));
    set(19, has_ring_of_size(&mol, 7, false, 1, false));
    set(20, has(&[Z(14)], &[]));
    set(21, has(&[Z(6), Z(6), Q, Q], &[(0, 1, Double), (1, 2, BPred::Any), (1, 3, BPred::Any)]));
    set(22, has_ring_of_size(&mol, 3, false, 1, false));
    set(23, has(&[Z(6), Z(7), Z(8), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(24, has(&[Z(7), Z(8)], &[(0, 1, Single)]));
    set(25, has(&[Z(6), Z(7), Z(7), Z(7)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(26, has(&[Z(6), Z(6), APred::Any, APred::Any], &[(0, 1, DoubleRing), (1, 2, BPred::Ring), (1, 3, BPred::Ring)]));
    set(27, has(&[Z(53)], &[]));
    set(28, has(&[CH2, Q, Q], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(29, has(&[Z(15)], &[]));
    set(30, has(&[Q, Z(6), Z(6), Z(6), APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any), (0, 4, BPred::Any)]));
    set(31, has(&[Q, Hal], &[(0, 1, BPred::Any)]));
    set(32, has(&[Z(16), Z(6), Z(7)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(33, has(&[Z(7), Z(16)], &[(0, 1, BPred::Any)]));
    set(34, has(&[CH2, APred::Any], &[(0, 1, Double)]));
    set(35, has(&[ZSet(G35)], &[]));
    set(36, has(&[SR], &[]));
    set(37, has(&[Z(6), Z(7), Z(8), Z(7)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(38, has(&[Z(6), Z(7), Z(6), Z(7)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(39, has(&[Z(16), Z(8), Z(8), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(40, has(&[Z(16), Z(8)], &[(0, 1, Single)]));
    set(41, has(&[Z(6), Z(7)], &[(0, 1, Triple)]));
    set(42, has(&[Z(9)], &[]));
    set(43, has(&[QH, APred::Any, QH], &[(0, 1, BPred::Any), (1, 2, BPred::Any)]));
    set(44, has(&[OtherElem], &[]));
    set(45, has(&[Z(6), Z(6), Z(7)], &[(0, 1, Double), (1, 2, BPred::Any)]));
    set(46, has(&[Z(35)], &[]));
    set(47, has(&[Z(16), APred::Any, Z(7)], &[(0, 1, BPred::Any), (1, 2, BPred::Any)]));
    set(48, has(&[Q, Z(8), Z(8), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(49, has(&[Charged], &[]));
    set(50, has(&[Z(6), Z(6), Z(6), Z(6)], &[(0, 1, Double), (1, 2, BPred::Any), (1, 3, BPred::Any)]));
    set(51, has(&[Z(16), Z(6), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(52, has(&[Z(7), Z(7)], &[(0, 1, BPred::Any)]));
    set(53, has(&[QH, APred::Any, APred::Any, APred::Any, QH], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any)]));
    set(54, has(&[QH, APred::Any, APred::Any, QH], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(55, has(&[Z(16), Z(8), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(56, has(&[Z(7), Z(8), Z(8), Z(6)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(57, has(&[OR], &[]));
    set(58, has(&[Z(16), Q, Q], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(59, has(&[Z(16), APred::Any, APred::Any], &[(0, 1, NotArom), (1, 2, BPred::Arom)]));
    set(60, has(&[Z(16), Z(8)], &[(0, 1, Double)]));
    set(61, has(&[Z(16), APred::Any, APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(62, has(&[APred::Any, APred::Any, APred::Any, APred::Any], &[(0, 1, BPred::Ring), (1, 2, NotRing), (2, 3, BPred::Ring)]));
    set(63, has(&[Z(7), Z(8)], &[(0, 1, Double)]));
    set(64, has(&[Z(16), APred::Any, APred::Any], &[(0, 1, NotRing), (1, 2, BPred::Ring)]));
    // Key 65: c:n
    {
        let mut ok = false;
        for b in &mol.bonds {
            if b.aromatic {
                let (au, av) = (&mol.atoms[b.u], &mol.atoms[b.v]);
                if (au.atomic_num == 6 && au.aromatic && av.atomic_num == 7 && av.aromatic)
                    || (av.atomic_num == 6 && av.aromatic && au.atomic_num == 7 && au.aromatic)
                {
                    ok = true; break;
                }
            }
        }
        set(65, ok);
    }
    set(66, has(&[Z(6), Z(6), Z(6), Z(6), APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any), (0, 4, BPred::Any)]));
    set(67, has(&[Q, Z(16)], &[(0, 1, BPred::Any)]));
    set(68, has(&[QH, QH], &[(0, 1, BPred::Any)]));
    set(69, has(&[Q, QH], &[(0, 1, BPred::Any)]));
    set(70, has(&[Z(7), Q, Q], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(71, has(&[Z(7), Z(8)], &[(0, 1, BPred::Any)]));
    set(72, has(&[Z(8), APred::Any, APred::Any, Z(8)], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(73, has(&[Z(16), APred::Any], &[(0, 1, Double)]));
    set(74, has(&[CH3, APred::Any, CH3], &[(0, 1, BPred::Any), (1, 2, BPred::Any)]));
    set(75, has(&[Z(7), APred::Any, APred::Any], &[(0, 1, NotRing), (0, 2, BPred::Ring)]));
    set(76, has(&[Z(6), Z(6), APred::Any, APred::Any], &[(0, 1, Double), (1, 2, BPred::Any), (1, 3, BPred::Any)]));
    set(77, has(&[Z(7), APred::Any, Z(7)], &[(0, 1, BPred::Any), (1, 2, BPred::Any)]));
    set(78, has(&[Z(6), Z(7)], &[(0, 1, Double)]));
    set(79, has(&[Z(7), APred::Any, APred::Any, Z(7)], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(80, has(&[Z(7), APred::Any, APred::Any, APred::Any, Z(7)], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any)]));
    set(81, has(&[APred::Any, Z(16), APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(82, has(&[CH2, APred::Any, QH], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(83, has_ring_of_size(&mol, 5, true, 1, false));
    set(84, has(&[NH2], &[]));
    set(85, has(&[Z(7), Z(6), Z(6), Z(6)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(86, has(&[Q, CH23, CH23], &[(0, 1, SingleOrArom), (0, 2, SingleOrArom)]));
    set(87, has(&[Hal, APred::Any, APred::Any], &[(0, 1, NotRing), (1, 2, BPred::Ring)]));
    set(88, has(&[Z(16)], &[]));
    set(89, has(&[Z(8), APred::Any, APred::Any, APred::Any, Z(8)], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any)]));

    // Key 90: [$([!#6;!#1;!H0]~*~*~[CH2]~*),$([!#6;!#1;!H0;R]1@[R]@[R]@[CH2;R]1),$([!#6;!#1;!H0]~[R]1@[R]@[CH2;R]1)]
    set(90,
        has(&[QH, APred::Any, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any)])
        || has(&[QHR, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Ring), (1, 2, BPred::Ring), (2, 3, BPred::Ring), (3, 0, BPred::Ring)])
        || has(&[QH, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Any), (1, 2, BPred::Ring), (2, 3, BPred::Ring), (3, 1, BPred::Ring)])
    );
    // Key 91
    set(91,
        has(&[QH, APred::Any, APred::Any, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any), (4, 5, BPred::Any)])
        || has(&[QHR, APred::Ring, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Ring), (1, 2, BPred::Ring), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 0, BPred::Ring)])
        || has(&[QH, APred::Ring, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Any), (1, 2, BPred::Ring), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 1, BPred::Ring)])
        || has(&[QH, APred::Any, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 2, BPred::Ring)])
    );
    set(92, has(&[Z(6), Z(8), Z(7), Z(6)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(93, has(&[Q, CH3], &[(0, 1, BPred::Any)]));
    set(94, has(&[Q, Z(7)], &[(0, 1, BPred::Any)]));
    set(95, has(&[Z(7), APred::Any, APred::Any, Z(8)], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(96, has_ring_of_size(&mol, 5, false, 1, false));
    set(97, has(&[Z(7), APred::Any, APred::Any, APred::Any, Z(8)], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any)]));
    set(98, has_ring_of_size(&mol, 6, true, 1, false));
    set(99, has(&[Z(6), Z(6)], &[(0, 1, Double)]));
    set(100, has(&[CH2, APred::Any, Z(7)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    // Key 101: ring of size 8..=14
    {
        let mut has_big = false;
        for rsz in 8..=14 {
            if has_ring_of_size(&mol, rsz, false, 1, true) {
                has_big = true;
                break;
            }
        }
        set(101, has_big);
    }
    set(102, has(&[Q, Z(8)], &[(0, 1, BPred::Any)]));
    set(103, has(&[Z(17)], &[]));
    set(104, has(&[QH, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(105, has(&[APred::Any, APred::Any, APred::Any, APred::Any], &[(0, 1, BPred::Ring), (0, 2, BPred::Ring), (0, 3, BPred::Ring)]));
    set(106, has(&[APred::Any, Q, Q, Q], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(107, has(&[APred::Any, Hal, APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(108, has(&[CH3, APred::Any, APred::Any, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any), (4, 5, BPred::Any)]));
    set(109, has(&[CH2, APred::Any, Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(110, has(&[Z(6), Z(7), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(111, has(&[Z(7), APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(112, has(&[APred::Any, APred::Any, APred::Any, APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any), (0, 4, BPred::Any)]));
    set(113, has(&[Z(8), APred::Any, APred::Any], &[(0, 1, NotArom), (1, 2, BPred::Arom)]));
    set(114, has(&[CH2, CH3, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(115, has(&[CH3, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(116,
        has(&[CH3, APred::Any, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any)])
        || has(&[CH3, APred::Any, APred::Any, CH2], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 1, BPred::Any)])
    );
    set(117, has(&[Z(7), APred::Any, Z(8)], &[(0, 1, BPred::Any), (1, 2, BPred::Any)]));
    // Key 118: [$(*~[CH2]~[CH2]~*),$(*1~[CH2]~[CH2]1)] count > 1
    {
        static Q118_A: [APred; 4] = [APred::Any, CH2, CH2, APred::Any];
        static E118_A: [(usize, usize, BPred); 3] = [(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)];
        static Q118_B: [APred; 3] = [APred::Any, CH2, CH2];
        static E118_B: [(usize, usize, BPred); 3] = [(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 0, BPred::Any)];
        let qs = [Query { atoms: &Q118_A, edges: &E118_A }, Query { atoms: &Q118_B, edges: &E118_B }];
        set(118, count_recursive_roots(&mol, &qs, 2) > 1);
    }
    set(119, has(&[Z(7), APred::Any], &[(0, 1, Double)]));
    set(120, gt(&[QR], &[], 1));
    set(121, has(&[NR], &[]));
    set(122, has(&[Z(7), APred::Any, APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(123, has(&[Z(6), Z(8), Z(8)], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(124, has(&[Q, Q], &[(0, 1, BPred::Any)]));
    set(125, mol.n_arom_rings > 1);
    set(126, has(&[Z(8), APred::Any, APred::Any], &[(0, 1, NotRing), (0, 2, NotRing)]));
    set(127, gt(&[Z(8), APred::Any, APred::Any], &[(0, 1, NotRing), (1, 2, BPred::Ring)], 1));
    // Key 128
    set(128,
        has(&[APred::Any, CH2, APred::Any, APred::Any, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any), (4, 5, BPred::Any), (5, 6, BPred::Any)])
        || has(&[APred::Ring, CH2R, APred::Ring, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Ring), (1, 2, BPred::Ring), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 5, BPred::Ring), (5, 0, BPred::Ring)])
        || has(&[APred::Any, CH2, APred::Ring, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 5, BPred::Ring), (5, 2, BPred::Ring)])
        || has(&[APred::Any, CH2, APred::Any, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Ring), (4, 5, BPred::Ring), (5, 3, BPred::Ring)])
    );
    // Key 129
    set(129,
        has(&[APred::Any, CH2, APred::Any, APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any), (3, 4, BPred::Any), (4, 5, BPred::Any)])
        || has(&[APred::Ring, CH2, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Ring), (1, 2, BPred::Ring), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 0, BPred::Ring)])
        || has(&[APred::Any, CH2, APred::Ring, APred::Ring, CH2R], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Ring), (3, 4, BPred::Ring), (4, 2, BPred::Ring)])
    );
    set(130, gt(&[Q, Q], &[(0, 1, BPred::Any)], 1));
    set(131, gt(&[QH], &[], 1));
    set(132, has(&[Z(8), APred::Any, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)]));
    set(133, has(&[Z(7), APred::Any, APred::Any], &[(0, 1, NotRing), (1, 2, BPred::Ring)]));
    set(134, has(&[Hal], &[]));
    set(135, has(&[Z(7), APred::Any, APred::Any], &[(0, 1, NotArom), (1, 2, BPred::Arom)]));
    set(136, gt(&[Z(8), APred::Any], &[(0, 1, Double)], 1));
    set(137, has(&[QR], &[]));
    set(138, gt(&[CH2, Q, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any)], 1));
    set(139, has(&[OH], &[]));
    set(140, gt(&[Z(8)], &[], 3));
    set(141, gt(&[CH3], &[], 2));
    set(142, gt(&[Z(7)], &[], 1));
    set(143, has(&[Z(8), APred::Any, APred::Any], &[(0, 1, NotRing), (1, 2, BPred::Ring)]));
    set(144, has(&[APred::Any, APred::Any, APred::Any, APred::Any], &[(0, 1, NotArom), (1, 2, BPred::Arom), (2, 3, NotArom)]));
    set(145, has_ring_of_size(&mol, 6, false, 2, false));
    set(146, gt(&[Z(8)], &[], 2));
    set(147,
        has(&[APred::Any, CH2, CH2, APred::Any], &[(0, 1, BPred::Any), (1, 2, BPred::Any), (2, 3, BPred::Any)])
        || has(&[APred::Ring, CH2R, CH2R], &[(0, 1, BPred::Ring), (1, 2, BPred::Ring), (2, 0, BPred::Ring)])
    );
    set(148, has(&[Q, APred::Any, APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(149, gt(&[CH34], &[], 1));
    set(150, has(&[APred::Any, APred::Any, APred::Any, APred::Any], &[(0, 1, NotRing), (1, 2, BPred::Ring), (2, 3, NotRing)]));
    set(151, has(&[NH], &[]));
    set(152, has(&[Z(6), Z(8), Z(6), Z(6)], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(153, has(&[CH2, Q, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any)]));
    set(154, has(&[Z(6), Z(8)], &[(0, 1, Double)]));
    set(155, has(&[CH2, APred::Any, APred::Any], &[(0, 1, NotRing), (0, 2, NotRing)]));
    set(156, has(&[APred::Any, Z(7), APred::Any, APred::Any], &[(0, 1, BPred::Any), (0, 2, BPred::Any), (0, 3, BPred::Any)]));
    set(157, has(&[Z(6), Z(8)], &[(0, 1, Single)]));
    set(158, has(&[Z(6), Z(7)], &[(0, 1, Single)]));
    set(159, gt(&[Z(8)], &[], 1));
    set(160, has(&[CH34], &[]));
    set(161, has(&[Z(7)], &[]));
    set(162, has(&[APred::Arom], &[]));
    set(163, has_ring_of_size(&mol, 6, false, 1, false));
    set(164, has(&[Z(8)], &[]));
    set(165, has(&[APred::Ring], &[]));
    set(166, mol.n_frags > 1);

    bits
}

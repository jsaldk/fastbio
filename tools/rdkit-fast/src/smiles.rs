use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct Atom {
    pub elem: u8,
    pub aromatic: bool,
    pub formal_charge: i8,
    pub explicit_h: Option<u8>,
    pub implicit_h: u8,
    pub isotope: u16,
    pub ring_member: bool,
}

#[derive(Clone, Debug)]
pub struct Bond {
    pub a: usize,
    pub b: usize,
}

#[derive(Clone, Debug)]
pub struct Mol {
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    pub adj: Vec<Vec<(usize, u8)>>,
}

fn organic_default_valence(elem: u8, aromatic: bool) -> &'static [u8] {
    match (elem, aromatic) {
        (5, false) => &[3],
        (6, false) => &[4],
        (6, true) => &[4],
        (7, false) => &[3, 5],
        (7, true) => &[3],
        (8, false) => &[2],
        (8, true) => &[2],
        (15, false) => &[3, 5],
        (15, true) => &[3],
        (16, false) => &[2, 4, 6],
        (16, true) => &[2],
        (9, _) | (17, _) | (35, _) | (53, _) => &[1],
        _ => &[],
    }
}

fn element_symbol_to_z(sym: &str) -> Option<u8> {
    let z = match sym {
        "H" => 1,
        "B" => 5,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "Si" => 14,
        "P" => 15,
        "S" => 16,
        "Cl" => 17,
        "Se" => 34,
        "Br" => 35,
        "I" => 53,
        "Na" => 11,
        "K" => 19,
        "Mg" => 12,
        "Ca" => 20,
        "Fe" => 26,
        "Zn" => 30,
        "Cu" => 29,
        "Mn" => 25,
        "Co" => 27,
        "Ni" => 28,
        "As" => 33,
        "Li" => 3,
        "Al" => 13,
        "Sn" => 50,
        "Ag" => 47,
        "Au" => 79,
        "Hg" => 80,
        "Pb" => 82,
        _ => return None,
    };
    Some(z)
}

fn is_aromatic_element(z: u8) -> bool {
    matches!(z, 5 | 6 | 7 | 8 | 15 | 16 | 34)
}

fn parse_bracket_atom(bytes: &[u8], pos: &mut usize) -> Result<Atom, String> {
    *pos += 1;
    let start = *pos;
    let mut isotope: u16 = 0;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        isotope = isotope
            .saturating_mul(10)
            .saturating_add((bytes[*pos] - b'0') as u16);
        *pos += 1;
    }

    if *pos >= bytes.len() {
        return Err("unclosed bracket atom".to_string());
    }

    let c = bytes[*pos];
    let (elem, aromatic) = if c.is_ascii_lowercase() {
        let mut sym = [0u8; 2];
        let len = if *pos + 1 < bytes.len() && bytes[*pos + 1].is_ascii_lowercase() {
            let two = [c.to_ascii_uppercase(), bytes[*pos + 1]];
            if let Ok(s) = std::str::from_utf8(&two) {
                if element_symbol_to_z(s).is_some() {
                    sym = two;
                    2
                } else {
                    sym[0] = c.to_ascii_uppercase();
                    1
                }
            } else {
                sym[0] = c.to_ascii_uppercase();
                1
            }
        } else {
            sym[0] = c.to_ascii_uppercase();
            1
        };
        *pos += len;
        let s = std::str::from_utf8(&sym[..len]).map_err(|_| "invalid element".to_string())?;
        let z = element_symbol_to_z(s)
            .ok_or_else(|| format!("unknown aromatic element '{s}' at byte {start}"))?;
        if !is_aromatic_element(z) {
            return Err(format!("element '{s}' cannot be aromatic"));
        }
        (z, true)
    } else if c.is_ascii_uppercase() {
        let mut sym = [c, 0u8];
        let mut len = 1;
        if *pos + 1 < bytes.len() && bytes[*pos + 1].is_ascii_lowercase() {
            let two = [c, bytes[*pos + 1]];
            if let Ok(s) = std::str::from_utf8(&two) {
                if element_symbol_to_z(s).is_some() {
                    sym = two;
                    len = 2;
                }
            }
        }
        *pos += len;
        let s = std::str::from_utf8(&sym[..len]).map_err(|_| "invalid element".to_string())?;
        let z = element_symbol_to_z(s)
            .ok_or_else(|| format!("unknown element '{s}' at byte {start}"))?;
        (z, false)
    } else {
        return Err(format!(
            "invalid bracket atom start '{}' at byte {}",
            c as char, *pos
        ));
    };

    let mut explicit_h: u8 = 0;
    let mut formal_charge: i8 = 0;

    while *pos < bytes.len() && bytes[*pos] != b']' {
        match bytes[*pos] {
            b'@' => {
                *pos += 1;
                if *pos < bytes.len() && bytes[*pos] == b'@' {
                    *pos += 1;
                }
            }
            b'H' => {
                *pos += 1;
                if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                    explicit_h = bytes[*pos] - b'0';
                    *pos += 1;
                } else {
                    explicit_h = 1;
                }
            }
            b'+' => {
                *pos += 1;
                if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                    formal_charge = (bytes[*pos] - b'0') as i8;
                    *pos += 1;
                } else {
                    let mut count: i8 = 1;
                    while *pos < bytes.len() && bytes[*pos] == b'+' {
                        count = count.saturating_add(1);
                        *pos += 1;
                    }
                    formal_charge = count;
                }
            }
            b'-' => {
                *pos += 1;
                if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                    formal_charge = -((bytes[*pos] - b'0') as i8);
                    *pos += 1;
                } else {
                    let mut count: i8 = -1;
                    while *pos < bytes.len() && bytes[*pos] == b'-' {
                        count = count.saturating_sub(1);
                        *pos += 1;
                    }
                    formal_charge = count;
                }
            }
            b':' => {
                *pos += 1;
                while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                    *pos += 1;
                }
            }
            other => {
                return Err(format!(
                    "unexpected character '{}' inside bracket atom at byte {}",
                    other as char, *pos
                ));
            }
        }
    }

    if *pos >= bytes.len() || bytes[*pos] != b']' {
        return Err("unclosed bracket atom".to_string());
    }
    *pos += 1;

    Ok(Atom {
        elem,
        aromatic,
        formal_charge,
        explicit_h: Some(explicit_h),
        implicit_h: 0,
        isotope,
        ring_member: false,
    })
}

fn mark_ring_members(mol: &mut Mol) {
    let n = mol.atoms.len();
    if n == 0 {
        return;
    }
    let mut disc = vec![0u32; n];
    let mut low = vec![0u32; n];
    let mut timer = 0u32;

    for start in 0..n {
        if disc[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize, usize)> = vec![(start, usize::MAX, 0)];
        timer += 1;
        disc[start] = timer;
        low[start] = timer;

        while let Some((u, parent, next_i)) = stack.pop() {
            if next_i < mol.adj[u].len() {
                stack.push((u, parent, next_i + 1));
                let v = mol.adj[u][next_i].0;
                if v == parent {
                    continue;
                }
                if disc[v] == 0 {
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    stack.push((v, u, 0));
                } else {
                    low[u] = low[u].min(disc[v]);
                }
            } else if parent != usize::MAX {
                low[parent] = low[parent].min(low[u]);
                if low[u] <= disc[parent] {
                    mol.atoms[u].ring_member = true;
                    mol.atoms[parent].ring_member = true;
                }
            }
        }
    }

    for bond in &mol.bonds {
        let mut seen = false;
        let mut count = 0usize;
        for &(nbr, _) in &mol.adj[bond.a] {
            if nbr == bond.b {
                count += 1;
                if count > 1 {
                    seen = true;
                    break;
                }
            }
        }
        if seen {
            mol.atoms[bond.a].ring_member = true;
            mol.atoms[bond.b].ring_member = true;
        }
    }
}

fn compute_implicit_h(mol: &mut Mol) {
    for i in 0..mol.atoms.len() {
        if let Some(eh) = mol.atoms[i].explicit_h {
            mol.atoms[i].implicit_h = eh;
            continue;
        }
        let mut bond_sum: u32 = 0;
        let mut has_aromatic = false;
        for &(_, order) in &mol.adj[i] {
            if order == 4 {
                has_aromatic = true;
                bond_sum += 1;
            } else {
                bond_sum += order as u32;
            }
        }
        let elem = mol.atoms[i].elem;
        let aromatic = mol.atoms[i].aromatic;
        if aromatic && has_aromatic {
            let eff = bond_sum + 1;
            mol.atoms[i].implicit_h = match elem {
                6 => 4u32.saturating_sub(eff) as u8,
                7 => 0,
                _ => 0,
            };
        } else {
            let vals = organic_default_valence(elem, aromatic);
            let mut h = 0u8;
            for &v in vals {
                if (v as u32) >= bond_sum {
                    h = (v as u32 - bond_sum) as u8;
                    break;
                }
            }
            mol.atoms[i].implicit_h = h;
        }
    }
}

pub fn parse_smiles(smiles: &str) -> Result<Mol, String> {
    let trimmed = smiles.trim();
    if trimmed.is_empty() {
        return Err("empty SMILES".to_string());
    }
    let bytes = trimmed.as_bytes();
    let mut pos = 0usize;
    let mut atoms: Vec<Atom> = Vec::new();
    let mut bonds: Vec<Bond> = Vec::new();
    let mut adj: Vec<Vec<(usize, u8)>> = Vec::new();
    let mut branch_stack: Vec<Option<usize>> = Vec::new();
    let mut rings: HashMap<u8, (usize, Option<u8>)> = HashMap::new();
    let mut prev: Option<usize> = None;
    let mut pending_bond: Option<u8> = None;

    let add_bond = |a: usize,
                    b: usize,
                    explicit: Option<u8>,
                    atoms: &[Atom],
                    bonds: &mut Vec<Bond>,
                    adj: &mut [Vec<(usize, u8)>]| {
        let order = match explicit {
            Some(o) => o,
            None => {
                if atoms[a].aromatic && atoms[b].aromatic {
                    4
                } else {
                    1
                }
            }
        };
        bonds.push(Bond { a, b });
        adj[a].push((b, order));
        adj[b].push((a, order));
    };

    while pos < bytes.len() {
        let c = bytes[pos];
        match c {
            b'[' => {
                let atom = parse_bracket_atom(bytes, &mut pos)?;
                let idx = atoms.len();
                atoms.push(atom);
                adj.push(Vec::new());
                if let Some(p) = prev {
                    add_bond(p, idx, pending_bond.take(), &atoms, &mut bonds, &mut adj);
                } else if pending_bond.is_some() {
                    return Err(format!("leading bond symbol before atom at byte {pos}"));
                }
                prev = Some(idx);
            }
            b'(' => {
                branch_stack.push(prev);
                pos += 1;
            }
            b')' => {
                prev = branch_stack
                    .pop()
                    .ok_or_else(|| format!("unmatched ')' at byte {pos}"))?;
                pending_bond = None;
                pos += 1;
            }
            b'-' => {
                pending_bond = Some(1);
                pos += 1;
            }
            b'=' => {
                pending_bond = Some(2);
                pos += 1;
            }
            b'#' => {
                pending_bond = Some(3);
                pos += 1;
            }
            b':' => {
                pending_bond = Some(4);
                pos += 1;
            }
            b'/' | b'\\' => {
                pending_bond = Some(1);
                pos += 1;
            }
            b'.' => {
                prev = None;
                pending_bond = None;
                pos += 1;
            }
            b'0'..=b'9' | b'%' => {
                let cur = prev.ok_or_else(|| format!("ring closure without atom at byte {pos}"))?;
                let ring_num = if c == b'%' {
                    if pos + 2 >= bytes.len()
                        || !bytes[pos + 1].is_ascii_digit()
                        || !bytes[pos + 2].is_ascii_digit()
                    {
                        return Err(format!("invalid two-digit ring closure at byte {pos}"));
                    }
                    let n = (bytes[pos + 1] - b'0') * 10 + (bytes[pos + 2] - b'0');
                    pos += 3;
                    n
                } else {
                    pos += 1;
                    c - b'0'
                };
                if let Some((open_idx, open_bond)) = rings.remove(&ring_num) {
                    if open_idx == cur {
                        return Err(format!("self-loop ring closure {ring_num}"));
                    }
                    let b_order = pending_bond.take().or(open_bond);
                    add_bond(open_idx, cur, b_order, &atoms, &mut bonds, &mut adj);
                } else {
                    rings.insert(ring_num, (cur, pending_bond.take()));
                }
            }
            b'B' | b'C' | b'N' | b'O' | b'P' | b'S' | b'F' | b'I' => {
                let (elem, step) = if c == b'B' && pos + 1 < bytes.len() && bytes[pos + 1] == b'r' {
                    (35, 2)
                } else if c == b'C' && pos + 1 < bytes.len() && bytes[pos + 1] == b'l' {
                    (17, 2)
                } else {
                    let z = match c {
                        b'B' => 5,
                        b'C' => 6,
                        b'N' => 7,
                        b'O' => 8,
                        b'P' => 15,
                        b'S' => 16,
                        b'F' => 9,
                        b'I' => 53,
                        _ => unreachable!(),
                    };
                    (z, 1)
                };
                pos += step;
                let idx = atoms.len();
                atoms.push(Atom {
                    elem,
                    aromatic: false,
                    formal_charge: 0,
                    explicit_h: None,
                    implicit_h: 0,
                    isotope: 0,
                    ring_member: false,
                });
                adj.push(Vec::new());
                if let Some(p) = prev {
                    add_bond(p, idx, pending_bond.take(), &atoms, &mut bonds, &mut adj);
                } else if pending_bond.is_some() {
                    return Err(format!("leading bond symbol before atom at byte {pos}"));
                }
                prev = Some(idx);
            }
            b'b' | b'c' | b'n' | b'o' | b'p' | b's' => {
                let elem = match c {
                    b'b' => 5,
                    b'c' => 6,
                    b'n' => 7,
                    b'o' => 8,
                    b'p' => 15,
                    b's' => 16,
                    _ => unreachable!(),
                };
                pos += 1;
                let idx = atoms.len();
                atoms.push(Atom {
                    elem,
                    aromatic: true,
                    formal_charge: 0,
                    explicit_h: None,
                    implicit_h: 0,
                    isotope: 0,
                    ring_member: false,
                });
                adj.push(Vec::new());
                if let Some(p) = prev {
                    add_bond(p, idx, pending_bond.take(), &atoms, &mut bonds, &mut adj);
                } else if pending_bond.is_some() {
                    return Err(format!("leading bond symbol before atom at byte {pos}"));
                }
                prev = Some(idx);
            }
            other => {
                return Err(format!(
                    "unsupported SMILES token '{}' at byte {}",
                    other as char, pos
                ));
            }
        }
    }

    if !branch_stack.is_empty() {
        return Err("unclosed '(' branch in SMILES".to_string());
    }
    if !rings.is_empty() {
        let mut keys: Vec<u8> = rings.keys().copied().collect();
        keys.sort_unstable();
        return Err(format!("unclosed ring closure(s): {keys:?}"));
    }
    if atoms.is_empty() {
        return Err("SMILES contains no atoms".to_string());
    }

    let mut mol = Mol { atoms, bonds, adj };
    compute_implicit_h(&mut mol);
    mark_ring_members(&mut mol);
    Ok(mol)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn mix_u64(acc: u64, val: u64) -> u64 {
    splitmix64(acc ^ val.wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn initial_atom_invariant(mol: &Mol, i: usize) -> u64 {
    let a = &mol.atoms[i];
    let heavy_deg = mol.adj[i].len() as u64;
    let total_h = a.implicit_h as u64;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = mix_u64(h, a.elem as u64);
    h = mix_u64(h, heavy_deg);
    h = mix_u64(h, total_h);
    h = mix_u64(h, (a.formal_charge as i64) as u64);
    h = mix_u64(h, a.isotope as u64);
    h = mix_u64(h, u64::from(a.ring_member));
    h = mix_u64(h, u64::from(a.aromatic));
    h
}

pub fn morgan_fingerprint_words(mol: &Mol, radius: usize, n_bits: usize, out: &mut [u64]) {
    debug_assert_eq!(out.len() * 64, n_bits);
    for w in out.iter_mut() {
        *w = 0;
    }
    let n = mol.atoms.len();
    if n == 0 {
        return;
    }

    let mut cur: Vec<u64> = (0..n).map(|i| initial_atom_invariant(mol, i)).collect();
    let mut next: Vec<u64> = vec![0u64; n];
    let mut features: HashSet<u64> = HashSet::with_capacity(n * (radius + 1));

    for &id in &cur {
        features.insert(id);
    }

    let mut nbrs: Vec<(u8, u64)> = Vec::new();
    for r in 1..=radius {
        for i in 0..n {
            nbrs.clear();
            for &(j, bond_order) in &mol.adj[i] {
                nbrs.push((bond_order, cur[j]));
            }
            nbrs.sort_unstable();
            let mut h = mix_u64(r as u64, cur[i]);
            for &(bond_order, nid) in &nbrs {
                h = mix_u64(h, bond_order as u64);
                h = mix_u64(h, nid);
            }
            next[i] = h;
            features.insert(h);
        }
        std::mem::swap(&mut cur, &mut next);
    }

    let mask = (n_bits - 1) as u64;
    let is_pow2 = n_bits.is_power_of_two();
    for feat in features {
        let bit = if is_pow2 {
            (feat & mask) as usize
        } else {
            (feat % n_bits as u64) as usize
        };
        out[bit >> 6] |= 1u64 << (bit & 63);
    }
}

pub fn generate_synthetic_smiles(count: usize, seed: u64) -> Vec<(String, String)> {
    const SCAFFOLDS: &[&str] = &[
        "c1ccccc1",
        "c1ccc(cc1)",
        "c1ccncc1",
        "c1ccoc1",
        "c1ccsc1",
        "C1CCCCC1",
        "C1CCNCC1",
        "C1CCOCC1",
        "c1ccc2ccccc2c1",
        "c1ccc2[nH]ccc2c1",
        "O=C(O)c1ccccc1",
        "c1ncncc1",
    ];
    const SUBS: &[&str] = &[
        "C",
        "CC",
        "CCC",
        "O",
        "OC",
        "N",
        "NC",
        "F",
        "Cl",
        "Br",
        "C(=O)O",
        "C(=O)NC",
        "C(F)(F)F",
        "S(=O)(=O)C",
        "C#N",
        "CO",
    ];

    let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
    let mut next_u64 = || {
        state = splitmix64(state);
        state
    };

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let sc = SCAFFOLDS[(next_u64() as usize) % SCAFFOLDS.len()];
        let s1 = SUBS[(next_u64() as usize) % SUBS.len()];
        let s2 = SUBS[(next_u64() as usize) % SUBS.len()];
        let linker_len = 1 + (next_u64() as usize) % 4;
        let linker = "C".repeat(linker_len);
        let smi = match (next_u64() % 4) as u8 {
            0 => format!("{s1}{linker}{sc}"),
            1 => format!("{s1}({s2}){linker}{sc}"),
            2 => format!("{sc}{linker}{s1}"),
            _ => format!("CC(=O)N{linker}{sc}{s1}"),
        };
        out.push((format!("SYN_{i:06}"), smi));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp2048(smiles: &str, radius: usize) -> [u64; 32] {
        let mol = parse_smiles(smiles).expect("valid smiles");
        let mut out = [0u64; 32];
        morgan_fingerprint_words(&mol, radius, 2048, &mut out);
        out
    }

    #[test]
    fn morgan_invariance_reordered_smiles() {
        assert_eq!(fp2048("CCO", 2), fp2048("OCC", 2));
        assert_eq!(fp2048("CC(=O)O", 2), fp2048("O=C(O)C", 2));
        assert_eq!(fp2048("c1ccccc1O", 2), fp2048("Oc1ccccc1", 2));
        assert_eq!(
            fp2048("CC(=O)Oc1ccccc1C(=O)O", 2),
            fp2048("O=C(O)c1ccccc1OC(=O)C", 2)
        );
    }

    #[test]
    fn morgan_distinguishes_distinct_molecules() {
        let ethanol = fp2048("CCO", 2);
        let propanol = fp2048("CCCO", 2);
        let benzene = fp2048("c1ccccc1", 2);
        assert_ne!(ethanol, propanol);
        assert_ne!(ethanol, benzene);
        let pop_b: u32 = benzene.iter().map(|w| w.count_ones()).sum();
        assert!(pop_b > 0);
    }

    #[test]
    fn parses_two_digit_rings_and_brackets() {
        let m = parse_smiles("[NH4+].[Cl-]").expect("salt");
        assert_eq!(m.atoms.len(), 2);
        assert_eq!(m.atoms[0].formal_charge, 1);
        assert_eq!(m.atoms[0].implicit_h, 4);
        assert_eq!(m.atoms[1].formal_charge, -1);

        let m2 = parse_smiles("C%10CCCCC%10").expect("two-digit ring");
        assert_eq!(m2.atoms.len(), 6);
        assert!(m2.atoms.iter().all(|a| a.ring_member));
    }

    #[test]
    fn rejects_invalid_smiles() {
        assert!(parse_smiles("").is_err());
        assert!(parse_smiles("C(CC").is_err());
        assert!(parse_smiles("C1CC").is_err());
        assert!(parse_smiles("[NH4+").is_err());
        assert!(parse_smiles("C?O").is_err());
    }
}

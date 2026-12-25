//! Clean-room McDonald & Thornton (1994) donor/acceptor/antecedent chemistry
//! and explicit geometric hydrogen placement for standard amino acids, water,
//! and HETATM ligands.

use crate::pdb::{canonical_aa, find_atom_in_res, Structure};

pub const FLAG_DONOR: u8 = 0x01;
pub const FLAG_ACCEPTOR: u8 = 0x02;

pub const DKIND_NONE: u8 = 0;
pub const DKIND_FIXED: u8 = 1;
pub const DKIND_CONE: u8 = 2;
pub const DKIND_FREE: u8 = 3;

pub struct ChemData {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub flags: Vec<u8>,
    pub hx: Vec<f64>,   // n_atoms * 3
    pub hy: Vec<f64>,   // n_atoms * 3
    pub hz: Vec<f64>,   // n_atoms * 3
    pub aa0: Vec<i32>,
    pub aa1: Vec<i32>,
    pub atom_cat: Vec<u8>, // b'M', b'S', b'H'
}

#[inline]
fn pack_flags(is_d: bool, is_a: bool, dkind: u8, nh: u8, naa: u8) -> u8 {
    let mut f = 0u8;
    if is_d {
        f |= FLAG_DONOR;
    }
    if is_a {
        f |= FLAG_ACCEPTOR;
    }
    f |= (dkind & 0x03) << 2;
    f |= (nh & 0x03) << 4;
    f |= (naa & 0x03) << 6;
    f
}

#[inline]
fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vscale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vnorm(a: [f64; 3]) -> Option<[f64; 3]> {
    let l2 = vdot(a, a);
    if l2 <= 1e-24 {
        None
    } else {
        let inv = 1.0 / l2.sqrt();
        Some([a[0] * inv, a[1] * inv, a[2] * inv])
    }
}

#[inline]
fn pos(st: &Structure, i: usize) -> [f64; 3] {
    let a = &st.atoms[i];
    [a.x, a.y, a.z]
}

fn place_sp2_1h(d: [f64; 3], p1: [f64; 3], p2: [f64; 3], r: f64) -> Option<[f64; 3]> {
    let u1 = vnorm(vsub(d, p1))?;
    let u2 = vnorm(vsub(d, p2))?;
    let dir = vnorm(vadd(u1, u2))?;
    Some(vadd(d, vscale(dir, r)))
}

/// Planar sp2 amide H tilted by `tilt_deg` from the bisector toward `p2` (CA),
/// giving Engh & Huber / McDonald & Thornton (1994) C-N-H - CA-N-H = 2 * tilt_deg (~8 deg).
fn place_amide_h(d: [f64; 3], p_c: [f64; 3], p_ca: [f64; 3], r: f64, tilt_deg: f64) -> Option<[f64; 3]> {
    let u1 = vnorm(vsub(d, p_c))?;
    let u2 = vnorm(vsub(d, p_ca))?;
    let bis = vnorm(vadd(u1, u2))?;
    let v_ca = vsub(p_ca, d);
    let perp = vsub(v_ca, vscale(bis, vdot(v_ca, bis)));
    let w = match vnorm(perp) {
        Some(wv) => wv,
        None => return Some(vadd(d, vscale(bis, r))),
    };
    let rad = tilt_deg.to_radians();
    let dir = vadd(vscale(bis, rad.cos()), vscale(w, rad.sin()));
    Some(vadd(d, vscale(dir, r)))
}

fn place_sp2_2h(d: [f64; 3], p1: [f64; 3], p2: [f64; 3], r: f64) -> Option<([f64; 3], [f64; 3])> {
    let u = vnorm(vsub(d, p1))?;
    let v = vsub(p2, p1);
    let vp = vsub(v, vscale(u, vdot(v, u)));
    let w = vnorm(vp)?;
    const COS60: f64 = 0.5;
    const SIN60: f64 = 0.866_025_403_784_438_6;
    let h1 = vadd(d, vscale(vadd(vscale(u, COS60), vscale(w, SIN60)), r));
    let h2 = vadd(d, vscale(vsub(vscale(u, COS60), vscale(w, SIN60)), r));
    Some((h1, h2))
}

fn place_sp3_2h(d: [f64; 3], p1: [f64; 3], p2: [f64; 3], r: f64) -> Option<([f64; 3], [f64; 3])> {
    let u1 = vnorm(vsub(d, p1))?;
    let u2 = vnorm(vsub(d, p2))?;
    let u = vnorm(vadd(u1, u2))?;
    let w = vnorm(vcross(u1, u2))?;
    // Tetrahedral half-angle 54.7356 deg: cos = 1/sqrt(3), sin = sqrt(2/3)
    const C: f64 = 0.577_350_269_189_625_7;
    const S: f64 = 0.816_496_580_927_726;
    let h1 = vadd(d, vscale(vadd(vscale(u, C), vscale(w, S)), r));
    let h2 = vadd(d, vscale(vsub(vscale(u, C), vscale(w, S)), r));
    Some((h1, h2))
}

/// Build complete SoA chemistry & hydrogen positions for all heavy atoms.
pub fn build_chemistry(st: &Structure, adj: &[Vec<i32>], exchange_flip: bool) -> ChemData {
    let n = st.atoms.len();
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for a in &st.atoms {
        x.push(a.x);
        y.push(a.y);
        z.push(a.z);
    }

    let mut is_d = vec![false; n];
    let mut is_a = vec![false; n];
    let mut dkind = vec![DKIND_NONE; n];
    let mut nh = vec![0u8; n];
    let mut naa = vec![0u8; n];
    let mut hx = vec![0.0f64; n * 3];
    let mut hy = vec![0.0f64; n * 3];
    let mut hz = vec![0.0f64; n * 3];
    let mut aa0 = vec![-1i32; n];
    let mut aa1 = vec![-1i32; n];
    let mut atom_cat = vec![b'H'; n];

    // Map explicit PDB hydrogens to their closest heavy atom within 1.35 A in same residue
    let mut exp_h_per_atom: Vec<Vec<[f64; 3]>> = vec![Vec::new(); n];
    for eh in &st.explicit_hs {
        let r = &st.residues[eh.res_idx];
        let mut best_i = None;
        let mut best_d2 = 1.35 * 1.35;
        for ai in r.atom_start..r.atom_end {
            let a = &st.atoms[ai];
            let dx = a.x - eh.x;
            let dy = a.y - eh.y;
            let dz = a.z - eh.z;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > 0.25 && d2 < best_d2 {
                best_d2 = d2;
                best_i = Some(ai);
            }
        }
        if let Some(ai) = best_i {
            if exp_h_per_atom[ai].len() < 3 {
                exp_h_per_atom[ai].push([eh.x, eh.y, eh.z]);
            }
        }
    }

    let set_fixed_hs = |ai: usize,
                        hs: &[[f64; 3]],
                        dkind: &mut [u8],
                        nh: &mut [u8],
                        hx: &mut [f64],
                        hy: &mut [f64],
                        hz: &mut [f64]| {
        let cnt = hs.len().min(3);
        if cnt == 0 {
            return;
        }
        dkind[ai] = DKIND_FIXED;
        nh[ai] = cnt as u8;
        for (k, h) in hs.iter().take(cnt).enumerate() {
            hx[ai * 3 + k] = h[0];
            hy[ai * 3 + k] = h[1];
            hz[ai * 3 + k] = h[2];
        }
    };

    let set_cone = |ai: usize,
                    dd: usize,
                    r_len: f64,
                    theta_deg: f64,
                    dkind: &mut [u8],
                    hx: &mut [f64],
                    hy: &mut [f64],
                    hz: &mut [f64]| {
        if let Some(u) = vnorm(vsub(pos(st, ai), pos(st, dd))) {
            let alpha = (180.0 - theta_deg).to_radians();
            dkind[ai] = DKIND_CONE;
            hx[ai * 3] = u[0];
            hy[ai * 3] = u[1];
            hz[ai * 3] = u[2];
            hx[ai * 3 + 1] = r_len * alpha.cos();
            hy[ai * 3 + 1] = r_len * alpha.sin();
            hz[ai * 3 + 1] = 0.0;
        }
    };

    let set_acc1 = |ai: usize, k0: usize, is_a: &mut [bool], naa: &mut [u8], aa0: &mut [i32]| {
        is_a[ai] = true;
        naa[ai] = 1;
        aa0[ai] = k0 as i32;
    };

    let set_acc2 = |ai: usize,
                    k0: usize,
                    k1: usize,
                    is_a: &mut [bool],
                    naa: &mut [u8],
                    aa0: &mut [i32],
                    aa1: &mut [i32]| {
        is_a[ai] = true;
        naa[ai] = 2;
        aa0[ai] = k0 as i32;
        aa1[ai] = k1 as i32;
    };

    for r_idx in 0..st.residues.len() {
        let r = &st.residues[r_idx];
        if !r.is_std_aa {
            for ai in r.atom_start..r.atom_end {
                atom_cat[ai] = b'H';
                let a = &st.atoms[ai];
                let e0 = a.elem[0];
                let e1 = a.elem[1];
                if r.is_water {
                    if e0 == b'O' && e1 == b' ' {
                        is_d[ai] = true;
                        is_a[ai] = true;
                        naa[ai] = 0;
                        if !exp_h_per_atom[ai].is_empty() {
                            set_fixed_hs(ai, &exp_h_per_atom[ai], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        } else {
                            dkind[ai] = DKIND_FREE;
                        }
                    }
                } else if (e0 == b'N' || e0 == b'O') && e1 == b' ' {
                    is_d[ai] = true;
                    is_a[ai] = true;
                    if !exp_h_per_atom[ai].is_empty() {
                        set_fixed_hs(ai, &exp_h_per_atom[ai], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else {
                        dkind[ai] = DKIND_FREE;
                    }
                    if !adj[ai].is_empty() {
                        aa0[ai] = adj[ai][0];
                        naa[ai] = 1;
                        if adj[ai].len() >= 2 {
                            aa1[ai] = adj[ai][1];
                            naa[ai] = 2;
                        }
                    }
                } else if e0 == b'S' && e1 == b' ' {
                    is_a[ai] = true;
                    if !adj[ai].is_empty() {
                        aa0[ai] = adj[ai][0];
                        naa[ai] = 1;
                        if adj[ai].len() >= 2 {
                            aa1[ai] = adj[ai][1];
                            naa[ai] = 2;
                        }
                    }
                }
            }
            continue;
        }

        // Standard amino acid
        let aa = canonical_aa(&r.resname);
        let a_n = find_atom_in_res(st, r_idx, b"N   ");
        let a_ca = find_atom_in_res(st, r_idx, b"CA  ");
        let a_c = find_atom_in_res(st, r_idx, b"C   ");
        let a_o = find_atom_in_res(st, r_idx, b"O   ");
        let a_oxt = find_atom_in_res(st, r_idx, b"OXT ");
        let a_cb = find_atom_in_res(st, r_idx, b"CB  ");

        for (ai, cat) in atom_cat.iter_mut().enumerate().take(r.atom_end).skip(r.atom_start) {
            let nm = &st.atoms[ai].name;
            *cat = if nm == b"N   " || nm == b"CA  " || nm == b"C   " || nm == b"O   " {
                b'M'
            } else {
                b'S'
            };
        }

        // Backbone O and OXT acceptors
        if let (Some(oi), Some(ci)) = (a_o, a_c) {
            set_acc1(oi, ci, &mut is_a, &mut naa, &mut aa0);
        }
        if let (Some(oi), Some(ci)) = (a_oxt, a_c) {
            set_acc1(oi, ci, &mut is_a, &mut naa, &mut aa0);
        }
        if let (Some(oi), Some(ci)) = (find_atom_in_res(st, r_idx, b"OT1 "), a_c) {
            set_acc1(oi, ci, &mut is_a, &mut naa, &mut aa0);
        }
        if let (Some(oi), Some(ci)) = (find_atom_in_res(st, r_idx, b"OT2 "), a_c) {
            set_acc1(oi, ci, &mut is_a, &mut naa, &mut aa0);
        }

        // Backbone N donor
        if let Some(ni) = a_n {
            if r.is_nterm {
                is_d[ni] = true;
                if !exp_h_per_atom[ni].is_empty() {
                    set_fixed_hs(ni, &exp_h_per_atom[ni], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                } else if aa == *b"PRO" {
                    if let (Some(ca), Some(cd)) = (a_ca, find_atom_in_res(st, r_idx, b"CD  ")) {
                        if let Some((h1, h2)) = place_sp3_2h(pos(st, ni), pos(st, ca), pos(st, cd), 1.00) {
                            set_fixed_hs(ni, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                } else if let Some(ca) = a_ca {
                    set_cone(ni, ca, 1.00, 109.5, &mut dkind, &mut hx, &mut hy, &mut hz);
                }
            } else if aa != *b"PRO" {
                is_d[ni] = true;
                if !exp_h_per_atom[ni].is_empty() {
                    set_fixed_hs(ni, &exp_h_per_atom[ni], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                } else if let Some(ca) = a_ca {
                    // Previous residue C
                    let mut prev_c = None;
                    if r_idx > 0 {
                        let mut pr = r_idx - 1;
                        while !st.residues[pr].is_std_aa && pr > 0 {
                            pr -= 1;
                        }
                        if st.residues[pr].is_std_aa && st.residues[pr].chain_seg == r.chain_seg {
                            prev_c = find_atom_in_res(st, pr, b"C   ");
                        }
                    }
                    if let Some(pc) = prev_c {
                        if let Some(h) = place_amide_h(pos(st, ni), pos(st, pc), pos(st, ca), 1.00, 4.0) {
                            set_fixed_hs(ni, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
        }

        // Sidechain donors & acceptors
        match &aa {
            b"ARG" => {
                let cd = find_atom_in_res(st, r_idx, b"CD  ");
                let ne = find_atom_in_res(st, r_idx, b"NE  ");
                let cz = find_atom_in_res(st, r_idx, b"CZ  ");
                let nh1 = find_atom_in_res(st, r_idx, b"NH1 ");
                let nh2 = find_atom_in_res(st, r_idx, b"NH2 ");
                if let Some(nei) = ne {
                    is_d[nei] = true;
                    if !exp_h_per_atom[nei].is_empty() {
                        set_fixed_hs(nei, &exp_h_per_atom[nei], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else if let (Some(cdi), Some(czi)) = (cd, cz) {
                        if let Some(h) = place_sp2_1h(pos(st, nei), pos(st, cdi), pos(st, czi), 1.00) {
                            set_fixed_hs(nei, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
                if let Some(n1) = nh1 {
                    is_d[n1] = true;
                    if !exp_h_per_atom[n1].is_empty() {
                        set_fixed_hs(n1, &exp_h_per_atom[n1], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else if let (Some(czi), Some(ref2)) = (cz, ne.or(nh2)) {
                        if let Some((h1, h2)) = place_sp2_2h(pos(st, n1), pos(st, czi), pos(st, ref2), 1.00) {
                            set_fixed_hs(n1, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
                if let Some(n2) = nh2 {
                    is_d[n2] = true;
                    if !exp_h_per_atom[n2].is_empty() {
                        set_fixed_hs(n2, &exp_h_per_atom[n2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else if let (Some(czi), Some(ref2)) = (cz, ne.or(nh1)) {
                        if let Some((h1, h2)) = place_sp2_2h(pos(st, n2), pos(st, czi), pos(st, ref2), 1.00) {
                            set_fixed_hs(n2, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
            b"ASN" => {
                let cg = find_atom_in_res(st, r_idx, b"CG  ");
                let od1 = find_atom_in_res(st, r_idx, b"OD1 ");
                let nd2 = find_atom_in_res(st, r_idx, b"ND2 ");
                if let (Some(o), Some(c)) = (od1, cg) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                }
                if let Some(nd) = nd2 {
                    is_d[nd] = true;
                    if !exp_h_per_atom[nd].is_empty() {
                        set_fixed_hs(nd, &exp_h_per_atom[nd], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else if let (Some(c), Some(o)) = (cg, od1) {
                        if let Some((h1, h2)) = place_sp2_2h(pos(st, nd), pos(st, c), pos(st, o), 1.00) {
                            set_fixed_hs(nd, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                    if exchange_flip {
                        if let Some(c) = cg {
                            set_acc1(nd, c, &mut is_a, &mut naa, &mut aa0);
                        }
                    }
                }
                if exchange_flip {
                    if let (Some(o), Some(c), Some(nd)) = (od1, cg, nd2) {
                        is_d[o] = true;
                        if let Some((h1, h2)) = place_sp2_2h(pos(st, o), pos(st, c), pos(st, nd), 1.00) {
                            set_fixed_hs(o, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
            b"ASP" => {
                let cg = find_atom_in_res(st, r_idx, b"CG  ");
                if let (Some(o), Some(c)) = (find_atom_in_res(st, r_idx, b"OD1 "), cg) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                }
                if let (Some(o), Some(c)) = (find_atom_in_res(st, r_idx, b"OD2 "), cg) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                }
            }
            b"CYS" => {
                if let (Some(sg), Some(cb)) = (find_atom_in_res(st, r_idx, b"SG  "), a_cb) {
                    set_acc1(sg, cb, &mut is_a, &mut naa, &mut aa0);
                    if !r.is_disulphide {
                        is_d[sg] = true;
                        if !exp_h_per_atom[sg].is_empty() {
                            set_fixed_hs(sg, &exp_h_per_atom[sg], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        } else {
                            set_cone(sg, cb, 1.33, 96.0, &mut dkind, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
            b"GLN" => {
                let cd = find_atom_in_res(st, r_idx, b"CD  ");
                let oe1 = find_atom_in_res(st, r_idx, b"OE1 ");
                let ne2 = find_atom_in_res(st, r_idx, b"NE2 ");
                if let (Some(o), Some(c)) = (oe1, cd) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                }
                if let Some(ne) = ne2 {
                    is_d[ne] = true;
                    if !exp_h_per_atom[ne].is_empty() {
                        set_fixed_hs(ne, &exp_h_per_atom[ne], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else if let (Some(c), Some(o)) = (cd, oe1) {
                        if let Some((h1, h2)) = place_sp2_2h(pos(st, ne), pos(st, c), pos(st, o), 1.00) {
                            set_fixed_hs(ne, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                    if exchange_flip {
                        if let Some(c) = cd {
                            set_acc1(ne, c, &mut is_a, &mut naa, &mut aa0);
                        }
                    }
                }
                if exchange_flip {
                    if let (Some(o), Some(c), Some(ne)) = (oe1, cd, ne2) {
                        is_d[o] = true;
                        if let Some((h1, h2)) = place_sp2_2h(pos(st, o), pos(st, c), pos(st, ne), 1.00) {
                            set_fixed_hs(o, &[h1, h2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
            b"GLU" => {
                let cd = find_atom_in_res(st, r_idx, b"CD  ");
                if let (Some(o), Some(c)) = (find_atom_in_res(st, r_idx, b"OE1 "), cd) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                }
                if let (Some(o), Some(c)) = (find_atom_in_res(st, r_idx, b"OE2 "), cd) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                }
            }
            b"HIS" => {
                let cg = find_atom_in_res(st, r_idx, b"CG  ");
                let nd1 = find_atom_in_res(st, r_idx, b"ND1 ");
                let cd2 = find_atom_in_res(st, r_idx, b"CD2 ");
                let ce1 = find_atom_in_res(st, r_idx, b"CE1 ");
                let ne2 = find_atom_in_res(st, r_idx, b"NE2 ");
                if let Some(n1) = nd1 {
                    is_d[n1] = true;
                    if let (Some(cgi), Some(ce1i)) = (cg, ce1) {
                        set_acc2(n1, cgi, ce1i, &mut is_a, &mut naa, &mut aa0, &mut aa1);
                        if !exp_h_per_atom[n1].is_empty() {
                            set_fixed_hs(n1, &exp_h_per_atom[n1], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        } else if let Some(h) = place_sp2_1h(pos(st, n1), pos(st, cgi), pos(st, ce1i), 1.00) {
                            set_fixed_hs(n1, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
                if let Some(n2) = ne2 {
                    is_d[n2] = true;
                    if let (Some(cd2i), Some(ce1i)) = (cd2, ce1) {
                        set_acc2(n2, cd2i, ce1i, &mut is_a, &mut naa, &mut aa0, &mut aa1);
                        if !exp_h_per_atom[n2].is_empty() {
                            set_fixed_hs(n2, &exp_h_per_atom[n2], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        } else if let Some(h) = place_sp2_1h(pos(st, n2), pos(st, cd2i), pos(st, ce1i), 1.00) {
                            set_fixed_hs(n2, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
                if exchange_flip {
                    if let (Some(c2), Some(cgi), Some(n2)) = (cd2, cg, ne2) {
                        is_d[c2] = true;
                        set_acc2(c2, cgi, n2, &mut is_a, &mut naa, &mut aa0, &mut aa1);
                        if let Some(h) = place_sp2_1h(pos(st, c2), pos(st, cgi), pos(st, n2), 1.00) {
                            set_fixed_hs(c2, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                    if let (Some(c1), Some(n1), Some(n2)) = (ce1, nd1, ne2) {
                        is_d[c1] = true;
                        set_acc2(c1, n1, n2, &mut is_a, &mut naa, &mut aa0, &mut aa1);
                        if let Some(h) = place_sp2_1h(pos(st, c1), pos(st, n1), pos(st, n2), 1.00) {
                            set_fixed_hs(c1, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
            b"LYS" => {
                if let (Some(nz), Some(ce)) = (
                    find_atom_in_res(st, r_idx, b"NZ  "),
                    find_atom_in_res(st, r_idx, b"CE  "),
                ) {
                    is_d[nz] = true;
                    if !exp_h_per_atom[nz].is_empty() {
                        set_fixed_hs(nz, &exp_h_per_atom[nz], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else {
                        set_cone(nz, ce, 1.00, 109.5, &mut dkind, &mut hx, &mut hy, &mut hz);
                    }
                }
            }
            b"MET" => {
                let sd = find_atom_in_res(st, r_idx, b"SD  ")
                    .or_else(|| find_atom_in_res(st, r_idx, b"SE  "));
                let cg = find_atom_in_res(st, r_idx, b"CG  ");
                let ce = find_atom_in_res(st, r_idx, b"CE  ");
                if let (Some(s), Some(g), Some(e)) = (sd, cg, ce) {
                    set_acc2(s, g, e, &mut is_a, &mut naa, &mut aa0, &mut aa1);
                }
            }
            b"SER" => {
                if let (Some(og), Some(cb)) = (find_atom_in_res(st, r_idx, b"OG  "), a_cb) {
                    set_acc1(og, cb, &mut is_a, &mut naa, &mut aa0);
                    is_d[og] = true;
                    if !exp_h_per_atom[og].is_empty() {
                        set_fixed_hs(og, &exp_h_per_atom[og], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else {
                        set_cone(og, cb, 1.00, 110.0, &mut dkind, &mut hx, &mut hy, &mut hz);
                    }
                }
            }
            b"THR" => {
                if let (Some(og), Some(cb)) = (find_atom_in_res(st, r_idx, b"OG1 "), a_cb) {
                    set_acc1(og, cb, &mut is_a, &mut naa, &mut aa0);
                    is_d[og] = true;
                    if !exp_h_per_atom[og].is_empty() {
                        set_fixed_hs(og, &exp_h_per_atom[og], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else {
                        set_cone(og, cb, 1.00, 110.0, &mut dkind, &mut hx, &mut hy, &mut hz);
                    }
                }
            }
            b"TRP" => {
                let ne1 = find_atom_in_res(st, r_idx, b"NE1 ");
                let cd1 = find_atom_in_res(st, r_idx, b"CD1 ");
                let ce2 = find_atom_in_res(st, r_idx, b"CE2 ");
                if let Some(ne) = ne1 {
                    is_d[ne] = true;
                    if !exp_h_per_atom[ne].is_empty() {
                        set_fixed_hs(ne, &exp_h_per_atom[ne], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else if let (Some(c1), Some(c2)) = (cd1, ce2) {
                        if let Some(h) = place_sp2_1h(pos(st, ne), pos(st, c1), pos(st, c2), 1.00) {
                            set_fixed_hs(ne, &[h], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                        }
                    }
                }
            }
            b"TYR" => {
                let oh = find_atom_in_res(st, r_idx, b"OH  ");
                let cz = find_atom_in_res(st, r_idx, b"CZ  ");
                if let (Some(o), Some(c)) = (oh, cz) {
                    set_acc1(o, c, &mut is_a, &mut naa, &mut aa0);
                    is_d[o] = true;
                    if !exp_h_per_atom[o].is_empty() {
                        set_fixed_hs(o, &exp_h_per_atom[o], &mut dkind, &mut nh, &mut hx, &mut hy, &mut hz);
                    } else {
                        set_cone(o, c, 1.00, 110.0, &mut dkind, &mut hx, &mut hy, &mut hz);
                    }
                }
            }
            _ => {}
        }
    }

    // For non-acceptor atoms (used in -N non-bonded mode), populate aa0 from covalent neighbor
    // so D-A-AA angles match HBPLUS -N output without affecting H-bond mode.
    for ai in 0..n {
        if !is_a[ai] && naa[ai] == 0 && !adj[ai].is_empty() {
            aa0[ai] = adj[ai][0];
            naa[ai] = 1;
        }
    }

    // If a donor was flagged but lacked neighbors to build H, disable donor flag cleanly
    for ai in 0..n {
        if is_d[ai] && dkind[ai] == DKIND_NONE {
            is_d[ai] = false;
        }
    }

    let mut flags = Vec::with_capacity(n);
    for ai in 0..n {
        flags.push(pack_flags(is_d[ai], is_a[ai], dkind[ai], nh[ai], naa[ai]));
    }

    ChemData {
        x,
        y,
        z,
        flags,
        hx,
        hy,
        hz,
        aa0,
        aa1,
        atom_cat,
    }
}

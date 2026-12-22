use crate::group::{Atom, Conformation, SmallBonds, TinyStr};
use crate::math::{rotate_vector_around_axis, round_3, Vec3};

fn valence_electrons(elem: &str) -> i32 {
    match elem {
        "H" | "Li" | "Na" | "K" | "Rb" | "Cs" | "Fr" | "Cr" | "Cu" | "Nb" | "Mo" | "Ru"
        | "Rh" | "Ag" | "Pt" | "Au" | "Uue" => 1,
        "He" | "Be" | "Mg" | "Ca" | "Sc" | "Ti" | "V" | "Mn" | "Fe" | "Co" | "Ni" | "Zn"
        | "Sr" | "Y" | "Zr" | "Tc" | "Cd" | "Ba" | "La" | "Ce" | "Pr" | "Nd" | "Pm" | "Sm"
        | "Eu" | "Gd" | "Tb" | "Dy" | "Ho" | "Er" | "Tm" | "Yb" | "Lu" | "Hf" | "Ta" | "W"
        | "Re" | "Os" | "Ir" | "Hg" | "Ra" | "Ac" | "Th" | "Pa" | "U" | "Np" | "Pu" | "Am"
        | "Cm" | "Bk" | "Cf" | "Es" | "Fm" | "Md" | "No" | "Rf" | "Db" | "Sg" | "Bh" | "Hs"
        | "Mt" | "Ds" | "Rg" | "Cn" => 2,
        "B" | "Al" | "Ga" | "In" | "Tl" | "Lr" | "Nh" => 3,
        "C" | "Si" | "Ge" | "Sn" | "Pb" | "Fl" => 4,
        "N" | "P" | "As" | "Sb" | "Bi" | "Mc" => 5,
        "O" | "S" | "Se" | "Te" | "Po" | "Lv" => 6,
        "F" | "Cl" | "Br" | "I" | "At" | "Ts" => 7,
        "Ne" | "Ar" | "Kr" | "Xe" | "Rn" | "Pd" | "Og" => 8,
        _ => 4,
    }
}

fn bond_length(elem: &str) -> f64 {
    match elem {
        "C" => 1.09,
        "N" => 1.01,
        "O" => 0.96,
        "F" => 0.92,
        "Cl" => 1.27,
        "Br" => 1.41,
        "I" => 1.61,
        "S" => 1.35,
        _ => 1.0,
    }
}

fn set_charge(atom: &mut Atom) {
    if !atom.is_hetatm {
        let std_charge = if let Some(term) = atom.terminal {
            match term {
                "N+" => Some(1.0),
                "C-" => Some(-1.0),
                _ => None,
            }
        } else {
            match (atom.res_name.as_str(), atom.name.as_str()) {
                ("ARG", "NH1") | ("HIS", "ND1") | ("LYS", "NZ") => Some(1.0),
                ("ASP", "OD2") | ("GLU", "OE2") => Some(-1.0),
                _ => None,
            }
        };
        if let Some(q) = std_charge {
            atom.charge = q;
            atom.charge_set = true;
        }
    } else if matches!(
        atom.sybyl_type.as_str(),
        "N.pl3" | "N.3" | "N.4" | "N.ar" | "O.co2-"
    ) {
        atom.charge = 1.0;
        if atom.sybyl_type == "O.co2-" {
            atom.sybyl_type.set("O.co2");
        }
        atom.charge_set = true;
    }
}

fn set_number_of_protons_to_add(atom: &mut Atom) {
    let mut n = 8;
    n -= valence_electrons(atom.element.as_str());
    n -= atom.bonded.len() as i32;
    n -= atom.num_pi_elec_2_3_bonds;
    n += atom.charge as i32;
    atom.number_of_protons_to_add = n;
}

fn set_steric_number_and_lone_pairs(atom: &mut Atom) {
    if atom.steric_num_lone_pairs_set {
        return;
    }
    let mut sn = valence_electrons(atom.element.as_str());
    sn += atom.bonded.len() as i32;
    sn += atom.number_of_protons_to_add;
    sn -= atom.num_pi_elec_2_3_bonds;
    sn -= atom.num_pi_elec_conj_2_3_bonds;
    let steric = ((sn as f64 - atom.charge) / 2.0).floor() as i32;
    atom.steric_number = steric;
    atom.number_of_lone_pairs = steric - atom.bonded.len() as i32 - atom.number_of_protons_to_add;
    atom.steric_num_lone_pairs_set = true;
}

pub fn protonate_atom(conf: &mut Conformation, idx: usize) {
    if conf.atoms[idx].is_protonated || conf.atoms[idx].element == "H" {
        return;
    }
    set_charge(&mut conf.atoms[idx]);
    set_number_of_protons_to_add(&mut conf.atoms[idx]);
    set_steric_number_and_lone_pairs(&mut conf.atoms[idx]);

    match conf.atoms[idx].steric_number {
        3 => trigonal(conf, idx),
        4 => tetrahedral(conf, idx),
        _ => {}
    }
    conf.atoms[idx].is_protonated = true;
}

pub fn protonate_all(conf: &mut Conformation) {
    let n_initial = conf.atoms.len();
    for idx in 0..n_initial {
        if conf.atoms[idx].element != "H" {
            protonate_atom(conf, idx);
        }
    }
}

fn trigonal(conf: &mut Conformation, idx: usize) {
    let rot_angle = 120.0_f64.to_radians();
    let cvec = conf.atoms[idx].pos;
    let blen = bond_length(conf.atoms[idx].element.as_str());

    if conf.atoms[idx].bonded.len() == 1 && conf.atoms[idx].number_of_protons_to_add > 0 {
        let nb0 = conf.atoms[idx].bonded[0];
        let avec = conf.atoms[nb0].pos.sub(cvec);
        set_steric_number_and_lone_pairs(&mut conf.atoms[nb0]);
        let axis = if conf.atoms[nb0].steric_number == 3 && conf.atoms[nb0].bonded.len() > 1 {
            let mut others = [0usize; 6];
            let mut n_other = 0usize;
            for &b in conf.atoms[nb0].bonded.as_slice() {
                if b != idx && n_other < 6 {
                    others[n_other] = b;
                    n_other += 1;
                }
            }
            let vec1 = conf.atoms[nb0].pos.sub(cvec);
            let vec2 = conf.atoms[others[0]].pos.sub(conf.atoms[nb0].pos);
            let mut ax = vec1.cross(vec2);
            if n_other > 1 {
                let vec3 = conf.atoms[others[1]].pos.sub(conf.atoms[nb0].pos);
                let ax2 = vec1.cross(vec3);
                if ax.dot(ax2) > 0.0 {
                    ax = ax.add(ax2);
                } else {
                    ax = ax.sub(ax2);
                }
            }
            ax
        } else {
            avec.orthogonal()
        };
        let rotated = rotate_vector_around_axis(rot_angle, axis, avec);
        let scaled = rotated.rescale(blen);
        add_proton(conf, idx, cvec.add(scaled));
    }

    if conf.atoms[idx].bonded.len() == 2 && conf.atoms[idx].number_of_protons_to_add > 0 {
        let b0 = conf.atoms[idx].bonded[0];
        let b1 = conf.atoms[idx].bonded[1];
        let a1 = conf.atoms[b0].pos.sub(cvec).rescale(1.0);
        let a2 = conf.atoms[b1].pos.sub(cvec).rescale(1.0);
        let new_a = a1.neg().sub(a2).rescale(blen);
        add_proton(conf, idx, cvec.add(new_a));
    }
}

fn tetrahedral(conf: &mut Conformation, idx: usize) {
    let rot_angle = 109.5_f64.to_radians();
    let cvec = conf.atoms[idx].pos;
    let blen = bond_length(conf.atoms[idx].element.as_str());

    if conf.atoms[idx].bonded.len() == 1 && conf.atoms[idx].number_of_protons_to_add > 0 {
        let b0 = conf.atoms[idx].bonded[0];
        let avec = conf.atoms[b0].pos.sub(cvec);
        let axis = avec.orthogonal();
        let rotated = rotate_vector_around_axis(rot_angle, axis, avec);
        let scaled = rotated.rescale(blen);
        add_proton(conf, idx, cvec.add(scaled));
    }

    if conf.atoms[idx].bonded.len() == 2 && conf.atoms[idx].number_of_protons_to_add > 0 {
        let b0 = conf.atoms[idx].bonded[0];
        let b1 = conf.atoms[idx].bonded[1];
        let a1 = conf.atoms[b0].pos.sub(cvec).rescale(1.0);
        let a2 = conf.atoms[b1].pos.sub(cvec).rescale(1.0);
        let axis = a1.add(a2);
        let new_a = rotate_vector_around_axis(90.0_f64.to_radians(), axis, a1.neg()).rescale(blen);
        add_proton(conf, idx, cvec.add(new_a));
    }

    if conf.atoms[idx].bonded.len() == 3 && conf.atoms[idx].number_of_protons_to_add > 0 {
        let b0 = conf.atoms[idx].bonded[0];
        let b1 = conf.atoms[idx].bonded[1];
        let b2 = conf.atoms[idx].bonded[2];
        let a1 = conf.atoms[b0].pos.sub(cvec).rescale(1.0);
        let a2 = conf.atoms[b1].pos.sub(cvec).rescale(1.0);
        let a3 = conf.atoms[b2].pos.sub(cvec).rescale(1.0);
        let new_a = a1.neg().sub(a2).sub(a3).rescale(blen);
        add_proton(conf, idx, cvec.add(new_a));
    }
}

fn make_h_name(parent_name: &str, suffix_digit: Option<u8>) -> TinyStr<8> {
    let mut buf = [0u8; 8];
    buf[0] = b'H';
    let mut len = 1;
    let pbytes = parent_name.as_bytes();
    if pbytes.len() > 1 {
        let tail = &pbytes[1..];
        let copy = tail.len().min(6);
        buf[1..1 + copy].copy_from_slice(&tail[..copy]);
        len += copy;
    }
    if let Some(d) = suffix_digit {
        if len < 8 {
            buf[len] = b'0' + d;
            len += 1;
        }
    }
    TinyStr::from_str_trunc(unsafe { std::str::from_utf8_unchecked(&buf[..len]) })
}

fn add_proton(conf: &mut Conformation, parent_idx: usize, pos: Vec3) {
    let parent_name = conf.atoms[parent_idx].name;
    let h_name = make_h_name(parent_name.as_str(), None);
    let res_name = conf.atoms[parent_idx].res_name;
    let chain_id = conf.atoms[parent_idx].chain_id;
    let res_num = conf.atoms[parent_idx].res_num;
    let is_hetatm = conf.atoms[parent_idx].is_hetatm;

    let mut bonded = SmallBonds::new();
    bonded.push(parent_idx);

    let new_h = Atom {
        name: h_name,
        numb: 0,
        pos: Vec3::new(round_3(pos.x), round_3(pos.y), round_3(pos.z)),
        res_num,
        res_name,
        chain_id,
        is_hetatm,
        element: TinyStr::from_str_trunc("H"),
        icode: ' ',
        terminal: None,
        bonded,
        group_id: None,
        group_type_id: u16::MAX,
        cysteine_bridge: false,
        is_protonated: false,
        steric_num_lone_pairs_set: false,
        charge: 0.0,
        charge_set: false,
        steric_number: 0,
        number_of_lone_pairs: 0,
        number_of_protons_to_add: 0,
        num_pi_elec_2_3_bonds: 0,
        num_pi_elec_conj_2_3_bonds: 0,
        sybyl_type: TinyStr::empty(),
        sybyl_assigned: false,
    };

    let h_idx = conf.atoms.len();
    conf.add_atom(new_h);
    conf.atoms[parent_idx].bonded.push(h_idx);
    conf.atoms[parent_idx].number_of_protons_to_add -= 1;

    let mut h_ids = [0usize; 6];
    let mut n_h = 0usize;
    for &b in conf.atoms[parent_idx].bonded.as_slice() {
        if conf.atoms[b].element == "H" && n_h < 6 {
            h_ids[n_h] = b;
            n_h += 1;
        }
    }
    if n_h > 1 {
        for (k, &hi) in h_ids[..n_h].iter().enumerate() {
            conf.atoms[hi].name = make_h_name(parent_name.as_str(), Some((k + 1) as u8));
        }
    }
}

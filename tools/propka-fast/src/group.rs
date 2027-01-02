use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};

use crate::ligand::is_ring_member;
use crate::math::Vec3;
use crate::params::Parameters;
use crate::protonate::protonate_atom;

/// Stack-allocated ASCII string avoiding heap allocation for short PDB tokens.
#[derive(Clone, Copy)]
pub struct TinyStr<const N: usize> {
    buf: [u8; N],
    len: u8,
}

impl<const N: usize> TinyStr<N> {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }

    #[inline]
    pub fn from_str_trunc(s: &str) -> Self {
        let bytes = s.as_bytes();
        let len = bytes.len().min(N);
        let mut buf = [0u8; N];
        buf[..len].copy_from_slice(&bytes[..len]);
        Self {
            buf,
            len: len as u8,
        }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        // SAFETY: constructed only from valid UTF-8 &str (ASCII PDB tokens).
        unsafe { std::str::from_utf8_unchecked(&self.buf[..self.len as usize]) }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn set(&mut self, s: &str) {
        *self = Self::from_str_trunc(s);
    }
}

impl<const N: usize> PartialEq for TinyStr<N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl<const N: usize> Eq for TinyStr<N> {}

impl<const N: usize> PartialEq<&str> for TinyStr<N> {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl<const N: usize> Hash for TinyStr<N> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl<const N: usize> fmt::Debug for TinyStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<const N: usize> fmt::Display for TinyStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Inline bond adjacency list: zero heap allocations for <= 6 bonds (99.99% of atoms).
#[derive(Debug, Clone)]
pub struct SmallBonds {
    inline: [usize; 6],
    len: u8,
    spill: Option<Vec<usize>>,
}

impl Default for SmallBonds {
    fn default() -> Self {
        Self::new()
    }
}

impl SmallBonds {
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0; 6],
            len: 0,
            spill: None,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        match &self.spill {
            Some(v) => v.as_slice(),
            None => &self.inline[..self.len as usize],
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [usize] {
        match &mut self.spill {
            Some(v) => v.as_mut_slice(),
            None => &mut self.inline[..self.len as usize],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.spill {
            Some(v) => v.len(),
            None => self.len as usize,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn contains(&self, x: &usize) -> bool {
        self.as_slice().contains(x)
    }

    #[inline]
    pub fn push(&mut self, val: usize) {
        if let Some(v) = &mut self.spill {
            v.push(val);
            return;
        }
        let l = self.len as usize;
        if l < 6 {
            self.inline[l] = val;
            self.len = (l + 1) as u8;
        } else {
            let mut v = Vec::with_capacity(8);
            v.extend_from_slice(&self.inline);
            v.push(val);
            self.spill = Some(v);
        }
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, usize> {
        self.as_slice().iter()
    }
}

impl std::ops::Index<usize> for SmallBonds {
    type Output = usize;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<'a> IntoIterator for &'a SmallBonds {
    type Item = &'a usize;
    type IntoIter = std::slice::Iter<'a, usize>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Compact Copy key equivalent to upstream `Atom.residue_label`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AtomKey {
    pub name: TinyStr<8>,
    pub res_num: i32,
    pub chain_id: u8,
}

#[derive(Debug, Clone)]
pub struct Atom {
    pub name: TinyStr<8>,
    pub numb: i32,
    pub pos: Vec3,
    pub res_num: i32,
    pub res_name: TinyStr<4>,
    pub chain_id: u8,
    pub is_hetatm: bool,
    pub element: TinyStr<4>,
    pub icode: char,
    pub terminal: Option<&'static str>,

    pub bonded: SmallBonds,
    pub group_id: Option<usize>,
    pub group_type_id: u16,
    pub cysteine_bridge: bool,
    pub is_protonated: bool,
    pub steric_num_lone_pairs_set: bool,
    pub charge: f64,
    pub charge_set: bool,
    pub steric_number: i32,
    pub number_of_lone_pairs: i32,
    pub number_of_protons_to_add: i32,
    pub num_pi_elec_2_3_bonds: i32,
    pub num_pi_elec_conj_2_3_bonds: i32,
    pub sybyl_type: TinyStr<8>,
    pub sybyl_assigned: bool,
}

impl Atom {
    #[inline]
    pub fn key(&self) -> AtomKey {
        AtomKey {
            name: self.name,
            res_num: self.res_num,
            chain_id: self.chain_id,
        }
    }

    #[inline]
    pub fn chain_char(&self) -> char {
        self.chain_id as char
    }

    #[inline]
    pub fn clone_bare(&self) -> Self {
        Self {
            name: self.name,
            numb: self.numb,
            pos: self.pos,
            res_num: self.res_num,
            res_name: self.res_name,
            chain_id: self.chain_id,
            is_hetatm: self.is_hetatm,
            element: self.element,
            icode: self.icode,
            terminal: self.terminal,
            bonded: SmallBonds::new(),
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
        }
    }
}

#[derive(Debug, Clone)]
pub struct Determinant {
    pub label: TinyStr<16>,
    pub res_num: i32,
    pub is_hetatm: bool,
    pub value: f64,
}

impl Determinant {
    #[inline]
    pub fn same_group(&self, other: &Self) -> bool {
        if !self.is_hetatm && !other.is_hetatm {
            self.label == other.label
        } else {
            self.label == other.label && self.res_num == other.res_num
        }
    }

    #[inline]
    pub fn matches_group(&self, g: &Group) -> bool {
        if !self.is_hetatm && !g.is_hetatm {
            self.label == g.label
        } else {
            self.label == g.label && self.res_num == g.res_num
        }
    }
}

#[derive(Debug, Clone)]
pub struct Group {
    pub atom_id: usize,
    pub atom_key: AtomKey,
    pub chain_id: u8,
    pub res_num: i32,
    pub icode: char,
    pub is_hetatm: bool,
    pub cysteine_bridge: bool,

    pub group_type: TinyStr<4>,
    pub type_id: u16,
    pub residue_type: TinyStr<4>,
    pub label: TinyStr<16>,
    pub center: Vec3,

    pub charge: f64,
    pub model_pka: f64,
    pub model_pka_set: bool,
    pub titratable: bool,
    pub exclude_cys_from_results: bool,

    pub pka_value: f64,
    pub intrinsic_pka: Option<f64>,
    pub energy_volume: f64,
    pub num_volume: f64,
    pub energy_local: f64,
    pub num_local: f64,
    pub buried: f64,

    pub interaction_atoms_for_acids: Vec<usize>,
    pub interaction_atoms_for_bases: Vec<usize>,

    pub det_sidechain: Vec<Determinant>,
    pub det_backbone: Vec<Determinant>,
    pub det_coulomb: Vec<Determinant>,

    pub covalently_coupled: Vec<usize>,
    pub non_covalently_coupled: Vec<usize>,
    pub coupled_titrating_label: Option<TinyStr<16>>,
    pub common_charge_centre: bool,
}

fn format_group_label(atom: &Atom, initial_res_type: &str) -> TinyStr<16> {
    if !atom.is_hetatm
        && initial_res_type.is_ascii()
        && initial_res_type.len() <= 3
        && atom.chain_id.is_ascii()
        && atom.res_num > -1000
        && atom.res_num < 10000
    {
        let mut buf = [b' '; 9];
        let rb = initial_res_type.as_bytes();
        buf[..rb.len()].copy_from_slice(rb);
        // Right-align res_num in buf[3..7]
        let neg = atom.res_num < 0;
        let mut n = atom.res_num.unsigned_abs();
        let mut pos = 7usize;
        loop {
            pos -= 1;
            buf[pos] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        if neg {
            pos -= 1;
            buf[pos] = b'-';
        }
        buf[8] = atom.chain_id;
        return TinyStr::from_str_trunc(unsafe { std::str::from_utf8_unchecked(&buf) });
    }
    let ch = atom.chain_char();
    let s = if !atom.is_hetatm {
        format!("{initial_res_type:<3}{:>4}{:>2}", atom.res_num, ch)
    } else if matches!(atom.res_name.as_str(), "DA " | "DC " | "DG " | "DT ") {
        let t_ch = initial_res_type.chars().nth(1).unwrap_or(' ');
        let e_ch = atom.element.as_str().chars().next().unwrap_or(' ');
        let n_ch = atom
            .name
            .as_str()
            .chars()
            .rfind(|&c| c != '\'')
            .unwrap_or(' ');
        format!("{t_ch}{e_ch}{n_ch}{:>4}{:>2}", atom.res_num, ch)
    } else {
        format!("{initial_res_type:<3}{:>4}{:>2}", atom.name.as_str(), ch)
    };
    TinyStr::from_str_trunc(&s)
}

impl Group {
    pub fn new(
        atom: &Atom,
        atom_id: usize,
        group_type: &str,
        override_res_type: Option<&str>,
    ) -> Self {
        let initial_res_type = atom.terminal.unwrap_or(atom.res_name.as_str());
        let label = format_group_label(atom, initial_res_type);
        let residue_type = TinyStr::from_str_trunc(override_res_type.unwrap_or(initial_res_type));

        Self {
            atom_id,
            atom_key: atom.key(),
            chain_id: atom.chain_id,
            res_num: atom.res_num,
            icode: atom.icode,
            is_hetatm: atom.is_hetatm,
            cysteine_bridge: atom.cysteine_bridge,
            group_type: TinyStr::from_str_trunc(group_type),
            type_id: u16::MAX,
            residue_type,
            label,
            center: Vec3::default(),
            charge: 0.0,
            model_pka: 0.0,
            model_pka_set: false,
            titratable: false,
            exclude_cys_from_results: false,
            pka_value: 0.0,
            intrinsic_pka: None,
            energy_volume: 0.0,
            num_volume: 0.0,
            energy_local: 0.0,
            num_local: 0.0,
            buried: 0.0,
            interaction_atoms_for_acids: Vec::new(),
            interaction_atoms_for_bases: Vec::new(),
            det_sidechain: Vec::new(),
            det_backbone: Vec::new(),
            det_coulomb: Vec::new(),
            covalently_coupled: Vec::new(),
            non_covalently_coupled: Vec::new(),
            coupled_titrating_label: None,
            common_charge_centre: false,
        }
    }

    #[inline]
    pub fn make_determinant(&self, value: f64) -> Determinant {
        Determinant {
            label: self.label,
            res_num: self.res_num,
            is_hetatm: self.is_hetatm,
            value,
        }
    }

    #[inline]
    pub fn use_in_calculations(&self) -> bool {
        self.titratable || (self.residue_type == "CYS" && !self.exclude_cys_from_results)
    }

    #[inline]
    pub fn get_interaction_atoms(&self, other: &Group, params: &Parameters) -> &[usize] {
        if params.base_list.contains(other.residue_type.as_str()) {
            &self.interaction_atoms_for_bases
        } else {
            &self.interaction_atoms_for_acids
        }
    }

    pub fn calculate_total_pka(&mut self) {
        if self.cysteine_bridge {
            self.pka_value = 99.99;
            return;
        }
        let mut pka = self.model_pka + self.energy_volume + self.energy_local;
        for d in &self.det_sidechain {
            pka += d.value;
        }
        for d in &self.det_backbone {
            pka += d.value;
        }
        for d in &self.det_coulomb {
            pka += d.value;
        }
        self.pka_value = pka;
    }

    pub fn calculate_intrinsic_pka(&mut self) -> f64 {
        let mut bb = 0.0;
        for d in &self.det_backbone {
            bb += d.value;
        }
        let mut sc = 0.0;
        for d in &self.det_sidechain {
            let lbl = d.label.as_str();
            let prefix = if lbl.len() >= 3 { &lbl[..3] } else { lbl };
            if !matches!(
                prefix,
                "ASP" | "GLU" | "LYS" | "ARG" | "HIS" | "CYS" | "TYR" | "C- " | "N+ "
            ) {
                sc += d.value;
            }
        }
        let ipka = self.model_pka + self.energy_volume + self.energy_local + bb + sc;
        self.intrinsic_pka = Some(ipka);
        ipka
    }

    pub fn calculate_folding_energy(&self, ph: f64, reference: &str) -> f64 {
        if !self.titratable {
            return 0.0;
        }
        const UNK_PKA_SCALING: f64 = -1.36;
        let mut ddg_neutral = 0.0;
        if reference == "neutral" && self.charge > 0.0 {
            let mut pka_prime = self.pka_value;
            for d in &self.det_coulomb {
                if d.value > 0.0 {
                    pka_prime -= d.value;
                }
            }
            ddg_neutral = UNK_PKA_SCALING * (pka_prime - self.model_pka);
        }
        let q_pro = (1.0 + 10.0_f64.powf(ph - self.pka_value)).log10();
        let q_mod = (1.0 + 10.0_f64.powf(ph - self.model_pka)).log10();
        let ddg_low = UNK_PKA_SCALING * (q_pro - q_mod);
        ddg_neutral + ddg_low
    }

    #[inline]
    pub fn calculate_charge(&self, ph: f64, unfolded: bool) -> f64 {
        let pka = if unfolded { self.model_pka } else { self.pka_value };
        let q_dpka = self.charge * (pka - ph);
        let conc_ratio = 10.0_f64.powf(q_dpka);
        self.charge * (conc_ratio / (1.0 + conc_ratio))
    }

    pub fn add_determinant(&mut self, det: Determinant, kind: usize) {
        let list = match kind {
            0 => &mut self.det_sidechain,
            1 => &mut self.det_backbone,
            _ => &mut self.det_coulomb,
        };
        for existing in list.iter_mut() {
            if existing.same_group(&det) {
                existing.value += det.value;
                return;
            }
        }
        list.push(det);
    }

    pub fn set_determinant(&mut self, det: Determinant, kind: usize) {
        let list = match kind {
            0 => &mut self.det_sidechain,
            1 => &mut self.det_backbone,
            _ => &mut self.det_coulomb,
        };
        for existing in list.iter_mut() {
            if existing.same_group(&det) {
                existing.value = det.value;
                return;
            }
        }
        list.push(det);
    }

    pub fn remove_determinants(&mut self, labels: &HashSet<TinyStr<16>>) {
        self.det_sidechain.retain(|d| !labels.contains(&d.label));
        self.det_backbone.retain(|d| !labels.contains(&d.label));
        self.det_coulomb.retain(|d| !labels.contains(&d.label));
    }

    pub fn clone_for_average(&self) -> Self {
        Self {
            atom_id: self.atom_id,
            atom_key: self.atom_key,
            chain_id: self.chain_id,
            res_num: self.res_num,
            icode: self.icode,
            is_hetatm: self.is_hetatm,
            cysteine_bridge: self.cysteine_bridge,
            group_type: self.group_type,
            type_id: self.type_id,
            residue_type: self.residue_type,
            label: self.label,
            center: self.center,
            charge: self.charge,
            model_pka: self.model_pka,
            model_pka_set: self.model_pka_set,
            titratable: self.titratable,
            exclude_cys_from_results: self.exclude_cys_from_results,
            pka_value: 0.0,
            intrinsic_pka: None,
            energy_volume: 0.0,
            num_volume: 0.0,
            energy_local: 0.0,
            num_local: 0.0,
            buried: 0.0,
            interaction_atoms_for_acids: Vec::new(),
            interaction_atoms_for_bases: Vec::new(),
            det_sidechain: Vec::new(),
            det_backbone: Vec::new(),
            det_coulomb: Vec::new(),
            covalently_coupled: self.covalently_coupled.clone(),
            non_covalently_coupled: self.non_covalently_coupled.clone(),
            coupled_titrating_label: self.coupled_titrating_label,
            common_charge_centre: self.common_charge_centre,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Conformation {
    pub name: String,
    pub atoms: Vec<Atom>,
    pub groups: Vec<Group>,
    pub chains: Vec<u8>,
    pub non_covalently_coupled_groups: bool,
}

impl Conformation {
    pub fn new(name: String) -> Self {
        Self {
            name,
            atoms: Vec::new(),
            groups: Vec::new(),
            chains: Vec::new(),
            non_covalently_coupled_groups: false,
        }
    }

    #[inline]
    pub fn add_atom(&mut self, atom: Atom) {
        if self.chains.last() != Some(&atom.chain_id) && !self.chains.contains(&atom.chain_id) {
            self.chains.push(atom.chain_id);
        }
        self.atoms.push(atom);
    }

    pub fn sort_atoms(&mut self) {
        let n = self.atoms.len();
        let mut order: Vec<(f64, usize)> = self
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (sort_atom_key(a), i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut old_to_new = vec![0usize; n];
        for (new_idx, &(_, old_idx)) in order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }

        // In-place cycle permutation avoids allocating Vec<Option<Atom>> + a second Vec<Atom>.
        let mut visited = vec![false; n];
        for i in 0..n {
            if visited[i] {
                continue;
            }
            let mut cur = i;
            while !visited[cur] {
                visited[cur] = true;
                let dst = old_to_new[cur];
                if !visited[dst] {
                    self.atoms.swap(i, dst);
                }
                cur = dst;
            }
        }
        for (new_idx, a) in self.atoms.iter_mut().enumerate() {
            a.numb = (new_idx + 1) as i32;
            for b in a.bonded.as_mut_slice() {
                *b = old_to_new[*b];
            }
        }

        for g in &mut self.groups {
            g.atom_id = old_to_new[g.atom_id];
            for ia in &mut g.interaction_atoms_for_acids {
                *ia = old_to_new[*ia];
            }
            for ib in &mut g.interaction_atoms_for_bases {
                *ib = old_to_new[*ib];
            }
        }
    }

    #[inline]
    pub fn is_atom_within_bond_distance(&self, a1: usize, a2: usize, max_bonds: usize) -> bool {
        self.bond_dist_rec(a1, a2, max_bonds, 1)
    }

    fn bond_dist_rec(&self, curr: usize, target: usize, max_bonds: usize, cur_bond: usize) -> bool {
        for &nb in self.atoms[curr].bonded.as_slice() {
            if nb == target {
                return true;
            }
            if max_bonds > cur_bond && self.bond_dist_rec(nb, target, max_bonds, cur_bond + 1) {
                return true;
            }
        }
        false
    }

    pub fn find_covalently_coupled_groups(&mut self, params: &Parameters) {
        let mut bonded_groups: Vec<usize> = Vec::with_capacity(8);
        for gi in 0..self.groups.len() {
            if !self.groups[gi].titratable {
                continue;
            }
            let orig_atom = self.groups[gi].atom_id;
            bonded_groups.clear();
            self.find_bonded_titratable_groups(
                orig_atom,
                usize::MAX,
                1,
                orig_atom,
                params.coupling_max_bonds,
                &mut bonded_groups,
            );
            let sybyl_i = self.atoms[orig_atom].sybyl_type;
            for &gj in &bonded_groups {
                if self.groups[gi].covalently_coupled.contains(&gj) {
                    continue;
                }
                let atom_j = self.groups[gj].atom_id;
                if self.atoms[atom_j].sybyl_type == sybyl_i {
                    self.groups[gi].covalently_coupled.push(gj);
                    if !self.groups[gj].covalently_coupled.contains(&gi) {
                        self.groups[gj].covalently_coupled.push(gi);
                    }
                }
            }
        }

        if params.common_charge_centre {
            let systems = self.get_coupled_systems(true);
            for sys in systems {
                let mut sum = Vec3::default();
                for &gid in &sys {
                    sum = sum.add(self.groups[gid].center);
                }
                let inv = 1.0 / (sys.len() as f64);
                let ccc = Vec3::new(sum.x * inv, sum.y * inv, sum.z * inv);
                for &gid in &sys {
                    self.groups[gid].center = ccc;
                    self.groups[gid].common_charge_centre = true;
                }
            }
        }
    }

    fn find_bonded_titratable_groups(
        &self,
        atom_idx: usize,
        prev_atom: usize,
        num_bonds: usize,
        orig_atom: usize,
        max_bonds: usize,
        out: &mut Vec<usize>,
    ) {
        for &nb in self.atoms[atom_idx].bonded.as_slice() {
            if nb == prev_atom || nb == orig_atom {
                continue;
            }
            if let Some(gid) = self.atoms[nb].group_id {
                if self.groups[gid].titratable && num_bonds <= max_bonds && !out.contains(&gid) {
                    out.push(gid);
                }
            }
            if num_bonds < max_bonds {
                self.find_bonded_titratable_groups(nb, atom_idx, num_bonds + 1, orig_atom, max_bonds, out);
            }
        }
    }

    pub fn get_coupled_systems(&self, covalent: bool) -> Vec<Vec<usize>> {
        let mut remaining: Vec<usize> = self
            .groups
            .iter()
            .enumerate()
            .filter_map(|(i, g)| {
                let has = if covalent {
                    !g.covalently_coupled.is_empty()
                } else {
                    !g.non_covalently_coupled.is_empty()
                };
                if has { Some(i) } else { None }
            })
            .collect();
        let mut visited = HashSet::new();
        let mut systems = Vec::new();
        while let Some(seed) = remaining.pop() {
            if visited.contains(&seed) {
                continue;
            }
            let mut stack = vec![seed];
            let mut sys = Vec::new();
            while let Some(curr) = stack.pop() {
                if !visited.insert(curr) {
                    continue;
                }
                sys.push(curr);
                let nbrs = if covalent {
                    &self.groups[curr].covalently_coupled
                } else {
                    &self.groups[curr].non_covalently_coupled
                };
                for &nb in nbrs {
                    if !visited.contains(&nb) {
                        stack.push(nb);
                    }
                }
            }
            sys.sort_unstable();
            systems.push(sys);
        }
        systems
    }
}

#[inline]
fn sort_atom_key(atom: &Atom) -> f64 {
    let ch_ord = atom.chain_id as f64;
    let mut key = ch_ord * 1e7 + (atom.res_num as f64) * 1000.0;
    if atom.name.len() > atom.element.len() {
        if let Some(&b) = atom.name.as_bytes().get(atom.element.len()) {
            key += b as f64;
        }
    }
    key
}

fn set_center_from_atoms(atoms: &[Atom], ids: &[usize]) -> Vec3 {
    if ids.is_empty() {
        return Vec3::default();
    }
    let mut sum = Vec3::default();
    for &id in ids {
        sum = sum.add(atoms[id].pos);
    }
    let inv = 1.0 / (ids.len() as f64);
    Vec3::new(sum.x * inv, sum.y * inv, sum.z * inv)
}

pub fn extract_groups(
    conf: &mut Conformation,
    params: &Parameters,
    titrate_only: Option<&[(String, i32, char)]>,
) {
    let n_initial = conf.atoms.len();
    for atom_idx in 0..n_initial {
        if conf.atoms[atom_idx].element == "H" {
            continue;
        }
        if let Some(mut group) = classify_atom_group(conf, atom_idx, params) {
            let gid = conf.groups.len();
            conf.atoms[atom_idx].group_id = Some(gid);
            setup_group(conf, &mut group, params, titrate_only);
            conf.groups.push(group);
        }
    }
}

fn classify_atom_group(
    conf: &mut Conformation,
    atom_idx: usize,
    params: &Parameters,
) -> Option<Group> {
    if !conf.atoms[atom_idx].is_hetatm {
        let atom = &conf.atoms[atom_idx];
        if atom.terminal == Some("N+") {
            return Some(Group::new(atom, atom_idx, "N+", None));
        }
        if atom.terminal == Some("C-") {
            return Some(Group::new(atom, atom_idx, "COO", None));
        }
        if atom.name == "N" && atom.res_name != "PRO" {
            return Some(Group::new(atom, atom_idx, "BBN", Some("BBN")));
        }
        if atom.name == "C" {
            let o_cnt = atom
                .bonded
                .iter()
                .filter(|&&b| conf.atoms[b].element == "O")
                .count();
            if o_cnt == 1 {
                return Some(Group::new(atom, atom_idx, "BBC", Some("BBC")));
            }
        }
        if let Some(mapped) = params.lookup_protein_group(atom.res_name.as_str(), atom.name.as_str())
        {
            return Some(Group::new(atom, atom_idx, mapped, None));
        }
        return None;
    }

    let res_trim = conf.atoms[atom_idx].res_name.as_str().trim();
    if params.ions.contains_key(res_trim) {
        let rt = TinyStr::<4>::from_str_trunc(res_trim);
        let atom = &conf.atoms[atom_idx];
        return Some(Group::new(atom, atom_idx, "ION", Some(rt.as_str())));
    }

    if params.ligand_typing == "groups" {
        protonate_atom(conf, atom_idx);
        let sybyl = conf.atoms[atom_idx].sybyl_type;
        let heavy_cnt = conf.atoms[atom_idx]
            .bonded
            .iter()
            .filter(|&&b| conf.atoms[b].element != "H")
            .count();

        let group_type: Option<&str> = match sybyl.as_str() {
            "N.ar" if heavy_cnt == 2 => Some("NAR"),
            "N.am" => Some("NAM"),
            "N.3" | "N.4" => match heavy_cnt {
                0 => Some("N30"),
                1 => Some("N31"),
                2 => Some("N32"),
                3 => Some("N33"),
                _ => None,
            },
            "N.1" => Some("N1"),
            "N.pl3" => {
                let mut c_count = 0;
                let mut c_idx = 0;
                for &b in conf.atoms[atom_idx].bonded.as_slice() {
                    if conf.atoms[b].element == "C" {
                        c_count += 1;
                        c_idx = b;
                    }
                }
                if c_count == 1 {
                    let c_ns = conf.atoms[c_idx]
                        .bonded
                        .iter()
                        .filter(|&&b| conf.atoms[b].element == "N")
                        .count();
                    if c_ns == 1 { Some("NP1") } else { None }
                } else {
                    None
                }
            }
            "C.2" => {
                let bonded_ns: Vec<usize> = conf.atoms[atom_idx]
                    .bonded
                    .iter()
                    .copied()
                    .filter(|&b| conf.atoms[b].element == "N")
                    .collect();
                let npls = bonded_ns
                    .iter()
                    .filter(|&&n| {
                        conf.atoms[n].sybyl_type == "N.pl3"
                            && conf.atoms[n]
                                .bonded
                                .iter()
                                .filter(|&&b| conf.atoms[b].element != "H")
                                .count()
                                == 1
                    })
                    .count();
                if npls == 2 {
                    let n_max2 = bonded_ns
                        .iter()
                        .filter(|&&n| {
                            conf.atoms[n]
                                .bonded
                                .iter()
                                .filter(|&&b| conf.atoms[b].element != "H")
                                .count()
                                < 3
                        })
                        .count();
                    if n_max2 == 2 {
                        Some("C2N")
                    } else if bonded_ns.len() == 3 {
                        Some("CG")
                    } else {
                        None
                    }
                } else {
                    let co2_os = conf.atoms[atom_idx]
                        .bonded
                        .iter()
                        .filter(|&&b| {
                            conf.atoms[b].element == "O"
                                && conf.atoms[b].sybyl_type.as_str().contains("O.co2")
                        })
                        .count();
                    if co2_os == 2 { Some("OCO") } else { None }
                }
            }
            "F" => Some("F"),
            "Cl" => Some("Cl"),
            "O.3" => {
                if heavy_cnt == 1 {
                    let p_cnt = conf.atoms[atom_idx]
                        .bonded
                        .iter()
                        .filter(|&&b| conf.atoms[b].element == "P")
                        .count();
                    if p_cnt == 1 { Some("OP") } else { Some("OH") }
                } else {
                    Some("O3")
                }
            }
            "O.2" => Some("O2"),
            "S.3" if heavy_cnt == 1 => Some("SH"),
            _ => None,
        };

        if let Some(gt) = group_type {
            let atom = &conf.atoms[atom_idx];
            return Some(Group::new(atom, atom_idx, gt, Some(gt)));
        }
    }
    None
}

fn setup_group(
    conf: &mut Conformation,
    group: &mut Group,
    params: &Parameters,
    titrate_only: Option<&[(String, i32, char)]>,
) {
    if params.bb_fast_setup && (group.group_type == "BBN" || group.group_type == "BBC") {
        group.type_id = if group.group_type == "BBN" {
            params.bbn_type_id
        } else {
            params.bbc_type_id
        };
        setup_group_atoms(conf, group);
        group.titratable = false;
        group.exclude_cys_from_results = false;
        return;
    }
    group.type_id = params.type_id(group.group_type.as_str());
    if let Some(&q) = params.charge.get(group.group_type.as_str()) {
        group.charge = q;
    }
    if let Some(&q) = params.ions.get(group.residue_type.as_str()) {
        group.charge = q;
    }

    setup_group_atoms(conf, group);

    group.titratable = false;
    if let Some(&mpka) = params.model_pkas.get(group.residue_type.as_str()) {
        if !group.model_pka_set {
            group.model_pka = mpka;
            if conf.atoms[group.atom_id].is_hetatm && !params.custom_model_pkas.is_empty() {
                let custom_key = format!(
                    "{}-{}",
                    conf.atoms[group.atom_id].res_name.as_str().trim(),
                    conf.atoms[group.atom_id].name.as_str().trim()
                );
                if let Some(&cpka) = params.custom_model_pkas.get(&custom_key) {
                    group.model_pka = cpka;
                }
            }
            group.model_pka_set = true;
        }
    }
    if group.model_pka_set && !group.cysteine_bridge {
        group.titratable = true;
    }
    group.exclude_cys_from_results = false;

    if let Some(list) = titrate_only {
        let a = &conf.atoms[group.atom_id];
        let ch = a.chain_char();
        if !list
            .iter()
            .any(|(c, r, ic)| c.len() == 1 && c.as_bytes()[0] == a.chain_id && *r == a.res_num && *ic == a.icode || (c.starts_with(ch) && *r == a.res_num && *ic == a.icode))
        {
            group.titratable = false;
            if group.residue_type == "CYS" {
                group.exclude_cys_from_results = true;
            }
        }
    }
}

#[inline]
fn bonded_of_elem(atoms: &[Atom], idx: usize, elem: &str) -> Vec<usize> {
    atoms[idx]
        .bonded
        .iter()
        .copied()
        .filter(|&b| atoms[b].element == elem)
        .collect()
}

fn set_interaction_atoms(
    conf: &mut Conformation,
    group: &mut Group,
    acids: Vec<usize>,
    bases: Vec<usize>,
) {
    let tid = group.type_id;
    for &a in acids.iter().chain(bases.iter()) {
        conf.atoms[a].group_type_id = tid;
    }
    group.interaction_atoms_for_acids = acids;
    group.interaction_atoms_for_bases = bases;
}

fn setup_group_atoms(conf: &mut Conformation, group: &mut Group) {
    let atom_idx = group.atom_id;
    let is_cterm = conf.atoms[atom_idx].terminal == Some("C-");

    if is_cterm {
        let carbons = bonded_of_elem(&conf.atoms, atom_idx, "C");
        if carbons.is_empty() {
            group.center = conf.atoms[atom_idx].pos;
        } else {
            let mut other_o = bonded_of_elem(&conf.atoms, carbons[0], "O");
            other_o.retain(|&o| o != atom_idx);
            let mut oxygens = vec![atom_idx];
            oxygens.extend(other_o);
            group.center = set_center_from_atoms(&conf.atoms, &oxygens);
            set_interaction_atoms(conf, group, oxygens.clone(), oxygens);
        }
        return;
    }

    match group.group_type.as_str() {
        "COO" | "OCO" => {
            let oxygens = bonded_of_elem(&conf.atoms, atom_idx, "O");
            if !oxygens.is_empty() {
                group.center = set_center_from_atoms(&conf.atoms, &oxygens);
            } else {
                group.center = conf.atoms[atom_idx].pos;
            }
            set_interaction_atoms(conf, group, oxygens.clone(), oxygens);
        }
        "HIS" => {
            let ring = is_ring_member(&conf.atoms, atom_idx);
            for &ra in &ring {
                protonate_atom(conf, ra);
            }
            if !ring.is_empty() {
                group.center = set_center_from_atoms(&conf.atoms, &ring);
            } else {
                group.center = conf.atoms[atom_idx].pos;
            }
            let nitrogens: Vec<usize> = ring
                .iter()
                .copied()
                .filter(|&ra| conf.atoms[ra].element == "N")
                .collect();
            let mut acids = Vec::with_capacity(4);
            for &n in &nitrogens {
                acids.extend(bonded_of_elem(&conf.atoms, n, "H"));
            }
            acids.extend_from_slice(&nitrogens);
            set_interaction_atoms(conf, group, acids, nitrogens);
        }
        "ARG" => {
            group.center = conf.atoms[atom_idx].pos;
            let nitrogens = bonded_of_elem(&conf.atoms, atom_idx, "N");
            for &n in &nitrogens {
                protonate_atom(conf, n);
            }
            let mut acids = Vec::with_capacity(8);
            acids.extend_from_slice(&nitrogens);
            for &n in &nitrogens {
                acids.extend(bonded_of_elem(&conf.atoms, n, "H"));
            }
            set_interaction_atoms(conf, group, acids, nitrogens);
        }
        "AMD" => {
            let oxy = bonded_of_elem(&conf.atoms, atom_idx, "O");
            let nit = bonded_of_elem(&conf.atoms, atom_idx, "N");
            if oxy.is_empty() || nit.is_empty() {
                group.center = conf.atoms[atom_idx].pos;
                return;
            }
            protonate_atom(conf, nit[0]);
            let hs = bonded_of_elem(&conf.atoms, nit[0], "H");
            let mut center_atoms = Vec::with_capacity(oxy.len() + nit.len());
            center_atoms.extend_from_slice(&oxy);
            center_atoms.extend_from_slice(&nit);
            group.center = set_center_from_atoms(&conf.atoms, &center_atoms);
            let mut acids = nit;
            acids.extend(hs);
            set_interaction_atoms(conf, group, acids, oxy);
        }
        "TRP" => {
            group.center = conf.atoms[atom_idx].pos;
            protonate_atom(conf, atom_idx);
            let mut acids = bonded_of_elem(&conf.atoms, atom_idx, "H");
            acids.push(atom_idx);
            set_interaction_atoms(conf, group, acids, vec![atom_idx]);
        }
        "BBN" | "NAR" | "NAM" | "OH" => {
            protonate_atom(conf, atom_idx);
            let mut hs = bonded_of_elem(&conf.atoms, atom_idx, "H");
            hs.push(atom_idx);
            group.center = conf.atoms[atom_idx].pos;
            set_interaction_atoms(conf, group, hs.clone(), hs);
        }
        "BBC" => {
            let oxy = bonded_of_elem(&conf.atoms, atom_idx, "O");
            group.center = conf.atoms[atom_idx].pos;
            set_interaction_atoms(conf, group, oxy.clone(), oxy);
        }
        "OP" => {
            protonate_atom(conf, atom_idx);
            group.center = conf.atoms[atom_idx].pos;
            set_interaction_atoms(conf, group, vec![atom_idx], vec![atom_idx]);
        }
        "CG" => {
            let nitrogens = bonded_of_elem(&conf.atoms, atom_idx, "N");
            group.center = conf.atoms[atom_idx].pos;
            let mut acids = Vec::with_capacity(8);
            for &n in &nitrogens {
                protonate_atom(conf, n);
                acids.extend(bonded_of_elem(&conf.atoms, n, "H"));
            }
            acids.extend_from_slice(&nitrogens);
            set_interaction_atoms(conf, group, acids, nitrogens);
        }
        "C2N" => {
            let nitrogens: Vec<usize> = bonded_of_elem(&conf.atoms, atom_idx, "N")
                .into_iter()
                .filter(|&n| {
                    conf.atoms[n]
                        .bonded
                        .iter()
                        .filter(|&&b| conf.atoms[b].element != "H")
                        .count()
                        == 1
                })
                .collect();
            group.center = conf.atoms[atom_idx].pos;
            let mut acids = Vec::with_capacity(6);
            for &n in &nitrogens {
                protonate_atom(conf, n);
                acids.extend(bonded_of_elem(&conf.atoms, n, "H"));
            }
            acids.extend_from_slice(&nitrogens);
            set_interaction_atoms(conf, group, acids, nitrogens);
        }
        "N30" | "N31" | "N32" | "N33" | "NP1" => {
            protonate_atom(conf, atom_idx);
            let mut acids = bonded_of_elem(&conf.atoms, atom_idx, "H");
            acids.push(atom_idx);
            group.center = conf.atoms[atom_idx].pos;
            set_interaction_atoms(conf, group, acids, vec![atom_idx]);
        }
        _ => {
            group.center = conf.atoms[atom_idx].pos;
            set_interaction_atoms(conf, group, vec![atom_idx], vec![atom_idx]);
        }
    }
}

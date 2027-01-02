//! PDB reader reproducing fpocket 4.0 `rpdb_open` + `rpdb_read` semantics
//! (fgets chunking of 81 characters, stale buffer bytes, alt-loc and HETATM
//! filtering, element guessing) without any external dependency.

use crate::cfmt::{atof, atoi, Fix};
use crate::params::Params;
use crate::tables::*;

#[derive(Clone, Debug, Default)]
pub struct Atom {
    pub rec: Fix<7>,
    pub id: i32,
    pub name: Fix<5>,
    pub alt_loc: u8,
    pub res_name: Fix<8>,
    pub chain: Fix<16>,
    pub res_id: i32,
    pub insert: u8,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub occupancy: f32,
    pub bfactor: f32,
    pub symbol: Fix<3>,
    pub charge: i32,
    pub mass: f32,
    pub radius: f32,
    pub electroneg: f32,
    // mutable per-atom outputs of the ASA step
    pub a0: f32,
    pub d_a: f32,
    pub abpa: i32,
    pub abpa_prob: f32,
}

impl Atom {
    #[inline]
    pub fn is_h(&self) -> bool {
        self.symbol.as_bytes() == b"H"
    }
    #[inline]
    pub fn starts_with_h(&self) -> bool {
        self.symbol.b[0] == b'H'
    }
}

#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub atoms: Vec<Atom>,
    /// indices of HETATM records stored in `lhetatm`
    pub hetatm: Vec<usize>,
    pub natoms_h: usize,
    pub avg_bfactor: f32,
    pub xlig: Vec<[f32; 3]>,
}

/// Emulates repeated `fgets(buf, 82, f)` calls on a persistent buffer.
pub struct Fgets<'a> {
    data: &'a [u8],
    pos: usize,
    pub buf: [u8; 96],
    pub len: usize,
}

impl<'a> Fgets<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Fgets {
            data,
            pos: 0,
            buf: [0u8; 96],
            len: 0,
        }
    }
    pub fn next_line(&mut self) -> bool {
        if self.pos >= self.data.len() {
            return false;
        }
        let rem = &self.data[self.pos..];
        let max = 81.min(rem.len());
        let slice = &rem[..max];
        let n = match slice.iter().position(|&c| c == b'\n') {
            Some(idx) => idx + 1,
            None => max,
        };
        self.buf[..n].copy_from_slice(&slice[..n]);
        self.buf[n] = 0;
        self.pos += n;
        // strlen semantics (embedded NUL bytes)
        self.len = self.buf[..n].iter().position(|&c| c == 0).unwrap_or(n);
        true
    }
    #[inline]
    pub fn starts(&self, p: &[u8]) -> bool {
        self.buf.len() >= p.len() && &self.buf[..p.len()] == p
    }
    /// NUL-terminated view of buf[a..b] where buf[b] is temporarily NUL.
    #[inline]
    pub fn field(&self, a: usize, b: usize) -> &[u8] {
        let s = &self.buf[a..b];
        let e = s.iter().position(|&c| c == 0).unwrap_or(s.len());
        &s[..e]
    }
}

fn extract_coords(l: &Fgets) -> (f32, f32, f32) {
    (
        atof(l.field(30, 38)) as f32,
        atof(l.field(38, 46)) as f32,
        atof(l.field(46, 54)) as f32,
    )
}

fn extract_resname(l: &Fgets) -> Fix<8> {
    let mut r: Fix<8> = Fix::default();
    r.strncpy(&l.buf[17..], 4);
    r.b[4] = 0;
    r.str_trim();
    r
}

fn extract_resnum(l: &Fgets) -> i32 {
    atoi(l.field(22, 26))
}

fn guess_element(aname: &Fix<5>, res_name: &Fix<8>) -> Fix<3> {
    let tmp = aname.as_bytes();
    let ptmp: &[u8] = if !tmp.is_empty() && tmp[0].is_ascii_digit() {
        &tmp[1..]
    } else {
        tmp
    };
    let mut el: Fix<3> = Fix::default();
    let res = res_name.as_bytes();
    if in_std_res(res) {
        if is_valid_prot_element(ptmp) {
            el.b[0] = ptmp[0];
            return el;
        }
    } else if in_nucl_acid(res) {
        if is_valid_nucl_acid_element(ptmp) {
            el.b[0] = ptmp[0];
            return el;
        }
    } else if is_valid_element(ptmp) {
        let n = ptmp.len().min(2);
        el.b[..n].copy_from_slice(&ptmp[..n]);
        return el;
    }
    el.b[0] = ptmp.first().copied().unwrap_or(0);
    el.b[1] = if ptmp.is_empty() {
        0
    } else {
        ptmp.get(1).copied().unwrap_or(0)
    };
    el.b[2] = 0;
    el
}

fn extract_atom(l: &Fgets) -> Atom {
    let mut a = Atom::default();
    a.rec.strncpy(&l.buf[..], 6);
    a.id = atoi(l.field(6, 11));
    a.name.strncpy(&l.buf[12..], 4);
    a.name.b[4] = 0;
    a.name.str_trim();
    a.alt_loc = l.buf[16];
    a.res_name = extract_resname(l);
    a.chain.b[0] = l.buf[21];
    a.chain.b[1] = 0;
    a.res_id = atoi(l.field(22, 26));
    a.insert = l.buf[26];
    let (x, y, z) = extract_coords(l);
    a.x = x;
    a.y = y;
    a.z = z;
    a.occupancy = atof(l.field(54, 60)) as f32;
    a.bfactor = atof(l.field(60, 66)) as f32;
    let rlen = l.len;
    if rlen >= 77 {
        a.symbol.strncpy(&l.buf[76..], 2);
        a.symbol.b[2] = 0;
        a.symbol.str_trim();
        if a.symbol.len() < 1 {
            a.symbol = guess_element(&a.name, &a.res_name);
        }
    } else {
        a.symbol = guess_element(&a.name, &a.res_name);
    }
    a.symbol.str_trim();
    if rlen >= 79 {
        if (l.buf[78] == b' ' && l.buf[79] == b' ') || l.buf[78] == b'\n' {
            a.charge = 0;
        } else {
            let buf = [l.buf[78], l.buf[79], 0];
            a.charge = atoi(&buf[..2]);
        }
    } else {
        a.charge = 0;
    }
    let s = a.symbol.as_bytes();
    a.mass = pte_mass(s);
    a.radius = pte_vdw(s);
    a.electroneg = pte_eneg(s);
    a
}

#[inline]
pub(crate) fn chain_kept(p: &Params, c: u8) -> bool {
    // fpocket `chains_to_delete` returns 1 when the chain is to be processed
    let hit = p.chain_delete.iter().any(|&x| x == c);
    if !p.chain_is_kept {
        !hit
    } else {
        hit
    }
}

#[inline]
pub(crate) fn is_ligand_chain(p: &Params, c: u8) -> bool {
    p.chain_as_ligand.iter().any(|&x| x == c)
}

pub(crate) fn not_water(res: &[u8]) -> bool {
    !strncmp3_eq(res, b"HOH") && !strncmp3_eq(res, b"WAT") && !strncmp3_eq(res, b"TIP")
}

fn xlig_match(p: &Params, chain: u8, resn: i32, resb: &Fix<8>) -> bool {
    chain == p.xlig_chain
        && resn == p.xlig_resnumber
        && p.xlig_resname[0] == resb.b[0]
        && p.xlig_resname[1] == resb.b[1]
        && p.xlig_resname[2] == resb.b[2]
}

/// Parse both receptor-only (`pdb`) and with-ligand (`wlig`) views in a single pass
/// when no MODEL selection, explicit ligand, or chain_as_ligand is active.
pub fn read_pdb_pair(data: &[u8], p: &Params) -> Option<(Structure, Structure)> {
    if p.model_number == 0 && p.xlig_resnumber == -1 && p.chain_as_ligand[0] == 0 {
        let mut s_nolig = Structure::default();
        let mut s_wlig = Structure::default();
        let est = data.len() / 80;
        s_nolig.atoms.reserve(est);
        s_wlig.atoms.reserve(est);
        let mut l = Fgets::new(data);
        let (mut tx, mut ty, mut tz) = (0f32, 0f32, 0f32);
        while l.next_line() {
            let b0 = l.buf[0];
            if b0 == b'A' && l.starts(b"ATOM ") {
                let c21 = l.buf[21];
                if chain_kept(p, c21) {
                    let c = extract_coords(&l);
                    tx = c.0;
                    ty = c.1;
                    tz = c.2;
                }
                if (l.buf[16] == b' ' || l.buf[16] == b'A')
                    && tx < 9990.0
                    && ty < 9990.0
                    && tz < 9990.0
                {
                    if chain_kept(p, c21) {
                        let a = extract_atom(&l);
                        s_nolig.atoms.push(a.clone());
                        s_wlig.atoms.push(a);
                    }
                }
            } else if b0 == b'H' && l.starts(b"HETATM") {
                let c21 = l.buf[21];
                if chain_kept(p, c21) {
                    let c = extract_coords(&l);
                    tx = c.0;
                    ty = c.1;
                    tz = c.2;
                }
                if (l.buf[16] == b' ' || l.buf[16] == b'A')
                    && tx < 9990.0
                    && ty < 9990.0
                    && tz < 9990.0
                {
                    if chain_kept(p, c21) {
                        let resb = extract_resname(&l);
                        let rb = resb.as_bytes();
                        let kept_h = kept_hetatm_bytes(&resb.b[..3]);
                        let keep_w = not_water(rb) || kept_h;
                        if keep_w {
                            let a = extract_atom(&l);
                            if kept_h {
                                let idx = s_nolig.atoms.len();
                                s_nolig.atoms.push(a.clone());
                                s_nolig.hetatm.push(idx);
                            }
                            let idx_w = s_wlig.atoms.len();
                            s_wlig.atoms.push(a);
                            s_wlig.hetatm.push(idx_w);
                        }
                    }
                }
            } else if b0 == b'E' && l.starts(b"END") {
                break;
            }
        }
        if s_nolig.atoms.is_empty() || s_wlig.atoms.is_empty() {
            return None;
        }
        finalize(&mut s_nolig, 0, Vec::new());
        finalize(&mut s_wlig, 0, Vec::new());
        return Some((s_nolig, s_wlig));
    }
    let a = read_pdb(data, false, p)?;
    let b = read_pdb(data, true, p)?;
    Some((a, b))
}

/// Parse a PDB file the way fpocket does. `keep_lig` selects between the
/// receptor-only view (`pdb`) and the view keeping all non-water HETATM
/// (`pdb_w_lig`). Returns None when no atom is read.
pub fn read_pdb(data: &[u8], keep_lig: bool, p: &Params) -> Option<Structure> {
    let model_number = p.model_number;
    // Fast single-pass path when no MODEL selection, no explicit ligand, and
    // no chain_as_ligand are active (default fpocket invocation).
    if model_number == 0 && p.xlig_resnumber == -1 && p.chain_as_ligand[0] == 0 {
        let mut s = Structure::default();
        s.atoms.reserve(data.len() / 80);
        let mut l = Fgets::new(data);
        let (mut tx, mut ty, mut tz) = (0f32, 0f32, 0f32);
        while l.next_line() {
            let b0 = l.buf[0];
            if b0 == b'A' && l.starts(b"ATOM ") {
                let c21 = l.buf[21];
                if chain_kept(p, c21) {
                    let c = extract_coords(&l);
                    tx = c.0;
                    ty = c.1;
                    tz = c.2;
                }
                if (l.buf[16] == b' ' || l.buf[16] == b'A')
                    && tx < 9990.0
                    && ty < 9990.0
                    && tz < 9990.0
                {
                    if chain_kept(p, c21) {
                        s.atoms.push(extract_atom(&l));
                    }
                }
            } else if b0 == b'H' && l.starts(b"HETATM") {
                let c21 = l.buf[21];
                if chain_kept(p, c21) {
                    let c = extract_coords(&l);
                    tx = c.0;
                    ty = c.1;
                    tz = c.2;
                }
                if (l.buf[16] == b' ' || l.buf[16] == b'A')
                    && tx < 9990.0
                    && ty < 9990.0
                    && tz < 9990.0
                {
                    if chain_kept(p, c21) {
                        let resb = extract_resname(&l);
                        let rb = resb.as_bytes();
                        if (keep_lig && not_water(rb)) || kept_hetatm_bytes(&resb.b[..3]) {
                            let idx = s.atoms.len();
                            s.atoms.push(extract_atom(&l));
                            s.hetatm.push(idx);
                        }
                    }
                }
            } else if b0 == b'E' && l.starts(b"END") {
                break;
            }
        }
        if s.atoms.is_empty() {
            return None;
        }
        finalize(&mut s, 0, Vec::new());
        return Some(s);
    }
    // ---- rpdb_open: model flag and explicit-ligand count ----
    let mut model_flag = false;
    if model_number > 0 {
        let mut l = Fgets::new(data);
        while l.next_line() {
            if l.starts(b"MODEL") {
                model_flag = true;
            }
        }
    }
    let mut n_xlig = 0usize;
    let mut natoms_open = 0usize;
    {
        let mut l = Fgets::new(data);
        let mut cur_model = 0;
        let mut model_read = false;
        let (mut x, mut y, mut z) = (0f32, 0f32, 0f32);
        let mut resnbuf = 0;
        let mut resb: Fix<8> = Fix::default();
        while l.next_line() {
            if l.starts(b"MODEL") && model_number > 0 && model_flag {
                cur_model += 1;
                if cur_model == model_number {
                    model_read = true;
                }
            }
            if !model_flag || model_read {
                let c21 = l.buf[21];
                if l.starts(b"ATOM ") && !is_ligand_chain(p, c21) {
                    if chain_kept(p, c21) {
                        resb = extract_resname(&l);
                        let c = extract_coords(&l);
                        x = c.0;
                        y = c.1;
                        z = c.2;
                        resnbuf = extract_resnum(&l);
                    }
                    if (l.buf[16] == b' ' || l.buf[16] == b'A')
                        && x < 9990.0
                        && y < 9990.0
                        && z < 9990.0
                    {
                        if chain_kept(p, c21) {
                            natoms_open += 1;
                        }
                        if p.xlig_resnumber > -1 && xlig_match(p, c21, resnbuf, &resb) {
                            n_xlig += 1;
                        }
                    }
                } else if l.starts(b"HETATM") || (l.starts(b"ATOM ") && is_ligand_chain(p, c21)) {
                    if chain_kept(p, c21) {
                        let c = extract_coords(&l);
                        x = c.0;
                        y = c.1;
                        z = c.2;
                        resnbuf = extract_resnum(&l);
                    }
                    if (l.buf[16] == b' ' || l.buf[16] == b'A')
                        && x < 9990.0
                        && y < 9990.0
                        && z < 9990.0
                    {
                        if chain_kept(p, c21) {
                            resb = extract_resname(&l);
                            let rb = resb.as_bytes();
                            if (keep_lig && not_water(rb)) || (keep_lig && is_ligand_chain(p, c21))
                            {
                                natoms_open += 1;
                            } else if !is_ligand_chain(p, c21) && kept_hetatm_bytes(&resb.b[..3]) {
                                natoms_open += 1;
                            }
                        }
                        if p.xlig_resnumber > -1 && xlig_match(p, c21, resnbuf, &resb) {
                            n_xlig += 1;
                        }
                        if is_ligand_chain(p, c21) {
                            n_xlig += 1;
                        }
                    }
                } else if model_read && l.starts(b"ENDMDL") {
                    model_read = false;
                } else if !model_flag && l.starts(b"END") {
                    break;
                }
            }
        }
    }
    if natoms_open == 0 {
        return None;
    }
    // ---- rpdb_read ----
    let mut s = Structure::default();
    s.atoms.reserve(natoms_open);
    let mut xlig_filled: Vec<[f32; 3]> = Vec::new();
    let mut l = Fgets::new(data);
    let mut cur_model = 0;
    let mut model_read = false;
    let (mut tx, mut ty, mut tz) = (0f32, 0f32, 0f32);
    let mut resb: Fix<8> = Fix::default();
    let mut resnbuf = 0;
    while l.next_line() {
        if l.starts(b"MODEL") && model_number > 0 && model_flag {
            cur_model += 1;
            if cur_model == model_number {
                model_read = true;
            }
        }
        if !model_flag || model_read {
            let c21 = l.buf[21];
            if l.starts(b"ATOM ") && !is_ligand_chain(p, c21) {
                if chain_kept(p, c21) {
                    let c = extract_coords(&l);
                    tx = c.0;
                    ty = c.1;
                    tz = c.2;
                }
                if (l.buf[16] == b' ' || l.buf[16] == b'A')
                    && tx < 9990.0
                    && ty < 9990.0
                    && tz < 9990.0
                {
                    if chain_kept(p, c21) {
                        resb = extract_resname(&l);
                        resnbuf = extract_resnum(&l);
                    }
                    if n_xlig > 0 && xlig_match(p, c21, resnbuf, &resb) {
                        let c = extract_coords(&l);
                        xlig_filled.push([c.0, c.1, c.2]);
                    }
                    if is_ligand_chain(p, c21) {
                        let c = extract_coords(&l);
                        xlig_filled.push([c.0, c.1, c.2]);
                    }
                    if chain_kept(p, c21) {
                        s.atoms.push(extract_atom(&l));
                    }
                }
            } else if l.starts(b"HETATM") || (l.starts(b"ATOM ") && is_ligand_chain(p, c21)) {
                if chain_kept(p, c21) {
                    let c = extract_coords(&l);
                    tx = c.0;
                    ty = c.1;
                    tz = c.2;
                }
                if (l.buf[16] == b' ' || l.buf[16] == b'A')
                    && tx < 9990.0
                    && ty < 9990.0
                    && tz < 9990.0
                {
                    if chain_kept(p, c21) {
                        resb = extract_resname(&l);
                        resnbuf = extract_resnum(&l);
                    }
                    if n_xlig > 0 && xlig_match(p, c21, resnbuf, &resb) {
                        let c = extract_coords(&l);
                        xlig_filled.push([c.0, c.1, c.2]);
                    }
                    if is_ligand_chain(p, c21) {
                        let c = extract_coords(&l);
                        xlig_filled.push([c.0, c.1, c.2]);
                    }
                    if chain_kept(p, c21) {
                        let rb = resb.as_bytes();
                        if (keep_lig && not_water(rb)) || (keep_lig && is_ligand_chain(p, c21)) {
                            let idx = s.atoms.len();
                            s.atoms.push(extract_atom(&l));
                            s.hetatm.push(idx);
                        } else if !is_ligand_chain(p, c21) && kept_hetatm_bytes(&resb.b[..3]) {
                            let idx = s.atoms.len();
                            s.atoms.push(extract_atom(&l));
                            s.hetatm.push(idx);
                        }
                    }
                }
            } else if model_read && l.starts(b"ENDMDL") {
                model_read = false;
            } else if !model_flag && l.starts(b"END") {
                break;
            }
        }
    }
    finalize(&mut s, n_xlig, xlig_filled);
    Some(s)
}

pub fn finalize(s: &mut Structure, n_xlig: usize, mut xlig_filled: Vec<[f32; 3]>) {
    let mut sum = 0f32;
    for a in s.atoms.iter() {
        sum += a.bfactor;
    }
    let nh = s.atoms.iter().filter(|a| a.is_h()).count();
    s.natoms_h = nh;
    s.avg_bfactor = sum / ((s.atoms.len() - nh) as f32);
    xlig_filled.resize(n_xlig, [0.0, 0.0, 0.0]);
    s.xlig = xlig_filled;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_struct_eq(a: &Structure, b: &Structure) {
        assert_eq!(a.atoms.len(), b.atoms.len());
        assert_eq!(a.hetatm, b.hetatm);
        assert_eq!(a.natoms_h, b.natoms_h);
        assert_eq!(a.avg_bfactor.to_bits(), b.avg_bfactor.to_bits());
        assert_eq!(a.xlig, b.xlig);
        for (x, y) in a.atoms.iter().zip(b.atoms.iter()) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.name.as_bytes(), y.name.as_bytes());
            assert_eq!(x.res_name.as_bytes(), y.res_name.as_bytes());
            assert_eq!(x.chain.as_bytes(), y.chain.as_bytes());
            assert_eq!(x.res_id, y.res_id);
            assert_eq!(x.x.to_bits(), y.x.to_bits());
            assert_eq!(x.y.to_bits(), y.y.to_bits());
            assert_eq!(x.z.to_bits(), y.z.to_bits());
            assert_eq!(x.bfactor.to_bits(), y.bfactor.to_bits());
            assert_eq!(x.radius.to_bits(), y.radius.to_bits());
            assert_eq!(x.electroneg.to_bits(), y.electroneg.to_bits());
        }
    }

    #[test]
    fn read_pdb_pair_matches_separate_reads() {
        let sample = concat!(
            "MODEL        1\n",
            "ATOM      1  N   ALA A   1      11.104  13.207   2.100  1.00 20.00           N  \n",
            "ATOM      2  CA  ALA A   1      12.560  13.207   2.100  1.00 21.00           C  \n",
            "ATOM      3  H   ALA A   1      10.500  13.207   2.100  1.00 10.00           H  \n",
            "HETATM    4  FE  HEM A 200      15.000  15.000   5.000  1.00 15.00          FE  \n",
            "HETATM    5  C1  LIG A 300      18.000  18.000   6.000  1.00 30.00           C  \n",
            "HETATM    6  O   HOH A 400      20.000  20.000   7.000  1.00 40.00           O  \n",
            "ENDMDL\n",
            "MODEL        2\n",
            "ATOM      7  CA  GLY A   1      99.000  99.000  99.000  1.00 10.00           C  \n",
            "ENDMDL\n",
            "END\n",
        );
        let p = Params::default();
        let (no_lig, with_lig) = read_pdb_pair(sample.as_bytes(), &p).unwrap();
        let ref_no = read_pdb(sample.as_bytes(), false, &p).unwrap();
        let ref_yes = read_pdb(sample.as_bytes(), true, &p).unwrap();
        assert_struct_eq(&no_lig, &ref_no);
        assert_struct_eq(&with_lig, &ref_yes);
        assert!(with_lig.atoms.len() > no_lig.atoms.len());
    }
}

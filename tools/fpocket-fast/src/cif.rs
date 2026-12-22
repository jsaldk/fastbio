//! mmCIF reader reproducing fpocket 4.0's `read_mmcif` on top of its bundled
//! pdbx reader: chain = label_asym_id (first 2 chars), residue number =
//! label_seq_id ('.' -> 0), atom serial = row index + 1, radii from the
//! reader's own element table, first row's alt-loc dropped.

use crate::cfmt::{atof, atoi, Fix};
use crate::params::Params;
use crate::pdb::{chain_kept, finalize, is_ligand_chain, not_water, Atom, Structure};
use crate::tables::*;

struct Row<'a> {
    f: Vec<&'a [u8]>,
}

struct Cols {
    group: Option<usize>,
    symbol: Option<usize>,
    atom: Option<usize>,
    alt: Option<usize>,
    comp: Option<usize>,
    asym: Option<usize>,
    seq: Option<usize>,
    ins: Option<usize>,
    x: Option<usize>,
    y: Option<usize>,
    z: Option<usize>,
    occ: Option<usize>,
    b: Option<usize>,
    charge: Option<usize>,
    auth_seq: Option<usize>,
    auth_asym: Option<usize>,
    model: Option<usize>,
}

fn unquote(t: &[u8]) -> &[u8] {
    if t.len() >= 2
        && ((t[0] == b'"' && t[t.len() - 1] == b'"') || (t[0] == b'\'' && t[t.len() - 1] == b'\''))
    {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

/// Tokenise one line, honouring quotes that open at a token boundary.
fn tokens<'a>(line: &'a [u8], out: &mut Vec<&'a [u8]>) {
    let mut i = 0;
    let n = line.len();
    while i < n {
        while i < n && line[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let q = line[i];
        if q == b'"' || q == b'\'' {
            let mut j = i + 1;
            while j < n && !(line[j] == q && (j + 1 == n || line[j + 1].is_ascii_whitespace())) {
                j += 1;
            }
            out.push(&line[i + 1..j.min(n)]);
            i = j + 1;
        } else {
            let s = i;
            while i < n && !line[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(unquote(&line[s..i]));
        }
    }
}

fn atom_site<'a>(data: &'a [u8]) -> Option<(Cols, Vec<Row<'a>>)> {
    let lines: Vec<&[u8]> = data
        .split(|&c| c == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
        .collect();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].starts_with(b"_atom_site.") {
            break;
        }
        i += 1;
    }
    if i == lines.len() {
        return None;
    }
    let mut names: Vec<&[u8]> = Vec::new();
    while i < lines.len() && lines[i].starts_with(b"_atom_site.") {
        let l = &lines[i][b"_atom_site.".len()..];
        let end = l
            .iter()
            .position(|c| c.is_ascii_whitespace())
            .unwrap_or(l.len());
        names.push(&l[..end]);
        i += 1;
    }
    let col = |n: &str| names.iter().position(|x| *x == n.as_bytes());
    let cols = Cols {
        group: col("group_PDB"),
        symbol: col("type_symbol"),
        atom: col("label_atom_id").or(col("auth_atom_id")),
        alt: col("label_alt_id"),
        comp: col("label_comp_id").or(col("auth_comp_id")),
        asym: col("label_asym_id").or(col("auth_asym_id")),
        seq: col("label_seq_id"),
        ins: col("pdbx_PDB_ins_code"),
        x: col("Cartn_x"),
        y: col("Cartn_y"),
        z: col("Cartn_z"),
        occ: col("occupancy"),
        b: col("B_iso_or_equiv"),
        charge: col("pdbx_formal_charge"),
        auth_seq: col("auth_seq_id"),
        auth_asym: col("auth_asym_id"),
        model: col("pdbx_PDB_model_num"),
    };
    let nc = names.len();
    let mut rows = Vec::new();
    let mut cur: Vec<&[u8]> = Vec::with_capacity(nc);
    while i < lines.len() {
        let l = lines[i];
        if l.starts_with(b"#")
            || l.starts_with(b"loop_")
            || l.starts_with(b"_")
            || l.starts_with(b"data_")
        {
            break;
        }
        tokens(l, &mut cur);
        while cur.len() >= nc {
            let rest = cur.split_off(nc);
            rows.push(Row {
                f: std::mem::replace(&mut cur, rest),
            });
        }
        i += 1;
    }
    Some((cols, rows))
}

fn get<'a>(r: &Row<'a>, c: Option<usize>) -> &'a [u8] {
    c.and_then(|k| r.f.get(k).copied()).unwrap_or(b"")
}

fn is_null(v: &[u8]) -> bool {
    v == b"." || v == b"?"
}

pub fn read_cif(data: &[u8], keep_lig: bool, p: &Params) -> Option<Structure> {
    let (c, rows) = atom_site(data)?;
    let model = if p.model_number == 0 {
        1
    } else {
        p.model_number
    };
    let mut s = Structure::default();
    let mut n_xlig = 0usize;
    let mut xlig_filled: Vec<[f32; 3]> = Vec::new();
    let xres = |r: &[u8]| {
        p.xlig_resname[0] == r.first().copied().unwrap_or(0)
            && p.xlig_resname[1] == r.get(1).copied().unwrap_or(0)
            && p.xlig_resname[2] == r.get(2).copied().unwrap_or(0)
    };
    for (i, r) in rows.iter().enumerate() {
        let group = get(r, c.group);
        let mut alt = if i == 0 {
            0u8
        } else {
            get(r, c.alt).first().copied().unwrap_or(0)
        };
        if alt == b'.' || alt == 0 {
            alt = b' ';
        }
        let mdl = if c.model.is_some() {
            atoi(get(r, c.model))
        } else {
            1
        };
        let asym = get(r, c.asym);
        let ch = asym.first().copied().unwrap_or(0);
        let comp = get(r, c.comp);
        let seq = get(r, c.seq);
        let resid = if is_null(seq) { 0 } else { atoi(seq) };
        let auth_ch = get(r, c.auth_asym).first().copied().unwrap_or(0);
        let auth_seq = atoi(get(r, c.auth_seq));
        let xyz = [
            atof(get(r, c.x)) as f32,
            atof(get(r, c.y)) as f32,
            atof(get(r, c.z)) as f32,
        ];
        let is_atom = group.starts_with(b"ATOM");
        let is_het = group.starts_with(b"HETATM");
        let lig_chain = is_ligand_chain(p, ch);
        let make = |rec: &[u8]| -> Atom {
            let mut a = Atom::default();
            a.rec = Fix::from_bytes(&rec[..rec.len().min(6)]);
            a.id = (i + 1) as i32;
            let nm = get(r, c.atom);
            a.name = Fix::from_bytes(&nm[..nm.len().min(4)]);
            a.alt_loc = alt;
            a.res_name = Fix::from_bytes(&comp[..comp.len().min(7)]);
            a.chain = Fix::from_bytes(&asym[..asym.len().min(2)]);
            a.res_id = resid;
            let ins = get(r, c.ins);
            a.insert = if is_null(ins) {
                0
            } else {
                ins.first().copied().unwrap_or(0)
            };
            a.x = xyz[0];
            a.y = xyz[1];
            a.z = xyz[2];
            a.occupancy = atof(get(r, c.occ)) as f32;
            a.bfactor = atof(get(r, c.b)) as f32;
            let z = atomic_number(get(r, c.symbol));
            a.symbol = Fix::from_bytes(PTE_SYMBOL[z]);
            let q = get(r, c.charge);
            a.charge = if is_null(q) { 0 } else { atoi(q) };
            a.mass = PTE_MASS[z];
            a.radius = PDBX_RVDW[z];
            a.electroneg = PTE_ENEG[z];
            a
        };
        if mdl == model && is_atom && !lig_chain {
            let hit = (ch == p.xlig_chain && resid == p.xlig_resnumber && xres(comp))
                || (auth_ch == p.xlig_chain && auth_seq == p.xlig_resnumber && xres(comp));
            let ok_count = alt == b' ' || alt == b'A';
            if ok_count && p.xlig_resnumber > -1 && hit {
                n_xlig += 1;
            }
            if alt == b' ' || alt == b'A' || alt == b'1' {
                if n_xlig > 0 && hit {
                    xlig_filled.push(xyz);
                }
                if chain_kept(p, ch) {
                    s.atoms.push(make(group));
                }
            }
        } else if mdl == model && (is_het || (is_atom && lig_chain)) {
            if alt == b' ' || alt == b'A' || alt == b'1' {
                let hit = (ch == p.xlig_chain && resid == p.xlig_resnumber && xres(comp))
                    || (auth_ch == p.xlig_chain && auth_seq == p.xlig_resnumber && xres(comp));
                if p.xlig_resnumber > -1 && hit {
                    n_xlig += 1;
                }
                if lig_chain {
                    n_xlig += 1;
                }
                if hit && n_xlig > 0 {
                    xlig_filled.push(xyz);
                }
                if lig_chain {
                    xlig_filled.push(xyz);
                }
                if chain_kept(p, ch) {
                    if (keep_lig && not_water(comp)) || (keep_lig && lig_chain) {
                        s.hetatm.push(s.atoms.len());
                        s.atoms.push(make(group));
                    } else if !lig_chain && kept_hetatm_bytes(&comp[..comp.len().min(3)]) {
                        s.hetatm.push(s.atoms.len());
                        s.atoms.push(make(group));
                    }
                }
            }
        }
    }
    if s.atoms.is_empty() {
        return None;
    }
    finalize(&mut s, n_xlig, xlig_filled);
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_CIF: &str = "\
data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 ? 10.0 20.0 30.0 1.0 10.0 ? 101 X 1
ATOM 2 C CA . ALA A 1 ? 40.0 50.0 60.0 1.0 10.0 ? 101 X 2
ATOM 3 C CA . ALA B 1 ? 70.0 80.0 90.0 1.0 10.0 ? 1 Y 1
ATOM 4 C CA . ALA B 1 ? 100.0 110.0 120.0 1.0 10.0 ? 1 Y 2
";

    fn parse_str(s: &str, p: &Params) -> Structure {
        read_cif(s.as_bytes(), true, p).unwrap()
    }

    #[test]
    fn multimodel_chain_as_ligand_filters_to_selected_model() {
        let mut p = Params::default();
        p.model_number = 1;
        p.chain_as_ligand = [b'B', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        p.xlig_resnumber = 0;
        let st = parse_str(TEST_CIF, &p);
        assert_eq!(st.xlig.len(), 1, "expected only model 1 ligand-chain atom");
        assert_eq!(st.xlig[0], [70.0, 80.0, 90.0]);
        assert_eq!(st.atoms.len(), 2, "expected only model 1 atoms");
    }

    #[test]
    fn explicit_atom_ligand_uses_auth_ids_for_coordinates() {
        let mut p = Params::default();
        p.model_number = 1;
        p.xlig_resnumber = 101;
        p.xlig_resname = [b'A', b'L', b'A'];
        p.xlig_chain = b'X';
        let st = parse_str(TEST_CIF, &p);
        assert_eq!(st.xlig.len(), 1);
        assert_eq!(st.xlig[0], [10.0, 20.0, 30.0]);
    }
}

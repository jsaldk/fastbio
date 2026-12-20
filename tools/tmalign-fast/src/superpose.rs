//! -o output: rasmol scripts, pymol scripts and PDB files of the superposed
//! structures, written exactly as the reference program does (five variants:
//! aligned CA, all CA, aligned atoms, all atoms, all atoms + ligands).

use crate::align::PairResult;
use crate::fortfmt as ff;
use crate::structure::{first_char_pub as first_char, ld_int, ld_real, ld_tokens, read_lines, Chain};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;

#[derive(Clone)]
struct Atom {
    group: [u8; 6],
    atomi: i32,
    atom: Vec<u8>, // character*20, blank padded semantics
    res: [u8; 3],
    ch: [u8; 2],
    ent: u8,
    resi: i32,
    ins: u8,
    x: f32,
    y: f32,
    z: f32,
}

struct AllAtom {
    atoms: Vec<Atom>,
    n_cut: usize,
}

fn colb(s: &[u8], i: usize) -> u8 {
    if i < s.len() {
        s[i]
    } else {
        b' '
    }
}
fn fieldb(s: &[u8], a: usize, b: usize) -> Vec<u8> {
    (a..b).map(|i| colb(s, i)).collect()
}
fn starts(s: &[u8], p: &[u8]) -> bool {
    s.len() >= p.len() && &s[..p.len()] == p
}
fn trim_end(a: &[u8]) -> &[u8] {
    let mut e = a.len();
    while e > 0 && a[e - 1] == b' ' {
        e -= 1;
    }
    &a[..e]
}
fn ceq(a: &[u8], b: &[u8]) -> bool {
    trim_end(a) == trim_end(b)
}
fn fint(f: &[u8]) -> i32 {
    let t: String = f.iter().filter(|&&c| c != b' ').map(|&c| c as char).collect();
    t.parse::<i32>().unwrap_or(0)
}
fn ff3(f: &[u8]) -> f32 {
    let t: String = f.iter().filter(|&&c| c != b' ').map(|&c| c as char).collect();
    if t.is_empty() {
        return 0.0;
    }
    if t.contains('.') {
        t.parse::<f32>().unwrap_or(0.0)
    } else {
        let v: i64 = t.parse().unwrap_or(0);
        format!("{}e-3", v).parse::<f32>().unwrap_or(0.0)
    }
}

/// atom-name bookkeeping used by the reference for altLoc removal: one shared
/// 50-slot name table, indexed by a per-(residue, insertion, chain) counter.
struct AltTable {
    count: HashMap<(i32, u8, u8), usize>,
    atom1: Vec<[u8; 5]>,
}
impl AltTable {
    fn new() -> Self {
        AltTable { count: HashMap::new(), atom1: vec![[b' '; 5]; 51] }
    }
    fn seen(&self, key: (i32, u8, u8), name: &[u8]) -> bool {
        let n = *self.count.get(&key).unwrap_or(&0);
        (1..=n).any(|k| ceq(&self.atom1[k], name))
    }
    fn add(&mut self, key: (i32, u8, u8), name: &[u8]) {
        let n = self.count.entry(key).or_insert(0);
        if *n < 50 {
            *n += 1;
            let mut a = [b' '; 5];
            for (k, c) in name.iter().take(5).enumerate() {
                a[k] = *c;
            }
            self.atom1[*n] = a;
        }
    }
}

fn read_all_pdb(lines: &[Vec<u8>], tab: &mut AltTable) -> AllAtom {
    let mut atoms = Vec::new();
    let mut n_cut = 0usize;
    let mut it = lines.iter();
    while let Some(s) = it.next() {
        if n_cut == 0 && !atoms.is_empty() && (starts(s, b"TER") || starts(s, b"MOD") || starts(s, b"END")) {
            n_cut = atoms.len();
        }
        if starts(s, b"MODEL") {
            let t = ld_tokens(s);
            let model_num = t.get(1).map(|x| ld_int(x)).unwrap_or(0);
            if model_num > 1 {
                let mut found = false;
                for s2 in it.by_ref() {
                    if starts(s2, b"ENDMDL") {
                        found = true;
                        break;
                    }
                }
                if !found {
                    break;
                }
                continue;
            }
        }
        if starts(s, b"ATOM  ") || starts(s, b"HETATM") {
            let du1 = colb(s, 26);
            let du3 = colb(s, 21);
            if colb(s, 16) != b' ' {
                let du2 = fieldb(s, 12, 16);
                let i8 = ld_tokens(&fieldb(s, 22, 26)).first().map(|t| ld_int(t)).unwrap_or(0);
                if tab.seen((i8, du1, du3), &du2) {
                    continue;
                }
            }
            let mut g = [b' '; 6];
            for (k, c) in fieldb(s, 0, 6).into_iter().enumerate() {
                g[k] = c;
            }
            let a = Atom {
                group: g,
                atomi: fint(&fieldb(s, 6, 11)),
                atom: fieldb(s, 12, 16),
                res: [colb(s, 17), colb(s, 18), colb(s, 19)],
                ch: [colb(s, 21), b' '],
                ent: b' ',
                resi: fint(&fieldb(s, 22, 26)),
                ins: colb(s, 26),
                x: ff3(&fieldb(s, 30, 38)),
                y: ff3(&fieldb(s, 38, 46)),
                z: ff3(&fieldb(s, 46, 54)),
            };
            tab.add((a.resi, du1, du3), &a.atom.clone());
            atoms.push(a);
            if atoms.len() >= 90000 {
                break;
            }
        }
    }
    AllAtom { atoms, n_cut }
}

#[derive(Default)]
struct CifIdx {
    group: usize,
    atomi: usize,
    atom: usize,
    alt: usize,
    res: usize,
    ch: usize,
    ent: usize,
    resi: usize,
    ins: usize,
    x: usize,
    y: usize,
    z: usize,
    mn: usize,
}

fn tok<'a>(t: &'a [Vec<u8>], k: usize) -> &'a [u8] {
    if k >= 1 && k <= t.len() {
        &t[k - 1]
    } else {
        b""
    }
}

fn read_all_cif(lines: &[Vec<u8>], tab: &mut AltTable) -> AllAtom {
    let mut atoms: Vec<Atom> = Vec::new();
    let mut n_cut = 0usize;
    let mut n_ca = 0usize;
    let mut n_in = 0usize;
    let mut ix = CifIdx::default();
    for s in lines {
        if !atoms.is_empty() && (starts(s, b"#") || starts(s, b"loop_")) {
            break;
        }
        if starts(s, b"_atom_site.") {
            n_in += 1;
            let du = ld_tokens(s).into_iter().next().unwrap_or_default();
            match &du[..] {
                b"_atom_site.group_PDB" => ix.group = n_in,
                b"_atom_site.id" => ix.atomi = n_in,
                b"_atom_site.label_atom_id" => ix.atom = n_in,
                b"_atom_site.label_alt_id" => ix.alt = n_in,
                b"_atom_site.label_comp_id" => ix.res = n_in,
                b"_atom_site.label_asym_id" | b"_atom_site.auth_asym_id" => ix.ch = n_in,
                b"_atom_site.label_entity_id" => ix.ent = n_in,
                b"_atom_site.label_seq_id" | b"_atom_site.auth_seq_id" => ix.resi = n_in,
                b"_atom_site.pdbx_PDB_ins_code" => ix.ins = n_in,
                b"_atom_site.Cartn_x" => ix.x = n_in,
                b"_atom_site.Cartn_y" => ix.y = n_in,
                b"_atom_site.Cartn_z" => ix.z = n_in,
                b"_atom_site.pdbx_PDB_model_num" => ix.mn = n_in,
                _ => {}
            }
        }
        if !(starts(s, b"ATOM") || starts(s, b"HETATM")) {
            continue;
        }
        let t = ld_tokens(s);
        if ix.mn > 1 && ld_int(tok(&t, ix.mn)) > 1 {
            continue;
        }
        if n_cut == 0 && !atoms.is_empty() && n_ca > 0 {
            let last = atoms.last().unwrap();
            let ch_t = tok(&t, ix.ch);
            let ent_t = tok(&t, ix.ent);
            if !ceq(ch_t, &last.ch) || !ceq(ent_t, &[last.ent]) {
                n_cut = atoms.len();
            }
        }
        let du1 = first_char(tok(&t, ix.ins));
        let du3 = first_char(tok(&t, ix.ch));
        if !ceq(tok(&t, ix.alt), b".") {
            let du2 = tok(&t, ix.atom);
            let i8 = ld_int(tok(&t, ix.resi));
            if tab.seen((i8, du1, du3), du2) {
                continue;
            }
        }
        let mut g = [b' '; 6];
        for (k, c) in tok(&t, ix.group).iter().take(6).enumerate() {
            g[k] = *c;
        }
        let mut atom: Vec<u8> = tok(&t, ix.atom).iter().take(20).cloned().collect();
        while atom.len() < 4 {
            atom.push(b' ');
        }
        if atom[3] == b' ' {
            atom.insert(0, b' ');
            atom.truncate(20);
        }
        if ceq(&atom, b" CA") {
            n_ca += 1;
        }
        let r = tok(&t, ix.res);
        let c = tok(&t, ix.ch);
        let rtok = tok(&t, ix.resi);
        let resi = if rtok.first() == Some(&b'.') { 0 } else { ld_int(rtok) };
        let mut ins = first_char(tok(&t, ix.ins));
        if ins == b'?' {
            ins = b' ';
        }
        let a = Atom {
            group: g,
            atomi: ld_int(tok(&t, ix.atomi)),
            atom,
            res: [colb(r, 0), colb(r, 1), colb(r, 2)],
            ch: [colb(c, 0), colb(c, 1)],
            ent: first_char(tok(&t, ix.ent)),
            resi,
            ins,
            x: ld_real(tok(&t, ix.x)),
            y: ld_real(tok(&t, ix.y)),
            z: ld_real(tok(&t, ix.z)),
        };
        tab.add((a.resi, du1, du3), &a.atom.clone());
        atoms.push(a);
        if atoms.len() >= 90000 {
            break;
        }
    }
    AllAtom { atoms, n_cut }
}

fn rot(u: &[[f64; 3]; 3], t: &[f64; 3], k: usize, x: f32, y: f32, z: f32) -> f32 {
    (((u[k][0] * x as f64 + u[k][1] * y as f64) + t[k]) + u[k][2] * z as f64) as f32
}

fn atom_line(o: &mut String, a: &Atom, serial: i32, cch: u8, x: f32, y: f32, z: f32) {
    let atom4: String = (0..4).map(|k| colb(&a.atom, k) as char).collect();
    let _ = writeln!(
        o,
        "{}{} {} {} {}{}{}   {}{}{}",
        String::from_utf8_lossy(&a.group),
        ff::i(serial as i64, 5),
        atom4,
        String::from_utf8_lossy(&a.res),
        cch as char,
        ff::i(a.resi as i64, 4),
        a.ins as char,
        ff::f(x as f64, 8, 3),
        ff::f(y as f64, 8, 3),
        ff::f(z as f64, 8, 3)
    );
}

#[allow(clippy::too_many_arguments)]
pub fn write_superposition(
    outname: &str,
    paths: [&str; 2],
    iform: [u8; 2],
    chains: [&Chain; 2],
    r: &PairResult,
    rmsd: f32,
    tm2: f32,
    seq_id: f32,
    d0_out: f32,
) -> Result<(), String> {
    let mut all: Vec<AllAtom> = Vec::new();
    for ic in 0..2 {
        let lines = read_lines(paths[ic])?;
        let mut tab = AltTable::new();
        let mut aa = if iform[ic] == 1 { read_all_pdb(&lines, &mut tab) } else { read_all_cif(&lines, &mut tab) };
        if aa.n_cut == 0 {
            aa.n_cut = aa.atoms.len();
        }
        all.push(aa);
    }
    let cch = [b'A', b'B'];
    let outbase = String::from_utf8_lossy(trim_end(outname.as_bytes())).into_owned();
    for ip in 1..=5 {
        let xxx = match ip {
            1 => outbase.clone(),
            2 => format!("{}_all", outbase),
            3 => format!("{}_atm", outbase),
            4 => format!("{}_all_atm", outbase),
            _ => format!("{}_all_atm_lig", outbase),
        };
        let xxx_p = format!("{}.pml", xxx);
        let xxx_pdb = format!("{}.pdb", xxx);
        let mut f10 = String::new();
        let mut f11 = String::new();
        let mut f12 = String::new();
        let _ = writeln!(f11, "load {}", xxx_pdb);
        for l in ["hide all", "bg_color white", "color blue, chain A", "color red, chain B", "set transparency=0.2", "set sphere_scale, 0.25", "set stick_radius, 0.3"] {
            f11.push_str(l);
            f11.push('\n');
        }
        if ip <= 2 {
            for l in ["load inline", "select *A", "wireframe .45", "select *B", "wireframe .20", "select all", "color white"] {
                f10.push_str(l);
                f10.push('\n');
            }
            for k in 1..=r.n8_al {
                if r.dpair[k] <= d0_out {
                    let _ = writeln!(
                        f10,
                        "select {}:A,{}:B",
                        ff::i(chains[0].resi[r.m1[k] as usize] as i64, 4),
                        ff::i(chains[1].resi[r.m2[k] as usize] as i64, 4)
                    );
                    f10.push_str("color red\n");
                }
            }
            f10.push_str("select all\n");
            f11.push_str("show sticks, chain A\nshow sticks, chain B\n");
        } else if ip <= 4 {
            for l in ["load inline", "select *A", "color blue", "select *B", "color red", "select all", "cartoon"] {
                f10.push_str(l);
                f10.push('\n');
            }
            f11.push_str("show cartoon, chain A\nshow cartoon, chain B\n");
        } else {
            for l in ["load inline", "select all", "cartoon", "select *A", "color blue", "select *B", "color red", "select ligand", "wireframe 0.25", "select solvent", "spacefill 0.25", "select all"] {
                f10.push_str(l);
                f10.push('\n');
            }
            f11.push_str("show cartoon, chain A\nshow cartoon, chain B\nshow stick, HETATM\nshow spheres, solvent\n");
        }
        f10.push_str("exit\n");
        f10.push_str("REMARK TM-align Version 20190822\n");
        let _ = writeln!(f10, "REMARK Chain 1:{}  Size={}", ff::a(paths[0], 10), ff::i(chains[0].n as i64, 4));
        let _ = writeln!(
            f10,
            "REMARK Chain 2:{}  Size={} (TM-score is normalized by {}, d0={})",
            ff::a(paths[1], 10),
            ff::i(chains[1].n as i64, 4),
            ff::i(r.anseq_last as i64, 4),
            ff::f(r.d0_last as f64, 6, 2)
        );
        let _ = writeln!(
            f10,
            "REMARK Aligned length={}, RMSD={}, TM-score={}, ID={}",
            ff::i(r.n8_al as i64, 4),
            ff::f(rmsd as f64, 6, 2),
            ff::f(tm2 as f64, 7, 5),
            ff::f(seq_id as f64, 5, 3)
        );
        for ic in 0..2 {
            let ch = chains[ic];
            let aa = &all[ic];
            let mut na: i32 = if ic == 0 { 0 } else { 5000 };
            let m12: &[i32] = if ic == 0 { &r.m1 } else { &r.m2 };
            for (idx, a) in aa.atoms.iter().enumerate() {
                let i = idx + 1;
                let mut mk = false;
                match ip {
                    1 => {
                        if i <= aa.n_cut && ceq(&a.atom, b" CA") {
                            mk = (1..=r.n8_al).any(|j| {
                                let m = m12[j] as usize;
                                a.resi == ch.resi[m] && a.ins == ch.ins[m]
                            });
                        }
                    }
                    2 => mk = i <= aa.n_cut && ceq(&a.atom, b" CA"),
                    3 => {
                        if i <= aa.n_cut {
                            mk = (1..=r.n8_al).any(|j| {
                                let m = m12[j] as usize;
                                ceq(&a.ch, &ch.chid[m]) && a.resi == ch.resi[m] && a.ins == ch.ins[m]
                            });
                        }
                    }
                    4 => mk = ch.n >= 1 && ceq(&a.ch, &ch.chid[1]) && i <= aa.n_cut,
                    _ => mk = i <= aa.n_cut || &a.group == b"HETATM",
                }
                if !mk {
                    continue;
                }
                let (x, y, z) = if ic == 0 {
                    (rot(&r.u, &r.t, 0, a.x, a.y, a.z), rot(&r.u, &r.t, 1, a.x, a.y, a.z), rot(&r.u, &r.t, 2, a.x, a.y, a.z))
                } else {
                    (a.x, a.y, a.z)
                };
                na += 1;
                let serial = if ip <= 2 { na } else { a.atomi };
                atom_line(&mut f10, a, serial, cch[ic], x, y, z);
                atom_line(&mut f12, a, serial, cch[ic], x, y, z);
            }
            f10.push_str("TER\n");
            f12.push_str("TER\n");
            if ip <= 2 {
                let start = if ic == 0 { 2 } else { 5002 };
                let mut k = start;
                while k <= na {
                    let line = format!("CONECT{}{}\n", ff::i(k as i64 - 1, 5), ff::i(k as i64, 5));
                    f10.push_str(&line);
                    f12.push_str(&line);
                    k += 1;
                }
            }
        }
        fs::write(&xxx, f10).map_err(|e| format!("cannot write {}: {}", xxx, e))?;
        fs::write(&xxx_p, f11).map_err(|e| format!("cannot write {}: {}", xxx_p, e))?;
        fs::write(&xxx_pdb, f12).map_err(|e| format!("cannot write {}: {}", xxx_pdb, e))?;
    }
    Ok(())
}

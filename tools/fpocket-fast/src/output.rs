//! fpocket 4.0 output layout writers (`<name>_out/`), byte compatible.

use crate::alpha::{Vert, APOLAR};
use crate::cfmt::fmt_f;
use crate::pdb::{Atom, Structure};
use crate::pocket::Pocket;
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

fn write_id_buf(o: &mut String, id: i32) {
    if id < 100000 {
        let _ = write!(o, "{:>5}", id);
    } else {
        let _ = write!(o, "{:05x}", id);
    }
}

fn write_res_id_buf(o: &mut String, res_id: i32) {
    if res_id < 10000 {
        let _ = write!(o, "{:>4}", res_id);
    } else if res_id < 65536 {
        let _ = write!(o, "{:04x}", res_id);
    } else {
        o.push_str("****");
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pdb_atom_line(
    o: &mut String,
    rec: &str,
    id: i32,
    name: &str,
    alt: u8,
    res: &str,
    chain: &str,
    res_id: i32,
    insert: u8,
    x: f32,
    y: f32,
    z: f32,
    bfactor: f32,
    abpa: i32,
    symbol: &str,
    charge: i32,
    abpa_prob: f32,
) {
    let alt = if alt == 0 { ' ' } else { alt as char };
    let ins = if insert != 0 { insert as char } else { ' ' };
    let _ = write!(o, "{:<6}", rec);
    write_id_buf(o, id);
    let _ = write!(o, " {:>4}{}{:<4}{}", name, alt, res, chain);
    write_res_id_buf(o, res_id);
    let _ = write!(o, "{}   ", ins);
    fmt_f(o, x as f64, 8, 3);
    fmt_f(o, y as f64, 8, 3);
    fmt_f(o, z as f64, 8, 3);
    let fin = if abpa != 0 { abpa_prob } else { 0.0 };
    fmt_f(o, fin as f64, 6, 2);
    fmt_f(o, bfactor as f64, 6, 2);
    o.push_str("          ");
    if charge == -1 {
        let _ = writeln!(o, "{:>2}  ", symbol);
    } else {
        let _ = writeln!(o, "{:>2}{:>2}", symbol, charge);
    }
}

fn atom_line(o: &mut String, a: &Atom) {
    pdb_atom_line(
        o,
        a.rec.as_str(),
        a.id,
        a.name.as_str(),
        a.alt_loc,
        a.res_name.as_str(),
        a.chain.as_str(),
        a.res_id,
        a.insert,
        a.x,
        a.y,
        a.z,
        a.a0,
        a.abpa,
        a.symbol.as_str(),
        a.charge,
        a.abpa_prob,
    );
}

#[allow(clippy::too_many_arguments)]
fn mmcif_atom_line(
    o: &mut String,
    rec: &str,
    id: i32,
    name: &str,
    res: &str,
    chain: &str,
    res_id: i32,
    x: f32,
    y: f32,
    z: f32,
    occ: f32,
    symbol: &str,
    charge: i32,
) {
    let _ = write!(o, "{:<7} ", rec);
    if id < 100000 {
        let _ = write!(o, "{:>5} ", id);
    } else {
        let _ = write!(o, "{:05x} ", id);
    }
    let _ = write!(o, " {:>3} {:>4} . {:>4} {:>3} . ", symbol, name, res, chain);
    write_res_id_buf(o, res_id);
    o.push_str(" ? ");
    fmt_f(o, x as f64, 8, 3);
    o.push(' ');
    fmt_f(o, y as f64, 8, 3);
    o.push(' ');
    fmt_f(o, z as f64, 8, 3);
    o.push(' ');
    fmt_f(o, occ as f64, 6, 2);
    if charge == -1 {
        let _ = writeln!(o, "  0  {:>2}", chain);
    } else {
        let _ = writeln!(o, " {:>2}  {:>2}", charge, chain);
    }
}

fn mmcif_atom(o: &mut String, a: &Atom) {
    mmcif_atom_line(
        o,
        a.rec.as_str(),
        a.id,
        a.name.as_str(),
        a.res_name.as_str(),
        a.chain.as_str(),
        a.res_id,
        a.x,
        a.y,
        a.z,
        a.d_a,
        a.symbol.as_str(),
        a.charge,
    );
}

fn pdb_vert(o: &mut String, v: &Vert, i: i32) {
    pdb_atom_line(
        o, "HETATM", i, "APOL", b' ', "STP", "C", v.resid, b' ', v.x, v.y, v.z, 0.0, 0, "Ve", -1,
        0.0,
    );
}

fn mmcif_vert(o: &mut String, v: &Vert, i: i32) {
    mmcif_atom_line(
        o, "HETATM", i, "APOL", "STP", "C", v.resid, v.x, v.y, v.z, 0.0, "V", -1,
    );
}

fn pqr_vert(o: &mut String, v: &Vert, i: i32) {
    let name = if v.kind == APOLAR { "   C" } else { "   O" };
    let _ = write!(o, "{:<6}", "ATOM");
    write_id_buf(o, i);
    let _ = write!(o, " {:>4} {:<4} ", name, "STP");
    if v.resid < 10000 {
        let _ = write!(o, "{:>4}", v.resid);
    } else if v.resid < 65536 {
        let _ = write!(o, "{:04x}", v.resid);
    } else {
        o.push_str("    ");
    }
    o.push_str("    ");
    fmt_f(o, v.x as f64, 8, 3);
    fmt_f(o, v.y as f64, 8, 3);
    fmt_f(o, v.z as f64, 8, 3);
    o.push_str("  ");
    fmt_f(o, 0.0, 6, 2);
    o.push_str("   ");
    fmt_f(o, v.ray as f64, 6, 2);
    o.push('\n');
}

const ATOM_SITE_HEADER: &str = "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.pdbx_formal_charge\n_atom_site.auth_asym_id\n";

/// Splits an input path like fpocket (`extract_path`, `remove_ext`, `remove_path`).
pub fn split_name(input: &str) -> (String, String) {
    let path = match input.rfind('/') {
        Some(p) => input[..p].to_string(),
        None => String::new(),
    };
    let mut code = input.to_string();
    if let Some(d) = code.rfind('.') {
        code.truncate(d);
    }
    if let Some(p) = code.rfind('/') {
        code = code[p + 1..].to_string();
    }
    (path, code)
}

pub fn out_dir(input: &str) -> (String, String) {
    let (path, code) = split_name(input);
    let out = if !path.is_empty() {
        format!("{}/{}_out", path, code)
    } else {
        format!("{}_out", code)
    };
    (out, code)
}

fn write_file(path: &str, data: &str) {
    if let Err(e) = std::fs::write(path, data) {
        eprintln!("! The file {} could not be opened! ({})", path, e);
    }
}

fn set_exec(path: &str) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(m) = std::fs::metadata(path) {
            let mut p = m.permissions();
            p.set_mode(p.mode() | 0o111);
            let _ = std::fs::set_permissions(path, p);
        }
    }
}

const TCL_HEAD: &str = "proc highlighting { colorId representation id selection } {\n   puts \"highlighting $id\"\n   mol representation $representation\n   mol material \"Diffuse\" \n    mol color $colorId\n   mol selection $selection\n   mol addrep $id\n}\n\n";
const TCL_PQR: &str = "                        mol selection \"all\" \n                         mol material \"Glass3\" \n                         mol delrep top $id \n                         mol representation \"QuickSurf 0.3\" \n                         mol color ResId $id \n                         mol addrep $id \n";
const PML_BODY: &str = "#select pockets, resn STP\nstored.list=[]\ncmd.iterate(\"(resn STP)\",\"stored.list.append(resi)\")\t#read info about residues STP\n#print stored.list\nlastSTP=stored.list[-1]\t#get the index of the last residu\nhide lines, resn STP\n\n#show spheres, resn STP\nfor my_index in range(1,int(lastSTP)+1): cmd.select(\"pocket\"+str(my_index), \"resn STP and resi \"+str(my_index))\nfor my_index in range(2,int(lastSTP)+2): cmd.color(my_index,\"pocket\"+str(my_index))\nfor my_index in range(1,int(lastSTP)+1): cmd.show(\"spheres\",\"pocket\"+str(my_index))\nfor my_index in range(1,int(lastSTP)+1): cmd.set(\"sphere_scale\",\"0.3\",\"pocket\"+str(my_index))\nfor my_index in range(1,int(lastSTP)+1): cmd.set(\"sphere_transparency\",\"0.1\",\"pocket\"+str(my_index))\n";

fn write_vis(base: &str, code: &str, out_name: &str, cif: bool) {
    let sfx = if cif { "_cif" } else { "" };
    let ty = if cif { "cif" } else { "pdb" };
    let sh = format!("{}{}_VMD.sh", base, sfx);
    write_file(
        &sh,
        &format!("#!/bin/bash\nvmd {} -e {}{}.tcl\n", out_name, code, sfx),
    );
    set_exec(&sh);
    let mut t = String::from(TCL_HEAD);
    let _ = writeln!(t, "set id [mol new {}_out.{} type {}]", code, ty, ty);
    t.push_str("mol delrep top $id\nhighlighting Name \"Lines\" $id \"protein\"\nhighlighting Name \"Licorice\" $id \"not protein and not resname STP\"\nhighlighting Element \"NewCartoon\" $id \"protein\"\nhighlighting \"ColorID 7\" \"VdW 0.4\" $id \"protein and occupancy>0.95\"\n");
    let _ = writeln!(t, "set id [mol new {}_pockets.pqr type pqr]", code);
    t.push_str(TCL_PQR);
    t.push_str("highlighting Index \"Points 1\" $id \"resname STP\"\ndisplay rendermode GLSL\n");
    write_file(&format!("{}{}.tcl", base, sfx), &t);
    let sh = format!("{}{}_PYMOL.sh", base, sfx);
    write_file(&sh, &format!("#!/bin/bash\npymol {}{}.pml\n", code, sfx));
    set_exec(&sh);
    let mut p = String::from("from pymol import cmd,stored\n");
    let _ = writeln!(p, "load {}", out_name);
    p.push_str(PML_BODY);
    write_file(&format!("{}{}.pml", base, sfx), &p);
}

fn l3(f: &mut String, label: &str, v: f32) {
    f.push_str(label);
    fmt_f(f, v as f64, 0, 3);
    f.push('\n');
}

fn info_file(pockets: &[Pocket]) -> String {
    let mut f = String::with_capacity(pockets.len() * 600);
    for (i, p) in pockets.iter().enumerate() {
        let d = &p.desc;
        let _ = writeln!(f, "Pocket {} :", i + 1);
        l3(&mut f, "\tScore : \t", p.score);
        l3(&mut f, "\tDruggability Score : \t", d.drug_score);
        let _ = writeln!(f, "\tNumber of Alpha Spheres : \t{}", p.verts.len());
        l3(&mut f, "\tTotal SASA : \t", d.surf_vdw14);
        l3(&mut f, "\tPolar SASA : \t", d.surf_pol_vdw14);
        l3(&mut f, "\tApolar SASA : \t", d.surf_apol_vdw14);
        l3(&mut f, "\tVolume : \t", d.volume);
        l3(
            &mut f,
            "\tMean local hydrophobic density : \t",
            d.mean_loc_hyd_dens,
        );
        l3(&mut f, "\tMean alpha sphere radius :\t", d.mean_asph_ray);
        l3(&mut f, "\tMean alp. sph. solvent access : \t", d.masph_sacc);
        l3(
            &mut f,
            "\tApolar alpha sphere proportion : \t",
            d.apolar_asphere_prop,
        );
        l3(&mut f, "\tHydrophobicity score:\t", d.hydrophobicity_score);
        l3(&mut f, "\tVolume score: \t ", d.volume_score);
        let _ = writeln!(f, "\tPolarity score:\t {}", d.polarity_score);
        let _ = writeln!(f, "\tCharge score :\t {}", d.charge_score);
        l3(&mut f, "\tProportion of polar atoms: \t", d.prop_polar_atm);
        l3(&mut f, "\tAlpha sphere density : \t", d.as_density);
        l3(
            &mut f,
            "\tCent. of mass - Alpha Sphere max dist: \t",
            d.as_max_dst,
        );
        l3(&mut f, "\tFlexibility : \t", d.flex);
        f.push('\n');
    }
    f
}

fn hdr4(o: &mut String, label: &str, v: f32) {
    o.push_str(label);
    fmt_f(o, v as f64, 0, 4);
    o.push('\n');
}

fn pocket_pqr(p: &Pocket, rank: usize, verts: &[Vert]) -> String {
    let d = &p.desc;
    let mut o = String::with_capacity(1000 + p.verts.len() * 80);
    o.push_str("HEADER\nHEADER This is a pqr format file writen by the programm fpocket.                 \nHEADER It represent the voronoi vertices of a single pocket found by the         \nHEADER algorithm.                                                                \nHEADER                                                                           \n");
    let _ = writeln!(o, "HEADER Information about the pocket {:>5}:", rank);
    hdr4(
        &mut o,
        "HEADER 0  - Pocket Score                      : ",
        p.score,
    );
    hdr4(
        &mut o,
        "HEADER 1  - Drug Score                        : ",
        d.drug_score,
    );
    let _ = writeln!(
        o,
        "HEADER 2  - Number of V. Vertices             : {:>5}",
        d.nb_asph
    );
    hdr4(
        &mut o,
        "HEADER 3  - Mean alpha-sphere radius          : ",
        d.mean_asph_ray,
    );
    hdr4(
        &mut o,
        "HEADER 4  - Mean alpha-sphere SA              : ",
        d.masph_sacc,
    );
    hdr4(
        &mut o,
        "HEADER 5  - Mean B-factor                     : ",
        d.flex,
    );
    hdr4(
        &mut o,
        "HEADER 6  - Hydrophobicity Score              : ",
        d.hydrophobicity_score,
    );
    let _ = writeln!(
        o,
        "HEADER 7  - Polarity Score                    : {:>5}",
        d.polarity_score
    );
    hdr4(
        &mut o,
        "HEADER 8  - Volume Score                      : ",
        d.volume_score,
    );
    hdr4(
        &mut o,
        "HEADER 9  - Real volume (approximation)       : ",
        d.volume,
    );
    let _ = writeln!(
        o,
        "HEADER 10 - Charge Score                      : {:>5}",
        d.charge_score
    );
    hdr4(
        &mut o,
        "HEADER 11 - Local hydrophobic density Score   : ",
        d.mean_loc_hyd_dens,
    );
    let _ = writeln!(
        o,
        "HEADER 12 - Number of apolar alpha sphere     : {:>5}",
        p.n_apol
    );
    hdr4(
        &mut o,
        "HEADER 13 - Proportion of apolar alpha sphere : ",
        d.apolar_asphere_prop,
    );
    for (i, &vi) in p.verts.iter().enumerate() {
        pqr_vert(&mut o, &verts[vi as usize], (i + 1) as i32);
    }
    o.push_str("TER\nEND\n");
    o
}

fn pocket_atoms_unique(p: &Pocket, verts: &[Vert], pdb: &Structure) -> Vec<u32> {
    // is_in_lst_atm: unique by atom id
    let mut ids = std::collections::HashSet::new();
    let mut out = Vec::new();
    for &vi in &p.verts {
        for &a in &verts[vi as usize].neigh {
            if ids.insert(pdb.atoms[a as usize].id) {
                out.push(a);
            }
        }
    }
    out
}

fn pocket_atm_pdb(p: &Pocket, rank: usize, verts: &[Vert], pdb: &Structure) -> String {
    let d = &p.desc;
    let mut o = String::with_capacity(2000);
    o.push_str("HEADER\nHEADER This is a pdb format file writen by the programm fpocket.                 \nHEADER It represents the atoms contacted by the voronoi vertices of the pocket.  \nHEADER                                                                           \n");
    let _ = writeln!(o, "HEADER Information about the pocket {:>5}:", rank);
    hdr4(
        &mut o,
        "HEADER 0  - Pocket Score                      : ",
        p.score,
    );
    hdr4(
        &mut o,
        "HEADER 1  - Drug Score                        : ",
        d.drug_score,
    );
    let _ = writeln!(
        o,
        "HEADER 2  - Number of alpha spheres           : {:>5}",
        d.nb_asph
    );
    hdr4(
        &mut o,
        "HEADER 3  - Mean alpha-sphere radius          : ",
        d.mean_asph_ray,
    );
    hdr4(
        &mut o,
        "HEADER 4  - Mean alpha-sphere Solvent Acc.    : ",
        d.masph_sacc,
    );
    hdr4(
        &mut o,
        "HEADER 5  - Mean B-factor of pocket residues  : ",
        d.flex,
    );
    hdr4(
        &mut o,
        "HEADER 6  - Hydrophobicity Score              : ",
        d.hydrophobicity_score,
    );
    let _ = writeln!(
        o,
        "HEADER 7  - Polarity Score                    : {:>5}",
        d.polarity_score
    );
    hdr4(
        &mut o,
        "HEADER 8  - Amino Acid based volume Score     : ",
        d.volume_score,
    );
    hdr4(
        &mut o,
        "HEADER 9  - Pocket volume (Monte Carlo)       : ",
        d.volume,
    );
    hdr4(
        &mut o,
        "HEADER 10  -Pocket volume (convex hull)       : ",
        d.convex_hull_volume,
    );
    let _ = writeln!(
        o,
        "HEADER 11 - Charge Score                      : {:>5}",
        d.charge_score
    );
    hdr4(
        &mut o,
        "HEADER 12 - Local hydrophobic density Score   : ",
        d.mean_loc_hyd_dens,
    );
    let _ = writeln!(
        o,
        "HEADER 13 - Number of apolar alpha sphere     : {:>5}",
        p.n_apol
    );
    hdr4(
        &mut o,
        "HEADER 14 - Proportion of apolar alpha sphere : ",
        d.apolar_asphere_prop,
    );
    for a in pocket_atoms_unique(p, verts, pdb) {
        atom_line(&mut o, &pdb.atoms[a as usize]);
    }
    o.push_str("TER\nEND\n");
    o
}

fn pocket_atm_cif(p: &Pocket, rank: usize, verts: &[Vert], pdb: &Structure, fname: &str) -> String {
    let d = &p.desc;
    let (_, code) = split_name(fname);
    let mut o = String::with_capacity(2000);
    let _ = write!(o, "data_{}\n# \n", code);
    o.push_str("loop_\n_struct.pdbx_descriptor\nThis is a mmcif format file writen by the programm fpocket.                 \nIt represents the atoms contacted by the voronoi vertices of the pocket.  \n                                                                           \n");
    let _ = writeln!(o, "Information about the pocket {:>5}:", rank);
    hdr4(&mut o, "0  - Pocket Score                      : ", p.score);
    hdr4(
        &mut o,
        "1  - Drug Score                        : ",
        d.drug_score,
    );
    let _ = writeln!(
        o,
        "2  - Number of alpha spheres           : {:>5}",
        d.nb_asph
    );
    hdr4(
        &mut o,
        "3  - Mean alpha-sphere radius          : ",
        d.mean_asph_ray,
    );
    hdr4(
        &mut o,
        "4  - Mean alpha-sphere Solvent Acc.    : ",
        d.masph_sacc,
    );
    hdr4(&mut o, "5  - Mean B-factor of pocket residues  : ", d.flex);
    hdr4(
        &mut o,
        "6  - Hydrophobicity Score              : ",
        d.hydrophobicity_score,
    );
    let _ = writeln!(
        o,
        "7  - Polarity Score                    : {:>5}",
        d.polarity_score
    );
    hdr4(
        &mut o,
        "8  - Amino Acid based volume Score     : ",
        d.volume_score,
    );
    hdr4(
        &mut o,
        "9  - Pocket volume (Monte Carlo)       : ",
        d.volume,
    );
    hdr4(
        &mut o,
        "10  -Pocket volume (convex hull)       : ",
        d.convex_hull_volume,
    );
    let _ = writeln!(
        o,
        "11 - Charge Score                      : {:>5}",
        d.charge_score
    );
    hdr4(
        &mut o,
        "12 - Local hydrophobic density Score   : ",
        d.mean_loc_hyd_dens,
    );
    let _ = writeln!(
        o,
        "13 - Number of apolar alpha sphere     : {:>5}",
        p.n_apol
    );
    hdr4(
        &mut o,
        "14 - Proportion of apolar alpha sphere : ",
        d.apolar_asphere_prop,
    );
    o.push_str("# \n");
    o.push_str(ATOM_SITE_HEADER);
    for a in pocket_atoms_unique(p, verts, pdb) {
        mmcif_atom(&mut o, &pdb.atoms[a as usize]);
    }
    o.push_str("# \n");
    o
}

/// fpocket `write_out_fpocket`.
pub fn write_outputs(
    input: &str,
    write_mode: u8,
    pdb: &Structure,
    pockets: &[Pocket],
    verts: &[Vert],
    threads: usize,
) {
    let (out, code) = out_dir(input);
    if std::fs::create_dir_all(&out).is_err() {
        eprintln!("! could not create {}", out);
        return;
    }
    let base = format!("{}/{}", out, code);
    let wp = write_mode == b'p' || write_mode == b'b';
    let wm = write_mode == b'm' || write_mode == b'b';
    if wp {
        write_vis(&base, &code, &format!("{}_out.pdb", code), false);
    }
    if wm {
        write_vis(&base, &code, &format!("{}_out.cif", code), true);
    }
    std::thread::scope(|sc| {
        if wp && threads > 1 {
            let base = &base;
            sc.spawn(move || write_out_pdb(base, pdb, pockets, verts));
        } else if wp {
            write_out_pdb(&base, pdb, pockets, verts);
        }
        if wm {
            let mut o = String::with_capacity(pdb.atoms.len() * 90 + verts.len() * 90);
            let _ = write!(o, "data_{}_out\n# \n", code);
            o.push_str(ATOM_SITE_HEADER);
            for a in &pdb.atoms {
                mmcif_atom(&mut o, a);
            }
            for p in pockets {
                for (i, &vi) in p.verts.iter().enumerate() {
                    mmcif_vert(&mut o, &verts[vi as usize], (i + 1) as i32);
                }
            }
            o.push_str("# \n");
            write_file(&format!("{}_out.cif", base), &o);
        }
        let info = info_file(pockets);
        write_file(&format!("{}_info.txt", base), &info);
        {
            let mut o = String::with_capacity(verts.len() * 80 + 300);
            o.push_str("HEADER\nHEADER This is a pqr format file writen by the programm fpocket.                 \nHEADER It contains all the pocket vertices found by fpocket.                    \n");
            let mut i = 0;
            for p in pockets {
                for &vi in &p.verts {
                    i += 1;
                    pqr_vert(&mut o, &verts[vi as usize], i);
                }
            }
            o.push_str("TER\nEND\n");
            write_file(&format!("{}_pockets.pqr", base), &o);
        }
        let pdir = format!("{}/pockets", out);
        let _ = std::fs::create_dir(&pdir);
        crate::run::par_map(threads.min(4), pockets, |k, p| {
            let rank = k + 1;
            write_file(
                &format!("{}/pocket{}_vert.pqr", pdir, rank),
                &pocket_pqr(p, rank, verts),
            );
            if wp {
                write_file(
                    &format!("{}/pocket{}_atm.pdb", pdir, rank),
                    &pocket_atm_pdb(p, rank, verts, pdb),
                );
            }
            if wm {
                let f = format!("{}/pocket{}_atm.cif", pdir, rank);
                let s = pocket_atm_cif(p, rank, verts, pdb, &f);
                write_file(&f, &s);
            }
        });
    });
}

fn write_out_pdb(base: &str, pdb: &Structure, pockets: &[Pocket], verts: &[Vert]) {
    let mut o = String::with_capacity(pdb.atoms.len() * 82 + verts.len() * 82);
    for a in &pdb.atoms {
        atom_line(&mut o, a);
    }
    for p in pockets {
        for (i, &vi) in p.verts.iter().enumerate() {
            pdb_vert(&mut o, &verts[vi as usize], (i + 1) as i32);
        }
    }
    write_file(&format!("{}_out.pdb", base), &o);
}

/// fpocket `-d`: descriptor table on stdout + DB pocket files.
pub fn write_db(
    input: &str,
    pdb: &Structure,
    pockets: &[Pocket],
    verts: &[Vert],
    env_atoms: &[Vec<u32>],
    out: &mut impl Write,
) {
    write_db_mt(input, pdb, pockets, verts, env_atoms, out, 1);
}

/// Formats the `-d` descriptor table for `pockets`.
pub fn format_db_table(pockets: &[Pocket]) -> String {
    let mut s = String::new();
    s.push_str("cav_id drug_score volume nb_asph inter_chain apol_asph_proportion mean_asph_radius as_density mean_asph_solv_acc mean_loc_hyd_dens flex hydrophobicity_score volume_score charge_score polarity_score a0_apol a0_pol af_apol af_pol n_abpa ala cys asp glu phe gly his ile lys leu met asn pro gln arg ser thr val trp tyr chain_1_type chain_2_type num_res_chain_1 num_res_chain_2 lig_het_tag name_chain_1 name_chain_2\n");
    for (k, p) in pockets.iter().enumerate() {
        let d = &p.desc;
        let f4 = |x: f32| crate::cfmt::ff(x as f64, 4);
        let _ = write!(
            s,
            "{} {} {} {} {} {} {}",
            k + 1,
            f4(d.drug_score),
            f4(d.volume),
            d.nb_asph,
            d.inter_chain,
            f4(p.n_apol as f32 / d.nb_asph as f32),
            f4(d.mean_asph_ray)
        );
        let _ = write!(
            s,
            " {} {} {} {} {} {} {}",
            f4(d.as_density),
            f4(d.masph_sacc),
            f4(d.mean_loc_hyd_dens),
            f4(d.flex),
            f4(d.hydrophobicity_score),
            f4(d.volume_score),
            d.charge_score
        );
        let _ = write!(
            s,
            " {} {} {} {} {} {}",
            d.polarity_score,
            f4(d.surf_apol_vdw14),
            f4(d.surf_pol_vdw14),
            f4(d.surf_apol_vdw22),
            f4(d.surf_pol_vdw22),
            d.n_abpa
        );
        for i in 0..20 {
            let _ = write!(s, " {}", d.aa_compo[i]);
        }
        let c1 = if d.name_chain1 == 0 {
            String::new()
        } else {
            (d.name_chain1 as char).to_string()
        };
        let c2 = if d.name_chain2 == 0 {
            String::new()
        } else {
            (d.name_chain2 as char).to_string()
        };
        let _ = writeln!(
            s,
            " {} {} {} {} {} {} {}",
            d.character_chain1,
            d.character_chain2,
            d.num_res_chain1,
            d.num_res_chain2,
            d.lig_tag.as_str(),
            c1,
            c2
        );
    }
    s
}

/// Writes the `-d` per-pocket coordinate files into `<stem>_out/`.
pub fn write_db_files(
    input: &str,
    pdb: &Structure,
    pockets: &[Pocket],
    verts: &[Vert],
    env_atoms: &[Vec<u32>],
    threads: usize,
) {
    let (outdir, _) = out_dir(input);
    let _ = std::fs::create_dir_all(&outdir);
    crate::run::par_map(threads.min(4), pockets, |k, p| {
        let i = k + 1;
        let mut o = String::with_capacity(p.verts.len() * 72 + 16);
        for (j, &vi) in p.verts.iter().enumerate() {
            pqr_vert(&mut o, &verts[vi as usize], (j + 1) as i32);
        }
        o.push_str("TER\nEND\n");
        write_file(&format!("{}/pocket{}_vert.pqr", outdir, i), &o);
        let mut o = String::with_capacity(env_atoms[k].len() * 82 + 16);
        for &a in &env_atoms[k] {
            atom_line(&mut o, &pdb.atoms[a as usize]);
        }
        o.push_str("TER\nEND\n");
        write_file(&format!("{}/pocket{}_env_atm.pdb", outdir, i), &o);
        write_file(
            &format!("{}/pocket{}_atm.pdb", outdir, i),
            &pocket_atm_pdb(p, i, verts, pdb),
        );
    });
    let _ = Path::new(&outdir);
}

pub fn write_db_mt(
    input: &str,
    pdb: &Structure,
    pockets: &[Pocket],
    verts: &[Vert],
    env_atoms: &[Vec<u32>],
    out: &mut impl Write,
    threads: usize,
) {
    let s = format_db_table(pockets);
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
    write_db_files(input, pdb, pockets, verts, env_atoms, threads);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmcif_atom_line_separates_wide_coordinates() {
        let mut o = String::new();
        mmcif_atom_line(
            &mut o, "ATOM", 1, "CA", "ALA", "A", 1, 1000.0, -100.0, 1000.0, 1.0, "C", 0,
        );
        let toks: Vec<&str> = o.split_whitespace().collect();
        assert_eq!(toks[10], "1000.000");
        assert_eq!(toks[11], "-100.000");
        assert_eq!(toks[12], "1000.000");
        assert_eq!(toks[13], "1.00");
    }
}

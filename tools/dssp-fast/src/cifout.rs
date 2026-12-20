//! mmCIF output (`--output-format mmcif`): DSSP annotation as mmCIF
//! categories modelled on the dictionary used by DSSP 4
//! (`_dssp_struct_summary`, `_dssp_statistics`), carrying the same values
//! as the classic format (residue identifiers are author numbering).

use crate::dssp::*;
use crate::model::{Protein, RES_NAMES};
use crate::output::fmt_f;
use std::io::Write;

fn ss_char(s: u8) -> &'static str {
    match s {
        SS_ALPHA => "H",
        SS_BRIDGE => "B",
        SS_STRAND => "E",
        SS_310 => "G",
        SS_PI => "I",
        SS_TURN => "T",
        SS_BEND => "S",
        _ => ".",
    }
}

fn helix_char(f: u8, stride: u8) -> String {
    match f {
        HX_START => ">".into(),
        HX_END => "<".into(),
        HX_STARTEND => "X".into(),
        HX_MIDDLE => ((b'0' + stride) as char).to_string(),
        _ => ".".into(),
    }
}

fn num(o: &mut Vec<u8>, v: f64, p: usize, null_if: Option<f64>) {
    if Some(v) == null_if {
        o.extend_from_slice(b".");
    } else {
        let mut s = Vec::new();
        fmt_f(&mut s, v, 0, p);
        o.extend_from_slice(&s);
    }
}

pub fn write_cif(p: &Protein, a: &Assignment, entry: &str) -> Vec<u8> {
    let n = p.res.len();
    let mut o: Vec<u8> = Vec::with_capacity(512 + n * 120);
    let id = if entry.is_empty() { "dssp".to_string() } else { entry.replace(char::is_whitespace, "_") };
    let _ = writeln!(o, "data_{}", id);
    let _ = writeln!(o, "#");
    let _ = writeln!(o, "_software.name dssp-fast");
    let _ = writeln!(o, "_software.version {}", crate::FAST_VERSION);
    let _ = writeln!(o, "_software.description 'DSSP 2.0.4 compatible secondary structure (Kabsch & Sander 1983)'");
    let _ = writeln!(o, "#");
    let mut surface = 0.0;
    for r in 0..n {
        surface += a.acc[r];
    }
    let mut nhb = 0u32;
    for r in 0..n {
        for k in 0..2 {
            if a.donor[r][k].partner >= 0 && a.donor[r][k].energy < K_MAX_HB {
                nhb += 1;
            }
        }
    }
    let _ = writeln!(o, "_dssp_statistics.entry_id {}", id);
    let _ = writeln!(o, "_dssp_statistics.nr_of_residues {}", p.residue_count);
    let _ = writeln!(o, "_dssp_statistics.nr_of_chains {}", p.chains.len() as u32 + p.chain_breaks);
    let _ = writeln!(o, "_dssp_statistics.nr_of_ss_bridges_total {}", p.ss_bonds.len());
    let mut s = Vec::new();
    fmt_f(&mut s, surface, 0, 1);
    let _ = writeln!(o, "_dssp_statistics.accessible_surface_of_protein {}", String::from_utf8_lossy(&s));
    let _ = writeln!(o, "_dssp_statistics.nr_of_hbonds_total {}", nhb);
    let _ = writeln!(o, "_dssp_statistics.nr_of_hbonds_in_parallel_bridges {}", a.n_hb_parallel);
    let _ = writeln!(o, "_dssp_statistics.nr_of_hbonds_in_antiparallel_bridges {}", a.n_hb_antiparallel);
    let _ = writeln!(o, "#");
    o.extend_from_slice(
        b"loop_\n_dssp_struct_summary.entry_id\n_dssp_struct_summary.dssp_nr\n_dssp_struct_summary.label_comp_id\n\
_dssp_struct_summary.auth_asym_id\n_dssp_struct_summary.auth_seq_id\n_dssp_struct_summary.pdbx_PDB_ins_code\n\
_dssp_struct_summary.secondary_structure\n_dssp_struct_summary.ss_bridge\n_dssp_struct_summary.helix_3_10\n\
_dssp_struct_summary.helix_alpha\n_dssp_struct_summary.helix_pi\n_dssp_struct_summary.bend\n\
_dssp_struct_summary.chirality\n_dssp_struct_summary.sheet\n_dssp_struct_summary.ladder_1\n\
_dssp_struct_summary.ladder_2\n_dssp_struct_summary.partner_1\n_dssp_struct_summary.partner_2\n\
_dssp_struct_summary.accessibility\n_dssp_struct_summary.NH_O_1\n_dssp_struct_summary.O_HN_1\n\
_dssp_struct_summary.NH_O_2\n_dssp_struct_summary.O_HN_2\n_dssp_struct_summary.TCO\n_dssp_struct_summary.kappa\n\
_dssp_struct_summary.alpha\n_dssp_struct_summary.phi\n_dssp_struct_summary.psi\n_dssp_struct_summary.x_ca\n\
_dssp_struct_summary.y_ca\n_dssp_struct_summary.z_ca\n",
    );
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&r| p.res[r].num16());
    for &r in &order {
        let res = &p.res[r];
        let ch = |c: u8| if c == b' ' || c == 0 { ".".to_string() } else { (c as char).to_string() };
        let _ = write!(
            o,
            "{} {} {} {} {} {} {} {} ",
            id,
            res.num16(),
            String::from_utf8_lossy(RES_NAMES[res.rtype as usize]),
            ch(res.chain),
            res.seq,
            ch(res.icode),
            ss_char(a.ss[r]),
            if res.rtype == crate::model::CYS && res.ss_bridge != 0 { res.ss_bridge.to_string() } else { ".".into() }
        );
        let _ = write!(
            o,
            "{} {} {} {} ",
            helix_char(a.helix[r][0], 3),
            helix_char(a.helix[r][1], 4),
            helix_char(a.helix[r][2], 5),
            if a.bend[r] { "S" } else { "." }
        );
        let (al, chir) = alpha(p, r);
        let _ = write!(o, "{} ", if chir == b' ' { ".".to_string() } else { (chir as char).to_string() });
        let _ = write!(o, "{} ", if a.sheet[r] != 0 { ((b'A' + ((a.sheet[r] - 1) % 26) as u8) as char).to_string() } else { ".".into() });
        for k in 0..2 {
            let bp = a.partner[r][k];
            if bp.partner >= 0 {
                let mut l = b'A' + (bp.ladder % 26) as u8;
                if bp.parallel {
                    l = l.to_ascii_lowercase();
                }
                let _ = write!(o, "{} ", l as char);
            } else {
                o.extend_from_slice(b". ");
            }
        }
        for k in 0..2 {
            let bp = a.partner[r][k];
            if bp.partner >= 0 {
                let _ = write!(o, "{} ", p.res[bp.partner as usize].num16());
            } else {
                o.extend_from_slice(b". ");
            }
        }
        num(&mut o, crate::util::m::floor(a.acc[r] + 0.5), 0, None);
        o.push(b' ');
        for hb in [a.acceptor[r][0], a.donor[r][0], a.acceptor[r][1], a.donor[r][1]] {
            if hb.partner >= 0 {
                let d = p.res[hb.partner as usize].num16() as i32 - res.num16() as i32;
                let mut s = Vec::new();
                fmt_f(&mut s, hb.energy, 0, 1);
                let _ = write!(o, "{},{} ", d, String::from_utf8_lossy(&s));
            } else {
                o.extend_from_slice(b"0,0.0 ");
            }
        }
        num(&mut o, tco(p, r), 3, None);
        o.push(b' ');
        num(&mut o, kappa(p, r), 1, Some(360.0));
        o.push(b' ');
        num(&mut o, al, 1, Some(360.0));
        o.push(b' ');
        num(&mut o, phi(p, r), 1, Some(360.0));
        o.push(b' ');
        num(&mut o, psi(p, r), 1, Some(360.0));
        o.push(b' ');
        num(&mut o, res.ca[0], 3, None);
        o.push(b' ');
        num(&mut o, res.ca[1], 3, None);
        o.push(b' ');
        num(&mut o, res.ca[2], 3, None);
        o.push(b'\n');
    }
    o.extend_from_slice(b"#\n");
    o
}

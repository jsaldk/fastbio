//! Deterministic HBPLUS v3.2 .hb2 / .nb2 and -O protonated .h output writers.

use crate::chem::{ChemData, DKIND_CONE, DKIND_FIXED};
use crate::ffi::HbHit;
use crate::pdb::{canonical_aa, dist2_f64, Residue, Structure};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn format_res_label(buf: &mut String, r: &Residue, atom_name: &[u8; 4], cyh_mode: bool) {
    buf.push(r.chain as char);
    if r.resseq < 0 {
        let _ = write!(buf, "-{:03}", (-r.resseq) % 1000);
    } else {
        let _ = write!(buf, "{:04}", r.resseq % 10000);
    }
    buf.push(r.icode as char);
    let rname: [u8; 3] = if cyh_mode && r.is_std_aa && canonical_aa(&r.resname) == *b"CYS" && !r.is_disulphide {
        *b"CYH"
    } else {
        r.resname
    };
    for &b in &rname {
        buf.push(b as char);
    }
    buf.push(' ');
    for &b in atom_name {
        buf.push(b as char);
    }
}

pub fn write_hb_file(
    out_path: &Path,
    st: &Structure,
    chem: &ChemData,
    hits: &[HbHit],
    cyh_mode: bool,
) -> Result<(), String> {
    let f = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {}", out_path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 16, f);

    // Deterministic 8-line HBPLUS v3.2 compatible header (byte-exact across CPU/GPU/runs)
    let mut hdr = String::with_capacity(640);
    hdr.push_str("HBPLUS Hydrogen Bond Calculator v 3.2            hbplus-fast 0.1.0       \n");
    hdr.push_str("(c) I McDonald, D Naylor, D Jones and J Thornton 1993 All Rights Reserved.\n");
    hdr.push_str("Citing HBPLUS in publications that use these results is condition of use.\n");
    let _ = writeln!(
        hdr,
        "{:<4} <- Brookhaven Code \"{}\" <- PDB file",
        st.pdb_code, st.path_str
    );
    hdr.push_str("<---DONOR---> <-ACCEPTOR-->    atom                        ^               \n");
    hdr.push_str("c    i                          cat <-CA-CA->   ^        H-A-AA   ^      H- \n");
    hdr.push_str("h    n   atom  resd res      DA  || num        DHA   H-A  angle D-A-AA Bond\n");
    hdr.push_str("n    s   type  num  typ     dist DA aas  dist angle  dist       angle   num\n");
    w.write_all(hdr.as_bytes())
        .map_err(|e| format!("failed to write header to {}: {}", out_path.display(), e))?;

    let mut line = String::with_capacity(96);
    for (idx, h) in hits.iter().enumerate() {
        line.clear();
        let di = h.d_idx as usize;
        let ai = h.a_idx as usize;
        let ad = &st.atoms[di];
        let aa = &st.atoms[ai];
        let rd = &st.residues[ad.res_idx];
        let ra = &st.residues[aa.res_idx];

        format_res_label(&mut line, rd, &ad.name, cyh_mode);
        format_res_label(&mut line, ra, &aa.name, cyh_mode);

        let cat_d = chem.atom_cat[di] as char;
        let cat_a = chem.atom_cat[ai] as char;

        let (num_aas, ca_dist) = if rd.is_het || ra.is_het {
            (-2i32, -1.0f64)
        } else if ad.res_idx == aa.res_idx {
            (0i32, -1.0f64)
        } else {
            let ca = if rd.ca_idx >= 0 && ra.ca_idx >= 0 {
                dist2_f64(&st.atoms[rd.ca_idx as usize], &st.atoms[ra.ca_idx as usize]).sqrt()
            } else {
                -1.0
            };
            let sep = if rd.chain_seg >= 0 && rd.chain_seg == ra.chain_seg {
                (rd.seq_pos - ra.seq_pos).abs()
            } else {
                -1
            };
            (sep, ca)
        };

        let _ = writeln!(
            line,
            "{:4.2} {}{} {:3} {:5.2} {:5.1} {:5.2} {:5.1} {:5.1} {:5}",
            h.da,
            cat_d,
            cat_a,
            num_aas,
            ca_dist,
            h.dha,
            h.ha,
            h.haaa,
            h.daaa,
            idx + 1
        );
        w.write_all(line.as_bytes())
            .map_err(|e| format!("failed to write {}: {}", out_path.display(), e))?;
    }
    w.flush()
        .map_err(|e| format!("failed to flush {}: {}", out_path.display(), e))
}

/// Write protonated PDB file (<stem>.h) when -O is requested.
pub fn write_protonated_pdb(
    out_path: &Path,
    st: &Structure,
    chem: &ChemData,
) -> Result<(), String> {
    let f = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {}", out_path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 16, f);
    let mut serial = 1i32;

    for (ai, a) in st.atoms.iter().enumerate() {
        let r = &st.residues[a.res_idx];
        let rec = if a.is_het { "HETATM" } else { "ATOM  " };
        let ch = if r.chain == b'-' { ' ' } else { r.chain as char };
        let ic = if r.icode == b'-' { ' ' } else { r.icode as char };
        let rn = std::str::from_utf8(&r.resname).unwrap_or("UNK");
        let nm = std::str::from_utf8(&a.raw_name).unwrap_or(" X  ");
        writeln!(
            w,
            "{}{:5} {} {:>3} {}{:4}{}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}",
            rec, serial, nm, rn, ch, r.resseq, ic, a.x, a.y, a.z, a.occ, a.bfac
        )
        .map_err(|e| format!("failed to write {}: {}", out_path.display(), e))?;
        serial += 1;

        let f_atom = chem.flags[ai];
        let dkind = (f_atom >> 2) & 0x03;
        if dkind == DKIND_FIXED {
            let nh = ((f_atom >> 4) & 0x03) as usize;
            for k in 0..nh {
                let hname = if nh == 1 {
                    " H  ".to_string()
                } else {
                    format!("{}H  ", k + 1)
                };
                writeln!(
                    w,
                    "{}{:5} {} {:>3} {}{:4}{}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}",
                    rec,
                    serial,
                    hname,
                    rn,
                    ch,
                    r.resseq,
                    ic,
                    chem.hx[ai * 3 + k],
                    chem.hy[ai * 3 + k],
                    chem.hz[ai * 3 + k],
                    a.occ,
                    a.bfac
                )
                .map_err(|e| format!("failed to write {}: {}", out_path.display(), e))?;
                serial += 1;
            }
        } else if dkind == DKIND_CONE {
            // Emit one representative staggered H on the cone
            let ux = chem.hx[ai * 3];
            let uy = chem.hy[ai * 3];
            let uz = chem.hz[ai * 3];
            let r_cos = chem.hx[ai * 3 + 1];
            let r_sin = chem.hy[ai * 3 + 1];
            let (mut rx, mut ry, mut rz) = if ux.abs() <= uy.abs() {
                (1.0, 0.0, 0.0)
            } else {
                (0.0, 1.0, 0.0)
            };
            let dp = rx * ux + ry * uy + rz * uz;
            rx -= dp * ux;
            ry -= dp * uy;
            rz -= dp * uz;
            let inv = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt();
            let hx = a.x + r_cos * ux + r_sin * rx * inv;
            let hy = a.y + r_cos * uy + r_sin * ry * inv;
            let hz = a.z + r_cos * uz + r_sin * rz * inv;
            writeln!(
                w,
                "{}{:5}  H   {:>3} {}{:4}{}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}",
                rec, serial, rn, ch, r.resseq, ic, hx, hy, hz, a.occ, a.bfac
            )
            .map_err(|e| format!("failed to write {}: {}", out_path.display(), e))?;
            serial += 1;
        }
    }
    writeln!(w, "END").map_err(|e| format!("failed to write END to {}: {}", out_path.display(), e))?;
    w.flush()
        .map_err(|e| format!("failed to flush {}: {}", out_path.display(), e))
}

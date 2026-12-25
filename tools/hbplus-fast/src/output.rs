//! Deterministic HBPLUS v3.2 .hb2 / .nb2 and -O protonated .h output writers.

use crate::chem::{ChemData, DKIND_CONE, DKIND_FIXED};
use crate::ffi::HbHit;
use crate::pdb::{canonical_aa, dist2_f64, Residue, Structure};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn push_i32_pad(buf: &mut Vec<u8>, val: i32, width: usize) {
    let mut tmp = [b' '; 16];
    let neg = val < 0;
    let mut v = if neg { -(val as i64) } else { val as i64 } as u64;
    let mut pos = 16usize;
    if v == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        while v > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    if neg {
        pos -= 1;
        tmp[pos] = b'-';
    }
    let len = 16 - pos;
    for _ in len..width {
        buf.push(b' ');
    }
    buf.extend_from_slice(&tmp[pos..]);
}

/// Fast fixed-point formatter matching Rust `{:width.1}` byte-for-byte.
/// Falls back to `std::fmt` near exact `.x5` ties for 100% round-to-even fidelity.
#[inline]
fn push_f64_1(buf: &mut Vec<u8>, val: f64, width: usize, fallback: &mut String) {
    if val.is_finite() && (-999.0..9999.0).contains(&val) {
        let scaled = val * 10.0;
        let floor_s = scaled.floor();
        let frac = scaled - floor_s;
        if (frac - 0.5).abs() > 1e-4 {
            let rounded = (scaled + if val >= 0.0 { 0.5 } else { -0.5 }) as i64;
            let neg = rounded < 0;
            let mag = rounded.unsigned_abs();
            let ipart = mag / 10;
            let fpart = (mag % 10) as u8;
            let mut tmp = [0u8; 12];
            let mut pos = 12usize;
            pos -= 1;
            tmp[pos] = b'0' + fpart;
            pos -= 1;
            tmp[pos] = b'.';
            let mut iv = ipart;
            if iv == 0 {
                pos -= 1;
                tmp[pos] = b'0';
            } else {
                while iv > 0 {
                    pos -= 1;
                    tmp[pos] = b'0' + (iv % 10) as u8;
                    iv /= 10;
                }
            }
            if neg {
                pos -= 1;
                tmp[pos] = b'-';
            }
            let len = 12 - pos;
            for _ in len..width {
                buf.push(b' ');
            }
            buf.extend_from_slice(&tmp[pos..]);
            return;
        }
    }
    fallback.clear();
    let _ = write!(fallback, "{:width$.1}", val, width = width);
    buf.extend_from_slice(fallback.as_bytes());
}

/// Fast fixed-point formatter matching Rust `{:width.2}` byte-for-byte.
/// Falls back to `std::fmt` near exact `.xx5` ties for 100% round-to-even fidelity.
#[inline]
fn push_f64_2(buf: &mut Vec<u8>, val: f64, width: usize, fallback: &mut String) {
    if val.is_finite() && (-99.0..999.0).contains(&val) {
        let scaled = val * 100.0;
        let floor_s = scaled.floor();
        let frac = scaled - floor_s;
        if (frac - 0.5).abs() > 1e-4 {
            let rounded = (scaled + if val >= 0.0 { 0.5 } else { -0.5 }) as i64;
            let neg = rounded < 0;
            let mag = rounded.unsigned_abs();
            let ipart = mag / 100;
            let fpart = (mag % 100) as u8;
            let mut tmp = [0u8; 12];
            let mut pos = 12usize;
            pos -= 1;
            tmp[pos] = b'0' + (fpart % 10);
            pos -= 1;
            tmp[pos] = b'0' + (fpart / 10);
            pos -= 1;
            tmp[pos] = b'.';
            let mut iv = ipart;
            if iv == 0 {
                pos -= 1;
                tmp[pos] = b'0';
            } else {
                while iv > 0 {
                    pos -= 1;
                    tmp[pos] = b'0' + (iv % 10) as u8;
                    iv /= 10;
                }
            }
            if neg {
                pos -= 1;
                tmp[pos] = b'-';
            }
            let len = 12 - pos;
            for _ in len..width {
                buf.push(b' ');
            }
            buf.extend_from_slice(&tmp[pos..]);
            return;
        }
    }
    fallback.clear();
    let _ = write!(fallback, "{:width$.2}", val, width = width);
    buf.extend_from_slice(fallback.as_bytes());
}

fn push_u4_zero(buf: &mut Vec<u8>, v: u32) {
    buf.push(b'0' + ((v / 1000) % 10) as u8);
    buf.push(b'0' + ((v / 100) % 10) as u8);
    buf.push(b'0' + ((v / 10) % 10) as u8);
    buf.push(b'0' + (v % 10) as u8);
}

fn push_u3_zero(buf: &mut Vec<u8>, v: u32) {
    buf.push(b'0' + ((v / 100) % 10) as u8);
    buf.push(b'0' + ((v / 10) % 10) as u8);
    buf.push(b'0' + (v % 10) as u8);
}

fn push_res_label_bytes(buf: &mut Vec<u8>, r: &Residue, atom_name: &[u8; 4], cyh_mode: bool) {
    buf.push(r.chain);
    if r.resseq < 0 {
        buf.push(b'-');
        push_u3_zero(buf, ((-r.resseq) % 1000) as u32);
    } else {
        push_u4_zero(buf, (r.resseq % 10000) as u32);
    }
    buf.push(r.icode);
    let rname: [u8; 3] =
        if cyh_mode && r.is_std_aa && canonical_aa(&r.resname) == *b"CYS" && !r.is_disulphide {
            *b"CYH"
        } else {
            r.resname
        };
    buf.extend_from_slice(&rname);
    buf.push(b' ');
    buf.extend_from_slice(atom_name);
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
    let mut out = Vec::with_capacity(hits.len().saturating_mul(88).min(1 << 20) + 640);
    out.extend_from_slice(
        b"HBPLUS Hydrogen Bond Calculator v 3.2            hbplus-fast 0.2.0       \n\
          (c) I McDonald, D Naylor, D Jones and J Thornton 1993 All Rights Reserved.\n\
          Citing HBPLUS in publications that use these results is condition of use.\n",
    );
    let mut line = String::with_capacity(128);
    let _ = writeln!(
        line,
        "{:<4} <- Brookhaven Code \"{}\" <- PDB file",
        st.pdb_code, st.path_str
    );
    out.extend_from_slice(line.as_bytes());
    out.extend_from_slice(
        b"<---DONOR---> <-ACCEPTOR-->    atom                        ^               \n\
          c    i                          cat <-CA-CA->   ^        H-A-AA   ^      H- \n\
          h    n   atom  resd res      DA  || num        DHA   H-A  angle D-A-AA Bond\n\
          n    s   type  num  typ     dist DA aas  dist angle  dist       angle   num\n",
    );

    for (idx, h) in hits.iter().enumerate() {
        let di = h.d_idx as usize;
        let ai = h.a_idx as usize;
        let ad = &st.atoms[di];
        let aa = &st.atoms[ai];
        let rd = &st.residues[ad.res_idx];
        let ra = &st.residues[aa.res_idx];

        push_res_label_bytes(&mut out, rd, &ad.name, cyh_mode);
        push_res_label_bytes(&mut out, ra, &aa.name, cyh_mode);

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

        push_f64_2(&mut out, h.da, 4, &mut line);
        out.push(b' ');
        out.push(cat_d as u8);
        out.push(cat_a as u8);
        out.push(b' ');
        push_i32_pad(&mut out, num_aas, 3);
        out.push(b' ');
        push_f64_2(&mut out, ca_dist, 5, &mut line);
        out.push(b' ');
        push_f64_1(&mut out, h.dha, 5, &mut line);
        out.push(b' ');
        push_f64_2(&mut out, h.ha, 5, &mut line);
        out.push(b' ');
        push_f64_1(&mut out, h.haaa, 5, &mut line);
        out.push(b' ');
        push_f64_1(&mut out, h.daaa, 5, &mut line);
        out.push(b' ');
        push_i32_pad(&mut out, (idx + 1) as i32, 5);
        out.push(b'\n');
        if out.len() >= (1 << 16) {
            w.write_all(&out)
                .map_err(|e| format!("failed to write {}: {}", out_path.display(), e))?;
            out.clear();
        }
    }
    if !out.is_empty() {
        w.write_all(&out)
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

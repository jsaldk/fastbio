//! Fast buffered writers for MSMS v2.6.1 compatible .vert, .face, and .area outputs.
//! Uses parallel fixed-point ASCII formatting to eliminate single-thread float
//! serialization bottlenecks on large complexes (e.g., 500k vertices / 1M faces).

use crate::input::AtomSet;
use crate::surface::{ComponentArea, ComponentMesh};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Fast width-9, 3-decimal fixed-point formatter identical to `format!("{:9.3}", v)`.
#[inline]
fn push_f9_3(buf: &mut Vec<u8>, v: f64) {
    let mut scaled = (v * 1000.0).round() as i64;
    let neg = scaled < 0;
    if neg {
        scaled = -scaled;
    }
    let ip = (scaled / 1000) as u64;
    let fp = (scaled % 1000) as u64;

    let mut tmp = [0u8; 24];
    let mut pos = 24usize;
    pos -= 1;
    tmp[pos] = b'0' + (fp % 10) as u8;
    pos -= 1;
    tmp[pos] = b'0' + ((fp / 10) % 10) as u8;
    pos -= 1;
    tmp[pos] = b'0' + (fp / 100) as u8;
    pos -= 1;
    tmp[pos] = b'.';
    if ip == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        let mut x = ip;
        while x > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (x % 10) as u8;
            x /= 10;
        }
    }
    if neg {
        pos -= 1;
        tmp[pos] = b'-';
    }
    let len = 24 - pos;
    if len < 9 {
        for _ in 0..(9 - len) {
            buf.push(b' ');
        }
    }
    buf.extend_from_slice(&tmp[pos..24]);
}

#[inline]
fn push_i_width(buf: &mut Vec<u8>, v: i32, width: usize) {
    let mut tmp = [0u8; 16];
    let mut pos = 16usize;
    let neg = v < 0;
    let mut x = if neg { -(v as i64) } else { v as i64 } as u64;
    if x == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        while x > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (x % 10) as u8;
            x /= 10;
        }
    }
    if neg {
        pos -= 1;
        tmp[pos] = b'-';
    }
    let len = 16 - pos;
    if len < width {
        for _ in 0..(width - len) {
            buf.push(b' ');
        }
    }
    buf.extend_from_slice(&tmp[pos..16]);
}

pub fn write_mesh_files(
    prefix: &str,
    input_label: &str,
    atoms: &AtomSet,
    mesh: &ComponentMesh,
    density: f64,
    probe_radius: f64,
    no_header: bool,
    threads: usize,
) -> Result<(), String> {
    let base = if mesh.comp_id == 0 {
        prefix.to_string()
    } else {
        format!("{}_{}", prefix, mesh.comp_id)
    };
    let vert_path = format!("{}.vert", base);
    let face_path = format!("{}.face", base);
    let nt = threads.max(1);

    // Format and write .vert in parallel chunks.
    {
        let nv = mesh.vx.len();
        let n_chunks = if nv < 4096 { 1 } else { nt.min(16) };
        let chunk = (nv + n_chunks - 1) / n_chunks;
        let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); n_chunks];
        std::thread::scope(|s| {
            for (ci, bslot) in bufs.iter_mut().enumerate() {
                let lo = ci * chunk;
                let hi = (lo + chunk).min(nv);
                if lo >= hi {
                    continue;
                }
                s.spawn(move || {
                    let mut b = Vec::with_capacity((hi - lo) * 84);
                    for i in lo..hi {
                        push_f9_3(&mut b, mesh.vx[i]);
                        b.push(b' ');
                        push_f9_3(&mut b, mesh.vy[i]);
                        b.push(b' ');
                        push_f9_3(&mut b, mesh.vz[i]);
                        b.push(b' ');
                        push_f9_3(&mut b, mesh.nx[i]);
                        b.push(b' ');
                        push_f9_3(&mut b, mesh.ny[i]);
                        b.push(b' ');
                        push_f9_3(&mut b, mesh.nz[i]);
                        b.push(b' ');
                        push_i_width(&mut b, mesh.v_face_idx[i], 7);
                        b.push(b' ');
                        let sp = mesh.v_sphere[i];
                        push_i_width(&mut b, sp, 7);
                        b.push(b' ');
                        push_i_width(&mut b, mesh.v_type[i], 2);
                        b.push(b' ');
                        if atoms.has_names {
                            if let Some(nm) = atoms.names.get((sp - 1).max(0) as usize) {
                                b.extend_from_slice(nm.as_bytes());
                            }
                        }
                        b.push(b'\n');
                    }
                    *bslot = b;
                });
            }
        });

        let f = File::create(Path::new(&vert_path))
            .map_err(|e| format!("cannot create '{}': {}", vert_path, e))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        if !no_header {
            writeln!(w, "# MSMS solvent excluded surface vertices for {}", input_label)
                .map_err(|e| e.to_string())?;
            writeln!(w, "#vertex #sphere density probe_r").map_err(|e| e.to_string())?;
            writeln!(
                w,
                "{:7} {:7} {:5.2} {:5.2}",
                nv,
                atoms.len(),
                density,
                probe_radius
            )
            .map_err(|e| e.to_string())?;
        }
        for b in &bufs {
            w.write_all(b).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // Format and write .face in parallel chunks.
    {
        let nf = mesh.f_v1.len();
        let n_chunks = if nf < 4096 { 1 } else { nt.min(16) };
        let chunk = (nf + n_chunks - 1) / n_chunks;
        let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); n_chunks];
        std::thread::scope(|s| {
            for (ci, bslot) in bufs.iter_mut().enumerate() {
                let lo = ci * chunk;
                let hi = (lo + chunk).min(nf);
                if lo >= hi {
                    continue;
                }
                s.spawn(move || {
                    let mut b = Vec::with_capacity((hi - lo) * 32);
                    for i in lo..hi {
                        push_i_width(&mut b, mesh.f_v1[i], 6);
                        b.push(b' ');
                        push_i_width(&mut b, mesh.f_v2[i], 6);
                        b.push(b' ');
                        push_i_width(&mut b, mesh.f_v3[i], 6);
                        b.push(b' ');
                        push_i_width(&mut b, mesh.f_type[i], 2);
                        b.push(b' ');
                        push_i_width(&mut b, mesh.f_ses_idx[i], 6);
                        b.push(b'\n');
                    }
                    *bslot = b;
                });
            }
        });

        let f = File::create(Path::new(&face_path))
            .map_err(|e| format!("cannot create '{}': {}", face_path, e))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        if !no_header {
            writeln!(w, "# MSMS solvent excluded surface faces for {}", input_label)
                .map_err(|e| e.to_string())?;
            writeln!(w, "#faces  #sphere density probe_r").map_err(|e| e.to_string())?;
            writeln!(
                w,
                "{:7} {:7} {:5.2} {:5.2}",
                nf,
                atoms.len(),
                density,
                probe_radius
            )
            .map_err(|e| e.to_string())?;
        }
        for b in &bufs {
            w.write_all(b).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}

pub fn write_area_file(
    prefix: &str,
    atoms: &AtomSet,
    areas: &[ComponentArea],
) -> Result<(), String> {
    let path = if prefix.ends_with(".area") {
        prefix.to_string()
    } else {
        format!("{}.area", prefix)
    };
    let f = File::create(Path::new(&path))
        .map_err(|e| format!("cannot create '{}': {}", path, e))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    write!(w, " Atom# ").map_err(|e| e.to_string())?;
    for a in areas {
        write!(w, "  ses_{:<2}  sas_{:<2}", a.comp_id, a.comp_id).map_err(|e| e.to_string())?;
    }
    writeln!(w, " ").map_err(|e| e.to_string())?;

    for i in 0..atoms.len() {
        write!(w, "{:6} ", i).map_err(|e| e.to_string())?;
        for a in areas {
            write!(w, "{:8.4} {:7.4} ", a.atom_ses[i], a.atom_sas[i])
                .map_err(|e| e.to_string())?;
        }
        if atoms.has_names {
            writeln!(w, "{}", atoms.names[i]).map_err(|e| e.to_string())?;
        } else {
            writeln!(w).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

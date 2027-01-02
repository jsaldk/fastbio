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
fn fmt_f9_3(dst: &mut [u8], mut cursor: usize, v: f64) -> usize {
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
        let pad = 9 - len;
        dst[cursor..cursor + pad].fill(b' ');
        cursor += pad;
    }
    dst[cursor..cursor + len].copy_from_slice(&tmp[pos..24]);
    cursor + len
}

#[inline]
fn fmt_i_width(dst: &mut [u8], mut cursor: usize, v: i32, width: usize) -> usize {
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
        let pad = width - len;
        dst[cursor..cursor + pad].fill(b' ');
        cursor += pad;
    }
    dst[cursor..cursor + len].copy_from_slice(&tmp[pos..16]);
    cursor + len
}

#[inline]
fn fmt_f_w_4(dst: &mut [u8], mut cursor: usize, v: f64, width: usize) -> usize {
    let mut scaled = (v * 10000.0).round() as i64;
    let neg = scaled < 0;
    if neg {
        scaled = -scaled;
    }
    let ip = (scaled / 10000) as u64;
    let fp = (scaled % 10000) as u64;

    let mut tmp = [0u8; 24];
    let mut pos = 24usize;
    pos -= 1;
    tmp[pos] = b'0' + (fp % 10) as u8;
    pos -= 1;
    tmp[pos] = b'0' + ((fp / 10) % 10) as u8;
    pos -= 1;
    tmp[pos] = b'0' + ((fp / 100) % 10) as u8;
    pos -= 1;
    tmp[pos] = b'0' + (fp / 1000) as u8;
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
    if len < width {
        let pad = width - len;
        dst[cursor..cursor + pad].fill(b' ');
        cursor += pad;
    }
    dst[cursor..cursor + len].copy_from_slice(&tmp[pos..24]);
    cursor + len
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

    // Format and write .vert and .face concurrently in bounded parallel waves
    // (~20 MiB peak buffer vs ~190 MiB full-buffer, and only ~9 waves -> zero spawn overhead).
    let nt_half = (nt / 2).max(1);
    let mut r_vert: Result<(), String> = Ok(());
    let mut r_face: Result<(), String> = Ok(());

    std::thread::scope(|outer| {
        outer.spawn(|| {
            r_vert = (|| -> Result<(), String> {
                let nv = mesh.vx.len();
                let f = File::create(Path::new(&vert_path))
                    .map_err(|e| format!("cannot create '{}': {}", vert_path, e))?;
                let mut w = BufWriter::with_capacity(4 << 20, f);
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
                const VERT_WAVE: usize = 262_144;
                let n_chunks = if nv < 4096 { 1 } else { nt_half.min(8) };
                let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); n_chunks];
                let mut wave_lo = 0usize;
                while wave_lo < nv {
                    let wave_hi = (wave_lo + VERT_WAVE).min(nv);
                    let wlen = wave_hi - wave_lo;
                    let chunk = (wlen + n_chunks - 1) / n_chunks;
                    std::thread::scope(|s| {
                        for (ci, bslot) in bufs.iter_mut().enumerate() {
                            let lo = wave_lo + ci * chunk;
                            let hi = (lo + chunk).min(wave_hi);
                            bslot.clear();
                            if lo >= hi {
                                continue;
                            }
                            s.spawn(move || {
                                let need = (hi - lo) * 84;
                                if bslot.capacity() < need {
                                    bslot.reserve(need - bslot.len());
                                }
                                let mut line = [0u8; 160];
                                for i in lo..hi {
                                    let mut c = 0usize;
                                    c = fmt_f9_3(&mut line, c, mesh.vx[i]);
                                    line[c] = b' '; c += 1;
                                    c = fmt_f9_3(&mut line, c, mesh.vy[i]);
                                    line[c] = b' '; c += 1;
                                    c = fmt_f9_3(&mut line, c, mesh.vz[i]);
                                    line[c] = b' '; c += 1;
                                    c = fmt_f9_3(&mut line, c, mesh.nx[i]);
                                    line[c] = b' '; c += 1;
                                    c = fmt_f9_3(&mut line, c, mesh.ny[i]);
                                    line[c] = b' '; c += 1;
                                    c = fmt_f9_3(&mut line, c, mesh.nz[i]);
                                    line[c] = b' '; c += 1;
                                    c = fmt_i_width(&mut line, c, mesh.v_face_idx[i], 7);
                                    line[c] = b' '; c += 1;
                                    let sp = mesh.v_sphere[i];
                                    c = fmt_i_width(&mut line, c, sp, 7);
                                    line[c] = b' '; c += 1;
                                    c = fmt_i_width(&mut line, c, mesh.v_type[i], 2);
                                    line[c] = b' '; c += 1;
                                    if atoms.has_names {
                                        let nb = atoms.name_bytes((sp - 1).max(0) as usize);
                                        if !nb.is_empty() {
                                            if c + nb.len() + 1 <= line.len() {
                                                line[c..c + nb.len()].copy_from_slice(nb);
                                                c += nb.len();
                                            } else {
                                                bslot.extend_from_slice(&line[..c]);
                                                bslot.extend_from_slice(nb);
                                                bslot.push(b'\n');
                                                continue;
                                            }
                                        }
                                    }
                                    line[c] = b'\n'; c += 1;
                                    bslot.extend_from_slice(&line[..c]);
                                }
                            });
                        }
                    });
                    for b in &bufs {
                        if !b.is_empty() {
                            w.write_all(b).map_err(|e| e.to_string())?;
                        }
                    }
                    wave_lo = wave_hi;
                }
                w.flush().map_err(|e| e.to_string())
            })();
        });

        outer.spawn(|| {
            r_face = (|| -> Result<(), String> {
                let nf = mesh.f_v1.len();
                let f = File::create(Path::new(&face_path))
                    .map_err(|e| format!("cannot create '{}': {}", face_path, e))?;
                let mut w = BufWriter::with_capacity(4 << 20, f);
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
                const FACE_WAVE: usize = 524_288;
                let n_chunks = if nf < 4096 { 1 } else { nt_half.min(8) };
                let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); n_chunks];
                let mut wave_lo = 0usize;
                while wave_lo < nf {
                    let wave_hi = (wave_lo + FACE_WAVE).min(nf);
                    let wlen = wave_hi - wave_lo;
                    let chunk = (wlen + n_chunks - 1) / n_chunks;
                    std::thread::scope(|s| {
                        for (ci, bslot) in bufs.iter_mut().enumerate() {
                            let lo = wave_lo + ci * chunk;
                            let hi = (lo + chunk).min(wave_hi);
                            bslot.clear();
                            if lo >= hi {
                                continue;
                            }
                            s.spawn(move || {
                                let need = (hi - lo) * 32;
                                if bslot.capacity() < need {
                                    bslot.reserve(need - bslot.len());
                                }
                                let mut line = [0u8; 64];
                                for i in lo..hi {
                                    let mut c = 0usize;
                                    c = fmt_i_width(&mut line, c, mesh.f_v1[i], 6);
                                    line[c] = b' '; c += 1;
                                    c = fmt_i_width(&mut line, c, mesh.f_v2[i], 6);
                                    line[c] = b' '; c += 1;
                                    c = fmt_i_width(&mut line, c, mesh.f_v3[i], 6);
                                    line[c] = b' '; c += 1;
                                    c = fmt_i_width(&mut line, c, mesh.f_type[i], 2);
                                    line[c] = b' '; c += 1;
                                    c = fmt_i_width(&mut line, c, mesh.f_ses_idx[i], 6);
                                    line[c] = b'\n'; c += 1;
                                    bslot.extend_from_slice(&line[..c]);
                                }
                            });
                        }
                    });
                    for b in &bufs {
                        if !b.is_empty() {
                            w.write_all(b).map_err(|e| e.to_string())?;
                        }
                    }
                    wave_lo = wave_hi;
                }
                w.flush().map_err(|e| e.to_string())
            })();
        });
    });
    r_vert?;
    r_face?;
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

    let mut line = [0u8; 256];
    for i in 0..atoms.len() {
        let mut c = fmt_i_width(&mut line, 0, i as i32, 6);
        line[c] = b' '; c += 1;
        for a in areas {
            if c + 24 > line.len() {
                w.write_all(&line[..c]).map_err(|e| e.to_string())?;
                c = 0;
            }
            c = fmt_f_w_4(&mut line, c, a.atom_ses[i], 8);
            line[c] = b' '; c += 1;
            c = fmt_f_w_4(&mut line, c, a.atom_sas[i], 7);
            line[c] = b' '; c += 1;
        }
        if atoms.has_names {
            let nb = atoms.name_bytes(i);
            if c + nb.len() + 1 <= line.len() {
                line[c..c + nb.len()].copy_from_slice(nb);
                c += nb.len();
                line[c] = b'\n'; c += 1;
                w.write_all(&line[..c]).map_err(|e| e.to_string())?;
            } else {
                w.write_all(&line[..c]).map_err(|e| e.to_string())?;
                w.write_all(nb).map_err(|e| e.to_string())?;
                w.write_all(b"\n").map_err(|e| e.to_string())?;
            }
        } else {
            line[c] = b'\n'; c += 1;
            w.write_all(&line[..c]).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

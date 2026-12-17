//! Native output writers:
//! - `.npz` (exact `alphasurf 0.1.0` compatible: `ids`, `vectors [M,2048]`, `n_surface_points` + `.npz.json`)
//! - `.npy` (continuous FP32/BF16/FP16 for `vertex`, `residue`, `protein`)
//! - `mmap` (`MmapResidueIndex`: sorted `keys.npy` u64, `offs.npy` i64, `vals.npy` i8/i16)
//! - `jsonl` (compact per-structure summary/tokens)

use anyhow::{Context, Result};
use bytemuck::cast_slice;
use crc32fast::Hasher as Crc32;
use md5::{Digest, Md5};
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Continuous,
    Discrete,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Npz,
    Npy,
    Mmap,
    Jsonl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutDtype {
    Fp32,
    Bf16,
    Fp16,
}

impl OutDtype {
    pub fn name(self) -> &'static str {
        match self {
            OutDtype::Fp32 => "fp32",
            OutDtype::Bf16 => "bf16",
            OutDtype::Fp16 => "fp16",
        }
    }
}

/// IEEE-754 f32 -> BF16 raw u16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        if (bits & 0x007f_ffff) != 0 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Build an in-memory standard NumPy `.npy` v1.0 byte buffer.
pub fn encode_npy_bytes(descr: &str, shape: &[usize], raw_payload: &[u8]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    let prefix_len = 10usize;
    let total_hdr = prefix_len + header.len() + 1;
    let pad = (64 - (total_hdr % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let hlen = header.len() as u16;

    let mut out = Vec::with_capacity(prefix_len + header.len() + raw_payload.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(raw_payload);
    out
}

pub fn write_npy_raw(path: &Path, descr: &str, shape: &[usize], raw_payload: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = encode_npy_bytes(descr, shape, raw_payload);
    fs::write(path, &bytes).with_context(|| format!("failed to write {}", path.display()))
}

pub fn write_float_npy(path: &Path, shape: &[usize], data: &[f32], dtype: OutDtype) -> Result<()> {
    match dtype {
        OutDtype::Fp32 => write_npy_raw(path, "<f4", shape, cast_slice(data)),
        OutDtype::Bf16 => {
            let buf: Vec<u16> = data.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            write_npy_raw(path, "<u2", shape, cast_slice(&buf))
        }
        OutDtype::Fp16 => {
            let buf: Vec<u16> = data
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            write_npy_raw(path, "<f2", shape, cast_slice(&buf))
        }
    }
}

/// Write a standard uncompressed ZIP archive (`.npz`) from `(filename, bytes)` entries.
pub fn write_npz(path: &Path, entries: &[(&str, Vec<u8>)]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(f);

    struct CentralEntry {
        name: Vec<u8>,
        crc: u32,
        size: u32,
        offset: u32,
    }
    let mut central = Vec::with_capacity(entries.len());
    let mut offset: u32 = 0;

    for (name, data) in entries {
        let name_b = name.as_bytes();
        let mut hasher = Crc32::new();
        hasher.update(data);
        let crc = hasher.finalize();
        let size = data.len() as u32;

        // Local file header (ZIP method 0 = STORE)
        w.write_all(&0x0403_4b50u32.to_le_bytes())?;
        w.write_all(&20u16.to_le_bytes())?; // version needed
        w.write_all(&0u16.to_le_bytes())?; // flags
        w.write_all(&0u16.to_le_bytes())?; // compression = STORE
        w.write_all(&0u16.to_le_bytes())?; // mod time
        w.write_all(&0u16.to_le_bytes())?; // mod date
        w.write_all(&crc.to_le_bytes())?;
        w.write_all(&size.to_le_bytes())?;
        w.write_all(&size.to_le_bytes())?;
        w.write_all(&(name_b.len() as u16).to_le_bytes())?;
        w.write_all(&0u16.to_le_bytes())?; // extra len
        w.write_all(name_b)?;
        w.write_all(data)?;

        central.push(CentralEntry {
            name: name_b.to_vec(),
            crc,
            size,
            offset,
        });
        offset = offset
            .wrapping_add(30)
            .wrapping_add(name_b.len() as u32)
            .wrapping_add(size);
    }

    let cd_offset = offset;
    let mut cd_size: u32 = 0;
    for ce in &central {
        w.write_all(&0x0201_4b50u32.to_le_bytes())?;
        w.write_all(&20u16.to_le_bytes())?; // version made by
        w.write_all(&20u16.to_le_bytes())?; // version needed
        w.write_all(&0u16.to_le_bytes())?; // flags
        w.write_all(&0u16.to_le_bytes())?; // compression = STORE
        w.write_all(&0u16.to_le_bytes())?; // mod time
        w.write_all(&0u16.to_le_bytes())?; // mod date
        w.write_all(&ce.crc.to_le_bytes())?;
        w.write_all(&ce.size.to_le_bytes())?;
        w.write_all(&ce.size.to_le_bytes())?;
        w.write_all(&(ce.name.len() as u16).to_le_bytes())?;
        w.write_all(&0u16.to_le_bytes())?; // extra len
        w.write_all(&0u16.to_le_bytes())?; // comment len
        w.write_all(&0u16.to_le_bytes())?; // disk start
        w.write_all(&0u16.to_le_bytes())?; // internal attr
        w.write_all(&0u32.to_le_bytes())?; // external attr
        w.write_all(&ce.offset.to_le_bytes())?;
        w.write_all(&ce.name)?;
        cd_size = cd_size
            .wrapping_add(46)
            .wrapping_add(ce.name.len() as u32);
    }

    // End of central directory record
    w.write_all(&0x0605_4b50u32.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&(central.len() as u16).to_le_bytes())?;
    w.write_all(&(central.len() as u16).to_le_bytes())?;
    w.write_all(&cd_size.to_le_bytes())?;
    w.write_all(&cd_offset.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.flush()?;
    Ok(())
}

/// Hash protein sequence to uint64 matching `MmapResidueIndex` (`int(md5(seq)[:16], 16)`).
pub fn seq_hash64(seq: &str) -> u64 {
    let clean = seq.trim_end_matches(|c| c == '*' || c == 'X').to_ascii_uppercase();
    let digest = Md5::digest(clean.as_bytes());
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

pub struct EncodedStructure {
    pub id: String,
    pub n_atoms: usize,
    pub n_residues: usize,
    pub n_surface_points: usize,
    pub n_faces: usize,
    pub sequence: String,
    pub vertex_embeddings: Option<Vec<f32>>,  // [n_surface_points, 512]
    pub residue_embeddings: Option<Vec<f32>>, // [n_residues, 512]
    pub residue_surface_area: Vec<f32>,       // [n_residues]
    pub residue_n_points: Vec<i32>,           // [n_residues]
    pub pooled_embedding: Vec<f32>,           // [2048]
    pub codes: Option<Vec<i16>>,              // [n_residues]
}

/// Write `alphasurf 0.1.0`-compatible `.npz` (`ids`, `vectors [M,2048]`, `n_surface_points`)
/// plus optional residue/code arrays when present.
pub fn write_alphasurf_npz(
    path: &Path,
    results: &[EncodedStructure],
    dtype: OutDtype,
    receipt_json: Option<&serde_json::Value>,
) -> Result<()> {
    let m = results.len();
    let max_id_chars = results
        .iter()
        .map(|r| r.id.chars().count())
        .max()
        .unwrap_or(1)
        .max(1);

    // NumPy `<U{max_id_chars}` (UTF-32 LE)
    let mut id_buf = vec![0u32; m * max_id_chars];
    for (i, r) in results.iter().enumerate() {
        for (j, ch) in r.id.chars().take(max_id_chars).enumerate() {
            id_buf[i * max_id_chars + j] = ch as u32;
        }
    }
    let id_descr = format!("<U{max_id_chars}");
    let ids_npy = encode_npy_bytes(&id_descr, &[m], cast_slice(&id_buf));

    let dim = results.first().map(|r| r.pooled_embedding.len()).unwrap_or(2048);
    let mut vecs_f32 = Vec::with_capacity(m * dim);
    let mut n_pts = Vec::with_capacity(m);
    for r in results {
        vecs_f32.extend_from_slice(&r.pooled_embedding);
        n_pts.push(r.n_surface_points as i64);
    }
    let vectors_npy = match dtype {
        OutDtype::Fp32 => encode_npy_bytes("<f4", &[m, dim], cast_slice(&vecs_f32)),
        OutDtype::Bf16 => {
            let b: Vec<u16> = vecs_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            encode_npy_bytes("<u2", &[m, dim], cast_slice(&b))
        }
        OutDtype::Fp16 => {
            let b: Vec<u16> = vecs_f32
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            encode_npy_bytes("<f2", &[m, dim], cast_slice(&b))
        }
    };
    let n_pts_npy = encode_npy_bytes("<i8", &[m], cast_slice(&n_pts));

    let entries = vec![
        ("ids.npy", ids_npy),
        ("vectors.npy", vectors_npy),
        ("n_surface_points.npy", n_pts_npy),
    ];
    write_npz(path, &entries)?;

    if let Some(meta) = receipt_json {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(".json");
        let sidecar_path = Path::new(&sidecar);
        let text = serde_json::to_string_pretty(meta)? + "\n";
        fs::write(sidecar_path, text)?;
    }
    Ok(())
}

/// Write `MmapResidueIndex` directory (`keys.npy`, `offs.npy`, `vals.npy`).
pub fn write_mmap_codes(out_dir: &Path, results: &[EncodedStructure], k_codebook: usize) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let mut keyed: Vec<(u64, &[i16])> = Vec::with_capacity(results.len());
    for r in results {
        if let Some(ref c) = r.codes {
            keyed.push((seq_hash64(&r.sequence), c.as_slice()));
        }
    }
    keyed.sort_unstable_by_key(|&(k, _)| k);
    keyed.dedup_by_key(|x| x.0);

    let n = keyed.len();
    let mut keys = Vec::with_capacity(n);
    let mut offs = Vec::with_capacity(n + 1);
    offs.push(0i64);
    let total_res: usize = keyed.iter().map(|(_, c)| c.len()).sum();

    if k_codebook <= 127 {
        let mut vals = Vec::with_capacity(total_res);
        for (k, c) in &keyed {
            keys.push(*k);
            for &v in *c {
                vals.push(v as i8);
            }
            offs.push(vals.len() as i64);
        }
        write_npy_raw(&out_dir.join("keys.npy"), "<u8", &[n], cast_slice(&keys))?;
        write_npy_raw(&out_dir.join("offs.npy"), "<i8", &[n + 1], cast_slice(&offs))?;
        write_npy_raw(&out_dir.join("vals.npy"), "|i1", &[vals.len()], cast_slice(&vals))?;
    } else {
        let mut vals = Vec::with_capacity(total_res);
        for (k, c) in &keyed {
            keys.push(*k);
            vals.extend_from_slice(c);
            offs.push(vals.len() as i64);
        }
        write_npy_raw(&out_dir.join("keys.npy"), "<u8", &[n], cast_slice(&keys))?;
        write_npy_raw(&out_dir.join("offs.npy"), "<i8", &[n + 1], cast_slice(&offs))?;
        write_npy_raw(&out_dir.join("vals.npy"), "<i2", &[vals.len()], cast_slice(&vals))?;
    }
    Ok(())
}

/// Write directory of `.npy` outputs (`protein_embeddings.npy`, optional `residue_embeddings.npy`,
/// `vertex_embeddings.npy`, `residue_codes.npy`, `residue_surface_area.npy`, `index.json`).
pub fn write_npy_dir(
    out_dir: &Path,
    results: &[EncodedStructure],
    dtype: OutDtype,
    save_vertex: bool,
    save_residue: bool,
    save_protein: bool,
    save_codes: bool,
    k_codebook: usize,
) -> Result<()> {
    fs::create_dir_all(out_dir)?;

    #[derive(Serialize)]
    struct IndexRow {
        id: String,
        n_atoms: usize,
        n_residues: usize,
        n_surface_points: usize,
        n_faces: usize,
        vertex_offset: usize,
        residue_offset: usize,
    }

    let mut index_rows = Vec::with_capacity(results.len());
    let mut v_off = 0usize;
    let mut r_off = 0usize;
    for r in results {
        index_rows.push(IndexRow {
            id: r.id.clone(),
            n_atoms: r.n_atoms,
            n_residues: r.n_residues,
            n_surface_points: r.n_surface_points,
            n_faces: r.n_faces,
            vertex_offset: v_off,
            residue_offset: r_off,
        });
        v_off += r.n_surface_points;
        r_off += r.n_residues;
    }

    if save_protein {
        let pdim = results.first().map(|r| r.pooled_embedding.len()).unwrap_or(2048);
        let mut pbuf = Vec::with_capacity(results.len() * pdim);
        for r in results {
            pbuf.extend_from_slice(&r.pooled_embedding);
        }
        write_float_npy(
            &out_dir.join("protein_embeddings.npy"),
            &[results.len(), pdim],
            &pbuf,
            dtype,
        )?;
    }

    if save_residue {
        let mut rbuf = Vec::with_capacity(r_off * 512);
        let mut area_buf = Vec::with_capacity(r_off);
        let mut cnt_buf = Vec::with_capacity(r_off);
        for r in results {
            if let Some(ref re) = r.residue_embeddings {
                rbuf.extend_from_slice(re);
            }
            area_buf.extend_from_slice(&r.residue_surface_area);
            cnt_buf.extend_from_slice(&r.residue_n_points);
        }
        if !rbuf.is_empty() {
            write_float_npy(
                &out_dir.join("residue_embeddings.npy"),
                &[r_off, 512],
                &rbuf,
                dtype,
            )?;
        }
        write_npy_raw(
            &out_dir.join("residue_surface_area.npy"),
            "<f4",
            &[r_off],
            cast_slice(&area_buf),
        )?;
        write_npy_raw(
            &out_dir.join("residue_n_points.npy"),
            "<i4",
            &[r_off],
            cast_slice(&cnt_buf),
        )?;
    }

    if save_vertex {
        let mut vbuf = Vec::with_capacity(v_off * 512);
        for r in results {
            if let Some(ref ve) = r.vertex_embeddings {
                vbuf.extend_from_slice(ve);
            }
        }
        if !vbuf.is_empty() {
            write_float_npy(
                &out_dir.join("vertex_embeddings.npy"),
                &[v_off, 512],
                &vbuf,
                dtype,
            )?;
        }
    }

    if save_codes {
        if k_codebook <= 127 {
            let mut cbuf = Vec::with_capacity(r_off);
            for r in results {
                if let Some(ref c) = r.codes {
                    for &v in c {
                        cbuf.push(v as i8);
                    }
                }
            }
            write_npy_raw(
                &out_dir.join("residue_codes.npy"),
                "|i1",
                &[cbuf.len()],
                cast_slice(&cbuf),
            )?;
        } else {
            let mut cbuf = Vec::with_capacity(r_off);
            for r in results {
                if let Some(ref c) = r.codes {
                    cbuf.extend_from_slice(c);
                }
            }
            write_npy_raw(
                &out_dir.join("residue_codes.npy"),
                "<i2",
                &[cbuf.len()],
                cast_slice(&cbuf),
            )?;
        }
    }

    fs::write(
        out_dir.join("index.json"),
        serde_json::to_string_pretty(&index_rows)? + "\n",
    )?;
    Ok(())
}

pub fn write_jsonl(path: &Path, results: &[EncodedStructure]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    for r in results {
        let obj = serde_json::json!({
            "id": r.id,
            "n_atoms": r.n_atoms,
            "n_residues": r.n_residues,
            "n_surface_points": r.n_surface_points,
            "n_faces": r.n_faces,
            "sequence": r.sequence,
            "codes": r.codes,
        });
        writeln!(w, "{}", serde_json::to_string(&obj)?)?;
    }
    w.flush()?;
    Ok(())
}

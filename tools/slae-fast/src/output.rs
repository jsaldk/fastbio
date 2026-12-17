use anyhow::{Context, Result};
use bytemuck::cast_slice;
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
    Npy,
    Mmap,
    Jsonl,
    Tsv,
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

    pub fn npy_descr(self) -> &'static str {
        match self {
            OutDtype::Fp32 => "<f4",
            OutDtype::Bf16 => "<u2",
            OutDtype::Fp16 => "<f2",
        }
    }
}

/// Convert IEEE-754 f32 to BF16 raw u16 bits (round-to-nearest-even, preserving NaN/Inf).
#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        if (bits & 0x007f_ffff) != 0 {
            return ((bits >> 16) as u16) | 0x0040; // quiet NaN
        }
        return (bits >> 16) as u16; // Inf
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Convert IEEE-754 f32 to IEEE-754 f16 raw u16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        return sign | 0x7c00; // overflow -> Inf
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign; // underflow -> 0
        }
        let m = (mant | 0x0080_0000) >> (1 - h_exp);
        let round = ((m >> 13) & 1) + 0x0fff;
        return sign | ((m + round) >> 13) as u16;
    }
    let round = ((mant >> 13) & 1) + 0x0fff;
    let m_rounded = mant + round;
    if (m_rounded & 0x0080_0000) != 0 {
        let he = h_exp + 1;
        return if he >= 31 { sign | 0x7c00 } else { sign | ((he as u16) << 10) };
    }
    sign | ((h_exp as u16) << 10) | ((m_rounded >> 13) as u16)
}

pub fn write_float_npy(path: &Path, shape: &[usize], data: &[f32], dtype: OutDtype) -> Result<()> {
    match dtype {
        OutDtype::Fp32 => write_npy_raw(path, "<f4", shape, cast_slice(data)),
        OutDtype::Bf16 => {
            let buf: Vec<u16> = data.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            write_npy_raw(path, "<u2", shape, cast_slice(&buf))
        }
        OutDtype::Fp16 => {
            let buf: Vec<u16> = data.iter().map(|&v| f32_to_f16_bits(v)).collect();
            write_npy_raw(path, "<f2", shape, cast_slice(&buf))
        }
    }
}

pub struct EncodedProtein {
    pub id: String,
    pub n_residues: usize,
    pub n_atoms: usize,
    pub avg_neighbors: f32,
    pub sequence: String,
    pub plddt: Vec<f32>,
    pub atom_embeddings: Option<Vec<f32>>,    // [n_atoms, 128]
    pub residue_embeddings: Option<Vec<f32>>, // [n_residues, 128]
    pub protein_embedding: Option<[f32; 128]>,
    pub codes: Option<Vec<i16>>,              // [n_residues]
}

/// Write a standard NumPy .npy v1.0 header + raw little-endian payload.
pub fn write_npy_raw(path: &Path, descr: &str, shape: &[usize], raw: &[u8]) -> Result<()> {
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
    let total = prefix_len + header.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let hlen = header.len() as u16;

    let file = File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(b"\x93NUMPY\x01\x00")?;
    w.write_all(&hlen.to_le_bytes())?;
    w.write_all(header.as_bytes())?;
    w.write_all(raw)?;
    w.flush()?;
    Ok(())
}

#[derive(Serialize)]
struct ManifestEntry {
    id: String,
    n_residues: usize,
    n_atoms: usize,
    avg_neighbors: f32,
    res_offset: usize,
    atom_offset: usize,
    sequence: String,
}

#[derive(Serialize)]
struct JsonlRecord<'a> {
    id: &'a str,
    n_residues: usize,
    n_atoms: usize,
    avg_neighbors: f32,
    sequence: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    protein_embedding: Option<&'a [f32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    codes: Option<&'a [i16]>,
}

fn hash64_from_seq(seq: &str) -> u64 {
    let mut hasher = Md5::new();
    hasher.update(seq.to_ascii_uppercase().as_bytes());
    let digest = hasher.finalize();
    u64::from_be_bytes(digest[0..8].try_into().unwrap())
}

fn mean_finite_plddt(plddt: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &v in plddt {
        if v.is_finite() {
            sum += v as f64;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / cnt as f64 } else { -1.0 }
}

pub fn write_outputs(
    out_path: &Path,
    format: OutputFormat,
    mode: OutputMode,
    out_dtype: OutDtype,
    codebook_k: Option<usize>,
    results: &[EncodedProtein],
) -> Result<()> {
    match format {
        OutputFormat::Npy => write_npy_dir(out_path, mode, out_dtype, codebook_k, results),
        OutputFormat::Mmap => write_mmap_dir(out_path, mode, out_dtype, codebook_k, results),
        OutputFormat::Jsonl => write_jsonl(out_path, mode, results),
        OutputFormat::Tsv => write_tsv(out_path, mode, results),
    }
}

fn write_npy_dir(
    out_dir: &Path,
    mode: OutputMode,
    out_dtype: OutDtype,
    codebook_k: Option<usize>,
    results: &[EncodedProtein],
) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let mut manifest = Vec::with_capacity(results.len());
    let mut all_res: Vec<f32> = Vec::new();
    let mut all_prot: Vec<f32> = Vec::new();
    let mut all_atom: Vec<f32> = Vec::new();
    let mut all_codes: Vec<i16> = Vec::new();
    let mut res_off = 0usize;
    let mut atom_off = 0usize;

    let want_cont = matches!(mode, OutputMode::Continuous | OutputMode::Both);
    let want_disc = matches!(mode, OutputMode::Discrete | OutputMode::Both);

    for r in results {
        manifest.push(ManifestEntry {
            id: r.id.clone(),
            n_residues: r.n_residues,
            n_atoms: r.n_atoms,
            avg_neighbors: r.avg_neighbors,
            res_offset: res_off,
            atom_offset: atom_off,
            sequence: r.sequence.clone(),
        });
        res_off += r.n_residues;
        atom_off += r.n_atoms;

        if want_cont {
            if let Some(re) = &r.residue_embeddings {
                all_res.extend_from_slice(re);
            }
            if let Some(pe) = &r.protein_embedding {
                all_prot.extend_from_slice(pe);
            }
            if let Some(ae) = &r.atom_embeddings {
                all_atom.extend_from_slice(ae);
            }
        }
        if want_disc {
            if let Some(c) = &r.codes {
                all_codes.extend_from_slice(c);
            }
        }
    }

    if !all_res.is_empty() {
        write_float_npy(
            &out_dir.join("residue_embeddings.npy"),
            &[all_res.len() / 128, 128],
            &all_res,
            out_dtype,
        )?;
    }
    if !all_prot.is_empty() {
        write_float_npy(
            &out_dir.join("protein_embeddings.npy"),
            &[all_prot.len() / 128, 128],
            &all_prot,
            out_dtype,
        )?;
    }
    if !all_atom.is_empty() {
        write_float_npy(
            &out_dir.join("atom_embeddings.npy"),
            &[all_atom.len() / 128, 128],
            &all_atom,
            out_dtype,
        )?;
    }
    if !all_codes.is_empty() {
        let use_i8 = codebook_k.map(|k| k <= 127).unwrap_or(false);
        if use_i8 {
            let i8_codes: Vec<i8> = all_codes.iter().map(|&v| v as i8).collect();
            write_npy_raw(
                &out_dir.join("codes.npy"),
                "|i1",
                &[i8_codes.len()],
                cast_slice(&i8_codes),
            )?;
        } else {
            write_npy_raw(
                &out_dir.join("codes.npy"),
                "<i2",
                &[all_codes.len()],
                cast_slice(&all_codes),
            )?;
        }
    }

    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(out_dir.join("manifest.json"), manifest_json)?;
    let meta = serde_json::json!({
        "output_mode": match mode {
            OutputMode::Continuous => "continuous",
            OutputMode::Discrete => "discrete",
            OutputMode::Both => "both",
        },
        "embedding_dtype": if want_cont { Some(out_dtype.name()) } else { None },
        "npy_descr": if want_cont { Some(out_dtype.npy_descr()) } else { None },
        "codebook_k": if want_disc { codebook_k } else { None },
        "n_structures": results.len(),
    });
    fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

/// Write MmapResidueIndex (`keys.npy`, `offs.npy`, `vals.npy`).
/// Deduplicates duplicate sequence hashes keeping the highest mean finite pLDDT copy.
fn write_mmap_dir(
    out_dir: &Path,
    mode: OutputMode,
    out_dtype: OutDtype,
    codebook_k: Option<usize>,
    results: &[EncodedProtein],
) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let mut indexed: Vec<(u64, f64, usize)> = results
        .iter()
        .enumerate()
        .map(|(idx, r)| (hash64_from_seq(&r.sequence), mean_finite_plddt(&r.plddt), idx))
        .collect();
    indexed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));

    // Keep first (highest mean pLDDT) entry per unique key
    let mut dedup: Vec<(u64, usize)> = Vec::with_capacity(indexed.len());
    for (k, _mp, idx) in indexed {
        if dedup.last().map(|&(prev_k, _)| prev_k == k).unwrap_or(false) {
            continue;
        }
        dedup.push((k, idx));
    }

    let mut keys = Vec::with_capacity(dedup.len());
    let mut offs = Vec::with_capacity(dedup.len() + 1);
    offs.push(0i64);

    let want_cont = matches!(mode, OutputMode::Continuous | OutputMode::Both);
    let want_disc = matches!(mode, OutputMode::Discrete | OutputMode::Both);
    let use_i8 = codebook_k.map(|k| k <= 127).unwrap_or(true);
    let mut vals_i8: Vec<i8> = Vec::new();
    let mut vals_i16: Vec<i16> = Vec::new();
    let mut embs_f32: Vec<f32> = Vec::new();

    for (key, idx) in dedup {
        let r = &results[idx];
        keys.push(key);
        let mut len_here = 0usize;
        if want_disc {
            if let Some(codes) = &r.codes {
                if use_i8 {
                    vals_i8.extend(codes.iter().map(|&v| v as i8));
                } else {
                    vals_i16.extend_from_slice(codes);
                }
                len_here = codes.len();
            }
        }
        if want_cont {
            if let Some(re) = &r.residue_embeddings {
                embs_f32.extend_from_slice(re);
                if len_here == 0 {
                    len_here = re.len() / 128;
                }
            }
        }
        offs.push(offs.last().copied().unwrap_or(0) + len_here as i64);
    }

    write_npy_raw(&out_dir.join("keys.npy"), "<u8", &[keys.len()], cast_slice(&keys))?;
    write_npy_raw(&out_dir.join("offs.npy"), "<i8", &[offs.len()], cast_slice(&offs))?;
    match mode {
        OutputMode::Discrete => {
            if use_i8 {
                write_npy_raw(&out_dir.join("vals.npy"), "|i1", &[vals_i8.len()], cast_slice(&vals_i8))?;
            } else {
                write_npy_raw(&out_dir.join("vals.npy"), "<i2", &[vals_i16.len()], cast_slice(&vals_i16))?;
            }
        }
        OutputMode::Continuous => {
            write_float_npy(&out_dir.join("vals.npy"), &[embs_f32.len() / 128, 128], &embs_f32, out_dtype)?;
            let meta = serde_json::json!({
                "output_mode": "continuous",
                "embedding_dtype": out_dtype.name(),
                "npy_descr": out_dtype.npy_descr(),
                "dim": 128,
            });
            fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
        }
        OutputMode::Both => {
            if use_i8 {
                write_npy_raw(&out_dir.join("vals.npy"), "|i1", &[vals_i8.len()], cast_slice(&vals_i8))?;
            } else {
                write_npy_raw(&out_dir.join("vals.npy"), "<i2", &[vals_i16.len()], cast_slice(&vals_i16))?;
            }
            write_float_npy(&out_dir.join("embeddings.npy"), &[embs_f32.len() / 128, 128], &embs_f32, out_dtype)?;
            let meta = serde_json::json!({
                "output_mode": "both",
                "embedding_dtype": out_dtype.name(),
                "npy_descr": out_dtype.npy_descr(),
                "codebook_k": codebook_k,
                "dim": 128,
            });
            fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
        }
    }
    Ok(())
}

fn write_jsonl(out_path: &Path, mode: OutputMode, results: &[EncodedProtein]) -> Result<()> {
    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let file = File::create(out_path)?;
    let mut w = BufWriter::new(file);
    let want_cont = matches!(mode, OutputMode::Continuous | OutputMode::Both);
    let want_disc = matches!(mode, OutputMode::Discrete | OutputMode::Both);

    for r in results {
        let rec = JsonlRecord {
            id: &r.id,
            n_residues: r.n_residues,
            n_atoms: r.n_atoms,
            avg_neighbors: r.avg_neighbors,
            sequence: &r.sequence,
            protein_embedding: if want_cont {
                r.protein_embedding.as_ref().map(|a| &a[..])
            } else {
                None
            },
            codes: if want_disc { r.codes.as_deref() } else { None },
        };
        serde_json::to_writer(&mut w, &rec)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    Ok(())
}

fn write_tsv(out_path: &Path, mode: OutputMode, results: &[EncodedProtein]) -> Result<()> {
    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let file = File::create(out_path)?;
    let mut w = BufWriter::new(file);
    let want_disc = matches!(mode, OutputMode::Discrete | OutputMode::Both);
    writeln!(w, "id\tn_residues\tn_atoms\tavg_neighbors\tsequence\tcodes")?;
    for r in results {
        let codes_str = if want_disc {
            if let Some(c) = &r.codes {
                c.iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        writeln!(
            w,
            "{}\t{}\t{}\t{:.3}\t{}\t{}",
            r.id, r.n_residues, r.n_atoms, r.avg_neighbors, r.sequence, codes_str
        )?;
    }
    w.flush()?;
    Ok(())
}

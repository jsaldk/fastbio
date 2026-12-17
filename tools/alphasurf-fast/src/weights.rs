//! Binary .asurf v1 model weights and NumPy .npy codebook loaders.

use anyhow::{anyhow, bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

pub const ASURF_MAGIC: &[u8; 8] = b"ASRF0001";
pub const ASURF_VERSION: u32 = 1;

pub const DEFAULT_WEIGHTS_PATHS: &[&str] = &[
    "weights/alphasurf_cleanroom_seed2.asurf",
    "alphasurf_cleanroom_seed2.asurf",
];

pub const DEFAULT_CODEBOOK_64_PATHS: &[&str] = &[
    "weights/codebooks_alphasurf_k64",
    "codebooks_alphasurf_k64",
];

pub const DEFAULT_CODEBOOK_512_PATHS: &[&str] = &[
    "weights/alphasurf_k512_v1.npy",
    "alphasurf_k512_v1.npy",
];

#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub log_time: Vec<f32>,        // [dim]
    pub time: Vec<f32>,            // [dim] = softplus(log_time) + 1e-4
    pub update_0_weight: Vec<f32>, // [2*dim, 3*dim]
    pub update_0_bias: Vec<f32>,   // [2*dim]
    pub update_2_weight: Vec<f32>, // [dim, 2*dim]
    pub update_2_bias: Vec<f32>,   // [dim]
    pub norm_weight: Vec<f32>,     // [dim]
    pub norm_bias: Vec<f32>,       // [dim]
}

#[derive(Debug, Clone)]
pub struct AlphaSurfWeights {
    pub point_in_dim: usize, // 17 (3 normals + 14 stem inputs)
    pub stem_in_dim: usize,  // 14
    pub dim: usize,          // 128
    pub depth: usize,        // 6
    pub eigenvectors: usize, // 64
    pub output_dim: usize,   // 512
    pub ckpt_sha256: [u8; 32],
    pub source_path: PathBuf,

    pub stem_0_weight: Vec<f32>, // [dim, stem_in_dim]
    pub stem_0_bias: Vec<f32>,   // [dim]
    pub stem_2_weight: Vec<f32>, // [dim, dim]
    pub stem_2_bias: Vec<f32>,   // [dim]

    pub blocks: Vec<BlockWeights>,

    pub output_norm_weight: Vec<f32>, // [dim]
    pub output_norm_bias: Vec<f32>,   // [dim]
    pub output_weight: Vec<f32>,      // [output_dim, dim]
    pub output_bias: Vec<f32>,        // [output_dim]
}

impl AlphaSurfWeights {
    pub fn ckpt_sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.ckpt_sha256 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{:02x}", b);
        }
        s
    }

    pub fn resolve_default_path(explicit: Option<&Path>) -> Result<PathBuf> {
        if let Some(p) = explicit {
            if p.exists() {
                return Ok(p.to_path_buf());
            }
            bail!("weights file not found: {}", p.display());
        }
        if let Ok(env_p) = std::env::var("ALPHASURF_WEIGHTS") {
            let p = PathBuf::from(env_p);
            if p.exists() {
                return Ok(p);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(bin_dir) = exe.parent() {
                let c1 = bin_dir.join("alphasurf_cleanroom_seed2.asurf");
                if c1.exists() {
                    return Ok(c1);
                }
                if let Some(root) = bin_dir.parent() {
                    let c2 = root.join("weights/alphasurf_cleanroom_seed2.asurf");
                    if c2.exists() {
                        return Ok(c2);
                    }
                }
            }
        }
        for p in DEFAULT_WEIGHTS_PATHS {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Ok(pb);
            }
        }
        bail!(
            "Could not locate alphasurf_cleanroom_seed2.asurf; pass --weights or set ALPHASURF_WEIGHTS"
        )
    }

    pub fn load(path: &Path) -> Result<Self> {
        let data = fs::read(path)
            .with_context(|| format!("failed to read weights file {}", path.display()))?;
        if data.len() < 64 {
            bail!("weights file too short ({} bytes)", data.len());
        }
        if &data[0..8] != ASURF_MAGIC {
            bail!("invalid .asurf magic in {}", path.display());
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if version != ASURF_VERSION {
            bail!("unsupported .asurf version {version}");
        }
        let point_in_dim = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        let depth = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
        let eigenvectors = u32::from_le_bytes(data[24..28].try_into().unwrap()) as usize;
        let output_dim = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
        let mut ckpt_sha256 = [0u8; 32];
        ckpt_sha256.copy_from_slice(&data[32..64]);

        if point_in_dim < 4 || dim == 0 || depth == 0 || output_dim == 0 {
            bail!("invalid weights dimensions in {}", path.display());
        }
        let stem_in_dim = point_in_dim - 3;

        let mut offset = 64usize;
        let read_f32 = |off: &mut usize, count: usize| -> Result<Vec<f32>> {
            let rem = *off % 64;
            if rem != 0 {
                *off += 64 - rem;
            }
            let nbytes = count
                .checked_mul(4)
                .ok_or_else(|| anyhow!("tensor size overflow"))?;
            if *off + nbytes > data.len() {
                bail!(
                    "unexpected EOF reading {count} floats at offset {} (file len {})",
                    *off,
                    data.len()
                );
            }
            let mut out = vec![0.0f32; count];
            for (i, chunk) in data[*off..*off + nbytes].chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            *off += nbytes;
            Ok(out)
        };

        let stem_0_weight = read_f32(&mut offset, dim * stem_in_dim)?;
        let stem_0_bias = read_f32(&mut offset, dim)?;
        let stem_2_weight = read_f32(&mut offset, dim * dim)?;
        let stem_2_bias = read_f32(&mut offset, dim)?;

        let mut blocks = Vec::with_capacity(depth);
        for _ in 0..depth {
            let log_time = read_f32(&mut offset, dim)?;
            let time = read_f32(&mut offset, dim)?;
            let update_0_weight = read_f32(&mut offset, (2 * dim) * (3 * dim))?;
            let update_0_bias = read_f32(&mut offset, 2 * dim)?;
            let update_2_weight = read_f32(&mut offset, dim * (2 * dim))?;
            let update_2_bias = read_f32(&mut offset, dim)?;
            let norm_weight = read_f32(&mut offset, dim)?;
            let norm_bias = read_f32(&mut offset, dim)?;
            blocks.push(BlockWeights {
                log_time,
                time,
                update_0_weight,
                update_0_bias,
                update_2_weight,
                update_2_bias,
                norm_weight,
                norm_bias,
            });
        }

        let output_norm_weight = read_f32(&mut offset, dim)?;
        let output_norm_bias = read_f32(&mut offset, dim)?;
        let output_weight = read_f32(&mut offset, output_dim * dim)?;
        let output_bias = read_f32(&mut offset, output_dim)?;

        Ok(Self {
            point_in_dim,
            stem_in_dim,
            dim,
            depth,
            eigenvectors,
            output_dim,
            ckpt_sha256,
            source_path: path.to_path_buf(),
            stem_0_weight,
            stem_0_bias,
            stem_2_weight,
            stem_2_bias,
            blocks,
            output_norm_weight,
            output_norm_bias,
            output_weight,
            output_bias,
        })
    }
}

/// Discrete surface codebook (either centered/L2-normalized K=64 or raw squared-L2 K=512).
#[derive(Debug, Clone)]
pub struct Codebook {
    pub k: usize,
    pub dim: usize,
    pub center: Option<Vec<f32>>, // [dim] for code64; None for raw k512
    pub centroids: Vec<f32>,      // [k, dim]
    pub centroid_norm_sq: Vec<f32>,
    pub source_path: PathBuf,
}

impl Codebook {
    pub fn resolve_default_code64() -> Option<PathBuf> {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(root) = exe.parent().and_then(|p| p.parent()) {
                let c = root.join("weights/codebooks_alphasurf_k64");
                if c.exists() {
                    return Some(c);
                }
            }
        }
        for p in DEFAULT_CODEBOOK_64_PATHS {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        None
    }

    pub fn load(path: &Path) -> Result<Self> {
        if path.is_dir() {
            let cent_path = path.join("centroids.npy");
            let center_path = path.join("center.npy");
            let (cshape, centroids) = read_npy_f32(&cent_path)?;
            if cshape.len() != 2 {
                bail!("centroids.npy must be 2D, got {:?}", cshape);
            }
            let (k, dim) = (cshape[0], cshape[1]);
            let center = if center_path.exists() {
                let (mshape, center_vec) = read_npy_f32(&center_path)?;
                if mshape != [dim] {
                    bail!("center.npy shape {:?} != [{}]", mshape, dim);
                }
                Some(center_vec)
            } else {
                None
            };
            let centroid_norm_sq = compute_centroid_norm_sq(&centroids, k, dim);
            Ok(Self {
                k,
                dim,
                center,
                centroids,
                centroid_norm_sq,
                source_path: path.to_path_buf(),
            })
        } else {
            let (cshape, centroids) = read_npy_f32(path)?;
            if cshape.len() != 2 {
                bail!("codebook .npy must be 2D, got {:?}", cshape);
            }
            let (k, dim) = (cshape[0], cshape[1]);
            let centroid_norm_sq = compute_centroid_norm_sq(&centroids, k, dim);
            Ok(Self {
                k,
                dim,
                center: None,
                centroids,
                centroid_norm_sq,
                source_path: path.to_path_buf(),
            })
        }
    }
}

fn compute_centroid_norm_sq(centroids: &[f32], k: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; k];
    for c in 0..k {
        let row = &centroids[c * dim..(c + 1) * dim];
        let mut s = 0.0f64;
        for &v in row {
            s += (v as f64) * (v as f64);
        }
        out[c] = s as f32;
    }
    out
}

/// Minimal pure-Rust NumPy .npy reader supporting `<f4`, `<f8`, `<f2`.
pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let data =
        fs::read(path).with_context(|| format!("failed to read npy file {}", path.display()))?;
    if data.len() < 10 || &data[0..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic in {}", path.display());
    }
    let major = data[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([data[8], data[9]]) as usize, 10usize),
        2 | 3 => {
            if data.len() < 12 {
                bail!("truncated .npy v{major} header");
            }
            (
                u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize,
                12usize,
            )
        }
        _ => bail!("unsupported .npy version {major}"),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > data.len() {
        bail!("truncated .npy header in {}", path.display());
    }
    let hdr = std::str::from_utf8(&data[hdr_start..data_start])
        .context("non-UTF8 .npy header")?;

    if hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True") {
        bail!("Fortran-order .npy not supported: {}", path.display());
    }

    let descr = extract_py_str_field(hdr, "descr")
        .ok_or_else(|| anyhow!("missing descr in {}", path.display()))?;
    let shape = extract_py_shape(hdr)
        .ok_or_else(|| anyhow!("missing shape in {}", path.display()))?;
    let n_elem: usize = shape.iter().product();
    let payload = &data[data_start..];

    let out = match descr.as_str() {
        "<f4" | "=f4" | "f4" => {
            if payload.len() < n_elem * 4 {
                bail!("truncated f32 payload in {}", path.display());
            }
            payload[..n_elem * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        "<f8" | "=f8" | "f8" => {
            if payload.len() < n_elem * 8 {
                bail!("truncated f64 payload in {}", path.display());
            }
            payload[..n_elem * 8]
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect()
        }
        "<f2" | "=f2" | "f2" => {
            if payload.len() < n_elem * 2 {
                bail!("truncated f16 payload in {}", path.display());
            }
            payload[..n_elem * 2]
                .chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()
        }
        other => bail!("unsupported .npy descr {other:?} in {}", path.display()),
    };

    Ok((shape, out))
}

fn extract_py_str_field(hdr: &str, key: &str) -> Option<String> {
    let pat1 = format!("'{key}':");
    let pat2 = format!("\"{key}\":");
    let idx = hdr.find(&pat1).or_else(|| hdr.find(&pat2))?;
    let rest = hdr[idx + pat1.len()..].trim_start();
    let quote = rest.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let after = &rest[1..];
    let end = after.find(quote)?;
    Some(after[..end].to_string())
}

fn extract_py_shape(hdr: &str) -> Option<Vec<usize>> {
    let idx = hdr.find("'shape':").or_else(|| hdr.find("\"shape\":"))?;
    let rest = &hdr[idx + 8..];
    let lp = rest.find('(')?;
    let rp = rest[lp + 1..].find(')')?;
    let inner = &rest[lp + 1..lp + 1 + rp];
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            dims.push(t.parse::<usize>().ok()?);
        }
    }
    Some(dims)
}

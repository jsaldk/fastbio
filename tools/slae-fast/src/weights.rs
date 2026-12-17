use anyhow::{anyhow, bail, Context, Result};
use bytemuck::cast_slice;
use memmap2::Mmap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const MAGIC: &[u8; 8] = b"SLAE1\0\0\0";
const VERSION: u32 = 1;
const ALIGN: usize = 64;
const NUM_TENSORS: usize = 21;

#[derive(Debug, Clone, Copy)]
pub struct W3jEntry {
    pub k: u8,
    pub i: u8,
    pub j: u8,
    pub val: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorSpan {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

pub struct SlaeWeights {
    _mmap: Mmap,
    pub ckpt_sha256: [u8; 32],
    pub r_max: f32,
    pub poly_p: f32,
    pub bessel_prefactor: f32,
    pub per_layer_cutoffs: [f32; 3],
    pub res_old: [f32; 2],
    pub res_new: [f32; 2],
    pub bessel_weights: [f32; 8],
    pub rb_mean: [f32; 8],
    pub rb_inv_std: [f32; 8],
    pub w3j1_diag: [f32; 3],
    pub w3j0: Vec<W3jEntry>,
    spans: [TensorSpan; NUM_TENSORS],
}

// Fixed ABI tensor order matching tools/export_weights.py
pub const T_LAT0_CENTER: usize = 0;   // [37, 128]
pub const T_LAT0_NEIGHBOR: usize = 1; // [37, 128]
pub const T_LAT0_RAD: usize = 2;      // [8, 128]
pub const T_LAT0_1: usize = 3;        // [256, 128]
pub const T_LAT0_2: usize = 4;        // [512, 256]
pub const T_LAT0_3: usize = 5;        // [1024, 512]
pub const T_ENV0: usize = 6;          // [384, 1024]
pub const T_LIN0_G0: usize = 7;       // [64, 192]
pub const T_LIN0_G1: usize = 8;       // [64, 256]
pub const T_LIN0_G2: usize = 9;       // [64, 256]
pub const T_LAT1_0: usize = 10;       // [1024, 1216]
pub const T_LAT1_1: usize = 11;       // [1024, 1024]
pub const T_LAT1_2: usize = 12;       // [1024, 1024]
pub const T_LAT1_3: usize = 13;       // [1024, 1024]
pub const T_ENV1: usize = 14;         // [192, 1024]
pub const T_FINAL_0: usize = 15;      // [1024, 1216]
pub const T_FINAL_1: usize = 16;      // [1024, 1024]
pub const T_FINAL_2: usize = 17;      // [1024, 1024]
pub const T_FINAL_3: usize = 18;      // [1024, 1024]
pub const T_EDGE_0: usize = 19;       // [1024, 1024]
pub const T_EDGE_1: usize = 20;       // [128, 1024]

const EXPECTED_SHAPES: [(usize, usize); NUM_TENSORS] = [
    (37, 128),
    (37, 128),
    (8, 128),
    (256, 128),
    (512, 256),
    (1024, 512),
    (384, 1024),
    (64, 192),
    (64, 256),
    (64, 256),
    (1024, 1216),
    (1024, 1024),
    (1024, 1024),
    (1024, 1024),
    (192, 1024),
    (1024, 1216),
    (1024, 1024),
    (1024, 1024),
    (1024, 1024),
    (1024, 1024),
    (128, 1024),
];

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > buf.len() {
        bail!("unexpected EOF reading u32");
    }
    let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    if *pos + 8 > buf.len() {
        bail!("unexpected EOF reading u64");
    }
    let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    Ok(v)
}

fn read_f32(buf: &[u8], pos: &mut usize) -> Result<f32> {
    if *pos + 4 > buf.len() {
        bail!("unexpected EOF reading f32");
    }
    let v = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

impl SlaeWeights {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open SLAE weights {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap {}", path.display()))?;
        let buf = &mmap[..];
        if buf.len() < 128 {
            bail!("SLAE weights file too small: {}", path.display());
        }
        if &buf[0..8] != MAGIC {
            bail!("invalid SLAE weights magic in {}", path.display());
        }
        let mut pos = 8;
        let version = read_u32(buf, &mut pos)?;
        let _flags = read_u32(buf, &mut pos)?;
        if version != VERSION {
            bail!("unsupported SLAE weights version {version}");
        }
        let mut ckpt_sha256 = [0u8; 32];
        ckpt_sha256.copy_from_slice(&buf[pos..pos + 32]);
        pos += 32;

        let r_max = read_f32(buf, &mut pos)?;
        let poly_p = read_f32(buf, &mut pos)?;
        let bessel_prefactor = read_f32(buf, &mut pos)?;

        let mut per_layer_cutoffs = [0.0f32; 3];
        for v in &mut per_layer_cutoffs {
            *v = read_f32(buf, &mut pos)?;
        }
        let mut res_old = [0.0f32; 2];
        for v in &mut res_old {
            *v = read_f32(buf, &mut pos)?;
        }
        let mut res_new = [0.0f32; 2];
        for v in &mut res_new {
            *v = read_f32(buf, &mut pos)?;
        }
        let mut bessel_weights = [0.0f32; 8];
        for v in &mut bessel_weights {
            *v = read_f32(buf, &mut pos)?;
        }
        let mut rb_mean = [0.0f32; 8];
        for v in &mut rb_mean {
            *v = read_f32(buf, &mut pos)?;
        }
        let mut rb_inv_std = [0.0f32; 8];
        for v in &mut rb_inv_std {
            *v = read_f32(buf, &mut pos)?;
        }
        let mut w3j1_diag = [0.0f32; 3];
        for v in &mut w3j1_diag {
            *v = read_f32(buf, &mut pos)?;
        }
        let nnz = read_u32(buf, &mut pos)? as usize;
        let mut w3j0 = Vec::with_capacity(nnz);
        for _ in 0..nnz {
            if pos + 7 > buf.len() {
                bail!("unexpected EOF reading w3j0");
            }
            let k = buf[pos];
            let i = buf[pos + 1];
            let j = buf[pos + 2];
            pos += 3;
            let val = read_f32(buf, &mut pos)?;
            w3j0.push(W3jEntry { k, i, j, val });
        }
        let pad = (ALIGN - (pos % ALIGN)) % ALIGN;
        pos += pad;

        let n_tensors = read_u32(buf, &mut pos)? as usize;
        if n_tensors != NUM_TENSORS {
            bail!("expected {NUM_TENSORS} tensors, got {n_tensors}");
        }
        let mut spans = [TensorSpan {
            offset: 0,
            rows: 0,
            cols: 0,
        }; NUM_TENSORS];
        for idx in 0..NUM_TENSORS {
            let offset = read_u64(buf, &mut pos)? as usize;
            let rows = read_u32(buf, &mut pos)? as usize;
            let cols = read_u32(buf, &mut pos)? as usize;
            let (er, ec) = EXPECTED_SHAPES[idx];
            if (rows, cols) != (er, ec) {
                bail!("tensor {idx} shape mismatch: got ({rows}, {cols}), expected ({er}, {ec})");
            }
            if offset % 4 != 0 || offset + rows * cols * 4 > buf.len() {
                bail!("tensor {idx} out of bounds or unaligned");
            }
            spans[idx] = TensorSpan { offset, rows, cols };
        }

        Ok(Self {
            _mmap: mmap,
            ckpt_sha256,
            r_max,
            poly_p,
            bessel_prefactor,
            per_layer_cutoffs,
            res_old,
            res_new,
            bessel_weights,
            rb_mean,
            rb_inv_std,
            w3j1_diag,
            w3j0,
            spans,
        })
    }

    #[inline]
    pub fn tensor(&self, idx: usize) -> &[f32] {
        let s = self.spans[idx];
        let bytes = &self._mmap[s.offset..s.offset + s.rows * s.cols * 4];
        cast_slice(bytes)
    }

    #[inline]
    pub fn shape(&self, idx: usize) -> (usize, usize) {
        let s = self.spans[idx];
        (s.rows, s.cols)
    }

    pub fn ckpt_sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in &self.ckpt_sha256 {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }
}

/// Discrete quantization codebook: either centered+L2-normalized (code64) or raw L2 (k512).
#[derive(Debug, Clone)]
pub struct Codebook {
    pub k: usize,
    pub dim: usize,
    pub center: Option<Vec<f32>>, // Some([128]) for code64, None for raw L2 (k512)
    pub centroids: Vec<f32>,      // [K, 128] row-major
    pub centroid_norm_sq: Vec<f32>, // [K]
}

/// Minimal native NumPy .npy (v1.0 / v2.0) reader for C-contiguous float32/float64 arrays.
pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open npy {}", path.display()))?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    if data.len() < 10 || &data[0..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic in {}", path.display());
    }
    let major = data[6];
    let (header_len, data_start) = match major {
        1 => {
            let hl = u16::from_le_bytes([data[8], data[9]]) as usize;
            (hl, 10 + hl)
        }
        2 | 3 => {
            if data.len() < 12 {
                bail!("truncated npy v{major} header");
            }
            let hl = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
            (hl, 12 + hl)
        }
        _ => bail!("unsupported npy version {major}"),
    };
    if data_start > data.len() {
        bail!("truncated npy header in {}", path.display());
    }
    let header = std::str::from_utf8(&data[data_start - header_len..data_start])
        .context("non-UTF8 npy header")?;
    if header.contains("'fortran_order': True") || header.contains("\"fortran_order\": True") {
        bail!("Fortran-order npy arrays are not supported: {}", path.display());
    }
    let descr = extract_npy_field(header, "descr")
        .ok_or_else(|| anyhow!("missing descr in npy header: {header}"))?;
    let shape_str = extract_npy_tuple(header, "shape")
        .ok_or_else(|| anyhow!("missing shape in npy header: {header}"))?;
    let shape: Vec<usize> = shape_str
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("failed to parse npy shape")?;
    let numel: usize = shape.iter().product();
    let raw = &data[data_start..];
    let vals = match descr.as_str() {
        "<f4" | "=f4" | "f4" => {
            if raw.len() < numel * 4 {
                bail!("truncated f32 npy payload");
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw[..numel * 4].chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            out
        }
        "<f8" | "=f8" | "f8" => {
            if raw.len() < numel * 8 {
                bail!("truncated f64 npy payload");
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw[..numel * 8].chunks_exact(8) {
                out.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
            out
        }
        other => bail!("unsupported npy dtype '{other}' in {}", path.display()),
    };
    Ok((shape, vals))
}

fn extract_npy_field(header: &str, key: &str) -> Option<String> {
    let idx = header.find(key)?;
    let rest = &header[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_npy_tuple(header: &str, key: &str) -> Option<String> {
    let idx = header.find(key)?;
    let rest = &header[idx + key.len()..];
    let open = rest.find('(')?;
    let inner = &rest[open + 1..];
    let close = inner.find(')')?;
    Some(inner[..close].to_string())
}

impl Codebook {
    pub fn load(path: &Path) -> Result<Self> {
        let (center, centroids_path) = if path.is_dir() {
            let cpath = path.join("centroids.npy");
            let center_path = path.join("center.npy");
            let center = if center_path.is_file() {
                let (cshape, cvals) = read_npy_f32(&center_path)?;
                if cshape != [128] {
                    bail!("expected center.npy shape (128,), got {cshape:?}");
                }
                Some(cvals)
            } else {
                None
            };
            (center, cpath)
        } else {
            (None, path.to_path_buf())
        };

        let (shape, centroids) = read_npy_f32(&centroids_path)?;
        if shape.len() != 2 || shape[1] != 128 {
            bail!(
                "expected centroids shape (K, 128), got {shape:?} in {}",
                centroids_path.display()
            );
        }
        let k = shape[0];
        let dim = shape[1];
        let mut centroid_norm_sq = Vec::with_capacity(k);
        for c in 0..k {
            let row = &centroids[c * dim..(c + 1) * dim];
            let nsq: f32 = row.iter().map(|&v| v * v).sum();
            centroid_norm_sq.push(nsq);
        }
        Ok(Self {
            k,
            dim,
            center,
            centroids,
            centroid_norm_sq,
        })
    }
}

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// Read a 2D integer `.npy` file (v1.0 or v2.0, little-endian int32 or int64) into `(S, L, Vec<i32>)`.
pub fn read_npy_i32_2d(path: &Path) -> Result<(usize, usize, Vec<i32>)> {
    let mut f = File::open(path).with_context(|| format!("open npy {}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic[0..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic in {}", path.display());
    }
    let major = magic[6];
    let hdr_len = match major {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            u16::from_le_bytes(b) as usize
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        }
        _ => bail!("unsupported .npy version {major}"),
    };
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)?;
    let hdr = String::from_utf8_lossy(&hdr_bytes);

    if hdr.contains("'fortran_order': True") || hdr.contains("'fortran_order':True") {
        bail!("fortran-order .npy not supported: {}", path.display());
    }

    let descr = extract_quoted_field(&hdr, "descr")
        .with_context(|| format!("missing descr in {}", path.display()))?;
    let shape = extract_shape(&hdr)
        .with_context(|| format!("missing shape in {}", path.display()))?;
    if shape.len() != 2 {
        bail!("expected 2D tokens array in {}, got shape {shape:?}", path.display());
    }
    let n = shape[0] * shape[1];
    let mut out = Vec::with_capacity(n);
    match descr.as_str() {
        "<i4" | "=i4" | "i4" => {
            let mut raw = vec![0u8; n * 4];
            f.read_exact(&mut raw)?;
            for c in raw.chunks_exact(4) {
                out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        "<i8" | "=i8" | "i8" => {
            let mut raw = vec![0u8; n * 8];
            f.read_exact(&mut raw)?;
            for c in raw.chunks_exact(8) {
                let v = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                out.push(v as i32);
            }
        }
        "<u1" | "|u1" | "u1" => {
            let mut raw = vec![0u8; n];
            f.read_exact(&mut raw)?;
            out.extend(raw.into_iter().map(|v| v as i32));
        }
        other => bail!("unsupported .npy dtype '{other}' in {}", path.display()),
    }
    Ok((shape[0], shape[1], out))
}

/// Write a contiguous little-endian float32 `.npy` (v1.0) file.
pub fn write_npy_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    let expected: usize = shape.iter().product();
    if expected != data.len() {
        bail!("npy write shape {shape:?} expects {expected} elems, got {}", data.len());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    let prefix_len = 10;
    let total_unpadded = prefix_len + header.len() + 1;
    let rem = total_unpadded % 64;
    let pad = if rem == 0 { 0 } else { 64 - rem };
    header.push_str(&" ".repeat(pad));
    header.push('\n');

    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(b"\x93NUMPY\x01\x00")?;
    w.write_all(&(header.len() as u16).to_le_bytes())?;
    w.write_all(header.as_bytes())?;
    w.write_all(bytemuck::cast_slice(data))?;
    w.flush()?;
    Ok(())
}

fn extract_quoted_field(hdr: &str, key: &str) -> Option<String> {
    let pat = format!("'{key}':");
    let start = hdr.find(&pat)? + pat.len();
    let rest = hdr[start..].trim_start();
    let q = rest.chars().next()?;
    if q != '\'' && q != '"' {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find(q)?;
    Some(inner[..end].to_string())
}

fn extract_shape(hdr: &str) -> Option<Vec<usize>> {
    let pat = "'shape':";
    let start = hdr.find(pat)? + pat.len();
    let rest = hdr[start..].trim_start();
    let lp = rest.find('(')?;
    let rp = rest[lp..].find(')')? + lp;
    let inner = &rest[lp + 1..rp];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let s = part.trim();
        if !s.is_empty() {
            out.push(s.parse::<usize>().ok()?);
        }
    }
    Some(out)
}

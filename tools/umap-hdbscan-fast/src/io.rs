use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| "matrix dimensions overflow usize".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "matrix length mismatch: got {}, expected {}x{}={}",
                data.len(),
                rows,
                cols,
                expected
            ));
        }
        Ok(Self { rows, cols, data })
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        let start = i * self.cols;
        &self.data[start..start + self.cols]
    }

    pub fn validate_finite(&self) -> Result<(), String> {
        for r in 0..self.rows {
            let row = self.row(r);
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "non-finite value ({}) at row {}, col {}",
                        v, r, c
                    ));
                }
            }
        }
        Ok(())
    }
}

pub fn load_matrix(path: &Path) -> Result<Matrix, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let mat = match ext.as_str() {
        "npy" => load_npy(path)?,
        "tsv" => load_delimited(path, '\t')?,
        "csv" => load_delimited(path, ',')?,
        _ => {
            let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let mut reader = BufReader::new(file);
            let mut magic = [0u8; 6];
            let n = reader
                .read(&mut magic)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            if n == 6 && magic == *b"\x93NUMPY" {
                load_npy(path)?
            } else {
                drop(reader);
                let first = first_nonempty_line(path)?;
                let delim = if first.contains('\t') { '\t' } else { ',' };
                load_delimited(path, delim)?
            }
        }
    };

    if mat.rows == 0 || mat.cols == 0 {
        return Err(format!(
            "input matrix {} is empty ({}x{})",
            path.display(),
            mat.rows,
            mat.cols
        ));
    }
    mat.validate_finite()?;
    Ok(mat)
}

fn first_nonempty_line(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    Ok(String::new())
}

fn load_delimited(path: &Path, delim: char) -> Result<Matrix, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut data: Vec<f32> = Vec::new();
    let mut cols: Option<usize> = None;
    let mut rows: usize = 0;
    let mut checked_header = false;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("read {}:{}: {e}", path.display(), line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed.split(delim).map(str::trim).collect();
        if !checked_header {
            checked_header = true;
            if fields[0].parse::<f32>().is_err() {
                continue;
            }
        }
        let expected_cols = match cols {
            Some(c) => c,
            None => {
                cols = Some(fields.len());
                fields.len()
            }
        };
        if fields.len() != expected_cols {
            return Err(format!(
                "column count mismatch at {}:{}: got {}, expected {}",
                path.display(),
                line_idx + 1,
                fields.len(),
                expected_cols
            ));
        }
        for (c, tok) in fields.iter().enumerate() {
            let v: f32 = tok.parse().map_err(|e| {
                format!(
                    "invalid float '{}' at {}:{}:col {}: {e}",
                    tok,
                    path.display(),
                    line_idx + 1,
                    c
                )
            })?;
            data.push(v);
        }
        rows += 1;
    }

    Matrix::from_vec(rows, cols.unwrap_or(0), data)
}

fn load_npy(path: &Path) -> Result<Matrix, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 6];
    file.read_exact(&mut magic)
        .map_err(|e| format!("read npy magic {}: {e}", path.display()))?;
    if magic != *b"\x93NUMPY" {
        return Err(format!("{}: invalid NPY magic", path.display()));
    }
    let mut ver = [0u8; 2];
    file.read_exact(&mut ver)
        .map_err(|e| format!("read npy version {}: {e}", path.display()))?;
    let header_len = match ver[0] {
        1 => {
            let mut b = [0u8; 2];
            file.read_exact(&mut b)
                .map_err(|e| format!("read npy header len: {e}"))?;
            u16::from_le_bytes(b) as usize
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            file.read_exact(&mut b)
                .map_err(|e| format!("read npy header len: {e}"))?;
            u32::from_le_bytes(b) as usize
        }
        v => return Err(format!("{}: unsupported NPY major version {v}", path.display())),
    };

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| format!("read npy header: {e}"))?;
    let header = String::from_utf8(header_bytes)
        .map_err(|e| format!("{}: non-UTF8 NPY header: {e}", path.display()))?;

    let descr = parse_npy_string_field(&header, "descr")
        .ok_or_else(|| format!("{}: missing 'descr' in NPY header", path.display()))?;
    let fortran = parse_npy_bool_field(&header, "fortran_order").unwrap_or(false);
    if fortran {
        return Err(format!(
            "{}: Fortran-order NPY arrays are not supported (save C-order)",
            path.display()
        ));
    }
    let shape = parse_npy_shape(&header)
        .ok_or_else(|| format!("{}: missing/invalid 'shape' in NPY header", path.display()))?;
    if shape.len() != 2 {
        return Err(format!(
            "{}: expected 2D NPY array, got {}D shape {:?}",
            path.display(),
            shape.len(),
            shape
        ));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("{}: NPY shape overflows usize", path.display()))?;

    let data = match descr.as_str() {
        "<f4" | "=f4" | "f4" => {
            let byte_len = count
                .checked_mul(4)
                .ok_or_else(|| "NPY byte length overflow".to_string())?;
            let mut raw = vec![0u8; byte_len];
            file.read_exact(&mut raw)
                .map_err(|e| format!("read npy f32 payload: {e}"))?;
            let mut out = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            out
        }
        "<f8" | "=f8" | "f8" => {
            let byte_len = count
                .checked_mul(8)
                .ok_or_else(|| "NPY byte length overflow".to_string())?;
            let mut raw = vec![0u8; byte_len];
            file.read_exact(&mut raw)
                .map_err(|e| format!("read npy f64 payload: {e}"))?;
            let mut out = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(v as f32);
            }
            out
        }
        other => {
            return Err(format!(
                "{}: unsupported NPY dtype '{other}' (expected '<f4' or '<f8')",
                path.display()
            ))
        }
    };

    Matrix::from_vec(rows, cols, data)
}

fn parse_npy_string_field(header: &str, key: &str) -> Option<String> {
    let needle = format!("'{key}'");
    let pos = header.find(&needle)?;
    let rest = &header[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let body = &after[1..];
    let end = body.find(quote)?;
    Some(body[..end].to_string())
}

fn parse_npy_bool_field(header: &str, key: &str) -> Option<bool> {
    let needle = format!("'{key}'");
    let pos = header.find(&needle)?;
    let rest = &header[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("True") {
        Some(true)
    } else if after.starts_with("False") {
        Some(false)
    } else {
        None
    }
}

fn parse_npy_shape(header: &str) -> Option<Vec<usize>> {
    let pos = header.find("'shape'")?;
    let rest = &header[pos + 7..];
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let inner = &rest[open + 1..open + 1 + close];
    let mut dims = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        dims.push(t.parse::<usize>().ok()?);
    }
    Some(dims)
}
